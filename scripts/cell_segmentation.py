"""Image-only nuclei and membrane segmentation of original CZI planes.

No TAP coordinates, motion features, or kinematic labels enter segmentation.
Raw offsets are validated by the existing C++ CZI reader, not reparsed here.
"""
from __future__ import annotations
import argparse
import json
import mmap
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed, find_boundaries
from skimage.measure import regionprops_table

import dense_track as dt


class RawPlanes:
    def __init__(self, index):
        self.index = json.loads(Path(index).read_text())
        self.source = Path(self.index["source"])
        if self.source.stat().st_size != self.index["source_bytes"] or self.index["dtype"] != "<u2":
            raise ValueError("CZI/index mismatch")
        self.file = self.source.open("rb")
        self.mapping = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.shape = self.index["height"], self.index["width"]
        xml = ET.fromstring(self.index["metadata_xml"])
        self.pixel_um = {e.attrib["Id"]:float(e.findtext("Value"))*1e6
                         for e in xml.findall(".//Scaling/Items/Distance")}

    def plane(self, ordinal, channel):
        frame = self.index["frames"][ordinal]
        if frame["ordinal"] != ordinal:
            raise ValueError("Nonsequential frame index")
        entry = next(p for p in frame["planes"] if p["channel"] == channel)
        nbytes = np.prod(self.shape)*2
        if entry["bytes"] != nbytes or entry["offset_bytes"]+nbytes > self.index["source_bytes"]:
            raise ValueError("Out-of-range plane")
        return np.ndarray(self.shape, dtype="<u2", buffer=self.mapping, offset=entry["offset_bytes"])


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def normalize(x, mask=None, percentiles=(1, 99.5)):
    lo, hi = np.percentile(x[mask] if mask is not None else x, percentiles)
    return np.clip((x-lo)/max(float(hi-lo), 1e-6), 0, 1).astype(np.float32)


def tissue_from_green(g, scale):
    image = blur(normalize(g), 8/scale)
    threshold, _ = cv2.threshold(np.uint8(image*255), 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask = image > threshold/255
    mask = ndi.binary_closing(mask, iterations=max(1, round(5/scale)))
    labels, n = ndi.label(mask)
    if not n:
        raise ValueError("No green tissue foreground")
    size = np.bincount(labels.ravel()); size[0] = 0
    return ndi.binary_fill_holes(labels == size.argmax())


def segment(green, red, scale=2, threshold_factor=1., membrane_sigma=1.3):
    """Classical marker watershed, with explicit conservative image-quality gates."""
    started = time.monotonic()
    if scale not in (1, 2):
        raise ValueError("Only full or half resolution is supported")
    shape = (green.shape[1]//scale, green.shape[0]//scale)
    g = cv2.resize(green.astype(np.float32), shape, interpolation=cv2.INTER_AREA)
    r = cv2.resize(red.astype(np.float32), shape, interpolation=cv2.INTER_AREA)
    tissue = tissue_from_green(g, scale)
    rm = np.median(r[tissue])
    rmad = 1.4826*np.median(np.abs(r[tissue]-rm))
    # Extremely bright beads/blebs are excluded, rather than used as cell seeds.
    artifact = r > max(rm+20*rmad, 1000.)
    artifact = ndi.binary_dilation(artifact, iterations=max(1, round(6/scale)))
    response = blur(r, 1.5/scale)-blur(r, 16/scale)
    # Estimate local background variation at FIXED physical raster scales.
    # Native-pixel noise changes after area reduction and is not comparable.
    variation = np.median(np.abs((blur(r, 1.5/scale)-blur(r, 3/scale))[tissue]))/.67449
    threshold = threshold_factor*max(8., 2.7*variation)
    foreground = (response > threshold) & tissue & ~artifact
    foreground = ndi.binary_fill_holes(foreground)
    preliminary, _ = ndi.label(foreground)
    sizes = np.bincount(preliminary.ravel())
    foreground &= (sizes[preliminary]*scale**2 >= 40)
    dist = ndi.distance_transform_edt(foreground)
    peaks = peak_local_max(dist, min_distance=max(2, round(12/scale)),
                           threshold_abs=3/scale, labels=foreground, exclude_border=False)
    markers = np.zeros(g.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks)+1)
    nuclei = watershed(-dist, markers, mask=foreground).astype(np.int32)
    props = regionprops_table(nuclei, intensity_image=response,
              properties=("label", "area", "centroid", "axis_major_length", "axis_minor_length", "mean_intensity"))
    keep = (props["area"]*scale**2 >= 40) & (props["area"]*scale**2 <= 2500)
    keep &= props["axis_major_length"] <= 5*np.maximum(props["axis_minor_length"], 1)
    keep &= props["mean_intensity"] >= threshold
    lookup = np.zeros(nuclei.max()+1, np.int32)
    lookup[props["label"][keep]] = np.arange(1, keep.sum()+1)
    nuclei = lookup[nuclei]
    centers = np.c_[props["centroid-0"][keep], props["centroid-1"][keep]]
    markers = np.zeros_like(nuclei)
    # Keep seeds inside their actual nuclear objects, even for concave masks.
    for label, center in enumerate(centers, 1):
        y, x = np.rint(center).astype(int)
        if nuclei[y, x] != label:
            yy, xx = np.nonzero(nuclei == label)
            j = np.argmin((yy-center[0])**2+(xx-center[1])**2)
            y, x = yy[j], xx[j]
        markers[y, x] = label
    local_green = blur(g, membrane_sigma/scale)-blur(g, 12/scale)
    membrane = np.clip(local_green/max(float(np.percentile(local_green[tissue], 98)), 1), 0, 1)
    cells = watershed(membrane, markers, mask=tissue).astype(np.int32)
    boundaries = find_boundaries(cells, mode="inner") & (cells > 0)
    edge_distance = ndi.distance_transform_edt(tissue)*scale
    inside_distance = ndi.distance_transform_edt(~boundaries)*scale
    max_label = cells.max()
    area = np.bincount(cells.ravel(), minlength=max_label+1)*scale**2
    border_count = np.bincount(cells[boundaries], minlength=max_label+1)
    support = np.bincount(cells[boundaries], weights=membrane[boundaries] > .18,
                           minlength=max_label+1)/np.maximum(border_count, 1)
    interior = (inside_distance >= 6) & (cells > 0)
    internal_ridge = np.bincount(cells[interior], weights=membrane[interior] > .35,
                                minlength=max_label+1)/np.maximum(np.bincount(cells[interior], minlength=max_label+1), 1)
    touching = np.zeros(max_label+1, bool)
    touching[np.unique(cells[(edge_distance <= 4) | artifact])] = True
    cell_props = regionprops_table(cells, properties=("label", "solidity", "axis_major_length", "axis_minor_length", "centroid"))
    solidity = np.zeros(max_label+1)
    solidity[cell_props["label"]] = cell_props["solidity"]
    good = (area >= 300) & (area <= 12000) & (support >= .55) & (internal_ridge <= .12) & (solidity >= .65) & ~touching
    good[0] = False
    rows = []
    for k in range(1, max_label+1):
        i = k-1
        rows.append(dict(cell_id=k, area_px2=int(area[k]), boundary_support=float(support[k]),
                         internal_ridge_fraction=float(internal_ridge[k]), solidity=float(solidity[k]),
                         touches_tissue_edge_or_artifact=bool(touching[k]), image_quality_pass=bool(good[k]),
                         centroid_x_px=float((cell_props["centroid-1"][i]+.5)*scale),
                         centroid_y_px=float((cell_props["centroid-0"][i]+.5)*scale)))
    full_shape = (green.shape[1], green.shape[0])
    up = lambda x: cv2.resize(x.astype(np.float32), full_shape, interpolation=cv2.INTER_NEAREST)
    return dict(cells=up(cells).astype(np.uint16), nuclei=up(nuclei).astype(np.uint16),
                tissue=up(tissue).astype(bool), membrane=np.uint8(up(membrane)*255),
                good=good, rows=rows, settings=dict(scale=scale, threshold_factor=threshold_factor,
                nuclear_threshold_raw=float(threshold), local_background_variation_raw=float(variation),
                membrane_sigma_px=membrane_sigma), seconds=time.monotonic()-started)


def label_overlap(reference, alternative):
    n, m = int(reference.max())+1, int(alternative.max())+1
    cross = np.bincount((reference.astype(np.int64)*m+alternative).ravel(), minlength=n*m).reshape(n, m)
    aa, bb = cross.sum(1), cross.sum(0)
    iou = cross/np.maximum(aa[:, None]+bb[None]-cross, 1)
    iou[0] = 0; iou[:, 0] = 0
    best = iou.argmax(1)
    values = iou[np.arange(n), best]
    reverse = iou.argmax(0)
    values[reverse[best] != np.arange(n)] = 0
    return best, values


def preview(root, green, red, result):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    rng = np.random.default_rng(321)
    colors = rng.uniform(.15, 1, size=(int(result["cells"].max())+1, 4))
    colors[:, 3] = .3; colors[0] = 0
    crops = [(150, 0, 650, 500), (550, 550, 1050, 1050), (1250, 1050, 1850, 1500)]
    fig, axs = plt.subplots(3, 3, figsize=(14, 13), layout="constrained")
    for row, (x0, y0, x1, y1) in enumerate(crops):
        sl = np.s_[y0:y1, x0:x1]
        rgb = np.stack([normalize(red[sl]), normalize(green[sl]), np.zeros_like(green[sl])], axis=2)
        axs[row, 0].imshow(rgb); axs[row, 0].set_title("Original channels; contrast for display")
        axs[row, 1].imshow(rgb)
        axs[row, 1].contour(result["nuclei"][sl] > 0, [.5], colors="cyan", linewidths=.6)
        axs[row, 1].imshow(result["cells"][sl], cmap=ListedColormap(colors), vmin=0, vmax=len(colors)-1, interpolation="nearest")
        border = find_boundaries(result["cells"][sl], mode="inner")
        axs[row, 1].contour(border, [.5], colors="white", linewidths=.3)
        axs[row, 1].set_title("Nuclei (cyan), cell watershed boundaries")
        axs[row, 2].imshow(rgb)
        valid = result["good"][result["cells"][sl]]
        axs[row, 2].imshow(np.ma.masked_where(~valid, np.ones(valid.shape)), cmap="Greens", vmin=0, vmax=1, alpha=.28)
        axs[row, 2].contour(border & valid, [.5], colors="yellow", linewidths=.7)
        axs[row, 2].set_title("Cells passing image-quality gates")
        for ax in axs[row]:
            ax.axis("off")
    fig.suptitle("Image-only segmentation preflight; no TAP motion or labels used")
    fig.savefig(root, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    data = RawPlanes(args.index)
    g, r = data.plane(args.frame, 0), data.plane(args.frame, 1)
    result = segment(g, r)
    args.output.mkdir(parents=True, exist_ok=True)
    dt.atomic_npz(args.output/f"frame_{args.frame:03d}.npz", **{k:result[k] for k in ["cells", "nuclei", "tissue", "membrane", "good"]})
    dt.atomic_json(args.output/f"frame_{args.frame:03d}.json", {k:result[k] for k in ["rows", "settings", "seconds"]})
    preview(args.output/f"frame_{args.frame:03d}.png", g, r, result)
    print(json.dumps(dict(nuclei=int(result["nuclei"].max()), accepted=int(result["good"].sum()), seconds=result["seconds"], settings=result["settings"]), indent=2))
