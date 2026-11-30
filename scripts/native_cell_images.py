"""Image-only native-crop segmentation and independently checked cell identities.

Cell labels are conservative nucleus-assisted membrane watershed candidates,
not an exhaustive inventory of cells in this optical section. No TAP data enter
segmentation or image-based identity matching.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import cell_segmentation as cs
import cell_correspondence as cc
import dense_track as dt

ROOT = Path("output/native_crop/0p5_hz_full_tissue")
INDEX = Path("output/cell_correspondence/0p5_hz/plane_index.json")
CONTEXT = (221, 176, 800, 800)
ROI = (144, 144, 512, 512)
SNAPSHOTS = (0, 7, 14, 21, 28, 35, 42, 49, 56, 63)


def channels(raw, frame):
    x, y, w, h = CONTEXT
    return tuple(raw.plane(frame, c)[y:y+h, x:x+w] for c in (0, 1))


def stable_segment(g, r):
    base = cs.segment(g, r, scale=1)
    base["image_good"] = base["good"].copy()
    ci, ni, identity = [], [], []
    for settings in (dict(scale=1, threshold_factor=.85),
                     dict(scale=1, threshold_factor=1.15), dict(scale=2)):
        alt = cs.segment(g, r, **settings)
        cm, cv = cs.label_overlap(base["cells"], alt["cells"])
        nm, nv = cs.label_overlap(base["nuclei"], alt["nuclei"])
        ci.append(cv); ni.append(nv); identity.append(cm == nm)
    base["cell_min_iou"] = np.min(ci, axis=0)
    base["nuclear_min_iou"] = np.min(ni, axis=0)
    base["good"] &= (base["cell_min_iou"] >= .8) & np.all(identity, axis=0)
    base["nuclear_good"] = base["good"] & (base["nuclear_min_iou"] >= .65)
    # A whole outline must lie inside the display for area/density comparisons.
    lab = base["cells"]
    total = np.bincount(lab.ravel(), minlength=len(base["good"]))
    inside = np.bincount(lab[144:656, 144:656].ravel(), minlength=len(total))
    base["fully_in_roi"] = (inside == total) & (total > 0)
    base["fully_in_roi"][0] = False
    for row in base["rows"]:
        k = row["cell_id"]
        row.update(cell_min_iou=float(base["cell_min_iou"][k]),
                   nuclear_min_iou=float(base["nuclear_min_iou"][k]),
                   accepted=bool(base["good"][k]), fully_in_roi=bool(base["fully_in_roi"][k]))
    return base


def identity_image(g, r):
    # Track nuclear appearance; green is used separately for cell shape checks.
    # Denoise at 1.5 native pixels and normalize inside tissue so exterior beads
    # cannot suppress the nuclear contrast. No TAP points enter this operation.
    tissue = cs.tissue_from_green(g.astype(np.float32), 1)
    return np.uint8(cs.normalize(cs.blur(r.astype(np.float32),1.5), tissue, percentiles=(1,95))*255)


def centers(labels):
    ids = np.arange(1, int(labels.max())+1)
    xy = np.array(ndi.center_of_mass(np.ones(labels.shape), labels, ids))[:, ::-1]
    return np.ascontiguousarray(xy, dtype=np.float32)  # OpenCV integer pixel centers.


def translated_iou(reference, target, label, candidate, shift):
    yy, xx = np.nonzero(reference == label)
    x = np.rint(xx+shift[0]).astype(int); y = np.rint(yy+shift[1]).astype(int)
    use = (x >= 0) & (x < target.shape[1]) & (y >= 0) & (y < target.shape[0])
    inter = int(np.count_nonzero(target[y[use], x[use]] == candidate))
    return inter/max(len(xx)+int(np.count_nonzero(target == candidate))-inter, 1)


def match_images(ref, cur, ref_image, cur_image):
    """Reference label -> target label using bidirectional image LK and shape.

    Nuclear-center prediction is only a proposal. Unique mutual matches require
    <=1.5px forward/backward error, <=8px nuclear-center error, translated cell
    IoU>=.5 and a .15 IoU margin over another candidate. Splits/merges are rejected.
    """
    a, b = centers(ref["nuclei"]), centers(cur["nuclei"])
    mapping = np.zeros(len(a)+1, np.int32)
    scores = np.zeros(len(a)+1, np.float32)
    fb_out = np.full(len(a)+1, np.inf, np.float32)
    if not len(a) or not len(b):
        return mapping, scores, fb_out
    options = dict(winSize=(41, 41), maxLevel=4,
                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, .01),
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    small = []
    for im in (ref_image, cur_image):
        x = cv2.resize(cv2.GaussianBlur(im.astype(np.float32), (0,0), 2), (200,200))
        small.append(x)
    corr = cv2.matchTemplate(small[1], small[0][25:175,25:175], cv2.TM_CCOEFF_NORMED)
    _, response, _, peak = cv2.minMaxLoc(corr)
    shift = np.asarray((np.array(peak)-25)*(ref_image.shape[1]/200), np.float32) if response >= .5 else np.zeros(2, np.float32)
    pred, ok, _ = cv2.calcOpticalFlowPyrLK(ref_image, cur_image, a.reshape(-1,1,2), (a+shift).reshape(-1,1,2).copy(), **options)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(cur_image, ref_image, pred, (pred-shift).copy(), **options)
    pred = pred[:, 0]; fb = np.linalg.norm(back[:, 0]-a, axis=1)
    valid = ok[:, 0].astype(bool) & reverse[:, 0].astype(bool) & (fb <= 1.5)
    fb_out[1:] = fb
    matrix = np.zeros((len(a), len(b)), np.float32)
    near = cKDTree(b).query_ball_point(pred, 8.)
    bounds = ndi.find_objects(ref["cells"])
    target_area = np.bincount(cur["cells"].ravel(), minlength=len(b)+1)
    for i in np.flatnonzero(valid):
        region = bounds[i]
        yy, xx = np.nonzero(ref["cells"][region] == i+1)
        shift = pred[i]-a[i]
        x = np.rint(xx+region[1].start+shift[0]).astype(int)
        y = np.rint(yy+region[0].start+shift[1]).astype(int)
        use = (x >= 0) & (x < cur["cells"].shape[1]) & (y >= 0) & (y < cur["cells"].shape[0])
        overlap = np.bincount(cur["cells"][y[use], x[use]], minlength=len(b)+1)
        for j in near[i]:
            inter = overlap[j+1]
            matrix[i, j] = inter/max(len(xx)+target_area[j+1]-inter, 1)
    best = matrix.argmax(1); reverse_best = matrix.argmax(0)
    for i, j in enumerate(best):
        score = float(matrix[i, j])
        row = np.sort(matrix[i]); col = np.sort(matrix[:, j])
        second = max(row[-2] if len(row)>1 else 0., col[-2] if len(col)>1 else 0.)
        if reverse_best[j] == i and score >= .5 and score-second >= .15:
            mapping[i+1] = j+1; scores[i+1] = score
    return mapping, scores, fb_out


def prepare(root, reuse=False):
    started = time.monotonic(); cv2.setNumThreads(4)
    out = root/"cell_correspondence"; out.mkdir(exist_ok=True)
    if (out/"segmentation.json").exists() and not reuse:
        raise FileExistsError("Image preparation already exists")
    cached_rows = None
    if reuse:
        import csv
        metadata = json.loads((out/"segmentation.json").read_text())
        for name, digest in metadata["output_sha256"].items():
            if dt.sha256(out/name) != digest: raise ValueError(f"Changed segmentation cache: {name}")
        cached_rows = list(csv.DictReader((out/"cell_quality.csv").open()))
    raw = cs.RawPlanes(INDEX)
    times = np.load(root/"selection.npz")["times"]
    np.testing.assert_allclose(times, [raw.index["frames"][i]["acquisition_seconds"] for i in range(64)], atol=1e-9, rtol=0)
    quality = []; frames = []; ref = prev = None; ref_im = prev_im = None; prev_direct = None
    for t in range(64):
        g, r = channels(raw, t)
        if reuse:
            seg = dict(np.load(out/f"segmentation_{t:03d}.npz"))
            seg["rows"] = [dict(row, cell_id=int(row["cell_id"])) for row in cached_rows if int(row["frame"])==t]
        else: seg = stable_segment(g, r)
        im = identity_image(g, r)
        if t == 0:
            ref = seg; ref_im = im
            direct = np.arange(len(seg["good"]), dtype=np.int32)
            lookup = direct.copy(); score = np.ones(len(direct)); fb = np.zeros(len(direct))
            confirmed = np.ones(len(direct), bool); confirmed[0] = False
        else:
            direct, score, fb = match_images(ref, seg, ref_im, im)
            adjacent, _, _ = match_images(prev, seg, prev_im, im)
            confirmed = (direct > 0) & (prev_direct > 0) & (adjacent[prev_direct] == direct)
            lookup = np.zeros(len(seg["good"]), np.int32)
            ids = np.flatnonzero(confirmed); lookup[direct[ids]] = ids
        seg["reference_id"] = lookup
        seg["reference_direct_match"] = direct
        seg["reference_match_confirmed"] = confirmed
        seg["reference_match_iou"] = score
        seg["reference_match_fb_px"] = fb
        fields = ["cells", "nuclei", "tissue", "membrane", "good", "image_good", "nuclear_good",
                  "cell_min_iou", "nuclear_min_iou", "fully_in_roi", "reference_id", "reference_direct_match",
                  "reference_match_confirmed", "reference_match_iou", "reference_match_fb_px"]
        dt.atomic_npz(out/f"segmentation_{t:03d}.npz", **{k:seg[k] for k in fields})
        for row in seg["rows"]:
            row.update(frame=t, reference_id=int(lookup[row["cell_id"]])); quality.append(row)
        frames.append(dict(frame=t, time_s=float(times[t]), candidates=int(seg["cells"].max()),
            stable=int(seg["good"].sum()), stable_whole_roi=int((seg["good"]&seg["fully_in_roi"]).sum()),
            confirmed_reference_cells=int((lookup>0).sum()),
            stable_confirmed_whole_roi=int(((lookup>0)&seg["good"]&seg["fully_in_roi"]).sum())))
        prev, prev_im, prev_direct = seg, im, direct
        if t%8 == 0 or t == 63: print(f"Image segmentation and identity: {t+1}/64, {time.monotonic()-started:.1f}s", flush=True)
    cc.write_csv(out/"cell_quality.csv", quality)
    inputs = [INDEX, root/"selection.npz", Path(__file__), Path(cs.__file__), Path(cc.__file__)]
    dt.atomic_json(out/"segmentation.json", dict(frames=frames, seconds=time.monotonic()-started,
        source=str(raw.source.resolve()), source_bytes=raw.source.stat().st_size,
        source_sha256=dt.sha256(raw.source), pixel_um=raw.pixel_um["X"], context_xywh=list(CONTEXT), roi_in_context=list(ROI),
        input_sha256={str(p.resolve()):dt.sha256(p) for p in inputs},
        output_sha256={p.name:dt.sha256(p) for p in [out/"cell_quality.csv", *sorted(out.glob("segmentation_*.npz"))]},
        method="Raw16 full-resolution nucleus-assisted membrane watershed in 800px source context; threshold +/-15% and half-resolution controls; cell IoU>=.8 and same nuclear seed correspondence. Denoised red-channel image-template correlation initializes direct-reference and adjacent-frame bidirectional LK, which must agree on a unique green-outline/nuclear-center match. No TAP inputs.",
        limits="Automatically accepted nuclear-seeded cell cross-section candidates, not expert ground truth or exhaustive cells. Nucleusless cross-sections may be missed/merged and remain unresolved. IDs without both direct-reference and adjacent-image agreement are unknown. No 3D volume or cell lineage inference."))
    print(json.dumps(dict(seconds=time.monotonic()-started, first=frames[0], last=frames[-1])))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--reuse-segmentation", action="store_true", help="Recheck image identities using verified saved masks")
    args=parser.parse_args()
    with threadpool_limits(limits=4): prepare(args.root, args.reuse_segmentation)
