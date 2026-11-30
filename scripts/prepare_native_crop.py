"""Locate the user's marked area and verify a lossless native-pixel CZI crop."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/zebrafish-cache")
import cv2
import numpy as np
from scipy.spatial import cKDTree
import cell_segmentation as cs
import dense_track as dt


def display_luts(xml):
    out = []
    for channel in ET.fromstring(xml).findall(".//DisplaySetting/Channels/Channel"):
        lo, hi = float(channel.findtext("Low"))*65535, float(channel.findtext("High"))*65535
        gamma = float(channel.findtext("Gamma"))
        color = channel.findtext("Color")
        rgb = np.array([int(color[k:k+2], 16) for k in [1,3,5]])
        level = np.clip((np.arange(65536)-lo)/(hi-lo), 0, 1)**(1/gamma)
        out.append(np.floor(level[:, None]*rgb+.5).astype(np.uint8))
    return out


def raw_rgb(raw, frame, rect, luts):
    x, y, w, h = rect
    value = np.zeros((h, w, 3), np.uint16)
    for c, lut in enumerate(luts):
        value += lut[raw.plane(frame, c)[y:y+h, x:x+w]].astype(np.uint16)
    return np.minimum(value, 255).astype(np.uint8)


def marked_rectangle(screen):
    orange = (screen[:, :, 2] > 220) & (screen[:, :, 1] < 130) & (screen[:, :, 0] < 70)
    rows = np.flatnonzero(orange.sum(1) > 300)
    cols = np.flatnonzero(orange.sum(0) > 300)
    def centers(indices):
        groups = np.split(indices, np.flatnonzero(np.diff(indices)>1)+1)
        if len(groups) != 2 or any(len(g) < 2 for g in groups):
            raise ValueError("Cannot unambiguously identify the marked rectangular outline")
        return [float(g.mean()) for g in groups]
    left, right = centers(cols); top, bottom = centers(rows)
    return np.array([left, top, right, bottom]), orange


def run(args):
    cv2.setNumThreads(4); start = time.monotonic()
    root = args.output
    if root.exists():
        raise FileExistsError("Choose a fresh crop output directory")
    screen = cv2.imread(str(args.screenshot)) if args.screenshot.exists() else None
    saved_registration = json.loads(args.registration.read_text())
    if screen is not None:
        if screen.shape != (832, 834, 3):
            raise ValueError("Display-geometry verification is specific to the supplied screenshot")
        rectangle, orange = marked_rectangle(screen)
    else:
        rectangle = np.array(saved_registration["rectangle_pixel_centers"])
    # The screenshot has a one-pixel player border and a square 832px image.
    source_video = Path("output/frequency_split/0p5_hz.mp4")
    if dt.sha256(source_video) != saved_registration["video_sha256"]:
        raise ValueError("Video changed since screenshot registration")
    cap = cv2.VideoCapture(str(source_video)); matches = []; last = None
    if screen is not None:
        support = screen[1:721, 1:833, 1] > 40
        support &= cv2.dilate(orange.astype(np.uint8), np.ones((9,9), np.uint8))[1:721,1:833] == 0
        a = screen[1:721,1:833,1].astype(float)[support]
    for k in range(379):
        ok, frame = cap.read(); assert ok
        if screen is not None and (k % 6 == 0 or k >= 355):
            b = cv2.resize(frame, (832,832), interpolation=cv2.INTER_AREA)[:720,:,1].astype(float)[support]
            matches.append((float(np.corrcoef(a,b)[0,1]), k))
        last = frame
    assert not cap.read()[0]; cap.release()
    score, best = max(matches) if matches else (saved_registration["green_correlation"],saved_registration["matched_video_frame"])
    if best != 378 or score < .99:
        raise ValueError("Screenshot did not match the expected 0.5Hz endpoint and display geometry")
    # Screenshot integer pixel centers -> source raster coordinates.
    mapped = (rectangle-.5)*(1920/832)
    center = (mapped[:2]+mapped[2:])/2
    origin = np.rint(center-256).astype(int)
    crop = [*origin.tolist(), 512,512]
    context = [*(origin-16).tolist(), 544,544]
    if min(context[:2]) < 0 or np.any(np.array(context[:2])+544 > 1920):
        raise ValueError("Crop lacks source context")
    root.mkdir(parents=True)
    segment = root/"segment.csv"
    segment.write_text("label,start_frame,end_frame_exclusive,nominal_hz\n0p5_hz,0,64,0.5\n")
    raw = cs.RawPlanes("output/cell_correspondence/0p5_hz/plane_index.json")
    command = ["build/czi-video", str(raw.source), str(root/"context"), "--segments", str(segment),
               "--crop", ",".join(map(str,context)), "--fps", "acquisition", "--factor", "6",
               "--encoder", "ffv1", "--threads", "4"]
    subprocess.run(command, check=True)
    context_video = root/"context/0p5_hz.mkv"
    luts = display_luts(raw.index["metadata_xml"])
    cap = cv2.VideoCapture(str(context_video)); checks = 0
    left = raw_rgb(raw, 0, context, luts)
    for k in range(379):
        i, blend = divmod(k,6)
        if blend == 0:
            left = raw_rgb(raw, i, context, luts)
            right = raw_rgb(raw, min(i+1,63), context, luts)
            expected = left
        else:
            wb = (blend*65536+3)//6
            expected = ((left.astype(np.uint32)*(65536-wb)+right.astype(np.uint32)*wb+32768)>>16).astype(np.uint8)
        ok, bgr = cap.read(); assert ok
        np.testing.assert_array_equal(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),expected)
        checks += 1
    assert not cap.read()[0];cap.release()
    # A 4px lattice includes the old 8px lattice. Preserve exact legacy joins.
    with np.load("output/tracking/0p5_hz/tracks.npz") as old:
        oq, old_tracks = old["query_xy"], old["tracks"]
        obs, times = old["is_original_observation"], old["acquisition_time_seconds"]
        yy, xx = np.mgrid[4:1920:4,4:1920:4]
        q = np.c_[xx.ravel()+.5, yy.ravel()+.5].astype(np.float32)
        inside = ((q-origin >= 96) & (q-origin < 416)).all(1)
        q = q[inside]
        tissue = cv2.imread("output/tracking/0p5_hz/seed_mask.png",cv2.IMREAD_GRAYSCALE) > 0
        q = q[tissue[(q[:,1]-.5).astype(int),(q[:,0]-.5).astype(int)]]
        dist, nearest = cKDTree(oq).query(q)
        displacement = old_tracks[nearest]-oq[nearest,None]
        predicted = q[:,None]+displacement-origin
        keep = ((predicted.min(1) >= 80) & (predicted.max(1) < 432)).all(1)
        keep &= old["visible"][nearest][:,obs].mean(1) >= .9
        q, nearest, dist, predicted = q[keep],nearest[keep],dist[keep],predicted[keep]
        if len(q)<256:
            raise ValueError("Insufficient central tissue support")
        legacy = np.where(dist<1e-6,nearest,-1)
        # Spatial stratification, balanced over the four 4px/8px lattice phases.
        phase = ((q[:,0]-.5).astype(int)%8//4)+2*((q[:,1]-.5).astype(int)%8//4)
        audit_ids = []
        for p in range(4):
            ids = np.flatnonzero(phase == p)
            if len(ids)<64:raise ValueError("Insufficient lattice-phase support")
            audit_ids.extend(ids[np.linspace(0,len(ids)-1,64,dtype=int)])
        audit_ids = np.sort(audit_ids)
        dt.atomic_npz(root/"selection.npz", point_id=((q[:,1]-.5).astype(np.int64)*1920+(q[:,0]-.5).astype(np.int64)),
            query_xy_global=q, query_xy=q-origin.astype(np.float32), legacy_point_id=legacy,
            audit_index=audit_ids, audit_lattice_phase=phase[audit_ids],
            acquisition_time_seconds=times, is_original_observation=obs,
            previous_envelope_min=predicted.min(1), previous_envelope_max=predicted.max(1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    first_rgb = raw_rgb(raw,0,crop,luts);last_rgb=raw_rgb(raw,63,crop,luts)
    fig, axs=plt.subplots(1,3,figsize=(15,5),layout="constrained")
    axs[0].imshow(cv2.cvtColor(last,cv2.COLOR_BGR2RGB))
    axs[0].add_patch(Rectangle(mapped[:2],*(mapped[2:]-mapped[:2]),fill=False,color="orangered",lw=1.5,label="User outline"))
    axs[0].add_patch(Rectangle(origin,512,512,fill=False,color="cyan",lw=2,label="Native 512px crop"))
    axs[0].legend(fontsize=8);axs[0].set_title("Original field: screenshot endpoint")
    for ax,im,title in zip(axs[1:],[first_rgb,last_rgb],["Crop: first acquired frame","Crop: last acquired frame"]):
        ax.imshow(im,extent=(0,512,512,0));ax.set_title(title);ax.set(xlim=(0,512),ylim=(512,0))
    axs[1].scatter(*(q-origin).T,s=1,c="cyan",alpha=.4)
    for ax in axs:ax.set_xlabel("Source/crop pixels");ax.set_ylabel("Source/crop pixels")
    fig.savefig(root/"crop_location.png",dpi=150);plt.close(fig)
    paths=[args.registration,source_video,raw.source,Path("output/cell_correspondence/0p5_hz/plane_index.json"),
        Path("output/tracking/0p5_hz/tracks.npz"),Path("output/tracking/0p5_hz/seed_mask.png"),
        Path("src/main.cpp"),Path("build/czi-video"),Path(__file__)]
    if args.screenshot.exists():paths.append(args.screenshot)
    metadata=dict(crop_xywh=crop,context_xywh=context,source_shape=[1920,1920],
        screenshot_rectangle_pixel_centers=rectangle.tolist(),screenshot_rectangle_source_raster=mapped.tolist(),
        screenshot_display_origin=[1,1],screenshot_display_width=832,screenshot_best_video_frame=best,
        screenshot_green_correlation=score,screen_mapping="Source raster = (screenshot integer pixel index - 0.5)*1920/832; fixed player border, checked against acquired frames and last 24 video frames. Rectangle is an approximate anatomical selection, not a segmentation.",
        screenshot_registration_source="fresh image comparison" if screen is not None else "Recorded successful comparison from earlier in this session; screenshot file subsequently unavailable",
        command=command,lossless_verified_frames=checks,acquired_frames=64,input_frames=379,
        seed_points=len(q),audit_points=len(audit_ids),spacing_source_px=4,
        seed_method="Original image-only tissue mask; globally fixed 4px lattice containing the legacy 8px lattice. Initial 96px border exclusion; conservative previous-track envelope >=80px inside crop throughout the clip; nearest old-track coverage >=90%. Prior predictions are only a provisional border/quality guard, not material-point truth. Audit contains 64 points in each of four lattice phases.",
        pixel_um=raw.pixel_um,seconds=time.monotonic()-start,
        input_sha256={str(p.resolve()):dt.sha256(p) for p in paths},
        output_sha256={p.name:dt.sha256(p) for p in [context_video,root/"selection.npz",root/"crop_location.png"]})
    dt.atomic_json(root/"preparation.json",metadata)
    print(json.dumps({k:v for k,v in metadata.items() if k not in ("input_sha256","output_sha256","command","seed_method","screen_mapping")},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot",type=Path,default=Path("/Users/venkatanathankidambi/Desktop/Screenshot 2026-11-30 at 11.34.21\u202fAM.png"))
    parser.add_argument("--output",type=Path,default=Path("output/native_crop/0p5_hz_marked"))
    parser.add_argument("--registration",type=Path,default=Path("config/native_crop_marked_region.json"))
    run(parser.parse_args())
