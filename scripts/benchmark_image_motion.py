"""Independent image-motion comparator on original acquired green CZI planes.

Pyramidal Lucas-Kanade is an image-based consistency check, not biological
ground truth. No TAP prediction enters its initialization or quality gates.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import cell_segmentation as cs
import dense_track as dt


def lk_pair(first, current, query_xy, window):
    # TAP raster centers are half-integers; OpenCV centers use integer indices.
    start = np.ascontiguousarray(query_xy-.5, np.float32).reshape(-1, 1, 2)
    settings = dict(winSize=(window, window), maxLevel=4,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .001),
                    minEigThreshold=1e-4)
    forward, status, _ = cv2.calcOpticalFlowPyrLK(first, current, start, None, **settings)
    backward, reverse_status, _ = cv2.calcOpticalFlowPyrLK(current, first, forward, None, **settings)
    fb = np.linalg.norm(backward[:, 0]-start[:, 0], axis=1)
    good = (status[:, 0] == 1) & (reverse_status[:, 0] == 1) & np.isfinite(forward[:, 0]).all(1)
    good &= ((forward[:, 0] >= window) & (forward[:, 0] < np.array(first.shape[::-1])-window)).all(1)
    return forward[:, 0]+.5, good, fb


def patches(image, xy, width=31):
    return np.stack([cv2.getRectSubPix(image, (width, width), tuple(p-.5)).astype(np.float32).ravel() for p in xy])


def normalized_correlation(a, b):
    a = a-a.mean(-1, keepdims=True); b = b-b.mean(-1, keepdims=True)
    return (a*b).sum(-1)/np.maximum(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1), 1e-12)


def run(root, index):
    started = time.monotonic(); cv2.setNumThreads(2)
    if (root/"image_motion.npz").exists():
        raise FileExistsError("Independent image comparison already exists; choose a fresh output directory")
    root.mkdir(parents=True, exist_ok=True)
    raw = cs.RawPlanes(index)
    selection_path = Path("output/tracking_bias/0p5_hz/selection.npz")
    selection = dict(np.load(selection_path)); xy = selection["query_xy"]
    times = selection["acquisition_time_seconds"][selection["is_original_observation"]]
    np.testing.assert_allclose(times, [raw.index["frames"][k]["acquisition_seconds"] for k in range(64)], atol=1e-9, rtol=0)
    hashes = {str(p.resolve()):dt.sha256(p) for p in [raw.source, index, selection_path, Path(__file__), Path(cs.__file__)]}
    lo, hi = np.percentile(raw.plane(0, 0)[::4, ::4], [1, 99.8])
    lut = np.uint8(np.clip((np.arange(65536)-lo)*255/max(float(hi-lo), 1), 0, 255))
    first = lut[raw.plane(0, 0)]
    reference_patches = patches(first, xy)
    texture = reference_patches.std(1)
    coords = np.empty((2, len(xy), 64, 2), np.float32)
    status = np.empty((2, len(xy), 64), bool)
    fb = np.empty((2, len(xy), 64), np.float32)
    ncc = np.empty((len(xy), 64), np.float32)
    for k in range(64):
        frame = lut[raw.plane(k, 0)]
        for j, window in enumerate([31, 51]):
            coords[j, :, k], status[j, :, k], fb[j, :, k] = lk_pair(first, frame, xy, window)
        ncc[:, k] = normalized_correlation(reference_patches, patches(frame, coords[0, :, k]))
        if k % 16 == 0 or k == 63:
            print(f"Raw image motion {k+1}/64; {time.monotonic()-started:.1f}s", flush=True)
    agreement = np.linalg.norm(coords[0]-coords[1], axis=-1)
    good = status.all(0) & (fb.max(0) < .75) & (agreement < 1.5) & (ncc >= .85) & (texture[:, None] >= 4)
    # Known integer image translation verifies raster conventions independently.
    shift = np.array([13, -7], np.float32)
    moved = cv2.warpAffine(first, np.array([[1, 0, shift[0]], [0, 1, shift[1]]], np.float32),
                           first.shape[::-1], flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    result, valid, back = lk_pair(first, moved, xy, 31)
    error = np.linalg.norm(result-(xy+shift), axis=1)
    gate = valid & (back < .75) & (texture >= 4)
    if gate.sum() < 20 or np.median(error[gate]) >= .1:
        raise RuntimeError("Independent image-motion translation check failed")
    dt.atomic_npz(root/"image_motion.npz", point_id=selection["point_id"], tracks=coords,
        status=status, forward_backward_px=fb, ncc=ncc, texture_std=texture,
        between_windows_px=agreement, good=good, acquisition_time_seconds=times,
        synthetic_translation_error_px=error, synthetic_translation_gate=gate)
    report = dict(input_sha256=hashes, channel="green / membranes", raw_source_px=True,
        normalization_percentiles=[1, 99.8], normalization_sample_stride=4,
        normalization_levels=[float(lo), float(hi)], windows=[31, 51], max_level=4,
        method="Direct first-acquired-frame to each acquired frame using full-resolution raw green images. Original queries only, converted from half-pixel raster centers to OpenCV centers. Independent of TAP predictions. Fixed first-frame intensity LUT. Both windows and both directions must succeed; maximum forward/backward error <0.75px, windows agree <1.5px, 31px reference/target patch NCC >=0.85, reference patch SD >=4 uint8 levels.",
        interpretation="Image-based comparator, not material-point ground truth. Local translation/brightness assumptions can fail; neighboring windows can cross cell boundaries. Two windows and forward/backward checks share information. Quality gates depend only on images and this method, never on agreement with TAP.",
        accepted_point_frames=int(good.sum()), accepted_fraction=float(good.mean()),
        accepted_noninitial_fraction=float(good[:, 1:].mean()),
        points_accepted_at_least_90_percent=int((good.mean(1) >= .9).sum()),
        translation_check=dict(points=int(gate.sum()), shift_source_px=shift.tolist(), median_error_px=float(np.median(error[gate])), p95_error_px=float(np.percentile(error[gate], 95))),
        seconds=time.monotonic()-started, output_sha256=dt.sha256(root/"image_motion.npz"),
        reference="https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html")
    dt.atomic_json(root/"image_motion.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("input_sha256", "method", "interpretation")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/tracking_corrections/0p5_hz"))
    parser.add_argument("--index", type=Path, default=Path("output/cell_correspondence/0p5_hz/plane_index.json"))
    args = parser.parse_args()
    run(args.output, args.index)
