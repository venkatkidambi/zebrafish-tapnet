"""Three-panel phase heatmap video from the native acquired-point analysis."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import cv2
import numpy as np
from matplotlib import colormaps
from threadpoolctl import threadpool_limits
import dense_track as dt
import render_mechanics_videos as mv
from check_full_tissue import load_condition
from analyze_neighbor_phase import ROOT


def render(root, replace=False):
    start = time.monotonic();out = root/"mechanics/neighbor_phase"
    destination = out/"neighbor_phase_heatmaps.mp4"
    if destination.exists() and not replace:
        raise FileExistsError("Use --replace to regenerate this phase video")
    summary = json.loads((out/"summary.json").read_text())
    for path, digest in summary["input_sha256"].items():
        assert dt.sha256(Path(path)) == digest, path
    for name, digest in summary["output_sha256"].items():
        assert dt.sha256(out/name) == digest, name
    selection = dict(np.load(root/"selection.npz"));a = dict(np.load(out/"phase_fields.npz"))
    tracked = load_condition(root, "dense", "acquired", "baseline", True)
    frames, tissue_bits, info = mv.cache_display(root, selection)
    cv2.setNumThreads(1)
    specs = [
        dict(key="local_lag", title="Motion phase vs neighboring points", unit="deg", values=np.degrees(a["r32_display_lag_rad"]),
             limits=(-180, 180), cmap="twilight_shifted", note="Positive: point peaks later | 90 deg = 0.5 s"),
        dict(key="agreement", title="Agreement with neighboring points", unit="score", values=a["r32_display_agreement"],
             limits=(-1, 1), cmap="coolwarm_r", note="+1 in phase | -1 anti-phase | 0 mixed / quadrature"),
        dict(key="global_lag", title="Motion phase vs crop reference", unit="deg", values=np.degrees(a["global_display_lag_rad"]),
             limits=(-180, 180), cmap="twilight_shifted", note="Reference: fixed-cohort mean motion; not actuator force")]
    for s in specs:
        s.update(mask=selection["reference_tissue"], radius=32, qualification=a["supported"])
        s["lut"] = np.uint8(colormaps[s["cmap"]](np.linspace(0, 1, 256))[:, :3][:, ::-1]*255)
    visible = tracked["visible"] & (tracked["model_edge_distance"] >= 16) & selection["reference_tissue"][:, None]
    yy, xx = np.mgrid[1:512:2, 1:512:2];grid = np.c_[xx.ravel(), yy.ravel()]
    stats = [];shape = (1536, mv.PANEL_H+86)
    partial = out/"neighbor_phase_heatmaps.partial.mp4"
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
        f"{shape[0]}x{shape[1]}", "-r", info["fps_fraction"], "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)], stdin=subprocess.PIPE)
    try:
        for k in range(379):
            lo, hi, fraction = mv.time_indices(k)
            seconds = (1-fraction)*selection["times"][lo]+fraction*selection["times"][hi]
            xy = mv.interpolate(tracked["tracks"], lo, hi, fraction)
            shown = visible[:, lo] & visible[:, hi]
            tissue = np.unpackbits(tissue_bits[k]).reshape(512, 512).astype(bool)
            canvas = np.zeros((shape[1], shape[0], 3), np.uint8)
            lookups = {}
            for j, s in enumerate(specs):
                pool = shown & np.isfinite(s["values"])
                key = np.packbits(pool).tobytes()
                if key not in lookups:
                    ids, near = mv.bounded_lookup(xy, pool, grid)
                    lookups[key] = (ids.reshape(256, 256), near.reshape(256, 256))
                index, near = lookups[key]
                panel, measure = mv.panel(frames[k], index, near, tissue, s["values"], s["mask"], s,
                                          summary["pixel_um"], xy, shown)
                # Point-motion neighborhoods are not affine-strain gauge fits.
                panel[590:614] = 0
                text = "Neighbors: within 6.76 um; at least 6; center excluded" if j < 2 else "Same signed displacement axis for every point"
                mv.draw_text(panel, text, (8, 607), .35)
                canvas[:mv.PANEL_H, j*512:(j+1)*512] = panel
                stats.append(dict(panel=s["key"], display_frame=k, time_s=float(seconds), acquired=(k%6 == 0), **measure))
            y = mv.PANEL_H
            mv.draw_text(canvas, f"0.5 Hz | time {seconds:.3f} s | 45% overlay | fixed full-record phases move with the tissue", (8, y+18), .45)
            mode = "Acquired image/positions" if k%6 == 0 else "Blended image; positions interpolated for display, not new observations"
            mv.draw_text(canvas, mode+" | fitted using 64 acquired observations", (8, y+39), .4)
            mv.draw_text(canvas, "Descriptive fits | grey dots: unavailable / incomplete phase-control support | no color: no nearby usable value", (8, y+59), .4)
            mv.draw_text(canvas, "Shared forcing can produce agreement. Phase differences do not establish a propagation delay or cell coupling.", (8, y+78), .4)
            encoder.stdin.write(canvas.tobytes())
            if k == 84:
                dt.write_image(out/"neighbor_phase_preview.png", canvas)
            if k%120 == 0:
                print(f"Phase video {k+1}/379; {time.monotonic()-start:.1f}s", flush=True)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Video encoding failed")
    finally:
        if encoder.poll() is None:
            encoder.kill();encoder.wait()
    video = dt.probe(partial)
    assert (video["width"], video["height"], video["frames"]) == (*shape, 379)
    assert abs(video["fps"]-info["fps"]) < 1e-8
    partial.replace(destination)
    with (out/"video_frame_statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
    source_paths = [Path(__file__), Path(mv.__file__), out/"summary.json", out/"phase_fields.npz", root/"context/0p5_hz.mkv"]
    outputs = [destination, out/"neighbor_phase_preview.png", out/"video_frame_statistics.csv"]
    dt.atomic_json(out/"video_manifest.json", dict(seconds=time.monotonic()-start, video=video, opacity=mv.OVERLAY_OPACITY,
        sample_distance_px=mv.MAX_SAMPLE_DISTANCE, panels=[{k:v for k,v in s.items() if k not in ("mask", "values", "lut", "qualification")} for s in specs],
        coverage={s["key"]:float(np.mean([r["tissue_coverage_fraction"] for r in stats if r["panel"] == s["key"]])) for s in specs},
        input_sha256={str(p.resolve()):dt.sha256(p) for p in source_paths}, output_sha256={p.name:dt.sha256(p) for p in outputs}))
    print(f"Phase video completed in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT);parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        render(args.root, args.replace)
