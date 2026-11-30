"""Render the existing full-tissue point overlay on black, without image or text."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
import dense_track as dt
from check_full_tissue import load_condition

ROOT = Path("output/native_crop/0p5_hz_full_tissue")


def render(root, replace=False):
    start = time.monotonic();cv2.setNumThreads(2)
    source = root/"tracked_full_tissue.mp4"
    destination = root/"tracked_full_tissue_points_only.mp4"
    if destination.exists() and not replace:
        raise FileExistsError("Use --replace to regenerate the points-only video")
    original = json.loads((root/"coverage_summary.json").read_text())
    assert dt.sha256(source) == original["output_sha256"][source.name]
    selection = dict(np.load(root/"selection.npz"))
    tracks = load_condition(root, "dense", "acquired", "baseline", True)
    np.testing.assert_array_equal(tracks["selection_index"], np.arange(len(selection["point_id"])))
    saved = [root/"selection.npz", *[root/f"dense/acquired/baseline_tile{k}.npz" for k in range(4)]]
    for path in saved:
        assert dt.sha256(path) == original["input_sha256"][str(path.resolve())], path
    counts_path = root/"coverage_by_acquired_frame.csv"
    assert dt.sha256(counts_path) == original["output_sha256"][counts_path.name]
    with counts_path.open() as handle:
        acquired_counts = {int(row["acquired_frame"]):int(row["shown_points"]) for row in csv.DictReader(handle)}
    info = original["video"]
    assert info["frames"] == 379 and tracks["tracks"].shape[1] == 64
    visible = tracks["visible"] & (tracks["model_edge_distance"] >= 16)
    colors = dt.colors_for(selection["query_xy"], 512, 512)
    partial = destination.with_suffix(".partial.mp4")
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "512x512", "-r", info["fps_fraction"], "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "16", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(partial)], stdin=subprocess.PIPE)
    counts = [];preview = root/"tracked_full_tissue_points_only_preview.png"
    try:
        for k in range(info["frames"]):
            xy, shown = dt.interpolate_tracks(tracks["tracks"], visible, k, 6)
            shown = shown & ((xy >= 0) & (xy < 512)).all(1)
            counts.append(int(shown.sum()))
            if k%6 == 0:
                assert counts[-1] == acquired_counts[k//6], f"Point count changed at acquired frame {k//6}"
            frame = np.zeros((512, 512, 3), np.uint8)
            dt.draw_points(frame, xy, shown, colors, 1)
            encoder.stdin.write(frame.tobytes())
            if k == 84:
                dt.write_image(preview, frame)
            if k%120 == 0:
                print(f"Points-only frame {k+1}/379; {time.monotonic()-start:.1f}s", flush=True)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Video encoding failed")
        video = dt.probe(partial)
        assert (video["width"], video["height"], video["frames"]) == (512, 512, 379)
        assert video["fps_fraction"] == info["fps_fraction"]
        cap = cv2.VideoCapture(str(partial));cap.set(cv2.CAP_PROP_POS_FRAMES, 378)
        ok, last = cap.read();assert ok and last.shape == (512, 512, 3)
        assert not cap.read()[0];cap.release()
        partial.replace(destination)
    finally:
        if encoder.poll() is None:
            encoder.kill();encoder.wait()
    assert dt.sha256(source) == original["output_sha256"][source.name]
    sources = [Path(__file__), Path(dt.__file__), Path("scripts/check_full_tissue.py"),
               root/"coverage_summary.json", counts_path, source, *saved]
    manifest = dict(seconds=time.monotonic()-start, video=video, background_rgb=[0, 0, 0],
        point_radius_px=1, displayed_counts=counts, displayed_points_range=[min(counts), max(counts)],
        original_video_unchanged=True, all_64_acquired_point_counts_match_original=True,
        final_frame_decoded=True, tracking_rerun=False,
        semantics="Same point identities, original position-dependent colors, point radius, visibility/confidence and >=16px model-edge gates as tracked_full_tissue.mp4. Same 379-frame timing; 64 acquired positions plus linear display interpolation requiring both endpoints. The 512x512 native field is drawn on black without microscopy, heatmaps, trails, legends or footer. No new trajectories or gap filling. Source microscopy frames are not decoded or reprocessed.",
        input_sha256={str(p.resolve()):dt.sha256(p) for p in sources},
        output_sha256={p.name:dt.sha256(p) for p in (destination, preview)})
    dt.atomic_json(root/"tracked_full_tissue_points_only.json", manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("displayed_counts", "input_sha256", "output_sha256", "semantics")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT);parser.add_argument("--replace", action="store_true")
    args = parser.parse_args();render(args.root, args.replace)
