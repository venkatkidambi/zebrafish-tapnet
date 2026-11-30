"""Fixed cluster identities as colored tracked points on a solid black field."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
from scipy.spatial import cKDTree
import dense_track as dt
from check_full_tissue import load_condition
from cluster_native_motion import ROOT, LINK_UM


def cluster_colors(reference, labels, pixel):
    """Unique RGB triplets; choose contrasting colors for adjacent clusters."""
    count = int(labels.max())+1
    hsv = np.array([[h, s, v] for h in range(180) for s in (155, 205, 250) for v in (180, 215, 255)], np.uint8)
    palette = np.unique(cv2.cvtColor(hsv[:, None], cv2.COLOR_HSV2BGR)[:, 0], axis=0)
    if count > len(palette):
        raise ValueError("Insufficient unique display colors")
    lab = cv2.cvtColor(palette[:, None], cv2.COLOR_BGR2LAB)[:, 0].astype(float)
    neighbors = [set() for _ in range(count)]
    for i, j in cKDTree(reference).query_pairs(LINK_UM/pixel):
        a, b = int(labels[i]), int(labels[j])
        if a >= 0 and b >= 0 and a != b:
            neighbors[a].add(b);neighbors[b].add(a)
    choice = np.full(count, -1, int);available = np.ones(len(palette), bool)
    order = sorted(range(count), key=lambda k:(-len(neighbors[k]), k))
    for k in order:
        assigned = [choice[j] for j in neighbors[k] if choice[j] >= 0]
        if assigned:
            score = np.linalg.norm(lab[:, None]-lab[assigned][None], axis=-1).min(1)
        else:
            score = np.linalg.norm(lab[:, 1:]-128., axis=1)
        score[~available] = -np.inf
        choice[k] = int(score.argmax());available[choice[k]] = False
    return palette[choice]


def render(root, replace=False):
    start = time.monotonic();cv2.setNumThreads(2)
    out = root/"motion_clusters";destination = out/"tracked_full_tissue_clusters.mp4"
    if destination.exists() and not replace:
        raise FileExistsError("Use --replace to regenerate the cluster video")
    summary = json.loads((out/"summary.json").read_text())
    for path, digest in summary["input_sha256"].items():
        assert dt.sha256(Path(path)) == digest, path
    for name, digest in summary["output_sha256"].items():
        assert dt.sha256(out/name) == digest, name
    a = dict(np.load(out/"point_features_and_clusters.npz"));labels = a["cluster_id"]
    base = load_condition(root, "dense", "acquired", "baseline", True)
    original = json.loads((root/"coverage_summary.json").read_text());info = original["video"]
    assert dt.sha256(root/"tracked_full_tissue.mp4") == original["output_sha256"]["tracked_full_tissue.mp4"]
    palette = cluster_colors(a["reference_xy"], labels, summary["pixel_um"])
    colors = np.full((len(labels), 3), 100, np.uint8)
    colors[labels >= 0] = palette[labels[labels >= 0]]
    dt.atomic_npz(out/"cluster_colors.npz", cluster_bgr=palette, point_bgr=colors)
    with (out/"cluster_colors.csv").open("w", newline="") as handle:
        writer = csv.writer(handle);writer.writerow(["cluster_id", "red", "green", "blue"])
        for k, color in enumerate(palette):
            writer.writerow([k, *map(int, color[::-1])])
    visible = base["visible"] & (base["model_edge_distance"] >= 16)
    partial = out/"tracked_full_tissue_clusters.partial.mp4"
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "512x512",
        "-r", info["fps_fraction"], "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
        "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)], stdin=subprocess.PIPE)
    rows = []
    try:
        for k in range(379):
            xy, shown = dt.interpolate_tracks(base["tracks"], visible, k, 6)
            shown = shown & ((xy >= 0) & (xy < 512)).all(1)
            frame = np.zeros((512, 512, 3), np.uint8)
            dt.draw_points(frame, xy, shown, colors, 1)
            encoder.stdin.write(frame.tobytes())
            seconds = np.interp(k/6, np.arange(64), a["times"])
            rows.append(dict(display_frame=k, time_s=float(seconds), acquired=(k%6 == 0), shown_points=int(shown.sum()),
                colored_points=int((shown & (labels >= 0)).sum()), gray_points=int((shown & (labels < 0)).sum())))
            if k in (0, 84, 378):
                dt.write_image(out/f"clusters_preview_{k:04d}.png", frame)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Cluster video encoding failed")
    finally:
        if encoder.poll() is None:
            encoder.kill();encoder.wait()
    checked = dt.probe(partial)
    assert (checked["width"], checked["height"], checked["frames"]) == (512, 512, 379)
    assert checked["fps_fraction"] == info["fps_fraction"]
    partial.replace(destination)
    with (out/"video_frame_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    original_counts = json.loads((root/"tracked_full_tissue_points_only.json").read_text())["displayed_counts"]
    assert [r["shown_points"] for r in rows] == original_counts
    inputs = [Path(__file__), Path(dt.__file__), Path("scripts/check_full_tissue.py"), out/"summary.json",
        out/"point_features_and_clusters.npz", root/"tracked_full_tissue_points_only.json"]
    outputs = [destination, out/"cluster_colors.npz", out/"cluster_colors.csv", out/"video_frame_counts.csv",
               *[out/f"clusters_preview_{k:04d}.png" for k in (0, 84, 378)]]
    manifest = dict(seconds=time.monotonic()-start, video=checked, original_display_counts_match_all379=True,
        unique_cluster_colors=len(palette), gray_points="Unreliable/unstable features, exterior allowance points, or groups with fewer than4 points. Gray is not a shared cluster.",
        semantics="Fixed whole-record cluster labels advected by existing trajectories. Same 379-frame playback and point visibility as the points-only source; 64 acquired observations, display interpolation between them. Solid black512x512, no image, footer, trails, filled regions or invented points. Each cluster has a distinct saved RGB triplet; neighboring colors are chosen for contrast.",
        input_sha256={str(p.resolve()):dt.sha256(p) for p in inputs}, output_sha256={p.name:dt.sha256(p) for p in outputs})
    dt.atomic_json(out/"video_manifest.json", manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("input_sha256", "output_sha256")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--replace", action="store_true");args = parser.parse_args();render(args.root, args.replace)
