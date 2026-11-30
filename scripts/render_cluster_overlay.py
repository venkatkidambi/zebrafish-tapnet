"""Overlay the saved cluster colors on the original native zebrafish frames."""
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
    out = root/"motion_clusters"
    destination = out/"tracked_full_tissue_clusters_on_tissue.mp4"
    if destination.exists() and not replace:
        raise FileExistsError("Use --replace to regenerate the tissue-background version")
    analysis = json.loads((out/"summary.json").read_text())
    black = json.loads((out/"video_manifest.json").read_text())
    for record in (analysis, black):
        for path, digest in record["input_sha256"].items():
            assert dt.sha256(Path(path)) == digest, path
        for name, digest in record["output_sha256"].items():
            assert dt.sha256(out/name) == digest, name
    prep = json.loads((root/"preparation.json").read_text())
    source = root/"context/0p5_hz.mkv"
    assert dt.sha256(source) == prep["output_sha256"][source.name]
    features = dict(np.load(out/"point_features_and_clusters.npz"))
    colors = np.load(out/"cluster_colors.npz")["point_bgr"]
    labels = features["cluster_id"]
    tracks = load_condition(root, "dense", "acquired", "baseline", True)
    np.testing.assert_array_equal(tracks["selection_index"], np.arange(len(labels)))
    with (out/"video_frame_counts.csv").open() as handle:
        expected = list(csv.DictReader(handle))
    info = black["video"]
    x = prep["roi_xywh"][0]-prep["context_xywh"][0]
    y = prep["roi_xywh"][1]-prep["context_xywh"][1]
    width, height = prep["roi_xywh"][2:]
    assert (width, height, info["frames"]) == (512, 512, 379)
    visible = tracks["visible"] & (tracks["model_edge_distance"] >= 16)
    cap = cv2.VideoCapture(str(source))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == info["frames"]
    assert abs(cap.get(cv2.CAP_PROP_FPS)-info["fps"]) < 1e-7
    partial = out/"tracked_full_tissue_clusters_on_tissue.partial.mp4"
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "512x512", "-r", info["fps_fraction"], "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "16", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(partial)], stdin=subprocess.PIPE)
    preview = out/"clusters_on_tissue_preview.png"
    try:
        for k in range(info["frames"]):
            ok, source_frame = cap.read();assert ok
            frame = source_frame[y:y+height, x:x+width].copy()
            assert frame.shape == (512, 512, 3)
            xy, shown = dt.interpolate_tracks(tracks["tracks"], visible, k, 6)
            # Acquired-frame visibility is a view; never mutate the source
            # mask while cropping, since context points can enter later.
            shown = shown & ((xy >= 0) & (xy < 512)).all(1)
            assert int(shown.sum()) == int(expected[k]["shown_points"]), k
            assert int((shown & (labels >= 0)).sum()) == int(expected[k]["colored_points"])
            assert int((shown & (labels < 0)).sum()) == int(expected[k]["gray_points"])
            dt.draw_points(frame, xy, shown, colors, 1)
            encoder.stdin.write(frame.tobytes())
            if k == 84:
                dt.write_image(preview, frame)
            if k%120 == 0:
                print(f"Tissue cluster overlay {k+1}/379; {time.monotonic()-start:.1f}s", flush=True)
        assert not cap.read()[0]
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Tissue-overlay encoding failed")
    finally:
        cap.release()
        if encoder.poll() is None:
            encoder.kill();encoder.wait()
    checked = dt.probe(partial)
    assert checked == info
    cap = cv2.VideoCapture(str(partial));cap.set(cv2.CAP_PROP_POS_FRAMES, 378)
    ok, last = cap.read();assert ok and last.shape == (512, 512, 3)
    assert not cap.read()[0];cap.release()
    partial.replace(destination)
    # Independently check a complete acquired-frame preview against original
    # image pixels and saved point IDs/colors, without the rendering helper.
    cap = cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES, 84)
    ok, image = cap.read();assert ok;cap.release()
    truth = image[y:y+height, x:x+width].copy();xy = tracks["tracks"][:, 14]
    shown = tracks["visible"][:, 14] & (tracks["model_edge_distance"][:, 14] >= 16)
    shown &= ((xy >= 0) & (xy < 512)).all(1)
    for i in np.flatnonzero(shown):
        center = tuple(np.rint(xy[i]-.5).astype(int))
        cv2.circle(truth, center, 2, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(truth, center, 1, tuple(map(int, colors[i])), -1, cv2.LINE_AA)
    np.testing.assert_array_equal(cv2.imread(str(preview)), truth)
    for name, digest in black["output_sha256"].items():
        assert dt.sha256(out/name) == digest, name
    sources = [Path(__file__), Path(dt.__file__), Path("scripts/check_full_tissue.py"), root/"preparation.json", source,
        out/"summary.json", out/"video_manifest.json", out/"point_features_and_clusters.npz", out/"cluster_colors.npz", out/"video_frame_counts.csv"]
    manifest = dict(seconds=time.monotonic()-start, video=checked, crop_in_context_xywh=[x, y, width, height],
        all379_point_counts_match_black_version=True, saved_colors_and_labels_reused=True,
        exact_preview_pixels_checked=512*512, final_frame_decoded=True, black_version_outputs_unchanged=True,
        semantics="Original C++ native zebrafish background plus the same fixed cluster labels/colors, gray unassigned points, radius and visibility as the black-background cluster movie. 64 acquired observations; matching original blends and point display interpolation between them. No clustering/tracking rerun, opacity changes, heatmap, footer or new measurements.",
        input_sha256={str(p.resolve()):dt.sha256(p) for p in sources},
        output_sha256={p.name:dt.sha256(p) for p in (destination, preview)})
    dt.atomic_json(out/"tissue_overlay_manifest.json", manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("input_sha256", "output_sha256", "semantics")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--replace", action="store_true");args = parser.parse_args();render(args.root, args.replace)
