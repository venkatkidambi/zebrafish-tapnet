"""Independent PCA, hard diameter, motion compatibility, connectivity and video checks."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import dense_track as dt
from check_full_tissue import load_condition
from cluster_native_motion import ROOT


def verify(root):
    out = root/"motion_clusters"
    summaries = [json.loads((out/name).read_text()) for name in ("summary.json", "video_manifest.json", "presentation.json")]
    for record in summaries:
        for path, digest in record["input_sha256"].items():
            assert dt.sha256(Path(path)) == digest, path
        for name, digest in record["output_sha256"].items():
            assert dt.sha256(out/name) == digest, name
    summary, movie = summaries[:2]
    a = dict(np.load(out/"point_features_and_clusters.npz"));labels = a["cluster_id"]
    d = load_condition(root, "dense", "acquired", "baseline", True)
    visible = d["visible"] & (d["model_edge_distance"] >= 16)
    pixel = summary["pixel_um"];parameters = summary["parameters"]
    # SVD of actual accepted coordinates independently checks covariance PCA.
    ids = np.flatnonzero(np.isfinite(a["axis"]).all(1))
    samples = ids[np.linspace(0, len(ids)-1, 100, dtype=int)]
    for i in samples:
        p = d["tracks"][i, a["weights"][i] > 0]
        _, singular, vectors = np.linalg.svd(p-p.mean(0), full_matrices=False)
        np.testing.assert_allclose(abs(vectors[0] @ a["axis"][i]), 1, atol=1e-12)
        np.testing.assert_allclose(singular[0]**2/np.sum(singular**2), a["pca_fraction"][i], atol=1e-12)
    assert np.all(a["stable"][labels >= 0])
    assert np.all(a["pca_fraction"][labels >= 0] >= .85)
    assert np.all(a["valid_fraction"][labels >= 0] >= .9)
    cluster_ids = np.unique(labels[labels >= 0]);pairs_checked = 0;max_distance = 0.
    for cluster in cluster_ids:
        ii = np.flatnonzero(labels == cluster);size = len(ii)
        assert size >= parameters["minimum_points"]
        i, j = np.triu_indices(size, 1);left, right = ii[i], ii[j]
        initial = np.linalg.norm(a["reference_xy"][left]-a["reference_xy"][right], axis=1)*pixel
        assert initial.max() <= parameters["maximum_diameter_um"]+1e-9
        graph = np.zeros((size, size), bool)
        graph[i, j] = graph[j, i] = initial <= parameters["local_link_um"]+1e-12
        assert connected_components(csr_matrix(graph), directed=False, return_labels=False) == 1
        common = visible[left] & visible[right]
        assert np.all(common.mean(1) >= .8)
        separation = np.linalg.norm(d["tracks"][left]-d["tracks"][right], axis=-1)*pixel
        assert separation[common].max() <= parameters["maximum_diameter_um"]+1e-9
        max_distance = max(max_distance, float(separation[common].max()), float(initial.max()))
        dot = np.sum(a["axis"][left]*a["axis"][right], axis=1)
        angle = np.degrees(np.arccos(np.clip(np.abs(dot), 0, 1)))
        assert np.all(angle <= parameters["maximum_axis_difference_deg"]+1e-9)
        # The complex displacement vector is invariant to PCA/score sign flips.
        z = a["beta"][:, 2]+1j*a["beta"][:, 3]
        harmonic = z[:, None]*a["axis"]
        pair_phase = np.degrees(np.abs(np.angle(np.sum(harmonic[left]*np.conj(harmonic[right]), axis=1))))
        assert np.all(pair_phase <= parameters["maximum_phase_difference_deg"]+1e-9)
        pairs_checked += len(left)
    colors = dict(np.load(out/"cluster_colors.npz"))
    assert len(np.unique(colors["cluster_bgr"], axis=0)) == len(cluster_ids)
    np.testing.assert_array_equal(colors["point_bgr"][labels >= 0], colors["cluster_bgr"][labels[labels >= 0]])
    assert np.all(colors["point_bgr"][labels < 0] == 100)
    # Reconstruct preview frames from saved point identities without renderer helpers.
    preview_pixels = 0
    for k in (0, 84, 378):
        t = k//6;xy = d["tracks"][:, t]
        shown = visible[:, t] & ((xy >= 0) & (xy < 512)).all(1)
        expected = np.zeros((512, 512, 3), np.uint8)
        for i in np.flatnonzero(shown):
            center = tuple(np.rint(xy[i]-.5).astype(int))
            cv2.circle(expected, center, 2, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(expected, center, 1, tuple(map(int, colors["point_bgr"][i])), -1, cv2.LINE_AA)
        np.testing.assert_array_equal(cv2.imread(str(out/f"clusters_preview_{k:04d}.png")), expected)
        preview_pixels += 512*512
    with (out/"video_frame_counts.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    original_counts = json.loads((root/"tracked_full_tissue_points_only.json").read_text())["displayed_counts"]
    assert len(rows) == 379
    for k, row in enumerate(rows):
        assert int(row["display_frame"]) == k and int(row["shown_points"]) == original_counts[k]
        assert int(row["gray_points"])+int(row["colored_points"]) == int(row["shown_points"])
        assert abs(float(row["time_s"])-np.interp(k/6, np.arange(64), a["times"])) < 1e-12
    cap = cv2.VideoCapture(str(out/"tracked_full_tissue_clusters.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 379
    assert abs(cap.get(cv2.CAP_PROP_FPS)-movie["video"]["fps"]) < 1e-7
    cap.set(cv2.CAP_PROP_POS_FRAMES, 378);ok, last = cap.read();assert ok and last.shape == (512, 512, 3)
    assert not cap.read()[0];cap.release()
    tests = subprocess.run([sys.executable, "tests/test_motion_clusters.py"], capture_output=True, text=True)
    (out/"test_report.txt").write_text(tests.stdout+tests.stderr);assert tests.returncode == 0, tests.stderr
    result = dict(input_output_hashes_verified=True, independent_svd_tracks=100, clusters_checked=len(cluster_ids),
        within_cluster_pairs_checked=pairs_checked, maximum_distance_um=max_distance,
        all_clusters_connected=True, all_motion_tolerances_satisfied=True, unique_colors_verified=True,
        preview_pixels_checked=preview_pixels, all379_point_counts_match_original=True, last_video_frame_decoded=True,
        synthetic_tests_passed=9, input_sha256={str(p.resolve()):dt.sha256(p) for p in
            [Path(__file__), Path("tests/test_motion_clusters.py"), out/"test_report.txt", out/"summary.json", out/"video_manifest.json", out/"presentation.json"]},
        limits="Verifies computation/display and hard constraints; does not establish cells or statistically distinct biological groups.")
    dt.atomic_json(out/"verification.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "input_sha256"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument("--root", type=Path, default=ROOT)
    verify(parser.parse_args().root)
