"""Independent circular-neighbor and image-pixel checks for native phase overlays."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import cv2
import numpy as np
from matplotlib import colormaps
import dense_track as dt
from check_full_tissue import load_condition
from analyze_neighbor_phase import ROOT


def verify(root):
    out = root/"mechanics/neighbor_phase"
    manifests = [json.loads((out/name).read_text()) for name in ("summary.json", "video_manifest.json", "presentation_manifest.json")]
    for manifest in manifests:
        for path, digest in manifest["input_sha256"].items():
            assert dt.sha256(Path(path)) == digest, path
        for name, digest in manifest["output_sha256"].items():
            assert dt.sha256(out/name) == digest, name
    summary, movie = manifests[:2]
    a = dict(np.load(out/"phase_fields.npz"));selection = dict(np.load(root/"selection.npz"))
    xy0 = selection["query_xy"];phase = np.angle(a["z"])
    rng = np.random.default_rng(8871)
    checked = 0
    for radius in (16, 32, 48):
        candidates = np.flatnonzero(a["eligible"] & np.isfinite(a[f"r{radius}_display_lag_rad"]))
        for i in candidates[np.linspace(0, len(candidates)-1, min(100, len(candidates)), dtype=int)]:
            distance = np.linalg.norm(xy0-xy0[i], axis=1)
            neighbor = (distance > 1e-9) & (distance <= radius) & a["tested"]
            weight = np.exp(-2*(distance[neighbor]/radius)**2)
            mean = np.sum(weight*np.exp(1j*phase[neighbor]))/weight.sum()
            delta = np.angle(np.exp(1j*(phase[i]-np.angle(mean))))
            agreement = np.sum(weight*np.cos(phase[i]-phase[neighbor]))/weight.sum()
            np.testing.assert_allclose([delta, agreement, abs(mean)],
                [a[f"r{radius}_display_lag_rad"][i], a[f"r{radius}_display_agreement"][i], a[f"r{radius}_neighbor_resultant"][i]], atol=1e-12)
            if a["tested"][i]:
                np.testing.assert_allclose(delta, a[f"r{radius}_lag_rad"][i], atol=1e-12)
            assert int(neighbor.sum()) == int(a[f"r{radius}_neighbor_count"][i])
            checked += 1
    assert np.isnan(a["global_lag_rad"][~a["tested"]]).all()
    assert np.isnan(a["global_display_lag_rad"][~a["identifiable"]]).all()
    assert np.all(a["amplitude"][a["tested"]] > 2*a["coefficient_sensitivity"][a["tested"]])
    pairs = np.load(out/"neighbor_pairs.npz")
    i, j = pairs["point_i"], pairs["point_j"]
    assert np.all(i < j) and np.all(a["tested"][i] & a["tested"][j])
    np.testing.assert_allclose(np.angle(np.exp(1j*(phase[i]-phase[j]))), pairs["phase_i_minus_j_rad"], atol=1e-12)
    # Independent geometric nearest-neighbor and exact blend audit at acquired14.
    track = load_condition(root, "dense", "acquired", "baseline", True)
    xy = track["tracks"][:, 14]
    visible = track["visible"][:, 14] & (track["model_edge_distance"][:, 14] >= 16) & selection["reference_tissue"]
    tissue = selection["tissue_masks"][14, 144:656, 144:656]
    cap = cv2.VideoCapture(str(root/"context/0p5_hz.mkv"));cap.set(cv2.CAP_PROP_POS_FRAMES, 84)
    ok, frame = cap.read();cap.release();assert ok
    background = frame[144:656, 144:656]
    preview = cv2.imread(str(out/"neighbor_phase_preview.png"));assert preview is not None
    pixels = rng.integers(0, 512, size=(1000, 2));queries = (pixels//2)*2+1
    fields = [np.degrees(a["r32_display_lag_rad"]), a["r32_display_agreement"], np.degrees(a["global_display_lag_rad"])]
    colored = 0;marked_pixels = 0
    for column, (values, spec) in enumerate(zip(fields, movie["panels"])):
        ids = np.flatnonzero(visible & np.isfinite(values))
        distance = np.linalg.norm(queries[:, None]-xy[ids][None], axis=-1)
        nearest = distance.argmin(1);point = ids[nearest]
        distance = distance[np.arange(len(pixels)), nearest]
        dots = np.zeros((512, 512), bool)
        marked = visible & (~np.isfinite(values) | ~a["supported"])
        for x, y in np.floor(xy[marked]).astype(int):
            if not (0 <= x < 512 and 0 <= y < 512):
                continue
            for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
                if 0 <= x+dx < 512 and 0 <= y+dy < 512:
                    dots[y+dy, x+dx] = True
        dots &= tissue
        lut = np.uint8(colormaps[spec["cmap"]](np.linspace(0, 1, 256))[:, :3][:, ::-1]*255)
        lower, upper = spec["limits"]
        for k, (x, y) in enumerate(pixels):
            truth = background[y, x]
            if distance[k] <= 12 and tissue[y, x]:
                code = int(np.clip((values[point[k]]-lower)/(upper-lower), 0, 1)*255)
                truth = cv2.addWeighted(truth.reshape(1, 1, 3), .55, lut[code].reshape(1, 1, 3), .45, 0)[0, 0]
                colored += 1
            if dots[y, x]:
                truth = np.rint(.55*truth+.45*175).astype(np.uint8);marked_pixels += 1
            np.testing.assert_array_equal(preview[y+30, x+512*column], truth)
    with (out/"video_frame_statistics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for spec in movie["panels"]:
        rr = [r for r in rows if r["panel"] == spec["key"]]
        assert [int(r["display_frame"]) for r in rr] == list(range(379))
        for r in rr:
            k = int(r["display_frame"]);lo = k//6;hi = min(lo+1, 63);fraction = (k%6)/6
            time = (1-fraction)*selection["times"][lo]+fraction*selection["times"][hi]
            assert abs(float(r["time_s"])-time) < 1e-12
            assert 0 <= int(r["colored_pixels"]) <= int(r["tissue_pixels"])
    cap = cv2.VideoCapture(str(out/"neighbor_phase_heatmaps.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 379
    assert abs(cap.get(cv2.CAP_PROP_FPS)-movie["video"]["fps"]) < 1e-7
    cap.set(cv2.CAP_PROP_POS_FRAMES, 378);ok, frame = cap.read();assert ok
    assert frame.shape == (718, 1536, 3) and not cap.read()[0];cap.release()
    tests = subprocess.run([sys.executable, "tests/test_neighbor_phase.py"], capture_output=True, text=True)
    (out/"test_report.txt").write_text(tests.stdout+tests.stderr)
    assert tests.returncode == 0, tests.stderr
    result = dict(input_output_hashes_verified=True, independent_neighbor_checks=checked, pair_checks=len(i),
        preview_pixels_checked=3000, colored_preview_pixels=colored, marked_preview_pixels=marked_pixels,
        frame_panel_records=len(rows), video_frames=379, last_frame_decoded=True, synthetic_tests_passed=7,
        input_sha256={str(p.resolve()):dt.sha256(p) for p in [Path(__file__), Path("tests/test_neighbor_phase.py"),
            out/"test_report.txt", out/"summary.json", out/"video_manifest.json", out/"presentation_manifest.json"]},
        limitation="Arithmetic and rendering validation; no additional biological ground truth or force synchronization.")
    dt.atomic_json(out/"verification.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "input_sha256"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument("--root", type=Path, default=ROOT)
    verify(parser.parse_args().root)
