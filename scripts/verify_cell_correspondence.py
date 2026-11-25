"""Independent saved-result audit: IDs, image joins, calipers, effects, hashes."""
from pathlib import Path
import csv
import json
import sys
import time
from collections import defaultdict
import numpy as np
import dense_track as dt


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def verify(root):
    start = time.monotonic()
    summary = json.loads((root/"summary.json").read_text())
    for path, sha in {**summary["input_sha256"], **summary["code_sha256"]}.items():
        assert dt.sha256(Path(path)) == sha, path
    motion = dict(np.load(root/"motion_descriptors.npz"))
    ids = motion["selected_point_id"]
    index = {int(k):i for i, k in enumerate(ids)}
    excluded = read(root/"excluded_points.csv")
    assert len(set(ids) | {int(r["point_id"]) for r in excluded}) == 9935
    assert not (set(ids) & {int(r["point_id"]) for r in excluded})
    tracks_path = next(Path(p) for p in summary["input_sha256"] if p.endswith("tracks.npz"))
    with np.load(tracks_path) as z:
        xyz = z["tracks"][ids][:, z["is_original_observation"]]
    points = defaultdict(list)
    for r in read(root/"point_assignments.csv"):
        points[int(r["frame"])].append(r)
    annotations = {}
    names = ["log_green", "log_red", "log_green_texture", "log_red_texture", "tissue_edge_px", "mean_confidence", "visible_fraction"]
    for snapshot in summary["snapshots"]:
        frame = snapshot["frame"]; rows = points[frame]
        np.testing.assert_array_equal([int(r["point_id"]) for r in rows], ids)
        xy = np.array([[float(r["x_px"]), float(r["y_px"])] for r in rows])
        np.testing.assert_allclose(xy, xyz[:, frame], atol=1e-6, rtol=0)
        cell = np.array([int(r["cell_id"]) for r in rows])
        nuc = np.array([int(r["nucleus_id"]) for r in rows])
        accepted = np.array([r["cell_accepted"] == "True" for r in rows])
        cov = np.array([[float(r[k]) for k in names] for r in rows])
        with np.load(root/f"segmentation_{frame:03d}.npz") as z:
            pixel = np.floor(xy).astype(int)
            inside = ((pixel >= 0) & (pixel < z["cells"].shape[::-1])).all(1)
            expected = np.zeros(len(ids), int)
            expected[inside] = z["cells"][pixel[inside, 1], pixel[inside, 0]]
            np.testing.assert_array_equal(cell, expected)
            np.testing.assert_array_equal(accepted, z["good"][cell])
            nuclear = np.zeros(len(ids), int)
            nuclear[inside] = z["nuclei"][pixel[inside, 1], pixel[inside, 0]]
            nuclear = np.where((nuclear == cell) & z["nuclear_good"][cell], nuclear, 0)
            np.testing.assert_array_equal(nuc, nuclear)
            assert int(z["good"].sum()) == snapshot["stable_cells"]
            assert accepted.sum() == snapshot["points_in_stable_cells"]
            assert (nuc > 0).sum() == snapshot["points_in_stable_nuclei"]
        annotations[frame] = dict(xy=xy, cell=cell, nuc=nuc, accepted=accepted, cov=cov,
            visible=np.array([r["visible"] == "True" for r in rows]),
            nuclear_ok=np.array([r["nuclear_cell_accepted"] == "True" for r in rows]),
            cell_dist=np.array([float(r["cell_boundary_distance_px"]) for r in rows]),
            nuc_dist=np.array([float(r["nuclear_boundary_distance_px"]) for r in rows]),
            interface_dist=np.array([float(r["internal_interface_distance_px"]) for r in rows]))
    summaries = {s["frame"]:s for s in summary["snapshots"]}
    groups = defaultdict(list)
    for row in read(root/"matched_point_pairs.csv"):
        groups[(int(row["frame"]), row["kind"], row["variant"])].append(row)
    descriptors = dict(tissue_relative=motion["coefficients"], broad_field_residual=motion["residual_coefficients"], broad_field_only=motion["broad_field"])
    prior_path = next(Path(p) for p in summary["input_sha256"] if p.endswith("analysis.npz"))
    with np.load(prior_path) as z:
        descriptors["raw"] = z["raw_beta"][:, 2:].reshape(-1, 4)
        np.testing.assert_allclose(descriptors["tissue_relative"], z["relative_beta"][:, 2:].reshape(-1, 4), atol=0, rtol=0)
    checks = 0
    for (frame, kind, variant), rows in groups.items():
        a = annotations[frame]
        i, w, x = np.array([[index[int(r[k])] for k in ["anchor_id", "within_id", "across_id"]] for r in rows]).T
        assert len(np.unique(i)) == len(i)
        assert np.unique(a["cell"][i], return_counts=True)[1].max() <= 6
        guard = {"guard_2px":2, "guard_8px":8}.get(variant, 4)
        for selected in (i, w, x):
            assert a["accepted"][selected].all() and a["visible"][selected].all()
            assert (a["cell_dist"][selected] > guard).all()
            assert (a["cov"][selected, 4] >= 16).all()
            if kind == "nucleus":
                assert a["nuclear_ok"][selected].all()
                assert (a["nuc_dist"][selected] > guard).all()
        if kind == "cell":
            np.testing.assert_array_equal(a["cell"][i], a["cell"][w])
            assert (a["cell"][i] != a["cell"][x]).all()
        else:
            np.testing.assert_array_equal(a["nuc"][i], a["nuc"][w]); assert (a["nuc"][i] > 0).all()
            np.testing.assert_array_equal(a["cell"][i], a["cell"][x]); assert (a["nuc"][x] == 0).all()
        u, v = a["xy"][w]-a["xy"][i], a["xy"][x]-a["xy"][i]
        du, dv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        lo, hi = (6, 32) if kind == "nucleus" else (12, 64)
        assert ((du >= lo)&(du <= hi)&(dv >= lo)&(dv <= hi)).all()
        assert np.max(np.abs(du-dv)) <= 2+1e-9
        angle = np.arccos(np.clip(np.abs(np.sum(u*v, axis=1))/(du*dv), 0, 1))
        assert angle.max() <= np.deg2rad(20)+1e-9
        tolerance = np.array([.6 if variant == "strict_photometry" else 1.25]*4+[16., .08, .05])
        assert (np.abs(a["cov"][w]-a["cov"][x]) <= tolerance+1e-9).all()
        report = summaries[frame]["comparisons"][kind+"_"+variant]
        for name, values in descriptors.items():
            # Independently calculate sine/cosine vector RMS then cell means.
            within = np.sqrt(np.sum((values[i]-values[w])**2, axis=1)/2)
            across = np.sqrt(np.sum((values[i]-values[x])**2, axis=1)/2)
            per_cell = [np.mean((across-within)[a["cell"][i] == c]) for c in np.unique(a["cell"][i])]
            per_base = [np.mean(within[a["cell"][i] == c]) for c in np.unique(a["cell"][i])]
            np.testing.assert_allclose(report[name]["effect"], np.mean(per_cell), rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(report[name]["baseline"], np.mean(per_base), rtol=1e-11, atol=1e-12)
            assert report[name]["cells"] == len(per_cell)
            assert report[name]["comparisons"] == len(i)
            checks += 1
    boundary = defaultdict(list)
    for row in read(root/"matched_boundary_points.csv"):
        boundary[(int(row["frame"]), row["kind"], row["variant"])].append(row)
    adjusted = json.loads((root/"adjusted.json").read_text())
    for name, expected in adjusted["input_sha256"].items():
        assert dt.sha256(root/name) == expected
    assert dt.sha256(Path(__file__).with_name("adjust_cell_correspondence.py")) == adjusted["code_sha256"]
    adjusted_records = {(r["frame"],r["kind"],r["variant"]):r for r in adjusted["records"]}
    adjusted_checks = 0
    for (frame, kind, variant), rows in boundary.items():
        a = annotations[frame]
        near, far = np.array([[index[int(r[k])] for k in ["near_id", "far_id"]] for r in rows]).T
        assert len(far) == len(np.unique(far))
        np.testing.assert_array_equal(a["cell"][near], a["cell"][far])
        assert np.unique(a["cell"][near], return_counts=True)[1].max() <= 6
        dist = a["interface_dist"] if kind == "cell" else a["nuc_dist"]
        assert (dist[near] <= 4).all()
        assert ((a["cell_dist"][far] if kind == "cell" else dist[far]) >= 12).all()
        for selected in (near, far):
            assert a["accepted"][selected].all() and a["visible"][selected].all()
            assert (a["cov"][selected, 4] >= 16).all()
            if kind == "nucleus":
                assert (a["cell_dist"][selected] > 4).all() and a["nuclear_ok"][selected].all()
        if kind == "nucleus":
            np.testing.assert_array_equal(a["nuc"][near] > 0, a["nuc"][far] > 0)
        assert (np.linalg.norm(a["xy"][near]-a["xy"][far], axis=1) <= 64+1e-9).all()
        tolerance = np.array([.6 if variant == "strict_photometry" else 1.25]*4+[16., .08, .05])
        assert (np.abs(a["cov"][near]-a["cov"][far]) <= tolerance+1e-9).all()
        report = summaries[frame]["boundary"][kind+"_"+variant]
        for name in ["r32_strain_rms", "r64_strain_rms", "patch_strain_rms", "response_gradient", "residual_response_gradient"]:
            v = motion[name]; valid = np.isfinite(v[near]) & np.isfinite(v[far])
            n, f = near[valid], far[valid]
            means = [np.mean((v[n]-v[f])[a["cell"][n] == c]) for c in np.unique(a["cell"][n])]
            np.testing.assert_allclose(report[name]["effect"], np.mean(means), rtol=1e-11, atol=1e-12)
            assert report[name]["comparisons"] == len(n)
            checks += 1
            adj = adjusted_records[(frame, kind, variant)]["metrics"][name]
            if adj["estimable"]:
                delta = np.c_[a["cov"][n]-a["cov"][f], a["xy"][n]-a["xy"][f]]
                scale = delta.std(0); active = scale > 1e-10
                design = np.c_[np.ones(len(n)), delta[:, active]/scale[active]]
                labels, counts = np.unique(a["cell"][n], return_counts=True)
                weights = np.array([1/counts[np.searchsorted(labels, c)] for c in a["cell"][n]])
                # Independent normal-equation solution versus production SVD.
                beta = np.linalg.solve(design.T@(weights[:, None]*design), design.T@(weights*(v[n]-v[f])))
                np.testing.assert_allclose(adj["effect"], beta[0], rtol=1e-8, atol=1e-10)
                adjusted_checks += 1
    presentation = json.loads((root/"presentation.json").read_text())
    assert dt.sha256(root/"summary.json") == presentation["summary_sha256"]
    assert dt.sha256(root/"adjusted.json") == presentation["adjusted_sha256"]
    assert dt.sha256(Path(__file__).with_name("present_cell_correspondence.py")) == presentation["script_sha256"]
    artifacts = {str(p.relative_to(root)):dt.sha256(p) for p in sorted(root.iterdir()) if p.is_file() and p.name != "verification.json"}
    result = dict(passed=True, point_image_joins=len(ids)*len(points), matched_comparison_groups=len(groups),
                  boundary_comparison_groups=len(boundary), independently_recalculated_effects=checks,
                  independently_recalculated_adjusted_effects=adjusted_checks,
                  all_calipers_and_membership_checks_passed=True, input_and_code_hashes_preserved=True,
                  elapsed_seconds=time.monotonic()-start, artifact_sha256=artifacts,
                  verifier_sha256=dt.sha256(Path(__file__)))
    dt.atomic_json(root/"verification.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "artifact_sha256"}, indent=2))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
