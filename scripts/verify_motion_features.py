"""Independent direct calculations and artifact/provenance audit."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

import dense_track as dt


def scalar_irls(x, y, w0, floor=.25):
    """Direct weighted least squares, independently of batched normal equations."""
    w = w0.copy()
    for _ in range(4):
        b = np.linalg.lstsq(x*np.sqrt(w[:, None]), y*np.sqrt(w[:, None]), rcond=None)[0]
        residual = np.linalg.norm(y-x@b, axis=1)
        scale = np.median(residual[w0 > 0])
        w = w0*np.minimum(1, max(1.5*scale, floor)/np.maximum(residual, 1e-15))
    return b


def verify(root):
    started = time.monotonic()
    report = json.loads((root/"summary.json").read_text())
    for path, expected in report["input_hashes"].items():
        assert dt.sha256(path) == expected, path
    assert dt.sha256(Path(__file__).with_name("motion_features.py")) == report["script_sha256"]
    with np.load(root/"features.npz", allow_pickle=False) as f:
        a = {k:f[k] for k in f.files}
    with np.load(report["tracks"], allow_pickle=False) as f:
        ids = a["selected_point_id"]
        observed = f["is_original_observation"]
        t = f["acquisition_time_seconds"][observed]
        points = f["tracks"][ids][:, observed].astype(float)
        weights = f["confidence"][ids][:, observed]*f["visible"][ids][:, observed]
        eligible = (f["visible"][:, observed].mean(1) >= .9) & f["visible"][:, 0]
        np.testing.assert_array_equal(ids, np.flatnonzero(eligible))
        np.testing.assert_array_equal(a["point_id"], f["point_id"])
        np.testing.assert_array_equal(a["query_xy"], f["query_xy"])
    weights = weights.astype(float)
    np.testing.assert_array_equal(a["acquisition_time_seconds"], t)
    np.testing.assert_array_equal(a["observation_input_frame_index"], np.flatnonzero(observed))
    np.testing.assert_array_equal(a["eligible"], eligible)
    r, translation = a["rigid_rotations"], a["rigid_translations"]
    relative = np.stack([(points[:, k]-translation[k])@r[k].T for k in range(len(t))], axis=1)
    np.testing.assert_allclose(a["reference_xy"], relative[:, 0], atol=1e-10)
    rng = np.random.default_rng(76)
    sample = rng.choice(len(ids), 24, replace=False)
    direct_checks = 0
    for i in sample:
        q = relative[:, 0]-relative[i, 0]
        neighbor = (np.sum(q*q, axis=1) <= 64**2) & (np.arange(len(ids)) != i)
        qq = q[neighbor]
        spatial = np.exp(-2*np.sum(qq*qq, axis=1)/64**2)
        for k in [0, 3, 10, 21, 35, 49, 60, 63]:
            if not a["r64_valid"][i, k]:
                continue
            ww = spatial*weights[neighbor, 0]*weights[neighbor, k]
            target = relative[neighbor, k]-relative[i, k]
            f = np.linalg.lstsq(qq*np.sqrt(ww[:, None]), target*np.sqrt(ww[:, None]), rcond=None)[0].T
            e = .5*(f.T@f-np.eye(2))
            d2 = np.sum(ww*np.sum((target-qq@f.T)**2, axis=1))/ww.sum()
            np.testing.assert_allclose(a["r64_F"][i, k], f, atol=1e-10)
            np.testing.assert_allclose(a["r64_E"][i, k], e, atol=1e-10)
            np.testing.assert_allclose(a["r64_d2"][i, k], d2, atol=1e-9)
            direct_checks += 1
    expected_e = .5*(a["r64_F"].swapaxes(-1, -2)@a["r64_F"]-np.eye(2))
    np.testing.assert_allclose(a["r64_E"], expected_e, atol=1e-12, equal_nan=True)
    for radius in (32, 64, 96):
        expected = np.sqrt(np.sum(a[f"r{radius}_strain_beta"][:, 2:]**2, axis=(1, 2))/2)
        np.testing.assert_allclose(a[f"r{radius}_strain_rms"], expected, atol=1e-12, equal_nan=True)
    si, lo, hi, alpha = [a["cycle_"+k] for k in ["start_index", "end_lo", "end_hi", "alpha"]]
    np.testing.assert_allclose(t[lo]*(1-alpha)+t[hi]*alpha, t[si]+2, atol=1e-12)
    delta = relative[:, lo]*(1-alpha[None, :, None])+relative[:, hi]*alpha[None, :, None]-relative[:, si]
    np.testing.assert_allclose(a["cycle_displacement_px"], delta, atol=1e-10)
    np.testing.assert_allclose(a["cycle_corrected_displacement_px"], delta-a["cycle_interpolation_bias_px"], atol=1e-10)
    cw = a["cycle_weights"]
    return_rms = np.sqrt(np.sum(cw*np.sum(delta*delta, axis=2), axis=1)/cw.sum(1))
    np.testing.assert_allclose(a["cycle_return_rms_px"], return_rms, atol=1e-10)
    for i in sample[:12]:
        initial_d = relative[:, 0]-relative[i, 0]
        neighbor = (np.sum(initial_d**2, axis=1) <= 64**2) & (np.arange(len(ids)) != i)
        spatial = np.exp(-2*np.sum(initial_d[neighbor]**2, axis=1)/64**2)
        for k in [0, 12, 25, len(si)-1]:
            if not a["cycle_interval_valid"][i, k]:
                continue
            q = relative[neighbor, si[k]]-relative[i, si[k]]
            target = q+delta[neighbor, k]-delta[i, k]
            ww = spatial*cw[neighbor, k]
            f = np.linalg.lstsq(q*np.sqrt(ww[:, None]), target*np.sqrt(ww[:, None]), rcond=None)[0].T
            d2 = np.sum(ww*np.sum((target-q@f.T)**2, axis=1))/ww.sum()
            np.testing.assert_allclose(a["cycle_interval_F"][i, k], f, atol=1e-9)
            np.testing.assert_allclose(a["cycle_interval_d2"][i, k], d2, atol=1e-8)
            direct_checks += 1
    x1 = np.c_[np.ones(len(t)), t-t.mean(), np.cos(np.pi*t), np.sin(np.pi*t)]
    x2 = np.c_[x1, np.cos(2*np.pi*t), np.sin(2*np.pi*t)]
    patch_checks = 0
    for i in sample[:8]:
        q = relative[:, 0]-relative[i, 0]
        use = (np.sum(q*q, axis=1) <= 64**2) & (np.arange(len(ids)) != i)
        qq = q[use]
        x = np.c_[np.ones(len(qq)), qq]
        spatial = np.exp(-2*np.sum(qq*qq, axis=1)/64**2)
        ee, squared, ww_time = [], [], weights[i].copy()
        for k in range(len(t)):
            ww = spatial*weights[use, 0]*weights[use, k]
            y = relative[use, k]-relative[i, k]
            b = np.linalg.lstsq(x*np.sqrt(ww[:, None]), y*np.sqrt(ww[:, None]), rcond=None)[0]
            f = b[1:].T
            e = .5*(f.T@f-np.eye(2))
            ee.append([e[0, 0], e[1, 1], np.sqrt(2)*e[0, 1]])
            squared.append(np.sum(ww*np.sum((y-x@b)**2, axis=1))/ww.sum())
        expected_beta = scalar_irls(x1, np.array(ee), ww_time, floor=1e-9)
        expected_residual = np.sqrt(np.sum(ww_time*np.array(squared))/ww_time.sum())
        np.testing.assert_allclose(a["patch_strain_beta"][i], expected_beta, atol=1e-9)
        np.testing.assert_allclose(a["patch_nonaffine_rms_px"][i], expected_residual, atol=1e-9)
        patch_checks += 1
    regression_checks = 0
    for frame, p in (("raw", points), ("relative", relative)):
        for h, x in ((1, x1), (2, x2)):
            b = a[f"{frame}_beta_h{h}"]
            error = p-np.einsum("ta,nad->ntd", x, b)
            rms = np.sqrt(np.sum(weights*np.sum(error**2, axis=2), axis=1)/weights.sum(1))
            np.testing.assert_allclose(a[f"{frame}_rmse_h{h}"], rms, atol=1e-10)
            for i in sample[:8]:
                direct = scalar_irls(x, p[i], weights[i])
                np.testing.assert_allclose(b[i], direct, atol=1e-8)
                regression_checks += 1
        for cycle in range(4):
            hold = ((t-t[0]) >= 2*cycle) & ((t-t[0]) < 2*(cycle+1))
            tt = t[hold]
            x = np.c_[np.ones(len(tt)), tt-tt.mean(), np.cos(np.pi*tt), np.sin(np.pi*tt), np.cos(2*np.pi*tt), np.sin(2*np.pi*tt)]
            for i in sample[:8]:
                direct = scalar_irls(x, p[i, hold], weights[i, hold])
                np.testing.assert_allclose(a[f"{frame}_cycle_beta"][i, cycle], direct, atol=1e-8)
                regression_checks += 1
        for i in sample[:8]:
            ss = np.zeros(2)
            for cycle in range(4):
                hold = ((t-t[0]) >= 2*cycle) & ((t-t[0]) < 2*(cycle+1))
                train = weights[i].copy()
                train[hold] = 0
                for j, x in enumerate((x1, x2)):
                    b = scalar_irls(x, p[i], train)
                    ss[j] += np.sum(weights[i, hold]*np.sum((p[i, hold]-x[hold]@b)**2, axis=1))
            expected = 1-np.sqrt(ss[1]/ss[0])
            np.testing.assert_allclose(a[frame+"_held_cycle_rmse_gain"][i], expected, atol=1e-9)
    with (root/"point_features.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r["point_id"]) for r in rows], a["point_id"])
    np.testing.assert_array_equal([int(r["eligible"]) for r in rows], eligible)
    columns = [k for k,v in a.items() if v.shape == (len(ids),) and k != "selected_point_id"]
    for k in columns:
        values = [rows[int(pid)][k] for pid in ids]
        got = np.array([v == "True" for v in values]) if a[k].dtype == bool else np.array(values, float)
        np.testing.assert_allclose(got, a[k], equal_nan=True, atol=1e-12)
        assert all(rows[i][k] == "" for i in np.flatnonzero(~eligible))
    report_stats = report["radii"]["64"]["statistics"]
    for key, s in report_stats.items():
        values = a["r64_"+key]
        np.testing.assert_allclose(np.nanpercentile(values, [5, 50, 95]), [s["p05"], s["median"], s["p95"]], atol=1e-12)
    if (root/"presentation.json").exists():
        render = json.loads((root/"presentation.json").read_text())
        assert render["source_features_sha256"] == dt.sha256(root/"features.npz")
        assert render["script_sha256"] == dt.sha256(Path(__file__).with_name("present_motion_features.py"))
        assert len(render["figures"]) == 8
        for name in render["figures"]:
            assert (root/name).stat().st_size > 10000
        assert (root/"feature_report.pdf").read_bytes().startswith(b"%PDF-")
    artifacts = {str(p.relative_to(root)):dt.sha256(p) for p in sorted(root.rglob("*")) if p.is_file() and p.name != "verification.json"}
    result = dict(passed=True, acquired_observations=len(t), eligible_points=len(ids), csv_rows=len(rows),
                  csv_feature_columns=len(columns), direct_local_lstsq_checks=direct_checks,
                  direct_robust_regression_checks=regression_checks, held_cycle_gain_checks=16,
                  direct_patch_trajectory_checks=patch_checks,
                  source_hashes_preserved=True, artifact_sha256=artifacts, script_sha256=dt.sha256(Path(__file__)),
                  seconds=time.monotonic()-started)
    dt.atomic_json(root/"verification.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "artifact_sha256"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with threadpool_limits(limits=4):
        verify(parser.parse_args().output)
