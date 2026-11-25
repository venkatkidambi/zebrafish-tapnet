"""Supplementary paired regression for residual matching imbalance.

Equal-cell weighted differences, adjusted to zero covariate difference.
This is an observational association model, not a causal estimator.
"""
import csv
import json
from pathlib import Path
import sys
import time
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
import dense_track as dt

COV = ["log_green", "log_red", "log_green_texture", "log_red_texture", "tissue_edge_px", "mean_confidence", "visible_fraction", "x_px", "y_px"]


def adjusted_effect(y, delta, cells, xy):
    good = np.isfinite(y) & np.isfinite(delta).all(1)
    y, delta, cells, xy = y[good], delta[good], cells[good], xy[good]
    if not len(y):
        return dict(estimable=False, reason="No matched observations")
    labels, inverse = np.unique(cells, return_inverse=True)
    scale = delta.std(0)
    active = scale > 1e-10
    x = np.c_[np.ones(len(y)), delta[:, active]/scale[active]]
    if len(y) < 3*x.shape[1] or len(labels) < x.shape[1]+3:
        return dict(estimable=False, reason="Insufficient matched cells/observations for adjustment", comparisons=len(y), cells=len(labels))
    weights = 1/np.bincount(inverse)[inverse]
    wx = x*np.sqrt(weights[:, None]); wy = y*np.sqrt(weights)
    beta, _, rank, singular = np.linalg.lstsq(wx, wy, rcond=1e-10)
    if rank < x.shape[1] or singular[0]/singular[-1] > 1e5:
        return dict(estimable=False, reason="Ill-conditioned adjustment design")
    centers = np.column_stack([np.bincount(inverse, weights=xy[:, k])/np.bincount(inverse) for k in (0, 1)])
    blocks = {}
    for size in (128, 256):
        _, cell_block = np.unique(np.floor(centers/size).astype(int), axis=0, return_inverse=True)
        group = cell_block[inverse]; n = int(group.max()+1)
        gram = np.zeros((n, x.shape[1], x.shape[1])); rhs = np.zeros((n, x.shape[1]))
        for k in range(n):
            use = group == k
            gram[k] = x[use].T@(weights[use, None]*x[use])
            rhs[k] = x[use].T@(weights[use]*y[use])
        draws = np.random.default_rng(610+size).integers(n, size=(2000, n))
        matrices = gram[draws].sum(1); responses = rhs[draws].sum(1)
        supported = np.linalg.cond(matrices) < 1e10
        fits = np.linalg.solve(matrices[supported], responses[supported, :, None])[:, 0, 0]
        blocks[str(size)] = dict(count=n, bootstrap_supported_fraction=float(supported.mean()),
            interval_95=np.percentile(fits, [2.5, 97.5]).tolist() if n >= 6 and supported.mean() >= .9 else None)
    return dict(estimable=True, comparisons=len(y), cells=len(labels), effect=float(beta[0]),
                active_covariates=np.array(COV)[active].tolist(), design_condition=float(singular[0]/singular[-1]), blocks=blocks)


def run(root):
    started = time.monotonic()
    if (root/"adjusted.json").exists():
        raise FileExistsError("Adjusted results already exist")
    with np.load(root/"motion_descriptors.npz") as z:
        ids = z["selected_point_id"]
        metrics = {k:z[k] for k in ["r32_strain_rms", "r64_strain_rms", "patch_strain_rms", "response_gradient", "residual_response_gradient"]}
    index = {int(v):i for i, v in enumerate(ids)}
    points = defaultdict(list)
    with (root/"point_assignments.csv").open() as handle:
        for row in csv.DictReader(handle):
            points[int(row["frame"])].append(row)
    cov = {frame:np.array([[float(r[k]) for k in COV] for r in rows]) for frame, rows in points.items()}
    groups = defaultdict(list)
    with (root/"matched_boundary_points.csv").open() as handle:
        for row in csv.DictReader(handle):
            groups[(int(row["frame"]), row["kind"], row["variant"])].append(row)
    records = []
    for (frame, kind, variant), rows in groups.items():
        n, f = np.array([[index[int(r[k])] for k in ["near_id", "far_id"]] for r in rows]).T
        cells = np.array([int(r["cell_id"]) for r in rows])
        delta = cov[frame][n]-cov[frame][f]
        records.append(dict(frame=frame, kind=kind, variant=variant,
            metrics={name:adjusted_effect(v[n]-v[f], delta, cells, cov[frame][n, -2:]) for name, v in metrics.items()}))
    dt.atomic_json(root/"adjusted.json", dict(records=records, elapsed_seconds=time.monotonic()-started,
        methods="Paired outcome differences regressed on signed differences in four image covariates, tissue-edge distance, tracking confidence/coverage, and xy position; inverse per-cell comparison count weights. Intercept estimates contrast at zero covariate difference. Constant predictors omitted; inadequate or ill-conditioned designs not estimated. Spatial blocks resampled with model refitting. No biological replication or causal interpretation.",
        input_sha256={p.name:dt.sha256(p) for p in [root/"motion_descriptors.npz", root/"point_assignments.csv", root/"matched_boundary_points.csv"]},
        code_sha256=dt.sha256(Path(__file__))))
    print(f"Adjusted {len(records)} boundary comparison groups in {time.monotonic()-started:.2f}s")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run(Path(sys.argv[1]))
