"""Label-blind, multiscale mechanics descriptors from existing 0.5 Hz TAP tracks.

No tracking, image interpolation, segmentation, or C++ rendering is repeated.
All statistical fits use acquired timestamps. See methods.json for definitions.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

import dense_track as dt


def basis(t, harmonics=1):
    t = np.asarray(t, float)
    return np.column_stack([np.ones(len(t)), t-t.mean()] +
                           [f(np.pi*h*t) for h in range(1, harmonics+1)
                            for f in (np.cos, np.sin)])


def regress(y, weights, x, iterations=4, residual_floor=1e-9):
    """Batched radial Huber IRLS; confidence is heuristic, not precision.

    Missing values must have zero weights. Unidentifiable fits stay NaN.
    """
    n, nt, nd = y.shape
    if weights.shape != (n, nt) or x.shape[0] != nt:
        raise ValueError("Regression shapes disagree")
    out = np.full((n, x.shape[1], nd), np.nan)
    rms = np.full(n, np.nan)
    support = (weights > 0).sum(1) >= max(x.shape[1]+3, 8)
    support &= np.all(np.isfinite(y) | (weights[..., None] == 0), axis=(1, 2))
    ids = np.flatnonzero(support)
    for start in range(0, len(ids), 1024):
        ii = ids[start:start+1024]
        yy = np.nan_to_num(y[ii])
        w0 = weights[ii]
        gram = np.einsum("nt,ta,tb->nab", w0, x, x, optimize=True)
        ok = np.linalg.cond(gram) < 1e9
        ii, yy, w0 = ii[ok], yy[ok], w0[ok]
        if not len(ii):
            continue
        w = w0.copy()
        for _ in range(iterations):
            gram = np.einsum("nt,ta,tb->nab", w, x, x, optimize=True)
            rhs = np.einsum("nt,ta,ntd->nad", w, x, yy, optimize=True)
            b = np.linalg.solve(gram, rhs)
            residual = yy-np.einsum("ta,nad->ntd", x, b, optimize=True)
            rr = np.linalg.norm(residual, axis=2)
            scale = np.nanmedian(np.where(w0 > 0, rr, np.nan), axis=1)
            w = w0*np.minimum(1, np.maximum(1.5*scale, residual_floor)[:, None]/np.maximum(rr, 1e-15))
        out[ii] = b
        rms[ii] = np.sqrt(np.sum(w0*rr**2, axis=1)/w0.sum(1))
    return out, rms


def operators(reference, radius, support=None):
    """Six sparse moment operators; fixed Lagrangian radius, no dense N^2 array."""
    n = len(reference)
    pairs = cKDTree(reference).query_pairs(radius, output_type="ndarray")
    row = np.r_[pairs[:, 0], pairs[:, 1]]
    col = np.r_[pairs[:, 1], pairs[:, 0]]
    if support is not None:
        keep = support[col]
        row, col = row[keep], col[keep]
    delta = (reference[col]-reference[row])/radius
    weight = np.exp(-2*np.sum(delta**2, axis=1))  # Gaussian sigma=radius/2
    order = np.lexsort((col, row))
    row, col, delta, weight = row[order], col[order], delta[order], weight[order]
    x, y = delta.T
    mats = [sparse.csr_matrix((weight*v, (row, col)), shape=(n, n))
            for v in (np.ones(len(row)), x, y, x*x, x*y, y*y)]
    return mats


def local_deformation(points, weights, mats, radius, minimum_effective=12, free_translation=False):
    """Fit d_ij(t)=F_i(t)d_ij(0), column-vector F convention.

    Weighted D2min is the per-neighbor mean squared residual in original px^2.
    Center-relative fit, no intercept. Each neighborhood excludes its center.
    Weights are Gaussian distance * confidence_j(0)*confidence_j(t). Center
    confidence cancels from the fit; center visibility gates each result.
    """
    w0, wx, wy, wxx, wxy, wyy = mats
    n, nt, _ = points.shape
    w = weights*weights[:, :1]
    u = points-points[:, :1]
    total = w0@w
    neff = total**2/np.maximum(w0.multiply(w0)@(w*w), 1e-30)
    gx, gy, gxy = wxx@w, wyy@w, wxy@w
    gram = np.empty((n, nt, 2, 2))
    gram[..., 0, 0], gram[..., 1, 1] = gx, gy
    gram[..., 0, 1] = gram[..., 1, 0] = gxy
    eigen = np.linalg.eigvalsh(gram)
    condition = eigen[..., 1]/np.maximum(eigen[..., 0], 1e-30)
    valid = (weights > 0) & (weights[:, :1] > 0) & (neff >= minimum_effective)
    valid &= (condition <= 25) & (eigen[..., 0] > 1e-10)
    rhs = np.empty((n, nt, 2, 2))
    sx, sy = wx@w, wy@w
    displacement_square = np.zeros((n, nt))
    displacement_sum = np.empty((n, nt, 2))
    for d in range(2):
        wu = w*u[..., d]
        displacement_sum[..., d] = w0@wu-u[..., d]*total
        rhs[..., 0, d] = wx@wu-u[..., d]*sx
        rhs[..., 1, d] = wy@wu-u[..., d]*sy
        displacement_square += w0@(w*u[..., d]**2)-2*u[..., d]*(w0@wu)+u[..., d]**2*total
    if free_translation:
        # Schur complement of the affine intercept: fit neighborhood motion
        # without forcing its translation to equal the central tracer's motion.
        spatial_sum = np.stack([sx, sy], axis=-1)
        den = np.maximum(total[..., None, None], 1e-30)
        gram -= spatial_sum[..., :, None]*spatial_sum[..., None, :]/den
        rhs -= spatial_sum[..., :, None]*displacement_sum[..., None, :]/den
        displacement_square -= np.sum(displacement_sum**2, axis=-1)/np.maximum(total, 1e-30)
        eigen = np.linalg.eigvalsh(gram)
        condition = eigen[..., 1]/np.maximum(eigen[..., 0], 1e-30)
        valid = (weights > 0) & (weights[:, :1] > 0) & (neff >= minimum_effective)
        valid &= (condition <= 25) & (eigen[..., 0] > 1e-10)
    safe = gram.copy()
    safe[~valid] = np.eye(2)
    b = np.linalg.solve(safe, rhs)
    f = np.eye(2)+b.swapaxes(-1, -2)/radius
    d2 = (displacement_square-np.sum(b*rhs, axis=(-2, -1)))/np.maximum(total, 1e-30)
    if np.any(d2[valid] < -1e-6):
        raise ArithmeticError("Negative squared affine residual beyond roundoff")
    d2 = np.maximum(d2, 0)
    determinant = np.linalg.det(f)
    valid &= determinant > 0
    e = .5*(f.swapaxes(-1, -2)@f-np.eye(2))
    rotation = np.arctan2(f[..., 1, 0]-f[..., 0, 1], f[..., 0, 0]+f[..., 1, 1])
    for a in (f, e, d2, rotation, determinant):
        a[~valid] = np.nan
    return dict(F=f, E=e, d2=d2, rotation=rotation, area=determinant-1,
                valid=valid, effective_neighbors=neff, condition=condition)


def local_descriptors(local, weights, times):
    e = local["E"]
    # Frobenius-isometric packing makes radial IRLS rotation invariant.
    packed = np.stack([e[..., 0, 0], e[..., 1, 1], np.sqrt(2)*e[..., 0, 1]], axis=2)
    w = weights*local["valid"]
    enough = local["valid"].mean(1) >= .9
    w[~enough] = 0
    beta, residual = regress(packed, w, basis(times))
    oscillatory = beta[:, 2:]
    strain_rms = np.sqrt(np.sum(oscillatory**2, axis=(1, 2))/2)
    area_beta, _ = regress(local["area"][..., None], w, basis(times))
    rotation_beta, _ = regress(local["rotation"][..., None], w, basis(times))
    nonaffine = np.sqrt(np.nansum(w*local["d2"], axis=1)/np.maximum(w.sum(1), 1e-30))
    nonaffine[~enough] = np.nan
    # Analytical phase sampling of the fitted strain, not additional observations.
    phase = np.arange(128)*2*np.pi/128
    osc = np.einsum("ta,nad->ntd", np.c_[np.cos(phase), np.sin(phase)], oscillatory)
    tensor = np.empty((len(e), len(phase), 2, 2))
    tensor[..., 0, 0], tensor[..., 1, 1] = osc[..., 0], osc[..., 1]
    tensor[..., 0, 1] = tensor[..., 1, 0] = osc[..., 2]/np.sqrt(2)
    eig, vec = np.linalg.eigh(np.nan_to_num(tensor))
    peak = eig[..., 1].argmax(1)
    ii = np.arange(len(e))
    angle = np.degrees(np.arctan2(vec[ii, peak, 1, 1], vec[ii, peak, 0, 1])) % 180
    principal_gap = eig[ii, peak, 1]-eig[ii, peak, 0]
    angle[(strain_rms < 2*residual) | (principal_gap <= np.maximum(2*residual, 1e-10)) |
          ~np.isfinite(strain_rms)] = np.nan
    extension, compression = eig[..., 1].max(1), eig[..., 0].min(1)
    extension[~np.isfinite(strain_rms)] = np.nan
    compression[~np.isfinite(strain_rms)] = np.nan
    return dict(strain_rms=strain_rms, strain_fit_rmse=residual,
                areal_amplitude=np.linalg.norm(area_beta[:, 2:, 0], axis=1),
                rotation_amplitude_deg=np.degrees(np.linalg.norm(rotation_beta[:, 2:, 0], axis=1)),
                nonaffine_rms_px=nonaffine, extension=extension, compression=compression,
                extension_axis_deg=angle, strain_beta=beta, area_beta=area_beta,
                rotation_beta=rotation_beta)


def cycle_returns(points, weights, times, beta, period=2.):
    """Exact time lag via bracketing acquired positions; never extrapolates.

    Report original interpolation result and harmonic interpolation correction.
    Correction removes only the estimated first-harmonic interpolation bias,
    never linear drift or measured cycle-to-cycle changes.
    """
    starts = np.flatnonzero(times+period <= times[-1])
    target = times[starts]+period
    hi = np.searchsorted(times, target, side="left")
    lo = hi-1
    alpha = (target-times[lo])/(times[hi]-times[lo])
    end = points[:, lo]*(1-alpha[None, :, None])+points[:, hi]*alpha[None, :, None]
    delta = end-points[:, starts]
    w = np.minimum(np.minimum(weights[:, starts], weights[:, lo]), weights[:, hi])
    osc = np.einsum("ta,nad->ntd", basis(times)[:, 2:], beta[:, 2:])
    exact = np.einsum("ta,nad->ntd", basis(target)[:, 2:], beta[:, 2:])
    bias = osc[:, lo]*(1-alpha[None, :, None])+osc[:, hi]*alpha[None, :, None]-exact
    corrected = delta-bias
    def rms(a):
        out = np.sqrt(np.sum(w*np.sum(a*a, axis=2), axis=1)/np.maximum(w.sum(1), 1e-30))
        out[(w > 0).mean(1) < .8] = np.nan
        return out
    mean = np.sum(w[..., None]*corrected, axis=1)/np.maximum(w.sum(1)[:, None], 1e-30)
    return dict(start_index=starts, end_lo=lo, end_hi=hi, alpha=alpha, weights=w,
                displacement_px=delta, corrected_displacement_px=corrected,
                interpolation_bias_px=bias, return_rms_px=rms(delta),
                corrected_return_rms_px=rms(corrected), interpolation_bias_rms_px=rms(bias),
                mean_return_vector_px=mean)


def cycle_configuration(points, returns, matrix, radius=64.):
    """Neighborhood changes over actual 2s intervals, not the periodic fit.

    Fixed initial neighbor membership; interval-start relative coordinates are
    the affine reference. Endpoint coordinates use the uncorrected bracketing.
    """
    start = points[:, returns["start_index"]]
    delta = returns["displacement_px"]
    w = returns["weights"]
    q = (start-np.median(start, axis=0)[None])/radius
    total = matrix@w
    neff = total**2/np.maximum(matrix.multiply(matrix)@(w*w), 1e-30)
    sq = [matrix@(w*q[..., k]) for k in range(2)]
    sd = [matrix@(w*delta[..., k]) for k in range(2)]
    gram = np.empty((*w.shape, 2, 2))
    rhs = np.empty_like(gram)
    ss = np.zeros_like(w)
    for a in range(2):
        for b in range(2):
            gram[..., a, b] = matrix@(w*q[..., a]*q[..., b])-q[..., a]*sq[b]-q[..., b]*sq[a]+q[..., a]*q[..., b]*total
            rhs[..., a, b] = matrix@(w*q[..., a]*delta[..., b])-q[..., a]*sd[b]-delta[..., b]*sq[a]+q[..., a]*delta[..., b]*total
        ss += matrix@(w*delta[..., a]**2)-2*delta[..., a]*sd[a]+delta[..., a]**2*total
    eig = np.linalg.eigvalsh(gram)
    valid = (w > 0) & (neff >= 12) & (eig[..., 0] > 1e-10) & (eig[..., 1] <= 25*eig[..., 0])
    safe = gram.copy()
    safe[~valid] = np.eye(2)
    b = np.linalg.solve(safe, rhs)
    f = np.eye(2)+b.swapaxes(-1, -2)/radius
    valid &= np.linalg.det(f) > 0
    e = .5*(f.swapaxes(-1, -2)@f-np.eye(2))
    d2 = (ss-np.sum(b*rhs, axis=(-2, -1)))/np.maximum(total, 1e-30)
    if np.any(d2[valid] < -1e-6):
        raise ArithmeticError("Negative interval residual beyond roundoff")
    config2 = np.maximum(ss/np.maximum(total, 1e-30), 0)
    d2 = np.maximum(d2, 0)
    ww = w*valid
    enough = valid.mean(1) >= .8
    def rms(squared):
        out = np.sqrt(np.sum(ww*squared, axis=1)/np.maximum(ww.sum(1), 1e-30))
        out[~enough] = np.nan
        return out
    for a in (f, e, d2, config2):
        a[~valid] = np.nan
    return dict(configuration_return_rms_px=rms(np.nan_to_num(config2)),
                interval_nonaffine_rms_px=rms(np.nan_to_num(d2)),
                interval_strain_rms=rms(np.sum(np.nan_to_num(e)**2, axis=(-2, -1))),
                interval_F=f, interval_E=e, interval_d2=d2, interval_valid=valid)


def checkerboard(query_xy, spacing=8.):
    # Seeds sit at 4.5+8k. Rounding half-integers would collapse both colors.
    grid = np.floor((query_xy-.5)/spacing).astype(np.int64)
    return (grid[:, 0]+grid[:, 1]) % 2


def ellipse(beta, residual):
    matrix = beta[:, 2:4].transpose(0, 2, 1)
    u, singular, _ = np.linalg.svd(matrix)
    major, minor = singular.T
    ratio = minor/np.maximum(major, 1e-15)
    angle = np.degrees(np.arctan2(u[:, 1, 0], u[:, 0, 0])) % 180
    reliable = major > np.maximum(1., 2*residual)
    ratio[~reliable] = np.nan
    angle[(~reliable) | (ratio > .85)] = np.nan
    return dict(major_px=major, minor_px=minor, ellipse_ratio=ratio,
                ellipse_axis_deg=angle, reliable=reliable)


def waveform(points, weights, times, axis):
    b1, r1 = regress(points, weights, basis(times), residual_floor=.25)
    b2, r2 = regress(points, weights, basis(times, 2), residual_floor=.25)
    a1 = np.linalg.norm(b2[:, 2:4], axis=(1, 2))/np.sqrt(2)
    a2 = np.linalg.norm(b2[:, 4:6], axis=(1, 2))/np.sqrt(2)
    ratio = a2/np.maximum(a1, 1e-15)
    ratio[a1 <= np.maximum(1., 2*r2)] = np.nan
    sse = np.zeros((len(points), 2))
    fold_rows, cycle_beta, cycle_rms, cycle_h1_beta, cycle_h1_rms = [], [], [], [], []
    for cycle in range(4):
        hold = (times-times[0] >= cycle*2) & (times-times[0] < (cycle+1)*2)
        train = weights.copy()
        train[:, hold] = 0
        row = {"cycle": cycle, "held_observations": int(hold.sum())}
        for k in (1, 2):
            x = basis(times, k)
            b, _ = regress(points, train, x, residual_floor=.25)
            prediction = np.einsum("ta,nad->ntd", x[hold], b)
            error = np.sum((points[:, hold]-prediction)**2, axis=2)
            ss = np.sum(weights[:, hold]*error, axis=1)
            sse[:, k-1] += ss
            row[f"harmonics_{k}_rmse_px"] = float(np.sqrt(ss.sum()/weights[:, hold].sum()))
        cb1, cr1 = regress(points[:, hold], weights[:, hold], basis(times[hold]), residual_floor=.25)
        cycle_h1_beta.append(cb1)
        cycle_h1_rms.append(cr1)
        cb, cr = regress(points[:, hold], weights[:, hold], basis(times[hold], 2), residual_floor=.25)
        cycle_beta.append(cb)
        cycle_rms.append(cr)
        fold_rows.append(row)
    gain = 1-np.sqrt(sse[:, 1]/np.maximum(sse[:, 0], 1e-30))
    cb, cr = np.stack(cycle_beta, axis=1), np.stack(cycle_rms, axis=1)
    amplitude = np.linalg.norm(cb[:, :, 2:4], axis=(2, 3))/np.sqrt(2)
    cv = np.std(amplitude, axis=1, ddof=1)/np.maximum(np.mean(amplitude, axis=1), 1e-15)
    stable_support = np.all(amplitude > np.maximum(1., 2*cr), axis=1)
    cv[~stable_support] = np.nan
    projected = cb[:, :, 2:4]@axis
    phase = np.arctan2(projected[..., 1], projected[..., 0])
    phase_ok = np.all(np.linalg.norm(projected, axis=2) > np.maximum(1., 2*cr), axis=1)
    resultant = np.abs(np.mean(np.exp(1j*phase), axis=1))
    phase_sd = np.degrees(np.sqrt(-2*np.log(np.clip(resultant, 1e-15, 1))))
    phase_sd[~phase_ok] = np.nan
    cb1, cr1 = np.stack(cycle_h1_beta, axis=1), np.stack(cycle_h1_rms, axis=1)
    amp1 = np.linalg.norm(cb1[:, :, 2:4], axis=(2, 3))/np.sqrt(2)
    cv1 = np.std(amp1, axis=1, ddof=1)/np.maximum(np.mean(amp1, axis=1), 1e-15)
    cv1[~np.all(amp1 > np.maximum(1., 2*cr1), axis=1)] = np.nan
    proj1 = cb1[:, :, 2:4]@axis
    phase1 = np.arctan2(proj1[..., 1], proj1[..., 0])
    sd1 = np.degrees(np.sqrt(-2*np.log(np.clip(np.abs(np.mean(np.exp(1j*phase1), axis=1)), 1e-15, 1))))
    sd1[~np.all(np.linalg.norm(proj1, axis=2) > np.maximum(1., 2*cr1), axis=1)] = np.nan
    return dict(beta_h1=b1, beta_h2=b2, rmse_h1=r1, rmse_h2=r2,
                second_harmonic_rms_px=a2, harmonic_ratio=ratio, held_cycle_rmse_gain=gain,
                cycle_beta=cb, cycle_fit_rmse=cr, cycle_amplitude_rms_px=amplitude,
                cycle_amplitude_cv=cv, cycle_phase_sd_deg=phase_sd,
                cycle_h1_beta=cb1, cycle_h1_fit_rmse=cr1,
                cycle_h1_amplitude_cv=cv1, cycle_h1_phase_sd_deg=sd1), fold_rows


def coordination(features, phase, phase_valid, residual, matrix):
    norm = np.linalg.norm(features, axis=1)
    signal = norm/np.sqrt(2) > np.maximum(1., 2*residual)
    unit = features/np.maximum(norm[:, None], 1e-15)
    den = matrix@signal.astype(float)
    mean = (matrix@(unit*signal[:, None]))/np.maximum(den[:, None], 1e-30)
    similarity = np.sum(unit*mean, axis=1)
    count = (matrix.astype(bool))@signal.astype(int)
    similarity[(~signal) | (count < 6)] = np.nan
    z = np.exp(1j*phase)*phase_valid
    phase_weight = matrix@phase_valid.astype(float)
    local_z = (matrix@z)/np.maximum(phase_weight, 1e-30)
    pc = matrix.astype(bool)@phase_valid.astype(int)
    agreement = np.real(np.exp(-1j*phase)*local_z)
    spread = np.degrees(np.sqrt(-2*np.log(np.clip(np.abs(local_z), 1e-15, 1))))
    agreement[(~phase_valid) | (pc < 6)] = np.nan
    spread[pc < 6] = np.nan
    return dict(response_similarity=similarity, phase_agreement=agreement,
                neighbor_phase_spread_deg=spread, signal_valid=signal)


def distance_curves(xy, raw, relative, raw_valid, relative_valid):
    """Uniform random unordered pairs, binned by distance; bounded sample size."""
    rng = np.random.default_rng(20261125)
    pairs = rng.integers(0, len(xy), size=(600000, 2))
    pairs.sort(axis=1)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    i, j = pairs.T
    distance = np.linalg.norm(xy[i]-xy[j], axis=1)
    edges = np.array([0, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
    bucket = np.searchsorted(edges, distance, side="right")-1
    rows = []
    for name, f, good in (("raw", raw, raw_valid), ("relative", relative, relative_valid)):
        unit = f/np.maximum(np.linalg.norm(f, axis=1)[:, None], 1e-15)
        permutation = rng.permutation(len(xy))
        for control, u, valid in (("measured", unit, good), ("permuted", unit[permutation], good[permutation])):
            use = valid[i] & valid[j]
            sim = np.sum(u[i]*u[j], axis=1)
            for k in range(len(edges)-1):
                keep = use & (bucket == k)
                rows.append(dict(frame=name, control=control, lower_px=int(edges[k]), upper_px=int(edges[k+1]),
                                 pairs=int(keep.sum()), mean_similarity=float(sim[keep].mean()) if keep.any() else None))
    return rows, len(pairs)


def stats(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return dict(n=int(len(finite)), p05=float(np.percentile(finite, 5)) if len(finite) else None,
                median=float(np.median(finite)) if len(finite) else None,
                p95=float(np.percentile(finite, 95)) if len(finite) else None)


def comparison(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[good], b[good]
    return dict(n=int(good.sum()), spearman=float(spearmanr(aa, bb).statistic) if len(aa)>2 else None,
                median_absolute_difference=float(np.median(np.abs(aa-bb))) if len(aa) else None,
                median_ratio=float(np.median(bb/np.maximum(aa, 1e-15))) if len(aa) else None)


def run(args):
    started = time.monotonic()
    if args.output.exists():
        raise FileExistsError("Choose a fresh output directory; inputs and prior results are preserved")
    previous = json.loads((args.previous/"summary.json").read_text())
    run_dir = Path(previous["run"])
    source, tracks = Path(previous["source"]), run_dir/"tracks.npz"
    tracked = json.loads((run_dir/"run.json").read_text())
    if previous["nominal_hz"] != .5 or tracked["input_provenance"]["nominal_hz"] != .5:
        raise ValueError("This analysis is scoped to 0.5 Hz")
    paths = [source, tracks, args.previous/"analysis.npz", args.previous/"summary.json"]
    hashes = {str(p.resolve()): dt.sha256(p) for p in paths}
    if hashes[str(source.resolve())] != previous["source_sha256"] or hashes[str(tracks.resolve())] != previous["tracks_sha256"]:
        raise ValueError("Inputs changed since previous validation")
    with np.load(args.previous/"analysis.npz", allow_pickle=False) as p:
        prior = {k:p[k] for k in p.files if k in ["selected_point_id", "rigid_rotations", "rigid_translations",
                    "raw_beta", "relative_beta", "raw_rmse", "relative_rmse", "common_motion_axis",
                    "raw_phase", "relative_phase", "raw_phase_valid", "relative_phase_valid"]}
    ids = prior["selected_point_id"].astype(int)
    with np.load(tracks, allow_pickle=False) as a:
        observed = a["is_original_observation"]
        t = a["acquisition_time_seconds"][observed]
        points = a["tracks"][ids][:, observed].astype(float)
        confidence = a["confidence"][ids][:, observed].astype(float)
        visible = a["visible"][ids][:, observed]
        all_ids, all_xy = a["point_id"], a["query_xy"]
        eligibility = (a["visible"][:, observed].mean(1) >= .9) & a["visible"][:, 0]
    np.testing.assert_array_equal(ids, np.flatnonzero(eligibility))
    if len(t) != 64 or not np.all(np.diff(t) > 0):
        raise ValueError("Unexpected acquisition times")
    weights = confidence*visible
    rotations, translations = prior["rigid_rotations"], prior["rigid_translations"]
    relative = np.einsum("nti,tji->ntj", points-translations, rotations)
    reference = relative[:, 0]
    arrays = dict(point_id=all_ids, query_xy=all_xy, selected_point_id=ids, eligible=eligibility,
                  observation_input_frame_index=np.flatnonzero(observed), acquisition_time_seconds=t,
                  reference_xy=reference, rigid_rotations=rotations, rigid_translations=translations)
    rows, controls = {}, {}
    baseline = None
    baseline_mats = None
    for radius in (32, 64, 96):
        tick = time.monotonic()
        mats = operators(reference, radius)
        local = local_deformation(relative, weights, mats, radius)
        desc = local_descriptors(local, weights, t)
        arrays.update({f"r{radius}_{k}":v for k,v in desc.items()})
        rows[str(radius)] = dict(statistics={k:stats(v) for k,v in desc.items() if v.ndim == 1},
                                valid_observation_fraction=float(local["valid"].mean()),
                                effective_neighbors=stats(local["effective_neighbors"][:, 0]),
                                directed_edges=mats[0].nnz,
                                sparse_bytes=sum(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes for m in mats),
                                seconds=time.monotonic()-tick)
        if radius == 64:
            baseline, baseline_mats = local, mats
            arrays.update({"r64_"+k:v for k,v in local.items()})
        print(f"Local deformation radius {radius}: {rows[str(radius)]['seconds']:.2f}s", flush=True)
    metrics = ["strain_rms", "nonaffine_rms_px", "areal_amplitude"]
    for radius in (32, 96):
        controls[f"radius_{radius}_vs_64"] = {k:comparison(arrays["r64_"+k], arrays[f"r{radius}_"+k]) for k in metrics}
    # Complementary checkerboard support sets; all centers retained.
    parity = checkerboard(all_xy[ids])
    if min(np.bincount(parity, minlength=2)) < len(ids)*.4:
        raise ValueError("Checkerboard support split is unexpectedly imbalanced")
    controls["checkerboard_support_counts"] = np.bincount(parity).tolist()
    support_results = []
    for color in (0, 1):
        mats = operators(reference, 64, support=parity == color)
        result = local_deformation(relative, weights, mats, 64)
        desc = local_descriptors(result, weights, t)
        support_results.append(desc)
        controls[f"checkerboard_{color}"] = {k:comparison(arrays["r64_"+k], desc[k]) for k in metrics}
        for k in metrics:
            arrays[f"checkerboard_{color}_{k}"] = desc[k]
    controls["disjoint_support_agreement"] = {k:comparison(support_results[0][k], support_results[1][k]) for k in metrics}
    strict_weights = weights*(confidence >= .8)
    strict = local_descriptors(local_deformation(relative, strict_weights, baseline_mats, 64), strict_weights, t)
    controls["confidence_0p8"] = {k:comparison(arrays["r64_"+k], strict[k]) for k in metrics}
    for k in metrics:
        arrays["strict_"+k] = strict[k]
    patch = local_descriptors(local_deformation(relative, weights, baseline_mats, 64, free_translation=True), weights, t)
    controls["free_neighborhood_translation"] = {k:comparison(arrays["r64_"+k], patch[k]) for k in metrics}
    controls["free_neighborhood_translation_statistics"] = {k:stats(patch[k]) for k in metrics}
    for k, value in patch.items():
        arrays["patch_"+k] = value
    # Independent frame-invariance check on real trajectories, same support/weights.
    raw_mats = operators(points[:, 0], 64)
    raw_local = local_deformation(points, weights, raw_mats, 64)
    controls["rigid_frame_invariance"] = dict(
        max_strain_difference=float(np.nanmax(np.abs(raw_local["E"]-baseline["E"]))),
        max_d2_difference_px2=float(np.nanmax(np.abs(raw_local["d2"]-baseline["d2"]))))
    if controls["rigid_frame_invariance"]["max_strain_difference"] > 1e-8:
        raise ArithmeticError("Rigid invariance failed")
    del raw_local, raw_mats, support_results, strict, result, mats, local
    print("Spatial controls and rigid-frame check complete", flush=True)
    returns = cycle_returns(relative, weights, t, prior["relative_beta"])
    arrays.update({"cycle_"+k:v for k,v in returns.items()})
    configuration = cycle_configuration(relative, returns, baseline_mats[0])
    arrays.update({"cycle_"+k:v for k,v in configuration.items()})
    waveform_rows = {}
    coord = {}
    for frame, p in (("raw", points), ("relative", relative)):
        ell = ellipse(prior[frame+"_beta"], prior[frame+"_rmse"])
        arrays.update({frame+"_"+k:v for k,v in ell.items()})
        wave, folds = waveform(p, weights, t, prior["common_motion_axis"])
        arrays.update({frame+"_"+k:v for k,v in wave.items()})
        waveform_rows[frame] = dict(statistics={k:stats(v) for k,v in wave.items() if v.ndim == 1},
                                   cycle_holdouts=folds, second_harmonic_improves_fraction=float((wave["held_cycle_rmse_gain"] > 0).mean()))
        f = prior[frame+"_beta"][:, 2:].reshape(len(ids), 4)
        coord[frame] = coordination(f, prior[frame+"_phase"], prior[frame+"_phase_valid"],
                                    prior[frame+"_rmse"], baseline_mats[0])
        arrays.update({frame+"_"+k:v for k,v in coord[frame].items()})
        print(f"{frame}: ellipse, coordination, harmonics and four-cycle diagnostics complete", flush=True)
    curves, sampled_pairs = distance_curves(reference, prior["raw_beta"][:, 2:].reshape(len(ids), 4),
                prior["relative_beta"][:, 2:].reshape(len(ids), 4), coord["raw"]["signal_valid"], coord["relative"]["signal_valid"])
    # Leave-one-complete-cycle-out stability of the local strain coefficients.
    stability = []
    for cycle in range(4):
        w = weights.copy()
        hold = (t-t[0] >= 2*cycle) & (t-t[0] < 2*(cycle+1))
        w[:, hold] = 0
        desc = local_descriptors(baseline, w, t)
        stability.append(dict(cycle=cycle, **comparison(arrays["r64_strain_rms"], desc["strain_rms"])))
        arrays[f"omit_cycle_{cycle}_strain_rms"] = desc["strain_rms"]
    controls["strain_cycle_omission"] = stability
    controls["return_interpolation_correction"] = comparison(returns["return_rms_px"], returns["corrected_return_rms_px"])
    methods = dict(
        scope="0.5 Hz only; six continuous feature families; no new clustering or cell labels",
        units="Source-image pixels and acquisition seconds; strain dimensionless; axes x right/y down; no physical length calibration assumed",
        eligibility="Same prior 9736 tracks: visible initially and >=90% of 64 acquired frames; zero weight when invisible",
        registration="Reuse prior proper rigid transforms, preserving scale/shear; tissue-relative frame, not isolated camera motion",
        neighborhoods="Fixed first-observation positions (not query seeds), radii 32/64/96 px; all neighbors, excluding center; Gaussian sigma=radius/2",
        local_fit="Weighted center-relative least squares d_ij(t)=F_i(t)d_ij(0); weights confidence_j(0)*confidence_j(t)*Gaussian; no local robust reweighting",
        support="Center visible at both times; effective neighbor count >=12, 2x2 Gram condition <=25, det(F)>0; >=90% valid times for scalar local descriptors",
        strain="Green-Lagrange E=(F.T F-I)/2; packed [Exx,Eyy,sqrt(2)*Exy]; intercept+trend+0.5Hz vector Huber fit; RMS Frobenius norm of fitted oscillatory tensor",
        principal_strains="Max extension/min compression and extension axis from 128 phase samples of fitted oscillatory E, excluding offset/trend; extension/compression extrema mirror by construction for this first harmonic. Axis requires strain RMS>=2*fit residual and principal eigenvalue gap>max(2*fit residual,1e-10), preventing isotropic-direction artifacts",
        area_rotation="Projected area det(F)-1; proper polar rotation atan2(F21-F12,F11+F22); first-harmonic amplitudes",
        nonaffinity="Weighted D2min mean squared center-relative local affine residual; reported sqrt(weighted temporal mean), px, reference first frame",
        cycle_return="50-ish overlapping t->t+2s intervals, exact source timestamps; endpoints linearly bracketed using acquired samples; no extrapolation; >=80% interval coverage",
        cycle_bias="Both uncorrected and first-harmonic interpolation-bias-corrected return vectors saved; linear drift retained; correction assumes fitted fundamental, not ground truth",
        cycle_configuration="Same fixed64px neighbors; compare neighbor-relative vectors at each interval start and interpolated end; RMS configuration return, interval Green-Lagrange strain and interval D2min. Interpolation correction not applied to these neighborhood measures",
        coordination="Gaussian-weighted neighboring normalized 4D response dot product; circular projected-phase spread/relative agreement; >=6 signal-qualified neighbors; no cell membership assumed",
        distance_curve="Up to 600000 uniform random unordered point pairs, deduplicated; binned cosine similarity; raw/relative and shuffled-response controls; no forced correlation-length fit",
        ellipse="SVD of 2x2 [cos,sin] matrix; major/minor amplitudes, ratio, unoriented axis mod180; ratio requires major>max(1px,2*fit RMSE), axis also ratio<=0.85",
        waveform="Robust intercept+trend+0.5Hz+1Hz fits, radial Huber IRLS4; second/fundamental vector RMS ratio, gated fundamental>max(1px,2*residual); 4 omitted 2s blocks compare held-out errors",
        cycle_variability="Separate intercept+trend+0.5Hz+1Hz fit to each of four complete 2s blocks; first-harmonic RMS-amplitude sample CV and common-axis circular phase SD; all4 cycles must pass signal gates; partial fifth omitted here only. First-harmonic-only per-cycle fits retained as sensitivity controls because omitted harmonics can cause apparent cycle variability",
        signal_gates="Heuristic amplitude/residual gates, not statistical significance or confidence intervals",
        spatial_controls="32/64/96px radii; complementary checkerboard neighbor sets at64px; confidence>=0.8; identical proper-rigid-frame invariants. Additional64px affine fit with free neighborhood translation checks dependence on the center's motion, particularly at asymmetric edge neighborhoods; its residual is a patch affine residual, not classic center-relative D2min",
        efficiency="Sparse moments applied to all64 times; bounded pair sampling; four CPU threads; no dense N*N matrix or GPU; C++ pipeline untouched",
        limitations=["Image tracers are not cell/nuclear centroids; no measured cell rearrangements or cell boundaries",
                     "2D projected deformation, not 3D volume, stiffness, viscosity, force or dissipated energy",
                     "TAP predictions at acquired times still depend on the interpolated inference video",
                     "Spatially and temporally correlated tracking errors can mimic smooth strains and coordination",
                     "Round-trip disagreement is a diagnostic, not a calibrated noise SD",
                     "Four cycles and thousands of tracers are not independent biological replicates",
                     "Non-affinity includes smooth deformation curvature at finite neighborhood radius",
                     "Harmonics may originate in forcing, imaging or tracking; no actuator reference to identify material nonlinearity",
                     "High phase agreement can reflect common forcing; residual phase flips can result from bulk subtraction"],
        references=["https://pmc.ncbi.nlm.nih.gov/articles/PMC9287486/",
                    "https://pmc.ncbi.nlm.nih.gov/articles/PMC4191098/",
                    "https://pubmed.ncbi.nlm.nih.gov/30185907/"])
    report = dict(schema=1, input_hashes=hashes, previous_analysis=str(args.previous.resolve()),
                  source=str(source.resolve()), tracks=str(tracks.resolve()), eligible_points=len(ids), total_points=len(all_ids),
                  acquired_observations=len(t), span_seconds=float(t[-1]-t[0]), nominal_hz=.5,
                  full_cycles=4, primary_radius_px=64, radii=rows, controls=controls,
                  cycle_return={k:stats(v) for k,v in returns.items() if v.shape == (len(ids),)},
                  cycle_configuration={k:stats(v) for k,v in configuration.items() if v.shape == (len(ids),)},
                  waveform=waveform_rows, sampled_distance_pairs=sampled_pairs,
                  coordination={f:{k:stats(v) for k,v in c.items() if k != "signal_valid"} for f,c in coord.items()},
                  ellipse={f:{k:stats(arrays[f+"_"+k]) for k in ("major_px", "minor_px", "ellipse_ratio", "ellipse_axis_deg")} for f in ("raw", "relative")},
                  cpu_threads=4, analysis_seconds=time.monotonic()-started,
                  script_sha256=dt.sha256(Path(__file__)),
                  versions={n:importlib.metadata.version(n) for n in ("numpy", "scipy", "matplotlib", "threadpoolctl")})
    for path, checksum in hashes.items():
        if dt.sha256(path) != checksum:
            raise RuntimeError("An input changed during the analysis")
    args.output.mkdir(parents=True)
    dt.atomic_npz(args.output/"features.npz", **arrays)
    dt.atomic_json(args.output/"summary.json", report)
    dt.atomic_json(args.output/"methods.json", methods)
    with (args.output/"distance_curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    columns = {k:v for k,v in arrays.items() if v.shape == (len(ids),) and k not in ("selected_point_id",)}
    with (args.output/"point_features.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        names = list(columns)
        writer.writerow(["point_id", "query_x_px", "query_y_px", "eligible"]+names)
        lookup = {int(pid):i for i,pid in enumerate(ids)}
        for pid, xy in zip(all_ids, all_xy):
            i = lookup.get(int(pid))
            values = [columns[k][i] for k in names] if i is not None else [""]*len(names)
            writer.writerow([pid, *xy, int(i is not None)]+values)
    print(json.dumps({"output":str(args.output), "analysis_seconds":report["analysis_seconds"],
                      "baseline":rows["64"]["statistics"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args)


if __name__ == "__main__":
    main()
