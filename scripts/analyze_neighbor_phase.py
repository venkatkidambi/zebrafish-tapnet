"""Native 0.5 Hz point-motion phase relative to neighbors and a fixed crop cohort."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import dense_track as dt
import full_tissue_mechanics as fm
import motion_features as mf
from check_full_tissue import load_condition, dist

ROOT = Path("output/native_crop/0p5_hz_full_tissue")
RADII = (16, 32, 48)
FREQUENCY = .5


def wrap(angle):
    """Signed angle in radians, positive = later for cos(w*t-phase)."""
    return (angle + np.pi) % (2*np.pi) - np.pi


def fit_motion(points, weights, times, axis, keep=None):
    if keep is None:
        keep = np.ones(len(times), bool)
    weights = weights*keep[None]
    # A constant origin change must not affect the phase.
    projected = (points-points[:, :1]) @ axis
    beta, residual = mf.regress(projected[..., None], weights, mf.basis(times), residual_floor=.05)
    beta = beta[..., 0]
    fraction = (weights > 0).sum(1)/keep.sum()
    beta[fraction < .9] = np.nan
    residual[fraction < .9] = np.nan
    z = beta[:, 2] + 1j*beta[:, 3]
    return dict(beta=beta, z=z, amplitude=np.abs(z), residual=residual, valid_fraction=fraction)


def neighbor_graph(reference, radius):
    pairs = cKDTree(reference).query_pairs(radius, output_type="ndarray")
    delta = reference[pairs[:, 0]]-reference[pairs[:, 1]]
    distance = np.linalg.norm(delta, axis=1)
    keep = distance > 1e-9
    pairs, distance = pairs[keep], distance[keep]
    weights = np.exp(-2*(distance/radius)**2)
    row = np.r_[pairs[:, 0], pairs[:, 1]]
    col = np.r_[pairs[:, 1], pairs[:, 0]]
    return sparse.csr_matrix((np.r_[weights, weights], (row, col)), shape=(len(reference),)*2)


def neighbor_metrics(z, valid, graph, minimum=6, minimum_resultant=.5, error_angle=None, center_valid=None):
    """Self-excluded, distance-weighted circular reference; fixed material neighbors.

    Agreement compares the center to each neighbor; neighbor concentration alone
    cannot distinguish an anti-phase center from an in-phase center.
    """
    valid = valid & np.isfinite(z) & (np.abs(z) > 1e-10)
    centers = valid if center_valid is None else center_valid & np.isfinite(z) & (np.abs(z) > 1e-10)
    unit = np.zeros(len(z), complex)
    unit[valid] = z[valid]/np.abs(z[valid])
    center_unit = np.zeros(len(z), complex)
    center_unit[centers] = z[centers]/np.abs(z[centers])
    total = np.asarray(graph @ valid.astype(float))
    count = np.asarray(graph.astype(bool) @ valid.astype(int))
    mean = (graph @ unit)/np.maximum(total, 1e-30)
    resultant = np.minimum(np.abs(mean), 1.)
    agreement = np.real(center_unit*np.conj(mean))
    lag = wrap(np.angle(center_unit)-np.angle(mean))
    enough = centers & (count >= minimum)
    defined = enough & (resultant >= minimum_resultant)
    lag[~defined] = np.nan
    agreement[~enough] = np.nan
    sensitivity = np.full(len(z), np.nan)
    if error_angle is not None:
        # If each coefficient is within the observed sensitivity radius, this
        # bounds changes of the circular reference. Not a statistical interval.
        chord = np.zeros(len(z))
        chord[valid] = 2*np.sin(error_angle[valid]/2)
        mean_error = (graph @ chord)/np.maximum(total, 1e-30)
        stable = defined & (mean_error < resultant)
        sensitivity[stable] = np.minimum(np.pi, error_angle[stable] +
            np.arcsin(np.clip(mean_error[stable]/resultant[stable], 0, 1)))
        sensitivity[defined & ~stable] = np.pi
    return dict(lag_rad=lag, agreement=agreement, neighbor_resultant=resultant,
                neighbor_count=count, reference_defined=defined, sensitivity_rad=sensitivity)


def analyze(root, replace=False):
    start = time.monotonic()
    out = root/"mechanics/neighbor_phase"
    out.mkdir(exist_ok=True)
    if (out/"summary.json").exists() and not replace:
        raise FileExistsError("Use --replace to revise the derived phase analysis")
    folder = root/"dense/acquired"
    verification = json.loads((folder/"verification.json").read_text())
    for name, digest in verification["output_sha256"].items():
        assert dt.sha256(folder/name) == digest, name
    prep = json.loads((root/"preparation.json").read_text())
    assert dt.sha256(root/"selection.npz") == prep["output_sha256"]["selection.npz"]
    selection = dict(np.load(root/"selection.npz"));times = selection["times"]
    selection["tissue_allowance"] = np.stack([distance_transform_edt(~m) <= 8 for m in selection["tissue_masks"]])
    data = {name:load_condition(root, "dense", "acquired", name) for name in
            ["baseline", "plus8", "minus8", "frozen", "translation", "affine"]}
    weights = {name:[fm.observation_weights(d, selection, name in ("baseline", "plus8", "minus8"))
                     for d in tiles] for name, tiles in data.items()}
    canonical = load_condition(root, "dense", "acquired", "baseline", True)
    np.testing.assert_array_equal(canonical["selection_index"], np.arange(len(selection["point_id"])))
    n = len(selection["point_id"])
    global_ids = np.load(root/"mechanics/global.npz")["selection_index"]
    # Same constant, always-qualified tissue cohort as the existing mechanics.
    global_trace = canonical["tracks"][global_ids].mean(0)
    global_trace -= global_trace[:1]
    global_beta = np.linalg.lstsq(mf.basis(times), global_trace, rcond=None)[0]
    _, singular, vt = np.linalg.svd(global_beta[2:])
    axis = vt[0]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    global_projected = global_beta @ axis
    global_z = global_projected[2] + 1j*global_projected[3]
    if abs(global_z) < 1:
        raise ValueError("Crop reference has insufficient projected oscillation")
    owner = selection["owner_tile"]
    tile_fits = []
    fields = {key:np.full(n, np.nan) for key in ["amplitude", "residual", "valid_fraction", "origin_error",
        "control_error", "confidence_error", "cycle_error"]}
    z = np.full(n, np.nan+1j*np.nan)
    beta = np.full((n, 4), np.nan)
    all_weights = np.zeros((n, len(times)))
    alternatives = {name:np.full(n, np.nan+1j*np.nan) for name in ["plus8", "minus8", "high_confidence", *[f"omit_cycle{k}" for k in range(4)]]}
    for tile in range(4):
        base = data["baseline"][tile];ids = base["selection_index"]
        take = owner[ids] == tile;ii = ids[take];w = weights["baseline"][tile]
        fits = {name:fit_motion(data[name][tile]["tracks"], weights[name][tile], times, axis)
                for name in ("baseline", "plus8", "minus8")}
        b = fits["baseline"];tile_fits.append(b)
        z[ii] = b["z"][take];beta[ii] = b["beta"][take];all_weights[ii] = w[take]
        for key in ["amplitude", "residual", "valid_fraction"]:
            fields[key][ii] = b[key][take]
        fields["origin_error"][ii] = np.maximum.reduce([np.abs(b["z"]-fits[name]["z"])[take] for name in ("plus8", "minus8")])
        errors = []
        for name in ("frozen", "translation", "affine"):
            d = data[name][tile]
            error = d["tracks"]-d["truth"]
            # Frozen control contains 33 copies; moving controls contain64.
            # Use their actual saved lengths, never pad synthetic observations.
            cw = weights[name][tile]
            fit = fit_motion(error, cw, times[:error.shape[1]], axis)
            projected_error = (error-error[:, :1]) @ axis
            rms = np.sqrt(np.sum(cw*projected_error**2, axis=1)/np.maximum(cw.sum(1), 1))
            errors.append(np.maximum(fit["amplitude"], np.sqrt(2)*rms)[take])
        fields["control_error"][ii] = np.maximum.reduce(errors)
        high = fit_motion(base["tracks"], w*(base["confidence"] >= .8), times, axis)
        fields["confidence_error"][ii] = np.abs(b["z"]-high["z"])[take]
        alternatives["high_confidence"][ii] = high["z"][take]
        cycles = []
        for cycle in range(4):
            keep = ~((times >= 2*cycle) & (times < 2*(cycle+1)))
            c = fit_motion(base["tracks"], w, times, axis, keep)
            cycles.append(np.abs(b["z"]-c["z"])[take])
            alternatives[f"omit_cycle{cycle}"][ii] = c["z"][take]
        fields["cycle_error"][ii] = np.maximum.reduce(cycles)
        for name in ("plus8", "minus8"):
            alternatives[name][ii] = fits[name]["z"][take]
    context = np.zeros(n);context_count = np.zeros(n, int)
    for tile, fit in enumerate(tile_fits):
        ids = data["baseline"][tile]["selection_index"]
        difference = np.abs(z[ids]-fit["z"])
        good = (owner[ids] != tile) & np.isfinite(difference)
        context[ids[good]] = np.maximum(context[ids[good]], difference[good])
        context_count[ids[good]] += 1
    expected = selection["tile_membership"].sum(0) > 1
    context[(context_count == 0) & expected] = np.nan
    floor = np.maximum.reduce([fields[k] for k in ["origin_error", "control_error", "confidence_error", "cycle_error"]]+[context])
    identifiable = selection["reference_tissue"] & np.isfinite(z) & (fields["valid_fraction"] >= .9)
    identifiable &= fields["amplitude"] > np.maximum(1., 2*fields["residual"])
    tested = identifiable & np.isfinite(floor) & (fields["amplitude"] > 2*floor)
    supported = tested & (context_count > 0)
    error_angle = np.full(n, np.nan)
    error_angle[tested] = np.arcsin(np.clip(floor[tested]/fields["amplitude"][tested], 0, 1))
    global_display_lag = wrap(np.angle(z)-np.angle(global_z));global_display_lag[~identifiable] = np.nan
    global_lag = global_display_lag.copy();global_lag[~tested] = np.nan
    displayed = canonical["visible"] & (canonical["model_edge_distance"] >= 16)
    displayed &= ((canonical["tracks"] >= 0) & (canonical["tracks"] < 512)).all(-1)
    cohort = displayed.any(1) & selection["reference_tissue"]
    arrays = dict(point_id=selection["point_id"], times=times, axis=axis, global_cohort=global_ids,
        global_trace=global_trace, global_projected_trace=global_trace @ axis, global_z=np.array(global_z),
        beta=beta, z=z, observation_weights=all_weights, eligible=cohort, identifiable=identifiable,
        tested=tested, supported=supported, context_count=context_count, context_error=context,
        coefficient_sensitivity=floor, phase_sensitivity_rad=error_angle, global_lag_rad=global_lag,
        global_display_lag_rad=global_display_lag, **fields)
    scales = {};graphs = {}
    for radius in RADII:
        graph = neighbor_graph(selection["query_xy"], radius);graphs[radius] = graph
        metrics = neighbor_metrics(z, tested, graph, error_angle=error_angle)
        for key, value in metrics.items():
            arrays[f"r{radius}_{key}"] = value
        descriptive = neighbor_metrics(z, tested, graph, center_valid=identifiable)
        for key in ("lag_rad", "agreement"):
            arrays[f"r{radius}_display_{key}"] = descriptive[key]
        # Fixed neighbor identities and weights for perturbation comparisons.
        fixed = graph.multiply(tested[None, :]).tocsr()
        supported_fraction = (graph @ supported.astype(float))/np.maximum(graph @ tested.astype(float), 1e-30)
        arrays[f"r{radius}_supported_neighbor_fraction"] = supported_fraction
        changes = []
        for name, other in alternatives.items():
            finite = np.isfinite(other) & (np.abs(other) > 1e-10)
            same = (fixed.astype(bool) @ (~finite).astype(int)) == 0
            changed = neighbor_metrics(other, tested & finite, fixed)
            delta = np.abs(wrap(changed["lag_rad"]-metrics["lag_rad"]))
            delta[~same] = np.nan
            changes.append(delta)
        sensitivity = np.maximum.reduce(changes)
        arrays[f"r{radius}_measured_lag_sensitivity_rad"] = sensitivity
        ok = cohort & np.isfinite(metrics["lag_rad"])
        robust = ok & np.isfinite(sensitivity) & np.isfinite(metrics["sensitivity_rad"])
        nonzero = robust & (np.abs(metrics["lag_rad"]) > np.maximum(sensitivity, metrics["sensitivity_rad"]))
        scales[str(radius)] = dict(radius_um=radius*prep["pixel_um"],undirected_edges=int(graph.nnz//2),
            points_with_neighbor_phase=int(ok.sum()), neighbor_count=dist(metrics["neighbor_count"][ok]),
            descriptive_centers_with_neighbor_phase=int((cohort & np.isfinite(descriptive["lag_rad"])).sum()),
            absolute_lag_degrees=dist(np.degrees(np.abs(metrics["lag_rad"][ok]))),
            agreement=dist(metrics["agreement"][cohort]),
            sensitivity_envelope_degrees=dist(np.degrees(metrics["sensitivity_rad"][ok])),
            measured_perturbation_degrees=dist(np.degrees(sensitivity[ok])),
            above_sensitivity_envelope_count=int(nonzero.sum()), fully_compared_count=int(robust.sum()))
    dt.atomic_npz(out/"phase_fields.npz", **arrays)
    graph = graphs[32];pairs = sparse.triu(graph, k=1).tocoo()
    good = tested[pairs.row] & tested[pairs.col] & (cohort[pairs.row] | cohort[pairs.col])
    i, j = pairs.row[good], pairs.col[good]
    lag = wrap(np.angle(z[i])-np.angle(z[j]))
    dt.atomic_npz(out/"neighbor_pairs.npz", point_i=i, point_j=j, phase_i_minus_j_rad=lag,
        distance_px=np.linalg.norm(selection["query_xy"][i]-selection["query_xy"][j], axis=1),weight=pairs.data[good])
    with (out/"point_phase.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["point_id", "reference_x_px", "reference_y_px", "tested", "alternate_context_supported", "amplitude_px",
            "neighbor_count", "neighbor_phase_lag_deg", "neighbor_phase_lag_ms", "neighbor_agreement", "neighbor_resultant",
            "phase_vs_crop_deg", "local_sensitivity_envelope_deg", "local_perturbation_deg",
            "descriptive_neighbor_phase_deg", "descriptive_neighbor_agreement", "descriptive_phase_vs_crop_deg"])
        for k in np.flatnonzero(cohort):
            local = arrays["r32_lag_rad"][k]
            writer.writerow([int(selection["point_id"][k]), *selection["query_xy"][k], bool(tested[k]), bool(supported[k]),
                fields["amplitude"][k], int(arrays["r32_neighbor_count"][k]), np.degrees(local), local/(2*np.pi*FREQUENCY)*1000,
                arrays["r32_agreement"][k], arrays["r32_neighbor_resultant"][k], np.degrees(global_lag[k]),
                np.degrees(arrays["r32_sensitivity_rad"][k]), np.degrees(arrays["r32_measured_lag_sensitivity_rad"][k]),
                np.degrees(arrays["r32_display_lag_rad"][k]), arrays["r32_display_agreement"][k], np.degrees(global_display_lag[k])])
    sources = [Path(__file__), Path(mf.__file__), Path(fm.__file__), Path("scripts/check_full_tissue.py"),
        root/"selection.npz", root/"preparation.json", root/"mechanics/global.npz", folder/"verification.json", *sorted(folder.glob("*.npz"))]
    summary = dict(seconds=time.monotonic()-start, frequency_hz=FREQUENCY, pixel_um=prep["pixel_um"],
        acquired_observations=len(times), duration_s=float(times[-1]-times[0]), global_cohort_points=len(global_ids),
        synthetic_control_frames={name:data[name][0]["tracks"].shape[1] for name in ("frozen", "translation", "affine")},
        common_axis_xy=axis.tolist(), common_axis_clockwise_degrees=float(np.degrees(np.arctan2(axis[1],axis[0]))),
        global_projected_amplitude_px=float(abs(global_z)), global_harmonic_minor_major_ratio=float(singular[1]/singular[0]),
        points_ever_in_crop=int(cohort.sum()), identifiable_in_crop=int((identifiable&cohort).sum()),
        tested_in_crop=int((tested&cohort).sum()), alternate_context_supported_in_crop=int((supported&cohort).sum()),
        scales=scales, pair_count=len(i), pair_absolute_phase_degrees=dist(np.degrees(np.abs(lag))),
        pair_within_10_degrees_fraction=float(np.mean(np.abs(lag)<np.deg2rad(10))) if len(i) else None,
        methods=dict(signal="Signed displacement along ONE fixed common oscillation axis; fitted intercept, linear trend, cos(pi*t), sin(pi*t). No magnitude/speed phase, individual-axis flipping, bulk subtraction or interpolated measurements.",
            phase="z=cosine coefficient + i*sine coefficient; displacement=A*cos(pi*t-phase). Positive wrapped point-minus-reference phase means later peak. Delay=phase/(2*pi*0.5), modulo 2s; +/-180 degrees is ambiguous lead/lag.",
            reference="Self-excluded Gaussian-distance weighted CIRCULAR mean of qualified neighbor phases, in fixed initial neighborhoods. Neighbor phases have equal amplitude weighting; weak signals are gated before averaging. Primary radius32px;16/48px sensitivity scales. >=6 neighbors; resultant>=0.5 for a defined mean phase.",
            agreement="Mean cos(point phase - each neighbor phase), distance weighted: +1 in phase, -1 anti-phase, 0 quadrature or mixed/canceling phases. This is not spectral coherence, causal coupling or a count of cells.",
            global_reference="Mean trajectory of the fixed 2566-point mechanics reference cohort. Common axis is the major axis of its fitted 0.5Hz oscillation; its sign is fixed to the largest positive image-coordinate component. No force/camera synchronization is assumed.",
            signal_gates="At least90% eligible acquired observations, projected amplitude>1native pixel and >2fit residual RMS. Also >2max coefficient sensitivity across +/-8window shifts, known-control tracking errors, confidence>=0.8, four leave-one-complete-cycle-out fits, and alternate native windows where expected. Missing required checks never pass. Context-unavailable single-window points remain provisional.",
            sensitivity="Observed coefficient perturbations give an operational sensitivity envelope, NOT a confidence interval. Neighbor phase reference sensitivity propagates chord-distance bounds. Direct real-data perturbation comparisons keep the same neighbors and fail if any required neighbor fit is missing.",
            descriptive_display="Additional identifiable center fits are shown with failed/incomplete control support marked. They never enter the tested neighbor reference or the reported tested-subset conclusions. Undefined/weak center phases and incoherent or undersampled neighbor references remain unavailable.",
            interpretation="Whole-record phases, not framewise instantaneous lags. Agreement can be driven by common imposed motion and spatially correlated tracking errors. Opposite signed response may reflect geometry/polarity, not a propagation delay. No propagation speed, viscoelastic modulus, force lag, independent replicates or single-cell coupling is inferred."),
        input_sha256={str(p.resolve()):dt.sha256(p) for p in sources},
        output_sha256={p.name:dt.sha256(p) for p in [out/"phase_fields.npz", out/"neighbor_pairs.npz", out/"point_phase.csv"]})
    dt.atomic_json(out/"summary.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("input_sha256", "output_sha256", "methods")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT);parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        analyze(args.root, args.replace)
