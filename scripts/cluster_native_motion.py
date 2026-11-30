"""Per-track PCA/phase and sparse, connected, diameter-bounded motion clusters."""
from __future__ import annotations
import argparse
import csv
import heapq
import json
import os
from pathlib import Path
import time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import dense_track as dt
import full_tissue_mechanics as fm
import motion_features as mf
from check_full_tissue import load_condition, dist

ROOT = Path("output/native_crop/0p5_hz_full_tissue")
DIAMETER_UM = 12.
LINK_UM = 3.5
AXIS_DEG = 10.
PHASE_DEG = 10.
MIN_POINTS = 4


def track_features(points, weights, times, sign_axis, keep=None):
    """Mean-centered, unscaled per-track 2D PCA, then signed-PC phase at0.5Hz.

    PCA retains the observed trajectory, including drift. The harmonic fit
    includes an intercept and linear trend. No bulk subtraction or whitening.
    """
    if keep is None:
        keep = np.ones(len(times), bool)
    w = weights*keep[None]
    count = w.sum(1)
    mean = np.einsum("nt,nti->ni", w, points)/np.maximum(count[:, None], 1.)
    centered = points-mean[:, None]
    cov = np.einsum("nt,nti,ntj->nij", w, centered, centered)/np.maximum(count-1, 1)[:, None, None]
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, :, 1]
    flip = axis @ sign_axis < 0
    axis[flip] *= -1
    undefined = (count < 8) | (values[:, 1] <= 1e-10)
    axis[undefined] = np.nan
    fraction = values[:, 1]/np.maximum(values.sum(1), 1e-30)
    projected = np.einsum("nti,ni->nt", points-points[:, :1], axis)
    beta, residual = mf.regress(projected[..., None], w, mf.basis(times), residual_floor=.05)
    beta = beta[..., 0]
    z = beta[:, 2]+1j*beta[:, 3]
    valid_fraction = count/keep.sum()
    usable = (~undefined) & (valid_fraction >= .9) & (fraction >= .85)
    usable &= np.isfinite(z) & (np.abs(z) > np.maximum(1., 2*residual))
    return dict(axis=axis, eigenvalues=values[:, ::-1], pca_fraction=fraction,
        covariance=cov, mean_position=mean, beta=beta, z=z, amplitude=np.abs(z),
        phase_rad=np.angle(z), residual=residual, valid_fraction=valid_fraction, usable=usable)


def motion_difference(axis_a, z_a, axis_b, z_b):
    """Axial angle and phase difference invariant to coupled PCA/score sign flips."""
    dot = np.sum(axis_a*axis_b, axis=-1)
    cross = axis_a[..., 0]*axis_b[..., 1]-axis_a[..., 1]*axis_b[..., 0]
    angle = np.degrees(np.arctan2(np.abs(cross), np.abs(dot)))
    sign = np.where(dot < 0, -1., 1.)
    phase = np.degrees(np.abs(np.angle(z_a*np.conj(z_b)*sign)))
    return angle, phase


def spatial_pairs(reference, trajectories, visible, pixel, maximum_um):
    """Sparse candidates; bound separation at every jointly visible observation."""
    pairs = cKDTree(reference).query_pairs(maximum_um/pixel, output_type="ndarray")
    initial = np.linalg.norm(reference[pairs[:, 0]]-reference[pairs[:, 1]], axis=1)*pixel
    maximum = initial.copy();common_fraction = np.zeros(len(pairs))
    for start in range(0, len(pairs), 4096):
        stop = min(start+4096, len(pairs));i, j = pairs[start:stop].T
        common = visible[i] & visible[j]
        delta = trajectories[i]-trajectories[j]
        distance = np.sqrt(np.sum(delta*delta, axis=-1))*pixel
        maximum[start:stop] = np.maximum(initial[start:stop], np.where(common, distance, 0).max(1))
        common_fraction[start:stop] = common.mean(1)
    return pairs, initial, maximum, common_fraction


def bounded_complete(n, pairs, distance, contact, minimum_points=MIN_POINTS):
    """Sparse complete linkage with required local connectivity and cut at1.

    Missing pair = incompatible. Each merge needs ALL cross-pairs <=1 and at
    least one local contact. This prevents single-link chaining across tissue.
    Graph intersections implement complete/max linkage without a dense matrix.
    """
    adjacency = {i:{} for i in range(n)}
    members = {i:[i] for i in range(n)}
    queue = []
    for (i, j), value, touch in zip(pairs, distance, contact):
        if not np.isfinite(value) or value > 1+1e-12:
            continue
        i, j = int(i), int(j);entry = (float(value), bool(touch))
        adjacency[i][j] = entry;adjacency[j][i] = entry
        if touch:
            heapq.heappush(queue, (float(value), i, j))
    next_id = n;trace = []
    while queue:
        value, a, b = heapq.heappop(queue)
        if a not in members or b not in members:
            continue
        left, right = adjacency[a], adjacency[b]
        neighbors = sorted(left.keys() & right.keys())
        new = {}
        for c in neighbors:
            new[c] = (max(left[c][0], right[c][0]), left[c][1] or right[c][1])
        for c in left.keys() | right.keys():
            if c not in (a, b):
                adjacency[c].pop(a, None);adjacency[c].pop(b, None)
        members[next_id] = members.pop(a)+members.pop(b)
        trace.append((a, b, value, len(members[next_id])))
        del adjacency[a], adjacency[b]
        adjacency[next_id] = new
        for c, entry in new.items():
            adjacency[c][next_id] = entry
            if entry[1]:
                heapq.heappush(queue, (entry[0], min(c, next_id), max(c, next_id)))
        next_id += 1
    groups = sorted((np.array(sorted(v), int) for v in members.values()), key=lambda x:int(x[0]))
    raw = np.full(n, -1, int);labels = np.full(n, -1, int);cluster = 0
    for k, group in enumerate(groups):
        raw[group] = k
        if len(group) >= minimum_points:
            labels[group] = cluster;cluster += 1
    return labels, raw, np.asarray(trace, float).reshape(-1, 4)


def run_partition(n, pairs, initial, maximum, common, angle, phase, diameter=DIAMETER_UM,
                  axis_limit=AXIS_DEG, phase_limit=PHASE_DEG, spatial_only=False):
    score = maximum/diameter
    if not spatial_only:
        if axis_limit is not None:
            score = np.maximum(score, angle/axis_limit)
        if phase_limit is not None:
            score = np.maximum(score, phase/phase_limit)
    score = np.where(common >= .8, score, np.inf)
    return bounded_complete(n, pairs, score, initial <= LINK_UM)


def analyze(root, replace=False):
    started = time.monotonic();out = root/"motion_clusters";out.mkdir(exist_ok=True)
    if (out/"summary.json").exists() and not replace:
        raise FileExistsError("Use --replace to regenerate the derived clustering")
    selection = dict(np.load(root/"selection.npz"));times = selection["times"]
    prep = json.loads((root/"preparation.json").read_text());pixel = prep["pixel_um"]
    provenance = json.loads((root/"dense/acquired/verification.json").read_text())
    for name, digest in provenance["output_sha256"].items():
        assert dt.sha256(root/"dense/acquired"/name) == digest, name
    assert dt.sha256(root/"selection.npz") == prep["output_sha256"]["selection.npz"]
    prior_root = root/"mechanics/neighbor_phase"
    prior_summary = json.loads((prior_root/"summary.json").read_text())
    assert dt.sha256(prior_root/"phase_fields.npz") == prior_summary["output_sha256"]["phase_fields.npz"]
    prior = dict(np.load(prior_root/"phase_fields.npz"));sign_axis = prior["axis"]
    selection["tissue_allowance"] = np.stack([distance_transform_edt(~m) <= 8 for m in selection["tissue_masks"]])
    base = load_condition(root, "dense", "acquired", "baseline", True)
    n = len(selection["point_id"])
    np.testing.assert_array_equal(base["selection_index"], np.arange(n))
    weights = fm.observation_weights(base, selection, True)
    np.testing.assert_array_equal(weights, prior["observation_weights"])
    visible = base["visible"] & (base["model_edge_distance"] >= 16)
    # Compute features for exterior allowance tracks too; they remain outside
    # the tissue-clustering cohort rather than acquiring a fabricated cell label.
    weights[~selection["reference_tissue"]] = visible[~selection["reference_tissue"]]
    feature = track_features(base["tracks"], weights, times, sign_axis)
    variants = {};variant_inputs = []
    for name in ("plus8", "minus8"):
        other = load_condition(root, "dense", "acquired", name, True)
        w = fm.observation_weights(other, selection, True)
        variants[name] = track_features(other["tracks"], w, times, sign_axis)
        variant_inputs.extend(root/f"dense/acquired/{name}_tile{k}.npz" for k in range(4))
    variants["confidence_0p8"] = track_features(base["tracks"], weights*(base["confidence"] >= .8), times, sign_axis)
    for cycle in range(4):
        keep = ~((times >= 2*cycle) & (times < 2*(cycle+1)))
        variants[f"omit_cycle{cycle}"] = track_features(base["tracks"], weights, times, sign_axis, keep)
    axis_changes = [];phase_changes = [];variant_valid = []
    arrays = {key:value for key, value in feature.items()}
    for name, other in variants.items():
        da, dp = motion_difference(feature["axis"], feature["z"], other["axis"], other["z"])
        da[~other["usable"]] = np.nan;dp[~other["usable"]] = np.nan
        axis_changes.append(da);phase_changes.append(dp);variant_valid.append(other["usable"])
        arrays[f"{name}_axis_change_deg"] = da;arrays[f"{name}_phase_change_deg"] = dp
        arrays[f"{name}_axis"] = other["axis"];arrays[f"{name}_z"] = other["z"]
    axis_sensitivity = np.maximum.reduce(axis_changes);phase_sensitivity = np.maximum.reduce(phase_changes)
    # Independent overlapping native windows are compared when available.
    context_axis = np.zeros(n);context_phase = np.zeros(n);context_count = np.zeros(n, int)
    for tile, data in enumerate(load_condition(root, "dense", "acquired", "baseline")):
        ids = data["selection_index"];w = fm.observation_weights(data, selection, True)
        other = track_features(data["tracks"], w, times, sign_axis)
        da, dp = motion_difference(feature["axis"][ids], feature["z"][ids], other["axis"], other["z"])
        good = (selection["owner_tile"][ids] != tile) & other["usable"] & np.isfinite(da) & np.isfinite(dp)
        context_axis[ids[good]] = np.maximum(context_axis[ids[good]], da[good])
        context_phase[ids[good]] = np.maximum(context_phase[ids[good]], dp[good]);context_count[ids[good]] += 1
    expected = selection["tile_membership"].sum(0) > 1
    missing = expected & (context_count == 0)
    context_axis[missing] = np.nan;context_phase[missing] = np.nan
    axis_sensitivity = np.maximum(axis_sensitivity, context_axis)
    phase_sensitivity = np.maximum(phase_sensitivity, context_phase)
    usable = feature["usable"] & selection["reference_tissue"] & np.logical_and.reduce(variant_valid)
    usable &= (axis_sensitivity <= 5.) & (phase_sensitivity <= 5.)
    ids = np.flatnonzero(usable)
    if len(ids) < MIN_POINTS:
        raise ValueError("Insufficient identifiable, stable tissue tracks for clustering")
    reference = selection["query_xy"][ids]
    pairs, initial, maximum, common = spatial_pairs(reference, base["tracks"][ids], visible[ids], pixel, 16.)
    i, j = pairs.T
    angle, phase = motion_difference(feature["axis"][ids[i]], feature["z"][ids[i]],
                                     feature["axis"][ids[j]], feature["z"][ids[j]])
    print(f"PCA/phase: {len(ids)}/{n} stable tissue tracks; {len(pairs)} local pairs; {time.monotonic()-started:.1f}s", flush=True)
    configs = [("primary", 12., 10., 10., False), ("spatial_only", 12., 10., 10., True),
               ("without_phase", 12., 10., None, False), ("without_axis", 12., None, 10., False),
               ("diameter8", 8., 10., 10., False), ("diameter16", 16., 10., 10., False),
               ("tight_motion", 12., 5., 5., False), ("loose_motion", 12., 15., 20., False)]
    partitions = {};raw_partitions = {};runs = {};primary_trace = None
    for name, diameter, axis_limit, phase_limit, spatial_only in configs:
        tick = time.monotonic()
        labels, raw, trace = run_partition(len(ids), pairs, initial, maximum, common, angle, phase,
            diameter, axis_limit, phase_limit, spatial_only)
        partitions[name] = labels;raw_partitions[name] = raw
        counts = np.bincount(labels[labels >= 0])
        runs[name] = dict(diameter_um=diameter, axis_tolerance_deg=axis_limit, phase_tolerance_deg=phase_limit,
            cluster_count=len(counts), clustered_points=int((labels >= 0).sum()), small_group_points=int((labels < 0).sum()),
            cluster_size=dist(counts), seconds=time.monotonic()-tick)
        if name == "primary":
            primary_trace = trace
        print(f"{name}: {len(counts)} clusters; {runs[name]['seconds']:.2f}s", flush=True)
    for name, raw in raw_partitions.items():
        runs[name]["ari_vs_primary_including_small_groups"] = float(adjusted_rand_score(raw_partitions["primary"], raw))
    # Paired feature shuffle keeps axis/phase correspondence and spatial support.
    rng = np.random.default_rng(84271);shuffle_ari = []
    for trial in range(3):
        order = rng.permutation(len(ids));aa = feature["axis"][ids[order]];zz = feature["z"][ids[order]]
        da, dp = motion_difference(aa[i], zz[i], aa[j], zz[j])
        _, raw, _ = run_partition(len(ids), pairs, initial, maximum, common, da, dp)
        shuffle_ari.append(float(adjusted_rand_score(raw_partitions["primary"], raw)))
    measurement_sensitivity = {}
    for name in ("plus8", "minus8", "confidence_0p8", "omit_cycle0"):
        other = variants[name];aa, zz = other["axis"][ids], other["z"][ids]
        da, dp = motion_difference(aa[i], zz[i], aa[j], zz[j])
        alternative_labels, raw, _ = run_partition(len(ids), pairs, initial, maximum, common, da, dp)
        measurement_sensitivity[name] = dict(cluster_count=int(alternative_labels.max()+1),
            ari_vs_primary=float(adjusted_rand_score(raw_partitions["primary"], raw)))
        arrays[f"{name}_raw_cluster_labels_eligible"] = raw
    labels = np.full(n, -1, int);labels[ids] = partitions["primary"]
    displayed = visible & ((base["tracks"] >= 0) & (base["tracks"] < 512)).all(-1)
    ever = displayed.any(1)
    cluster_rows = []
    for cluster in np.unique(labels[labels >= 0]):
        members = np.flatnonzero(labels == cluster)
        center = selection["query_xy"][members].mean(0)
        pair_mask = (labels[ids[i]] == cluster) & (labels[ids[j]] == cluster)
        cluster_rows.append(dict(cluster_id=int(cluster), points=len(members), points_ever_in_crop=int(ever[members].sum()),
            reference_centroid_x_px=float(center[0]), reference_centroid_y_px=float(center[1]),
            maximum_initial_distance_um=float(initial[pair_mask].max()),
            maximum_observed_distance_um=float(maximum[pair_mask].max()),
            maximum_axis_difference_deg=float(angle[pair_mask].max()), maximum_phase_difference_deg=float(phase[pair_mask].max()),
            minimum_pca_fraction=float(feature["pca_fraction"][members].min()),
            alternate_context_fraction=float((context_count[members] > 0).mean())))
    for row in cluster_rows:
        assert row["maximum_observed_distance_um"] <= DIAMETER_UM+1e-9
        assert row["maximum_axis_difference_deg"] <= AXIS_DEG+1e-9
        assert row["maximum_phase_difference_deg"] <= PHASE_DEG+1e-9
    arrays.update(point_id=selection["point_id"], times=times, weights=weights, stable=usable, cluster_id=labels,
        selection_index=ids, reference_xy=selection["query_xy"], sign_axis=sign_axis, global_reference_z=prior["global_z"],
        axis_sensitivity_deg=axis_sensitivity, phase_sensitivity_deg=phase_sensitivity,
        context_count=context_count, context_axis_deg=context_axis, context_phase_deg=context_phase,
        ever_in_crop=ever, primary_merge_trace=primary_trace)
    for name in partitions:
        arrays[f"{name}_labels_eligible"] = partitions[name];arrays[f"{name}_raw_labels_eligible"] = raw_partitions[name]
    dt.atomic_npz(out/"point_features_and_clusters.npz", **arrays)
    dt.atomic_npz(out/"local_pair_metrics.npz", pairs=pairs, selection_index=ids, initial_distance_um=initial,
        maximum_distance_um=maximum, common_visibility_fraction=common, axis_difference_deg=angle, phase_difference_deg=phase)
    with (out/"clusters.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cluster_rows[0]));writer.writeheader();writer.writerows(cluster_rows)
    with (out/"points.csv").open("w", newline="") as handle:
        writer = csv.writer(handle);writer.writerow(["point_id", "reference_x_px", "reference_y_px", "cluster_id", "stable",
            "principal_axis_x", "principal_axis_y", "axial_orientation_deg", "pca_variance_fraction", "phase_deg_camera_origin",
            "amplitude_px", "valid_fraction", "axis_sensitivity_deg", "phase_sensitivity_deg", "alternate_context_count"])
        for k in range(n):
            writer.writerow([int(selection["point_id"][k]), *selection["query_xy"][k], int(labels[k]), bool(usable[k]),
                *feature["axis"][k], float(np.degrees(np.arctan2(feature["axis"][k, 1], feature["axis"][k, 0])) % 180),
                feature["pca_fraction"][k], np.degrees(feature["phase_rad"][k]), feature["amplitude"][k],
                feature["valid_fraction"][k], axis_sensitivity[k], phase_sensitivity[k], int(context_count[k])])
    # Only this size summary, never cell IDs/masks, informs the chosen scale.
    cell_path = root/"cell_correspondence/cell_quality.csv"
    cell_rows = list(csv.DictReader(cell_path.open()))
    areas = [float(r["area_px2"]) for r in cell_rows if r["frame"] == "0" and r["accepted"] == "True"
             and r["fully_in_roi"] == "True" and float(r["boundary_support"]) >= .7]
    diameters = 2*np.sqrt(np.asarray(areas)/np.pi)*pixel
    physical = (maximum <= DIAMETER_UM) & (common >= .8)
    inputs = [Path(__file__), Path(mf.__file__), Path(fm.__file__), Path("scripts/check_full_tissue.py"), root/"selection.npz",
        root/"preparation.json", root/"dense/acquired/verification.json", prior_root/"summary.json", prior_root/"phase_fields.npz",
        cell_path, *[root/f"dense/acquired/baseline_tile{k}.npz" for k in range(4)], *variant_inputs]
    outputs = [out/"point_features_and_clusters.npz", out/"local_pair_metrics.npz", out/"clusters.csv", out/"points.csv"]
    summary = dict(seconds=time.monotonic()-started, pixel_um=pixel, frequency_hz=.5, acquired_frames=64,
        total_tracks=n, feature_usable_tracks=int(feature["usable"].sum()), stable_tissue_tracks=len(ids),
        tracks_ever_in_crop=int(ever.sum()), stable_ever_in_crop=int((usable & ever).sum()),
        clustered_ever_in_crop=int(((labels >= 0) & ever).sum()),
        clusters_ever_in_crop=int(len(np.unique(labels[(labels >= 0) & ever]))),
        primary=runs["primary"], comparisons=runs, paired_shuffle_ari_vs_primary=shuffle_ari,
        measurement_sensitivity=measurement_sensitivity,
        physical_pairs=int(physical.sum()), physical_pairs_rejected_by_motion=int((physical & ((angle > AXIS_DEG) | (phase > PHASE_DEG))).sum()),
        cell_scale=dict(candidate_count=len(areas),median_equivalent_diameter_um=float(np.median(diameters)),
                        p10_p90_um=np.percentile(diameters, [10, 90]).tolist(), chosen_maximum_diameter_um=DIAMETER_UM),
        axis_fraction=dist(feature["pca_fraction"][usable]), axis_sensitivity_deg=dist(axis_sensitivity[usable]),
        phase_sensitivity_deg=dist(phase_sensitivity[usable]),
        maximum_cluster_distance_um=max(r["maximum_observed_distance_um"] for r in cluster_rows),
        parameters=dict(maximum_diameter_um=DIAMETER_UM, local_link_um=LINK_UM, maximum_axis_difference_deg=AXIS_DEG,
                        maximum_phase_difference_deg=PHASE_DEG, minimum_points=MIN_POINTS, minimum_pca_fraction=.85,
                        minimum_valid_fraction=.9, maximum_feature_sensitivity_deg=5.),
        methods=dict(pca="Separate mean-centered 2D covariance eigendecomposition for each track, actual acquired coordinates and valid observations. PC1 includes drift and common motion; no coordinate scaling, whitening, bulk subtraction or synthetic observations.",
            phase="Robust intercept+linear trend+cos(pi*t)+sin(pi*t) fit to each track projected on ITS OWN PC1. Phase=atan2(sine,cosine), camera t=0 reference. PC1 sign aligns with the prior common oscillation axis. Pair phase differences additionally correct a reversed axial sign, so simultaneous PC/score flips cannot create 180degree artifacts. Opposite physical motion remains anti-phase.",
            eligibility=">=90% valid observations, PC1>=85% total variance, amplitude>1px and>2fit RMS. Direction and phase changes <=5degrees across +/-8 window origins, confidence>=0.8, each of four omitted complete cycles, and alternate native windows where expected. Single-window regions without alternate context remain provisional. Features are saved for other tracks, but unreliable/exterior/small-group points stay gray.",
            clustering="Sparse connected complete linkage with pair distance=max(maximum spatial separation/12um, axial angle/10deg, sign-corrected circular phase difference/10deg), cut at1. Each merge requires ALL cross-pairs compatible and at least one initial contact<=3.5um. Spatial distance is max(initial separation, separation at every jointly visible acquired time). >=80% jointly visible observations required per pair. This bounds all displayed intermediate separations by convexity of linear interpolation. No distant chains or disconnected groups.",
            controls="Same stable cohort for all parameter runs. Spatial-only removes PCA/phase from the merge score but retains initial/observed proximity constraints; it is NOT independent of motion-derived spatial positions. Raw-group ARI treats tiny groups separately rather than collapsing all gray points into one group. Paired shuffles permute axis and phase together across positions.",
            interpretation="Exploratory kinematic partitions at an imposed cell-like scale, not identified cells or mechanical networks. Common imposed motion may make direction/phase nearly uniform; the spatial-only and shuffle controls quantify whether motion adds discrimination. Cell outlines/identities do not determine membership. Thresholds are explicit working choices, not biologically validated boundaries."),
        input_sha256={str(p.resolve()):dt.sha256(p) for p in inputs}, output_sha256={p.name:dt.sha256(p) for p in outputs})
    dt.atomic_json(out/"summary.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("input_sha256", "output_sha256", "methods", "comparisons")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--replace", action="store_true");args = parser.parse_args()
    with threadpool_limits(limits=4):
        analyze(args.root, args.replace)
