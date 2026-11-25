"""Independent image segmentation versus 0.5-Hz TAP kinematics.

Sparse, distance/direction/covariate-matched local comparisons. No motion
outcome enters segmentation, quality gates, or comparison selection.
"""
from __future__ import annotations
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
import cv2
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.interpolate import BSpline
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries
from threadpoolctl import threadpool_limits
import cell_segmentation as cs
import dense_track as dt
import kinematic_analysis as ka

SNAPSHOTS = list(range(0, 64, 7))
COV_NAMES = ["log_green", "log_red", "log_green_texture", "log_red_texture", "tissue_edge_px", "mean_confidence", "visible_fraction"]


def sample(image, xy, outside=0):
    """TAP raster centers are column+.5,row+.5; use floor, never round."""
    ij = np.floor(xy).astype(int)
    good = ((ij >= 0) & (ij < np.array(image.shape[::-1]))).all(1)
    result = np.full(len(xy), outside, dtype=image.dtype)
    result[good] = image[ij[good, 1], ij[good, 0]]
    return result


def stable_segmentation(g, r):
    result = cs.segment(g, r)
    result["image_good"] = result["good"].copy()
    cell_iou, nuclear_iou, agreement = [], [], []
    controls = {}
    for name, settings in [("threshold_085", dict(threshold_factor=.85)),
                           ("threshold_115", dict(threshold_factor=1.15)), ("full_resolution", dict(scale=1))]:
        alt = cs.segment(g, r, **settings)
        cm, ci = cs.label_overlap(result["cells"], alt["cells"])
        nm, ni = cs.label_overlap(result["nuclei"], alt["nuclei"])
        cell_iou.append(ci); nuclear_iou.append(ni); agreement.append(cm == nm)
        controls[name] = dict(cells=int(alt["cells"].max()), seconds=alt["seconds"], settings=alt["settings"])
    result["cell_min_iou"] = np.min(cell_iou, axis=0)
    result["nuclear_min_iou"] = np.min(nuclear_iou, axis=0)
    result["seed_identity_stable"] = np.all(agreement, axis=0)
    result["good"] &= (result["cell_min_iou"] >= .8) & result["seed_identity_stable"]
    result["nuclear_good"] = result["good"] & (result["nuclear_min_iou"] >= .65)
    for row in result["rows"]:
        k = row["cell_id"]
        row.update(cell_min_iou=float(result["cell_min_iou"][k]), nuclear_min_iou=float(result["nuclear_min_iou"][k]),
                   seed_identity_stable=bool(result["seed_identity_stable"][k]), accepted=bool(result["good"][k]),
                   nucleus_accepted=bool(result["nuclear_good"][k]))
    result["controls"] = controls
    return result


def internal_boundaries(labels, accepted):
    """Only interfaces with accepted cells on BOTH sides; omit tissue edge."""
    border = np.zeros(labels.shape, bool)
    for axis in (0, 1):
        a = [slice(None)]*2; b = a.copy()
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        pair = (labels[a] != labels[b]) & accepted[labels[a]] & accepted[labels[b]]
        border[a] |= pair; border[b] |= pair
    return border


def distance_to(mask):
    return ndi.distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, np.inf)


def point_annotations(seg, green, red, xy, confidence, visible):
    cells = sample(seg["cells"], xy).astype(int)
    nuclei = sample(seg["nuclei"], xy).astype(int)
    cell_ok = seg["good"][cells]
    nuclear_ok = seg["nuclear_good"][cells]
    # A nucleus is accepted only inside its own seeded cell.
    nuclei = np.where((nuclei == cells) & nuclear_ok, nuclei, 0)
    all_border = find_boundaries(seg["cells"], mode="inner")
    cell_dist = sample(distance_to(all_border), xy)
    interface_dist = sample(distance_to(internal_boundaries(seg["cells"], seg["good"])), xy, np.inf)
    nucmask = seg["nuclear_good"][seg["nuclei"]] & (seg["nuclei"] == seg["cells"])
    nuc_dist = sample(distance_to(find_boundaries(nucmask, mode="inner")), xy, np.inf)
    edge = sample(ndi.distance_transform_edt(seg["tissue"]), xy)
    photometric = []
    for im in (green, red):
        im = im.astype(np.float32)
        mean = cs.blur(im, 3.)
        texture = np.sqrt(np.maximum(cs.blur(im*im, 3.)-mean*mean, 0))
        photometric.extend([np.log1p(sample(mean, xy)), np.log1p(sample(texture, xy))])
    photo = np.array(photometric)[[0, 2, 1, 3]].T
    scale = np.maximum(np.subtract(*np.percentile(photo, [75, 25], axis=0))/1.349, .1)
    cov = np.c_[photo/scale, edge, confidence.mean(1), visible.mean(1)]
    return dict(cell=cells, nucleus=nuclei, cell_ok=cell_ok, nuclear_ok=nuclear_ok,
                cell_distance=cell_dist, interface_distance=interface_dist,
                nuclear_distance=nuc_dist, edge=edge, covariates=cov, photometric_scale=scale)


def smooth_field(xy, values, weights, spacing=256., extent=1920.):
    """Broad tensor cubic B-spline field: 16 nonzeros per tracer, no labels."""
    knots = np.r_[[0.]*4, np.arange(spacing, extent, spacing), [extent]*4]
    bases = [BSpline.design_matrix(np.clip(xy[:, axis], 0, extent), knots, 3).tocsr() for axis in (0, 1)]
    x, y = bases; nx, ny = x.shape[1], y.shape[1]
    cols = (x.indices.reshape(-1, 4)[:, :, None]*ny+y.indices.reshape(-1, 4)[:, None, :]).reshape(-1)
    data = (x.data.reshape(-1, 4)[:, :, None]*y.data.reshape(-1, 4)[:, None, :]).reshape(-1)
    basis = sparse.csr_matrix((data, (np.repeat(np.arange(len(xy)), 16), cols)), shape=(len(xy), nx*ny))
    # Divided differences on Greville abscissae preserve affine fields exactly,
    # including the clamped, nonuniform knot spacing at image boundaries.
    greville = np.array([np.mean(knots[i+1:i+4]) for i in range(nx)])
    gaps = np.diff(greville)
    left, right = spacing/gaps[:-1], spacing/gaps[1:]
    dx = sparse.diags([left, -(left+right), right], [0, 1, 2], shape=(nx-2, nx))
    dy = dx
    penalty = sparse.vstack([sparse.kron(dx, sparse.eye(ny)), sparse.kron(sparse.eye(nx), dy)]).tocsr()
    bw = basis.multiply(weights[:, None])
    matrix = (basis.T@bw + penalty.T@penalty + sparse.eye(nx*ny)*1e-8).tocsc()
    beta = spsolve(matrix, basis.T@(weights[:, None]*values))
    return basis@beta


def neighbors(xy):
    distances, indices = cKDTree(xy).query(xy, k=min(128, len(xy)), distance_upper_bound=64., workers=4)
    return distances, indices


def matched_pairs(xy, annotations, neighbor_data, current_visible, kind="cell", guard=4., photo_caliper=1.25, cap=6):
    """One across/within comparison per anchor, <=6 anchors per cell.

    Select on image/geometry/quality covariates only; motion values are absent.
    Same anchor fixes tissue position. Pair directions matched modulo pi.
    """
    a = annotations; cell, nuc = a["cell"], a["nucleus"]
    valid = a["cell_ok"] & (a["cell_distance"] > guard) & current_visible & (a["edge"] >= 16)
    if kind == "nucleus":
        valid &= a["nuclear_ok"] & (a["nuclear_distance"] > guard)
    cov = a["covariates"]
    tolerance = np.array([photo_caliper]*4+[16., .08, .05])
    counts = {}; rows = []
    distances, indices = neighbor_data
    for anchor in np.random.default_rng(410).permutation(np.flatnonzero(valid & ((nuc > 0) if kind == "nucleus" else True))):
        group = int(cell[anchor])
        if counts.get(group, 0) >= cap:
            continue
        lower, upper = (6., 32.) if kind == "nucleus" else (12., 64.)
        near = indices[anchor][np.isfinite(distances[anchor]) & (distances[anchor] >= lower) & (distances[anchor] <= upper)]
        near = near[valid[near]]
        within = near[(cell[near] == group) if kind == "cell" else (nuc[near] == nuc[anchor])]
        across = near[(cell[near] != group) if kind == "cell" else ((cell[near] == group) & (nuc[near] == 0))]
        if not len(within) or not len(across):
            continue
        u, v = xy[within]-xy[anchor], xy[across]-xy[anchor]
        du, dv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        delta_distance = np.abs(du[:, None]-dv)
        angle = np.arccos(np.clip(np.abs(u@v.T)/(du[:, None]*dv), 0, 1))
        delta_cov = np.abs(cov[within, None]-cov[across])/tolerance
        allowed = (delta_distance <= 2.) & (angle <= np.deg2rad(20)) & (delta_cov <= 1).all(2)
        if not allowed.any():
            continue
        cost = delta_distance/2 + angle/np.deg2rad(20) + np.mean(delta_cov**2, axis=2)
        cost[~allowed] = np.inf
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        rows.append((anchor, within[i], across[j]))
        counts[group] = counts.get(group, 0)+1
    return np.asarray(rows, dtype=int).reshape(-1, 3)


def matched_boundary_points(xy, a, current_visible, kind="cell", photo_caliper=1.25, cap=6):
    """Near versus far, same cell, local position, image and quality calipers."""
    cov = a["covariates"]
    tol = np.array([photo_caliper]*4+[16., .08, .05])
    distance = a["interface_distance"] if kind == "cell" else a["nuclear_distance"]
    valid = a["cell_ok"] & current_visible & (a["edge"] >= 16)
    if kind == "nucleus":
        valid &= a["nuclear_ok"] & (a["cell_distance"] > 4)
    near = valid & (distance <= 4)
    far = valid & ((a["cell_distance"] >= 12) if kind == "cell" else (distance >= 12))
    rows = []; counts = {}; used_controls = set()
    for i in np.random.default_rng(420).permutation(np.flatnonzero(near)):
        group = int(a["cell"][i])
        if counts.get(group, 0) >= cap:
            continue
        j = np.flatnonzero(far & (a["cell"] == group))
        if kind == "nucleus":
            j = j[(a["nucleus"][j] > 0) == (a["nucleus"][i] > 0)]
        if not len(j):
            continue
        d = np.linalg.norm(xy[j]-xy[i], axis=1)
        delta = np.abs(cov[j]-cov[i])/tol
        allowed = (d <= 64) & (delta <= 1).all(1) & np.array([int(k) not in used_controls for k in j])
        if not allowed.any():
            continue
        cost = d/64 + np.mean(delta**2, axis=1); cost[~allowed] = np.inf
        control = int(j[np.argmin(cost)])
        used_controls.add(control); rows.append((i, control)); counts[group] = counts.get(group, 0)+1
    return np.asarray(rows, dtype=int).reshape(-1, 2)


def block_summary(effect, baseline, cells, xy, seed=510):
    """Equal weight per matched cell, resample spatial blocks of cell centers.

    Conditional descriptive uncertainty within one record, not biological CI.
    """
    valid = np.isfinite(effect) & np.isfinite(baseline)
    effect, baseline, cells, xy = effect[valid], baseline[valid], cells[valid], xy[valid]
    if not len(effect):
        return dict(comparisons=0, cells=0, effect=None, baseline=None, relative_percent=None, blocks={})
    labels, inverse = np.unique(cells, return_inverse=True)
    count = np.bincount(inverse)
    means = np.bincount(inverse, weights=effect)/count
    base = np.bincount(inverse, weights=baseline)/count
    centers = np.column_stack([np.bincount(inverse, weights=xy[:, k])/count for k in (0, 1)])
    blocks = {}
    for size in (128, 256):
        _, group = np.unique(np.floor(centers/size).astype(int), axis=0, return_inverse=True)
        n = int(group.max()+1)
        totals = np.bincount(group, weights=means); counts = np.bincount(group)
        indices = np.random.default_rng(seed+size).integers(n, size=(2000, n))
        values = totals[indices].sum(1)/counts[indices].sum(1)
        blocks[str(size)] = dict(count=n, interval_95=np.percentile(values, [2.5, 97.5]).tolist() if n >= 6 else None)
    return dict(comparisons=len(effect), cells=len(labels), effect=float(means.mean()), baseline=float(base.mean()),
                relative_percent=float(100*means.mean()/base.mean()) if base.mean() > 1e-12 else None, blocks=blocks)


def pair_scores(pairs, values):
    anchor, within, across = pairs.T
    w = np.linalg.norm(values[anchor]-values[within], axis=1)/np.sqrt(2)
    x = np.linalg.norm(values[anchor]-values[across], axis=1)/np.sqrt(2)
    return x-w, w


def evaluate_pairs(pairs, descriptors, a, xy):
    result = {}
    for name, values in descriptors.items():
        effect, base = pair_scores(pairs, values)
        result[name] = block_summary(effect, base, a["cell"][pairs[:, 0]], xy[pairs[:, 0]])
    if len(pairs):
        anchor, within, across = pairs.T
        dw, da = np.linalg.norm(xy[within]-xy[anchor], axis=1), np.linalg.norm(xy[across]-xy[anchor], axis=1)
        diff = a["covariates"][across]-a["covariates"][within]
        result["balance"] = dict(distance_mean_difference_px=float(np.mean(da-dw)), distance_max_absolute_px=float(np.max(np.abs(da-dw))),
            signed_covariate_mean_difference=dict(zip(COV_NAMES, diff.mean(0).tolist())),
            unique_points=int(len(np.unique(pairs))))
    return result


def response_gradient(xy, values):
    """RMS response difference per separation over 8–24-px local edges."""
    d, j = cKDTree(xy).query(xy, k=40, distance_upper_bound=24., workers=4)
    valid = np.isfinite(d) & (d >= 8)
    j = np.minimum(j, len(xy)-1)
    v = np.linalg.norm(values[:, None]-values[j], axis=2)/np.sqrt(2)/np.maximum(d, 1)
    return np.sqrt(np.sum(np.where(valid, v*v, 0), axis=1)/np.maximum(valid.sum(1), 1))


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def run(args):
    started = time.monotonic()
    if args.output.exists():
        raise FileExistsError("Use a new output directory; existing results are never overwritten")
    raw = cs.RawPlanes(args.index)
    if not np.isclose(raw.pixel_um["X"], raw.pixel_um["Y"]) or raw.pixel_um["X"] <= 0:
        raise ValueError("Analysis requires positive isotropic XY calibration")
    previous = json.loads((args.previous/"summary.json").read_text())
    if previous["nominal_hz"] != .5:
        raise ValueError("Only 0.5 Hz is supported")
    tracks_path = Path(previous["run"])/"tracks.npz"
    source_paths = [raw.source, Path(previous["source"]), tracks_path, args.previous/"analysis.npz", args.features/"features.npz"]
    provenance = {str(p.resolve()): dt.sha256(p) for p in source_paths}
    if provenance[str(tracks_path.resolve())] != previous["tracks_sha256"] or provenance[str(Path(previous["source"]).resolve())] != previous["source_sha256"]:
        raise ValueError("Tracking provenance mismatch")
    with np.load(args.previous/"analysis.npz") as z:
        ids = z["selected_point_id"]
        coefficients = z["relative_beta"][:, 2:].reshape(-1, 4)
        raw_coefficients = z["raw_beta"][:, 2:].reshape(-1, 4)
        rotations, translations = z["rigid_rotations"], z["rigid_translations"]
    with np.load(tracks_path) as z:
        observed = z["is_original_observation"]
        all_ids = z["point_id"]
        np.testing.assert_array_equal(all_ids, np.arange(len(all_ids)))
        points = z["tracks"][ids][:, observed].astype(float)
        confidence = z["confidence"][ids][:, observed].astype(float)
        visible = z["visible"][ids][:, observed]
        times = z["acquisition_time_seconds"][observed]
        source_frames = z["czi_frame_index"][observed]
    np.testing.assert_array_equal(source_frames, np.arange(64))
    np.testing.assert_allclose(times, [raw.index["frames"][int(i)]["acquisition_seconds"] for i in source_frames], atol=1e-9, rtol=0)
    with np.load(args.features/"features.npz") as z:
        np.testing.assert_array_equal(z["selected_point_id"], ids)
        features = {k:z[k] for k in ["r32_strain_rms", "r64_strain_rms", "patch_strain_rms"]}
    xy0 = points[:, 0]
    smooth = smooth_field(xy0, coefficients, confidence.mean(1))
    residual = coefficients-smooth
    descriptors = dict(tissue_relative=coefficients, broad_field_residual=residual, broad_field_only=smooth, raw=raw_coefficients)
    features["response_gradient"] = response_gradient(xy0, coefficients)
    features["residual_response_gradient"] = response_gradient(xy0, residual)
    args.output.mkdir(parents=True)
    shutil.copyfile(args.index, args.output/"plane_index.json")
    dt.atomic_npz(args.output/"motion_descriptors.npz", selected_point_id=ids, reference_xy=xy0,
                  coefficients=coefficients, broad_field=smooth, residual_coefficients=residual, **features)
    pair_rows, boundary_rows, point_rows, cell_rows = [], [], [], []
    summaries = []; baseline_pairs = {}
    segmentation_seconds = 0.
    for frame in SNAPSHOTS:
        tick = time.monotonic()
        green, red = raw.plane(frame, 0), raw.plane(frame, 1)
        seg = stable_segmentation(green, red)
        segmentation_seconds += time.monotonic()-tick
        xy = points[:, frame]
        a = point_annotations(seg, green, red, xy, confidence, visible)
        nd = neighbors(xy)
        record = dict(frame=frame, seconds=float(times[frame]), segmented_cells=int(seg["cells"].max()),
                      image_accepted_cells=int(seg["image_good"].sum()), stable_cells=int(seg["good"].sum()),
                      stable_nuclei=int(seg["nuclear_good"].sum()),
                      points_in_stable_cells=int(a["cell_ok"].sum()), points_in_stable_nuclei=int((a["nucleus"] > 0).sum()),
                      settings=seg["settings"], segmentation_controls=seg["controls"], comparisons={}, boundary={})
        variants = [("primary", 4., 1.25)]
        if frame == 0:
            variants += [("strict_photometry", 4., .6), ("guard_2px", 2., 1.25), ("guard_8px", 8., 1.25)]
        for kind in ("cell", "nucleus"):
            for variant, guard, photo in variants:
                pairs = matched_pairs(xy, a, nd, visible[:, frame], kind, guard, photo)
                key = kind+"_"+variant
                record["comparisons"][key] = evaluate_pairs(pairs, descriptors, a, xy)
                if frame == 0 and variant == "primary":
                    baseline_pairs[kind] = (pairs, a)
                for anchor, within, across in pairs:
                    pair_rows.append(dict(frame=frame, kind=kind, variant=variant, anchor_id=int(ids[anchor]),
                        within_id=int(ids[within]), across_id=int(ids[across]), cell_id=int(a["cell"][anchor])))
            for variant, photo in [("primary", 1.25), ("strict_photometry", .6)]:
                pairs = matched_boundary_points(xy, a, visible[:, frame], kind, photo)
                near, far = pairs.T
                key = kind+"_"+variant
                record["boundary"][key] = {name:block_summary(v[near]-v[far], v[far], a["cell"][near], xy[near]) for name, v in features.items()}
                if len(pairs):
                    record["boundary"][key]["balance"] = dict(signed_covariate_mean_difference=dict(zip(COV_NAMES,
                        (a["covariates"][near]-a["covariates"][far]).mean(0).tolist())),
                        mean_separation_px=float(np.linalg.norm(xy[near]-xy[far], axis=1).mean()))
                for near, far in pairs:
                    boundary_rows.append(dict(frame=frame, kind=kind, variant=variant, near_id=int(ids[near]), far_id=int(ids[far]), cell_id=int(a["cell"][near])))
        for i, point_id in enumerate(ids):
            point_rows.append(dict(frame=frame, point_id=int(point_id), x_px=float(xy[i, 0]), y_px=float(xy[i, 1]),
                cell_id=int(a["cell"][i]), nucleus_id=int(a["nucleus"][i]), cell_accepted=bool(a["cell_ok"][i]),
                nuclear_cell_accepted=bool(a["nuclear_ok"][i]), visible=bool(visible[i, frame]),
                cell_boundary_distance_px=float(a["cell_distance"][i]), nuclear_boundary_distance_px=float(a["nuclear_distance"][i]),
                internal_interface_distance_px=float(a["interface_distance"][i]),
                **dict(zip(COV_NAMES, a["covariates"][i].tolist()))))
        cell_rows.extend([dict(frame=frame, **row) for row in seg["rows"]])
        dt.atomic_npz(args.output/f"segmentation_{frame:03d}.npz", **{k:seg[k] for k in ["cells", "nuclei", "tissue", "membrane", "good", "nuclear_good", "cell_min_iou", "nuclear_min_iou"]})
        if frame in (0, 35, 63):
            cs.preview(args.output/f"segmentation_{frame:03d}.png", green, red, seg)
        record["elapsed_seconds"] = time.monotonic()-tick
        summaries.append(record)
        print(f"Frame {frame}: {record['stable_cells']} stable cells, {record['points_in_stable_cells']} eligible tracers; {record['elapsed_seconds']:.2f}s", flush=True)
    # Omit each complete cycle, plus the partial ending, with fixed reference labels and comparisons.
    relative = np.einsum("nti,tji->ntj", points-translations, rotations)
    cycle_checks = []
    for cycle in range(5):
        use = (times < 2*cycle) | (times >= 2*(cycle+1))
        fitted = ka.harmonic_fit(relative[:, use], (confidence*visible)[:, use], ka.design(times[use]))["features"]
        broad = smooth_field(xy0, fitted, confidence[:, use].mean(1))
        cycle_checks.append(dict(omitted_block=cycle, partial_block=bool(cycle == 4), comparisons={kind:evaluate_pairs(pairs,
            dict(tissue_relative=fitted, broad_field_residual=fitted-broad), a, xy0) for kind, (pairs, a) in baseline_pairs.items()}))
    write_csv(args.output/"matched_point_pairs.csv", pair_rows)
    write_csv(args.output/"matched_boundary_points.csv", boundary_rows)
    write_csv(args.output/"point_assignments.csv", point_rows)
    write_csv(args.output/"cell_quality.csv", cell_rows)
    excluded = np.setdiff1d(all_ids, ids)
    write_csv(args.output/"excluded_points.csv", [dict(point_id=int(i), reason="Prior acquisition-frame coverage/first-frame visibility exclusion") for i in excluded])
    unchanged = {p:dt.sha256(Path(p)) == h for p, h in provenance.items()}
    if not all(unchanged.values()):
        raise RuntimeError("An input changed during analysis")
    result = dict(schema=1, nominal_hz=.5, pixel_um=raw.pixel_um, snapshots=summaries, omitted_cycle_checks=cycle_checks,
        input_sha256=provenance, inputs_unchanged=unchanged, eligible_points=len(ids), excluded_points=len(excluded),
        code_sha256={str(p):dt.sha256(p) for p in [Path(__file__), Path(cs.__file__), Path(ka.__file__), Path("src/main.cpp")]},
        segmentation_seconds=segmentation_seconds, elapsed_seconds=time.monotonic()-started,
        software={**{p:importlib.metadata.version(p) for p in ["numpy", "scipy", "scikit-image", "scikit-learn"]}, "opencv":cv2.__version__},
        method=dict(segmentation="Original paired raw16 planes, image-only nucleus-seeded membrane watershed; half-resolution primary; full-resolution and threshold ±15% stability controls.",
            cell_gate="Area 300–12000 px², boundary support >=0.55, internal ridge fraction <=0.12, solidity >=0.65, no tissue/artifact contact; all-control mutual IoU>=0.80 and matched nuclear identity.",
            nuclear_gate="Accepted parent cell; mutual nuclear IoU>=0.65 across all controls; nuclear pixels must belong to their seeded cell.",
            matching="Same anchor; cell pairs 12–64px, nuclear pairs 6–32px to accommodate smaller structures; separation difference <=2px, axial direction difference <=20deg; partner photometry caliper 1.25 robust scales (strict 0.6), edge distance 16px, confidence 0.08, coverage 0.05; <=6 comparisons/cell.",
            boundary_matching="Near <=4px, far >=12px, same cell, separation<=64px; same covariate calipers. Nuclear comparisons additionally retain same inside/outside side; unique far controls per analysis.",
            smooth_control="Tensor cubic B-splines, 256px knots, Greville-divided-second-difference penalty 1 preserving affine fields, weighted by mean confidence; 16 nonzeros/point; no cell labels.",
            outcome="Across-minus-within harmonic mismatch RMS = norm of difference in four sine/cosine xy coefficients / sqrt(2). Positive values imply more similar motion within a structure.",
            aggregation="Equal weight per matched cell, then 2000 spatial-block resamples at 128/256px. Intervals describe this record conditional on masks/tracks; no biological replication or calibrated tracking uncertainty.",
            temporal="10 independent image segmentations, same full-record motion coefficients. These are correlated sensitivity checks, not repeated experiments; labels are local to each frame.",
            tracking="Inference used interpolated video; motion coefficients and all image masks here use acquired observations only. Tracers are image features, not verified material particles.",
            registration="Channels share the CZI pixel grid and visually correspond; no independent subpixel channel calibration is available.",
            units="Original pixels; metadata calibration 0.2113254565 micrometers/pixel. Images are a single 2D section.",
            limitations="Automatic 2D masks have no expert ground truth. Five nominal cycles are not biological replicates. Image appearance can affect both segmentation and TAP accuracy. Photometric matching reduces but cannot eliminate this confounding. No causal mechanics, stiffness, or force inference."))
    dt.atomic_json(args.output/"summary.json", result)
    print(json.dumps(dict(elapsed_seconds=result["elapsed_seconds"], segmentation_seconds=segmentation_seconds, output=str(args.output)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("output/clustering/0p5_hz"))
    parser.add_argument("--features", type=Path, default=Path("output/features/0p5_hz"))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    with threadpool_limits(limits=4):
        run(args)
