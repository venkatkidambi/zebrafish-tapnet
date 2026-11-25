"""Counterfactual spatial-translation audit of existing 0.5-Hz BootsTAPIR tracks.

Same physical queries and full temporal context; exact integer translations at
model-input resolution, then coordinate restoration. A stationary-image control
has known zero motion. These results do not replace the original trajectories.
"""
from __future__ import annotations
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
import dense_track as dt

CONDITIONS = [("baseline", (0, 0)), ("plus_half", (8, 8)),
              ("minus_half", (-8, -8)), ("plus_full", (16, 16))]


def integer_shift(frames, offset):
    """Exact translation: preserve overlapping pixels, reflect only the border."""
    dx, dy = map(int, offset)
    if (dx, dy) != tuple(offset):
        raise ValueError("Only integer model-pixel shifts are supported")
    if not dx and not dy:
        return frames
    h, w = frames.shape[1:3]
    if abs(dx) >= w or abs(dy) >= h:
        raise ValueError("Shift exceeds image")
    out = np.empty_like(frames)
    matrix = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    for i, frame in enumerate(frames):
        out[i] = cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    source_y = slice(max(0, -dy), min(h, h-dy)); source_x = slice(max(0, -dx), min(w, w-dx))
    target_y = slice(max(0, dy), min(h, h+dy)); target_x = slice(max(0, dx), min(w, w+dx))
    np.testing.assert_array_equal(out[:, target_y, target_x], frames[:, source_y, source_x])
    return out


def select_queries(query, tracks, visible, observed, width, height, total=384):
    """Four complete 9x9 seed patches, plus spread-out tracers; no crowding scores."""
    eligible = visible[:, observed].mean(1) >= .9
    eligible &= visible[:, 0]
    eligible &= ((tracks.min(1) > 180) & (tracks.max(1) < np.array([width, height])-180)).all(1)
    q = query.astype(float)
    tree = cKDTree(q)
    neighborhoods = tree.query_ball_point(q, 32.001, p=np.inf, workers=4)
    candidates = np.array([i for i, members in enumerate(neighborhoods)
                           if len(members) == 81 and eligible[members].all()])
    if len(candidates) < 4 or total < 324:
        raise ValueError("Insufficient complete interior 9x9 patches or requested samples")
    centered = q[candidates]-q[candidates].mean(0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    if axis[0] < 0:
        axis = -axis
    projection = q@axis
    chosen, patch_ids, centers = [], {}, []
    for patch, quantile in enumerate([.12, .37, .63, .88]):
        target = np.quantile(projection[candidates], quantile)
        order = candidates[np.argsort(np.abs(projection[candidates]-target), kind="stable")]
        center = next((int(i) for i in order if not centers or np.min(np.linalg.norm(q[centers]-q[i], axis=1)) > 150), None)
        if center is None:
            raise ValueError("Unable to select four separated interior patches")
        centers.append(center)
        for i in neighborhoods[center]:
            chosen.append(i); patch_ids[i] = patch
    remaining = np.flatnonzero(eligible & ~np.isin(np.arange(len(q)), chosen))
    remaining = remaining[np.argsort(projection[remaining], kind="stable")]
    extra = total-len(chosen)
    if len(remaining) < extra:
        raise ValueError("Insufficient supplemental tracers")
    chosen.extend(remaining[np.linspace(0, len(remaining)-1, extra, dtype=int)].tolist())
    ids = np.array(sorted(chosen), int)
    if len(np.unique(ids)) != total:
        raise ValueError("Query selection duplicated IDs")
    labels = np.array([patch_ids.get(int(i), -1) for i in ids])
    return ids, labels, np.array(centers)


def periodic_coefficient(points, period=60.):
    return np.mean(np.exp(2j*np.pi*points/period), axis=0)


def stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(count=int(len(values)), median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(np.max(values))) if len(values) else dict(count=0, median=None, p95=None, maximum=None)


def run(args):
    import torch
    from tapnet.torch import tapir_model
    torch.set_num_threads(4); torch.manual_seed(0); cv2.setNumThreads(4)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this execution context; this audit requires Metal access for efficient inference")
    tick = time.monotonic()
    source_dir = Path("output/tracking/0p5_hz")
    previous = json.loads((source_dir/"run.json").read_text())
    if previous["input_size"] != 512 or previous["video"]["width"] != 1920 or previous["video"]["height"] != 1920:
        raise ValueError("This prespecified 30/60px audit is for the existing 1920px/512px run")
    provenance_paths = [source_dir/"tracks.npz", source_dir/"run.json", Path(previous["source"]), args.checkpoint, Path(dt.__file__)]
    hashes = {str(p.resolve()):dt.sha256(p) for p in provenance_paths}
    if hashes[str(args.checkpoint.resolve())] != dt.CHECKPOINT_SHA256 or hashes[str(Path(previous["source"]).resolve())] != previous["source_sha256"]:
        raise ValueError("Checkpoint or source hash mismatch")
    package = json.loads(importlib.metadata.distribution("tapnet").read_text("direct_url.json"))
    if dt.TAPNET_REVISION not in package["url"]:
        raise ValueError("TAPNet revision differs from the original run")
    with np.load(source_dir/"tracks.npz") as z:
        original_tracks, original_visible, query = z["tracks"], z["visible"], z["query_xy"]
        observed = z["is_original_observation"]
        times = z["acquisition_time_seconds"]
        ids, patch, centers = select_queries(query, original_tracks, original_visible, observed, 1920, 1920, args.points)
        old = original_tracks[ids].copy()
    selected_query = query[ids]
    settings = dict(schema=1, input_sha256=hashes, script_sha256=dt.sha256(Path(__file__)), point_ids=ids.tolist(),
        patch_centers_query_xy=query[centers].tolist(), device=args.device, torch=torch.__version__, input_size=512,
        input_frames=len(times), acquired_frames=int(observed.sum()), points=len(ids),
        conditions={name:dict(shift_model_px=list(shift), shift_source_px=(np.array(shift)*3.75).tolist()) for name, shift in CONDITIONS},
        sampling="Four complete 9x9 original seed-grid patches, separated by >150px, plus spatially spread tracers. Original acquired-frame visibility >=90%, and all original predicted positions >180px from image borders. Selection uses geometry/quality, not crowding scores.",
        controls="Same 379 frames and physical queries; integer shifts applied after identical decoding/resizing; overlap checked byte-for-byte. Reflect padding changes boundary context. Full-period +60px control and both signs of half-period shift probe this confound. Frozen control repeats the first image 33 times via exact per-frame feature reuse.")
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output/"run.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError("Existing audit uses different code/settings; choose a new output directory")
    dt.atomic_json(config_path, settings)
    dt.atomic_npz(args.output/"selection.npz", point_id=ids, patch_id=patch, query_xy=selected_query,
        acquisition_time_seconds=times, is_original_observation=observed, original_tracks=old)
    frames, _ = dt.read_video(previous["source"], 512)
    assert len(frames) == len(times) == 379
    model = tapir_model.TAPIR(pyramid_level=1, feature_extractor_chunk_size=4).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.to(args.device)

    def infer(name, shift, static=False):
        destination = args.output/(name+".npz")
        if destination.exists():
            print(f"Reusing completed {name}", flush=True)
            return
        start = time.monotonic()
        images = frames[:1] if static else integer_shift(frames, shift)
        last_report = [time.monotonic()]
        def progress(done, total):
            if time.monotonic()-last_report[0] > 20 or done == total:
                print(f"{name}: features {done}/{total}", flush=True); last_report[0] = time.monotonic()
        features = dt.feature_grids_batched(model, images, args.device, previous["feature_frame_batch"], progress)
        if static:
            features = tapir_model.FeatureGrids(tuple(f.expand(-1, 33, -1, -1, -1) for f in features.lowres),
                tuple(f.expand(-1, 33, -1, -1, -1) for f in features.hires), features.resolutions)
        first_features = tapir_model.FeatureGrids(tuple(f[:, :1] for f in features.lowres),
            tuple(f[:, :1] for f in features.hires), features.resolutions)
        queries = torch.from_numpy(dt.to_queries(selected_query+np.array(shift, np.float32)*3.75, (1920, 1920), 512))[None].to(args.device)
        first_video = dt.normalize_frames(images[:1], args.device)
        query_features = model.get_query_features(first_video, False, queries, first_features)
        arrays = {key:[] for key in ["tracks", "occlusion", "expected_dist"]}
        for begin in range(0, len(ids), 32):
            end = min(begin+32, len(ids))
            qf = tapir_model.QueryFeatures(tuple(f[:, begin:end] for f in query_features.lowres),
                tuple(f[:, begin:end] for f in query_features.hires), query_features.resolutions)
            estimates = model.estimate_trajectories((512, 512), False, features, qf, queries[:, begin:end], 32)
            for key in arrays:
                arrays[key].append(torch.stack(estimates[key][model.num_pips_iter::model.num_pips_iter]).mean(0)[0].cpu().numpy())
            del estimates, qf
            if end % 128 == 0 or end == len(ids):
                print(f"{name}: tracked {end}/{len(ids)}; {time.monotonic()-start:.1f}s", flush=True)
        result = {key:np.concatenate(value) for key, value in arrays.items()}
        for value in result.values():
            if not np.isfinite(value).all():
                raise RuntimeError("Nonfinite inference result")
        confidence = expit(-result["occlusion"])*expit(-result["expected_dist"])
        model_xy = result["tracks"]
        restored = (model_xy-np.array(shift, np.float32))*3.75
        visible = dt.reliable(model_xy, confidence, 512, 512, previous["confidence_threshold"])
        visible &= ((restored >= 0) & (restored < 1920)).all(2)
        if name == "baseline":
            delta = np.linalg.norm(restored-old, axis=2)
            print("Baseline reproduction error (original pixels):", stats(delta), flush=True)
            if delta.max() > .05:
                raise RuntimeError("Baseline did not reproduce prior tracks within 0.05px; do not interpret shifted results")
        dt.atomic_npz(destination, point_id=ids, tracks=restored, model_tracks=model_xy, confidence=confidence,
                      visible=visible, shift_model_px=np.array(shift), seconds=np.array(time.monotonic()-start),
                      feature_resolutions=np.array(features.resolutions),
                      lowres_grid_shapes=np.array([f.shape[2:4] for f in features.lowres]))
        del features, first_features, first_video, query_features, queries, arrays, result, images
        if args.device == "mps":
            torch.mps.synchronize(); torch.mps.empty_cache()
    with torch.inference_mode():
        infer("frozen", (0, 0), static=True)
        for name, shift in CONDITIONS:
            infer(name, shift)
    analyze(args.output)
    unchanged = {p:dt.sha256(Path(p)) == sha for p, sha in hashes.items()}
    if not all(unchanged.values()):
        raise RuntimeError("An input changed during the audit")
    dt.atomic_json(args.output/"verification.json", dict(inputs_unchanged=unchanged,
        elapsed_seconds=time.monotonic()-tick, output_sha256={p.name:dt.sha256(p) for p in args.output.iterdir() if p.is_file() and p.name != "verification.json"}))
    print(f"Audit complete: {args.output}; elapsed {time.monotonic()-tick:.1f}s", flush=True)


def analyze(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selection = dict(np.load(root/"selection.npz"))
    conditions = {name:dict(np.load(root/(name+".npz"))) for name, _ in CONDITIONS}
    for name, item in conditions.items():
        np.testing.assert_array_equal(item["point_id"], selection["point_id"])
        restored = (item["model_tracks"]-item["shift_model_px"].astype(np.float32))*3.75
        np.testing.assert_array_equal(restored, item["tracks"])
    observed = selection["is_original_observation"]
    times = selection["acquisition_time_seconds"][observed]
    common = np.logical_and.reduce([a["visible"][:, observed].all(1) for a in conditions.values()])
    if common.sum() < 100:
        raise ValueError("Too little common visible support for the prespecified audit")
    base = conditions["baseline"]["tracks"][:, observed]
    phase_index = int(np.argmin(np.abs(times-2)))
    base_c = periodic_coefficient(base[common])
    summaries, rows = {}, []
    for name, item in conditions.items():
        p = item["tracks"][:, observed]
        mutual = item["visible"][:, observed] & conditions["baseline"]["visible"][:, observed]
        disagreement = np.linalg.norm(p-base, axis=2)
        motion_disagreement = np.linalg.norm((p-p[:, :1])-(base-base[:, :1]), axis=2)
        restored_c = periodic_coefficient(p[common])
        shifted_c = periodic_coefficient(p[common]+item["shift_model_px"]*3.75)
        phase = np.angle(restored_c*np.conj(base_c))
        interior_dist = np.minimum(selection["original_tracks"].min(1), 1920-selection["original_tracks"].max(1)).min(1)
        summaries[name] = dict(shift_source_px=(item["shift_model_px"]*3.75).tolist(),
            position_disagreement_px=stats(disagreement[mutual]), displacement_disagreement_px=stats(motion_disagreement[mutual]),
            central_margin_300px_disagreement=stats(disagreement[mutual & (interior_dist[:, None] > 300)]),
            common_cohort_position_disagreement=stats(disagreement[common]),
            frame_near_2s=dict(time_s=float(times[phase_index]), disagreement_px=stats(disagreement[common, phase_index]),
                restored_grid_strength_xy=np.abs(restored_c[phase_index]).tolist(),
                restored_grid_phase_difference_deg_xy=np.degrees(phase[phase_index]).tolist(),
                shifted_raster_preferred_phase_px_xy=(np.mod(np.angle(shifted_c[phase_index]), 2*np.pi)*60/(2*np.pi)).tolist()),
            feature_resolutions=item["feature_resolutions"].tolist(), lowres_grid_shapes=item["lowres_grid_shapes"].tolist(),
            inference_seconds=float(item["seconds"]), mutually_visible_fraction=float(mutual.mean()))
        for k, t in enumerate(times):
            rows.append(dict(condition=name, time_s=float(t), median_position_disagreement_px=float(np.median(disagreement[common, k])),
                median_displacement_disagreement_px=float(np.median(motion_disagreement[common, k])),
                strength_x=float(abs(restored_c[k, 0])), strength_y=float(abs(restored_c[k, 1])),
                phase_change_x_deg=float(np.degrees(phase[k, 0])), phase_change_y_deg=float(np.degrees(phase[k, 1]))))
    frozen = dict(np.load(root/"frozen.npz"))
    true_error = np.linalg.norm(frozen["tracks"]-selection["query_xy"][:, None], axis=2)
    false_motion = np.linalg.norm(frozen["tracks"]-frozen["tracks"][:, :1], axis=2)
    frozen_summary = dict(known_motion="Zero; identical first image repeated 33 times", position_error_px=stats(true_error[frozen["visible"]]),
        apparent_motion_px=stats(false_motion[frozen["visible"]]), visible_fraction=float(frozen["visible"].mean()), inference_seconds=float(frozen["seconds"]))
    summary = dict(points=len(common), common_always_visible_points=int(common.sum()), acquired_observations=len(times), conditions=summaries,
        frozen=frozen_summary, baseline_reproduction_px=stats(np.linalg.norm(conditions["baseline"]["tracks"]-selection["original_tracks"], axis=2)),
        methods="Shifts +/-30px and +60px at source scale; exact integer shifts +/-8 and +16 pixels after the original 512px decode/resize. Same physical queries and 379-frame context. Metrics on 64 acquired observations, fixed common visible cohort for grid-phase comparison. Zero phase change after coordinate restoration supports tissue-fixed patterns; ~180deg for half-period shifts supports dependence on the computational grid. Full-period control has predicted 0deg under either explanation. Per-point differences are equivariance errors, not ground-truth biological error.",
        limitations="Reflection padding changes boundary context; +60px control and interior-only summaries probe but cannot eliminate all such effects. Spatially correlated samples and four patches are not independent biological replicates. Grid-phase matching alone is diagnostic, not a significance test. Frozen control establishes behavior on one appearance only. No replacement tracks or biological material-property estimates are produced.")
    dt.atomic_json(root/"summary.json", summary)
    with (root/"metrics_by_frame.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    fig, axs = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    colors = dict(baseline=".25", plus_half="C0", minus_half="C1", plus_full="C2")
    for name, _ in CONDITIONS:
        selected = [r for r in rows if r["condition"] == name]
        label = name+" "+str(summaries[name]["shift_source_px"])+"px"
        axs[0, 0].plot(times, [r["median_position_disagreement_px"] for r in selected], color=colors[name], label=label)
        axs[0, 1].plot(times, [r["phase_change_x_deg"] for r in selected], color=colors[name], label=label)
    axs[0, 0].set(xlabel="Acquisition time (s)", ylabel="Median disagreement after unshifting (px)", title="Same physical points, changed image origin")
    axs[0, 0].legend(fontsize=8)
    axs[0, 1].set(xlabel="Acquisition time (s)", ylabel="60px x-pattern phase change (degrees)", title="Phase is unstable where periodicity is weak")
    axs[0, 1].axhline(0, color=".6", lw=1)
    # One complete dense patch in original raster coordinates; same IDs shown.
    use = (selection["patch_id"] == 1) & common
    for ax, name in zip(axs[1], ["baseline", "plus_half"]):
        for condition, marker, size in [("baseline", "o", 14), (name, "+", 35)]:
            if name == "baseline" and marker == "+":
                continue
            xy = conditions[condition]["tracks"][use][:, observed][:, phase_index]
            ax.scatter(*xy.T, s=size, marker=marker, color=colors[condition], label=condition)
        limits = selection["query_xy"][use]
        ax.set(xlim=(limits[:, 0].min()-30, limits[:, 0].max()+30), ylim=(limits[:, 1].max()+30, limits[:, 1].min()-30), aspect="equal",
            xlabel="Restored source x (px)", ylabel="Restored source y (px)", title=f"Same patch at {times[phase_index]:.3f}s: {name}")
        ax.legend(fontsize=8)
    fig.suptitle("BootsTAPIR translation-equivariance and grid-phase audit")
    fig.savefig(root/"bias_audit.png", dpi=160); fig.savefig(root/"bias_audit.pdf"); plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/tracking_bias/0p5_hz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/bootstapir_checkpoint_v2.pt"))
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--points", type=int, default=384)
    run(parser.parse_args())
