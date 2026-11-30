"""Small, controlled correction benchmark; never replaces production tracks.

Compare the official multiresolution mean, its finest-stage output, and an
experimental 512px initialization. Share CNN features across both model paths.
"""
from __future__ import annotations
import argparse
import functools
import importlib.metadata
import json
import os
from pathlib import Path
import time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import numpy as np
from scipy.special import expit
import audit_tracking_bias as audit
import dense_track as dt

VARIANTS = ["original", "finest", "init512"]
SHIFTS = {"baseline": (0, 0), "plus_half": (8, 8), "minus_half": (-8, -8),
          "plus_full": (16, 16), "plus_quarter": (4, 4), "minus_quarter": (-4, -4)}


def finer_features(features):
    """Same 512px CNN features, repeated as initialization and refinement."""
    from tapnet.torch import tapir_model
    assert tuple(features.resolutions[-1]) == (512, 512)
    return tapir_model.FeatureGrids((features.lowres[-1],)*2, (features.hires[-1],)*2, ((512, 512),)*2)


def known_shifts(count=83):
    phase = np.linspace(0, 2*np.pi, count)
    return np.rint(np.c_[8*np.sin(phase), 5*(np.sin(phase+.4)-np.sin(.4))]).astype(np.int32)


def synthetic_motion(first):
    offsets = known_shifts()
    return np.concatenate([audit.integer_shift(first[None], shift) for shift in offsets]), offsets


def bounded_cost_volume(original, interp_feature, feature_grid, query_points, im_shp=None, frame_batch=16):
    """Bound the per-frame initializer's workspace; keep refinement unchunked.

    No operation in tracks_from_cost_volume couples different frames. Query
    time offsets preserve exact anchoring in the chunk containing that time.
    """
    import torch
    outputs = []
    for begin in range(0, feature_grid.shape[1], frame_batch):
        end = min(begin+frame_batch, feature_grid.shape[1])
        local_query = None if query_points is None else query_points.clone()
        if local_query is not None:
            local_query[..., 0] -= begin
        local_shape = (im_shp[0], end-begin, *im_shp[2:])
        outputs.append(original(interp_feature, feature_grid[:, begin:end], local_query, im_shp=local_shape))
    return tuple(torch.cat([part[k] for part in outputs], dim=2) for k in range(3))


def predict(model, features, first_image, xy, device):
    """Return two standard-path readouts and the finer-initialization readout."""
    import torch
    from tapnet.torch import tapir_model
    predictions, timings = [], []
    video = dt.normalize_frames(first_image[None], device)
    queries = torch.from_numpy(dt.to_queries(xy, (1920, 1920), 512))[None].to(device)
    for initial_size, grids in [(256, features), (512, finer_features(features))]:
        model.initial_resolution = (initial_size,)*2
        original_initializer = model.tracks_from_cost_volume
        if initial_size == 512:
            model.tracks_from_cost_volume = functools.partial(bounded_cost_volume, original_initializer)
        start = time.monotonic()
        first = tapir_model.FeatureGrids(tuple(f[:, :1] for f in grids.lowres),
            tuple(f[:, :1] for f in grids.hires), grids.resolutions)
        query_features = model.get_query_features(video, False, queries, first)
        outputs = {key:[] for key in ("tracks", "occlusion", "expected_dist")}
        chunk = 32 if initial_size == 256 else 16
        for begin in range(0, len(xy), chunk):
            end = min(begin+chunk, len(xy))
            qf = tapir_model.QueryFeatures(tuple(f[:, begin:end] for f in query_features.lowres),
                tuple(f[:, begin:end] for f in query_features.hires), query_features.resolutions)
            estimates = model.estimate_trajectories((512, 512), False, grids, qf, queries[:, begin:end], chunk)
            for key in outputs:
                last = estimates[key][-1][0]
                readouts = [torch.stack(estimates[key][4::4]).mean(0)[0], last] if initial_size == 256 else [last]
                outputs[key].append(torch.stack(readouts).cpu().numpy())
            del estimates, qf
            if end % 128 == 0 or end == len(xy):
                print(f"  init{initial_size}: {end}/{len(xy)}, {time.monotonic()-start:.1f}s", flush=True)
        predictions.append({key:np.concatenate(parts, axis=1) for key, parts in outputs.items()})
        timings.append(time.monotonic()-start)
        model.tracks_from_cost_volume = original_initializer
    model.initial_resolution = (256, 256)
    result = {key:np.concatenate([p[key] for p in predictions], axis=0) for key in predictions[0]}
    assert all(np.isfinite(a).all() for a in result.values())
    return result, np.array(timings)


def equivalence_check(model, images, xy, device):
    """Validate feature reuse against an ordinary 512-initialization forward."""
    import torch
    from tapnet.torch import tapir_model
    model.initial_resolution = (256, 256)
    shared = dt.feature_grids_batched(model, images, device, 2)
    supplied = finer_features(shared)
    model.initial_resolution = (512, 512)
    video = dt.normalize_frames(images, device)
    direct = model.get_feature_grids(video, False)
    for field in ("lowres", "hires"):
        for actual, reference in zip(getattr(supplied, field), getattr(direct, field)):
            torch.testing.assert_close(actual, reference, rtol=2e-4, atol=2e-4)
    queries = torch.from_numpy(dt.to_queries(xy, (1920, 1920), 512))[None].to(device)
    reference = model(video, queries, query_chunk_size=8)
    first = tapir_model.FeatureGrids(tuple(f[:, :1] for f in supplied.lowres),
        tuple(f[:, :1] for f in supplied.hires), supplied.resolutions)
    qf = model.get_query_features(video[:, :1], False, queries, first)
    original_initializer = model.tracks_from_cost_volume
    # Two-frame chunks deliberately exercise multiple chunks in this short check.
    model.tracks_from_cost_volume = functools.partial(bounded_cost_volume, original_initializer, frame_batch=2)
    actual = model.estimate_trajectories((512, 512), False, supplied, qf, queries, 8)
    model.tracks_from_cost_volume = original_initializer
    errors = {}
    for key in ("tracks", "occlusion", "expected_dist"):
        torch.testing.assert_close(actual[key][-1], reference[key], rtol=2e-4, atol=2e-4)
        errors[key] = float((actual[key][-1]-reference[key]).abs().max().cpu())
    model.initial_resolution = (256, 256)
    return errors


def run(args):
    import torch
    from tapnet.torch import tapir_model
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable inside this sandbox; Metal access is required for this benchmark")
    torch.set_num_threads(4); cv2.setNumThreads(4); torch.manual_seed(0)
    start = time.monotonic()
    old_root = Path("output/tracking_bias/0p5_hz")
    previous = json.loads((old_root/"run.json").read_text())
    # Check the inputs underlying the completed audit before using its cohort.
    for path, expected in previous["input_sha256"].items():
        if dt.sha256(Path(path)) != expected:
            raise ValueError(f"Audit input changed: {path}")
    package = json.loads(importlib.metadata.distribution("tapnet").read_text("direct_url.json"))
    assert dt.TAPNET_REVISION in package["url"]
    selected = dict(np.load(old_root/"selection.npz"))
    assert len(selected["point_id"]) == 384 and selected["is_original_observation"].sum() == 64
    source = Path("output/frequency_split/0p5_hz.mp4")
    checkpoint = Path("checkpoints/bootstapir_checkpoint_v2.pt")
    paths = [source, checkpoint, old_root/"selection.npz", old_root/"run.json", Path(__file__), Path(audit.__file__), Path(dt.__file__)]
    paths += [old_root/(name+".npz") for name, _ in audit.CONDITIONS]
    paths += [old_root/"frozen.npz", Path(tapir_model.__file__), Path(tapir_model.__file__).with_name("utils.py")]
    config = dict(schema=1, input_sha256={str(p.resolve()):dt.sha256(p) for p in paths},
        variants=VARIANTS, shifts_model_px=SHIFTS, input_size=512, source_size=1920,
        original_point_ids=selected["point_id"].tolist(), input_frames=379, acquired_frames=64,
        torch=torch.__version__, device=args.device, query_chunks={"init256":32, "init512":16}, feature_batch=8,
        frozen_frames=33, synthetic_frames=83, init512_cost_volume_frame_batch=16,
        method="Original=official mean of final 256px and 512px refinements; finest=last 512px refinement only with 256px initialization; init512=512px initialization and four refinements at 512px. Same weights and full temporal context. CNN features shared exactly between paths. +/−15px source shifts test the new 30px grid period. No trajectory anchoring, smoothing, ensembling or production overwrite.",
        decision="Compare acquired-frame shift discrepancies, including +/-15px; stationary and known-translation errors; visibility; and agreement with independent raw-image motion. A smaller 60px pattern alone does not establish a correction.")
    # Round-trip canonical JSON so tuples compare identically on resumption.
    config = json.loads(json.dumps(config))
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/"run.json").exists() and json.loads((args.output/"run.json").read_text()) != config:
        raise ValueError("Existing benchmark has different inputs/code/settings; choose a new directory")
    dt.atomic_json(args.output/"run.json", config)
    frames, _ = dt.read_video(source, 512)
    assert len(frames) == 379
    model = tapir_model.TAPIR(pyramid_level=1, feature_extractor_chunk_size=4).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.to(args.device)
    xy = selected["query_xy"]
    with torch.inference_mode():
        short, _ = synthetic_motion(frames[0])
        check = equivalence_check(model, short[[0, 10, 20]], xy[:8], args.device)
        dt.atomic_json(args.output/"forward_equivalence.json", check)
        print("512px feature reuse / official forward check passed", check, flush=True)
        for name in ["frozen", "synthetic", *SHIFTS]:
            path = args.output/(name+".npz")
            if path.exists():
                print("Reuse completed", name, flush=True)
                continue
            print("Starting", name, flush=True)
            shift = np.array(SHIFTS.get(name, (0, 0)), np.float32)
            offsets = np.zeros((33 if name == "frozen" else 379, 2), np.int32)
            if name == "synthetic":
                images, offsets = synthetic_motion(frames[0])
            elif name == "frozen":
                images = frames[:1]
            else:
                images = audit.integer_shift(frames, shift)
            then = time.monotonic(); last_report = [then]
            def progress(done, total):
                if time.monotonic()-last_report[0] > 20 or done == total:
                    print(f"  features {done}/{total}", flush=True); last_report[0] = time.monotonic()
            model.initial_resolution = (256, 256)
            features = dt.feature_grids_batched(model, images, args.device, 8, progress)
            feature_seconds = time.monotonic()-then
            if name == "frozen":
                features = tapir_model.FeatureGrids(tuple(f.expand(-1, 33, -1, -1, -1) for f in features.lowres),
                    tuple(f.expand(-1, 33, -1, -1, -1) for f in features.hires), features.resolutions)
            results, inference_seconds = predict(model, features, images[0], xy+shift*3.75, args.device)
            confidence = expit(-results["occlusion"])*expit(-results["expected_dist"])
            tracks = (results["tracks"]-shift)*3.75
            visible = (confidence > .5) & ((results["tracks"] >= 0) & (results["tracks"] < 512)).all(-1)
            visible &= ((tracks >= 0) & (tracks < 1920)).all(-1)
            old = old_root/(name+".npz")
            reproduction_max = None
            if old.exists():
                reference = np.load(old)
                reproduction_max = float(np.max(np.linalg.norm(tracks[0]-reference["tracks"], axis=-1)))
                if reproduction_max > .05:
                    raise RuntimeError(f"Original path did not reproduce {name}: {reproduction_max}px")
                print("  original reproduction max", reproduction_max, flush=True)
            dt.atomic_npz(path, tracks=tracks, model_tracks=results["tracks"], confidence=confidence,
                visible=visible, point_id=selected["point_id"], variants=np.array(VARIANTS),
                shift_model_px=shift, known_motion_model_px=offsets,
                feature_seconds=np.array(feature_seconds), inference_seconds=inference_seconds,
                original_reproduction_max_px=np.array(np.nan if reproduction_max is None else reproduction_max),
                feature_resolutions=np.array(features.resolutions), lowres_grid_shapes=np.array([f.shape[2:4] for f in features.lowres]))
            del features, images, results
            if args.device == "mps":
                torch.mps.synchronize(); torch.mps.empty_cache()
    unchanged = {p:dt.sha256(Path(p)) == digest for p, digest in config["input_sha256"].items()}
    if not all(unchanged.values()):
        raise RuntimeError("Benchmark input changed during computation")
    dt.atomic_json(args.output/"inference_verification.json", dict(inputs_unchanged=unchanged,
        seconds_this_invocation=time.monotonic()-start,
        artifact_sha256={p.name:dt.sha256(p) for p in args.output.iterdir() if p.is_file() and p.name != "inference_verification.json"}))
    print(f"Benchmark inference complete in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/tracking_corrections/0p5_hz"))
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    run(parser.parse_args())
