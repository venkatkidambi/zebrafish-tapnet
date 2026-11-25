"""Check batched-feature equivalence and benchmark query batches on the real clip."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
from tapnet.torch import tapir_model

import dense_track as dt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    device = "mps"
    if not torch.backends.mps.is_available():
        raise RuntimeError("This benchmark requires Metal GPU access")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    checkpoint = Path("checkpoints/bootstapir_checkpoint_v2.pt")
    if dt.sha256(checkpoint) != dt.CHECKPOINT_SHA256:
        raise ValueError("Checkpoint checksum mismatch")
    frames, first = dt.read_video(args.source, 512)
    xy = dt.seed_grid(dt.tissue_mask(first), 8)
    selected = xy[np.linspace(0, len(xy)-1, 64, dtype=int)]
    queries = torch.from_numpy(dt.to_queries(selected, first.shape[:2], 512))[None].to(device)
    model = tapir_model.TAPIR(pyramid_level=1, feature_extractor_chunk_size=4).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.to(device)
    result = dict(source=str(args.source.resolve()), input_frames=len(frames),
                  model_resolution=512, feature_batch=8, sampled_queries=64)
    with torch.inference_mode():
        video = dt.normalize_frames(frames[:5], device)
        reference = model(video, queries[:, :8], query_chunk_size=8)
        small = dt.feature_grids_batched(model, frames[:5], device, batch_size=2)
        reference_features = model.get_feature_grids(video, False)
        feature_differences = []
        for a, b in zip((*small.lowres, *small.hires), (*reference_features.lowres, *reference_features.hires)):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
            feature_differences.append(float((a-b).abs().max().cpu()))
        first_features = tapir_model.FeatureGrids(tuple(f[:, :1] for f in small.lowres),
                                                 tuple(f[:, :1] for f in small.hires), small.resolutions)
        qf = model.get_query_features(video[:, :1], False, queries[:, :8], first_features)
        estimates = model.estimate_trajectories((512,512), False, small, qf, queries[:, :8], 8)
        prediction_differences = {}
        for key in ("tracks", "occlusion", "expected_dist"):
            value = torch.stack(estimates[key][model.num_pips_iter::model.num_pips_iter]).mean(0)
            torch.testing.assert_close(value, reference[key], atol=5e-4, rtol=2e-4)
            prediction_differences[key] = float((value-reference[key]).abs().max().cpu())
        result["official_forward_equivalence"] = prediction_differences
        result["maximum_feature_difference"] = max(feature_differences)
        print("Official forward equivalence:", prediction_differences, flush=True)
        del video, small, reference_features, first_features, qf, estimates, value, reference, a, b
        torch.mps.empty_cache()
        start = time.monotonic()
        features = dt.feature_grids_batched(model, frames, device, 8,
                    lambda done,total: print(f"Benchmark features {done}/{total}", flush=True)
                    if done % 64 == 0 or done == total else None)
        torch.mps.synchronize()
        result["feature_seconds"] = time.monotonic()-start
        first_features = tapir_model.FeatureGrids(tuple(f[:, :1] for f in features.lowres),
                                                 tuple(f[:, :1] for f in features.hires), features.resolutions)
        video = dt.normalize_frames(frames[:1], device)
        qf = model.get_query_features(video, False, queries, first_features)
        del video, first_features, frames
        torch.mps.synchronize()
        torch.mps.empty_cache()
        result["feature_allocation_gib"] = torch.mps.current_allocated_memory()/2**30
        result["recommended_working_set_gib"] = torch.mps.recommended_max_memory()/2**30
        baseline = None
        benchmark = []
        for chunk in [16, 32, 64]:
            start = time.monotonic()
            estimates = model.estimate_trajectories((512,512), False, features, qf, queries, chunk)
            tracks = torch.stack(estimates["tracks"][model.num_pips_iter::model.num_pips_iter]).mean(0).cpu()
            torch.mps.synchronize()
            seconds = time.monotonic()-start
            if baseline is None:
                baseline = tracks
            else:
                torch.testing.assert_close(tracks, baseline, atol=1e-3, rtol=1e-4)
            row = dict(query_chunk=chunk, seconds_for_64_queries=seconds,
                       tracks_max_difference_from_chunk16=float((tracks-baseline).abs().max()),
                       driver_allocated_gib=torch.mps.driver_allocated_memory()/2**30)
            benchmark.append(row)
            print(json.dumps(row), flush=True)
            del estimates, tracks
            torch.mps.empty_cache()
        result["query_benchmarks"] = benchmark
        result["recommended_chunk"] = min(benchmark, key=lambda row: row["seconds_for_64_queries"])["query_chunk"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dt.atomic_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
