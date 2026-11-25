"""Pretrained-model translation check and a reverse-time tracking audit.

Round-trip consistency detects some failures, but is NOT a ground-truth accuracy
measurement. Tracking errors use original-video pixels; forward-equivalence
differences retain native model units (model pixels or logits).
"""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import numpy as np
import torch
from tapnet.torch import tapir_model

import dense_track as dt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/bootstapir_checkpoint_v2.pt"))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    args = parser.parse_args()
    config = json.loads((args.run / "run.json").read_text())
    if dt.sha256(args.checkpoint) != dt.CHECKPOINT_SHA256:
        raise ValueError("Incorrect checkpoint")
    if dt.sha256(config["source"]) != config["source_sha256"]:
        raise ValueError("Source video changed")
    frames, _ = dt.read_video(config["source"], config["input_size"])
    size = config["input_size"]
    w, h = config["video"]["width"], config["video"]["height"]
    scale = np.array([w / size, h / size], np.float32)
    with np.load(args.run / "tracks.npz", allow_pickle=False) as data:
        tracks, visible, query_xy = data["tracks"], data["visible"], data["query_xy"]
        original_frames = (data["is_original_observation"] if "is_original_observation" in data.files
                           else np.ones(tracks.shape[1], bool))
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = tapir_model.TAPIR(pyramid_level=1, feature_extractor_chunk_size=4).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.to(args.device)
    started = time.monotonic()

    def infer(images, xy):
        features = dt.feature_grids_batched(model, images, args.device, config.get("feature_frame_batch", 8))
        first_features = tapir_model.FeatureGrids(tuple(f[:, :1] for f in features.lowres),
                                                 tuple(f[:, :1] for f in features.hires), features.resolutions)
        video = dt.normalize_frames(images[:1], args.device)
        queries = torch.from_numpy(dt.to_queries(xy, (h, w), size))[None].to(args.device)
        qf = model.get_query_features(video, False, queries, first_features)
        trajectories = model.estimate_trajectories((size,size), False, features, qf, queries, 16)
        result = {key: torch.stack(trajectories[key][model.num_pips_iter::model.num_pips_iter]).mean(0)[0]
                  for key in ("tracks", "occlusion", "expected_dist")}
        output = result["tracks"].cpu().numpy() * scale
        confidence = ((1 - result["occlusion"].sigmoid()) * (1 - result["expected_dist"].sigmoid())).cpu().numpy()
        return output, dt.reliable(output, confidence, w, h, config["confidence_threshold"])

    with torch.inference_mode():
        # Known asymmetric translation catches swaps of x/y, normalization and
        # scale mistakes, while measuring behavior on this frame's appearance.
        eligible = np.flatnonzero(((query_xy / scale > 24) & (query_xy / scale < size - 24)).all(1))
        if not len(eligible):
            raise ValueError("No interior queries for the translation check")
        selected = eligible[np.linspace(0, len(eligible) - 1, min(64, len(eligible)), dtype=int)]
        shift = np.array([8, -5], np.float32)
        shifted = cv2.warpAffine(frames[0], np.array([[1, 0, shift[0]], [0, 1, shift[1]]], np.float32),
                                (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        synthetic = np.stack([frames[0], shifted, frames[0]])
        synthetic_tracks, synthetic_visible = infer(synthetic, query_xy[selected])
        error = np.linalg.norm(synthetic_tracks[:, 1] - (query_xy[selected] + shift * scale), axis=-1)
        translation = dict(points=len(selected), known_shift_source_px=(shift * scale).tolist(),
                           error_px_percentiles=np.percentile(error, [50, 95, 100]).tolist(),
                           visible_fraction=float(synthetic_visible[:, 1].mean()))
        print("Translation check:", json.dumps(translation), flush=True)

        # Check the chunked implementation against official forward() directly.
        video = torch.from_numpy(synthetic)[None].to(args.device, torch.float32) / 127.5 - 1
        queries = torch.from_numpy(dt.to_queries(query_xy[selected[:8]], (h, w), size))[None].to(args.device)
        reference = model(video, queries, query_chunk_size=8)
        features = dt.feature_grids_batched(model, synthetic, args.device, 2)
        first = tapir_model.FeatureGrids(tuple(f[:, :1] for f in features.lowres),
                                         tuple(f[:, :1] for f in features.hires), features.resolutions)
        qf = model.get_query_features(video[:, :1], False, queries, first)
        custom = model.estimate_trajectories((size, size), False, features, qf, queries, 8)
        equivalence = {}
        for key in ("tracks", "occlusion", "expected_dist"):
            actual = torch.stack(custom[key][model.num_pips_iter::model.num_pips_iter]).mean(0)
            torch.testing.assert_close(actual, reference[key], atol=2e-4, rtol=2e-4)
            equivalence[key + "_max_abs_difference"] = float((actual - reference[key]).abs().max().cpu())
        del reference, features, first, qf, custom, video
        print("Official forward equivalence:", equivalence, flush=True)

        eligible = np.flatnonzero(visible[:, 0] & visible[:, -1])
        selected = eligible[np.linspace(0, len(eligible) - 1, min(64, len(eligible)), dtype=int)] if len(eligible) else np.array([], int)
        reverse_summary = dict(points=len(selected))
        if len(selected):
            reverse_tracks, reverse_visible = infer(frames[::-1], tracks[selected, -1])
            closure = np.linalg.norm(reverse_tracks[:, -1] - query_xy[selected], axis=-1)
            mutual = visible[selected] & reverse_visible[:, ::-1]
            disagreement = np.linalg.norm(reverse_tracks[:, ::-1] - tracks[selected], axis=-1)
            errors = disagreement[mutual]
            original_errors = disagreement[mutual & original_frames[None]]
            reverse_summary.update(
                endpoint_error_px_percentiles=np.percentile(closure, [50, 95, 100]).tolist(),
                endpoint_return_visible=int(reverse_visible[:, -1].sum()),
                mutually_visible_fraction=float(mutual.mean()),
                trajectory_disagreement_px_percentiles=np.percentile(errors, [50, 95, 100]).tolist() if errors.size else [],
                original_observation_disagreement_px_percentiles=np.percentile(original_errors, [50,95,100]).tolist() if original_errors.size else [],
                original_observation_frames=int(original_frames.sum()),
                endpoint_within_2_model_pixels=int((closure <= 2 * max(scale)).sum()),
                threshold_source_pixels=float(2 * max(scale)))
            dt.atomic_npz(args.run / "reverse_audit.npz", point_id=selected,
                          reverse_tracks=reverse_tracks, reverse_visible=reverse_visible,
                          endpoint_error_px=closure, mutual_visible=mutual,
                          trajectory_disagreement_px=disagreement)
    result = dict(source_sha256=config["source_sha256"], tracks_sha256=dt.sha256(args.run / "tracks.npz"),
                  checkpoint_sha256=dt.CHECKPOINT_SHA256,
                  translation=translation, official_forward_equivalence=equivalence,
                  reverse_consistency=reverse_summary, seconds=time.monotonic() - started,
                  interpretation="Consistency checks, not ground-truth cell or material-point accuracy")
    dt.atomic_json(args.run / "validation.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
