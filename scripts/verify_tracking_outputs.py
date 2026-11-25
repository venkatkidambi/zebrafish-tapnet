"""Audit completed frequency runs and overlays against the preserved split inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import dense_track as dt


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("tracking", type=Path)
    args = parser.parse_args()
    manifest_path = args.split / "segments.json"
    manifest = json.loads(manifest_path.read_text())
    preserved = json.loads((args.split / "cleanup.json").read_text())["tracking_cleanup"]["frequency_videos_sha256"]
    results = []
    for segment in manifest["segments"]:
        label = segment["label"]
        run = args.tracking / label
        source = args.split / segment["video"]
        overlay = args.tracking / f"{label}_tracked.mp4"
        config = json.loads((run / "run.json").read_text())
        quality = json.loads((run / "quality.json").read_text())
        validation = json.loads((run / "validation.json").read_text())
        rendered = json.loads(overlay.with_suffix(".json").read_text())
        source_hash, tracks_hash = dt.sha256(source), dt.sha256(run / "tracks.npz")
        require(source_hash == preserved[source.name] == config["source_sha256"] == rendered["input_sha256"],
                f"{label}: source changed")
        require(tracks_hash == rendered["tracks_sha256"], f"{label}: overlay uses different tracks")
        require(tracks_hash == validation["tracks_sha256"] and source_hash == validation["source_sha256"],
                f"{label}: validation uses different inputs")
        require(config["checkpoint_sha256"] == dt.CHECKPOINT_SHA256, f"{label}: wrong checkpoint")
        require(rendered["factor"] == 1, f"{label}: overlay must show direct predictions")
        info = dt.probe(source)
        require(info == dt.probe(overlay) == config["video"] == rendered["video"],
                f"{label}: video dimensions/count/rate mismatch")
        provenance, frame_arrays = dt.input_provenance(source, info, manifest_path)
        require(provenance == config["input_provenance"] == quality["input_provenance"],
                f"{label}: provenance mismatch")
        n, t = config["points"], info["frames"]
        with np.load(run / "tracks.npz", allow_pickle=False) as data:
            tracks, visible, xy = data["tracks"], data["visible"], data["query_xy"]
            require(tracks.shape == (n, t, 2) and visible.shape == (n, t), f"{label}: track shape")
            for key in ("tracks", "confidence", "occlusion_logits", "expected_dist_logits"):
                require(np.isfinite(data[key]).all(), f"{label}: nonfinite {key}")
                if key != "tracks":
                    require(data[key].shape == (n, t), f"{label}: {key} shape")
            np.testing.assert_array_equal(data["point_id"], np.arange(n))
            np.testing.assert_array_equal(data["query_tyx"][:, 0], 0)
            queries = dt.to_queries(xy, (info["height"], info["width"]), config["input_size"])
            np.testing.assert_array_equal(data["query_tyx"], queries)
            require(hashlib.sha256(queries.tobytes()).hexdigest() == config["query_sha256"],
                    f"{label}: queries changed")
            mask = cv2.imread(str(run / "seed_mask.png"), cv2.IMREAD_GRAYSCALE)
            require(mask is not None and mask.shape == (info["height"], info["width"]), f"{label}: mask shape")
            np.testing.assert_array_equal(xy, dt.seed_grid(mask > 0, config["spacing"]))
            for key, expected in frame_arrays.items():
                np.testing.assert_array_equal(data[key], expected, err_msg=f"{label}: {key}")
            np.testing.assert_allclose(data["playback_seconds"], np.arange(t)/info["fps"], rtol=0, atol=1e-12)
            confidence = data["confidence"]
            require(((confidence >= 0) & (confidence <= 1)).all(), f"{label}: confidence range")
            # Stable sigmoid(-logit), avoiding overflow for extreme logits.
            expected_confidence = np.exp(-np.logaddexp(0, data["occlusion_logits"])) * np.exp(-np.logaddexp(0, data["expected_dist_logits"]))
            np.testing.assert_allclose(confidence, expected_confidence, atol=3e-7, rtol=1e-5)
            np.testing.assert_array_equal(visible, dt.reliable(tracks, confidence, info["width"],
                                                              info["height"], config["confidence_threshold"]))
            np.testing.assert_array_equal(visible.sum(0), quality["visible_per_frame"])
            # Google's refinement may move even the query-frame prediction.
            # Preserve that result and audit its reported displacement; do not
            # silently pin it to the seed or assume exact zero query error.
            anchor_error = np.linalg.norm(tracks[:, 0] - xy, axis=-1)
            np.testing.assert_allclose([np.median(anchor_error), anchor_error.max()],
                                       [quality["query_error_px_median"], quality["query_error_px_max"]],
                                       rtol=0, atol=1e-6)
            require(quality["points"] == n and quality["source_frames"] == t, f"{label}: summary count")
            visible_range = [int(visible.sum(0).min()), int(visible.sum(0).max())]
        require(bool(validation["official_forward_equivalence"]), f"{label}: missing model check")
        require(validation["reverse_consistency"]["original_observation_frames"] == provenance["original_observations"],
                f"{label}: reverse audit observation count")
        row = dict(label=label, nominal_hz=segment["nominal_hz"], points=n, input_frames=t,
                   original_observations=provenance["original_observations"],
                   synthetic_input_frames=provenance["synthetic_input_frames"],
                   grid_spacing_px=config["spacing"], visible_points_range=visible_range,
                   visible_fraction=quality["visible_fraction"], inference_seconds=quality["inference_wall_seconds"],
                   source_sha256=source_hash, tracks_sha256=tracks_hash, overlay_sha256=dt.sha256(overlay),
                   overlay=str(overlay.resolve()), validation=validation)
        results.append(row)
        print(f"Verified {label}: {n} points × {t} frames; source unchanged; direct overlay matches", flush=True)
    report = dict(status="passed", all_original_videos_unchanged=True,
                  input_frames=sum(r["input_frames"] for r in results),
                  point_frame_predictions=sum(r["points"]*r["input_frames"] for r in results),
                  segments=results,
                  interpretation="Data integrity and model consistency checks; not ground-truth biological accuracy")
    dt.atomic_json(args.tracking / "verification.json", report)


if __name__ == "__main__":
    main()
