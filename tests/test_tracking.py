"""Coordinate, timing, occlusion, inference-equivalence and real encoding checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dense_track as dt


class Tracking(unittest.TestCase):
    def test_rectangular_coordinates_and_pixel_centers(self):
        xy = dt.seed_grid(np.ones((60, 120), bool), 20)
        np.testing.assert_array_equal(xy[0], [10.5, 10.5])
        q = dt.to_queries(xy, (60, 120), 512)
        np.testing.assert_array_equal(q[:, 0], 0)
        np.testing.assert_allclose(q[:, [2, 1]] * [120 / 512, 60 / 512], xy, rtol=1e-6)
        with self.assertRaises(ValueError):
            dt.seed_grid(np.zeros((60, 120), bool), 20)

    def test_source_alignment_and_synthetic_occlusion(self):
        tracks = np.array([[[2, 8], [14, 20], [26, 32]]], np.float32)
        visible = np.array([[True, False, True]])
        for frame in range(13):
            xy, good = dt.interpolate_tracks(tracks, visible, frame, 6)
            np.testing.assert_allclose(xy[0], [2 + 2 * frame, 8 + 2 * frame])
            self.assertEqual(bool(good[0]), frame in (0, 12))
        actual = np.arange(132 * 2, dtype=np.float32).reshape(1, 132, 2)
        xy, _ = dt.interpolate_tracks(actual, np.ones((1, 132), bool), 786, 6)
        np.testing.assert_array_equal(xy, actual[:, -1])
        for index in (-1, 787):
            with self.assertRaises(ValueError):
                dt.interpolate_tracks(actual, np.ones((1, 132), bool), index, 6)

    def test_visibility_excludes_nonfinite_outside_and_uncertain(self):
        tracks = np.array([[2, 3], [100, 3], [-.1, 3], [2, 50], [np.nan, 2], [2, 3], [2, 3]])
        confidence = np.array([.9, .9, .9, .9, .9, .5, np.nan])
        np.testing.assert_array_equal(dt.reliable(tracks, confidence, 100, 50, .5),
                                      [True, False, False, False, False, False, False])

    def test_query_feature_sampling_matches_full_video(self):
        import torch
        from tapnet.torch import tapir_model
        torch.manual_seed(7)
        model = tapir_model.TAPIR()
        # Independent random feature grids expose a time/axis transposition bug.
        low, high = torch.rand(1, 4, 8, 8, 256), torch.rand(1, 4, 16, 16, 128)
        features = tapir_model.FeatureGrids((low,), (high,), ((256, 256),))
        first = tapir_model.FeatureGrids((low[:, :1],), (high[:, :1],), ((256, 256),))
        video = torch.zeros(1, 4, 256, 256, 3)
        queries = torch.tensor([[[0, 13.2, 77.4], [0, 192.8, 31.9], [0, 255.5, .5]]])
        with torch.inference_mode():
            a = model.get_query_features(video, False, queries, features)
            b = model.get_query_features(video[:, :1], False, queries, first)
        torch.testing.assert_close(a.lowres[0], b.lowres[0], rtol=0, atol=0)
        torch.testing.assert_close(a.hires[0], b.hires[0], rtol=0, atol=0)

    def test_render_count_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "input with spaces.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=black:size=160x96:rate=30", "-frames:v", "7",
                            "-c:v", "libx264", str(video)], check=True)
            dt.atomic_json(root / "run.json", dict(points=1, video=dict(width=160, height=96, frames=3, fps=10)))
            tracks = np.array([[[20.5, 80.5], [40.5, 80.5], [60.5, 80.5]]], np.float32)
            dt.atomic_npz(root / "tracks.npz", tracks=tracks, visible=np.ones((1, 3), bool), query_xy=tracks[:, 0])
            args = types.SimpleNamespace(run=root, video=video, output=root / "result.mp4", factor=3, radius=2)
            dt.render(args)
            self.assertEqual(dt.probe(args.output), dt.probe(video))
            cap = cv2.VideoCapture(str(args.output))
            for t in range(7):
                ok, frame = cap.read()
                self.assertTrue(ok)
                # Below both text lines: the colored marker must follow the track.
                x = round(20 + 40 * t / 6)
                self.assertGreater(int(frame[80, x].max()), 100)
            cap.release()
            original_hash = dt.sha256(args.output)
            with self.assertRaises(FileExistsError):
                dt.render(args)
            self.assertEqual(dt.sha256(args.output), original_hash)
            args.output = root / "wrong.mp4"
            args.factor = 6
            with self.assertRaises(ValueError):
                dt.render(args)
            self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
