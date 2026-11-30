"""Independent coordinate/feature-sharing and image-motion control tests."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import benchmark_tracking_corrections as bench
import benchmark_image_motion as images


class CorrectionTests(unittest.TestCase):
    def test_synthetic_translation_has_known_pixel_truth(self):
        first = np.random.default_rng(2).integers(0, 256, (80, 90, 3), dtype=np.uint8)
        frames, shifts = bench.synthetic_motion(first)
        np.testing.assert_array_equal(frames[0], first)
        np.testing.assert_array_equal(frames[-1], first)
        for frame, (dx, dy) in zip(frames, shifts):
            np.testing.assert_array_equal(frame[30+dy, 40+dx], first[30, 40])
        self.assertTrue(np.any(shifts[:, 0] != shifts[:, 1]))

    def test_finer_grid_reuses_only_512_features(self):
        import torch
        from tapnet.torch import tapir_model
        low, high = torch.randn(1, 2, 64, 64, 3), torch.randn(1, 2, 128, 128, 2)
        feature = tapir_model.FeatureGrids((low[:, :, ::2, ::2], low[:, :, ::2, ::2], low),
            (high[:, :, ::2, ::2], high[:, :, ::2, ::2], high), ((256, 256), (256, 256), (512, 512)))
        result = bench.finer_features(feature)
        self.assertEqual(result.resolutions, ((512, 512), (512, 512)))
        self.assertIs(result.lowres[0], low)
        self.assertIs(result.lowres[1], low)
        self.assertIs(result.hires[0], high)

    def test_lk_translation_and_raster_conventions(self):
        rng = np.random.default_rng(3)
        first = cv2.GaussianBlur(rng.integers(0, 256, (256, 256), dtype=np.uint8), (5, 5), .8)
        q = np.array([[90.5, 90.5], [130.5, 115.5], [160.5, 150.5]], np.float32)
        shift = np.array([8, -5], np.float32)
        moved = cv2.warpAffine(first, np.array([[1, 0, 8], [0, 1, -5]], np.float32), (256, 256),
                              borderMode=cv2.BORDER_REFLECT_101)
        out, good, fb = images.lk_pair(first, moved, q, 31)
        self.assertTrue(good.all())
        np.testing.assert_allclose(out, q+shift, atol=.05, rtol=0)
        self.assertLess(float(fb.max()), .05)
        a = images.patches(first, q)
        b = images.patches(moved, q+shift)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(images.normalized_correlation(a, b), 1, atol=1e-6)

    def test_bounded_initializer_keeps_query_times_and_outputs(self):
        import torch
        from tapnet.torch import tapir_model
        torch.set_num_threads(2); torch.manual_seed(4)
        model = tapir_model.TAPIR(initial_resolution=(64, 64)).eval()
        grid = torch.randn(1, 7, 8, 8, 256)
        features = torch.randn(1, 3, 256)
        query = torch.tensor([[[0., 12., 15.], [3., 28., 30.], [6., 47., 48.]]])
        with torch.inference_mode():
            original = model.tracks_from_cost_volume(features, grid, query, im_shp=(1, 7, 64, 64, 3))
            bounded = bench.bounded_cost_volume(model.tracks_from_cost_volume, features, grid, query,
                                                im_shp=(1, 7, 64, 64, 3), frame_batch=2)
        for actual, expected in zip(bounded, original):
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
        for j, k in enumerate([0, 3, 6]):
            torch.testing.assert_close(bounded[0][0, j, k], query[0, j, [2, 1]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
