"""Check counterfactual image geometry and periodicity interpretation."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import audit_tracking_bias as audit
import dense_track as dt


class BiasAudit(unittest.TestCase):
    def test_integer_translation_preserves_pixels_both_signs(self):
        frames = np.arange(3*40*50*3).reshape(3, 40, 50, 3).astype(np.uint8)
        original = frames.copy()
        for dx, dy in [(8, 8), (-8, -8), (16, 16), (3, -5)]:
            moved = audit.integer_shift(frames, (dx, dy))
            np.testing.assert_array_equal(moved[:, 18+dy, 20+dx], frames[:, 18, 20])
        np.testing.assert_array_equal(frames, original)
        self.assertIs(audit.integer_shift(frames, (0, 0)), frames)
        with self.assertRaises(ValueError):
            audit.integer_shift(frames, (.5, 1))

    def test_physical_query_and_prediction_roundtrip(self):
        xy = np.array([[256.5, 333.5], [815.5, 1200.5]], np.float32)
        for shift in [(8, 8), (-8, -8), (16, 16)]:
            shifted_query = dt.to_queries(xy+np.array(shift)*3.75, (1920, 1920), 512)
            restored = (shifted_query[:, [2, 1]]-shift)*3.75
            np.testing.assert_allclose(restored, xy, rtol=0, atol=1e-4)

    def test_grid_fixed_and_tissue_fixed_phase_predictions(self):
        xy = np.array([[30+60*i, 30+60*j] for i in range(8) for j in range(8)], float)
        original = audit.periodic_coefficient(xy)
        for shift in [30., -30., 60.]:
            # Physical structures move with the translated image and are restored.
            physical = audit.periodic_coefficient((xy+shift)-shift)
            np.testing.assert_allclose(physical, original, atol=1e-12)
            # A grid-fixed pattern stays on the shifted raster grid before restoration.
            grid = audit.periodic_coefficient(xy-shift)
            expected = original*np.exp(-2j*np.pi*shift/60)
            np.testing.assert_allclose(grid, expected, atol=1e-12)

    def test_selection_is_unique_and_has_four_complete_patches(self):
        yy, xx = np.mgrid[244:1660:8, 244:1660:8]
        q = np.c_[xx.ravel()+.5, yy.ravel()+.5].astype(np.float32)
        tracks = np.repeat(q[:, None], 3, axis=1)
        visible = np.ones(tracks.shape[:2], bool)
        ids, patch, centers = audit.select_queries(q, tracks, visible, np.ones(3, bool), 1920, 1920)
        self.assertEqual(len(ids), 384); self.assertEqual(len(np.unique(ids)), 384)
        self.assertEqual(len(centers), 4)
        for k in range(4):
            self.assertEqual(int((patch == k).sum()), 81)
            self.assertEqual(len(np.unique(q[ids[patch == k], 0])), 9)
            self.assertEqual(len(np.unique(q[ids[patch == k], 1])), 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
