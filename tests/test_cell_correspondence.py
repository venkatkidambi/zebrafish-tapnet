"""Scientific checks for image labels, matching, null fields, and aggregation."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import cell_correspondence as cc
import cell_segmentation as cs
import adjust_cell_correspondence as ac


class Correspondence(unittest.TestCase):
    @staticmethod
    def grid():
        yy, xx = np.mgrid[4:93:4, 4:93:4]
        xy = np.c_[xx.ravel()+.5, yy.ravel()+.5]
        cell = np.where(xy[:, 0] < 48, 1, 2)
        centers = np.c_[np.where(cell == 1, 24.5, 72.5), np.full(len(xy), 48.5)]
        radius = np.linalg.norm(xy-centers, axis=1)
        a = dict(cell=cell, nucleus=np.where(radius < 16, cell, 0), cell_ok=np.ones(len(xy), bool),
                 nuclear_ok=np.ones(len(xy), bool), cell_distance=np.abs(xy[:, 0]-48),
                 nuclear_distance=np.abs(radius-16), edge=np.full(len(xy), 100.),
                 interface_distance=np.abs(xy[:, 0]-48), covariates=np.zeros((len(xy), 7)))
        return xy, a

    def test_raster_half_pixel_and_outside(self):
        im = np.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(cc.sample(im, np.array([[.5,.5],[2.5,1.5],[3.,1.],[-.1,.5]]), -1), [0,5,-1,-1])

    def test_mutual_overlap_does_not_accept_merged_cells(self):
        ref = np.tile([0, 1, 1, 2, 2], (4, 1))
        alt = np.where(ref > 0, 3, 0)
        _, iou = cs.label_overlap(ref, alt)
        self.assertEqual(int(np.sum(iou > 0)), 1)
        self.assertLessEqual(iou.max(), .5)

    def test_only_accepted_internal_interfaces(self):
        labels = np.tile([0, 1, 1, 2, 2, 3], (3, 1))
        b = cc.internal_boundaries(labels, np.array([False, True, True, False]))
        expected = np.zeros_like(b); expected[:, 2:4] = True
        np.testing.assert_array_equal(b, expected)

    def test_cell_matching_and_known_response(self):
        xy, a = self.grid()
        p = cc.matched_pairs(xy, a, cc.neighbors(xy), np.ones(len(xy), bool))
        self.assertGreaterEqual(len(p), 4)
        i, w, x = p.T
        self.assertTrue(np.all(a["cell"][i] == a["cell"][w]))
        self.assertTrue(np.all(a["cell"][i] != a["cell"][x]))
        du, dv = xy[w]-xy[i], xy[x]-xy[i]
        dw, dx = np.linalg.norm(du, axis=1), np.linalg.norm(dv, axis=1)
        self.assertLessEqual(np.max(np.abs(dw-dx)), 2.000001)
        angle = np.arccos(np.clip(np.abs(np.sum(du*dv, axis=1))/(dw*dx), 0, 1))
        self.assertLessEqual(angle.max(), np.deg2rad(20)+1e-8)
        response = np.zeros((len(xy), 4)); response[:, 0] = 3*a["cell"]
        effect, base = cc.pair_scores(p, response)
        np.testing.assert_allclose(base, 0)
        np.testing.assert_allclose(effect, 3/np.sqrt(2))
        np.testing.assert_allclose(cc.pair_scores(p, np.ones_like(response))[0], 0)

    def test_nuclear_pairs_stay_in_same_parent_cell(self):
        xy, a = self.grid()
        p = cc.matched_pairs(xy, a, cc.neighbors(xy), np.ones(len(xy), bool), kind="nucleus", guard=2)
        self.assertGreater(len(p), 0)
        i, w, x = p.T
        self.assertTrue(np.all(a["nucleus"][i] > 0))
        np.testing.assert_array_equal(a["nucleus"][i], a["nucleus"][w])
        np.testing.assert_array_equal(a["cell"][i], a["cell"][x])
        np.testing.assert_array_equal(a["nucleus"][x], 0)

    def test_covariate_caliper_and_invisibility_prevent_matches(self):
        xy, a = self.grid()
        a["covariates"][:, 0] = a["cell"]*10
        p = cc.matched_pairs(xy, a, cc.neighbors(xy), np.ones(len(xy), bool))
        self.assertEqual(len(p), 0)
        p = cc.matched_pairs(xy, a, cc.neighbors(xy), np.zeros(len(xy), bool))
        self.assertEqual(len(p), 0)

    def test_boundary_matching_same_cell_and_unique_controls(self):
        xy, a = self.grid()
        p = cc.matched_boundary_points(xy, a, np.ones(len(xy), bool))
        self.assertGreater(len(p), 0)
        n, f = p.T
        np.testing.assert_array_equal(a["cell"][n], a["cell"][f])
        self.assertTrue(np.all(a["interface_distance"][n] <= 4))
        self.assertTrue(np.all(a["cell_distance"][f] >= 12))
        self.assertEqual(len(f), len(np.unique(f)))

    def test_sparse_smooth_field_removes_affine_null(self):
        yy, xx = np.mgrid[0:1921:40, 0:1921:40]
        xy = np.c_[xx.ravel(), yy.ravel()]
        # Constant/linear spatial response has no biological boundary discontinuity.
        v = np.c_[xy[:, 0]/100, xy[:, 1]/200, np.ones(len(xy)), np.zeros(len(xy))]
        fitted = cc.smooth_field(xy, v, np.ones(len(xy)))
        self.assertLess(np.sqrt(np.mean((fitted-v)**2)), .01)

    def test_equal_cell_aggregation_not_point_pseudoreplication(self):
        effect = np.r_[np.full(100, 1.), 3.]
        result = cc.block_summary(effect, np.ones(101), np.r_[np.ones(100), 2], np.zeros((101, 2)))
        self.assertEqual(result["effect"], 2.)
        self.assertEqual(result["cells"], 2)
        self.assertIsNone(result["blocks"]["128"]["interval_95"])
        empty = cc.block_summary(np.array([]), np.array([]), np.array([]), np.empty((0, 2)))
        self.assertIsNone(empty["effect"])

    def test_covariate_adjustment_recovers_known_effect(self):
        rng = np.random.default_rng(22)
        delta = rng.normal(size=(240, 9)); delta[:, 6] = 0
        delta[:, 0] += .7  # Deliberate matching imbalance.
        y = .5 + 2*delta[:, 0] - .2*delta[:, 7]
        cells = np.repeat(np.arange(80), 3)
        xy = np.repeat(rng.uniform(0, 1920, (80, 2)), 3, axis=0)
        result = ac.adjusted_effect(y, delta, cells, xy)
        self.assertTrue(result["estimable"])
        self.assertAlmostEqual(result["effect"], .5, places=10)
        self.assertNotIn("visible_fraction", result["active_covariates"])
        np.testing.assert_allclose(result["blocks"]["256"]["interval_95"], [.5, .5], atol=1e-9)
        self.assertFalse(ac.adjusted_effect(y[:6], delta[:6], cells[:6], xy[:6])["estimable"])

    def test_image_only_segmentation_finds_synthetic_nuclei(self):
        yy, xx = np.mgrid[:176, :176]
        g = np.full(xx.shape, 2., np.float32); r = g.copy()
        for boundary in [16, 64, 112, 160]:
            g += 150*np.exp(-.5*((xx-boundary)/1.5)**2)*((yy >= 16)&(yy <= 160))
            g += 150*np.exp(-.5*((yy-boundary)/1.5)**2)*((xx >= 16)&(xx <= 160))
        for y in [40, 88, 136]:
            for x in [40, 88, 136]:
                r += 100*np.exp(-((xx-x)**2+(yy-y)**2)/(2*6**2))
        a, b = [cs.segment(g.astype(np.uint16), r.astype(np.uint16), scale=s) for s in (1, 2)]
        self.assertEqual(int(a["nuclei"].max()), 9)
        self.assertEqual(int(b["nuclei"].max()), 9)
        _, overlap = cs.label_overlap(a["cells"], b["cells"])
        self.assertGreater(np.median(overlap[1:]), .85)
        self.assertTrue(a["good"][a["cells"][88, 88]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
