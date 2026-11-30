"""PCA sign/phase and hard spatial constraints for native motion clustering."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import cluster_native_motion as m


class MotionClusters(unittest.TestCase):
    def test_per_track_pca_and_delayed_own_axis_phase(self):
        t = np.linspace(0, 9.12, 64);angle = np.deg2rad(37)
        axis = np.array([np.cos(angle), np.sin(angle)])
        phase = np.deg2rad([0, 65, -170])
        projected = 15*np.cos(np.pi*t[None]-phase[:, None])+.4*t[None]
        points = np.array([100., 250.])+projected[..., None]*axis
        f = m.track_features(points, np.ones(projected.shape), t, np.array([1., 0.]))
        np.testing.assert_allclose(f["axis"], np.tile(axis, (3, 1)), atol=1e-12)
        np.testing.assert_allclose(f["pca_fraction"], 1, atol=1e-12)
        np.testing.assert_allclose(np.angle(f["z"]*np.exp(-1j*phase)), 0, atol=1e-10)
        np.testing.assert_allclose(f["amplitude"], 15, atol=1e-10)

    def test_axis_flip_changes_score_sign_but_not_motion_identity(self):
        a = np.array([[1., 0.], [1., 0.]])
        z = np.exp(1j*np.deg2rad([179, -179]))
        angle, phase = m.motion_difference(a[:1], z[:1], -a[1:], -z[1:])
        np.testing.assert_allclose(angle, 0, atol=1e-12)
        np.testing.assert_allclose(phase, 2, atol=1e-12)
        _, opposite = m.motion_difference(a[:1], z[:1], a[:1], -z[:1])
        np.testing.assert_allclose(opposite, 180, atol=1e-12)

    def test_isotropic_motion_does_not_have_a_qualified_axis(self):
        t = np.linspace(0, 8, 64, endpoint=False)
        xy = np.c_[10*np.cos(np.pi*t), 10*np.sin(np.pi*t)][None]
        f = m.track_features(xy, np.ones((1, 64)), t, np.array([1., 0.]))
        self.assertAlmostEqual(f["pca_fraction"][0], .5)
        self.assertFalse(f["usable"][0])

    def test_sparse_complete_matches_independent_scipy_cut(self):
        rng = np.random.default_rng(47);q = rng.normal(size=(30, 2))
        d = pdist(q)/1.1;i, j = np.triu_indices(len(q), 1);pairs = np.c_[i, j]
        labels, raw, _ = m.bounded_complete(len(q), pairs, d, np.ones(len(d), bool), minimum_points=1)
        expected = fcluster(linkage(d, method="complete"), 1., criterion="distance")
        self.assertEqual(adjusted_rand_score(raw, expected), 1.)
        np.testing.assert_array_equal(labels, raw)

    def test_spatial_chain_cannot_bridge_the_image(self):
        q = np.c_[np.arange(12)*3., np.zeros(12)]
        i, j = np.triu_indices(len(q), 1);pairs = np.c_[i, j]
        distance = np.linalg.norm(q[i]-q[j], axis=1)
        _, raw, _ = m.bounded_complete(len(q), pairs, distance/12., distance <= 3.5, minimum_points=1)
        self.assertGreater(len(np.unique(raw)), 1)
        for group in np.unique(raw):
            points = q[raw == group]
            self.assertLessEqual(pdist(points).max() if len(points)>1 else 0, 12.)
        self.assertNotEqual(raw[0], raw[-1])

    def test_disconnected_nearby_points_do_not_merge(self):
        _, raw, _ = m.bounded_complete(2, np.array([[0, 1]]), np.array([.5]), np.array([False]), minimum_points=1)
        self.assertNotEqual(raw[0], raw[1])

    def test_opposite_phase_is_incompatible_even_when_close(self):
        pairs = np.array([[0, 1], [0, 2], [1, 2]])
        labels, _, _ = m.run_partition(3, pairs, np.ones(3), np.ones(3), np.ones(3),
            np.zeros(3), np.array([0., 180., 180.]))
        # No four-point cluster; raw groups must still preserve phase split.
        _, raw, _ = m.run_partition(3, pairs, np.ones(3), np.ones(3), np.ones(3),
            np.zeros(3), np.array([0., 180., 180.]))
        self.assertEqual(raw[0], raw[1]);self.assertNotEqual(raw[0], raw[2])
        self.assertTrue((labels == -1).all())

    def test_later_spatial_separation_is_also_bounded(self):
        q = np.array([[0., 0.], [2., 0.]])
        tracks = np.array([[[0., 0.], [0., 0.]], [[2., 0.], [20., 0.]]])
        pairs, initial, maximum, common = m.spatial_pairs(q, tracks, np.ones((2, 2), bool), 1., 12.)
        np.testing.assert_array_equal(initial, [2.]);np.testing.assert_array_equal(maximum, [20.])
        _, raw, _ = m.run_partition(2, pairs, initial, maximum, common, np.zeros(1), np.zeros(1))
        self.assertNotEqual(raw[0], raw[1])

    def test_identical_features_equal_spatial_only_partition(self):
        q = np.c_[np.arange(20)*2., np.zeros(20)];i, j = np.triu_indices(20, 1);pairs = np.c_[i, j]
        d = np.linalg.norm(q[i]-q[j], axis=1)
        args = (20, pairs, d, d, np.ones(len(d)), np.zeros(len(d)), np.zeros(len(d)))
        a = m.run_partition(*args)[1];b = m.run_partition(*args, spatial_only=True)[1]
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
