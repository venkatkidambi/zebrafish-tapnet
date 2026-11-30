"""Independent synthetic checks for phase sign, circular arithmetic and references."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy import sparse
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import analyze_neighbor_phase as p


class NeighborPhase(unittest.TestCase):
    def test_known_delay_with_drift_and_irregular_timestamps(self):
        t = np.linspace(0, 9.12, 64);t[1:-1] += .001*np.sin(np.arange(62))
        phi = np.deg2rad([0, 90, -45])
        x = 20*np.cos(np.pi*t[None]-phi[:, None]) + 3*t[None]+500
        xy = np.stack([x, 8+np.zeros_like(x)], axis=-1)
        result = p.fit_motion(xy, np.ones(x.shape), t, np.array([1., 0.]))
        np.testing.assert_allclose(np.abs(result["z"]), 20, atol=1e-10)
        np.testing.assert_allclose(p.wrap(np.angle(result["z"])-phi), 0, atol=1e-10)
        self.assertAlmostEqual(p.wrap(np.angle(result["z"][1])-np.angle(result["z"][0]))/np.pi, .5)

    def test_self_excluded_and_antiphase_is_not_inphase(self):
        q = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.]])
        graph = p.neighbor_graph(q, 3.)
        np.testing.assert_array_equal(graph.diagonal(), 0)
        z = np.array([-1, 1, 1, 1], complex)
        result = p.neighbor_metrics(z, np.ones(4, bool), graph, minimum=3)
        self.assertAlmostEqual(abs(result["lag_rad"][0]), np.pi)
        self.assertAlmostEqual(result["agreement"][0], -1)
        self.assertAlmostEqual(result["neighbor_resultant"][0], 1)

    def test_wrap_boundary_and_axis_sign_invariance(self):
        graph = sparse.csr_matrix(np.array([[0, 1], [1, 0]], float))
        z = np.exp(1j*np.deg2rad([179, -179]))
        first = p.neighbor_metrics(z, np.ones(2, bool), graph, minimum=1)
        other = p.neighbor_metrics(-z, np.ones(2, bool), graph, minimum=1)
        np.testing.assert_allclose(np.degrees(first["lag_rad"]), [-2, 2], atol=1e-12)
        np.testing.assert_allclose(first["lag_rad"], other["lag_rad"], atol=1e-12)

    def test_cancelled_neighbor_reference_is_undefined(self):
        graph = sparse.csr_matrix([[0., 1, 1], [1, 0, 0], [1, 0, 0]])
        result = p.neighbor_metrics(np.array([1, 1, -1], complex), np.ones(3, bool), graph, minimum=2)
        self.assertTrue(np.isnan(result["lag_rad"][0]))
        self.assertAlmostEqual(result["agreement"][0], 0)

    def test_weak_or_missing_neighbor_is_not_given_a_phase(self):
        graph = sparse.csr_matrix(np.ones((3, 3))-np.eye(3))
        result = p.neighbor_metrics(np.array([1, 0, np.nan], complex), np.ones(3, bool), graph, minimum=1)
        self.assertTrue(np.isnan(result["lag_rad"]).all())
        self.assertTrue(np.isnan(result["agreement"]).all())

    def test_identical_phases_and_uncertainty_propagation(self):
        graph = sparse.csr_matrix(np.ones((8, 8))-np.eye(8))
        result = p.neighbor_metrics(np.exp(1j*np.full(8, 1.2)), np.ones(8, bool), graph,
                                    error_angle=np.full(8, np.deg2rad(2)))
        np.testing.assert_allclose(result["lag_rad"], 0, atol=1e-12)
        np.testing.assert_allclose(result["agreement"], 1, atol=1e-12)
        self.assertTrue((np.degrees(result["sensitivity_rad"]) >= 4).all())

    def test_descriptive_center_never_contaminates_tested_reference(self):
        graph = sparse.csr_matrix(np.ones((4, 4))-np.eye(4))
        z = np.exp(1j*np.deg2rad([90, 0, 0, 0]))
        tested = np.array([False, True, True, True])
        r = p.neighbor_metrics(z, tested, graph, minimum=2, center_valid=np.ones(4, bool))
        np.testing.assert_allclose(np.degrees(r["lag_rad"]), [90, 0, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(r["neighbor_count"], [3, 2, 2, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
