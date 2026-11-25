"""Known deformations and independent direct calculations for feature analysis."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import motion_features as mf


def grid():
    y, x = np.mgrid[-6:7, -6:7]
    return np.c_[x.ravel(), y.ravel()]*4.


class Features(unittest.TestCase):
    def test_known_affine_shear_stretch_and_translation(self):
        xy = grid()
        fs = np.array([np.eye(2), [[1.1, .2], [.03, .9]], [[.95, -.1], [.2, 1.05]]])
        p = np.einsum("tij,nj->nti", fs, xy)+np.array([[0, 0], [100, -50], [-20, 90]])
        local = mf.local_deformation(p, np.ones(p.shape[:2]), mf.operators(xy, 18), 18)
        for t in range(3):
            good = local["valid"][:, t]
            self.assertGreater(good.sum(), 100)
            np.testing.assert_allclose(local["F"][good, t], np.broadcast_to(fs[t], (good.sum(), 2, 2)), atol=1e-12)
            expected = .5*(fs[t].T@fs[t]-np.eye(2))
            np.testing.assert_allclose(local["E"][good, t], np.broadcast_to(expected, (good.sum(), 2, 2)), atol=1e-12)
        self.assertLess(np.nanmax(local["d2"]), 1e-9)

    def test_rigid_rotation_has_no_strain_or_nonaffinity(self):
        xy = grid()
        p = [xy]
        for angle in (.6, 1.1):
            r = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            p.append(xy@r.T+[200, -110])
        p = np.stack(p, axis=1)
        result = mf.local_deformation(p, np.ones(p.shape[:2]), mf.operators(xy, 18), 18)
        self.assertLess(np.nanmax(np.abs(result["E"])), 1e-12)
        self.assertLess(np.nanmax(result["d2"]), 1e-9)
        np.testing.assert_allclose(result["rotation"][result["valid"][:, 2], 2], 1.1, atol=1e-12)

    def test_sparse_fit_matches_independent_weighted_lstsq(self):
        rng = np.random.default_rng(14)
        xy = grid()
        p = np.stack([xy, xy+rng.normal(size=xy.shape)], axis=1)
        w = rng.uniform(.55, 1, size=p.shape[:2])
        w[::9, 1] = 0
        radius = 18
        result = mf.local_deformation(p, w, mf.operators(xy, radius), radius)
        i = 84
        ids = np.flatnonzero((np.linalg.norm(xy-xy[i], axis=1) <= radius) & (np.arange(len(xy)) != i))
        q = xy[ids]-xy[i]
        ww = np.exp(-2*np.sum(q*q, axis=1)/radius**2)*w[ids, 0]*w[ids, 1]
        target = p[ids, 1]-p[i, 1]
        f = np.linalg.lstsq(q*np.sqrt(ww[:, None]), target*np.sqrt(ww[:, None]), rcond=None)[0].T
        d2 = np.sum(ww*np.sum((target-q@f.T)**2, axis=1))/ww.sum()
        np.testing.assert_allclose(result["F"][i, 1], f, atol=1e-12)
        self.assertAlmostEqual(result["d2"][i, 1], d2, places=11)

    def test_collinear_or_missing_support_is_masked(self):
        xy = np.c_[np.arange(50), np.zeros(50)]
        p = np.stack([xy, xy+[3, 5]], axis=1)
        result = mf.local_deformation(p, np.ones(p.shape[:2]), mf.operators(xy, 15), 15)
        self.assertFalse(result["valid"].any())
        self.assertTrue(np.isnan(result["E"]).all())
        xy = grid()
        p = np.stack([xy, xy], axis=1)
        w = np.ones(p.shape[:2])
        w[:, 1] = 0
        result = mf.local_deformation(p, w, mf.operators(xy, 18), 18)
        self.assertFalse(result["valid"][:, 1].any())

    def test_free_translation_control_handles_corrupted_boundary_center(self):
        xy = grid()
        p = np.stack([xy, xy], axis=1)
        i = 6
        p[i, 1] += [2, -1]
        weights = np.ones(p.shape[:2])
        mats = mf.operators(xy, 18)
        central = mf.local_deformation(p, weights, mats, 18)
        patch = mf.local_deformation(p, weights, mats, 18, free_translation=True)
        self.assertTrue(patch["valid"][i, 1])
        self.assertGreater(np.linalg.norm(central["E"][i, 1]), .001)
        np.testing.assert_allclose(patch["F"][i, 1], np.eye(2), atol=1e-12)
        self.assertLess(patch["d2"][i, 1], 1e-10)

    def test_return_correction_preserves_drift_and_removes_sampling_bias(self):
        t = np.arange(64)*.145
        beta = np.array([[[100, 200], [.3, -.7], [20, 5], [-3, 6]]])
        p = np.einsum("ta,nad->ntd", mf.basis(t), beta)
        result = mf.cycle_returns(p, np.ones(p.shape[:2]), t, beta)
        expected = np.broadcast_to(2*beta[:, 1, None], result["corrected_displacement_px"].shape)
        np.testing.assert_allclose(result["corrected_displacement_px"], expected, atol=1e-12)
        self.assertGreater(result["interpolation_bias_rms_px"][0], .01)
        self.assertLessEqual(result["end_hi"].max(), len(t)-1)
        self.assertTrue(np.all((result["alpha"] >= 0) & (result["alpha"] <= 1)))
        beta[:, 1] = 0
        p = np.einsum("ta,nad->ntd", mf.basis(t), beta)
        result = mf.cycle_returns(p, np.ones(p.shape[:2]), t, beta)
        self.assertLess(result["corrected_return_rms_px"][0], 1e-12)

    def test_checkerboard_preserves_both_seed_grid_parities(self):
        y, x = np.mgrid[0:12, 0:14]
        xy = np.c_[x.ravel(), y.ravel()]*8+4.5
        color = mf.checkerboard(xy)
        np.testing.assert_array_equal(color, ((x+y)%2).ravel())
        self.assertEqual(np.sum(color == 0), np.sum(color == 1))

    def test_cycle_configuration_ignores_translation_and_recovers_shear(self):
        xy = grid()
        nt = 4
        p = np.broadcast_to(xy[:, None], (len(xy), nt, 2)).copy()
        delta = np.broadcast_to(np.array([.4, -.8]), (len(xy), nt, 2)).copy()
        delta[..., 0] += .1*xy[:, None, 1]
        r = dict(start_index=np.arange(nt), displacement_px=delta, weights=np.ones((len(xy), nt)))
        result = mf.cycle_configuration(p, r, mf.operators(xy, 18)[0], 18)
        good = result["interval_valid"]
        f = np.array([[1, .1], [0, 1]])
        np.testing.assert_allclose(result["interval_F"][good], np.broadcast_to(f, (good.sum(), 2, 2)), atol=1e-12)
        self.assertLess(np.nanmax(result["interval_d2"]), 1e-10)
        self.assertGreater(np.nanmedian(result["configuration_return_rms_px"]), .1)

    def test_harmonics_recovered_with_missing_frames_and_irregular_times(self):
        rng = np.random.default_rng(3)
        t = np.arange(64)*.145+rng.uniform(-.0001, .0001, 64)
        x = mf.basis(t, 2)
        beta = rng.normal(size=(10, 6, 2))
        p = np.einsum("ta,nad->ntd", x, beta)
        w = np.ones(p.shape[:2])
        w[:, [7, 22, 45]] = 0
        p[:, [7, 22, 45]] = np.nan
        actual, residual = mf.regress(p, w, x)
        np.testing.assert_allclose(actual, beta, atol=1e-11)
        self.assertLess(residual.max(), 1e-11)

    def test_second_harmonic_improves_unseen_cycles_when_present(self):
        t = np.arange(64)*.145
        b = np.array([[[100, 200], [.1, -.2], [15, 0], [0, 3], [4, 0], [0, 2]]])
        p = np.einsum("ta,nad->ntd", mf.basis(t, 2), b)
        result, _ = mf.waveform(p, np.ones(p.shape[:2]), t, np.array([1., 0]))
        np.testing.assert_allclose(result["beta_h2"], b, atol=1e-10)
        self.assertGreater(result["held_cycle_rmse_gain"][0], .99999)
        self.assertLess(result["cycle_amplitude_cv"][0], 1e-10)
        self.assertLess(result["cycle_phase_sd_deg"][0], 1e-5)
        self.assertGreater(result["cycle_h1_phase_sd_deg"][0], 1)

    def test_ellipse_axis_ratio_and_near_circle_mask(self):
        b = np.zeros((3, 4, 2))
        b[:, 2, 0] = [10, 10, 0]
        b[:, 3, 1] = [2, 10, 0]
        result = mf.ellipse(b, np.zeros(3))
        self.assertAlmostEqual(result["ellipse_ratio"][0], .2)
        self.assertAlmostEqual(result["ellipse_axis_deg"][0], 0)
        self.assertTrue(np.isnan(result["ellipse_axis_deg"][1:]).all())

    def test_isotropic_strain_has_no_principal_direction(self):
        t = np.arange(64)*.145
        e = .1*np.cos(np.pi*t)[None, :, None, None]*np.eye(2)[None, None]
        shape = (1, len(t))
        local = dict(E=e, valid=np.ones(shape, bool), area=.2*np.cos(np.pi*t)[None],
                     rotation=np.zeros(shape), d2=np.zeros(shape))
        result = mf.local_descriptors(local, np.ones(shape), t)
        self.assertTrue(np.isnan(result["extension_axis_deg"]).all())
        self.assertAlmostEqual(result["strain_rms"][0], .1, places=10)

    def test_circular_phase_wrap_and_antiphase_response(self):
        n = 10
        matrix = sparse.csr_matrix(np.ones((n, n))-np.eye(n))
        phase = np.r_[np.full(5, np.pi-.01), np.full(5, -np.pi+.01)]
        f = np.c_[np.cos(phase)*10, np.zeros(n), np.sin(phase)*10, np.zeros(n)]
        r = mf.coordination(f, phase, np.ones(n, bool), np.zeros(n), matrix)
        self.assertGreater(np.nanmin(r["response_similarity"]), .99)
        self.assertLess(np.nanmax(r["neighbor_phase_spread_deg"]), 1)
        self.assertGreater(np.nanmin(r["phase_agreement"]), .99)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        unittest.main(verbosity=2)
