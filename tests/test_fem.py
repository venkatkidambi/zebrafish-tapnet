import os
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'build/cache/matplotlib'))
sys.path.insert(0, str(ROOT/'scripts'))
import fem_core as fem


def rectangle():
    y, x = np.mgrid[0:7, 0:9]
    nodes = np.c_[x.ravel(), y.ravel()].astype(float)
    tri = Delaunay(nodes).simplices
    sign = np.linalg.det(nodes[tri[:, 1:]]-nodes[tri[:, :1]])
    tri[sign < 0] = tri[sign < 0][:, [0, 2, 1]]
    bd = np.flatnonzero((nodes[:, 0] == 0) | (nodes[:, 0] == 8) | (nodes[:, 1] == 0) | (nodes[:, 1] == 6))
    return dict(nodes=nodes, triangles=tri, boundary=bd)


class FEMTests(unittest.TestCase):
    def test_affine_patch_and_energy(self):
        mesh = rectangle(); q = mesh['nodes']
        strain = np.array([[.02, .013], [.013, -.006]])
        u = (q@strain.T+np.array([3., -7.]))[:, None]
        for plane in ['stress', 'strain']:
            model = fem.Elasticity(mesh, .3, plane)
            predicted, _, balance = model.solve(u[mesh['boundary']])
            np.testing.assert_allclose(predicted, u, atol=1e-12)
            k = model.assemble(np.ones(len(mesh['triangles'])))
            eps = np.array([.02, -.006, .026])
            self.assertAlmostEqual(.5*u.ravel()@(k@u.ravel()), .5*48*eps@fem.elasticity_matrix(.3, plane)@eps, places=11)
            self.assertLess(balance, 1e-12)

    def test_rigid_modes(self):
        mesh = rectangle(); q = mesh['nodes']; model = fem.Elasticity(mesh)
        k = model.assemble(np.ones(len(mesh['triangles'])))
        modes = [np.tile([1., 0.], (len(q), 1)), np.tile([0., 1.], (len(q), 1)), np.c_[-q[:, 1], q[:, 0]]]
        for mode in modes:
            np.testing.assert_allclose(k@mode.ravel(), 0, atol=1e-13)

    def test_finite_rigid_rotation_and_frame(self):
        mesh = rectangle(); q = mesh['nodes']; angle = 1.2
        r = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        pos = np.stack([q, q@r.T+[13, -29]], axis=1)
        d = fem.deformations(mesh, pos)
        np.testing.assert_allclose(d['green'], 0, atol=1e-13)
        residual, rotations, offsets = fem.rigid_frame(q, pos, np.ones(pos.shape[:2], bool), np.ones(len(q), bool))
        np.testing.assert_allclose(residual, 0, atol=1e-13)
        np.testing.assert_allclose(np.einsum('nti,tij->ntj', q[:, None]+residual, rotations)+offsets, pos, atol=1e-13)

    def test_stiffness_scale_not_identifiable(self):
        mesh = rectangle(); q = mesh['nodes']; model = fem.Elasticity(mesh)
        bc = np.c_[np.sin(q[:, 0]), np.cos(q[:, 1])][mesh['boundary'], None]
        a, _, _ = model.solve(bc, np.array([1.]))
        b, _, _ = model.solve(bc, np.array([178.]))
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_material_sensitivity(self):
        mesh = rectangle(); regions = (mesh['nodes'][mesh['triangles']].mean(1)[:, 0] > 4).astype(int)
        model = fem.Elasticity(mesh, regions=regions); q = mesh['nodes']
        bc = np.c_[.02*q[:, 0], .01*q[:, 1]**2][mesh['boundary'], None]
        contrast = np.array([[1.], [-1.]])
        _, jac, _ = model.solve(bc, np.exp([.3, -.3]), contrast)
        h = 1e-5
        a, _, _ = model.solve(bc, np.exp((.3+h)*contrast[:, 0]))
        b, _, _ = model.solve(bc, np.exp((.3-h)*contrast[:, 0]))
        np.testing.assert_allclose(jac[0], (a-b)/(2*h), rtol=1e-6, atol=1e-10)

    def test_boundary_interpolation_affine(self):
        mesh = rectangle(); q = mesh['nodes']; support = np.zeros(len(q), bool); support[mesh['boundary']] = True
        u = np.stack([q@np.array([[.1, .2], [-.1, .3]])+[2, 1], np.zeros_like(q)], axis=1)
        fitted, _ = fem.boundary_fit(q[mesh['boundary']], q, u, np.ones(u.shape[:2], bool), support, 15)
        np.testing.assert_allclose(fitted, u[mesh['boundary']], atol=1e-12)

    def test_finite_deformation_tangent_and_energy(self):
        mesh = rectangle(); model = fem.Elasticity(mesh)
        rng = np.random.default_rng(4)
        u = .015*rng.normal(size=mesh['nodes'].shape); direction = rng.normal(size=u.shape)
        energy, force, k = fem.stvk_state(model, u)
        h = 1e-6
        ea, fa, _ = fem.stvk_state(model, u+h*direction, False)
        eb, fb, _ = fem.stvk_state(model, u-h*direction, False)
        np.testing.assert_allclose((fa-fb)/(2*h), k@direction.ravel(), rtol=1e-6, atol=1e-8)
        self.assertAlmostEqual((ea-eb)/(2*h), force@direction.ravel(), places=7)

    def test_finite_deformation_affine_patch(self):
        mesh = rectangle(); model = fem.Elasticity(mesh); q = mesh['nodes']
        u = (q@np.array([[.15, .07], [-.04, -.02]]).T+[2, -1])[:, None]
        guess, _, _ = model.solve(u[mesh['boundary']])
        solved, info = fem.solve_stvk(model, u[mesh['boundary']], guess)
        np.testing.assert_allclose(solved, u, atol=1e-10)
        self.assertLess(info['maximum_relative_equilibrium_residual'], 1e-10)

    def test_concave_mesh_and_interpolation(self):
        mask = np.zeros((512, 512), np.uint8); mask[20:490, 20:200] = 1; mask[300:490, 20:490] = 1
        mesh = fem.image_mesh(mask, 24)
        points = mesh['nodes'][mesh['triangles']].mean(1)
        h, inside, _ = fem.observation_matrix(mesh, points)
        self.assertTrue(inside.all())
        np.testing.assert_allclose(h@mesh['nodes'], points, atol=1e-10)
        _, outside, _ = fem.observation_matrix(mesh, np.array([[400., 100.]]))
        self.assertFalse(outside[0])


if __name__ == '__main__':
    unittest.main()
