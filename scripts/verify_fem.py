"""Independent closed-form assembly/QR checks of saved FEM results and artifacts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
from analyze_fem import sha, save_json
from render_fem import probe

ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    threadpool_limits(4); folder = root/'fem'
    s = json.loads((folder/'summary.json').read_text()); p = json.loads((folder/'presentation.json').read_text())
    for record in [s, p]:
        for path, digest in record['input_sha256'].items():
            assert sha(path) == digest, path
        for name, digest in record['output_sha256'].items():
            assert sha(folder/name) == digest, name
    prep = json.loads((root/'preparation.json').read_text())
    context_digest = sha(root/'context/0p5_hz.mkv')
    assert context_digest == prep['output_sha256']['0p5_hz.mkv']
    with np.load(folder/'model.npz') as f:
        m = {k:f[k] for k in f.files}
    x = m['nodes']; tri = m['triangles']; q = m['query_xy']; nt = len(m['times'])
    assert not (m['boundary_support'] & m['interior']).any()
    assert np.unique(m['point_id']).size == len(q)
    np.testing.assert_allclose(m['positions_observed'][:, 0], q, atol=1e-12)
    np.testing.assert_allclose(m['positions_nodes'][:, 0], x, atol=1e-11)
    np.testing.assert_allclose(np.linalg.det(m['rigid_rotation']), 1, atol=1e-12)
    # Independent closed-form barycentric derivatives and elasticity blocks.
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    twice_area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    assert (twice_area > 0).all()
    g = np.stack([np.c_[b[:, 1]-c[:, 1], c[:, 0]-b[:, 0]],
                  np.c_[c[:, 1]-a[:, 1], a[:, 0]-c[:, 0]],
                  np.c_[a[:, 1]-b[:, 1], b[:, 0]-a[:, 0]]], axis=1)/twice_area[:, None, None]
    lam, mu = .3/(1-.3**2), 1/(2*(1+.3))
    local = (lam*np.einsum('eai,ebj->eaibj', g, g)
             +mu*np.einsum('ij,eab->eaibj', np.eye(2), g@g.transpose(0, 2, 1))
             +mu*np.einsum('eaj,ebi->eaibj', g, g))*twice_area[:, None, None, None, None]/2
    local = local.reshape(-1, 6, 6)
    dofs = np.stack([2*tri, 2*tri+1], axis=2).reshape(-1, 6)
    row = np.repeat(dofs, 6, axis=1).ravel(); col = np.tile(dofs, (1, 6)).ravel()
    fixed = np.stack([2*m['boundary'], 2*m['boundary']+1], axis=1).ravel()
    free = np.setdiff1d(np.arange(2*len(x)), fixed)
    def solve(moduli):
        k = sparse.coo_matrix(((local*moduli[m['regions'], None, None]).ravel(), (row, col)), shape=(2*len(x), 2*len(x))).tocsc()
        u = np.zeros((2*len(x), nt)); u[fixed] = m['boundary_u'].transpose(0, 2, 1).reshape(-1, nt)
        u[free] = splu(k[free][:, free]).solve(-k[free][:, fixed]@u[fixed])
        return u.reshape(-1, 2, nt).transpose(0, 2, 1)
    independent = solve(np.ones(4))
    max_u = float(np.max(np.abs(independent-m['local_u'])))
    np.testing.assert_allclose(independent, m['local_u'], rtol=1e-10, atol=1e-10)
    elements = m['elements_for_points']; ids = np.flatnonzero(elements >= 0); element = elements[ids]
    weights = np.einsum('nai,ni->na', g[element], q[ids]-a[element])+np.array([1, 0, 0])
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-12)
    assert weights.min() >= -1e-9
    h = sparse.coo_matrix((weights.ravel(), (np.repeat(ids, 3), tri[element].ravel())), shape=(len(q), len(x))).tocsr()
    np.testing.assert_allclose((h@x)[ids], q[ids], atol=1e-10)
    def predict(u):
        return (h@u.reshape(len(x), -1)).reshape(len(q), nt, 2)
    uniform = predict(independent)
    observed = np.einsum('nti,tji->ntj', m['positions_observed']-m['rigid_offset'], m['rigid_rotation'])-q[:, None]
    lab = np.einsum('nti,tij->ntj', q[:, None]+uniform, m['rigid_rotation'])+m['rigid_offset']
    np.testing.assert_allclose(lab, m['positions_predicted'], atol=1e-10)
    error = np.linalg.norm(lab-m['positions_observed'], axis=2)
    np.testing.assert_allclose(error, m['error_px'], atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.mean(error[m['validation_mask']]**2)), s['primary']['rms'], atol=1e-10)

    # Verify boundary interpolation using QR least squares, not moment equations.
    qr_error = 0.; qr_count = 0
    for j in np.linspace(0, len(m['boundary'])-1, 24, dtype=int):
        node = x[m['boundary'][j]]; distance = np.linalg.norm(q-node, axis=1)
        candidates = m['boundary_support'] & (distance <= 56)
        for t in range(nt):
            use = candidates & m['good'][:, t]
            rel = (q[use]-node)/56
            weights = np.exp(-np.sum(rel*rel, axis=1)/(.5**2*2))*np.minimum(1., (.75/m['control_scale_px'][use])**2)
            design = np.c_[np.ones(use.sum()), rel]
            coefficient = np.linalg.lstsq(design*np.sqrt(weights[:, None]), observed[use, t]*np.sqrt(weights[:, None]), rcond=None)[0]
            qr_error = max(qr_error, float(np.abs(coefficient[0]-m['boundary_u'][j, t]).max())); qr_count += 1
    assert qr_error < 1e-9

    # Direct affine maps from triangle vertices independently verify all displayed Green strains.
    design = np.concatenate([np.ones((len(tri), 3, 1)), x[tri]], axis=2)
    rhs = m['positions_nodes'][tri].reshape(len(tri), 3, -1)
    coefficient = np.linalg.solve(design, rhs).reshape(len(tri), 3, nt, 2)
    f = coefficient[:, 1:].transpose(0, 2, 3, 1)
    green = .5*(f.swapaxes(-1, -2)@f-np.eye(2))
    np.testing.assert_allclose(f, m['F'], atol=1e-10)
    np.testing.assert_allclose(green, m['green'], atol=1e-10)
    assert (np.linalg.det(f) > 0).all()

    block = (np.floor(q[:, 0]/64).astype(int)+2*np.floor(q[:, 1]/64).astype(int)) % 3
    cycle = np.floor((m['times']+1e-10)/2).astype(int); scores = 0; max_score_error = 0.
    for fold in s['cross_validation']:
        spatial, temporal = fold['spatial_fold'], fold['omitted_cycle']
        train = m['validation_mask'] & (block[:, None] != spatial) & (cycle[None] != temporal) & (m['times'][None] < 8)
        assert train.sum() == fold['training_observations']
        moduli = np.array(fold['relative_moduli']); assert (moduli > 0).all()
        np.testing.assert_allclose(np.log(moduli).mean(), 0, atol=1e-12)
        prediction = predict(solve(moduli))
        for label, mask in [('joint', (block[:, None] == spatial) & (cycle[None] == temporal)),
                            ('spatial', (block[:, None] == spatial) & (cycle[None] != temporal) & (m['times'][None] < 8)),
                            ('temporal', (block[:, None] != spatial) & (cycle[None] == temporal)),
                            ('final_partial_cycle', np.broadcast_to(m['times'][None] >= 8, train.shape))]:
            test = mask & m['validation_mask']; assert not (train & test).any()
            for name, pred in [('uniform', uniform), ('heterogeneous', prediction)]:
                rms = float(np.sqrt(np.mean(np.sum((pred-observed)[test]**2, axis=1))))
                saved = fold[label][name]['rms']; max_score_error = max(max_score_error, abs(saved-rms))
                np.testing.assert_allclose(rms, saved, atol=1e-10); scores += 1
    # Re-run the numerical solver tests after final code changes, and verify movie timing.
    tests = subprocess.run([sys.executable, str(ROOT/'tests/test_fem.py')], capture_output=True, text=True, check=True)
    movie = probe(folder/'fem_analysis.mp4'); source = probe(root/'context/0p5_hz.mkv')
    assert movie['avg_frame_rate'] == source['avg_frame_rate']
    assert (int(movie['nb_read_frames']), movie['width'], movie['height']) == (379, 1536, 744)
    result = dict(input_and_output_hashes_verified=True, source_video_sha256=context_digest,
                  independent_uniform_solution_max_difference_px=max_u,
                  boundary_qr_checks=qr_count, boundary_qr_max_difference_px=qr_error,
                  independent_triangle_time_deformation_checks=int(len(tri)*nt),
                  heldout_score_checks=scores, maximum_score_difference_px=max_score_error,
                  boundary_and_validation_ids_disjoint=True, source_video_timing_preserved=True,
                  solver_test_output=tests.stderr.strip(), video=movie,
                  input_sha256={str(folder/'summary.json'):sha(folder/'summary.json'),
                                str(folder/'presentation.json'):sha(folder/'presentation.json'),
                                str(Path(__file__).resolve()):sha(Path(__file__)),
                                str(ROOT/'tests/test_fem.py'):sha(ROOT/'tests/test_fem.py')})
    save_json(folder/'verification.json', result); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'output/native_crop/0p5_hz_full_tissue')
    verify(parser.parse_args().root.resolve())
