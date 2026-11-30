"""Boundary-driven FEM pilot, held-out motion validation and limited material contrasts."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'build/cache/matplotlib'))
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np
from scipy import ndimage, linalg
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
import fem_core as fem


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def distribution(a):
    a = np.asarray(a); a = a[np.isfinite(a)]
    return dict(n=len(a), median=float(np.median(a)), p95=float(np.percentile(a, 95)),
                maximum=float(a.max()), rms=float(np.sqrt(np.mean(a*a)))) if len(a) else dict(n=0)


def read_tracks(root, name, selection, alternate=False):
    n = len(selection['point_id']); arrays = []; digests = {}
    for tile in range(4):
        path = root/'dense/acquired'/f'{name}_tile{tile}.npz'
        digests[str(path)] = sha(path)
        with np.load(path) as f:
            arrays.append({k: f[k] for k in ['selection_index', 'tracks', 'visible', 'confidence', 'model_edge_distance']})
    owner = selection['owner_tile'].copy()
    if alternate:
        for i in range(n):
            candidates = np.flatnonzero(selection['tile_membership'][:, i])
            candidates = candidates[candidates != owner[i]]
            if len(candidates):
                origins = np.array([[-128, -128], [128, -128], [-128, 128], [128, 128]])[candidates]
                local = selection['query_xy'][i]-origins
                owner[i] = candidates[np.minimum(local, 512-local).min(1).argmax()]
    t = arrays[0]['tracks'].shape[1]
    positions = np.full((n, t, 2), np.nan); visible = np.zeros((n, t), bool)
    confidence = np.zeros((n, t)); edge = np.zeros((n, t))
    for tile, a in enumerate(arrays):
        ids = a['selection_index']; use = owner[ids] == tile; ii = ids[use]
        positions[ii] = a['tracks'][use]; visible[ii] = a['visible'][use]
        confidence[ii] = a['confidence'][use]; edge[ii] = a['model_edge_distance'][use]
    if not np.isfinite(positions).all():
        raise ValueError('Missing canonical track')
    # Anchor each displacement at its known query coordinate at acquisition t=0.
    anchored = selection['query_xy'][:, None]+positions-positions[:, :1]
    good = visible & (edge >= 16) & selection['reference_tissue'][:, None]
    good &= good[:, :1]
    if name in ['baseline', 'plus8', 'minus8']:
        ix = np.floor(positions+144).astype(int)
        inside = ((ix >= 0) & (ix < 800)).all(2)
        for k in range(t):
            ids = np.flatnonzero(inside[:, k]); hit = np.zeros(n, bool)
            hit[ids] = selection['allowance'][k, ix[ids, k, 1], ix[ids, k, 0]]
            good[:, k] &= hit
    return dict(positions=anchored, good=good, confidence=confidence, owner=owner), digests


def solve_scenario(mesh, q, data, uncertainty, nu=.3, plane='stress', band=32., radius=56., strict=False):
    distance = fem.polygon_distance(q, mesh['polygon'])
    support = distance <= band
    good = data['good'].copy()
    if strict:
        good &= data['confidence'] >= .8
    support &= good.mean(1) >= .9
    residual, rotation, offset = fem.rigid_frame(q, data['positions'], good, support)
    # Control-derived scales are heuristic weights, not inverse variances.
    quality = np.minimum(1., (.75/uncertainty)**2)
    boundary, diagnostic = fem.boundary_fit(mesh['nodes'][mesh['boundary']], q, residual,
                                             good*quality[:, None], support, radius)
    solver = fem.Elasticity(mesh, nu, plane)
    u, _, equilibrium = solver.solve(boundary)
    h, inside, elements = fem.observation_matrix(mesh, q)
    predicted_local = fem.point_prediction(h, u)
    predicted = np.einsum('nti,tij->ntj', q[:, None]+predicted_local, rotation)+offset
    nodes = np.einsum('nti,tij->ntj', mesh['nodes'][:, None]+u, rotation)+offset
    return dict(predicted=predicted, nodes=nodes, local_u=u, observed_local=residual,
                rotation=rotation, offset=offset, boundary_u=boundary, boundary_support=support,
                h=h, inside=inside, elements=elements, good=good, boundary_diagnostic=diagnostic,
                equilibrium=equilibrium, solver=solver, distance=distance)


def residual_metrics(predicted, observed, use, floor=None):
    norm = np.linalg.norm(predicted-observed, axis=2)
    result = distribution(norm[use])
    if floor is not None:
        result['fraction_over_twice_control_scale'] = float((norm[use] > np.broadcast_to(2*floor[:, None], use.shape)[use]).mean())
    return result


def material_regions(mesh):
    centers = mesh['nodes'][mesh['triangles']].mean(1)
    axis = np.linalg.eigh(np.cov(mesh['nodes'].T))[1][:, -1]
    if axis[1] < 0:
        axis = -axis
    projection = centers@axis
    cuts = np.quantile(projection, [.25, .5, .75])
    return np.searchsorted(cuts, projection), axis, cuts


class MaterialFit:
    def __init__(self, mesh, scenario, uncertainty, train, regions, nu=.3, plane='stress', regularization=.1, bound=1.4):
        self.model = fem.Elasticity(mesh, nu, plane, regions)
        self.scenario = scenario; self.train = train
        self.scale = np.broadcast_to(uncertainty[:, None], train.shape)[train]
        self.contrast = linalg.null_space(np.ones((1, 4)))
        self.regularization = regularization
        self.bound = bound
        self.cache = None; self.evaluations = 0

    def evaluate(self, parameters):
        if self.cache is not None and np.array_equal(self.cache[0], parameters):
            return self.cache[1:]
        moduli = np.exp(self.contrast@parameters)
        u, deriv, equilibrium = self.model.solve(self.scenario['boundary_u'], moduli, self.contrast)
        predicted = fem.point_prediction(self.scenario['h'], u)
        delta = (predicted-self.scenario['observed_local'])[self.train]
        norm = np.sqrt(self.train.sum())
        residual = (delta/self.scale[:, None]/norm).ravel()
        jac = np.stack([(fem.point_prediction(self.scenario['h'], du)[self.train]/self.scale[:, None]/norm).ravel() for du in deriv], axis=1)
        data_singular = np.linalg.svd(jac, compute_uv=False)
        residual = np.r_[residual, np.sqrt(self.regularization)*parameters]
        jac = np.r_[jac, np.sqrt(self.regularization)*np.eye(3)]
        self.cache = (parameters.copy(), residual, jac, predicted, u, data_singular, equilibrium)
        self.evaluations += 1
        return self.cache[1:]

    def fit(self):
        fit = least_squares(lambda p: self.evaluate(p)[0], np.zeros(3),
                            jac=lambda p: self.evaluate(p)[1], bounds=(-self.bound, self.bound),
                            max_nfev=40, ftol=1e-6, xtol=1e-6, gtol=1e-6)
        _, _, pred, u, singular, equilibrium = self.evaluate(fit.x)
        report = dict(relative_moduli=np.exp(self.contrast@fit.x).tolist(),
                      parameters=fit.x.tolist(), evaluations=self.evaluations, success=bool(fit.success),
                      optimality=float(fit.optimality), at_parameter_bound=bool((np.abs(fit.x) > self.bound-.001).any()), parameter_bound=self.bound,
                      data_jacobian_singular_values=singular.tolist(), regularization=self.regularization,
                      equilibrium=equilibrium)
        return pred, u, report


def analyze(root, recompute=False):
    threadpool_limits(4); start = time.monotonic(); destination = root/'fem'
    destination.mkdir(exist_ok=True)
    if (destination/'summary.json').exists() and not recompute:
        raise FileExistsError('FEM results exist; use --recompute explicitly')
    with np.load(root/'selection.npz') as f:
        selection = {k: f[k] for k in f.files}
    prep = json.loads((root/'preparation.json').read_text())
    source_hashes = {str(root/'selection.npz'): sha(root/'selection.npz'),
                     str(root/'preparation.json'): sha(root/'preparation.json'),
                     str(Path(__file__).resolve()): sha(Path(__file__)),
                     str(Path(fem.__file__).resolve()): sha(Path(fem.__file__))}
    if sha(root/'selection.npz') != prep['output_sha256']['selection.npz']:
        raise ValueError('Selection changed since tracking')
    verified = json.loads((root/'dense/acquired/verification.json').read_text())['output_sha256']
    selection['allowance'] = np.stack([ndimage.distance_transform_edt(~a) <= 8 for a in selection['tissue_masks']])
    q = selection['query_xy']; times = selection['times']; datasets = {}
    for name in ['baseline', 'plus8', 'minus8', 'frozen', 'translation']:
        datasets[name], hashes = read_tracks(root, name, selection)
        for path, digest in hashes.items():
            if digest != verified[Path(path).name]:
                raise ValueError(f'Tracks changed: {path}')
        source_hashes.update(hashes)
    datasets['alternate'], _ = read_tracks(root, 'baseline', selection, alternate=True)
    base = datasets['baseline']
    scales = []
    for name in ['plus8', 'minus8', 'alternate']:
        d = datasets[name]; valid = base['good'] & d['good']
        error = np.linalg.norm(d['positions']-base['positions'], axis=2)
        # Max over time is deliberately conservative for the boundary weighting.
        scales.append(np.max(np.where(valid, error, 0), axis=1))
    uncertainty = np.maximum(.75, np.maximum.reduce(scales))
    mesh = fem.image_mesh(selection['tissue_masks'][0, 144:656, 144:656], 24)
    main = solve_scenario(mesh, q, base, uncertainty)
    interior = main['inside'] & (main['distance'] > 48) & selection['reference_tissue']
    interior &= base['good'].mean(1) >= .9
    use = interior[:, None] & base['good']; use[:, 0] = False
    if np.any(interior & main['boundary_support']):
        raise AssertionError('Boundary/validation leakage')
    scenarios = dict(baseline=main); rows = []
    metrics = residual_metrics(main['predicted'], base['positions'], use, uncertainty)
    rows.append(dict(name='baseline', status='ok', **metrics))
    print(f'Primary FEM: {len(mesh["nodes"])} nodes / {len(mesh["triangles"])} elements, {interior.sum()} withheld interior locations; RMS {metrics["rms"]:.3f}px', flush=True)
    specs = [dict(name='mesh16', spacing=16), dict(name='mesh32', spacing=32),
             dict(name='nu0', nu=0.), dict(name='nu045', nu=.45),
             dict(name='plane_strain03', plane='strain'), dict(name='plane_strain045', plane='strain', nu=.45),
             dict(name='boundary44', radius=44.), dict(name='boundary68', radius=68.),
             dict(name='band24', band=24.), dict(name='band40', band=40.),
             dict(name='confidence08', strict=True),
             *[dict(name=k, dataset=k) for k in ['plus8', 'minus8', 'alternate', 'frozen', 'translation']]]
    for spec in specs:
        cfg = spec.copy(); name = cfg.pop('name'); spacing = cfg.pop('spacing', 24); dataset = cfg.pop('dataset', 'baseline')
        other_mesh = mesh if spacing == 24 else fem.image_mesh(selection['tissue_masks'][0, 144:656, 144:656], spacing)
        data = datasets[dataset]
        try:
            result = solve_scenario(other_mesh, q, data, uncertainty, **cfg)
        except ValueError as e:
            rows.append(dict(name=name, status='unavailable', reason=str(e)))
            print(f'{name}: unavailable: {e}', flush=True); continue
        t = result['predicted'].shape[1]
        common = use[:, :t] & result['good'] & result['inside'][:, None]
        m = residual_metrics(result['predicted'], data['positions'], common, uncertainty)
        delta = distribution(np.linalg.norm(result['predicted']-main['predicted'][:, :t], axis=2)[common]) if dataset not in ['frozen', 'translation'] else None
        rows.append(dict(name=name, status='ok', **m, boundary=result['boundary_diagnostic'],
                         prediction_change_from_primary=delta, nodes=len(other_mesh['nodes']), elements=len(other_mesh['triangles'])))
        if spacing == 24:
            scenarios[name] = result
        print(f'{name}: RMS {m["rms"]:.3f}px', flush=True)
    # Real-origin/alternate prediction changes include boundary sensitivity.
    prediction_scale = np.zeros(len(q))
    for name in ['plus8', 'minus8', 'alternate']:
        if name in scenarios:
            common = use & scenarios[name]['good']
            change = np.linalg.norm(scenarios[name]['predicted']-main['predicted'], axis=2)
            prediction_scale = np.maximum(prediction_scale, np.max(np.where(common, change, 0), axis=1))
    combined_scale = uncertainty+prediction_scale
    primary_error = np.linalg.norm(main['predicted']-base['positions'], axis=2)
    point_rms = np.sqrt(np.sum(primary_error**2*use, axis=1)/np.maximum(use.sum(1), 1))
    point_rms[~interior] = np.nan

    regions, region_axis, region_cuts = material_regions(mesh)
    block_fold = (np.floor(q[:, 0]/64).astype(int)+2*np.floor(q[:, 1]/64).astype(int)) % 3
    cycle = np.floor((times+1e-10)/2).astype(int)
    folds = []
    for spatial in range(3):
        for temporal in range(4):
            train = use & (block_fold[:, None] != spatial) & (cycle[None] != temporal) & (times[None] < 8)
            fitter = MaterialFit(mesh, main, uncertainty, train, regions)
            pred, _, info = fitter.fit()
            uniform = fem.point_prediction(main['h'], main['local_u'])
            observed = main['observed_local']
            info.update(spatial_fold=spatial, omitted_cycle=temporal, training_observations=int(train.sum()))
            for label, mask in [('joint', (block_fold[:, None] == spatial) & (cycle[None] == temporal)),
                                ('spatial', (block_fold[:, None] == spatial) & (cycle[None] != temporal) & (times[None] < 8)),
                                ('temporal', (block_fold[:, None] != spatial) & (cycle[None] == temporal)),
                                ('final_partial_cycle', np.broadcast_to(times[None] >= 8, use.shape))]:
                valid = use & mask
                a = residual_metrics(uniform, observed, valid); b = residual_metrics(pred, observed, valid)
                info[label] = dict(uniform=a, heterogeneous=b, rms_improvement_fraction=1-b['rms']/a['rms'])
            folds.append(info)
            print(f'CV space{spatial}/cycle{temporal}: joint improvement {100*info["joint"]["rms_improvement_fraction"]:.2f}%, E ratios {np.round(info["relative_moduli"], 2)}', flush=True)
    full_fit = MaterialFit(mesh, main, uncertainty, use & (times[None] < 8), regions)
    fitted_local, fitted_nodes, fit_report = full_fit.fit()
    fit_sensitivity = []
    for name in ['plus8', 'minus8', 'alternate', 'boundary44', 'boundary68', 'nu045', 'plane_strain03']:
        if name not in scenarios:
            continue
        sc = scenarios[name]; train = use & sc['good'] & (times[None] < 8)
        fit = MaterialFit(mesh, sc, uncertainty, train, regions,
                          nu=.45 if name == 'nu045' else .3, plane='strain' if name == 'plane_strain03' else 'stress')
        predicted, _, info = fit.fit()
        test = use & sc['good'] & (times[None] >= 8)
        before = residual_metrics(fem.point_prediction(sc['h'], sc['local_u']), sc['observed_local'], test)
        after = residual_metrics(predicted, sc['observed_local'], test)
        info.update(name=name, final_partial_cycle_improvement=1-after['rms']/before['rms'])
        fit_sensitivity.append(info)
        print(f'Material sensitivity {name}: {np.round(info["relative_moduli"], 2)}', flush=True)

    for name, options in [('regularization003', dict(regularization=.03)), ('regularization03', dict(regularization=.3)),
                          ('bound07', dict(bound=.7)), ('bound21', dict(bound=2.1))]:
        fit = MaterialFit(mesh, main, uncertainty, use & (times[None] < 8), regions, **options)
        predicted, _, info = fit.fit()
        test = use & (times[None] >= 8)
        before = residual_metrics(fem.point_prediction(main['h'], main['local_u']), main['observed_local'], test)
        after = residual_metrics(predicted, main['observed_local'], test)
        info.update(name=name, final_partial_cycle_improvement=1-after['rms']/before['rms'])
        fit_sensitivity.append(info)
        print(f'Material sensitivity {name}: {np.round(info["relative_moduli"], 2)}', flush=True)

    nonlinear_results = []
    nonlinear_nodes = None
    for name in ['baseline', 'plus8', 'minus8']:
        sc = scenarios[name]
        u, info = fem.solve_stvk(sc['solver'], sc['boundary_u'], sc['local_u'])
        predicted_local = fem.point_prediction(sc['h'], u)
        common = use & sc['good']
        info.update(name=name, error=residual_metrics(predicted_local, sc['observed_local'], common),
                    change_from_linear=distribution(np.linalg.norm(predicted_local-fem.point_prediction(sc['h'], sc['local_u']), axis=2)[common]))
        nonlinear_results.append(info)
        if name == 'baseline':
            nonlinear_nodes = np.einsum('nti,tij->ntj', mesh['nodes'][:, None]+u, sc['rotation'])+sc['offset']
        print(f'Finite-deformation {name}: RMS {info["error"]["rms"]:.3f}px', flush=True)

    deformation = fem.deformations(mesh, main['nodes'])
    local_deformation = fem.deformations(mesh, mesh['nodes'][:, None]+main['local_u'])
    f = local_deformation['F']; linear = .5*(f+f.swapaxes(-1, -2))-np.eye(2)
    nonlinear_difference = np.linalg.norm(local_deformation['green']-linear, axis=(-2, -1))
    if np.any(np.linalg.det(f) <= 0):
        raise ValueError('Inverted FEM element')
    np.savez_compressed(destination/'model.npz', **mesh, times=times, query_xy=q, point_id=selection['point_id'],
                        reference_tissue=selection['reference_tissue'], positions_observed=base['positions'], good=base['good'],
                        positions_predicted=main['predicted'], positions_nodes=main['nodes'],
                        local_u=main['local_u'], boundary_u=main['boundary_u'], rigid_rotation=main['rotation'], rigid_offset=main['offset'],
                        boundary_support=main['boundary_support'], interior=interior, validation_mask=use,
                        elements_for_points=main['elements'], control_scale_px=uncertainty,
                        boundary_prediction_scale_px=prediction_scale, combined_scale_px=combined_scale,
                        error_px=primary_error, point_rms_px=point_rms, regions=regions,
                        fitted_relative_moduli=np.array(fit_report['relative_moduli']), fitted_local_u=fitted_nodes,
                        nonlinear_positions_nodes=nonlinear_nodes, **deformation)
    with (destination/'point_validation.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['point_id', 'crop_x_px', 'crop_y_px', 'boundary_support', 'interior_validation', 'rms_error_px', 'rms_error_um', 'control_scale_px', 'boundary_prediction_scale_px'])
        for i in range(len(q)):
            writer.writerow([selection['point_id'][i], *q[i], bool(main['boundary_support'][i]), bool(interior[i]), point_rms[i], point_rms[i]*prep['pixel_um'], uncertainty[i], prediction_scale[i]])
    gains = [a['joint']['rms_improvement_fraction'] for a in folds]
    result = dict(pixel_um=prep['pixel_um'], frequency_hz=.5, time_range_s=[float(times[0]), float(times[-1])],
                  nodes=len(mesh['nodes']), elements=len(mesh['triangles']), boundary_nodes=len(mesh['boundary']),
                  boundary_support_points=int(main['boundary_support'].sum()), interior_validation_points=int(interior.sum()),
                  primary=metrics, point_rms=distribution(point_rms), boundary=main['boundary_diagnostic'],
                  primary_equilibrium_relative_residual=main['equilibrium'], scenarios=rows, cross_validation=folds,
                  heterogeneity_fit=fit_report, material_sensitivity=fit_sensitivity, finite_deformation=nonlinear_results,
                  joint_cv_gain=dict(median=float(np.median(gains)), minimum=float(min(gains)), maximum=float(max(gains)), positive_folds=int((np.array(gains)>0).sum())),
                  region_axis=region_axis.tolist(), region_cuts_px=region_cuts.tolist(),
                  model_strain_norm=distribution(deformation['strain_norm']),
                  linear_green_difference=distribution(nonlinear_difference),
                  model_minimum_jacobian=float(np.linalg.det(f).min()),
                  interior_fraction_rms_over_twice_combined_scale=float((point_rms[interior] > 2*combined_scale[interior]).mean()),
                  seconds=time.monotonic()-start, input_sha256=source_hashes,
                  output_sha256={name:sha(destination/name) for name in ['model.npz', 'point_validation.csv']},
                  method='P1 triangles; static linear isotropic elasticity in boundary-derived corotating frame. E=1 and thickness=1 are arbitrary scales. All boundary displacements inferred from a separate 32px band by local affine interpolation (56px radius). Interior validation is >48px from the initial polygon boundary, with no shared boundary IDs. FEM uses 64 acquired observations only. Displacements are track(t)-track(0), anchored at query coordinates. Model Green strain is a display/finite-kinematics diagnostic; equilibrium uses infinitesimal strain in the rotating frame.',
                  material_method='Four geometric longitudinal bands, no cell labels. Three zero-mean log-modulus contrasts; geometric mean E=1. Parameter bounds ±1.4, fixed quadratic regularization .1. Twelve held-out spatial-block/cycle fits; partial fifth cycle never trains parameters. Control-weighted residuals, no statistical confidence intervals. Single-start optimization and regularization do not establish a unique modulus map.',
                  limits='2D quasi-static pilot: no proof of plane stress/strain, negligible inertia, thickness or unloaded reference. Force is unused and no physical stress, absolute stiffness, viscosity or energy dissipation is inferred. Whole-crop boundary is prescribed, including natural-looking edges; boundary traction is not independently measured. Rejected observations remain absent. Track errors are correlated; controls are sensitivity tests, not ground truth. Known-affine tracking controls are not merged because their tile-centered warps differ.')
    save_json(destination/'summary.json', result)
    print(json.dumps({k:result[k] for k in ['seconds', 'primary', 'joint_cv_gain', 'model_minimum_jacobian', 'linear_green_difference']}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'output/native_crop/0p5_hz_full_tissue')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args(); analyze(args.root.resolve(), args.recompute)
