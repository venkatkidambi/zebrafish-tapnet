"""Figures, report and a native-resolution three-panel FEM validation movie."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'build/cache/matplotlib'))
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import fem_core as fem
from analyze_fem import sha, save_json


def probe(path):
    raw = subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                   '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames', '-of', 'json', str(path)])
    return json.loads(raw)['streams'][0]


def figures(folder, model, summary, first):
    m = model; q = m['query_xy']; mu = summary['pixel_um']; inside = m['interior']; use = m['validation_mask']
    color = plt.colormaps['magma']; output = []
    def backdrop(ax, title):
        ax.imshow(first, extent=(0, 512, 512, 0), alpha=.6)
        ax.set(xlim=(0, 512), ylim=(512, 0), aspect='equal', title=title,
               xlabel='Reference crop x (px)', ylabel='Reference crop y (px)')
    def save(fig, stem):
        for ext in ['png', 'pdf']:
            p = folder/f'{stem}.{ext}'; fig.savefig(p, dpi=180); output.append(p)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout='constrained')
    ax = axes[0, 0]; backdrop(ax, 'Mesh and independent interior validation')
    ax.triplot(m['nodes'][:, 0], m['nodes'][:, 1], m['triangles'], color='white', lw=.35, alpha=.6)
    support = m['boundary_support'] & ((q >= 0) & (q < 512)).all(1)
    ax.scatter(*q[support].T, s=4, c='#22d9e8', label='Boundary input')
    ax.scatter(*q[inside].T, s=4, c='#ffde59', label='Interior validation')
    ax.legend(fontsize=8, loc='upper right')
    ax = axes[0, 1]; backdrop(ax, 'Uniform FEM: interior displacement error')
    sc = ax.scatter(*q[inside].T, c=mu*m['point_rms_px'][inside], s=12, cmap=color, vmin=0)
    fig.colorbar(sc, ax=ax, label='RMS error (µm)', shrink=.8)
    ax = axes[0, 2]; backdrop(ax, 'Tracking + boundary prediction sensitivity')
    sc = ax.scatter(*q[inside].T, c=mu*m['combined_scale_px'][inside], s=12, cmap=color, vmin=0)
    fig.colorbar(sc, ax=ax, label='Conservative scale (µm); not a CI', shrink=.8)
    ax = axes[1, 0]
    e = m['error_px']; denominator = np.maximum(use.sum(0), 1)
    rms = np.sqrt((e*e*use).sum(0)/denominator)*mu; rms[0] = np.nan
    ax.plot(m['times'], rms, label='Uniform FEM error', color='#b8562b')
    displacement = np.linalg.norm(m['positions_observed']-q[:, None], axis=2)
    ax.plot(m['times'], mu*np.sqrt((displacement**2*use).sum(0)/denominator), label='Observed displacement', color='#237b9b')
    ax.set(xlabel='Acquired time (s)', ylabel='RMS (µm)', title='Motion versus prediction error'); ax.legend(fontsize=8)
    ax = axes[1, 1]
    rows = [r for r in summary['scenarios'] if r['status'] == 'ok' and r['name'] not in ['frozen', 'translation']]
    ax.barh([r['name'] for r in rows], [mu*r['rms'] for r in rows], color='#528f9d')
    ax.invert_yaxis(); ax.set(xlabel='Interior error RMS (µm)', title='Sensitivity of uniform model'); ax.tick_params(axis='y', labelsize=8)
    ax = axes[1, 2]
    values = [(r['name'], r['rms']) for r in summary['scenarios'] if r['name'] in ['baseline', 'frozen', 'translation']]
    values += [('finite deformation', summary['finite_deformation'][0]['error']['rms'])]
    ax.bar([r[0] for r in values], [mu*r[1] for r in values], color=['#b8562b', '#777777', '#777777', '#528f9d'])
    ax.set(ylabel='Interior error RMS (µm)', title='Synthetic controls and nonlinear check')
    ax.tick_params(axis='x', labelrotation=20, labelsize=9)
    fig.suptitle('Boundary-driven FEM pilot: measured boundary motion, predicted interior motion\nUniform plane-stress model; absolute stiffness and stress are not measured', fontsize=15)
    save(fig, 'fem_validation')

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout='constrained')
    ax = axes[0, 0]; backdrop(ax, 'Four geometric bands used in the exploratory model')
    polygons = m['nodes'][m['triangles']]
    collection = PolyCollection(polygons, array=m['regions'], cmap='tab10', edgecolors='none', alpha=.7, clim=(-.5, 3.5))
    ax.add_collection(collection)
    for k in range(4):
        center = polygons[m['regions'] == k].mean((0, 1)); ax.text(*center, chr(65+k), ha='center', fontsize=18, color='white')
    ax = axes[0, 1]
    gains = 100*np.array([r['joint']['rms_improvement_fraction'] for r in summary['cross_validation']]).reshape(3, 4)
    for i in range(3):
        ax.plot(np.arange(4), gains[i], 'o-', label=f'Spatial fold {i+1}')
    ax.axhline(0, color='grey', lw=.7); ax.set(xticks=range(4), xticklabels=['0–2', '2–4', '4–6', '6–8'],
                xlabel='Withheld cycle interval (s)', ylabel='RMS reduction (%)', title='Joint spatial AND temporal holdout')
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for r in summary['cross_validation']:
        ax.plot(range(4), r['relative_moduli'], color='#bbbbbb', alpha=.55, lw=.8)
    ax.plot(range(4), summary['heterogeneity_fit']['relative_moduli'], 'o-', color='#225d78', label='Primary exploratory fit')
    for name, style in [('regularization003', '--'), ('regularization03', ':'), ('bound07', '-.')]:
        r = next(r for r in summary['material_sensitivity'] if r['name'] == name)
        ax.plot(range(4), r['relative_moduli'], style, label=name)
    ax.set(xticks=range(4), xticklabels=list('ABCD'), ylabel='Relative E (geometric mean = 1)',
           title='Fitted contrast depends on constraints'); ax.legend(fontsize=8)
    ax = axes[1, 1]
    all_fits = [summary['heterogeneity_fit'], *summary['material_sensitivity']]
    names = ['primary']+[r['name'] for r in summary['material_sensitivity']]
    ratio = [max(r['relative_moduli'])/min(r['relative_moduli']) for r in all_fits]
    ax.barh(names, ratio, color=['#bd6538' if r['at_parameter_bound'] else '#528f9d' for r in all_fits])
    ax.invert_yaxis(); ax.set(xlabel='Largest / smallest fitted relative E', title='Orange: an optimization bound is active'); ax.tick_params(axis='y', labelsize=8)
    fig.suptitle('Exploratory four-region comparison — predictive improvement does not identify cell stiffness\nBands are geometry-defined; fit sensitivity is not a confidence interval', fontsize=14)
    save(fig, 'material_model_comparison')
    return output


def video(root, folder, m, summary):
    destination = folder/'fem_analysis.mp4'; temp = folder/'fem_analysis.partial.mp4'
    info = probe(root/'context/0p5_hz.mkv'); fps = info['avg_frame_rate']
    encoder = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                                '-s', '1536x744', '-r', fps, '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                                '-preset', 'fast', '-crf', '18', '-threads', '4', '-pix_fmt', 'yuv420p',
                                '-movflags', '+faststart', str(temp)], stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(root/'context/0p5_hz.mkv')); tri = m['triangles']; mu = summary['pixel_um']
    mesh = {k:m[k] for k in ['nodes', 'triangles', 'boundary']}; _, grad, _, _ = fem.element_geometry(mesh)
    lookup = (255*plt.colormaps['magma'](np.linspace(0, 1, 256))[:, :3][:, ::-1]).astype(np.uint8)
    strain_limit = float(np.ceil(np.percentile(m['strain_norm'], 95)*100)/100)
    error_limit_um = float(np.ceil(summary['primary']['p95']*mu*2)/2)
    images = []; counts = []; frames = 0
    def text(canvas, line, xy, scale=.48, color=(235, 235, 235)):
        cv2.putText(canvas, line, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    def bar(canvas, x, vmax, label):
        gradient = cv2.resize(lookup[None], (210, 12), interpolation=cv2.INTER_NEAREST)
        canvas[615:627, x:x+210] = gradient
        text(canvas, f'0                    >= {vmax:g}', (x, 644), .4)
        text(canvas, label, (x, 665), .4)
    try:
        for k in range(379):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('Source video ended early')
            a, b = k//6, min(k//6+1, 63); alpha = (k%6)/6
            interpolate = lambda field: (1-alpha)*m[field][:, a]+alpha*m[field][:, b]
            observed = interpolate('positions_observed'); predicted = interpolate('positions_predicted'); nodes = interpolate('positions_nodes')
            good = m['good'][:, a] & (m['good'][:, b] if alpha else m['good'][:, a])
            show = good & ((observed >= 0) & (observed < 512)).all(1)
            patch = frame[144:656, 144:656]
            left, center, right = patch.copy(), patch.copy(), (patch*.55).astype(np.uint8)
            for i in np.flatnonzero(show & (m['elements_for_points'] >= 0)):
                color = (235, 205, 20) if m['boundary_support'][i] else ((80, 225, 255) if m['interior'][i] else (150, 150, 150))
                cv2.circle(left, tuple(np.floor(observed[i]).astype(int)), 1, color, -1, cv2.LINE_AA)
            f = np.einsum('eai,eaj->eij', nodes[tri], grad)
            e = .5*(f.transpose(0, 2, 1)@f-np.eye(2)); magnitude = np.linalg.norm(e, axis=(1, 2))
            colors = lookup[np.minimum(255, np.floor(magnitude/strain_limit*255).astype(int))]
            overlay = center.copy()
            polygons = np.floor(nodes[tri]).astype(np.int32)
            for polygon, color in zip(polygons, colors):
                cv2.fillConvexPoly(overlay, polygon, tuple(map(int, color)), cv2.LINE_AA)
            center = cv2.addWeighted(overlay, .75, center, .25, 0)
            cv2.polylines(center, list(polygons), True, (175, 175, 175), 1, cv2.LINE_AA)
            error = np.linalg.norm(predicted-observed, axis=1)*mu
            ids = np.flatnonzero(show & m['interior'])
            for j, i in enumerate(ids):
                color = tuple(map(int, lookup[min(255, int(error[i]/error_limit_um*255))]))
                end = tuple(np.floor(observed[i]).astype(int)); cv2.circle(right, end, 2, color, -1, cv2.LINE_AA)
                if j%12 == 0 and ((predicted[i] >= 0) & (predicted[i] < 512)).all():
                    cv2.arrowedLine(right, tuple(np.floor(predicted[i]).astype(int)), end, (230, 230, 230), 1, cv2.LINE_AA, tipLength=.4)
            canvas = np.full((744, 1536, 3), 20, np.uint8)
            canvas[80:592] = np.concatenate([left, center, right], axis=1)
            seconds = (1-alpha)*m['times'][a]+alpha*m['times'][b]
            text(canvas, f'0.5 Hz FEM pilot | {seconds:5.2f} s | native image scale | material patch defined at first frame', (14, 25), .62)
            for x, title in [(12, 'MEASURED TRACK DISPLACEMENTS'), (524, 'UNIFORM FEM: PREDICTED DEFORMATION'), (1036, 'WITHHELD INTERIOR: PREDICTION ERROR')]:
                text(canvas, title, (x, 62), .51)
            text(canvas, 'Cyan: boundary input | Yellow: interior validation', (12, 620), .43)
            text(canvas, 'Positions anchored to the initial query coordinates.', (12, 646), .43)
            text(canvas, 'Grey: other tracks inside the reference mesh.', (12, 672), .43)
            bar(canvas, 524, 100*strain_limit, 'FEM Green-strain tensor norm (%)')
            bar(canvas, 1036, error_limit_um, 'Position error (um); arrows at actual scale')
            if len(ids):
                text(canvas, f'Shown interior RMS: {np.sqrt(np.mean(error[ids]**2)):.3f} um | {len(ids)} points', (1036, 690), .43)
            label = 'Acquired image and FEM solution' if k%6 == 0 else 'Blended image; linear interpolation between acquired solutions'
            text(canvas, label+' | Boundary-driven model; no measured stress or stiffness', (12, 718), .48)
            encoder.stdin.write(canvas.tobytes()); counts.append(len(ids)); frames += 1
            if k in [0, 36, 84, 189, 378]:
                path = folder/f'fem_preview_{k:04d}.png'; cv2.imwrite(str(path), canvas); images.append(path)
        if cap.read()[0]:
            raise ValueError('Unexpected additional video frames')
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('FEM video encoding failed')
        checked = probe(temp)
        if (int(checked['width']), int(checked['height']), int(checked['nb_read_frames'])) != (1536, 744, 379) or checked['avg_frame_rate'] != fps:
            raise AssertionError('FEM video dimensions, frame count or timing changed')
        temp.replace(destination)
    finally:
        cap.release()
        if encoder.poll() is None:
            encoder.kill(); encoder.wait()
        temp.unlink(missing_ok=True)
    return [destination, *images], dict(**checked, display_frames=frames, minimum_visible_validation_points=min(counts),
                                       maximum_visible_validation_points=max(counts), strain_color_limit=strain_limit,
                                       error_color_limit_um=error_limit_um, intermediate_frames_are_display_interpolation=True)


def report(folder, s):
    mu = s['pixel_um']; good = [r for r in s['scenarios'] if r['status'] == 'ok']
    lines = ['NATIVE 0.5 HZ TISSUE: BOUNDARY-DRIVEN FEM PILOT', '',
             'RESULT',
             f"Uniform-model interior RMS error: {s['primary']['rms']:.4f}px = {s['primary']['rms']*mu:.4f}um; p95={s['primary']['p95']*mu:.4f}um.",
             f"Four-region model: median joint spatial/cycle holdout RMS reduction {100*s['joint_cv_gain']['median']:.2f}% ({100*s['joint_cv_gain']['minimum']:.2f} to {100*s['joint_cv_gain']['maximum']:.2f}%; {s['joint_cv_gain']['positive_folds']}/12 folds improve).",
             'These results show limits of this uniform 2D model. A modest predictive gain with heterogeneous parameters does not uniquely establish biological stiffness heterogeneity.',
             'The primary contrast fit reaches a parameter bound; changing regularization changes the contrast. Relative moduli are model parameters, not measured cell stiffness.', '',
             'DOMAIN AND OBSERVATIONS',
             f"{s['nodes']} mesh nodes, {s['elements']} linear triangular elements, {s['boundary_nodes']} boundary nodes. {s['boundary_support_points']} boundary-band tracks provide input; {s['interior_validation_points']} distinct interior locations are reserved for validation.",
             'Mesh geometry comes from the first green-channel tissue mask within the original 512px field. Small outline simplification is 1.25px; boundary vertices are sampled no more than 12px apart. Primary interior mesh spacing is 24px; 16px and 32px meshes test discretization. This numerical spacing is not established biological resolution.',
             'A fixed initial material patch is followed over time; tissue entering from outside this reference patch is not added to the mesh. Surrounding context tracks may support boundary interpolation. No mesh element represents an identified cell.',
             'Track displacement is p(t)-p(0), anchored to the known query coordinate. This removes initial localization offset, but does not remove time-varying tracking bias. Measurements use actual acquisition times and all 64 acquired frames; interpolated images are used only for viewing.',
             'All mesh boundaries receive measured displacement conditions, including the natural-looking tissue outline. No crop edge is assumed traction-free. This tests interior consistency conditional on the observed boundary and does not infer unknown surface tractions.', '',
             'SOLVER AND DATA SEPARATION', s['method'],
             'No interior validation positions are used to fit boundary motion or the bulk rigid coordinate frame. Boundary point IDs and validation IDs are disjoint. Boundary regression weights use tracking-control disagreement scales, not calibrated probability or variance.',
             'No body forces or inertia are modeled. Plane stress with nu=0.3 is an explicitly provisional primary assumption. Plane strain and alternative Poisson ratios are sensitivity scenarios, not measurements of out-of-plane mechanics.',
             'Sparse compiled SciPy/SuperLU factorization is reused across all 64 right-hand sides. The existing C++ image pipeline is unchanged; no dependency downloads or new tracking inference were required.', '',
             'UNIFORM-MODEL SENSITIVITY (ERROR IN NATIVE PIXELS)',
             'scenario | RMS | median | p95']
    for r in good:
        lines.append(f"{r['name']:22s} | {r['rms']:.4f} | {r['median']:.4f} | {r['p95']:.4f}")
    lines += ['', 'UNAVAILABLE CHECKS — NOT COUNTED AS PASSED']
    for r in s['scenarios']:
        if r['status'] != 'ok':
            lines.append(r['name']+': '+r['reason'])
    lines += ['', 'FINITE-DEFORMATION CHECK',
              'A 2D St Venant-Kirchhoff model uses exact finite-strain kinematics, the same reference mesh and boundary conditions, and consistent Newton tangents. This checks sensitivity to linearization with one alternative constitutive model; it is not validated tissue physics.']
    for r in s['finite_deformation']:
        lines.append(f"{r['name']}: RMS {r['error']['rms']:.4f}px; linear/nonlinear prediction difference RMS {r['change_from_linear']['rms']:.4f}px; maximum Newton residual {r['maximum_relative_equilibrium_residual']:.3g}.")
    lines += [f"Largest linear-vs-Green strain difference in the primary solution: {100*s['linear_green_difference']['maximum']:.2f} percentage points (p95 {100*s['linear_green_difference']['p95']:.2f}). Large local boundary strains limit small-strain interpretation. Minimum primary element Jacobian: {s['model_minimum_jacobian']:.4f}.", '',
              'HETEROGENEOUS MODEL AND VALIDATION', s['material_method'],
              'Spatial folds are 64px blocks assigned deterministically to three groups. For each of four full 2s intervals, both one spatial group and that entire interval are withheld from parameter fitting. The joint score uses only their intersection. Boundary observations remain prescribed during held-out intervals, as required by a displacement-driven prediction.',
              'Every fit is compared with the uniform model under identical boundary data. The final partial cycle (t>=8s) is never used to fit material parameters. Four geometric bands run along the principal axis of the reference geometry; they are not inferred biological groups.',
              'The prediction fit includes an arbitrary regularization strength and finite parameter bounds. Their sensitivity is retained. Repeated observations, neighboring points and folds are correlated; no p-value or confidence interval is claimed.',
              'Relative E for primary fit (A-D): '+', '.join(f'{v:.4f}' for v in s['heterogeneity_fit']['relative_moduli']), '',
              'MATERIAL PARAMETER SENSITIVITY: A, B, C, D']
    for r in s['material_sensitivity']:
        lines.append(r['name']+': '+', '.join(f'{v:.4f}' for v in r['relative_moduli'])+f"; bound active={r['at_parameter_bound']}")
    lines += ['', 'INTERPRETATION',
              'A uniform material can deform nonuniformly because of geometry and boundary motion. Here, the uniform-model residual is larger than the frozen/translation-control residual, but the tracking controls do not test every real-image failure mode.',
              f"Only {100*s['interior_fraction_rms_over_twice_combined_scale']:.2f}% of interior locations have time-RMS error greater than twice the conservative combined tracking/boundary sensitivity scale. This operational comparison is not a significance test.",
              'The improved four-region fit is preliminary evidence that this simple model benefits from spatial flexibility. Geometry/thickness errors, boundary interpolation, out-of-plane motion, active stresses, constitutive-model error and correlated tracking artifacts remain alternative explanations. The fitted ratios are not unique biological material estimates.',
              s['limits'],
              'Force exports remain outside their stated calibration support and unsynchronized with the camera. Even a synchronized total actuator force would require a load-path model before assigning it to this crop.', '',
              'FILES',
              'fem_analysis.mp4: measured motion / uniform FEM prediction / interior error, at native spatial scale.',
              'Video: 379 viewing frames from 64 acquired solves; intermediate node/point positions are display interpolation. Arrows show actual prediction-to-observation vectors. Saturated color scales are marked >=; full values are retained in NPZ/CSV.',
              'fem_validation.png/pdf: mesh, point separation, prediction residuals and sensitivity.',
              'material_model_comparison.png/pdf: held-out gains and parameter sensitivity.',
              'model.npz: geometry, boundary data, predictions, observations, validity, strain, and control scales.',
              'point_validation.csv: per-point error and role; summary.json: all scenario/fold metrics and provenance.',
              'verification.json: independent numerical and artifact checks.',
              f"Final analysis run: {s['seconds']:.2f}s, four CPU threads. Rendering is timed separately.", '',
              'METHOD REFERENCES',
              'https://docu.ngsolve.org/ngs24/SaS/linearelasticity.html',
              'https://defelement.org/elements/vector-lagrange.html',
              'https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.SuperLU.html',
              'https://www.research-collection.ethz.ch/items/27b38930-0206-43f9-bbf2-5b86b7fd2775']
    path = folder/'REPORT.txt'; path.write_text('\n\n'.join(lines)+'\n'); return path


def main(root):
    start = time.monotonic(); cv2.setNumThreads(2); folder = root/'fem'
    summary = json.loads((folder/'summary.json').read_text())
    for name, digest in summary['output_sha256'].items():
        if sha(folder/name) != digest:
            raise ValueError(f'FEM output changed: {name}')
    for path, digest in summary['input_sha256'].items():
        if sha(path) != digest:
            raise ValueError(f'FEM input changed: {path}')
    with np.load(folder/'model.npz') as a:
        model = {k:a[k] for k in a.files}
    cap = cv2.VideoCapture(str(root/'context/0p5_hz.mkv')); ok, frame = cap.read(); cap.release()
    if not ok:
        raise ValueError('Cannot read source frame')
    outputs = figures(folder, model, summary, cv2.cvtColor(frame[144:656, 144:656], cv2.COLOR_BGR2RGB))
    rendered, info = video(root, folder, model, summary); outputs += rendered
    outputs.append(report(folder, summary))
    save_json(folder/'presentation.json', dict(seconds=time.monotonic()-start, video=info,
                                              input_sha256={str(folder/'summary.json'):sha(folder/'summary.json'), str(Path(__file__).resolve()):sha(Path(__file__))},
                                              output_sha256={p.name:sha(p) for p in outputs}))
    print(json.dumps(dict(seconds=time.monotonic()-start, video=info, outputs=[p.name for p in outputs]), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'output/native_crop/0p5_hz_full_tissue')
    main(parser.parse_args().root.resolve())
