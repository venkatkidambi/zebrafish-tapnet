"""Export scientific maps, a standalone PDF, and an exact text methods report."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import textwrap
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/zebrafish-analysis-cache")
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import dense_track as dt


def text_pages(pdf, title, paragraphs):
    lines = []
    for paragraph in paragraphs:
        lines.extend(textwrap.wrap(paragraph, width=101, break_long_words=False) or [""])
        lines.append("")
    for page, start in enumerate(range(0, len(lines), 49)):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.07, .95, title+ (f" (continued {page+1})" if page else ""), weight="bold", fontsize=15)
        for row, line in enumerate(lines[start:start+49]):
            fig.text(.07, .91-.0169*row, line, fontsize=9, va="top")
        fig.text(.07, .045, "0.5 Hz | image tracers, no cell labels | acquired-time analysis", fontsize=8, color=".4")
        pdf.savefig(fig)
        plt.close(fig)


def run(root):
    started = time.monotonic()
    report = json.loads((root/"summary.json").read_text())
    methods = json.loads((root/"methods.json").read_text())
    for path, expected in report["input_hashes"].items():
        if dt.sha256(path) != expected:
            raise ValueError("Analysis input changed")
    with np.load(root/"features.npz", allow_pickle=False) as data:
        a = {k:data[k] for k in data.files}
    cap = cv2.VideoCapture(report["source"])
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Could not decode source preview")
    background = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = background.shape[:2]
    xy = a["reference_xy"]
    figures = root/"figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":9, "axes.titlesize":10, "figure.facecolor":"white"})
    clims = {}

    def map_panel(fig, ax, key, title, scale=1., cmap="viridis", limits=None):
        values = a[key]*scale
        good = np.isfinite(values)
        if limits is None:
            lo, hi = np.percentile(values[good], [2, 98])
            if hi <= lo:
                hi = lo+1
        else:
            lo, hi = limits
        clims[key] = dict(lower=float(lo), upper=float(hi), value_multiplier=scale, finite=int(good.sum()))
        ax.imshow(background, alpha=.4, extent=(0, w, h, 0))
        ax.scatter(xy[~good, 0], xy[~good, 1], s=2, c=".65", linewidths=0, rasterized=True)
        artist = ax.scatter(xy[good, 0], xy[good, 1], s=3, c=values[good], cmap=cmap,
                            vmin=lo, vmax=hi, linewidths=0, rasterized=True)
        ax.set(xlim=(0, w), ylim=(h, 0), aspect="equal", title=title,
               xlabel="x (source pixels)", ylabel="y (source pixels)")
        fig.colorbar(artist, ax=ax, shrink=.78, pad=.02, extend="both" if limits is None else "neither")

    def save(pdf, fig, name, title, note=""):
        fig.get_layout_engine().set(rect=(0, .035, 1, .965))
        fig.suptitle(title, fontsize=16, weight="bold")
        fig.text(.5, .007, note or "Maps at first observed positions; gray = insufficient support/signal; most color scales clip at 2nd/98th percentiles.",
                 ha="center", fontsize=8)
        fig.savefig(figures/(name+".png"), dpi=160)
        pdf.savefig(fig)
        plt.close(fig)

    baseline = report["radii"]["64"]["statistics"]
    wave = report["waveform"]
    scope = (f"Analyzed all six requested feature families for 0.5 Hz only: {report['eligible_points']:,} of "
             f"{report['total_points']:,} image tracers, {report['acquired_observations']} acquired timestamps over "
             f"{report['span_seconds']:.6f}s. The recording contains four complete 2s blocks plus a partial fifth. "
             "No new TAP inference, segmentation, clustering, source-video rendering or C++ changes.")
    findings = [scope,
        f"LOCAL DEFORMATION: At the primary 64px radius, median cyclic strain is {100*baseline['strain_rms']['median']:.2f}% "
        "(RMS Frobenius norm of the fitted oscillatory Green-Lagrange tensor, not a single axial strain). "
        f"Median projected areal-change amplitude is {100*baseline['areal_amplitude']['median']:.2f}%; "
        f"median local polar-rotation amplitude is {baseline['rotation_amplitude_deg']['median']:.3f} degrees. "
        f"{baseline['extension_axis_deg']['n']:,} points pass the heuristic strain/residual gate for an axis map.",
        f"SCALE CHECK: Strain rank correlation is {report['controls']['radius_32_vs_64']['strain_rms']['spearman']:.3f} "
        f"between32/64px and {report['controls']['radius_96_vs_64']['strain_rms']['spearman']:.3f} between64/96px. "
        "Absolute values vary with radius; these are scale-dependent measurements. Complementary neighbor subsets "
        f"agree at rho={report['controls']['disjoint_support_agreement']['strain_rms']['spearman']:.4f}. "
        "This tests numerical/spatial consistency, not biological accuracy or independent replication. "
        f"Allowing neighborhood translation to differ from the central tracer gives strain rho="
        f"{report['controls']['free_neighborhood_translation']['strain_rms']['spearman']:.3f} "
        f"and median strain {100*report['controls']['free_neighborhood_translation_statistics']['strain_rms']['median']:.2f}%. "
        "This additional control checks sensitivity to individual center motion and asymmetric boundary support.",
        f"NON-AFFINITY: Median sqrt(mean D2min) relative to frame0 is {baseline['nonaffine_rms_px']['median']:.2f}px. "
        f"Over2s intervals it is {report['cycle_configuration']['interval_nonaffine_rms_px']['median']:.2f}px. "
        "These use different reference intervals. High values can include tracking errors, out-of-plane motion, "
        "and smooth deformation curvature; they do not establish cell rearrangement or tissue fluidity.",
        f"CYCLE RETURN: Median tissue-relative point return RMS is {report['cycle_return']['return_rms_px']['median']:.3f}px "
        f"uncorrected and {report['cycle_return']['corrected_return_rms_px']['median']:.3f}px after the estimated "
        f"first-harmonic interpolation correction. Median bias RMS is {report['cycle_return']['interpolation_bias_rms_px']['median']:.3f}px. "
        f"Neighbor-configuration return RMS is {report['cycle_configuration']['configuration_return_rms_px']['median']:.2f}px. "
        "These overlapping interval measurements do not prove irreversible material deformation.",
        f"COORDINATION: Median local normalized-response similarity is {report['coordination']['raw']['response_similarity']['median']:.4f} "
        f"in total motion and {report['coordination']['relative']['response_similarity']['median']:.4f} for "
        f"{report['coordination']['relative']['response_similarity']['n']:,} signal-qualified tissue-relative points. "
        "Distance curves include shuffled-response controls. No propagation speed, coupling strength, or forced correlation length is inferred.",
        f"DIRECTION: Median minor/major ellipse ratio is {report['ellipse']['raw']['ellipse_ratio']['median']:.3f} "
        f"in total motion and {report['ellipse']['relative']['ellipse_ratio']['median']:.3f} among "
        f"{report['ellipse']['relative']['ellipse_ratio']['n']:,} qualified relative trajectories. "
        "Axes are unoriented, modulo180 degrees, measured clockwise from image-right (image y increases downward). "
        "Ellipse features re-express the existing first-harmonic coefficients.",
        f"WAVEFORM: Adding a1Hz harmonic reduces held-cycle RMSE by a median of "
        f"{100*wave['raw']['statistics']['held_cycle_rmse_gain']['median']:.2f}% for total motion and "
        f"{100*wave['relative']['statistics']['held_cycle_rmse_gain']['median']:.2f}% for tissue-relative motion "
        "(medians of per-point reductions pooled across four held blocks). "
        f"Relative harmonic ratio median={wave['relative']['statistics']['harmonic_ratio']['median']:.3f} "
        f"among {wave['relative']['statistics']['harmonic_ratio']['n']:,} qualified points. "
        "Prediction improvement supports repeatable waveform structure, not intrinsic biological nonlinearity.",
        f"CYCLE VARIABILITY: Relative RMS-amplitude CV median "
        f"{100*wave['relative']['statistics']['cycle_amplitude_cv']['median']:.2f}% "
        f"(n={wave['relative']['statistics']['cycle_amplitude_cv']['n']:,}); projected-phase circular SD median "
        f"{wave['relative']['statistics']['cycle_phase_sd_deg']['median']:.2f} degrees "
        f"(n={wave['relative']['statistics']['cycle_phase_sd_deg']['n']:,}). Separate fits use only four complete blocks; "
        "Each cycle fit includes the1Hz harmonic to reduce waveform-omission bias; all four must pass their signal gate. "
        "First-harmonic-only sensitivity fits are retained. These fit-derived summaries have no calibrated confidence intervals.",
        f"EFFICIENCY: Numerical analysis plus controls took {report['analysis_seconds']:.2f}s on four CPU threads, "
        "excluding output compression and figure generation. Sparse local moments and bounded pair sampling avoid a dense point-pair matrix.",
        "INTERPRETATION: Continuous kinematic maps for later comparison with cells/nuclei. No cell identities, material moduli, "
        "3D volume changes, force or energy dissipation are inferred. The previous reverse-track audit's6.66px median "
        "round-trip discrepancy is not a noise standard deviation; small residual-motion measurements need independent image validation."]
    findings = [s.replace("between32", "between 32").replace("between64", "between 64").replace("Over2", "Over 2")
                .replace("frame0", "frame 0").replace("a1Hz", "a 1 Hz").replace("audit's6", "audit's 6") for s in findings]
    with PdfPages(root/"feature_report.pdf") as pdf:
        text_pages(pdf, "0.5 Hz: six motion feature families", findings)

        fig, ax = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
        panels = [("r64_strain_rms", "Cyclic strain: tensor RMS (%)", 100),
                  ("r64_extension", "Largest cyclic principal extension (%)", 100),
                  ("r64_areal_amplitude", "Projected area oscillation amplitude (%)", 100),
                  ("r64_extension_axis_deg", "Axis at peak cyclic extension (degrees)", 1)]
        for axis, (key, title, scale) in zip(ax.ravel(), panels):
            map_panel(fig, axis, key, title, scale, "twilight" if "axis" in key else "viridis",
                      (0, 180) if "axis" in key else None)
        save(pdf, fig, "01_strain", "Local stretch, compression and shear | radius 64 px",
             "E=(F^T F-I)/2; cyclic extrema exclude offset/trend. Compression mirrors extension for this first-harmonic model.")

        fig, ax = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
        for axis, radius in zip(ax.ravel()[:3], (32, 64, 96)):
            map_panel(fig, axis, f"r{radius}_nonaffine_rms_px", f"Reference-frame non-affinity | radius {radius}px", cmap="magma", limits=(0, 10))
        map_panel(fig, ax.ravel()[3], "cycle_interval_nonaffine_rms_px", "Non-affinity over2s intervals (px)", cmap="magma", limits=(0, 5))
        save(pdf, fig, "02_nonaffinity", "Non-affine motion | sqrt(mean D2min), pixels",
             "Reference frame and2s intervals answer different questions; values include tracking error and finite-scale deformation curvature.")

        fig, ax = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
        for axis, key, title, scale in zip(ax.ravel(),
                ["cycle_return_rms_px", "cycle_corrected_return_rms_px", "cycle_configuration_return_rms_px", "cycle_interval_strain_rms"],
                ["Point return RMS (px)", "Point return after harmonic bias correction (px)", "Neighbor-configuration return RMS (px)", "Interval strain: tensor RMS (%)"],
                [1, 1, 1, 100]):
            map_panel(fig, axis, key, title, scale, "magma", (0, 4) if "strain" not in key else None)
        save(pdf, fig, "03_cycle_return", "Cycle reversibility | observed positions 2 s apart",
             "Tissue-relative frame; measured drift retained. Endpoints bracket acquired samples. Returns are not proof of plastic deformation.")

        fig, ax = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
        map_panel(fig, ax[0, 0], "raw_response_similarity", "Total-motion local response similarity", limits=(.98, 1))
        map_panel(fig, ax[0, 1], "relative_response_similarity", "Relative local response similarity", limits=(0, 1))
        map_panel(fig, ax[1, 0], "relative_neighbor_phase_spread_deg", "Neighbor phase spread (circular SD, degrees)", cmap="magma", limits=(0, 60))
        curves = list(csv.DictReader((root/"distance_curves.csv").open()))
        for frame, color in (("raw", "#0072b2"), ("relative", "#d55e00")):
            for control, style in (("measured", "-"), ("permuted", "--")):
                rows = [r for r in curves if r["frame"] == frame and r["control"] == control and int(r["pairs"]) >= 30]
                xx = [(float(r["lower_px"])+float(r["upper_px"]))/2 for r in rows]
                yy = [float(r["mean_similarity"]) for r in rows]
                ax[1, 1].plot(xx, yy, style, color=color, marker=".", label=frame+" "+control)
        ax[1, 1].set(xlabel="Initial pair separation (source pixels)", ylabel="Mean 4D response cosine similarity", ylim=(-1, 1.05), title="Spatial decay with shuffled-response controls")
        ax[1, 1].legend(fontsize=8)
        ax[1, 1].grid(alpha=.2)
        save(pdf, fig, "04_coordination", "Local coordination and distance dependence",
             "Signal-qualified responses only; raw/relative masks differ. Common forcing and correlated tracking can produce coordination.")

        fig, ax = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
        for col, frame in enumerate(("raw", "relative")):
            map_panel(fig, ax[0, col], frame+"_ellipse_axis_deg", frame+" ellipse axis (degrees)", cmap="twilight", limits=(0, 180))
            map_panel(fig, ax[1, col], frame+"_ellipse_ratio", frame+" minor/major amplitude ratio", limits=(0, 1))
        map_panel(fig, ax[0, 2], "r64_rotation_amplitude_deg", "Local polar-rotation amplitude (degrees)")
        map_panel(fig, ax[1, 2], "relative_major_px", "Relative major-axis amplitude (px)")
        save(pdf, fig, "05_direction", "Directional response, ellipse shape and local rotation",
             "Angles modulo180 degrees, clockwise from image-right. Near-circular or weak trajectories have no displayed ellipse axis.")

        fig, ax = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
        for row, frame in enumerate(("raw", "relative")):
            map_panel(fig, ax[row, 0], frame+"_harmonic_ratio", frame+": 1Hz /0.5Hz response ratio", limits=(0, .5))
            map_panel(fig, ax[row, 1], frame+"_held_cycle_rmse_gain", frame+": held-cycle RMSE reduction (%)", 100, "RdBu", (-10, 40))
            map_panel(fig, ax[row, 2], frame+"_cycle_amplitude_cv", frame+": four-cycle amplitude CV (%)", 100, "magma", (0, 20))
        save(pdf, fig, "06_waveform", "Waveform distortion and amplitude repeatability",
             "Prediction improvement is diagnostic, not a significance test. Harmonics can arise from forcing, image processing or tracking.")

        fig, ax = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
        map_panel(fig, ax[0, 0], "raw_cycle_phase_sd_deg", "Total-motion phase variability (degrees)", cmap="magma", limits=(0, 15))
        map_panel(fig, ax[0, 1], "relative_cycle_phase_sd_deg", "Relative phase variability (degrees)", cmap="magma", limits=(0, 15))
        for frame, color in (("raw", "#0072b2"), ("relative", "#d55e00")):
            rows = wave[frame]["cycle_holdouts"]
            for k, style in ((1, "--"), (2, "-")):
                ax[1, 0].plot(np.arange(1, 5), [r[f"harmonics_{k}_rmse_px"] for r in rows], style, color=color, marker="o", label=f"{frame}, {k} harmonic(s)")
        ax[1, 0].set(xlabel="Omitted cycle block", ylabel="Held-out RMS error (px)", xticks=[1, 2, 3, 4], title="Prediction on omitted cycles")
        ax[1, 0].legend(fontsize=8)
        names = ["32 vs 64 px", "96 vs 64 px", "Disjoint neighbors", "Confidence>=0.8", "Free patch translation"]
        controls = ["radius_32_vs_64", "radius_96_vs_64", "disjoint_support_agreement", "confidence_0p8", "free_neighborhood_translation"]
        for offset, metric, label in ((-.15, "strain_rms", "Strain"), (.15, "nonaffine_rms_px", "Non-affinity")):
            ax[1, 1].barh(np.arange(5)+offset, [report["controls"][c][metric]["spearman"] for c in controls], height=.28, label=label)
        ax[1, 1].set(yticks=np.arange(5), yticklabels=names, xlim=(0, 1.02), xlabel="Spearman rank correlation", title="Sensitivity checks")
        ax[1, 1].legend(fontsize=8)
        save(pdf, fig, "07_controls", "Cycle phase variability and validation controls",
             "Four blocks from one specimen; partial fifth retained in full fits. Rank consistency does not measure absolute accuracy.")

        fig, ax = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
        strain_limits = tuple(np.nanpercentile(a["r64_strain_rms"]*100, [2, 98]))
        map_panel(fig, ax[0, 0], "r64_strain_rms", "Center-relative affine fit: cyclic strain (%)", 100, limits=strain_limits)
        map_panel(fig, ax[0, 1], "patch_strain_rms", "Free neighborhood translation: cyclic strain (%)", 100, limits=strain_limits)
        a["center_minus_patch_strain"] = a["r64_strain_rms"]-a["patch_strain_rms"]
        map_panel(fig, ax[1, 0], "center_minus_patch_strain", "Center minus patch strain (percentage points)", 100, "RdBu_r", (-5, 5))
        map_panel(fig, ax[1, 1], "patch_nonaffine_rms_px", "Free-translation patch fit residual (px)", cmap="magma", limits=(0, 10))
        save(pdf, fig, "08_reference_control", "Sensitivity to the central tracer | radius 64 px",
             "Both fits use the same neighbors. Patch fit frees translation; its residual differs from classic center-relative D2min.")

        paragraphs = [f"{key.upper()}: {value}" for key, value in methods.items() if not isinstance(value, list)]
        paragraphs += ["LIMITATION: "+v for v in methods["limitations"]]
        paragraphs += ["REFERENCE: "+v for v in methods["references"]]
        text_pages(pdf, "Exact methods and interpretation limits", paragraphs)
    (root/"REPORT.txt").write_text("0.5 Hz: six motion feature families\n\n"+"\n\n".join(findings)+
                                  "\n\nEXACT METHODS\n\n"+"\n\n".join(paragraphs)+"\n")
    dt.atomic_json(root/"presentation.json", dict(source_features_sha256=dt.sha256(root/"features.npz"),
            script_sha256=dt.sha256(Path(__file__)), color_limits=clims,
            seconds=time.monotonic()-started, figures=[str(p.relative_to(root)) for p in sorted(figures.glob("*.png"))]))
    print(f"Report and eight figure sheets: {time.monotonic()-started:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
