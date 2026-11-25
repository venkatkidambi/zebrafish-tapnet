"""Reproducible figures and plain-text/PDF report for cell correspondence."""
from pathlib import Path
import csv
import json
import os
import sys
import textwrap
import time
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from skimage.segmentation import find_boundaries
import cell_segmentation as cs
import dense_track as dt


def interval(record, factor=1):
    values = record.get("blocks", {}).get("256", {}).get("interval_95")
    return "not estimable" if values is None else f"[{values[0]*factor:.4g}, {values[1]*factor:.4g}]"


def error_point(ax, row, result, factor=1, color="C0", offset=0):
    value = result.get("effect")
    if value is None:
        return
    value *= factor
    ci = result.get("blocks", {}).get("256", {}).get("interval_95")
    if ci is not None:
        # Draw intervals directly; a percentile interval need not contain the estimate.
        ax.plot(np.array(ci)*factor, [row+offset]*2, color=color, linewidth=2)
    ax.plot(value, row+offset, "o", color=color)


def run(root):
    started = time.monotonic()
    if (root/"correspondence_report.pdf").exists():
        raise FileExistsError("Presentation already exists")
    s = json.loads((root/"summary.json").read_text())
    adjustment = json.loads((root/"adjusted.json").read_text())
    adj = {(r["frame"], r["kind"], r["variant"]):r["metrics"] for r in adjustment["records"]}
    first = s["snapshots"][0]; unit = s["pixel_um"]["X"]
    primary = first["comparisons"]["cell_primary"]["broad_field_residual"]
    nuclear = first["comparisons"]["nucleus_primary"]["broad_field_residual"]
    strain = adj[(0, "cell", "primary")]["r64_strain_rms"]
    boundary = first["boundary"]["cell_primary"]["r64_strain_rms"]
    gradient = adj[(0, "cell", "primary")]["residual_response_gradient"]
    exploratory = adj[(0, "cell", "strict_photometry")]["r32_strain_rms"]
    cell_effects = [r["comparisons"]["cell_primary"]["broad_field_residual"]["relative_percent"] for r in s["snapshots"]]
    omitted = [r["comparisons"]["cell"]["broad_field_residual"]["relative_percent"] for r in s["omitted_cycle_checks"]]
    report = f"""0.5-Hz IMAGE STRUCTURE / MOTION CORRESPONDENCE

CONCLUSION
The present analysis does not establish that TAP motion groups identify cell
or nuclear boundaries. Cell membership does not produce a clear motion-similarity
advantage after local matching. No reproducible positive boundary enrichment
is established. The within-nucleus test is limited by matching support.
This does not show that real cells lack mechanical differences. Spatially
varying tissue response can exist without sharp transitions at cell membranes.

PRIMARY OBSERVATIONS (first acquired frame defines biological membership)
Image-only segmentation: {first['segmented_cells']} candidate cells; {first['image_accepted_cells']}
pass image-quality gates; {first['stable_cells']} remain stable across parameter/resolution
checks. Of {s['eligible_points']} eligible tracers, {first['points_in_stable_cells']} lie in these cells and
{first['points_in_stable_nuclei']} lie in accepted nuclear masks ({first['stable_nuclei']} stable nuclei).
The other tracers are not assigned confident biological membership. The prior
{s['excluded_points']} tracking-quality exclusions are listed separately.

Cell similarity: {primary['comparisons']} matched anchor comparisons across {primary['cells']} cells.
After removing the broad spatial response, across-minus-within harmonic
mismatch = {primary['effect']:.5f} original pixels ({primary['effect']*unit:.5f} micrometers),
or {primary['relative_percent']:.2f}% of the within-cell mismatch. Positive would favor
more coherent within-cell motion. Conditional 95% spatial-block interval:
{interval(primary)} pixels, from {primary['blocks']['256']['count']} blocks of 256 pixels.
The interval includes zero. Strict photometric matching and 2/8-pixel boundary
guard sensitivities likewise do not establish a positive cell effect.

Membrane strain: {boundary['comparisons']} matched near/far points across {boundary['cells']} cells.
After paired image/position/quality regression, near-minus-far cyclic strain
is {strain['effect']*100:.4f} percentage points, interval {interval(strain, 100)}.
This is the 64-pixel-neighborhood RMS tensor strain, not membrane thickness or
strain at a single membrane pixel. Its radius is {64*unit:.2f} micrometers.
Adjusted local response-gradient enrichment = {gradient['effect']:.5f}, interval
{interval(gradient)}, in displacement/separation units. Neither establishes
positive enrichment. Results for 32-pixel and free-translation strain controls,
strict image matching, and nuclear boundaries are retained in the data/figures.

Nuclear similarity: only {nuclear['comparisons']} matched comparisons in {nuclear['cells']} cells pass
the main 4-pixel boundary guard and image controls. Strict photometric matching
retains zero at the reference frame. The 8-pixel guard also retains zero.
A 2-pixel guard retains more, but admits more uncertain assignments. Do not
interpret these sparse nuclear effects as a biological result. The separate
nuclear-boundary near/far analysis has more support, but no robust positive
boundary enrichment is established there either.

ROBUSTNESS AND WHAT THE INTERVALS MEAN
Ten original snapshots at source ordinals 0,7,14,21,28,35,42,49,56,63 were
segmented independently. They retain {min(r['stable_cells'] for r in s['snapshots'])}–{max(r['stable_cells'] for r in s['snapshots'])} stable cells. The cell similarity
contrast ranges {min(cell_effects):.2f}% to {max(cell_effects):.2f}% across snapshot memberships;
all corresponding 256-pixel block intervals include zero. These snapshots use
the same full-record motion coefficients and are correlated sensitivity checks.
Omitting each 2-second block, including the partial fifth block, gives reference-
membership contrasts {min(omitted):.2f}% to {max(omitted):.2f}%.
We also report 128-pixel block intervals. Some exploratory individual metrics
depend on block scale; there is no multiplicity-corrected biological claim.
Blocks, cells, tracers and snapshots are not independent biological replicates.
Intervals condition on the existing tracks and automatic masks. They do not
include calibrated tracking error, segmentation error, or between-animal variation.

Exploratory exception: with strict photometric matching, the adjusted 32px
strain is LOWER near membranes at the reference frame: {exploratory['effect']*100:.3f} percentage
points, interval {interval(exploratory, 100)}. The other nine snapshot intervals for
this control include zero, and the main adjusted 32/64px analyses do not
establish this effect. It is not a validated boundary mechanical phenotype.

EXACT WORKFLOW
"""
    for key, value in s["method"].items():
        report += f"\n{key}: {value}\n"
    report += f"""
Residual image imbalance: membrane-near points remain brighter/texturally
different even after caliper matching. Supplementary paired regression adjusts
the outcome difference for signed covariate and xy differences, with equal
weight per cell and a refit in each spatial-block resample. Constant predictors
are dropped; under-supported models are explicitly not estimated. This model
cannot prove removal of all appearance-dependent tracking error.

Segmentation details: smooth red at 1.5px and subtract a 16px background;
threshold at max(8, 2.7 times a local-background-variation estimate), then
separate nuclear objects by distance watershed with 12px peak spacing. Keep
40–2500px² nuclear objects with aspect ratio <=5. Green membrane relief is
Gaussian(1.3px) minus Gaussian(12px); nuclei seed its watershed inside the
largest green tissue mask. Bright red artifacts and edge-cut cells are rejected.
All kernels are expressed in original pixels, with area reduction by 2 for the
primary segmentation. Threshold factors 0.85/1.15 and full resolution are tested
at every snapshot; candidate masks are not forced to label every cell.
The primary binary nuclear masks are intensity-defined 2D cross-sections, not
verified whole nuclei or cell volumes. One nuclear seed per proposed cell is
an assumption, not independent evidence of cell count. Sparse/missing/out-of-
plane nuclei and incomplete membranes can still bias segmentation.

Matching: the primary exclusion band is 4px ({4*unit:.3f} micrometers), tested at 2/8px.
It is a heuristic guard, not an estimated error bar. Nuclear pairs use a smaller
6–32px range because nuclei are smaller than cells. Matching never uses the
motion outcome. A positive across-minus-within mismatch would support
structure-related similarity, not prove a mechanical coupling or causal network.
Boundary response gradients use neighbors at 8–24px; cell/nuclear boundary
proximity uses the original pixel grid. Near/far nuclear matches stay on the
same inside/outside side to avoid pooling fundamentally different image classes.

Efficiency: the C++ reader exports validated mmap offsets with --plane-index;
original raw16 planes are accessed without making another image stack. No TAP
inference is rerun. Local KD-tree queries cap neighbors at 128; the broad-field
fit has only 16 nonzeros per tracer. Computation uses four CPU threads.
Main run including segmentation, matching, sensitivities, compression, preview
figures and input hashing: {s['elapsed_seconds']:.2f}s. Segmentation and its controls:
{s['segmentation_seconds']:.2f}s. Supplementary covariate adjustment: {adjustment['elapsed_seconds']:.2f}s.
Report rendering and independent verification are additional.
Original videos, tracks, clustering and feature arrays are preserved and hashed.

OUTPUTS
correspondence_report.pdf: findings, maps, effects, sensitivities, image overlays.
summary.json / adjusted.json: complete methods, counts, effects and conditional intervals.
segmentation_*.npz: cell/nuclear labels, tissue mask, membrane score, acceptance/stability.
cell_quality.csv: image-quality and stability gates for every candidate at each snapshot.
point_assignments.csv: 97,360 acquired-frame joins for the 9,736 eligible point IDs.
excluded_points.csv: all prior excluded IDs and reason; no point IDs are silently lost.
matched_point_pairs.csv / matched_boundary_points.csv: exact reproducible comparisons.
motion_descriptors.npz: original coefficients, broad field, residuals and scalar outcomes.
plane_index.json: original CZI plane offsets and acquisition metadata, not image copies.
verification.json: independent joins/caliper/effect/provenance audit and artifact hashes.
Cell IDs are local to each independently segmented frame; they are not cell tracks.
Point coordinate units are original pixels; photometric CSV columns are log1p
local mean/texture divided by each snapshot's robust scale, not raw fluorescence.

VALIDATION AND REFERENCES
17 C++ pipeline tests and 11 synthetic correspondence/adjustment tests pass.
Tests include raw16 offsets, half-pixel coordinates, merged-label rejection,
known cell response, constant-motion null, affine spatial-field removal,
matched distances/directions/covariates, nuclear parent membership, image-only
segmentation across resolutions, equal-cell aggregation and known confounding.
The separate verification audit independently recalculates effects and image
joins from saved artifacts; see verification.json for counts and pass status.
The overlays were visually reviewed in three regions at the first, middle and
last snapshots. This is image sanity checking, not expert-annotated accuracy.

Marker-controlled watershed implementation:
https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html
Sparse B-spline basis:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.design_matrix.html
"""
    (root/"REPORT.txt").write_text(report)
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    with PdfPages(root/"correspondence_report.pdf") as pdf:
        lines = []
        for line in report.splitlines():
            lines.extend(textwrap.wrap(line, 104, replace_whitespace=False) or [""])
        for start in range(0, len(lines), 66):
            fig = plt.figure(figsize=(8.3, 11.7))
            fig.text(.06, .96, "\n".join(lines[start:start+66]), ha="left", va="top", family="monospace", fontsize=8.2, linespacing=1.3)
            pdf.savefig(fig); plt.close(fig)
        def save(fig, name):
            fig.savefig(root/(name+".png"), dpi=160, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        raw = cs.RawPlanes(root/"plane_index.json")
        with np.load(root/"segmentation_000.npz") as z:
            seg = dict(z)
        extent = [0, raw.shape[1]*unit, raw.shape[0]*unit, 0]
        rgb = np.stack([cs.normalize(raw.plane(0, 1)), cs.normalize(raw.plane(0, 0)), np.zeros(raw.shape)], axis=2)
        with (root/"point_assignments.csv").open() as handle:
            rows = [r for r in csv.DictReader(handle) if r["frame"] == "0"]
        xy = np.array([[float(r["x_px"]), float(r["y_px"])] for r in rows])*unit
        accepted = np.array([r["cell_accepted"] == "True" for r in rows])
        nuclear = np.array([int(r["nucleus_id"]) > 0 for r in rows])
        fig, axs = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
        for ax in axs:
            ax.imshow(rgb, extent=extent); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
        boundary_mask = find_boundaries(seg["cells"]) & seg["good"][seg["cells"]]
        overlay = np.zeros((*raw.shape, 4), np.float32); overlay[boundary_mask] = [0, 1, 1, 1]
        axs[0].imshow(overlay, extent=extent)
        axs[0].set_title(f"{first['stable_cells']} stable image-based cell outlines (cyan)")
        axs[1].scatter(*xy[~accepted].T, s=1, color="lightgray", alpha=.35, label="Unassigned/uncertain")
        axs[1].scatter(*xy[accepted & ~nuclear].T, s=2, color="cyan", label="Accepted cell")
        axs[1].scatter(*xy[nuclear].T, s=3, color="magenta", label="Accepted nucleus")
        axs[1].legend(loc="upper left", markerscale=3, fontsize=8)
        axs[1].set_title("Existing TAP tracers joined to independent masks")
        save(fig, "01_structure_and_points")
        variants = ["primary", "strict_photometry", "guard_2px", "guard_8px"]
        fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
        for k, v in enumerate(variants):
            for name, offset, color in [("tissue_relative", -.12, "C0"), ("broad_field_residual", .12, "C1")]:
                result = first["comparisons"]["cell_"+v][name]
                error_point(ax, k, result, unit, color, offset)
        ax.axvline(0, color=".5", linewidth=1)
        ax.set_yticks(range(4), [v.replace("_", " ")+f" ({first['comparisons']['cell_'+v]['tissue_relative']['cells']} cells)" for v in variants])
        ax.invert_yaxis(); ax.set_xlabel("Across − within harmonic mismatch (µm); positive favors within-cell similarity")
        ax.plot([], [], "o-", color="C0", label="Tissue-relative motion"); ax.plot([], [], "o-", color="C1", label="Broad spatial field removed")
        ax.legend(fontsize=9); ax.set_title("Cell membership: no clear similarity advantage\nEqual-cell means; conditional 95% intervals using 256px spatial blocks")
        save(fig, "02_cell_similarity")
        fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for ax, keys, factor, title in [(axs[0], ["r32_strain_rms", "r64_strain_rms", "patch_strain_rms"], 100, "Cyclic strain difference (percentage points)"),
                                      (axs[1], ["response_gradient", "residual_response_gradient"], 1, "Response-gradient difference (displacement/separation)")]:
            labels = []
            for j, (kind, metric) in enumerate([(k, m) for k in ["cell", "nucleus"] for m in keys]):
                error_point(ax, j, first["boundary"][kind+"_primary"][metric], factor, "C0", -.12)
                result = adj[(0, kind, "primary")][metric]
                if result["estimable"]:
                    error_point(ax, j, result, factor, "C1", .12)
                labels.append(kind+": "+metric.replace("_", " ").replace(" strain rms", ""))
            ax.set_yticks(range(len(labels)), labels, fontsize=8); ax.invert_yaxis()
            ax.axvline(0, color=".5", linewidth=1); ax.set_xlabel(title, fontsize=9)
        axs[0].plot([], [], "o-", color="C0", label="Matched"); axs[0].plot([], [], "o-", color="C1", label="Matched + covariate adjusted")
        axs[0].legend(fontsize=8)
        fig.suptitle("Boundary enrichment: near − far, same cell\nConditional 95% intervals; positive indicates boundary enrichment")
        save(fig, "03_boundary_enrichment")
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
        for j, snapshot in enumerate(s["snapshots"]):
            result = snapshot["comparisons"]["cell_primary"]["broad_field_residual"]
            error_point(axs[0], snapshot["seconds"], result, unit)
        axs[0].axvline(0, color=".5", linewidth=1); axs[0].set_ylabel("Segmentation time (s)")
        axs[0].set_xlabel("Across − within mismatch (µm)"); axs[0].set_title("Ten snapshot memberships\nSame full-record motion fits")
        for j, block in enumerate(s["omitted_cycle_checks"]):
            error_point(axs[1], j, block["comparisons"]["cell"]["broad_field_residual"], unit)
        axs[1].axvline(0, color=".5", linewidth=1)
        axs[1].set_yticks(range(5), ["Omit 0–2s", "Omit 2–4s", "Omit 4–6s", "Omit 6–8s", "Omit 8–9.12s"])
        axs[1].set_xlabel("Across − within mismatch (µm)"); axs[1].set_title("Omit-one-block fits\nReference membership held fixed")
        counts = [first["comparisons"]["nucleus_"+v]["broad_field_residual"]["comparisons"] for v in variants]
        axs[2].barh(range(4), counts, color=".5")
        axs[2].set_yticks(range(4), [v.replace("_", " ") for v in variants]); axs[2].set_xlabel("Matched nuclear comparisons")
        for j, n in enumerate(counts):
            axs[2].text(n+1, j, str(n), va="center")
        axs[2].set_title("Nuclear similarity lacks support\nGuard/matching sensitivity is substantial")
        save(fig, "04_sensitivity_and_support")
        for frame in [0, 35, 63]:
            fig = plt.figure(figsize=(11, 10)); ax = fig.add_axes([.01, .01, .98, .98]); ax.imshow(plt.imread(root/f"segmentation_{frame:03d}.png")); ax.axis("off")
            pdf.savefig(fig); plt.close(fig)
    dt.atomic_json(root/"presentation.json", dict(elapsed_seconds=time.monotonic()-started,
        script_sha256=dt.sha256(Path(__file__)), summary_sha256=dt.sha256(root/"summary.json"), adjusted_sha256=dt.sha256(root/"adjusted.json")))
    print(f"Rendered report and four figures in {time.monotonic()-started:.2f}s")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
