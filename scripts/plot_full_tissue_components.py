"""Supplemental plots from saved full-tissue mechanics; no tracking or refitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO / "build/cache/matplotlib"))
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(root):
    start = time.monotonic()
    mroot = root / "mechanics"
    summary = json.loads((mroot / "summary.json").read_text())
    prep = json.loads((root / "preparation.json").read_text())
    source_paths = [root / "preparation.json", root / "selection.npz",
                    mroot / "summary.json", Path(__file__).resolve()]
    for name in ("preparation.json", "selection.npz"):
        p = root / name
        if digest(p) != summary["input_sha256"][str(p.resolve())]:
            raise ValueError(f"Mechanics input has changed: {p}")
    data = {}
    for radius in (32, 48, 64):
        p = mroot / f"radius{radius}.npz"
        if digest(p) != summary["output_sha256"][p.name]:
            raise ValueError(f"Mechanics result has changed: {p}")
        source_paths.append(p)
        with np.load(p) as archive:
            data[radius] = {k: archive[k] for k in archive.files}
    with np.load(root / "selection.npz") as selection:
        xy = selection["query_xy"]
    inside = ((xy >= 0) & (xy < 512)).all(axis=1)
    cap = cv2.VideoCapture(str(root / "context/0p5_hz.mkv"))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame.shape[:2] != (800, 800):
        raise ValueError("Expected the original 800px context frame")
    background = cv2.cvtColor(frame[144:656, 144:656], cv2.COLOR_BGR2RGB)
    pixel_um = float(prep["pixel_um"])
    stats, outputs = {}, []
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})

    def map_panel(fig, ax, values, mask, title, unit, *, limits=None, cmap="magma"):
        mask = mask & inside & np.isfinite(values)
        eligible = data[48]["eligible"] & inside
        ax.imshow(background, extent=(0, 512, 512, 0), alpha=.5)
        ax.scatter(*xy[eligible].T, s=5, c="#888888", alpha=.4, linewidths=0)
        vals = values[mask]
        if not len(vals):
            raise ValueError(f"No finite observations for {title}")
        if limits is None:
            limits = (0, max(float(vals.max()), 1e-12))
        sc = ax.scatter(*xy[mask].T, c=vals, s=10, linewidths=0,
                        cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set(xlim=(0, 512), ylim=(512, 0), aspect="equal", title=title,
               xlabel="Native crop x (px)", ylabel="Native crop y (px)")
        fig.colorbar(sc, ax=ax, label=unit, shrink=.8)
        stats[title] = dict(plotted_points=int(mask.sum()), minimum=float(vals.min()),
                            median=float(np.median(vals)), maximum=float(vals.max()),
                            color_limits=list(limits), units=unit)

    def save(fig, name, title, footer):
        fig.suptitle(title, fontsize=16)
        fig.text(.5, .018, footer, ha="center", va="bottom", fontsize=10)
        fig.tight_layout(rect=(0, .075, 1, .95), h_pad=5., w_pad=1.4)
        for ext in ("png", "pdf"):
            path = mroot / f"{name}.{ext}"
            fig.savefig(path, dpi=180)
            outputs.append(path)
        plt.close(fig)

    # Rotation and residuals deliberately retain descriptive estimates. A strain
    # acceptance flag is not repurposed as feature-specific validation.
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    features = [("rotation_amplitude_deg", 1., "Rotation amplitude", "degrees"),
                ("nonaffine_rms_px", pixel_um, "Non-affine residual RMS", "micrometers")]
    for row, (field, scale, label, unit) in enumerate(features):
        maximum = max(float(np.nanmax(d[field][d["valid"] & inside] * scale))
                      for d in data.values())
        for col, radius in enumerate((32, 48, 64)):
            d = data[radius]
            map_panel(fig, axes[row, col], d[field] * scale, d["valid"],
                      f"{label}: {2 * radius * pixel_um:.1f} µm diameter", unit,
                      limits=(0, maximum))
    save(fig, "rotation_and_nonaffine", "Local rotation and non-affine motion — descriptive estimates",
         "Top: fitted 0.5 Hz angular amplitude, not rotation direction. Bottom: RMS residual over acquired times.\n"
         "Same analysis cohort as strain; no rotation/residual-specific acceptance test. Residuals can include tracking error.\n"
         "Initial-view coordinates; grey = no plotted estimate. Shared full-range color scale within each row.")

    d = data[48]
    phase = d["area_phase_relative_to_global_deg"]
    if not np.array_equal(np.isfinite(phase), d["area_phase_qualified"]):
        raise ValueError("Saved phase qualification and finite phase values disagree")
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    max_area = max(float(np.nanmax(100 * d[k][d["valid"] & inside]))
                   for k in ("area_amplitude", "area_floor"))
    for ax, field, title in [(axes[0, 0], "area_amplitude", "Area oscillation amplitude: all estimates"),
                             (axes[0, 1], "area_floor", "Area-amplitude sensitivity floor")]:
        map_panel(fig, ax, 100 * d[field], d["valid"], title, "%", limits=(0, max_area))
    map_panel(fig, axes[1, 0], 100 * d["area_amplitude"], d["area_phase_qualified"],
              "Area amplitude: passes saved area criteria", "%", limits=(0, max_area))
    map_panel(fig, axes[1, 1], phase, d["area_phase_qualified"],
              "Area phase relative to whole-crop response", "degrees",
              limits=(-180, 180), cmap="twilight_shifted")
    save(fig, "area_response", "Projected area response — 20.3 µm neighborhood diameter",
         "Bottom row: amplitude > 2 × its sensitivity floor, with a separate-window context check.\n"
         "Positive phase = later than the global fitted area response; ±180° are equivalent. No force timing is used.\n"
         "Initial-view coordinates; grey = no plotted estimate. This is projected 2D area, not tissue volume.")

    # Strain coefficients are packed as Exx, Eyy, sqrt(2)*Exy. Undo the
    # isometric packing; Exy is tensor shear, not engineering shear 2*Exy.
    amplitudes = np.linalg.norm(d["strain_beta"][:, 2:], axis=1)
    amplitudes[:, 2] /= np.sqrt(2)
    reconstructed_rms = np.sqrt((amplitudes[:, 0]**2 + amplitudes[:, 1]**2 +
                                 2 * amplitudes[:, 2]**2) / 2)
    np.testing.assert_allclose(reconstructed_rms, d["signal"], rtol=1e-12,
                               atol=1e-14, equal_nan=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    component_max = float(np.nanmax(100 * amplitudes[d["valid"] & inside]))
    for col, name in enumerate(("Exx", "Eyy", "Exy (tensor shear)")):
        map_panel(fig, axes[0, col], 100 * amplitudes[:, col], d["valid"],
                  f"0.5 Hz amplitude: {name}", "%", limits=(0, component_max))
    principal_max = float(np.nanmax(100 * d["extension"][d["valid"] & inside]))
    map_panel(fig, axes[1, 0], 100 * d["extension"], d["valid"],
              "Peak principal oscillatory extension", "%", limits=(0, principal_max))
    map_panel(fig, axes[1, 1], 100 * d["compression"], d["valid"],
              "Peak principal oscillatory compression", "%", limits=(-principal_max, 0), cmap="magma_r")
    map_panel(fig, axes[1, 2], d["extension_axis_deg"], d["supported_response"],
              "Extension axis: qualified strain\nIdentifiable direction only", "degrees modulo 180",
              limits=(0, 180), cmap="twilight")
    save(fig, "strain_components", "Directional strain components — 20.3 µm neighborhood diameter",
         "Magnitudes are descriptive; individual components do not have separate acceptance thresholds.\n"
         "Principal extrema describe the fitted first harmonic only; equal opposite extrema follow from this model.\n"
         "Axis is at peak extension: 0° right, 90° down. Initial-view coordinates; grey = no plotted estimate.")

    notes = mroot / "SUPPLEMENTAL_FIGURES.txt"
    notes.write_text(
        "SUPPLEMENTAL FULL-TISSUE MECHANICS FIGURES\n\n"
        "These figures read the existing radius32/48/64.npz results. No tracking, "
        "mechanics fitting, masks or reliability criteria were changed.\n\n"
        "rotation_and_nonaffine.png/pdf: rotation amplitude and non-affine RMS "
        "at all three spatial scales. These are descriptive maps without "
        "feature-specific validation. Rotation amplitude has no clockwise/counterclockwise sign; "
        "the residual can reflect tracking error, spatially curved deformation or rearrangement. "
        "It is not proof of rearrangement or energy dissipation.\n\n"
        "area_response.png/pdf: projected-area amplitude, its sensitivity floor, "
        "qualified amplitude and relative phase. Phase uses the saved area-specific mask "
        "and is relative to the global image response, never to actuator force.\n\n"
        "strain_components.png/pdf: image-axis strain amplitudes, tensor shear Exy, "
        "oscillatory principal extrema and peak-extension axis. The amplitude panels "
        "are descriptive. The axis panel additionally requires saved supported_response "
        "and the existing axis-identifiability mask. Principal extension and compression "
        "are opposite for the fitted first harmonic by construction; this does not "
        "establish biological tension/compression symmetry.\n\n"
        "All maps use initial query coordinates in the original 512px display. "
        "Points initially outside this view are not shown; their results remain in the "
        "CSV/NPZ and the existing acquired-position figure. Grey means no plotted value, "
        "not zero. Full ranges are shown, without percentile clipping. No cell identities, "
        "stress, stiffness, force phase or dissipation are inferred.\n"
    )
    outputs.append(notes)
    manifest = dict(seconds=time.monotonic() - start,
                    source_sha256={str(p): digest(p) for p in source_paths},
                    output_sha256={p.name: digest(p) for p in outputs},
                    first_crop_rgb_sha256=hashlib.sha256(background.tobytes()).hexdigest(),
                    plotted_statistics=stats,
                    checks=["saved input/result hashes", "phase-mask equality",
                            "unpacked shear reconstructs tensor RMS"],
                    tracking_or_mechanics_rerun=False)
    (mroot / "supplemental_figures.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(seconds=manifest["seconds"], outputs=[p.name for p in outputs],
                          checks=manifest["checks"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=REPO / "output/native_crop/0p5_hz_full_tissue")
    main(parser.parse_args().root.resolve())
