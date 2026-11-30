"""Readable reference definitions and sensitivity diagnostics for point phase."""
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import dense_track as dt
from analyze_neighbor_phase import ROOT


def present(root=ROOT):
    out = root/"mechanics/neighbor_phase"
    s = json.loads((out/"summary.json").read_text());a = dict(np.load(out/"phase_fields.npz"))
    primary = s["scales"]["32"]
    ok = a["eligible"] & np.isfinite(a["r32_lag_rad"])
    degrees = np.degrees(a["r32_lag_rad"][ok])
    sensitivity = np.degrees(a["r32_sensitivity_rad"][ok])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    axes[0].plot(a["times"], a["global_projected_trace"]*s["pixel_um"], ".-", lw=1, ms=3)
    axes[0].set(xlabel="Acquisition time (s)", ylabel="Projected crop displacement (µm)",
                title="Common image-motion reference\nFixed cohort; 64 acquired observations")
    axes[1].hist(degrees, bins=np.linspace(-3, 3, 61), color="#367b9d")
    axes[1].axvline(0, color="black", lw=.8)
    axes[1].set(xlabel="Point minus neighbor phase (degrees)", ylabel="Tracked points (correlated samples)",
                title="Magnified distribution of fitted phase\nVideo uses the full ±180° range")
    axes[2].scatter(np.abs(degrees), sensitivity, s=5, alpha=.35, rasterized=True)
    limit = max(np.max(np.abs(degrees))*1.1, 1.)
    axes[2].plot([0, limit], [0, limit], "--", color="black", lw=1, label="Equal magnitude")
    axes[2].set(xlim=(0, limit), ylim=(0, np.nanmax(sensitivity)*1.05), xlabel="Absolute fitted local phase (degrees)",
                ylabel="Sensitivity envelope (degrees)", title="Local phase vs tracking sensitivity\nEnvelope is not a confidence interval")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out/"phase_diagnostics.png", dpi=180);plt.close(fig)
    report = f"""NATIVE 0.5 HZ NEIGHBOR PHASE

Open neighbor_phase_heatmaps.mp4: three simultaneous 512x512 native panels,
45% heatmap opacity, 379 display frames at the existing C++ video rate.

LEFT: each point's fitted displacement phase minus the circular mean phase of
its neighboring points. Positive means a later peak; negative means an earlier
peak. Zero means in phase. +/-180 degrees means opposite signed motion.

MIDDLE: distance-weighted mean cos(point phase - each neighbor phase). +1 means
in phase with neighbors; -1 means anti-phase; zero can mean a quarter-cycle shift
OR mixed/canceling neighbor phases. This is not magnitude-squared spectral
coherence. Neighbor concentration is saved separately; a coherent group of
neighbors can still be anti-phase to its center.

RIGHT: each point's phase relative to the mean motion of a fixed crop cohort
of {s['global_cohort_points']} points. This supplies one common reference across the field.
It is not the actuator force or global area-change reference in the earlier movie.

WHAT SIGNAL HAS A PHASE?
Signed displacement along the SAME fixed axis for every point, fitted using an
intercept, linear trend, cosine and sine at 0.5Hz. The common axis is the major
axis of the crop's fitted oscillation: {s['common_axis_clockwise_degrees']:.3f} degrees clockwise from image x
(x right, y down). Its sign is fixed once. The global projected amplitude is
{s['global_projected_amplitude_px']:.3f}px; minor/major oscillation ratio {s['global_harmonic_minor_major_ratio']:.3f}.
We do not use speed, unsigned displacement magnitude, strain magnitude or
independently signed point axes: those would change the question or lose polarity.
No bulk motion is subtracted. Shared imposed motion can explain high agreement.

REFERENCE AND TIME CONVERSION
Primary neighbors lie within 32 native pixels ({primary['radius_um']:.3f}um) in the initial material
configuration. The graph excludes the point itself and stays fixed over time.
Gaussian distance weights exp(-2*(distance/radius)^2), normalized over usable
neighbors, weight unit phase vectors rather than response amplitudes. At least
6 neighbors and a mean resultant magnitude >=0.5 are required for a defined
local reference. Near-canceling references remain undefined.

Phase convention: y=A*cos(2*pi*0.5*t-phase). Positive point-minus-reference phase
means later. Delay = phase_degrees / 360 / 0.5 seconds: 90deg=0.5s, 180deg=1s.
These delays are modulo the 2s cycle; exactly half-cycle lead/lag is ambiguous.
Opposite signed motion may reflect response polarity/geometry, not delayed
propagation. A causal propagation delay cannot be inferred from this alone.

The 64 acquired timestamps span {s['duration_s']:.6f}s (four complete 2s intervals plus part of
the fifth). All fits use those observations. Intermediate displayed positions
are interpolated; no new phase measurement is inferred. Values are fitted over
the whole recording and simply move with each point. This is not a time-varying
instantaneous-phase estimate.

QUALITY AND SUPPORT
{s['identifiable_in_crop']} of {s['points_ever_in_crop']} tissue points that appear in the crop have identifiable projected
oscillations under the amplitude/residual gates. {s['tested_in_crop']} additionally pass the available
tracking and cycle-sensitivity gates; {s['alternate_context_supported_in_crop']} have an alternate-window check.
{primary['points_with_neighbor_phase']} have a usable local phase reference at the primary radius.
The median usable-neighbor count is {primary['neighbor_count']['median']:.0f}.
The video also shows {primary['descriptive_centers_with_neighbor_phase']} identifiable center fits with a usable neighbor
reference, marking incomplete support rather than hiding these existing fits.
Only tested points contribute to the neighbor reference and numerical conclusions.

Gates retain confidence/visibility, 16px tracking-window edge margin, reference
tissue membership, current tissue allowance, and >=90% acquired observations.
Projected amplitude must exceed 1px, twice fit RMS residual, and twice the
maximum coefficient sensitivity across origin shifts, known tracking controls,
confidence>=0.8, leave-one-complete-cycle-out fits, and alternate native windows
where expected. Known-control errors use the larger of fitted harmonic amplitude
and sqrt(2)*RMS displacement error; frozen control has33 frames, moving controls64.
Missing required checks do not pass. Single-window points without an alternate
context remain provisional and receive grey center markers.

Grey dots indicate unavailable phase or a center without complete phase-control
support (including alternate-window support). A valid center's neighborhood may still include provisional neighbors;
their supported fraction is saved per point. Unsupported regions remain uncolored.
The renderer copies existing identifiable fitted values within12px, with no invented
trajectories/phase values. Phase-specific support is narrower than the prior
descriptive strain overlays. Full cyclic phase scales are fixed at +/-180deg;
the agreement scale is fixed at[-1,+1]. Small differences are not enlarged in video.

RESULTS
Median absolute point-to-neighbor phase difference: {primary['absolute_lag_degrees']['median']:.4f}deg.
95th percentile: {primary['absolute_lag_degrees']['p95']:.4f}deg; maximum: {primary['absolute_lag_degrees']['maximum']:.4f}deg.
Median neighbor agreement: {primary['agreement']['median']:.8f}.
Median conservative local phase sensitivity envelope: {primary['sensitivity_envelope_degrees']['median']:.4f}deg.
Median directly observed local-lag perturbation: {primary['measured_perturbation_degrees']['median']:.4f}deg.
Points above both sensitivity checks: {primary['above_sensitivity_envelope_count']} / {primary['fully_compared_count']}.
At16px and48px radii, points above both checks: {s['scales']['16']['above_sensitivity_envelope_count']} and {s['scales']['48']['above_sensitivity_envelope_count']}.
All {s['pair_count']} retained primary-radius point pairs differ by less than10degrees.

The supported interpretation is near-in-phase projected motion under common
forcing. Small fitted local offsets are not resolved above this conservative
sensitivity envelope. The envelope is an operational tracking sensitivity,
not a statistical confidence interval or proof that true delays are zero.
This does not rule out heterogeneous amplitudes, strains or cell properties.
Shared forcing and spatially correlated tracking errors can both raise agreement;
there is no demonstrated cell-to-cell coupling, wave speed or viscoelastic delay.

FORCE REFERENCE
The actuator CSV and image acquisition currently have no established clock
alignment. No force/position lag is reported. A synchronized actuator position
or force signal could later provide an external reference, with the mechanical
interpretation depending on which signal is used.

FILES AND COMPUTATION
phase_fields.npz: fits, masks, three neighborhood scales, sensitivity diagnostics.
neighbor_pairs.npz: unique pair indices, distances, weights and signed pair phases.
point_phase.csv: readable point values in degrees and equivalent milliseconds.
phase_diagnostics.png: reference trace, magnified distribution and sensitivity plot.
summary.json / video_manifest.json / verification.json: methods, hashes and checks.
No tracking/model inference or deformation refit; sparse local graphs avoid an
all-pairs matrix. The phase/control analysis took {s['seconds']:.2f}s on this run.

METHOD REFERENCES
Circular mean of unit phase vectors (weighted extension used here):
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.circmean.html
Cross-spectrum sign conventions matter; our explicit cos(wt-phase) convention is
tested with known positive delays rather than relying on an implicit FFT sign:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.csd.html
"""
    (out/"README.txt").write_text(report)
    dt.atomic_json(out/"presentation_manifest.json", dict(
        input_sha256={str(p.resolve()):dt.sha256(p) for p in [Path(__file__), out/"summary.json", out/"phase_fields.npz"]},
        output_sha256={p.name:dt.sha256(p) for p in [out/"phase_diagnostics.png", out/"README.txt"]}))


if __name__ == "__main__":
    present()
