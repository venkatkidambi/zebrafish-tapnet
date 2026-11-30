"""PCA/phase feature maps, spatial-control comparison and readable cluster report."""
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import dense_track as dt
from check_full_tissue import load_condition
from cluster_native_motion import ROOT


def present(root=ROOT):
    out = root/"motion_clusters";s = json.loads((out/"summary.json").read_text())
    a = dict(np.load(out/"point_features_and_clusters.npz"));colors = dict(np.load(out/"cluster_colors.npz"))
    base = load_condition(root, "dense", "acquired", "baseline", True)
    xy = base["tracks"][:, 0]
    visible = base["visible"][:, 0] & (base["model_edge_distance"][:, 0] >= 16) & ((xy >= 0) & (xy < 512)).all(1)
    eligible = a["selection_index"];primary = a["primary_labels_eligible"];spatial = a["spatial_only_labels_eligible"]
    contingency = np.zeros((int(primary.max()+1), int(spatial.max()+1)), int)
    both = (primary >= 0) & (spatial >= 0)
    np.add.at(contingency, (primary[both], spatial[both]), 1)
    pi, si = linear_sum_assignment(-contingency)
    spatial_palette = np.full((spatial.max()+1, 3), 190, np.uint8)
    spatial_palette[si] = colors["cluster_bgr"][pi]
    spatial_colors = np.full((len(xy), 3), 100, np.uint8)
    spatial_colors[eligible[spatial >= 0]] = spatial_palette[spatial[spatial >= 0]]
    angle = np.degrees(np.arctan2(a["axis"][:, 1], a["axis"][:, 0])) % 180
    phase = np.degrees(np.angle(a["z"]*np.conj(a["global_reference_z"])))
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), constrained_layout=True)
    for ax in axes.ravel():
        ax.set_facecolor("black");ax.set(xlim=(0, 512), ylim=(512, 0), aspect="equal")
        ax.set_xticks([]);ax.set_yticks([])
    for ax, values, cmap, limits, title in [
        (axes[0, 0], angle, "hsv", (0, 180), "Per-track PCA axis (axial, image coordinates)"),
        (axes[0, 1], phase, "twilight_shifted", (-180, 180), "Own-PC phase relative to common-motion phase")]:
        good = visible & a["stable"] & np.isfinite(values)
        ax.scatter(xy[visible, 0], xy[visible, 1], s=2, c="#555555", linewidths=0)
        scatter = ax.scatter(xy[good, 0], xy[good, 1], s=3, c=values[good], cmap=cmap, vmin=limits[0], vmax=limits[1], linewidths=0)
        ax.set_title(title, fontsize=10);fig.colorbar(scatter, ax=ax, fraction=.035, pad=.02, label="degrees")
    for ax, rgb, title in [(axes[1, 0], colors["point_bgr"][:, ::-1], "PCA + phase + proximity: fixed cluster identities"),
                            (axes[1, 1], spatial_colors[:, ::-1], "Proximity-only control: colors matched by overlap")]:
        ax.scatter(xy[visible, 0], xy[visible, 1], s=3, c=rgb[visible]/255., linewidths=0);ax.set_title(title, fontsize=10)
    fig.suptitle(f"0.5 Hz native crop | 12 µm hard maximum diameter | spatial-control ARI {s['comparisons']['spatial_only']['ari_vs_primary_including_small_groups']:.3f}", fontsize=12)
    fig.savefig(out/"cluster_diagnostics.png", dpi=180);plt.close(fig)
    comparison_lines = "\n".join(f"{name}: {value['cluster_count']} clusters; ARI vs primary {value['ari_vs_primary_including_small_groups']:.4f}"
                                  for name, value in s["comparisons"].items())
    measurement_lines = "\n".join(f"{name}: {value['cluster_count']} clusters; ARI vs primary {value['ari_vs_primary']:.4f}"
                                   for name, value in s["measurement_sensitivity"].items())
    report = f"""PER-TRACK PCA / PHASE / LOCAL MOTION CLUSTERS — NATIVE 0.5 HZ

OPEN tracked_full_tissue_clusters.mp4
Solid black 512x512 background, colored tracked points only, same 379 display
frames and timing as tracked_full_tissue_points_only.mp4. Each color is a fixed
cluster ID, carried by the original point trajectories. No labels switch to
hide crossings, no points are invented, and no tracking inference was rerun.
Gray points have insufficient/unstable features, lie outside the tissue cohort,
or belong to groups smaller than four points. Gray is NOT one shared cluster.
All visible source points are retained in the video, including gray points.

RESULT
{s['primary']['cluster_count']} clusters across tracked tissue plus context; {s['clusters_ever_in_crop']} enter the displayed crop.
{s['primary']['clustered_points']} points clustered in total; {s['clustered_ever_in_crop']} appear inside the displayed crop.
Median {s['primary']['cluster_size']['median']:.0f} points per cluster; maximum {s['primary']['cluster_size']['maximum']:.0f}.
Largest observed within-cluster separation: {s['maximum_cluster_distance_um']:.6f}um (hard limit12um).
PCA/phase features are calculated for all {s['total_tracks']} tracks where observations support a fit;
{s['feature_usable_tracks']} have identifiable baseline features, {s['stable_tissue_tracks']} pass the tissue/stability gates.
All numeric features and reasons for leaving points gray are saved, not replaced
with zero phases or invented directions.

Removing phase gives exactly the same partition here
(ARI {s['comparisons']['without_phase']['ari_vs_primary_including_small_groups']:.4f}). Direction and proximity drive the displayed groups.
The proximity-only partition has ARI {s['comparisons']['spatial_only']['ari_vs_primary_including_small_groups']:.4f}, while +/-8px tracking-origin changes
give ARI {s['measurement_sensitivity']['plus8']['ari_vs_primary']:.4f}/{s['measurement_sensitivity']['minus8']['ari_vs_primary']:.4f}. Some boundaries are therefore sensitive to tracking context;
these colors must not be interpreted as recovered cell boundaries.

1. PER-POINT PCA
Each track is mean-centered using its valid acquired positions. Its own 2x2
sample covariance is eigendecomposed; the leading eigenvector is the principal
axis. Coordinates are not independently scaled or whitened. This is PCA of the
actual trajectory, including drift and common imposed motion, not PCA of a
pooled coefficient table. Median PC1 variance fraction among stable tracks:
{s['axis_fraction']['median']:.6f}. No microscopy interpolation enters these fits.

2. PER-POINT PHASE AND PCA SIGN
Project each track onto ITS OWN principal axis. Fit intercept, linear trend,
cos(pi*t) and sin(pi*t) using the64 acquired timestamps. Phase=atan2(sine,cosine)
for y=A*cos(pi*t-phase); positive phase is a later peak relative to camera t=0.
This is not a pressure/force lag. PCA axis signs are first oriented toward the
existing common-motion axis for readable per-point values. Pair comparisons
also correct a negative axis dot product: a simultaneous eigenvector/score
sign reversal must NOT cause a false180-degree phase difference. Truly opposite
physical motion on the same axis still differs by180degrees.

3. PHYSICAL SPATIAL LIMITS
The provisional maximum pairwise cluster diameter is12um, approximately the
11.06um median equivalent diameter of31 earlier image-only cell candidates
(10th-90th percentiles8.56-15.34um). These are uncertain 2D cell-section sizes.
Only that aggregate scale is used; cell labels, masks and membership DO NOT
enter clustering. This maximum diameter is a constraint, not a target size.

Every cluster is connected through initial local contacts no longer than3.5um.
EVERY pair of members must be within12um initially and at every jointly visible
acquired time. Pairs need at least80% common visibility. Intermediate positions
are linear displays requiring both endpoints, so the endpoint diameter bound
also holds between them. Distant matching points and long chains cannot merge.

4. MOTION SIMILARITY AND ALGORITHM
Every within-cluster pair must differ by <=10degrees in axial PCA orientation
and <=10degrees in sign-corrected circular phase. Combined dissimilarity is the
maximum of spatial separation/12um, angle/10deg and phase difference/10deg.
Sparse complete-linkage agglomeration merges the closest compatible groups;
all cross-pairs must pass, and a local contact must exist. No cluster count is
preselected. Groups smaller than4 points remain individually unassigned/gray.
Deterministic point-ID ordering resolves ties. This is a greedy constrained
partition, not a unique solution or an estimate of the number of cells.

5. FEATURE QUALITY AND STABILITY
Cluster eligibility requires >=90% valid acquired observations; PC1>=85% of
variance; 0.5Hz amplitude>1px and>2fit RMS. Direction/phase must each change by
<=5degrees across +/-8px inference-origin shifts, confidence>=0.8, each of four
leave-one-complete-cycle-out fits, and alternate native tracking windows where
expected. Missing required checks do not pass. A single-window region without
an alternate context remains provisional, with context counts explicitly saved.
Median axis sensitivity {s['axis_sensitivity_deg']['median']:.4f}deg; median phase sensitivity {s['phase_sensitivity_deg']['median']:.4f}deg.
These are operational stability checks, not confidence intervals or biological
ground truth. They do not make cluster boundaries independently validated.

6. CONTROLS AND PARAMETER SENSITIVITY
{comparison_lines}

ARI=1 means identical membership; lower values mean less agreement. Tiny groups
are kept distinct in these calculations; gray points are not falsely pooled.
The proximity-only control retains the SAME initial/observed spatial constraints
and stable tracks, but removes PCA/phase from the merge score. It is not a
motion-independent control because observed separation also uses trajectories.
The same cohort is used in all parameter comparisons.

Changing motion features using real tracking perturbations, with the same
baseline spatial constraints:
{measurement_lines}

Paired axis+phase shuffles across positions give ARI versus primary:
{', '.join(f'{x:.4f}' for x in s['paired_shuffle_ari_vs_primary'])}.
Three descriptive shuffles are not a significance test.

Only {s['physical_pairs_rejected_by_motion']} of {s['physical_pairs']} spatially eligible pairs fail the primary hard motion
thresholds. Merge priorities can still change below the thresholds. The feature
ablation controls quantify this separately. A visually neat cell-sized mosaic
is partly imposed by the spatial size limit and should not be read as cell
segmentation. Boundary changes under tracking perturbations remain material.

INTERPRETATION
These are local motion-similar groups at a chosen scale. They are not identified
cells, proven distinct mechanical units, or causal interaction networks. Nearby
points share strong imposed oscillation, so phase may add little discrimination.
Size and feature thresholds affect the partition; smooth response gradients can
be divided into apparently discrete groups by the algorithm. Later comparison
with independently segmented cell boundaries is needed before any cell claim.

FILES / EFFICIENCY
point_features_and_clusters.npz and points.csv: all per-track PCA, phase, quality,
perturbation sensitivities and fixed labels. cluster_id=-1 means unassigned.
clusters.csv: membership counts and verified maximum diameters/feature spreads.
local_pair_metrics.npz: sparse pair indices, distances, overlap, axis/phase gaps.
cluster_colors.csv/npz: unique colors, chosen for adjacent-cluster contrast.
cluster_diagnostics.png: feature maps and the proximity-only partition, with
control colors matched by maximum overlap solely for the diagnostic picture.
summary/video_manifest/presentation/verification JSON: parameters and hashes.
Existing C++ video/tracking data reused. No dense all-pairs time-distance tensor,
GPU inference, segmentation rerun or mechanics refit. Entire analysis including
controls took {s['seconds']:.2f}s; primary sparse clustering took {s['primary']['seconds']:.3f}s.

METHOD REFERENCES
Centered PCA: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
Complete/max linkage: https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html
Our sparse version adds the explicit local-connectivity requirement and hard
spatial/motion bounds. Tests compare its unrestricted case with SciPy linkage.
"""
    (out/"REPORT.txt").write_text(report)
    sources = [Path(__file__), out/"summary.json", out/"point_features_and_clusters.npz", out/"cluster_colors.npz",
               *[root/f"dense/acquired/baseline_tile{k}.npz" for k in range(4)]]
    dt.atomic_json(out/"presentation.json", dict(input_sha256={str(p.resolve()):dt.sha256(p) for p in sources},
        output_sha256={p.name:dt.sha256(p) for p in [out/"REPORT.txt", out/"cluster_diagnostics.png"]}))


if __name__ == "__main__":
    present()
