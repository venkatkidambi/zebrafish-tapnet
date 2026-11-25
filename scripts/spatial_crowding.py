"""Descriptive spatial crowding audit of existing 0.5-Hz acquired-frame tracks.

No clusters or biological labels are inferred. Initial sampling is a designed
grid, so a change in nearest-neighbor spacing is not a clustering significance test.
"""
import csv
import json
import os
from pathlib import Path
import time
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dense_track as dt


def run(root=Path("output/crowding/0p5_hz")):
    started = time.monotonic()
    if root.exists():
        raise FileExistsError("Use a fresh output directory")
    paths = [Path("output/tracking/0p5_hz/tracks.npz"), Path("output/clustering/0p5_hz/analysis.npz"),
             Path("output/features/0p5_hz/features.npz")]
    hashes = {str(p):dt.sha256(p) for p in paths}
    with np.load(paths[0]) as z:
        observed = z["is_original_observation"]
        visible = z["visible"][:, observed]
        ids = np.flatnonzero(visible[:, 0] & (visible.mean(1) >= .9))
        points = z["tracks"][ids][:, observed].astype(float)
        query = z["query_xy"][ids]
        visible = visible[ids]
        times = z["acquisition_time_seconds"][observed]
        source_frames = z["czi_frame_index"][observed]
    with np.load(paths[1]) as z:
        np.testing.assert_array_equal(ids, z["selected_point_id"])
        relative = np.einsum("nti,tji->ntj", points-z["rigid_translations"], z["rigid_rotations"])
    with np.load(paths[2]) as z:
        np.testing.assert_array_equal(ids, z["selected_point_id"])
        area_ratio = 1+z["r64_area"]
    edges = cKDTree(query).query_pairs(8.01, output_type="ndarray")
    i, j = edges.T
    lengths = np.linalg.norm(points[i]-points[j], axis=2)
    base_valid = lengths[:, 0] >= 4
    edge_ratio = lengths/np.maximum(lengths[:, :1], 1e-12)
    all_visible = visible.all(1)
    nearest = np.full(visible.shape, np.nan)
    rows = []
    for k, timestamp in enumerate(times):
        used = np.flatnonzero(visible[:, k]); xy = points[used, k]
        distances = cKDTree(xy).query(xy, k=33, workers=4)[0]
        nearest[used, k] = distances[:, 1]
        # Independent brute-force audit, including ties/zero-distance neighbors.
        audit = np.unique(np.linspace(0, len(xy)-1, 16).astype(int))
        brute = np.linalg.norm(xy[audit, None]-xy[None], axis=2)
        brute[np.arange(len(audit)), audit] = np.inf
        np.testing.assert_allclose(distances[audit, 1], brute.min(1), rtol=1e-12, atol=1e-12)
        constant_nn = cKDTree(points[all_visible, k]).query(points[all_visible, k], k=2, workers=4)[0][:, 1]
        valid_edges = base_valid & visible[i, k] & visible[j, k]
        ratio = edge_ratio[valid_edges, k]
        row = dict(source_frame=int(source_frames[k]), time_s=float(timestamp), visible_points=len(used),
            nn_median_px=float(np.median(distances[:, 1])), nn_p10_px=float(np.percentile(distances[:, 1], 10)),
            neighbor8_median_px=float(np.median(distances[:, 8])), neighbor32_median_px=float(np.median(distances[:, 32])),
            constant_cohort_nn_median_px=float(np.median(constant_nn)),
            initial_edge_ratio_median=float(np.median(ratio)), initial_edges_halved_percent=float(100*np.mean(ratio < .5)),
            local_area_ratio_median=float(np.nanmedian(area_ratio[used, k])))
        for radius in (1, 2, 4):
            row[f"nn_below_{radius}px_percent"] = float(100*np.mean(distances[:, 1] < radius))
        rows.append(row)
    # Return visits close to the starting nominal phase; no artificial samples.
    return_indices = [int(np.argmin(np.abs(times-t))) for t in [0, 2, 4, 6, 8]]
    periods = [8., 15., 30., 60., 120.]
    periodicity = {}
    for period in periods:
        circular = np.mean(np.exp(2j*np.pi*points[all_visible]/period), axis=0)
        periodicity[str(period)] = dict(strength_xy=np.abs(circular).tolist(),
            preferred_phase_px_xy=(np.mod(np.angle(circular), 2*np.pi)*period/(2*np.pi)).tolist())
    root.mkdir(parents=True)
    with (root/"spacing_by_frame.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    dt.atomic_npz(root/"nearest_neighbors.npz", selected_point_id=ids, acquisition_time_seconds=times,
        nearest_distance_px=nearest, visible=visible, always_visible=all_visible,
        initial_grid_edge_point_ids=ids[edges], initial_edge_reference_valid=base_valid)
    np.testing.assert_allclose(edge_ratio[base_valid, 0], 1, rtol=0, atol=0)
    np.testing.assert_allclose(area_ratio[:, 0], 1, atol=1e-12)
    fig, axs = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    axs[0, 0].plot(times, [r["nn_median_px"] for r in rows], "o-", ms=3, label="Visible eligible tracers")
    axs[0, 0].plot(times, [r["constant_cohort_nn_median_px"] for r in rows], "--", label="Same always-visible tracers")
    axs[0, 0].set(xlabel="Acquisition time (s)", ylabel="Median nearest-neighbor distance (px)", title="Point spacing varies and remains below its initial value")
    axs[0, 0].legend(fontsize=8)
    for field, label in [("nn_median_px", "Nearest neighbor"), ("neighbor8_median_px", "8th neighbor"), ("neighbor32_median_px", "32nd neighbor")]:
        axs[0, 1].plot(times, [r[field]/rows[0][field] for r in rows], label=label)
    axs[0, 1].axhline(1, color=".6", lw=1)
    axs[0, 1].set(xlabel="Acquisition time (s)", ylabel="Distance / initial median distance", title="Crowding is strongest at the smallest scale")
    axs[0, 1].legend(fontsize=8)
    selected = (relative[:, 0, 0] > 260) & (relative[:, 0, 0] < 460) & (relative[:, 0, 1] > 150) & (relative[:, 0, 1] < 350)
    for ax, k in zip(axs[1], [0, return_indices[1]]):
        use = selected & visible[:, k]
        ax.scatter(relative[use, k, 0], relative[use, k, 1], s=9, color="C0", linewidths=0)
        ax.set(xlim=(245, 475), ylim=(365, 135), aspect="equal", xlabel="Tissue-relative x (original px)", ylabel="Tissue-relative y (original px)",
               title=f"Same initial patch: {times[k]:.3f}s, {int(use.sum())} visible tracers")
    fig.suptitle("0.5 Hz: spatial crowding of predicted points\nDescriptive audit; no inference of cell identities or biological aggregation")
    fig.savefig(root/"spatial_crowding.png", dpi=160)
    fig.savefig(root/"spatial_crowding.pdf")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    strength = np.array(periodicity["60.0"]["strength_xy"])
    for axis, label in enumerate(["x", "y"]):
        axs[0].plot(times, strength[:, axis], label=label)
    axs[0].set(xlabel="Acquisition time (s)", ylabel="60px Fourier magnitude (0–1)", title="Image-axis periodicity of the same visible tracers")
    axs[0].legend()
    for axis, label in enumerate(["x", "y"]):
        axs[1].hist(points[all_visible, return_indices[1], axis] % 60, bins=np.arange(0, 61, 4),
                    density=True, histtype="step", linewidth=2, label=label+" at 2.027s")
    axs[1].axvline(30, color=".5", ls="--", label="Coarse-grid cell center")
    axs[1].set(xlabel="Original raster coordinate modulo 60px", ylabel="Density", title="Point positions concentrate near the grid-cell centers")
    axs[1].legend(fontsize=8)
    fig.suptitle("Exploratory grid-bias diagnostic; a match in scale is not proof of causation")
    fig.savefig(root/"grid_periodicity.png", dpi=160)
    plt.close(fig)
    summary = dict(input_sha256=hashes, script_sha256=dt.sha256(Path(__file__)), eligible_points=len(ids),
        constant_visible_cohort=int(all_visible.sum()), acquired_frames=len(times), original_grid_spacing_px=8,
        inference_pixel_in_original_pixels=3.75, initial_grid_edges=len(edges),
        initial_edges_excluded_because_reference_below_4px=int((~base_valid).sum()),
        near_initial_phase=[rows[k] for k in return_indices],
        minimum_median_spacing=rows[int(np.argmin([r["nn_median_px"] for r in rows]))],
        maximum_fraction_below_4px=rows[int(np.argmax([r["nn_below_4px_percent"] for r in rows]))],
        grid_periodicity=periodicity,
        grid_periodicity_method="Magnitude of mean exp(2*pi*i*coordinate/period), computed separately for raster x/y on the same always-visible cohort. Periods 8,15,30,60,120px retained; no p-values or independent-particle null assumed. 8px is the seed-grid spacing. Installed TAPIR defaults use initial_resolution=(256,256) and a stride8 low-resolution backbone, giving a 32x32 initial feature grid; 1920/32=60 original pixels. Inference also refines at higher resolution. A repeated 60px pattern raises concern about grid bias but requires an image-translation/crop/resolution control to establish cause.",
        methods="KD-tree neighbor distances on eligible visible points at all 64 acquired observations. Ranks 1,8,32 distinguish nearest-point crowding from broader density change. Constant always-visible cohort controls changing visibility. Fixed initial 8px horizontal/vertical query-grid edges quantify separation changes without switching identities; reference separations <4px excluded from ratio summaries. Existing radius64 affine area ratios provide a coarse-scale comparison, not independent ground truth.",
        limitations="This is descriptive spatial crowding, not statistical proof of clusters or tissue compression. Initial points were an artificial regular grid. Sampling irregularity, shear and correlated tracking error can shorten nearest-neighbor distances without increased bulk density. Interpolated frames entered TAP inference but are not independent observations here. A 4px threshold is a descriptive scale, not a localization-error bound; test scales 1/2/4px are all saved. Same-phase samples are nearest acquired times, not exact cycle returns. No biological or causal interpretation is established.",
        verification=dict(brute_force_neighbor_checks=16*len(times), initial_edge_ratios_equal_one=True,
            input_hashes_unchanged={str(p):dt.sha256(p)==hashes[str(p)] for p in paths}),
        elapsed_seconds=time.monotonic()-started)
    assert all(summary["verification"]["input_hashes_unchanged"].values())
    dt.atomic_json(root/"summary.json", summary)
    print(json.dumps({k:summary[k] for k in ["eligible_points", "constant_visible_cohort", "acquired_frames", "elapsed_seconds", "verification"]}, indent=2))


if __name__ == "__main__":
    run()
