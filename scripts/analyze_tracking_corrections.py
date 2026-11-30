"""Summarize the correction benchmark without further neural inference."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/zebrafish-matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/zebrafish-cache")
import numpy as np
import dense_track as dt
from benchmark_tracking_corrections import SHIFTS, VARIANTS


def distribution(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not values.size:
        return dict(count=0, median=None, p95=None, maximum=None)
    return dict(count=int(values.size), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), maximum=float(np.max(values)))


def analyze(root):
    config = json.loads((root/"run.json").read_text())
    verification = json.loads((root/"inference_verification.json").read_text())
    for path, expected in config["input_sha256"].items():
        assert dt.sha256(Path(path)) == expected, path
    for name, expected in verification["artifact_sha256"].items():
        assert dt.sha256(root/name) == expected, name
    selection = dict(np.load("output/tracking_bias/0p5_hz/selection.npz"))
    obs = selection["is_original_observation"]
    times = selection["acquisition_time_seconds"][obs]
    data = {name:dict(np.load(root/(name+".npz"))) for name in [*SHIFTS, "frozen", "synthetic"]}
    for name, z in data.items():
        np.testing.assert_array_equal(z["point_id"], selection["point_id"])
        np.testing.assert_array_equal(z["variants"], VARIANTS)
        np.testing.assert_array_equal(z["tracks"], (z["model_tracks"]-z["shift_model_px"])*3.75)
    base = data["baseline"]
    xy = base["tracks"][:, :, obs]
    visible = base["visible"][:, :, obs]
    result = dict(points=384, input_frames=379, acquired_frames=64, variants={},
        units="Original 1920px source coordinates",
        method="Primary finite-coordinate summaries include all 384 points to prevent confidence filtering from hiding failures. Additional comparisons use the same mutually visible point-frames across all three variants. Real-video metrics use only acquired frames. Shift differences are consistency measures; synthetic errors have known image-transform truth, not biological material-point truth.",
        inference_seconds_this_invocation=verification["seconds_this_invocation"],
        analyzer_sha256=dt.sha256(Path(__file__)))
    rows = []
    for v, variant in enumerate(VARIANTS):
        item = dict(real_visible_fraction=float(visible[v].mean()), shift_tests={}, controls={})
        for name, shift in SHIFTS.items():
            if name == "baseline":
                continue
            p = data[name]["tracks"][:, :, obs]
            common = visible.all(0) & data[name]["visible"][:, :, obs].all(0)
            delta = np.linalg.norm(p[v]-xy[v], axis=-1)
            displacement_delta = np.linalg.norm((p[v]-p[v, :, :1])-(xy[v]-xy[v, :, :1]), axis=-1)
            item["shift_tests"][name] = dict(shift_source_px=(np.array(shift)*3.75).tolist(),
                position_all=distribution(delta), displacement_all=distribution(displacement_delta),
                position_common_visible=distribution(delta[common]), common_visible_fraction=float(common.mean()),
                this_variant_mutual_visibility=float((visible[v] & data[name]["visible"][:, :, obs][v]).mean()))
            k2 = int(np.argmin(abs(times-2)))
            phase = {}
            for period in [60, 30]:
                original_c = np.mean(np.exp(2j*np.pi*xy[v, :, k2]/period), axis=0)
                shifted_c = np.mean(np.exp(2j*np.pi*p[v, :, k2]/period), axis=0)
                phase[str(period)] = dict(baseline_strength_xy=np.abs(original_c).tolist(),
                    shifted_strength_xy=np.abs(shifted_c).tolist(),
                    phase_change_degrees_xy=np.degrees(np.angle(shifted_c*np.conj(original_c))).tolist())
            item["shift_tests"][name]["periodicity_near_2s"] = phase
            for k, t in enumerate(times):
                rows.append(dict(variant=variant, condition=name, time_s=float(t),
                    median_position_disagreement_px=float(np.median(delta[:, k])),
                    median_displacement_disagreement_px=float(np.median(displacement_delta[:, k])),
                    visible_fraction=float(data[name]["visible"][:, :, obs][v, :, k].mean())))
        for name in ["frozen", "synthetic"]:
            control = data[name]
            truth = selection["query_xy"][:, None]+control["known_motion_model_px"][None]*3.75
            error = np.linalg.norm(control["tracks"][v]-truth, axis=-1)
            motion = control["tracks"][v]-control["tracks"][v, :, :1]
            motion_error = np.linalg.norm(motion-control["known_motion_model_px"][None]*3.75, axis=-1)
            common = control["visible"].all(0)
            item["controls"][name] = dict(position_all=distribution(error),
                displacement_all=distribution(motion_error), position_common_visible=distribution(error[common]),
                common_visible_fraction=float(common.mean()), visible_fraction=float(control["visible"][v].mean()))
        # Periodic concentration is descriptive; seed sampling is not uniform.
        item["grid_concentration"] = {}
        near2 = int(np.argmin(abs(times-2)))
        for period in [60, 30, 15]:
            c = np.mean(np.exp(2j*np.pi*xy[v]/period), axis=0)
            item["grid_concentration"][str(period)] = dict(initial_strength_xy=np.abs(c[0]).tolist(),
                near_2s_strength_xy=np.abs(c[near2]).tolist(), median_strength_xy=np.median(abs(c), axis=0).tolist())
        shared_feature = float(base["feature_seconds"])
        inference = float(base["inference_seconds"][0 if v < 2 else 1])
        item["timing"] = dict(trajectory_inference_seconds=inference, shared_feature_seconds=shared_feature,
            conservative_standalone_seconds=shared_feature+inference,
            note="Finest readout adds no model pass. Both resolutions' feature time is charged to init512, although standalone init512 would only need 512px features. Timings are one measured 384-point run, not a dense-run extrapolation.")
        result["variants"][variant] = item

    image = dict(np.load(root/"image_motion.npz"))
    image_metadata = json.loads((root/"image_motion.json").read_text())
    good = image["good"].copy(); good[:, 0] = False
    result["independent_images"] = dict(accepted_noninitial_count=int(good.sum()),
        possible_noninitial_count=int(good[:, 1:].size),
        accepted_noninitial_fraction=float(good[:, 1:].mean()),
        supported_point_ids=int(good.any(1).sum()), frames_with_any_support=int(good.any(0).sum()),
        limitation="Very sparse, appearance-selected support; not a whole-cycle accuracy estimate. Optical flow and its gates are independent of TAP, but optical flow is not biological ground truth.",
        seconds=image_metadata["seconds"])
    common = good & visible.all(0)
    for v, variant in enumerate(VARIANTS):
        motion = xy[v]-xy[v, :, :1]
        image_motion = image["tracks"][0]-image["tracks"][0, :, :1]
        delta = np.linalg.norm(motion-image_motion, axis=-1)
        result["variants"][variant]["independent_image_displacement_difference"] = dict(
            all_image_accepted=distribution(delta[good]), all_variants_visible=distribution(delta[common]))

    dt.atomic_json(root/"summary.json", result)
    with (root/"metrics_by_frame.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    plot(root, result, data, selection, rows)
    print(json.dumps({name:dict(
        shift_medians_px={k:v["position_all"]["median"] for k,v in item["shift_tests"].items()},
        frozen_motion_px=item["controls"]["frozen"]["displacement_all"]["median"],
        synthetic_position_error_px=item["controls"]["synthetic"]["position_all"]["median"],
        real_visible_fraction=item["real_visible_fraction"])
        for name,item in result["variants"].items()}, indent=2))


def plot(root, summary, data, selection, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Original mean", "Finest output", "512 initialization"]
    colors = ["#555555", "#0072b2", "#d55e00"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for v, name in enumerate(VARIANTS):
        metrics = summary["variants"][name]
        medians = [metrics["shift_tests"][k]["position_all"]["median"] for k in ["plus_quarter", "plus_half", "plus_full"]]
        axs[0, 0].bar(np.arange(3)+(v-1)*.24, medians, width=.24, label=labels[v], color=colors[v])
        medians = [metrics["controls"]["frozen"]["displacement_all"]["median"], metrics["controls"]["synthetic"]["position_all"]["median"]]
        axs[0, 1].bar(np.arange(2)+(v-1)*.24, medians, width=.24, color=colors[v])
        selected = [r for r in rows if r["variant"] == name and r["condition"] == "plus_quarter"]
        axs[1, 0].plot([r["time_s"] for r in selected], [r["median_position_disagreement_px"] for r in selected], label=labels[v], color=colors[v])
    axs[0, 0].set(xticks=np.arange(3), xticklabels=["+15px", "+30px", "+60px"],
        ylabel="Median disagreement (source px)", title="Same physical points after restoring image shift")
    axs[0, 0].legend(fontsize=9)
    axs[0, 1].set(xticks=np.arange(2), xticklabels=["Stationary apparent motion", "Known-translation position error"],
        ylabel="Median error (source px)", title="Synthetic controls: all points, including rejected ones")
    axs[0, 1].tick_params(axis="x", labelsize=8)
    axs[1, 0].set(xlabel="Acquisition time (s)", ylabel="Median disagreement (source px)", title="+15px shift tests the finer grid's half-period")
    axs[1, 0].legend(fontsize=9)
    p = selection["patch_id"] == 1
    obs = selection["is_original_observation"]
    k = np.argmin(abs(selection["acquisition_time_seconds"][obs]-2))
    for v, marker in enumerate(["o", "+", "x"]):
        xy = data["baseline"]["tracks"][v][:, obs][p, k]
        axs[1, 1].scatter(*xy.T, s=18 if v == 0 else 30, marker=marker, color=colors[v], label=labels[v])
    axs[1, 1].invert_yaxis(); axs[1, 1].set_aspect("equal")
    axs[1, 1].set(xlabel="Source x (px)", ylabel="Source y (px)", title="Same 81-point patch near 2.027s")
    fig.suptitle("0.5 Hz correction benchmark — 384 fixed point IDs")
    fig.savefig(root/"correction_benchmark.png", dpi=160)
    fig.savefig(root/"correction_benchmark.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
