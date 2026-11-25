"""Independent audit of saved shift geometry, summaries, and provenance."""
from pathlib import Path
import json
import sys
import numpy as np
import dense_track as dt


def check_stats(expected, values):
    values = np.asarray(values); values = values[np.isfinite(values)]
    assert expected["count"] == values.size
    if values.size:
        np.testing.assert_allclose([expected["median"], expected["p95"], expected["maximum"]],
                                  np.quantile(values, [.5, .95, 1]), rtol=1e-6, atol=5e-6)


def verify(root):
    config = json.loads((root/"run.json").read_text())
    result = json.loads((root/"summary.json").read_text())
    selection = dict(np.load(root/"selection.npz"))
    for path, expected in config["input_sha256"].items():
        assert dt.sha256(Path(path)) == expected, path
    assert dt.sha256(Path(__file__).with_name("audit_tracking_bias.py")) == config["script_sha256"]
    original_verification = json.loads((root/"verification.json").read_text())
    for name, expected in original_verification["output_sha256"].items():
        assert dt.sha256(root/name) == expected, name
    conditions = {name:dict(np.load(root/(name+".npz"))) for name in config["conditions"]}
    obs = selection["is_original_observation"]
    assert obs.sum() == 64 and len(obs) == 379
    np.testing.assert_array_equal(selection["point_id"], config["point_ids"])
    assert len(set(config["point_ids"])) == config["points"]
    for k in range(4):
        assert (selection["patch_id"] == k).sum() == 81
    common = np.logical_and.reduce([a["visible"][:, obs].all(1) for a in conditions.values()])
    assert common.sum() == result["common_always_visible_points"]
    baseline = conditions["baseline"]
    original = selection["original_tracks"]
    # Restore with double precision and opposite operation order, allowing only
    # the rounding introduced by saving float32 source coordinates.
    for name, data in conditions.items():
        np.testing.assert_array_equal(data["point_id"], selection["point_id"])
        restored = data["model_tracks"].astype(float)*3.75-np.array(config["conditions"][name]["shift_source_px"])
        np.testing.assert_allclose(data["tracks"], restored, atol=2e-4, rtol=0)
        assert data["tracks"].shape == original.shape
        assert np.isfinite(data["tracks"]).all()
    check_stats(result["baseline_reproduction_px"], np.linalg.norm(baseline["tracks"]-original, axis=2))
    assert result["baseline_reproduction_px"]["maximum"] <= .05
    b = baseline["tracks"][:, obs]
    count = 0
    for name, data in conditions.items():
        p = data["tracks"][:, obs]
        mutual = data["visible"][:, obs] & baseline["visible"][:, obs]
        difference = np.sqrt(np.sum((p-b)**2, axis=2))
        motion = np.sqrt(np.sum(((p-p[:, :1])-(b-b[:, :1]))**2, axis=2))
        report = result["conditions"][name]
        check_stats(report["position_disagreement_px"], difference[mutual])
        check_stats(report["displacement_disagreement_px"], motion[mutual])
        check_stats(report["common_cohort_position_disagreement"], difference[common])
        k = int(np.argmin(abs(selection["acquisition_time_seconds"][obs]-2)))
        check_stats(report["frame_near_2s"]["disagreement_px"], difference[common, k])
        angle = 2*np.pi*p[common, k]/60
        real, imag = np.cos(angle).mean(0), np.sin(angle).mean(0)
        strength = np.hypot(real, imag)
        np.testing.assert_allclose(report["frame_near_2s"]["restored_grid_strength_xy"], strength, atol=2e-6, rtol=1e-5)
        # Independently evaluate angular differences with real trigonometry.
        base_angle = 2*np.pi*b[common, k]/60
        base_real, base_imag = np.cos(base_angle).mean(0), np.sin(base_angle).mean(0)
        phase = np.degrees(np.arctan2(imag*base_real-real*base_imag,
                                     real*base_real+imag*base_imag))
        np.testing.assert_allclose(report["frame_near_2s"]["restored_grid_phase_difference_deg_xy"],
                                   phase, rtol=1e-5, atol=1e-4)
        count += 5
    frozen = dict(np.load(root/"frozen.npz"))
    np.testing.assert_array_equal(frozen["point_id"], selection["point_id"])
    check_stats(result["frozen"]["position_error_px"], np.linalg.norm(frozen["tracks"]-selection["query_xy"][:, None], axis=2)[frozen["visible"]])
    check_stats(result["frozen"]["apparent_motion_px"], np.linalg.norm(frozen["tracks"]-frozen["tracks"][:, :1], axis=2)[frozen["visible"]])
    # Supplemental summaries use the saved arrays and are independently
    # reproducible without neural-network inference.
    sensitivity = json.loads((root/"sensitivity.json").read_text()) if (root/"sensitivity.json").exists() else None
    if sensitivity:
        for name, expected in sensitivity["conditions"].items():
            data = conditions[name]
            difference = np.linalg.norm(data["tracks"][:, obs]-b, axis=2)
            for threshold, values in expected["confidence_gates"].items():
                gate = (data["confidence"][:, obs] > float(threshold)) & (baseline["confidence"][:, obs] > float(threshold))
                assert int(gate.sum()) == values["point_frame_count"]
                np.testing.assert_allclose(values["fraction"], gate.mean())
                np.testing.assert_allclose(values["median_disagreement_px"], np.median(difference[gate]))
            for patch, expected_median in enumerate(expected["patch_median_disagreement_near_2s_px"]):
                np.testing.assert_allclose(expected_median, np.median(difference[selection["patch_id"] == patch, k]))
    report = dict(passed=True, original_inputs_unchanged=True, physical_coordinate_roundtrip_passed=True,
                  independent_distribution_checks=count+3, grid_phase_checks_passed=True,
                  supplemental_checks_passed=sensitivity is not None, source_sha256=dt.sha256(Path(__file__)),
                  artifact_sha256={p.name:dt.sha256(p) for p in root.iterdir() if p.is_file() and p.name != "independent_verification.json"})
    dt.atomic_json(root/"independent_verification.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "artifact_sha256"}, indent=2))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
