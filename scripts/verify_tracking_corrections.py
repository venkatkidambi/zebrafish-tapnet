"""Independent integrity and numerical checks for the correction benchmark."""
from pathlib import Path
import json
import sys
import numpy as np
import dense_track as dt


def check(summary, values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    assert a.size == summary["count"]
    if a.size:
        np.testing.assert_allclose([summary[k] for k in ["median", "p95", "maximum"]],
                                  np.quantile(a, [.5, .95, 1]), rtol=2e-6, atol=5e-6)


def verify(root):
    config = json.loads((root/"run.json").read_text())
    summary = json.loads((root/"summary.json").read_text())
    original = json.loads(Path("output/tracking_bias/0p5_hz/run.json").read_text())
    image_metadata = json.loads((root/"image_motion.json").read_text())
    inference = json.loads((root/"inference_verification.json").read_text())
    for hashes in [config["input_sha256"], original["input_sha256"], image_metadata["input_sha256"]]:
        for path, digest in hashes.items():
            assert dt.sha256(Path(path)) == digest, path
    for name, digest in inference["artifact_sha256"].items():
        assert dt.sha256(root/name) == digest, name
    assert dt.sha256(root/"image_motion.npz") == image_metadata["output_sha256"]
    assert dt.sha256(Path(__file__).with_name("analyze_tracking_corrections.py")) == summary["analyzer_sha256"]
    selected = dict(np.load("output/tracking_bias/0p5_hz/selection.npz"))
    obs = selected["is_original_observation"]
    cases = [*config["shifts_model_px"], "frozen", "synthetic"]
    data = {case:dict(np.load(root/(case+".npz"))) for case in cases}
    for case, z in data.items():
        nframes = 33 if case == "frozen" else 83 if case == "synthetic" else 379
        assert z["tracks"].shape == (3, 384, nframes, 2)
        assert np.isfinite(z["tracks"]).all()
        assert np.isfinite(z["confidence"]).all()
        assert ((z["confidence"] >= 0) & (z["confidence"] <= 1)).all()
        np.testing.assert_array_equal(z["point_id"], selected["point_id"])
        np.testing.assert_array_equal(z["variants"], config["variants"])
        restored = z["model_tracks"].astype(float)*3.75-z["shift_model_px"].astype(float)*3.75
        np.testing.assert_allclose(restored, z["tracks"], atol=2e-4, rtol=0)
        expected_visible = (z["confidence"] > .5) & ((z["model_tracks"] >= 0) & (z["model_tracks"] < 512)).all(-1)
        expected_visible &= ((z["tracks"] >= 0) & (z["tracks"] < 1920)).all(-1)
        np.testing.assert_array_equal(expected_visible, z["visible"])
        prior = Path("output/tracking_bias/0p5_hz")/(case+".npz")
        if prior.exists():
            previous = np.load(prior)
            assert np.max(np.linalg.norm(z["tracks"][0]-previous["tracks"], axis=-1)) <= .05
    base = data["baseline"]["tracks"][:, :, obs]
    base_vis = data["baseline"]["visible"][:, :, obs]
    checks = 0
    for v, variant in enumerate(config["variants"]):
        report = summary["variants"][variant]
        np.testing.assert_allclose(report["real_visible_fraction"], base_vis[v].mean())
        for case, metric in report["shift_tests"].items():
            p = data[case]["tracks"][:, :, obs]
            vis = data[case]["visible"][:, :, obs]
            delta = np.sqrt(np.sum((p[v]-base[v])**2, axis=-1))
            motion = np.sqrt(np.sum(((p[v]-p[v, :, :1])-(base[v]-base[v, :, :1]))**2, axis=-1))
            common = base_vis.all(0) & vis.all(0)
            check(metric["position_all"], delta)
            check(metric["displacement_all"], motion)
            check(metric["position_common_visible"], delta[common])
            np.testing.assert_allclose(metric["common_visible_fraction"], common.mean())
            k2 = np.argmin(abs(selected["acquisition_time_seconds"][obs]-2))
            for period, phase in metric["periodicity_near_2s"].items():
                a = base[v, :, k2]*2*np.pi/float(period)
                b = p[v, :, k2]*2*np.pi/float(period)
                ar, ai = np.cos(a).mean(0), np.sin(a).mean(0)
                br, bi = np.cos(b).mean(0), np.sin(b).mean(0)
                np.testing.assert_allclose(phase["baseline_strength_xy"], np.hypot(ar, ai), atol=1e-5)
                np.testing.assert_allclose(phase["shifted_strength_xy"], np.hypot(br, bi), atol=1e-5)
                expected_phase = np.degrees(np.arctan2(bi*ar-br*ai, br*ar+bi*ai))
                # Circular difference respects the -180/+180 degree branch cut.
                difference = (np.array(phase["phase_change_degrees_xy"])-expected_phase+180)%360-180
                np.testing.assert_allclose(difference, 0, atol=.02)
            checks += 3
        for case, metric in report["controls"].items():
            z = data[case]
            truth = selected["query_xy"][:, None]+z["known_motion_model_px"][None]*3.75
            delta = np.sqrt(np.sum((z["tracks"][v]-truth)**2, axis=-1))
            motion = z["tracks"][v]-z["tracks"][v, :, :1]-z["known_motion_model_px"][None]*3.75
            check(metric["position_all"], delta)
            check(metric["displacement_all"], np.sqrt(np.sum(motion**2, axis=-1)))
            check(metric["position_common_visible"], delta[z["visible"].all(0)])
            checks += 3
    image = dict(np.load(root/"image_motion.npz"))
    np.testing.assert_array_equal(image["point_id"], selected["point_id"])
    good = image["status"].all(0) & (image["forward_backward_px"].max(0) < .75)
    good &= (image["between_windows_px"] < 1.5) & (image["ncc"] >= .85) & (image["texture_std"][:, None] >= 4)
    np.testing.assert_array_equal(good, image["good"])
    good[:, 0] = False
    assert good.sum() == summary["independent_images"]["accepted_noninitial_count"]
    imotion = image["tracks"][0]-image["tracks"][0, :, :1]
    for v, variant in enumerate(config["variants"]):
        delta = np.linalg.norm((base[v]-base[v, :, :1])-imotion, axis=-1)
        metric = summary["variants"][variant]["independent_image_displacement_difference"]
        check(metric["all_image_accepted"], delta[good])
        check(metric["all_variants_visible"], delta[good & base_vis.all(0)])
        checks += 2
    output = dict(passed=True, distribution_checks=checks, input_and_inference_hashes_passed=True,
        coordinates_visibility_ids_and_shapes_passed=True, original_path_reproduction_passed=True,
        independent_image_gates_passed=True, script_sha256=dt.sha256(Path(__file__)),
        artifact_sha256={p.name:dt.sha256(p) for p in root.iterdir() if p.is_file() and p.name != "verification.json"})
    dt.atomic_json(root/"verification.json", output)
    print(json.dumps({k:v for k,v in output.items() if k != "artifact_sha256"}, indent=2))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
