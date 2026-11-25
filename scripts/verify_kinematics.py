"""Verify analysis IDs, timestamps, fitted statistics and rendered provenance."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import dense_track as dt
import kinematic_analysis as ka


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis",type=Path)
    args=p.parse_args()
    root=args.analysis
    r=json.loads((root/"summary.json").read_text())
    archive=Path(r["run"])/"tracks.npz"
    assert dt.sha256(archive)==r["tracks_sha256"]
    assert dt.sha256(r["source"])==r["source_sha256"]
    assert dt.sha256(Path(__file__).with_name("kinematic_analysis.py"))==r["script_sha256"]
    with np.load(archive,allow_pickle=False) as original, np.load(root/"analysis.npz",allow_pickle=False) as a:
        for name in a.files:
            if a[name].dtype.kind in "fc":
                assert np.isfinite(a[name]).all(),name
        np.testing.assert_array_equal(a["point_id"],original["point_id"])
        np.testing.assert_array_equal(a["point_id"],np.arange(r["input_points"]))
        observed=original["is_original_observation"]
        np.testing.assert_array_equal(a["observation_input_frame_index"],np.flatnonzero(observed))
        np.testing.assert_array_equal(a["acquisition_time_seconds"],original["acquisition_time_seconds"][observed])
        assert observed.sum()==64 and r["interpolated_frames_used_for_fitting"]==0
        good=a["eligible"]
        visible=original["visible"][:,observed]
        np.testing.assert_array_equal(good,(visible.mean(1)>=.9)&visible[:,0])
        np.testing.assert_array_equal(a["selected_point_id"],np.flatnonzero(good))
        np.testing.assert_array_equal(a["query_xy"],original["query_xy"])
        x=ka.design(a["acquisition_time_seconds"])
        np.testing.assert_array_equal(a["design_matrix"],x)
        points=original["tracks"][good][:,observed].astype(float)
        weights=original["confidence"][good][:,observed].astype(float)*visible[good]
        rotations=a["rigid_rotations"]
        translations=a["rigid_translations"]
        np.testing.assert_allclose(rotations@rotations.transpose(0,2,1),np.broadcast_to(np.eye(2),rotations.shape),atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rotations),1,atol=1e-12)
        aligned=np.einsum("nti,tji->ntj",points-translations[None],rotations)
        np.testing.assert_allclose(aligned[:,0],points[:,0],atol=1e-9)
        for frame,actual in [("raw",points),("relative",aligned)]:
            beta=a[frame+"_beta"]
            assert beta.shape==(r["eligible_points"],4,2)
            prediction=np.einsum("ta,nad->ntd",x,beta)
            rmse=np.sqrt(np.sum(weights*np.sum((actual-prediction)**2,axis=2),axis=1)/weights.sum(1))
            np.testing.assert_allclose(rmse,a[frame+"_rmse"],atol=1e-9)
            desc=ka.response_descriptors(dict(beta=beta,rmse=rmse),a["common_motion_axis"],float(a["phase_reference_radians"]))
            for name,value in desc.items():
                np.testing.assert_allclose(value,a[frame+"_"+name],atol=1e-9)
        for key,summary in [("hdbscan_label",r["hdbscan"]["relative"]),("hdbscan_raw_label",r["hdbscan"]["raw"]),
                            ("spectral_label",r["spectral"]["groups"])]:
            labels=a[key]
            assert labels.shape==(r["input_points"],)
            np.testing.assert_array_equal(labels[~good],-2)
            assert ka.label_summary(labels[good])==summary
        for key in ("hdbscan_membership","hdbscan_raw_membership","hdbscan_cycle_agreement","hdbscan_raw_cycle_agreement","spectral_cycle_agreement"):
            assert ((a[key]>=0)&(a[key]<=1)).all(),key
        with (root/"point_groups.csv").open(newline="") as handle:
            rows=list(csv.DictReader(handle))
        assert len(rows)==r["input_points"]
        for csv_key,array_key in [("point_id","point_id"),("hdbscan_relative","hdbscan_label"),
                                  ("hdbscan_raw","hdbscan_raw_label"),("spectral_exploratory","spectral_label"),
                                  ("geometry_control","geometry_only_label")]:
            np.testing.assert_array_equal(np.array([int(row[csv_key]) for row in rows]),a[array_key])
        assert len(a["spectral_edge_i"])==r["spectral"]["graph"]["undirected_edges"]
        assert (a["spectral_edge_i"]<a["spectral_edge_j"]).all()
        assert good[a["spectral_edge_i"]].all() and good[a["spectral_edge_j"]].all()
    rendered=json.loads((root/"rendering.json").read_text())
    info=dt.probe(r["source"])
    assert len(rendered["outputs"])==2
    for item in rendered["outputs"]:
        path=root/item["video"]
        assert item["source_sha256"]==r["source_sha256"] and item["tracks_sha256"]==r["tracks_sha256"]
        assert item["analysis_sha256"]==dt.sha256(root/"analysis.npz")
        assert item["sha256"]==dt.sha256(path)
        assert dt.probe(path)==info==item["metadata"]
        print(f"Verified {path}: exact frame count/rate, matching labels and trajectory source",flush=True)
    assert (root/"analysis_report.pdf").read_bytes().startswith(b"%PDF-")
    products=[root/"analysis.npz",root/"summary.json",root/"point_groups.csv",root/"analysis_report.pdf"]
    products+=sorted((root/"figures").glob("*.png"))
    report=dict(status="passed",input_hashes_unchanged=True,point_ids_and_csv_match=True,
                acquired_timestamps_only=True,rigid_transforms_and_fitted_statistics_verified=True,
                videos=rendered["outputs"],artifacts={str(path.relative_to(root)):dt.sha256(path) for path in products},
                interpretation="Numerical/file verification does not validate biological group identities")
    dt.atomic_json(root/"verification.json",report)
    print("All analysis integrity checks passed",flush=True)


if __name__=="__main__":
    main()
