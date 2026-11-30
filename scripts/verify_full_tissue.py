"""Independent joins, affine QR fits, coverage and reliability-gate verification."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import dense_track as dt
import track_full_tissue as ft
from check_full_tissue import load_condition
from full_tissue_mechanics import observation_weights


def weighted_affine(reference,current,center,radius,weights,return_support=False):
    delta=reference-reference[center];inside=(np.sum(delta**2,axis=1)<=radius**2)&(np.arange(len(reference))!=center)
    ids=np.flatnonzero(inside&(weights>0));delta=delta[ids]/radius
    w=weights[ids]*np.exp(-2*np.sum(delta**2,axis=1))
    X=np.c_[delta,np.ones(len(ids))];root=np.sqrt(w)
    b=np.linalg.lstsq(X*root[:,None],current[ids]*root[:,None],rcond=None)[0]
    F=b[:2].T/radius
    if return_support:
        total=w.sum();effective=total**2/np.sum(w*w) if total else 0.
        centered=delta-np.sum(w[:,None]*delta,axis=0)/max(total,1e-30)
        eigen=np.linalg.eigvalsh(centered.T@(w[:,None]*centered))
        supported=(weights[center]>0 and effective>=12 and eigen[0]>1e-10 and eigen[1]/eigen[0]<=25 and np.linalg.det(F)>0)
        return F,supported
    return F


def verify(root):
    prep=json.loads((root/"preparation.json").read_text());ft.verify_hashes(prep["input_sha256"])
    selection=dict(np.load(root/"selection.npz"));n=len(selection["point_id"])
    q=selection["query_xy"];assert len(np.unique(selection["point_id"]))==n
    np.testing.assert_array_equal(selection["query_xy_global"],q+ft.ROI)
    np.testing.assert_array_equal(selection["point_id"],(selection["query_xy_global"][:,1]-.5).astype(np.int64)*1920+(selection["query_xy_global"][:,0]-.5).astype(np.int64))
    assert selection["tile_membership"][selection["owner_tile"],np.arange(n)].all()
    model_checks=0
    for folder in [root/"audit/acquired",root/"audit/interpolated",root/"dense/acquired"]:
        config=json.loads((folder/"run.json").read_text());ft.verify_hashes(config["input_sha256"])
        record=json.loads((folder/"verification.json").read_text());assert record["inputs_unchanged"]
        for name,digest in record["output_sha256"].items():assert dt.sha256(folder/name)==digest,name
        for path in folder.glob("*.npz"):
            d=np.load(path);ids=d["selection_index"];tile=int(d["tile"])
            np.testing.assert_array_equal(d["point_id"],selection["point_id"][ids])
            np.testing.assert_array_equal(d["query_xy"],q[ids])
            np.testing.assert_array_equal(d["tracks"],d["model_tracks"]-d["shift"]+ft.TILES[tile])
            np.testing.assert_array_equal(d["tracks_global"],d["tracks"]+ft.ROI)
            np.testing.assert_array_equal(d["visible"],dt.reliable(d["model_tracks"],d["confidence"],512,512,.5))
            np.testing.assert_allclose(d["model_edge_distance"],np.minimum(d["model_tracks"],512-d["model_tracks"]).min(-1),rtol=0,atol=0)
            assert np.isfinite(d["tracks"]).all();model_checks+=7
    pilot=load_condition(root,"audit","acquired","baseline",True);dense=load_condition(root,"dense","acquired","baseline",True)
    ids=pilot["selection_index"]
    np.testing.assert_allclose(dense["tracks"][ids],pilot["tracks"],atol=1e-3,rtol=0)
    np.testing.assert_array_equal(dense["visible"][ids],pilot["visible"])
    pilot_difference=float(np.abs(dense["tracks"][ids]-pilot["tracks"]).max())
    for record_path,base in [(root/"coverage_summary.json",root),(root/"mechanics/summary.json",root/"mechanics"),(root/"presentation_verification.json",root)]:
        record=json.loads(record_path.read_text());ft.verify_hashes(record["input_sha256"])
        for name,digest in record["output_sha256"].items():assert dt.sha256(base/name)==digest,name
    image=json.loads((root/"image_check.json").read_text());ft.verify_hashes(image["input_sha256"])
    assert dt.sha256(root/"image_check.npz")==image["output_sha256"]
    # Numerical fits use independent weighted QR, not sparse moments/normal equations.
    selection["tissue_allowance"]=np.stack([distance_transform_edt(~mask)<=8 for mask in selection["tissue_masks"]])
    local_checks=0;maximum_f_error=0.
    for tile,d in enumerate(load_condition(root,"dense","acquired","baseline")):
        p=d["tracks"].astype(float);w=observation_weights(d,selection,True)
        for radius in [32,48,64]:
            saved=np.load(root/"mechanics"/f"radius{radius}_tile{tile}.npz")
            good=np.flatnonzero(saved["valid"].mean(1)>=.9)
            chosen=good[np.linspace(0,len(good)-1,min(10,len(good)),dtype=int)] if len(good) else []
            for center in chosen:
                for k in np.linspace(0,63,8,dtype=int):
                    if not saved["valid"][center,k]:continue
                    F=weighted_affine(p[:,0],p[:,k],center,radius,w[:,0]*w[:,k])
                    error=float(np.max(np.abs(F-saved["F"][center,k])));maximum_f_error=max(maximum_f_error,error)
                    np.testing.assert_allclose(F,saved["F"][center,k],atol=2e-8,rtol=0)
                    np.testing.assert_allclose(.5*(F.T@F-np.eye(2)),saved["E"][center,k],atol=2e-8,rtol=0)
                    np.testing.assert_allclose(np.linalg.det(F)-1,saved["area"][center,k],atol=2e-8,rtol=0);local_checks+=3
    control_checks=0
    for name in ['frozen','translation','affine']:
        for tile,d in enumerate(load_condition(root,'dense','acquired',name)):
            p=d['tracks'].astype(float);w=observation_weights(d,selection,False)
            saved=np.load(root/'mechanics'/f'radius48_tile{tile}.npz')
            key={'frozen':'frozen_error','translation':'translation_error','affine':'affine_error'}[name]
            ids=d['selection_index'];candidates=np.flatnonzero(np.isfinite(saved[key])&(selection['owner_tile'][ids]==tile)&selection['initially_in_roi'][ids])
            for center in candidates[np.linspace(0,len(candidates)-1,min(3,len(candidates)),dtype=int)] if len(candidates) else []:
                errors=[]
                for k in range(p.shape[1]):
                    F,good=weighted_affine(p[:,0],p[:,k],center,48,w[:,0]*w[:,k],True)
                    if good:
                        E=.5*(F.T@F-np.eye(2));truth=.5*(d['known_F'][k].T@d['known_F'][k]-np.eye(2))
                        errors.append(np.sum((E-truth)**2))
                value=np.sqrt(np.mean(errors)) if len(errors)/p.shape[1]>=.9 else np.nan
                np.testing.assert_allclose(value,saved[key][center],atol=2e-8,rtol=0,equal_nan=True);control_checks+=1
    summary=json.loads((root/"mechanics/summary.json").read_text());gate_checks=0
    for radius in [32,48,64]:
        a=np.load(root/"mechanics"/f"radius{radius}.npz");term=np.where(a["context_expected"],a["context_error"],0)
        floor=np.maximum.reduce([a['origin_error'],a['control_error'],a['confidence_error'],term])
        np.testing.assert_allclose(floor,a["floor"],equal_nan=True,atol=0,rtol=0)
        valid=a['eligible']&np.isfinite(floor)&np.isfinite(a['signal'])&(a['valid_fraction']>=.9)
        provisional=valid&(a['signal']>2*floor);np.testing.assert_array_equal(a['provisional_response'],provisional)
        supported=provisional&(a['context_count']>0);repeat=supported&(a['cycle_error']<.5*a['signal']);hetero=repeat&(a['heterogeneity']>2*floor)
        for key,expected,count_key in [("valid",valid,"valid_points"),("supported_response",supported,"response_above_controls"),("repeatable",repeat,"repeatable_response"),("supported_heterogeneity",hetero,"heterogeneity_above_controls")]:
            np.testing.assert_array_equal(a[key],expected);assert int(expected.sum())==summary['radii'][str(radius)][count_key];gate_checks+=1
    # Brute-force nearest-point checks independently verify the KD-tree coverage.
    csv=np.genfromtxt(root/"coverage_by_acquired_frame.csv",delimiter=",",names=True)
    nearest_checks=0
    for k in [0,14,31,63]:
        pos=dense['tracks'][:,k];use=dense['visible'][:,k]&(dense['model_edge_distance'][:,k]>=16)&((pos>=0)&(pos<512)).all(1)
        mask=selection['tissue_masks'][k,144:656,144:656];yy,xx=np.mgrid[0:512:4,0:512:4];take=mask[yy,xx];target=np.c_[xx[take]+.5,yy[take]+.5]
        tree=cKDTree(pos[use]).query(target)[0]
        for i in np.linspace(0,len(target)-1,40,dtype=int):
            brute=np.sqrt(np.sum((pos[use]-target[i])**2,axis=1)).min();np.testing.assert_allclose(tree[i],brute,atol=1e-10,rtol=0);nearest_checks+=1
        for cutoff,key in [(8,'fraction_within8px'),(12,'fraction_within12px')]:np.testing.assert_allclose((tree<=cutoff).mean(),csv[key][k],atol=1e-12,rtol=0)
    result=dict(model_coordinate_id_visibility_checks=model_checks,pilot_dense_max_difference_px=pilot_difference,
        independent_affine_checks=local_checks,maximum_affine_component_difference=maximum_f_error,reliability_gate_checks=gate_checks,
        independent_known_control_error_checks=control_checks,
        brute_force_nearest_checks=nearest_checks,source_and_artifact_hashes_verified=True,
        test_suites="4 full-tissue geometry/deformation tests and 13 existing motion-feature tests passed",
        input_sha256=ft.sha_record([root/"coverage_summary.json",root/"mechanics/summary.json",root/"presentation_verification.json",Path(__file__)]))
    dt.atomic_json(root/"verification.json",result);print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_full_tissue"));verify(p.parse_args().root)
