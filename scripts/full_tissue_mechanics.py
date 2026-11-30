"""Multiscale 2D deformation and control-derived reliability on full-tissue tracks.

Local affine fits have free translation. Each fit stays within one native
tracking window; alternate windows test context sensitivity at overlapping IDs.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import time
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS","4")
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import dense_track as dt
import motion_features as mf
import track_full_tissue as ft
from check_full_tissue import load_condition,dist

RADII=(32,48,64)
REAL=("baseline","plus8","minus8")
CONTROLS=("frozen","translation","affine")


def tensor_pack(e):return np.stack([e[...,0,0],e[...,1,1],np.sqrt(2)*e[...,0,1]],axis=-1)


def coefficient_distance(a,b):return np.sqrt(np.sum((a-b)**2,axis=(-2,-1))/2)


def observation_weights(d,selection,real):
    # Heuristic confidence only gates observations; it is not inverse variance.
    use=d["visible"]&(d["model_edge_distance"]>=16)
    use &= selection["reference_tissue"][d["selection_index"],None]
    if real:
        p=d["tracks"]+144;pix=np.floor(p).astype(int)
        inside=((pix>=0)&(pix<800)).all(-1)
        # Broad boundary allowance accommodates outline uncertainty, not occlusion.
        for k,allowance in enumerate(selection["tissue_allowance"]):
            x,y=pix[:,k].T;ii=np.flatnonzero(inside[:,k]);ok=np.zeros(len(p),bool)
            ok[ii]=allowance[y[ii],x[ii]];use[:,k]&=ok
    return use.astype(float)


def global_deformation(tracks):
    """Unweighted constant-cohort affine fit, with rotation-objective Green strain."""
    p=np.asarray(tracks,float);design=np.c_[p[:,0],np.ones(len(p))]
    if len(p)<12 or np.linalg.cond(design-design.mean(0)+np.array([0,0,1]))>1e6:
        raise ValueError("Global deformation lacks geometric support")
    coefficients=np.linalg.lstsq(design,p.reshape(len(p),-1),rcond=None)[0].reshape(3,p.shape[1],2)
    f=coefficients[:2].transpose(1,2,0)
    return dict(F=f,E=.5*(f.transpose(0,2,1)@f-np.eye(2)),area=np.linalg.det(f)-1)


def analyze(root,sampling,recompute=False):
    start=time.monotonic();threadpool_limits(4)
    if sampling!="acquired":raise ValueError("This mechanics implementation requires acquired-input production tracks")
    destination=root/"mechanics";destination.mkdir(exist_ok=True)
    if (destination/"summary.json").exists() and not recompute:raise FileExistsError("Mechanics results already exist; explicit --recompute is required to revise derived analysis")
    selection=dict(np.load(root/"selection.npz"));times=selection["times"];n=len(selection["point_id"])
    from scipy.ndimage import distance_transform_edt
    selection["tissue_allowance"]=np.stack([distance_transform_edt(~m)<=8 for m in selection["tissue_masks"]])
    folder=root/"dense"/sampling;record=json.loads((folder/"verification.json").read_text())
    assert record["inputs_unchanged"]
    ft.verify_hashes(json.loads((folder/"run.json").read_text())["input_sha256"])
    for name,digest in record["output_sha256"].items():assert dt.sha256(folder/name)==digest,name
    data={name:load_condition(root,"dense",sampling,name) for name in [*REAL,*CONTROLS]}
    weights={}
    for name in data:
        weights[name]=[observation_weights(d,selection,name in REAL) for d in data[name]]
    canonical={name:load_condition(root,"dense",sampling,name,True) for name in REAL}
    for d in canonical.values():np.testing.assert_array_equal(d["selection_index"],np.arange(n))
    displayed=canonical["baseline"]["visible"]&(canonical["baseline"]["model_edge_distance"]>=16)&((canonical["baseline"]["tracks"]>=0)&(canonical["baseline"]["tracks"]<512)).all(-1)
    ever_in_roi=displayed.any(1)
    tracking_controls={}
    for name in [*REAL[1:],*CONTROLS]:
        errors=[];qualified=[];fractions=[]
        for tile,d in enumerate(data[name]):
            ids=d["selection_index"];take=(selection["owner_tile"][ids]==tile)&ever_in_roi[ids]&selection["reference_tissue"][ids]
            target=data["baseline"][tile]["tracks"] if name in REAL else d["truth"]
            error=np.linalg.norm(d["tracks"]-target,axis=-1)[take]
            good=(d["visible"]&(d["model_edge_distance"]>=16))[take]
            if name in REAL:good &= (data["baseline"][tile]["visible"]&(data["baseline"][tile]["model_edge_distance"]>=16))[take]
            errors.extend(error.ravel());qualified.extend(error[good]);fractions.extend(good.ravel())
        tracking_controls[name]=dict(all_position_error_or_disagreement=dist(errors),qualified_position_error_or_disagreement=dist(qualified),qualified_fraction=float(np.mean(fractions)))
    common=selection["initially_in_roi"]&selection["reference_tissue"]
    for name in REAL:
        w=np.zeros((n,64),bool)
        for tile,d in enumerate(data[name]):
            ids=d["selection_index"];own=selection["owner_tile"][ids]==tile;w[ids[own]]=weights[name][tile][own]>0
        common &= w.all(1)
    globals={name:global_deformation(canonical[name]["tracks"][common]) for name in REAL}
    global_beta={name:np.linalg.lstsq(mf.basis(times),tensor_pack(g["E"]),rcond=None)[0] for name,g in globals.items()}
    global_area_beta={name:np.linalg.lstsq(mf.basis(times),g["area"],rcond=None)[0] for name,g in globals.items()}
    global_summary=dict(cohort_points=int(common.sum()),baseline_max_area_increase=float(globals["baseline"]["area"].max()),
        baseline_min_area_change=float(globals["baseline"]["area"].min()),area_oscillation_amplitude=float(np.linalg.norm(global_area_beta["baseline"][2:])),
        maximum_origin_area_disagreement=float(max(np.abs(globals[name]["area"]-globals["baseline"]["area"]).max() for name in REAL[1:])),
        strain_harmonic_rms=float(np.linalg.norm(global_beta["baseline"][2:])/np.sqrt(2)),
        note="Fixed identical always-qualified cohort across three real origin conditions. Area is a projected affine patch estimate relative to frame zero; no unloaded reference, stress, volume, or modulus is inferred.")
    dt.atomic_npz(destination/"global.npz",selection_index=np.flatnonzero(common),times=times,
        **{name+"_"+key:value for name,g in globals.items() for key,value in g.items()},
        **{name+"_strain_beta":beta for name,beta in global_beta.items()})
    summaries={};all_results={};inputs=[root/"preparation.json",root/"selection.npz",folder/"verification.json",Path(__file__),Path(mf.__file__)]
    for radius in RADII:
        tile_results=[]
        for tile in range(4):
            base=data["baseline"][tile];ids=base["selection_index"]
            local_results={};descriptors={};control_error={};control_area_error={}
            for name in [*REAL,*CONTROLS]:
                d=data[name][tile];np.testing.assert_array_equal(d["selection_index"],ids)
                points=d["tracks"].astype(float);w=weights[name][tile]
                mats=mf.operators(points[:,0],radius)
                local=mf.local_deformation(points,w,mats,radius,free_translation=True)
                packed=tensor_pack(local["E"]);valid=local["valid"]
                if name in REAL:
                    desc=mf.local_descriptors(local,w,times);descriptors[name]=desc
                    if name=="baseline":local_results[name]=local
                else:
                    truth=.5*(d["known_F"].transpose(0,2,1)@d["known_F"]-np.eye(2))
                    delta=packed-tensor_pack(truth)[None]
                    error=np.sqrt(np.nansum(np.sum(delta**2,axis=-1)*valid,axis=1)/np.maximum(valid.sum(1),1))
                    error[valid.mean(1)<.9]=np.nan
                    control_error[name]=error
                    area_delta=local["area"]-(np.linalg.det(d["known_F"])-1)[None]
                    area_error=np.sqrt(np.nansum(area_delta**2*valid,axis=1)/np.maximum(valid.sum(1),1))
                    area_error[valid.mean(1)<.9]=np.nan;control_area_error[name]=area_error
                del mats
            desc=descriptors["baseline"];beta=desc["strain_beta"];signal=desc["strain_rms"]
            origin=np.maximum.reduce([coefficient_distance(beta[:,2:],descriptors[name]["strain_beta"][:,2:]) for name in REAL[1:]])
            control=np.maximum.reduce(list(control_error.values()))
            area_origin=np.maximum.reduce([np.linalg.norm(desc["area_beta"][:,2:,0]-descriptors[name]["area_beta"][:,2:,0],axis=1) for name in REAL[1:]])
            area_control=np.sqrt(2)*np.maximum.reduce(list(control_area_error.values()))
            local=local_results["baseline"];packed=tensor_pack(local["E"]);w=weights["baseline"][tile]*local["valid"]
            omitted=[]
            for cycle in range(4):
                wc=w.copy();wc[:,(times>=2*cycle)&(times<2*(cycle+1))]=0
                other,_=mf.regress(packed,wc,mf.basis(times))
                omitted.append(coefficient_distance(beta[:,2:],other[:,2:]))
            cycle_error=np.maximum.reduce(omitted)
            high_w=w*(base["confidence"]>=.8)
            high_mats=mf.operators(base["tracks"][:,0].astype(float),radius)
            high=mf.local_deformation(base["tracks"].astype(float),high_w,high_mats,radius,free_translation=True)
            high_w[high["valid"].mean(1)<.9]=0
            high_beta,_=mf.regress(tensor_pack(high["E"]),high_w*high["valid"],mf.basis(times))
            high_area_beta,_=mf.regress(high["area"][...,None],high_w*high["valid"],mf.basis(times))
            confidence_error=coefficient_distance(beta[:,2:],high_beta[:,2:])
            area_confidence=np.linalg.norm(desc["area_beta"][:,2:,0]-high_area_beta[:,2:,0],axis=1)
            result=dict(selection_index=ids,signal=signal,origin_error=origin,control_error=control,
                frozen_error=control_error["frozen"],translation_error=control_error["translation"],affine_error=control_error["affine"],
                cycle_error=cycle_error,confidence_error=confidence_error,valid_fraction=local["valid"].mean(1),
                strain_beta=beta,area_beta=desc["area_beta"],area_amplitude=desc["areal_amplitude"],
                area_origin_error=area_origin,area_control_error=area_control,area_confidence_error=area_confidence,
                rotation_amplitude_deg=desc["rotation_amplitude_deg"],extension=desc["extension"],compression=desc["compression"],
                extension_axis_deg=desc["extension_axis_deg"],
                nonaffine_rms_px=desc["nonaffine_rms_px"],F=local["F"],E=local["E"],area=local["area"],valid=local["valid"],
                effective_neighbors=local["effective_neighbors"],condition=local["condition"])
            tile_results.append(result)
            dt.atomic_npz(destination/f"radius{radius}_tile{tile}.npz",**result)
            print(f"Mechanics radius {radius}px tile{tile} done; {time.monotonic()-start:.1f}s",flush=True)
        # Canonical field, with each local fit entirely inside its owner's model window.
        keys=[k for k in tile_results[0] if k not in ["selection_index","F","E","area","valid","effective_neighbors","condition"]]
        joined={k:np.full((n,*tile_results[0][k].shape[1:]),np.nan) for k in keys}
        for tile,result in enumerate(tile_results):
            ids=result["selection_index"];take=selection["owner_tile"][ids]==tile
            for key in keys:joined[key][ids[take]]=result[key][take]
        context_error=np.zeros(n);context_count=np.zeros(n,int);area_context_error=np.zeros(n)
        for tile,result in enumerate(tile_results):
            ids=result["selection_index"];alternate=selection["owner_tile"][ids]!=tile
            difference=coefficient_distance(joined["strain_beta"][ids,2:],result["strain_beta"][:,2:])
            ok=alternate&np.isfinite(difference)
            context_error[ids[ok]]=np.maximum(context_error[ids[ok]],difference[ok]);context_count[ids[ok]]+=1
            area_difference=np.linalg.norm(joined["area_beta"][ids,2:,0]-result["area_beta"][:,2:,0],axis=1)
            area_context_error[ids[ok]]=np.maximum(area_context_error[ids[ok]],area_difference[ok])
        expected_overlap=selection["tile_membership"].sum(0)>1
        # At a seam, lack of a usable alternate fit is a failed check. Elsewhere
        # origin controls remain available, but no large tile-context test exists.
        context_error[context_count==0]=np.nan
        area_context_error[context_count==0]=np.nan
        context_term=np.where(~expected_overlap,0,context_error)
        floor=np.maximum.reduce([joined["origin_error"],joined["control_error"],joined["confidence_error"],context_term])
        eligible=ever_in_roi&selection["reference_tissue"]
        valid=eligible&np.isfinite(floor)&np.isfinite(joined["signal"])&(joined["valid_fraction"]>=.9)
        provisional=valid&(joined["signal"]>2*floor)
        # No alternate-window result is absence of validation, not a passed test.
        # Preserve provisional estimates but reserve supported claims for points
        # with the complete independent window-context check.
        supported=provisional&(context_count>0)
        repeatable=supported&(joined["cycle_error"]<.5*joined["signal"])
        heterogeneous=coefficient_distance(joined["strain_beta"][:,2:],global_beta["baseline"][None,2:])
        hetero_supported=repeatable&(heterogeneous>2*floor)
        area_floor=np.maximum.reduce([joined["area_origin_error"],joined["area_control_error"],joined["area_confidence_error"],np.where(~expected_overlap,0,area_context_error)])
        area_phase=np.degrees(np.arctan2(joined["area_beta"][:,3,0],joined["area_beta"][:,2,0]))
        global_phase=np.degrees(np.arctan2(global_area_beta["baseline"][3],global_area_beta["baseline"][2]))
        relative_phase=(area_phase-global_phase+180)%360-180
        phase_qualified=valid&(context_count>0)&np.isfinite(area_floor)&(joined["area_amplitude"]>2*area_floor)
        relative_phase[~phase_qualified]=np.nan
        joined.update(context_error=context_error,context_count=context_count,context_expected=expected_overlap,floor=floor,eligible=eligible,
            ever_in_roi=ever_in_roi,display_fraction=displayed.mean(1),
            area_context_error=area_context_error,area_floor=area_floor,area_phase_relative_to_global_deg=relative_phase,area_phase_qualified=phase_qualified,
            valid=valid,provisional_response=provisional,supported_response=supported,repeatable=repeatable,heterogeneity=heterogeneous,supported_heterogeneity=hetero_supported)
        dt.atomic_npz(destination/f"radius{radius}.npz",**joined);all_results[radius]=joined
        summaries[str(radius)]=dict(radius_px=radius,diameter_um=2*radius*json.loads((root/"preparation.json").read_text())["pixel_um"],
            eligible_points=int(eligible.sum()),valid_points=int(valid.sum()),response_above_controls=int(supported.sum()),
            eligible_initial_roi=int((eligible&selection["initially_in_roi"]).sum()),eligible_entering_roi=int((eligible&~selection["initially_in_roi"]).sum()),
            repeatable_response=int(repeatable.sum()),heterogeneity_above_controls=int(hetero_supported.sum()),
            eligible_with_context_check=int((eligible&(context_count>0)).sum()),
            provisional_above_available_controls=int(provisional.sum()),qualified_with_context_check=int((valid&(context_count>0)).sum()),
            area_phase_qualified_points=int(phase_qualified.sum()),
            strain_harmonic_rms=dist(joined["signal"][valid]),sensitivity_floor=dist(floor[valid]),
            area_amplitude=dist(joined["area_amplitude"][valid]),control_error=dist(joined["control_error"][eligible]),
            origin_error=dist(joined["origin_error"][eligible]),context_error=dist(context_error[eligible]),cycle_error=dist(joined["cycle_error"][valid]))
    # Cross-scale agreement is descriptive; windows measure different spatial averages.
    cross={}
    for radius in [32,64]:
        a,b=all_results[48],all_results[radius];ok=a["valid"]&b["valid"]
        diff=coefficient_distance(a["strain_beta"][:,2:],b["strain_beta"][:,2:])
        cross[str(radius)]=dict(common_valid=int(ok.sum()),coefficient_disagreement=dist(diff[ok]),
            common_supported=int((a["supported_response"]&b["supported_response"]).sum()),
            response_magnitude_correlation=float(np.corrcoef(a["signal"][ok],b["signal"][ok])[0,1]) if ok.sum()>2 and np.std(a["signal"][ok])>0 and np.std(b["signal"][ok])>0 else None)
    with (destination/"point_mechanics.csv").open("w",newline="") as f:
        writer=csv.writer(f);columns=["signal","floor","origin_error","control_error","context_error","context_count","context_expected","confidence_error","cycle_error","area_amplitude","area_floor","area_phase_relative_to_global_deg","area_phase_qualified","rotation_amplitude_deg","extension","compression","extension_axis_deg","nonaffine_rms_px","valid_fraction","valid","provisional_response","supported_response","repeatable","heterogeneity","supported_heterogeneity"]
        writer.writerow(["point_id","source_x_px","source_y_px","owner_tile","initially_in_roi","display_fraction","radius_px",*columns])
        for radius,result in all_results.items():
            for i in np.flatnonzero(result["eligible"]):writer.writerow([int(selection["point_id"][i]),*selection["query_xy_global"][i],int(selection["owner_tile"][i]),bool(selection["initially_in_roi"][i]),float(result["display_fraction"][i]),radius,*[result[k][i].item() for k in columns]])
    outputs=[destination/"global.npz",destination/"point_mechanics.csv",*sorted(destination.glob("radius*.npz"))]
    summary=dict(global_deformation=global_summary,radii=summaries,cross_scale=cross,tracking_controls=tracking_controls,seconds=time.monotonic()-start,
        primary_radius_px=48,input_sha256=ft.sha_record(inputs),output_sha256={p.name:dt.sha256(p) for p in outputs},
        cohort="Local estimates include every reference-tissue seed displayed at any acquired time, including entering tissue. The global affine reference uses a constant initially-in-ROI cohort qualified in all real origin conditions. Tracking context includes motion outside the display field; cropping the view does not truncate those trajectories.",
        method="Weighted local affine regression with free translation; initial tracked positions define Lagrangian neighborhoods. Sparse Gaussian neighbor operators, effective neighbors>=12, condition<=25, positive Jacobian, >=90% valid acquired times. Green strain E=(F^T F-I)/2, projected area det(F)-1, separate polar rotation. Harmonic fits at 0.5Hz plus intercept and drift use actual acquisition times and robust radial IRLS. Each neighborhood stays in one tracking tile. Confidence is a gate, not precision.",
        reliability="Sensitivity floor=max(origin-shift harmonic coefficient differences, stationary/translation/known-affine tensor RMS errors, duplicate-tile coefficient differences, confidence>=0.8 coefficient differences). Signal must exceed twice this floor AND have an independent alternate-window context comparison for a supported claim. Estimates lacking that comparison remain provisional even if they exceed all available controls. This is a conservative operational criterion, not a statistical confidence bound. Omit each of four full 2s intervals to assess repeatability. Local heterogeneity is deviation from the whole-ROI harmonic affine tensor, additionally required to exceed twice the floor and pass repeatability. No p-values or independent biological replicates are asserted.",
        area_phase="Phase is atan2(sine,cosine), with y=A*cos(omega*t-phase). Reported values are wrapped local-minus-global projected-area phase, not actuator-force lag. Phase is hidden unless local area amplitude exceeds twice its own origin/context/confidence amplitude-sensitivity floor and sqrt(2) times the control area RMS errors. Global phase is a fitted image-response reference, not independently synchronized forcing.",
        limits="2D image deformation only. No stress, stiffness, viscosity or force coupling; no camera-force synchronization or calibration extrapolation issue is resolved. No biological cell identities. Known affine controls are independently warped around each tile center and are evaluated within tiles, never merged into a fictitious globally deformed control.")
    dt.atomic_json(destination/"summary.json",summary);print(json.dumps({"seconds":summary["seconds"],"global":global_summary,"radii":summaries},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_full_tissue"));p.add_argument("--sampling",default="acquired");p.add_argument("--recompute",action="store_true")
    a=p.parse_args();analyze(a.root,a.sampling,a.recompute)
