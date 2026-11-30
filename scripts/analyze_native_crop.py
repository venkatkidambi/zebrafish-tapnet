"""Summarize native-crop controls without treating tracked points as replicates."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
_cache=Path(__file__).resolve().parents[1]/"build/cache"
os.environ.setdefault("MPLCONFIGDIR",str(_cache/"matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME",str(_cache))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dense_track as dt


def distribution(values):
    a=np.asarray(values).ravel()
    if not len(a):return dict(n=0,median=None,p95=None,maximum=None)
    if not np.isfinite(a).all():raise ValueError("Nonfinite values in reported distribution")
    q=np.percentile(a,[50,95,100])
    return dict(n=int(a.size),median=float(q[0]),p95=float(q[1]),maximum=float(q[2]))


def file_check(folder):
    record=json.loads((folder/"inference_verification.json").read_text())
    assert record["inputs_unchanged"] and record.get("complete",True)
    for name,digest in record["output_sha256"].items():assert dt.sha256(folder/name)==digest,name
    config=json.loads((folder/"run.json").read_text())
    for path,digest in config["input_sha256"].items():assert dt.sha256(Path(path))==digest,path
    return record


def summarize(root):
    prep=json.loads((root/"preparation.json").read_text())
    selection=dict(np.load(root/"selection.npz"));obs=selection["is_original_observation"]
    time=selection["acquisition_time_seconds"][obs];ids=selection["audit_index"]
    origin=np.array(prep["crop_xywh"][:2])
    im=dict(np.load(root/"image_check.npz"));good=im["good"].copy();good[:,0]=False
    image_record=json.loads((root/"image_check.json").read_text())
    assert dt.sha256(root/"image_check.npz")==image_record["output_sha256"]
    for path,digest in image_record["input_sha256"].items():assert dt.sha256(Path(path))==digest,path
    np.testing.assert_array_equal(im["selection_index"],ids)
    imotion=im["tracks"][0]-im["tracks"][0,:,:1]
    folders={"native512":root/"audit","native256":root/"native256/audit"}
    bases={};all_metrics={};rows=[];grid_rows=[];inputs={};check_count=0
    for variant,folder in folders.items():
        verification=file_check(folder);inputs[str(folder/"inference_verification.json")]=dt.sha256(folder/"inference_verification.json")
        b=dict(np.load(folder/"baseline.npz"));bases[variant]=b
        np.testing.assert_array_equal(b["selection_index"],ids)
        np.testing.assert_allclose(b["tracks_global"],b["tracks"]+origin,atol=1e-4,rtol=0)
        p=b["tracks"][:,obs];v=b["visible"][:,obs];q=b["query_xy"]
        distance=np.linalg.norm(p-q[:,None],axis=-1)
        disagreement=np.linalg.norm(p-p[:,:1]-imotion,axis=-1)
        metrics=dict(visibility_fraction=float(v.mean()),points_visible_90pct=int((v.mean(1)>=.9).sum()),
            visible_count=int(v.sum()),possible_count=int(v.size),
            excursions_over_150px_all=int((distance>150).sum()),excursions_over_150px_visible=int(((distance>150)&v).sum()),
            maximum_query_displacement_px=float(distance.max()),
            independent_displacement_all=distribution(disagreement[good]),
            independent_displacement_visible=distribution(disagreement[good&v]),
            input_hash_verified=True,controls={},shifts={},seconds=verification.get("cumulative_invocation_seconds",verification.get("seconds_this_invocation")))
        for path in sorted(folder.glob("*.npz")):
            a=dict(np.load(path));name=path.stem
            np.testing.assert_array_equal(a["point_id"],b["point_id"])
            np.testing.assert_array_equal(a["query_xy"],q)
            np.testing.assert_allclose(a["tracks"],a["model_tracks"]-a["shift_source_px"],atol=0,rtol=0)
            np.testing.assert_allclose(a["tracks_global"],a["tracks"]+origin,atol=1e-4,rtol=0)
            expected=dt.reliable(a["model_tracks"],a["confidence"],512,512,.5)&((a["tracks"]>=0)&(a["tracks"]<512)).all(-1)
            np.testing.assert_array_equal(a["visible"],expected);check_count+=5
            if name in ["frozen","synthetic"]:
                truth=q[:,None]+a["known_motion_px"][None]
                error=np.linalg.norm(a["tracks"]-truth,axis=-1)
                motion_error=np.linalg.norm(a["tracks"]-a["tracks"][:,:1]-a["known_motion_px"][None],axis=-1)
                metrics["controls"][name]=dict(position_all=distribution(error),displacement_all=distribution(motion_error),
                    position_visible=distribution(error[a["visible"]]),visibility_fraction=float(a["visible"].mean()))
                continue
            if name=="baseline":continue
            ap=a["tracks"][:,obs];av=a["visible"][:,obs];mutual=v&av
            d=np.linalg.norm(ap-p,axis=-1)
            metrics["shifts"][name]=dict(shift_xy_px=a["shift_source_px"].tolist(),all=distribution(d),
                mutual_visible=distribution(d[mutual]),mutual_visibility_fraction=float(mutual.mean()),
                all_over_5px_fraction=float((d>5).mean()),mutual_over_5px_count=int(((d>5)&mutual).sum()))
            for k,t in enumerate(time):
                ds=distribution(d[:,k]);vs=distribution(d[mutual[:,k],k])
                rows.append([variant,name,k,t,ds["median"],ds["p95"],vs["n"],vs["median"],vs["p95"]])
            for period in [8,16]:
                # Compare restored predictions on exactly the same visible support.
                for k,t in enumerate(time):
                    use=mutual[:,k]
                    if use.sum()<10:continue
                    z0=np.exp(2j*np.pi*p[use,k]/period).mean(0)
                    z1=np.exp(2j*np.pi*ap[use,k]/period).mean(0)
                    phase=np.angle(z1*np.conj(z0),deg=True)
                    grid_rows.append([variant,name,k,t,period,int(use.sum()),*np.abs(z0),*np.abs(z1),*phase])
        all_metrics[variant]=metrics
    # Identical support across candidates, and a paired comparison to production.
    common=good.copy()
    for b in bases.values():common &= b["visible"][:,obs]
    comparison={}
    for variant,b in bases.items():
        p=b["tracks"][:,obs];d=np.linalg.norm(p-p[:,:1]-imotion,axis=-1)
        comparison[variant]=distribution(d[common])
    legacy=np.load("output/tracking/0p5_hz/tracks.npz")
    legacy_id=selection["legacy_point_id"][ids];use=legacy_id>=0
    # Stored legacy IDs are IDs, not assumed row positions.
    mapping={int(pid):i for i,pid in enumerate(legacy["point_id"])}
    indices=np.array([mapping[int(pid)] for pid in legacy_id[use]])
    np.testing.assert_array_equal(legacy["query_xy"][indices],selection["query_xy_global"][ids[use]])
    old=legacy["tracks"][indices][:,obs];oldv=legacy["visible"][indices][:,obs]
    mask=common[use]&oldv
    legacy_comparison={"point_count":int(use.sum()),"matched_observation_count":int(mask.sum()),"variants":{}}
    for variant,p in [("production_fullframe",old),*[(key,b["tracks"][use][:,obs]) for key,b in bases.items()]]:
        d=np.linalg.norm(p-p[:,:1]-imotion[use],axis=-1)
        legacy_comparison["variants"][variant]=distribution(d[mask])
    summary=dict(crop_xywh=prep["crop_xywh"],pixel_um=prep["pixel_um"]["X"],audit_points=len(ids),acquired_times=len(time),
        interpolated_inputs=int(obs.size),time_span_seconds=float(time[-1]-time[0]),
        independent_accepted=int(good.sum()),independent_possible=int(good[:,1:].size),
        independent_fraction=float(good[:,1:].mean()),independent_point_count=int(good.any(1).sum()),
        independent_time_count=int(good.any(0).sum()),independent_method=image_record["method"],
        variants=all_metrics,matched_image_support=comparison,legacy_paired_image_support=legacy_comparison,
        coordinate_and_visibility_checks=check_count,
        notes=["All primary real-video distributions use only 64 acquired times, not the blended frames as extra observations.",
               "Shift disagreement is sensitivity to image origin, not error against biological ground truth.",
               "Excursions above 150px are a descriptive diagnostic, not a universally valid motion rejection rule.",
               "Template correspondence is independent of TAP predictions but is not material-point ground truth.",
               "Queries have a prior-tracking coverage/border guard; this is not an unbiased tissue-wide sample.",
               "Fullframe comparison changes field of view, pixel scale and compression together.",
               "Points, overlapping image windows and times are correlated; no p-values or biological confidence intervals are asserted."])
    dt.atomic_json(root/"summary.json",summary)
    def csv(path,header,data):
        import csv
        with path.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(header);w.writerows(data)
    csv(root/"shift_metrics_by_acquired_frame.csv",["variant","shift","frame","seconds","all_median_px","all_p95_px","mutual_visible_count","visible_median_px","visible_p95_px"],rows)
    csv(root/"grid_phase_by_acquired_frame.csv",["variant","shift","frame","seconds","period_px","mutual_visible_count","baseline_Rx","baseline_Ry","shifted_Rx","shifted_Ry","phase_change_x_degrees","phase_change_y_degrees"],grid_rows)
    plot(root,summary,bases,im,good,obs,time)
    paths=[root/"summary.json",root/"shift_metrics_by_acquired_frame.csv",root/"grid_phase_by_acquired_frame.csv",root/"native_crop_benchmark.png",root/"native_crop_benchmark.pdf"]
    dt.atomic_json(root/"analysis_verification.json",dict(input_sha256=inputs,script_sha256=dt.sha256(Path(__file__)),
        output_sha256={p.name:dt.sha256(p) for p in paths},coordinate_and_visibility_checks=check_count))
    print(f"Saved native-crop summaries; {check_count} coordinate/visibility checks passed.")


def plot(root,summary,bases,im,good,obs,time):
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
    colors={"native512":"#c66b2b","native256":"#2675ad"}
    ax=axes[0,0]
    for name,b in bases.items():ax.plot(time,b["visible"][:,obs].mean(0)*100,label=name,color=colors[name])
    ax.set(xlabel="Acquisition time (s)",ylabel="TAP-visible observations (%)",ylim=(0,102),title="Coverage on identical 256 queries");ax.legend()
    ax=axes[0,1]
    for name,b in bases.items():
        p=b["tracks"][:,obs];d=np.linalg.norm(p-p[:,:1]-(im["tracks"][0]-im["tracks"][0,:,:1]),axis=-1)
        a=np.sort(d[good]);ax.plot(a,np.arange(1,len(a)+1)/len(a),color=colors[name],label=name)
    ax.set(xlabel="Displacement disagreement (native px)",ylabel="Cumulative fraction",xlim=(0,10),ylim=(0,1.01),title="Independent image-supported observations")
    ax.text(.98,.1,"All predictions; plot clipped at 10px\nFull tails retained in summary.json",transform=ax.transAxes,ha="right",fontsize=8)
    ax=axes[0,2]
    for offset,(name,m) in zip([-.17,.17],summary["variants"].items()):
        vals=[m["controls"][key]["displacement_all"]["median"] for key in ["frozen","synthetic"]]
        high=[m["controls"][key]["displacement_all"]["p95"] for key in ["frozen","synthetic"]]
        ax.bar(np.arange(2)+offset,vals,.34,color=colors[name],label=name)
        ax.errorbar(np.arange(2)+offset,vals,yerr=[np.zeros(2),np.array(high)-vals],fmt="none",color="black",capsize=3)
    ax.set(xticks=[0,1],xticklabels=["Stationary","Known translation"],ylabel="Displacement error (native px)",title="Controls: median to 95th percentile")
    for ax,name in zip(axes[1,:2],bases):
        m=summary["variants"][name];names=list(m["shifts"]);x=np.arange(len(names))
        for offset,key,col in [(-.16,"all","#ba6d50"),(.16,"mutual_visible","#4b8a76")]:
            vals=[m["shifts"][n][key]["median"] for n in names];high=[m["shifts"][n][key]["p95"] for n in names]
            ax.errorbar(x+offset,vals,yerr=[np.zeros(len(x)),np.array(high)-vals],fmt="o",label=key.replace("_"," "),color=col,capsize=3)
        ax.set(xticks=x,xticklabels=names,ylabel="Restored-position disagreement (px)",title=name+": origin-shift controls",yscale="log")
        ax.tick_params(axis="x",rotation=35);ax.legend(fontsize=8)
    ax=axes[1,2];q=bases["native256"]["query_xy"]
    sc=ax.scatter(q[:,0],q[:,1],c=good[:,1:].mean(1),s=24,cmap="viridis",vmin=0,vmax=1)
    ax.set(xlim=(0,512),ylim=(512,0),aspect="equal",xlabel="Crop x (native px)",ylabel="Crop y (native px)",title="Independent image-check coverage")
    fig.colorbar(sc,ax=ax,label="Fraction of 63 noninitial times")
    fig.suptitle("0.5 Hz native 512 × 512 crop — tracking validation, not biological segmentation")
    fig.savefig(root/"native_crop_benchmark.png",dpi=180);fig.savefig(root/"native_crop_benchmark.pdf");plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_marked"))
    summarize(p.parse_args().root)
