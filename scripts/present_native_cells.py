"""Acquired-frame cell/track overlay, scientific figures and exact-method report."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
os.environ.setdefault("MPLCONFIGDIR","/tmp/zebrafish-matplotlib-cache")
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from skimage.segmentation import find_boundaries
import native_cell_images as ni
import analyze_native_cells as nc
import cell_correspondence as cc
import dense_track as dt
import track_full_tissue as ft
from check_full_tissue import load_condition


def palette(n):
    hsv=np.zeros((n,1,3),np.uint8)
    hsv[:,0,0]=(np.arange(n)*67)%180;hsv[:,0,1]=170;hsv[:,0,2]=255
    colors=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)[:,0];colors[0]=[125,125,125]
    return colors


def save(fig,out,name):
    fig.savefig(out/f"{name}.png",dpi=170);fig.savefig(out/f"{name}.pdf");plt.close(fig)


def render(root,out,z,quality):
    times=z["times"];d=load_condition(root,"dense","acquired","baseline",True)
    valid=d["visible"]&(d["model_edge_distance"]>=16)
    colors=palette(int(z["initial_cell_id"].max())+1);point_colors=colors[z["initial_cell_id"]]
    cap=cv2.VideoCapture(str(root/"context/0p5_hz.mkv"));fps=63/(times[-1]-times[0])
    destination=out/"cell_track_overlay.mp4";temp=out/"cell_track_overlay.partial.mp4"
    encoder=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1024x608",
        "-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-preset","fast","-crf","16","-threads","4",
        "-pix_fmt","yuv420p","-movflags","+faststart",str(temp)],stdin=subprocess.PIPE)
    frames={}
    try:
        for k in range(379):
            ok,frame=cap.read();assert ok
            if k%6:continue
            t=k//6;crop=frame[144:656,144:656].copy();seg=nc.qualify(nc.load_seg(out,t),quality[t])
            lab=seg["cells"][144:656,144:656]
            border=find_boundaries(lab,mode="inner") & seg["good"][lab]
            left=crop.copy();left[border]=(255,255,255)
            right=left.copy();xy=d["tracks"][:,t];visible=valid[:,t]&((xy>=0)&(xy<512)).all(1)
            # All currently visible points are retained; cohort colors never change.
            dt.draw_points(right,xy,visible,point_colors,1)
            dt.draw_points(right,xy,visible&(z["initial_cell_id"]>0),point_colors,2)
            for local in np.flatnonzero(seg["good"] & (seg["reference_id"]>0)):
                ref=int(seg["reference_id"][local]);yy,xx=np.nonzero(lab==local)
                if len(xx)<100:continue
                at=(int(xx.mean()),int(yy.mean()))
                cv2.putText(left,str(ref),at,cv2.FONT_HERSHEY_SIMPLEX,.29,(0,0,0),2,cv2.LINE_AA)
                cv2.putText(left,str(ref),at,cv2.FONT_HERSHEY_SIMPLEX,.29,tuple(map(int,colors[ref])) if ref<len(colors) else (255,255,255),1,cv2.LINE_AA)
            canvas=np.zeros((608,1024,3),np.uint8);canvas[:512,:512]=left;canvas[:512,512:]=right
            state=z["status_baseline"][:,t];ev=(state==4)|(state==5)
            fraction=(state==4).sum()/ev.sum() if ev.any() else np.nan
            lines=[f"0.5 Hz | acquired frame {t}/63 | time {times[t]:.3f} s | single optical section",
                "LEFT: accepted membrane outlines; numbers = independently confirmed reference cell IDs",
                "RIGHT: TAP points keep their INITIAL cell color; gray = outside the initial accepted-cell cohort",
                f"Identity test now: {ev.sum()} evaluable / {(z['initial_cell_id']>0).sum()} cohort points | same cell: {100*fraction:.1f}%" if ev.any() else "Identity test now: no confidently evaluable cell assignments",
                "64 acquired frames only; uniform playback, actual timestamps shown. Unknown identities are not crossings."]
            for j,line in enumerate(lines):cv2.putText(canvas,line,(8,530+17*j),cv2.FONT_HERSHEY_SIMPLEX,.40,(245,245,245),1,cv2.LINE_AA)
            encoder.stdin.write(canvas.tobytes())
            if t in (0,7,14,35,63):
                dt.write_image(out/f"overlay_frame_{t:03d}.png",canvas);frames[t]=(crop,left,right)
        assert not cap.read()[0];encoder.stdin.close()
        if encoder.wait()!=0:raise RuntimeError("Encoding failed")
        info=dt.probe(temp);assert (info["width"],info["height"],info["frames"])==(1024,608,64)
        temp.replace(destination)
    finally:
        cap.release()
        if encoder.poll() is None:encoder.kill();encoder.wait()
    return frames,info


def present(root):
    start=time.monotonic();cv2.setNumThreads(4);out=root/"cell_correspondence"
    s=json.loads((out/"analysis.json").read_text());z=dict(np.load(out/"analysis.npz"))
    ft.verify_hashes(s["input_sha256"])
    for n,digest in s["output_sha256"].items():assert dt.sha256(out/n)==digest
    with (out/"cell_quality.csv").open() as f:q=list(csv.DictReader(f))
    quality=[[r for r in q if int(r["frame"])==t] for t in range(64)]
    frames,info=render(root,out,z,quality);times=z["times"]
    fig,axs=plt.subplots(3,3,figsize=(13,13),layout="constrained")
    for col,t in enumerate([0,7,63]):
        for row in range(3):
            axs[row,col].imshow(cv2.cvtColor(frames[t][row],cv2.COLOR_BGR2RGB));axs[row,col].axis("off")
        axs[0,col].set_title(f"Frame {t}, {times[t]:.3f} s")
    for row,title in enumerate(["Original fluorescence","Accepted cell outlines and confirmed IDs","Existing tracks; fixed initial cell colors"]):
        axs[row,0].text(-.03,.5,title,transform=axs[row,0].transAxes,rotation=90,va="center",ha="right")
    fig.suptitle("Native cell/track correspondence: the columns are explicit acquired frames")
    save(fig,out,"01_cell_alignment")
    # Coverage is presented alongside the conditional retention rate.
    state=z["status_baseline"][z["initial_cell_id"]>0]
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    categories=[4,5,3,2,1];labels=["Same cell","Different cell","Boundary/assignment uncertain","Cell identity/outline unavailable","Track unavailable/outside view"]
    colors=["#248f61","#cf3d45","#e1b64d","#8589af","#bfbfbf"]
    axs[0,0].stackplot(times,*[(state==v).mean(0)*100 for v in categories],labels=labels,colors=colors)
    axs[0,0].set(ylabel="Initial cohort observations (%)",xlabel="Acquisition time (s)",ylim=(0,100),title="All outcomes, including unavailable checks")
    axs[0,0].legend(fontsize=7,loc="upper right")
    for name,style in [("baseline","-"),("plus8","--"),("minus8",":")]:
        a=z[f"status_{name}"][z["initial_cell_id"]>0];ev=(a==4)|(a==5)
        ratio=np.divide((a==4).sum(0),ev.sum(0),out=np.full(64,np.nan),where=ev.sum(0)>0)
        axs[0,1].plot(times,100*ratio,style,label=name)
    axs[0,1].set(xlabel="Acquisition time (s)",ylabel="Same cell among evaluable points (%)",title="Conditional correspondence; coverage at left",ylim=(0,101));axs[0,1].legend()
    order=np.argsort(z["initial_cell_id"][z["initial_cell_id"]>0],kind="stable")
    cmap=ListedColormap(["white",colors[4],colors[3],colors[2],colors[0],colors[1]])
    axs[1,0].imshow(state[order],aspect="auto",interpolation="nearest",cmap=cmap,vmin=0,vmax=5)
    axs[1,0].set(xlabel="Acquired frame",ylabel="Initial points grouped by cell",title="Every cohort point; same status colors as above")
    with (out/"retention_by_cell.csv").open() as f:rr=list(csv.DictReader(f))
    coverage=np.array([float(r["evaluation_fraction"]) for r in rr])*100
    retained=np.array([float(r["same_fraction"]) if r["same_fraction"] else np.nan for r in rr])*100
    axs[1,1].scatter(coverage,retained,s=28);axs[1,1].set(xlabel="Evaluable observations per cell (%)",ylabel="Same-cell fraction when evaluable (%)",xlim=(0,100),ylim=(0,101),title="Each dot is one initial candidate cell")
    fig.suptitle(f"Identity retention: {s['initial_points']} points in {s['initial_cells']} initial cells; {100*s['retention']['evaluation_fraction']:.1f}% evaluable after frame zero")
    save(fig,out,"02_identity_retention")
    # Localization ratios are descriptive, not p-values or cell mechanics.
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for row,(metric,title) in enumerate([( "membrane_enrichment","Within 4 native pixels of segmented boundary"),("nucleus_enrichment","Inside accepted nuclear cross-section")]):
        for name,style in [("baseline","-"),("plus8","--"),("minus8",":")]:
            rr=[r for r in s["localization"] if r["condition"]==name]
            axs[row,0].plot(times[[r["frame"] for r in rr]],[r[metric] for r in rr],style,label=name)
        query=next(r[metric] for r in s["localization"] if r["condition"]=="query_lattice")
        axs[row,0].axhline(1,color="k",lw=.8);axs[row,0].axhline(query,color="gray",ls="--",label="Initial query lattice")
        axs[row,0].set(xlabel="Acquisition time (s)",ylabel="Point fraction / area fraction",title=title);axs[row,0].legend(fontsize=8)
        names=["query_lattice","baseline","frozen","translation","affine"]
        vals=[[r[metric] for r in s["localization"] if r["condition"]==name and r[metric] is not None] for name in names]
        means=[np.mean(v) for v in vals];err=np.array([[np.mean(v)-min(v),max(v)-np.mean(v)] for v in vals]).T
        axs[row,1].errorbar(np.arange(len(names)),means,yerr=err,fmt="o",capsize=4)
        axs[row,1].axhline(1,color="k",lw=.8);axs[row,1].set_xticks(np.arange(len(names)),["Query","Real","Frozen","Translation","Affine"],rotation=20)
        axs[row,1].set(ylabel="Equal-cell enrichment",title="Mean and frame range; controls returned to reference")
    fig.suptitle("Localization: 1 means area-proportional occupancy\nChanging masks and cohorts limit interpretation")
    save(fig,out,"03_localization")
    # Motion test: the primary question, fixed matched pairs and no retention filtering.
    primary=s["snapshots"][0]["metrics"];fig,axs=plt.subplots(2,2,figsize=(12,9),layout="constrained")
    pairs=z["primary_pairs"];a,w,x=pairs.T;v=z["residual_baseline"]
    within=np.linalg.norm(v[a]-v[w],axis=1)/np.sqrt(2);across=np.linalg.norm(v[a]-v[x],axis=1)/np.sqrt(2)
    axs[0,0].scatter(within,across,s=18,alpha=.7);hi=max(within.max(),across.max())*1.05
    axs[0,0].plot([0,hi],[0,hi],"k--",lw=.8);axs[0,0].set(xlabel="Within-cell mismatch (px RMS)",ylabel="Across-cell mismatch (px RMS)",title="Matched pairs after broad-field removal\nAbove diagonal favors within-cell similarity")
    names=["baseline","plus8","minus8","raw","broad_field_only"]
    for i,name in enumerate(names):
        entry=primary[name];effect=entry["effect"];ci=entry["blocks"]["128"]["interval_95"]
        axs[0,1].plot(effect,i,"o",color="#286b9e")
        if ci:axs[0,1].plot(ci,[i,i],color="#286b9e")
    axs[0,1].axvline(0,color="k",ls="--",lw=.8);axs[0,1].set_yticks(range(len(names)),["Primary residual","Origin +8px","Origin -8px","Raw response","Broad field only"])
    axs[0,1].set(xlabel="Across minus within mismatch (px RMS)",title="Equal-cell effects\nConditional 128px-block intervals")
    names=list(s["sensitivity"])
    for i,name in enumerate(names):
        value=s["sensitivity"][name]["effect"]
        if value is not None:axs[1,0].plot(value,i,"o",color="#86589b")
    display_names=[x.replace("_"," ") for x in names]
    display_names[-1]="baseline on alternate-\nsupported subset"
    axs[1,0].axvline(0,color="k",ls="--",lw=.8);axs[1,0].set_yticks(range(len(names)),display_names,fontsize=7)
    axs[1,0].set(xlabel="Across minus within mismatch (px RMS)",title="Sensitivity to analysis choices\nPositive favors within-cell similarity")
    for name,style in [("baseline","-"),("plus8","--"),("minus8",":")]:
        axs[1,1].plot([times[r["frame"]] for r in s["snapshots"]],[r["metrics"][name]["effect"] for r in s["snapshots"]],style+"o",label=name)
    axs[1,1].axhline(0,color="k",ls="--",lw=.8);axs[1,1].set(xlabel="Time of membership snapshot (s)",ylabel="Across minus within mismatch (px RMS)",title="Membership reassigned at ten snapshots\nMotion features stay fixed")
    axs[1,1].legend(fontsize=8)
    fig.suptitle("Cell membership and motion similarity")
    save(fig,out,"04_motion_correspondence")
    # Exact report, including denominators and limitations that prevent overclaiming.
    base=primary["baseline"];ci=base["blocks"]["128"]["interval_95"];ret=s["retention"]
    loc={name:{metric:float(np.mean([r[metric] for r in s["localization"] if r["condition"]==name and r[metric] is not None]))
               for metric in ["membrane_enrichment","nucleus_enrichment"]} for name in ["query_lattice","baseline","frozen","translation","affine"]}
    text=f"""NATIVE 0.5 HZ CELL/TRACK CORRESPONDENCE — 2026-11-30

RESULT
No consistent additional within-cell motion similarity is established. {base['comparisons']} fixed matched comparisons across {base['cells']} initial candidate cells give across-minus-within harmonic mismatch {base['effect']:.5f}px RMS ({base['relative_percent']:.2f}%). Positive would favor within-cell similarity. Conditional 128px spatial-block interval: {ci}; seven blocks only. At 256px there are only three blocks, so no interval is reported. Paired covariate-adjusted effect {base['adjusted']['effect']:.5f}px; an adjusted bootstrap interval is unavailable because too many resampled designs are ill-conditioned. This is not evidence of equal cell stiffness.

Cell correspondence: {s['initial_points']} query points start >4px inside {s['initial_cells']} accepted whole cell cross-sections. Excluding frame zero, {ret['evaluated_observations']} of {ret['possible_observations']} possible observations ({100*ret['evaluation_fraction']:.2f}%) have both reliable image identities and unambiguous point membership. Of this selected evaluable subset, {100*ret['same_fraction']:.3f}% remain assigned to the original cell (equal-cell average {100*ret['equal_cell_same_fraction']:.3f}%). This high conditional fraction MUST NOT be presented as whole-video tracking accuracy. Large excursions substantially reduce independent image-identity availability. Unknown identity, ambiguous boundary and lost/out-of-view tracking are separately recorded; none is automatically a cell crossing.

Area-normalized localization (mean over frames of equal-cell means):
{json.dumps(loc,indent=2)}
One means occupancy proportional to available area within a cell. The real-video means are close to one; no strong membrane/nucleus attraction is established by these summaries. Query-lattice sampling, known-motion controls and actual area fractions are retained. Per-frame cell coverage changes; these are descriptive comparisons, not statistical evidence of compression or feature attraction. All known-control positions are inverse-transformed using each owner's exact imposed transform before comparison with reference masks.

WHAT WAS DONE
Original raw16 green membranes and red nuclei, 800x800 native context surrounding the unchanged 512x512 field, source x=[365,877), y=[320,832). 64 acquired frames over {times[-1]:.5f}s, actual camera timestamps, pixel size {s['pixel_um']:.9f}um. No tracking rerun, GPU inference, resampling or synthetic observations used in statistics.

Segmentation is image-only, full-resolution nuclear-seeded membrane watershed. Candidate outlines must pass image area, solidity, ridge and edge/artifact gates; agree at IoU>=.8 under nuclear thresholds +/-15% and half-resolution processing, with stable nuclear-seed correspondence. Primary boundary support>=.70; .55/.80 sensitivities retained. Primary density/motion analyses exclude cut cells at the display boundary. This is a conservative nuclear-seeded subset: cell sections without a detected nucleus may be missed or merged and are unresolved, not asserted to be background. Automatic gates and visual review do not constitute expert-annotated segmentation accuracy. The earlier full-frame analysis was not reused as evidence.

Independent identities use denoised red images, coarse image-template alignment and bidirectional nuclear-center LK. Candidates require forward/backward discrepancy<=1.5px, nuclear-center discrepancy<=8px, translated green cell-mask IoU>=.5, unique mutual match and IoU margin>=.15. Direct reference matching must agree with an adjacent-frame match. Reference outlines are not advected by TAP; TAP cannot determine or rescue a cell identity. Image appearance can still be shared evidence for both methods.

{s['methods']}

CONTROLS AND INFERENCE
Baseline/+8/-8 origin runs use fixed initial query labels and the same primary matched pairs. Same-owner-window restrictions prevent tile seams from being mistaken for biological boundaries. Alternative-window support is reported with the identical supported baseline subset. Known frozen, translated and affine controls are evaluated through trajectory error, using each tile's own truth; incompatible affine controls are never treated as one biological field. Four leave-one-cycle-out fits and snapshot membership checks are retained. Later retention does NOT select the primary motion comparisons.

{s['limits']}

VIDEO AND FIGURES
cell_track_overlay.mp4: left accepted outlines and independently confirmed reference IDs; right all visible existing TAP points, fixed colors from initial accepted-cell assignments, unassigned points gray. Colors never change to conceal crossing. Missing labels mean missing image support. 64 acquired frames only; uniform playback at {info['fps']:.6f}fps, with actual acquisition timestamps printed. Last frame is held for one frame interval. No synthetic outline interpolation.
01_cell_alignment.png/pdf: original images, outlines, tracks at explicitly labeled acquired frames 0/7/63 (0/{times[7]:.3f}/{times[63]:.3f}s).
02_identity_retention.png/pdf: conditional identity retention together with unavailable fractions and every point's status.
03_localization.png/pdf: area-normalized membrane/nuclear occupancy and stationary/known-motion controls.
04_motion_correspondence.png/pdf: matched cell-motion test, uncertainty limitations, origin/context/cycle/segmentation sensitivities.
CSV/NPZ/JSON files: all per-cell occupancy, all 280,000 point-frame assignments, matched pairs, status codes, exact coefficients and input/output SHA256 records. No cell stiffness, stress, viscosity, cell-type labels or 3D volume inferred.

EFFICIENCY
Existing C++ source/index/context video and immutable TAP outputs reused. Raw planes memory-mapped; segmentation and matching use compiled OpenCV/SciPy/scikit-image kernels, four threads. Masks cached; final image-identity refresh approximately 11s after initial mask generation approximately 75s. Numerical correspondence analysis {s['seconds']:.2f}s. Sparse spline and capped KD-tree neighborhoods avoid a dense point-pair matrix. Source pipeline and old results unchanged.

METHOD BACKGROUND
https://arxiv.org/abs/2306.08637
"""
    (out/"REPORT.txt").write_text(text)
    outputs=[out/"REPORT.txt",out/"cell_track_overlay.mp4",*sorted(out.glob("0[1-4]_*.png")),*sorted(out.glob("0[1-4]_*.pdf")),*sorted(out.glob("overlay_frame_*.png"))]
    dt.atomic_json(out/"presentation.json",dict(seconds=time.monotonic()-start,video=info,
        input_sha256={str(p.resolve()):dt.sha256(p) for p in [Path(__file__),out/"analysis.json",out/"analysis.npz",root/"context/0p5_hz.mkv"]},
        output_sha256={p.name:dt.sha256(p) for p in outputs}))
    print(f"Figures, acquired-frame video and report: {time.monotonic()-start:.2f}s")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=ni.ROOT);present(p.parse_args().root)
