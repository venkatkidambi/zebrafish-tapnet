"""Figures and a concrete report for full-tissue native tracking and deformation."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[1]/"build/cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME",str(Path(__file__).resolve().parents[1]/"build/cache"))
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dense_track as dt
import track_full_tissue as ft
from check_full_tissue import load_condition


def present(root):
    start=time.monotonic();mroot=root/"mechanics"
    prep=json.loads((root/"preparation.json").read_text());cover=json.loads((root/"coverage_summary.json").read_text())
    pilot=json.loads((root/"pilot_comparison.json").read_text());summary=json.loads((mroot/"summary.json").read_text())
    selection=np.load(root/"selection.npz");r={s:dict(np.load(mroot/f"radius{s}.npz")) for s in [32,48,64]}
    global_data=np.load(mroot/"global.npz");times=selection["times"]
    cap=cv2.VideoCapture(str(root/"context/0p5_hz.mkv"));ok,frame=cap.read();assert ok;cap.release()
    first=cv2.cvtColor(frame[144:656,144:656],cv2.COLOR_BGR2RGB);q=selection["query_xy"]
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout="constrained")
    def background(ax,title):
        ax.imshow(first,extent=(0,512,512,0),alpha=.65);ax.set(xlim=(0,512),ylim=(512,0),aspect="equal",title=title,xlabel="Native crop x (px)",ylabel="Native crop y (px)")
    background(axes[0,0],"Expanded initial tissue sampling")
    inside=selection["initially_in_roi"]
    axes[0,0].scatter(*q[inside].T,s=2,c="#9be9ff",alpha=.7)
    valid=r[48]["valid"]
    common_values=100*np.r_[r[48]["signal"][valid],r[48]["floor"][valid]]
    common_vmax=max(float(np.percentile(common_values,95)) if len(common_values) else 1.,.1)
    for ax,field,title in [(axes[0,1],"signal","0.5 Hz strain response: unqualified estimates"),(axes[0,2],"floor","Tracking/control sensitivity floor")]:
        background(ax,title);valid=r[48]["valid"]
        vals=100*r[48][field][valid]
        sc=ax.scatter(*q[valid].T,c=vals,s=13,cmap="magma",vmin=0,vmax=common_vmax)
        fig.colorbar(sc,ax=ax,label="Tensor RMS (%)",shrink=.8,extend="max")
    ax=axes[1,0];background(ax,"Primary 96px-diameter gauge: reliability")
    eligible=r[48]["eligible"];ax.scatter(*q[eligible].T,s=9,c="#777777",label="Unqualified / below control sensitivity")
    provisional=r[48]["provisional_response"]&(r[48]["context_count"]==0)
    ax.scatter(*q[provisional].T,s=10,c="#b69bd3",label="Provisional: no second-window check")
    for mask,col,label in [(r[48]["supported_response"],"#35c9cc","Response exceeds controls"),(r[48]["supported_heterogeneity"],"#ffdd60","Repeatable spatial contrast exceeds controls")]:
        ax.scatter(*q[mask].T,s=12,c=col,label=label)
    ax.legend(loc="upper right",fontsize=7)
    ax=axes[1,1]
    for name,color in [("baseline","#276ca3"),("plus8","#c36831"),("minus8","#50a080")]:ax.plot(times,100*global_data[name+"_area"],label=name,color=color)
    ax.axhline(0,color="grey",lw=.5);ax.set(xlabel="Acquisition time (s)",ylabel="Projected affine area change (%)",title="Whole-ROI fit: identical cohort across origins");ax.legend()
    ax=axes[1,2];radii=[32,48,64];x=np.arange(3);den=r[48]["eligible"].sum()
    ax.bar(x-.23,[r[k]["valid"].sum()/den*100 for k in radii],.23,label="Numerical/control support",color="#919da5")
    ax.bar(x,[r[k]["supported_response"].sum()/den*100 for k in radii],.23,label="Passes complete control set",color="#35a9aa")
    ax.bar(x+.23,[r[k]["supported_heterogeneity"].sum()/den*100 for k in radii],.23,label="Repeatable spatial contrast",color="#d2ac34")
    ax.set(xticks=x,xticklabels=[f"{2*k}px\n{2*k*prep['pixel_um']:.1f}um" for k in radii],ylim=(0,100),ylabel="Ever-displayed tissue centers (%)",title="Analysis scale matters");ax.legend(fontsize=8)
    fig.suptitle("Full native crop: 2D image deformation with explicit tracking controls\nDense samples do not imply cell-scale mechanical resolution",fontsize=15)
    fig.savefig(mroot/"full_tissue_mechanics.png",dpi=170);fig.savefig(mroot/"full_tissue_mechanics.pdf");plt.close(fig)
    # Show entering tissue at its actual current positions, without pretending it
    # occupied the initial display ROI. The scalar is a fitted cycle response.
    tracked=load_condition(root,"dense","acquired","baseline",True)
    local_valid=np.zeros(tracked["visible"].shape,bool)
    for tile in range(4):
        local=np.load(mroot/f"radius48_tile{tile}.npz");ids=local["selection_index"];own=selection["owner_tile"][ids]==tile
        local_valid[ids[own]]=local["valid"][own]
    snapshots={};cap=cv2.VideoCapture(str(root/"context/0p5_hz.mkv"))
    for k in range(379):
        ok,frame=cap.read();assert ok
        if k in [0,84,378]:snapshots[k//6]=cv2.cvtColor(frame[144:656,144:656],cv2.COLOR_BGR2RGB)
    cap.release();fig,axs=plt.subplots(2,3,figsize=(12,8),layout="constrained")
    use=r[48]["valid"];values=100*r[48]["signal"][use];vmax=max(float(np.percentile(values,95)) if len(values) else 1.,.1)
    for col,k in enumerate([0,14,63]):
        xy=tracked["tracks"][:,k];shown=tracked["visible"][:,k]&(tracked["model_edge_distance"][:,k]>=16)&((xy>=0)&(xy<512)).all(1)
        for row in range(2):
            axs[row,col].imshow(snapshots[k],extent=(0,512,512,0),alpha=.65)
            axs[row,col].set(xlim=(0,512),ylim=(512,0),aspect="equal",title=f"{times[k]:.3f}s",xlabel="Native crop x (px)",ylabel="Native crop y (px)")
        good=shown&r[48]["valid"]&local_valid[:,k]
        sc=axs[0,col].scatter(*xy[good].T,c=100*r[48]["signal"][good],s=10,cmap="magma",vmin=0,vmax=vmax)
        axs[1,col].scatter(*xy[shown&r[48]["eligible"]].T,s=8,c="#777777")
        axs[1,col].scatter(*xy[shown&provisional&local_valid[:,k]].T,s=9,c="#b69bd3")
        for mask,color in [(r[48]["supported_response"],"#35c9cc"),(r[48]["supported_heterogeneity"],"#ffdd60")]:axs[1,col].scatter(*xy[shown&mask&local_valid[:,k]].T,s=10,c=color)
    fig.colorbar(sc,ax=axs[0,:],label="Fitted 0.5Hz strain tensor RMS (%)",shrink=.8,extend="max")
    fig.suptitle("Cycle-response estimates at current tracked positions — includes entering tissue\nBottom: grey unqualified; purple lacks second-window check; cyan passes all controls; yellow spatial contrast")
    fig.savefig(mroot/"mechanics_at_acquired_positions.png",dpi=160);plt.close(fig)
    c=np.genfromtxt(root/"coverage_by_acquired_frame.csv",delimiter=",",names=True)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for key,label in [("fraction_within8px","Within 8px"),("fraction_within12px","Within 12px"),("border_fraction_within12px","Crop-border band, within 12px")]:axs[0].plot(c["time_s"],100*c[key],label=label)
    axs[0].set(xlabel="Acquisition time (s)",ylabel="Segmented tissue samples covered (%)",ylim=(0,102),title="Coverage of the full displayed tissue");axs[0].legend(fontsize=8)
    axs[1].plot(c["time_s"],c["shown_points"]);axs[1].set(xlabel="Acquisition time (s)",ylabel="Currently shown points",title="Visibility and entry/exit remain explicit")
    fig.savefig(root/"coverage_over_time.png",dpi=160);plt.close(fig)
    primary=summary["radii"]["48"];g=summary["global_deformation"]
    lines=["FULL VISIBLE TISSUE IN THE NATIVE 0.5 HZ CROP — 2026-11-30","",
        "RESULT AND SCOPE", "",
        f"Tracking now samples the membrane-defined tissue across the entire original 512px display field: {prep['initial_roi_points']} seeds start inside it, compared with 1,180 in the earlier central patch. {prep['point_count']} unique source-lattice seeds include a 96px surrounding halo for tissue entering the view.",
        "The display ROI remains source x=[365,877), y=[320,832), with no resizing. Four overlapping 512px inference windows use real surrounding CZI pixels. The appended 56px video footer never covers visible tissue. Background is not labeled as tissue; the tissue outline is a fluorescence foreground estimate, not individual-cell segmentation.",
        f"Mean image-mask coverage within 12px of a currently shown point is {100*cover['mask_coverage_within12px']['mean']:.2f}%; the minimum acquired-frame value is {100*cover['mask_coverage_within12px']['minimum']:.2f}%. In the 32px display-border band, the minimum is {100*cover['border_mask_coverage_within12px']['minimum']:.2f}%. This measures spatial sampling, not trajectory accuracy. Exact per-frame gaps are retained in coverage_by_acquired_frame.csv.","",
        "INPUT SAMPLING DECISION", "",
        f"On 256 equally defined audit seeds, acquired-only inference retains {100*pilot['acquired']['visibility_fraction']:.2f}% of acquired observations; interpolated input retains {100*pilot['interpolated']['visibility_fraction']:.2f}%. Independent image-displacement disagreement is {pilot['acquired']['image_disagreement_matched']['median']:.3f}/{pilot['acquired']['image_disagreement_matched']['p95']:.3f}px median/p95 versus {pilot['interpolated']['image_disagreement_matched']['median']:.3f}/{pilot['interpolated']['image_disagreement_matched']['p95']:.3f}px. The image comparator accepts {100*pilot['independent_noninitial_fraction']:.2f}% of noninitial observations; it is an incomplete local-image check, not material-point ground truth.",
        "The full run therefore uses all 64 acquired observations and their actual timestamps, spanning 9.12233s. The 379-frame viewing video uses the original C++ image blends and linearly interpolated display positions only where both acquired endpoints pass confidence and edge gates. Blended positions are not neural predictions or extra physical observations. The recording still contains less than five complete 2-second cycles.","",
        "WHAT THE MECHANICS ANALYSIS MEASURES", "",
        "Local affine fits estimate F with a free translation, objective Green strain E=(F^T F-I)/2, projected area det(F)-1, polar rotation and a non-affine patch residual. A 0.5Hz harmonic, intercept and drift are fitted at actual acquired times. Maps describe 2D image deformation, not stress, stiffness, viscosity or cell identities.",
        "Window radii are 32/48/64 native pixels, corresponding to diameters 64/96/128px (about 13.5/20.3/27.0um). Radius 48 is primary. Initial tracked coordinates define Lagrangian neighborhoods. Sparse Gaussian operators avoid a dense all-point distance matrix. Each neighborhood uses predictions from one tracking window; trajectories are not mixed across a tile seam inside a local fit.",
        "The point table also reports principal oscillatory extension/compression, extension direction where identifiable, and local projected-area phase relative to the global image-area response. Area phase is hidden unless area amplitude exceeds twice a separately propagated area-sensitivity floor. It is not phase relative to the actuator or force; their clocks have not been synchronized.",
        "Quality gates require confidence>0.5, model-edge margin>=16px, image-defined tissue support, effective neighbor count>=12, geometric condition<=25, positive Jacobian, and valid fits at >=90% of acquired times. Confidence is a heuristic gate, not an accuracy probability. The 8px boundary seed allowance is excluded from mechanics if outside the initial tissue mask.","",
        "CONTROLS AND RELIABILITY", "",
        "All dense queries in all four windows were rerun after (+8,+8) and (-8,-8) crop shifts, restoring physical coordinates. Dense repeated-image, known integer-translation and known-affine controls were also run. The affine control has sinusoidal 2% x extension, 1% y compression and 1% shear, plus translation. It is warped independently about each window center and evaluated within that window; it is never merged as a globally consistent warped image.",
        "The operational sensitivity floor is the maximum of: origin-shift harmonic tensor differences; frozen, translation and known-affine tensor errors; alternate-window harmonic differences at duplicate points; and sensitivity to confidence>=0.8. Where an alternate-window prediction is expected but unusable, the context check fails. Where no overlapping query exists, this check is unavailable: estimates remain provisional even if they exceed the other controls. They are not counted as passing the complete control set. Purple in the maps marks this limitation. Control availability itself follows the tracking-window geometry; the boundaries of the reliability mask are not biological boundaries. The floor is not a statistical confidence interval or a guarantee against untested error modes.",
        "A response passes the complete control set only if its harmonic tensor RMS exceeds twice the floor AND a separate-window context comparison is available. Repeatability additionally requires leaving out each of four full 2s intervals to alter the fitted response by less than half its magnitude. A spatial contrast must also exceed twice the floor relative to the common whole-ROI harmonic affine tensor. Windows, points and cycles are correlated; no p-values or independent biological replication are claimed.",
        f"At the primary 96px-diameter scale: {primary['eligible_points']} ever-displayed tissue centers are eligible ({primary['eligible_entering_roi']} enter from the surrounding context); {primary['valid_points']} have numerical/available-control support; {primary['qualified_with_context_check']} of these have the separate-window check. {primary['provisional_above_available_controls']} exceed their available controls, but only {primary['response_above_controls']} pass the COMPLETE control set; {primary['repeatable_response']} additionally pass repeatability; {primary['heterogeneity_above_controls']} have repeatable spatial contrast above the floor with all checks available. Counts change with spatial scale; see the table and maps. Failure to pass is not evidence of absent tissue deformation. Reference-coordinate maps show the initial view; mechanics_at_acquired_positions.png additionally shows entering tissue at its actual current coordinates.",
        f"The whole-ROI constant cohort contains {g['cohort_points']} points. Its maximum affine projected area increase from frame zero is {100*g['baseline_max_area_increase']:.3f}%, and its 0.5Hz area amplitude is {100*g['area_oscillation_amplitude']:.3f}%. Maximum whole-ROI area disagreement under the two origin shifts is {100*g['maximum_origin_area_disagreement']:.3f} percentage points. These are tracked-image estimates, not segmented 3D tissue volume or deformation from a known unloaded state.","",
        "SCALE SUMMARY", "",
        "radius_px | diameter_um | eligible | qualified | above_controls | repeatable | supported_spatial_contrast"]
    for radius in [32,48,64]:
        a=summary['radii'][str(radius)];lines.append(f"{radius:9d} | {a['diameter_um']:11.3f} | {a['eligible_points']:8d} | {a['valid_points']:9d} | {a['response_above_controls']:14d} | {a['repeatable_response']:10d} | {a['heterogeneity_above_controls']:26d}")
    lines += ["", "TRACKING CONTROL DISTRIBUTIONS (NATIVE PIXELS)", "",
        "On all ever-displayed reference-tissue queries, using their fixed owner windows. Real origin conditions measure restored-position disagreement; synthetic controls measure position error against their known transform. The all-point statistics include rejected predictions. Qualified statistics require confidence and model-edge gates, in both runs for real shifts.",
        "condition | all median / p95 / max | qualified median / p95 / max | qualified fraction"]
    for name,control in summary['tracking_controls'].items():
        all_=control['all_position_error_or_disagreement'];good=control['qualified_position_error_or_disagreement']
        lines.append(f"{name:11s} | {all_['median']:.3f} / {all_['p95']:.3f} / {all_['maximum']:.3f} | {good['median']:.3f} / {good['p95']:.3f} / {good['maximum']:.3f} | {100*control['qualified_fraction']:.2f}%")
    lines += ["", "INTERPRETATION AND LIMITS", "",
        "The useful outcome is the spatial extent and scale at which deformation is distinguishable from the tested tracking artifacts. Raw colorful strain maps alone are not evidence of mechanical heterogeneity. Regions passing these operational checks are candidates for biological follow-up, not a validated stiffness map. Out-of-plane motion, image-plane changes, unresolved cell identities and common biases shared by all controls remain possible.",
        "The actuator recordings have not been synchronized to the camera; their force-extrapolation flag remains unresolved. No force phase, stress, modulus, FEM inversion or GNN mechanical network is inferred. Analysis remains restricted to the 0.5Hz record and does not count interpolated frames or neighboring tracers as biological replicates.","",
        "EFFICIENCY, PROVENANCE AND OUTPUTS", "",
        f"C++ produced the 800px lossless context video without exporting individual frames. All 379 decoded inputs matched original CZI rendering/interpolation exactly. Preparation plus masking and verification took {prep['seconds']:.2f}s. CNN features are cached once per input/window/condition; model initialization is bounded in 16-frame batches while temporal refinement retains the entire input sequence. No temporal stitching or window-dependent identity switching is used.",
        f"Mechanics computation took {summary['seconds']:.2f}s on four CPU threads. Overlapping-window query duplication is retained deliberately for context checks and seam-free local fits. Source IDs, tile membership, source/global coordinates, timestamps, model/configuration hashes and control arrays are retained. Prior crop and full-frame outputs are preserved.",
        "tracked_full_tissue.mp4: all-region preview, original field plus separate caption footer.",
        "coverage_reference.png, full_tissue_preview_*.png, coverage_over_time.png: image/coverage review.",
        "selection.npz, preparation.json: exact seeds, tissue masks, incoming halo and geometry.",
        "audit/acquired/, audit/interpolated/, pilot_comparison.json: input-sampling comparison.",
        "dense/acquired/: full dense trajectories and origin/known-motion controls for each window.",
        "Within trajectory NPZ files, truth/known_F/known_offset are meaningful only for frozen, translation and affine controls. Real-video conditions contain identity placeholders in those fields; they are not measured biological ground truth.",
        "mechanics/full_tissue_mechanics.png/pdf: multiscale response and reliability figure.",
        "Scalar plot color limits use the 95th percentile with explicit overflow arrows; complete values and extreme tails remain in the CSV/NPZ data.",
        "mechanics/point_mechanics.csv, radius*.npz: every local estimate, control floor and qualification flag.",
        "mechanics/global.npz, mechanics/summary.json: global fits, exact methods and quantitative summaries.",
        "verification.json: final numerical, hash, coverage and physical-coordinate verification.","",
        "Primary method references:",
        "https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/torch/tapir_model.py",
        "https://www.idics.org/guide/",
        "https://www.nist.gov/publications/dic-challenge-20-developing-images-and-guidelines-evaluating-accuracy-and-resolution-2d"]
    (root/"REPORT.txt").write_text("\n\n".join(lines)+"\n")
    outputs=[mroot/"full_tissue_mechanics.png",mroot/"full_tissue_mechanics.pdf",mroot/"mechanics_at_acquired_positions.png",root/"coverage_over_time.png",root/"REPORT.txt"]
    dt.atomic_json(root/"presentation_verification.json",dict(seconds=time.monotonic()-start,
        input_sha256=ft.sha_record([mroot/"summary.json",root/"coverage_summary.json",root/"pilot_comparison.json",Path(__file__)]),
        output_sha256={str(p.relative_to(root)):dt.sha256(p) for p in outputs}))
    print("Saved full-tissue figures and report")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_full_tissue"));present(p.parse_args().root)
