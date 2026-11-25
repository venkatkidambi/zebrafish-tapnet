"""Scientific figures, report and efficient point-label movies for an analysis."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import textwrap
import time
import uuid

os.environ.setdefault("MPLCONFIGDIR","/tmp/zebrafish-matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME","/tmp/zebrafish-analysis-cache")
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import linear_sum_assignment

import dense_track as dt

PALETTE=np.array([[0,158,220],[230,105,0],[0,174,120],[204,80,180],
                  [240,210,40],[70,100,220],[190,130,70],[120,190,220]],np.uint8)
GRAY=np.array([125,125,125],np.uint8)


def load(root):
    report=json.loads((root/"summary.json").read_text())
    with np.load(root/"analysis.npz",allow_pickle=False) as data:
        arrays={key:data[key] for key in data.files}
    if dt.sha256(Path(report["run"])/"tracks.npz")!=report["tracks_sha256"]:
        raise ValueError("Tracking source changed")
    if dt.sha256(report["source"])!=report["source_sha256"]:
        raise ValueError("Video source changed")
    return report,arrays


def label_colors(labels):
    colors=np.tile(GRAY,(len(labels),1))
    assigned=labels>=0
    colors[assigned]=PALETTE[labels[assigned]%len(PALETTE)]
    colors[labels==-2]=[65,65,65]
    return colors


def paint_points(frame,xy,good,colors,radius=1):
    """Vectorized original-coordinate rasterization; no per-point Python loop."""
    centers=np.rint(xy[good]-.5).astype(np.int32)
    c=colors[good]
    h,w=frame.shape[:2]
    for extent,fill in [(radius+1,False),(radius,True)]:
        for dy in range(-extent,extent+1):
            for dx in range(-extent,extent+1):
                if dx*dx+dy*dy>extent*extent: continue
                xx,yy=centers[:,0]+dx,centers[:,1]+dy
                keep=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
                frame[yy[keep],xx[keep]]=c[keep] if fill else (12,12,12)
    return frame


def image_axis(ax,background,title):
    ax.imshow(background,alpha=.45)
    ax.set(xlim=(0,1920),ylim=(1920,0),title=title,xlabel="x (source pixels)",ylabel="y (source pixels)")
    ax.set_aspect("equal")


def label_map(ax,background,xy,labels,title):
    image_axis(ax,background,title)
    ax.scatter(xy[:,0],xy[:,1],s=2,c=label_colors(labels)/255,linewidths=0,rasterized=True)


def match_label_numbers(reference,other):
    result=other.copy()
    both=(reference>=0)&(other>=0)
    aa,ai=np.unique(reference[both],return_inverse=True)
    bb,bi=np.unique(other[both],return_inverse=True)
    matrix=np.zeros((len(aa),len(bb)),int)
    np.add.at(matrix,(ai,bi),1)
    rows,cols=linear_sum_assignment(-matrix)
    for i,j in zip(rows,cols):
        result[other==bb[j]]=aa[i]
    return result


def plots(root):
    report,a=load(root)
    cap=cv2.VideoCapture(report["source"])
    ok,bgr=cap.read()
    cap.release()
    if not ok: raise ValueError("Cannot decode source preview")
    background=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    xy=a["query_xy"]
    selected=a["selected_point_id"].astype(int)
    sx=xy[selected]
    folds=report["temporal_stability"]
    figures=root/"figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.titlesize":11,"figure.facecolor":"white"})
    with PdfPages(root/"analysis_report.pdf") as pdf:
        cover=plt.figure(figsize=(8.27,11.69))
        cover.text(.09,.93,"0.5 Hz: kinematic grouping analysis",fontsize=19,weight="bold")
        text=("RESULT: These analyses do not establish distinct, stable kinematic domains. "
              "The dominant response is shared oscillation with spatial variation. The displayed "
              "spectral regions are exploratory partitions and closely reproduce a geometry-only control.\n\n"
              f"Data: {report['eligible_points']:,} of {report['input_points']:,} points pass the coverage gate; "
              f"64 acquired observations over {report['acquisition_span_seconds']:.3f} seconds. "
              "315 interpolated input frames are excluded from statistical fitting. "
              "No cell or nuclear annotations, fluorescence intensities, or image appearance enter clustering.\n\n"
              f"Total-motion HDBSCAN: one density core containing {report['hdbscan']['raw']['assigned']:,} points. "
              f"Tissue-relative HDBSCAN: one density core containing {report['hdbscan']['relative']['assigned']:,} points; "
              "the remaining eligible points are unassigned, not identified as a second class. "
              "Core membership changes with parameter choices and omitted cycles.\n\n"
              f"Local-affine spectral analysis: exploratory K={report['spectral']['selected_k']}, "
              f"{report['spectral']['graph']['undirected_edges']:,} sparse edges. "
              f"Agreement with geometry-only labels: adjusted Rand index "
              f"{report['spectral']['geometry_comparison']['ari_all']:.4f} (1 means identical). "
              f"Mean omitted-block prediction improvement over geometry: "
              f"{100*report['spectral']['mean_held_out_rmse_reduction_vs_geometry']:.4f}%.\n\n"
              f"Median major-axis amplitude: total motion {np.median(a['raw_major_amplitude']):.2f} pixels; "
              f"after removing best-fitting translation/rotation {np.median(a['relative_major_amplitude']):.2f} pixels. "
              "Rigid alignment retains local deformation and does not identify camera or actuator motion. "
              "Relative phase can flip by 180 degrees when a point moves less than the common motion; "
              "this does not establish opposite-phase cells.\n\n"
              "Uncertainty: tracking's 64-point reverse audit had a 6.66-pixel median round-trip discrepancy. "
              "This is not a calibrated error SD. Small residual motion requires caution. Four omitted "
              "two-second blocks are sensitivity checks, not independent specimens or validated p-values.\n\n"
              f"Efficiency: complete fitting and diagnostic analysis {report['analysis_seconds']:.2f} seconds, "
              f"four CPU threads, sparse affinity storage {report['spectral']['graph']['csr_bytes']/2**20:.2f} MiB. "
              "No TAP rerun and no dense pairwise matrix. Figures and movie encoding are additional.\n\n"
              "Files: analysis.npz retains fitted coefficients, maps, labels, and stability arrays; "
              "point_groups.csv joins labels to the original point IDs. summary.json records methods, "
              "settings, controls, timings, and hashes. Original tracks and videos are preserved.")
        ypos=.875
        for paragraph in text.split("\n\n"):
            wrapped=textwrap.fill(paragraph,91)
            cover.text(.09,ypos,wrapped,fontsize=10,va="top",linespacing=1.45)
            ypos-=.021*(wrapped.count("\n")+1)+.019
        cover.savefig(figures/"summary.png",dpi=150)
        pdf.savefig(cover)
        plt.close(cover)

        fig,axs=plt.subplots(2,2,figsize=(12,11),constrained_layout=True)
        panels=[("raw_major_amplitude","Total-motion amplitude (pixels)","viridis",None),
                ("relative_major_amplitude","Tissue-relative amplitude (pixels)","viridis",None),
                ("relative_phase","Relative phase to common oscillation (degrees)","twilight",(-180,180)),
                ("relative_rmse","Tissue-relative fit RMS residual (pixels)","magma",None)]
        for ax,(key,title,cmap,limits) in zip(axs.ravel(),panels):
            image_axis(ax,background,title)
            value=a[key].copy()
            select=np.ones(len(sx),bool)
            if key=="relative_phase":
                value=np.rad2deg(value)
                select=a["relative_phase_valid"]
                ax.scatter(sx[~select,0],sx[~select,1],s=2,c=".5",linewidths=0,rasterized=True)
            lo,hi=limits if limits else np.percentile(value,[1,99])
            points=ax.scatter(sx[select,0],sx[select,1],c=value[select],s=3,cmap=cmap,vmin=lo,vmax=hi,linewidths=0,rasterized=True)
            fig.colorbar(points,ax=ax,shrink=.7,extend="both" if not limits else "neither")
        fig.suptitle("Continuous response: 0.5 Hz, acquired timestamps only\nPhase gray below the amplitude/residual gate. Subtracting bulk motion can cause 180-degree phase flips.",fontsize=12)
        fig.savefig(figures/"response_maps.png",dpi=180)
        pdf.savefig(fig)
        plt.close(fig)

        fig,axs=plt.subplots(2,2,figsize=(12,11),constrained_layout=True)
        labels_panels=[("hdbscan_raw_label","HDBSCAN: total motion (one density core)"),
                       ("hdbscan_label","HDBSCAN: tissue-relative motion (small, unstable core)"),
                       ("spectral_label",f"Spectral: exploratory {report['spectral']['selected_k']}-region partition"),
                       ("geometry_only_label","Control: spatial geometry only")]
        for ax,(key,title) in zip(axs.ravel(),labels_panels):
            labels=match_label_numbers(a["spectral_label"],a[key]) if key=="geometry_only_label" else a[key]
            label_map(ax,background,xy,labels,title)
        fig.suptitle("Candidate labels; gray is unassigned/excluded\nGeometry colors matched to spectral labels for comparison; HDBSCAN colors are method-specific.",fontsize=12)
        fig.savefig(figures/"group_maps.png",dpi=180)
        pdf.savefig(fig)
        plt.close(fig)

        fig,axs=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
        for ax,frame,key in [(axs[0,0],"raw","hdbscan_raw_label"),(axs[0,1],"relative","hdbscan_label")]:
            f=a[frame+"_beta"][:,2:].reshape(-1,4)
            center=f.mean(0)
            _,_,vt=np.linalg.svd(f-center,full_matrices=False)
            pc=(f-center)@vt[:2].T
            ax.scatter(pc[:,0],pc[:,1],s=3,c=label_colors(a[key][selected])/255,linewidths=0,rasterized=True)
            ax.set(title=frame.capitalize()+" response coefficients: PCA view",xlabel="PC1 (pixels)",ylabel="PC2 (pixels)")
        cycle_time=np.linspace(0,2,161)
        harmonic=np.column_stack([np.cos(np.pi*cycle_time),np.sin(np.pi*cycle_time)])
        axis=a["common_motion_axis"]
        for ax,key,title in [(axs[1,0],"hdbscan_label","Relative HDBSCAN: fitted response"),
                             (axs[1,1],"spectral_label","Spectral regions: fitted response")]:
            labels=a[key][selected]
            values=a["relative_beta"][:,2:]@axis
            for label in np.unique(labels[labels>=0]):
                curve=values[labels==label]@harmonic.T
                low,median,high=np.percentile(curve,[25,50,75],axis=0)
                color=PALETTE[label%len(PALETTE)]/255
                ax.plot(cycle_time,median,color=color,label=f"Group {label+1}, n={(labels==label).sum()}")
                ax.fill_between(cycle_time,low,high,color=color,alpha=.18)
            ax.set(title=title,xlabel="Time within a 2 s cycle (clip-clock reference)",ylabel="Projected displacement (pixels)")
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        fig.suptitle("Response distributions and group summaries\nShaded bands show point-to-point interquartile spread, not confidence intervals.",fontsize=12)
        fig.savefig(figures/"response_distributions.png",dpi=180)
        pdf.savefig(fig)
        plt.close(fig)

        fig,axs=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
        for key,label,color in [("density_raw","HDBSCAN total",PALETTE[0]/255),
                                ("density","HDBSCAN relative",PALETTE[1]/255),("spectral","Spectral",PALETTE[2]/255)]:
            axs[0,0].plot(np.arange(1,len(folds)+1),[f[key]["ari_all"] for f in folds],"o-",label=label,color=color)
        axs[0,0].set(title="Leave-one-block-out label stability",xlabel="Omitted 2 s block",ylabel="Adjusted Rand index",ylim=(-.05,1.05),xticks=range(1,5))
        axs[0,0].legend(fontsize=8)
        for name,title in [("global_affine","Global affine"),("geometry_affine","Geometry regions"),
                           ("spectral_affine","Spectral regions"),("individual_harmonic","Individual harmonic")]:
            axs[0,1].plot(range(1,5),[f["held_out_rmse_px"][name] for f in folds],"o-",label=title)
        axs[0,1].set(title="Omitted-block prediction (relative motion)",xlabel="Omitted 2 s block",ylabel="Weighted RMS error (pixels)",xticks=range(1,5))
        axs[0,1].legend(fontsize=8)
        axs[1,0].plot(np.arange(1,len(a["spectral_eigenvalues"])+1),a["spectral_eigenvalues"],"o-",label="Motion + geometry")
        axs[1,0].plot(np.arange(1,len(a["geometry_eigenvalues"])+1),a["geometry_eigenvalues"],"x--",label="Geometry only")
        axs[1,0].set(title="Normalized Laplacian spectra",xlabel="Eigenvalue index",ylabel="Eigenvalue")
        axs[1,0].legend(fontsize=8)
        controls=report["spectral"]["parameter_sensitivity"]
        names=[r["name"].replace("_"," ") for r in controls]+["Geometry only","16 px grid"]
        scores=[r["ari_all"] for r in controls]+[report["spectral"]["geometry_comparison"]["ari_all"],report["spectral"]["grid_thinning"]["ari_all"]]
        axs[1,1].barh(names,scores,color=PALETTE[2]/255)
        axs[1,1].set(title="Spectral label agreement with baseline",xlabel="Adjusted Rand index",xlim=(0,1.02))
        fig.suptitle("High stability alone does not establish motion-specific domains\nThe geometry control yields almost the same partition and prediction error.",fontsize=12)
        fig.savefig(figures/"stability_controls.png",dpi=180)
        pdf.savefig(fig)
        plt.close(fig)
    print("Saved report and five scientific figures",flush=True)


def render(root):
    report,a=load(root)
    run=Path(report["run"])
    config=json.loads((run/"run.json").read_text())
    with np.load(run/"tracks.npz",allow_pickle=False) as data:
        tracks,visible,ids=data["tracks"],data["visible"],data["point_id"]
    np.testing.assert_array_equal(ids,a["point_id"])
    source_info=dt.probe(report["source"])
    if source_info!=config["video"]: raise ValueError("Video geometry changed")
    outputs=[]
    for name,key,title,explanation in [
        ("hdbscan","hdbscan_label","HDBSCAN | tissue-relative motion","Small unstable density core | gray = unassigned or excluded"),
        ("spectral","spectral_label",f"Spectral | exploratory {report['spectral']['selected_k']} regions","Geometry control gives nearly identical regions | not cell identities")]:
        destination=root/(name+".mp4")
        if destination.exists(): raise FileExistsError(destination)
        temporary=destination.with_name(name+".partial."+uuid.uuid4().hex+".mp4")
        colors=label_colors(a[key])[:,::-1].copy()
        cap=cv2.VideoCapture(report["source"])
        encoder=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24",
            "-s",f"{source_info['width']}x{source_info['height']}","-r",source_info["fps_fraction"],"-i","pipe:0",
            "-an","-c:v","libx264","-preset","fast","-crf","16","-threads","4","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(temporary)],stdin=subprocess.PIPE)
        start=time.monotonic()
        try:
            for t in range(source_info["frames"]):
                ok,frame=cap.read()
                if not ok: raise RuntimeError("Source decode ended early")
                assigned=a[key]>=0
                paint_points(frame,tracks[:,t],visible[:,t]&~assigned,colors,radius=0)
                paint_points(frame,tracks[:,t],visible[:,t]&assigned,colors,radius=2)
                top=frame.shape[0]-112
                frame[top:,:]=(frame[top:,:]*.15).astype(np.uint8)
                cv2.putText(frame,"0.5 Hz | "+title,(18,top+35),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2,cv2.LINE_AA)
                cv2.putText(frame,explanation,(18,top+68),cv2.FONT_HERSHEY_SIMPLEX,.68,(230,230,230),1,cv2.LINE_AA)
                origin="acquired input" if t%6==0 else "blended input"
                cv2.putText(frame,f"Fixed point labels | frame {t+1}/{source_info['frames']} | {origin}",
                            (18,top+97),cv2.FONT_HERSHEY_SIMPLEX,.6,(210,210,210),1,cv2.LINE_AA)
                if t in (0,source_info["frames"]//2,source_info["frames"]-1):
                    dt.write_image(root/"figures"/f"{name}_{t:04d}.jpg",frame)
                encoder.stdin.write(frame.tobytes())
            if cap.read()[0]: raise RuntimeError("Extra input frames")
            encoder.stdin.close()
            if encoder.wait()!=0: raise RuntimeError("Encoder failed")
            actual=dt.probe(temporary)
            if actual!=source_info: raise RuntimeError("Encoded video metadata mismatch")
            os.link(temporary,destination)
            temporary.unlink()
        except BaseException:
            if encoder.poll() is None: encoder.kill()
            encoder.wait()
            temporary.unlink(missing_ok=True)
            raise
        finally:
            cap.release()
        item=dict(video=destination.name,sha256=dt.sha256(destination),metadata=actual,label_array=key,
                  analysis_sha256=dt.sha256(root/"analysis.npz"),tracks_sha256=report["tracks_sha256"],
                  source_sha256=report["source_sha256"],render_seconds=time.monotonic()-start)
        outputs.append(item)
        print(f"Verified {destination}: {actual['frames']} frames, {item['render_seconds']:.1f}s",flush=True)
    dt.atomic_json(root/"rendering.json",dict(outputs=outputs,position_source="Direct saved TAP predictions at all 379 input frames",
                                             color_source="Fixed per-point candidate labels; labels are not cell identities"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("plots","render"))
    parser.add_argument("analysis",type=Path)
    args=parser.parse_args()
    {"plots":plots,"render":render}[args.command](args.analysis)


if __name__=="__main__":
    main()
