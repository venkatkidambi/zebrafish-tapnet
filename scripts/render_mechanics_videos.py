"""Heatmap overlays of saved native-crop mechanics, with explicit time semantics.

No tracking or deformation refit. Instantaneous scalars come from saved F;
non-affine residuals are evaluated at that saved fit. Cycle summaries are carried
by the existing trajectories and remain constant for each material sample.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
os.environ.setdefault("MPLCONFIGDIR","/tmp/zebrafish-matplotlib-cache")
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from matplotlib import colormaps
from threadpoolctl import threadpool_limits
import dense_track as dt
import motion_features as mf
import full_tissue_mechanics as fm
import track_full_tissue as ft
from check_full_tissue import load_condition

ROOT=Path("output/native_crop/0p5_hz_full_tissue")
RADII=(32,48,64)
PANEL_H=632
OVERLAY_OPACITY=.45
MAX_SAMPLE_DISTANCE=12.


def finite_fields(f):
    """Column-vector F; Green E is referred to the initial image axes."""
    e=.5*(np.swapaxes(f,-1,-2)@f-np.eye(2))
    area=f[...,0,0]*f[...,1,1]-f[...,0,1]*f[...,1,0]-1
    mean=.5*(e[...,0,0]+e[...,1,1])
    half_gap=np.hypot(.5*(e[...,0,0]-e[...,1,1]),e[...,0,1])
    rotation=np.degrees(np.arctan2(f[...,1,0]-f[...,0,1],f[...,0,0]+f[...,1,1]))
    return dict(strain_magnitude=100*np.sqrt(np.sum(e*e,axis=(-1,-2))),exx=100*e[...,0,0],
        eyy=100*e[...,1,1],exy=100*e[...,0,1],principal_max=100*(mean+half_gap),
        principal_min=100*(mean-half_gap),area=100*area,rotation=rotation)


def residual_at_saved_fit(points,weights,mats,f,radius,valid):
    """Weighted free-intercept residual using sparse sufficient moments; no fit.

    Q=sum w rr^T; H=sum w r u^T; b=radius*(F-I)^T.
    SSE = sum w||u-mean(u)||^2 - 2<b,H> + <b,Qb>.
    Both r and u are centered with the same neighborhood weights.
    """
    w0,wx,wy,wxx,wxy,wyy=mats
    w=weights*weights[:,:1];u=points-points[:,:1]
    total=w0@w;den=np.maximum(total,1e-30)
    sx,sy=wx@w,wy@w;spatial=np.stack([sx,sy],axis=-1)
    q=np.empty((*weights.shape,2,2));q[...,0,0]=wxx@w;q[...,1,1]=wyy@w
    q[...,0,1]=q[...,1,0]=wxy@w
    q-=spatial[..., :,None]*spatial[...,None,:]/den[...,None,None]
    h=np.empty_like(q);sse=np.zeros_like(weights)
    for j in range(2):
        su=w0@(w*u[...,j]);sse+=w0@(w*u[...,j]**2)-su*su/den
        h[...,0,j]=wx@(w*u[...,j])-sx*su/den
        h[...,1,j]=wy@(w*u[...,j])-sy*su/den
    b=radius*np.swapaxes(f-np.eye(2),-1,-2)
    sse-=2*np.sum(b*h,axis=(-1,-2))
    sse+=np.sum(b*(q@b),axis=(-1,-2))
    d2=sse/den
    if np.any(d2[valid]<-1e-6):raise ArithmeticError("Negative saved-fit residual beyond roundoff")
    d2=np.maximum(d2,0);d2[~valid]=np.nan
    return d2


def time_indices(k,factor=6,count=64):
    lo=min(k//factor,count-1);a=(k%factor)/factor;hi=min(lo+1,count-1)
    if a==0:hi=lo
    return lo,hi,a


def interpolate(values,lo,hi,a):
    return values[:,lo] if lo==hi else (1-a)*values[:,lo]+a*values[:,hi]


def bounded_lookup(xy,visible,grid,max_distance=MAX_SAMPLE_DISTANCE):
    """Nearest existing source selected by the caller, within a strict bound.

    Callers pass the field's finite, numerically valid and visible sources.
    Values are copied from an actual source; no average or new estimate is made.
    """
    ids=np.flatnonzero(visible & np.isfinite(xy).all(1))
    if not len(ids):return np.zeros(grid.shape[0],np.int16),np.zeros(grid.shape[0],bool)
    distance,index=cKDTree(xy[ids]).query(grid,workers=2)
    return ids[index].astype(np.int16),distance<=max_distance


def scalar_spec(key,title,unit,values,mask,radius=48,cmap="magma",signed=False,group=None,limits=None,note="Cycle-wide summary; carried with tissue"):
    return dict(key=key,title=title,unit=unit,values=values,mask=mask,radius=radius,cmap=cmap,
                signed=signed,group=group or key,limits=limits,note=note)


def prepare(root):
    started=time.monotonic();mroot=root/"mechanics"
    summary=json.loads((mroot/"summary.json").read_text());ft.verify_hashes(summary["input_sha256"])
    for name,digest in summary["output_sha256"].items():
        if dt.sha256(mroot/name)!=digest:raise ValueError(f"Saved mechanics changed: {name}")
    record=json.loads((root/"dense/acquired/verification.json").read_text())
    for name,digest in record["output_sha256"].items():
        if dt.sha256(root/"dense/acquired"/name)!=digest:raise ValueError(f"Tracking artifact changed: {name}")
    selection=dict(np.load(root/"selection.npz"));n=len(selection["point_id"]);pixel=json.loads((root/"preparation.json").read_text())["pixel_um"]
    selection["tissue_allowance"]=np.stack([ndi.distance_transform_edt(~m)<=8 for m in selection["tissue_masks"]])
    tracked=load_condition(root,"dense","acquired","baseline",True)
    np.testing.assert_array_equal(tracked["selection_index"],np.arange(n))
    data={r:dict(np.load(mroot/f"radius{r}.npz")) for r in RADII}
    local_valid={r:np.zeros((n,64),bool) for r in RADII};f=np.full((n,64,2,2),np.nan);d2=np.full((n,64),np.nan)
    residual_checks=[]
    for tile,base in enumerate(load_condition(root,"dense","acquired","baseline")):
        ids=base["selection_index"];take=selection["owner_tile"][ids]==tile;ii=ids[take]
        for radius in RADII:
            saved=dict(np.load(mroot/f"radius{radius}_tile{tile}.npz"))
            np.testing.assert_array_equal(saved["selection_index"],ids);local_valid[radius][ii]=saved["valid"][take]
            if radius!=48:continue
            f[ii]=saved["F"][take]
            reconstructed=.5*(saved["F"].swapaxes(-1,-2)@saved["F"]-np.eye(2))
            np.testing.assert_allclose(reconstructed,saved["E"],atol=1e-12,rtol=1e-12,equal_nan=True)
            w=fm.observation_weights(base,selection,True)
            mats=mf.operators(base["tracks"][:,0].astype(float),radius)
            residual=residual_at_saved_fit(base["tracks"],w,mats,saved["F"],radius,saved["valid"])
            d2[ii]=residual[take]
            ww=w*saved["valid"];rms=np.sqrt(np.nansum(ww*residual,axis=1)/np.maximum(ww.sum(1),1e-30))
            enough=saved["valid"].mean(1)>=.9
            np.testing.assert_allclose(rms[enough],saved["nonaffine_rms_px"][enough],atol=2e-7,rtol=1e-7)
            # Direct independent residual evaluation for spread-out real samples.
            samples=np.argwhere(saved["valid"])
            for i,t in samples[np.linspace(0,len(samples)-1,12,dtype=int)]:
                delta=base["tracks"][:,0]-base["tracks"][i,0];dist=np.linalg.norm(delta,axis=1)
                use=(dist>0)&(dist<=radius)&(w[:,0]>0)&(w[:,t]>0)
                weight=np.exp(-2*(dist[use]/radius)**2)*w[use,0]*w[use,t]
                ref=base["tracks"][use,0];cur=base["tracks"][use,t]
                ref=ref-np.average(ref,axis=0,weights=weight);cur=cur-np.average(cur,axis=0,weights=weight)
                error=cur-ref@saved["F"][i,t].T
                brute=np.average(np.sum(error*error,axis=1),weights=weight)
                np.testing.assert_allclose(brute,residual[i,t],atol=2e-7,rtol=1e-7)
                residual_checks.append(dict(tile=tile,local_index=int(i),frame=int(t),direct_d2=float(brute),sparse_d2=float(residual[i,t])))
    print(f"Saved fields loaded; 48 direct residual checks passed; {time.monotonic()-started:.1f}s",flush=True)
    return selection,tracked,data,local_valid,f,d2,pixel,residual_checks


def descriptive_summaries(data,global_area,times):
    """Expose defined coefficients without promoting them to validated results."""
    d=data[48];beta=d["strain_beta"][:,2:]
    phase=np.arange(128)*2*np.pi/128
    packed=np.einsum("ta,nad->ntd",np.c_[np.cos(phase),np.sin(phase)],beta)
    tensor=np.zeros((*packed.shape[:2],2,2));tensor[...,0,0]=packed[...,0]
    tensor[...,1,1]=packed[...,1];tensor[...,0,1]=tensor[...,1,0]=packed[...,2]/np.sqrt(2)
    eig,vec=np.linalg.eigh(np.nan_to_num(tensor));peak=eig[...,1].argmax(1);ii=np.arange(len(beta))
    axis=np.degrees(np.arctan2(vec[ii,peak,1,1],vec[ii,peak,0,1]))%180
    defined=np.isfinite(beta).all((1,2)) & ((eig[ii,peak,1]-eig[ii,peak,0])>1e-10)
    axis[~defined]=np.nan
    g=np.linalg.lstsq(mf.basis(times),global_area,rcond=None)[0]
    local_phase=np.degrees(np.arctan2(d["area_beta"][:,3,0],d["area_beta"][:,2,0]))
    global_phase=np.degrees(np.arctan2(g[3],g[2]))
    area_phase=(local_phase-global_phase+180)%360-180
    area_phase[(d["area_amplitude"]<=1e-10)|~np.isfinite(d["area_amplitude"])]=np.nan
    for values,saved,circular in [(axis,d["extension_axis_deg"],180),(area_phase,d["area_phase_relative_to_global_deg"],360)]:
        good=np.isfinite(saved);difference=(values[good]-saved[good]+circular/2)%circular-circular/2
        np.testing.assert_allclose(difference,0,atol=1e-9,rtol=0)
    floors={r:np.fmax.reduce([data[r][k] for k in ["origin_error","control_error","confidence_error","context_error"]]) for r in RADII}
    for r in RADII:
        good=np.isfinite(data[r]["floor"])
        np.testing.assert_allclose(floors[r][good],data[r]["floor"][good],atol=1e-12,rtol=1e-12)
    area_floor=np.fmax.reduce([d[k] for k in ["area_origin_error","area_control_error","area_confidence_error","area_context_error"]])
    good=np.isfinite(d["area_floor"]);np.testing.assert_allclose(area_floor[good],d["area_floor"][good],atol=1e-12,rtol=1e-12)
    return dict(axis=axis,area_phase=area_phase,floors=floors,area_floor=area_floor)


def specifications(data,local_valid,f,d2,pixel,reference_tissue,derived,previous_scalars=None):
    instantaneous=finite_fields(f);instantaneous["nonaffine"]=np.sqrt(d2)*pixel
    valid=reference_tissue[:,None]&local_valid[48];specs={}
    descriptions=[("strain_magnitude","Green strain magnitude","%","magma",False,"instant_norm"),
        ("exx","Green Exx: reference x","%","coolwarm",True,"instant_components"),
        ("eyy","Green Eyy: reference y","%","coolwarm",True,"instant_components"),
        ("exy","Green Exy: tensor shear","%","coolwarm",True,"instant_components"),
        ("principal_max","Maximum principal Green strain","%","coolwarm",True,"instant_principal"),
        ("principal_min","Minimum principal Green strain","%","coolwarm",True,"instant_principal"),
        ("area","Projected area change","%","coolwarm",True,"instant_area"),
        ("rotation","Local polar rotation","deg","coolwarm",True,"instant_rotation"),
        ("nonaffine","Non-affine residual RMS","um","magma",False,"instant_nonaffine")]
    for key,title,unit,cmap,signed,group in descriptions:
        note="All locally valid fits; descriptive, not control-qualified"
        if key=="rotation":note="Positive = clockwise in image; includes bulk rotation"
        if key=="nonaffine":note="Residual after affine fit; includes tracking error"
        specs[key]=scalar_spec(key,title,unit,instantaneous[key],valid,cmap=cmap,signed=signed,group=group,note=note)
    for radius in RADII:
        d=data[radius]
        for field,title,scale,unit,group,cmap in [("signal","Strain cycle-response RMS",100,"%","cycle_strain","magma"),
            ("floor","Available-control strain floor",100,"%","cycle_strain","magma"),
            ("rotation_amplitude_deg","Rotation oscillation amplitude",1,"deg","rotation_amplitude","magma"),
            ("nonaffine_rms_px","Non-affine RMS across recording",pixel,"um","nonaffine_rms","magma")]:
            key=f"r{radius}_{field}"
            values=derived["floors"][radius] if field=="floor" else d[field]
            specs[key]=scalar_spec(key,title,unit,values*scale,reference_tissue,radius,cmap=cmap,group=group,
                note="All finite saved summaries; qualification is separate")
        key=f"r{radius}_qualified_strain"
        specs[key]=scalar_spec(key,"Strain response: all fitted estimates","%",100*d["signal"],reference_tissue,radius,group="cycle_strain",
            note="Grey dots mark samples lacking complete qualification")
        specs[key]["qualification"]=d["supported_response"]
    d=data[48];category=np.zeros(len(d["signal"]),np.uint8)
    category[d["provisional_response"]&(d["context_count"]==0)]=1
    category[d["supported_response"]]=2;category[d["supported_heterogeneity"]]=3
    specs["reliability"]=scalar_spec("reliability","Cycle-response reliability","category",category,reference_tissue,limits=(0,3),cmap="category",note="Grey: unqualified | purple: no second-window check")
    for key,field,title in [("area_amplitude","area_amplitude","Area oscillation amplitude: all fits"),
        ("area_floor","area_floor","Available-control area floor"),
        ("area_qualified","area_amplitude","Area amplitude + qualification marks")]:
        values=derived["area_floor"] if field=="area_floor" else d[field]
        specs[key]=scalar_spec(key,title,"%",100*values,reference_tissue,group="cycle_area")
    specs["area_qualified"]["qualification"]=d["area_phase_qualified"]
    specs["area_phase"]=scalar_spec("area_phase","Fitted area phase: exploratory","deg",derived["area_phase"],reference_tissue,
        cmap="twilight_shifted",limits=(-180,180),note="All defined fits; grey dots: phase not qualified")
    specs["area_phase"]["qualification"]=d["area_phase_qualified"]
    amplitudes=np.linalg.norm(d["strain_beta"][:,2:],axis=1);amplitudes[:,2]/=np.sqrt(2)
    for j,title in enumerate(["Exx oscillation amplitude","Eyy oscillation amplitude","Exy tensor-shear amplitude"]):
        key=f"component_amplitude{j}";specs[key]=scalar_spec(key,title,"%",100*amplitudes[:,j],reference_tissue,group="cycle_components")
    for key,title,field in [("peak_extension","Peak principal oscillatory extension","extension"),("peak_compression","Peak principal oscillatory compression","compression")]:
        specs[key]=scalar_spec(key,title,"%",100*d[field],reference_tissue,cmap="coolwarm",signed=True,group="cycle_principal")
    specs["extension_axis"]=scalar_spec("extension_axis","Fitted extension axis: exploratory","deg",derived["axis"],reference_tissue,
        cmap="twilight",limits=(0,180),note="Initial axes; grey dots: direction not qualified")
    specs["extension_axis"]["qualification"]=d["supported_response"]&np.isfinite(d["extension_axis_deg"])
    videos=[("01_strain_magnitude",["strain_magnitude"],1),
        ("02_strain_components",["exx","eyy","exy"],3),
        ("03_principal_strains",["principal_max","principal_min"],2),
        ("04_projected_area",["area"],1),("05_rotation",["rotation"],1),("06_nonaffine_residual",["nonaffine"],1),
        ("07_cycle_response_and_reliability",["r48_signal","r48_floor","reliability"],3),
        ("08_strain_scale_comparison",[f"r{r}_qualified_strain" for r in RADII],3),
        ("09_rotation_amplitude_scales",[f"r{r}_rotation_amplitude_deg" for r in RADII],3),
        ("10_nonaffine_rms_scales",[f"r{r}_nonaffine_rms_px" for r in RADII],3),
        ("11_area_response_summary",["area_amplitude","area_floor","area_qualified","area_phase"],2),
        ("12_strain_response_summary",["component_amplitude0","component_amplitude1","component_amplitude2","peak_extension","peak_compression","extension_axis"],3)]
    used=set(k for _,panels,_ in videos for k in panels);specs={k:s for k,s in specs.items() if k in used}
    groups={}
    for key,s in specs.items():
        mask=np.broadcast_to(s["mask"],s["values"].shape) if s["values"].ndim==1 else s["mask"]
        vals=s["values"][mask & np.isfinite(s["values"])]
        if not len(vals):raise ValueError(f"Empty saved field {key}")
        s["source_min"]=float(vals.min());s["source_max"]=float(vals.max());s["source_count"]=len(vals)
        if s["limits"] is None:groups.setdefault(s["group"],[]).append(np.abs(vals) if s["signed"] else vals)
    limits={group:max(float(np.percentile(np.concatenate(vals),99)),1e-8) for group,vals in groups.items()}
    for s in specs.values():
        if previous_scalars and s["key"] in previous_scalars:
            s["limits"]=tuple(previous_scalars[s["key"]]["limits"])
        elif s["limits"] is None:
            vmax=limits[s["group"]];s["limits"]=(-vmax,vmax) if s["signed"] else (0,vmax)
        if s["cmap"]=="category":s["lut"]=np.array([[115,115,115],[211,155,182],[204,201,53],[96,221,255]],np.uint8)
        else:s["lut"]=np.uint8(colormaps[s["cmap"]](np.linspace(0,1,256))[:,:3][:,::-1]*255)
    return specs,videos


def cache_display(root,selection):
    """Decode source frames and tissue silhouettes once for all heatmaps."""
    start=time.monotonic();info=dt.probe(root/"context/0p5_hz.mkv")
    if (info["width"],info["height"],info["frames"])!=(800,800,379):raise ValueError("Unexpected context video")
    frames=np.empty((379,512,512,3),np.uint8);tissue_bits=np.empty((379,512*512//8),np.uint8)
    signed=[]
    for mask in selection["tissue_masks"]:
        distance=ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)
        signed.append(distance[144:656,144:656].astype(np.float32))
    signed=np.stack(signed)
    cap=cv2.VideoCapture(str(root/"context/0p5_hz.mkv"))
    for k in range(379):
        ok,frame=cap.read();assert ok;frames[k]=frame[144:656,144:656]
        lo,hi,a=time_indices(k)
        tissue=(signed[lo] if lo==hi else (1-a)*signed[lo]+a*signed[hi])>0
        tissue_bits[k]=np.packbits(tissue)
        if k%120==0:print(f"Shared frame/raster cache {k+1}/379; {time.monotonic()-start:.1f}s",flush=True)
    assert not cap.read()[0];cap.release()
    return frames,tissue_bits,info


def draw_text(canvas,text,xy,scale=.37,color=(235,235,235)):
    cv2.putText(canvas,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def panel(background,index,near,tissue,values,mask,spec,pixel,xy,visible):
    v=values[index];accepted=near & mask[index] & np.isfinite(v)
    vmin,vmax=spec["limits"]
    if spec["cmap"]=="category":code=np.nan_to_num(v).astype(np.uint8)
    else:code=np.uint8(np.clip(np.nan_to_num((v-vmin)/(vmax-vmin)),0,1)*255)
    color=cv2.resize(spec["lut"][code],(512,512),interpolation=cv2.INTER_NEAREST)
    shown=cv2.resize(accepted.astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST).astype(bool)&tissue
    clipped=accepted & ((v<vmin)|(v>vmax))
    clipped=cv2.resize(clipped.astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST).astype(bool)&tissue
    image=background.copy();blend=cv2.addWeighted(background,1-OVERLAY_OPACITY,color,OVERLAY_OPACITY,0);image[shown]=blend[shown]
    unavailable=visible & (~mask|~np.isfinite(values))
    unqualified=visible & mask & np.isfinite(values) & ~spec.get("qualification",np.ones(len(values),bool))
    marked=unavailable|unqualified
    ij=np.floor(xy).astype(int);inside=((ij>=0)&(ij<512)).all(1);marked &= inside
    dots=np.zeros((512,512),np.uint8);dots[ij[marked,1],ij[marked,0]]=1
    dots=cv2.dilate(dots,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))).astype(bool)&tissue
    image[dots]=np.rint(.55*image[dots]+.45*175).astype(np.uint8)
    canvas=np.zeros((PANEL_H,512,3),np.uint8);canvas[30:542]=image
    draw_text(canvas,spec["title"],(8,21),.48)
    if spec["cmap"]=="category":
        for j,label in enumerate(["unqualified","no context","passes controls","spatial contrast"]):
            x=8+j*126;cv2.rectangle(canvas,(x,555),(x+12,567),tuple(map(int,spec["lut"][j])),-1)
            draw_text(canvas,label,(x+16,565),.28)
        draw_text(canvas,"Categories describe the full-cycle tests",(8,587),.36)
    else:
        bar=spec["lut"][np.linspace(0,255,464).astype(np.uint8)][None]
        canvas[553:568,24:488]=cv2.resize(bar,(464,15),interpolation=cv2.INTER_NEAREST)
        capped=spec["cmap"] not in ("twilight","twilight_shifted")
        left=("<= " if capped and vmin<0 else "")+f"{vmin:.3g}"
        right=(">= " if capped else "")+f"{vmax:.3g} {spec['unit']}"
        draw_text(canvas,left,(10,587),.37);draw_text(canvas,right,(355,587),.37)
        if vmin<0<vmax:draw_text(canvas,"0",(250,587),.37)
    draw_text(canvas,f"Gauge diameter {2*spec['radius']*pixel:.1f} um | saturated pixels: {clipped.sum()}",(8,607),.35)
    draw_text(canvas,spec["note"],(8,625),.31)
    finite=values[mask&np.isfinite(values)]
    stats=dict(colored_pixels=int(shown.sum()),tissue_pixels=int(tissue.sum()),
        tissue_coverage_fraction=float(shown.sum()/max(tissue.sum(),1)),saturated_pixels=int(clipped.sum()),
        tracked_without_value=int((unavailable&inside).sum()),unqualified_markers=int((unqualified&inside).sum()),grey_marker_pixels=int(dots.sum()),
        source_min=float(finite.min()) if len(finite) else None,source_max=float(finite.max()) if len(finite) else None)
    return canvas,stats


def render(root,replace=False):
    start=time.monotonic();cv2.setNumThreads(4)
    out=root/"mechanics/mechanics_videos"
    if (out/"manifest.json").exists() and not replace:raise FileExistsError("Use --replace to regenerate these videos")
    out.mkdir(exist_ok=True)
    previous=json.loads((out/"manifest.json").read_text()) if (out/"manifest.json").exists() else None
    previous_digest=dt.sha256(out/"manifest.json") if previous else None
    previous_coverage={}
    if (out/"frame_statistics.csv").exists():
        with (out/"frame_statistics.csv").open() as handle:
            for row in csv.DictReader(handle):
                previous_coverage.setdefault(row["panel"],[]).append(int(row["colored_pixels"]))
    selection,tracked,data,local_valid,f,d2,pixel,residual_checks=prepare(root)
    global_area=np.load(root/"mechanics/global.npz")["baseline_area"]
    derived=descriptive_summaries(data,global_area,selection["times"])
    specs,videos=specifications(data,local_valid,f,d2,pixel,selection["reference_tissue"],derived,previous["scalar_records"] if previous else None)
    frames,tissue_bits,info=cache_display(root,selection)
    cv2.setNumThreads(1);stats=[];video_records={};outputs=[];lookup_cache={}
    yy,xx=np.mgrid[1:512:2,1:512:2];grid=np.c_[xx.ravel(),yy.ravel()].astype(float)
    visible=tracked["visible"]&(tracked["model_edge_distance"]>=16)&selection["reference_tissue"][:,None]
    dt.atomic_npz(out/"descriptive_fields.npz",area_phase_deg=derived["area_phase"],extension_axis_deg=derived["axis"],
        area_available_floor=derived["area_floor"],**{f"r{r}_available_floor":derived["floors"][r] for r in RADII})
    outputs.append(out/"descriptive_fields.npz")
    # Three single-thread encoders bound CPU use. Each distinct finite-source
    # mask has one bounded lookup per frame, shared by all matching panels.
    for start_video in range(0,len(videos),3):
        batch=videos[start_video:start_video+3];encoders=[]
        try:
            for name,keys,cols in batch:
                rows=(len(keys)+cols-1)//cols;shape=(512*cols,PANEL_H*rows+66)
                path=out/f"{name}.partial.mp4"
                encoder=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24",
                    "-s",f"{shape[0]}x{shape[1]}","-r",info["fps_fraction"],"-i","pipe:0","-an",
                    "-c:v","libx264","-preset","fast","-crf","18","-threads","1","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(path)],stdin=subprocess.PIPE)
                encoders.append((encoder,path,name,keys,cols,shape))
            for k in range(379):
                lo,hi,a=time_indices(k);seconds=(1-a)*selection["times"][lo]+a*selection["times"][hi]
                xy=interpolate(tracked["tracks"],lo,hi,a);shown_tracks=visible[:,lo]&visible[:,hi]
                instant=finite_fields(interpolate(f,lo,hi,a))
                instant["nonaffine"]=interpolate(np.sqrt(d2)*pixel,lo,hi,a)
                tissue=np.unpackbits(tissue_bits[k]).reshape(512,512).astype(bool)
                for encoder,path,name,keys,cols,shape in encoders:
                    canvas=np.zeros((shape[1],shape[0],3),np.uint8)
                    for p,key in enumerate(keys):
                        s=specs[key]
                        if s["values"].ndim==2:
                            values=instant[key];mask=s["mask"][:,lo]&s["mask"][:,hi]
                        else:values=s["values"];mask=s["mask"]
                        pool=shown_tracks&mask&np.isfinite(values)
                        cache_key=(k,np.packbits(pool).tobytes())
                        if cache_key not in lookup_cache:
                            nearest,coverage=bounded_lookup(xy,pool,grid)
                            nearest[~coverage]=-1
                            lookup_cache[cache_key]=nearest.reshape(256,256)
                        cached=lookup_cache[cache_key];coverage=cached>=0;index=np.maximum(cached,0)
                        result,measure=panel(frames[k],index,coverage,tissue,values,mask,s,pixel,xy,shown_tracks)
                        y=(p//cols)*PANEL_H;x=(p%cols)*512;canvas[y:y+PANEL_H,x:x+512]=result
                        stats.append(dict(video=name,panel=key,display_frame=k,time_s=float(seconds),acquired=(k%6==0),**measure))
                    y=shape[1]-66
                    draw_text(canvas,f"0.5 Hz | time {seconds:.3f} s | display frame {k}/378",(8,y+17),.41)
                    mode="Acquired image and acquired mechanics" if k%6==0 else "Blended image and interpolated display geometry; no additional measurement"
                    draw_text(canvas,mode,(8,y+36),.33 if cols==1 else .40)
                    draw_text(canvas,"45% overlay | grey dots: no value / not qualified | uncolored: no nearby value",(8,y+55),.31 if cols==1 else .40)
                    encoder.stdin.write(canvas.tobytes())
                    if k==84:
                        preview=out/f"{name}_preview.png";dt.write_image(preview,canvas);outputs.append(preview)
                if k%120==0:print(f"Video batch {start_video//3+1}/4, frame {k+1}/379; {time.monotonic()-start:.1f}s",flush=True)
            for encoder,path,name,keys,cols,shape in encoders:
                encoder.stdin.close()
                if encoder.wait()!=0:raise RuntimeError(f"Encoder failed: {name}")
                video=dt.probe(path)
                assert (video["width"],video["height"],video["frames"])==(*shape,379)
                assert abs(video["fps"]-info["fps"])<1e-8
                final=out/f"{name}.mp4";path.replace(final);outputs.append(final)
                video_records[name]=dict(panels=keys,columns=cols,video=video)
        finally:
            for encoder,*_ in encoders:
                if encoder.poll() is None:encoder.kill();encoder.wait()
    with (out/"frame_statistics.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
    outputs.append(out/"frame_statistics.csv")
    scalar_records={key:{k:v for k,v in s.items() if k not in ("values","mask","lut","qualification")} for key,s in specs.items()}
    inputs=[Path(__file__),Path(mf.__file__),Path(fm.__file__),Path(ft.__file__),Path(dt.__file__),Path("scripts/check_full_tissue.py"),
        root/"preparation.json",root/"selection.npz",root/"context/0p5_hz.mkv",root/"mechanics/summary.json",root/"mechanics/global.npz",
        root/"dense/acquired/verification.json",*[root/"dense/acquired"/f"baseline_tile{k}.npz" for k in range(4)],
        *sorted((root/"mechanics").glob("radius*.npz"))]
    notes="""NATIVE 0.5 HZ MECHANICS VIDEO OVERLAYS

01_strain_magnitude: instantaneous Frobenius norm of Green strain, not cycle RMS.
02_strain_components: instantaneous Exx, Eyy and tensor shear Exy (not 2*Exy).
03_principal_strains: instantaneous maximum and minimum principal Green strains.
04_projected_area: det(F)-1, percent relative to frame zero; not tissue volume.
05_rotation: local polar rotation, degrees relative to frame zero, positive CLOCKWISE
in image coordinates (x right, y down). Includes bulk rotation. This is not vorticity.
06_nonaffine_residual: neighborhood RMS remaining after its affine deformation and
free translation, micrometers. Computed from the SAVED fit, not a new fit; not energy.

07_cycle_response_and_reliability: full-record strain harmonic RMS, AVAILABLE-control floor
and reliability classes. Grey unqualified; purple lacks a second-window comparison;
cyan passes complete strain controls; yellow passes repeatable spatial-contrast checks.
08_strain_scale_comparison: all fitted strain RMS at 13.5 / 20.3 / 27.0 um;
grey dots mark sources that do not pass the original complete qualification.
09_rotation_amplitude_scales: full-record 0.5Hz angular amplitudes at the three scales.
10_nonaffine_rms_scales: full-record residual RMS at the three scales.
11_area_response_summary: all area amplitudes, available-control floor, amplitude
with qualification marks, and exploratory fitted phase relative to the global IMAGE
response. Positive phase is later. Grey dots identify phase lacking qualification.
12_strain_response_summary: Exx/Eyy/Exy amplitudes; principal first-harmonic extrema;
exploratory mathematically defined extension axis at peak, in INITIAL reference axes.
Grey dots flag directions lacking the original statistical/control qualification.

TIME SEMANTICS
Videos 01-06 vary with time. Videos 07-12 carry constant full-record summary values
with each tracked sample; changing color patterns there reflect movement/visibility,
not new time-dependent estimates of amplitude, phase or reliability.

All videos retain the original 512x512 native field in every panel. The 20.3um
neighborhood diameter is primary. Headers/legends are outside the image. There are
379 display frames using the original C++ blends and original playback rate. Only
64 acquired observations underpin the analysis. Intermediate positions and F are
linearly interpolated for display; strain/area/rotation are computed from interpolated
F so their finite-deformation relationships remain consistent. Residual RMS is
interpolated directly. Both acquired endpoints must pass the relevant validity gates.
No invalid endpoint is bridged and no temporal extrapolation is used.

SPATIAL DISPLAY AND COLOR — DENSER DESCRIPTIVE VIEW
Overlay opacity is 45%; original image contribution is 55%.
All confident, edge-qualified, reference-tissue tracks are eligible sources, including
the recorded surrounding context. Instantaneous maps require their actual saved
per-frame local-fit validity, but not whole-record acceptance or response-above-noise
qualification. Basic fit gates (neighbor count, conditioning, positive Jacobian) are
unchanged. Full-record maps use all finite saved fits without filtering out estimates
that fail control tests. Those tests remain unchanged in the reliability panel.

Each raster bin copies the EXACT scalar from its nearest existing valid, visible
source for that field, at most 12 native pixels away (about 2.54um). No new point
trajectory or scalar is estimated, averaged, fabricated or extrapolated in time.
This nearest-source footprint is display interpolation, not a measurement at every
colored pixel. Missing individual centers no longer block nearby valid footprints.
The 2px display raster is expanded to native pixels and clipped to the tissue mask.
The mask is exact at acquired frames; signed-distance interpolation supplies the
intermediate display mask. If no valid source is within 12px, the background stays
uncolored. Grey dots show available tracks with no value, or sources lacking the
qualification named in the panel. Literally gap-free values cannot be guaranteed
without inventing support; remaining unsupported areas are deliberately retained.

Color scales are fixed over the entire recording and shared across comparable
panels. The previous video's limits are retained to allow comparison despite the
expanded source cohort (originally pooled 99th percentiles, absolute for signed
fields). Rare tails saturate. <=/>= labels and per-panel saturated-pixel counts
make this explicit. Exact source minima/maxima and limits are in manifest.json;
per-frame extrema, colored pixels and saturation counts are in frame_statistics.csv.
Phase and axial-direction colors use their complete cyclic ranges. No values in
the original mechanics results are changed or discarded.

VALIDITY AND INTERPRETATION
Instantaneous videos show all available locally valid estimates, including estimates
without complete control support, with acquired-frame local-fit validity and tracking
confidence/edge gates. Cycle-wide strain acceptance does NOT validate every instant,
individual component, rotation or non-affine residual. Rotation/non-affine maps
remain exploratory. Original feature-specific masks are preserved for qualification
marks and the reliability panel, rather than removing those samples from heatmaps.
Previously masked phase and axis values are calculated from the already fitted
coefficients, not newly fitted: phases require nonzero amplitude; axes require a
nonzero principal gap. All originally qualified phase/axis values match exactly.
These extra angles can be unstable or dominated by noise and are explicitly labeled
exploratory; exact undefined cases stay unavailable. Available-control floors use
the maximum available component; missing checks are not zero-valued passing tests.
An available-only floor is a lower bound on uncertainty when checks are missing.
Gaps are unavailable values, not zero strain;
their borders need not be biological boundaries. One 2D optical section, overlapping
neighborhoods, no new single-cell identities, stress, stiffness, viscosity or forces.

EFFICIENCY AND REPRODUCIBILITY
No GPU inference, tracking rerun or mechanics refit. Saved F is checked against saved
E. Residuals use sparse moments at saved F, agree with the saved time-RMS summaries,
and pass 48 independent direct neighborhood calculations. Video frames and bounded
spatial lookups are cached in RAM per distinct source mask and reused across panels.
At most three single-thread encoders run simultaneously. Source/output SHA256 records,
per-frame coverage and saturation counts are retained. The twelve requested videos
and their previews are overwritten; original tracking and mechanics data are unchanged.
"""
    (out/"README.txt").write_text(notes);outputs.append(out/"README.txt")
    coverage_comparison={}
    for key in specs:
        rr=[r for r in stats if r["panel"]==key];tissue=np.array([r["tissue_pixels"] for r in rr])
        current=np.array([r["tissue_coverage_fraction"] for r in rr]);old=previous_coverage.get(key)
        coverage_comparison[key]=dict(current_mean=float(current.mean()),current_minimum=float(current.min()),
            previous_mean=float(np.mean(np.array(old)/tissue)) if old and len(old)==len(rr) else None,
            previous_minimum=float(np.min(np.array(old)/tissue)) if old and len(old)==len(rr) else None)
    manifest=dict(seconds=time.monotonic()-start,pixel_um=pixel,source_observations=64,display_frames=379,
        primary_radius_px=48,heatmap_raster_step_px=2,maximum_sample_distance_px=MAX_SAMPLE_DISTANCE,opacity=OVERLAY_OPACITY,
        coverage_comparison=coverage_comparison,lookup_cache_entries=len(lookup_cache),
        instantaneous_source_observations=int((local_valid[48]&selection["reference_tissue"][:,None]).sum()),
        previous_render=dict(manifest_sha256=previous_digest,opacity=previous["opacity"] if previous else None,
            retained_color_limits={key:list(s["limits"]) for key,s in specs.items()}),
        source_policy="All finite saved local fits; confidence/edge and local numerical gates unchanged. Full-record acceptance is shown separately. Bounded nearest VALID source copies exact values; no support beyond 12px.",
        video_records=video_records,scalar_records=scalar_records,residual_direct_checks=residual_checks,
        input_sha256={str(p.resolve()):dt.sha256(p) for p in inputs},output_sha256={p.name:dt.sha256(p) for p in outputs},
        tracking_rerun=False,mechanics_refit=False,
        limits="Displays of existing 2D image kinematics, not new validation of cell-scale mechanical properties. Intermediate display frames are not additional measurements.")
    dt.atomic_json(out/"manifest.json",manifest)
    print(f"Rendered {len(videos)} mechanics videos in {manifest['seconds']:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--replace",action="store_true",help="Regenerate this derived video set")
    args=parser.parse_args()
    with threadpool_limits(limits=4):render(args.root,args.replace)
