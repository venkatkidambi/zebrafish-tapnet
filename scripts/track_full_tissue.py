"""Native 512px display ROI, covered by overlapping native-resolution TAP windows.

Preparation remains in C++/FFmpeg. No old-track quality filter selects tissue.
All GPU runs are immutable, resumable experiments with source hashes.
"""
from __future__ import annotations
import argparse
import functools
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
import cell_segmentation as cs
import dense_track as dt
import prepare_native_crop as prep
import track_native_crop as native
from benchmark_tracking_corrections import bounded_cost_volume

ROI=np.array([365,320],np.int32)
CONTEXT=np.r_[ROI-144,800,800]
TILES=np.array([[-128,-128],[128,-128],[-128,128],[128,128]],np.int32)
SHIFTS={"baseline":(0,0),"plus8":(8,8),"minus8":(-8,-8),"plus16":(16,16),"offgrid":(1,3)}


def sha_record(paths):return {str(Path(p).resolve()):dt.sha256(Path(p)) for p in paths}


def verify_hashes(record):
    for path,digest in record.items():
        if dt.sha256(Path(path))!=digest:raise ValueError(f"Input changed: {path}")


def prepare(root):
    start=time.monotonic();cv2.setNumThreads(4)
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True)
    segment=root/"segment.csv";segment.write_text("label,start_frame,end_frame_exclusive,nominal_hz\n0p5_hz,0,64,0.5\n")
    raw=cs.RawPlanes("output/cell_correspondence/0p5_hz/plane_index.json")
    command=["build/czi-video",str(raw.source),str(root/"context"),"--segments",str(segment),"--crop",
        ",".join(map(str,CONTEXT)),"--fps","acquisition","--factor","6","--encoder","ffv1","--threads","4"]
    subprocess.run(command,check=True)
    video=root/"context/0p5_hz.mkv";luts=prep.display_luts(raw.index["metadata_xml"])
    cap=cv2.VideoCapture(str(video));acquired=[]
    for k in range(379):
        i,b=divmod(k,6)
        if b==0:
            left=prep.raw_rgb(raw,i,CONTEXT,luts);right=prep.raw_rgb(raw,min(i+1,63),CONTEXT,luts);expected=left
        else:
            wb=(b*65536+3)//6
            expected=((left.astype(np.uint32)*(65536-wb)+right.astype(np.uint32)*wb+32768)>>16).astype(np.uint8)
        ok,frame=cap.read();assert ok
        np.testing.assert_array_equal(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),expected)
        if b==0:acquired.append(expected)
    assert not cap.read()[0];cap.release();acquired=np.stack(acquired)
    masks=[]
    for i in range(64):
        green=cv2.resize(raw.plane(i,0).astype(np.float32),(960,960),interpolation=cv2.INTER_AREA)
        full=cv2.resize(cs.tissue_from_green(green,2).astype(np.uint8),(1920,1920),interpolation=cv2.INTER_NEAREST)
        masks.append(full[CONTEXT[1]:CONTEXT[1]+800,CONTEXT[0]:CONTEXT[0]+800].astype(bool))
    masks=np.stack(masks)
    # Track the tissue and an 8px boundary allowance; retain a 96px incoming halo.
    seeded=ndi.distance_transform_edt(~masks[0])<=8
    yy,xx=np.mgrid[4:1920:8,4:1920:8]
    q=np.c_[xx.ravel()+.5,yy.ravel()+.5].astype(np.float32);local=q-ROI
    inside=((local>=-96)&(local<608)).all(1);q=q[inside];local=local[inside]
    pix=(q-CONTEXT[:2]-.5).astype(int);keep=seeded[pix[:,1],pix[:,0]];q=q[keep];local=local[keep];pix=pix[keep]
    owner=(local[:,0]>=256).astype(int)+2*(local[:,1]>=256).astype(int)
    membership=np.stack([((local-t>=32)&(local-t<480)).all(1) for t in TILES])
    assert membership[owner,np.arange(len(q))].all()
    core=((local>=0)&(local<512)).all(1)
    audit=[]
    for j in range(4):
        ids=np.flatnonzero((owner==j)&core)
        if len(ids)<64:raise ValueError("Insufficient tissue per tile")
        # Uniform row-major sampling covers each quadrant without trajectory filters.
        audit.extend(ids[np.linspace(0,len(ids)-1,64,dtype=int)])
    audit=np.array(sorted(audit),int)
    times=np.array(json.loads((root/"context/segments.json").read_text())["segments"][0]["source_timestamps_seconds"])
    dt.atomic_npz(root/"selection.npz",point_id=(q[:,1]-.5).astype(np.int64)*1920+(q[:,0]-.5).astype(np.int64),
        query_xy_global=q,query_xy=local,owner_tile=owner,tile_membership=membership,audit_index=audit,
        reference_tissue=masks[0,pix[:,1],pix[:,0]],initially_in_roi=core,times=times,tissue_masks=masks)
    bgr=cv2.cvtColor(acquired[0],cv2.COLOR_RGB2BGR)
    cv2.drawContours(bgr,cv2.findContours(masks[0].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(255,255,0),1)
    cv2.rectangle(bgr,(144,144),(655,655),(255,255,255),2)
    for xy in q-CONTEXT[:2]:cv2.circle(bgr,tuple(np.rint(xy-.5).astype(int)),1,(255,120,255),-1)
    dt.write_image(root/"coverage_reference.png",bgr)
    inputs=[raw.source,"output/cell_correspondence/0p5_hz/plane_index.json","src/main.cpp","build/czi-video",Path(__file__),Path(prep.__file__),Path(cs.__file__),Path(dt.__file__)]
    dt.atomic_json(root/"preparation.json",dict(roi_xywh=[*ROI.tolist(),512,512],context_xywh=CONTEXT.tolist(),
        tile_origins_roi=TILES.tolist(),seed_spacing_px=8,point_count=len(q),initial_roi_points=int(core.sum()),
        queries_per_tile=membership.sum(1).tolist(),audit_points=len(audit),lossless_exact_checks=379,
        pixel_um=raw.pixel_um["X"],seconds=time.monotonic()-start,input_sha256=sha_record(inputs),
        output_sha256={p.name:dt.sha256(p) for p in [video,root/"selection.npz",root/"coverage_reference.png"]},
        selection="First-frame green-channel tissue foreground with filled interiors and 8px exterior allowance. Global 8px source lattice extends 96px beyond the display ROI for tissue entering the view. No old tracking, central square exclusion or cell labels select queries. Four native 512px windows have 256px cores and overlap; duplicate physical queries are retained for tile-context checks. A discrete grid samples tissue; it is not cell segmentation or literal tracking of every pixel."))
    print(f"Prepared {len(q)} unique seeds, {core.sum()} initially inside ROI; tile queries {membership.sum(1)}; {time.monotonic()-start:.1f}s",flush=True)


def tile_images(frames,tile,shift=(0,0)):
    x,y=TILES[tile]+144-np.array(shift,int)
    return frames[:,y:y+512,x:x+512]


def known_control(first,name,times):
    n=33 if name=="frozen" else 64
    phase=2*np.pi*.5*times[:n] if name!="frozen" else np.zeros(n)
    sine=np.sin(phase);offset=np.c_[30*sine,18*(np.sin(phase+.4)-np.sin(.4))]
    if name=="frozen":offset[:]=0
    elif name=="translation":offset=np.rint(offset)
    fs=np.repeat(np.eye(2)[None],n,axis=0)
    if name=="affine":fs[:,0,0]+=.02*sine;fs[:,1,1]-=.01*sine;fs[:,0,1]=.01*sine
    frames=[];center=np.array([256.,256.])
    for F,d in zip(fs,offset):
        # OpenCV uses integer pixel centers; TAP uses centers at index+0.5.
        translation=d+(np.eye(2)-F)@(center-.5)
        mat=np.c_[F,translation].astype(np.float32)
        frames.append(cv2.warpAffine(first,mat,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101))
    return np.stack(frames),fs,offset


def run(args):
    import torch
    from tapnet.torch import tapir_model
    if not torch.backends.mps.is_available():raise RuntimeError("Metal GPU unavailable in sandbox")
    torch.set_num_threads(4);torch.manual_seed(0);cv2.setNumThreads(4);start=time.monotonic();root=args.root
    preparation=json.loads((root/"preparation.json").read_text());verify_hashes(preparation["input_sha256"])
    for p in [root/"selection.npz",root/"context/0p5_hz.mkv"]:assert dt.sha256(p)==preparation["output_sha256"][p.name]
    selection=dict(np.load(root/"selection.npz"));checkpoint=Path("checkpoints/bootstapir_checkpoint_v2.pt")
    assert dt.sha256(checkpoint)==dt.CHECKPOINT_SHA256
    package=json.loads(importlib.metadata.distribution("tapnet").read_text("direct_url.json"));assert dt.TAPNET_REVISION in package["url"]
    folder=root/args.phase/args.sampling;folder.mkdir(parents=True,exist_ok=True)
    names=args.cases.split(",")
    if set(names)-set([*SHIFTS,"frozen","translation","affine"]):raise ValueError("Unknown condition")
    paths=[root/"preparation.json",root/"selection.npz",root/"context/0p5_hz.mkv",checkpoint,Path(__file__),Path(native.__file__),Path(dt.__file__),Path("scripts/benchmark_tracking_corrections.py")]
    config=dict(phase=args.phase,sampling=args.sampling,initial_resolution=256,final_resolution=512,
        output="last native refinement",point_batch=16,feature_frame_batch=8,initializer_frame_batch=16,
        shifts=SHIFTS,tile_origins_roi=TILES.tolist(),input_sha256=sha_record(paths),torch=torch.__version__,device="mps")
    config=json.loads(json.dumps(config))
    if (folder/"run.json").exists() and json.loads((folder/"run.json").read_text())!=config:raise ValueError("Existing run differs")
    dt.atomic_json(folder/"run.json",config)
    frames,_=dt.read_video(root/"context/0p5_hz.mkv",800)
    assert frames.shape==(379,800,800,3)
    if args.sampling=="acquired":frames=frames[::6].copy()
    model=tapir_model.TAPIR(initial_resolution=(256,256),pyramid_level=1,feature_extractor_chunk_size=4).eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True);model=model.to("mps")
    original=model.tracks_from_cost_volume
    with torch.inference_mode():
        # Same native geometry as previous benchmark, but verify this execution too.
        video=dt.normalize_frames(tile_images(frames[:3],0),"mps")
        xy=np.array([[180.5,180.5],[250.5,260.5]],np.float32);q=torch.from_numpy(dt.to_queries(xy,(512,512),512))[None].to("mps")
        f=model.get_feature_grids(video,False);qf=model.get_query_features(video,False,q,f)
        a=model.estimate_trajectories((512,512),False,f,qf,q,2)
        model.tracks_from_cost_volume=functools.partial(bounded_cost_volume,original,frame_batch=2)
        b=model.estimate_trajectories((512,512),False,f,qf,q,2);errors={}
        for key in ["tracks","occlusion","expected_dist"]:
            torch.testing.assert_close(a[key][-1],b[key][-1],atol=2e-4,rtol=2e-4)
            errors[key]=float((a[key][-1]-b[key][-1]).abs().max().cpu())
        dt.atomic_json(folder/"forward_equivalence.json",errors);del video,q,f,qf,a,b
        model.tracks_from_cost_volume=functools.partial(bounded_cost_volume,original,frame_batch=16)
        for name in names:
            for tile in range(4):
                path=folder/f"{name}_tile{tile}.npz"
                if path.exists():print("Reuse",path.name,flush=True);continue
                ids=np.flatnonzero(selection["tile_membership"][tile]) if args.phase=="dense" else selection["audit_index"][selection["owner_tile"][selection["audit_index"]]==tile]
                xy=selection["query_xy"][ids]-TILES[tile]
                shift=np.array(SHIFTS.get(name,(0,0)),np.float32)
                images=tile_images(frames,tile,shift);known_F=np.repeat(np.eye(2)[None],len(images),axis=0);known_offset=np.zeros((len(images),2))
                if name in ["frozen","translation","affine"]:
                    images,known_F,known_offset=known_control(images[0],name,selection["times"])
                print(f"Start {args.phase}/{args.sampling}/{name}/tile{tile}: {len(ids)} points, {len(images)} frames",flush=True);tick=time.monotonic()
                features=dt.feature_grids_batched(model,images,"mps",8)
                feature_seconds=time.monotonic()-tick
                result=native.infer(model,features,images[0],xy+shift,"mps")
                confidence=expit(-result["occlusion"])*expit(-result["expected_dist"])
                local=result["tracks"]-shift;roi=local+TILES[tile]
                visible=dt.reliable(result["tracks"],confidence,512,512,.5)
                if not np.isfinite(roi).all():raise RuntimeError("Nonfinite trajectory")
                truth=np.einsum("tij,nj->nti",known_F,xy-256)+256+known_offset[None]+TILES[tile]
                dt.atomic_npz(path,selection_index=ids,point_id=selection["point_id"][ids],query_xy=selection["query_xy"][ids],
                    tracks=roi,tracks_global=roi+ROI,model_tracks=result["tracks"],confidence=confidence,visible=visible,
                    model_edge_distance=np.minimum(result["tracks"],512-result["tracks"]).min(-1),
                    shift=shift,tile=np.array(tile),truth=truth,known_F=known_F,known_offset=known_offset,
                    seconds=np.array(time.monotonic()-tick),feature_seconds=np.array(feature_seconds))
                del features,result,images;torch.mps.synchronize();torch.mps.empty_cache()
    verify_hashes(config["input_sha256"])
    files=[folder/"run.json",folder/"forward_equivalence.json",*sorted(folder.glob("*.npz"))]
    old=json.loads((folder/"verification.json").read_text()) if (folder/"verification.json").exists() else {}
    dt.atomic_json(folder/"verification.json",dict(inputs_unchanged=True,cumulative_seconds=old.get("cumulative_seconds",0)+time.monotonic()-start,
        output_sha256={p.name:dt.sha256(p) for p in files}))
    print(f"Completed {args.phase}/{args.sampling} invocation in {time.monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_full_tissue"))
    p.add_argument("--phase",choices=["prepare","audit","dense"],default="prepare")
    p.add_argument("--sampling",choices=["acquired","interpolated"],default="acquired")
    p.add_argument("--cases",default="baseline")
    args=p.parse_args();prepare(args.root) if args.phase=="prepare" else run(args)
