"""Native-crop alternative: 256px initialization with finest 512px output.

Reuses the native inference/geometry helpers; prior audit code stays immutable.
"""
from __future__ import annotations
import argparse
import functools
import json
import os
from pathlib import Path
import time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
import cv2
import numpy as np
from scipy.special import expit
import dense_track as dt
import track_native_crop as native
import audit_tracking_bias as bias
from benchmark_tracking_corrections import bounded_cost_volume

SHIFTS={"baseline":(0,0),"plus4":(4,4),"plus8":(8,8),"minus8":(-8,-8),"plus16":(16,16),"offgrid":(1,3)}


def run(args):
    import torch
    from tapnet.torch import tapir_model
    if not torch.backends.mps.is_available():raise RuntimeError("Metal GPU access required")
    torch.set_num_threads(4);torch.manual_seed(0);cv2.setNumThreads(4)
    start=time.monotonic();root=args.root;device="mps"
    prep=json.loads((root/"preparation.json").read_text())
    for path,digest in prep["input_sha256"].items():assert dt.sha256(Path(path))==digest,path
    for name,path in [("0p5_hz.mkv",root/"context/0p5_hz.mkv"),("selection.npz",root/"selection.npz")]:
        assert dt.sha256(path)==prep["output_sha256"][name]
    selection=dict(np.load(root/"selection.npz"))
    ids=selection["audit_index"] if args.phase=="audit" else np.flatnonzero(selection["legacy_point_id"]>=0)
    xy=selection["query_xy"][ids]
    checkpoint=Path("checkpoints/bootstapir_checkpoint_v2.pt");assert dt.sha256(checkpoint)==dt.CHECKPOINT_SHA256
    out=root/"native256"/args.phase;out.mkdir(parents=True,exist_ok=True)
    paths=[root/"preparation.json",root/"selection.npz",root/"context/0p5_hz.mkv",checkpoint,
           Path(__file__),Path(native.__file__),Path(dt.__file__),Path("scripts/benchmark_tracking_corrections.py")]
    config=dict(initial_resolution=256,output="last 512px refinement; no multiscale averaging",phase=args.phase,
        query_chunk=16,cost_volume_frame_batch=16,input_size=512,input_frames=379,
        point_count=len(ids),selection_index=ids.tolist(),shifts=SHIFTS,
        input_sha256={str(p.resolve()):dt.sha256(p) for p in paths},torch=torch.__version__,device=device)
    config=json.loads(json.dumps(config))
    if (out/"run.json").exists() and json.loads((out/"run.json").read_text())!=config:raise ValueError("Changed native256 configuration")
    dt.atomic_json(out/"run.json",config)
    frames,_=dt.read_video(root/"context/0p5_hz.mkv",544)
    model=tapir_model.TAPIR(initial_resolution=(256,256),pyramid_level=1,feature_extractor_chunk_size=4).eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True);model=model.to(device)
    original=model.tracks_from_cost_volume
    names=(["baseline"] if args.phase=="dense" or args.cases=="baseline" else ["frozen","synthetic",*SHIFTS])
    with torch.inference_mode():
        video=dt.normalize_frames(native.context_crop(frames[[0,6,12]],(0,0)),device)
        q=torch.from_numpy(dt.to_queries(xy[:8],(512,512),512))[None].to(device)
        f=model.get_feature_grids(video,False);qf=model.get_query_features(video,False,q,f)
        reference=model.estimate_trajectories((512,512),False,f,qf,q,8)
        model.tracks_from_cost_volume=functools.partial(bounded_cost_volume,original,frame_batch=2)
        actual=model.estimate_trajectories((512,512),False,f,qf,q,8)
        equivalence={}
        for key in ["tracks","occlusion","expected_dist"]:
            torch.testing.assert_close(actual[key][-1],reference[key][-1],atol=2e-4,rtol=2e-4)
            equivalence[key]=float((actual[key][-1]-reference[key][-1]).abs().max().cpu())
        dt.atomic_json(out/"forward_equivalence.json",equivalence)
        del video,q,f,qf,reference,actual
        model.tracks_from_cost_volume=functools.partial(bounded_cost_volume,original,frame_batch=16)
        for name in names:
            path=out/(name+".npz")
            if path.exists():print("Reuse",name,flush=True);continue
            print("Starting native256",args.phase,name,flush=True);tick=time.monotonic()
            shift=np.array(SHIFTS.get(name,(0,0)),np.float32);images=native.context_crop(frames,shift)
            offsets=np.zeros((33 if name=="frozen" else 379,2),np.int32)
            if name=="frozen":images=images[:1]
            if name=="synthetic":
                phase=np.linspace(0,2*np.pi,83)
                offsets=np.rint(np.c_[30*np.sin(phase),18*(np.sin(phase+.4)-np.sin(.4))]).astype(np.int32)
                images=np.concatenate([bias.integer_shift(images[:1],d) for d in offsets])
            last=[time.monotonic()]
            def progress(done,total):
                if time.monotonic()-last[0]>20 or done==total:
                    print(f"  features {done}/{total}",flush=True);last[0]=time.monotonic()
            features=dt.feature_grids_batched(model,images,device,8,progress);feature_seconds=time.monotonic()-tick
            if name=="frozen":
                features=tapir_model.FeatureGrids(tuple(f.expand(-1,33,-1,-1,-1) for f in features.lowres),
                    tuple(f.expand(-1,33,-1,-1,-1) for f in features.hires),features.resolutions)
            result=native.infer(model,features,images[0],xy+shift,device)
            confidence=expit(-result["occlusion"])*expit(-result["expected_dist"])
            local=result["tracks"]-shift
            visible=dt.reliable(result["tracks"],confidence,512,512,.5)&((local>=0)&(local<512)).all(-1)
            if not np.isfinite(local).all():raise RuntimeError("Nonfinite output")
            dt.atomic_npz(path,point_id=selection["point_id"][ids],selection_index=ids,query_xy=xy,
                tracks=local,tracks_global=local+np.array(prep["crop_xywh"][:2],np.float32),
                model_tracks=result["tracks"],confidence=confidence,visible=visible,shift_source_px=shift,
                known_motion_px=offsets,seconds=np.array(time.monotonic()-tick),feature_seconds=np.array(feature_seconds),
                lowres_grid_shapes=np.array([f.shape[2:4] for f in features.lowres]))
            del features,result,images
            torch.mps.synchronize();torch.mps.empty_cache()
    for p,digest in config["input_sha256"].items():assert dt.sha256(Path(p))==digest,p
    files=[out/"run.json",out/"forward_equivalence.json",*sorted(out.glob("*.npz"))]
    complete=all((out/(n+".npz")).exists() for n in (["baseline"] if args.phase=="dense" else ["frozen","synthetic",*SHIFTS]))
    previous=json.loads((out/"inference_verification.json").read_text()) if (out/"inference_verification.json").exists() else {}
    elapsed=time.monotonic()-start
    dt.atomic_json(out/"inference_verification.json",dict(inputs_unchanged=True,complete=complete,
        seconds_this_invocation=elapsed,cumulative_invocation_seconds=previous.get("cumulative_invocation_seconds",0)+elapsed,
        output_sha256={p.name:dt.sha256(p) for p in files}))
    print(f"Native256 {args.phase}: {elapsed:.1f}s; complete={complete}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_marked"))
    p.add_argument("--phase",choices=["audit","dense"],default="audit")
    p.add_argument("--cases",choices=["all","baseline"],default="all")
    run(p.parse_args())
