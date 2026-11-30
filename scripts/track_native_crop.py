"""Native-resolution crop tracking with real-context origin-shift controls."""
from __future__ import annotations
import argparse
import functools
import importlib.metadata
import json
import os
from pathlib import Path
import time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
import cv2
import numpy as np
from scipy.special import expit
import dense_track as dt
import audit_tracking_bias as bias
from benchmark_tracking_corrections import bounded_cost_volume

SHIFTS={"baseline":(0,0),"x4":(4,0),"y4":(0,4),"plus4":(4,4),
        "minus4":(-4,-4),"plus8":(8,8),"offgrid":(1,3)}


def context_crop(frames,shift):
    dx,dy=map(int,shift)
    if (dx,dy)!=tuple(shift) or max(abs(dx),abs(dy))>16:
        raise ValueError("Shift exceeds exact acquired context")
    return frames[:,16-dy:528-dy,16-dx:528-dx]


def infer(model,features,first,xy,device):
    import torch
    from tapnet.torch import tapir_model
    queries=torch.from_numpy(dt.to_queries(xy,(512,512),512))[None].to(device)
    first_features=tapir_model.FeatureGrids(tuple(f[:,:1] for f in features.lowres),
        tuple(f[:,:1] for f in features.hires),features.resolutions)
    qf=model.get_query_features(dt.normalize_frames(first[None],device),False,queries,first_features)
    arrays={key:[] for key in ["tracks","occlusion","expected_dist"]};start=time.monotonic()
    for begin in range(0,len(xy),16):
        end=min(begin+16,len(xy))
        q=tapir_model.QueryFeatures(tuple(f[:,begin:end] for f in qf.lowres),
                                  tuple(f[:,begin:end] for f in qf.hires),qf.resolutions)
        result=model.estimate_trajectories((512,512),False,features,q,queries[:,begin:end],16)
        for key in arrays:arrays[key].append(result[key][-1][0].cpu().numpy())
        del result,q
        if end%256==0 or end==len(xy):
            print(f"  tracked {end}/{len(xy)}; {time.monotonic()-start:.1f}s",flush=True)
    return {key:np.concatenate(value) for key,value in arrays.items()}


def run(args):
    import torch
    from tapnet.torch import tapir_model
    if args.device=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal GPU unavailable in sandbox; this run needs GPU access")
    torch.set_num_threads(4);torch.manual_seed(0);cv2.setNumThreads(4)
    start=time.monotonic();root=args.root
    prep=json.loads((root/"preparation.json").read_text())
    for path,digest in prep["input_sha256"].items():
        if dt.sha256(Path(path))!=digest:raise ValueError(f"Preparation input changed: {path}")
    assert dt.sha256(root/"context/0p5_hz.mkv")==prep["output_sha256"]["0p5_hz.mkv"]
    assert dt.sha256(root/"selection.npz")==prep["output_sha256"]["selection.npz"]
    selection=dict(np.load(root/"selection.npz"))
    ids=selection["audit_index"] if args.phase=="audit" else np.arange(len(selection["point_id"]))
    queries=selection["query_xy"][ids]
    checkpoint=Path("checkpoints/bootstapir_checkpoint_v2.pt")
    assert dt.sha256(checkpoint)==dt.CHECKPOINT_SHA256
    package=json.loads(importlib.metadata.distribution("tapnet").read_text("direct_url.json"))
    assert dt.TAPNET_REVISION in package["url"]
    destination=root/args.phase;destination.mkdir(exist_ok=True)
    paths=[root/"preparation.json",root/"selection.npz",root/"context/0p5_hz.mkv",checkpoint,
           Path(__file__),Path(dt.__file__),Path(bias.__file__),Path("scripts/benchmark_tracking_corrections.py")]
    config=dict(phase=args.phase,initial_resolution=512,input_size=512,query_chunk=16,feature_frame_batch=8,
        cost_volume_frame_batch=16,point_count=len(ids),selection_indices=ids.tolist(),
        input_sha256={str(p.resolve()):dt.sha256(p) for p in paths},
        method="BootsTAPIR v2; initial localization and four refinements at native 512px; full 379-frame temporal context. Only per-frame cost volume is time-batched. Source/crop pixels equal model pixels. Shifts use actual neighboring CZI pixels, not reflection padding. Predictions restore crop coordinates by subtracting the shift, then source coordinates by adding the fixed crop origin.",
        shifts=SHIFTS if args.phase=="audit" else {"baseline":(0,0)},device=args.device,torch=torch.__version__)
    config=json.loads(json.dumps(config))
    if (destination/"run.json").exists() and json.loads((destination/"run.json").read_text())!=config:
        raise ValueError("Existing native run has different inputs/settings/code")
    dt.atomic_json(destination/"run.json",config)
    frames,_=dt.read_video(root/"context/0p5_hz.mkv",544)
    assert frames.shape==(379,544,544,3)
    model=tapir_model.TAPIR(initial_resolution=(512,512),pyramid_level=1,feature_extractor_chunk_size=4).eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    model=model.to(args.device)
    original_initializer=model.tracks_from_cost_volume
    names=["frozen","synthetic",*SHIFTS] if args.phase=="audit" else ["baseline"]
    completed=[]
    with torch.inference_mode():
        # Direct comparison of ordinary forward against bounded initialization,
        # including both sides of an initializer chunk boundary.
        short=context_crop(frames[[0,6,12]],(0,0)).copy()
        video=dt.normalize_frames(short,args.device)
        qt=torch.from_numpy(dt.to_queries(queries[:8],(512,512),512))[None].to(args.device)
        reference=model(video,qt,query_chunk_size=8)
        model.tracks_from_cost_volume=functools.partial(bounded_cost_volume,original_initializer,frame_batch=2)
        actual=model(video,qt,query_chunk_size=8)
        errors={}
        for key in ["tracks","occlusion","expected_dist"]:
            torch.testing.assert_close(actual[key],reference[key],atol=2e-4,rtol=2e-4)
            errors[key]=float((actual[key]-reference[key]).abs().max().cpu())
        dt.atomic_json(destination/"forward_equivalence.json",errors)
        del actual,reference,video,qt
        model.tracks_from_cost_volume=functools.partial(bounded_cost_volume,original_initializer,frame_batch=16)
        for name in names:
            path=destination/(name+".npz")
            if path.exists():
                print("Reuse",name,flush=True);completed.append(path);continue
            print("Starting",args.phase,name,flush=True);tick=time.monotonic()
            shift=np.array(SHIFTS.get(name,(0,0)),np.float32)
            images=context_crop(frames,shift)
            offsets=np.zeros((33 if name=="frozen" else 379,2),np.int32)
            if name=="frozen":images=images[:1]
            if name=="synthetic":
                phase=np.linspace(0,2*np.pi,83)
                offsets=np.rint(np.c_[30*np.sin(phase),18*(np.sin(phase+.4)-np.sin(.4))]).astype(np.int32)
                images=np.concatenate([bias.integer_shift(images[:1],offset) for offset in offsets])
            last_report=[time.monotonic()]
            def progress(done,total):
                if time.monotonic()-last_report[0]>20 or done==total:
                    print(f"  features {done}/{total}",flush=True);last_report[0]=time.monotonic()
            features=dt.feature_grids_batched(model,images,args.device,8,progress)
            feature_seconds=time.monotonic()-tick
            if name=="frozen":
                features=tapir_model.FeatureGrids(tuple(f.expand(-1,33,-1,-1,-1) for f in features.lowres),
                    tuple(f.expand(-1,33,-1,-1,-1) for f in features.hires),features.resolutions)
            result=infer(model,features,images[0],queries+shift,args.device)
            conf=expit(-result["occlusion"])*expit(-result["expected_dist"])
            local=result["tracks"]-shift
            visible=dt.reliable(result["tracks"],conf,512,512,.5)
            visible &= ((local>=0)&(local<512)).all(-1)
            if not np.isfinite(local).all():raise RuntimeError("Nonfinite native trajectories")
            dt.atomic_npz(path,point_id=selection["point_id"][ids],selection_index=ids,
                query_xy=queries,tracks=local,tracks_global=local+np.array(prep["crop_xywh"][:2],np.float32),
                model_tracks=result["tracks"],confidence=conf,visible=visible,
                shift_source_px=shift,known_motion_px=offsets,seconds=np.array(time.monotonic()-tick),
                feature_seconds=np.array(feature_seconds),lowres_grid_shapes=np.array([f.shape[2:4] for f in features.lowres]))
            completed.append(path)
            del features,result,images
            if args.device=="mps":torch.mps.synchronize();torch.mps.empty_cache()
    for p,digest in config["input_sha256"].items():assert dt.sha256(Path(p))==digest,p
    completed += [destination/"run.json",destination/"forward_equivalence.json"]
    dt.atomic_json(destination/"inference_verification.json",dict(inputs_unchanged=True,
        seconds_this_invocation=time.monotonic()-start,output_sha256={p.name:dt.sha256(p) for p in completed}))
    print(f"Native {args.phase} complete in {time.monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_marked"))
    parser.add_argument("--phase",choices=["audit","dense"],default="audit")
    parser.add_argument("--device",default="mps",choices=["mps","cpu","cuda"])
    run(parser.parse_args())
