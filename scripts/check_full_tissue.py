"""Independent image correspondence and acquired/interpolated pilot comparison."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import dense_track as dt
import check_native_image_motion as im
import track_full_tissue as ft


def load_condition(root,phase,sampling,name,owner_only=False):
    selection=dict(np.load(root/"selection.npz"));paths=[root/phase/sampling/f"{name}_tile{k}.npz" for k in range(4)]
    tile_data=[dict(np.load(path)) for path in paths]
    if not owner_only:return tile_data
    tracks=[];visible=[];ids=[];confidence=[];edge=[]
    for k,d in enumerate(tile_data):
        take=selection["owner_tile"][d["selection_index"]]==k
        ids.append(d["selection_index"][take]);tracks.append(d["tracks"][take]);visible.append(d["visible"][take])
        confidence.append(d["confidence"][take]);edge.append(d["model_edge_distance"][take])
    ids=np.concatenate(ids);order=np.argsort(ids)
    return dict(selection_index=ids[order],tracks=np.concatenate(tracks)[order],visible=np.concatenate(visible)[order],
        confidence=np.concatenate(confidence)[order],model_edge_distance=np.concatenate(edge)[order])


def image_check(root):
    start=time.monotonic();cv2.setNumThreads(2);selection=dict(np.load(root/"selection.npz"))
    ids=selection["audit_index"];q=selection["query_xy"][ids]+144;gq=selection["query_xy_global"][ids]
    motion_path=Path("output/frequency_split/motion_audit.csv");motion=np.genfromtxt(motion_path,delimiter=",",skip_header=1)
    np.testing.assert_allclose(motion[:64,1],selection["times"],atol=1e-9,rtol=0)
    nearest=np.linalg.norm(gq[:,None]-np.array([[675,700],[1375,1325],[450,325]])[None],axis=-1).argmin(1)
    hints=motion[:64,2:].reshape(64,3,3)[:,nearest,:2].transpose(1,0,2)
    cap=cv2.VideoCapture(str(root/"context/0p5_hz.mkv"));frames=[]
    for k in range(379):
        ok,bgr=cap.read();assert ok
        if k%6==0:frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    assert not cap.read()[0];cap.release()
    first=cv2.GaussianBlur(frames[0].astype(np.float32),(0,0),1.5);widths=[41,61]
    templates=[[im.patch(first,p,w) for p in q] for w in widths]
    texture=np.array([[np.sqrt(np.var(p,axis=(0,1)).mean()) for p in pp] for pp in templates])
    shape=(2,len(q),64);tracks=np.full((*shape,2),np.nan,np.float32);score=np.full(shape,-1.,np.float32)
    gap=score.copy();reverse=score.copy();closure=np.full(shape,np.inf,np.float32);valid=np.zeros(shape,bool)
    for k,frame in enumerate(frames):
        target=cv2.GaussianBlur(frame.astype(np.float32),(0,0),1.5)
        for j,w in enumerate(widths):
            for i,point in enumerate(q):
                p,score[j,i,k],gap[j,i,k],ok=im.match(templates[j][i],target,point+hints[i,k],24);tracks[j,i,k]=p-144
                if ok:
                    back,reverse[j,i,k],_,back_ok=im.match(im.patch(target,p,w),first,point,8)
                    closure[j,i,k]=np.linalg.norm(back-point);valid[j,i,k]=back_ok
        if k%16==0 or k==63:print(f"Independent image check {k+1}/64",flush=True)
    good=(valid&(score>=.8)&(gap>=.03)&(reverse>=.8)&(closure<1)&(texture[:,:,None]>=2)).all(0)
    good &= np.linalg.norm(tracks[0]-tracks[1],axis=-1)<1.5
    out=root/"image_check.npz"
    if out.exists():raise FileExistsError(out)
    dt.atomic_npz(out,selection_index=ids,tracks=tracks,good=good,score=score,peak_gap=gap,reverse_score=reverse,
        forward_backward=closure,texture=texture,hints=hints)
    dt.atomic_json(root/"image_check.json",dict(input_sha256=ft.sha_record([root/"selection.npz",root/"context/0p5_hz.mkv",motion_path,Path(__file__),Path(im.__file__)]),
        output_sha256=dt.sha256(out),seconds=time.monotonic()-start,accepted_noninitial=int(good[:,1:].sum()),
        possible_noninitial=int(good[:,1:].size),method="Same independent 41/61px RGB template gates as the native crop audit; no TAP predictions initialize or qualify matches. Actual 800px source context prevents edge truncation. Not biological ground truth."))
    print(f"Accepted {good[:,1:].sum()}/{good[:,1:].size}; {time.monotonic()-start:.1f}s")


def dist(a):
    a=np.asarray(a);a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)) if a.size else None,p95=float(np.percentile(a,95)) if a.size else None,
        maximum=float(a.max()) if a.size else None)


def compare(root):
    image=dict(np.load(root/"image_check.npz"));good=image["good"].copy();good[:,0]=False
    selection=dict(np.load(root/"selection.npz"));ids=image["selection_index"];result={};raw={}
    for sampling in ["acquired","interpolated"]:
        data=load_condition(root,"audit",sampling,"baseline",True);np.testing.assert_array_equal(data["selection_index"],ids)
        stride=1 if sampling=="acquired" else 6
        p=data["tracks"][:,::stride];v=data["visible"][:,::stride];raw[sampling]=(p,v)
        d=np.linalg.norm(p-p[:,:1]-(image["tracks"][0]-image["tracks"][0,:,:1]),axis=-1)
        result[sampling]=dict(visibility_fraction=float(v.mean()),points_visible_90pct=int((v.mean(1)>=.9).sum()),
            image_disagreement_all=dist(d[good]),image_disagreement_visible=dist(d[good&v]),
            query_excursion_over150_count=int((np.linalg.norm(p-selection["query_xy"][ids,None],axis=-1)>150).sum()))
    common=good&raw["acquired"][1]&raw["interpolated"][1]
    for sampling,(p,v) in raw.items():
        d=np.linalg.norm(p-p[:,:1]-(image["tracks"][0]-image["tracks"][0,:,:1]),axis=-1)
        result[sampling]["image_disagreement_matched"]=dist(d[common])
    result["between_inputs"]=dist(np.linalg.norm(raw["acquired"][0]-raw["interpolated"][0],axis=-1))
    result["independent_noninitial_fraction"]=float(good[:,1:].mean())
    result["note"]="Correlated image observations, not independent biological replicates or ground-truth errors. Selection of an input sampling mode is empirical and exploratory."
    dt.atomic_json(root/"pilot_comparison.json",result);print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_full_tissue"));p.add_argument("--compare",action="store_true")
    a=p.parse_args();compare(a.root) if a.compare else image_check(a.root)
