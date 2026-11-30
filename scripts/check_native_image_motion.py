"""Image-only patch correspondence on the crop's acquired RGB observations.

Coarse search centers come from an earlier independent image-template audit,
never from TAP coordinates. Two patch sizes and reverse matching qualify each
observation. This is an image comparator, not biological ground truth.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import dense_track as dt


def patch(image,xy,width):
    return cv2.getRectSubPix(image,(width,width),tuple(np.asarray(xy,np.float32)-.5))


def match(template,image,guess,radius):
    center=np.rint(np.asarray(guess)-.5).astype(int)
    width=template.shape[0];half=width//2+radius
    if np.any(center-half<0) or np.any(center+half>=np.array(image.shape[1::-1])):
        return np.full(2,np.nan),-1.,-1.,False
    search=image[center[1]-half:center[1]+half+1,center[0]-half:center[0]+half+1]
    corr=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
    _,score,_,(x,y)=cv2.minMaxLoc(corr)
    if not (0<x<corr.shape[1]-1 and 0<y<corr.shape[0]-1):
        return center+np.array([x-radius,y-radius])+.5,float(score),0.,False
    delta=[]
    for l,m,r in [(corr[y,x-1],corr[y,x],corr[y,x+1]),(corr[y-1,x],corr[y,x],corr[y+1,x])]:
        denominator=float(l-2*m+r)
        delta.append(.5*float(l-r)/denominator if denominator < -1e-10 else 0.)
    yy,xx=np.mgrid[:corr.shape[0],:corr.shape[1]]
    second=float(np.max(corr[(xx-x)**2+(yy-y)**2>16]))
    result=center+np.array([x-radius,y-radius])+np.array(delta)+.5
    return result,float(score),float(score)-second,True


def run(root):
    start=time.monotonic();cv2.setNumThreads(2)
    if (root/"image_check.npz").exists():raise FileExistsError("Image check already exists")
    prep=json.loads((root/"preparation.json").read_text());selection=dict(np.load(root/"selection.npz"))
    ids=selection["audit_index"];queries=selection["query_xy"][ids]
    global_queries=selection["query_xy_global"][ids]
    motion_path=Path("output/frequency_split/motion_audit.csv")
    motion=np.genfromtxt(motion_path,delimiter=",",skip_header=1)
    times=selection["acquisition_time_seconds"][selection["is_original_observation"]]
    np.testing.assert_allclose(motion[:64,1],times,rtol=0,atol=1e-9)
    nearest=np.argmin(np.linalg.norm(global_queries[:,None]-np.array([[675,700],[1375,1325],[450,325]])[None],axis=-1),axis=1)
    hints=motion[:64,2:].reshape(64,3,3)[:,nearest,:2].transpose(1,0,2)
    frames=[];cap=cv2.VideoCapture(str(root/"context/0p5_hz.mkv"))
    for k in range(379):
        ok,bgr=cap.read();assert ok
        if k%6==0:frames.append(cv2.cvtColor(bgr[16:528,16:528],cv2.COLOR_BGR2RGB))
    cap.release()
    first=cv2.GaussianBlur(frames[0].astype(np.float32),(0,0),1.5)
    widths=[41,61];templates=[[patch(first,q,w) for q in queries] for w in widths]
    texture=np.array([[np.sqrt(np.var(t,axis=(0,1)).mean()) for t in ts] for ts in templates])
    shape=(2,len(ids),64)
    tracks=np.full((*shape,2),np.nan,np.float32);score=np.full(shape,-1.,np.float32)
    gap=score.copy();reverse_score=score.copy();fb=np.full(shape,np.inf,np.float32);status=np.zeros(shape,bool)
    for k in range(64):
        target=cv2.GaussianBlur(frames[k].astype(np.float32),(0,0),1.5)
        for j,w in enumerate(widths):
            for i,q in enumerate(queries):
                p,score[j,i,k],gap[j,i,k],valid=match(templates[j][i],target,q+hints[i,k],24)
                tracks[j,i,k]=p
                if valid:
                    back,reverse_score[j,i,k],_,reverse_valid=match(patch(target,p,w),first,q,8)
                    fb[j,i,k]=np.linalg.norm(back-q)
                    status[j,i,k]=reverse_valid
        if k%16==0 or k==63:print(f"Native image correspondence {k+1}/64; {time.monotonic()-start:.1f}s",flush=True)
    between=np.linalg.norm(tracks[0]-tracks[1],axis=-1)
    good=(status & (score>=.80) & (gap>=.03) & (reverse_score>=.80) & (fb<1.) & (texture[:,:,None]>=2)).all(0)
    good &= between<1.5
    # A known translation verifies the independent subpixel geometry.
    shift=np.array([13,-7],np.float32)
    moved=cv2.warpAffine(first,np.array([[1,0,13],[0,1,-7]],np.float32),(512,512),borderMode=cv2.BORDER_REFLECT_101)
    sanity=[]
    for i,q in enumerate(queries):
        p,s,g,valid=match(templates[0][i],moved,q+shift,24)
        if valid and s>=.8 and g>=.03:sanity.append(np.linalg.norm(p-q-shift))
    if len(sanity)<20 or np.median(sanity)>=.1:raise RuntimeError("Independent patch-matching geometry check failed")
    dt.atomic_npz(root/"image_check.npz",point_id=selection["point_id"][ids],selection_index=ids,tracks=tracks,
        score=score,peak_gap=gap,reverse_score=reverse_score,forward_backward_px=fb,status=status,
        texture=texture,between_windows_px=between,good=good,hints=hints,acquisition_time_seconds=times,
        translation_check_errors=np.array(sanity))
    paths=[root/"context/0p5_hz.mkv",root/"selection.npz",motion_path,Path(__file__)]
    dt.atomic_json(root/"image_check.json",dict(input_sha256={str(p.resolve()):dt.sha256(p) for p in paths},
        output_sha256=dt.sha256(root/"image_check.npz"),gaussian_sigma_source_px=1.5,patch_widths=widths,
        search_radius=24,reverse_radius=8,correlation_gate=.8,peak_gap_gate=.03,peak_exclusion_radius=4,
        reverse_error_gate_px=1.,between_window_gate_px=1.5,texture_gate=2.,
        accepted_noninitial_count=int(good[:,1:].sum()),accepted_noninitial_fraction=float(good[:,1:].mean()),
        translation_check_count=len(sanity),translation_check_median_px=float(np.median(sanity)),
        translation_check_p95_px=float(np.percentile(sanity,95)),seconds=time.monotonic()-start,
        method="Independent multichannel normalized template matching on native acquired RGB, with fixed 1.5px Gaussian smoothing. Templates stay anchored to frame zero. Search hints use the nearest of three prior image-only regional template displacements. Both 41/61px patches must pass score, ambiguity, reverse-closure, contrast, and cross-scale agreement gates. No TAP trajectory enters matching or qualification. These overlapping local windows are not independent replicates or material-point ground truth.",
        reference="https://docs.opencv.org/4.x/de/da9/tutorial_template_matching.html"))
    print('Accepted noninitial observations:',int(good[:,1:].sum()),'/',good[:,1:].size,'fraction',float(good[:,1:].mean()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_marked"))
    run(parser.parse_args().root)
