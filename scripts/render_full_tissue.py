"""Full-field tracking preview and explicit image-mask coverage accounting."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
import cv2
import numpy as np
from scipy.spatial import cKDTree
import dense_track as dt
import track_full_tissue as ft
from check_full_tissue import load_condition,dist


def render(root):
    start=time.monotonic();cv2.setNumThreads(2)
    selection=dict(np.load(root/"selection.npz"));d=load_condition(root,"dense","acquired","baseline",True)
    np.testing.assert_array_equal(d["selection_index"],np.arange(len(selection["point_id"])))
    ft.verify_hashes(json.loads((root/"dense/acquired/run.json").read_text())["input_sha256"])
    info=dt.probe(root/"context/0p5_hz.mkv");p=d["tracks"];visible=d["visible"]&(d["model_edge_distance"]>=16)
    colors=dt.colors_for(selection["query_xy"],512,512)
    destination=root/"tracked_full_tissue.mp4"
    if destination.exists():raise FileExistsError(destination)
    temporary=destination.with_name(destination.stem+".partial."+uuid.uuid4().hex+".mp4")
    encoder=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","512x568","-r",info["fps_fraction"],"-i","pipe:0",
        "-an","-c:v","libx264","-preset","fast","-crf","16","-threads","4","-pix_fmt","yuv420p","-movflags","+faststart",str(temporary)],stdin=subprocess.PIPE)
    cap=cv2.VideoCapture(str(root/"context/0p5_hz.mkv"));rows=[];display_counts=[]
    try:
        for k in range(379):
            ok,frame=cap.read();assert ok
            crop=frame[144:656,144:656].copy()
            xy,v=dt.interpolate_tracks(p,visible,k,6);v=v&((xy>=0)&(xy<512)).all(1)
            dt.draw_points(crop,xy,v,colors,1);display_counts.append(int(v.sum()))
            canvas=np.zeros((568,512,3),np.uint8);canvas[:512]=crop
            seconds=np.interp(k/6,np.arange(64),selection["times"])
            lines=[f"0.5 Hz | full visible tissue | {seconds:.2f} s | {v.sum()} points",
                "Acquired image + tracked positions" if k%6==0 else "Blended image + linearly interpolated display positions",
                "512 x 512 native field | confidence/edge gate | 8px seeds"]
            for j,line in enumerate(lines):cv2.putText(canvas,line,(6,527+17*j),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1,cv2.LINE_AA)
            encoder.stdin.write(canvas.tobytes())
            if k in [0,84,189,378]:dt.write_image(root/f"full_tissue_preview_{k:04d}.png",canvas)
            if k%6==0:
                ti=k//6;mask=selection["tissue_masks"][ti,144:656,144:656]
                yy,xx=np.mgrid[0:512:4,0:512:4];take=mask[yy,xx];targets=np.c_[xx[take]+.5,yy[take]+.5]
                border=(np.minimum(targets,512-targets).min(1)<32)
                nearest=cKDTree(xy[v]).query(targets)[0] if v.any() else np.full(len(targets),np.inf)
                rows.append([ti,float(selection["times"][ti]),int(v.sum()),int(mask.sum()),len(targets),
                    float((nearest<=8).mean()),float((nearest<=12).mean()),float((nearest[border]<=12).mean()) if border.any() else None,
                    float(np.median(nearest)),float(np.percentile(nearest,95))])
        assert not cap.read()[0];encoder.stdin.close()
        if encoder.wait()!=0:raise RuntimeError("Video encoding failed")
        checked=dt.probe(temporary)
        assert (checked["width"],checked["height"],checked["frames"])==(512,568,379)
        assert abs(checked["fps"]-info["fps"])<1e-8
        os.link(temporary,destination);temporary.unlink()
    finally:
        cap.release()
        if encoder.poll() is None:encoder.kill();encoder.wait()
        temporary.unlink(missing_ok=True)
    with (root/"coverage_by_acquired_frame.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["acquired_frame","time_s","shown_points","tissue_pixel_count","sampled_tissue_pixels","fraction_within8px","fraction_within12px","border_fraction_within12px","nearest_median_px","nearest_p95_px"]);writer.writerows(rows)
    rows=np.array(rows,float)
    overlap=[]
    tiles=load_condition(root,"dense","acquired","baseline")
    for tile,a in enumerate(tiles):
        ids=a["selection_index"];other=selection["owner_tile"][ids]!=tile
        mask=a["visible"]&d["visible"][ids]&(a["model_edge_distance"]>=16)&(d["model_edge_distance"][ids]>=16)&other[:,None]
        overlap.extend(np.linalg.norm(a["tracks"]-p[ids],axis=-1)[mask])
    inputs=[root/"selection.npz",root/"context/0p5_hz.mkv",Path(__file__),*[root/"dense/acquired"/f"baseline_tile{k}.npz" for k in range(4)]]
    summary=dict(unique_seed_count=len(p),initially_in_roi=int(selection["initially_in_roi"].sum()),
        acquired_owner_visibility_fraction=float(d["visible"].mean()),displayed_points_range=[int(rows[:,2].min()),int(rows[:,2].max())],
        mask_coverage_within8px=dict(minimum=float(rows[:,5].min()),mean=float(rows[:,5].mean())),
        mask_coverage_within12px=dict(minimum=float(rows[:,6].min()),mean=float(rows[:,6].mean())),
        border_mask_coverage_within12px=dict(minimum=float(np.nanmin(rows[:,7])),mean=float(np.nanmean(rows[:,7]))),
        duplicate_tile_position_disagreement=dist(overlap),seconds=time.monotonic()-start,video=checked,
        input_sha256=ft.sha_record(inputs),output_sha256={p.name:dt.sha256(p) for p in [destination,root/"coverage_by_acquired_frame.csv"]},
        semantics="Original 512px field is never covered by a legend; a 56px footer is appended. Tracking is inferred at 64 acquired observations. Intermediate video positions are linear display interpolation, requiring both endpoints confident and >=16px from the tracking-window edge. No identity is switched between tiles. Coverage is the fraction of a 4px sample of independently segmented green tissue pixels within a stated distance of currently shown points; it measures spatial sampling, not tracking accuracy. No claim that every pixel, cell or occluded material point is tracked.")
    dt.atomic_json(root/"coverage_summary.json",summary);print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_full_tissue"));render(p.parse_args().root)
