"""Render a native 512px crop and an explicitly experimental tracking overlay."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
import cv2
import numpy as np
import dense_track as dt
from analyze_native_crop import file_check


def render(root):
    start=time.monotonic();cv2.setNumThreads(2)
    folder=root/"native256/dense";file_check(folder)
    source=root/"context/0p5_hz.mkv";info=dt.probe(source)
    prep=json.loads((root/"preparation.json").read_text())
    assert dt.sha256(source)==prep["output_sha256"]["0p5_hz.mkv"]
    b=dict(np.load(folder/"baseline.npz"));selection=dict(np.load(root/"selection.npz"))
    ids=b["selection_index"];n,t,_=b["tracks"].shape
    assert (t,info["width"],info["height"],info["frames"])==(379,544,544,379)
    np.testing.assert_array_equal(b["query_xy"],selection["query_xy"][ids])
    np.testing.assert_allclose(b["tracks_global"],b["tracks"]+np.array(prep["crop_xywh"][:2]),atol=1e-4,rtol=0)
    names=[root/"crop.mp4",root/"tracked_crop_experimental.mp4"]
    if any(p.exists() for p in names):raise FileExistsError("Crop previews already exist")
    temporary=[p.with_name(p.stem+".partial."+uuid.uuid4().hex+".mp4") for p in names]
    encode=["-an","-c:v","libx264","-preset","fast","-crf","16","-threads","4","-pix_fmt","yuv420p","-movflags","+faststart"]
    encoder=None;cap=None
    try:
        subprocess.run(["ffmpeg","-v","error","-n","-i",str(source),"-vf","crop=512:512:16:16",*encode,str(temporary[0])],check=True)
        encoder=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","bgr24","-s","512x512",
            "-r",info["fps_fraction"],"-i","pipe:0",*encode,str(temporary[1])],stdin=subprocess.PIPE)
        cap=cv2.VideoCapture(str(source));colors=dt.colors_for(b["query_xy"],512,512)
        shown=[]
        for k in range(t):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f"Early crop video EOF at frame {k}")
            frame=frame[16:528,16:528].copy()
            good=b["visible"][:,k];shown.append(int(good.sum()))
            dt.draw_points(frame,b["tracks"][:,k],good,colors,1)
            # Caption sits outside the initially seeded central region.
            frame[-57:]=(frame[-57:]*.22).astype(np.uint8)
            acquired=bool(selection["is_original_observation"][k]);seconds=selection["acquisition_time_seconds"][k]
            lines=[f"0.5 Hz | native 512px | {seconds:.2f} s | {'ACQUIRED' if acquired else 'BLENDED'}",
                f"Experimental TAP | {good.sum()}/{n} visible | 8px seed grid",
                "Residual origin sensitivity; points are not cell identities"]
            for j,label in enumerate(lines):cv2.putText(frame,label,(8,469+17*j),cv2.FONT_HERSHEY_SIMPLEX,.37,(255,255,255),1,cv2.LINE_AA)
            if k in [0,84,189,378]:dt.write_image(root/f"preview_{k:04d}.png",frame)
            encoder.stdin.write(frame.tobytes())
        if cap.read()[0]:raise RuntimeError("Unexpected extra crop frames")
        encoder.stdin.close()
        if encoder.wait()!=0:raise RuntimeError("Overlay encoder failed")
        cap.release();cap=None
        for path in temporary:
            actual=dt.probe(path)
            assert (actual["width"],actual["height"],actual["frames"])==(512,512,379)
            assert abs(actual["fps"]-info["fps"])<1e-8
        for temp,path in zip(temporary,names):os.link(temp,path);temp.unlink()
    finally:
        if cap is not None:cap.release()
        if encoder is not None and encoder.poll() is None:encoder.kill();encoder.wait()
        for p in temporary:p.unlink(missing_ok=True)
    visible=b["visible"][:,selection["is_original_observation"]]
    dt.atomic_json(root/"render_verification.json",dict(input_sha256={str(p.resolve()):dt.sha256(p) for p in [source,folder/"baseline.npz",root/"selection.npz",Path(__file__)]},
        output_sha256={p.name:dt.sha256(p) for p in names},video=dt.probe(names[1]),
        points=n,crop_xywh=prep["crop_xywh"],seed_spacing_source_px=8,
        acquired_visibility_fraction=float(visible.mean()),points_visible_90pct=int((visible.mean(1)>=.9).sum()),
        displayed_points_per_frame=shown,seconds=time.monotonic()-start,
        semantics="Fixed native-pixel crop, no resizing or recentering. Direct model predictions on all 379 inputs; no trajectory interpolation. Only confidence>0.5 and in-bounds predictions are displayed. Colors encode initial position, not biological groups. Dense points are the 1180 exact legacy 8px seeds within the crop guard. The 256-point balanced audit, rather than all dense points, has the repeated-shift controls. MP4 is a viewing derivative of the lossless inference input."))
    print(f"Rendered and decoded all frames of both native previews in {time.monotonic()-start:.2f}s")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_marked"))
    render(p.parse_args().root)
