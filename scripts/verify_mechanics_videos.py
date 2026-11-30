"""Artifact/timing checks and independent real-image heatmap pixel audit."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ.setdefault("MPLCONFIGDIR","/tmp/zebrafish-matplotlib-cache")
import cv2
import numpy as np
from matplotlib import colormaps
import dense_track as dt
from check_full_tissue import load_condition

ROOT=Path("output/native_crop/0p5_hz_full_tissue")


def verify(root):
    out=root/"mechanics/mechanics_videos";manifest=json.loads((out/"manifest.json").read_text())
    for path,digest in manifest["input_sha256"].items():assert dt.sha256(Path(path))==digest,path
    for path,digest in manifest["output_sha256"].items():assert dt.sha256(out/path)==digest,path
    selection=dict(np.load(root/"selection.npz"));n=len(selection["point_id"])
    arrays={r:dict(np.load(root/f"mechanics/radius{r}.npz")) for r in (32,48,64)}
    for r in (32,64):np.testing.assert_array_equal(arrays[r]["eligible"],arrays[48]["eligible"])
    track=load_condition(root,"dense","acquired","baseline",True)
    f=np.full((n,64,2,2),np.nan);local=np.zeros((n,64),bool)
    for tile in range(4):
        saved=np.load(root/f"mechanics/radius48_tile{tile}.npz");ids=saved["selection_index"]
        own=selection["owner_tile"][ids]==tile;f[ids[own]]=saved["F"][own];local[ids[own]]=saved["valid"][own]
    # Independent scalar derivation at every locally valid tissue observation.
    # Whole-record control qualification is deliberately separate from display.
    mask=local & selection["reference_tissue"][:,None]
    finite=f[mask];c=np.einsum('nji,njk->nik',finite,finite);e=(c-np.eye(2))/2
    strain=100*np.sqrt(e[:,0,0]**2+e[:,1,1]**2+2*e[:,0,1]**2)
    field=manifest["scalar_records"]["strain_magnitude"]
    np.testing.assert_allclose([strain.min(),strain.max()],
        [field["source_min"],field["source_max"]],rtol=1e-12,atol=1e-12)
    assert field["source_count"]==int(mask.sum())==manifest["instantaneous_source_observations"]
    for key,limits in manifest["previous_render"]["retained_color_limits"].items():
        np.testing.assert_array_equal(limits,manifest["scalar_records"][key]["limits"])
    if manifest["previous_render"]["opacity"]==.68:
        original=f[local & arrays[48]["valid"][:,None]]
        original_e=(np.swapaxes(original,-1,-2)@original-np.eye(2))/2
        np.testing.assert_allclose(field["limits"][1],np.percentile(100*np.linalg.norm(original_e,axis=(-2,-1)),99),rtol=1e-12)
    for lo in range(63):
        both=mask[:,lo]&mask[:,lo+1]
        for numerator in range(1,6):
            a=numerator/6;intermediate=(1-a)*f[both,lo]+a*f[both,lo+1]
            assert np.all(np.linalg.det(intermediate)>0),"Invalid deformation between acquired frames"
    assert manifest["opacity"]==.45 and manifest["maximum_sample_distance_px"]==12
    derived=dict(np.load(out/"descriptive_fields.npz"))
    for r in (32,48,64):
        controls=np.stack([arrays[r][key] for key in ("origin_error","control_error","confidence_error","context_error")])
        available=np.any(np.isfinite(controls),axis=0)
        expected_floor=np.max(np.where(np.isfinite(controls),controls,-np.inf),axis=0)
        expected_floor[~available]=np.nan
        np.testing.assert_allclose(derived[f"r{r}_available_floor"],expected_floor,equal_nan=True,atol=1e-12,rtol=0)
        complete=np.isfinite(arrays[r]["floor"])
        np.testing.assert_allclose(expected_floor[complete],arrays[r]["floor"][complete],atol=1e-12,rtol=0)
    for key,original,period in [("area_phase_deg","area_phase_relative_to_global_deg",360),
                               ("extension_axis_deg","extension_axis_deg",180)]:
        original_values=arrays[48][original];good=np.isfinite(original_values)
        difference=(derived[key][good]-original_values[good]+period/2)%period-period/2
        np.testing.assert_allclose(difference,0,atol=1e-9,rtol=0)
    undefined=(arrays[48]["area_amplitude"]<=1e-10)|~np.isfinite(arrays[48]["area_amplitude"])
    assert np.isnan(derived["area_phase_deg"][undefined]).all()
    for check in manifest["residual_direct_checks"]:
        np.testing.assert_allclose(check["direct_d2"],check["sparse_d2"],atol=2e-7,rtol=1e-7)
    with (out/"frame_statistics.csv").open() as handle:rows=list(csv.DictReader(handle))
    grouped={}
    for r in rows:
        k=int(r["display_frame"]);lo=k//6;a=(k%6)/6;hi=min(lo+1,63)
        time=(1-a)*selection["times"][lo]+a*selection["times"][hi]
        assert abs(float(r["time_s"])-time)<1e-12
        assert (r["acquired"]=="True")== (k%6==0)
        assert 0<=int(r["saturated_pixels"])<=int(r["colored_pixels"])<=int(r["tissue_pixels"])<=512*512
        assert abs(float(r["tissue_coverage_fraction"])-int(r["colored_pixels"])/int(r["tissue_pixels"]))<1e-12
        assert 0<=int(r["grey_marker_pixels"])<=int(r["tissue_pixels"])
        assert 0<=int(r["tracked_without_value"])<=n and 0<=int(r["unqualified_markers"])<=n
        grouped.setdefault((r["video"],r["panel"]),[]).append(k)
    expected={(name,key) for name,v in manifest["video_records"].items() for key in v["panels"]}
    assert set(grouped)==expected
    for frames in grouped.values():assert frames==list(range(379))
    # Validate sample pixels from the lossless preview using brute-force nearest
    # centers. This does not use the renderer's KD-tree or its raster helper.
    k=84;t=14;xy=track["tracks"][:,t]
    visible=track["visible"][:,t]&(track["model_edge_distance"][:,t]>=16)&selection["reference_tissue"]
    ids=np.flatnonzero(visible&mask[:,t]&np.isfinite(f[:,t]).all((1,2)))
    assert not np.any(visible & ~mask[:,t]),"Preview must have no missing-value dots for this direct pixel audit"
    cap=cv2.VideoCapture(str(root/"context/0p5_hz.mkv"));cap.set(cv2.CAP_PROP_POS_FRAMES,k);ok,bgr=cap.read();assert ok;cap.release()
    background=bgr[144:656,144:656]
    preview=cv2.imread(str(out/"01_strain_magnitude_preview.png"));assert preview is not None
    tissue=selection["tissue_masks"][t,144:656,144:656]
    rng=np.random.default_rng(782);pixels=rng.integers(0,512,size=(1000,2));queries=(pixels//2)*2+1
    distance=np.linalg.norm(queries[:,None]-xy[ids][None],axis=2);nearest=distance.argmin(1);distance=distance[np.arange(len(pixels)),nearest]
    point=ids[nearest];F=f[point,t];E=(np.swapaxes(F,-1,-2)@F-np.eye(2))/2
    value=100*np.linalg.norm(E,axis=(-2,-1));vmin,vmax=field["limits"]
    lut=np.uint8(colormaps[field["cmap"]](np.linspace(0,1,256))[:,:3][:,::-1]*255)
    colored=0;uncolored=0
    for j,(x,y) in enumerate(pixels):
        show=distance[j]<=manifest["maximum_sample_distance_px"] and tissue[y,x]
        truth=background[y,x]
        if show:
            index=int(np.clip((value[j]-vmin)/(vmax-vmin),0,1)*255)
            truth=cv2.addWeighted(truth.reshape(1,1,3),.55,lut[index].reshape(1,1,3),.45,0)[0,0];colored+=1
        else:uncolored+=1
        np.testing.assert_array_equal(preview[y+30,x],truth)
    assert colored>20 and uncolored>20
    # A second independent pixel audit includes unqualified/missing-source dots
    # on the newly exposed, exploratory static phase field.
    phase=derived["area_phase_deg"];source=visible & np.isfinite(phase)
    ids=np.flatnonzero(source)
    distance=np.linalg.norm(queries[:,None]-xy[ids][None],axis=2)
    nearest=distance.argmin(1);distance=distance[np.arange(len(pixels)),nearest];point=ids[nearest]
    phase_field=manifest["scalar_records"]["area_phase"]
    lut=np.uint8(colormaps[phase_field["cmap"]](np.linspace(0,1,256))[:,:3][:,::-1]*255)
    marked=visible & (~np.isfinite(phase)|~arrays[48]["area_phase_qualified"])
    dots=np.zeros((512,512),bool)
    for x,y in np.floor(xy[marked]).astype(int):
        if not (0<=x<512 and 0<=y<512):continue
        for dx,dy in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]:
            if 0<=x+dx<512 and 0<=y+dy<512:dots[y+dy,x+dx]=True
    dots &= tissue
    preview=cv2.imread(str(out/"11_area_response_summary_preview.png"));assert preview is not None
    marker_pixels=0
    for j,(x,y) in enumerate(pixels):
        truth=background[y,x]
        if distance[j]<=manifest["maximum_sample_distance_px"] and tissue[y,x]:
            index=int(np.clip((phase[point[j]]+180)/360,0,1)*255)
            truth=cv2.addWeighted(truth.reshape(1,1,3),.55,lut[index].reshape(1,1,3),.45,0)[0,0]
        if dots[y,x]:truth=np.rint(.55*truth+.45*175).astype(np.uint8);marker_pixels+=1
        np.testing.assert_array_equal(preview[y+632+30,x+512],truth)
    assert marker_pixels>0
    # The renderer already counted/decoded every video frame with ffprobe. Check
    # metadata again and decode the last frame of each file for truncation/sync.
    videos={}
    for name,record in manifest["video_records"].items():
        cap=cv2.VideoCapture(str(out/f"{name}.mp4"));v=record["video"]
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==379
        assert abs(cap.get(cv2.CAP_PROP_FPS)-v["fps"])<1e-7
        cap.set(cv2.CAP_PROP_POS_FRAMES,378);ok,last=cap.read();assert ok
        assert last.shape==(v["height"],v["width"],3);assert not cap.read()[0];cap.release()
        videos[name]=dict(frames=379,last_frame_decoded=True)
    tests=subprocess.run([sys.executable,"tests/test_mechanics_videos.py"],capture_output=True,text=True)
    (out/"test_report.txt").write_text(tests.stdout+tests.stderr);assert tests.returncode==0,tests.stderr
    result=dict(videos=videos,scalar_observations_independently_checked=int(mask.sum()),
        direct_residual_checks=len(manifest["residual_direct_checks"]),frame_panel_records_checked=len(rows),
        preview_pixels_checked=2*len(pixels),instantaneous_colored_pixels_checked=colored,instantaneous_uncolored_pixels_checked=uncolored,
        phase_marker_pixels_checked=marker_pixels,qualified_phase_axis_and_complete_floors_unchanged=True,
        tests="10 physics, interpolation, residual, bounded-support, undefined-angle and opacity tests passed",input_output_hashes_verified=True,
        source_acquired_frames=64,display_frames_per_video=379,
        input_sha256={str(p.resolve()):dt.sha256(p) for p in [Path(__file__),Path("tests/test_mechanics_videos.py"),out/"manifest.json",out/"test_report.txt"]},
        limits="Rendering and arithmetic checks do not provide new biological validation of the underlying mechanics.")
    dt.atomic_json(out/"verification.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("videos","input_sha256")},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,default=ROOT)
    verify(parser.parse_args().root)
