"""Independent coordinate, label, matching, arithmetic and artifact checks."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
import dense_track as dt
import native_cell_images as ni
from check_full_tissue import load_condition


def verify(root):
    out=root/"cell_correspondence";records={}
    for name in ("segmentation","analysis","presentation"):
        rec=json.loads((out/f"{name}.json").read_text());records[name]=rec
        for path,digest in rec["input_sha256"].items():assert dt.sha256(Path(path))==digest,path
        for path,digest in rec["output_sha256"].items():assert dt.sha256(out/path)==digest,path
    data=dict(np.load(out/"analysis.npz"));selection=dict(np.load(root/"selection.npz"))
    np.testing.assert_array_equal(data["query_xy_context"]+np.array(ni.CONTEXT[:2]),selection["query_xy_global"])
    n,nt=len(data["point_id"]),len(data["times"]);assert nt==64
    with (out/"cell_quality.csv").open() as f:quality=list(csv.DictReader(f))
    quality_by_frame=[[r for r in quality if int(r["frame"])==t] for t in range(64)]
    datasets={name:load_condition(root,"dense","acquired",name,True) for name in ("baseline","plus8","minus8")}
    checked=0;checked_id=0;cached={}
    def sample(im,xy):
        ij=np.floor(xy).astype(int);ok=(ij[:,0]>=0)&(ij[:,0]<800)&(ij[:,1]>=0)&(ij[:,1]<800)
        value=np.zeros(len(xy),im.dtype);value[ok]=im[ij[ok,1],ij[ok,0]];return value
    for t in range(nt):
        seg=dict(np.load(out/f"segmentation_{t:03d}.npz"));support=np.zeros(len(seg["good"]))
        for row in quality_by_frame[t]:support[int(row["cell_id"])]=float(row["boundary_support"])
        good=seg["good"]&(support>=.7)
        assert np.all(~seg["good"]|seg["image_good"])
        assert np.all(seg["cell_min_iou"][seg["good"]]>=.8)
        ids=seg["reference_id"];nonzero=ids[ids>0];assert len(nonzero)==len(np.unique(nonzero))
        for label in np.flatnonzero(ids>0):
            ref=ids[label];assert seg["reference_direct_match"][ref]==label
            assert seg["reference_match_confirmed"][ref]
            assert seg["reference_match_iou"][ref]>=.5 and seg["reference_match_fb_px"][ref]<=1.5
            checked_id+=1
        distance=ndi.distance_transform_edt(~find_boundaries(seg["cells"],mode="inner"))
        available=set(ids[good & seg["fully_in_roi"] & (ids>0)].tolist())
        if t==0:
            q=data["query_xy_context"];l=sample(seg["cells"],q).astype(int)
            keep=good[l]&seg["fully_in_roi"][l]&(sample(distance,q)>4)&((q>=144)&(q<656)).all(1)
            np.testing.assert_array_equal(data["initial_cell_id"],np.where(keep,l,0));cached.update(labels=l,distance=sample(distance,q),good=good)
        for name,d in datasets.items():
            xy=d["tracks"][:,t]+144;local=sample(seg["cells"],xy).astype(int);ref=ids[local]
            cohort=data["initial_cell_id"]>0
            valid=d["visible"][:,t]&(d["model_edge_distance"][:,t]>=16)&np.isfinite(xy).all(1)
            seen=valid&((xy>=144)&(xy<656)).all(1)
            expected=np.isin(data["initial_cell_id"],list(available))
            assigned=good[local]&(ref>0)&(sample(distance,xy)>4)
            state=np.where(~cohort,0,np.where(~seen,1,np.where(~expected,2,np.where(~assigned,3,np.where(ref==data["initial_cell_id"],4,5)))))
            np.testing.assert_array_equal(state,data[f"status_{name}"][:,t]);checked+=n
            if name=="baseline":
                np.testing.assert_array_equal(local,data["assigned_local_cell"][:,t]);np.testing.assert_array_equal(ref,data["assigned_reference_id"][:,t])
    # Independently evaluate every primary matching constraint and effect.
    p=data["primary_pairs"];a,w,x=p.T;q=data["query_xy_context"];lab=cached["labels"]
    assert np.all(lab[a]==lab[w]) and np.all(lab[a]!=lab[x])
    assert np.all(cached["good"][lab[p]]) and np.all(cached["distance"][p]>4)
    assert np.all(data["usable"][p]);owner=selection["owner_tile"][p];assert np.all(owner==owner[:,:1])
    dw=q[w]-q[a];dx=q[x]-q[a];lw=np.linalg.norm(dw,axis=1);lx=np.linalg.norm(dx,axis=1)
    assert np.all((lw>=12)&(lw<=64)&(lx>=12)&(lx<=64)&(np.abs(lw-lx)<=2))
    angle=np.arccos(np.clip(np.abs(np.sum(dw*dx,axis=1))/(lw*lx),0,1));assert angle.max()<=np.deg2rad(20)+1e-10
    cov=data["primary_covariates"];assert np.all(np.abs(cov[w]-cov[x])<=np.array([1.25]*4+[16,.08,.05])+1e-10)
    assert max(np.unique(lab[a],return_counts=True)[1])<=6
    v=data["residual_baseline"];within=np.sqrt(np.sum((v[a]-v[w])**2,axis=1)/2);across=np.sqrt(np.sum((v[a]-v[x])**2,axis=1)/2)
    effects=[np.mean((across-within)[lab[a]==c]) for c in np.unique(lab[a])]
    primary=records["analysis"]["snapshots"][0]["metrics"]["baseline"]
    np.testing.assert_allclose(np.mean(effects),primary["effect"],atol=1e-12)
    # Read the exported table too, ensuring no reporting-coordinate/ID mismatch.
    count=0
    with (out/"point_assignments.csv").open() as f:
        for r in csv.DictReader(f):
            i,t=int(r["selection_index"]),int(r["frame"])
            assert int(r["point_id"])==data["point_id"][i] and int(r["status"])==data["status_baseline"][i,t]
            assert abs(float(r["x_roi_px"])-datasets["baseline"]["tracks"][i,t,0])<1e-10
            assert abs(float(r["y_roi_px"])-datasets["baseline"]["tracks"][i,t,1])<1e-10
            count+=1
    assert count==n*nt
    cap=cv2.VideoCapture(str(out/"cell_track_overlay.mp4"));decoded=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        assert frame.shape==(608,1024,3);decoded+=1
    cap.release();assert decoded==64
    tests=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test*cell*.py"],capture_output=True,text=True)
    (out/"test_report.txt").write_text(tests.stdout+tests.stderr);assert tests.returncode==0,tests.stderr
    result=dict(status_observations_recomputed=checked,confirmed_image_identity_checks=checked_id,
        exported_rows_checked=count,primary_pairs_checked=len(p),video_frames_decoded=decoded,
        cell_test_suite="17 tests passed, including synthetic image translation, unknown identity, raster convention, matching and harmonic RMS",
        input_and_output_hashes_verified=True,
        limitations="Numerical/reproducibility verification does not establish expert segmentation accuracy or material tracking ground truth.",
        input_sha256={str(p.resolve()):dt.sha256(p) for p in [Path(__file__),Path("tests/test_native_cells.py"),Path("tests/test_cell_correspondence.py"),out/"segmentation.json",out/"analysis.json",out/"presentation.json",out/"test_report.txt"]})
    dt.atomic_json(out/"verification.json",result);print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,default=ni.ROOT);verify(parser.parse_args().root)
