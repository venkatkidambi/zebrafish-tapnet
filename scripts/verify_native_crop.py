"""Independent scalar distribution checks and audit/dense correspondence joins."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import dense_track as dt


def order_quantile(a,fraction):
    a=sorted(map(float,np.asarray(a).ravel()))
    if not a:return None
    x=(len(a)-1)*fraction;i=int(x);j=min(i+1,len(a)-1)
    return a[i]+(a[j]-a[i])*(x-i)


def verify(root):
    summary=json.loads((root/"summary.json").read_text());prep=json.loads((root/"preparation.json").read_text())
    selection=np.load(root/"selection.npz");obs=selection["is_original_observation"]
    checks=0
    for path,digest in prep["input_sha256"].items():assert dt.sha256(Path(path))==digest,path
    for record in [root/"analysis_verification.json",root/"render_verification.json"]:
        data=json.loads(record.read_text())
        for path,digest in data["input_sha256"].items():assert dt.sha256(Path(path))==digest,path
        for name,digest in data["output_sha256"].items():assert dt.sha256(root/name)==digest,name
    def check_dist(a,record):
        nonlocal checks
        assert np.asarray(a).size==record["n"]
        for key,f in [("median",.5),("p95",.95),("maximum",1.)]:
            value=order_quantile(a,f)
            if value is None:assert record[key] is None
            else:np.testing.assert_allclose(value,record[key],atol=1e-8,rtol=1e-8)
            checks+=1
    for variant,folder in [("native512",root/"audit"),("native256",root/"native256/audit")]:
        b=np.load(folder/"baseline.npz");record=summary["variants"][variant]
        for name,m in record["shifts"].items():
            a=np.load(folder/(name+".npz"));difference=a["tracks"][:,obs]-b["tracks"][:,obs]
            error=np.sqrt(np.square(difference[...,0])+np.square(difference[...,1]))
            mask=b["visible"][:,obs]&a["visible"][:,obs]
            check_dist(error,m["all"]);check_dist(error[mask],m["mutual_visible"])
        for name,m in record["controls"].items():
            a=np.load(folder/(name+".npz"));truth=a["query_xy"][:,None]+a["known_motion_px"][None]
            for delta,entry in [(a["tracks"]-truth,m["position_all"]),
                (a["tracks"]-a["tracks"][:,:1]-a["known_motion_px"][None],m["displacement_all"])]:
                check_dist(np.hypot(delta[...,0],delta[...,1]),entry)
    b=np.load(root/"native256/dense/baseline.npz");a=np.load(root/"native256/audit/baseline.npz")
    ids=b["selection_index"]
    np.testing.assert_array_equal(ids,np.flatnonzero(selection["legacy_point_id"]>=0))
    np.testing.assert_array_equal(b["point_id"],selection["point_id"][ids])
    np.testing.assert_array_equal(b["query_xy"],selection["query_xy"][ids])
    assert b["tracks"].shape==(1180,379,2) and np.isfinite(b["tracks"]).all()
    np.testing.assert_allclose(b["tracks_global"],b["tracks"]+np.array(prep["crop_xywh"][:2]),rtol=0,atol=1e-4)
    np.testing.assert_array_equal(b["visible"],dt.reliable(b["tracks"],b["confidence"],512,512,.5))
    join={int(pid):i for i,pid in enumerate(b["point_id"])}
    ai=np.array([i for i,pid in enumerate(a["point_id"]) if int(pid) in join]);bi=np.array([join[int(a["point_id"][i])] for i in ai])
    error=float(np.max(np.abs(a["tracks"][ai]-b["tracks"][bi])))
    np.testing.assert_allclose(a["tracks"][ai],b["tracks"][bi],atol=1e-3,rtol=0)
    np.testing.assert_array_equal(a["visible"][ai],b["visible"][bi])
    acquired=b["tracks"][:,obs];visible=b["visible"][:,obs]
    excursion=np.linalg.norm(acquired-b["query_xy"][:,None],axis=-1)
    dense=dict(points=len(ids),audit_common_points=len(ai),audit_max_coordinate_difference_px=error,
        acquired_visibility_fraction=float(visible.mean()),points_visible_90pct=int((visible.mean(1)>=.9).sum()),
        excursions_over_150px_all=int((excursion>150).sum()),excursions_over_150px_visible=int(((excursion>150)&visible).sum()),
        maximum_query_displacement_px=float(excursion.max()),
        minimum_edge_distance_visible_px=float(np.minimum(acquired,512-acquired)[visible].min()))
    files=[root/"summary.json",root/"preparation.json",root/"selection.npz",root/"native256/dense/baseline.npz",Path(__file__)]
    result=dict(scalar_distribution_checks=checks,input_hashes_unchanged=True,dense=dense,
        input_sha256={str(p.resolve()):dt.sha256(p) for p in files})
    dt.atomic_json(root/"verification.json",result);print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("output/native_crop/0p5_hz_marked"))
    verify(p.parse_args().root)
