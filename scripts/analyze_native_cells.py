"""Native cell/track correspondence: localization, identity retention, motion.

Reuses saved TAP trajectories; image-only segmentation is a separate stage.
All statistics describe one 2D recording, not independent biological replicates.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
from threadpoolctl import threadpool_limits
import native_cell_images as ni
import cell_segmentation as cs
import cell_correspondence as cc
import adjust_cell_correspondence as ac
import motion_features as mf
import dense_track as dt
import track_full_tissue as ft
from check_full_tissue import load_condition

REAL = ("baseline", "plus8", "minus8")
STATUS = {0:"not_in_initial_cohort", 1:"track_unavailable_or_outside_view",
          2:"expected_cell_identity_or_outline_unavailable", 3:"current_assignment_ambiguous",
          4:"same_cell", 5:"different_cell"}


def load_seg(out, frame):
    return dict(np.load(out/f"segmentation_{frame:03d}.npz"))


def inside(xy):
    return ((xy >= 144) & (xy < 656)).all(-1)


def qualify(seg, quality, threshold=.7):
    seg = seg.copy()
    support = np.zeros(len(seg["good"]))
    for row in quality: support[int(row["cell_id"])] = float(row["boundary_support"])
    seg["good"] = seg["good"] & (support >= threshold)
    seg["nuclear_good"] = seg["nuclear_good"] & seg["good"]
    return seg


def mask_fields(seg):
    boundary = find_boundaries(seg["cells"], mode="inner")
    distance = ndi.distance_transform_edt(~boundary).astype(np.float32)
    nuc = (seg["nuclei"] == seg["cells"]) & seg["nuclear_good"][seg["cells"]]
    return distance, nuc


def localization(seg, xy, valid, condition, frame, distance=None):
    """Equal-cell enrichments: point fraction divided by available area fraction."""
    distance, nucleus = mask_fields(seg) if distance is None else distance
    cells = seg["cells"]; n = len(seg["good"])
    lab = cc.sample(cells, xy).astype(int)
    valid = valid & inside(xy)
    band = distance <= 4.
    area = np.bincount(cells.ravel(), minlength=n)
    band_area = np.bincount(cells[band], minlength=n)
    nuc_area = np.bincount(cells[nucleus], minlength=n)
    count = np.bincount(lab[valid], minlength=n)
    on_band = valid & cc.sample(band, xy)
    in_nucleus = valid & cc.sample(nucleus, xy)
    band_count = np.bincount(lab[on_band], minlength=n)
    nuc_count = np.bincount(lab[in_nucleus], minlength=n)
    rows = []
    for k in np.flatnonzero(seg["good"] & seg["fully_in_roi"] & (count >= 8)):
        rows.append(dict(condition=condition, frame=frame, cell_id=int(k),
            reference_id=int(seg["reference_id"][k]), points=int(count[k]), area_px2=int(area[k]),
            points_per_1000px2=float(1000*count[k]/area[k]),
            membrane_band_points=int(band_count[k]), membrane_band_area_px2=int(band_area[k]),
            membrane_enrichment=float((band_count[k]/count[k])/(band_area[k]/area[k])) if band_area[k] else None,
            nuclear_points=int(nuc_count[k]), nuclear_area_px2=int(nuc_area[k]),
            nucleus_enrichment=float((nuc_count[k]/count[k])/(nuc_area[k]/area[k])) if nuc_area[k] else None))
    return rows


def retention(seg, xy, valid, initial_id, distance, guard=4):
    lab = cc.sample(seg["cells"], xy).astype(int)
    ref = seg["reference_id"][lab]
    available = np.zeros(max(int(seg["reference_id"].max()),int(initial_id.max()))+1, bool)
    ok_cells = seg["good"] & seg["fully_in_roi"] & (seg["reference_id"] > 0)
    available[seg["reference_id"][ok_cells]] = True
    status = np.zeros(len(xy), np.uint8)
    cohort = initial_id > 0; status[cohort] = 1
    seen = cohort & valid & inside(xy); status[seen] = 2
    possible = seen & available[initial_id]; status[possible] = 3
    assigned = possible & seg["good"][lab] & (ref > 0) & (cc.sample(distance, xy) > guard)
    status[assigned & (ref == initial_id)] = 4
    status[assigned & (ref != initial_id)] = 5
    return status, lab, ref


def fit_coefficients(points, confidence, valid, times, omit=None):
    weights = confidence*valid
    if omit is not None: weights[:, (times >= omit*2) & (times < (omit+1)*2)] = 0
    beta, rms = mf.regress(points, weights, mf.basis(times))
    return beta[:, 2:].reshape(len(points), 4), rms


def residualize(xy, coefficients, usable, spacing=256):
    ok = usable & np.isfinite(coefficients).all(1)
    smooth = np.full_like(coefficients, np.nan)
    smooth[ok] = cc.smooth_field(xy[ok], coefficients[ok], np.ones(ok.sum()), spacing=spacing, extent=800.)
    return coefficients-smooth, smooth


def pair_result(pairs, values, annotations, xy, adjust=False):
    effect, within = cc.pair_scores(pairs, values)
    a, w, x = pairs.T
    result = cc.block_summary(effect, within, annotations["cell"][a], xy[a]-144)
    if adjust:
        cov = np.c_[annotations["covariates"], xy]
        result["adjusted"] = ac.adjusted_effect(effect, cov[x]-cov[w], annotations["cell"][a], xy[a]-144)
    return result


def unique_owner_neighbors(xy, owner):
    distance, indices = cc.neighbors(xy)
    safe = np.minimum(indices, len(xy)-1)
    distance[owner[safe] != owner[:, None]] = np.inf
    return distance, indices


def mean_localization(rows):
    groups = {}
    for r in rows: groups.setdefault((r["condition"], r["frame"]), []).append(r)
    result = []
    for (condition, frame), rr in groups.items():
        entry = dict(condition=condition, frame=frame, cells=len(rr), points=sum(r["points"] for r in rr))
        for name in ("membrane_enrichment", "nucleus_enrichment"):
            v = [r[name] for r in rr if r[name] is not None]
            entry[name] = float(np.mean(v)) if v else None
        result.append(entry)
    return result


def run(root, refresh=False):
    start = time.monotonic(); cv2.setNumThreads(4); out = root/"cell_correspondence"
    if (out/"analysis.json").exists() and not refresh: raise FileExistsError("Analysis already exists")
    segmeta = json.loads((out/"segmentation.json").read_text())
    for path, digest in segmeta["input_sha256"].items():
        if dt.sha256(Path(path)) != digest: raise ValueError(f"Changed segmentation input {path}")
    for name, digest in segmeta["output_sha256"].items():
        if dt.sha256(out/name) != digest: raise ValueError(f"Changed segmentation output {name}")
    ft.verify_hashes(json.loads((root/"dense/acquired/run.json").read_text())["input_sha256"])
    ft.verify_hashes(json.loads((root/"mechanics/summary.json").read_text())["input_sha256"])
    with (out/"cell_quality.csv").open() as f: quality = list(csv.DictReader(f))
    quality_by_frame = [[r for r in quality if int(r["frame"])==t] for t in range(64)]
    selection = dict(np.load(root/"selection.npz")); query = selection["query_xy"]+144; times = selection["times"]
    owner = selection["owner_tile"]; n = len(query); raw = cs.RawPlanes(ni.INDEX)
    if dt.sha256(raw.source) != segmeta["source_sha256"]: raise ValueError("CZI source changed")
    if segmeta["context_xywh"] != list(ni.CONTEXT): raise ValueError("Context mismatch")
    datasets = {name:load_condition(root,"dense","acquired",name,True) for name in REAL}
    for d in datasets.values():
        np.testing.assert_array_equal(d["selection_index"],np.arange(n))
        assert d["tracks"].shape == (n,64,2)
    valid = {name:d["visible"] & (d["model_edge_distance"] >= 16) & np.isfinite(d["tracks"]).all(2) for name,d in datasets.items()}
    # Fixed physical seeds and common baseline/origin-shift support for comparisons.
    usable = np.logical_and.reduce([v.mean(1)>=.9 for v in valid.values()])
    seg0 = qualify(load_seg(out,0), quality_by_frame[0]); fields0 = mask_fields(seg0); dist0 = fields0[0]
    initial_label = cc.sample(seg0["cells"], query).astype(int)
    initial_ok = seg0["good"][initial_label] & seg0["fully_in_roi"][initial_label] & (cc.sample(dist0, query)>4) & inside(query)
    initial_id = np.where(initial_ok, initial_label, 0)
    rows = localization(seg0, query, np.ones(n,bool), "query_lattice",0)
    statuses = {name:np.zeros((n,64),np.uint8) for name in REAL}
    assigned = np.zeros((n,64),np.uint16); reference = assigned.copy()
    retention_rows=[]; snapshot_results=[]; pair_rows=[]; ann0=None; primary_pairs=None
    coefficients={}; residual={}; broad={}
    for name,d in datasets.items():
        coefficients[name],_ = fit_coefficients(d["tracks"]-selection["query_xy"][:,None],d["confidence"],valid[name],times)
        residual[name],broad[name] = residualize(query, coefficients[name], usable)
    omitted=[]
    for k in range(4):
        d=datasets["baseline"]
        c,_=fit_coefficients(d["tracks"]-selection["query_xy"][:,None],d["confidence"],valid["baseline"],times,k)
        omitted.append(residualize(query,c,usable)[0])
    for t in range(64):
        seg = qualify(load_seg(out,t),quality_by_frame[t]); fields=mask_fields(seg)
        for name,d in datasets.items():
            xy=d["tracks"][:,t]+144
            rows.extend(localization(seg,xy,valid[name][:,t],name,t,fields))
            status,lab,ref=retention(seg,xy,valid[name][:,t],initial_id,fields[0])
            statuses[name][:,t]=status
            if name=="baseline": assigned[:,t]=lab; reference[:,t]=ref
            evaluated=(status==4)|(status==5)
            cell_rates=[]
            for cell in np.unique(initial_id[initial_id>0]):
                take=evaluated&(initial_id==cell)
                if take.sum()>=4: cell_rates.append(float((status[take]==4).mean()))
            retention_rows.append(dict(condition=name,frame=t,time_s=float(times[t]),initial_points=int(initial_ok.sum()),
                evaluated=int(evaluated.sum()),same=int((status==4).sum()),different=int((status==5).sum()),
                track_unavailable=int((status==1).sum()),identity_unavailable=int((status==2).sum()),
                assignment_ambiguous=int((status==3).sum()),cells=len(cell_rates),
                same_fraction=float((status[evaluated]==4).mean()) if evaluated.any() else None,
                equal_cell_same_fraction=float(np.mean(cell_rates)) if cell_rates else None))
        if t in ni.SNAPSHOTS:
            xy=query if t==0 else datasets["baseline"]["tracks"][:,t]+144
            g,r=ni.channels(raw,t)
            a=cc.point_annotations(seg,g,r,xy,datasets["baseline"]["confidence"],valid["baseline"])
            a["cell_ok"] &= seg["fully_in_roi"][a["cell"]]
            nd=unique_owner_neighbors(xy,owner)
            current=usable & inside(xy) & np.logical_and.reduce([v[:,t] for v in valid.values()])
            pairs=cc.matched_pairs(xy,a,nd,current)
            metrics={name:pair_result(pairs,residual[name],a,xy,t==0) for name in REAL}
            metrics["raw"]=pair_result(pairs,coefficients["baseline"],a,xy)
            metrics["broad_field_only"]=pair_result(pairs,broad["baseline"],a,xy)
            snapshot_results.append(dict(frame=t,metrics=metrics))
            for anchor,w,x in pairs:
                pair_rows.append(dict(frame=t,anchor=int(anchor),within=int(w),across=int(x),cell_id=int(a["cell"][anchor]),
                    within_distance_px=float(np.linalg.norm(xy[w]-xy[anchor])),across_distance_px=float(np.linalg.norm(xy[x]-xy[anchor])),
                    owner_tile=int(owner[anchor]),baseline_effect_px=float(cc.pair_scores(np.array([[anchor,w,x]]),residual["baseline"])[0][0])))
            if t==0: ann0=a; primary_pairs=pairs
        if t%16==0: print(f"Cell/track joins: {t+1}/64, {time.monotonic()-start:.1f}s",flush=True)
    sensitivity={}
    for label,guard,photo,threshold in [("guard2",2,1.25,.7),("guard8",8,1.25,.7),
                                       ("strict_photometry",4,.6,.7),("relaxed_outline",4,1.25,.55),("strict_outline",4,1.25,.8)]:
        seg=qualify(load_seg(out,0),quality_by_frame[0],threshold);g,r=ni.channels(raw,0)
        a=cc.point_annotations(seg,g,r,query,datasets["baseline"]["confidence"],valid["baseline"])
        a["cell_ok"] &= seg["fully_in_roi"][a["cell"]]
        p=cc.matched_pairs(query,a,unique_owner_neighbors(query,owner),usable&inside(query),guard=guard,photo_caliper=photo)
        sensitivity[label]=pair_result(p,residual["baseline"],a,query)
    sensitivity["broad_spacing128"]=pair_result(primary_pairs,residualize(query,coefficients["baseline"],usable,128)[0],ann0,query)
    for k,values in enumerate(omitted): sensitivity[f"omit_cycle{k+1}"]=pair_result(primary_pairs,values,ann0,query)
    # A fixed alternate window tests context, without selecting by motion agreement.
    alt_points=np.full((n,64,2),np.nan);alt_conf=np.zeros((n,64));alt_valid=np.zeros((n,64),bool);alt_margin=np.full(n,-np.inf)
    for tile,d in enumerate(load_condition(root,"dense","acquired","baseline")):
        ids=d["selection_index"];margin=d["model_edge_distance"][:,0]
        take=(owner[ids]!=tile)&(margin>alt_margin[ids]);ii=ids[take];alt_margin[ii]=margin[take]
        alt_points[ii]=d["tracks"][take];alt_conf[ii]=d["confidence"][take]
        alt_valid[ii]=d["visible"][take]&(d["model_edge_distance"][take]>=16)
    alt_c,_=fit_coefficients(alt_points,alt_conf,alt_valid,times)
    alt_resid,_=residualize(query,alt_c,usable&(alt_valid.mean(1)>=.9))
    sensitivity["alternate_window"]=pair_result(primary_pairs,alt_resid,ann0,query)
    # Fixed common alternate-supported pairs avoid attributing cohort changes to context.
    if len(primary_pairs):
        keep=np.isfinite(alt_resid[primary_pairs]).all(axis=(1,2));same_pairs=primary_pairs[keep]
    else:same_pairs=primary_pairs
    sensitivity["baseline_on_alternate_supported_pairs"]=pair_result(same_pairs,residual["baseline"],ann0,query)
    controls={};control_coefficients={}
    for name in ("frozen","translation","affine"):
        d=load_condition(root,"dense","acquired",name,True);nt=d["tracks"].shape[1]
        truth=np.zeros_like(d["tracks"]);unwarped=np.zeros_like(truth)
        for tile,z in enumerate(load_condition(root,"dense","acquired",name)):
            ids=z["selection_index"];take=owner[ids]==tile;ii=ids[take]
            truth[ii]=z["truth"][take]
            error=z["tracks"][take]-z["truth"][take]
            unwarped[ii]=np.einsum('tij,ntj->nti',np.linalg.inv(z["known_F"]),error)+selection["query_xy"][ii,None]
        v=d["visible"]&(d["model_edge_distance"]>=16)
        error_c,_=fit_coefficients(d["tracks"]-truth,d["confidence"],v,times[:nt])
        error_res,_=residualize(query,error_c,usable&(v.mean(1)>=.9));control_coefficients[name]=error_res
        controls[name]=pair_result(primary_pairs,error_res,ann0,query)
        for t in range(nt): rows.extend(localization(seg0,unwarped[:,t]+144,v[:,t],name,t,fields0))
    # Pointwise correspondence audit, all observations including unavailable states.
    with (out/"point_assignments.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["selection_index","point_id","frame","time_s","x_roi_px","y_roi_px","initial_cell_id","current_local_cell","current_reference_id","status"])
        for t in range(64):
            p=datasets["baseline"]["tracks"][:,t]
            for i in range(n): writer.writerow([i,int(selection["point_id"][i]),t,float(times[t]),*p[i],int(initial_id[i]),int(assigned[i,t]),int(reference[i,t]),int(statuses["baseline"][i,t])])
    cc.write_csv(out/"localization_by_cell.csv",rows);cc.write_csv(out/"retention_by_frame.csv",retention_rows)
    cc.write_csv(out/"matched_pairs.csv",pair_rows)
    cell_rows=[]
    for cell in np.unique(initial_id[initial_id>0]):
        take=initial_id==cell;state=statuses["baseline"][take,1:];evaluated=(state==4)|(state==5)
        cell_rows.append(dict(cell_id=int(cell),initial_points=int(take.sum()),evaluated_observations=int(evaluated.sum()),
            possible_observations=int(state.size),evaluation_fraction=float(evaluated.mean()),
            same_fraction=float((state==4).sum()/evaluated.sum()) if evaluated.any() else None))
    cc.write_csv(out/"retention_by_cell.csv",cell_rows)
    dt.atomic_npz(out/"analysis.npz",query_xy_context=query,point_id=selection["point_id"],times=times,initial_cell_id=initial_id,
        assigned_local_cell=assigned,assigned_reference_id=reference,primary_pairs=primary_pairs,usable=usable,
        **{f"status_{k}":v for k,v in statuses.items()},**{f"coefficients_{k}":v for k,v in coefficients.items()},
        **{f"residual_{k}":v for k,v in residual.items()},broad_field=broad["baseline"],
        **{f"omit_cycle{k+1}":v for k,v in enumerate(omitted)},**{f"control_{k}":v for k,v in control_coefficients.items()},
        alternate_residual=alt_resid,primary_cell=ann0["cell"],primary_covariates=ann0["covariates"])
    outputs=[out/n for n in ("analysis.npz","point_assignments.csv","localization_by_cell.csv","retention_by_frame.csv","retention_by_cell.csv","matched_pairs.csv")]
    inputs=[Path(__file__),Path(ni.__file__),Path(cs.__file__),Path(cc.__file__),Path(ac.__file__),Path(mf.__file__),
            Path(dt.__file__),Path(ft.__file__),Path("scripts/check_full_tissue.py"),ni.INDEX,
            root/"selection.npz",out/"segmentation.json",*sorted((root/"dense/acquired").glob("*_tile*.npz"))]
    baseline_state=statuses["baseline"][initial_ok,1:];ev=(baseline_state==4)|(baseline_state==5)
    summary=dict(seconds=time.monotonic()-start,pixel_um=segmeta["pixel_um"],status_codes=STATUS,
        initial_cells=len(cell_rows),initial_points=int(initial_ok.sum()),common_motion_points=int(usable.sum()),
        retention=dict(evaluated_observations=int(ev.sum()),possible_observations=int(ev.size),evaluation_fraction=float(ev.mean()),
            same_fraction=float((baseline_state==4).sum()/ev.sum()) if ev.any() else None,
            equal_cell_same_fraction=float(np.mean([r["same_fraction"] for r in cell_rows if r["same_fraction"] is not None]))),
        localization=mean_localization(rows),snapshots=snapshot_results,sensitivity=sensitivity,known_motion_error_controls=controls,
        input_sha256={str(p.resolve()):dt.sha256(p) for p in inputs},output_sha256={p.name:dt.sha256(p) for p in outputs},
        methods="Primary membrane support>=.70 on stability-qualified masks; only whole ROI cells. Localization uses area-normalized within-cell fractions, >=8 points/cell, equal cell weights, a 4px membrane band, and initial query-lattice reference. Identity cohort: initial query >=4px inside accepted whole cell; frames 1-63; current boundary margin>4px; expected/current identities independently confirmed. Motion fits robust 0.5Hz cosine/sine xy coefficients plus intercept/drift at actual 64 times; 256px broad spline removed. Same-owner-tile pairs matched on 12-64px separation (difference<=2px), axial direction<=20deg, intensity/texture, tissue edge, confidence and visibility; cap6 anchors/cell. Primary labels and pairs use initial queries, not later retention. Common >=90% confidence/edge support across baseline/+8/-8. Within/across RMS harmonic mismatch difference averaged equally per cell. Positive effect means across-cell mismatch is larger. 128/256px spatial-block intervals only when >=6 blocks; no biological replication.",
        limits="Image-only candidate masks are not expert-validated cell truth and depend on detectable nuclei. Shared image texture can induce correspondence. 2D cross-sections, no cell stiffness or 3D material identity. Localization enrichments are descriptive and can reflect compression, texture attraction, initial sampling or changing visibility/mask coverage. Unknown identities are not counted as crossings. Tracking-control errors and segmentation uncertainty are not covered by bootstrap intervals. Negative effects mean within-cell motion is not more similar under this test; absence of a detectable effect does not establish uniform cell mechanics.")
    dt.atomic_json(out/"analysis.json",summary)
    print(json.dumps({k:summary[k] for k in ["seconds","initial_cells","initial_points","retention"]},indent=2))
    print(json.dumps(summary["snapshots"][0],indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,default=ni.ROOT)
    parser.add_argument("--refresh",action="store_true",help="Recompute this analysis from verified current inputs")
    args=parser.parse_args()
    with threadpool_limits(limits=4):run(args.root,args.refresh)
