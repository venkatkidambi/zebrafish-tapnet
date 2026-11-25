"""Label-blind oscillatory response and local-affine spectral analysis.

Only original acquisition timestamps enter fits. Existing all-frame TAP outputs
are read-only. Cell/nuclear annotations and image appearance are never features.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

import dense_track as dt


def design(times, frequency=.5):
    t = np.asarray(times, np.float64)
    return np.column_stack([np.ones(len(t)), t-t.mean(),
                            np.cos(2*np.pi*frequency*t), np.sin(2*np.pi*frequency*t)])


def harmonic_fit(points, weights, x, iterations=4):
    """Batched robust vector-valued regression; zero weight means missing.

    TAP confidence is a heuristic reliability weight, NOT inverse variance.
    Robust weights use the radial residual and are not uncertainty estimates.
    """
    n, t, _ = points.shape
    if weights.shape != (n,t) or x.shape != (t,4):
        raise ValueError("Fit shapes disagree")
    if np.any(weights.sum(1) < 8) or not np.isfinite(points).all():
        raise ValueError("Insufficient observations or nonfinite coordinates")
    coefficients = np.empty((n,4,2), np.float64)
    rmse = np.empty(n)
    r2 = np.empty(n)
    for start in range(0,n,2048):
        stop = min(start+2048,n)
        y, w0 = points[start:stop], weights[start:stop]
        w = w0.copy()
        for _ in range(iterations):
            gram = np.einsum("nt,ta,tb->nab",w,x,x,optimize=True)
            rhs = np.einsum("nt,ta,ntd->nad",w,x,y,optimize=True)
            if np.linalg.cond(gram).max() > 1e10:
                raise ValueError("Ill-conditioned harmonic fit")
            beta = np.linalg.solve(gram,rhs)
            error = y - np.einsum("ta,nad->ntd",x,beta,optimize=True)
            radial = np.linalg.norm(error,axis=2)
            scale = np.nanmedian(np.where(w0>0,radial,np.nan),axis=1)
            w = w0*np.minimum(1, np.maximum(1.5*scale,.25)[:,None]/np.maximum(radial,1e-12))
        coefficients[start:stop] = beta
        sse = np.sum(w0*radial**2,axis=1)
        detrended = y-np.einsum("ta,nad->ntd",x[:,:2],beta[:,:2],optimize=True)
        sst = np.sum(w0*np.sum(detrended**2,axis=2),axis=1)
        rmse[start:stop] = np.sqrt(sse/w0.sum(1))
        r2[start:stop] = 1-sse/np.maximum(sst,1e-12)
    return dict(beta=coefficients, features=coefficients[:,2:].reshape(n,4), rmse=rmse, r2=r2)


def align_rigid(points, weights, iterations=5):
    """Robust weighted proper 2D rigid registration, no scale/shear removal.

    row-vector convention: current = reference @ R + translation.
    This defines a tissue-relative frame; it does not identify camera motion.
    """
    reference = points[:,0].copy()
    aligned = np.empty_like(points,dtype=np.float64)
    rotations, translations = [], []
    for t in range(points.shape[1]):
        target = points[:,t]
        w0 = weights[:,t]*weights[:,0]
        w = w0.copy()
        if (w>0).sum() < 10:
            raise ValueError("Insufficient rigid registration support")
        for _ in range(iterations):
            cx, cy = np.average(reference,axis=0,weights=w), np.average(target,axis=0,weights=w)
            u, _, vt = np.linalg.svd((reference-cx).T@(w[:,None]*(target-cy)))
            rotation = u@np.diag([1,np.linalg.det(u@vt)])@vt
            translation = cy-cx@rotation
            residual = np.linalg.norm(target-reference@rotation-translation,axis=1)
            scale = np.median(residual[w0>0])
            w = w0*np.minimum(1,max(1.5*scale,.25)/np.maximum(residual,1e-12))
        aligned[:,t] = (target-translation)@rotation.T
        rotations.append(rotation)
        translations.append(translation)
    return aligned,np.asarray(rotations),np.asarray(translations)


def response_descriptors(fit, axis, reference_phase):
    beta = fit["beta"]
    projected = beta[:,2:]@axis
    amplitude = np.linalg.norm(projected,axis=1)
    phase = np.angle(np.exp(1j*(np.arctan2(projected[:,1],projected[:,0])-reference_phase)))
    singular = np.linalg.svd(beta[:,2:].transpose(0,2,1),compute_uv=False)
    phase_valid = amplitude > np.maximum(1.,2*fit["rmse"])
    return dict(major_amplitude=singular[:,0], minor_amplitude=singular[:,1],
                projected_amplitude=amplitude, phase=phase, phase_valid=phase_valid)


def density_clusters(features, minimum=100, samples=20):
    # One common scalar preserves the Euclidean geometry of the four physical
    # coefficients. No point-wise amplitude normalization or phase alignment.
    center = np.median(features,axis=0)
    scale = max(float(np.median(np.linalg.norm(features-center,axis=1))),1e-6)
    model = HDBSCAN(min_cluster_size=minimum,min_samples=samples,
                    allow_single_cluster=True,cluster_selection_method="eom",n_jobs=4,copy=False)
    labels = model.fit_predict((features-center)/scale)
    return labels,model.probabilities_,dict(common_scale_px=scale,min_cluster_size=minimum,min_samples=samples)


def label_summary(labels):
    values,counts = np.unique(labels[labels>=0],return_counts=True)
    return dict(clusters=len(values),cluster_sizes={str(k):int(v) for k,v in zip(values,counts)},
                assigned=int((labels>=0).sum()),unassigned=int((labels<0).sum()),
                assigned_fraction=float((labels>=0).mean()))


def compare_labels(base, alternative):
    both = (base>=0)&(alternative>=0)
    union = (base>=0)|(alternative>=0)
    if both.any():
        a,ai = np.unique(base[both],return_inverse=True)
        b,bi = np.unique(alternative[both],return_inverse=True)
        matrix = np.zeros((len(a),len(b)),np.int64)
        np.add.at(matrix,(ai,bi),1)
        rows,cols = linear_sum_assignment(-matrix)
        mapping = {int(b[j]):int(a[i]) for i,j in zip(rows,cols)}
    else:
        mapping = {}
    mapped = np.array([mapping.get(int(v),-999) for v in alternative])
    agreement = (base>=0)&(mapped==base)
    return dict(ari_all=float(adjusted_rand_score(base,alternative)),
                ari_mutually_assigned=float(adjusted_rand_score(base[both],alternative[both])) if both.sum()>1 else None,
                assignment_jaccard=float(both.sum()/max(1,union.sum())),
                matched_fraction_of_baseline_assigned=float(agreement.sum()/max(1,(base>=0).sum()))),agreement


def spatial_edges(xy, neighbors=24, radius=32.):
    distances,indices = cKDTree(xy).query(xy,k=min(neighbors+1,len(xy)),workers=4)
    i = np.repeat(np.arange(len(xy)),indices.shape[1]-1)
    j = indices[:,1:].ravel()
    distance = distances[:,1:].ravel()
    use = (distance<=radius)&(distance>0)
    pairs = np.sort(np.column_stack([i[use],j[use]]),axis=1)
    pairs = np.unique(pairs,axis=0)
    return pairs[:,0],pairs[:,1]


def affine_affinity(xy, features, neighbors=24, radius=32., floor=3.75,
                    bandwidth=1., edges=None, geometry_only=False):
    """Sparse reciprocal local-affine compatibility of harmonic responses.

    For a globally affine coefficient field, motion mismatch vanishes even for
    rotation/shear. This is a custom graph, not a reproduction of Ochs & Brox.
    The one-model-pixel floor regularizes the graph, not an estimated noise SD.
    """
    n = len(xy)
    i,j = spatial_edges(xy,neighbors,radius) if edges is None else edges
    delta = xy[j]-xy[i]
    squared_distance = np.sum(delta**2,axis=1)
    spatial_weight = np.exp(-squared_distance/(2*radius**2))
    if geometry_only:
        cost = np.zeros(len(i))
        sigma = floor*bandwidth
    else:
        # Fit gradients with an intercept over a symmetric local neighborhood.
        src = np.concatenate([i,j,np.arange(n)])
        dst = np.concatenate([j,i,np.arange(n)])
        offsets = xy[dst]-xy[src]
        xx = np.column_stack([np.ones(len(src)),offsets/radius])
        ww = np.concatenate([spatial_weight,spatial_weight,np.ones(n)])
        gram = np.zeros((n,3,3))
        rhs = np.zeros((n,3,4))
        np.add.at(gram,src,ww[:,None,None]*xx[:,:,None]*xx[:,None,:])
        np.add.at(rhs,src,ww[:,None,None]*xx[:,:,None]*features[dst,None,:])
        gram[:,1,1] += 1e-8
        gram[:,2,2] += 1e-8
        gradient = np.linalg.solve(gram,rhs)[:,1:]/radius
        difference = features[j]-features[i]
        e_i = difference-np.einsum("ei,eij->ej",delta,gradient[i])
        e_j = difference-np.einsum("ei,eij->ej",delta,gradient[j])
        gradient_delta = gradient[i]-gradient[j]
        cost = .5*(np.mean(e_i**2,axis=1)+np.mean(e_j**2,axis=1))
        cost += .25*squared_distance*np.mean(gradient_delta**2,axis=(1,2))
        sigma = max(floor,float(np.median(np.sqrt(cost))),1e-12)*bandwidth
    weight = spatial_weight*np.exp(-np.minimum(cost/(2*sigma**2),25.))
    graph = sparse.coo_matrix((np.r_[weight,weight],(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr()
    info = dict(nodes=n,undirected_edges=len(i),csr_bytes=int(graph.data.nbytes+graph.indices.nbytes+graph.indptr.nbytes),
                sigma_px=float(sigma),model_pixel_floor_px=floor,bandwidth_multiplier=bandwidth,
                edge_mismatch_px_percentiles=np.percentile(np.sqrt(cost),[50,90,95,99,100]).tolist(),
                geometry_only=geometry_only,neighbors=neighbors,radius_px=radius)
    return graph,info


def spectral_embedding(graph, count=10):
    components,_ = connected_components(graph)
    if components != 1:
        raise ValueError(f"Spectral graph must be connected, found {components}")
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv = 1/np.sqrt(degree)
    laplacian = sparse.eye(len(degree),format="csr")-sparse.diags(inv)@graph@sparse.diags(inv)
    eigenvalues,eigenvectors = eigsh(laplacian,k=min(count,len(degree)-1),sigma=-1e-5,which="LM",
                                    tol=1e-7,v0=np.random.default_rng(2026).normal(size=len(degree)))
    order = np.argsort(eigenvalues)
    eigenvalues,eigenvectors = eigenvalues[order],eigenvectors[:,order]
    residual = np.linalg.norm(laplacian@eigenvectors-eigenvectors*eigenvalues,axis=0)
    if residual.max()>1e-5 or eigenvalues[0]<-1e-7:
        raise RuntimeError("Spectral eigensolver residual failed")
    return eigenvalues,eigenvectors,float(residual.max())


def spectral_labels(embedding,k):
    vectors = embedding[:,:k]
    vectors = vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
    return KMeans(n_clusters=k,n_init=10,random_state=2026,algorithm="lloyd").fit_predict(vectors)


def group_predict(beta, labels, xy, x, affine=False):
    """Individual nuisance terms plus group-level harmonic response, for holdouts."""
    response = beta[:,2:].reshape(len(beta),4)
    grouped = np.zeros_like(response)
    for label in np.unique(labels[labels>=0]):
        select = labels==label
        if affine:
            location = np.column_stack([np.ones(select.sum()),(xy[select]-xy[select].mean(0))/100.])
            grouped[select] = location@np.linalg.lstsq(location,response[select],rcond=None)[0]
        else:
            grouped[select] = np.mean(response[select],axis=0)
    result = np.einsum("ta,nad->ntd",x[:,:2],beta[:,:2])
    result += np.einsum("ta,nad->ntd",x[:,2:],grouped.reshape(-1,2,2))
    return result


def weighted_rmse(actual,prediction,weights):
    return float(np.sqrt(np.sum(weights*np.sum((actual-prediction)**2,axis=2))/weights.sum()))


def save_csv(path,columns):
    with path.open("w",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def run(args):
    started=time.monotonic()
    output=args.output
    if output.exists():
        raise FileExistsError("Choose a fresh analysis directory; existing outputs are preserved")
    config=json.loads((args.run/"run.json").read_text())
    validation=json.loads((args.run/"validation.json").read_text())
    archive=args.run/"tracks.npz"
    source=Path(config["source"])
    source_hash,tracks_hash=dt.sha256(source),dt.sha256(archive)
    if source_hash!=config["source_sha256"] or tracks_hash!=validation["tracks_sha256"]:
        raise ValueError("Tracking inputs changed since validation")
    if config["input_provenance"]["nominal_hz"]!=.5:
        raise ValueError("This analysis is scoped to the 0.5 Hz clip")
    with np.load(archive,allow_pickle=False) as data:
        observed=data["is_original_observation"]
        indices=np.flatnonzero(observed)
        times=data["acquisition_time_seconds"][observed]
        all_points=data["tracks"][:,observed].astype(np.float64)
        confidence=data["confidence"][:,observed].astype(np.float64)
        visible=data["visible"][:,observed]
        all_xy=data["query_xy"].astype(np.float64)
        point_ids=data["point_id"]
    np.testing.assert_array_equal(point_ids,np.arange(len(all_points)))
    good=(visible.mean(1)>=.9)&visible[:,0]
    selected=np.flatnonzero(good)
    points,xy=all_points[good],all_xy[good]
    weights=confidence[good]*visible[good]
    x=design(times)
    print(f"Fitting {len(selected)}/{len(point_ids)} tracks at {len(times)} acquired observations",flush=True)
    relative,rotations,translations=align_rigid(points,weights)
    raw_fit=harmonic_fit(points,weights,x)
    fit=harmonic_fit(relative,weights,x)
    # Physical coefficient axes are [cos_x,cos_y,sin_x,sin_y].
    common=np.median(raw_fit["beta"][:,2:],axis=0)
    _,_,vt=np.linalg.svd(common)
    axis=vt[0]
    if axis[0]<0: axis=-axis
    common_projected=common@axis
    phase_reference=float(np.arctan2(common_projected[1],common_projected[0]))
    descriptors={"raw":response_descriptors(raw_fit,axis,phase_reference),
                 "relative":response_descriptors(fit,axis,phase_reference)}
    raw_labels,raw_membership,raw_params=density_clusters(raw_fit["features"])
    labels,membership,params=density_clusters(fit["features"])
    print("HDBSCAN:",label_summary(labels),"raw:",label_summary(raw_labels),flush=True)
    density_sensitivity=[]
    raw_density_sensitivity=[]
    for minimum,samples in [(50,10),(50,20),(100,10),(200,10),(200,20)]:
        other,_,_=density_clusters(fit["features"],minimum,samples)
        comparison,_=compare_labels(labels,other)
        density_sensitivity.append(dict(minimum=minimum,samples=samples,**label_summary(other),**comparison))
        other_raw,_,_=density_clusters(raw_fit["features"],minimum,samples)
        comparison_raw,_=compare_labels(raw_labels,other_raw)
        raw_density_sensitivity.append(dict(minimum=minimum,samples=samples,**label_summary(other_raw),**comparison_raw))
    # Restrict the spectral calculation to the largest connected tissue component.
    edges=spatial_edges(xy)
    topology=sparse.coo_matrix((np.ones(2*len(edges[0])),(np.r_[edges[0],edges[1]],np.r_[edges[1],edges[0]])),shape=(len(xy),len(xy))).tocsr()
    component_count,component=connected_components(topology)
    spectral_select=np.flatnonzero(component==np.argmax(np.bincount(component)))
    sx,sf=xy[spectral_select],fit["features"][spectral_select]
    edges=spatial_edges(sx)
    graph,graph_info=affine_affinity(sx,sf,edges=edges)
    geometry,geometry_info=affine_affinity(sx,sf,edges=edges,geometry_only=True)
    values,vectors,residual=spectral_embedding(graph)
    geo_values,geo_vectors,geo_residual=spectral_embedding(geometry)
    candidates=[]
    candidate_labels={}
    minimum_size=max(50,int(.01*len(sx)))
    for k in range(2,9):
        candidate=spectral_labels(vectors,k)
        candidate_labels[k]=candidate
        ratio=float(values[k]/max(values[k-1],1e-12))
        geo_ratio=float(geo_values[k]/max(geo_values[k-1],1e-12))
        candidates.append(dict(k=k,eigengap_ratio=ratio,geometry_eigengap_ratio=geo_ratio,
                               excess_log_gap=float(np.log(ratio/geo_ratio)),
                               minimum_group_size=int(np.bincount(candidate).min()),
                               eligible=bool(np.bincount(candidate).min()>=minimum_size)))
    admissible=[r for r in candidates if r["eligible"]]
    if not admissible:
        raise RuntimeError("No adequately supported spectral partition at k=2..8")
    chosen=max(admissible,key=lambda r:r["excess_log_gap"])
    k=chosen["k"]
    spectral=candidate_labels[k]
    geometry_labels=spectral_labels(geo_vectors,k)
    geometry_comparison,_=compare_labels(spectral,geometry_labels)
    print(f"Spectral candidate k={k}; {graph_info['undirected_edges']} edges; geometry ARI={geometry_comparison['ari_all']:.3f}",flush=True)
    # Block omission tests temporal stability at the selected, fixed resolution.
    # These are diagnostics, not independent validation of K selection.
    density_agreement=np.zeros(len(xy))
    raw_density_agreement=np.zeros(len(xy))
    spectral_agreement=np.zeros(len(sx))
    folds=[]
    for cycle in range(int(np.floor((times[-1]-times[0])*.5))):
        hold=(times>=times[0]+2*cycle)&(times<times[0]+2*(cycle+1))
        train_weights=weights.copy()
        train_weights[:,hold]=0
        fold=harmonic_fit(relative,train_weights,x)
        raw_fold=harmonic_fit(points,train_weights,x)
        fl,_,_=density_clusters(fold["features"])
        raw_fl,_,_=density_clusters(raw_fold["features"])
        dc,agreement=compare_labels(labels,fl)
        density_agreement+=agreement
        raw_dc,agreement=compare_labels(raw_labels,raw_fl)
        raw_density_agreement+=agreement
        fg,_=affine_affinity(sx,fold["features"][spectral_select],edges=edges)
        _,fv,_=spectral_embedding(fg,k+1)
        sl=spectral_labels(fv,k)
        sc,agreement=compare_labels(spectral,sl)
        spectral_agreement+=agreement
        y=relative[spectral_select][:,hold]
        w=weights[spectral_select][:,hold]
        beta=fold["beta"][spectral_select]
        predictions={
            "global_affine":group_predict(beta,np.zeros(len(sx),int),sx,x[hold],True),
            "geometry_affine":group_predict(beta,geometry_labels,sx,x[hold],True),
            "spectral_affine":group_predict(beta,sl,sx,x[hold],True),
            "individual_harmonic":np.einsum("ta,nad->ntd",x[hold],beta)}
        scores={name:weighted_rmse(y,p,w) for name,p in predictions.items()}
        assigned=fl>=0
        if assigned.any():
            pred=group_predict(fold["beta"],fl,xy,x[hold])
            scores["hdbscan_assigned_only"]=weighted_rmse(relative[assigned][:,hold],pred[assigned],weights[assigned][:,hold])
        folds.append(dict(omitted_interval_seconds=[2*cycle,2*(cycle+1)],held_out_observations=int(hold.sum()),
                          density=dc,density_raw=raw_dc,spectral=sc,held_out_rmse_px=scores,
                          density_assigned=int(assigned.sum()),density_raw_assigned=int((raw_fl>=0).sum())))
        print(f"Omitted block {cycle+1}: density ARI={dc['ari_all']:.3f}; spectral ARI={sc['ari_all']:.3f}",flush=True)
    density_agreement/=len(folds)
    raw_density_agreement/=len(folds)
    spectral_agreement/=len(folds)
    sensitivity=[]
    for name,neighbors,bandwidth,floor in [("neighbors16",16,1,3.75),("neighbors32",32,1,3.75),
                ("bandwidth_half",24,.5,3.75),("bandwidth_double",24,2,3.75),
                ("empirical_bandwidth",24,1,0.),("empirical_half",24,.5,0.)]:
        alternative,info=affine_affinity(sx,sf,neighbors=neighbors,bandwidth=bandwidth,floor=floor)
        _,embedding,_=spectral_embedding(alternative,k+1)
        alt_labels=spectral_labels(embedding,k)
        comparison,_=compare_labels(spectral,alt_labels)
        sensitivity.append(dict(name=name,**comparison,graph=info))
    # Deterministic 16-pixel subgrid; preserve the 32-pixel physical graph radius.
    thin=((np.floor((xy[:,0]-.5)/8).astype(int)%2)==0)&((np.floor((xy[:,1]-.5)/8).astype(int)%2)==0)
    thin_labels,_,_=density_clusters(fit["features"][thin],25,5)
    thin_density,_=compare_labels(labels[thin],thin_labels)
    thin_raw_labels,_,_=density_clusters(raw_fit["features"][thin],25,5)
    thin_raw_density,_=compare_labels(raw_labels[thin],thin_raw_labels)
    sthin=thin[spectral_select]
    thin_graph,thin_info=affine_affinity(sx[sthin],sf[sthin])
    _,thin_embedding,_=spectral_embedding(thin_graph,k+1)
    thin_spectral,_=compare_labels(spectral[sthin],spectral_labels(thin_embedding,k))
    # A stricter observation-confidence gate, without claiming calibrated errors.
    strict_weights=weights*(confidence[good]>.8)
    strict_valid=(strict_weights>0).mean(1)>=.9
    strict_fit=harmonic_fit(relative[strict_valid],strict_weights[strict_valid],x)
    strict_labels,_,_=density_clusters(strict_fit["features"])
    strict_comparison,_=compare_labels(labels[strict_valid],strict_labels)
    strict_raw_fit=harmonic_fit(points[strict_valid],strict_weights[strict_valid],x)
    strict_raw_labels,_,_=density_clusters(strict_raw_fit["features"])
    strict_raw_comparison,_=compare_labels(raw_labels[strict_valid],strict_raw_labels)
    strict_spectral_select=np.flatnonzero(strict_valid[spectral_select])
    # strict_fit follows the eligible strict subset, so map the parent indices.
    strict_index=np.full(len(xy),-1,int)
    strict_index[np.flatnonzero(strict_valid)]=np.arange(strict_valid.sum())
    strict_sf=strict_fit["features"][strict_index[spectral_select[strict_spectral_select]]]
    strict_graph,_=affine_affinity(sx[strict_spectral_select],strict_sf)
    _,strict_embedding,_=spectral_embedding(strict_graph,k+1)
    strict_spectral_comparison,_=compare_labels(spectral[strict_spectral_select],spectral_labels(strict_embedding,k))
    # Motion permutation control keeps geometry fixed and destroys spatial motion organization.
    permutation_rows=[]
    for seed in [71,72,73]:
        shuffled=sf[np.random.default_rng(seed).permutation(len(sf))]
        control,_=affine_affinity(sx,shuffled,edges=edges)
        pv,pe,_=spectral_embedding(control,k+1)
        pl=spectral_labels(pe,k)
        comparison,_=compare_labels(spectral,pl)
        permutation_rows.append(dict(seed=seed,**comparison,eigenvalues=pv.tolist()))
    output.mkdir(parents=True)
    full_density=np.full(len(point_ids),-2,np.int32)
    full_raw=full_density.copy()
    full_spectral=full_density.copy()
    full_geometry=full_density.copy()
    full_density[selected]=labels
    full_raw[selected]=raw_labels
    full_spectral[selected[spectral_select]]=spectral
    full_geometry[selected[spectral_select]]=geometry_labels
    arrays=dict(point_id=point_ids,query_xy=all_xy,eligible=good,selected_point_id=point_ids[selected],
                observation_input_frame_index=indices,acquisition_time_seconds=times,design_matrix=x,
                raw_beta=raw_fit["beta"],relative_beta=fit["beta"],
                raw_rmse=raw_fit["rmse"],relative_rmse=fit["rmse"],raw_r2=raw_fit["r2"],relative_r2=fit["r2"],
                rigid_rotations=rotations,rigid_translations=translations,common_motion_axis=axis,
                phase_reference_radians=np.array(phase_reference),
                hdbscan_label=full_density,hdbscan_raw_label=full_raw,hdbscan_membership=membership,
                hdbscan_raw_membership=raw_membership,hdbscan_cycle_agreement=density_agreement,
                hdbscan_raw_cycle_agreement=raw_density_agreement,
                spectral_label=full_spectral,geometry_only_label=full_geometry,
                spectral_point_id=point_ids[selected[spectral_select]],spectral_cycle_agreement=spectral_agreement,
                spectral_eigenvalues=values,geometry_eigenvalues=geo_values,spectral_embedding=vectors,
                spectral_edge_i=point_ids[selected[spectral_select[edges[0]]]],
                spectral_edge_j=point_ids[selected[spectral_select[edges[1]]]])
    for frame,desc in descriptors.items():
        arrays.update({frame+"_"+key:value for key,value in desc.items()})
    dt.atomic_npz(output/"analysis.npz",**arrays)
    save_csv(output/"point_groups.csv",dict(point_id=point_ids,x=all_xy[:,0],y=all_xy[:,1],eligible=good.astype(int),
              hdbscan_relative=full_density,hdbscan_raw=full_raw,spectral_exploratory=full_spectral,geometry_control=full_geometry))
    mean_gain=float(np.mean([1-f["held_out_rmse_px"]["spectral_affine"]/f["held_out_rmse_px"]["geometry_affine"] for f in folds]))
    report=dict(schema=1,source=str(source.resolve()),run=str(args.run.resolve()),source_sha256=source_hash,tracks_sha256=tracks_hash,
                script_sha256=dt.sha256(Path(__file__)),nominal_hz=.5,frequency_is_protocol_input=True,
                input_points=len(point_ids),eligible_points=len(selected),excluded_points=int((~good).sum()),
                acquired_observations=len(times),interpolated_frames_used_for_fitting=0,
                acquisition_span_seconds=float(times[-1]-times[0]),full_two_second_blocks=len(folds),
                quality_rule="visible at frame zero and >=90% of acquired observations; confidence-weighted robust fits",
                coefficient_order=["cos_x","cos_y","sin_x","sin_y"],coordinate_units="original video pixels; x right, y down",
                phase_reference="Common raw response along a shared major axis, not actuator phase",
                label_codes={"-2":"insufficient tracking/spatial support","-1":"HDBSCAN unassigned","0+":"method-specific group"},
                hdbscan=dict(relative=label_summary(labels),raw=label_summary(raw_labels),parameters=params,
                             raw_parameters=raw_params,parameter_sensitivity=density_sensitivity,
                             raw_parameter_sensitivity=raw_density_sensitivity,raw_grid_thinning=thin_raw_density,
                             raw_stricter_confidence=dict(points=int(strict_valid.sum()),**strict_raw_comparison),
                             grid_thinning=thin_density,stricter_confidence=dict(points=int(strict_valid.sum()),**strict_comparison)),
                spectral=dict(selected_k=k,selection="Largest log eigengap-ratio excess over geometry at k=2..8, minimum group >=1%/50 points",
                              interpretation="Exploratory partition at selected resolution; not a detected cell count or proof of discrete domains",
                              candidate_table=candidates,groups=label_summary(spectral),graph=graph_info,
                              spatial_components=component_count,excluded_outside_largest_component=len(xy)-len(sx),
                              geometry_comparison=geometry_comparison,parameter_sensitivity=sensitivity,
                              grid_thinning=dict(points=int(sthin.sum()),**thin_spectral),permutation_controls=permutation_rows,
                              stricter_confidence=dict(points=len(strict_spectral_select),**strict_spectral_comparison),
                              mean_held_out_rmse_reduction_vs_geometry=mean_gain,
                              eigen_residual_max=residual,geometry_eigen_residual_max=geo_residual),
                temporal_stability=folds,round_trip_diagnostic=validation["reverse_consistency"],
                response_statistics={frame:{key:np.percentile(value,[5,50,95]).tolist() for key,value in
                                     {"major_amplitude_px":descriptors[frame]["major_amplitude"],
                                      "fit_rmse_px":result["rmse"],"oscillation_r2":result["r2"]}.items()}
                                     for frame,result in [("raw",raw_fit),("relative",fit)]},
                limitations=["No cell or nuclear labels used; image-derived tracks can carry correlated tracking errors",
                             "Original-time predictions still came from TAP inference on the interpolated video",
                             "Four omitted blocks assess sensitivity, not independent biological replicates or calibrated uncertainty",
                             "Spectral geometry can partition a smooth continuum; controls must inform interpretation",
                             "Rigid registration removes best-fitting tissue motion; it does not isolate camera/stage motion"],
                versions={name:importlib.metadata.version(name) for name in ("numpy","scipy","scikit-learn","matplotlib","threadpoolctl")},
                cpu_threads=4,analysis_seconds=time.monotonic()-started)
    if dt.sha256(source)!=source_hash or dt.sha256(archive)!=tracks_hash:
        raise RuntimeError("Input changed during analysis")
    dt.atomic_json(output/"summary.json",report)
    print(json.dumps(dict(output=str(output),seconds=report["analysis_seconds"],
                         hdbscan=report["hdbscan"]["relative"],spectral_k=k,heldout_gain_vs_geometry=mean_gain),indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    with threadpool_limits(limits=4):
        run(args)


if __name__=="__main__":
    main()
