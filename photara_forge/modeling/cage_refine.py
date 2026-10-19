"""Mask-driven fixed-topology quad refinement, without loading dense geometry.

This improves silhouette fit, not semantic edge flow or hidden concavities.
All validation uses the same fixed cameras and rasterizer before and after.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse

from photara_forge.evaluator.boundary_distance import signed_distance_field
from photara_forge.modeling.edge_loops import QuadCage


def masks_and_metrics(cage, views):
    masks, rows = {}, []
    for name, view in views.items():
        uv, z, valid = view.camera.project(cage.vertices)
        mask = np.zeros(view.mask.shape, np.uint8)
        pixels = np.rint(np.clip(uv, -100000, 100000)).astype(np.int32)
        for face in cage.quads:
            if valid[face].all():
                cv2.fillPoly(mask, [pixels[face]], 1)
        pred = mask.astype(bool)
        union = np.logical_or(pred, view.mask).sum()
        iou = float(np.logical_and(pred, view.mask).sum()/union) if union else 1.0
        masks[name] = pred
        rows.append(dict(view=name, iou=iou))
    values = [r['iou'] for r in rows]
    return masks, dict(mean=float(np.mean(values)), min=float(min(values)),
                       worst=min(rows, key=lambda r:r['iou'])['view'], per_view=rows,
                       renderer="rounded projected polygon union, silhouette only")


def silhouette_step(cage, views, masks):
    """Back-project signed reference boundary residuals at predicted boundaries."""
    delta = np.zeros_like(cage.vertices)
    weight = np.zeros(len(cage.vertices))
    for name, view in views.items():
        camera = view.camera
        uv, depth, valid = camera.project(cage.vertices)
        h, w = view.mask.shape
        valid &= (uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2)
        ids = np.flatnonzero(valid)
        xy = np.rint(uv[ids]).astype(int)
        predicted = masks[name].astype(np.uint8)
        boundary = cv2.morphologyEx(predicted, cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8))
        distance = cv2.distanceTransform(1-boundary, cv2.DIST_L2, 5)
        ids = ids[distance[xy[:,1],xy[:,0]] < 1.5]
        if not len(ids):
            continue
        xy = np.rint(uv[ids]).astype(int)
        sdf = signed_distance_field(view.mask)
        gy, gx = np.gradient(sdf)
        residual = sdf[xy[:,1],xy[:,0]]
        # Ignore subpixel raster noise and large occlusion/association outliers.
        selected = (np.abs(residual) > 1.0)&(np.abs(residual)<12)
        ids, xy, residual = ids[selected], xy[selected], residual[selected]
        if not len(ids):
            continue
        cp = camera.camera_from_world(cage.vertices[ids])
        x,y,z = cp.T
        du = np.column_stack((camera.fx/z, np.zeros(len(z)), -camera.fx*x/z**2))
        dv = np.column_stack((np.zeros(len(z)), camera.fy/z, -camera.fy*y/z**2))
        gradient = (gx[xy[:,1],xy[:,0],None]*du+gy[xy[:,1],xy[:,0],None]*dv) @ camera.rotation
        update = -residual[:,None]*gradient/np.maximum(np.sum(gradient**2,axis=1,keepdims=True),1e-12)
        delta[ids] += update
        weight[ids] += 1
    delta /= np.maximum(weight[:,None],1)
    edges = np.unique(np.sort(np.stack((cage.quads,np.roll(cage.quads,-1,axis=1)),axis=2).reshape(-1,2),axis=1),axis=0)
    a,b = edges.T
    adjacency = sparse.coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(len(delta),len(delta))).tocsr()
    degree = np.asarray(adjacency.sum(axis=1))
    # Smooth displacements, never the mesh positions, to avoid shrinkage.
    for _ in range(3):
        delta = .5*delta+.5*(adjacency @ delta)/np.maximum(degree,1)
    return delta


def refine_cage(cage, views, *, iterations=4, max_displacement_fraction=.01):
    """Measured line search; retain the best shape without degrading cage gates."""
    if not views or iterations < 0 or not 0 < max_displacement_fraction <= .1:
        raise ValueError("invalid refinement input")
    original = cage.vertices.copy()
    best = QuadCage(original.copy(), cage.quads.copy())
    masks, report = masks_and_metrics(best, views)
    initial = report
    baseline = best.quality()
    radius = float(np.linalg.norm(np.ptp(original,axis=0)))*max_displacement_fraction
    history = []
    for iteration in range(iterations):
        delta = silhouette_step(best, views, masks)
        winner = None
        for alpha in (.25,.5,1.0):
            vertices = best.vertices+alpha*delta
            total = vertices-original
            total *= np.minimum(1,radius/np.maximum(np.linalg.norm(total,axis=1,keepdims=True),1e-12))
            candidate = QuadCage(original+total,best.quads)
            quality = candidate.quality()
            topology_ok = (quality['degenerate_triangles']==0 and quality['non_manifold_edges']==0
                           and quality['boundary_edges']==0 and quality['winding_consistent']
                           and quality['min_angle_degrees']>=baseline['min_angle_degrees']-.1
                           and quality['max_edge_ratio']<=baseline['max_edge_ratio']*1.01
                           and quality['max_warp_degrees']<=baseline['max_warp_degrees']+1)
            if not topology_ok:
                history.append(dict(iteration=iteration,alpha=alpha,accepted=False,reason='topology gate',quality=quality))
                continue
            predicted, metrics = masks_and_metrics(candidate,views)
            eligible = (metrics['mean']>report['mean']+1e-5 and metrics['min']>=initial['min']-.002
                        and all(c['iou']>=b['iou']-.003 for c,b in zip(metrics['per_view'],initial['per_view'])))
            record = dict(iteration=iteration,alpha=alpha,accepted=False,eligible=eligible,metrics=metrics,quality=quality)
            history.append(record)
            if eligible and (winner is None or metrics['mean']>winner[2]['mean']):
                winner = candidate,predicted,metrics,record
        if winner is None:
            break
        best,masks,report,record = winner
        record['accepted'] = True
    return best, dict(initial=initial,final=report,history=history,topology_before=baseline,topology_after=best.quality(),
                      limitations=['Fixed topology: no semantic edge-flow improvement claimed.',
                                   'Shape fit uses reconstruction views, not held-out generalization.',
                                   'Self and inter-part intersections not certified.'])


def regularize_cage(cage, views, *, iterations=12):
    """Tangential repair of poor corners, constrained by measured silhouettes.

    This never changes topology and cannot repair incorrect semantic loops.
    """
    original = cage.vertices.copy()
    best = QuadCage(original.copy(), cage.quads.copy())
    _,initial = masks_and_metrics(best,views)
    report = initial
    initial_quality = quality = best.quality()
    history=[]
    edges=np.unique(np.sort(np.stack((cage.quads,np.roll(cage.quads,-1,axis=1)),axis=2).reshape(-1,2),axis=1),axis=0)
    a,b=edges.T
    adjacency=sparse.coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(len(original),len(original))).tocsr()
    degree=np.maximum(np.asarray(adjacency.sum(axis=1)),1)
    limit=np.linalg.norm(np.ptp(original,axis=0))*.004
    for iteration in range(iterations):
        p=best.vertices[best.quads]
        e=np.roll(p,-1,axis=1)-p
        prev=np.roll(p,1,axis=1)-p
        cos=np.sum(e*prev,axis=2)/np.maximum(np.linalg.norm(e,axis=2)*np.linalg.norm(prev,axis=2),1e-20)
        angles=np.degrees(np.arccos(np.clip(cos,-1,1)))
        n1=np.cross(e[:,0],-e[:,3]);n2=np.cross(e[:,1],e[:,2])
        bad=(angles.min(axis=1)<20)|(np.sum(n1*n2,axis=1)<0)
        active=np.zeros(len(original));active[np.unique(best.quads[bad])]=1
        if not active.any():break
        normals=best.triangles().vertex_normals
        lap=adjacency@best.vertices/degree-best.vertices
        lap-=.8*np.sum(lap*normals,axis=1,keepdims=True)*normals
        delta=lap*active[:,None]
        winner=None
        for alpha in (.03,.1,.25):
            total=best.vertices+alpha*delta-original
            total*=np.minimum(1,limit/np.maximum(np.linalg.norm(total,axis=1,keepdims=True),1e-12))
            trial=QuadCage(original+total,best.quads)
            q=trial.quality()
            if (q['quality_penalty']>=quality['quality_penalty']-1e-4 or q['max_edge_ratio']>initial_quality['max_edge_ratio']*1.02
                    or q['min_angle_degrees'] < initial_quality['min_angle_degrees']-.05
                    or q['degenerate_triangles'] or not q['winding_consistent']):continue
            _,m=masks_and_metrics(trial,views)
            eligible=(m['mean']>=initial['mean']-.0015 and m['min']>=initial['min']-.003)
            record=dict(iteration=iteration,alpha=alpha,accepted=False,eligible=eligible,quality=q,metrics=m)
            history.append(record)
            if eligible and (winner is None or q['quality_penalty']<winner[1]['quality_penalty']):winner=trial,q,m,record
        if winner is None:break
        best,quality,report,record=winner
        record['accepted']=True
    return best,dict(initial=initial,final=report,topology_before=initial_quality,topology_after=quality,history=history)
