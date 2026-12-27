"""Supplemental search using a denser atlas of camera views near the boundary."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

from ..geometry import pose
from . import goal_recovery as first

CACHE = Path(__file__).resolve().parents[1]/'runs/goal-study/edge.npz'


def signature(atlas):
    return json.dumps(dict(scene=atlas.metadata, version=1), sort_keys=True)


def build(atlas, grid):
    angles = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    xy = grid.world(np.argwhere(grid.free))
    cells = grid.cells(xy)
    xy = xy[(cells%2==0).all(axis=1)]
    camera = xy[:,None,:]+atlas.mount[0,3]*np.stack([np.cos(angles),np.sin(angles)], axis=1)
    ij = grid.cells(camera)
    d = distance_transform_edt(~grid.free)*grid.config.resolution_m
    inside = ((ij>=0)&(ij<grid.free.shape)).all(axis=-1)
    i,j = np.where(inside)
    valid = d[tuple(ij[i,j].T)] >= .10
    poses = np.column_stack([xy[i[valid]],angles[j[valid]]])
    print(len(poses),'boundary views',flush=True)
    c = atlas.config['camera']
    K = np.array(c['K'],dtype=float)
    K[0] *= 96/c['width']
    K[1] *= 72/c['height']
    views = []
    for k,p in enumerate(poses):
        view = atlas.renderer.render(pose(*p,z=c['body_height_m'])@atlas.mount,K,96,72)
        views.append(cv2.resize(view.rgb,(32,24),interpolation=cv2.INTER_AREA))
        if (k+1)%2000==0:
            print(k+1,flush=True)
    CACHE.parent.mkdir(exist_ok=True,parents=True)
    with CACHE.with_suffix('.tmp').open('wb') as f:
        np.savez(f,poses=poses,rgb=np.stack(views),signature=signature(atlas))
    CACHE.with_suffix('.tmp').replace(CACHE)


def search(atlas, grid, rgb, K):
    with np.load(CACHE, allow_pickle=False) as stored:
        if str(stored['signature'])!=signature(atlas):
            raise ValueError('Boundary atlas changed. Rebuild before searching.')
        poses, views = stored['poses'], stored['rgb'].astype(np.float32)/255.
    query = first.small(rgb)
    diff = views-query
    raw = np.minimum(abs(diff),.2).mean((1,2,3))
    diff -= diff.mean((1,2),keepdims=True)
    relative = np.minimum(abs(diff),.2).mean((1,2,3))
    starts = []
    for pair in zip(np.argsort(raw),np.argsort(relative)):
        for idx in pair:
            p = poses[idx]
            if not any(np.linalg.norm(q-p)<.085 for q in starts):
                starts.append(p)
        if len(starts)>=8:
            break
    c = atlas.config['camera']
    w,h = c['width'],c['height']
    matrix = np.array(K,dtype=float,copy=True)
    matrix[0] *= w/rgb.shape[1]
    matrix[1] *= h/rgb.shape[0]
    def resize(im):
        return cv2.resize(im,(96,72),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    target = resize(rgb)
    def camera(p):
        return pose(*p,z=c['body_height_m'])@atlas.mount
    def loss(p):
        view = atlas.renderer.render(camera(p),matrix,w,h)
        delta = resize(view.rgb)-target
        return float(np.minimum(abs(delta-.85*delta.mean((0,1))),.25).mean())
    # Short local simplex steps avoid jumping out of the correct basin near walls.
    matches = []
    for p in starts[:8]:
        simplex = p+np.vstack([np.zeros(3),np.diag([.04,.04,.06])])
        result = minimize(loss,p,method='Nelder-Mead',
                          options=dict(initial_simplex=simplex,maxfev=110,xatol=.0004,fatol=.00005))
        try:
            match = atlas.localize(rgb,K,prior=camera(result.x),refinement_evaluations=70)
        except ValueError as exc:
            if not str(exc).startswith(first.RESIDUAL):
                raise
        else:
            matches.append(match)
    return sorted(matches,key=lambda m: m.photometric_mae)


def recover(locate, atlas, grid, rgb, K, record):
    decisions = []
    def log(event):
        decisions.append(event)
        record(event)
    try:
        return first.recover(locate,atlas,grid,rgb,K,log)
    except ValueError:
        # Never override a competition between plausible locations.
        if not decisions or decisions[-1]['decision']!='no_fit':
            raise
        start = perf_counter()
        matches = search(atlas,grid,rgb,K)
        ok,reason,corr = first.verify(atlas,grid,rgb,K,matches)
        record(dict(event='boundary_search',decision=reason,detail_corr=corr,
                    scores=[float(m.photometric_mae) for m in matches],
                    wall_s=perf_counter()-start))
        if ok:
            return matches[0]
        raise


if __name__=='__main__':
    from .goal_study import ds
    cv2.setNumThreads(1)
    session = ds.Session(ds.load_config(),0)
    build(session.navigator.database.atlas,session.navigator.map)
