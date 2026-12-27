"""Optional, bounded second search for a poorly matched, ambiguous goal photo."""
import math
from time import perf_counter
import cv2
import numpy as np

from ..geometry import pose,inverse


def uncertain(result):
    return (getattr(result,'position_sigma_m',0.)>=.25 and
            getattr(result,'photometric_mae',0.)>.020)


def retry(atlas,grid,rgb,K,initial,record):
    """Use only the photo, original visual guess, calibration and static map."""
    if not uncertain(initial):
        return initial
    start=perf_counter()
    body=initial.T_navigation_camera@inverse(atlas.mount)
    xy=body[:2,3]
    yaw=math.atan2(body[1,0],body[0,0])
    # Multi-start coarse location and heading search. Keep geographically
    # distinct seeds before full-resolution, continuous SE(2) registration.
    W,H=96,72
    intrinsic=np.asarray(K,float).copy()
    intrinsic[0]*=W/rgb.shape[1]
    intrinsic[1]*=H/rgb.shape[0]
    query=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    query-=query.mean((0,1))
    height=atlas.config['camera']['body_height_m']
    candidates=[]
    for i in range(-6,7):
        for j in range(-6,7):
            if i*i+j*j>36:continue
            a=xy+np.array([i,j])*.25
            if not grid.is_free(a):continue
            for k in range(-6,7):
                camera=pose(*a,yaw+.1*k,z=height)@atlas.mount
                view=atlas.renderer.render(camera,intrinsic,W,H)
                color=view.rgb.astype(np.float32)/255.
                color-=color.mean((0,1))
                score=float(np.mean(np.minimum(np.abs(query-color),.25)))
                candidates.append((score,camera))
    seeds=[]
    matches=[]
    for _,camera in sorted(candidates,key=lambda x:x[0]):
        if any(np.linalg.norm(camera[:2,3]-other[:2,3])<.23 for other in seeds):
            continue
        seeds.append(camera)
        try:
            est=atlas.localize(rgb,K,prior=camera,refinement_evaluations=150)
        except ValueError:
            est=None
        if est is not None and np.isfinite(est.photometric_mae):
            matches.append(est)
        if len(seeds)>=12:break
    matches.sort(key=lambda x:x.photometric_mae)
    accepted=False
    if matches:
        best=matches[0]
        distinct=[x for x in matches[1:] if np.linalg.norm(
            x.T_navigation_camera[:2,3]-best.T_navigation_camera[:2,3])>.20]
        accepted=bool(best.photometric_mae<min(.018,initial.photometric_mae*.65)
                      and (not distinct or distinct[0].photometric_mae-best.photometric_mae>.005))
    record(dict(event='goal_review',accepted=accepted,wall_s=perf_counter()-start,
                coarse=len(candidates),refined=len(seeds),original=float(initial.photometric_mae),
                scores=[float(x.photometric_mae) for x in matches]))
    return best if accepted else initial
