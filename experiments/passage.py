"""Route-derived straight passage guidance. Applied before all action checks."""
from contextlib import contextmanager
from unittest.mock import patch
import math

import numpy as np

from ..gsnav import guide


def passage_axis(grid, route):
    """Find an interior run of low-clearance, nearly collinear route samples."""
    if route is None or len(route) < 5:
        return None
    xy = np.asarray(route, dtype=float)[:, :2]
    cells = grid.cells(xy)
    if np.any(cells < 0) or np.any(cells >= grid.free.shape):
        return None
    clear = grid.clearance[tuple(cells.T)]
    idx = np.flatnonzero(clear <= .38)
    if len(idx) == 0:
        return None
    for span in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        a, b = xy[span[0]], xy[span[-1]]
        length = float(np.linalg.norm(b-a))
        if length < .2 or length > 1.2:
            continue
        direction = (b-a)/length
        normal = np.array([-direction[1], direction[0]])
        if np.max(np.abs((xy[span]-a)@normal)) > .055:
            continue
        center = (a+b)/2
        if (center-xy[0])@direction < .48 or (xy[-1]-center)@direction < .48:
            continue
        return center, direction, normal
    return None


def steer(axis, pose, target, velocities, raw, original, mode):
    center, direction, normal = axis
    delta = np.asarray(pose[:2])-center
    along, side = float(delta@direction), float(delta@normal)
    if not (-1.60 <= along < .40 and abs(side) <= .70):
        return None
    if (target-pose[:2])@direction < -.05:
        return None
    if mode == 'aim':
        point = center+(along+.55)*direction
        return original(pose, point, velocities, raw, horizon_s=.8, weight=12.)
    # Cross-track feedback aims down the passage when centered. Bias the
    # learned action probabilities without bypassing any feasibility checks.
    desired = math.atan2(direction[1],direction[0])-math.atan2(side,.45)
    error = math.remainder(desired-pose[2], 2*math.pi)
    angular = np.clip(2.5*error,-1.,1.)
    forward = float(abs(error) < .42)
    v,w = velocities.T
    cost = 6.*(w-angular)**2 + 6.*((v > 0.).astype(float)-forward)**2
    cost += 1.8*((v==0.) & (w==0.))
    p = (.95*np.asarray(raw)+.05/len(raw))*np.exp(-cost)
    return p/p.sum()


@contextmanager
def alignment(navigator, mode, record):
    if mode not in ('aim','steer'):
        raise ValueError(mode)
    previous = guide.rank_actions
    tracked_route = axis = None
    active = detected = 0

    def rank(pose, target, velocities, probabilities, *, horizon_s, weight):
        nonlocal tracked_route, axis, active, detected
        if navigator.route is not tracked_route:
            tracked_route = navigator.route
            axis = passage_axis(navigator.map, tracked_route)
            detected += int(axis is not None)
        if axis is not None:
            p = steer(axis, pose, target, velocities, probabilities, previous, mode)
            if p is not None:
                active += 1
                return p
        return previous(pose, target, velocities, probabilities, horizon_s=horizon_s, weight=weight)

    with patch.object(guide, 'rank_actions', rank):
        try:
            yield
        finally:
            record(dict(event='alignment', mode=mode, detected=detected, active=active))
