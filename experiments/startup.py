"""Simulator spawn validation and first-frame RGB-D relocalization."""
from dataclasses import replace
from time import perf_counter

import numpy as np

from ..geometry import inverse, wrap
from . import goal_edge, reliable_pose as rp


def clear_heading(plant):
    """Probe the zero-command settling period before accepting a spawn.

    Never change the task XY, mask contacts, or rotate a running robot.
    Leave the requested start available for deterministic future resets.
    """
    if not plant.contact or plant.fallen:
        return 0
    original = plant.start.copy()
    # Three adjacent contact-free directions give a 5 degree buffer either side.
    streak = {1: 0, -1: 0}
    try:
        for degrees in range(5, 96, 5):
            for sign in (1, -1):
                trial = original.copy()
                trial[2] = wrap(original[2]+np.deg2rad(sign*degrees))
                plant.initialise(trial)
                if plant.contact or plant.fallen:
                    streak[sign] = 0
                    continue
                streak[sign] += 1
                if streak[sign] >= 3:
                    offset = sign*(degrees-5)
                    trial[2] = wrap(original[2]+np.deg2rad(offset))
                    plant.initialise(trial)
                    if not plant.contact and not plant.fallen:
                        return offset
        plant.initialise(original)
        return None
    finally:
        plant.start = original


def choose(candidates):
    if not candidates:
        return None, 'no_verified_pose'
    ranked = sorted(candidates, key=lambda x: x[0])
    score, best, _ = ranked[0]
    for alt, other, _ in ranked[1:]:
        if alt > score+.25:
            break
        diff = rp.fx.planar(other.body)-rp.fx.planar(best.body)
        if np.linalg.norm(diff[:2])>.10 or abs(wrap(diff[2]))>.12:
            return None, 'ambiguous'
    return ranked[0], 'accepted'


def relocalize(atlas, grid, frame, record):
    """Use live RGB-D and measured tilt only. No spawn coordinates or marker."""
    start = perf_counter()
    check = rp.DepthCheck(frame, atlas.renderer, atlas.mount)
    stats = dict(event='start_fit', pixels=len(check.pixels))
    def finish(reason):
        record(dict(stats, decision=reason, renders=check.calls, wall_s=perf_counter()-start))
    if len(check.pixels)<max(768, .15*check.width*check.height):
        finish('sparse_depth')
        return None
    align = rp.fx._aligner(frame, atlas.renderer)
    if align is None:
        finish('sparse_depth')
        return None
    matches = goal_edge.search(atlas, grid, frame.rgb, frame.K)
    unmount = inverse(atlas.mount)
    candidates = []
    for match in matches:
        camera = rp.fx._camera_from_odometry(match.T_navigation_camera, frame.T_odometry_base,
                                             atlas.mount, unmount)
        body = camera@unmount
        fit = check.refine(check.score(body))
        diff = rp.fx.planar(fit.body)-rp.fx.planar(body)
        if (not np.isfinite(fit.body).all() or not grid.is_free(fit.body[:2,3])
                or np.linalg.norm(diff[:2])>.18 or abs(wrap(diff[2]))>.12
                or not (fit.support>=.80 and fit.loss<=1.5)):
            continue
        rgbd = align(fit.body@atlas.mount)
        if not (rgbd.supported and rgbd.photo<=.065 and rgbd.depth<=.065 and rgbd.overlap>=.74):
            continue
        estimate = replace(match, T_navigation_camera=rgbd.camera, method='startup_RGBD',
                           photometric_mae=rgbd.photo, depth_relative_mae=rgbd.depth)
        candidates.append((fit.loss+rgbd.score, fit, estimate))
    stats.update(matches=len(matches), verified=len(candidates))
    choice, reason = choose(candidates)
    if choice is None:
        finish(reason)
        return None
    _, fit, estimate = choice
    stats.update(loss=fit.loss, support=fit.support, photo=estimate.photometric_mae,
                 depth=estimate.depth_relative_mae)
    finish(reason)
    return estimate


class Startup:
    def __init__(self, record):
        self.record = record
        self.blocked = False

    def settle(self, plant):
        original = bool(plant.contact)
        yaw = clear_heading(plant)
        self.blocked = yaw is None or plant.contact or plant.fallen
        self.record(dict(event='spawn', original_contact=original, final_contact=bool(plant.contact),
                         yaw_deg=yaw, blocked=bool(self.blocked)))

    def locate(self, nav, frame):
        try:
            return nav.database.localize_frame(frame)
        except ValueError as error:
            if not (str(error).startswith('Gaussian image association rejected: photometric residual')
                    or str(error)=='initial image association ambiguous across map locations'):
                raise
            result = relocalize(nav.database.atlas, nav.map, frame, self.record)
            if result is None:
                raise
            return result
