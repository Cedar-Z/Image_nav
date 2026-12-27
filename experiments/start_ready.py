"""Experimental startup with a walking-space check and RGB-D validation."""
from copy import deepcopy
from dataclasses import replace
import sys
from unittest.mock import patch

import numpy as np

from ..geometry import inverse, wrap
from ..gsnav import live_sim
from ..gsnav.safety import ActionShield
from . import startup, start_clearance as space

rp = startup.rp


def enough(frame):
    valid = frame.valid & np.isfinite(frame.depth_m) & (frame.depth_m>.20) & (frame.depth_m<8.)
    return valid.sum()>=max(768,.15*valid.size)


def verify(atlas, grid, frame, estimate, record):
    check = rp.DepthCheck(frame,atlas.renderer,atlas.mount)
    unmount = inverse(atlas.mount)
    body = rp.fx._camera_from_odometry(estimate.T_navigation_camera, frame.T_odometry_base,
                                        atlas.mount, unmount)@unmount
    initial = check.score(body)
    def accept(x):
        return x.loss<=1.65 and x.support>=.75
    event = dict(event='start_depth',loss=initial.loss,support=initial.support)
    if accept(initial):
        record(dict(event,decision='keep'))
        return estimate
    refined = check.refine(initial)
    diff = rp.fx.planar(refined.body)-rp.fx.planar(body)
    if (accept(refined) and np.linalg.norm(diff[:2])<=.18 and abs(wrap(diff[2]))<=.12
            and grid.is_free(refined.body[:2,3])):
        evaluate = rp.fx._aligner(frame,atlas.renderer)
        match = evaluate(refined.body@atlas.mount) if evaluate is not None else None
        if match and match.supported and match.photo<=.065 and match.depth<=.065 and match.overlap>=.74:
            record(dict(event, decision='refine', final_loss=refined.loss))
            return replace(estimate,T_navigation_camera=match.camera)
    record(dict(event,decision='search'))
    result = startup.relocalize(atlas,grid,frame,record)
    if result is None:
        raise ValueError('Initial RGB-D estimate disagrees with measured depth')
    return result


class Checked(space.Clearance):
    def __init__(self,record,*,session):
        self.session = session
        cfg = session.config
        super().__init__(record,shield=ActionShield(session.navigator.map,cfg['robot'],cfg['gsnav']['safety']))

    def coverage(self):
        # Probe a fresh sensor at rest without consuming any trial noise samples.
        s = self.session
        sensors = deepcopy(s.sensors)
        sensors.reset(s.plant.xyyaw)
        base = s.plant.transform
        view = s.scene.renderer.render(base@s.scene.mount,sensors.K,*s.scene.size)
        _,depth,valid,_ = sensors.observe(view,base,s.plant.xyyaw,s.sensor_interval*s.control_period)
        return float(np.mean(valid & np.isfinite(depth) & (depth>.20) & (depth<8.)))

    def settle(self,plant):
        super().settle(plant)
        if self.blocked:
            return
        initial = self.coverage()
        if initial>=.15:
            self.record(dict(event='start_view',coverage=initial,yaw_deg=0))
            return
        # Only the simulated reset may change yaw. No turn command is sent.
        original = plant.start.copy()
        try:
            for size in range(15,181,15):
                for sign in (1,-1):
                    angle = size*sign
                    q = original.copy()
                    q[2] = wrap(q[2]+np.deg2rad(angle))
                    plant.initialise(q)
                    if plant.contact or plant.fallen or not space.can_step(self.shield,plant.xyyaw):
                        continue
                    coverage = self.coverage()
                    if coverage>=.50:
                        self.record(dict(event='start_view',coverage=initial,after=coverage,yaw_deg=angle))
                        return
            # A standing view may still be valid even without 10 cm of free space.
            for angle in (90,-90,180,45,-45,135,-135):
                q = original.copy()
                q[2] = wrap(q[2]+np.deg2rad(angle))
                plant.initialise(q)
                if plant.contact or plant.fallen:
                    continue
                coverage = self.coverage()
                if coverage>=.50:
                    self.record(dict(event='start_view',coverage=initial,after=coverage,yaw_deg=angle))
                    return
            plant.initialise(original)
            self.blocked = True
            self.record(dict(event='start_view',coverage=initial,yaw_deg=None,blocked=True))
        finally:
            plant.start = original

    def locate(self,nav,frame):
        if not enough(frame):
            raise ValueError('Insufficient initial RGB-D depth support')
        estimate = super().locate(nav,frame)
        if getattr(estimate,'method',None)=='startup_RGBD':
            return estimate
        return verify(nav.database.atlas,nav.map,frame,estimate,self.record)


class CheckedSession(live_sim.Session):
    def reset(self):
        if self.startup is not None and not isinstance(self.startup,Checked):
            self.startup = Checked(self.startup.record,session=self)
        super().reset()


def main():
    with patch.object(live_sim,'Session',CheckedSession):
        return live_sim.main(['--safe-start',*sys.argv[1:]])


if __name__=='__main__':
    raise SystemExit(main())
