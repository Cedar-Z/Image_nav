"""Optional terminal pose verification following a detected passage.

Only RGB-D, the calibrated renderer, odometry, the planned route and localization
estimates are used. All motion proposals go through the existing action guard.
"""
from contextlib import contextmanager
import math
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..geometry import inverse, pose, wrap
from ..gsnav import guide
from ..gsnav.atlas import RenderPose
from .frame_rate.terminal_rgbd import _aligner, _camera_from_odometry, _yaw
from .passage import passage_axis


def planar(transform):
    return np.r_[transform[:2,3], _yaw(transform)]


def local_fit(frame, renderer, mount, prior):
    """Search a local planar neighborhood using measured height, pitch and roll."""
    evaluate = _aligner(frame, renderer)
    if evaluate is None:
        return None
    unmount = inverse(mount)
    start = _camera_from_odometry(prior, frame.T_odometry_base, mount, unmount)
    body = start @ unmount
    initial = evaluate(start)
    best = initial
    # A small joint grid reduces coupling of horizontal translation and yaw.
    # Then refine below the precision of the earlier 3.5 cm terminal search.
    choices = []
    def candidate(origin, x, y, a):
        trial = origin.copy()
        trial[:2,3] += (x,y)
        if a:
            trial[:3,:3] = pose(0.,0.,a)[:3,:3] @ origin[:3,:3]
        return evaluate(trial @ mount)
    for dx in (-.14,0.,.14):
        for dy in (-.14,0.,.14):
            fit = initial if dx==dy==0. else candidate(body,dx,dy,0.)
            choices.append(fit)
            if fit.score < best.score:
                best = fit
    for length,angle in ((.090,.06),(.045,.03),(.0225,.015),(.01125,.0075),(.005625,.00375)):
        for axis in (2,0,1):
            origin=best.camera @ unmount
            for sign in (-1,1):
                fit=candidate(origin,sign*length*(axis==0),sign*length*(axis==1),sign*angle*(axis==2))
                if fit.score < best.score:
                    best=fit
    if (not best.supported or best.photo>.065 or best.depth>.065 or best.overlap<.74 or
            not np.isfinite(best.camera).all() or not np.isfinite(best.score)):
        return None
    x=planar(best.camera @ unmount)
    shift=np.linalg.norm(x[:2]-body[:2,3])
    if shift>.30 or abs(wrap(x[2]-_yaw(body)))>.16:
        return None
    for alt in choices:
        if alt.score<=best.score+.003 and np.linalg.norm((alt.camera @ unmount)[:2,3]-x[:2])>.12:
            return None
    if shift>.07 and initial.score-best.score<.004:
        return None
    return best


def agree(first, second, mount):
    """Express the first fit at the later frame's timestamp before comparing."""
    f1,m1=first
    f2,m2=second
    if (f1.odometry_epoch!=f2.odometry_epoch or f1.frame_id==f2.frame_id
            or not .09<=f2.timestamp-f1.timestamp<=.45):
        return None
    a=planar(m1.camera@inverse(mount)@inverse(f1.T_odometry_base)@f2.T_odometry_base)
    b=planar(m2.camera@inverse(mount))
    diff=a-b
    diff[2]=wrap(diff[2])
    if not np.isfinite(diff).all() or np.linalg.norm(diff[:2])>.045 or abs(diff[2])>.045:
        return None
    # Later observation carries higher weight to limit propagation of wheel drift.
    x=b+.3*diff
    x[2]=wrap(x[2])
    return x


def terminal_rank(velocities, probabilities, angle):
    """Prefer rotation when a nearby goal is beside the body."""
    v,w=velocities.T
    target_turn=np.clip(2.5*angle,-1.,1.)
    forward=float(abs(angle)<.38)
    cost=5.*(w-target_turn)**2 + 5.*((v>0.).astype(float)-forward)**2
    biased=probabilities*np.exp(-cost)
    return biased/biased.sum()


class _Exit:
    def __init__(self,session,mode,record):
        self.s=session
        self.nav=session.navigator
        self.mode=mode
        self.record=record
        self.epoch=None
        self.route=None
        self.axis=None

    def reset(self):
        self.epoch=self.s.epoch
        self.route=self.nav.route
        self.axis=passage_axis(self.nav.map,self.route)
        self.first=None
        self.started=self.next_fit=self.last_update=None
        self.attempts=self.fits=self.accepted=0
        self.last_attempt=-1.e6
        self.exited=False
        self.closest=math.inf
        self.progress_s=0.

    def update(self,now):
        nav=self.nav
        frame=nav.frame
        tracker=nav.tracker
        t0=perf_counter()
        match=local_fit(frame,self.s.scene.renderer,tracker.T_base_camera,tracker.matrix()@tracker.T_base_camera)
        self.fits+=1
        self.record(dict(event='exit_fit',step=self.s.step_index,sim_time_s=now,valid=match is not None,
                         wall_s=perf_counter()-t0,score=None if match is None else float(match.score)))
        if match is None:
            return 'unsupported'
        if self.first is None:
            self.first=(frame,match)
            self.next_fit=now+.2
            return 'pending'
        x=agree(self.first,(frame,match),tracker.T_base_camera)
        if x is None:
            return 'inconsistent'
        shift=x-tracker.x
        shift[2]=wrap(shift[2])
        cell=nav.map.cells(x[:2])
        if (np.linalg.norm(shift[:2])>.30 or abs(shift[2])>.16 or not nav.map.in_bounds(cell)
                or not nav.map.floor[tuple(cell)] or nav.map.obstacles[tuple(cell)]):
            return 'invalid_pose'
        estimate=RenderPose(pose(*x)@tracker.T_base_camera,0,0,None,-1,0.,float(match.photo),
                            method='paired_exit_rgbd',position_sigma_m=.015,yaw_sigma_rad=.015,
                            depth_relative_mae=float(match.depth))
        # A consistent two-frame fix can recover a drifted, overconfident
        # tracker. Enlarge prior uncertainty only for this checked update.
        old=tracker.P
        tracker.P=old+np.diag([.095**2,.095**2,.065**2])
        try:
            accepted=self.s.apply_visual(frame,estimate)
        except BaseException:
            tracker.P=old
            raise
        if not accepted:
            tracker.P=old
            return 'rejected'
        self.s.pending=None
        nav.guide.reset()
        self.accepted+=1
        self.last_update=now
        return 'corrected'

    def reference(self,base):
        s,nav=self.s,self.nav
        if self.epoch!=s.epoch or self.route is not nav.route:
            self.reset()
        if self.axis is None or nav.tracker.x is None or nav.goal is None or nav.follower is None:
            return base()
        center,direction,normal=self.axis
        position=nav.tracker.x
        if not self.exited:
            self.exited=bool((position[:2]-center)@direction>=.40 and
                             abs((position[:2]-center)@normal)<=.75)
            if not self.exited:
                return base()
        now=s.step_index*s.control_period
        goal=nav.goal.navigation_position_xy
        distance=float(np.linalg.norm(position[:2]-goal))
        if distance<self.closest-.03:
            self.closest=distance
            self.progress_s=now
        stalled=now-self.progress_s>=1.2
        fresh=s.step_index%s.sensor_interval==0
        threshold=.49 if self.mode=='pair' and not self.accepted else .245
        if (self.started is None and fresh and self.attempts<3 and now-self.last_attempt>=.65
                and (distance<=threshold or (stalled and distance<=.62))):
            self.started=now
            self.next_fit=now+(.4 if self.mode=='settle' else 0.)
            self.attempts+=1
        if self.started is not None:
            if fresh and now>=self.next_fit-1.e-6:
                decision=self.update(now)
                if decision!='pending':
                    self.first=self.started=None
                    self.last_attempt=now
                    after=float(np.linalg.norm(nav.tracker.x[:2]-goal))
                    self.record(dict(event='exit_pose',mode=self.mode,decision=decision,sim_time_s=now,
                                     before_cm=round(distance*100,3),after_cm=round(after*100,3)))
                    distance=after
            if self.started is not None and (self.mode=='settle' or distance<=.26):
                return np.zeros(2)
        if self.last_update is None or now-self.last_update>3. or distance>.62:
            return base()
        # Trigger braking slightly inside the unchanged 22 cm evaluation circle.
        tight=min(.19,nav.stopping_radius)
        if distance<=tight:
            nav.follower.completed=True
            return np.zeros(2)
        previous=guide.rank_actions
        def rank(x,target,velocities,raw,*,horizon_s,weight):
            delta=goal-x[:2]
            angle=math.remainder(math.atan2(delta[1],delta[0])-x[2],math.tau)
            return terminal_rank(velocities,previous(x,target,velocities,raw,
                                 horizon_s=horizon_s,weight=weight),angle)
        with patch.object(nav,'stopping_radius',tight),patch.object(guide,'rank_actions',rank):
            return base()


@contextmanager
def post_passage(session,mode,record):
    if mode not in ('pair','settle'):
        raise ValueError(mode)
    state=_Exit(session,mode,record)
    original=session.tick
    nav=session.navigator
    def tick():
        base=nav.reference
        with patch.object(nav,'reference',lambda:state.reference(base)):
            return original()
    with patch.object(session,'tick',tick):
        yield
