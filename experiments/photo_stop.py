"""Keep the navigable projection for planning and check arrival at the estimated photo."""
from contextlib import contextmanager
import math
from unittest.mock import patch

import numpy as np

from . import exit_fix as fx

PHOTO_RADIUS = .19
LOCAL_RANGE = .35


def ranges(nav):
    """Return XY distances to the planning point and the localized camera."""
    position = nav.tracker.x[:2]
    return (float(np.linalg.norm(nav.goal.navigation_position_xy-position)),
            float(np.linalg.norm(nav.goal.image_position_xy-position)))


def rerank(previous, photo):
    def rank(x, target, velocities, probabilities, *, horizon_s, weight):
        # Preserve the planner's reachable subgoal. Only bias existing proposals.
        raw = previous(x, target, velocities, probabilities, horizon_s=horizon_s, weight=weight)
        delta = photo - x[:2]
        yaw = math.remainder(math.atan2(delta[1],delta[0])-x[2], math.tau)
        return fx.terminal_rank(velocities,raw,yaw)
    return rank


class PhotoExit(fx._Exit):
    def __init__(self, session, method, record):
        super().__init__(session,'pair',record)
        self.method = method
        self.deferred = False

    def reset(self):
        super().reset()
        self.deferred = False

    def reference(self, base):
        # Use the corrected pose, including a correction applied on this tick.
        command = super().reference(base)
        nav = self.nav
        if nav.goal is None or nav.tracker.x is None or nav.follower is None:
            return command
        photo = nav.goal.image_position_xy
        gap = float(np.linalg.norm(photo-nav.goal.navigation_position_xy))
        if gap <= 1.e-6:
            return command
        plan_m, photo_m = ranges(nav)
        requested = nav.follower.completed
        if not requested and not self.deferred:
            return command
        radius = min(PHOTO_RADIUS,nav.stopping_radius)
        now = self.s.step_index*self.s.control_period
        if photo_m<=radius and plan_m<=LOCAL_RANGE and self.started is None:
            nav.follower.completed = True
            self.record(dict(event='photo_stop',decision='brake',sim_time_s=now,
                             photo_m=photo_m,plan_m=plan_m,offset_m=gap))
            return np.zeros(2)
        if not requested:
            return command
        # A brake proposal is made before the session stops the plant.
        # Cancel that proposal, never inject an unchecked velocity.
        nav.follower.completed = False
        if not self.deferred:
            self.record(dict(event='photo_stop',decision='defer',sim_time_s=now,
                             photo_m=photo_m,plan_m=plan_m,offset_m=gap))
        self.deferred = True
        rank = fx.guide.rank_actions
        if self.method=='aim' and plan_m<=LOCAL_RANGE:
            rank = rerank(rank,photo)
        # Disable only the distance shortcut for this retry (even at exactly
        # zero plan distance). The action shield and velocity controller remain.
        with patch.object(nav,'stopping_radius',-1.), patch.object(fx.guide,'rank_actions',rank):
            return base()


@contextmanager
def photo_stop(session, method, record):
    """Install the paired post-passage check plus photo-based stop verification."""
    if method not in ('check','aim'):
        raise ValueError(method)
    state = PhotoExit(session,method,record)
    tick,nav = session.tick,session.navigator
    def step():
        base = nav.reference
        with patch.object(nav,'reference',lambda: state.reference(base)):
            return tick()
    with patch.object(session,'tick',step):
        yield
