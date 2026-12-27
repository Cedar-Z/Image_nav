"""Passage-aware visual lookahead and confidence-dependent terminal reserve."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from .exit_fix import post_passage
from .passage import passage_axis


def short_zone(axis, xy):
    if axis is None:
        return False
    center, direction, normal = axis
    delta = np.asarray(xy) - center
    return -1.60 <= delta @ direction < .40 and abs(delta @ normal) <= .70


def reserve(scores):
    """Two accepted RGB-D fits with higher residuals need a larger margin."""
    if len(scores) != 2 or not np.isfinite(scores).all():
        return .19
    return float(np.interp(max(scores), [.02, .05], [.19, .16]))


@contextmanager
def adaptive(session, near, record, *, braking=True):
    """Includes paired exit verification. Install alongside steer alignment."""
    if near not in (.5, .7):
        raise ValueError(near)
    nav = session.navigator
    guide = nav.guide
    original = guide.update
    route = axis = epoch = None
    short = False
    last_fix = None
    radius = .19
    scores = []

    def sync():
        nonlocal route, axis, epoch, short, last_fix, radius
        if route is not nav.route or epoch != session.epoch:
            route, epoch = nav.route, session.epoch
            axis = passage_axis(nav.map, route)
            short, last_fix, radius = False, None, .19
            scores.clear()

    def update(current_xy, final_xy):
        nonlocal short
        sync()
        active = short_zone(axis, current_xy)
        if short != active:
            short = active
            # Invalidate the cached subgoal, retaining the policy's frame history.
            guide.reset()
            record(dict(event='lookahead', sim_time_s=session.step_index*session.control_period,
                        short=bool(short), metres=near if short else .9))
        if not short:
            return original(current_xy, final_xy)
        options = guide.config['local_policy']
        with patch.dict(options, lookahead_m=near):
            return original(current_xy, final_xy)

    def observe(event):
        nonlocal last_fix, radius
        record(event)
        if not braking:
            return
        if event['event'] == 'exit_fit' and event['valid']:
            scores.append(event['score'])
        if event['event'] == 'exit_pose':
            if event['decision'] == 'corrected':
                last_fix = event['sim_time_s']
                radius = reserve(scores)
                record(dict(event='adaptive_radius', sim_time_s=last_fix,
                            metres=radius, scores=list(scores)))
                # Apply on the correction tick itself. tick() restores the
                # nominal evaluation radius even on an exception.
                nav.stopping_radius = min(nominal, radius)
            scores.clear()

    nominal = nav.stopping_radius
    with patch.object(guide, 'update', update), post_passage(session, 'pair', observe):
        original_tick = session.tick

        def tick():
            sync()
            now = session.step_index * session.control_period
            tight = (last_fix is not None and now-last_fix <= 3. and nav.goal is not None
                     and nav.tracker.x is not None
                     and np.linalg.norm(nav.tracker.x[:2]-nav.goal.navigation_position_xy) <= .62)
            with patch.object(nav, 'stopping_radius', min(nominal, radius) if tight else nominal):
                return original_tick()

        with patch.object(session, 'tick', tick):
            yield
