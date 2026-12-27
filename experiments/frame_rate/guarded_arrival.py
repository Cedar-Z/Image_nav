"""Reserve additional progress before braking when the final approach is clear."""

from contextlib import contextmanager
import math
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.gsnav.safety import ActionShield


ARRIVAL_RESERVE_M = .04
APPROACH_OVERSHOOT_M = .05
MAX_GOAL_PROJECTION_M = .05
MAX_FIX_AGE_S = 2.
MAX_RESERVE_S = 3.
TURN_SAMPLE_RAD = .08


def _clear_approach(shield, position, target, tight_radius):
    delta = target - position[:2]
    distance = float(np.linalg.norm(delta))
    heading = math.atan2(delta[1], delta[0])
    turn = math.remainder(heading - position[2], math.tau)
    headings = position[2] + np.linspace(0., turn, max(1, math.ceil(abs(turn) / TURN_SAMPLE_RAD)) + 1)
    if not all(shield.pose_clear([*position[:2], angle], shield.footprint) for angle in headings):
        return False

    # Check the swept padded body beyond the tighter stopping point as well.
    length = distance - max(0., tight_radius - APPROACH_OVERSHOOT_M)
    steps = max(1, math.ceil(length / (.5 * shield.map.config.resolution_m)))
    locations = position[:2] + np.linspace(0., length / distance, steps + 1)[:, None] * delta
    return all(shield.pose_clear([*xy, heading], shield.footprint) for xy in locations)


@contextmanager
def guarded_arrival(session, config, record):
    """Temporarily tighten the brake trigger on a verified open final approach."""
    navigator = session.navigator
    shield = ActionShield(navigator.map, config['robot'], config['gsnav']['safety'])
    original_reference = navigator.reference
    original_visual = session.apply_visual
    original_finish = session.finish
    epoch = session.epoch
    latest_fix = reserve_start = None
    decided = braking = False

    def sync_epoch():
        nonlocal epoch, latest_fix, reserve_start, decided, braking
        if session.epoch != epoch:
            epoch = session.epoch
            latest_fix = reserve_start = None
            decided = braking = False

    def apply_visual(frame, estimate):
        nonlocal latest_fix
        sync_epoch()
        accepted = original_visual(frame, estimate)
        if accepted:
            latest_fix = session.step_index
        return accepted

    def report(decision, **fields):
        record(dict(event='guarded_arrival', decision=decision,
                    sim_time_s=session.step_index * session.control_period, **fields))

    def reference():
        nonlocal reserve_start, decided, braking
        sync_epoch()
        position, goal, follower = navigator.tracker.x, navigator.goal, navigator.follower
        if position is None or goal is None or follower is None or follower.completed:
            return original_reference()

        nominal = navigator.stopping_radius
        tight = nominal - ARRIVAL_RESERVE_M
        target = goal.navigation_position_xy
        distance = float(np.linalg.norm(position[:2] - target))
        age_s = None if latest_fix is None else (session.step_index - latest_fix) * session.control_period
        evidence = dict(estimated_remaining_m=distance, nominal_radius_m=nominal,
                        tighter_radius_m=tight, visual_age_s=age_s)
        if reserve_start is not None or (not decided and 0. < tight < distance <= nominal):
            if age_s is None or age_s > MAX_FIX_AGE_S:
                reason = 'stale_fix'
            elif np.linalg.norm(goal.image_position_xy - target) > MAX_GOAL_PROJECTION_M:
                reason = 'goal_projection'
            elif reserve_start is not None and (session.step_index - reserve_start) * session.control_period >= MAX_RESERVE_S:
                reason = 'time_limit'
            elif distance > tight and not _clear_approach(shield, position, target, tight):
                reason = 'padded_approach_blocked'
            else:
                reason = None

            if reason is None and reserve_start is None:
                reserve_start = session.step_index
                decided = True
                report('reserve_started', **evidence)
            elif reason is not None:
                report('reserve_fallback' if reserve_start is not None else 'reserve_skipped',
                       reason=reason, **evidence)
                reserve_start = None
                decided = True

        active = reserve_start is not None
        if active:
            navigator.stopping_radius = tight
            try:
                command = original_reference()
            finally:
                navigator.stopping_radius = nominal
        else:
            command = original_reference()
        if follower.completed and not braking:
            braking = True
            report('brake_requested', reserve_used=active, **evidence)
        return command

    def finish(status, reason=None):
        result = original_finish(status, reason)
        if decided or braking:
            report('finished', status=status, reason=reason, reserve_used=reserve_start is not None)
        return result

    with (patch.object(navigator, 'reference', reference), patch.object(session, 'apply_visual', apply_visual),
          patch.object(session, 'finish', finish)):
        yield
