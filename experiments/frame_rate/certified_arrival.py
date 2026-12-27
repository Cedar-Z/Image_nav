"""Verify arrival from a stopped visual observation before reporting success."""

from contextlib import contextmanager
from dataclasses import dataclass
import math
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.gsnav.safety import ActionShield
from guarded_arrival import APPROACH_OVERSHOOT_M, ARRIVAL_RESERVE_M, MAX_GOAL_PROJECTION_M, _clear_approach


MIN_INLIERS = 30
MIN_INLIER_RATIO = .40
MAX_REPROJECTION_PX = 1.6
MAX_POSITION_INNOVATION_M = .24
MAX_YAW_INNOVATION_RAD = .30
CONFIRMATION_RESERVE_M = .02
MAX_CORRECTION_M = .15
MAX_CORRECTION_S = 3.


@dataclass
class _Correction:
    start_step: int
    last_frame: str
    last_xy: np.ndarray
    travel_m: float = 0.

    def observe(self, frame):
        if frame.frame_id != self.last_frame:
            xy = frame.T_odometry_base[:2, 3]
            self.travel_m += float(np.linalg.norm(xy - self.last_xy))
            self.last_frame, self.last_xy = frame.frame_id, xy.copy()


@contextmanager
def certified_arrival(session, config, record):
    """After braking, verify the image goal or try one bounded safe correction."""
    navigator = session.navigator
    shield = ActionShield(navigator.map, config['robot'], config['gsnav']['safety'])
    original_finish = session.finish
    original_reference = navigator.reference
    epoch = session.epoch
    correction = None

    def sync_epoch():
        nonlocal epoch, correction
        if session.epoch != epoch:
            epoch, correction = session.epoch, None

    def report(decision, **fields):
        record(dict(event='certified_arrival', decision=decision, sim_time_s=session.step_index * session.control_period,
                    correction_travel_m=None if correction is None else correction.travel_m, **fields))

    def unconfirmed(reason, evidence):
        report('unconfirmed', reason=reason, **evidence)
        return original_finish('failed', 'arrival_pose_unconfirmed')

    def reference():
        sync_epoch()
        if correction is None:
            return original_reference()

        correction.observe(session.frame)
        correction_s = (session.step_index - correction.start_step) * session.control_period
        if correction.travel_m >= MAX_CORRECTION_M or correction_s >= MAX_CORRECTION_S:
            report('correction_brake_limit', reason='travel' if correction.travel_m >= MAX_CORRECTION_M else 'time')
            navigator.follower.completed = True
            return np.zeros_like(session.command)

        nominal = navigator.stopping_radius
        navigator.stopping_radius = nominal - ARRIVAL_RESERVE_M
        try:
            return original_reference()
        finally:
            navigator.stopping_radius = nominal

    def correction_clear(position, target, base_radius):
        distance = float(np.linalg.norm(position[:2] - target))
        if distance == 0.:
            return shield.pose_clear(position, shield.footprint)
        # The inner arrival reserve may shorten the brake radius a second time.
        radius = max(base_radius - 2 * ARRIVAL_RESERVE_M, distance - MAX_CORRECTION_M + APPROACH_OVERSHOOT_M)
        return _clear_approach(shield, position, target, radius)

    def finish(status, reason=None):
        nonlocal correction
        sync_epoch()
        if status != 'reached' or session.status != 'braking':
            return original_finish(status, reason)

        tracker = navigator.tracker
        goal = navigator.goal
        radius = navigator.stopping_radius
        elapsed = (session.step_index - session.last_capture_step) * session.control_period
        evidence = dict(nominal_radius_m=radius, after_correction=correction is not None)
        if not np.isfinite(elapsed) or elapsed <= 0. or goal is None or tracker.x is None:
            return unconfirmed('fresh_capture_unavailable', evidence)

        observe = session.sensors.observe

        def observe_stopped(view, base, xyyaw, _interval):
            return observe(view, base, xyyaw, elapsed)

        session.pending = None
        with patch.object(session.sensors, 'observe', observe_stopped):
            session.capture()
        frame = session.frame
        if correction is not None:
            correction.observe(frame)
        evidence['frame_id'] = frame.frame_id
        prior = tracker.matrix() @ session.scene.mount
        try:
            estimate = navigator.database.localize_frame(frame, prior=prior)
        except ValueError:
            return unconfirmed('stopped_visual_match_missing', evidence)

        inliers, matches = estimate.inliers, estimate.matches
        reprojection = estimate.reprojection_median_px
        evidence.update(inliers=inliers, matches=matches, reprojection_px=reprojection)
        if (estimate.reference_view < 0 or inliers < MIN_INLIERS or matches <= 0
                or inliers / matches < MIN_INLIER_RATIO or reprojection is None
                or not np.isfinite(reprojection) or reprojection > MAX_REPROJECTION_PX):
            return unconfirmed('weak_stopped_visual_match', evidence)

        measured = tracker.measurement(estimate, frame.T_odometry_base)
        shift = float(np.linalg.norm(measured[:2] - tracker.x[:2]))
        turn = abs(math.remainder(measured[2] - tracker.x[2], math.tau)) if np.isfinite(measured[2]) else math.inf
        distance = float(np.linalg.norm(measured[:2] - goal.image_position_xy))
        if not np.isfinite([shift, turn, distance]).all():
            return unconfirmed('invalid_stopped_visual_match', evidence)
        evidence.update(visual_image_distance_m=distance, position_innovation_m=shift, yaw_innovation_rad=turn)
        if shift > MAX_POSITION_INNOVATION_M or turn > MAX_YAW_INNOVATION_RAD:
            return unconfirmed('stopped_pose_innovation', evidence)
        if not session.apply_visual(frame, estimate):
            return unconfirmed('stopped_pose_filter_rejected', evidence)
        evidence['fused_image_distance_m'] = float(np.linalg.norm(tracker.x[:2] - goal.image_position_xy))
        if distance <= radius - CONFIRMATION_RESERVE_M:
            report('confirmed', **evidence)
            return original_finish('reached')
        if correction is not None:
            return unconfirmed('outside_after_correction', evidence)
        if radius <= 2 * ARRIVAL_RESERVE_M or distance > radius + MAX_CORRECTION_M:
            return unconfirmed('correction_out_of_range', evidence)

        target = goal.navigation_position_xy
        if (np.linalg.norm(goal.image_position_xy - target) > MAX_GOAL_PROJECTION_M
                or not correction_clear(measured, target, radius) or not correction_clear(tracker.x, target, radius)):
            return unconfirmed('correction_approach_blocked', evidence)
        try:
            navigator.plan()
        except ValueError:
            return unconfirmed('correction_replan_rejected', evidence)
        if not np.array_equal(navigator.goal.navigation_position_xy, target):
            navigator.goal = goal
            return unconfirmed('correction_changed_goal', evidence)
        correction = _Correction(session.step_index, frame.frame_id, frame.T_odometry_base[:2, 3].copy())
        session.status, session.reason = 'running', None
        report('correction_started', **evidence)
        return None

    with patch.object(navigator, 'reference', reference), patch.object(session, 'finish', finish):
        yield
