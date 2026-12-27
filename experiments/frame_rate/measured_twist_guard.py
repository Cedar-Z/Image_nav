"""Recheck guarded actions against observed planar motion near obstacles."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import action_guard as guard_module
from go2_gs_image_nav.geometry import wrap
from go2_gs_image_nav.gsnav.selection import choose


CLEARANCE_GATE_M = .55


class _FrameTwist:
    def __init__(self, sensor_hz):
        self.expected_interval = 1. / sensor_hz
        self.key = None
        self.previous = None
        self.twist = None

    def observe(self, frame):
        key = frame.odometry_epoch, frame.frame_id
        if key == self.key:
            return self.twist
        self.key = key
        self.twist = None
        try:
            transform = np.asarray(frame.T_odometry_base, dtype=float)
            stamp = float(frame.timestamp)
        except (TypeError, ValueError):
            self.previous = None
            return None
        if (not all(key) or transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.isfinite(stamp) or np.linalg.norm(transform[:2, 0]) < 1.e-6):
            self.previous = None
            return None

        xy = transform[:2, 3].copy()
        yaw = np.arctan2(transform[1, 0], transform[0, 0])
        previous = self.previous
        self.previous = frame.odometry_epoch, stamp, xy, yaw
        if previous is None or previous[0] != frame.odometry_epoch:
            return None
        interval = stamp - previous[1]
        if not .5 * self.expected_interval <= interval <= 2.5 * self.expected_interval:
            return None

        dx, dy = xy - previous[2]
        cosine, sine = np.cos(yaw), np.sin(yaw)
        velocity = np.array([cosine * dx + sine * dy, -sine * dx + cosine * dy,
                             wrap(yaw - previous[3])]) / interval
        if np.isfinite(velocity).all():
            self.twist = velocity
        return self.twist


@contextmanager
def measured_twist_guard(session, config, record):
    """Retain original command checks and add a sensed-twist check when tight."""
    base = guard_module.ActionShield
    navigator = session.navigator
    estimator = _FrameTwist(config['rates']['sensor_hz'])
    measured_frames, checked_frames, disagreement_frames, alternate_frames, stop_frames = (set() for _ in range(5))

    class MeasuredShield(base):
        def _intersection(self, pose, velocities, safe, stops, twist, footprint, applied_command):
            if twist is None:
                return safe
            key = estimator.key
            measured_frames.add(key)
            indices = np.flatnonzero(safe)
            if footprint is None:
                indices = np.array([token for token in indices if self._near_obstacle(stops[token])], dtype=int)
            if len(indices):
                checked_frames.add(key)
                measured_safe, _ = self.rollout(pose, velocities[indices], twist, footprint=footprint,
                                                applied_command=applied_command)
                if not measured_safe.all():
                    disagreement_frames.add(key)
                safe[indices] = measured_safe
            return safe

        def _near_obstacle(self, stop):
            cell = self.map.cells(stop[:2])
            return self.map.in_bounds(cell) and self.map.clearance[tuple(cell)] <= CLEARANCE_GATE_M

        def feasible(self, pose, velocities, measured_velocity=None, *, footprint=None, applied_command=None):
            twist = estimator.observe(navigator.frame)
            safe, stops = self.rollout(pose, velocities, measured_velocity, footprint=footprint,
                                       applied_command=applied_command)
            return self._intersection(pose, velocities, safe, stops, twist, footprint, applied_command)

        def select(self, pose, velocities, probabilities, measured_velocity=None, *, quantile=None,
                   applied_command=None, forward_blocked=False):
            twist = estimator.observe(navigator.frame)
            if twist is None:
                return super().select(pose, velocities, probabilities, measured_velocity, quantile=quantile,
                                      applied_command=applied_command, forward_blocked=forward_blocked)

            admissible = velocities[:, 0] <= 0. if forward_blocked else np.ones(len(velocities), dtype=bool)
            safe, stops = self.rollout(pose, velocities, measured_velocity, applied_command=applied_command)
            safe &= admissible
            margin = self.options['margin_m']
            footprint = None
            if not safe.any() and margin > 0. and self.pose_clear(pose, self.body_footprint):
                footprint = self.body_footprint
                safe, stops = self.rollout(pose, velocities, measured_velocity, footprint=footprint,
                                           applied_command=applied_command)
                safe &= admissible
                margin = 0.
            details = dict(selected_token=None, constraint_margin_m=margin, intervened=True, feasible_actions=0)
            if not safe.any():
                return np.zeros(2), details

            original = choose(np.where(safe, probabilities, 0.), quantile)
            safe = self._intersection(pose, velocities, safe, stops, twist, footprint, applied_command)
            scores = np.where(safe, probabilities, 0.)
            if not (scores > 0.).any():
                stop_frames.add(estimator.key)
                return np.zeros(2), details
            selected = choose(scores, quantile)
            if selected != original:
                alternate_frames.add(estimator.key)
            details.update(selected_token=selected, feasible_actions=int(safe.sum()),
                           intervened=selected != choose(probabilities, quantile))
            return np.asarray(velocities[selected], dtype=float), details

    def record_summary(row):
        record(dict(row, twist_measured_frames=len(measured_frames), twist_checked_frames=len(checked_frames),
                    twist_disagreement_frames=len(disagreement_frames), twist_alternate_frames=len(alternate_frames),
                    twist_stop_frames=len(stop_frames)))

    with patch.object(guard_module, 'ActionShield', MeasuredShield):
        with guard_module.action_guard(session, config, record_summary):
            yield
