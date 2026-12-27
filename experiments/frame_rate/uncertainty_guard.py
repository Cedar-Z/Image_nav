"""Widen both action-safety footprints as distance from the last map fix grows."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import action_guard as guard_module
from measured_twist_guard import measured_twist_guard


STALE_FIX_SECONDS = 2.
TIME_RAMP_SECONDS = 1.
TRAVEL_GATE_M = .30
MARGIN_GROWTH = np.array([.10, .075])
MAX_EXTRA_MARGIN_M = np.array([.12, .08])


class _FixTravel:
    """Track planar odometry path length since the last accepted map pose."""

    def __init__(self):
        self.epoch = None
        self.frame_id = None
        self.previous_xy = None
        self.fix_s = None
        self.travel_m = 0.

    def observe(self, frame, now, *, accepted_fix=False):
        if frame is None:
            return np.zeros(2)
        if self.epoch != frame.odometry_epoch:
            self.epoch = frame.odometry_epoch
            self.frame_id = None
            self.previous_xy = None
            self.fix_s = None
            self.travel_m = 0.

        if accepted_fix:
            self.fix_s = now
            self.travel_m = 0.
            self.previous_xy = None

        if self.frame_id != frame.frame_id or accepted_fix:
            self.frame_id = frame.frame_id
            transform = np.asarray(frame.T_odometry_base, dtype=float)
            if transform.shape == (4, 4) and np.isfinite(transform[:2, 3]).all():
                xy = transform[:2, 3]
                if self.previous_xy is not None and self.fix_s is not None:
                    self.travel_m += float(np.linalg.norm(xy - self.previous_xy))
                self.previous_xy = xy.copy()

        if self.fix_s is None:
            return np.zeros(2)
        age_weight = np.clip((now - self.fix_s - STALE_FIX_SECONDS) / TIME_RAMP_SECONDS, 0., 1.)
        exposed_travel = max(0., self.travel_m - TRAVEL_GATE_M)
        return age_weight * np.minimum(MARGIN_GROWTH * exposed_travel, MAX_EXTRA_MARGIN_M)


def _extend_axis(axis, margin):
    if margin <= 0.:
        return axis
    spacing = float(np.min(np.diff(axis)))
    count = int(np.ceil(margin / spacing))
    before = np.linspace(axis[0] - margin, axis[0], count + 1)[:-1]
    after = np.linspace(axis[-1], axis[-1] + margin, count + 1)[1:]
    return np.concatenate((before, axis, after))


@contextmanager
def uncertainty_guard(session, config, record):
    """Use the measured-twist guard with a stale-odometry footprint allowance."""
    travel = _FixTravel()
    navigator = session.navigator
    original_apply_visual = session.apply_visual
    base = guard_module.ActionShield
    active_frames = set()
    fully_rejected_frames = set()
    fallback_veto_frames = set()
    max_margin = np.zeros(2)
    first_applied_s = None

    def sim_time():
        return session.step_index * session.control_period

    def apply_visual(frame, estimate):
        accepted = original_apply_visual(frame, estimate)
        if accepted:
            latest = navigator.frame
            if latest is None or latest.odometry_epoch != frame.odometry_epoch:
                latest = frame
            travel.observe(latest, sim_time(), accepted_fix=True)
        return accepted

    class UncertaintyShield(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.expanded = {}
            self.expanded_margin = None
            self.pending_fallback = None

        def _allowed_footprint(self, footprint):
            nonlocal first_applied_s
            now = sim_time()
            frame = navigator.frame
            margin = travel.observe(frame, now)
            if not margin.any():
                return footprint
            active_frames.add((frame.odometry_epoch, frame.frame_id))
            if first_applied_s is None:
                first_applied_s = now
            np.maximum(max_margin, margin, out=max_margin)

            if not np.array_equal(margin, self.expanded_margin):
                self.expanded.clear()
                self.expanded_margin = margin
            key = id(footprint)
            if key not in self.expanded:
                # Keep the original samples exactly, then cover the new rim.
                x = _extend_axis(np.unique(footprint[:, 0]), margin[0])
                y = _extend_axis(np.unique(footprint[:, 1]), margin[1])
                xx, yy = np.meshgrid(x, y)
                self.expanded[key] = (footprint, np.c_[xx.ravel(), yy.ravel()])
            return self.expanded[key][1]

        def rollout(self, xyyaw, velocities, measured_velocity=None, *, footprint=None, applied_command=None):
            original = self.footprint if footprint is None else footprint
            widened = self._allowed_footprint(original)
            safe, stops = super().rollout(xyyaw, velocities, measured_velocity,
                                         footprint=widened, applied_command=applied_command)
            if original is self.footprint:
                self.pending_fallback = None
            if widened is not original and len(safe) and not safe.any():
                frame = navigator.frame
                key = (frame.odometry_epoch, frame.frame_id)
                fully_rejected_frames.add(key)
                if original is self.footprint:
                    self.pending_fallback = key, xyyaw, velocities, measured_velocity, applied_command
            return safe, stops

        def pose_clear(self, xyyaw, footprint):
            widened = self._allowed_footprint(footprint)
            clear = super().pose_clear(xyyaw, widened)
            if not clear or widened is footprint or footprint is not self.body_footprint or self.pending_fallback is None:
                return clear

            key, pose, velocities, measured_velocity, applied_command = self.pending_fallback
            self.pending_fallback = None
            frame = navigator.frame
            if key != (frame.odometry_epoch, frame.frame_id) or not np.array_equal(pose, xyyaw):
                return clear
            # Widening padded checks must not unlock the smaller nominal
            # footprint when ordinary padded actions already existed.
            baseline_safe, _ = super().rollout(pose, velocities, measured_velocity,
                                               footprint=self.footprint, applied_command=applied_command)
            if baseline_safe.any():
                fallback_veto_frames.add(key)
                return False
            return True

    try:
        with (patch.object(session, 'apply_visual', apply_visual),
              patch.object(guard_module, 'ActionShield', UncertaintyShield),
              measured_twist_guard(session, config, record)):
            yield
    finally:
        record(dict(event='uncertainty_guard', active_frames=len(active_frames),
                    fully_rejected_widened_frames=len(fully_rejected_frames),
                    padded_fallback_veto_frames=len(fallback_veto_frames),
                    first_applied_s=first_applied_s, max_extra_margin_m=max_margin.tolist()))
