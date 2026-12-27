"""Require a clear post-brake action that makes progress toward the guide target."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import successor_guard as guard_module
from go2_gs_image_nav.geometry import wrap


MIN_TRANSLATION_PROGRESS_M = .002
MIN_HEADING_PROGRESS_RAD = .01


@contextmanager
def progress_successor_guard(session, config, record):
    has_successor = guard_module._has_successor
    navigator = session.navigator
    checks = rejected = filtered_stops = 0

    def has_progress(shield, poses, velocities):
        nonlocal checks, rejected, filtered_stops
        target = navigator.guide.target
        if target is None:
            return has_successor(shield, poses, velocities)
        target = np.asarray(target, dtype=float)
        if target.shape != (2,) or not np.isfinite(target).all():
            return has_successor(shield, poses, velocities)

        poses = np.asarray(poses, dtype=float)
        velocities = np.asarray(velocities, dtype=float)
        result = np.zeros(len(poses), dtype=bool)
        valid_starts = np.isfinite(poses).all(axis=1)
        if not len(velocities) or not valid_starts.any():
            return result
        starts = np.repeat(poses[valid_starts], len(velocities), axis=0)
        commands = np.tile(velocities, (int(valid_starts.sum()), 1))
        safe, final = shield.rollout(starts, commands, footprint=shield.body_footprint)
        safe &= np.isfinite(final).all(axis=1)

        before, after = target - starts[:, :2], target - final[:, :2]
        distance_gain = np.linalg.norm(before, axis=1) - np.linalg.norm(after, axis=1)
        heading_before = np.abs(wrap(np.arctan2(before[:, 1], before[:, 0]) - starts[:, 2]))
        heading_after = np.abs(wrap(np.arctan2(after[:, 1], after[:, 0]) - final[:, 2]))
        forward = commands[:, 0] > 0.
        turning = (commands[:, 0] == 0.) & (commands[:, 1] != 0.)
        progressing = (forward & (distance_gain >= MIN_TRANSLATION_PROGRESS_M)) | (
            turning & (heading_before - heading_after >= MIN_HEADING_PROGRESS_RAD))
        viable = (safe & progressing).reshape(-1, len(velocities)).any(axis=1)
        result[valid_starts] = viable
        checks += len(starts)
        rejected += int((safe & ~progressing).sum())
        filtered_stops += int((safe.reshape(-1, len(velocities)).any(axis=1) & ~viable).sum())
        return result

    def record_progress(event):
        record(dict(event, progress_successor_checks=checks, progress_successor_rejections=rejected,
                    progress_filtered_stops=filtered_stops))

    with patch.object(guard_module, '_has_successor', has_progress):
        with guard_module.successor_guard(session, config, record_progress, robust=False):
            yield
