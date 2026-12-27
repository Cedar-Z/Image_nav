"""Apply forward odometry calibration during travel without a recent map fix."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from odometry_scale import _forward_axis


STALE_FIX_SECONDS = 2.
MIN_FORWARD_STEP_M = .012


@contextmanager
def stale_odometry_scale(session, config, record, *, forward_scale):
    """Gate only new corrections, retaining the odometry origin after a fix."""
    scale = float(forward_scale)
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError('forward odometry scale must be finite and positive')

    sensors = session.sensors
    original_observe = sensors.observe
    original_apply_visual = session.apply_visual
    previous = last_fix_s = first_applied_s = None
    offset = np.zeros(2)
    epoch = session.epoch
    applied_steps = 0

    def sync_epoch():
        nonlocal epoch, previous, last_fix_s, first_applied_s, applied_steps
        if epoch != session.epoch:
            epoch = session.epoch
            previous = last_fix_s = first_applied_s = None
            offset.fill(0.)
            applied_steps = 0

    def apply_visual(frame, estimate):
        nonlocal last_fix_s
        sync_epoch()
        accepted = original_apply_visual(frame, estimate)
        if accepted:
            last_fix_s = session.step_index * session.control_period
        return accepted

    def observe(*args, **kwargs):
        nonlocal previous, applied_steps, first_applied_s
        sync_epoch()
        rgb, depth, valid, raw = original_observe(*args, **kwargs)
        if previous is not None and last_fix_s is not None and session.command[0] > 0.:
            now = session.step_index * session.control_period
            if now - last_fix_s >= STALE_FIX_SECONDS:
                axis = _forward_axis(previous)
                forward = float((raw[:2, 3] - previous[:2, 3]) @ axis)
                if forward >= MIN_FORWARD_STEP_M - 1.e-12:
                    offset[:] += (scale - 1.) * forward * axis
                    applied_steps += 1
                    if first_applied_s is None:
                        first_applied_s = now

        previous = raw.copy()
        if offset.any():
            raw = raw.copy()
            raw[:2, 3] += offset
        return rgb, depth, valid, raw

    with patch.object(sensors, 'observe', observe), patch.object(session, 'apply_visual', apply_visual):
        try:
            yield
        finally:
            record(dict(event='stale_forward_odometry_scale', forward_scale=scale,
                        sensor_hz=config['rates']['sensor_hz'], applied_steps=applied_steps,
                        first_applied_s=first_applied_s, cumulative_xy_correction_m=offset.tolist()))
