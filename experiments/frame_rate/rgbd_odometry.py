"""Use local RGB-D motion to correct forward odometry between map fixes."""

from collections import deque
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.geometry import inverse, wrap
from rgbd_pair_motion import estimate_rgbd_motion


MAP_FIX_MAX_AGE_S = 2.
WINDOW_S = .9
MIN_FORWARD_STEP_M = .012
MIN_WINDOW_TRAVEL_M = .050
MIN_PAIRS = 3
BLEND = .75


def _yaw(matrix):
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def _forward(matrix):
    heading = _yaw(matrix)
    return np.array([np.cos(heading), np.sin(heading)])


@contextmanager
def rgbd_odometry(session, config, record, *, shadow=False):
    """Keep original lateral/heading odometry and log RGB-D motion confidence."""
    sensors = session.sensors
    mount = session.scene.mount
    camera_to_base = inverse(mount)
    base_observe, base_reset = sensors.observe, sensors.reset
    previous = None
    offset = np.zeros(2)
    windows = deque()
    last_map_fix = 0.
    seen_fixes = 0
    counts = dict(estimated_pairs=0, consistent_pairs=0, proposed_updates=0, applied_updates=0)

    def reset(*args, **kwargs):
        nonlocal previous, last_map_fix, seen_fixes
        result = base_reset(*args, **kwargs)
        previous = None
        offset.fill(0.)
        windows.clear()
        last_map_fix = 0.
        seen_fixes = 0
        return result

    def observe(view, base, body_pose, interval):
        nonlocal previous, last_map_fix, seen_fixes
        rgb, depth, valid, raw = base_observe(view, base, body_pose, interval)
        now = session.step_index * session.control_period
        frame_id = f'sim:{session.epoch}:{session.step_index}'
        accepted_fixes = session.visual_counts['accepted']
        if accepted_fixes > seen_fixes:
            last_map_fix = now
        seen_fixes = accepted_fixes
        age = now - last_map_fix
        prev = previous
        previous = (rgb, depth, valid, raw.copy(), now, frame_id)
        if prev is None:
            return rgb, depth, valid, raw

        old_rgb, old_depth, old_valid, old_raw, old_time, old_frame_id = prev
        dt = now - old_time
        heading = _forward(old_raw)
        lateral = np.array([-heading[1], heading[0]])
        step = raw[:3, 3] - old_raw[:3, 3]
        raw_forward = float(step[:2] @ heading)
        while windows and windows[0][0] < now - WINDOW_S:
            windows.popleft()
        if .5 * interval <= dt <= 1.5 * interval and raw_forward >= MIN_FORWARD_STEP_M:
            measured_at = perf_counter()
            relative, details = estimate_rgbd_motion(old_rgb, old_depth, old_valid, rgb, depth, valid, sensors.K)
            counts['estimated_pairs'] += 1
            evidence = dict(event='rgbd_odometry_pair', frame_id=frame_id, previous_frame_id=old_frame_id,
                            raw_forward_m=raw_forward, map_fix_age_s=age, shadow=shadow, geometry=details,
                            elapsed_ms=1000. * (perf_counter() - measured_at), correction_m=0.)
            if relative is not None:
                relative_base = mount @ relative @ camera_to_base
                visual_step = old_raw[:3, :3] @ relative_base[:3, 3]
                visual_forward = float(visual_step[:2] @ heading)
                discrepancy = visual_step - step
                yaw_error = float(abs(wrap(_yaw(old_raw @ relative_base) - _yaw(raw))))
                consistent = (abs(visual_forward - raw_forward) <= .014 + .25 * raw_forward
                              and abs(discrepancy[:2] @ lateral) <= .018 + .20 * raw_forward
                              and abs(discrepancy[2]) <= .026 and yaw_error <= .055)
                evidence.update(visual_forward_m=visual_forward, consistent=bool(consistent), yaw_error_rad=yaw_error)
                if consistent:
                    counts['consistent_pairs'] += 1
                    windows.append((now, raw_forward, visual_forward))
                    raw_sum = sum(pair[1] for pair in windows)
                    if len(windows) >= MIN_PAIRS and raw_sum >= MIN_WINDOW_TRAVEL_M:
                        ratio = sum(pair[2] for pair in windows) / raw_sum
                        if .8 <= ratio <= 1.30 and age >= MAP_FIX_MAX_AGE_S:
                            correction = (ratio - 1.) * raw_forward * BLEND
                            evidence.update(correction_m=correction, window_scale=ratio)
                            counts['proposed_updates'] += 1
                            if not shadow:
                                offset[:] += correction * heading
                                counts['applied_updates'] += 1
            record(evidence)
        if shadow or not offset.any():
            return rgb, depth, valid, raw
        output = raw.copy()
        output[:2, 3] += offset
        return rgb, depth, valid, output

    with patch.object(sensors, 'observe', observe), patch.object(sensors, 'reset', reset):
        try:
            yield
        finally:
            record(dict(event='rgbd_odometry', shadow=shadow, sensor_hz=config['rates']['sensor_hz'],
                        cumulative_xy_correction_m=offset.tolist(), **counts))
