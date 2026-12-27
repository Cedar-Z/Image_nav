"""Measure sensitivity to the simulated forward odometry gain."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


# The disturbance in FieldSensors explicitly multiplies forward travel by .86.
# This reciprocal is a simulator ablation, independent of the work route.
SIMULATED_FORWARD_SCALE = 1. / .86


def _forward_axis(transform):
    yaw = np.arctan2(transform[1, 0], transform[0, 0])
    return np.array([np.cos(yaw), np.sin(yaw)])


class _ForwardOdometry:
    def __init__(self, scale):
        self.scale = float(scale)
        if not np.isfinite(self.scale) or self.scale <= 0.:
            raise ValueError('forward odometry scale must be finite and positive')
        self.reset()

    def reset(self):
        self.previous = None
        self.offset = np.zeros(2)
        self.raw_forward_m = 0.
        self.increment_count = 0

    def observe(self, raw):
        if self.previous is None:
            self.previous = raw.copy()
            return raw
        axis = _forward_axis(self.previous)
        raw_forward = float((raw[:2, 3] - self.previous[:2, 3]) @ axis)
        self.offset += (self.scale - 1.) * raw_forward * axis
        self.raw_forward_m += raw_forward
        self.increment_count += 1
        self.previous = raw.copy()
        corrected = raw.copy()
        corrected[:2, 3] += self.offset
        return corrected


@contextmanager
def calibrated_odometry(session, config, record, *, forward_scale=SIMULATED_FORWARD_SCALE):
    """Apply a fixed forward gain to observations before any navigation consumer."""
    sensors = session.sensors
    calibrator = _ForwardOdometry(forward_scale)
    original_reset, original_observe = sensors.reset, sensors.observe
    resets = 0

    def reset(*args, **kwargs):
        nonlocal resets
        result = original_reset(*args, **kwargs)
        calibrator.reset()
        resets += 1
        return result

    def observe(*args, **kwargs):
        rgb, depth, valid, odometry = original_observe(*args, **kwargs)
        return rgb, depth, valid, calibrator.observe(odometry)

    with patch.object(sensors, 'reset', reset), patch.object(sensors, 'observe', observe):
        try:
            yield
        finally:
            record(dict(event='forward_odometry_scale', forward_scale=calibrator.scale,
                        sensor_hz=config['rates']['sensor_hz'], resets=resets,
                        increment_count=calibrator.increment_count, raw_forward_m=calibrator.raw_forward_m,
                        corrected_forward_m=calibrator.raw_forward_m * calibrator.scale,
                        cumulative_xy_correction_m=calibrator.offset.tolist()))


def fit_forward_scale(config):
    """Fit a gain from independent open-floor Go2 runs, outside navigation."""
    from go2_gs_image_nav.configuration import intrinsics
    from go2_gs_image_nav.gsnav.quadruped import Go2Plant
    from go2_gs_image_nav.gsnav.sim_sensors import FieldSensors
    from go2_gs_image_nav.navigation_map import NavigationMap

    floor = np.ones((100, 100), dtype=bool)
    area = NavigationMap(floor, np.zeros_like(floor), [-5., -5.])
    plant = Go2Plant(area, [0., 0., 0.])
    camera = config['camera']
    size = (camera['height'], camera['width'])
    # Photometry and depth are immaterial here. Keep the normal dimensions so
    # FieldSensors samples the same observation noise as it does in navigation.
    view = SimpleNamespace(rgb=np.full((*size, 3), 116, np.uint8), depth_m=np.full(size, 2., np.float32),
                           alpha=np.ones(size, np.float32))
    travel_s = 3.
    reports = []
    for hz in (5, 10):
        for index, heading in enumerate((-.85, 1.35)):
            seed = 860000 + 10 * hz + index
            sensor = FieldSensors(intrinsics(config), config['gsnav']['sim2real'], seed)
            plant.initialise([0., 0., heading])
            previous_pose = plant.xyyaw
            sensor.reset(previous_pose)
            interval = 1. / hz
            previous_raw = sensor.observe(view, plant.transform, previous_pose, interval)[3]
            raw_m = actual_m = 0.
            for _ in range(round(travel_s * hz)):
                plant.step([config['robot']['maximum_speed'], 0.], interval)
                current_pose = plant.xyyaw
                raw = sensor.observe(view, plant.transform, current_pose, interval)[3]
                raw_m += float((raw[:2, 3] - previous_raw[:2, 3]) @ _forward_axis(previous_raw))
                yaw = previous_pose[2]
                actual_m += float((current_pose[:2] - previous_pose[:2]) @ [np.cos(yaw), np.sin(yaw)])
                previous_pose, previous_raw = current_pose, raw
            if plant.contact or plant.fallen or raw_m < .4 or actual_m < .4:
                raise ValueError('the open-floor forward calibration did not produce a clean trajectory')
            reports.append(dict(sensor_hz=hz, seed=seed, initial_heading_rad=heading,
                                duration_s=travel_s, raw_forward_m=raw_m, actual_forward_m=actual_m))

    raw = np.array([row['raw_forward_m'] for row in reports])
    actual = np.array([row['actual_forward_m'] for row in reports])
    return dict(forward_scale=float((raw @ actual) / (raw @ raw)), trajectories=reports)
