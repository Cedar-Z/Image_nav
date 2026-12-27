"""Verify and repair Go2 starting poses before running a simulation trial."""

from itertools import islice
import math

import numpy as np

from go2_gs_image_nav.gsnav.quadruped import Go2Plant
from go2_gs_image_nav.gsnav.safety import ActionShield


MAX_TRANSLATION_M = 0.20
MAX_TRANSLATED_CHECKS = 120
HEADING_OFFSETS_DEG = (0, *(angle for step in range(15, 180, 15) for angle in (step, -step)), 180)


class SpawnClearance:
    """Use a separate MuJoCo plant to check the ordinary standing reset."""

    def __init__(self, navigation_map, config):
        self.map = navigation_map
        self.shield = ActionShield(navigation_map, config['robot'], config['gsnav']['safety'])
        self.plant = None

    def check(self, start):
        pose = np.asarray(start, dtype=float)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError('expected a finite [x, y, heading] starting pose')
        if self.plant is None:
            self.plant = Go2Plant(self.map, pose)
        self.plant.initialise(pose)
        return dict(start=pose.tolist(), settled=self.plant.xyyaw.tolist(),
                    contact=bool(self.plant.contact), fallen=bool(self.plant.fallen))

    def _map_clear(self, pose):
        return self.shield.pose_clear(pose, self.shield.body_footprint)

    def _nearby_centers(self, xy):
        origin = self.map.cells(xy)
        radius = math.ceil(MAX_TRANSLATION_M / self.map.config.resolution_m)
        low = np.maximum(origin - radius, 0)
        high = np.minimum(origin + radius + 1, self.map.free.shape)
        local = self.map.free[low[0]:high[0], low[1]:high[1]]
        centers = self.map.world(np.argwhere(local) + low)
        distances = np.linalg.norm(centers - xy, axis=1)
        for i in np.argsort(distances, kind='stable'):
            if 0 < distances[i] <= MAX_TRANSLATION_M and self.map.line_clear(xy, centers[i]):
                yield centers[i]

    def repair(self, start):
        original = self.check(start)
        if not original['contact'] and not original['fallen']:
            return dict(original=original, selected=original, candidates_checked=0,
                        heading_change_deg=0., xy_change_m=0.)

        xy = np.asarray(original['start'][:2])
        heading = original['start'][2]
        headings = [math.remainder(heading + math.radians(delta), math.tau) for delta in HEADING_OFFSETS_DEG]
        candidates_checked = 0

        def first_clean(candidates):
            nonlocal candidates_checked
            for candidate in candidates:
                result = self.check(candidate)
                candidates_checked += 1
                if not result['contact'] and not result['fallen']:
                    return result
            return None

        same_xy_clear, same_xy_fallback = [], []
        for yaw in headings[1:]:
            candidate = (*xy, yaw)
            queue = same_xy_clear if self._map_clear(candidate) else same_xy_fallback
            queue.append(candidate)
        # A rejected footprint approximation can still be clear in MuJoCo.
        selected = first_clean(same_xy_clear + same_xy_fallback)
        if selected is None:
            translated = ((*center, yaw) for center in self._nearby_centers(xy) for yaw in headings)
            selected = first_clean(islice((pose for pose in translated if self._map_clear(pose)),
                                          MAX_TRANSLATED_CHECKS))

        if selected is None:
            return dict(original=original, selected=None, candidates_checked=candidates_checked,
                        heading_change_deg=None, xy_change_m=None)
        angle = math.remainder(selected['start'][2] - heading, math.tau)
        return dict(original=original, selected=selected, candidates_checked=candidates_checked,
                    heading_change_deg=abs(math.degrees(angle)),
                    xy_change_m=float(np.linalg.norm(np.asarray(selected['start'][:2]) - xy)))
