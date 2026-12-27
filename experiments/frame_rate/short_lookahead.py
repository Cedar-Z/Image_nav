"""Shorten the route action prediction horizon near the projected navigation goal."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.gsnav import guide


NEAR_GOAL_M = 0.60
MIN_HORIZON_S = 0.35


@contextmanager
def short_lookahead(session, config, record):
    """Change only the route action prior's prediction horizon during this trial."""
    baseline_rank = guide.rank_actions
    stopping_radius = config['local_policy']['stopping_radius_m']
    taper_width = NEAR_GOAL_M - stopping_radius

    def rank(pose_xyyaw, target, velocities, probabilities, *, horizon_s, weight):
        goal = session.navigator.goal
        if goal is not None and taper_width > 0.0 and horizon_s > MIN_HORIZON_S:
            distance = float(np.linalg.norm(pose_xyyaw[:2] - goal.navigation_position_xy))
            if distance < NEAR_GOAL_M:
                fraction = max(0.0, (distance - stopping_radius) / taper_width)
                blend = fraction * fraction * (3.0 - 2.0 * fraction)
                shortened = MIN_HORIZON_S + blend * (horizon_s - MIN_HORIZON_S)
                record({'event': 'horizon_shortened', 'distance_m': distance, 'horizon_s': float(shortened)})
                horizon_s = shortened
        return baseline_rank(pose_xyyaw, target, velocities, probabilities, horizon_s=horizon_s, weight=weight)

    with patch.object(guide, 'rank_actions', rank):
        yield
