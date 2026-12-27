"""Vary route clearance on the original scene without rebuilding its geometry."""

from dataclasses import replace

from scipy.ndimage import label

from ..gsnav.guide import VisualGuide
from ..navigation_map import NavigationMap


def apply_margin(session, margin_m):
    """Select a planning grid between trials, before installing navigation hooks.

    Returns the active NavigationMap. Session.reset()/begin() will initialize
    the new trial's route and goal. The scene map still defines task sampling,
    obstacle geometry and the starting positions for every arm.
    """
    if margin_m not in (0.02, 0.03, 0.04):
        raise ValueError("Expected a planning margin of 0.02, 0.03 or 0.04 m")
    if session.status in ("running", "braking", "paused"):
        raise ValueError("Change the planning margin only between trials")

    nav = session.navigator
    source = session.scene.map
    config = replace(source.config, margin_m=margin_m)
    if nav.map.config != config:
        grid = NavigationMap(source.floor.copy(), source.obstacles.copy(),
                             source.origin.copy(), config)
        components, _ = label(grid.free)
        guide = VisualGuide(grid, nav.config)
        nav.map, nav.components, nav.guide = grid, components, guide
    else:
        # A runner may replace the policy configuration between two trials.
        nav.guide.config = nav.config
        nav.guide.reset()
    return nav.map
