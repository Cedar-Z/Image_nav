"""Try a short command with the padded footprint before dropping the margin."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import action_guard as guard_module
from go2_gs_image_nav.gsnav.selection import choose


def _select_with_footprint(shield, footprint, pose, velocities, probabilities, measured_velocity, *,
                           quantile=None, applied_command=None, forward_blocked=False, margin):
    feasible = shield.feasible(pose, velocities, measured_velocity, footprint=footprint,
                               applied_command=applied_command)
    if forward_blocked:
        feasible &= velocities[:, 0] <= 0.
    masked = np.where(feasible, probabilities, 0.)
    if not (masked > 0.).any():
        return _no_selection(margin)
    token = choose(masked, quantile)
    return np.asarray(velocities[token], dtype=float), dict(selected_token=token,
                feasible_actions=int(feasible.sum()), constraint_margin_m=margin,
                intervened=token != choose(probabilities, quantile))


def _no_selection(margin):
    return np.zeros(2), dict(selected_token=None, feasible_actions=0,
                             constraint_margin_m=margin, intervened=True)


@contextmanager
def margin_first_guard(session, config, record):
    base_shield = guard_module.ActionShield
    full_shield = short_shield = None
    pending_short = None
    padded_short_checks = padded_short_issued = nominal_full_issued = 0

    def full_select(pose, velocities, probabilities, measured_velocity=None, **options):
        nonlocal pending_short, padded_short_checks, nominal_full_issued
        pending_short = None
        margin = full_shield.options['margin_m']
        args = pose, velocities, probabilities, measured_velocity
        result = _select_with_footprint(full_shield, full_shield.footprint, *args, margin=margin, **options)
        if result[1]['selected_token'] is not None:
            return result

        padded_short_checks += 1
        result = _select_with_footprint(short_shield, short_shield.footprint, *args, margin=margin, **options)
        if result[1]['selected_token'] is not None:
            # Let the guard issue this token through its time-limited branch.
            pending_short = result
            return _no_selection(margin)

        if margin > 0. and full_shield.pose_clear(pose, full_shield.body_footprint):
            nominal = _select_with_footprint(full_shield, full_shield.body_footprint, *args, margin=0., **options)
            nominal_full_issued += int(nominal[1]['selected_token'] is not None)
            return nominal
        return _no_selection(margin)

    def short_select(*args, **options):
        nonlocal pending_short, padded_short_issued
        if pending_short is None:
            return _no_selection(short_shield.options['margin_m'])
        result = pending_short
        pending_short = None
        padded_short_issued += 1
        return result

    def build_shield(navigation, robot, options):
        nonlocal full_shield, short_shield
        shield = base_shield(navigation, robot, options)
        if full_shield is None:
            full_shield = shield
            shield.select = full_select
        else:
            short_shield = shield
            shield.select = short_select
        return shield

    def record_summary(row):
        record(dict(row, padded_short_checks=padded_short_checks, padded_short_issued=padded_short_issued,
                    nominal_full_issued=nominal_full_issued))

    with patch.object(guard_module, 'ActionShield', build_shield):
        with guard_module.action_guard(session, config, record_summary, short_hold=True):
            yield
