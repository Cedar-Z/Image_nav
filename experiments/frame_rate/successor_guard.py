"""Check whether the robot can still move after a guarded command and stop."""

from contextlib import contextmanager
from itertools import product
from unittest.mock import patch

import numpy as np

import action_guard as guard_module
from go2_gs_image_nav.gsnav.selection import choose


CLEARANCE_GATE_M = .55
LATERAL_UNCERTAINTY_M = .025
YAW_UNCERTAINTY_RAD = .04


def _stopping_poses(pose, robust):
    if not robust:
        return pose[None, :]
    offsets = np.asarray(list(product((-LATERAL_UNCERTAINTY_M, 0., LATERAL_UNCERTAINTY_M),
                                      (-YAW_UNCERTAINTY_RAD, 0., YAW_UNCERTAINTY_RAD))))
    poses = np.repeat(pose[None, :], len(offsets), axis=0)
    lateral = np.array([-np.sin(pose[2]), np.cos(pose[2])])
    poses[:, :2] += offsets[:, :1] * lateral
    poses[:, 2] += offsets[:, 1]
    return poses


def _has_successor(shield, poses, velocities):
    if not len(velocities):
        return np.zeros(len(poses), dtype=bool)
    starts = np.repeat(poses, len(velocities), axis=0)
    commands = np.tile(velocities, (len(poses), 1))
    safe, _ = shield.rollout(starts, commands, footprint=shield.body_footprint)
    return safe.reshape(len(poses), len(velocities)).any(axis=1)


@contextmanager
def successor_guard(session, config, record, *, robust=False):
    """Keep the original guard and require continuation at tight predicted stops."""
    base = guard_module.ActionShield
    navigator = session.navigator
    robot = config['robot']
    scale = np.array([robot['maximum_speed'], robot['maximum_turn']])
    counters = dict(successor_checks=0, successor_vetoes=0, successor_alternatives=0,
                    no_successor_stops=0, successor_forward=0, successor_needs_turn=0)
    decision = None
    examined = {}
    forward = turns = None

    class SuccessorShield(base):
        def _can_continue(self, end, *, nominal_fallback=False):
            nonlocal decision, forward, turns
            goal = navigator.goal.navigation_position_xy
            if np.linalg.norm(end[:2] - goal) <= navigator.stopping_radius:
                return True
            cell = self.map.cells(end[:2])
            if not nominal_fallback and self.map.in_bounds(cell) and self.map.clearance[tuple(cell)] > CLEARANCE_GATE_M:
                return True

            frame = (session.step_index, navigator.frame.frame_id)
            if frame != decision:
                examined.clear()
                decision = frame
            key = end.tobytes()
            if key in examined:
                return examined[key]

            if forward is None:
                tokens = navigator.policy.model.action_codebook.detach().cpu().numpy() * scale
                forward = tokens[tokens[:, 0] > 0.]
                turns = tokens[(tokens[:, 0] == 0.) & (tokens[:, 1] != 0.)]
            counters['successor_checks'] += 1
            poses = _stopping_poses(end, robust)
            viable = False
            if all(self.pose_clear(pose, self.body_footprint) for pose in poses):
                driving = _has_successor(self, poses, forward)
                if driving.all():
                    viable = True
                    counters['successor_forward'] += 1
                elif _has_successor(self, poses[~driving], turns).all():
                    viable = True
                    counters['successor_needs_turn'] += 1
            counters['successor_vetoes'] += int(not viable)
            examined[key] = viable
            return viable

        def feasible(self, pose, velocities, measured_velocity=None, *, footprint=None, applied_command=None):
            safe, stops = self.rollout(pose, velocities, measured_velocity, footprint=footprint,
                                       applied_command=applied_command)
            for token in np.flatnonzero(safe):
                safe[token] = self._can_continue(stops[token])
            return safe

        def select(self, pose, velocities, probabilities, measured_velocity=None, *, quantile=None,
                   applied_command=None, forward_blocked=False):
            admissible = velocities[:, 0] <= 0. if forward_blocked else np.ones(len(velocities), dtype=bool)
            eligible, ends = self.rollout(pose, velocities, measured_velocity, applied_command=applied_command)
            eligible &= admissible
            margin = self.options['margin_m']
            nominal_fallback = not eligible.any() and margin > 0. and self.pose_clear(pose, self.body_footprint)
            if nominal_fallback:
                eligible, ends = self.rollout(pose, velocities, measured_velocity, footprint=self.body_footprint,
                                              applied_command=applied_command)
                eligible &= admissible
                margin = 0.
            scores = np.where(eligible, probabilities, 0.)
            candidates = np.flatnonzero(scores > 0.)
            selected = None
            if len(candidates):
                prior_choice = choose(scores, quantile)
                if quantile is None:
                    # Preserve argmax's first-token tie break and check only as needed.
                    order = candidates[np.argsort(-scores[candidates], kind='stable')]
                    for token in order:
                        if self._can_continue(ends[token], nominal_fallback=nominal_fallback):
                            selected = int(token)
                            break
                else:
                    scores = scores.copy()
                    for token in candidates:
                        if not self._can_continue(ends[token], nominal_fallback=nominal_fallback):
                            scores[token] = 0.
                    if (scores > 0.).any():
                        selected = choose(scores, quantile)
                counters['no_successor_stops'] += int(selected is None)
                counters['successor_alternatives'] += int(selected is not None and selected != prior_choice)
            details = dict(selected_token=selected, constraint_margin_m=margin, original_feasible_actions=int(eligible.sum()))
            command = np.zeros(2) if selected is None else np.asarray(velocities[selected], dtype=float)
            return command, details

    def record_summary(row):
        record(dict(row, **counters, robust_successors=robust))

    with patch.object(guard_module, 'ActionShield', SuccessorShield):
        with guard_module.action_guard(session, config, record_summary):
            yield
