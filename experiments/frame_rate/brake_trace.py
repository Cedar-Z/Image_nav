"""Observe the guarded command and its predicted escape options without changing it."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.geometry import wrap
from go2_gs_image_nav.gsnav.safety import ActionShield


@contextmanager
def trace_brake(session, config, record, *, duration_s=4.2):
    """Enter after the action guard so the trace sees the issued reference."""
    navigator = session.navigator
    reference = navigator.reference
    robot, rates = config['robot'], config['rates']
    options = dict(config['gsnav']['safety'], command_hold_s=1. / rates['sensor_hz'], control_hz=rates['control_hz'])
    shield = ActionShield(navigator.map, robot, options)
    actions = None
    last_frame = None

    def traced_reference():
        nonlocal actions, last_frame
        issued = reference()
        now = session.step_index * session.control_period
        frame, current = navigator.frame, navigator.tracker.x
        if now > duration_s or frame is None or current is None or frame.frame_id == last_frame:
            return issued
        last_frame = frame.frame_id
        if actions is None:
            codebook = navigator.policy.model.action_codebook.detach().cpu().numpy()
            actions = codebook * (robot['maximum_speed'], robot['maximum_turn'])
            actions = actions[np.any(actions != 0., axis=1)]

        applied = session.command
        velocity = np.asarray(issued, dtype=float)[None]
        padded, endpoints = shield.rollout(current, velocity, applied, applied_command=applied)
        padded_clear, terminal = bool(padded[0]), endpoints[0]
        nominal_clear = padded_clear or bool(shield.rollout(
            current, velocity, applied, footprint=shield.body_footprint, applied_command=applied,
        )[0][0])
        terminal_clear = shield.pose_clear(terminal, shield.body_footprint)
        successors, final = shield.rollout(terminal, actions, footprint=shield.body_footprint)
        successors &= terminal_clear
        forward = actions[:, 0] > 0.
        target = navigator.guide.target
        toward = np.zeros(len(actions), dtype=bool)
        if target is not None:
            delta = target - terminal[:2]
            final_delta = target - final[:, :2]
            heading_error = abs(wrap(np.arctan2(delta[1], delta[0]) - terminal[2]))
            final_error = np.abs(wrap(np.arctan2(final_delta[:, 1], final_delta[:, 0]) - final[:, 2]))
            toward = np.where(forward, np.linalg.norm(final_delta, axis=1) < np.linalg.norm(delta),
                              final_error < heading_error)
        record(dict(event='brake_preview', time_s=now, frame_id=frame.frame_id,
                    estimated_pose=np.asarray(current).tolist(), true_pose=session.plant.xyyaw.tolist(),
                    guide_target=None if target is None else np.asarray(target).tolist(),
                    reference=velocity[0].tolist(), applied_command=np.asarray(applied).tolist(),
                    terminal_pose=terminal.tolist(),
                    swept_margin_m=options['margin_m'] if padded_clear else (0. if nominal_clear else None),
                    terminal_clear=terminal_clear, successor_turns=int((successors & ~forward).sum()),
                    successor_drives=int((successors & forward).sum()),
                    successor_toward_target=int((successors & toward).sum())))
        return issued

    with patch.object(navigator, 'reference', traced_reference):
        yield
