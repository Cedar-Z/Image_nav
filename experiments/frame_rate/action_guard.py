"""Trial-only swept-footprint guard for the navigator's ranked actions."""

from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.geometry import wrap
from go2_gs_image_nav.gsnav import navigator as navigator_module
from go2_gs_image_nav.gsnav.safety import ActionShield
from go2_gs_image_nav.rgbd import frontal_obstacle


STRAIGHT_RETRY_SECONDS = 2.


@contextmanager
def action_guard(session, config, record, *, short_hold=False, depth_guard=False, turn_before_drive=False):
    navigator = session.navigator
    if navigator.route_action_prior is None and not navigator.turn_continuity:
        raise ValueError('action guard requires the navigator to rank candidate actions')

    aligned_forward_deg = config['gsnav'].get('aligned_forward_deg')
    aligned_forward_rad = None
    if aligned_forward_deg is not None:
        aligned_forward_deg = float(aligned_forward_deg)
        if not (np.isfinite(aligned_forward_deg) and 0. < aligned_forward_deg < 90.):
            raise ValueError('aligned_forward_deg must be between 0 and 90 degrees')
        aligned_forward_rad = np.deg2rad(aligned_forward_deg)

    rates = config['rates']
    options = dict(config['gsnav']['safety'], command_hold_s=1. / rates['sensor_hz'],
                   control_hz=rates['control_hz'])
    robot = config['robot']
    shield = ActionShield(navigator.map, robot, options)
    straight_ticks = round(STRAIGHT_RETRY_SECONDS * rates['control_hz'])
    short_ticks = max(1, round(rates['control_hz'] / rates['sensor_hz']) // 2)
    short_shield = None
    if short_hold:
        shorter = dict(options, command_hold_s=short_ticks * (1. / rates['control_hz']))
        short_shield = ActionShield(navigator.map, robot, shorter)
    scale = np.array([robot['maximum_speed'], robot['maximum_turn']])
    choose = navigator_module.choose
    reference = navigator.reference

    velocities = None
    straight_token = straight_until = None
    blocked = False
    active_hold = None
    checks = interventions = stops = 0
    full_issued = short_attempts = short_issued = expired_stops = 0
    route_turn_attempts = route_turn_issued = 0
    aligned_forward_attempts = aligned_forward_issued = 0
    depth_positive_frames = set()
    depth_veto_frames = set()
    depth_replacement_frames = set()
    wall_s = 0.

    def guarded_choose(probabilities, quantile=None):
        nonlocal velocities, blocked, active_hold, checks, interventions, stops, wall_s
        nonlocal full_issued, short_attempts, short_issued, route_turn_attempts, route_turn_issued
        nonlocal aligned_forward_attempts, aligned_forward_issued
        nonlocal straight_token, straight_until
        started = perf_counter()
        checks += 1
        try:
            if velocities is None:
                action_codebook = navigator.policy.model.action_codebook
                velocities = action_codebook.detach().cpu().numpy() * scale
                straight = np.flatnonzero((velocities[:, 0] > 0.) & (velocities[:, 1] == 0.))
                if straight.size:
                    straight_token = int(straight[0])
            if straight_until is not None:
                return straight_token

            proposed = choose(probabilities, quantile)
            command = session.command
            position = navigator.tracker.x
            forward_blocked = depth_guard and frontal_obstacle(
                navigator.frame, maximum_speed_m_s=robot['maximum_speed'],
            )
            depth_veto = forward_blocked and velocities[proposed, 0] > 0.
            if forward_blocked:
                depth_positive_frames.add(navigator.frame.frame_id)
            if depth_veto:
                depth_veto_frames.add(navigator.frame.frame_id)
            if (aligned_forward_rad is not None and straight_token is not None
                    and proposed != straight_token and not forward_blocked):
                # Replace a proposed turn with the cached straight action only
                # for this decision and only when it passes the same shield.
                guide = getattr(navigator, 'guide', None)
                target = getattr(guide, 'target', None)
                if target is not None:
                    delta = np.asarray(target) - position[:2]
                    if delta @ delta > 1.e-12:
                        heading_error = abs(wrap(np.arctan2(delta[1], delta[0]) - position[2]))
                        if heading_error <= aligned_forward_rad:
                            aligned_forward_attempts += 1
                            if shield.feasible(position, velocities[[straight_token]], command,
                                               applied_command=command)[0]:
                                aligned_forward_issued += 1
                                interventions += 1
                                full_issued += 1
                                return straight_token
            if turn_before_drive and velocities[proposed, 0] > 0. and navigator.guide.target is not None:
                delta = navigator.guide.target - position[:2]
                heading_lag = wrap(np.arctan2(delta[1], delta[0]) - position[2])
                if delta @ delta > 1.e-12 and abs(heading_lag) > .7:
                    route_turn_attempts += 1
                    scores = np.asarray(probabilities)
                    turns = np.flatnonzero((velocities[:, 0] == 0.) & (velocities[:, 1] * heading_lag > 0.) & (scores > 0.))
                    if turns.size:
                        _, details = shield.select(position, velocities[turns], scores[turns], command,
                                                   quantile=quantile, applied_command=command,
                                                   forward_blocked=forward_blocked)
                        replacement = details['selected_token']
                        if replacement is not None:
                            route_turn_issued += 1
                            full_issued += 1
                            interventions += 1
                            if depth_veto:
                                depth_replacement_frames.add(navigator.frame.frame_id)
                            return int(turns[replacement])
            if not depth_veto and shield.feasible(position, velocities[[proposed]], command, applied_command=command)[0]:
                full_issued += 1
                return proposed

            _, details = shield.select(position, velocities, probabilities, command,
                                       quantile=quantile, applied_command=command, forward_blocked=forward_blocked)
            replacement = details['selected_token']
            if replacement is not None:
                interventions += int(replacement != proposed)
                full_issued += 1
                if depth_veto:
                    depth_replacement_frames.add(navigator.frame.frame_id)
                return replacement

            interventions += 1
            if short_shield is not None:
                short_attempts += 1
                _, details = short_shield.select(position, velocities, probabilities, command,
                                                 quantile=quantile, applied_command=command,
                                                 forward_blocked=forward_blocked)
                replacement = details['selected_token']
                if replacement is not None:
                    active_hold = (navigator.frame.frame_id, session.step_index + short_ticks)
                    short_issued += 1
                    if depth_veto:
                        depth_replacement_frames.add(navigator.frame.frame_id)
                    return replacement

            blocked = True
            if straight_token is not None and not forward_blocked:
                straight_until = session.step_index + straight_ticks
                record(dict(event='action_guard_straight_start', frame_id=navigator.frame.frame_id,
                            sim_time_s=session.step_index / rates['control_hz'],
                            end_sim_time_s=straight_until / rates['control_hz'],
                            velocity=velocities[straight_token].tolist()))
            else:
                stops += 1
            return proposed
        finally:
            wall_s += perf_counter() - started

    def end_straight():
        nonlocal straight_until
        if straight_until is None:
            return
        straight_until = None
        # A cached action chosen during the straight drive must be checked again.
        if navigator.frame is not None and navigator.last_key == navigator.frame.frame_id:
            navigator.last_key = None
        record(dict(event='action_guard_straight_end', sim_time_s=session.step_index / rates['control_hz']))

    def guarded_reference():
        nonlocal blocked, active_hold, expired_stops
        if getattr(navigator, 'recovery_hold', False):
            # Visual reacquisition owns the stop while it gathers static fixes.
            # Cancel any cached fallback so it cannot push through the hold.
            blocked = False
            active_hold = None
            end_straight()
            navigator.last_command = np.zeros(2)
            return navigator.last_command.copy()
        blocked = False
        if straight_until is not None and (
                session.step_index >= straight_until
                or (depth_guard and frontal_obstacle(navigator.frame, maximum_speed_m_s=robot['maximum_speed']))):
            end_straight()
        if active_hold is not None:
            frame_id, _ = active_hold
            if (navigator.frame is None or navigator.frame.frame_id != frame_id
                    or navigator.last_key != frame_id or navigator.follower is None):
                active_hold = None
        command = reference()
        if active_hold is not None and navigator.follower.completed:
            active_hold = None
        expired = active_hold is not None and session.step_index >= active_hold[1]
        if blocked or expired:
            if expired:
                expired_stops += 1
                active_hold = None
            # Replace the cached action for the remainder of this RGB-D frame.
            navigator.last_command = np.zeros_like(command)
            command = navigator.last_command.copy()
        if straight_until is not None:
            if navigator.follower is None or navigator.follower.completed:
                end_straight()
            else:
                return velocities[straight_token].copy()
        return command

    def guarded_stop():
        nonlocal active_hold
        if active_hold is not None and navigator.last_key == active_hold[0]:
            navigator.last_command = np.zeros_like(navigator.last_command)
        active_hold = None
        end_straight()
        stop()

    stop = session.stop
    try:
        with ExitStack() as patches:
            patches.enter_context(patch.object(navigator_module, 'choose', guarded_choose))
            patches.enter_context(patch.object(navigator, 'reference', guarded_reference))
            patches.enter_context(patch.object(session, 'stop', guarded_stop))
            yield
    finally:
        summary = dict(event='action_guard', checks=checks, interventions=interventions, stops=stops,
                       full_attempts=checks, full_issued=full_issued, short_attempts=short_attempts,
                       short_issued=short_issued, expired_stops=expired_stops, wall_s=wall_s,
                       aligned_forward_deg=aligned_forward_deg,
                       aligned_forward_attempts=aligned_forward_attempts,
                       aligned_forward_issued=aligned_forward_issued,
                       depth_positive_frames=len(depth_positive_frames), depth_veto_frames=len(depth_veto_frames),
                       depth_replacement_frames=len(depth_replacement_frames))
        if turn_before_drive:
            summary.update(route_turn_attempts=route_turn_attempts, route_turn_issued=route_turn_issued)
        record(summary)
