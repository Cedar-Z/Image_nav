"""Experimentally recover from two consistent, rejected visual pose fixes."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.geometry import inverse, wrap


MIN_INLIERS = 30
MAX_REPROJECTION_PX = 1.6
PAIR_TIME_S = (0.7, 1.8)
PAIR_POSITION_M = 0.12
PAIR_YAW_RAD = 0.12
MAX_CORRECTION_M = 0.8
MAX_CORRECTION_RAD = 0.40


def _planar(transform):
    return np.r_[transform[:2, 3], np.arctan2(transform[1, 0], transform[0, 0])]


@dataclass(frozen=True)
class _RejectedFix:
    frame: object
    reference_view: int
    map_from_odometry: np.ndarray


def _independent(first, second):
    if first.frame.frame_id == second.frame.frame_id:
        return False
    dt = second.frame.timestamp - first.frame.timestamp
    if not PAIR_TIME_S[0] <= dt <= PAIR_TIME_S[1]:
        return False
    delta = _planar(inverse(first.frame.T_odometry_base) @ second.frame.T_odometry_base)
    same_reference = first.reference_view == second.reference_view
    return (np.linalg.norm(delta[:2]) >= (0.14 if same_reference else 0.07)
            or abs(delta[2]) >= (0.20 if same_reference else 0.12))


def _reanchor(navigator, proposal, covariance=(0.10, 0.10, 0.09)):
    tracker = navigator.tracker
    goal = navigator.goal
    if not navigator.map.is_free(proposal[:2]):
        return False
    start_cell = tuple(navigator.map.cells(proposal[:2]))
    goal_cell = tuple(navigator.map.cells(goal.navigation_position_xy))
    if navigator.components[start_cell] != navigator.components[goal_cell]:
        return False

    previous_pose, previous_covariance = tracker.x, tracker.P
    previous_route, previous_follower = navigator.route, navigator.follower
    previous_key, previous_command = navigator.last_key, navigator.last_command
    guide = navigator.guide
    previous_guide = guide.target, guide.origin, guide.serial
    policy = navigator.policy
    previous_history, previous_rng = tuple(policy.history), policy.rng
    tracker.x = proposal
    tracker.P = np.diag(np.square(covariance))
    try:
        navigator.plan()
        if not np.array_equal(navigator.goal.navigation_position_xy, goal.navigation_position_xy):
            raise ValueError('relock changed the planned destination')
    except ValueError:
        tracker.x, tracker.P = previous_pose, previous_covariance
        navigator.goal, navigator.route, navigator.follower = goal, previous_route, previous_follower
        navigator.last_key, navigator.last_command = previous_key, previous_command
        guide.target, guide.origin, guide.serial = previous_guide
        policy.history.clear()
        policy.history.extend(previous_history)
        policy.rng = previous_rng
        return False
    return True


@contextmanager
def visual_relock(session, config, record):
    """Intervene once per trial after a separate pair verifies a lost tracker."""
    original_apply = session.apply_visual
    navigator = session.navigator
    tracker = navigator.tracker
    camera_to_base = inverse(tracker.T_base_camera)
    previous = None
    relocked = False

    def apply_visual(frame, estimate):
        nonlocal previous, relocked
        if original_apply(frame, estimate):
            previous = None
            return True
        if (relocked or session.status != 'running' or tracker.x is None
                or tracker.last_odometry is None or frame.odometry_epoch != tracker.epoch):
            previous = None
            return False

        def log(decision, **details):
            record(dict(event='visual_relock', decision=decision, frame_id=frame.frame_id, **details))

        reprojection = estimate.reprojection_median_px
        if (estimate.inliers < MIN_INLIERS or estimate.reference_view < 0 or reprojection is None
                or not np.isfinite(reprojection) or reprojection > MAX_REPROJECTION_PX):
            previous = None
            log('low_quality_rejection')
            return False
        anchor = estimate.T_navigation_camera @ camera_to_base @ inverse(frame.T_odometry_base)
        current = _RejectedFix(frame, estimate.reference_view, anchor)
        first, previous = previous, current
        if first is None or not _independent(first, current):
            log('waiting_for_independent_rejection')
            return False

        # Bring both image fixes forward to the same latest odometry pose.
        earlier_pose = _planar(first.map_from_odometry @ tracker.last_odometry)
        current_pose = _planar(current.map_from_odometry @ tracker.last_odometry)
        delta = current_pose - earlier_pose
        delta[2] = wrap(delta[2])
        separation = float(np.linalg.norm(delta[:2]))
        angle = float(abs(delta[2]))
        if separation > PAIR_POSITION_M or angle > PAIR_YAW_RAD:
            log('inconsistent_rejections', separation_m=separation, angle_rad=angle)
            return False
        proposed = earlier_pose + 0.5 * delta
        proposed[2] = wrap(proposed[2])
        correction = float(np.linalg.norm(proposed[:2] - tracker.x[:2]))
        turn = float(abs(wrap(proposed[2] - tracker.x[2])))
        if not np.isfinite(proposed).all() or correction > MAX_CORRECTION_M or turn > MAX_CORRECTION_RAD:
            log('correction_outside_bounds', shift_m=correction, turn_rad=turn)
            return False
        if not _reanchor(navigator, proposed):
            log('replan_rejected', shift_m=correction, turn_rad=turn)
            return False

        previous = None
        relocked = True
        session.visual_counts['rejected'] -= 1
        session.visual_counts['accepted'] += 1
        session.visual_issue = None
        log('relocked', shift_m=correction, turn_rad=turn, separation_m=separation, angle_rad=angle)
        return True

    with patch.object(session, 'apply_visual', apply_visual):
        yield


RECOVERY_CONSENSUS_M = 0.12
RECOVERY_CONSENSUS_YAW_RAD = 0.12
RECOVERY_MIN_DISAGREEMENT_M = 0.15
RECOVERY_MIN_DISAGREEMENT_YAW_RAD = 0.15
RECOVERY_MAX_FRAME_GAP_S = 2.6
RECOVERY_SETTLE_S = 0.30
RECOVERY_MIN_FIXES = 3
RECOVERY_LARGE_SHIFT_M = 0.80
RECOVERY_LARGE_MIN_FIXES = 4


def _fix_at_latest_odometry(fix, tracker):
    return _planar(fix.map_from_odometry @ tracker.last_odometry)


def _mean_pose(poses):
    poses = np.asarray(poses, float)
    yaw = float(np.arctan2(np.sin(poses[:, 2]).mean(), np.cos(poses[:, 2]).mean()))
    return np.r_[poses[:, :2].mean(axis=0), yaw]


def _pose_difference(first, second):
    return float(np.linalg.norm(np.asarray(first[:2]) - np.asarray(second[:2]))), float(
        abs(wrap(float(first[2]) - float(second[2]))))


@contextmanager
def visual_reacquire(session, config, record, immediate=False):
    """Relock repeatedly; stop only when a large or invalid shift needs more frames."""
    original_apply = session.apply_visual
    original_reference = session.navigator.reference
    navigator = session.navigator
    tracker = navigator.tracker
    camera_to_base = inverse(tracker.T_base_camera)
    evidence = []
    holding = False
    hold_started_step = None
    guard_options = config.get('gsnav', {}) if config else {}
    min_inliers = float(guard_options.get('reacquire_min_inliers', MIN_INLIERS))
    max_reprojection = float(guard_options.get('reacquire_max_reprojection_px', MAX_REPROJECTION_PX))
    if not np.isfinite(min_inliers) or min_inliers < 1. or not np.isfinite(max_reprojection) or max_reprojection <= 0.:
        raise ValueError('reacquisition quality thresholds must be positive and finite')
    settle_steps = int(np.ceil(RECOVERY_SETTLE_S / session.control_period))
    navigator.reacquire_log = []

    def report(decision, **details):
        entry = dict(event='visual_reacquire', decision=decision,
                     sim_time_s=float(session.step_index * session.control_period),
                     min_inliers=min_inliers, max_reprojection_px=max_reprojection, **details)
        navigator.reacquire_log.append(entry)
        record(entry)

    def set_hold(value):
        nonlocal holding
        if holding == value:
            return
        holding = value
        navigator.recovery_hold = value

    def poses_now(items):
        return [_fix_at_latest_odometry(fix, tracker) for fix in items]

    def release(reason, **details):
        had_evidence = bool(evidence)
        evidence.clear()
        if holding:
            set_hold(False)
            report('released', reason=reason, **details)
        elif had_evidence:
            report('candidate_reset', reason=reason, **details)

    def apply_visual(frame, estimate):
        nonlocal hold_started_step
        accepted = bool(original_apply(frame, estimate))
        if accepted:
            if not holding:
                evidence.clear()
            else:
                release('normal_accept')
            return True
        if (session.status != 'running' or tracker.x is None or tracker.last_odometry is None
                or frame.odometry_epoch != tracker.epoch):
            if holding:
                release('not_running_or_stale_epoch')
            else:
                evidence.clear()
            return False

        reprojection = getattr(estimate, 'reprojection_median_px', None)
        reference_view = getattr(estimate, 'reference_view', -1)
        high_quality = (getattr(estimate, 'inliers', 0) >= min_inliers and reference_view >= 0
                        and reprojection is not None and np.isfinite(reprojection)
                        and reprojection <= max_reprojection)
        if not high_quality:
            if not holding:
                evidence.clear()
            else:
                report('low_quality_ignored')
            return False

        anchor = estimate.T_navigation_camera @ camera_to_base @ inverse(frame.T_odometry_base)
        fix = _RejectedFix(frame, reference_view, anchor)
        pose = _fix_at_latest_odometry(fix, tracker)
        correction = float(np.linalg.norm(pose[:2] - tracker.x[:2]))
        turn = float(abs(wrap(float(pose[2] - tracker.x[2]))))

        if evidence:
            gap = float(frame.timestamp) - float(evidence[-1].frame.timestamp)
            if gap <= 0. or gap > RECOVERY_MAX_FRAME_GAP_S:
                evidence.clear()
                if holding:
                    report('gap_reset', gap_s=None if not np.isfinite(gap) else gap)

        if correction < RECOVERY_MIN_DISAGREEMENT_M and turn < RECOVERY_MIN_DISAGREEMENT_YAW_RAD:
            report('small_disagreement_ignored', correction_m=correction, turn_rad=turn)
            return False

        if holding:
            if session.step_index < hold_started_step + settle_steps:
                report('waiting_to_settle', correction_m=correction, turn_rad=turn)
                return False
            if not evidence:
                required = RECOVERY_LARGE_MIN_FIXES if (correction > RECOVERY_LARGE_SHIFT_M
                        or turn > MAX_CORRECTION_RAD) else RECOVERY_MIN_FIXES
                evidence.append(fix)
                report('confirmation', count=1, required=required, correction_m=correction,
                       turn_rad=turn, residual_m=0., residual_yaw_rad=0.)
                return False
            prior = poses_now(evidence)
            mean = _mean_pose(prior)
            residual_m, residual_yaw = _pose_difference(pose, mean)
            if residual_m <= RECOVERY_CONSENSUS_M and residual_yaw <= RECOVERY_CONSENSUS_YAW_RAD:
                evidence.append(fix)
            else:
                evidence[:] = [fix]
                report('conflict_reset', residual_m=residual_m, residual_yaw_rad=residual_yaw)
            poses = poses_now(evidence)
            mean = _mean_pose(poses)
            correction = float(np.linalg.norm(mean[:2] - tracker.x[:2]))
            turn = float(abs(wrap(float(mean[2] - tracker.x[2]))))
            required = RECOVERY_LARGE_MIN_FIXES if (correction > RECOVERY_LARGE_SHIFT_M
                    or turn > MAX_CORRECTION_RAD) else RECOVERY_MIN_FIXES
            report('confirmation', count=len(evidence), required=required,
                   correction_m=correction, turn_rad=turn, residual_m=residual_m,
                   residual_yaw_rad=residual_yaw)
            if len(evidence) < required:
                return False
            spread_m = max(float(np.linalg.norm(item[:2] - mean[:2])) for item in poses)
            spread_yaw = max(float(abs(wrap(float(item[2]) - float(mean[2])))) for item in poses)
            covariance = (max(0.10, spread_m), max(0.10, spread_m), max(0.09, spread_yaw))
            if not _reanchor(navigator, mean, covariance=covariance):
                evidence.clear()
                report('reanchor_rejected', correction_m=correction, turn_rad=turn,
                       position_spread_m=spread_m, yaw_spread_rad=spread_yaw)
                return False
            count = len(evidence)
            evidence.clear()
            set_hold(False)
            session.visual_counts['rejected'] -= 1
            session.visual_counts['accepted'] += 1
            session.visual_issue = None
            report('reacquired', evidence_count=count, correction_m=correction, turn_rad=turn,
                   position_spread_m=spread_m, yaw_spread_rad=spread_yaw,
                   covariance_m=[covariance[0], covariance[1]], covariance_yaw_rad=covariance[2])
            return True

        if evidence:
            prior = poses_now(evidence)
            residual_m, residual_yaw = _pose_difference(pose, _mean_pose(prior))
            if residual_m <= RECOVERY_CONSENSUS_M and residual_yaw <= RECOVERY_CONSENSUS_YAW_RAD:
                evidence.append(fix)
            else:
                evidence[:] = [fix]
                report('candidate_reset', reason='inconsistent_pair', residual_m=residual_m,
                       residual_yaw_rad=residual_yaw)
                return False
        else:
            evidence.append(fix)
            return False

        poses = poses_now(evidence)
        mean = _mean_pose(poses)
        shift = float(np.linalg.norm(mean[:2] - tracker.x[:2]))
        turn = float(abs(wrap(float(mean[2] - tracker.x[2]))))
        spread_m = max(float(np.linalg.norm(item[:2] - mean[:2])) for item in poses)
        spread_yaw = max(float(abs(wrap(float(item[2]) - float(mean[2])))) for item in poses)
        if immediate and shift <= MAX_CORRECTION_M and turn <= MAX_CORRECTION_RAD:
            covariance = (max(0.10, spread_m), max(0.10, spread_m), max(0.09, spread_yaw))
            report('immediate_attempt', evidence_count=len(evidence), correction_m=shift, turn_rad=turn,
                   position_spread_m=spread_m, yaw_spread_rad=spread_yaw)
            if _reanchor(navigator, mean, covariance=covariance):
                count = len(evidence)
                evidence.clear()
                session.visual_counts['rejected'] -= 1
                session.visual_counts['accepted'] += 1
                session.visual_issue = None
                report('reacquired', evidence_count=count, correction_m=shift, turn_rad=turn,
                       position_spread_m=spread_m, yaw_spread_rad=spread_yaw,
                       covariance_m=[covariance[0], covariance[1]], covariance_yaw_rad=covariance[2],
                       mode='immediate')
                return True
            report('immediate_reanchor_rejected', correction_m=shift, turn_rad=turn,
                   position_spread_m=spread_m, yaw_spread_rad=spread_yaw)
        hold_started_step = session.step_index
        set_hold(True)
        report('hold_started', evidence_count=len(evidence), correction_m=shift, turn_rad=turn,
               position_spread_m=spread_m, yaw_spread_rad=spread_yaw)
        return False

    def reference():
        if holding:
            navigator.last_command = np.zeros(2)
            return navigator.last_command.copy()
        return original_reference()

    navigator.recovery_hold = False
    try:
        with patch.object(session, 'apply_visual', apply_visual):
            with patch.object(navigator, 'reference', reference):
                yield
    finally:
        set_hold(False)
