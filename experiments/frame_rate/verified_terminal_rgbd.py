"""Trial-only terminal RGB-D recovery with motion-separated image agreement."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.geometry import inverse, wrap
from go2_gs_image_nav.gsnav.atlas import RenderPose
from terminal_rgbd import _aligner, _camera_from_odometry, _refine, _yaw


NEAR_GOAL_M = .60
MAX_DEPTH_ERROR = .065
MAX_PHOTO_ERROR = .060
MIN_OVERLAP = .70
MIN_PRIOR_IMPROVEMENT = .008
AMBIGUITY_SCORE_GAP = .006
AMBIGUITY_POSITION_M = .20
AMBIGUITY_YAW_RAD = .18
PAIR_TIME_S = (.75, 3.75)
MIN_VIEW_MOVEMENT_M = .10
MIN_VIEW_TURN_RAD = .12
PAIR_POSITION_M = .10
PAIR_YAW_RAD = .10


def _qualified(match):
    return (match is not None and match.depth <= MAX_DEPTH_ERROR and match.photo <= MAX_PHOTO_ERROR
            and match.overlap >= MIN_OVERLAP and np.isfinite(match.score)
            and np.isfinite(match.camera).all())


@dataclass(frozen=True)
class _Observation:
    frame_id: str
    epoch: str
    timestamp: float
    odometry: np.ndarray
    map_from_odometry: np.ndarray


@contextmanager
def verified_terminal_rgbd(session, config, record, *, shadow=False):
    """Shadow mode logs every decision without returning the recovery pose."""
    navigator = session.navigator
    database = navigator.database
    original = database.localize_frame
    mount = session.scene.mount
    camera_to_base = inverse(mount)
    previous = None
    last_query = None

    def recover(frame, prior, original_error):
        nonlocal previous, last_query
        goal, tracker = navigator.goal, navigator.tracker
        if goal is None or tracker.x is None:
            return None
        goal_range = float(np.linalg.norm(tracker.x[:2] - goal.navigation_position_xy))
        if not np.isfinite(goal_range) or goal_range > NEAR_GOAL_M:
            previous = None
            return None

        started = perf_counter()
        details = dict(event='verified_terminal_rgbd', frame_id=frame.frame_id, shadow=shadow,
                       estimated_goal_range_m=goal_range, original_error=original_error)

        def report(decision, **fields):
            record(dict(details, decision=decision, wall_s=perf_counter() - started, **fields))

        epoch = frame.odometry_epoch
        key = epoch, frame.frame_id
        if key == last_query:
            report('duplicate_frame')
            return None
        last_query = key
        if previous is not None and previous.epoch != epoch:
            previous = None
        try:
            odometry = np.asarray(frame.T_odometry_base, dtype=float)
            timestamp = float(frame.timestamp)
            prior = np.asarray(prior, dtype=float)
        except (TypeError, ValueError):
            report('invalid_geometry')
            return None
        if (not all(key) or not np.isfinite(timestamp) or odometry.shape != (4, 4)
                or prior.shape != (4, 4) or not (np.isfinite(odometry).all() and np.isfinite(prior).all())):
            report('invalid_geometry')
            return None

        align = _aligner(frame, session.scene.renderer)
        if align is None:
            report('insufficient_depth')
            return None
        predicted = _camera_from_odometry(prior, odometry, mount, camera_to_base)
        trials = []

        def collect(camera):
            fit = align(camera)
            trials.append(fit)
            return fit

        best, _, _, before = _refine(collect, predicted, None, mount, camera_to_base)
        details.update(prior_score=before.score if np.isfinite(before.score) else None,
                       evaluated_poses=len(trials))
        if best is None or not np.isfinite(best.score) or not np.isfinite(best.camera).all():
            report('no_supported_pose')
            return None
        body = best.camera @ camera_to_base
        details.update(candidate_map_base=[*body[:2, 3].tolist(), float(_yaw(body))], score=best.score,
                       depth_error=best.depth, photo_error=best.photo, depth_overlap=best.overlap)
        if not _qualified(best):
            report('weak_rgbd_fit')
            return None
        if not np.isfinite(before.score) or before.score - best.score < MIN_PRIOR_IMPROVEMENT:
            report('weak_prior_improvement')
            return None
        for other in trials:
            if other is best or not _qualified(other) or other.score > best.score + AMBIGUITY_SCORE_GAP:
                continue
            alt = other.camera @ camera_to_base
            distance = float(np.linalg.norm(alt[:2, 3] - body[:2, 3]))
            angle = float(abs(wrap(_yaw(alt) - _yaw(body))))
            if distance >= AMBIGUITY_POSITION_M or angle >= AMBIGUITY_YAW_RAD:
                report('ambiguous_fit', alternative_score=other.score, alternative_separation_m=distance,
                       alternative_separation_rad=angle)
                return None

        current = _Observation(frame.frame_id, epoch, timestamp, odometry.copy(), body @ inverse(odometry))
        if previous is None:
            previous = current
            report('awaiting_second_view')
            return None
        gap = timestamp - previous.timestamp
        details.update(previous_frame_id=previous.frame_id, view_interval_s=gap)
        if frame.frame_id == previous.frame_id or gap < PAIR_TIME_S[0]:
            report('view_too_soon')
            return None
        if gap > PAIR_TIME_S[1]:
            previous = current
            report('previous_view_expired')
            return None

        motion = inverse(previous.odometry) @ odometry
        view_distance = float(np.linalg.norm(motion[:2, 3]))
        view_yaw = float(abs(wrap(_yaw(motion))))
        details.update(view_movement_m=view_distance, view_turn_rad=view_yaw)
        if view_distance < MIN_VIEW_MOVEMENT_M and view_yaw < MIN_VIEW_TURN_RAD:
            report('insufficient_view_change')
            return None
        # Project both map anchors to the current onboard odometry pose.
        earlier_body = previous.map_from_odometry @ odometry
        agreement_m = float(np.linalg.norm(earlier_body[:2, 3] - body[:2, 3]))
        agreement_yaw = float(abs(wrap(_yaw(earlier_body) - _yaw(body))))
        details.update(agreement_m=agreement_m, agreement_rad=agreement_yaw)
        if agreement_m > PAIR_POSITION_M or agreement_yaw > PAIR_YAW_RAD:
            previous = current
            report('view_agreement_rejected')
            return None

        previous = None
        report('shadow_verified' if shadow else 'verified_recovery')
        return RenderPose(best.camera, 0, 0, None, -1, 1000. * (perf_counter() - started), best.photo,
                          method='terminal_RGBD_two_view_recovery', position_sigma_m=.075, yaw_sigma_rad=.06,
                          depth_relative_mae=best.depth)

    def localize(frame, *, prior=None):
        nonlocal previous, last_query
        if prior is None:
            previous = last_query = None
            return original(frame, prior=prior)
        try:
            estimate = original(frame, prior=prior)
        except ValueError as error:
            estimate = recover(frame, prior, str(error))
            if estimate is None or shadow:
                raise
        else:
            previous = None
        return estimate

    with patch.object(database, 'localize_frame', localize):
        yield
