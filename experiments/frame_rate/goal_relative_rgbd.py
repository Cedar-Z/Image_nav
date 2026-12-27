"""Use current RGB-D and the localized goal photo when ordinary tracking fails."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from go2_gs_image_nav.geometry import inverse, pixels_to_world, transform, wrap
from go2_gs_image_nav.localization import Features, PoseEstimate


GOAL_GATE_M = .65
MATCH_RATIO = .75
MIN_INLIERS = 20
MIN_INLIER_RATIO = .55
MIN_IMAGE_COVERAGE = .035
MAX_INLIER_ERROR_PX = 3.
MAX_MEDIAN_ERROR_PX = 1.75
MAX_CORRECTION_M = .38
MAX_CORRECTION_RAD = .30
MAX_HEIGHT_CHANGE_M = .12
MAX_TILT_RAD = .35


@dataclass(frozen=True)
class GoalRelativeEstimate(PoseEstimate):
    position_sigma_m: float
    yaw_sigma_rad: float
    method: str = 'goal_relative_RGBD_pnp'


class _Rejected(ValueError):
    pass


def _require(condition, reason):
    if not condition:
        raise _Rejected(reason)


def _ratio_matches(neighbors):
    return {pair[0].queryIdx: pair[0].trainIdx for pair in neighbors
            if len(pair) == 2 and pair[0].distance < MATCH_RATIO * pair[1].distance}


def _mutual_matches(matcher, live, goal):
    if min(len(live), len(goal)) < 2:
        return np.empty((0, 2), dtype=int)
    forward = _ratio_matches(matcher.knnMatch(live, goal, k=2))
    reverse = _ratio_matches(matcher.knnMatch(goal, live, k=2))
    return np.asarray([(a, b) for a, b in forward.items() if reverse.get(b) == a], dtype=int).reshape(-1, 2)


def _interior_depths(points, depth, valid):
    pixels = np.rint(points).astype(int)
    height, width = depth.shape
    inside = (pixels[:, 0] >= 1) & (pixels[:, 0] < width - 1) & (pixels[:, 1] >= 1) & (pixels[:, 1] < height - 1)
    indices = np.flatnonzero(inside)
    x, y = pixels[indices].T
    offsets = np.arange(-1, 2)
    rows, cols = y[:, None, None] + offsets[None, :, None], x[:, None, None] + offsets[None, None, :]
    patch_depth = depth[rows, cols].reshape(-1, 9)
    patch_valid = valid[rows, cols].reshape(-1, 9) & np.isfinite(patch_depth) & (patch_depth > .2) & (patch_depth < 8.)
    spread = np.where(patch_valid, patch_depth, -np.inf).max(axis=1) - np.where(patch_valid, patch_depth, np.inf).min(axis=1)
    # Image edges with a depth discontinuity produce unreliable back-projections.
    supported = patch_valid[:, 4] & (patch_valid.sum(axis=1) >= 6) & (spread <= .035 + .025 * patch_depth[:, 4])
    patches = np.where(patch_valid[supported], patch_depth[supported], np.nan)
    return indices[supported], np.nanmedian(patches, axis=1)


def _image_coverage(points, shape):
    return float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))) / (shape[0] * shape[1]))


def _estimate(frame, goal_rgb, goal_k, anchor, prior_body, camera_to_body, features, goal_features, matcher, evidence, started):
    goal_k = np.asarray(goal_k, dtype=float)
    live_k = np.asarray(frame.K, dtype=float)
    for intrinsics in (goal_k, live_k):
        _require(intrinsics.shape == (3, 3) and np.isfinite(intrinsics).all()
                 and min(intrinsics[0, 0], intrinsics[1, 1]) > 0., 'invalid_intrinsics')
    depth = np.asarray(frame.depth_m, dtype=float)
    valid = np.asarray(frame.valid, dtype=bool)
    _require(depth.shape == valid.shape == frame.rgb.shape[:2] and depth.ndim == 2, 'invalid_depth_shape')

    live_points, live_descriptors = features.extract(frame.rgb)
    goal_points, goal_descriptors = goal_features
    matches = _mutual_matches(matcher, live_descriptors, goal_descriptors)
    evidence['mutual_matches'] = len(matches)
    _require(len(matches) >= MIN_INLIERS, 'too_few_mutual_matches')
    live_xy = live_points[matches[:, 0]]
    usable, depths = _interior_depths(live_xy, depth, valid)
    evidence['matches'] = len(usable)
    _require(len(usable) >= MIN_INLIERS, 'too_few_interior_depths')
    live_xy = live_xy[usable]
    goal_xy = np.asarray(goal_points[matches[usable, 1]], dtype=np.float64)
    points_3d = pixels_to_world(live_xy, depths, live_k, np.eye(4))

    cv2.setRNGSeed(19)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(points_3d, goal_xy, goal_k, None, iterationsCount=300,
                                               reprojectionError=MAX_INLIER_ERROR_PX, confidence=.999,
                                               flags=cv2.SOLVEPNP_EPNP)
    evidence['inliers'] = 0 if inliers is None else len(inliers)
    _require(ok and inliers is not None, 'pnp_failed')
    ids = inliers[:, 0]
    _require(len(ids) >= MIN_INLIERS and len(ids) / len(usable) >= MIN_INLIER_RATIO, 'too_few_pnp_inliers')
    rvec, tvec = cv2.solvePnPRefineLM(points_3d[ids], goal_xy[ids], goal_k, None, rvec, tvec)
    _require(np.isfinite(rvec).all() and np.isfinite(tvec).all(), 'nonfinite_pose')
    projected, _ = cv2.projectPoints(points_3d[ids], rvec, tvec, goal_k, None)
    residual = np.linalg.norm(projected[:, 0] - goal_xy[ids], axis=1)
    _require(np.isfinite(residual).all(), 'nonfinite_projection')
    goal_from_live = np.eye(4)
    goal_from_live[:3, :3] = cv2.Rodrigues(rvec)[0]
    goal_from_live[:3, 3] = tvec.reshape(3)
    positive = transform(goal_from_live, points_3d[ids])[:, 2] > .05
    _require(positive.mean() >= .95, 'cheirality_failed')
    supported = positive & (residual <= MAX_INLIER_ERROR_PX)
    inliers = ids[supported]
    evidence.update(inliers=len(inliers), inlier_ratio=float(len(inliers) / len(usable)))
    _require(len(inliers) >= MIN_INLIERS and evidence['inlier_ratio'] >= MIN_INLIER_RATIO, 'too_few_refined_inliers')
    median = float(np.median(residual[supported]))
    live_coverage = _image_coverage(live_xy[inliers], frame.rgb.shape)
    goal_coverage = _image_coverage(goal_xy[inliers], goal_rgb.shape)
    evidence.update(reprojection_median_px=median, live_coverage=live_coverage, goal_coverage=goal_coverage)
    _require(median <= MAX_MEDIAN_ERROR_PX, 'large_reprojection_error')
    _require(min(live_coverage, goal_coverage) >= MIN_IMAGE_COVERAGE, 'limited_spatial_coverage')

    navigation_from_live = anchor.T_navigation_camera @ goal_from_live
    base = navigation_from_live @ camera_to_body
    _require(np.isfinite(base).all(), 'nonfinite_base_pose')
    shift = float(np.linalg.norm(base[:2, 3] - prior_body[:2, 3]))
    yaw = np.arctan2(base[1, 0], base[0, 0])
    prior_yaw = np.arctan2(prior_body[1, 0], prior_body[0, 0])
    turn = float(abs(wrap(yaw - prior_yaw)))
    height_change = float(abs(base[2, 3] - prior_body[2, 3]))
    evidence.update(candidate_base_xy=base[:2, 3].tolist(), correction_m=shift, correction_rad=turn,
                    height_change_m=height_change)
    _require(shift <= MAX_CORRECTION_M and turn <= MAX_CORRECTION_RAD, 'correction_outside_odometry_bound')
    _require(height_change <= MAX_HEIGHT_CHANGE_M and base[2, 2] >= np.cos(MAX_TILT_RAD), 'implausible_base_pose')
    # This fit inherits the uncertainty of the localized goal-camera anchor.
    sigma_xy = float(np.hypot(.075, getattr(anchor, 'position_sigma_m', .05)))
    sigma_yaw = float(np.hypot(.055, getattr(anchor, 'yaw_sigma_rad', .04)))
    _require(np.isfinite([sigma_xy, sigma_yaw]).all(), 'invalid_anchor_uncertainty')
    return GoalRelativeEstimate(navigation_from_live, len(inliers), len(usable), median, -1,
                                (perf_counter() - started) * 1000., sigma_xy, sigma_yaw)


@contextmanager
def goal_relative_rgbd(session, config, record, *, shadow=False):
    """Offer a goal-relative measurement only after a nearby tracking miss."""
    navigator = session.navigator
    database = navigator.database
    original = database.localize_frame
    camera_to_body = inverse(navigator.tracker.T_base_camera)
    features = Features()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    cached_rgb = cached_goal_features = None

    def localize(frame, *, prior=None):
        nonlocal cached_rgb, cached_goal_features
        try:
            return original(frame, prior=prior)
        except ValueError as baseline_error:
            goal = navigator.goal
            rgb = session.goal_rgb
            if prior is None or goal is None or rgb is None:
                raise
            prior_body = prior @ camera_to_body
            near = np.linalg.norm(prior_body[:2, 3] - goal.navigation_position_xy)
            if not np.isfinite(near) or near > GOAL_GATE_M:
                raise

            started = perf_counter()
            evidence = dict(event='goal_relative_rgbd', frame_id=frame.frame_id, shadow=shadow,
                            baseline_rejection=str(baseline_error), prior_base_xy=prior_body[:2, 3].tolist(),
                            inliers=0, candidate_base_xy=None)
            try:
                if cached_rgb is not rgb:
                    cached_goal_features = features.extract(rgb)
                    cached_rgb = rgb
                estimate = _estimate(frame, rgb, session.goal_K, goal.localization, prior_body, camera_to_body,
                                     features, cached_goal_features, matcher, evidence, started)
            except (_Rejected, cv2.error) as error:
                reason = str(error) if isinstance(error, _Rejected) else 'opencv_failure'
                record(dict(evidence, decision='rejected', reason=reason, wall_s=perf_counter() - started))
                raise baseline_error from None
            record(dict(evidence, decision='accepted', offered_to_tracker=not shadow, wall_s=perf_counter() - started))
            if shadow:
                raise
            return estimate

    with patch.object(database, 'localize_frame', localize):
        yield
