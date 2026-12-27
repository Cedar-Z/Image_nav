"""Estimate relative camera motion from two calibrated RGB-D observations."""

import cv2
import numpy as np

from go2_gs_image_nav.geometry import inverse, pixels_to_world, transform
from goal_relative_rgbd import _image_coverage, _interior_depths


MIN_TRACKS = 22
MIN_INLIER_RATIO = .55
MIN_IMAGE_COVERAGE = .035
MAX_FORWARD_BACKWARD_ERROR_PX = .85
MAX_PATCH_ERROR = 24.
MAX_REPROJECTION_ERROR_PX = 2.25
MAX_MEDIAN_REPROJECTION_PX = 1.25
MIN_DEPTH_AGREEMENT = .70
MAX_TRANSLATION_M = .40
MAX_ROTATION_RAD = .35


def _bidirectional_tracks(previous, current, previous_valid, info):
    points = cv2.goodFeaturesToTrack(previous, maxCorners=360, qualityLevel=.015, minDistance=6,
                                     mask=previous_valid.astype(np.uint8), blockSize=5)
    if points is None or len(points) < MIN_TRACKS:
        return None
    info['corners'] = len(points)
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 24, .02))
    forward, status, error = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    if forward is None or status is None or error is None:
        return None
    height, width = current.shape
    xy = forward[:, 0]
    keep = (status.ravel().astype(bool) & (error.ravel() <= MAX_PATCH_ERROR)
            & np.isfinite(xy).all(axis=1) & (xy >= 1.).all(axis=1)
            & (xy < (width - 1., height - 1.)).all(axis=1))
    points, forward = points[keep], forward[keep]
    if len(points) < MIN_TRACKS:
        return None
    backward, reverse_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **options)
    if backward is None or reverse_status is None:
        return None
    cycle_error = np.linalg.norm(backward[:, 0] - points[:, 0], axis=1)
    keep = reverse_status.ravel().astype(bool) & (cycle_error <= MAX_FORWARD_BACKWARD_ERROR_PX)
    info['tracks'] = int(keep.sum())
    return points[keep, 0], forward[keep, 0]


def _pose_from_pnp(rvec, tvec):
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rvec)[0]
    pose[:3, 3] = tvec.reshape(3)
    return pose


def _consistent_depth(pose, points, depths):
    predicted_depth = transform(pose, points)[:, 2]
    deviation = np.abs(predicted_depth - depths)
    consistent = (predicted_depth > .05) & (deviation <= .026 + .025 * depths)
    return consistent, deviation


def _estimate(previous_rgb, previous_depth, previous_valid, rgb, depth, valid, K, info):
    previous_gray = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tracks = _bidirectional_tracks(previous_gray, gray, previous_valid, info)
    if tracks is None or len(tracks[0]) < MIN_TRACKS:
        return None, 'too_few_bidirectional_tracks'

    previous_pixels, pixels = tracks
    indices, depths_previous = _interior_depths(previous_pixels, previous_depth, previous_valid)
    both, depths_current = _interior_depths(pixels[indices], depth, valid)
    indices = indices[both]
    info['depth_tracks'] = len(indices)
    if len(indices) < MIN_TRACKS:
        return None, 'too_few_valid_depth_tracks'

    previous_pixels = previous_pixels[indices]
    pixels = np.ascontiguousarray(pixels[indices], dtype=np.float64)
    points = pixels_to_world(previous_pixels, depths_previous[both], K, np.eye(4))
    ok, _, _, inliers = cv2.solvePnPRansac(points, pixels, K, None, iterationsCount=96,
                                         reprojectionError=MAX_REPROJECTION_ERROR_PX, confidence=.995,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None:
        return None, 'pnp_failed'
    indices = inliers[:, 0]
    info['pnp_inliers'] = len(indices)
    if len(indices) < MIN_TRACKS or len(indices) / len(points) < MIN_INLIER_RATIO:
        return None, 'too_few_geometric_inliers'

    # A single visible wall can give EPnP a poor metric pose despite a good
    # pixel consensus. Refit that consensus from the adjacent-frame pose prior.
    rvec, tvec = cv2.solvePnPRefineLM(points[indices], pixels[indices], K, None,
                                     np.zeros((3, 1)), np.zeros((3, 1)))
    pose = _pose_from_pnp(rvec, tvec)
    keep, _ = _consistent_depth(pose, points[indices], depths_current[indices])
    if keep.sum() < MIN_TRACKS or keep.mean() < MIN_DEPTH_AGREEMENT:
        return None, 'inconsistent_current_depth'

    supported = indices[keep]
    rvec, tvec = cv2.solvePnPRefineLM(points[supported], pixels[supported], K, None, rvec, tvec)
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return None, 'nonfinite_pose'

    pose = _pose_from_pnp(rvec, tvec)
    translation = float(np.linalg.norm(tvec))
    rotation = float(np.linalg.norm(rvec))
    info.update(translation_m=translation, rotation_rad=rotation)
    if translation > MAX_TRANSLATION_M or rotation > MAX_ROTATION_RAD:
        return None, 'motion_out_of_range'

    projected, _ = cv2.projectPoints(points[indices], rvec, tvec, K, None)
    residual = np.linalg.norm(projected[:, 0] - pixels[indices], axis=1)
    depth_ok, depth_error = _consistent_depth(pose, points[indices], depths_current[indices])
    keep = depth_ok & (residual <= MAX_REPROJECTION_ERROR_PX)
    supported = indices[keep]
    info.update(inliers=len(supported), inlier_ratio=len(supported) / len(points),
                depth_agreement=float(depth_ok.mean()))
    if (len(supported) < MIN_TRACKS or info['inlier_ratio'] < MIN_INLIER_RATIO
            or info['depth_agreement'] < MIN_DEPTH_AGREEMENT):
        return None, 'too_few_refined_inliers'

    coverage = min(_image_coverage(previous_pixels[supported], previous_gray.shape),
                   _image_coverage(pixels[supported], gray.shape))
    median = float(np.median(residual[keep]))
    info.update(coverage=coverage, reprojection_median_px=median, depth_median_error_m=float(np.median(depth_error[keep])))
    if coverage < MIN_IMAGE_COVERAGE or median > MAX_MEDIAN_REPROJECTION_PX:
        return None, 'poor_spatial_support'
    # PnP maps previous-frame points into the current camera frame.
    return inverse(pose), None


def estimate_rgbd_motion(previous_rgb, previous_depth, previous_valid, rgb, depth, valid, K):
    """Return the transform from current camera to previous camera and fit diagnostics."""
    previous_rgb, rgb = np.asarray(previous_rgb), np.asarray(rgb)
    previous_depth, depth = np.asarray(previous_depth), np.asarray(depth)
    previous_valid, valid = np.asarray(previous_valid, dtype=bool), np.asarray(valid, dtype=bool)
    K = np.asarray(K, dtype=np.float64)
    if (previous_rgb.ndim != 3 or previous_rgb.shape[-1] != 3 or previous_rgb.shape != rgb.shape
            or previous_rgb.dtype != np.uint8 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 8
            or any(image.shape != rgb.shape[:2] for image in (previous_depth, depth, previous_valid, valid))
            or K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0.):
        return None, {'reason': 'invalid_frame_geometry'}

    info = dict(corners=0, tracks=0, depth_tracks=0, pnp_inliers=0, inliers=0)
    try:
        pose, reason = _estimate(previous_rgb, previous_depth, previous_valid, rgb, depth, valid, K, info)
    except cv2.error:
        pose, reason = None, 'opencv_failure'
    return pose, dict(info, reason=reason)
