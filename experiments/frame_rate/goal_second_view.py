"""Recover a goal camera center from a second photo and a known yaw offset."""

from time import perf_counter

import cv2
import numpy as np

from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.atlas import RenderPose
from goal_recovery import _photo_with_gain


MIN_MAP_COVERAGE = 0.40


def match_with_second_view(primary_rgb, second_rgb, intrinsics, second_localize, atlas, *, yaw_offset_rad):
    """Validate the original view after undoing a world-vertical, center-fixed rotation."""
    started = perf_counter()
    primary = np.asarray(primary_rgb)
    second = np.asarray(second_rgb)
    K = np.asarray(intrinsics, dtype=float)
    if (primary.ndim != 3 or primary.shape[2] != 3 or min(primary.shape[:2]) == 0
            or second.shape != primary.shape or K.shape != (3, 3)
            or not np.isfinite(K).all() or K[0, 0] <= 0. or K[1, 1] <= 0.
            or not np.isfinite(yaw_offset_rad)):
        raise ValueError('goal photos require a shared finite calibration and yaw offset')

    estimate = second_localize(second, K)
    camera = np.asarray(estimate.T_navigation_camera, dtype=float).copy()
    if camera.shape != (4, 4) or not np.isfinite(camera).all():
        raise ValueError('second goal view returned an invalid camera pose')

    undo_yaw = pose(0., 0., -yaw_offset_rad, z=0.)[:3, :3]
    camera[:3, :3] = undo_yaw @ camera[:3, :3]
    settings = atlas.config['camera']
    width, height = settings['width'], settings['height']
    source_height, source_width = primary.shape[:2]
    target_intrinsics = K.copy()
    target_intrinsics[0] *= width / source_width
    target_intrinsics[1] *= height / source_height
    rendered = atlas.renderer.render(camera, target_intrinsics, width, height)
    map_coverage = float(np.mean(np.isfinite(rendered.alpha) & (rendered.alpha > .7)))
    if map_coverage < MIN_MAP_COVERAGE:
        raise ValueError(f'primary goal view has insufficient rendered map coverage ({map_coverage:.2f})')

    size = (96, 72)
    query = cv2.resize(primary, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    prediction = cv2.resize(rendered.rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    gray = query.mean(axis=2)
    edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    error = _photo_with_gain(prediction, query, (1. + 4. * edges)[..., None])
    photo_limit = atlas.config['gsnav']['localization']['maximum_photometric_mae']
    if not np.isfinite(error) or error > photo_limit:
        raise ValueError(f'primary goal view does not verify the second view pose (residual {error:.4f})')

    return RenderPose(camera, estimate.inliers, estimate.matches, estimate.reprojection_median_px,
                      estimate.reference_view, (perf_counter() - started) * 1000., error,
                      method='Gaussian_goal_second_view_verification',
                      position_sigma_m=float(getattr(estimate, 'position_sigma_m', .05)),
                      yaw_sigma_rad=float(getattr(estimate, 'yaw_sigma_rad', .04)))
