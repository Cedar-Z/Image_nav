"""Bounded RGB-D map alignment for the in-motion terminal tracking trial."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from go2_gs_image_nav.geometry import inverse, pose, wrap
from go2_gs_image_nav.gsnav.atlas import RenderPose


WIDTH, HEIGHT = 160, 120
MIN_DEPTH_PIXELS = 384
MIN_DEPTH_OVERLAP = 0.65
MAX_DEPTH_ERROR = 0.095
MAX_PHOTO_ERROR = 0.11
MAX_SHIFT_M = 0.38
MAX_TURN_RAD = 0.30
MIN_SCORE_ADVANTAGE = 0.003
MIN_RECOVERY_ADVANTAGE = 0.008
SEARCH_STEPS = ((0.14, 0.14, 0.08), (0.07, 0.07, 0.04), (0.035, 0.035, 0.02))


def _yaw(transform):
    return np.arctan2(transform[1, 0], transform[0, 0])


def _camera_from_odometry(prior, odometry, mount, camera_to_base):
    predicted_base = prior @ camera_to_base
    odometry_planar = pose(*odometry[:2, 3], _yaw(odometry), z=0.)
    predicted_planar = pose(*predicted_base[:2, 3], _yaw(predicted_base), z=0.)
    return predicted_planar @ inverse(odometry_planar) @ odometry @ mount


@dataclass(frozen=True)
class _Alignment:
    camera: np.ndarray
    photo: float
    depth: float
    overlap: float

    @property
    def score(self):
        return self.depth + 0.5 * self.photo + 0.20 * (1. - self.overlap)

    @property
    def supported(self):
        return (self.overlap >= MIN_DEPTH_OVERLAP and self.depth <= MAX_DEPTH_ERROR
                and self.photo <= MAX_PHOTO_ERROR)


def _aligner(frame, renderer):
    size = (WIDTH, HEIGHT)
    depth = cv2.resize(frame.depth_m, size, interpolation=cv2.INTER_NEAREST_EXACT)
    valid = cv2.resize(frame.valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    valid &= np.isfinite(depth) & (depth > .20) & (depth < 8.)
    samples = int(valid.sum())
    if samples < MIN_DEPTH_PIXELS:
        return None

    height, width = frame.rgb.shape[:2]
    intrinsics = np.asarray(frame.K, dtype=float).copy()
    sx, sy = WIDTH / width, HEIGHT / height
    intrinsics[0] *= sx
    intrinsics[1] *= sy
    intrinsics[:2, 2] += ((sx - 1.) / 2., (sy - 1.) / 2.)
    image = cv2.resize(frame.rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.

    def align(camera):
        sample = renderer.render(camera, intrinsics, WIDTH, HEIGHT)
        good = valid & (sample.alpha > .7) & np.isfinite(sample.depth_m) & (sample.depth_m > .20)
        count = int(good.sum())
        if count < MIN_DEPTH_PIXELS:
            return _Alignment(camera, 1., 1., count / samples)
        target_color = image[good]
        color = sample.rgb[good].astype(np.float32) / 255.
        mean = color.mean(axis=0)
        target_mean = target_color.mean(axis=0)
        centered = color - mean
        gain = np.mean(centered * (target_color - target_mean), axis=0) / np.maximum(np.mean(centered**2, axis=0), 1e-4)
        predicted_color = centered * np.clip(gain, .7, 1.4) + target_mean
        photo = float(np.minimum(np.abs(predicted_color - target_color), .30).mean())
        depth_error = np.abs(np.log(sample.depth_m[good] / depth[good]))
        return _Alignment(camera, photo, float(np.minimum(depth_error, .35).mean()), count / samples)

    return align


def _refine(align, prior, sparse, mount, camera_to_base):
    prior_body = prior @ camera_to_base

    def nearby(camera):
        body = camera @ camera_to_base
        shift = np.linalg.norm(body[:2, 3] - prior_body[:2, 3])
        return shift <= MAX_SHIFT_M and abs(wrap(_yaw(body) - _yaw(prior_body))) <= MAX_TURN_RAD

    prior_fit = align(prior)
    sparse_fit = align(sparse.T_navigation_camera) if sparse is not None else None
    sparse_nearby = sparse_fit is not None and nearby(sparse_fit.camera)
    best = prior_fit
    if sparse_nearby and sparse_fit.score < best.score:
        best = sparse_fit
    supported = [fit for fit in (prior_fit, sparse_fit) if fit is not None and nearby(fit.camera) and fit.supported]

    for step in SEARCH_STEPS:
        for axis, scale in enumerate(step):
            center = best.camera @ camera_to_base
            for direction in (-1., 1.):
                body = center.copy()
                if axis == 2:
                    body[:3, :3] = pose(0., 0., direction * scale, z=0.)[:3, :3] @ body[:3, :3]
                else:
                    body[axis, 3] += direction * scale
                camera = body @ mount
                if nearby(camera):
                    fit = align(camera)
                    if fit.score < best.score:
                        best = fit
                    if fit.supported:
                        supported.append(fit)

    return min(supported, key=lambda fit: fit.score, default=None), sparse_fit, sparse_nearby, prior_fit


def make_terminal_localizer(database, renderer, mount, state, telemetry, *, recovery_only=False):
    """Keep normal startup and distant tracking, and refine matches near the goal."""
    localize_frame = database.localize_frame
    camera_to_base = inverse(mount)

    def localize(frame, *, prior=None):
        if prior is None or not state():
            return localize_frame(frame, prior=prior)

        started = perf_counter()
        try:
            sparse = localize_frame(frame, prior=prior)
        except ValueError:
            sparse = None

        def report(decision, selected=None, fit=None, sparse_fit=None):
            telemetry(dict(frame_id=frame.frame_id, decision=decision, wall_s=perf_counter() - started,
                           baseline_pose_xy=None if sparse is None else (sparse.T_navigation_camera @ camera_to_base)[:2, 3].tolist(),
                           selected_pose_xy=None if selected is None else (selected.T_navigation_camera @ camera_to_base)[:2, 3].tolist(),
                           score=None if fit is None else fit.score, sparse_score=None if sparse_fit is None else sparse_fit.score,
                           depth_error=None if fit is None else fit.depth, depth_overlap=None if fit is None else fit.overlap))

        if recovery_only and sparse is not None:
            report('kept_sparse', sparse)
            return sparse

        align = _aligner(frame, renderer)
        if align is None:
            report('depth_unavailable', sparse)
            if sparse is None:
                raise ValueError('terminal RGB-D alignment needs image or depth support')
            return sparse

        predicted = _camera_from_odometry(prior, frame.T_odometry_base, mount, camera_to_base)
        best, sparse_fit, sparse_nearby, prior_fit = _refine(align, predicted, sparse, mount, camera_to_base)
        if best is None:
            report('rejected', sparse_fit=sparse_fit)
            raise ValueError('depth-inconsistent terminal image match')
        if recovery_only and best.score > prior_fit.score - MIN_RECOVERY_ADVANTAGE:
            report('weak_recovery', fit=best)
            raise ValueError('terminal depth match did not improve the odometry prediction')
        if sparse_nearby and sparse_fit.supported and sparse_fit.score <= best.score + MIN_SCORE_ADVANTAGE:
            report('verified_sparse', sparse, sparse_fit, sparse_fit)
            return sparse

        result = RenderPose(best.camera, 0, 0, None, -1, (perf_counter() - started) * 1000., best.photo,
                            method='terminal_RGBD_render_alignment', position_sigma_m=.075, yaw_sigma_rad=.06,
                            depth_relative_mae=best.depth)
        report('recovered' if sparse is None else 'refined', result, best, sparse_fit)
        return result

    return localize
