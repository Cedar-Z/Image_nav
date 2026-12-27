"""Retrieve and verify a map pose from a single goal photograph."""

from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np

from go2_gs_image_nav.geometry import pose, wrap
from go2_gs_image_nav.gsnav.atlas import descriptor


SHORTLIST_PER_DESCRIPTOR = 18
REFINE_CANDIDATES = 6
REFINE_EVALUATIONS = 72
LOCATION_SEPARATION_M = 0.40
AMBIGUITY_SEPARATION_M = 0.50
AMBIGUITY_MARGIN = 0.004
COARSE_SHIFTS = (0, -4, 4, -8, 8)


def _normalized(values, weight):
    centered = values - values.mean()
    return (weight * centered / max(float(np.linalg.norm(centered)), 0.05)).ravel()


def _edge_descriptor(rgb):
    photo = cv2.resize(rgb, (40, 30), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)

    def pool(image):
        return cv2.resize(image, (20, 15), interpolation=cv2.INTER_AREA)

    features = (_normalized(pool(gray), .8), _normalized(pool(dx), 1.), _normalized(pool(dy), 1.),
                _normalized(pool(np.hypot(dx, dy)), .6))
    return np.concatenate(features)


def _spaced(indices, poses, count, initial=()):
    selected = list(initial)
    for index in indices:
        if len(selected) >= count:
            break
        xy = poses[index, :2]
        if all(np.linalg.norm(xy - poses[other, :2]) >= LOCATION_SEPARATION_M for other in selected):
            selected.append(int(index))
    return selected


def _photo_with_gain(prediction, query, weight):
    centered = prediction - prediction.mean((0, 1), keepdims=True)
    query_mean = query.mean((0, 1), keepdims=True)
    gain = np.mean(centered * (query - query_mean), axis=(0, 1), keepdims=True)
    gain /= np.maximum(np.mean(centered**2, axis=(0, 1), keepdims=True), 1e-5)
    adjusted = centered * np.clip(gain, .7, 1.3) + query_mean
    return float(np.mean(np.abs(adjusted - query) * weight))


def _coarse_error(reference, query, weight):
    reference = cv2.resize(reference, (96, 72), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    width = query.shape[1]
    errors = []
    for shift in COARSE_SHIFTS:
        query_columns = slice(max(shift, 0), min(width, width + shift))
        reference_columns = slice(max(-shift, 0), min(width, width - shift))
        error = _photo_with_gain(reference[:, reference_columns], query[:, query_columns], weight[:, query_columns])
        errors.append(error + 0.0005 * abs(shift))
    return min(errors)


class GoalRecovery:
    """Try geographically separated map candidates when normal goal matching fails."""

    def __init__(self, atlas):
        self.atlas = atlas
        self.edge_features = np.stack([_edge_descriptor(rgb) for rgb in atlas.rgb])

    def _candidates(self, rgb):
        atlas = self.atlas
        color_scores = np.mean((atlas.features - descriptor(rgb))**2, axis=1)
        edge_scores = np.mean((self.edge_features - _edge_descriptor(rgb))**2, axis=1)
        color_indices = _spaced(np.argsort(color_scores), atlas.poses, SHORTLIST_PER_DESCRIPTOR)
        edge_indices = _spaced(np.argsort(edge_scores), atlas.poses, SHORTLIST_PER_DESCRIPTOR)

        query = cv2.resize(rgb, (96, 72), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
        gray = query.mean(axis=2)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        weight = (1. + 4. * (np.abs(dx) + np.abs(dy)))[..., None]
        union = list(dict.fromkeys([*color_indices, *edge_indices]))
        residuals = {index: _coarse_error(atlas.rgb[index], query, weight) for index in union}
        edge_indices.sort(key=residuals.__getitem__)
        union.sort(key=residuals.__getitem__)
        # Preserve two edge-retrieved hypotheses when RGB reranking prefers the original shortlist.
        edge_seeds = _spaced(edge_indices, atlas.poses, min(2, REFINE_CANDIDATES))
        return _spaced(union, atlas.poses, REFINE_CANDIDATES, edge_seeds)

    def localize(self, rgb, intrinsics):
        started = perf_counter()
        atlas = self.atlas
        height = atlas.config['camera']['body_height_m']
        options = atlas.config['gsnav']['localization']
        max_error = options['maximum_photometric_mae']
        matches = []
        for index in self._candidates(rgb):
            prior = pose(*atlas.poses[index], z=height) @ atlas.mount
            try:
                estimate = atlas.localize(rgb, intrinsics, prior=prior, refinement_evaluations=REFINE_EVALUATIONS)
            except ValueError:
                continue
            if np.isfinite(estimate.photometric_mae) and estimate.photometric_mae <= max_error:
                matches.append((estimate.photometric_mae, index, estimate))
        if not matches:
            raise ValueError('goal recovery found no photometrically verified pose')

        matches.sort(key=lambda match: match[0])
        best_error, index, best = matches[0]
        errors = np.array([match[0] - best_error for match in matches])
        positions = np.stack([match[2].T_navigation_camera[:2, 3] for match in matches])
        offsets = np.linalg.norm(positions - positions[0], axis=1)
        if np.any((offsets >= AMBIGUITY_SEPARATION_M) & (errors <= AMBIGUITY_MARGIN)):
            raise ValueError('goal recovery found similarly scoring separated locations')

        poses = np.stack([match[2].T_navigation_camera for match in matches])
        # Compare camera viewing directions since the mount changes the camera's local axes.
        angles = np.arctan2(poses[:, 1, 2], poses[:, 0, 2])
        weights = np.exp(-errors / AMBIGUITY_MARGIN)
        weights /= weights.sum()
        position_sigma = np.sqrt(np.sum(weights * offsets**2))
        yaw_sigma = np.sqrt(np.sum(weights * wrap(angles - angles[0])**2))
        return replace(best, method='Gaussian_goal_recovery_luma_edges', reference_view=index,
                       elapsed_ms=(perf_counter() - started) * 1000.,
                       position_sigma_m=max(float(best.position_sigma_m), float(position_sigma)),
                       yaw_sigma_rad=max(float(best.yaw_sigma_rad), float(yaw_sigma)))
