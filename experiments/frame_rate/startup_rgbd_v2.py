"""Startup RGB-D retrieval with shift compensation and joint pose seeds."""

from itertools import product
from time import perf_counter

import numpy as np

from go2_gs_image_nav.geometry import pose, wrap
from go2_gs_image_nav.gsnav.atlas import RenderPose, descriptor
from startup_rgbd import (
    AMBIGUITY_DISTANCE_M,
    AMBIGUITY_MARGIN,
    AMBIGUITY_YAW_RAD,
    DEPTH_CLIP,
    DEPTH_COVERAGE_PENALTY,
    INDEX_SIZE,
    MIN_RANK_COVERAGE,
    RGB_RANK_WEIGHT,
    StartupRGBD,
    _candidate_order,
)
from terminal_rgbd import _aligner, _camera_from_odometry, _refine, _yaw


IMAGE_OFFSETS = tuple(product((-3, 0, 3), (-8, -4, 0, 4, 8)))
PIXEL_SHIFT_PENALTY = .0015
SHIFT_DEPTH_CANDIDATES = 34
SHIFT_MIXED_CANDIDATES = 22
EXTRA_RGB_CANDIDATES = 14
JOINT_CANDIDATES = 8
JOINT_TRANSLATIONS_M = (-.12, 0., .12)
JOINT_ROTATIONS_RAD = (-.065, 0., .065)


def _overlap_slices(n, offset):
    return slice(max(offset, 0), min(n, n + offset)), slice(max(-offset, 0), min(n, n - offset))


class StartupRGBDRefined(StartupRGBD):
    """Redo rejected startup associations with a broader map and pose search."""

    def _shifted_depth_scores(self, query_depth, query_valid):
        width, height = INDEX_SIZE
        size = (height, width)
        render_depth = self.index_depth.reshape((-1, *size))
        render_valid = self.index_valid.reshape((-1, *size))
        query_depth = query_depth.reshape(size)
        query_valid = query_valid.reshape(size)
        query_count = int(query_valid.sum())
        scores = np.full(len(self.poses), np.inf, dtype=np.float32)

        for dy, dx in IMAGE_OFFSETS:
            qy, ry = _overlap_slices(height, dy)
            qx, rx = _overlap_slices(width, dx)
            valid = query_valid[qy, qx]
            count = int(valid.sum())
            if count < .65 * query_count:
                continue

            depth = query_depth[qy, qx]
            penalty = PIXEL_SHIFT_PENALTY * (abs(dx) + abs(dy))
            for begin in range(0, len(self.poses), 384):
                block = slice(begin, begin + 384)
                overlap = render_valid[block, ry, rx] & valid
                matched = overlap.sum(axis=(1, 2))
                coverage = matched / count
                error = np.minimum(np.abs(render_depth[block, ry, rx] - depth), DEPTH_CLIP)
                robust = np.sum(np.where(overlap, error, 0.), axis=(1, 2)) / np.maximum(matched, 1)
                adjusted = robust + DEPTH_COVERAGE_PENALTY * (1. - coverage) + penalty
                valid_score = np.where(coverage >= MIN_RANK_COVERAGE, adjusted, np.inf)
                scores[block] = np.minimum(scores[block], valid_score)

        return scores

    def _extended_shortlist(self, frame, query_depth, query_valid):
        original = self._shortlist(frame, query_depth, query_valid)
        shifted = self._shifted_depth_scores(query_depth, query_valid)
        color = np.mean((self.atlas.features - descriptor(frame.rgb))**2, axis=1)
        blended = shifted + RGB_RANK_WEIGHT * color / (color + .40)
        depth_rank = np.argsort(shifted)
        blended_rank = np.argsort(blended)
        added = _candidate_order(depth_rank[np.isfinite(shifted[depth_rank])], self.poses,
                                 SHIFT_DEPTH_CANDIDATES)
        added = _candidate_order(blended_rank[np.isfinite(blended[blended_rank])], self.poses,
                                 len(added) + SHIFT_MIXED_CANDIDATES, added)
        color_ids = _candidate_order(np.argsort(color), self.poses, EXTRA_RGB_CANDIDATES)
        union = list(dict.fromkeys([*original, *added, *color_ids]))
        return original, added, union

    def _joint_seed(self, align, seed):
        base = seed.camera @ self.camera_to_base
        best = seed
        for dx, dy, yaw in product(JOINT_TRANSLATIONS_M, JOINT_TRANSLATIONS_M, JOINT_ROTATIONS_RAD):
            if dx == dy == yaw == 0.:
                continue
            moved = base.copy()
            moved[:2, 3] += (dx, dy)
            moved[:3, :3] = pose(0., 0., yaw, z=0.)[:3, :3] @ base[:3, :3]
            fit = align(moved @ self.atlas.mount)
            if (not best.supported and fit.supported) or (fit.supported == best.supported and fit.score < best.score):
                best = fit
        return best

    def localize(self, frame):
        started = perf_counter()
        atlas = self.atlas
        query, valid = self._index_query(frame)
        align = _aligner(frame, atlas.renderer)
        if align is None:
            raise ValueError('startup RGB-D refined recovery has insufficient depth for refinement')

        original, shifted, candidates = self._extended_shortlist(frame, query, valid)
        seeded = {}
        for index in candidates:
            upright = pose(*self.poses[index], z=self.body_height) @ atlas.mount
            camera = _camera_from_odometry(upright, frame.T_odometry_base, atlas.mount, self.camera_to_base)
            seeded[index] = align(camera)

        def rank(indices):
            return sorted(indices, key=lambda index: seeded[index].score)

        # Keep both retrieval paths available even if one ranks better before pose refinement.
        selected = _candidate_order(rank(original), self.poses, 2, separation_m=.47, yaw_rad=.5)
        selected = _candidate_order(rank(shifted), self.poses, len(selected) + 2, selected,
                                    separation_m=.47, yaw_rad=.5)
        selected = _candidate_order(rank(candidates), self.poses, JOINT_CANDIDATES, selected,
                                    separation_m=.47, yaw_rad=.5)
        accepted = []
        for index in selected:
            jointly_shifted = self._joint_seed(align, seeded[index])
            refined = _refine(align, jointly_shifted.camera, None, atlas.mount, self.camera_to_base)[0]
            if refined is not None:
                accepted.append((refined.score, index, refined))
        if not accepted:
            raise ValueError('startup RGB-D refined recovery found no supported map pose')

        accepted.sort(key=lambda match: match[0])
        score, index, best = accepted[0]
        errors = np.array([item[0] - score for item in accepted])
        bodies = np.stack([item[2].camera @ self.camera_to_base for item in accepted])
        displacement = np.linalg.norm(bodies[:, :2, 3] - bodies[0, :2, 3], axis=1)
        yaw_error = np.abs(wrap(np.array([_yaw(body) for body in bodies]) - _yaw(bodies[0])))
        distinct = (displacement >= AMBIGUITY_DISTANCE_M) | (yaw_error >= AMBIGUITY_YAW_RAD)
        if np.any(distinct & (errors <= AMBIGUITY_MARGIN)):
            raise ValueError('startup RGB-D refined recovery found similarly scoring separated poses')

        weights = np.exp(-errors / AMBIGUITY_MARGIN)
        weights /= weights.sum()
        position_sigma = np.sqrt(np.sum(weights * displacement**2))
        yaw_sigma = np.sqrt(np.sum(weights * yaw_error**2))
        return RenderPose(best.camera, 0, 0, None, index, (perf_counter() - started) * 1000., best.photo,
                          method='Gaussian_startup_RGBD_shifted_depth_index',
                          position_sigma_m=max(.10, float(position_sigma)),
                          yaw_sigma_rad=max(.06, float(yaw_sigma)), depth_relative_mae=best.depth)
