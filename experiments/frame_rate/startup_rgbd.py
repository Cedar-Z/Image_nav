"""Global startup RGB-D retrieval against an indexed 3DGS scene."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import cv2
import numpy as np

from go2_gs_image_nav.configuration import intrinsics
from go2_gs_image_nav.geometry import inverse, pose, transform, wrap
from go2_gs_image_nav.gsnav.atlas import RenderPose, descriptor
from terminal_rgbd import HEIGHT, WIDTH, _aligner, _camera_from_odometry, _refine, _yaw


INDEX_SIZE = (48, 36)
MIN_QUERY_DEPTH_PIXELS = 200
MIN_RANK_COVERAGE = .55
DEPTH_CLIP = .35
DEPTH_COVERAGE_PENALTY = .20
RGB_RANK_WEIGHT = .04
DEPTH_SHORTLIST = 9
COMBINED_SHORTLIST = 9
RGB_SHORTLIST = 6
REFINE_CANDIDATES = 6
AMBIGUITY_DISTANCE_M = .50
AMBIGUITY_YAW_RAD = .40
AMBIGUITY_MARGIN = .006


def _scaled_intrinsics(K, source, target):
    scaled = np.array(K, dtype=float, copy=True)
    ratio = np.asarray(target, dtype=float) / source
    scaled[:2] *= ratio[:, None]
    scaled[:2, 2] += (ratio - 1.) / 2.
    return scaled


def _downsample_depth(depth, valid, size):
    small = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST_EXACT)
    support = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    support &= np.isfinite(small) & (small > .20) & (small < 8.)
    return small, support


def _candidate_order(order, poses, count, initial=(), *, separation_m=.33, yaw_rad=.32):
    selected = list(initial)
    for index in order:
        if len(selected) >= count:
            break
        delta = poses[selected] - poses[index]
        if np.all((np.linalg.norm(delta[:, :2], axis=1) >= separation_m) | (np.abs(wrap(delta[:, 2])) >= yaw_rad)):
            selected.append(int(index))
    return selected


class StartupRGBD:
    """Locate a startup RGB-D frame using scene-wide render retrieval and local refinement."""

    def __init__(self, atlas, cache_path: Path):
        self.atlas = atlas
        self.cache_path = Path(cache_path)
        self.poses = np.asarray(atlas.poses, dtype=np.float64)
        camera = atlas.config['camera']
        self.body_height = camera['body_height_m']
        self.camera_to_base = inverse(atlas.mount)
        source_size = (camera['width'], camera['height'])
        K = intrinsics(atlas.config)
        self.render_K = _scaled_intrinsics(K, source_size, (WIDTH, HEIGHT))
        self.index_K = _scaled_intrinsics(K, source_size, INDEX_SIZE)
        self.upright_camera = pose(0., 0., 0., z=self.body_height) @ atlas.mount
        source = dict(version=1, atlas=atlas.metadata, poses_shape=self.poses.shape,
                      render_size=[WIDTH, HEIGHT], index_size=INDEX_SIZE, intrinsics=K.tolist(),
                      mount=atlas.mount.tolist(), body_height=self.body_height)
        identity = json.dumps(source, sort_keys=True).encode() + self.poses.tobytes(order='C')
        self.signature = sha256(identity).hexdigest()
        self.index_depth = None
        self.index_valid = None

    def _build_index(self):
        atlas = self.atlas
        count = len(self.poses)
        print(f'Startup RGB-D depth index: building {count} views', flush=True)
        depth_stack = np.zeros((count, INDEX_SIZE[1], INDEX_SIZE[0]), dtype=np.float16)
        valid_stack = np.zeros_like(depth_stack, dtype=bool)
        for index, candidate in enumerate(self.poses):
            camera = pose(*candidate, z=self.body_height) @ atlas.mount
            view = atlas.renderer.render(camera, self.render_K, WIDTH, HEIGHT)
            depth, valid = _downsample_depth(view.depth_m, view.alpha > .7, INDEX_SIZE)
            depth_stack[index, valid] = depth[valid]
            valid_stack[index] = valid
            if (index + 1) % 400 == 0 or index + 1 == count:
                print(f'Startup RGB-D depth index: {index + 1}/{count} views', flush=True)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.cache_path.parent, prefix=self.cache_path.name + '.', delete=False) as file:
                temporary = Path(file.name)
                np.savez_compressed(file, signature=np.array(self.signature), depth_m=depth_stack, valid=valid_stack)
            temporary.replace(self.cache_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return depth_stack, valid_stack

    def _load_index(self):
        if self.index_depth is not None:
            return
        desired = (len(self.poses), INDEX_SIZE[1], INDEX_SIZE[0])
        try:
            with np.load(self.cache_path, allow_pickle=False) as source:
                if str(source['signature'].item()) != self.signature:
                    raise ValueError('cache metadata changed')
                depth = source['depth_m']
                valid = source['valid']
                if (depth.shape != desired or valid.shape != desired
                        or depth.dtype != np.float16 or valid.dtype != np.bool_):
                    raise ValueError('cache shape or dtype changed')
        except (OSError, ValueError, KeyError, BadZipFile):
            depth, valid = self._build_index()
        self.index_valid = valid.reshape((len(self.poses), -1))
        self.index_depth = np.log(np.where(valid, depth.astype(np.float32), 1.)).reshape((len(self.poses), -1))

    def _index_query(self, frame):
        # Rotate/untranslate measured startup camera geometry to the atlas's upright convention.
        # The planar origin and yaw cancel, so odometry never contributes absolute map position.
        atlas = self.atlas
        size = (2 * INDEX_SIZE[0], 2 * INDEX_SIZE[1])
        depth, valid = _downsample_depth(frame.depth_m, frame.valid, size)
        h, w = frame.rgb.shape[:2]
        source_K = _scaled_intrinsics(frame.K, (w, h), size)
        y, x = np.nonzero(valid)
        pixels = np.column_stack((x, y, np.ones_like(x)))
        cloud = (pixels @ np.linalg.inv(source_K).T) * depth[valid, None]
        measured_camera = _camera_from_odometry(self.upright_camera, frame.T_odometry_base,
                                               atlas.mount, self.camera_to_base)
        aligned = transform(inverse(self.upright_camera) @ measured_camera, cloud)
        aligned = aligned[(aligned[:, 2] > .20) & (aligned[:, 2] < 8.)]
        projection = aligned @ self.index_K.T
        pixels = np.rint(projection[:, :2] / projection[:, 2, None]).astype(np.int32)
        inside = np.all((pixels >= 0) & (pixels < INDEX_SIZE), axis=1)
        xy = pixels[inside]
        depth_grid = np.full(INDEX_SIZE[0] * INDEX_SIZE[1], np.inf, dtype=np.float32)
        np.minimum.at(depth_grid, xy[:, 1] * INDEX_SIZE[0] + xy[:, 0], aligned[inside, 2])
        valid = np.isfinite(depth_grid)
        if int(valid.sum()) < MIN_QUERY_DEPTH_PIXELS:
            raise ValueError('startup RGB-D recovery has insufficient valid depth')
        return np.log(np.where(valid, depth_grid, 1.)), valid

    def _shortlist(self, frame, query_depth, query_valid):
        self._load_index()
        count = int(query_valid.sum())
        scores = np.empty(len(self.poses), dtype=np.float32)
        for begin in range(0, len(self.poses), 384):
            block = slice(begin, begin + 384)
            overlap = self.index_valid[block] & query_valid
            overlap_count = overlap.sum(axis=1)
            coverage = overlap_count / count
            error = np.minimum(np.abs(self.index_depth[block] - query_depth), DEPTH_CLIP)
            robust_error = np.sum(np.where(overlap, error, 0.), axis=1) / np.maximum(overlap_count, 1)
            scores[block] = np.where(coverage >= MIN_RANK_COVERAGE,
                                     robust_error + DEPTH_COVERAGE_PENALTY * (1. - coverage), np.inf)
        rgb_score = np.mean((self.atlas.features - descriptor(frame.rgb))**2, axis=1)
        blended = scores + RGB_RANK_WEIGHT * rgb_score / (rgb_score + .40)
        depth_valid = np.isfinite(scores)
        depth_rank = np.argsort(scores)
        blended_rank = np.argsort(blended)
        depth_ids = _candidate_order(depth_rank[depth_valid[depth_rank]], self.poses, DEPTH_SHORTLIST)
        combined_ids = _candidate_order(blended_rank[depth_valid[blended_rank]], self.poses,
                                        DEPTH_SHORTLIST + COMBINED_SHORTLIST, depth_ids)
        return _candidate_order(np.argsort(rgb_score), self.poses, len(combined_ids) + RGB_SHORTLIST, combined_ids)

    def localize(self, frame):
        started = perf_counter()
        atlas = self.atlas
        query_depth, query_valid = self._index_query(frame)
        align = _aligner(frame, atlas.renderer)
        if align is None:
            raise ValueError('startup RGB-D recovery has insufficient depth for refinement')

        seeded = {}
        for index in self._shortlist(frame, query_depth, query_valid):
            candidate = pose(*self.poses[index], z=self.body_height) @ atlas.mount
            camera = _camera_from_odometry(candidate, frame.T_odometry_base, atlas.mount, self.camera_to_base)
            seeded[index] = align(camera)
        ranked = sorted(seeded, key=lambda index: seeded[index].score)
        selected = _candidate_order(ranked, self.poses, REFINE_CANDIDATES, separation_m=.47, yaw_rad=.5)

        accepted = []
        for index in selected:
            seed = seeded[index]
            fit = _refine(align, seed.camera, None, atlas.mount, self.camera_to_base)[0]
            if fit is not None:
                accepted.append((fit.score, index, fit))
        if not accepted:
            raise ValueError('startup RGB-D recovery found no supported map pose')

        accepted.sort(key=lambda match: match[0])
        score, index, best = accepted[0]
        errors = np.array([item[0] - score for item in accepted])
        bodies = np.stack([item[2].camera @ self.camera_to_base for item in accepted])
        position_delta = np.linalg.norm(bodies[:, :2, 3] - bodies[0, :2, 3], axis=1)
        yaw_delta = np.abs(wrap(np.array([_yaw(body) for body in bodies]) - _yaw(bodies[0])))
        distinct = (position_delta >= AMBIGUITY_DISTANCE_M) | (yaw_delta >= AMBIGUITY_YAW_RAD)
        if np.any(distinct & (errors <= AMBIGUITY_MARGIN)):
            raise ValueError('startup RGB-D recovery found similarly scoring separated poses')

        weights = np.exp(-errors / AMBIGUITY_MARGIN)
        weights /= weights.sum()
        position_sigma = float(np.sqrt(np.sum(weights * position_delta**2)))
        yaw_sigma = float(np.sqrt(np.sum(weights * yaw_delta**2)))
        elapsed_ms = (perf_counter() - started) * 1000.
        return RenderPose(best.camera, 0, 0, None, index, elapsed_ms, best.photo,
                          method='Gaussian_startup_RGBD_depth_index', position_sigma_m=max(.10, position_sigma),
                          yaw_sigma_rad=max(.06, yaw_sigma), depth_relative_mae=best.depth)
