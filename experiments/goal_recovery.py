"""Recover rejected goal photos using alternative atlas retrieval and image verification."""
from itertools import product
from time import perf_counter

import cv2
import numpy as np

from ..geometry import inverse, pose, wrap
from ..gsnav.atlas import descriptor


def small(image):
    return cv2.resize(image, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)/255.


def seeds(atlas, rgb):
    # Complement the normalized descriptor with absolute colors. Keep both
    # rankings because a uniform wall and a textured doorway fail differently.
    ref = small(rgb)
    colors = np.stack([small(im) for im in atlas.rgb])
    raw = np.minimum(abs(colors-ref), .20).mean((1, 2, 3))
    normalized = ((atlas.features-descriptor(rgb))**2).mean(axis=1)
    picks = []
    for pair in zip(np.argsort(raw), np.argsort(normalized)):
        for i in pair:
            p = atlas.poses[i]
            if any(np.linalg.norm(p[:2]-q[:2]) < .15 and abs(wrap(p[2]-q[2])) < .25 for q in picks):
                continue
            picks.append(p)
            if len(picks) == 10:
                return picks
    return picks


def search(atlas, grid, rgb, K):
    width, height = 96, 72
    matrix = np.array(K, dtype=float, copy=True)
    matrix[0] *= width/rgb.shape[1]
    matrix[1] *= height/rgb.shape[0]
    query = small(rgb)
    candidates = []
    z = atlas.config['camera']['body_height_m']
    def score_pose(xy, yaw):
        camera = pose(*xy, yaw, z=z)@atlas.mount
        view = atlas.renderer.render(camera, matrix, width, height)
        diff = small(view.rgb)-query
        score = np.minimum(abs(diff-.75*diff.mean((0, 1))), .25).mean()
        candidates.append((float(score), camera))

    for p in seeds(atlas, rgb):
        for dx, dy in product((-.15, 0., .15), repeat=2):
            xy = p[:2]+np.array([dx, dy])
            if not grid.is_free(xy):
                continue
            for angle in (-.32, -.16, 0., .16, .32):
                score_pose(xy, p[2]+angle)
    # Resolve translation / yaw coupling before the continuous fit.
    coarse = []
    for _, camera in sorted(candidates, key=lambda item: item[0]):
        if any(np.linalg.norm(camera[:2, 3]-q[:2, 3]) < .18 for q in coarse):
            continue
        coarse.append(camera)
        if len(coarse) == 3:
            break
    for camera in coarse:
        body = camera@inverse(atlas.mount)
        yaw = np.arctan2(body[1, 0], body[0, 0])
        for x, y, angle in product((-.12, 0., .12), repeat=3):
            xy = body[:2, 3]+[x, y]
            if not grid.is_free(xy):
                continue
            score_pose(xy, yaw+angle)
    chosen, matches = [], []
    for score, camera in sorted(candidates, key=lambda item: item[0]):
        if any(np.linalg.norm(camera[:2, 3]-q[:2, 3]) < .09 for q in chosen):
            continue
        chosen.append(camera)
        try:
            result = atlas.localize(rgb, K, prior=camera, refinement_evaluations=180)
        except ValueError as exc:
            if not str(exc).startswith(RESIDUAL):
                raise
        else:
            matches.append(result)
        if len(chosen) == 8:
            break
    return sorted(matches, key=lambda x: x.photometric_mae), len(candidates), len(chosen)


RESIDUAL = 'Gaussian image association rejected: photometric residual'
AMBIGUOUS = 'goal image association ambiguous across map locations'


def detail(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return (gray-cv2.GaussianBlur(gray, (0, 0), 4)).ravel()


def verify(atlas, grid, rgb, K, matches):
    if not matches:
        return False, 'no_fit', None
    best = matches[0]
    camera = best.T_navigation_camera
    body = camera@inverse(atlas.mount)
    if not np.isfinite(camera).all() or not best.photometric_mae < .018 or not grid.is_free(body[:2, 3]):
        return False, 'weak_fit', None
    margin = min((m.photometric_mae-best.photometric_mae for m in matches[1:]
                  if np.linalg.norm(m.T_navigation_camera[:2, 3]-camera[:2, 3]) > .15),
                 default=float('inf'))
    if not margin > .005:
        return False, 'competing_location', None
    # Independently check native image detail, which the 96x72 fit discards.
    w, h = atlas.config['camera']['width'], atlas.config['camera']['height']
    matrix = np.array(K, dtype=float, copy=True)
    matrix[0] *= w/rgb.shape[1]
    matrix[1] *= h/rgb.shape[0]
    target = detail(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA))
    prediction = detail(atlas.renderer.render(camera, matrix, w, h).rgb)
    if min(target.std(), prediction.std()) < .2:
        return False, 'flat_image', None
    corr = float(np.corrcoef(target, prediction)[0, 1])
    # Smooth views require a very close fit and a measured alternative.
    strong = corr >= .65 or (corr >= .30 and best.photometric_mae < .005
                              and .008 < margin < float('inf'))
    return strong, 'accepted' if strong else 'detail_mismatch', corr


def recover(locate, atlas, grid, rgb, K, record):
    """Wrap raw or verified goal lookup. Never retry unrelated errors or frame matches."""
    try:
        result = locate(rgb, K)
        if getattr(result, 'position_sigma_m', 0.) <= 1.:
            return result
        raise ValueError(AMBIGUOUS)
    except ValueError as exc:
        if not (str(exc).startswith(RESIDUAL) or str(exc) == AMBIGUOUS):
            raise
        start = perf_counter()
        matches, count, refined = search(atlas, grid, rgb, K)
        ok, reason, correlation = verify(atlas, grid, rgb, K, matches)
        record(dict(event='goal_recovery', original=str(exc), decision=reason,
                    coarse=count, refined=refined, detail_corr=correlation,
                    scores=[float(m.photometric_mae) for m in matches],
                    wall_s=perf_counter()-start))
        if ok:
            return matches[0]
        raise
