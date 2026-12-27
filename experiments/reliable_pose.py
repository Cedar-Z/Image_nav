"""Check a local RGB-D alignment against depth at the sensor's native resolution."""
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..geometry import inverse, pose, wrap
from . import exit_fix as fx


@dataclass(frozen=True)
class DepthFit:
    body: np.ndarray
    residual: np.ndarray
    loss: float
    support: float


class DepthCheck:
    """Score all hypotheses on the same pixels, counting unsupported pixels as misses."""
    def __init__(self, frame, renderer, mount):
        self.renderer, self.mount, self.K = renderer, mount, frame.K
        depth = frame.depth_m
        self.height, self.width = depth.shape
        mask = frame.valid & np.isfinite(depth) & (depth > .2) & (depth < 8.)
        self.pixels = np.flatnonzero(mask.ravel())
        self.observed = depth.ravel()[self.pixels].astype(float)
        # Range-dependent standard deviation used in the field sensor model.
        self.sigma = .01 * (1. + .10 * self.observed**2)
        self.calls = 0

    def render(self, body):
        self.calls += 1
        v = self.renderer.render(body @ self.mount, self.K, self.width, self.height)
        z = v.depth_m.ravel()[self.pixels]
        ok = (v.alpha.ravel()[self.pixels] > .7) & (z > .2) & np.isfinite(z)
        return np.where(ok, (z-self.observed)/self.sigma, np.nan)

    def score(self, body):
        residual = self.render(body)
        d = np.where(np.isfinite(residual), np.abs(residual), 10.)
        return DepthFit(body, residual, float(np.minimum(d, 10.).mean()), float(np.mean(d <= 2.5)))

    def refine(self, start):
        """Damped robust least squares in planar x, y, yaw. Preserve measured tilt."""
        best = start
        for scale in (.015, .008, .004, .002):
            if best.loss < .84:
                break
            jac = []
            steps = (scale, scale, .5*scale)
            for axis, step in enumerate(steps):
                delta = np.zeros(3)
                delta[axis] = step
                plus = self.render(move(best.body, delta))
                minus = self.render(move(best.body, -delta))
                jac.append((plus-minus)/(2*step))
            J = np.stack(jac, axis=1)
            r = best.residual
            good = np.isfinite(r) & np.isfinite(J).all(axis=1)
            if good.sum() < 768:
                break
            J, r = J[good], r[good]
            # Limit leverage of occlusion boundaries. Downweight large residuals.
            w = 1./(1. + (r/4.)**2 + np.sum(J**2, axis=1)/500.**2)
            jt = J.T*w
            normal = jt @ J
            step = np.linalg.solve(normal + np.eye(3)*len(r)*1., -(jt @ r))
            if not np.isfinite(step).all():
                break
            step /= max(1., np.linalg.norm(step[:2])/.12, abs(step[2])/.06)
            trial = self.score(move(best.body, step))
            if trial.loss < best.loss:
                best = trial
        return best


def move(body, delta):
    trial = body.copy()
    trial[:2,3] += delta[:2]
    trial[:3,:3] = pose(0.,0.,delta[2])[:3,:3] @ trial[:3,:3]
    return trial


def verdict(start, candidate):
    shift = fx.planar(candidate.body)-fx.planar(start.body)
    length = np.linalg.norm(shift[:2])
    if not np.isfinite(shift).all() or length > .30 or abs(wrap(shift[2])) > .16:
        return 'out_of_range'
    if not (candidate.support >= .75 and candidate.loss <= 1.65):
        return 'weak_depth'
    if candidate.loss > start.loss+.05 or (length > .07 and start.loss-candidate.loss < .25):
        return 'no_gain'
    return 'verified'


def verify(mode, frame, renderer, mount, prior, match):
    check = DepthCheck(frame, renderer, mount)
    if len(check.pixels) < max(768, .10*check.width*check.height):
        return None, dict(decision='sparse', renders=0)
    unmount = inverse(mount)
    start = check.score(fx._camera_from_odometry(prior, frame.T_odometry_base, mount, unmount) @ unmount)
    old = check.score(match.camera @ unmount)
    best = old
    if mode=='refine' and old.loss > .90:
        # The two visual frames may both converge to the same wrong basin.
        # Start again from odometry, independently of the RGB-D optimum.
        other = check.refine(start)
        if other.loss < best.loss:
            best = other
        if best.loss > .90:
            refined = check.refine(old)
            if refined.loss < best.loss:
                best = refined
    decision = verdict(start, best)
    info = dict(decision=decision, renders=check.calls, prior_loss=start.loss, old_loss=old.loss,
                loss=best.loss, support=best.support, refined=best is not old)
    if decision!='verified':
        return None, info
    if best is old:
        return match, info
    # Re-evaluate the replacement in RGB-D so original photometric gates still apply.
    evaluate = fx._aligner(frame, renderer)
    new = evaluate(best.body @ mount) if evaluate is not None else None
    info['renders'] += int(new is not None)
    if (new is None or not new.supported or new.photo>.065 or new.depth>.065 or new.overlap<.74
            or not np.isfinite(new.score) or new.score>match.score+.005):
        return None, dict(info,decision='rgbd_conflict')
    return new, info


@contextmanager
def verification(mode, record):
    """Install only inside a paired-exit run. All other localization is unchanged."""
    if mode not in ('audit','refine'):
        raise ValueError(mode)
    original = fx.local_fit
    def fit(frame, renderer, mount, prior):
        match = original(frame, renderer, mount, prior)
        if match is None:
            return None
        started = perf_counter()
        result, info = verify(mode, frame, renderer, mount, prior, match)
        record(dict(event='depth_check', frame=frame.frame_id, mode=mode,
                    wall_s=perf_counter()-started, **info))
        return result
    with patch.object(fx, 'local_fit', fit):
        yield
