"""Secondary RGB-D confirmation for previously accepted starts near the depth cutoff."""
import sys
from unittest.mock import patch

from ..geometry import inverse
from . import start_ready as ready
from .startup import Startup

rp = ready.rp


def corroborated(initial, match):
    return (initial.support >= .75 and initial.loss <= 2.0 and match is not None
            and match.supported and match.overlap >= .85 and match.photo <= .05 and match.depth <= .05)


class Confirmed(ready.Checked):
    def locate(self, nav, frame):
        if not ready.enough(frame):
            raise ValueError('Insufficient initial RGB-D depth support')
        estimate = Startup.locate(self, nav, frame)
        if getattr(estimate, 'method', None)=='startup_RGBD':
            return estimate
        atlas = nav.database.atlas
        events = []
        def log(e):
            events.append(e)
            self.record(e)
        try:
            return ready.verify(atlas, nav.map, frame, estimate, log)
        except ValueError:
            # Never resolve a conflict or bypass missing depth. Only reconsider
            # an accepted original pose if the second search found no solution.
            if not events or events[-1].get('decision')!='no_verified_pose':
                raise
            unmount = inverse(atlas.mount)
            camera = rp.fx._camera_from_odometry(estimate.T_navigation_camera,
                                                  frame.T_odometry_base, atlas.mount, unmount)
            fit = rp.DepthCheck(frame,atlas.renderer,atlas.mount).score(camera@unmount)
            evaluate = rp.fx._aligner(frame,atlas.renderer)
            match = evaluate(camera) if evaluate is not None else None
            keep = corroborated(fit,match)
            self.record(dict(event='start_confirmation',decision='keep' if keep else 'reject',
                             loss=fit.loss,support=fit.support,photo=getattr(match,'photo',None),
                             depth=getattr(match,'depth',None),overlap=getattr(match,'overlap',None)))
            if not keep:
                raise
            return estimate


if __name__=='__main__':
    with patch.object(ready,'Checked',Confirmed):
        raise SystemExit(ready.main())
