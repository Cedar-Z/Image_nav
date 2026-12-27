"""Behavioral tests of the optional depth verification on a differentiable test scene."""
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.experiments import reliable_pose as rp
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.live_sim import main


class Scene:
    def render(self, body, K, width, height):
        x,y,yaw = rp.fx.planar(body)
        z=np.ones((height,width))*2.
        z[:height//3]+=x
        z[height//3:2*height//3]+=y
        z[2*height//3:]+=yaw
        return NS(alpha=np.ones_like(z),depth_m=z)


def frame():
    depth=np.full((48,64),2.)
    return NS(K=np.eye(3), T_odometry_base=pose(0.,0.,0.), frame_id='test',
              valid=np.ones_like(depth,bool),depth_m=depth)


def match(camera):
    return NS(camera=camera,photo=.01,depth=.01,score=.015,supported=True,overlap=1.)


class TestDepthCheck(unittest.TestCase):
    def test_converges_on_geometric_depth(self):
        check=rp.DepthCheck(frame(),Scene(),np.eye(4))
        initial=check.score(pose(.07,-.06,.04))
        proposed=check.refine(initial)
        self.assertLess(proposed.loss,initial.loss)
        self.assertLess(np.linalg.norm(rp.fx.planar(proposed.body)),.001)
        self.assertTrue(1<check.calls<=29)
        self.assertEqual(rp.verdict(initial,proposed),'verified')

    def test_sparse_depth_never_renders(self):
        f=frame()
        f.valid[:]=False
        f.depth_m[0]=np.nan
        result,info=rp.verify('audit',f,None,np.eye(4),np.eye(4),match(np.eye(4)))
        self.assertIsNone(result)
        self.assertEqual(info['decision'],'sparse')

    def test_unsupported_pixels_count_as_missing(self):
        class Missing(Scene):
            def render(self,*args):
                view=super().render(*args)
                view.alpha[:30]=0.
                view.depth_m[-1]=np.nan
                return view
        result,info=rp.verify('audit',frame(),Missing(),np.eye(4),np.eye(4),match(np.eye(4)))
        self.assertIsNone(result)
        self.assertLess(info['support'],.40)
        self.assertEqual(info['decision'],'weak_depth')

    def test_displacement_and_gain(self):
        def fit(d,loss):
            return rp.DepthFit(pose(d,0.,0.),None,loss,.91)
        self.assertEqual(rp.verdict(fit(0.,1.),fit(.301,.3)),'out_of_range')
        self.assertEqual(rp.verdict(fit(0.,1.),fit(.1,.95)),'no_gain')
        self.assertEqual(rp.verdict(fit(0.,1.),fit(.03,1.2)),'no_gain')
        self.assertEqual(rp.verdict(fit(0.,1.),fit(.01,np.nan)),'weak_depth')

    def test_audit_refuses_and_refine_recovers(self):
        params=(frame(),Scene(),np.eye(4),pose(.03,-.04,.01),match(pose(.18,.02,.01)))
        self.assertIsNone(rp.verify('audit',*params)[0])
        with patch.object(rp.fx,'_aligner',return_value=match):
            result,info=rp.verify('refine',*params)
            self.assertEqual(info['decision'],'verified')
            self.assertTrue(info['refined'])
            self.assertLess(np.linalg.norm(rp.fx.planar(result.camera)),.001)
        with patch.object(rp.fx,'_aligner',return_value=None):
            self.assertEqual(rp.verify('refine',*params)[1]['decision'],'rgbd_conflict')

    def test_no_initial_match_and_restore(self):
        events=[]
        with patch.object(rp.fx,'local_fit',return_value=None) as original:
            with rp.verification('refine',events.append):
                self.assertIsNone(rp.fx.local_fit(frame(),None,None,None))
            self.assertIs(rp.fx.local_fit,original)
        self.assertEqual(events,[])
        with self.assertRaises(ValueError),rp.verification('other',events.append):
            pass

    def test_closed_loop_options(self):
        for key,value in [('--passage-align','aim'),('--exit-fix','settle')]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(['--pose-check','refine',key,value])
            self.assertEqual(error.exception.code,2)
