"""Tests for post-passage RGB-D verification. No simulator truth is provided."""
import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.experiments import exit_fix, exit_goal
from go2_gs_image_nav.gsnav import guide
from go2_gs_image_nav.navigator import PoseTracker


def observation(idx, x, *, yaw=0., epoch='run', shift=0.):
    frame=NS(frame_id=str(idx),odometry_epoch=epoch,timestamp=1000.+idx/10,
             T_odometry_base=pose(x,0.,0.))
    return frame, NS(camera=pose(x+shift,0.,yaw),photo=.01,depth=.01,score=.02)


class ExitTest(unittest.TestCase):
    def test_goal_retry_needs_both_signals(self):
        for sigma,photo in ((.1,.03),(.4,.01),(.1,.01)):
            primary=NS(position_sigma_m=sigma,photometric_mae=photo)
            self.assertIs(exit_goal.retry(None,None,None,None,primary,None),primary)
        self.assertTrue(exit_goal.uncertain(NS(position_sigma_m=.40,photometric_mae=.03)))

    def test_no_better_goal_keeps_original(self):
        initial=NS(position_sigma_m=.3,photometric_mae=.03,T_navigation_camera=pose(0,0,0))
        atlas=NS(mount=np.eye(4),config={'camera':{'body_height_m':.31}})
        grid=NS(is_free=lambda _:False)
        events=[]
        result=exit_goal.retry(atlas,grid,np.zeros((72,96,3),dtype=np.uint8),np.eye(3),initial,events.append)
        self.assertIs(result,initial)
        self.assertFalse(events[-1]['accepted'])

    def test_motion_and_angle_wrap(self):
        a=observation(0,0.)
        b=observation(2,.07)
        np.testing.assert_allclose(exit_fix.agree(a,b,np.eye(4)),[.07,0.,0.],atol=1e-9)
        a=observation(1,0.,yaw=math.pi-.01)
        b=observation(3,0.,yaw=-math.pi+.01)
        self.assertGreater(abs(exit_fix.agree(a,b,np.eye(4))[2]),3.1)

    def test_pair_validation(self):
        a=observation(0,0.)
        for b in [a,observation(2,0.,epoch='next'),observation(10,0.),observation(2,0.,shift=.10),
                  observation(2,0.,yaw=.11),observation(2,0.,shift=math.nan)]:
            self.assertIsNone(exit_fix.agree(a,b,np.eye(4)))

    def test_turn_before_short_drive(self):
        v=np.array([[.35,0.],[0.,1.],[0.,-1.]])
        for angle,want in ((0.,0),(1.2,1),(-1.5,2)):
            p=exit_fix.terminal_rank(v,np.array([.8,.1,.1]),angle)
            self.assertTrue(np.all(p>0))
            self.assertAlmostEqual(p.sum(),1.)
            self.assertEqual(p.argmax(),want)

    def session(self,hz):
        tracker=PoseTracker(np.eye(4))
        tracker.x=np.array([.50,0.,0.])
        tracker.P=np.eye(3)*.0001
        tracker.epoch='run'
        tracker.last_odometry=pose(.50,0.,0.)
        grid=NS(cells=lambda x: np.array([0,0]),in_bounds=lambda x: True,
                obstacles=np.zeros((1,1),bool),floor=np.ones((1,1),bool))
        nav=NS(route=object(),map=grid,goal=NS(navigation_position_xy=np.array([.73,0.])),
               tracker=tracker,stopping_radius=.22,guide=NS(reset=lambda:None),
               follower=NS(completed=False),frame=None,reference=lambda:np.array([.35,0.]))
        s=NS(navigator=nav,scene=NS(renderer=None),step_index=0,epoch=1,control_period=1./30.,
             sensor_interval=30//hz,pending='old')
        s.apply_visual=lambda f,m:tracker.correct(m,f.T_odometry_base,f.odometry_epoch)
        s.tick=lambda:nav.reference()
        return s

    def test_propagation_and_checked_update(self):
        for hz in (5,10):
            for mode,end in [('pair',6),('settle',18)]:
                s=self.session(hz)
                nav=s.navigator
                log=[]
                axis=(np.zeros(2),np.array([1.,0.]),np.array([0.,1.]))
                rank=guide.rank_actions
                original=s.tick
                with (patch.object(exit_fix,'passage_axis',return_value=axis),
                      patch.object(exit_fix,'local_fit',side_effect=lambda f,*a: NS(camera=pose(.56,0.,0.),photo=.01,
                                                                                depth=.01,score=.02)),
                      exit_fix.post_passage(s,mode,log.append)):
                    for i in range(0,end+1,s.sensor_interval):
                        s.step_index=i
                        nav.frame=observation(i//3,.50)[0]
                        s.tick()
                        self.assertEqual(nav.stopping_radius,.22)
                        self.assertEqual(nav.follower.completed,i==end)
                self.assertIs(s.tick,original)
                self.assertIs(guide.rank_actions,rank)
                self.assertIsNone(s.pending)
                self.assertEqual(log[-1]['decision'],'corrected')
                self.assertLess(log[-1]['after_cm'],19)

    def test_rejected_observation_restores_covariance(self):
        s=self.session(5)
        tracker=s.navigator.tracker
        before=tracker.P.copy()
        state=exit_fix._Exit(s,'pair',lambda event:None)
        with patch.object(exit_fix,'passage_axis',return_value=None):
            state.reset()
        s.apply_visual=lambda *a:False
        for idx,expected in ((0,'pending'),(2,'rejected')):
            frame,match=observation(idx,.50)
            s.navigator.frame=frame
            with patch.object(exit_fix,'local_fit',return_value=match):
                self.assertEqual(state.update(idx/10),expected)
        np.testing.assert_array_equal(tracker.P,before)
        self.assertEqual(s.pending,'old')

    def test_no_passage_or_not_yet_exited(self):
        for axis in [None,(np.array([.5,0.]),np.array([1.,0.]),np.array([0.,1.]))]:
            s=self.session(5)
            with (patch.object(exit_fix,'passage_axis',return_value=axis),
                  patch.object(exit_fix,'local_fit') as fit,exit_fix.post_passage(s,'settle',lambda event:None)):
                np.testing.assert_array_equal(s.tick(),[.35,0.])
                fit.assert_not_called()
                self.assertFalse(s.navigator.follower.completed)
