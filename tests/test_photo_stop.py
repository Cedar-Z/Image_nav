"""Check terminal decisions with no simulator truth available to the navigator."""
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np

from go2_gs_image_nav.experiments import photo_stop as ps, photo_radius
from go2_gs_image_nav.gsnav.live_sim import Session, main


def fake(photo=.31, plan=.16, hz=5):
    goal=NS(image_position_xy=np.array([photo,0.]),navigation_position_xy=np.array([plan,0.]))
    nav=NS(goal=goal,tracker=NS(x=np.zeros(3)),follower=NS(completed=False),
           stopping_radius=.22,route=None,map=None)
    checks=[]
    def guarded():
        if ps.ranges(nav)[0]<=nav.stopping_radius:
            nav.follower.completed=True
            return np.zeros(2)
        checks.append(nav.goal.navigation_position_xy.copy())
        return np.array([.35,0.])
    nav.reference=guarded
    return NS(epoch=1,navigator=nav,step_index=0,sensor_interval=30//hz,
              control_period=1./30,tick=lambda:nav.reference(),checks=checks)


class PhotoTests(TestCase):
    def test_defer_then_brake_without_replanning(self):
        for hz in (5,10):
            for mode in ('check','aim'):
                s=fake(hz=hz)
                events=[]
                nav=s.navigator
                original=s.tick
                with ps.photo_stop(s,mode,events.append):
                    np.testing.assert_array_equal(s.tick(),[.35,0.])
                    self.assertFalse(nav.follower.completed)
                    self.assertEqual(nav.stopping_radius,.22)
                    np.testing.assert_array_equal(s.checks[0],[.16,0.])
                    s.step_index=s.sensor_interval
                    nav.tracker.x[0]=.13
                    np.testing.assert_array_equal(s.tick(),np.zeros(2))
                    self.assertTrue(nav.follower.completed)
                self.assertIs(original,s.tick)
                self.assertEqual([e['decision'] for e in events],['defer','brake'])

    def test_identical_points_keep_original_behavior(self):
        s=fake(.21,.21)
        events=[]
        with ps.photo_stop(s,'check',events.append):
            s.tick()
            self.assertTrue(s.navigator.follower.completed)
            self.assertFalse(s.checks)
        self.assertFalse(events)

    def test_zero_plan_distance_cannot_trigger_false_arrival(self):
        s=fake(.32,0.)
        with ps.photo_stop(s,'check',lambda e:None):
            s.tick()
            self.assertFalse(s.navigator.follower.completed)
            self.assertEqual(s.navigator.stopping_radius,.22)
            self.assertEqual(len(s.checks),1)

    def test_nominal_boundary_and_restoration(self):
        for d,brake in ((.219,True),(.22,True),(.22001,False)):
            s=fake(d,.1)
            with photo_radius.nominal(s,lambda e:None):
                s.tick()
                self.assertEqual(s.navigator.follower.completed,brake)
            self.assertEqual(ps.PHOTO_RADIUS,.19)
            self.assertEqual(s.navigator.stopping_radius,.22)

    def test_epoch_and_rejected_action(self):
        s=fake()
        original=s.navigator.reference
        def checked():
            if s.navigator.stopping_radius<0:
                return np.zeros(2)
            return original()
        s.navigator.reference=checked
        with ps.photo_stop(s,'aim',lambda e:None):
            np.testing.assert_array_equal(s.tick(),[0.,0.])
            self.assertFalse(s.navigator.follower.completed)
            s.epoch+=1
            s.navigator.goal=NS(image_position_xy=np.array([.17,0.]),navigation_position_xy=np.array([.29,0.]))
            np.testing.assert_array_equal(s.tick(),[.35,0.])
            self.assertFalse(s.navigator.follower.completed)

    def test_cleanup_on_exception(self):
        s=fake()
        rank=ps.fx.guide.rank_actions
        original=s.navigator.reference
        def broken():
            if s.navigator.stopping_radius<0:
                raise RuntimeError('simulation stopped')
            return original()
        s.navigator.reference=broken
        with self.assertRaises(RuntimeError),photo_radius.nominal(s,lambda e:None):
            s.tick()
        self.assertEqual(ps.PHOTO_RADIUS,.19)
        self.assertEqual(s.navigator.stopping_radius,.22)
        self.assertIs(ps.fx.guide.rank_actions,rank)
        self.assertIs(s.navigator.reference,broken)

    def test_reporting_with_and_without_marker(self):
        s=fake()
        s.photo_stop_mode='check'
        s.goal_marker=None
        self.assertEqual(Session.goal_distances.fget(s),(.31,None))
        s.goal_marker=np.array([.32,0.])
        s.plant=NS(xyyaw=np.zeros(3))
        self.assertEqual(Session.goal_distances.fget(s),(.31,.32))
        s.photo_stop_mode=None
        self.assertEqual(Session.goal_distances.fget(s),(.16,.32))

    def test_reject_conflicting_modes(self):
        for flag,value in [('--exit-fix','settle'),('--passage-align','aim'),('--adaptive-near','.7')]:
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit) as error:
                main(['--photo-stop','check',flag,value])
            self.assertEqual(error.exception.code,2)
