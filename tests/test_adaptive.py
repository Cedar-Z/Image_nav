"""Opt-in passage parameter scheduling on both observation clocks."""
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.experiments import adaptive as ad, exit_fix
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.live_sim import main
from go2_gs_image_nav.tests import test_exit_fix as fixtures


AXIS = (np.zeros(2), np.array([1.,0.]), np.array([0.,1.]))


def session(hz):
    s = fixtures.ExitTest().session(hz)
    g = s.navigator.guide
    g.config = {'local_policy': {'lookahead_m': .9}}
    g.update = lambda *a: g.config['local_policy']['lookahead_m']
    return s


class AdaptiveTest(TestCase):
    def test_zone(self):
        for x,y,expected in [(-1.61,0,False),(-1.60,.7,True),(0,.71,False),
                             (.399,0,True),(.40,0,False)]:
            self.assertEqual(ad.short_zone(AXIS, [x,y]), expected)
        self.assertFalse(ad.short_zone(None, [0,0]))

    def test_limits(self):
        for scores,value in [([.01,.02],.19),([.02,.035],.175),([.05,.01],.16),
                             ([.15,.10],.16),([.01,np.nan],.19),([.05],.19)]:
            self.assertAlmostEqual(ad.reserve(scores),value)

    def test_transitions_and_reset(self):
        for near in (.5,.7):
            s = session(5)
            events = []
            g = s.navigator.guide
            old = g.update
            with (patch.object(ad,'passage_axis',return_value=AXIS),
                  ad.adaptive(s,near,events.append)):
                for x,want in [(-2,.9),(-1,near),(.1,near),(.4,.9),(.6,.9)]:
                    self.assertEqual(g.update([x,0],None),want)
                    self.assertEqual(g.config['local_policy']['lookahead_m'],.9)
                self.assertEqual([e['short'] for e in events],[True,False])
                s.epoch += 1
                s.navigator.route = None
                with patch.object(ad,'passage_axis',return_value=None):
                    self.assertEqual(g.update([0,0],None),.9)
            self.assertIs(g.update,old)

    def test_correction_tick_and_restore(self):
        for hz in (5,10):
            for braking in (True,False):
                s = session(hz)
                nav = s.navigator
                events = []
                match = NS(camera=pose(.56,0.,0.),photo=.03,depth=.035,score=.05)
                with (patch.object(ad,'passage_axis',return_value=AXIS),
                      patch.object(exit_fix,'passage_axis',return_value=AXIS),
                      patch.object(exit_fix,'local_fit',return_value=match),
                      ad.adaptive(s,.7,events.append,braking=braking)):
                    for i in range(0,7,s.sensor_interval):
                        s.step_index = i
                        nav.frame = fixtures.observation(i//3,.50)[0]
                        s.tick()
                        self.assertEqual(nav.stopping_radius,.22)
                    self.assertEqual(nav.follower.completed,not braking)
                    self.assertEqual(sum(e['event']=='adaptive_radius' for e in events),int(braking))
                    if braking:
                        nav.tracker.x[0]=.58
                        s.step_index=7
                        s.tick()
                        self.assertTrue(nav.follower.completed)
                        self.assertEqual(nav.stopping_radius,.22)

    def test_incompatible_options(self):
        for args in (['--adaptive-brake'], ['--adaptive-near','.7','--lookahead-m','.7'],
                     ['--adaptive-near','.7','--exit-fix','settle'],
                     ['--adaptive-near','.5','--passage-align','aim']):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code,2)
