"""Regression tests for the optional straight-passage action ranking."""
from contextlib import nullcontext, redirect_stderr
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.configuration import NAVIGATION_POLICY, load_config
from go2_gs_image_nav.experiments import improved
from go2_gs_image_nav.experiments.passage import alignment, passage_axis
from go2_gs_image_nav.gsnav import guide, live_sim
from go2_gs_image_nav.navigation_map import NavigationMap, MapConfig


class TestPassage(unittest.TestCase):
    def setUp(self):
        floor = np.ones((81, 81), dtype=bool)
        obstacles = np.zeros_like(floor)
        obstacles[36:45, :34] = True
        obstacles[36:45, 47:] = True
        self.grid = NavigationMap(floor, obstacles, [-2.025, -2.025],
                                  MapConfig(resolution_m=.05, robot_radius_m=.26, margin_m=.04))
        self.route = self.grid.world(np.array([[i, 40] for i in range(12,69)]))
        self.nav = SimpleNamespace(map=self.grid, route=self.route)

    def test_direction_tracks_route_order(self):
        for route, expected in ((self.route, [1., 0.]), (self.route[::-1], [-1., 0.])):
            center, tangent, normal = passage_axis(self.grid, route)
            np.testing.assert_allclose(center, [0., 0.], atol=1e-9)
            np.testing.assert_allclose(tangent, expected)
            self.assertAlmostEqual(tangent@normal, 0.)

    def test_endpoint_and_open_route(self):
        self.assertIsNone(passage_axis(self.grid, self.route[:29]))
        self.assertIsNone(passage_axis(self.grid, self.route[:12]))
        self.assertIsNone(passage_axis(self.grid, None))

    def test_does_not_change_open_space_or_leak(self):
        original = guide.rank_actions
        v = np.array([[.35, -.5], [.35, 0.], [.35, .5], [0., 0.]])
        def scores(fn, x, y):
            return fn(np.array([x, y, 0.]), np.array([x+.9, y]), v,
                      np.full(len(v), .25), horizon_s=.8, weight=8.)
        for mode in ('aim', 'steer'):
            log = []
            with alignment(self.nav, mode, log.append):
                for x,y in ((-1.7,0.), (.5,0.), (-.6,.8)):
                    np.testing.assert_array_equal(scores(guide.rank_actions,x,y), scores(original,x,y))
                for y in (.12, -.12):
                    p = scores(guide.rank_actions, -.6, y)
                    self.assertAlmostEqual(p.sum(), 1.)
                    self.assertTrue(np.all(p>0))
                    self.assertGreater(p[0] if y>0 else p[2], p[2] if y>0 else p[0])
                self.nav.route = self.route[:10]
                np.testing.assert_array_equal(scores(guide.rank_actions,-.6,.12),scores(original,-.6,.12))
                self.nav.route = self.route
            self.assertIs(guide.rank_actions,original)
            self.assertEqual(log[-1]['active'],2)

    def test_cli_alignment_can_run_without_improved(self):
        original = guide.rank_actions
        for mode, use_improved in ((None, False), ('steer', False), ('aim', False), ('steer', True)):
            with self.subTest(mode=mode, improved=use_improved):
                session = SimpleNamespace(navigator=self.nav)
                argv = ['--headless']
                if mode:
                    argv.extend(['--passage-align', mode])
                if use_improved:
                    argv.append('--improved')

                def run(current, args):
                    self.assertIs(current, session)
                    self.assertEqual(args.improved, use_improved)
                    if mode:
                        self.assertIsNot(guide.rank_actions, original)
                        self.assertTrue(current.window_title.endswith(f' - Passage {mode}'))
                    else:
                        self.assertIs(guide.rank_actions, original)
                    return 0

                with (patch.object(live_sim, 'Session', return_value=session) as create_session,
                      patch.object(live_sim, '_run', side_effect=run) as launch,
                      patch.object(improved, 'navigation', return_value=nullcontext()) as navigation):
                    self.assertEqual(live_sim.main(argv), 0)
                    launch.assert_called_once()
                    config = create_session.call_args.args[0]
                    self.assertEqual(config['local_policy']['checkpoint'], str(NAVIGATION_POLICY))
                    self.assertEqual(config['rates']['sensor_hz'], 5)
                    self.assertEqual(config['gsnav']['model']['context'], 4)
                    if use_improved:
                        navigation.assert_called_once_with(session, 'bundled')
                    else:
                        navigation.assert_not_called()
                self.assertIs(guide.rank_actions, original)

    def test_cli_rejects_archived_policy_selectors(self):
        for profile in ('5hz', '10hz'):
            with self.subTest(profile=profile), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit) as exit_info:
                    live_sim.main(['--improved', profile, '--headless'])
                self.assertEqual(exit_info.exception.code, 2)
                self.assertIn(profile, stderr.getvalue())

    def test_live_config_cannot_select_a_different_history(self):
        config = load_config()
        config['rates']['sensor_hz'] = 10
        config['gsnav']['model']['context'] = 7
        with (patch.object(live_sim, 'load_config', return_value=config),
              patch.object(live_sim, 'Session') as create_session,
              redirect_stderr(StringIO()) as stderr):
            with self.assertRaises(SystemExit) as exit_info:
                live_sim.main(['--headless'])
            self.assertEqual(exit_info.exception.code, 2)
            self.assertIn('bundled policy', stderr.getvalue())
            create_session.assert_not_called()
