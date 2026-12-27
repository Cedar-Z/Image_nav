"""Doorway experiment invariants, without GPU or window initialization."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.experiments.door_map import apply_margin
from go2_gs_image_nav.gsnav import live_sim
from go2_gs_image_nav.gsnav.guide import VisualGuide
from go2_gs_image_nav.navigation_map import NavigationMap, MapConfig


class DoorStudyTest(unittest.TestCase):
    def setUp(self):
        floor = np.ones((24, 24), dtype=bool)
        obstacles = np.zeros_like(floor)
        obstacles[:, 0] = True
        cfg = MapConfig(resolution_m=.05, robot_radius_m=.12, margin_m=.04)
        self.scene = NavigationMap(floor, obstacles, np.zeros(2), cfg)
        nav = SimpleNamespace(config={}, map=self.scene, guide=VisualGuide(self.scene, {}))
        self.session = SimpleNamespace(scene=SimpleNamespace(map=self.scene), navigator=nav, status='ready')

    def test_margin_only_changes_planning(self):
        original = self.scene.free.copy()
        reduced = apply_margin(self.session, .02)
        self.assertGreater(reduced.free.sum(), original.sum())
        self.assertIs(self.session.scene.map, self.scene)
        np.testing.assert_array_equal(self.scene.free, original)
        np.testing.assert_array_equal(reduced.obstacles, self.scene.obstacles)
        self.assertFalse(np.shares_memory(reduced.obstacles, self.scene.obstacles))
        self.assertEqual(reduced.config.robot_radius_m, self.scene.config.robot_radius_m)
        self.assertIs(self.session.navigator.guide.map, reduced)
        restored = apply_margin(self.session, .04)
        np.testing.assert_array_equal(restored.free, original)
        self.session.navigator.config = {'local_policy': {'lookahead_m': .7}}
        self.assertIs(apply_margin(self.session, .04), restored)
        self.assertIs(self.session.navigator.guide.config, self.session.navigator.config)

    def test_no_in_flight_changes(self):
        for status in ('running', 'braking', 'paused'):
            self.session.status = status
            with self.assertRaises(ValueError):
                apply_margin(self.session, .03)
        self.session.status = 'ready'
        with self.assertRaises(ValueError):
            apply_margin(self.session, 0.)

    def test_launcher_keeps_default_and_rejects_out_of_range(self):
        with (patch.object(live_sim, 'Session') as session,
              patch.object(live_sim, '_run', return_value=0),
              redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            for options, expected in [([], .9), (['--lookahead-m', '0.7'], .7), ([], .9)]:
                self.assertEqual(live_sim.main(['--headless', *options]), 0)
                self.assertEqual(session.call_args.args[0]['local_policy']['lookahead_m'], expected)
            for value in ('0', '2', 'nan'):
                with self.assertRaises(SystemExit) as error:
                    live_sim.main(['--headless', '--lookahead-m', value])
                self.assertEqual(error.exception.code, 2)
            self.assertEqual(session.call_count, 3)

    def test_headless_lookahead_label_and_timeout(self):
        args = SimpleNamespace(lookahead_m=.7, headless=True, improved=None)
        session = SimpleNamespace(status='running', step_index=1350, control_period=1/30,
                                  goal_distances=(.5, .5), visual_counts={},
                                  plant=SimpleNamespace(contact=False, fallen=False),
                                  begin=lambda: None)
        def finish(status, reason):
            session.status, session.reason = status, reason
        session.finish = finish
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
            self.assertEqual(live_sim._run(session, args), 1)
        self.assertIn('Lookahead 0.7 m', err.getvalue())
        self.assertEqual(session.reason, 'simulation_time_limit')
