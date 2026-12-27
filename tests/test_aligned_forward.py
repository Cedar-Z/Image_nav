"""Regression tests for the aligned-forward action gate and its CLI default."""
from contextlib import nullcontext, redirect_stderr
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.experiments import improved
from go2_gs_image_nav.gsnav import live_sim
from go2_gs_image_nav.gsnav import navigator as navigator_module

FRAME_RATE_EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments' / 'frame_rate'
if str(FRAME_RATE_EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(FRAME_RATE_EXPERIMENTS))
import action_guard as guard_module


class _ArrayTensor:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _FakeShield:
    safe_straight = True
    safe_turn = True
    instances = []

    def __init__(self, navigation, robot, options):
        self.options = options
        self.checks = []
        _FakeShield.instances.append(self)

    def feasible(self, xyyaw, velocities, measured_velocity=None, *, footprint=None, applied_command=None):
        rows = np.asarray(velocities)
        self.checks.append(rows.copy())
        straight = (rows[:, 0] > 0.) & (rows[:, 1] == 0.)
        return np.where(straight, self.safe_straight, self.safe_turn).astype(bool)

    def select(self, xyyaw, velocities, probabilities, measured_velocity=None, *, quantile=None,
               applied_command=None, forward_blocked=False):
        safe = self.feasible(xyyaw, velocities, measured_velocity, applied_command=applied_command)
        if forward_blocked:
            safe &= np.asarray(velocities)[:, 0] <= 0.
        if not safe.any():
            return np.zeros(2), dict(selected_token=None, feasible_actions=0, intervened=True)
        selected = int(np.argmax(np.where(safe, probabilities, -np.inf)))
        return np.asarray(velocities[selected], float), dict(selected_token=selected, intervened=False)


class _Navigator:
    def __init__(self):
        self.route_action_prior = dict(weight=8., horizon_s=.8)
        self.turn_continuity = 0.
        self.policy = SimpleNamespace(model=SimpleNamespace(action_codebook=_ArrayTensor([[0., .5], [1., 0.]])))
        self.frame = SimpleNamespace(frame_id=0)
        self.last_key = None
        self.last_command = np.zeros(2)
        self.tracker = SimpleNamespace(x=np.zeros(3))
        self.guide = SimpleNamespace(target=np.array([1., 0.]))
        self.map = object()
        self.probabilities = np.array([.9, .1])

    def reference(self):
        if self.last_key == self.frame.frame_id:
            return self.last_command.copy()
        velocities = self.policy.model.action_codebook.numpy() * np.array([.35, 1.])
        self.last_command = velocities[navigator_module.choose(self.probabilities)]
        self.last_key = self.frame.frame_id
        return self.last_command.copy()


class TestAlignedForward(unittest.TestCase):
    def setUp(self):
        _FakeShield.safe_straight = True
        _FakeShield.safe_turn = True
        _FakeShield.instances = []
        self.navigator = _Navigator()
        self.session = SimpleNamespace(navigator=self.navigator, command=np.zeros(2),
                                       step_index=0, stop=lambda: None)
        self.config = {'rates': {'control_hz': 30, 'sensor_hz': 5},
                       'robot': {'maximum_speed': .35, 'maximum_turn': 1.},
                       'gsnav': {'safety': {'margin_m': .06}}}
        self.events = []

    def run_guard(self, degrees=None, **options):
        if degrees is not None:
            self.config['gsnav']['aligned_forward_deg'] = degrees
        with patch.object(guard_module, 'ActionShield', _FakeShield):
            with guard_module.action_guard(self.session, self.config, self.events.append, **options):
                command = self.navigator.reference()
        return command, self.events[-1]

    def test_default_off_keeps_original_turn(self):
        command, summary = self.run_guard()
        np.testing.assert_allclose(command, [0., .5])
        self.assertEqual(summary['aligned_forward_attempts'], 0)
        self.assertEqual(summary['aligned_forward_issued'], 0)

    def test_aligned_safe_straight_replaces_turn_for_this_decision(self):
        command, summary = self.run_guard(20.)
        np.testing.assert_allclose(command, [.35, 0.])
        self.assertEqual(summary['aligned_forward_deg'], 20.)
        self.assertEqual(summary['aligned_forward_attempts'], 1)
        self.assertEqual(summary['aligned_forward_issued'], 1)
        self.assertEqual(summary['interventions'], 1)
        np.testing.assert_allclose(self.navigator.last_command, [.35, 0.])
        straight_check = _FakeShield.instances[-1].checks[0]
        np.testing.assert_allclose(straight_check, [[.35, 0.]])

    def test_outside_angle_keeps_original_turn(self):
        self.navigator.tracker.x = np.array([0., 0., np.deg2rad(30.)])
        command, summary = self.run_guard(20.)
        np.testing.assert_allclose(command, [0., .5])
        self.assertEqual(summary['aligned_forward_attempts'], 0)

    def test_angle_boundary_is_inclusive_with_wrapped_heading(self):
        self.navigator.tracker.x = np.array([0., 0., np.pi - .1])
        self.navigator.guide.target = np.array([-1., 0.])
        command, summary = self.run_guard(10.)
        np.testing.assert_allclose(command, [.35, 0.])
        self.assertEqual(summary['aligned_forward_issued'], 1)

    def test_already_proposed_straight_uses_normal_guard_only(self):
        self.navigator.probabilities = np.array([.1, .9])
        command, summary = self.run_guard(20.)
        np.testing.assert_allclose(command, [.35, 0.])
        self.assertEqual(summary['aligned_forward_attempts'], 0)
        self.assertEqual(len(_FakeShield.instances[-1].checks), 1)

    def test_blocked_straight_falls_back_to_original_selection(self):
        _FakeShield.safe_straight = False
        command, summary = self.run_guard(20.)
        np.testing.assert_allclose(command, [0., .5])
        self.assertEqual(summary['aligned_forward_attempts'], 1)
        self.assertEqual(summary['aligned_forward_issued'], 0)

    def test_depth_veto_prevents_attempt(self):
        _FakeShield.safe_straight = False
        with patch.object(guard_module, 'frontal_obstacle', return_value=True):
            command, summary = self.run_guard(20., depth_guard=True)
        np.testing.assert_allclose(command, [0., .5])
        self.assertEqual(summary['aligned_forward_attempts'], 0)

    def test_next_decision_rechecks_safety_and_does_not_start_forced_straight(self):
        self.config['gsnav']['aligned_forward_deg'] = 20.
        with patch.object(guard_module, 'ActionShield', _FakeShield):
            with guard_module.action_guard(self.session, self.config, self.events.append):
                first = self.navigator.reference()
                _FakeShield.safe_straight = False
                self.navigator.frame.frame_id = 1
                second = self.navigator.reference()
        np.testing.assert_allclose(first, [.35, 0.])
        np.testing.assert_allclose(second, [0., .5])
        self.assertEqual(self.events[-1]['aligned_forward_issued'], 1)

    def test_visual_recovery_hold_overrides_reference(self):
        with patch.object(guard_module, 'ActionShield', _FakeShield):
            with guard_module.action_guard(self.session, self.config, self.events.append):
                self.navigator.recovery_hold = True
                np.testing.assert_allclose(self.navigator.reference(), [0., 0.])
                self.navigator.recovery_hold = False
                np.testing.assert_allclose(self.navigator.reference(), [0., .5])

    def test_visual_recovery_hold_cancels_active_straight_fallback(self):
        _FakeShield.safe_straight = False
        _FakeShield.safe_turn = False
        self.navigator.follower = SimpleNamespace(completed=False)
        with patch.object(guard_module, 'ActionShield', _FakeShield):
            with guard_module.action_guard(self.session, self.config, self.events.append):
                np.testing.assert_allclose(self.navigator.reference(), [.35, 0.])
                self.assertTrue(any(e.get('event') == 'action_guard_straight_start' for e in self.events))
                self.navigator.recovery_hold = True
                np.testing.assert_allclose(self.navigator.reference(), [0., 0.])
                self.navigator.recovery_hold = False
                _FakeShield.safe_straight = True
                _FakeShield.safe_turn = True
                self.navigator.frame.frame_id = 1
                np.testing.assert_allclose(self.navigator.reference(), [0., .5])


class TestAlignedForwardCli(unittest.TestCase):
    def test_visual_reacquire_implies_improved_and_reaches_config(self):
        session = SimpleNamespace(navigator=SimpleNamespace(), window_title='')
        with (patch.object(live_sim, 'Session', return_value=session) as create_session,
              patch.object(live_sim, '_run', return_value=0),
              patch.object(improved, 'navigation', return_value=nullcontext()) as navigation):
            self.assertEqual(live_sim.main(['--headless', '--visual-reacquire']), 0)
            config = create_session.call_args.args[0]
            self.assertTrue(config['gsnav']['visual_reacquire'])
            navigation.assert_called_once_with(session, 'bundled')

    def test_visual_reacquire_fast_implies_improved_and_reaches_config(self):
        session = SimpleNamespace(navigator=SimpleNamespace(), window_title='')
        with (patch.object(live_sim, 'Session', return_value=session) as create_session,
              patch.object(live_sim, '_run', return_value=0),
              patch.object(improved, 'navigation', return_value=nullcontext()) as navigation):
            self.assertEqual(live_sim.main(['--headless', '--visual-reacquire-fast']), 0)
            config = create_session.call_args.args[0]
            self.assertTrue(config['gsnav']['visual_reacquire_fast'])
            self.assertEqual(config['gsnav']['reacquire_min_inliers'], 24)
            navigation.assert_called_once_with(session, 'bundled')

    def test_two_visual_reacquire_modes_cannot_be_combined(self):
        with redirect_stderr(StringIO()) as stderr:
            with patch.object(live_sim, 'Session') as create_session:
                with self.assertRaises(SystemExit) as exit_info:
                    live_sim.main(['--headless', '--visual-reacquire', '--visual-reacquire-fast'])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn('cannot be combined', stderr.getvalue())
        create_session.assert_not_called()

    def test_reacquire_quality_thresholds_reach_config(self):
        session = SimpleNamespace(navigator=SimpleNamespace(), window_title='')
        with (patch.object(live_sim, 'Session', return_value=session) as create_session,
              patch.object(live_sim, '_run', return_value=0),
              patch.object(improved, 'navigation', return_value=nullcontext())):
            self.assertEqual(live_sim.main(['--headless', '--visual-reacquire-fast',
                                            '--reacquire-min-inliers', '20',
                                            '--reacquire-max-reprojection-px', '1.2']), 0)
            config = create_session.call_args.args[0]
            self.assertEqual(config['gsnav']['reacquire_min_inliers'], 20)
            self.assertEqual(config['gsnav']['reacquire_max_reprojection_px'], 1.2)

    def test_reacquire_quality_thresholds_require_recovery_mode(self):
        with redirect_stderr(StringIO()) as stderr:
            with patch.object(live_sim, 'Session') as create_session:
                with self.assertRaises(SystemExit) as exit_info:
                    live_sim.main(['--headless', '--reacquire-min-inliers', '20'])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn('require --visual-reacquire', stderr.getvalue())
        create_session.assert_not_called()

    def test_angle_implies_improved_and_reaches_config(self):
        for argv, expected in ((['--aligned-forward'], 15.), (['--aligned-forward', '10'], 10.),
                               (['--aligned-forward', '20'], 20.)):
            with self.subTest(argv=argv):
                session = SimpleNamespace(navigator=SimpleNamespace(), window_title='', tick=lambda: None)
                def run(current, args):
                    self.assertIs(current, session)
                    self.assertTrue(args.improved)
                    self.assertEqual(args.aligned_forward, expected)
                    return 0
                with (patch.object(live_sim, 'Session', return_value=session) as create_session,
                      patch.object(live_sim, '_run', side_effect=run),
                      patch.object(improved, 'navigation', return_value=nullcontext()) as navigation):
                    self.assertEqual(live_sim.main(['--headless', *argv]), 0)
                    config = create_session.call_args.args[0]
                    self.assertEqual(config['gsnav']['aligned_forward_deg'], expected)
                    navigation.assert_called_once_with(session, 'bundled')

    def test_original_navigation_keeps_gate_disabled(self):
        session = SimpleNamespace(navigator=SimpleNamespace(), window_title='')
        with (patch.object(live_sim, 'Session', return_value=session) as create_session,
              patch.object(live_sim, '_run', return_value=0),
              patch.object(improved, 'navigation') as navigation):
            self.assertEqual(live_sim.main(['--headless']), 0)
            config = create_session.call_args.args[0]
            self.assertNotIn('aligned_forward_deg', config['gsnav'])
            navigation.assert_not_called()

    def test_improved_defaults_to_15_degrees(self):
        for argv in (['--improved'], ['--exit-fix', 'pair']):
            with self.subTest(argv=argv):
                session = SimpleNamespace(navigator=SimpleNamespace(), window_title='', tick=lambda: None)
                with (patch.object(live_sim, 'Session', return_value=session) as create_session,
                      patch.object(live_sim, '_run', return_value=0),
                      patch.object(improved, 'navigation', return_value=nullcontext()) as navigation):
                    self.assertEqual(live_sim.main(['--headless', *argv]), 0)
                    config = create_session.call_args.args[0]
                    self.assertEqual(config['gsnav']['aligned_forward_deg'], 15.)
                    navigation.assert_called_once_with(session, 'bundled')

    def test_no_aligned_forward_disables_the_improved_default(self):
        session = SimpleNamespace(navigator=SimpleNamespace(), window_title='')
        with (patch.object(live_sim, 'Session', return_value=session) as create_session,
              patch.object(live_sim, '_run', return_value=0),
              patch.object(improved, 'navigation', return_value=nullcontext()) as navigation):
            self.assertEqual(live_sim.main(['--headless', '--improved', '--no-aligned-forward']), 0)
            config = create_session.call_args.args[0]
            self.assertIsNone(config['gsnav']['aligned_forward_deg'])
            navigation.assert_called_once_with(session, 'bundled')

    def test_conflicting_forward_switches_are_rejected(self):
        with redirect_stderr(StringIO()) as stderr:
            with patch.object(live_sim, 'Session') as create_session:
                with self.assertRaises(SystemExit) as exit_info:
                    live_sim.main(['--headless', '--improved', '--aligned-forward', '10', '--no-aligned-forward'])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn('--no-aligned-forward', stderr.getvalue())
        create_session.assert_not_called()

    def test_invalid_angles_are_rejected_before_loading_scene(self):
        for value in ('0', '90', '-5', 'nan'):
            with self.subTest(value=value), redirect_stderr(StringIO()) as stderr:
                with patch.object(live_sim, 'Session') as create_session:
                    with self.assertRaises(SystemExit) as exit_info:
                        live_sim.main(['--headless', '--aligned-forward', value])
                self.assertEqual(exit_info.exception.code, 2)
                self.assertIn('--aligned-forward', stderr.getvalue())
                create_session.assert_not_called()


if __name__ == '__main__':
    unittest.main()
