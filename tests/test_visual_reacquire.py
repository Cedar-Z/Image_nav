"""Tests for repeated consensus-based visual reacquisition."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.geometry import pose

EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments' / 'frame_rate'
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))
import visual_relock as recovery


class _Estimate:
    def __init__(self, x, y=0., yaw=0., *, inliers=100, reference_view=2, reprojection=.5):
        self.T_navigation_camera = pose(x, y, yaw)
        self.inliers = inliers
        self.reference_view = reference_view
        self.reprojection_median_px = reprojection


class TestVisualReacquire(unittest.TestCase):
    def setUp(self):
        self.tracker = SimpleNamespace(T_base_camera=np.eye(4), x=np.zeros(3), P=np.eye(3),
                                       last_odometry=pose(0., 0., 0.), epoch='epoch')
        self.navigator = SimpleNamespace(tracker=self.tracker, reference=lambda: np.array([.35, 0.]),
                                         last_command=np.zeros(2))
        self.session = SimpleNamespace(apply_visual=None, visual_counts=dict(accepted=0, no_match=0, rejected=0),
                                       visual_issue=None, status='running', control_period=1. / 30., step_index=0,
                                       navigator=self.navigator)
        self.session.accept_base = False
        def base_apply(frame, estimate):
            if self.session.accept_base:
                self.session.visual_counts['accepted'] += 1
                self.session.visual_issue = None
                return True
            self.session.visual_counts['rejected'] += 1
            self.session.visual_issue = '位姿校正被拒绝'
            return False
        self.session.apply_visual = base_apply
        self.events = []
        self.reanchors = []

    def frame(self, step):
        return SimpleNamespace(timestamp=1000. + step * self.session.control_period,
                               frame_id=f'sim:1:{step}', odometry_epoch='epoch',
                               T_odometry_base=pose(0., 0., 0.))

    def reanchor(self, navigator, proposal, covariance):
        self.reanchors.append((np.asarray(proposal).copy(), tuple(covariance)))
        navigator.tracker.x = np.asarray(proposal).copy()
        navigator.tracker.P = np.diag(np.square(covariance))
        return True

    def rejected(self, step, x, *, quality=None):
        self.session.step_index = step
        kwargs = {} if quality is None else quality
        return self.session.apply_visual(self.frame(step), _Estimate(x, **kwargs))

    def context(self):
        return patch.object(recovery, '_reanchor', side_effect=self.reanchor)

    def test_two_consistent_rejections_hold_then_static_confirmation_relocks(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append):
            self.assertFalse(self.rejected(0, 0.5))
            self.assertFalse(self.rejected(6, 0.51))
            self.assertTrue(self.navigator.recovery_hold)
            np.testing.assert_allclose(self.navigator.reference(), [0., 0.])
            self.assertFalse(self.rejected(8, 0.5))
            self.assertFalse(self.reanchors)
            self.assertTrue(self.rejected(20, 0.505))
            self.assertFalse(self.navigator.recovery_hold)
        self.assertEqual(len(self.reanchors), 1)
        np.testing.assert_allclose(self.tracker.x[:2], [0.505, 0.], atol=5e-3)
        self.assertEqual(self.session.visual_counts, dict(accepted=1, no_match=0, rejected=3))
        self.assertIsNone(self.session.visual_issue)
        np.testing.assert_allclose(self.navigator.reference(), [.35, 0.])
        decisions = [event['decision'] for event in self.events]
        self.assertIn('hold_started', decisions)
        self.assertIn('waiting_to_settle', decisions)
        self.assertIn('reacquired', decisions)

    def test_large_shift_needs_four_confirmations(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append):
            self.rejected(0, 1.2)
            self.rejected(6, 1.21)
            self.assertTrue(self.navigator.recovery_hold)
            self.assertFalse(self.rejected(20, 1.2))
            self.assertEqual(len(self.reanchors), 0)
            self.assertTrue(self.navigator.recovery_hold)
            self.assertTrue(self.rejected(34, 1.205))
            self.assertFalse(self.navigator.recovery_hold)
        self.assertEqual(len(self.reanchors), 1)
        self.assertAlmostEqual(self.reanchors[0][0][0], 1.204, places=3)
        self.assertTrue(any(e.get('decision') == 'confirmation' and e.get('required') == 4
                            for e in self.events))

    def test_inconsistent_pair_resets_and_low_quality_breaks_candidate_sequence(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append):
            self.rejected(0, 1.0)
            self.rejected(6, 1.3)
            self.assertFalse(self.navigator.recovery_hold)
            self.assertFalse(self.rejected(20, 1.305))
            self.assertTrue(self.navigator.recovery_hold)
            self.session.status = 'paused'
            self.rejected(34, 1.31)
            self.session.status = 'running'
            self.rejected(40, 1.31, quality=dict(inliers=5))
            self.rejected(46, 1.31)
            self.assertFalse(self.navigator.recovery_hold)

    def test_normal_accept_disables_hold_and_clears_evidence(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append):
            self.rejected(0, 1.0)
            self.rejected(6, 1.01)
            self.assertTrue(self.navigator.recovery_hold)
            self.session.accept_base = True
            self.assertTrue(self.rejected(20, 1.0))
            self.assertFalse(self.navigator.recovery_hold)
            self.session.accept_base = False
            self.assertFalse(self.rejected(26, 1.02))
            self.assertFalse(self.navigator.recovery_hold)
            self.assertFalse(self.rejected(32, 1.025))
            self.assertTrue(self.navigator.recovery_hold)
        self.assertEqual(len(self.reanchors), 0)

    def test_reacquisition_can_happen_more_than_once(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append):
            self.rejected(0, 0.5)
            self.rejected(6, 0.51)
            self.rejected(20, 0.505)
            self.assertFalse(self.navigator.recovery_hold)
            self.rejected(26, 0.8)
            self.rejected(32, 0.81)
            self.assertTrue(self.navigator.recovery_hold)
            self.rejected(46, 0.805)
            self.assertFalse(self.navigator.recovery_hold)
        self.assertEqual(len(self.reanchors), 2)
        self.assertAlmostEqual(self.tracker.x[0], 0.805, places=3)

    def test_low_quality_rejection_does_not_start_hold(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append):
            self.rejected(0, 1.0, quality=dict(inliers=5))
            self.rejected(6, 1.01, quality=dict(reprojection=3.0))
            self.assertFalse(self.navigator.recovery_hold)
        self.assertEqual(self.reanchors, [])

    def test_immediate_mode_relocks_after_two_frames_without_holding(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append, immediate=True):
            self.assertFalse(self.rejected(0, .5))
            self.assertTrue(self.rejected(6, .51))
            self.assertFalse(self.navigator.recovery_hold)
            np.testing.assert_allclose(self.navigator.reference(), [.35, 0.])
        self.assertEqual(len(self.reanchors), 1)
        np.testing.assert_allclose(self.tracker.x[:2], [.505, 0.], atol=5e-3)
        self.assertEqual(self.session.visual_counts, dict(accepted=1, no_match=0, rejected=1))
        decisions = [event['decision'] for event in self.events]
        self.assertNotIn('hold_started', decisions)
        self.assertIn('immediate_attempt', decisions)
        self.assertTrue(any(e.get('decision') == 'reacquired' and e.get('mode') == 'immediate'
                            and e.get('evidence_count') == 2 for e in self.events))

    def test_immediate_mode_still_holds_for_large_shift(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append, immediate=True):
            self.assertFalse(self.rejected(0, 1.2))
            self.assertFalse(self.rejected(6, 1.21))
            self.assertTrue(self.navigator.recovery_hold)
            self.assertEqual(len(self.reanchors), 0)
            self.assertFalse(self.rejected(20, 1.2))
            self.assertTrue(self.navigator.recovery_hold)
            self.assertTrue(self.rejected(34, 1.205))
            self.assertFalse(self.navigator.recovery_hold)
        self.assertEqual(len(self.reanchors), 1)
        self.assertFalse(any(e.get('decision') == 'immediate_attempt' for e in self.events))

    def test_immediate_map_rejection_falls_back_to_holding(self):
        with patch.object(recovery, '_reanchor', side_effect=[False, False, True]) as reanchor:
            with recovery.visual_reacquire(self.session, {}, self.events.append, immediate=True):
                self.assertFalse(self.rejected(0, .5))
                self.assertFalse(self.rejected(6, .51))
                self.assertTrue(self.navigator.recovery_hold)
                self.assertFalse(self.rejected(20, .505))
                self.assertTrue(self.navigator.recovery_hold)
                self.assertFalse(self.rejected(34, .505))
                self.assertFalse(self.rejected(48, .505))
                self.assertTrue(self.rejected(62, .505))
                self.assertFalse(self.navigator.recovery_hold)
            self.assertEqual(reanchor.call_count, 3)
            self.assertTrue(any(e.get('decision') == 'immediate_reanchor_rejected' for e in self.events))

    def test_quality_thresholds_control_admission_without_changing_pose_estimates(self):
        with self.context(), recovery.visual_reacquire(self.session, {}, self.events.append, immediate=True):
            self.rejected(0, .5, quality=dict(inliers=25, reprojection=.8))
            self.rejected(6, .51, quality=dict(inliers=25, reprojection=.8))
            self.assertFalse(self.navigator.recovery_hold)
            self.assertEqual(self.reanchors, [])
        self.events.clear()
        config = {'gsnav': {'reacquire_min_inliers': 20, 'reacquire_max_reprojection_px': 1.0}}
        with self.context(), recovery.visual_reacquire(self.session, config, self.events.append, immediate=True):
            self.assertFalse(self.rejected(0, .5, quality=dict(inliers=25, reprojection=.8)))
            self.assertTrue(self.rejected(6, .51, quality=dict(inliers=25, reprojection=.8)))
            self.assertFalse(self.navigator.recovery_hold)
        self.assertEqual(len(self.reanchors), 1)
        self.assertTrue(all(e.get('min_inliers') == 20 and e.get('max_reprojection_px') == 1.0
                            for e in self.events))
        self.events.clear()
        with self.context(), recovery.visual_reacquire(self.session, config, self.events.append, immediate=True):
            self.rejected(0, 1.1, quality=dict(inliers=25, reprojection=1.1))
            self.rejected(6, 1.11, quality=dict(inliers=25, reprojection=1.1))
            self.assertEqual(len(self.reanchors), 1)


if __name__ == '__main__':
    unittest.main()
