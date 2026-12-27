"""Startup checks must preserve the original task and reject unsupported poses."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from go2_gs_image_nav.experiments import startup, start_ready, start_clearance, start_confirm
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.live_sim import Session


class Stand:
    def __init__(self, safe):
        self.safe = safe
        self.probes = []
        self.fallen = False
        self.start = np.array([2., 1., 0.])
        self.contact = not safe(0)

    def initialise(self, start):
        self.start = start.copy()
        self.probes.append(self.start)
        self.contact = not self.safe(round(np.rad2deg(start[2])))


class StartupTests(TestCase):
    def test_good_start_is_exact_noop(self):
        p = Stand(lambda angle: True)
        self.assertEqual(startup.clear_heading(p), 0)
        self.assertEqual(p.probes, [])

    def test_same_xy_and_deterministic_heading(self):
        p = Stand(lambda angle: angle>=35)
        for _ in range(2):
            p.initialise(p.start)
            self.assertEqual(startup.clear_heading(p), 40)
            self.assertFalse(p.contact)
            np.testing.assert_array_equal(p.start,[2.,1.,0.])
        for trial in p.probes:
            np.testing.assert_array_equal(trial[:2], [2.,1.])

    def test_disconnected_directions_and_negative_turn(self):
        p = Stand(lambda angle: angle in (5,15,25,-20,-25,-30))
        self.assertEqual(startup.clear_heading(p), -25)
        self.assertFalse(p.contact)

    def test_reject_unavoidable_contact_without_erasing_evidence(self):
        p = Stand(lambda angle: False)
        hook = startup.Startup(lambda event:None)
        hook.settle(p)
        self.assertTrue(hook.blocked and p.contact)
        np.testing.assert_array_equal(p.probes[-1],p.start)
        with self.assertRaisesRegex(ValueError,'起点'):
            Session.begin(NS(status='ready',plant=p,startup=hook))

    def test_fall_does_not_trigger_replacement(self):
        p = Stand(lambda angle: False)
        p.fallen = True
        hook = startup.Startup(lambda event:None)
        hook.settle(p)
        self.assertTrue(hook.blocked)
        self.assertEqual(p.probes, [])

    def test_only_retry_rejected_initial_matches(self):
        db = Mock()
        nav = NS(map=None,database=db)
        start = startup.Startup(lambda event:None)
        with patch.object(startup,'relocalize') as retry:
            self.assertIs(start.locate(nav,None),db.localize_frame.return_value)
            db.localize_frame.side_effect = ValueError('bad calibration')
            with self.assertRaisesRegex(ValueError,'calibration'):
                start.locate(nav,None)
            retry.assert_not_called()
            db.localize_frame.side_effect = ValueError('initial image association ambiguous across map locations')
            self.assertIs(start.locate(nav,None),retry.return_value)
            retry.return_value = None
            with self.assertRaisesRegex(ValueError,'ambiguous'):
                start.locate(nav,None)

    def test_sparse_depth_rejected_before_search(self):
        frame = NS(K=np.eye(3), valid=np.zeros((240,320),bool), depth_m=np.ones((240,320)))
        atlas = NS(renderer=None,mount=np.eye(4))
        events = []
        with patch.object(startup.goal_edge,'search') as lookup:
            self.assertIsNone(startup.relocalize(atlas,None,frame,events.append))
            lookup.assert_not_called()
        self.assertEqual(events[0]['decision'],'sparse_depth')

    def test_similar_scores_and_distant_poses_rejected(self):
        best=(.81,NS(body=pose(1.,1.,3.14)),None)
        close=(.84,NS(body=pose(1.01,1.,-3.14)),None)
        far=(.84,NS(body=pose(1.3,1.,3.14)),None)
        turn=(.88,NS(body=pose(1.,1.,2.8)),None)
        self.assertEqual(startup.choose([])[1],'no_verified_pose')
        self.assertIs(startup.choose([close,best])[0],best)
        self.assertEqual(startup.choose([best,far])[1],'ambiguous')
        self.assertEqual(startup.choose([turn,best])[1],'ambiguous')

    def test_coverage_excludes_invalid_and_nonfinite(self):
        frame = NS(valid=np.ones((100,100),bool), depth_m=np.ones((100,100)))
        frame.depth_m[:85] = np.nan
        self.assertTrue(start_ready.enough(frame))
        frame.valid[85] = False
        self.assertFalse(start_ready.enough(frame))

    def test_step_includes_endpoint_with_full_margin(self):
        shield = NS(footprint=object(),pose_clear=Mock(side_effect=lambda q,f: q[0]<.099))
        self.assertFalse(start_clearance.can_step(shield,np.zeros(3)))
        self.assertEqual(shield.pose_clear.call_count,5)
        self.assertIs(shield.pose_clear.call_args.args[1],shield.footprint)

    def test_no_safe_heading_restores_original(self):
        p = Stand(lambda angle: False)
        shield = NS(footprint=object(),pose_clear=Mock(return_value=False))
        self.assertIsNone(start_clearance.heading(p,shield))
        np.testing.assert_array_equal(p.probes[-1],p.start)
        self.assertTrue(p.contact)

    def test_confirmation_requires_color_and_depth(self):
        fit = NS(loss=1.8,support=.76)
        good = NS(supported=True,overlap=.90,photo=.04,depth=.04)
        self.assertTrue(start_confirm.corroborated(fit,good))
        self.assertFalse(start_confirm.corroborated(fit,None))
        for k,v in [('overlap',.8),('photo',.06),('depth',.06),('supported',False)]:
            self.assertFalse(start_confirm.corroborated(fit,NS(**{**vars(good),k:v})))
        self.assertFalse(start_confirm.corroborated(NS(loss=1.8,support=.70),good))
        self.assertFalse(start_confirm.corroborated(NS(loss=2.1,support=.90),good))

    def test_empty_depth_cannot_be_overridden(self):
        frame = NS(valid=np.zeros((240,320),bool), depth_m=np.ones((240,320)))
        for cls in [start_ready.Checked,start_confirm.Confirmed]:
            with self.assertRaisesRegex(ValueError,'Insufficient'):
                cls.locate(None,None,frame)
