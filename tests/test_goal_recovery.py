"""Failure-only photo lookup and conservative rejection checks."""
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from go2_gs_image_nav.experiments import goal_recovery as gr
from go2_gs_image_nav.experiments import goal_edge
from go2_gs_image_nav.gsnav.live_sim import main


class RecoveryTests(TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(50).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        self.atlas = NS(config={'camera':dict(width=64, height=48)}, mount=np.eye(4),
                        renderer=NS(render=Mock(return_value=NS(rgb=self.rgb))))
        self.grid = NS(is_free=Mock(return_value=True))
        self.events = []
        self.K = np.eye(3)

    def result(self, score=.009, offset=0.):
        camera = np.eye(4)
        camera[0,3] = offset
        return NS(T_navigation_camera=camera, photometric_mae=score, position_sigma_m=.1)

    def recover(self, locate):
        return gr.recover(locate, self.atlas, self.grid, self.rgb, self.K, self.events.append)

    def verify(self, *matches):
        return gr.verify(self.atlas, self.grid, self.rgb, self.K, matches)

    def test_unchanged_when_already_accepted(self):
        previous = self.result()
        previous.position_sigma_m = 1.
        with patch.object(gr, 'search') as search:
            self.assertIs(self.recover(Mock(return_value=previous)), previous)
            search.assert_not_called()
        self.assertEqual(self.events, [])

    def test_unrelated_error_propagates(self):
        with patch.object(gr, 'search') as search:
            with self.assertRaisesRegex(ValueError, 'intrinsics'):
                self.recover(Mock(side_effect=ValueError('bad intrinsics')))
            search.assert_not_called()

    def test_recover_raw_and_verified(self):
        best = self.result()
        for callback in (Mock(return_value=NS(position_sigma_m=1.01)),
                         Mock(side_effect=ValueError(gr.AMBIGUOUS)),
                         Mock(side_effect=ValueError(gr.RESIDUAL+' 0.1'))):
            with patch.object(gr, 'search', return_value=([best], 42, 8)):
                self.assertIs(self.recover(callback), best)
                self.assertEqual(self.events[-1]['decision'], 'accepted')
        np.testing.assert_array_equal(self.K, np.eye(3))

    def test_no_match_preserves_original_failure(self):
        with patch.object(gr, 'search', return_value=([], 3, 0)):
            with self.assertRaisesRegex(ValueError, gr.AMBIGUOUS):
                self.recover(Mock(side_effect=ValueError(gr.AMBIGUOUS)))
        self.assertEqual(self.events[0]['decision'], 'no_fit')

    def test_reject_ambiguous_but_allow_near_duplicates(self):
        self.assertEqual(self.verify(self.result(), self.result(.011, 2.))[1], 'competing_location')
        self.assertTrue(self.verify(self.result(), self.result(.011, .05))[0])

    def test_reject_unreachable_and_bad_residuals(self):
        for score in (.018, .1, float('nan')):
            self.assertFalse(self.verify(self.result(score))[0])
        self.grid.is_free.return_value = False
        self.assertFalse(self.verify(self.result())[0])
        self.atlas.renderer.render.assert_not_called()

    def test_reject_flat_or_inconsistent_details(self):
        self.atlas.renderer.render.return_value = NS(rgb=np.flip(self.rgb, 1).copy())
        self.assertEqual(self.verify(self.result())[1], 'detail_mismatch')
        self.rgb.fill(40)
        self.assertEqual(self.verify(self.result())[1], 'flat_image')

    def test_smooth_image_requires_distinct_competitor_and_large_margin(self):
        with patch.object(gr.np, 'corrcoef', return_value=np.array([[1., .4],[.4, 1.]])):
            self.assertFalse(self.verify(self.result(.003))[0])
            self.assertFalse(self.verify(self.result(.003), self.result(.010, .3))[0])
            self.assertTrue(self.verify(self.result(.003), self.result(.014, .3))[0])

    def test_incompatible_cli_modes(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            main(['--verify-goal', '--recover-goal'])
        self.assertEqual(error.exception.code, 2)

    def test_boundary_search_only_for_empty_fit(self):
        locate = Mock(side_effect=ValueError(gr.AMBIGUOUS))
        with patch.object(gr, 'search', return_value=([], 3, 1)), \
                patch.object(goal_edge, 'search', return_value=[self.result()]):
            found = goal_edge.recover(locate,self.atlas,self.grid,self.rgb,self.K,self.events.append)
        self.assertEqual(found.photometric_mae, .009)
        self.assertEqual([e['decision'] for e in self.events], ['no_fit','accepted'])

    def test_boundary_search_never_overrides_conflicting_positions(self):
        locate = Mock(side_effect=ValueError(gr.AMBIGUOUS))
        with patch.object(gr, 'search', return_value=([self.result(),self.result(.010,.6)], 5, 2)), \
                patch.object(goal_edge, 'search') as search:
            with self.assertRaisesRegex(ValueError, gr.AMBIGUOUS):
                goal_edge.recover(locate,self.atlas,self.grid,self.rgb,self.K,self.events.append)
            search.assert_not_called()
