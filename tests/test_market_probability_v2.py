"""Causal history and inference anchoring for the isolated research candidate."""
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from scipy.special import logit

import market_probability_v2 as v2


class DistributionCandidateTests(unittest.TestCase):
    def test_same_day_and_future_boxes_cannot_change_earlier_features(self):
        boxes = pd.DataFrame([dict(player='Test', game_date=d.strftime('%Y-%m-%d'),
                                   mp=30, pts=i, trb=5, ast=4, stl=1, blk=1)
                              for i, d in enumerate(pd.date_range('2026-01-01', periods=20))])
        offers = pd.DataFrame([dict(player='Test', game_date='2026-01-18', feature_cutoff_date='2026-01-15',
                                    prop='pts', line=10.5, nv_over=.5)])
        before = v2.features(offers, boxes)
        boxes.loc[boxes.game_date.ge('2026-01-15'), ['mp', 'pts']] = 999
        pd.testing.assert_frame_equal(before, v2.features(offers, boxes))
        self.assertEqual(before.feature_history_through.iloc[0], '2026-01-14')

    def test_inference_supplies_market_offset_and_missing_history_falls_back(self):
        frame = pd.DataFrame({c: [0., 0.] for c in v2.FEATURES})
        frame['nv_over'] = [.4, .6]
        frame['feature_ready'] = [True, False]
        model = Mock()
        model.predict_proba.return_value = np.array([[.6, .4], [.2, .8]])
        np.testing.assert_allclose(v2.predict(model, frame), [.4, .6])
        np.testing.assert_allclose(model.predict_proba.call_args.kwargs['base_margin'], logit([.4, .6]))

    def test_tuning_dates_may_not_overlap_training(self):
        frame = pd.DataFrame({'game_date': pd.date_range('2026-01-01', periods=10).strftime('%Y-%m-%d'),
                              'over_hit': [0, 1]*5})
        with self.assertRaisesRegex(ValueError, 'strictly later'):
            v2.fit(frame, 'shallow', tune=frame)
