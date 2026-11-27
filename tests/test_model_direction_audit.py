"""Direction comparisons must apply identical executable-price rules."""
import unittest

import pandas as pd

from scripts.audit_model_directions import side_results


class DirectionAuditTests(unittest.TestCase):
    def test_complementing_outcomes_probabilities_and_prices_swaps_sides(self):
        frame = pd.DataFrame({'p': [.7, .3, .52], 'dec_over': [2., 1.8, 1.91],
                              'dec_under': [1.8, 2., 1.91], 'over_hit': [1, 1, 0]})
        original = side_results(frame, 'p')
        swapped = frame.assign(p=1-frame.p, dec_over=frame.dec_under,
                               dec_under=frame.dec_over, over_hit=1-frame.over_hit)
        reverse = side_results(swapped, 'p')
        self.assertEqual(original['OVER'], reverse['UNDER'])
        self.assertEqual(original['UNDER'], reverse['OVER'])

    def test_invalid_or_ungraded_rows_never_become_bets(self):
        frame = pd.DataFrame({'p': [.8, .2, float('nan'), 1.2],
                              'dec_over': [2, 2, 2, 2], 'dec_under': [2, 2, 2, 2],
                              'over_hit': [None, 2, 1, 0]})
        result = side_results(frame, 'p')
        self.assertEqual(result['comparable_rows'], 0)
        self.assertEqual(result['OVER']['picks'], 0)
        self.assertEqual(result['UNDER']['picks'], 0)

    def test_market_at_negative_margin_has_no_invented_edge(self):
        frame = pd.DataFrame({'p': [.5], 'dec_over': [1.91], 'dec_under': [1.91], 'over_hit': [1]})
        result = side_results(frame, 'p')
        self.assertEqual(result['OVER']['picks'] + result['UNDER']['picks'], 0)
