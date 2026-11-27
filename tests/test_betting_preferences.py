"""User staking preference and paper-slip accounting, without invented actual bets."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from scripts import build_dashboard as bd


PREFERENCES = {'strategy': 'every_qualifying_single_plus_one_all_picks_parlay',
               'unit_dollars': 100, 'single_stake_dollars': 100,
               'all_picks_parlay_min_dollars': 50, 'all_picks_parlay_max_dollars': 60,
               'daily_stake_cap_dollars': None}


class BettingPreferenceTests(unittest.TestCase):
    def plan(self, root, n, preferences=None):
        (root/'output').mkdir(exist_ok=True)
        (root/'output/betting_preferences.json').write_text(json.dumps(preferences or PREFERENCES), encoding='utf-8')
        # Isolate preference arithmetic from the separately tested release gate.
        with patch('two_sided.operating_status', return_value={'mode':'live'}):
            return bd.build_user_betting_plan(bd.Paths(root), {'n': n})

    def test_seven_singles_and_one_parlay_are_not_multiple_legacy_slips(self):
        with TemporaryDirectory() as tmp:
            out = self.plan(Path(tmp), 7)
        self.assertEqual((out['singles_total'], out['parlays']), (700, 1))
        self.assertEqual((out['total_min'], out['total_max']), (750, 760))
        self.assertIsNone(out['daily_cap'])
        self.assertFalse(out['actual_bets_recorded'])
        self.assertIsNone(out['parlay_price'])
        self.assertIsNone(out['parlay_payout'])

    def test_zero_and_one_leg_cards_do_not_invent_a_parlay(self):
        with TemporaryDirectory() as tmp:
            for n in [0, 1]:
                with self.subTest(n=n):
                    out = self.plan(Path(tmp), n)
                    self.assertEqual(out['parlays'], 0)
                    self.assertEqual(out['total_max'], n * 100)

    def test_unknown_preferences_do_not_assume_a_stake(self):
        with TemporaryDirectory() as tmp:
            with patch('two_sided.operating_status', return_value={'mode':'live'}):
                self.assertEqual(bd.build_user_betting_plan(bd.Paths(Path(tmp)), {'n': 7}), {'configured': False})
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                self.plan(Path(tmp), 7, {**PREFERENCES, 'single_stake_dollars': float('nan')})

    def test_same_suggested_legs_in_different_order_are_counted_once(self):
        first = {'game_date': '2026-11-22', 'slip_type': '2-pick FanDuel Parlay', 'wager': 20,
                 'actual_payout': 40, 'potential_payout': 40, 'result': 'WIN',
                 'Pick_1_Player': 'A', 'Pick_1_Prop': 'AST', 'Pick_1_Dir': 'UNDER', 'Pick_1_Line': 4.5,
                 'Pick_2_Player': 'B', 'Pick_2_Prop': 'AST', 'Pick_2_Dir': 'UNDER', 'Pick_2_Line': 3.5}
        second = {**first, 'slip_type': '2-pick FanDuel UNDER Parlay'}
        for suffix in ['Player', 'Prop', 'Dir', 'Line']:
            second['Pick_1_'+suffix], second['Pick_2_'+suffix] = first['Pick_2_'+suffix], first['Pick_1_'+suffix]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'output').mkdir()
            path = root/'output/betslips_history.csv'
            pd.DataFrame([first, second]).to_csv(path, index=False)
            original = path.read_bytes()
            result = bd.build_slips(bd.Paths(root))
            self.assertEqual(path.read_bytes(), original)
        self.assertEqual(result['raw']['n'], 2)
        self.assertEqual(result['unique']['n'], 1)
        self.assertEqual(result['unique']['net'], 20)
        self.assertEqual(result['duplicates'], 1)
        self.assertFalse(result['actual_pnl_available'])
        self.assertEqual(result['accounting_basis'], 'suggested_slips_not_actual_bets')


if __name__ == '__main__':
    unittest.main()
