"""All ESPN injury aliases reach canonical consumers without losing statuses."""
import contextlib
from datetime import datetime
import io
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import injury_feed as feed
import nba_props as nba
from team_codes import ESPN_TEAM_ABBR_ALIASES


class InjuryTeamCodeTests(unittest.TestCase):
    def test_espn_aliases_reach_the_expected_team_and_normalizer_is_idempotent(self):
        raw = {alias: {'out': ['absent star']} for alias in ESPN_TEAM_ABBR_ALIASES}
        normalized = feed.normalize_injury_teams(raw)
        self.assertEqual(set(normalized), set(ESPN_TEAM_ABBR_ALIASES.values()))
        self.assertEqual(normalized, feed.normalize_injury_teams(normalized))
        self.assertEqual(set(raw), set(ESPN_TEAM_ABBR_ALIASES))

    def test_same_team_alias_collision_preserves_statuses_and_official_precedence(self):
        normalized = feed.normalize_injury_teams({
            'GS': {'out': ['player a'], 'status_map': {'player a': {'bucket': 'out', 'source': 'espn'}}},
            'GSW': {'available': ['player a'], 'questionable': ['player b'], 'status_map': {
                'player a': {'bucket': 'available', 'source': 'nba_official'},
                'player b': {'bucket': 'questionable', 'source': 'nba_official'}}},
        })
        self.assertEqual(normalized['GSW']['available'], ['player a'])
        self.assertEqual(normalized['GSW']['questionable'], ['player b'])
        self.assertEqual(normalized['GSW']['out'], [])

    def test_each_alias_enables_existing_usage_formula_for_active_teammates(self):
        for alias, team in ESPN_TEAM_ABBR_ALIASES.items():
            with self.subTest(alias=alias), contextlib.redirect_stdout(io.StringIO()):
                latest = pd.DataFrame([
                    {'player': 'Absent Star', 'team': team, 'game_date': '2026-11-20',
                     'mp_l10': 36, 'pts_l10': 30, 'ast_l10': 8, 'usg_pct': .3},
                    {'player': 'Active Guard', 'team': team, 'game_date': '2026-11-20',
                     'mp_l10': 32, 'pts_l10': 20, 'ast_l10': 6, 'usg_pct': .2},
                ])
                pred = pd.DataFrame([{'player': 'Active Guard', 'team': team,
                                      'pts_pred': 20., 'ast_pred': 6., 'trb_pred': 4.}])
                before = nba.apply_injury_adjustments(pred, {alias: {'out': ['absent star']}}, latest)
                after = nba.apply_injury_adjustments(pred, feed.normalize_injury_teams({alias: {'out': ['absent star']}}), latest)
                self.assertFalse(before.injury_adj.iloc[0])
                self.assertTrue(after.injury_adj.iloc[0])
                self.assertGreater(after.pts_pred.iloc[0], before.pts_pred.iloc[0])
                self.assertEqual(after.teammates_out.iloc[0], 'Absent Star')

    def test_missing_official_parser_is_reported_and_active_season_url_is_correct(self):
        with patch.dict('sys.modules', {'bs4': None}), contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertEqual(feed.fetch_official_nba_injury_data(), {})
        self.assertIn('parser dependency', log.getvalue())
        self.assertIn('2026-27', feed._official_report_page_url(datetime(2026, 11, 22)))
        self.assertIn('2025-26', feed._official_report_page_url(datetime(2026, 5, 22)))

    def test_live_espn_fetch_normalizes_at_ingestion(self):
        response = Mock(status_code=200)
        response.json.return_value = {'injuries': [{'abbreviation': 'GS', 'injuries': [
            {'status': 'Out', 'athlete': {'displayName': 'Absent Star', 'team': {'abbreviation': 'GS'}}}]}]}
        with patch.object(feed.requests, 'get', return_value=response):
            injuries = feed._fetch_espn_injury_data()
        self.assertEqual(set(injuries), {'GSW'})
        self.assertEqual(injuries['GSW']['out'], ['absent star'])


if __name__ == '__main__':
    unittest.main()
