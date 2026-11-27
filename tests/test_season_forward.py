"""Season forward record on the Models tab: panel/live stitching, filters and the live pick rule."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_dashboard as b  # noqa: E402


def panel_row(date, prop, p, nv, over_hit, line=20.5, dec=1.909091):
    return {"game_date": date, "prop": prop, "production_cal": p, "nv_over": nv,
            "dec_over": dec, "dec_under": dec, "over_hit": over_hit, "line": line}


def live_row(date, prop, p, nv, result, line=20.5, direction="UNDER", dec=1.909091):
    return {"game_date": date, "prop": prop.upper(), "production_cal": p, "nv_over": nv, "dec_over": dec,
            "dec_under": dec, "result": result, "line": line, "direction": direction}


class SeasonForwardTests(unittest.TestCase):
    def build(self, panel, live=None, picks=None):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "output" / "model_improvement_20261124").mkdir(parents=True)
        pd.DataFrame(panel).to_csv(root / "output" / b.FORWARD_PANEL, index=False)
        if live is not None:
            pd.DataFrame(live).to_csv(root / "output" / b.SHADOW_MODEL_HISTORY, index=False)
        if picks is not None:
            pd.DataFrame(picks).to_csv(root / "output" / "picks_history.csv", index=False)
        return b._season_forward(b.Paths(root))

    def test_rule_filters_and_stitching(self):
        panel = [
            panel_row("2026-11-01", "pra", .45, .50, 0),   # UNDER p .55: EV +5%, gap 5 pts -> pick, wins
            panel_row("2026-11-01", "pra", .45, .50, 1),   # pick, loses
            panel_row("2026-11-01", "pra", .35, .50, 0),   # gap 15 pts -> excluded by cap
            panel_row("2026-11-01", "pra", .49, .50, 0),   # EV < 1% -> not a pick
            panel_row("2026-11-01", "pra", .45, .50, 0, line=20.0),  # whole-number line dropped entirely
            panel_row("2026-10-01", "pra", .45, .50, 0),   # before the season start: dropped
        ]
        live = [
            live_row("2026-11-01", "pra", .45, .50, "WIN"),  # on/before panel end: ignored (panel covers it)
            live_row("2026-11-02", "pra", .45, .50, "WIN"),  # after panel end: used, under won
            live_row("2026-11-02", "pra", .45, .50, "DNP"),  # ungraded: dropped
        ]
        out = self.build(panel, live)
        self.assertEqual((out["panel_end"], out["offers"], out["live_offers"]), ("2026-11-01", 5, 1))
        r = out["rows"][0]
        self.assertEqual((r["prop"], r["under_n"], r["over_n"]), ("PRA", 3, 0))
        self.assertAlmostEqual(r["under_hit"], 2 / 3)
        self.assertAlmostEqual(r["under_roi"], (2 * 0.909091 - 1) / 3, places=5)
        self.assertEqual(r["under_ci"], [None, None])   # too few dates for an interval

    def test_published_record_uses_priced_settled_season_picks(self):
        picks = [{"game_date": "2026-11-01", "prop": "AST", "direction": "UNDER", "result": "WIN", "side_decimal_odds": 2.0},
                 {"game_date": "2026-11-01", "prop": "AST", "direction": "UNDER", "result": "LOSS", "side_decimal_odds": 1.9},
                 {"game_date": "2026-11-01", "prop": "AST", "direction": "UNDER", "result": "WIN", "side_decimal_odds": ""},
                 {"game_date": "2026-04-01", "prop": "AST", "direction": "UNDER", "result": "WIN", "side_decimal_odds": 2.0}]
        out = self.build([panel_row("2026-11-01", "ast", .45, .50, 0)], picks=picks)
        r = out["rows"][0]
        self.assertEqual(r["pub_n"], 2)
        self.assertAlmostEqual(r["pub_roi"], 0.0)

    def test_live_log_missing_columns_fails_loudly(self):
        with self.assertRaises(ValueError):
            self.build([panel_row("2026-11-01", "pra", .45, .5, 0)], live=[{"game_date": "2026-11-02"}])


if __name__ == "__main__":
    unittest.main()
