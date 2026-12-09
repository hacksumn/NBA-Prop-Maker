"""Daily cards use original saved confidence, never experiment selection or outcomes."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pandas as pd
import scripts.build_dashboard as dashboard
from top10_record import saved_daily_cards, select_top10

class Top10RecordTests(unittest.TestCase):
    def rows(self, count=12):
        return pd.DataFrame([dict(player=f'Player {i:02}', prop='AST', direction='UNDER',
            line=4.5, confidence=90-i, side_price=-110, side_decimal_odds=1+100/110,
            commence_time='2026-11-26T01:00:00Z', line_snapshot_ts='2026-11-25T13:30:00Z',
            result='LOSS' if i < 10 else 'WIN') for i in range(count)])

    def retain(self, root, frame, captured):
        raw=frame.to_csv(index=False).encode()
        digest=hashlib.sha256(raw).hexdigest()
        objects=root/'.retained_versions/objects';objects.mkdir(parents=True,exist_ok=True)
        (objects/(digest+'.gz')).write_bytes(gzip.compress(raw))
        relative='output/candidates_latest.csv'
        records=root/'.retained_versions/records'/hashlib.sha256(relative.encode()).hexdigest()
        records.mkdir(parents=True,exist_ok=True)
        (records/(digest+'.json')).write_text(json.dumps(dict(sha256=digest,preserved_at=captured)))

    def test_confidence_ranking_ignores_outcomes_deduplicates_and_excludes_started(self):
        rows=self.rows()
        duplicate=rows.iloc[[0]].copy();duplicate['confidence']=99
        started=rows.iloc[[11]].copy();started['player']='Started';started['confidence']=100
        started['commence_time']='2026-11-25T13:00:00Z'
        chosen=select_top10(pd.concat([rows,duplicate,started],ignore_index=True),'2026-11-25T14:00:00Z')
        self.assertEqual(len(chosen),10)
        self.assertEqual(chosen.player.tolist(),[f'Player {i:02}' for i in range(10)])
        self.assertEqual(chosen.result.tolist(),['LOSS']*10)

    def test_first_morning_snapshot_is_fixed_and_overnight_and_later_runs_are_excluded(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            early=self.rows();early['player']='Overnight '+early.player
            self.retain(root,early,'2026-11-25T10:00:00Z')
            self.retain(root,self.rows(),'2026-11-25T14:00:00Z')
            late=self.rows();late['player']='Later '+late.player
            self.retain(root,late,'2026-11-25T19:00:00Z')
            chosen=saved_daily_cards(root)
            self.assertEqual(chosen.player.tolist(),[f'Player {i:02}' for i in range(10)])
            self.assertEqual(chosen.confidence_rank.tolist(),list(range(1,11)))
            self.assertTrue(chosen.card_source_sha256.str.len().eq(64).all())

    def test_logged_confidence_cards_extend_record_without_source_writes(self):
        with TemporaryDirectory() as td:
            root=Path(td);(root/'output').mkdir();(root/'data').mkdir()
            pd.DataFrame([dict(game_date='2026-11-24',player='Original',prop='AST',direction='UNDER',
                line=4.5,result='WIN',side_price=-110)]).to_csv(root/'output/picks_history.csv',index=False)
            self.retain(root,self.rows(2),'2026-11-25T14:00:00Z')
            pd.DataFrame([dict(game_date='2026-11-25',player='Player 00',ast=3),
                          dict(game_date='2026-11-25',player='Player 01',ast=6)]).to_csv(root/'data/nba_data.csv',index=False)
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            paths=dashboard.Paths(root)
            published=dashboard.load_picks(paths)
            combined=dashboard.confidence_preview_history(paths,published)
            actual=dashboard.dashboard_pick_history(paths,published)
            actual_summary=dashboard.build_scope(actual,'season')['summary']
            self.assertEqual((actual_summary['w'],actual_summary['l']),(2,1))
            self.assertEqual(len(actual),3)
            summary=dashboard.build_scope(combined,'season')['summary']
            self.assertEqual((summary['w'],summary['l']),(2,1))
            self.assertEqual({str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()},before)
            self.assertEqual(combined.iloc[-2:].result.tolist(),['WIN','LOSS'])

if __name__=='__main__': unittest.main()
