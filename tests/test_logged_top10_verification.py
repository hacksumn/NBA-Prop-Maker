"""Independent verification cannot use later quotes, ambiguous ties or saved results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip,hashlib,json
import unittest
import pandas as pd
from scripts.verify_logged_top10 import first_morning_inputs,grade_independently

class LoggedVerificationTests(unittest.TestCase):
    def rows(self):
        return pd.DataFrame([dict(player=f'P {i}',prop='AST',direction='UNDER',line=4.5,
            confidence=80-i,line_snapshot_ts='2026-11-25T13:30:00Z',commence_time='2026-11-26T01:00:00Z',
            result='LOSS') for i in range(12)])
    def retain(self,root,frame):
        raw=frame.to_csv(index=False).encode();digest=hashlib.sha256(raw).hexdigest()
        objects=root/'.retained_versions/objects';objects.mkdir(parents=True)
        (objects/(digest+'.gz')).write_bytes(gzip.compress(raw))
        records=root/'.retained_versions/records'/hashlib.sha256(b'output/candidates_latest.csv').hexdigest()
        records.mkdir(parents=True)
        (records/'source.json').write_text(json.dumps(dict(sha256=digest,preserved_at='2026-11-25T14:00:00Z')))
    def test_saved_result_is_ignored_and_future_quote_is_excluded(self):
        with TemporaryDirectory() as td:
            root=Path(td);rows=self.rows();rows.loc[0,'line_snapshot_ts']='2026-11-25T15:00:00Z'
            self.retain(root,rows);chosen=first_morning_inputs(root)
            self.assertEqual(chosen.player.tolist(),[f'P {i}' for i in range(1,11)])
            boxes=pd.DataFrame([dict(game_date='2026-11-25',player=f'P {i}',ast=3) for i in range(1,11)])
            graded=grade_independently(chosen,boxes,'2026-11-26')
            self.assertTrue(graded.result.eq('WIN').all())
            self.assertTrue(graded.pre_tip_verified.all())
    def test_ambiguous_tenth_place_is_not_resolved_with_outcomes(self):
        with TemporaryDirectory() as td:
            root=Path(td);rows=self.rows();rows['confidence']=80;self.retain(root,rows)
            with self.assertRaisesRegex(ValueError,'Ambiguous cutoff'):
                first_morning_inputs(root)
    def test_after_tip_source_cannot_verify_a_grade(self):
        rows=self.rows().head(1);rows['game_date']='2026-11-25'
        rows['snapshot_recorded_at']='2026-11-26T02:00:00Z'
        with self.assertRaisesRegex(ValueError,'at/after tip'):
            grade_independently(rows,pd.DataFrame([dict(game_date='2026-11-25',player='P 0',ast=3)]),'2026-11-26')

if __name__=='__main__':unittest.main()
