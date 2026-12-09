"""Independent archive membership and grading checks detect record corruption."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pandas as pd
from scripts.audit_published_record import audit

class PublishedRecordAuditTests(unittest.TestCase):
    def fixture(self,root):
        out=root/'output';out.mkdir();(root/'data').mkdir()
        row=dict(game_date='2026-11-24',player='Player A',prop='AST',direction='UNDER',
                 line=4.5,result='WIN',published_at='2026-11-24 08:00:00',commence_time='2026-11-25T01:00:00Z')
        pd.DataFrame([row]).to_csv(out/'picks_history.csv',index=False)
        archive=out/'archive/2026-11-24';archive.mkdir(parents=True)
        pd.DataFrame([row]).to_csv(archive/'picks_2026-11-24_080000.csv',index=False)
        pd.DataFrame([dict(game_date='2026-11-24',player='Player A',ast=3)]).to_csv(root/'data/nba_data.csv',index=False)

    def test_exact_membership_and_independent_outcome_with_no_source_writes(self):
        with TemporaryDirectory() as td:
            root=Path(td);self.fixture(root)
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            result=audit(root)
            self.assertEqual(result['record']['w'],1)
            self.assertEqual(result['grading_conflicts'],[])
            self.assertEqual(result['missing_archive_keys'],0)
            self.assertEqual(result['timing_counts'],{'pre-tip':1})
            self.assertEqual({str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()},before)

    def test_changed_grade_and_missing_archive_are_detected(self):
        with TemporaryDirectory() as td:
            root=Path(td);self.fixture(root)
            path=root/'output/picks_history.csv'
            rows=pd.read_csv(path);rows['result']='LOSS';rows.to_csv(path,index=False)
            (root/'output/archive/2026-11-24/picks_2026-11-24_080000.csv').unlink()
            result=audit(root)
            self.assertEqual(result['missing_archive_keys'],1)
            self.assertEqual(result['grading_conflicts'][0]['checked_result'],'WIN')

    def test_empty_later_exports_are_not_new_published_cards(self):
        with TemporaryDirectory() as td:
            root=Path(td);self.fixture(root)
            later=root/'output/archive/2026-11-25';later.mkdir()
            pd.DataFrame(columns=['player','prop','direction','line']).to_csv(later/'picks_2026-11-25.csv',index=False)
            result=audit(root)
            self.assertEqual(result['last_published_slate'],'2026-11-24')
            self.assertEqual(result['post_last_published_exports'][0]['rows'],0)

if __name__=='__main__':unittest.main()
