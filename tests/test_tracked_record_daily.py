"""Daily results persist, advance after final boxes, and cannot silently appear fresh."""
import gzip,hashlib,json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pandas as pd
from scripts.update_tracked_record import refresh,print_record_report
from tracked_record import record_health

class FreshnessTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([dict(game_date='2026-12-02',result='WIN',era='season')])
    def test_off_day_does_not_require_a_new_graded_date(self):
        h=record_health(self.frame(),['2026-12-02'],'2026-12-04T09:00:00-06:00',
                        {'updated_at':'2026-12-04T08:00:00-06:00','state':'ok'})
        self.assertEqual(h['state'],'ok');self.assertEqual(h['last_graded_slate'],'2026-12-02')
    def test_completed_games_without_a_logged_card_are_visible(self):
        h=record_health(self.frame(),['2026-12-02','2026-12-03'],'2026-12-04T09:00:00-06:00')
        self.assertEqual(h['state'],'warning');self.assertIn('Missing logged card',h['warnings'][0])
    def test_pending_prior_picks_are_not_silently_counted_as_losses_or_dnp(self):
        frame=self.frame();frame['result']=float('nan')
        h=record_health(frame,['2026-12-01'],'2026-12-03T09:00:00-06:00')
        self.assertEqual(h['overdue_dates'],['2026-12-02']);self.assertEqual(h['totals']['pending'],1)
        self.assertEqual(h['totals']['dnp'],0)
    def test_fresh_build_cannot_hide_an_old_or_failed_results_update(self):
        h=record_health(self.frame(),['2026-12-02'],'2026-12-04T11:00:00-06:00',
                        {'updated_at':'2026-12-03T08:00:00-06:00','state':'error','error':'feed unavailable'})
        self.assertEqual(h['state'],'warning')
        self.assertTrue(any('missed today' in w for w in h['warnings']))
        self.assertTrue(any('feed unavailable' in w for w in h['warnings']))
    def test_saved_data_failure_stays_visible_when_page_build_is_fresh(self):
        h=record_health(self.frame(),['2026-12-02'],'2026-12-03T11:00:00-06:00',
                        {'updated_at':'2026-12-03T10:00:00-06:00','state':'warning',
                         'warnings':['Daily data refresh reported a failure; results may be incomplete']})
        self.assertEqual(h['state'],'warning')
        self.assertTrue(any('incomplete' in w for w in h['warnings']))
    def test_bad_status_timestamp_warns_instead_of_crashing_dashboard(self):
        h=record_health(self.frame(),['2026-12-02'],'2026-12-03T11:00:00-06:00',{'updated_at':'bad'})
        self.assertEqual(h['state'],'warning')

class DailyPersistenceTests(unittest.TestCase):
    def test_next_morning_records_yesterdays_results_without_new_predictions(self):
        with TemporaryDirectory() as td:
            root=Path(td);(root/'output').mkdir();(root/'data').mkdir()
            history=root/'output/picks_history.csv'
            pd.DataFrame([dict(game_date='2026-11-24',player='Old',prop='AST',direction='UNDER',
                line=4.5,result='WIN',side_price=-110)]).to_csv(history,index=False)
            before=history.read_bytes()
            pool=pd.DataFrame([dict(player=f'P {i}',prop='AST',direction='UNDER',line=4.5,confidence=80-i,
                side_price=-110,side_decimal_odds=1+100/110,line_snapshot_ts='2026-11-25T13:30:00Z',
                commence_time='2026-11-26T01:00:00Z') for i in range(12)])
            raw=pool.to_csv(index=False).encode();sha=hashlib.sha256(raw).hexdigest()
            objects=root/'.retained_versions/objects';objects.mkdir(parents=True)
            original_blob=gzip.compress(raw)
            (objects/(sha+'.gz')).write_bytes(original_blob)
            records=root/'.retained_versions/records'/hashlib.sha256(b'output/candidates_latest.csv').hexdigest()
            records.mkdir(parents=True)
            (records/'source.json').write_text(json.dumps({'sha256':sha,'preserved_at':'2026-11-25T14:00:00Z'}))
            boxes=root/'data/nba_data.csv'
            pd.DataFrame([dict(game_date='2026-11-24',player='Old',ast=3)]).to_csv(boxes,index=False)
            first=refresh(root,'2026-11-25T09:00:00-06:00')
            self.assertEqual(first['totals']['pending'],10)
            pd.DataFrame([dict(game_date='2026-11-25',player=f'P {i}',ast=3) for i in range(12)]).to_csv(boxes,index=False)
            second=refresh(root,'2026-11-26T08:00:00-06:00')
            self.assertEqual(second['totals'],dict(w=11,l=0,dnp=0,pending=0))
            self.assertEqual(second['last_graded_slate'],'2026-11-25')
            self.assertEqual(second['state'],'ok')
            saved=pd.read_csv(root/'output/tracked_picks_history.csv')
            self.assertEqual(saved.result.eq('WIN').sum(),11)
            self.assertEqual(len(list((root/'output/record_runs').glob('*.json'))),2)
            self.assertEqual(history.read_bytes(),before)
            self.assertEqual((objects/(sha+'.gz')).read_bytes(),original_blob)
    def test_console_shows_tracked_card_and_grades_not_betting_export_count(self):
        import io
        ledger=pd.DataFrame([
            dict(game_date='2026-12-03',player='Yesterday',prop='AST',direction='UNDER',line=4.5,confidence=70,confidence_rank=1,result='WIN'),
            dict(game_date='2026-12-04',player='Today A',prop='AST',direction='UNDER',line=4.5,confidence=75,confidence_rank=1,result=''),
            dict(game_date='2026-12-04',player='Today B',prop='BLK',direction='UNDER',line=1.5,confidence=72,confidence_rank=2,result='')])
        out=io.StringIO()
        print_record_report({'checked_at':'2026-12-04T08:00:00-06:00','last_graded_slate':'2026-12-03',
                             'totals':dict(w=1,l=0,pending=2)},ledger,out)
        self.assertIn('Dashboard card 2026-12-04: 2 tracked confidence picks',out.getvalue())
        self.assertIn('Today A | AST UNDER 4.5 | confidence 75.0%',out.getvalue())
        self.assertIn('2026-12-03: 1W/0L',out.getvalue())
        self.assertLess(out.getvalue().index('Today A'),out.getvalue().index('Today B'))
        self.assertIn('filtered betting export is separate',out.getvalue())

    def test_daily_pipeline_saves_results_after_predict(self):
        text=(Path(__file__).resolve().parents[1]/'run_daily.py').read_text(encoding='utf-8')
        self.assertLess(text.index('        step9_generate_picks(args, errors)'),text.index('["scripts/update_tracked_record.py"]'))

if __name__=='__main__':unittest.main()
