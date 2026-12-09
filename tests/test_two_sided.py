"""Selection symmetry, availability, causality, research isolation and release controls."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import market_probability_v3 as v3
import two_sided as ts
from scripts import build_dashboard as dashboard
from scripts.review_two_sided import review


def offers(**changes):
    values = dict(player='Test',player_norm='test',game_date='2026-11-25',prop='pts',line=20.5,source='odds_api_fanduel',
                  over_price=150.,under_price=-170.,dec_over=2.5,dec_under=1+100/170,
                  nv_over=.39,anchored_over=.45,availability_reason='',
                  snapshot_ts='2026-11-25T14:00:00Z',commence_time='2026-11-26T01:00:00Z')
    return pd.DataFrame([{**values,**changes}])


class TwoSidedTests(unittest.TestCase):
    def test_positive_ev_over_below_fifty_percent_is_eligible(self):
        sides = ts.evaluate_sides(offers())
        selected = sides[sides.selected]
        self.assertEqual(selected.direction.tolist(), ['OVER'])
        self.assertAlmostEqual(selected.ev_per_unit.iloc[0], .125)

    def test_complementing_prices_and_probabilities_swaps_selection(self):
        original = offers()
        reversed_frame = original.assign(anchored_over=1-original.anchored_over,nv_over=1-original.nv_over,
            over_price=original.under_price,under_price=original.over_price,
            dec_over=original.dec_under,dec_under=original.dec_over)
        first, second = ts.evaluate_sides(original),ts.evaluate_sides(reversed_frame)
        self.assertEqual(first[first.selected].direction.tolist(),['OVER'])
        self.assertEqual(second[second.selected].direction.tolist(),['UNDER'])
        self.assertAlmostEqual(first[first.selected].ev_per_unit.iloc[0],second[second.selected].ev_per_unit.iloc[0])

    def test_all_eight_props_can_select_either_direction(self):
        for prop in ts.market.PROPS:
            with self.subTest(prop=prop):
                self.assertEqual(ts.evaluate_sides(offers(prop=prop)).query('selected').direction.tolist(),['OVER'])
                under = offers(prop=prop,anchored_over=.55,nv_over=.61,
                               over_price=-170.,under_price=150.,dec_over=1+100/170,dec_under=2.5)
                self.assertEqual(ts.evaluate_sides(under).query('selected').direction.tolist(),['UNDER'])

    def test_exact_gap_boundary_and_favorite_limit_apply_both_directions(self):
        for probability,expected in [(.49, True),(.4901, False)]:
            sides = ts.evaluate_sides(offers(anchored_over=probability))
            self.assertEqual(bool(sides.query('direction == "OVER"').eligible.iloc[0]),expected)
        sides = ts.evaluate_sides(offers(over_price=-201,dec_over=1+100/201,anchored_over=.7,nv_over=.65))
        self.assertFalse(sides.eligible.any())

    def test_uncertain_availability_blocks_both_sides(self):
        predictions = pd.DataFrame([{'player':'Test','team':'BOS'}])
        frame = offers()
        reasons = ts.availability(frame,predictions,{'BOS':{'not_yet_submitted':True}})
        self.assertIn('pending',reasons.iloc[0])
        frame['availability_reason'] = reasons
        self.assertFalse(ts.evaluate_sides(frame).eligible.any())
        self.assertIn('missing',ts.availability(frame,predictions,{})[0])

    def test_out_status_cannot_be_overridden_by_probable(self):
        predictions = pd.DataFrame([{'player':'Test','team':'BOS'}])
        reason = ts.availability(offers(),predictions,{'BOS':{'out':['Test'],'probable':['Test']}})
        self.assertTrue(reason.iloc[0])

    def test_timing_and_duplicate_main_offers(self):
        now = pd.Timestamp('2026-11-25T15:00:00Z')
        frame = pd.concat([offers(), offers(snapshot_ts='2026-11-25T14:30:00Z'),
            offers(player='Stale',snapshot_ts='2026-11-23T14:00:00Z'),
            offers(player='Future',snapshot_ts='2026-11-25T16:00:00Z'),
            offers(player='WrongBook',source='prizepicks'),
            offers(player='IntegerLine',line=20),
            offers(player='Started',commence_time='2026-11-25T14:00:00Z')])
        valid = ts.prepare_offers(frame,'2026-11-25',now)
        self.assertEqual(valid.player.tolist(),['Test'])
        self.assertEqual(valid.snapshot_ts.iloc[0],'2026-11-25T14:30:00Z')

    def test_no_edge_means_empty_selection_without_filling(self):
        sides = ts.evaluate_sides(offers(anchored_over=.5,nv_over=.5,dec_over=1.91,dec_under=1.91,
                                        over_price=-110,under_price=-110))
        self.assertFalse(sides.selected.any())

    def test_default_research_suppresses_stakes_without_erasing_preferences(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'output').mkdir()
            prefs = root/'output/betting_preferences.json'
            prefs.write_text('{"single_stake_dollars":100}')
            before = prefs.read_bytes()
            plan = dashboard.build_user_betting_plan(dashboard.Paths(root),{'n':7})
            self.assertEqual(plan['total_max'],0)
            self.assertTrue(plan['suppressed'])
            self.assertEqual(prefs.read_bytes(),before)
            (root/'output/selection_mode.json').write_text('{"mode":"live"}')
            self.assertEqual(ts.operating_status(root/'output')['mode'],'research')

    def test_public_writer_cannot_publish_legacy_picks_in_research_mode(self):
        import nba_props as nba
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            pick = pd.DataFrame([dict(player='Test',team='BOS',opponent='NYK',prop='PTS',
                direction='OVER',line=20.5,prediction=22.,edge=1.5,confidence=60.)])
            predictions = pd.DataFrame([{'player':'Test'}])
            with patch.dict(nba.CONFIG,{'output_dir':output,'output_archive_dir':output/'archive'}), patch('builtins.print'):
                nba.save_picks(pick,predictions,'2026-11-25')
            self.assertEqual(len(pd.read_csv(output/'legacy_research_latest.csv')),1)
            self.assertEqual(len(pd.read_csv(output/'picks_latest.csv')),0)
            self.assertFalse((output/'picks_history.csv').exists())

    def test_dashboard_reports_selected_paper_returns_not_all_counterfactuals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); output = root/'output'; output.mkdir()
            frame = pd.DataFrame([dict(model_sha256='abc',runtime_sha256='runtime',direction=d,result='WIN',selected=s,
                profit_units=p,model_side_prob=.6,game_date='2026-11-25',player='Test',prop='PTS',
                line=20.5,side_price=100,ev_per_unit=.2,rejection_reason='')
                for d,s,p in [('OVER',True,1.),('UNDER',False,100.)]])
            frame.to_csv(output/'two_sided_history.csv',index=False)
            result = dashboard.build_two_sided_research(dashboard.Paths(root))
            sides = {s['direction']:s for s in result['versions'][0]['sides']}
            self.assertEqual(sides['OVER']['units'],1.)
            self.assertEqual(sides['UNDER']['units'],0.)

    def test_paper_daily_record_excludes_smoke_unselected_and_dnp_from_roi(self):
        frame = pd.DataFrame([
            dict(game_date=day,selected=selected,result=result,profit_units=profit,prospective_start='2026-11-25')
            for day,selected,result,profit in [('2026-11-24',True,'WIN','99'),
                ('2026-11-25',True,'WIN','.5'),('2026-11-25',True,'LOSS','-1'),
                ('2026-11-25',True,'DNP',''),('2026-11-25',False,'WIN','100'),
                ('2026-11-27',True,'','')]])
        record = dashboard.paper_record(frame)
        self.assertEqual([d['date'] for d in record['daily']],['2026-11-25','2026-11-27'])
        total = record['totals']
        self.assertEqual((total['w'],total['l'],total['dnp'],total['pending']),(1,1,1,1))
        self.assertAlmostEqual(total['units'],-.5)
        self.assertAlmostEqual(total['roi'],-.25)

    def test_live_requires_exact_model_and_runtime_with_passed_release(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp); artifact = b'{"prospective_start":"2026-11-25"}'
            (output/'two_sided_model.json').write_bytes(artifact)
            digest = hashlib.sha256(artifact).hexdigest()
            (output/'selection_mode.json').write_text(json.dumps({'mode':'live','model_sha256':digest}))
            report = dict(schema_version=1,model_sha256=digest,runtime_sha256=ts.runtime_sha256(),passed=True,
                prospective_dates=30,qualified_binary=300,log_loss_difference_95=[-.02,-.001],roi_95=[.01,.1])
            (output/'two_sided_release.json').write_text(json.dumps(report))
            self.assertEqual(ts.operating_status(output)['mode'],'live')
            (output/'two_sided_model.json').write_bytes(artifact+b' ')
            self.assertEqual(ts.operating_status(output)['mode'],'research')

    def test_prospective_review_excludes_old_dates_other_versions_and_small_samples(self):
        self.assertFalse(review(pd.DataFrame(),b'{"prospective_start":"2026-11-25"}')['passed'])
        artifact = b'{"prospective_start":"2026-11-25"}'
        frame = offers(game_date='2026-11-24').assign(model_sha256=hashlib.sha256(artifact).hexdigest(),
            runtime_sha256=ts.runtime_sha256(),result='WIN',direction='OVER',selected=True,
            captured_at='2026-11-25T15:00:00Z',profit_units=1.)
        report = review(frame,artifact,draws=100)
        self.assertEqual(report['prospective_dates'],0)
        self.assertFalse(report['passed'])

    def test_v3_saved_model_parity_and_market_fallback(self):
        frame = pd.DataFrame({name:np.linspace(0,1,100) for name in v3.FEATURES})
        frame = frame.assign(game_date='2026-03-01',prop='pts',nv_over=.5,feature_ready=True,
                             over_hit=[0,1]*50)
        model = v3.fit(frame,.02)
        before = v3.predict(model,frame)
        np.testing.assert_allclose(before,v3.predict(json.loads(json.dumps(model)),frame))
        changed = frame.assign(feature_ready=False,nv_over=.6)
        np.testing.assert_allclose(v3.predict(model,changed),.6)
        self.assertNotIn('market_logit',model['features'])

    def test_release_requires_both_forecast_and_selected_profit_evidence(self):
        artifact = b'{"prospective_start":"2026-10-01"}'
        digest = hashlib.sha256(artifact).hexdigest()
        rows = []
        for day in pd.date_range('2026-10-01',periods=30).strftime('%Y-%m-%d'):
            for player in range(10):
                for direction in ['OVER','UNDER']:
                    rows.append(dict(game_date=day,player_norm=str(player),prop='PTS',
                        model_sha256=digest,runtime_sha256=ts.runtime_sha256(),
                        snapshot_ts=day+'T14:00:00Z',captured_at=day+'T15:00:00Z',
                        commence_time=day+'T23:00:00Z',direction=direction,
                        selected=direction=='OVER',result='WIN' if direction=='OVER' else 'LOSS',
                        anchored_over=.55,nv_over=.5,profit_units=1. if direction=='OVER' else -1.))
        history = pd.DataFrame(rows)
        passed = review(history,artifact,draws=100)
        self.assertTrue(passed['passed'])
        self.assertEqual((passed['prospective_dates'],passed['qualified_binary'],passed['comparable_contracts']),(30,300,300))
        history['profit_units'] = -1.
        self.assertFalse(review(history,artifact,draws=100)['passed'])

    def test_history_keeps_first_offer_and_grades_separate_sides(self):
        import nba_props as nba
        import run_daily as daily
        def boxes():
            return pd.DataFrame([dict(player='Test',game_date=d.strftime('%Y-%m-%d'),mp=30,
                                      pts=20,trb=5,ast=4,stl=1,blk=1)
                                 for d in pd.date_range('2026-11-01',periods=19)])
        model = ts.market.fit(pd.DataFrame({'game_date':['2026-05-01']*100,'prop':['pts']*100,
            'line':[20.5]*100,'l10':[20]*100,'l5':[20]*100,'mp_l10':[30]*100,
            'games_prior':[20]*100,'nv_over':[.5]*100,'over_hit':[0,1]*50}))
        model['prospective_start'] = '2026-11-25'
        preds = pd.DataFrame([{'player':'Test','team':'BOS'}])
        with TemporaryDirectory() as tmp:
            output = Path(tmp); (output/'two_sided_model.json').write_text(json.dumps(model))
            args = (output, offers(), boxes(), preds, {'BOS':{}},'2026-11-25',pd.Timestamp('2026-11-25T15:00:00Z'),'test')
            ts.log_run(*args)
            first = (output/'two_sided_history.csv').read_bytes()
            ts.log_run(*args)
            self.assertEqual((output/'two_sided_history.csv').read_bytes(),first)
            hist = pd.read_csv(output/'two_sided_history.csv',keep_default_na=False)
            self.assertEqual(set(hist.direction),{'OVER','UNDER'})
            box = pd.DataFrame([{'game_date':'2026-11-25','player_norm':'test','pts':22}])
            daily._grade_candidate_rows(hist,box,{'2026-11-25'},'2026-11-26','2026-11-23','now',ts.market.normalize_name)
            self.assertEqual(hist.set_index('direction').result.to_dict(),{'OVER':'WIN','UNDER':'LOSS'})
            self.assertFalse((output/'picks_history.csv').exists())
