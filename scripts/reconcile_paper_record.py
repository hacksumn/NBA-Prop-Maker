"""Backfill missing settlements from existing pregame records; never invent picks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from artifact_retention import artifact_lock
from market_probability import normalize_name
from scripts.build_dashboard import paper_record
from two_sided import runtime_sha256
from run_daily import _prepare_box_score_frame, _grade_candidate_rows, _atomic_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',required=True)
    parser.add_argument('--end',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--apply',action='store_true')
    args = parser.parse_args()
    today = pd.Timestamp.now(tz='America/Chicago').strftime('%Y-%m-%d')
    if not args.start <= args.end < today: raise ValueError('Use an ordered range of completed dates')
    if args.output.exists(): raise FileExistsError('Preserve prior reconciliation receipts')
    path = ROOT/'output/two_sided_history.csv'
    source = ROOT/'data/nba_data.csv'
    boxes = _prepare_box_score_frame(pd.read_csv(source,low_memory=False),normalize_name)
    available = set(boxes.game_date.unique())
    with artifact_lock(path):
        before = path.read_bytes()
        hist = pd.read_csv(path,dtype=str,keep_default_na=False)
        range_mask = hist.game_date.between(args.start,args.end)
        pending = hist.loc[range_mask & hist.result.eq('')].copy()
        graded = _grade_candidate_rows(pending,boxes,available,today,args.start,
                                       pd.Timestamp.now(tz='UTC').isoformat(),normalize_name)
        settled = hist.loc[range_mask & hist.result.isin(['WIN','LOSS','PUSH','DNP'])].copy()
        verified = settled.copy()
        verified['result'] = ''
        _grade_candidate_rows(verified,boxes,available,today,args.start,
                              pd.Timestamp.now(tz='UTC').isoformat(),normalize_name)
        conflict = settled.result.ne(verified.result)
        actual_old = pd.to_numeric(settled.actual,errors='coerce')
        actual_new = pd.to_numeric(verified.actual,errors='coerce')
        conflict |= ~(actual_old.eq(actual_new) | (actual_old.isna() & actual_new.isna()))
        profit_old = pd.to_numeric(settled.profit_units,errors='coerce')
        profit_new = pd.to_numeric(verified.profit_units,errors='coerce')
        conflict |= ~np.isclose(profit_old,profit_new,rtol=0,atol=1e-9,equal_nan=True)
        conflicts = settled.loc[conflict,['game_date','player','prop','direction','line','result','actual','profit_units']].to_dict('records')
        if args.apply and not conflicts and graded:
            for column in ['result','actual','profit_units','graded_at']:
                hist.loc[graded,column] = pending.loc[graded,column]
            _atomic_csv(hist,path)
        model_bytes = (ROOT/'output/two_sided_model.json').read_bytes()
        active = hist[range_mask & hist.model_sha256.eq(hashlib.sha256(model_bytes).hexdigest())
                      & hist.runtime_sha256.eq(runtime_sha256())]
        archives = {}
        for day in pd.date_range(args.start,args.end).strftime('%Y-%m-%d'):
            runs = sorted((ROOT/'output/archive'/day).glob('picks_*.csv'))
            archives[day] = {'snapshots':len(runs),'nonempty':sum(len(pd.read_csv(p)) > 0 for p in runs)}
        report = {'start':args.start,'end':args.end,'apply_requested':args.apply,
                  'existing_settlements_checked':len(settled),'grade_conflicts':conflicts,
                  'missing_settlements':len(pending),'backfilled':len(graded) if args.apply and not conflicts else 0,
                  'still_pending':int(hist.loc[range_mask,'result'].eq('').sum()),
                  'active_paper_record':paper_record(active),'published_archives':archives,
                  'history_sha256_before':hashlib.sha256(before).hexdigest(),
                  'history_sha256_after':hashlib.sha256(path.read_bytes()).hexdigest(),
                  'box_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                  'note':'No retrospective predictions or bets were fabricated; only saved pregame observations count.'}
        with args.output.open('x',encoding='utf-8') as handle:
            json.dump(report,handle,indent=2,allow_nan=False)
        print(json.dumps(report,indent=2))
        if conflicts: raise SystemExit('Settlement conflicts require source reconciliation; no grades changed')


if __name__ == '__main__': main()
