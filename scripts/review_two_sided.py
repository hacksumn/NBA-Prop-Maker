"""Hash-bound prospective release review; never activates betting automatically."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_market_probability import losses
from two_sided import runtime_sha256


def review(history, model_bytes, *, draws=10000):
    digest = hashlib.sha256(model_bytes).hexdigest()
    model = json.loads(model_bytes)
    start = model['prospective_start']
    report = {'schema_version':1,'model_sha256':digest,'runtime_sha256':runtime_sha256(),'prospective_start':start,
              'prospective_dates':0,'qualified_binary':0,'passed':False,
              'log_loss_difference_95':[None,None],'roi_95':[None,None]}
    if history.empty: return report
    frame = history[history.model_sha256.eq(digest) & history.game_date.ge(start)
                    & history.game_date.lt(pd.Timestamp.now(tz='America/Chicago').strftime('%Y-%m-%d'))
                    & history.runtime_sha256.eq(runtime_sha256())
                    & history.result.isin(['WIN','LOSS'])].copy()
    quote = pd.to_datetime(frame.snapshot_ts,utc=True,errors='coerce',format='mixed')
    capture = pd.to_datetime(frame.captured_at,utc=True,errors='coerce',format='mixed')
    tip = pd.to_datetime(frame.commence_time,utc=True,errors='coerce',format='mixed')
    valid = quote.le(capture) & capture.lt(tip) & (capture-quote).le(pd.Timedelta(hours=24))
    frame = frame[valid]
    if frame.empty: return report
    frame['y'] = ((frame.direction.eq('OVER') & frame.result.eq('WIN')) |
                  (frame.direction.eq('UNDER') & frame.result.eq('LOSS'))).astype(float)
    comparable = frame.drop_duplicates(['game_date','player_norm','prop'])
    p = pd.to_numeric(comparable.anchored_over,errors='coerce')
    q = pd.to_numeric(comparable.nv_over,errors='coerce')
    good = p.between(1e-9,1-1e-9) & q.between(1e-9,1-1e-9)
    comparable = comparable[good].copy()
    comparable['delta'] = losses(comparable.y,p[good])-losses(comparable.y,q[good])
    selected = frame[frame.selected.astype(str).str.lower().eq('true')].copy()
    selected['profit'] = pd.to_numeric(selected.profit_units,errors='coerce')
    selected = selected[selected.profit.notna()]
    dates = sorted(comparable.game_date.unique())
    report.update(prospective_dates=len(dates),qualified_binary=len(selected),comparable_contracts=len(comparable))
    if not dates or selected.empty: return report
    a = comparable.groupby('game_date').delta.agg(['sum','count']).reindex(dates,fill_value=0).to_numpy()
    b = selected.groupby('game_date').profit.agg(['sum','count']).reindex(dates,fill_value=0).to_numpy()
    rng = np.random.default_rng(118)
    indices = rng.integers(0,len(dates),size=(draws,len(dates)))
    loss_samples = a[indices].sum(axis=1)
    roi_samples = b[indices].sum(axis=1)
    ll = loss_samples[:,0]/loss_samples[:,1]
    roi_samples = roi_samples[roi_samples[:,1] > 0]
    roi = roi_samples[:,0]/roi_samples[:,1]
    report.update(log_loss_difference=float(comparable.delta.mean()),roi=float(selected.profit.mean()),
                  log_loss_difference_95=np.quantile(ll,[.025,.975]).tolist(),
                  roi_95=np.quantile(roi,[.025,.975]).tolist(),
                  by_direction={d:{'selected':len(g),'roi':float(g.profit.mean())} for d,g in selected.groupby('direction')})
    report['by_prop'] = {p:{'contracts':len(g),'log_loss_difference':float(g.delta.mean())}
                         for p,g in comparable.groupby('prop')}
    report['passed'] = bool(len(dates)>=30 and len(selected)>=300
                            and report['log_loss_difference_95'][1]<0 and report['roi_95'][0]>0)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New review path; never overwrites evidence')
    args = parser.parse_args()
    path = ROOT/'output/two_sided_history.csv'
    history = pd.read_csv(path,keep_default_na=False) if path.exists() else pd.DataFrame()
    report = review(history,(ROOT/'output/two_sided_model.json').read_bytes())
    with args.output.open('x',encoding='utf-8') as handle: json.dump(report,handle,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
