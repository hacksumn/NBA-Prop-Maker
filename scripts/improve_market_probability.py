"""Prior-season-selected nonlinear market candidate; chronological season test.

Never installs or promotes a candidate. All outputs belong in a fresh directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import market_probability as v1
import market_probability_v2 as v2
from scripts.train_market_probability import build_dataset, digest, losses, summarize
from scripts.audit_model_directions import side_results
from artifact_retention import artifact_lock


def calibration(frame):
    """Fit a small logit correction on a separate pre-season calibration block."""
    q, p, y = frame.nv_over.to_numpy(), frame.anchored_over.to_numpy(), frame.over_hit.to_numpy()
    correction = logit(np.clip(p, 1e-7, 1-1e-7)) - logit(q)
    def objective(beta):
        z = logit(q) + beta[0] + beta[1] * correction
        return np.mean(np.logaddexp(0, z) - y*z) + .01*(beta[0]**2 + (beta[1]-1)**2)
    fit = minimize(objective, [0, 1], bounds=[(-.25, .25), (0, 1.5)], method='L-BFGS-B')
    if not fit.success:
        raise RuntimeError('Calibration did not converge')
    return fit.x.tolist()


def calibrated(frame, coefficients):
    q, p = frame.nv_over.to_numpy(), frame.anchored_over.to_numpy()
    return expit(logit(q) + coefficients[0] + coefficients[1]*(logit(np.clip(p, 1e-7, 1-1e-7))-logit(q)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-end', default='2026-11-23')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    end = pd.Timestamp(args.data_end).strftime('%Y-%m-%d')
    if end >= pd.Timestamp.now(tz='America/Chicago').strftime('%Y-%m-%d'):
        raise ValueError('Use completed dates only')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    spec = {'version': v2.VERSION, 'train_end': '2026-04-19', 'tune_end': '2026-05-04',
            'calibration_end': '2026-05-31', 'forward_start': '2026-10-21',
            'data_end': end, 'candidates': v2.SPECS, 'selection_metric': 'tuning log loss',
            'features': v2.FEATURES, 'max_rounds': 350,
            'economic_diagnostic': 'BOTH sides EV >= 0.01 at observed side odds, identical criteria, no threshold search',
            'created_utc': datetime.now(timezone.utc).isoformat()}
    (args.output_dir/'specification.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8')
    fingerprints = {str(p): digest(p) for p in (ROOT/'models').glob('*') if p.is_file()}
    # Cooperating writers cannot alter the quote file midway through selection.
    with artifact_lock(ROOT/'data/historical_lines.csv'):
        frame, counts, hashes = build_dataset(ROOT,end=end)
    box = pd.read_csv(ROOT/'data/nba_data.csv',usecols=['player','game_date','mp','pts','trb','ast','stl','blk'])
    frame = v2.features(frame,box)
    assert (frame.loc[frame.feature_history_through.ne(''),'feature_history_through'] <
            frame.loc[frame.feature_history_through.ne(''),'feature_cutoff_date']).all()
    frame.to_csv(args.output_dir/'features.csv',index=False)
    print('Feature dataset',len(frame),'dates',frame.game_date.nunique(),flush=True)
    train = frame[frame.game_date.le(spec['train_end'])]
    tune = frame[frame.game_date.gt(spec['train_end']) & frame.game_date.le(spec['tune_end'])]
    cal = frame[frame.game_date.gt(spec['tune_end']) & frame.game_date.le(spec['calibration_end'])]
    forward = frame[frame.game_date.ge(spec['forward_start'])].copy()
    if min(len(train),len(tune),len(cal),len(forward)) < 300:
        raise ValueError('One chronological block lacks 300 outcomes')
    tuning, models = {}, {}
    for name in v2.SPECS:
        model = v2.fit(train,name,tune=tune)
        p = v2.predict(model,tune)
        tuning[name] = {'rows':len(tune),'dates':int(tune.game_date.nunique()),
                        'rounds':int(model.best_iteration+1),
                        'log_loss':float(losses(tune.over_hit,p).mean()),
                        'market_log_loss':float(losses(tune.over_hit,tune.nv_over).mean())}
        models[name] = model
    chosen = min(tuning,key=lambda name:tuning[name]['log_loss'])
    rounds = tuning[chosen]['rounds']
    # Calibration block is separate from tuning and later than the fitted rows.
    pre_cal = frame[frame.game_date.le(spec['tune_end'])]
    model = v2.fit(pre_cal,chosen,rounds=rounds)
    cal = cal.copy();cal['anchored_over'] = v2.predict(model,cal)
    adjustment = calibration(cal)
    # Freeze final feature model before any November outcome is used to fit it.
    prior = frame[frame.game_date.le(spec['calibration_end'])]
    model = v2.fit(prior,chosen,rounds=rounds)
    forward['anchored_over'] = v2.predict(model,forward)
    uncalibrated = summarize(forward)
    forward['v2_raw'] = forward.anchored_over
    forward['anchored_over'] = calibrated(forward,adjustment)
    linear = v1.fit(prior)
    forward['v1_frozen'] = v1.predict(linear,forward)
    result = {'specification':spec,'build_counts':counts,'tuning':tuning,'chosen':chosen,
               'rounds':rounds,'calibration_coefficients':adjustment,
               'blocks':{name:{'rows':len(block),'dates':int(block.game_date.nunique()),
                                'start':str(block.game_date.min()),'end':str(block.game_date.max())}
                         for name,block in [('train',train),('tune',tune),('calibration',cal),('forward',forward)]},
               'v2_raw_forward':uncalibrated,'v2_calibrated_forward':summarize(forward),
               'v1_frozen_forward':summarize(forward,'v1_frozen'),
               'incumbent_calibrated_same_offers':summarize(forward,'production_cal'),
               'v2_same_offers_as_incumbent':summarize(forward[forward.production_cal.between(0,1)]),
               'by_prop':{p:summarize(g) for p,g in forward.groupby('prop')},
               'both_side_economics': {name: side_results(forward, name) for name in ['production_cal', 'v1_frozen', 'v2_raw', 'anchored_over', 'nv_over']},
               'new_dates_after_previous_training':summarize(forward[forward.game_date.ge('2026-11-20')]),
               'source_sha256':hashes,'source_code_sha256':{str(p):digest(p) for p in [ROOT/'market_probability_v2.py',Path(__file__)]},
               'production_model_sha256_before':fingerprints,
               'production_models_unchanged':fingerprints=={str(p):digest(p) for p in (ROOT/'models').glob('*') if p.is_file()},
               'installed':False,'promotion_eligible':False,
               'limitations':['November outcomes were already discussed; model settings selected on prior-season data only, but this is not untouched prospective research.',
                              'No historical injury/teammate statuses invented; richer features represent performance distribution, minutes and rest, not complete role knowledge.',
                              'Data capture time differs in foundation and forward samples; evaluate quote availability and economics prospectively.',
                              'Side diagnostics use identical criteria for individual OVER and UNDER offers, not the incumbent selection gates or a parlay portfolio.']}
    model.save_model(args.output_dir/'candidate.ubj')
    (args.output_dir/'calibration.json').write_text(json.dumps({'coefficients':adjustment,'features':v2.FEATURES},indent=2)+'\n')
    forward.to_csv(args.output_dir/'forward_predictions.csv',index=False)
    (args.output_dir/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['chosen','rounds','tuning','v2_raw_forward','v2_calibrated_forward','v1_frozen_forward']},indent=2),flush=True)


if __name__ == '__main__':
    main()
