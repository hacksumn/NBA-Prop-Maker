"""Fixed prior-season model selection, exact-price two-sided replay; research install only."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import market_probability as v1
import market_probability_v3 as v3
from scripts.improve_market_probability import calibration
from scripts.train_market_probability import losses, summarize
from scripts.audit_model_directions import side_results
from two_sided import evaluate_sides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--install-research', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    spec = {'train_end':'2026-04-19','tune_end':'2026-05-04','calibration_end':'2026-05-31',
            'forward_start':'2026-10-21','penalties':list(v3.PENALTIES),'features':v3.FEATURES,
            'selection':'prior-season tuning log loss; market, v1, shared linear; no November tuning',
            'selector': {'min_ev':.01,'favorite_cap':-200,'max_positive_gap_both_sides':.10},
            'prospective_start':(pd.Timestamp.now(tz='America/Chicago')+pd.Timedelta(days=1)).strftime('%Y-%m-%d')}
    (args.output_dir/'specification.json').write_text(json.dumps(spec,indent=2)+'\n')
    source_hash = hashlib.sha256(args.features.read_bytes()).hexdigest()
    frame = pd.read_csv(args.features)
    assert not frame.duplicated(['game_date','player_norm','prop']).any()
    ready = frame.feature_history_through.notna()
    assert (frame.loc[ready,'feature_history_through'] < frame.loc[ready,'feature_cutoff_date']).all()
    train = frame[frame.game_date.le(spec['train_end'])]
    tune = frame[frame.game_date.gt(spec['train_end']) & frame.game_date.le(spec['tune_end'])]
    cal = frame[frame.game_date.gt(spec['tune_end']) & frame.game_date.le(spec['calibration_end'])].copy()
    prior = frame[frame.game_date.le(spec['calibration_end'])]
    forward = frame[frame.game_date.ge(spec['forward_start'])].copy()
    if min(map(len,[train,tune,cal,forward])) < 300: raise ValueError('Insufficient chronological blocks')
    assert train.game_date.max() < tune.game_date.min() <= tune.game_date.max() < cal.game_date.min()
    scores = {'market':float(losses(tune.over_hit,tune.nv_over).mean())}
    linear = v1.fit(train)
    scores['v1'] = float(losses(tune.over_hit,v1.predict(linear,tune)).mean())
    for penalty in v3.PENALTIES:
        candidate = v3.fit(train,penalty)
        scores[str(penalty)] = float(losses(tune.over_hit,v3.predict(candidate,tune)).mean())
    chosen = min(scores,key=scores.get)
    def fit(data):
        if chosen == 'v1': return v1.fit(data)
        model = v3.fit(data,float(chosen) if chosen != 'market' else .02)
        if chosen == 'market': model['coefficients'] = [0.]*len(model['coefficients'])
        return model
    def predict(model,data):
        return v1.predict(model,data) if model['version'] == v1.VERSION else v3.predict(model,data)
    pre_cal = frame[frame.game_date.le(spec['tune_end'])]
    model = fit(pre_cal)
    cal['anchored_over'] = predict(model,cal)
    adjustment = calibration(cal) if chosen not in ['market','v1'] else [0.,1.]
    model = fit(prior)
    if model['version'] == v3.VERSION: model['calibration'] = adjustment
    model.update({'evaluation_status':'shadow_only','prospective_start':spec['prospective_start'],
                  'selected_specification':chosen,'calibration_through':str(cal.game_date.max())})
    forward['anchored_over'] = predict(model,forward)
    sides = evaluate_sides(forward)
    selections = sides[sides.selected].copy()
    win = np.where(selections.direction.eq('OVER'),selections.over_hit,1-selections.over_hit)
    selections['profit_units'] = win*selections.side_decimal_odds-1
    result = {'specification':spec,'tuning_log_loss':scores,'chosen':chosen,
              'forward':summarize(forward),'same_incumbent_rows':summarize(forward[forward.production_cal.notna()]),
              'incumbent':summarize(forward,'production_cal'),
              'both_sides':side_results(forward,'anchored_over'),
              'replay':{'selected':len(selections),'profit_units':float(selections.profit_units.sum()),
                        'roi':float(selections.profit_units.mean()) if len(selections) else None,
                        'directions':selections.direction.value_counts().to_dict(),
                        'rejections':sides.rejection_reason.value_counts().to_dict()},
              'source_sha256':source_hash,'features_path':str(args.features),
              'code_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'market_probability_v3.py',ROOT/'two_sided.py',Path(__file__)]},
              'promotion_eligible':False,
              'limitations':['November has already been inspected; this is retrospective.',
                             'Historical availability context is unavailable: replay omits availability checks; live research applies them.',
                             'No automatic promotion; prospective evaluation must use the frozen exact artifact.']}
    artifact = json.dumps(model,indent=2,allow_nan=False)+'\n'
    (args.output_dir/'model.json').write_text(artifact,encoding='utf-8')
    (args.output_dir/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    forward.to_csv(args.output_dir/'forward_predictions.csv',index=False)
    sides.to_csv(args.output_dir/'side_replay.csv',index=False)
    if args.install_research:
        from artifact_retention import install_retention
        install_retention(ROOT)
        if json.loads((ROOT/'output/selection_mode.json').read_text())['mode'] != 'research':
            raise ValueError('Cannot replace active live artifact')
        import os
        import tempfile
        target = ROOT/'output/two_sided_model.json'
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent, delete=False, suffix='.tmp') as handle:
            handle.write(artifact)
            temporary = handle.name
        os.replace(temporary,target)
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()
