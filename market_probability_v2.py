"""Nonlinear market-residual candidate with a shared strictly pre-capture feature path."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from xgboost import XGBClassifier

import market_probability as baseline

VERSION = 'market_residual_distribution_v2'
FEATURES = ['line', 'market_logit', 'mean5_gap', 'mean10_gap', 'mean20_gap',
            'median_gap', 'q20_gap', 'q80_gap', 'std10', 'std20', 'empirical_over',
            'minutes5', 'minutes10', 'minutes20', 'minutes_std10', 'minutes_change',
            'per_minute5', 'per_minute20', 'rest_days', 'prior_appearances'] + ['prop_' + p for p in baseline.PROPS]
SPECS = {
    'shallow': {'max_depth': 2, 'min_child_weight': 50, 'reg_lambda': 30},
    'interactions': {'max_depth': 3, 'min_child_weight': 75, 'reg_lambda': 50},
}


def features(offers, boxes):
    """Use only completed appearances strictly before offer/capture calendar day.

    Query-line empirical frequencies use prior actuals, never the offered game's
    result. No labels, player IDs, same-game minutes or later injury reports are X.
    """
    history = baseline.prepare_boxes(boxes)
    by_player = {name: rows for name, rows in history.groupby('player_norm', sort=False)}
    result = offers.copy().reset_index(drop=True)
    result['player_norm'] = result.player.map(baseline.normalize_name)
    rows = []
    for _, offer in result.iterrows():
        q, line, prop = float(offer.nv_over), float(offer.line), str(offer.prop)
        cutoff = min(str(offer.game_date)[:10], str(offer.get('feature_cutoff_date', offer.game_date))[:10])
        player = by_player.get(offer.player_norm)
        prior = player[player.game_date.lt(cutoff)] if player is not None else history.iloc[:0]
        values = prior[prop].dropna().to_numpy(float)[-20:] if prop in baseline.PROPS else np.array([])
        minutes = prior.mp.to_numpy(float)[-20:]
        row = {name: np.nan for name in FEATURES}
        row.update({'line': line, 'market_logit': float(logit(q)),
                    'prior_appearances': min(len(prior), 300)})
        row.update({'prop_' + p: float(prop == p) for p in baseline.PROPS})
        if len(values) >= 10 and len(minutes) >= 10:
            scale = max(float(np.std(values, ddof=1)), .5)
            for window in [5, 10, 20]:
                row[f'mean{window}_gap'] = float((values[-window:].mean() - line) / scale)
                row[f'minutes{window}'] = float(minutes[-window:].mean())
            row.update({'median_gap': float((np.median(values) - line) / scale),
                        'q20_gap': float((np.quantile(values, .2) - line) / scale),
                        'q80_gap': float((np.quantile(values, .8) - line) / scale),
                        'std10': float(np.std(values[-10:], ddof=1)), 'std20': scale,
                        'empirical_over': float(((values > line).sum() + 2) / (len(values) + 4)),
                        'minutes_std10': float(np.std(minutes[-10:], ddof=1)),
                        'minutes_change': float(minutes[-5:].mean() - minutes.mean()),
                        'per_minute5': float(values[-5:].sum() / max(minutes[-5:].sum(), 1)),
                        'per_minute20': float(values.sum() / max(minutes.sum(), 1)),
                        'rest_days': min((pd.Timestamp(cutoff) - pd.Timestamp(prior.game_date.iloc[-1])).days, 30)})
        row['feature_history_through'] = str(prior.game_date.iloc[-1]) if len(prior) else ''
        row['feature_ready'] = len(values) >= 10
        rows.append(row)
    enriched = pd.DataFrame(rows, index=result.index)
    # Replace only our derived feature columns; preserve source and outcome fields.
    result = result.drop(columns=[c for c in enriched if c in result])
    return pd.concat([result, enriched], axis=1)


def matrix(frame):
    return frame[FEATURES].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)


def fit(train, spec, *, tune=None, rounds=350):
    """Fit trees using FanDuel logit as XGBoost base_margin, never as a learned substitute."""
    if spec not in SPECS:
        raise ValueError('Unknown declared candidate specification')
    if train.game_date.nunique() < 10 or not train.over_hit.isin([0, 1]).all():
        raise ValueError('Insufficient dated binary training data')
    settings = dict(objective='binary:logistic', eval_metric='logloss', n_estimators=int(rounds),
                    learning_rate=.03, subsample=.85, colsample_bytree=.90,
                    reg_alpha=.5, tree_method='hist', n_jobs=2, random_state=117,
                    **SPECS[spec])
    kwargs = {}
    if tune is not None:
        if train.game_date.max() >= tune.game_date.min():
            raise ValueError('Tuning data must be strictly later than training dates')
        settings['early_stopping_rounds'] = 35
        kwargs.update(eval_set=[(matrix(tune), tune.over_hit)],
                      base_margin_eval_set=[logit(tune.nv_over.to_numpy(float))])
    model = XGBClassifier(**settings)
    model.fit(matrix(train), train.over_hit, base_margin=logit(train.nv_over.to_numpy(float)),
              verbose=False, **kwargs)
    return model


def predict(model, frame):
    """Offset is required at inference too; bound extreme unsupported corrections."""
    q = frame.nv_over.to_numpy(float)
    raw = model.predict_proba(matrix(frame), base_margin=logit(q))[:, 1]
    correction = np.clip(logit(np.clip(raw, 1e-7, 1-1e-7)) - logit(q), -1., 1.)
    pred = expit(logit(q) + correction)
    return np.where(frame.feature_ready, pred, q)
