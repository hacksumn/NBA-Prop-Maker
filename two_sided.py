"""Versioned FanDuel probability-first research selection and release controls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import market_probability as market

VERSION = 'two_sided_v1'
MIN_EV = .01
MAX_GAP = .10
FAVORITE_CAP = -200
HISTORY_KEY = ['game_date', 'player_norm', 'prop', 'direction', 'model_sha256', 'runtime_sha256']


def runtime_sha256():
    root = Path(__file__).parent
    names = ['two_sided.py','market_probability.py','market_probability_v2.py','market_probability_v3.py']
    return hashlib.sha256(b''.join((root/name).read_bytes() for name in names)).hexdigest()


def operating_status(output):
    """Live requires explicit activation and a successful hash-bound release report."""
    output = Path(output)
    try:
        config = json.loads((output/'selection_mode.json').read_text(encoding='utf-8'))
        if config['mode'] != 'live':
            return {'mode': 'research', 'reason': 'Replacement is under validation; no suggested bets.'}
        artifact = output/'two_sided_model.json'
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report = json.loads((output/'two_sided_release.json').read_text(encoding='utf-8'))
        if (config.get('model_sha256') != digest or report.get('model_sha256') != digest
                or report.get('runtime_sha256') != runtime_sha256()
                or report.get('schema_version') != 1 or report.get('passed') is not True
                or report.get('prospective_dates', 0) < 30 or report.get('qualified_binary', 0) < 300
                or report.get('log_loss_difference_95', [1, 1])[1] >= 0
                or report.get('roi_95', [-1, -1])[0] <= 0):
            raise ValueError('Release requirements are not satisfied')
        return {'mode': 'live', 'reason': 'Explicitly activated validated two-sided selector.', 'model_sha256': digest}
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return {'mode': 'research', 'reason': 'Missing or invalid activation/validation metadata; no suggested bets.'}


def prepare_offers(lines, slate_date, now):
    """Reject unknown props, unpaired prices, stale/future/post-tip and wrong-date quotes."""
    frame = lines.copy()
    frame['prop'] = frame.prop.replace({v: k for k, v in market.ODDS_PROPS.items()})
    frame['game_date'] = pd.to_datetime(frame.game_date, errors='coerce').dt.strftime('%Y-%m-%d')
    frame['line'] = pd.to_numeric(frame.line, errors='coerce')
    frame['nv_over'], frame['dec_over'], frame['dec_under'] = market.paired_market(frame.over_price, frame.under_price)
    frame['quote_ts'] = pd.to_datetime(frame.snapshot_ts, errors='coerce', utc=True, format='mixed')
    tip = pd.to_datetime(frame.commence_time, errors='coerce', utc=True, format='mixed')
    now = pd.Timestamp(now).tz_convert('UTC')
    valid = (frame.prop.isin(market.PROPS) & frame.game_date.eq(slate_date) & frame.line.ge(0)
             & frame.nv_over.notna() & tip.gt(now) & frame.quote_ts.le(now)
             & (now-frame.quote_ts).le(pd.Timedelta(hours=24))
             & tip.dt.tz_convert('America/Chicago').dt.strftime('%Y-%m-%d').eq(slate_date))
    # Complementary binary probabilities do not model a push mass. Until they
    # do, score half-point contracts only rather than overstate integer-line EV.
    valid &= frame.line.mod(1).eq(.5)
    valid &= frame.get('source', pd.Series('', index=frame.index)).eq('odds_api_fanduel')
    frame = frame[valid].copy()
    frame['player_norm'] = frame.player.map(market.normalize_name)
    frame = frame.sort_values('quote_ts').drop_duplicates(['game_date', 'player_norm', 'prop'], keep='last')
    frame['feature_cutoff_date'] = min(slate_date, now.tz_convert('America/Chicago').strftime('%Y-%m-%d'))
    return frame.reset_index(drop=True)


def availability(frame, predictions, injury_data):
    """Apply the same uncertain-availability exclusions to either direction."""
    metadata = predictions.copy()
    metadata['player_norm'] = metadata.player.map(market.normalize_name)
    if metadata.player_norm.duplicated().any():
        raise ValueError('Ambiguous prediction player identities')
    metadata = metadata.set_index('player_norm')
    reasons = []
    for row in frame.itertuples():
        if row.player_norm not in metadata.index:
            reasons.append('missing player availability context'); continue
        team = str(metadata.loc[row.player_norm].get('team', ''))
        report = injury_data.get(team) if injury_data else None
        if report is None:
            reasons.append('missing team availability report'); continue
        uncertain = set()
        for bucket in ['out', 'doubtful', 'questionable', 'day_to_day']:
            uncertain.update(market.normalize_name(n) for n in report.get(bucket, []))
        probable = {market.normalize_name(n) for n in report.get('probable', [])}
        unavailable = {market.normalize_name(n) for bucket in ['out','doubtful','questionable'] for n in report.get(bucket, [])}
        if row.player_norm in unavailable or (row.player_norm in uncertain and row.player_norm not in probable):
            reasons.append('uncertain player availability')
        elif report.get('not_yet_submitted'):
            reasons.append('team availability report pending')
        else:
            reasons.append('')
    return pd.Series(reasons, index=frame.index)


def evaluate_sides(frame):
    """Use identical price requirements for both complements; never force a card."""
    frames = []
    for direction in ['OVER', 'UNDER']:
        side = frame.copy()
        over = direction == 'OVER'
        side['direction'] = direction
        side['side_price'] = side.over_price if over else side.under_price
        side['side_decimal_odds'] = side.dec_over if over else side.dec_under
        side['model_side_prob'] = side.anchored_over if over else 1-side.anchored_over
        side['no_vig_side_prob'] = side.nv_over if over else 1-side.nv_over
        side['ev_per_unit'] = side.model_side_prob*side.side_decimal_odds-1
        side['model_market_gap'] = side.model_side_prob-side.no_vig_side_prob
        reasons = []
        for _, row in side.iterrows():
            failures = []
            if not (np.isfinite(row.model_side_prob) and 0 < row.model_side_prob < 1): failures.append('invalid probability')
            if not (np.isfinite(row.side_decimal_odds) and row.side_decimal_odds > 1 and np.isfinite(row.side_price) and abs(row.side_price) >= 100): failures.append('invalid price')
            if not np.isfinite(row.ev_per_unit) or row.ev_per_unit < MIN_EV: failures.append('EV below +1%')
            if row.side_price < FAVORITE_CAP: failures.append('price beyond -200')
            if row.model_market_gap > MAX_GAP + 1e-12: failures.append('model-market gap above 10pp')
            if row.get('availability_reason', ''): failures.append(str(row.availability_reason))
            reasons.append('; '.join(failures))
        side['rejection_reason'] = reasons
        side['eligible'] = side.rejection_reason.eq('')
        side['selected'] = False
        frames.append(side)
    result = pd.concat(frames, ignore_index=True)
    best = result[result.eligible].sort_values(['ev_per_unit', 'player_norm', 'prop', 'direction'], ascending=[False, True, True, True])
    best = best.drop_duplicates(['game_date', 'player_norm', 'prop'])
    result.loc[best.index, 'selected'] = True
    return result


def score(model, lines, boxes, predictions, injuries, slate_date, now):
    """Score all valid main offers without the incumbent's direction/prop gates."""
    if model.get('trained_through', '9999') >= slate_date:
        raise ValueError('Model must be trained before the slate')
    frame = prepare_offers(lines, slate_date, now)
    if frame.empty: return frame
    metadata = predictions.copy()
    metadata['player_norm'] = metadata.player.map(market.normalize_name)
    for column in ['team', 'opponent']:
        if column in metadata:
            frame[column] = frame.player_norm.map(metadata.set_index('player_norm')[column])
    if model.get('version') == market.VERSION:
        frame = market.attach_history(frame, boxes)
        frame['anchored_over'] = market.predict(model, frame)
    else:
        import market_probability_v3 as candidate
        frame = market.attach_history(frame, boxes)
        frame = candidate.features(frame, boxes)
        frame['anchored_over'] = candidate.predict(model, frame)
    frame['availability_reason'] = availability(frame, predictions, injuries)
    return evaluate_sides(frame)


def log_run(output, lines, boxes, predictions, injuries, slate_date, now, run_id):
    """Keep immutable first-offer/version research, separate from published records."""
    from nba_props import _append_only_history, _atomic_csv
    output = Path(output)
    artifact = output/'two_sided_model.json'
    model_bytes = artifact.read_bytes()
    model = json.loads(model_bytes)
    frame = score(model, lines, boxes, predictions, injuries, slate_date, now)
    if frame.empty: return frame
    digest = hashlib.sha256(model_bytes).hexdigest()
    frame['model_sha256'] = digest
    frame['runtime_sha256'] = runtime_sha256()
    frame['selection_version'] = VERSION
    frame['shadow_lane'] = VERSION + ':' + digest[:12]
    frame['run_id'] = run_id
    frame['tracking_only'] = True
    frame['published'] = False
    frame['trained_through'] = model['trained_through']
    frame['captured_at'] = pd.Timestamp(now).isoformat()
    frame['logged_at'] = pd.Timestamp(now).isoformat()
    frame['prospective_start'] = model.get('prospective_start', '9999-01-01')
    frame['prop'] = frame.prop.str.upper()
    for column in ['result', 'actual', 'profit_units', 'graded_at']: frame[column] = ''
    path = output/'two_sided_history.csv'
    # The shared append helper owns the cross-process lock; do not nest it.
    _append_only_history(path, frame, HISTORY_KEY)
    _atomic_csv(frame, output/'two_sided_latest.csv')
    return frame
