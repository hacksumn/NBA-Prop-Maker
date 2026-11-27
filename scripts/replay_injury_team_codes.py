"""Frozen-input, offline injury-code replay; never rewrite live cards or histories."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nba_props as nba
from injury_feed import normalize_injury_teams
from single_run import single_run_lock


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(slate, output):
    """Compare the same frozen runtime with raw vs canonical injury keys."""
    receipts = [(path, json.loads(path.read_text(encoding='utf-8')))
                for path in (ROOT/'output/gate_runs').glob(f'{slate}_*.json')]
    path, receipt = max(receipts, key=lambda item: item[1]['publication_saved_at'])
    start = pd.Timestamp(receipt['started_at'])
    cache = ROOT/'data/cache/prediction_feature_frame_advanced.pkl'
    latest = pd.read_pickle(cache)
    target = latest[pd.to_datetime(latest.game_date).eq(pd.Timestamp(slate))]
    if target.empty or pd.to_datetime(latest.game_date).max() != pd.Timestamp(slate):
        raise ValueError('Replay requires the frozen feature cache for this slate, not a newer cache')
    games = target[['team', 'opp', 'is_home']].drop_duplicates()
    games = games[games.is_home.eq(1)].rename(columns={'team': 'home_team', 'opp': 'away_team'})
    games['game_id'] = ['replay_' + h + '_' + a for h, a in zip(games.home_team, games.away_team)]
    games['game_date'] = slate
    lines = pd.DataFrame(receipt['market_offers'])
    history = pd.read_csv(ROOT/'data/nba_data.csv', low_memory=False)
    history['game_date'] = pd.to_datetime(history.game_date)
    history = history[history.game_date.lt(pd.Timestamp(slate))].copy()
    raw = receipt['injury_report']
    fixed = normalize_injury_teams(raw)
    sources = [cache, path, ROOT/'data/nba_data.csv', ROOT/'data/player_projections_today.csv',
               ROOT/'data/nba_team_game_logs.csv', ROOT/'output/picks_history.csv']
    sources += [p for p in (ROOT/'models').glob('*') if p.is_file()]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    output.mkdir(parents=True, exist_ok=False)
    variants = {}
    for label, injuries in [('before', raw), ('after', fixed)]:
        log = io.StringIO()
        with contextlib.redirect_stdout(log), \
                patch.object(nba.requests, 'get', side_effect=RuntimeError('Network disabled in replay')), \
                patch.object(nba, 'fetch_todays_games', return_value=games), \
                patch.object(nba, '_prepare_latest_prediction_frame', side_effect=lambda *a, **k: latest.copy()), \
                patch.object(nba, 'fetch_injury_data', return_value=injuries), \
                patch.object(nba, 'fetch_game_totals', return_value=pd.DataFrame()), \
                patch.object(nba, '_utc_now', return_value=start):
            pred = nba.generate_predictions(history, lines, slate_date=slate)
            regression = nba.compute_regression_candidates(history)
            candidates = nba.filter_best_picks(pred, regression_candidates=regression,
                                               max_picks=int(nba.CONFIG.get('live_pick_candidate_pool', 500)))
            candidates = nba.sanity_check_picks(candidates, history, injuries)
            candidates = nba._select_best_contract_lines(candidates, pred, lines)
            candidates = nba._attach_live_market_prices(candidates, lines, now_utc=start)
            candidates = candidates[candidates.price_gate_pass].copy()
            card = nba.build_live_pick_card(candidates, target_picks=nba._live_pick_target(),
                                            min_picks=int(nba.CONFIG.get('live_pick_min', 0) or 0),
                                            slate_date=slate, history_df=history)
        pred.to_csv(output/f'{label}_predictions.csv', index=False)
        card.to_csv(output/f'{label}_card.csv', index=False)
        (output/f'{label}.log').write_text(log.getvalue(), encoding='utf-8')
        variants[label] = (pred, card)
        print(label, 'predictions', len(pred), 'adjusted', int(pred.injury_adj.sum()), 'card', len(card), flush=True)
    if hashes != {str(p.relative_to(ROOT)): sha(p) for p in sources}:
        raise RuntimeError('A frozen source changed during replay; do not interpret the result')
    before, after = variants['before'][0], variants['after'][0]
    changed = before[['player', 'team', 'pts_pred', 'ast_pred', 'injury_adj_strength']].merge(
        after[['player', 'pts_pred', 'ast_pred', 'injury_adj_strength']], on='player', suffixes=('_before', '_after'),
        validate='one_to_one')
    changed = changed[changed.injury_adj_strength_before.ne(changed.injury_adj_strength_after)]
    changed.to_csv(output/'changed_players.csv', index=False)

    def keys(card):
        return {f'{r.player}|{r.prop}|{r.direction}|{r.line:g}' for _, r in card.iterrows()}

    old_keys, new_keys = keys(variants['before'][1]), keys(variants['after'][1])
    saved = pd.read_csv(ROOT/'output/picks_latest.csv')
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'slate_date': slate,
               'receipt': str(path.relative_to(ROOT)), 'source_sha256': hashes,
               'source_files_unchanged': True, 'network_disabled': True,
               'before_adjusted': int(before.injury_adj.sum()), 'after_adjusted': int(after.injury_adj.sum()),
               'changed_players': changed.to_dict('records'),
               'before_card': sorted(old_keys), 'after_card': sorted(new_keys),
               'removed': sorted(old_keys-new_keys), 'added': sorted(new_keys-old_keys),
               'baseline_matches_saved_card': old_keys == keys(saved),
               'limitations': ['Replay uses the retained feature cache and the recorded end-of-run injury report; '
                              'it is a same-input sensitivity test, not proof of improved future outcomes.',
                              'Only this slate is fully reconstructed; past archived predictions are not unadjusted model inputs.',
                              'The original slate experienced overlapping runs; no new independent holdout claim is made.']}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ['before_adjusted','after_adjusted','removed','added','baseline_matches_saved_card']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slate', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    with single_run_lock(ROOT/'logs/run_daily.lock'):
        replay(args.slate, args.output_dir)
