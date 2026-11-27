"""Audit direction exclusions and score BOTH sides with identical price criteria.

This reads frozen research predictions and run receipts. It never changes picks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def side_results(frame, probability, *, min_ev=.01):
    """Compare symmetric single-bet offers; probabilities must be OVER fractions.

    Both sides use the same paired rows and EV floor. This is an offer diagnostic,
    not a replay of the incumbent's selection rules or a profitable-strategy claim.
    """
    p = pd.to_numeric(frame[probability], errors='coerce')
    over = pd.to_numeric(frame.dec_over, errors='coerce')
    under = pd.to_numeric(frame.dec_under, errors='coerce')
    y = pd.to_numeric(frame.over_hit, errors='coerce')
    valid = p.between(0, 1) & y.isin([0, 1]) & np.isfinite(over) & np.isfinite(under) & over.gt(1) & under.gt(1)
    result = {'comparable_rows': int(valid.sum()), 'mean_over_probability': float(p[valid].mean()) if valid.any() else None,
              'actual_over_rate': float(y[valid].mean()) if valid.any() else None}
    for direction, chance, decimal, win in [('OVER', p, over, y), ('UNDER', 1-p, under, 1-y)]:
        selected = valid & (chance * decimal - 1).ge(min_ev)
        returns = (win * decimal - 1)[selected]
        result[direction] = {'picks': int(selected.sum()), 'profit_units': float(returns.sum()),
                             'roi': float(returns.mean()) if selected.any() else None,
                             'hit_rate': float(win[selected].mean()) if selected.any() else None}
    return result


def policy_results(receipt):
    """Distinguish eligibility bans from final card direction counts."""
    return {'run_id': receipt.get('run_id'), 'slate_date': receipt.get('slate_date'),
            'policy': {prop: {k: policy.get(k, False) for k in ['allowed', 'allow_over', 'allow_under']}
                       for prop, policy in receipt['policy'].items()},
            'generation_rejection_reasons': dict(Counter(r.get('reason', 'unknown') for r in receipt['generation_rejections'])),
            'candidates_by_direction': dict(Counter(r['direction'] for r in receipt['final_candidates'])),
            'published_by_direction': dict(Counter(r['direction'] for r in receipt['published']))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions)
    report = {'live_run': policy_results(json.loads(args.receipt.read_text(encoding='utf-8'))),
              'both_sides_same_ev_floor': .01,
              'models': {name: side_results(frame, name) for name in ['production_cal', 'v1_frozen', 'v2_raw', 'anchored_over', 'nv_over']},
              'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.predictions, args.receipt]},
              'limitations': ['Retrospective offer economics; not a production selection replay.',
                              'Per-model valid rows differ; compare models on common rows before ranking them.',
                              'Do not infer that equal direction counts imply accuracy or profit.',
                              'No thresholds fitted to November outcomes; no live policy changed.']}
    # Preserve earlier research files rather than replacing them on a rerun.
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
