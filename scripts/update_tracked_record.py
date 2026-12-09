"""Persist the day's logged-pick grades, totals and completeness status; no API calls."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from atomic_io import atomic_write_csv,atomic_write_text
from scripts.build_dashboard import Paths,load_picks,dashboard_pick_history,clean
from tracked_record import record_health


def atomic_write_json(value,path):
    """Keep the record status complete even if interrupted during a write."""
    return atomic_write_text(path,json.dumps(value,indent=2,allow_nan=False))


def refresh(root=ROOT,now=None,upstream_failed=False):
    """Save a derived graded ledger and an immutable run receipt each day."""
    root=Path(root);now=pd.Timestamp.now(tz='America/Chicago') if now is None else pd.Timestamp(now)
    if now.tzinfo is None:now=now.tz_localize('America/Chicago')
    paths=Paths(root)
    frame=dashboard_pick_history(paths,load_picks(paths))
    days=pd.read_csv(paths.data/'nba_data.csv',usecols=['game_date']).game_date.dropna().astype(str).unique()
    status=record_health(frame,days,now)
    if upstream_failed:
        status['warnings'].append('Daily data refresh reported a failure; results may be incomplete')
        status['state']='warning'
    status['updated_at']=now.isoformat()
    status['sources']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [paths.output/'picks_history.csv',paths.data/'nba_data.csv']}
    ledger = frame[frame.era.eq('season')].copy() if 'era' in frame else frame
    status['scope']='season'
    status['ledger_rows']=len(ledger)
    status['ledger_sha256']=atomic_write_csv(ledger,paths.output/'tracked_picks_history.csv')
    status=clean(status)
    receipt=paths.output/'record_runs'/f"{now.tz_convert('UTC'):%Y%m%dT%H%M%S%fZ}.json"
    receipt.parent.mkdir(parents=True,exist_ok=True)
    with receipt.open('x',encoding='utf-8') as handle:json.dump(status,handle,indent=2,allow_nan=False)
    atomic_write_json(status,paths.output/'tracked_record_status.json')
    return status


def print_record_report(status, ledger, stream=None):
    """Print the same tracked record and frozen daily card used by the dashboard."""
    stream = stream or sys.stdout
    t=status['totals']
    print(f"[record] Saved daily results: {t['w']}-{t['l']}, {t['pending']} pending; last graded slate {status['last_graded_slate']}",file=stream)
    last=ledger[ledger.game_date.astype(str).eq(str(status['last_graded_slate']))]
    results=last.result.fillna('').astype(str)
    print(f"[record] Last graded slate {status['last_graded_slate']}: {results.eq('WIN').sum()}W/{results.eq('LOSS').sum()}L, {results.eq('DNP').sum()} DNP",file=stream)
    day=pd.Timestamp(status['checked_at']).tz_convert('America/Chicago').strftime('%Y-%m-%d')
    card=ledger[ledger.game_date.astype(str).eq(day)].copy()
    if 'confidence_rank' in card and card.confidence_rank.notna().all():
        card=card.sort_values('confidence_rank',kind='stable')
    else:card=card.sort_values('confidence',ascending=False,kind='stable')
    print(f"[record] Dashboard card {day}: {len(card)} tracked confidence picks",file=stream)
    for row in card.itertuples():
        result=str(row.result) if pd.notna(row.result) and str(row.result).strip() else 'PENDING'
        print(f"[record]   {row.player} | {row.prop} {row.direction} {float(row.line):g} | confidence {float(row.confidence):.1f}% | {result}",file=stream)
    if card.empty:print('[record] No frozen morning confidence card is logged for this date yet (normal run: 07:30 Central).',file=stream)
    print('[record] Dashboard uses this tracked confidence rule; the filtered betting export is separate. Rebuild/publish via run_morning.bat or project_operator.ps1 -Action PicksNow.',file=stream)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--upstream-failed',action='store_true')
    args=parser.parse_args()
    try:
        status=refresh(args.root,upstream_failed=args.upstream_failed)
    except Exception as exc:
        path=args.root/'output/tracked_record_status.json'
        try:previous=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):previous={}
        previous.update(state='error',error=str(exc),attempted_at=pd.Timestamp.now(tz='America/Chicago').isoformat())
        atomic_write_json(previous,path)
        raise
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    ledger=pd.read_csv(args.root/'output/tracked_picks_history.csv')
    print_record_report(status,ledger)
    for warning in status['warnings']:print('[record] WARNING: '+warning)
    return 1 if status['warnings'] else 0

if __name__=='__main__':raise SystemExit(main())
