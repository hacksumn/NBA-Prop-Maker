"""Freshness and daily completeness of the logged-picks record."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd


def record_health(frame, completed_dates, now, saved=None):
    """Flag missing cards/results; off days do not require a new result date."""
    now=pd.Timestamp(now)
    now=now.tz_localize('America/Chicago') if now.tzinfo is None else now.tz_convert('America/Chicago')
    today=now.strftime('%Y-%m-%d')
    dates=frame.game_date.astype(str)
    results=frame.result.fillna('').astype(str).str.strip()
    settled=results.isin(['WIN','LOSS','PUSH','DNP'])
    prior=dates.lt(today)
    pending_dates=sorted(dates[prior & ~settled].unique())
    observed=sorted({str(day)[:10] for day in completed_dates if str(day)[:10]<today})
    expected=observed[-1] if observed else None
    missing=expected is not None and expected>='2026-11-25' and expected not in set(dates)
    warnings=[]
    if pending_dates:warnings.append('Awaiting grades for '+', '.join(pending_dates))
    if missing:warnings.append('Missing logged card for completed slate '+expected)
    season=frame[frame.era.eq('season')] if 'era' in frame else frame
    r=season.result.fillna('')
    health=dict(checked_at=now.isoformat(),last_graded_slate=dates[settled].max() if settled.any() else None,
        latest_logged_slate=dates.max() if len(frame) else None,expected_completed_slate=expected,
        overdue_dates=pending_dates,warnings=warnings,state='warning' if warnings else 'ok',
        totals=dict(w=int(r.eq('WIN').sum()),l=int(r.eq('LOSS').sum()),dnp=int(r.eq('DNP').sum()),
                    pending=int(r.eq('').sum())))
    if saved is not None:
        health['updated_at']=saved.get('updated_at')
        if saved.get('state')=='warning':health['warnings'].extend(saved.get('warnings',[]))
        if saved.get('state')=='error':
            health['warnings'].append('Daily results update failed: '+saved.get('error','check the daily log'))
        if not saved.get('updated_at'):
            health['warnings'].append('Daily results file has not been written yet')
        else:
            try:
                updated=pd.Timestamp(saved['updated_at'])
                updated=updated.tz_localize('America/Chicago') if updated.tzinfo is None else updated.tz_convert('America/Chicago')
                if updated.strftime('%Y-%m-%d')<today and now.hour>=10:
                    health['warnings'].append('Daily record update missed today; check the daily job')
            except (ValueError,TypeError):health['warnings'].append('Invalid daily results update timestamp')
        health['state']='warning' if health['warnings'] else 'ok'
    return health


def dashboard_record_health(root,frame,now):
    """Read daily update status without changing any record or source file."""
    root=Path(root)
    try:
        saved=json.loads((root/'output/tracked_record_status.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):saved={}
    try:
        days=pd.read_csv(root/'data/nba_data.csv',usecols=['game_date']).game_date.dropna().astype(str).unique()
    except (OSError,ValueError):days=[]
    return record_health(frame,days,now,saved)
