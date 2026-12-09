"""Recover fixed daily top-confidence cards from retained pregame snapshots."""
from __future__ import annotations
import gzip
import hashlib
import io
import json
from pathlib import Path
import pandas as pd

START = '2026-11-25'

def select_top10(frame, captured_at):
    """Rank saved pregame confidence only; outcomes never influence selection."""
    frame = frame.copy()
    captured = pd.Timestamp(captured_at)
    confidence = pd.to_numeric(frame['confidence'], errors='coerce')
    tip = pd.to_datetime(frame['commence_time'], utc=True, errors='coerce', format='mixed')
    frame = frame.loc[confidence.notna() & tip.notna() & tip.gt(captured)].copy()
    frame['confidence'] = confidence.loc[frame.index]
    frame['_player'] = frame.player.astype(str).str.casefold().str.strip()
    return (frame.sort_values(['confidence','_player','prop','direction','line'],
                             ascending=[False,True,True,True,True],kind='stable')
            .drop_duplicates(['_player','prop']).head(10).drop(columns='_player'))


def saved_daily_cards(root):
    """First saved morning snapshot per slate, fixed at original pregame ranks.

    The scheduled morning run starts at 07:30 Chicago. Overnight/afternoon runs
    never replace a day's card. Recovered cards are explicitly reconstructed,
    not falsely represented as cards that were published during research mode.
    """
    root = Path(root)
    relative = 'output/candidates_latest.csv'
    directory = root/'.retained_versions/records'/hashlib.sha256(relative.encode()).hexdigest()
    records = [json.loads(path.read_text(encoding='utf-8')) for path in directory.glob('*.json')]
    cards = {}
    for record in sorted(records,key=lambda row:row['preserved_at']):
        captured = pd.Timestamp(record['preserved_at'])
        local = captured.tz_convert('America/Chicago')
        day = local.strftime('%Y-%m-%d')
        if day < START or day in cards or (local.hour,local.minute) < (7,30):
            continue
        raw = gzip.decompress((root/'.retained_versions/objects'/(record['sha256']+'.gz')).read_bytes())
        if hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError('Retained confidence source checksum mismatch')
        frame = pd.read_csv(io.BytesIO(raw),keep_default_na=False)
        if frame.empty:
            continue
        required = {'confidence','commence_time','line_snapshot_ts','player','prop','direction','line'}
        if not required.issubset(frame):
            raise ValueError('Retained candidates snapshot lacks top-10 evidence')
        snapshots = pd.to_datetime(frame.line_snapshot_ts,utc=True,errors='coerce',format='mixed')
        frame = frame.loc[snapshots.dt.tz_convert('America/Chicago').dt.strftime('%Y-%m-%d').eq(day) & snapshots.le(captured)]
        selected = select_top10(frame,captured)
        if selected.empty:
            continue
        selected['game_date'] = day
        selected['record_source'] = 'recovered_top10_confidence'
        selected['card_captured_at'] = captured.isoformat()
        selected['card_source_sha256'] = hashlib.sha256(raw).hexdigest()
        selected['confidence_rank'] = range(1,len(selected)+1)
        cards[day] = selected
    return pd.concat(cards.values(),ignore_index=True) if cards else pd.DataFrame()
