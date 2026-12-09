"""Audit issued-pick membership and grades without selecting or inventing cards."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import pandas as pd


def normalize(value):
    value=unicodedata.normalize('NFKD',str(value)).encode('ascii','ignore').decode()
    return re.sub(r'[^a-z0-9 ]','',value.lower()).strip()


def key(row, day=None):
    return (str(day or row['game_date'])[:10], normalize(row['player']),
            str(row['prop']).upper(), str(row['direction']).upper(),float(row['line']))


def audit(root, start='2026-10-26'):
    """Compare all saved season picks with archive union and independent box outcomes."""
    root=Path(root)
    source=root/'output/picks_history.csv'; box_source=root/'data/nba_data.csv'
    history=pd.read_csv(source,keep_default_na=False)
    history=history.loc[history.game_date.ge(start)].copy()
    archives={}; archive_files=[]; after_last=[]
    last=history.game_date.max()
    for path in sorted((root/'output/archive').glob('*/picks_*.csv')):
        day=path.parent.name
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',day) or day < start: continue
        frame=pd.read_csv(path,keep_default_na=False)
        archive_files.append({'path':str(path.relative_to(root)),'rows':len(frame),
                              'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        if day > last: after_last.append({'date':day,'path':str(path.relative_to(root)),'rows':len(frame)})
        for row in frame.to_dict('records'):
            archives.setdefault(key(row,day),[]).append(str(path.relative_to(root)))
    boxes=pd.read_csv(box_source,low_memory=False)
    boxes['date']=pd.to_datetime(boxes.game_date,errors='raise').dt.strftime('%Y-%m-%d')
    boxes['name']=boxes.player.map(normalize)
    grouped={(day,name):f for (day,name),f in boxes.groupby(['date','name'])}
    dates=set(boxes.date)
    components={'PTS':['pts'],'TRB':['trb'],'AST':['ast'],'STL':['stl'],'BLK':['blk'],
                'TOV':['tov'],'PRA':['pts','trb','ast'],'PR':['pts','trb'],'PA':['pts','ast'],'RA':['trb','ast']}
    evidence=[]
    for row in history.to_dict('records'):
        identity=key(row); day,name,prop,direction,line=identity
        matches=grouped.get((day,name));actual=None
        if day not in dates: checked='UNVERIFIED_MISSING_DATE'
        elif matches is None: checked='DNP'
        elif len(matches)!=1: checked='UNVERIFIED_DUPLICATE_BOX'
        elif prop not in components: checked='UNVERIFIED_PROP'
        else:
            values=[pd.to_numeric(pd.Series([matches.iloc[0][c]]),errors='coerce').iloc[0] for c in components[prop]]
            if any(pd.isna(v) for v in values): checked='UNVERIFIED_STAT'
            else:
                actual=float(sum(values))
                checked='PUSH' if actual==line else ('WIN' if (actual>line)==(direction=='OVER') else 'LOSS')
        published=row.get('published_at','');tip=row.get('commence_time','')
        timing='missing timestamp evidence'
        if published and tip:
            stamp=pd.Timestamp(published)
            if stamp.tzinfo is None:stamp=stamp.tz_localize('America/Chicago')
            tip_stamp=pd.Timestamp(tip)
            if tip_stamp.tzinfo is None:tip_stamp=tip_stamp.tz_localize('UTC')
            timing='pre-tip' if stamp < tip_stamp else 'at/after tip'
        evidence.append(dict(game_date=day,player=row['player'],prop=prop,direction=direction,line=line,
            stored_result=row['result'],checked_result=checked,checked_actual=actual,
            archives=archives.get(identity,[]),timing=timing))
    identities=[key(row) for row in history.to_dict('records')]
    counts=history.result.value_counts().to_dict()
    daily=[]
    for day,frame in history.groupby('game_date',sort=True):
        c=frame.result.value_counts();daily.append(dict(date=day,picks=len(frame),w=int(c.get('WIN',0)),
            l=int(c.get('LOSS',0)),dnp=int(c.get('DNP',0)),push=int(c.get('PUSH',0))))
    return dict(scope='Saved published season picks; not a reconstructed top-10 strategy or actual ticket ledger',
        start=str(history.game_date.min()),last_published_slate=last,
        record=dict(w=int(counts.get('WIN',0)),l=int(counts.get('LOSS',0)),dnp=int(counts.get('DNP',0)),
                    push=int(counts.get('PUSH',0)),rows=len(history)),
        duplicate_history_keys=len(identities)-len(set(identities)),
        missing_archive_keys=sum(not item['archives'] for item in evidence),
        archive_only_keys=len(set(archives)-set(identities)),
        archive_unique_season_picks=len(archives),
        grading_conflicts=[item for item in evidence if item['stored_result']!=item['checked_result']],
        timing_counts=pd.Series([item['timing'] for item in evidence]).value_counts().to_dict(),
        days_over_ten=[item for item in daily if item['picks']>10],daily=daily,
        post_last_published_exports=after_last,
        source_hashes={'picks_history.csv':hashlib.sha256(source.read_bytes()).hexdigest(),
                       'nba_data.csv':hashlib.sha256(box_source.read_bytes()).hexdigest()},
        archive_files=archive_files,picks=evidence,
        limitations=['Grades independently recomputed against local box-score cache, not newly fetched official data.',
            'DNP means player absent from that completed date in the stored box-score feed, following the existing rule.',
            f"{sum(item['timing']=='missing timestamp evidence' for item in evidence)} picks lack a complete published-at/tip timestamp pair; archive membership still exists.",
            'Candidate rankings reconstructed later are not evidence those exact cards were published.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=audit(args.root)
    with args.output.open('x',encoding='utf-8') as handle:json.dump(report,handle,indent=2,allow_nan=False)
    print(json.dumps({k:report[k] for k in ['record','last_published_slate','missing_archive_keys',
        'archive_only_keys','duplicate_history_keys','grading_conflicts','timing_counts','days_over_ten']},indent=2))
    if report['grading_conflicts'] or report['missing_archive_keys'] or report['archive_only_keys']:raise SystemExit(1)

if __name__=='__main__':main()
