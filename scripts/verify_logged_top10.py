"""Prove the logged confidence-rule record using retained pre-tip inputs and raw outcomes."""
from __future__ import annotations
import argparse,gzip,hashlib,io,json,re,sys,unicodedata
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def name_key(value):
    value=unicodedata.normalize('NFKD',str(value)).encode('ascii','ignore').decode()
    return re.sub(r'[^a-z0-9 ]','',value.lower()).strip()


def contract(row):
    return (str(row['game_date']),name_key(row['player']),str(row['prop']).upper(),
            str(row['direction']).upper(),float(row['line']))


def first_morning_inputs(root,start='2026-11-25'):
    """Use only independently timestamped retained blobs, never mutable current files."""
    directory=root/'.retained_versions/records'/hashlib.sha256(b'output/candidates_latest.csv').hexdigest()
    records=sorted([json.loads(p.read_text(encoding='utf-8')) for p in directory.glob('*.json')],
                   key=lambda row:pd.Timestamp(row['preserved_at']))
    days={}
    for record in records:
        observed=pd.Timestamp(record['preserved_at']);local=observed.tz_convert('America/Chicago')
        day=local.strftime('%Y-%m-%d')
        if day<start or day in days or (local.hour,local.minute)<(7,30):continue
        raw=gzip.decompress((root/'.retained_versions/objects'/(record['sha256']+'.gz')).read_bytes())
        if hashlib.sha256(raw).hexdigest()!=record['sha256']:raise ValueError('Retained source checksum mismatch')
        f=pd.read_csv(io.BytesIO(raw),keep_default_na=False)
        if f.empty:continue
        quote=pd.to_datetime(f.line_snapshot_ts,utc=True,errors='coerce',format='mixed')
        tip=pd.to_datetime(f.commence_time,utc=True,errors='coerce',format='mixed')
        conf=pd.to_numeric(f.confidence,errors='coerce')
        valid=(quote.dt.tz_convert('America/Chicago').dt.strftime('%Y-%m-%d').eq(day)
               & quote.le(observed) & tip.gt(observed) & conf.notna())
        f=f.loc[valid].copy();f['confidence']=conf.loc[f.index]
        f['_name']=f.player.astype(str).str.casefold().str.strip()
        f=f.sort_values(['confidence','_name','prop','direction','line'],
                        ascending=[False,True,True,True,True],kind='stable').drop_duplicates(['_name','prop'])
        chosen=f.head(10).drop(columns='_name').copy()
        if chosen.empty:continue
        minimum=float(chosen.confidence.min())
        if len(f.loc[f.confidence.ge(minimum)])>len(chosen):raise ValueError('Ambiguous cutoff confidence tie requires explicit resolution')
        chosen['game_date']=day;chosen['source_sha256']=record['sha256']
        chosen['snapshot_recorded_at']=observed.isoformat()
        chosen['confidence_rank']=range(1,len(chosen)+1)
        days[day]=chosen
    return pd.concat(days.values(),ignore_index=True)


def grade_independently(frame,raw_boxes,today):
    """Evaluate saved line/direction directly; do not call production grading or use saved results."""
    boxes=raw_boxes.copy()
    boxes['_date']=pd.to_datetime(boxes.game_date,errors='raise').dt.strftime('%Y-%m-%d')
    boxes['_name']=boxes.player.map(name_key)
    groups={(day,name):f for (day,name),f in boxes.groupby(['_date','_name'])}
    dates=set(boxes._date)
    parts={'PTS':['pts'],'TRB':['trb'],'AST':['ast'],'STL':['stl'],'BLK':['blk'],'TOV':['tov'],
           'PRA':['pts','trb','ast'],'PR':['pts','trb'],'PA':['pts','ast'],'RA':['trb','ast']}
    checked=[]
    for row in frame.to_dict('records'):
        day=str(row['game_date']);tip=pd.Timestamp(row['commence_time']);stamp=pd.Timestamp(row['snapshot_recorded_at'])
        if not stamp<tip:raise ValueError('Source was recorded at/after tip')
        found=groups.get((day,name_key(row['player'])));actual=None
        if day>=today or day not in dates:result='PENDING'
        elif found is None:result='DNP'
        else:
            if len(found)!=1:raise ValueError('Ambiguous box-score match')
            values=[pd.to_numeric(pd.Series([found.iloc[0][col]]),errors='raise').iloc[0] for col in parts[str(row['prop']).upper()]]
            if any(pd.isna(v) for v in values):raise ValueError('Missing actual stat')
            actual=float(sum(values));line=float(row['line'])
            result='PUSH' if actual==line else ('WIN' if (actual>line)==(str(row['direction']).upper()=='OVER') else 'LOSS')
        row.update(result=result,actual=actual,pre_tip_verified=True)
        checked.append(row)
    return pd.DataFrame(checked)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json',type=Path,required=True);parser.add_argument('--csv',type=Path,required=True)
    args=parser.parse_args()
    if args.json.exists() or args.csv.exists():raise FileExistsError('Preserve prior verification records')
    baseline=json.loads((ROOT/'output/published_record_audit_20261203.json').read_text())
    for filename,key in [('output/picks_history.csv','picks_history.csv'),('data/nba_data.csv','nba_data.csv')]:
        if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()!=baseline['source_hashes'][key]:
            raise ValueError('Baseline audit inputs changed; repeat its audit first')
    if baseline['grading_conflicts'] or baseline['missing_archive_keys'] or baseline['archive_only_keys']:
        raise ValueError('Baseline verification did not pass')
    selected=first_morning_inputs(ROOT)
    checked=grade_independently(selected,pd.read_csv(ROOT/'data/nba_data.csv',low_memory=False),
                               pd.Timestamp.now(tz='America/Chicago').strftime('%Y-%m-%d'))
    # Cross-check the independent result against the dashboard implementation.
    from scripts.build_dashboard import Paths,load_picks,confidence_preview_history
    paths=Paths(ROOT);existing=load_picks(paths)
    displayed=confidence_preview_history(paths,existing)
    displayed=displayed[displayed.record_source.eq('recovered_top10_confidence')]
    expected={contract(row):row for row in checked.to_dict('records')}
    actual={contract(row):row for row in displayed.to_dict('records')}
    if expected.keys()!=actual.keys():raise ValueError('Dashboard selection membership mismatch')
    for key,row in expected.items():
        result='PENDING' if pd.isna(actual[key]['result']) else actual[key]['result']
        if result!=row['result'] or float(actual[key]['confidence'])!=float(row['confidence']):
            raise ValueError('Dashboard grade/confidence mismatch')
    counts=checked.result.value_counts().to_dict();original=baseline['record']
    combined=dict(w=original['w']+int(counts.get('WIN',0)),l=original['l']+int(counts.get('LOSS',0)),
                  dnp=original['dnp']+int(counts.get('DNP',0)),pending=int(counts.get('PENDING',0)))
    columns=['game_date','player','prop','direction','line','confidence','confidence_rank',
             'snapshot_recorded_at','commence_time','source_sha256','result','actual','pre_tip_verified']
    checked[columns].to_csv(args.csv,index=False,mode='x')
    daily=[dict(date=day,**g.result.value_counts().to_dict()) for day,g in checked.groupby('game_date')]
    report=dict(policy='Continue saved historical tracked cards, then highest 10 original confidence scores from first retained daily snapshot at/after 07:30 Chicago; no outcome-based ranking.',
        baseline=original,baseline_evidence='output/published_record_audit_20261203.json',
        additional_counts=counts,combined_record=combined,daily=daily,pre_tip_rows_verified=len(checked),
        source_checksums_verified=True,cutoff_ties=0,dashboard_membership_confidence_and_grades_match=True,
        ledger=str(args.csv),limitations=['Earlier saved historical daily counts varied; not uniformly ten picks per day.',
            'Outcome verification uses the saved local final-box-score feed; DNP follows the existing absent-player convention.',
            'This is performance of logged pregame picks under the stated ranking rule, not a betting-ticket or proof-of-page-view record.'])
    with args.json.open('x',encoding='utf-8') as out:json.dump(report,out,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
