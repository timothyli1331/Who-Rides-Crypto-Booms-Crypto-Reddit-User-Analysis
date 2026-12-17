"""Resumable 12-month expansion; no work starts unless extract/prepare/all selected.

Original cohort, annotation files and pilot remain untouched. Negative-treatment
labeling is not automatically expanded. All models remain exploratory.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime,timezone
import pandas as pd
from .project_paths import PROJECT_ROOT,CAUSAL_DATA,DEPARTURE_DATA,REPORTS_DIR

BASE=Path(__file__).resolve().parent


def write_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def complete_source(path):
    state=Path(path)/'run_status.json'
    if not state.exists():return False
    status=json.loads(state.read_text())
    return status.get('status')=='complete' and status.get('observation_complete') and not status.get('synthetic')


def make_plan(root,per_month=1000):
    if per_month<1:raise ValueError('Choose positive users per month.')
    cfg=json.loads((DEPARTURE_DATA/'config.json').read_text())
    months=[str(p) for p in pd.period_range('2017-11','2018-10',freq='M')]
    items=[]
    for month in months:
        reuse=(month==cfg['cohort'] and cfg['subreddit']=='bitcoin' and cfg['sample_users']==per_month
            and cfg['lookback_days']==90 and cfg['followup_days']==120 and complete_source(DEPARTURE_DATA))
        data=DEPARTURE_DATA if reuse else root/'cohorts'/month
        metrics=CAUSAL_DATA if reuse else data/'causal'
        cmd=None if reuse else [sys.executable,'-m', 'crypto424.disengagement.departure','--subreddit','bitcoin',
            '--cohort',month,'--sample-users',str(per_month),'--lookback-days','90','--followup-days','120',
            '--seed','424','--output',str(data)]
        items.append({'month':month,'requested_users':per_month,'data':str(data),'metrics':str(metrics),
            'reuse_existing':bool(reuse),'command':cmd})
    return {'version':1,'requested_rows_before_deduplication':12*per_month,'months':months,
        'sample_users_per_month':per_month,'seed':424,'lookback_days':90,'followup_days':120,
        'duplicate_rule':'Keep earliest selected entry per author across cohorts; pseudonymous IDs retained.',
        'scope':'No-reply analysis first. New cohorts need new source and traffic scans; no LLM requests.',
        'cohorts':items}


def extraction_failure_detail(data,logpath,started_at,log_offset=0):
    """Expose this attempt's error; never report a stale prior last_error.json."""
    from .departure import safe_error_message
    error=Path(data)/'last_error.json'
    if error.exists() and error.stat().st_mtime>=started_at:
        try:
            record=json.loads(error.read_text())
            detail=': '.join(str(record[k]) for k in ['stage','source','error_type','error_message'] if record.get(k))
            if detail:return safe_error_message(detail)
        except (ValueError,OSError):pass
    logpath=Path(logpath)
    if logpath.exists():
        with logpath.open('rb') as log:
            log.seek(max(log_offset,logpath.stat().st_size-16384))
            lines=log.read().decode('utf-8','replace').splitlines()
        if lines:return safe_error_message('\n'.join(lines[-8:]))
    return 'No diagnostic output from this attempt; child process may have been interrupted or terminated.'


def extract(plan,root):
    logdir=root/'logs';logdir.mkdir(exist_ok=True)
    for item in plan['cohorts']:
        data=Path(item['data'])
        if complete_source(data):
            config=json.loads((data/'config.json').read_text())
            if config.get('sample_users')!=item['requested_users']:raise ValueError('Completed cohort size configuration mismatch.')
            print('Reusing completed cohort:',item['month'],flush=True);continue
        if item['reuse_existing']:raise ValueError('Original source no longer complete.')
        logpath=logdir/(item['month']+'_extract.log')
        write_json(root/'extraction_status.json',{'status':'running','current_month':item['month'],'log':str(logpath)})
        print('Extracting',item['month'],'log:',logpath,flush=True)
        log_offset=logpath.stat().st_size if logpath.exists() else 0
        started_at=time.time()
        with logpath.open('a',buffering=1) as log:
            code=subprocess.run(item['command'],cwd=Path(__file__).resolve().parents[2],stdout=log,stderr=subprocess.STDOUT).returncode
        if code or not complete_source(data):
            detail=extraction_failure_detail(data,logpath,started_at,log_offset)
            write_json(root/'extraction_status.json',{'status':'incomplete','failed_month':item['month'],'exit_code':code,'underlying_error':detail})
            raise RuntimeError('Extraction stopped for '+item['month']+' (exit '+str(code)+').\n'+detail+'\nLog: '+str(logpath)+'\nCompleted checkpoints are preserved. Fix the cause, then rerun the same expansion command.')
    write_json(root/'extraction_status.json',{'status':'complete','cohorts':len(plan['cohorts'])})


def preparation_signature(data):
    h=hashlib.sha256()
    for p in [data/'user_features.parquet',data/'config.json',CAUSAL_DATA/'metric_decisions.json',
              Path(__file__),BASE/'community_causal.py',BASE/'prepare_dag_analysis.py',
              BASE/'causal_support.py',BASE/'build_causal_dataset.py',BASE/'rolling_disengagement.py']:
        h.update(p.read_bytes())
    return h.hexdigest()


def combine_unique(frames,authors):
    combined=pd.concat(frames,ignore_index=True)
    identities=pd.concat(authors,ignore_index=True)
    if identities.user_id.duplicated().any():raise ValueError('Pseudonymous user ID collision across cohorts.')
    combined=combined.merge(identities[['user_id','author']],on='user_id',validate='one_to_one')
    before=len(combined)
    combined['author']=combined.author.str.lower()
    combined=combined.sort_values(['entry_utc','user_id']).drop_duplicates('author',keep='first')
    return combined.drop(columns='author').reset_index(drop=True),before-len(combined)


def prepare(plan,root):
    from .causal_support import prepare as prepare_text
    from .causal_traffic import run as prepare_traffic
    from .build_causal_dataset import build
    from .community_causal import all_pairs
    frames=[];authors=[]
    for item in plan['cohorts']:
        data=Path(item['data']);out=Path(item['metrics'])
        if not complete_source(data):raise ValueError('Finish extract first; incomplete month '+item['month'])
        features=pd.read_parquet(data/'user_features.parquet')
        if not features.observation_complete.fillna(False).all():raise ValueError('Incomplete source features.')
        print('Preparing',item['month'],flush=True)
        if not item['reuse_existing']:
            out.mkdir(exist_ok=True)
            signature=preparation_signature(data);marker=out/'expansion_prepared_status.json'
            cached=json.loads(marker.read_text()) if marker.exists() else {}
            tablepath=out/'dag_analysis_table.parquet'
            ready=(cached.get('signature')==signature and tablepath.exists() and
                   cached.get('table_sha256')==hashlib.sha256(tablepath.read_bytes()).hexdigest())
            if not ready:
                shutil.copy2(CAUSAL_DATA/'metric_decisions.json',out/'metric_decisions.json')
                prices=CAUSAL_DATA/'btc_daily_prices.csv'
                if not prices.exists():raise ValueError('Original daily price cache missing; prepare it before expansion.')
                shutil.copy2(prices,out/'btc_daily_prices.csv')
                # VADER/keyword measurement is local. Minute-price downloads and
                # contextual LLM inference are unnecessary for no-reply analysis.
                prepare_text(data,out,fetch_prices=False)
                traffic=out/'traffic_status.json';trafficfile=out/'pre_entry_traffic.parquet'
                traffic_ok=traffic.exists() and trafficfile.exists() and json.loads(traffic.read_text()).get('status')=='complete'
                if traffic_ok:
                    ids=pd.read_parquet(trafficfile,columns=['user_id']).user_id
                    traffic_ok=set(ids)==set(features.user_id) and not ids.duplicated().any()
                if not traffic_ok:prepare_traffic(data,out)
                build(data,out)
                write_json(marker,{'signature':signature,'table_sha256':hashlib.sha256(tablepath.read_bytes()).hexdigest()})
        table=pd.read_parquet(out/'dag_analysis_table.parquet')
        if table.prior_hour_distinct_authors.isna().any():raise ValueError('Traffic incomplete for '+item['month'])
        pairs=all_pairs(data)
        table['canonical_reply_count']=table.user_id.map(pairs.groupby('user_id').size()).fillna(0).astype(int)
        table['entry_cohort']=item['month'];table['source_observation_complete']=True
        table['expansion_source']='original_complete_cohort' if item['reuse_existing'] else 'expanded_complete_cohort'
        frames.append(table)
        lookup=pd.read_parquet(data/'private_user_lookup.parquet')
        authors.append(lookup[['user_id','author']])
    combined,duplicates=combine_unique(frames,authors)
    path=root/'combined_analysis_table.parquet';tmp=path.with_suffix('.tmp');combined.to_parquet(tmp,index=False);tmp.replace(path)
    status={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
        'requested_rows':plan['requested_rows_before_deduplication'],'sampled_rows_before_deduplication':sum(map(len,frames)),
        'unique_users':len(combined),'repeat_authors_excluded':duplicates,
        'by_month':combined.entry_cohort.value_counts().sort_index().to_dict(),
        'cohort_months':plan['months'],'table_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'negative_treatment_labels_expanded':False,'minute_market_exposure_downloaded':False,
        'llm_calls':0,'note':'Local sentiment and pre-entry daily returns prepared. No ATE/CATE fit in preparation stage.'}
    write_json(root/'combined_status.json',status);print(json.dumps(status,indent=2))


def analyze(root):
    cmd=[sys.executable,'-m', 'crypto424.disengagement.binary_community_analysis','no-reply','--table',str(root/'combined_analysis_table.parquet'),
         '--cate-by','prior-activity','--output',str(REPORTS_DIR/'community_binary'/root.name/'no-reply')]
    subprocess.run(cmd,cwd=Path(__file__).resolve().parents[2],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['plan','extract','prepare','analyze','all','tonight'],nargs='?',default='plan')
    p.add_argument('--root',type=Path,default=CAUSAL_DATA/'expansion_12000_v1')
    p.add_argument('--per-month',type=int,default=1000)
    p.add_argument('--omit-traffic',action='store_true',help='Required for tonight: explicitly omit preceding-hour traffic to avoid fresh archive scans.')
    p.add_argument('--allow-low-disk',action='store_true',help='Disable the512MiB free-space guard for extraction and traffic preparation; preserves checkpoint identity.')
    args=p.parse_args();root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    if args.stage=='tonight' and not args.omit_traffic:
        p.error('Tonight uses a different adjustment set: pass --omit-traffic explicitly.')
    if args.allow_low_disk:
        os.environ['COS424_ALLOW_LOW_DISK']='1'
        print('Low-disk override enabled. Checkpoints and output/temp caps are unchanged.',flush=True)
    write_json(root/'resource_policy.json',{'allow_low_disk':os.environ.get('COS424_ALLOW_LOW_DISK')=='1',
        'output_and_temp_caps_preserved':True})
    plan=make_plan(root,args.per_month);planpath=root/'expansion_plan.json'
    if planpath.exists() and json.loads(planpath.read_text())!=plan:
        raise ValueError('Expansion configuration changed; use a new --root to preserve checkpoints.')
    write_json(planpath,plan)
    if args.stage=='plan':print(json.dumps(plan,indent=2));return
    with (root/'expansion.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Expansion already active; do not start a duplicate.') from None
        if args.stage=='tonight':
            from .finish_completed_cohorts import finish
            finish(root)
            return
        if args.stage in ['extract','all']:extract(plan,root)
        if args.stage in ['prepare','all']:prepare(plan,root)
        if args.stage in ['analyze','all']:analyze(root)


if __name__=='__main__':main()
