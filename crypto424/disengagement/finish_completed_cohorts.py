"""Deadline snapshot of fully observed cohorts using local data only.

Explicitly excludes prior-hour traffic. No remote scans, LLM calls, or minute
price downloads. Incomplete months never contribute inactivity labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from .project_paths import CAUSAL_DATA,PROJECT_ROOT,REPORTS_DIR
from .causal_ml import BASELINE
from .causal_support import clean_text,market_candidates
from .rolling_disengagement import build_outcomes
from .community_causal import all_pairs
from .expand_community_sample import complete_source,combine_unique,write_json


def local_frame(data,prices):
    data=Path(data)
    cfg=json.loads((data/'config.json').read_text())
    if cfg['subreddit']!='bitcoin' or cfg['lookback_days']!=90 or cfg['followup_days']!=120:
        raise ValueError('Deadline comparison requires matching subreddit/lookback/follow-up.')
    f=pd.read_parquet(data/'user_features.parquet')
    if not f.observation_complete.fillna(False).all():raise ValueError('Source observation incomplete.')
    lookup=pd.read_parquet(data/'private_user_lookup.parquet')
    events=pd.read_parquet(data/'user_events.parquet')
    prior=[c for c in BASELINE if c.startswith('prior_') and c not in ['prior30d_return','prior_hour_distinct_authors']]
    table=f[['user_id','entry_utc','first_target_event_type']+prior].copy()
    outcome=build_outcomes(events,lookup,f,cfg['subreddit'])
    table=table.merge(outcome,on='user_id',validate='one_to_one')
    own=events.loc[events.subreddit.str.lower().eq(cfg['subreddit'])].merge(
        lookup[['author','user_id','entry_utc']],on='author',validate='many_to_one')
    own=own.loc[own.created_utc.ge(own.entry_utc)].sort_values(['created_utc','id'])
    first=own.drop_duplicates('user_id').copy()
    analyzer=SentimentIntensityAnalyzer()
    text=first.text.map(clean_text)
    first['initial_sentiment']=text.map(lambda t:analyzer.polarity_scores(t)['compound'] if t else np.nan)
    table=table.merge(first[['user_id','initial_sentiment']],on='user_id',how='left',validate='one_to_one')
    dt=pd.to_datetime(table.entry_utc,unit='s',utc=True);hour=dt.dt.hour+dt.dt.minute/60+dt.dt.second/3600
    table['entry_hour_sin']=np.sin(2*np.pi*hour/24);table['entry_hour_cos']=np.cos(2*np.pi*hour/24)
    table['entry_weekday_sin']=np.sin(2*np.pi*dt.dt.dayofweek/7);table['entry_weekday_cos']=np.cos(2*np.pi*dt.dt.dayofweek/7)
    table['entry_day_index']=table.entry_utc/86400
    table['initial_is_submission']=table.first_target_event_type.eq('submission').astype(int)
    daily=market_candidates(f,prices)[['user_id','prior30d_return']]
    table=table.merge(daily,on='user_id',validate='one_to_one')
    table['prior_hour_distinct_authors']=np.nan
    pairs=all_pairs(data)
    table['canonical_reply_count']=table.user_id.map(pairs.groupby('user_id').size()).fillna(0).astype(int)
    table['source_observation_complete']=True
    table['entry_cohort']=cfg['cohort'];table['expansion_source']='complete_cohort_deadline_snapshot'
    return table,lookup[['user_id','author']]


def prepare_completed(root):
    root=Path(root);plan=json.loads((root/'expansion_plan.json').read_text())
    selected=[i for i in plan['cohorts'] if complete_source(i['data'])]
    if not selected:raise ValueError('No fully observed cohorts yet. Keep extracting until at least one is complete.')
    pricepath=CAUSAL_DATA/'btc_daily_prices.csv'
    if not pricepath.exists():raise ValueError('Daily-price cache missing; deadline mode will not download it.')
    prices=pd.read_csv(pricepath);prices['date']=pd.to_datetime(prices.date,utc=True)
    frames=[];authors=[]
    for item in selected:
        print('Preparing completed cohort locally:',item['month'],flush=True)
        table,lookup=local_frame(item['data'],prices);frames.append(table);authors.append(lookup)
    combined,duplicates=combine_unique(frames,authors)
    out=root/'completed_snapshot';out.mkdir(exist_ok=True)
    path=out/'combined_analysis_table.parquet';tmp=path.with_suffix('.tmp');combined.to_parquet(tmp,index=False);tmp.replace(path)
    status={'status':'complete','scope':'Only fully observed cohorts at snapshot time; not the entire12000-user plan',
        'created_utc':datetime.now(timezone.utc).isoformat(),'unique_users':len(combined),
        'sampled_rows_before_deduplication':sum(map(len,frames)),'repeat_authors_excluded':duplicates,
        'included_months':[i['month'] for i in selected],
        'excluded_incomplete_months':[i['month'] for i in plan['cohorts'] if i not in selected],
        'by_month':combined.entry_cohort.value_counts().sort_index().to_dict(),
        'table_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'omitted_baseline_controls':['prior_hour_distinct_authors'],
        'new_remote_scans':0,'new_llm_calls':0,'negative_treatment_available':False,
        'limitation':'Completed early months alone do not establish a rally-versus-calm comparison. Omitted traffic may confound replies and inactivity.'}
    write_json(out/'combined_status.json',status)
    # Counts are diagnostic preparation only, not an actual-data model fit.
    combined['experience_group']=pd.cut(combined.prior_active_days,[-1,0,7,30,float('inf')],labels=['0','1–7','8–30','31+'])
    combined['no_reply']=combined.canonical_reply_count.eq(0)
    counts=combined.groupby(['experience_group','no_reply'],observed=True).size().unstack(fill_value=0)
    counts.to_csv(out/'group_counts.csv');print(counts.to_string(),flush=True)
    print(json.dumps(status,indent=2),flush=True)
    return path


def finish(root,prepare_only=False):
    path=prepare_completed(root)
    if prepare_only:return
    subprocess.run([sys.executable,'-m', 'crypto424.disengagement.binary_community_analysis',
        'no-reply','--table',str(path),'--omit-traffic','--cate-by','prior-activity',
        '--output',str(REPORTS_DIR/'community_binary/completed_tonight_no-reply')],cwd=Path(__file__).resolve().parents[2],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=CAUSAL_DATA/'expansion_12000_v1')
    p.add_argument('--omit-traffic',action='store_true',required=True)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args();finish(args.root,prepare_only=args.prepare_only)


if __name__=='__main__':main()
