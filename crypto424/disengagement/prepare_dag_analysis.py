"""Build DAG-aligned rolling outcomes and baseline controls from existing data."""
import json
import numpy as np
import pandas as pd
from .project_paths import DEPARTURE_DATA, CAUSAL_DATA
from .rolling_disengagement import build_outcomes
from .causal_support import atomic_parquet
from .connection_measure import select_connection_measure


def prepare(data_dir=DEPARTURE_DATA, out=CAUSAL_DATA):
    features=pd.read_parquet(data_dir/'user_features.parquet')
    events=pd.read_parquet(data_dir/'user_events.parquet')
    lookup=pd.read_parquet(data_dir/'private_user_lookup.parquet')
    sub=json.loads((data_dir/'config.json').read_text())['subreddit']
    outcome=build_outcomes(events,lookup,features,sub)
    atomic_parquet(outcome,out/'rolling_disengagement_outcomes.parquet')
    table=pd.read_parquet(out/'mechanism_analysis_table.parquet')
    # Legacy outcome columns are retained in the older table, never used here.
    table=table.drop(columns=[c for c in table if c.startswith('outcome_days')])
    table=table.merge(outcome,on='user_id',validate='one_to_one')
    own=events.loc[events.subreddit.str.lower().eq(sub.lower())].merge(lookup,on='author',validate='many_to_one')
    own=own.loc[own.created_utc.ge(own.entry_utc)].sort_values(['created_utc','id'])
    first=own.drop_duplicates('user_id').merge(pd.read_parquet(out/'event_sentiment.parquet')[['id','vader_compound']],on='id',how='left',validate='many_to_one')
    first=first[['user_id','id','vader_compound']].rename(columns={'id':'initial_contribution_id','vader_compound':'initial_sentiment'})
    table=table.merge(first,on='user_id',how='left',validate='one_to_one')
    participation=features[['user_id','d3_target_comments','d3_target_posts','d30_target_comments','d30_target_posts']].copy()
    participation['early_participation_days0_3']=participation.d3_target_comments+participation.d3_target_posts
    participation['later_participation_days3_30']=participation.d30_target_comments+participation.d30_target_posts-participation.early_participation_days0_3
    table=table.merge(participation[['user_id','early_participation_days0_3','later_participation_days3_30']],on='user_id',validate='one_to_one')
    dt=pd.to_datetime(table.entry_utc,unit='s',utc=True)
    hour=dt.dt.hour+dt.dt.minute/60+dt.dt.second/3600
    table['entry_hour_sin']=np.sin(2*np.pi*hour/24);table['entry_hour_cos']=np.cos(2*np.pi*hour/24)
    table['entry_weekday_sin']=np.sin(2*np.pi*dt.dt.dayofweek/7);table['entry_weekday_cos']=np.cos(2*np.pi*dt.dt.dayofweek/7)
    table['entry_day_index']=table.entry_utc/86400
    table['initial_is_submission']=table.first_target_event_type.eq('submission').astype(int)
    table['prior30d_return']=table.bubble_candidate_prior30d_return_daily_close
    traffic=out/'pre_entry_traffic.parquet'
    traffic_status=out/'traffic_status.json'
    if traffic.exists() and traffic_status.exists() and json.loads(traffic_status.read_text()).get('status')=='complete':
        table=table.merge(pd.read_parquet(traffic),on='user_id',how='left',validate='one_to_one')
    else:table['prior_hour_distinct_authors']=np.nan
    table=select_connection_measure(table,out)
    atomic_parquet(table,out/'dag_analysis_table.parquet')
    table.to_csv(out/'dag_analysis_table.csv',index=False)
    from .causal_ml import readiness
    readiness(table).to_csv(out/'dag_readiness.csv',index=False)
    summary={'users':len(table),'disengaged90_by_horizon':int(table.disengaged90_by_horizon.eq(1).sum()),
        'no_event_within_observed_horizon':int(table.disengaged90_by_horizon.eq(0).sum()),
        'unknown_outcome':int(table.disengaged90_by_horizon.isna().sum()),
        'followup_days':sorted(table.outcome_followup_days.unique().tolist()),
        'definition':'First 90-day spell without posts or comments in target subreddit; every contribution before deadline resets clock.',
        'no_event_interpretation':'No first 90-day spell by this horizon, not a claim of permanent retention.',
        'traffic_ready':bool(table.prior_hour_distinct_authors.notna().all()),
        'connection_measure_source':table.connection_measure_source.iloc[0] if len(table) else None,
        'connection_measure_status':table.connection_measure_status.iloc[0] if len(table) else None,
        'causal_identification_approved':False}
    (out/'dag_analysis_status.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2));return table


if __name__=='__main__':prepare()
