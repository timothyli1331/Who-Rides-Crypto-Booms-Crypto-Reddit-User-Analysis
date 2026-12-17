from .project_paths import PROJECT_ROOT, DEPARTURE_DATA, CAUSAL_DATA, REPORTS_DIR
"""Join approved metric components and identify still-missing causal measurements."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd
from .causal_support import clean_text,atomic_parquet
BASE=Path(__file__).resolve().parent


def weighted_connection(no_reply,negative_fraction,weight):
    if weight is None:return np.nan
    if not 0<=weight<1:raise ValueError('Negative-reply weight must be below 1 so no reply scores more strongly.')
    return 1. if no_reply else float(weight*negative_fraction) if pd.notna(negative_fraction) else np.nan


def language_components(events,sentiment,lookup,subreddit):
    f=events.merge(lookup[['author','user_id','entry_utc']],on='author',how='inner',validate='many_to_one')
    f=f.loc[f.subreddit.eq(subreddit)&f.created_utc.ge(f.entry_utc)&f.created_utc.lt(f.entry_utc+30*86400)]
    f=f.merge(sentiment[['id','vader_compound']],on='id',how='left',validate='one_to_one')
    f['clean_text']=f.text.map(clean_text)
    f['negative_strength']=(-f.vader_compound).clip(lower=0)
    pattern=r"\b(?:loss|losses|lost|frustrat\w*|disappoint\w*|regret\w*|fed up|leaving|i quit|done with|never coming back|unsubscrib\w*|sold everything|sold all)\b"
    f['loss_frustration_regret_exit_candidate']=f.clean_text.map(lambda t: float(bool(re.search(pattern,t,re.I))) if t else np.nan)
    result=f.groupby('user_id').agg(first30d_target_text_events=('clean_text','count'),
       first30d_negative_vader_strength=('negative_strength','mean'),
       first30d_loss_frustration_regret_exit_keyword_share=('loss_frustration_regret_exit_candidate','mean')).reset_index()
    return result,f


def build(data_dir,out):
    choices=json.loads((out/'metric_decisions.json').read_text())
    f=pd.read_parquet(data_dir/'user_features.parquet')
    if not f.observation_complete.all():raise ValueError('Complete follow-up is required.')
    cols=['user_id','entry_utc','entry_datetime_utc','first_target_event_type','prior_reddit_comments','prior_reddit_posts',
      'prior_other_crypto_events','prior_active_days','prior_subreddits','outcome_days30_90_target_inactive','outcome_days30_90_category']
    table=f[cols].copy()
    connection=pd.read_parquet(out/'connection_metric_candidates.parquet')
    table=table.merge(connection,on='user_id',validate='one_to_one')
    prefix='first3d_all_early_contributions_'
    w=choices['connection'].get('negative_fraction_weight')
    table['connection_score']=table.apply(lambda r:weighted_connection(r[prefix+'no_reply'],r[prefix+'negative_tone_fraction'],w),axis=1)
    events=pd.read_parquet(data_dir/'user_events.parquet')
    sentiment=pd.read_parquet(out/'event_sentiment.parquet')
    lookup=pd.read_parquet(data_dir/'private_user_lookup.parquet')
    sub=json.loads((data_dir/'config.json').read_text())['subreddit']
    language,review=language_components(events,sentiment,lookup,sub)
    table=table.merge(language,on='user_id',how='left',validate='one_to_one')
    kw=choices['language'].get('keyword_weight');vw=choices['language'].get('vader_weight')
    if kw is not None and vw is not None:
        if not np.isclose(kw+vw,1) or min(kw,vw)<0:raise ValueError('Language weights must be nonnegative and sum to 1.')
        table['disappointment_language_score']=kw*table.first30d_loss_frustration_regret_exit_keyword_share+vw*table.first30d_negative_vader_strength
    else:table['disappointment_language_score']=np.nan
    method=choices['market'].get('exchange_reference_method')
    market_path=out/f'market_exposure_{method}.parquet' if method else None
    if market_path and market_path.exists():
        market=pd.read_parquet(market_path).drop(columns=['entry_utc'])
        table=table.merge(market,on='user_id',how='left',validate='one_to_one')
        table['market_exposure_status']='timestamp_specific_market_data_prepared'
    else:
        table['market_drop10_first30d']=pd.NA
        table['market_exposure_status']='awaiting_confirmed_timestamp_reference_or_market_download'
    daily=pd.read_parquet(out/'market_metric_candidates.parquet')
    table=table.merge(daily[['user_id','prior30d_return']].rename(columns={'prior30d_return':'bubble_candidate_prior30d_return_daily_close'}),on='user_id',how='left',validate='one_to_one')
    r=table.bubble_candidate_prior30d_return_daily_close
    table['entry_regime_candidate']=np.select([r.ge(.30),r.between(-.10,.10)],['rally','calm'],default='intermediate')
    table.loc[r.isna(),'entry_regime_candidate']='unknown'
    atomic_parquet(table,out/'mechanism_analysis_table.parquet');table.to_csv(out/'mechanism_analysis_table.csv',index=False)
    # A manageable human-review sheet; never overwrite labels already supplied.
    review_path=out/'language_validation_sample.csv'
    if not review_path.exists():
        sampled=[]
        for flag in [True,False]:
            stratum=review.loc[review.loss_frustration_regret_exit_candidate.eq(float(flag))]
            sampled.append(stratum.sample(n=min(60,len(stratum)),random_state=424))
        sheet=pd.concat(sampled).drop_duplicates('id')[['id','user_id','created_utc','text','vader_compound','loss_frustration_regret_exit_candidate']]
        for name in ['human_financial_loss','human_frustration_regret','human_exit_intent','human_speculative_motive','notes']:sheet[name]=''
        sheet.to_csv(review_path,index=False)
    # Keep legacy outcomes for reproducibility; the current analysis uses the
    # rolling-gap table produced below, never these fixed-window columns.
    status={'users':len(table),'outcome':'legacy fixed-window fields retained; use dag_analysis_table.parquet for current rolling 90-day outcome',
       'connection_score_ready':w is not None,'language_score_ready':kw is not None and vw is not None,
       'timestamp_market_ready':bool(market_path and market_path.exists()),
       'rally_calm_comparison_ready':False,'causal_effects_estimated':False,
       'note':'Prepared components are not identified causal effects; additional cohorts, measurement validation and identification checks remain necessary.'}
    (out/'mechanism_table_status.json').write_text(json.dumps(status,indent=2)+'\n')
    from .prepare_dag_analysis import prepare
    prepare(data_dir,out)
    print(json.dumps(status,indent=2));return table


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=DEPARTURE_DATA);p.add_argument('--output',type=Path,default=CAUSAL_DATA)
    a=p.parse_args();build(a.data_dir,a.output)
