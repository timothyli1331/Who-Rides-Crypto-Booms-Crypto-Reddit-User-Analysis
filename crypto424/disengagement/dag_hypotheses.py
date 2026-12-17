"""Additional DAG contrasts on a frozen completed snapshot. No Reddit scans or LLM calls.

Preparation scores existing direct replies locally. Only the explicit `market`
stage or --download-market may retrieve Binance minute archives. Estimation is
exploratory: market exposures are shared calendar histories, not random shocks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from .project_paths import CAUSAL_DATA, REPORTS_DIR
from .causal_ml import BASELINE, OUTCOME
from .causal_support import clean_text, atomic_parquet
from .binary_community_analysis import (load_expanded_table, define_binary_exposure,
                                      estimate_binary_ate, grouped_cate)

DAY=86400
MODES=['market-disappointment','rally-vs-calm','vader-negative']
RULE='dag-hypotheses-v1'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def local_user_measures(features,own,pairs,analyzer):
    """Missing/deleted reply text is unknown, never automatically nonnegative."""
    text=pairs.text.map(clean_text)
    scored=pairs[['user_id']].copy()
    scored['compound']=text.map(lambda t:analyzer.polarity_scores(t)['compound'] if t else np.nan)
    scored['negative']=scored.compound.le(-.05)&scored.compound.notna()
    scored['unknown']=scored.compound.isna()
    counts=scored.groupby('user_id').agg(vader_reply_count=('user_id','size'),
        vader_negative_count=('negative','sum'),vader_unknown_count=('unknown','sum'))
    rows=[]
    grouped={uid:g.created_utc.to_numpy() for uid,g in own.groupby('user_id')}
    for r in features.itertuples(index=False):
        ts=grouped.get(r.user_id,np.array([]));delta=ts-r.entry_utc
        # Ninety full days strictly after the 30-day exposure window. This is
        # persistent inactivity over a fixed landmark window, NOT first-ever gap.
        later=int(((delta>=30*DAY)&(delta<120*DAY)).sum())
        rows.append({'user_id':r.user_id,'target_contributions_days30_120':later,
            'inactive_entire_days30_120':float(later==0),
            'early_contributions_days0_3':int(((delta>=0)&(delta<3*DAY)).sum()),
            'contributions_days3_30':int(((delta>=3*DAY)&(delta<30*DAY)).sum())})
    result=pd.DataFrame(rows).merge(counts,on='user_id',how='left',validate='one_to_one')
    cols=['vader_reply_count','vader_negative_count','vader_unknown_count']
    result[cols]=result[cols].fillna(0).astype(int)
    return result


def prepare(tablepath,root):
    from .community_causal import all_pairs
    from .expand_community_sample import complete_source
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    table,_=load_expanded_table(tablepath)
    snapshot=json.loads((tablepath.parent/'combined_status.json').read_text())
    months=snapshot.get('included_months',snapshot.get('cohort_months'))
    if not months:raise ValueError('Snapshot has no recorded cohort months.')
    plan=json.loads((root/'expansion_plan.json').read_text())
    items=[i for i in plan['cohorts'] if i['month'] in months]
    if {i['month'] for i in items}!=set(months):raise ValueError('Snapshot months do not match expansion plan.')
    out=tablepath.parent/'dag_hypotheses';out.mkdir(exist_ok=True)
    frames=[];sources=[];analyzer=SentimentIntensityAnalyzer()
    for item in items:
        data=Path(item['data'])
        if not complete_source(data):raise ValueError('Incomplete source: '+item['month'])
        paths=[data/n for n in ['user_features.parquet','user_events.parquet','community_replies.parquet','private_user_lookup.parquet','config.json']]
        hashes={p.name:digest(p) for p in paths}
        identity=hashlib.sha256(json.dumps({'sources':hashes,'rule':RULE,
            'implementation':digest(__file__)},sort_keys=True).encode()).hexdigest()
        cache=out/(item['month']+'_local.parquet');marker=cache.with_suffix('.json')
        if marker.exists() and cache.exists() and json.loads(marker.read_text()).get('identity')==identity and json.loads(marker.read_text()).get('sha256')==digest(cache):
            print('Reusing local measures:',item['month'],flush=True);measures=pd.read_parquet(cache)
        else:
            print('Scoring existing replies locally:',item['month'],flush=True)
            features=pd.read_parquet(data/'user_features.parquet')
            if not features.observation_complete.fillna(False).all() or not features.followup_days.eq(120).all():
                raise ValueError('Need complete equal 120-day source follow-up.')
            lookup=pd.read_parquet(data/'private_user_lookup.parquet')
            events=pd.read_parquet(data/'user_events.parquet')
            sub=json.loads((data/'config.json').read_text())['subreddit']
            own=events.loc[events.subreddit.str.lower().eq(sub.lower())].merge(
                lookup[['author','user_id']],on='author',validate='many_to_one')
            measures=local_user_measures(features,own,all_pairs(data),analyzer)
            atomic_parquet(measures,cache)
            write_json(marker,{'identity':identity,'sha256':digest(cache)})
        frames.append(measures);sources.append({'month':item['month'],'source_sha256':hashes})
    measures=pd.concat(frames,ignore_index=True)
    if measures.user_id.duplicated().any():raise ValueError('Duplicate source user IDs.')
    result=table.merge(measures,on='user_id',how='left',validate='one_to_one')
    if result.vader_reply_count.isna().any():raise ValueError('Missing expanded source users.')
    if not result.vader_reply_count.eq(result.canonical_reply_count).all():raise ValueError('Canonical reply count changed; rebuild snapshot explicitly before analysis.')
    path=out/'analysis_inputs.parquet';atomic_parquet(result,path)
    write_json(out/'preparation.json',{'rule':RULE,'users':len(result),'snapshot':str(tablepath),
        'snapshot_sha256':digest(tablepath),'inputs_sha256':digest(path),'sources':sources,
        'new_reddit_scans':0,'llm_calls':0,'vader_threshold':-.05,
        'market_outcome':'No target posts/comments throughout [entry+30d,entry+120d); separate from first rolling gap',
        'other_outcome':'First qualifying rolling 90-day gap confirmed by entry+120d'})
    print('Saved local analysis inputs:',path,flush=True)
    return path


def read_inputs(tablepath):
    table,_=load_expanded_table(tablepath)
    out=tablepath.parent/'dag_hypotheses';path=out/'analysis_inputs.parquet'
    if not path.exists():raise ValueError('Run prepare first.')
    meta=json.loads((out/'preparation.json').read_text())
    if meta['snapshot_sha256']!=digest(tablepath) or meta['inputs_sha256']!=digest(path):
        raise ValueError('Snapshot or inputs changed; rerun prepare.')
    data=pd.read_parquet(path)
    if set(table.user_id)!=set(data.user_id):raise ValueError('Input cohort mismatch.')
    return data,out


def prepare_market(tablepath):
    """Explicit price-only downloads, with checksum-verified reusable month caches."""
    from .causal_market import prepare as market_prepare
    data,out=read_inputs(tablepath)
    dest=out/'market';dest.mkdir(exist_ok=True)
    cache=dest/'minute_candles';cache.mkdir(exist_ok=True)
    # Reuse already downloaded original pilot candles without changing them.
    for p in (CAUSAL_DATA/'minute_candles').glob('*.parquet'):
        if not (cache/p.name).exists():shutil.copy2(p,cache/p.name)
    source=dest/'inputs';source.mkdir(exist_ok=True)
    atomic_parquet(data[['user_id','entry_utc']],source/'user_features.parquet')
    status=dest/'input_identity.json';market=dest/'market_exposure_minute_open.parquet'
    identity=digest(out/'analysis_inputs.parquet')
    if status.exists() and market.exists():
        meta=json.loads(status.read_text())
        if (meta.get('inputs_sha256')==identity and meta.get('market_sha256')==digest(market)
                and pd.read_parquet(market,columns=['market_drop10_first30d']).market_drop10_first30d.notna().all()):
            print('Reusing prepared minute market exposures:',market,flush=True);return
    market_prepare(source,dest,reference_method='minute_open')
    write_json(status,{'inputs_sha256':identity,'market_sha256':digest(market)})


def contrast(data,mode,market=None):
    data=data.copy()
    controls=[c for c in BASELINE if c!='prior_hour_distinct_authors']
    if mode=='vader-negative':
        counts=data[['user_id','vader_reply_count','vader_negative_count','vader_unknown_count']].rename(columns={
            'vader_reply_count':'reply_count','vader_negative_count':'negative_count','vader_unknown_count':'unknown_count'})
        data=define_binary_exposure(data,counts,'negative')
        definition='Among reply recipients: any reply with VADER compound <= -0.05 versus all observed replies > -0.05. Unknown text excluded unless another reply establishes negative tone.'
        outcome='First qualifying rolling 90-day gap confirmed by entry+120d (original outcome)'
        caution='General reply tone, NOT validated hostility, dismissal or treatment toward the newcomer. Restricting to recipients can induce selection bias.'
    elif mode=='rally-vs-calm':
        r=data.prior30d_return
        data['binary_treatment']=np.select([r.ge(.30),r.between(-.10,.10)],[1.,0.],default=np.nan)
        data['exposure_status']=np.where(data.binary_treatment.notna(),'classified','excluded_other_or_missing_regime')
        # Do not adjust for the return that DEFINES treatment, or the potential
        # downstream sentiment/content/context/reply/participation mediators.
        controls=[c for c in controls if c not in ['prior30d_return','initial_sentiment','initial_is_submission','entry_hour_sin','entry_hour_cos']]
        definition='Price rally: prior-30-day BTC return >=30%; price calm: between -10% and +10%, inclusive. Prior completed daily closes; other regimes excluded. Distinct from crypto424.config calendar bubble periods.'
        outcome='First qualifying rolling 90-day gap confirmed by entry+120d (original outcome)'
        caution='Total regime contrast among observed entrants; entrant composition, selection into joining and shared calendar shocks remain confounded. Prior activity can itself reflect the rally, so this baseline-adjusted contrast is not an unconditional total market effect.'
    elif mode=='market-disappointment':
        if market is None:raise ValueError('Run market first (explicit Binance downloads); daily closes are not silently substituted.')
        cols=['user_id','market_drop10_first30d','entry_reference_price_usdt','first30d_minute_coverage_complete']
        data=data.merge(market[cols],on='user_id',how='left',validate='one_to_one')
        data['binary_treatment']=pd.to_numeric(data.market_drop10_first30d,errors='coerce').astype(float)
        data['exposure_status']=np.where(data.binary_treatment.notna(),'classified','unknown_minute_price_exposure')
        data['original_rolling_outcome']=data[OUTCOME]
        data[OUTCOME]=data.inactive_entire_days30_120
        definition='BTC/USDT price falls at least 10% below entry-minute Binance open during first30d; conservative boundary-minute rules leave uncertain threshold cases unknown.'
        outcome='No target contribution in [entry+30d,entry+120d): a separate fixed day30-landmark 90-day inactivity outcome, not first-ever gap or permanent departure'
        caution='Observed BTC market decline is not personal loss or verified disappointment. Exposure is a 30-day trajectory; calendar shocks and time-varying activity/confounding remain. No post-entry activity/replies/language are adjusted for.'
    else:raise ValueError(mode)
    meta={'hypothesis':mode,'contrast':definition,'outcome_definition':outcome,'controls':controls,
        'omitted_traffic':True,'caution':caution,'new_reddit_scans':0,'llm_calls':0,
        'effect_direction':'Positive = higher subsequent inactivity for T=1',
        'market_interpretation':'Observational adjusted contrast; no exogenous market shock identified' if mode!='vader-negative' else None}
    return data,controls,meta


def fit_one(tablepath,mode,output):
    data,local=read_inputs(tablepath);market=None
    if mode=='market-disappointment':
        p=local/'market/market_exposure_minute_open.parquet';marker=local/'market/input_identity.json'
        if p.exists() and marker.exists():
            m=json.loads(marker.read_text())
            if m.get('inputs_sha256')!=digest(local/'analysis_inputs.parquet') or m.get('market_sha256')!=digest(p):
                raise ValueError('Market exposures are stale; rerun market.')
            market=pd.read_parquet(p)
    out=output/mode;out.mkdir(parents=True,exist_ok=True)
    for stale in ['ate_diagnostic.json','cate_prior_experience.json','cate_prior_experience.csv','crossfit_predictions.csv']:
        (out/stale).unlink(missing_ok=True)
    data,controls,meta=contrast(data,mode,market)
    data[['user_id','entry_utc','binary_treatment','exposure_status',OUTCOME]].to_csv(out/'exposure_outcome_audit.csv',index=False)
    data.groupby('binary_treatment',dropna=False)[OUTCOME].agg(['size','count','mean']).to_csv(out/'unadjusted_groups.csv')
    calendar=data.copy();calendar['entry_week']=pd.to_datetime(calendar.entry_utc,unit='s',utc=True).dt.strftime('%Y-%W')
    calendar.groupby(['entry_week','binary_treatment'],dropna=False).size().unstack(fill_value=0).to_csv(out/'calendar_support.csv')
    write_json(out/'specification.json',meta)
    result,audit=estimate_binary_ate(data,controls=controls,split_by_week=True)
    result['exposure_definition']=meta
    result['input_provenance']={'snapshot':str(tablepath),'snapshot_sha256':digest(tablepath),
        'analysis_inputs_sha256':digest(local/'analysis_inputs.parquet'),
        'implementation_sha256':digest(__file__),'estimator_sha256':digest(Path(__file__).with_name('binary_community_analysis.py'))}
    if mode!='vader-negative':
        result['limitations']=[x for x in result['limitations'] if not x.startswith((
            'Baseline controls precede exposure;', 'No reply has multiple causes',
            'Conditioning on receiving a reply', 'First 90-day gap confirmed',
            'Human/LLM measurement error'))]
    result['limitations'].append(meta['caution'])
    result['classification_counts']={str(k):int(v) for k,v in data.exposure_status.value_counts().items()}
    result['limitations'].append('Preceding-hour traffic omitted; cross-fitting holds entry weeks together but does not remove hidden calendar confounding.')
    # Market paths overlap across weeks; a nominal week-cluster interval gives
    # misleading precision. Retain SE only as an explicitly insufficient diagnostic.
    if mode!='vader-negative':
        result['entry_week_ci95_insufficient_for_shared_market']=result.pop('cluster_ci95')
        result['cluster_ci95']=None
        result['limitations'].append('Market exposures shared by entry date and overlapping 30-day windows; no reliable market-shock confidence interval or causal identification is supplied.')
    cate=grouped_cate(data,audit)
    if mode!='vader-negative':
        for row in cate['groups_results']:row['cluster_ci95_pointwise_diagnostic']=None
        cate['warning']+=' Shared market trajectories require stronger dependence-aware inference; intervals withheld.'
    audit.to_csv(out/'crossfit_predictions.csv',index=False)
    write_json(out/'cate_prior_experience.json',cate)
    pd.DataFrame(cate['groups_results']).to_csv(out/'cate_prior_experience.csv',index=False)
    result.update({'grouped_cate_estimated':True,'cate_estimated':True,'individual_cate_estimated':False})
    write_json(out/'ate_diagnostic.json',result)
    print(mode,': n=',result['n'],'adjusted difference (pp)=',round(result['adjusted_risk_difference_percentage_points'],3),flush=True)
    return {'hypothesis':mode,'status':'estimated_exploratory','users':result['n'],
        'difference_percentage_points':result['adjusted_risk_difference_percentage_points'],'output':str(out)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','market','analyze','all'],nargs='?',default='all')
    p.add_argument('--root',type=Path,default=CAUSAL_DATA/'expansion_12000_v1')
    p.add_argument('--table',type=Path,help='Default: root/completed_snapshot/combined_analysis_table.parquet; never refreshes the snapshot implicitly.')
    p.add_argument('--hypothesis',choices=MODES,action='append',help='Repeat to select comparisons; default all three.')
    p.add_argument('--download-market',action='store_true',help='Explicitly permit missing Binance candle downloads for the market exposure; no Reddit scans.')
    p.add_argument('--output',type=Path,default=REPORTS_DIR/'dag_hypotheses/completed_snapshot')
    a=p.parse_args();table=a.table or a.root/'completed_snapshot/combined_analysis_table.parquet'
    if a.stage in ['prepare','all']:prepare(table,a.root)
    if a.stage=='market' or (a.stage=='all' and a.download_market):prepare_market(table)
    if a.stage in ['analyze','all']:
        a.output.mkdir(parents=True,exist_ok=True);rows=[]
        for mode in a.hypothesis or MODES:
            print('Analyzing:',mode,flush=True)
            try:rows.append(fit_one(table,mode,a.output))
            except ValueError as exc:
                # One unsupported contrast should not prevent the others running.
                message=str(exc);print('NOT ESTIMATED:',mode,message,flush=True)
                dest=a.output/mode;dest.mkdir(exist_ok=True)
                for stale in ['ate_diagnostic.json','cate_prior_experience.json','cate_prior_experience.csv','crossfit_predictions.csv']:
                    (dest/stale).unlink(missing_ok=True)
                write_json(dest/'status.json',{'status':'not_estimated','reason':message})
                rows.append({'hypothesis':mode,'status':'not_estimated','reason':message})
            else:write_json(a.output/mode/'status.json',{'status':'estimated_exploratory'})
        write_json(a.output/'run_summary.json',{'snapshot':str(table),'snapshot_sha256':digest(table),'results':rows})
        print('Results:',a.output,flush=True)
        if any(r['status']=='not_estimated' for r in rows):raise SystemExit(2)


if __name__=='__main__':main()
