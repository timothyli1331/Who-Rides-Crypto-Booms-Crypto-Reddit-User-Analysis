from .project_paths import PROJECT_ROOT, DEPARTURE_DATA, CAUSAL_DATA, REPORTS_DIR
"""Data preparation for three causal-mechanism hypotheses; no causal effect estimates."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
BASE=Path(__file__).resolve().parent
RULE_VERSION='causal-prep-v1'


def atomic_parquet(table,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');table.to_parquet(temp,index=False,compression='zstd');temp.replace(path)


def clean_text(value):
    if value is None or pd.isna(value):return None
    text=str(value).strip()
    if not text or text.lower() in ['[deleted]','[removed]']:return None
    text='\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('>')).strip()
    return text or None


def score_comments(data_dir,out):
    analyzer=SentimentIntensityAnalyzer();paths=[]
    frames=[]
    fingerprints={}
    for source,name in [('user_events.parquet','sampled_user_event'),('community_replies.parquet','community_reply')]:
        path=data_dir/source
        fingerprints[source]=hashlib.sha256(path.read_bytes()).hexdigest()
        frame=pd.read_parquet(path,columns=['id','created_utc','subreddit','kind','text'])
        frame['source']=name;frames.append(frame)
    events=pd.concat(frames,ignore_index=True).drop_duplicates('id').reset_index(drop=True)
    identity=hashlib.sha256(json.dumps({'sources':fingerprints,'rules':RULE_VERSION},sort_keys=True).encode()).hexdigest()[:16]
    cache=out/'sentiment_batches'/identity;cache.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(events),5000):
        path=cache/f'{start:09d}.parquet';paths.append(path)
        if path.exists():continue
        chunk=events.iloc[start:start+5000].copy();text=chunk.text.map(clean_text)
        compound=text.map(lambda t: analyzer.polarity_scores(t)['compound'] if t else np.nan)
        result=chunk.drop(columns='text')
        result['text_observed']=text.notna()
        result['vader_compound']=compound
        result['negative_tone']=compound.le(-.05).where(compound.notna()).astype('boolean')
        result['positive_tone']=compound.ge(.05).where(compound.notna()).astype('boolean')
        result['financial_loss_candidate']=text.map(lambda t: bool(re.search(
            r"\b(?:i(?:.m| am)?\s+(?:lost|down)|my\s+(?:loss|losses)|lost\s+(?:my|all|money)|bought.{0,30}(?:top|high)|baghold\w*)\b",t,re.I)) if t else pd.NA).astype('boolean')
        result['frustration_candidate']=text.map(lambda t: bool(re.search(
            r'\b(?:frustrat\w*|disappoint\w*|regret\w*|fed up|done with)\b',t,re.I)) if t else pd.NA).astype('boolean')
        result['speculation_candidate']=text.map(lambda t: bool(re.search(
            r'\b(?:moon|lambo|pump|dump|bullish|bearish|price target|profit|hodl)\b',t,re.I)) if t else pd.NA).astype('boolean')
        result['hostility_candidate']=text.map(lambda t: bool(re.search(
            r'\b(?:idiot|stupid|moron|shut up|fuck off|dumbass)\w*\b',t,re.I)) if t else pd.NA).astype('boolean')
        atomic_parquet(result,path)
        print(f'Sentiment: {min(start+5000,len(events)):,}/{len(events):,} unique events',flush=True)
    scored=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    atomic_parquet(scored,out/'event_sentiment.parquet')
    (out/'sentiment_provenance.json').write_text(json.dumps({'rule_version':RULE_VERSION,
        'source_sha256':fingerprints,'events':len(scored),'text_observed':int(scored.text_observed.sum()),
        'note':'VADER is general emotional tone; candidate keyword indicators are not validated labels of disappointment, hostility or motivation.'},indent=2)+'\n')
    return scored


def download_prices(out):
    import yfinance as yf
    path=out/'btc_daily_prices.csv'
    if path.exists():
        f=pd.read_csv(path);f['date']=pd.to_datetime(f.date,utc=True);return f
    data=yf.download('BTC-USD',start='2015-01-01',end='2019-01-01',interval='1d',auto_adjust=False,threads=False,progress=False,timeout=30)
    if data.empty:raise RuntimeError('BTC daily price download returned no data.')
    close=data['Close']
    if isinstance(close,pd.DataFrame):close=close['BTC-USD'] if 'BTC-USD' in close else close.iloc[:,0]
    f=pd.DataFrame({'date':pd.to_datetime(close.index,utc=True).normalize(),'price':close.to_numpy()})
    if f.date.duplicated().any() or f.price.isna().any() or f.price.le(0).any():raise ValueError('Invalid downloaded daily prices.')
    temp=path.with_suffix('.tmp');f.to_csv(temp,index=False);temp.replace(path)
    (out/'price_provenance.json').write_text(json.dumps({'provider':'Yahoo Finance via yfinance','symbol':'BTC-USD',
        'price_definition':'daily close; reference uses last completed UTC date before entry',
        'start':'2015-01-01','end_exclusive':'2019-01-01','rows':len(f),'actual_investment_losses_observed':False},indent=2)+'\n')
    print(f'Prices: {len(f):,} BTC daily closes saved.',flush=True)
    return f


def market_candidates(users,prices):
    p=prices.set_index('date').price.sort_index();rows=[]
    for user in users.itertuples(index=False):
        entry=pd.to_datetime(user.entry_utc,unit='s',utc=True);ref=entry.normalize()-pd.Timedelta(days=1)
        row={'user_id':user.user_id,'entry_datetime_utc':entry,'price_reference_date_utc':ref,
             'price_reference_definition':'prior completed daily close; not a purchase price'}
        base=p.get(ref,np.nan);row['entry_reference_price']=base
        for h in [7,30]:
            end=(entry+pd.Timedelta(days=h)).normalize()-pd.Timedelta(days=1)
            expected=pd.date_range(entry.normalize(),end,freq='D')
            observed=p.reindex(expected)
            complete=bool(len(observed) and observed.notna().all() and pd.notna(base))
            row[f'first{h}d_price_complete']=complete
            row[f'first{h}d_return']=float(p.loc[end]/base-1) if complete else np.nan
            row[f'first{h}d_worst_return_below_entry']=float(observed.min()/base-1) if complete else np.nan
            row[f'first{h}d_drop10_below_entry']=bool(observed.min()/base-1<=-.10) if complete else pd.NA
        before=ref-pd.Timedelta(days=30)
        row['prior30d_return']=float(base/p.loc[before]-1) if pd.notna(base) and before in p.index else np.nan
        row['rally_candidate_30pct']=bool(row['prior30d_return']>=.30) if pd.notna(row['prior30d_return']) else pd.NA
        row['rally_candidate_50pct']=bool(row['prior30d_return']>=.50) if pd.notna(row['prior30d_return']) else pd.NA
        row['calm_candidate_abs10pct']=bool(abs(row['prior30d_return'])<=.10) if pd.notna(row['prior30d_return']) else pd.NA
        rows.append(row)
    return pd.DataFrame(rows)


def connection_candidates(data_dir,scored,users):
    own=pd.read_parquet(data_dir/'user_events.parquet')
    incoming=pd.read_parquet(data_dir/'community_replies.parquet')
    lookup=pd.read_parquet(data_dir/'private_user_lookup.parquet')
    sub=json.loads((data_dir/'config.json').read_text())['subreddit']
    incoming=incoming.merge(scored[['id','vader_compound','text_observed','negative_tone','hostility_candidate']],on='id',how='left',validate='one_to_one')
    rows=[]
    for u in lookup.itertuples(index=False):
        early=own.loc[own.author.eq(u.author)&own.subreddit.eq(sub)&own.created_utc.ge(u.entry_utc)&own.created_utc.lt(u.entry_utc+3*86400)].sort_values(['created_utc','id'])
        row={'user_id':u.user_id}
        for scope,ids in [('first_contribution',early.head(1).id),('all_early_contributions',early.id)]:
            replies=incoming.loc[incoming.parent_id.isin(ids)&incoming.created_utc.ge(u.entry_utc)&incoming.created_utc.lt(u.entry_utc+3*86400)&~incoming.author.fillna('').isin([u.author,'automoderator'])]
            prefix=f'first3d_{scope}_'
            row[prefix+'reply_count']=len(replies)
            row[prefix+'no_reply']=int(len(replies)==0)
            row[prefix+'distinct_identifiable_repliers']=int(replies.loc[replies.author.notna()&~replies.author.isin(['','[deleted]'])].author.nunique())
            observed=replies.loc[replies.vader_compound.notna()]
            fraction=float(observed.vader_compound.le(-.05).mean()) if len(observed) else np.nan
            row[prefix+'negative_tone_fraction']=fraction
            row[prefix+'observed_reply_text_count']=len(observed)
            row[prefix+'connection_badness_no_reply_weight1']=1. if not len(replies) else fraction
            row[prefix+'connection_badness_no_reply_weight0p5']=.5 if not len(replies) else fraction
            row[prefix+'connection_group']=('no_reply' if not len(replies) else 'reply_tone_unobserved' if not len(observed)
                else 'mostly_negative_tone' if fraction>.5 else 'other_replies')
        rows.append(row)
    return pd.DataFrame(rows)


def prepare(data_dir,out,fetch_prices=False):
    out.mkdir(parents=True,exist_ok=True)
    status=json.loads((data_dir/'run_status.json').read_text())
    if status.get('synthetic') or not status.get('observation_complete'):raise ValueError('Require complete real extraction.')
    users=pd.read_parquet(data_dir/'user_features.parquet')
    scored=score_comments(data_dir,out)
    connection=connection_candidates(data_dir,scored,users);atomic_parquet(connection,out/'connection_metric_candidates.parquet')
    if fetch_prices or (out/'btc_daily_prices.csv').exists():
        prices=download_prices(out);market=market_candidates(users,prices)
        atomic_parquet(market,out/'market_metric_candidates.parquet')
    readiness={'users':len(users),'entry_cohorts':pd.to_datetime(users.entry_utc,unit='s',utc=True).dt.strftime('%Y-%m').unique().tolist(),
       'unique_scored_events':len(scored),'prices_ready':(out/'btc_daily_prices.csv').exists(),
       'metric_definitions':json.loads((out/'metric_decisions.json').read_text()).get('status') if (out/'metric_decisions.json').exists() else 'pending user choices',
       'causal_effects_estimated':False,'bubble_comparison_ready':False,'reason':'Additional rally and calm entry cohorts are required.'}
    (out/'data_readiness.json').write_text(json.dumps(readiness,indent=2)+'\n')
    print(json.dumps(readiness,indent=2),flush=True)
    return readiness


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DEPARTURE_DATA)
    p.add_argument('--output',type=Path,default=CAUSAL_DATA)
    p.add_argument('--fetch-prices',action='store_true')
    args=p.parse_args(argv)
    prepare(args.data_dir,args.output,args.fetch_prices)


if __name__=='__main__':main()
