from .project_paths import PROJECT_ROOT, DEPARTURE_DATA, CAUSAL_DATA, REPORTS_DIR
"""Event-time features, separately labeled archive snapshots, and observed inactivity outcomes."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from ..config import SUBS_ALL as GROUP_CRYPTO_SUBS
CRYPTO_SUBS = set(GROUP_CRYPTO_SUBS)

from .project_constants import SUBS as TRACKED_CRYPTO_SUBS
CRYPTO_SUBS |= set(TRACKED_CRYPTO_SUBS)
WINDOWS = (1,3,7,14,30)
LEXICONS = {
 'help_seeking':r'\b(?:help|how do i|how can i|can someone|explain|confused|newbie|beginner)\b',
 'technical':r'\b(?:wallet|private key|public key|blockchain|protocol|node|consensus|transaction|hash|mining|smart contract)\b',
 'speculation':r'\b(?:moon|lambo|pump|dump|bullish|bearish|price target|profit|buy|sell|hodl)\b',
 'risk_loss':r'\b(?:lost|loss|losses|scam|risk|crash|liquidated|bankrupt|can.t afford)\b',
 'exit_language':r'\b(?:leaving|i quit|done with|never coming back|unsubscrib|sold everything|sold all)\w*\b',
 'hostile_wording':r'\b(?:idiot|stupid|moron|shut up|fuck off|dumbass|retard)\w*\b',
 'welcoming_wording':r'\b(?:welcome|glad you|happy to help|good question|hope this helps|you.re welcome)\b',
}
ASSETS = r'BTC|bitcoin|ETH|ethereum|ether|DOGE|dogecoin|LTC|litecoin|XRP|ADA|cardano|SOL|solana|DOT|polkadot|LINK|chainlink|BNB'
ASSET_MAP = {'BITCOIN':'BTC','ETHEREUM':'ETH','ETHER':'ETH','DOGECOIN':'DOGE','LITECOIN':'LTC',
             'CARDANO':'ADA','SOLANA':'SOL','POLKADOT':'DOT','CHAINLINK':'LINK'}
POSITION = re.compile(r"\bi\s+(?P<verb>(?:currently\s+)?(?:own|hold|have|bought|sold)|am\s+(?:holding|buying|selling))\s+"
                      r"(?P<quantity>\d[\d,]*(?:\.\d+)?|\.\d+)\s*(?P<asset>"+ASSETS+r')\b',re.I)
GENERIC_POSITION = re.compile(r"\bi(?:'m| am)?\s+(?:currently\s+)?(?:holding|buying|selling|own|hold|have|bought|sold)\b[^.!?\n]{0,45}\b(?:"+ASSETS+r')\b',re.I)
NEGATION = re.compile(r"\b(?:not|never|no|don.t|didn.t|won.t|haven.t)\b",re.I)


def usable_text(value):
    if value is None or pd.isna(value):
        return None
    text=str(value).strip()
    return None if not text or text.lower() in ('[deleted]','[removed]') else text


def annotate_text(frame, analyzer):
    frame=frame.copy()
    text=frame.text.map(usable_text)
    # Ignore quoted lines for simple text/position features. Keep originals in raw data.
    clean=text.map(lambda t: '\n'.join(line for line in t.splitlines() if not line.lstrip().startswith('>')) if t else None)
    frame['text_observed']=clean.map(bool)
    frame['word_count']=clean.map(lambda t: len(re.findall(r"\b\w+\b",t)) if t else np.nan)
    frame['text_chars']=clean.map(lambda t: len(t) if t else np.nan)
    frame['question']=clean.map(lambda t: ('?' in t) if t else np.nan)
    frame['exclamation']=clean.map(lambda t: t.count('!') if t else np.nan)
    frame['url_present']=clean.map(lambda t: bool(re.search(r'https?://|www\.',t,re.I)) if t else np.nan)
    frame['vader']=clean.map(lambda t: analyzer.polarity_scores(t)['compound'] if t else np.nan)
    frame['uppercase_share']=clean.map(lambda t: sum(c.isupper() for c in t)/max(1,sum(c.isalpha() for c in t)) if t else np.nan)
    frame['position_claim']=clean.map(lambda t: bool(GENERIC_POSITION.search(t)) and not bool(NEGATION.search(t)) if t else np.nan)
    for label,pattern in LEXICONS.items():
        frame[label]=clean.map(lambda t: bool(re.search(pattern,t,re.I)) if t else np.nan)
    return frame


def mean(series):
    return float(pd.to_numeric(series,errors='coerce').mean()) if len(series) and series.notna().any() else np.nan


def distribution_stats(frame, prefix, row):
    row[prefix+'text_observed_count']=int(frame.text_observed.sum())
    row[prefix+'mean_words']=mean(frame.word_count)
    row[prefix+'mean_chars']=mean(frame.text_chars)
    row[prefix+'mean_vader_tone']=mean(frame.vader)
    for column in ['question','url_present','uppercase_share','position_claim']+list(LEXICONS):
        row[prefix+column+'_share']=mean(frame[column])
    tone=frame.vader.dropna()
    row[prefix+'negative_tone_share']=float(tone.le(-.05).mean()) if len(tone) else np.nan
    row[prefix+'positive_tone_share']=float(tone.ge(.05).mean()) if len(tone) else np.nan


def position_evidence(frame, user_id):
    rows=[]
    for event in frame.itertuples(index=False):
        text=usable_text(event.text)
        if not text:
            continue
        for line in text.splitlines():
            if line.lstrip().startswith('>'):
                continue
            for match in POSITION.finditer(line.replace('\u2019',"'")):
                # Conservative flags: these are claimed quantities, never verified balances.
                before=line[max(0,match.start()-30):match.start()]
                negated=bool(NEGATION.search(before))
                verb=match.group('verb').lower()
                kind='claimed_sale' if ('sold' in verb or 'selling' in verb) else 'claimed_purchase' if ('bought' in verb or 'buying' in verb) else 'claimed_holding'
                asset=match.group('asset').upper()
                rows.append({'user_id':user_id,'source_id':event.id,'created_utc':event.created_utc,
                    'subreddit':event.subreddit,'claim_type':kind,'asset':ASSET_MAP.get(asset,asset),
                    'claimed_units':float(match.group('quantity').replace(',','')),'negation_nearby':negated,
                    'question_context':'?' in line,'evidence_excerpt':line[:1000],
                    'verification':'unverified_self_report; not a portfolio balance'})
    return rows


def longest_gap(event_times, entry, stop):
    observed=np.sort(np.asarray(event_times,dtype=float))
    bounds=np.r_[entry,observed[(observed>=entry)&(observed<stop)],stop]
    return float(np.diff(bounds).max()/86400)


def prior_market(prices, entry):
    if prices is None:
        return {}
    day=pd.to_datetime(entry,unit='s',utc=True).normalize()-pd.Timedelta(days=1)
    result={}
    for width in [1,7,30]:
        prior=day-pd.Timedelta(days=width)
        result[f'market_return_{width}d_before_entry']=(float(prices.loc[day]/prices.loc[prior]-1)
            if day in prices.index and prior in prices.index else np.nan)
    return result


def save_table(frame,path):
    temp=path.with_suffix('.tmp')
    frame.to_parquet(temp,index=False,compression='zstd')
    temp.replace(path)
    frame.to_csv(path.with_suffix('.csv'),index=False)


def build_features(args,c,selected,observation_complete):
    analyzer=SentimentIntensityAnalyzer()
    prices=None
    if args.prices:
        pf=pd.read_csv(args.prices)
        if not {'date','price'}<=set(pf):
            raise ValueError('Price file must have date,price columns for the target crypto.')
        pf['date']=pd.to_datetime(pf.date,utc=True).dt.normalize()
        pf['price']=pd.to_numeric(pf.price,errors='raise')
        if pf.date.isna().any() or pf.date.duplicated().any() or pf.price.le(0).any() or (~np.isfinite(pf.price)).any():
            raise ValueError('Price dates must be unique and prices finite and positive.')
        prices=pf.set_index('date').price
    first_map=dict(c.execute('SELECT author,entry_utc FROM first_observed').fetchall())
    rows,engagement,evidence_rows,daily_rows=[],[],[],[]
    for u in selected.itertuples(index=False):
        own=c.execute('SELECT * FROM histories WHERE author=? ORDER BY created_utc,id',[u.author]).df()
        own=annotate_text(own,analyzer)
        received=c.execute('''SELECT r.* FROM replies r WHERE EXISTS (
           SELECT 1 FROM early_targets t WHERE t.user_id=? AND
           (r.parent_id=t.id OR (t.kind='submission' AND r.link_id=t.id)))
           ORDER BY r.created_utc,r.id''',[u.user_id]).df()
        # Exclude self-replies and known automated moderator messages from human interaction features.
        received=received.loc[~received.author.fillna('').isin([u.author,'automoderator'])].copy()
        received=annotate_text(received,analyzer)
        target=own.loc[own.subreddit.eq(args.subreddit)]
        prior=own.loc[own.created_utc.lt(u.entry_utc)]
        early=own.loc[own.created_utc.ge(u.entry_utc)&own.created_utc.lt(u.entry_utc+30*86400)]
        early_target=early.loc[early.subreddit.eq(args.subreddit)]
        first_event=early_target.iloc[0] if len(early_target) else None
        first_comment=early_target.loc[early_target.kind.eq('comment')].head(1)
        first_post=early_target.loc[early_target.kind.eq('submission')].head(1)
        row={'user_id':u.user_id,'entry_utc':int(u.entry_utc),
            'entry_datetime_utc':str(pd.to_datetime(u.entry_utc,unit='s',utc=True)),
            'entry_weekday_utc':pd.to_datetime(u.entry_utc,unit='s',utc=True).day_name(),
            'entry_hour_utc':pd.to_datetime(u.entry_utc,unit='s',utc=True).hour,
            'first_target_event_type':first_event.kind if first_event is not None else pd.NA,
            'observation_complete':observation_complete,
            'lookback_days':args.lookback_days,'followup_days':args.followup_days,
            'target_lookback_status':'lookback_confirmed' if observation_complete else 'provisional_preview',
            'prior_reddit_comments':int(prior.kind.eq('comment').sum()),
            'prior_reddit_posts':int(prior.kind.eq('submission').sum()),
            'prior_active_days':int(pd.to_datetime(prior.created_utc,unit='s',utc=True).dt.normalize().nunique()),
            'prior_subreddits':int(prior.subreddit.nunique()),
            'prior_other_crypto_events':int((prior.subreddit.isin(CRYPTO_SUBS)&~prior.subreddit.eq(args.subreddit)).sum()),
            'actual_crypto_holdings':pd.NA,
            'actual_crypto_holdings_status':'unobserved_not_inferred_from_reddit'}
        row.update(prior_market(prices,u.entry_utc))
        claims=position_evidence(early,u.user_id)
        evidence_rows.extend(claims)
        row['self_reported_quantity_claim_count_first30d']=len(claims)
        row['self_reported_holdings_evidence_status']=('unverified_claim_observed' if any(
            x['claim_type']=='claimed_holding' and not x['negation_nearby'] and not x['question_context'] for x in claims)
            else 'not_observed_unknown')
        # Event-time daily panel: windows begin at the user's exact entry timestamp.
        follow=own.loc[own.created_utc.ge(u.entry_utc)&own.created_utc.lt(u.entry_utc+args.followup_days*86400)].copy()
        follow['relative_day']=((follow.created_utc-u.entry_utc)//86400).astype(int)
        by_day={int(day):group for day,group in follow.groupby('relative_day')}
        for day in range(args.followup_days):
            group=by_day.get(day,follow.iloc[:0])
            local=group.loc[group.subreddit.eq(args.subreddit)]
            other=group.loc[~group.subreddit.eq(args.subreddit)]
            daily_rows.append({'user_id':u.user_id,'day_since_entry':day,
                'interval_start_utc':str(pd.to_datetime(u.entry_utc+day*86400,unit='s',utc=True)),
                'observed_target_comments':int(local.kind.eq('comment').sum()),
                'observed_target_posts':int(local.kind.eq('submission').sum()),
                'observed_other_crypto_events':int(other.subreddit.isin(CRYPTO_SUBS).sum()),
                'observed_other_reddit_events':len(other),
                'observation_complete':observation_complete})
        for width in WINDOWS:
            cutoff=u.entry_utc+width*86400
            scope=own.loc[own.created_utc.ge(u.entry_utc)&own.created_utc.lt(cutoff)]
            here=scope.loc[scope.subreddit.eq(args.subreddit)]
            elsewhere=scope.loc[~scope.subreddit.eq(args.subreddit)]
            comments=here.loc[here.kind.eq('comment')]
            posts=here.loc[here.kind.eq('submission')]
            incoming=received.loc[received.created_utc.ge(u.entry_utc)&received.created_utc.lt(cutoff)]
            direct=incoming.loc[incoming.parent_id.isin(here.id)]
            prefix=f'd{width}_'
            row[prefix+'target_comments']=len(comments)
            row[prefix+'target_posts']=len(posts)
            row[prefix+'other_reddit_comments']=int(elsewhere.kind.eq('comment').sum())
            row[prefix+'other_reddit_posts']=int(elsewhere.kind.eq('submission').sum())
            row[prefix+'other_crypto_events']=int(elsewhere.subreddit.isin(CRYPTO_SUBS).sum())
            row[prefix+'target_active_days']=int(pd.to_datetime(here.created_utc,unit='s',utc=True).dt.normalize().nunique())
            row[prefix+'other_subreddits']=int(elsewhere.subreddit.nunique())
            row[prefix+'target_threads']=int(comments.link_id.dropna().nunique())
            parents=comments.parent_id.astype('string')
            row[prefix+'target_top_level_comments']=int(parents.str.startswith('t3_',na=False).sum())
            row[prefix+'target_reply_comments']=int(parents.str.startswith('t1_',na=False).sum())
            row[prefix+'target_reply_comment_share']=float(parents.str.startswith('t1_',na=False).mean()) if len(comments) else np.nan
            row[prefix+'direct_replies_received']=len(direct)
            identifiable=direct.loc[direct.author.notna()&~direct.author.isin(['[deleted]',''])]
            row[prefix+'distinct_repliers']=int(identifiable.author.nunique())
            row['snapshot_'+prefix+'received_moderator_replies']=int(direct.distinguished.astype('string').fillna('').isin(['moderator','admin']).sum())
            row[prefix+'anonymous_replies']=int((direct.author.isna()|direct.author.isin(['[deleted]',''])).sum())
            row[prefix+'replies_from_preexisting_observed_members']=int(identifiable.author.map(first_map).lt(u.entry_utc).sum())
            row[prefix+'replies_from_unknown_tenure_members']=int(identifiable.author.map(first_map).isna().sum())
            row[prefix+'own_replies_to_received_comments']=int(comments.parent_id.isin(direct.id).sum())
            row[prefix+'max_observed_target_gap_days']=longest_gap(here.created_utc,u.entry_utc,cutoff)
            row[prefix+'hours_since_last_target_activity']=(cutoff-float(here.created_utc.max()))/3600 if len(here) else np.nan
            row[prefix+'target_text_unavailable_share']=float((~here.text_observed).mean()) if len(here) else np.nan
            distribution_stats(comments,prefix+'comment_',row)
            distribution_stats(posts,prefix+'post_',row)
            distribution_stats(direct,prefix+'received_reply_',row)
            # Score and flair snapshots may have changed after the observation window.
            row['snapshot_'+prefix+'mean_target_score']=mean(here.score)
            scores=here.score.dropna()
            row['snapshot_'+prefix+'negative_score_share']=float(scores.lt(0).mean()) if len(scores) else np.nan
            row['snapshot_'+prefix+'author_flair_present']=bool(here.author_flair_text.notna().any())
            body=here.body.astype('string').str.strip().str.lower()
            row['snapshot_'+prefix+'removed_or_deleted_body_share']=float(body.isin(['[deleted]','[removed]']).mean()) if len(body) else np.nan
            for label,first in [('first_contribution',early_target.head(1)),('first_comment',first_comment),('first_post',first_post)]:
                event=first.iloc[0] if len(first) and int(first.iloc[0].created_utc)<cutoff else None
                base=prefix+label+'_'
                row[base+'observed']=event is not None
                if event is None:
                    row[base+'direct_replies']=pd.NA
                    row[base+'unique_repliers']=pd.NA
                    row[base+'first_reply_hours']=np.nan
                    row[base+'reply_mean_vader_tone']=np.nan
                    row[base+'reply_hostile_wording_share']=np.nan
                    row[base+'reply_welcoming_wording_share']=np.nan
                    for hours in [6,24]: row[base+f'reply_within_{hours}h']=pd.NA
                    if label=='first_post': row[base+'thread_comments_from_others']=pd.NA
                    continue
                replies=incoming.loc[incoming.parent_id.eq(event.id)&incoming.created_utc.ge(event.created_utc)]
                row[base+'direct_replies']=len(replies)
                row[base+'unique_repliers']=int(replies.loc[~replies.author.fillna('').isin(['','[deleted]'])].author.nunique())
                row[base+'first_reply_hours']=(float(replies.created_utc.min())-event.created_utc)/3600 if len(replies) else np.nan
                row[base+'reply_mean_vader_tone']=mean(replies.vader)
                row[base+'reply_hostile_wording_share']=mean(replies.hostile_wording)
                row[base+'reply_welcoming_wording_share']=mean(replies.welcoming_wording)
                for hours in [6,24]:
                    observable=cutoff>=int(event.created_utc)+hours*3600
                    row[base+f'reply_within_{hours}h']=bool(replies.created_utc.lt(int(event.created_utc)+hours*3600).any()) if observable else pd.NA
                if label=='first_post':
                    row[base+'thread_comments_from_others']=int(incoming.link_id.eq(event.id).sum())
                engagement.append({'user_id':u.user_id,'feature_window_days':width,'event_type':label,
                    'source_id':event.id,'event_created_utc':event.created_utc,'direct_replies':len(replies),
                    'first_reply_hours':row[base+'first_reply_hours'],'snapshot_score':event.score,
                    'snapshot_post_num_comments':event.num_comments,'snapshot_warning':'archive value, not value at feature-window cutoff'})
        # Outcomes follow the 30-day feature window; follow-up gaps are not permanent departures.
        row['outcome_max_target_gap_days_in_followup']=longest_gap(
            target.created_utc,u.entry_utc,u.entry_utc+args.followup_days*86400) if observation_complete else np.nan
        future_target=target.loc[target.created_utc.ge(u.entry_utc)&target.created_utc.lt(u.entry_utc+args.followup_days*86400)]
        row['outcome_days_since_last_target_activity_at_followup_end']=(
            (u.entry_utc+args.followup_days*86400-float(future_target.created_utc.max()))/86400
            if observation_complete and len(future_target) else np.nan)
        for start_day,stop_day in [(30,60),(30,90),(30,120),(60,90),(90,120)]:
            label=f'days{start_day}_{stop_day}'
            observable=observation_complete and args.followup_days>=stop_day
            future=own.loc[own.created_utc.ge(u.entry_utc+start_day*86400)&own.created_utc.lt(u.entry_utc+stop_day*86400)]
            target_n=int(future.subreddit.eq(args.subreddit).sum())
            elsewhere=future.loc[~future.subreddit.eq(args.subreddit)]
            row['outcome_'+label+'_target_events']=target_n if observable else pd.NA
            row['outcome_'+label+'_other_reddit_events']=len(elsewhere) if observable else pd.NA
            row['outcome_'+label+'_target_inactive']=bool(target_n==0) if observable else pd.NA
            row['outcome_'+label+'_reddit_inactive']=bool(len(future)==0) if observable else pd.NA
            if not observable:
                category='unknown_incomplete_observation'
            elif target_n:
                category='active_in_target'
            elif elsewhere.subreddit.isin(CRYPTO_SUBS).any():
                category='target_inactive_other_crypto_active'
            elif len(elsewhere):
                category='target_inactive_other_reddit_active'
            else:
                category='no_observed_reddit_activity'
            row['outcome_'+label+'_category']=category
        rows.append(row)
    users=pd.DataFrame(rows)
    save_table(pd.DataFrame(daily_rows),args.output/'user_activity_daily.parquet')
    save_table(users,args.output/'user_features.parquet')
    engagement=pd.DataFrame(engagement,columns=['user_id','feature_window_days','event_type','source_id','event_created_utc',
        'direct_replies','first_reply_hours','snapshot_score','snapshot_post_num_comments','snapshot_warning'])
    save_table(engagement,args.output/'first_event_engagement.parquet')
    evidence=pd.DataFrame(evidence_rows,columns=['user_id','source_id','created_utc','subreddit','claim_type','asset','claimed_units',
        'negation_nearby','question_context','evidence_excerpt','verification'])
    save_table(evidence,args.output/'position_claim_evidence.parquet')
    # Explicit feature groups prevent silently treating retrospective snapshots as predictors.
    catalog=[]
    identifiers={'user_id','entry_utc','entry_datetime_utc','observation_complete','lookback_days','followup_days','target_lookback_status',
                 'actual_crypto_holdings','actual_crypto_holdings_status','self_reported_holdings_evidence_status'}
    for name in users.columns:
        if name.startswith('outcome_'):role='outcome_only'
        elif name.startswith('snapshot_'):role='retrospective_snapshot_exclude_from_prediction'
        elif name in identifiers:role='identifier_or_coverage_metadata'
        else:role='candidate_early_predictor'
        match=re.match(r'(?:snapshot_)?d(\d+)_',name)
        catalog.append({'column':name,'role':role,'feature_window_days':int(match.group(1)) if match else (30 if name.endswith('_first30d') else None),
           'notes':'Keyword and VADER features are unvalidated proxies; no causal interpretation.' if any(k in name for k in list(LEXICONS)+['tone','position_claim']) else ''})
    pd.DataFrame(catalog).to_csv(args.output/'feature_catalog.csv',index=False)
    groups={str(width):[x['column'] for x in catalog if x['role']=='candidate_early_predictor' and x['feature_window_days'] in (None,width)] for width in WINDOWS}
    (args.output/'predictor_groups.json').write_text(json.dumps(groups,indent=2)+'\n')
    # Small descriptive tables expose coverage and give a first check of the extraction.
    users.groupby('outcome_days30_90_category',dropna=False).size().rename('users').to_csv(args.output/'outcome_counts.csv')
    if observation_complete:
        summary=users.groupby('d7_first_comment_observed',dropna=False).agg(users=('user_id','size'))
        summary.to_csv(args.output/'coverage_summary.csv')
    return {'feature_columns':len(users.columns),'users':len(users),'position_evidence_rows':len(evidence),
        'first_event_engagement_rows':len(engagement),'scope':'all listed archive files' if observation_complete else 'preview only; all departure outcomes unknown'}
