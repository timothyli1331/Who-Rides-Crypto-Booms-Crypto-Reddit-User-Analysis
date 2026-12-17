"""Explicit time settings and local remeasurement on the frozen recruited cohort.

Changing recruitment/lookback or requesting unobserved follow-up requires source
preparation. This module never scans, downloads, calls an API or fabricates coverage.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .rolling_disengagement import spell_summary,DAY

@dataclass(frozen=True)
class StudyWindows:
    newcomer_lookback_days: int = 90
    baseline_lookback_days: int = 90
    reply_window_hours: float = 72
    inactivity_days: int = 90
    followup_days: int = 120
    market_window_days: int = 30
    rally_lookback_days: int = 30
    activity_window_start_day: int = 30
    activity_window_end_day: int = 120
    post_gap_resumption_days: int | None = None

    def __post_init__(self):
        for key,value in asdict(self).items():
            if key=='post_gap_resumption_days' and value is None:continue
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):raise ValueError('Invalid time value: '+key)
            if key=='activity_window_start_day':
                if value<0:raise ValueError('Activity window start must be nonnegative.')
            elif value<=0:raise ValueError('Time values must be positive: '+key)
            if key!='reply_window_hours' and int(value)!=value:raise ValueError('Use whole days: '+key)
        if self.activity_window_start_day>=self.activity_window_end_day:raise ValueError('Activity window must have positive length.')
        if self.activity_window_end_day>self.followup_days:raise ValueError('Activity assessment exceeds follow-up.')
        if self.reply_window_hours/24>self.followup_days:raise ValueError('Reply window exceeds follow-up.')
        if self.market_window_days>=self.followup_days:raise ValueError('Market window must precede follow-up end.')

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()[:12]

    def table(self):
        meaning={
            'newcomer_lookback_days':'Recruitment scan starts this many days before cohort-month start; changing it requires resampling.',
            'baseline_lookback_days':'Pre-entry activity controls; changing requires rebuilding source features.',
            'reply_window_hours':'Both parent contribution and direct reply must occur inside this many hours after entry.',
            'inactivity_days':'Every post/comment before this deadline resets the inactivity clock.',
            'followup_days':'Observe each contributor for this many days after entry; no event means no confirmed gap by this horizon.',
            'market_window_days':'Post-entry price exposure window; changing requires recomputing minute-price features.',
            'rally_lookback_days':'Prior completed daily-close return window; changing requires recomputing regime features.',
            'activity_window_start_day':'Descriptive activity window start, inclusive; activity is not continuous membership.',
            'activity_window_end_day':'Descriptive activity window end, exclusive.',
            'post_gap_resumption_days':'None: any observed resumption after first gap before follow-up end; integer: return within this many days of gap confirmation (not group returner membership).'}
        return pd.DataFrame([{'parameter':key,'value':str(value),'meaning':meaning[key]} for key,value in asdict(self).items()])


def outcome_for_times(times,entry,observed_followup_days,windows):
    """Rolling gap, day-window activity and post-gap resumption/censoring; no group cohort labels."""
    if windows.followup_days>observed_followup_days:raise ValueError('Requested follow-up exceeds observed source coverage.')
    end=entry+windows.followup_days*DAY
    ts=np.asarray(times,dtype=float);ts=ts[np.isfinite(ts)&(ts>=entry)&(ts<end)]
    result=spell_summary(ts,entry,end,complete=True,gap_days=windows.inactivity_days)
    event=result['disengagement90_event_utc']
    # Rename legacy helper keys: these are not necessarily 90-day gaps now.
    result={key.replace('90',''):value for key,value in result.items()}
    in_activity_window=(ts>=entry+windows.activity_window_start_day*DAY)&(ts<entry+windows.activity_window_end_day*DAY)
    result['activity_window_contributions']=int(in_activity_window.sum())
    result['active_in_day_window']=bool(in_activity_window.any())
    if np.isfinite(event):
        returns=ts[ts>=event]
        deadline=end if windows.post_gap_resumption_days is None else event+windows.post_gap_resumption_days*DAY
        observed=returns[returns<deadline] if windows.post_gap_resumption_days is not None else returns
        found=bool(len(observed))
        result['resumed_after_gap_in_window']=True if found else False if end>=deadline else pd.NA
        result['resumption_window_fully_observed']=bool(end>=deadline)
        result['first_post_gap_contribution_utc']=float(observed.min()) if found else np.nan
    else:
        result['resumed_after_gap_in_window']=pd.NA
        result['resumption_window_fully_observed']=False
        result['first_post_gap_contribution_utc']=np.nan
    return result


def validate_local_coverage(windows):
    """The frozen cohort was recruited/prepared under these source constraints."""
    if windows.newcomer_lookback_days!=90:
        raise ValueError('Changing newcomer lookback requires rerunning discovery and resampling; the frozen cohort cannot be relabeled as a different newcomer population.')
    if windows.baseline_lookback_days!=90:
        raise ValueError('Changing baseline lookback requires rebuilding history features; existing baseline controls use90 days.')
    if windows.followup_days>120:
        raise ValueError('Only120 days of per-user follow-up are in the frozen source. Extend extraction before requesting more.')
    if windows.reply_window_hours>30*24:
        raise ValueError('Existing reply extraction covers only the first30 days; extend source extraction for longer windows.')


def remeasure_local(root,windows):
    """Recompute gaps, post-gap resumptions, day-window activity and reply tone from existing local text.

    This keeps the originally recruited cohort. Price exposure/regime features are
    not reinterpreted; requesting their new windows is recorded as pending rebuild.
    """
    from .community_causal import all_pairs
    from .causal_support import clean_text
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    validate_local_coverage(windows)
    root=Path(root);base=root/'data/causal/expansion_12000_v1'
    snapshot=pd.read_parquet(base/'completed_snapshot/combined_analysis_table.parquet')
    meta=json.loads((base/'completed_snapshot/combined_status.json').read_text())
    plan=json.loads((base/'expansion_plan.json').read_text());frames=[];analyzer=SentimentIntensityAnalyzer()
    retained_ids=set(snapshot.user_id)
    for item in plan['cohorts']:
        if item['month'] not in meta['included_months']:continue
        source=Path(item['data']);features=pd.read_parquet(source/'user_features.parquet')
        if not features.observation_complete.fillna(False).all():raise ValueError('Source observation incomplete.')
        lookup=pd.read_parquet(source/'private_user_lookup.parquet')
        cfg=json.loads((source/'config.json').read_text())
        events=pd.read_parquet(source/'user_events.parquet')
        own=events.loc[events.subreddit.str.lower().eq(cfg['subreddit'])].merge(lookup[['author','user_id']],on='author',validate='many_to_one')
        grouped={uid:g.created_utc.to_numpy() for uid,g in own.groupby('user_id')}
        rows=[]
        for u in features.itertuples(index=False):
            if u.user_id not in retained_ids:continue
            rows.append({'user_id':u.user_id,**outcome_for_times(grouped.get(u.user_id,[]),u.entry_utc,u.followup_days,windows)})
        pairs=all_pairs(source,window_hours=windows.reply_window_hours)
        text=pairs.text.map(clean_text)
        pairs['compound']=text.map(lambda t:analyzer.polarity_scores(t)['compound'] if t else np.nan)
        pairs['negative']=pairs.compound.le(-.05)&pairs.compound.notna();pairs['unknown']=pairs.compound.isna()
        counts=pairs.groupby('user_id').agg(reply_count=('user_id','size'),negative_count=('negative','sum'),unknown_count=('unknown','sum'))
        frame=pd.DataFrame(rows).merge(counts,on='user_id',how='left',validate='one_to_one')
        frame[['reply_count','negative_count','unknown_count']]=frame[['reply_count','negative_count','unknown_count']].fillna(0).astype(int)
        frames.append(frame)
    out=pd.concat(frames,ignore_index=True)
    if out.user_id.duplicated().any() or set(out.user_id)!=set(snapshot.user_id):raise ValueError('Remeasurement cohort mismatch.')
    return out


def refit_community_windows(root,windows,output):
    """Opt-in community-only refits with freshly measured timing labels.

    Market-window changes require price rebuilding, so no market ATE is silently
    reused here. Results stay separate from the fixed final report bundle.
    """
    if windows.market_window_days!=30 or windows.rally_lookback_days!=30:
        raise ValueError('Rebuild price/regime features before refitting changed market windows; existing30-day price controls are not silently relabeled.')
    from .binary_community_analysis import define_binary_exposure,estimate_binary_ate,grouped_cate
    from .causal_ml import BASELINE,OUTCOME
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    fresh=remeasure_local(root,windows)
    original=pd.read_parquet(root/'data/causal/expansion_12000_v1/completed_snapshot/combined_analysis_table.parquet')
    fields=[c for c in BASELINE if c!='prior_hour_distinct_authors']
    data=original[['user_id','entry_utc']+fields].merge(fresh,on='user_id',validate='one_to_one')
    data[OUTCOME]=data.disengaged_by_horizon
    data['outcome_observation_complete']=True;data['outcome_followup_days']=windows.followup_days
    for mode in ['no-reply','negative']:
        classified=define_binary_exposure(data,fresh[['user_id','reply_count','negative_count','unknown_count']],mode)
        result,audit=estimate_binary_ate(classified,controls=fields,split_by_week=True)
        result['window_settings']=asdict(windows)
        result['outcome_definition']=f'First{windows.inactivity_days}-day contribution gap confirmed by day{windows.followup_days}; legacy column name is not the definition.'
        result['reply_window_hours']=windows.reply_window_hours
        result['label_source']='Observed reply occurrence' if mode=='no-reply' else 'VADER general reply tone, not validated directed hostility'
        dest=output/mode;dest.mkdir(exist_ok=True)
        (dest/'ate_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
        (dest/'cate_prior_experience.json').write_text(json.dumps(grouped_cate(classified,audit),indent=2)+'\n')
        audit.to_csv(dest/'crossfit_predictions.csv',index=False)
    return output
