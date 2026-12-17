from .project_paths import PROJECT_ROOT, DEPARTURE_DATA, CAUSAL_DATA, REPORTS_DIR
#!/usr/bin/env python3
"""Exploratory correlations and logistic regressions for the completed departure cohort."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import platform
import warnings
BASE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(BASE/'.cache/matplotlib'))
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WINDOWS=[1,3,7,14,30]
OUTCOMES=[f'outcome_{period}_target_inactive' for period in ['days30_60','days30_90','days60_90','days90_120']]+['outcome_days30_90_reddit_inactive']
PRIMARY='outcome_days30_90_target_inactive'
# Suffix, transformation, conceptual group. Selection is fixed before fitting.
FEATURES=[
 ('target_comments','log1p','activity'),('target_posts','log1p','activity'),
 ('target_active_days','log1p','activity'),('other_reddit_comments','log1p','elsewhere'),
 ('other_crypto_events','log1p','elsewhere'),('distinct_repliers','log1p','engagement'),
 ('direct_replies_received','log1p','engagement'),('own_replies_to_received_comments','log1p','engagement'),
 ('first_contribution_any_reply','binary','engagement'),
 ('first_contribution_reply_within_24h','binary','engagement'),
 ('first_contribution_first_reply_hours','log1p','engagement_conditional'),
 ('first_post_observed','binary','post'),('first_post_direct_replies','log1p','post_conditional'),
 ('first_post_thread_comments_from_others','log1p','post_conditional'),
 ('comment_mean_words','log1p','own_language'),('comment_mean_vader_tone','identity','own_language'),
 ('comment_question_share','identity','own_language'),('comment_help_seeking_share','identity','own_language'),
 ('comment_technical_share','identity','own_language'),('comment_speculation_share','identity','own_language'),
 ('comment_risk_loss_share','identity','own_language'),('comment_hostile_wording_share','identity','own_language'),
 ('comment_exit_language_share','identity','own_language'),('comment_position_claim_share','identity','own_language'),
 ('received_reply_mean_vader_tone','identity','reply_language_conditional'),
 ('received_reply_hostile_wording_share','identity','reply_language_conditional'),
 ('received_reply_welcoming_wording_share','identity','reply_language_conditional'),
 ('received_reply_technical_share','identity','reply_language_conditional'),
 ('max_observed_target_gap_days','identity','activity'),('hours_since_last_target_activity','log1p','activity'),
 ('target_text_unavailable_share','identity','text_availability')]


def numeric(series):
    return pd.to_numeric(series,errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)


def load_data(folder):
    status=json.loads((folder/'run_status.json').read_text())
    if status.get('status')!='complete' or status.get('synthetic') or not status.get('observation_complete'):
        raise ValueError('Require complete REAL observation coverage; synthetic/preview/failed runs are refused.')
    f=pd.read_parquet(folder/'user_features.parquet')
    if f.user_id.duplicated().any() or not f.observation_complete.eq(True).all():
        raise ValueError('Require one row per user and complete observation flags.')
    if f[OUTCOMES].isna().any().any():
        raise ValueError('An outcome is unobserved. Do not interpret missing follow-up as inactivity.')
    # Derived exposure distinguishes no response from missing response-time/tone.
    for day in WINDOWS:
        replies=numeric(f[f'd{day}_first_contribution_direct_replies'])
        f[f'd{day}_first_contribution_any_reply']=replies.gt(0).astype(float).where(replies.notna())
    return f,status


def transform(series,kind):
    x=numeric(series)
    if kind=='log1p':
        if x.dropna().lt(0).any():raise ValueError('Negative count/latency in log1p exposure.')
        x=np.log1p(x)
    return x


def base_controls(f):
    out=pd.DataFrame(index=f.index)
    out['prior_log_reddit_events']=np.log1p(numeric(f.prior_reddit_comments)+numeric(f.prior_reddit_posts))
    out['first_event_submission']=f.first_target_event_type.eq('submission').astype(float)
    day=pd.to_datetime(f.entry_utc,unit='s',utc=True).dt.day
    week=((day-1)//7).astype(str)
    out=pd.concat([out,pd.get_dummies(week,prefix='entry_week',drop_first=True,dtype=float)],axis=1)
    return out


def fit_logit(y,x,controls=None,min_n=100,min_support=15):
    """Complete-case focal association; counts log-transformed by caller."""
    controls=controls if controls is not None else pd.DataFrame(index=x.index)
    data=pd.concat([numeric(y).rename('y'),numeric(x).rename('focal'),controls],axis=1).dropna()
    n=len(data);result={'n':n,'inactive':int(data.y.sum()) if n else 0,'active':int(n-data.y.sum()) if n else 0}
    if n<min_n:return result|{'status':'skipped','reason':'fewer_than_100_complete_cases'}
    if data.focal.nunique()<2:return result|{'status':'skipped','reason':'constant_focal'}
    binary=set(data.focal.unique())<={0.,1.}
    nonzero=int(data.focal.ne(0).sum())
    if binary:
        if min(nonzero,n-nonzero)<min_support:return result|{'status':'skipped','reason':'fewer_than_15_in_a_binary_exposure_group'}
        effect_unit='presence vs absence (0 to 1)';scale=1.
    else:
        if nonzero<min_support or data.focal.nunique()<3:return result|{'status':'skipped','reason':'sparse_or_insufficient_exposure_support'}
        scale=float(data.focal.std(ddof=0))
        data['focal']=(data.focal-data.focal.mean())/scale
        effect_unit='per 1 SD of transformed exposure'
    X=data.drop(columns='y')
    # Constant controls carry no information within a complete-case subgroup.
    X=X.drop(columns=[k for k in X if k!='focal' and X[k].nunique()<2])
    X=sm.add_constant(X,has_constant='add').astype(float)
    result.update(parameters=X.shape[1],exposure_scale_sd=scale,effect_unit=effect_unit)
    if np.linalg.matrix_rank(X.to_numpy())<X.shape[1]:return result|{'status':'skipped','reason':'rank_deficient_design'}
    if min(result['inactive'],result['active'])<max(20,5*X.shape[1]):
        return result|{'status':'skipped','reason':'too_few_minority_outcomes_for_model_size'}
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model=sm.GLM(data.y,X,family=sm.families.Binomial()).fit(cov_type='HC1',maxiter=100)
        if not model.converged or any(issubclass(w.category,PerfectSeparationWarning) for w in caught):
            return result|{'status':'skipped','reason':'nonconvergence_or_separation'}
        beta=float(model.params['focal']);se=float(model.bse['focal'])
        if not np.isfinite(beta+se) or abs(beta)>15 or se>5:
            return result|{'status':'skipped','reason':'unstable_or_unbounded_coefficient'}
        lo,hi=model.conf_int().loc['focal']
        return result|{'status':'ok','reason':'','coefficient':beta,'robust_se':se,'odds_ratio':float(np.exp(beta)),
          'ci95_low':float(np.exp(lo)),'ci95_high':float(np.exp(hi)),'p_value':float(model.pvalues['focal'])}
    except Exception as exc:
        return result|{'status':'failed','reason':type(exc).__name__}


def correlations(f,out):
    columns=[f'd7_{suffix}' for suffix,_,_ in FEATURES]+[
        'prior_reddit_comments','prior_reddit_posts','prior_active_days','prior_subreddits']
    rows=[]
    for a,b in itertools.combinations(columns,2):
        pair=f[[a,b]].apply(numeric).dropna()
        if len(pair)<100 or min(pair[a].nunique(),pair[b].nunique())<2:continue
        rho,p=stats.spearmanr(pair[a],pair[b])
        rows.append({'variable_1':a,'variable_2':b,'n':len(pair),'spearman_rho':rho,'p_value':p})
    table=pd.DataFrame(rows)
    table['q_bh']=multipletests(table.p_value,method='fdr_bh')[1]
    table['q_by']=multipletests(table.p_value,method='fdr_by')[1]
    table.sort_values('p_value').to_csv(out/'pairwise_correlations.csv',index=False)
    selected=['prior_reddit_comments','d7_target_comments','d7_target_posts','d7_target_active_days',
        'd7_direct_replies_received','d7_distinct_repliers','d7_comment_mean_words','d7_comment_mean_vader_tone',
        'd7_comment_help_seeking_share','d7_comment_technical_share','d7_received_reply_mean_vader_tone']
    matrix=f[selected].apply(numeric).corr(method='spearman',min_periods=100)
    labels=[s.replace('d7_','').replace('prior_reddit_comments','prior Reddit comments').replace('_',' ') for s in selected]
    fig,ax=plt.subplots(figsize=(11,9))
    im=ax.imshow(np.ma.masked_invalid(matrix.to_numpy(float)),cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(labels)),labels=labels,rotation=65,ha='right',fontsize=8)
    ax.set_yticks(range(len(labels)),labels=labels,fontsize=8)
    ax.set_title('Seven-day feature correlations (pairwise complete observations)')
    fig.colorbar(im,ax=ax,label='Spearman correlation');fig.tight_layout()
    fig.savefig(out/'feature_correlations.png',dpi=160);plt.close(fig)
    return table


def regression_grid(f,out):
    controls=base_controls(f);rows=[]
    for day in WINDOWS:
        for suffix,kind,group in FEATURES:
            column=f'd{day}_{suffix}';x=transform(f[column],kind)
            for outcome in OUTCOMES:
                for spec in ['unadjusted','baseline_adjusted','activity_adjusted']:
                    meta={'window_days':day,'predictor':column,'transformation':kind,'group':group,'outcome':outcome,'specification':spec}
                    if spec=='activity_adjusted' and group=='activity':
                        rows.append(meta|{'status':'not_applicable','reason':'activity_exposure_is_not_adjusted_for_its_own_total'})
                        continue
                    C=pd.DataFrame(index=f.index) if spec=='unadjusted' else controls.copy()
                    if spec=='activity_adjusted':
                        C['early_log_target_events']=np.log1p(numeric(f[f'd{day}_target_comments'])+numeric(f[f'd{day}_target_posts']))
                    result=fit_logit(f[outcome],x,C)
                    rows.append(meta|result)
        print(f'Finished regression window: first {day} day(s).',flush=True)
    table=pd.DataFrame(rows)
    # Count unsuccessful/unsupported planned tests conservatively as p=1.
    planned=table.status.ne('not_applicable')
    for method,label in [('fdr_bh','q_bh_global'),('fdr_by','q_by_global')]:
        table.loc[planned,label]=multipletests(table.loc[planned,'p_value'].fillna(1),method=method)[1]
    table.sort_values(['status','p_value'],na_position='last').to_csv(out/'all_regressions.csv',index=False)
    table.loc[table.status.eq('ok')].sort_values('p_value').to_csv(out/'successful_regressions.csv',index=False)
    table.loc[~table.status.eq('ok')].to_csv(out/'skipped_models.csv',index=False)
    primary=table.loc[table.window_days.eq(7)&table.outcome.eq(PRIMARY)&table.specification.eq('activity_adjusted')&table.status.eq('ok')].copy()
    primary.sort_values('p_value').to_csv(out/'primary_7day_social_models.csv',index=False)
    if len(primary):
        plot=primary.sort_values('coefficient').copy()
        labels=plot.predictor.str.replace('d7_','',regex=False).str.replace('_',' ',regex=False)
        fig,ax=plt.subplots(figsize=(10,max(5,.35*len(plot))))
        ax.errorbar(plot.odds_ratio,np.arange(len(plot)),xerr=np.vstack([plot.odds_ratio-plot.ci95_low,plot.ci95_high-plot.odds_ratio]),fmt='o',capsize=2,color='#246c91')
        ax.axvline(1,color='#777',linestyle='--');ax.set_xscale('log')
        ax.set_yticks(np.arange(len(plot)),labels=labels,fontsize=8)
        ax.set(xlabel='Odds ratio for target inactivity, days 30–90 (pointwise 95% CI)',
            title='Seven-day social/language associations, adjusted for early activity')
        sig=int(plot.q_bh_global.lt(.05).sum())
        fig.text(.5,.005,f'Continuous: per 1 SD transformed exposure; binary: presence vs absence. {sig}/{len(plot)} pass global BH q < .05.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.025,1,1]);fig.savefig(out/'primary_odds_ratios.png',dpi=160);plt.close(fig)
    return table


def summaries(f,out):
    counts=[]
    for outcome in OUTCOMES:
        counts.append({'outcome':outcome,'n':len(f),'inactive':int(f[outcome].sum()),'active':int((~f[outcome].astype(bool)).sum()),
                       'inactive_percent':100*float(f[outcome].mean())})
    counts=pd.DataFrame(counts);counts.to_csv(out/'outcome_summary.csv',index=False)
    sample=[]
    for suffix,_,group in FEATURES:
        col='d7_'+suffix;x=numeric(f[col])
        sample.append({'predictor':col,'group':group,'observed_n':int(x.notna().sum()),'missing_n':int(x.isna().sum()),
          'nonzero_n':int(x.dropna().ne(0).sum()),'unique_values':int(x.nunique()),'median':x.median(),'maximum':x.max()})
    pd.DataFrame(sample).to_csv(out/'feature_coverage.csv',index=False)
    f.groupby('outcome_days30_90_category').size().rename('users').to_csv(out/'departure_categories.csv')
    return counts


def adjustment_figure(table,out):
    subset=table.loc[table.window_days.eq(7)&table.outcome.eq(PRIMARY)&table.status.eq('ok')]
    specs=['unadjusted','baseline_adjusted','activity_adjusted']
    labels=['No controls','Prior activity + entry controls','Also control early target activity']
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),sharey=True)
    for ax,suffix in zip(axes,['direct_replies_received','distinct_repliers']):
        block=subset.loc[subset.predictor.eq('d7_'+suffix)].set_index('specification').reindex(specs)
        ax.errorbar(block.odds_ratio,[0,1,2],xerr=np.vstack([block.odds_ratio-block.ci95_low,block.ci95_high-block.odds_ratio]),fmt='o',capsize=3,color='#246c91')
        ax.axvline(1,color='#888',linestyle='--');ax.set_xscale('log')
        ax.set_title(suffix.replace('_',' '));ax.set_yticks([0,1,2],labels=labels)
        ax.set_xlabel('Odds ratio for inactivity, days 30–90')
    axes[0].invert_yaxis()
    fig.suptitle('Reply-count associations change after controlling early activity')
    fig.text(.5,.015,'Effects per 1 SD increase in log(1 + count); pointwise 95% CIs. Same 500 users in each model. Observational associations.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(out/'adjustment_comparison.png',dpi=160);plt.close(fig)


def write_report(f,table,corr,counts,status,out):
    ok=table.loc[table.status.eq('ok')]
    significant=ok.loc[ok.q_bh_global.lt(.05)]
    primary=ok.loc[ok.window_days.eq(7)&ok.outcome.eq(PRIMARY)&ok.specification.eq('activity_adjusted')].sort_values('p_value')
    summary={'users':len(f),'synthetic':False,'source_revision':status['source_revision'],
       'successful_models':len(ok),'planned_tests':int(table.status.ne('not_applicable').sum()),
       'bh_significant_models':len(significant),'by_significant_models':int(ok.q_by_global.lt(.05).sum()),
       'correlation_tests':len(corr),'seven_day_primary_social_models':len(primary),
       'seven_day_primary_social_bh_significant':int(primary.q_bh_global.lt(.05).sum())}
    (out/'analysis_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    focus=ok.loc[ok.window_days.eq(7)&ok.outcome.eq(PRIMARY)&ok.predictor.isin([
        'd7_target_active_days','d7_target_comments','d7_direct_replies_received','d7_distinct_repliers',
        'd7_received_reply_mean_vader_tone'])]
    focus[['predictor','specification','n','odds_ratio','ci95_low','ci95_high','p_value','q_bh_global']].sort_values(
        ['predictor','specification']).to_csv(out/'key_associations.csv',index=False)
    lines=['Exploratory regression analysis: November 2017 r/Bitcoin newcomers',
      f'{len(f)} users with complete observation in the listed public archive files.',
      f'{len(ok)} fitted logistic models; {summary["planned_tests"]} planned hypothesis tests counted in multiplicity correction.',
      f'{len(significant)} model results have global Benjamini-Hochberg q < .05; these are overlapping analyses, not independent discoveries.',
      '', 'PRIMARY OUTCOME: no observed target-community contributions during elapsed days [30,90).',
      'Baseline controls: log(1 + prior 90-day Reddit posts/comments), first contribution type, entry-week category.',
      'Activity-adjusted models additionally control log(1 + target posts/comments in the same early window).',
      'Replies and activity share an observation window. Activity adjustment may block a pathway through which replies matter; it is not an estimate of their total causal effect.',
      'One focal predictor per model; these are not a single model containing all columns.',
      'Count/length/latency exposures are log1p transformed and standardized within complete cases.',
      'Other continuous exposures are standardized; binary exposures compare presence vs absence.',
      'Odds ratios >1 mean higher odds of observed inactivity; odds ratios are NOT probability ratios.',
      'Missing reply tone/latency is not imputed as neutral or fast: those analyses are conditional on observing replies.',
      'Sparse exposures, small subgroups, separation, rank deficiency, and nonconvergence are explicitly audited.',
      'HC1 sandwich standard errors; 95% intervals are pointwise, not multiple-test simultaneous intervals.',
      'Global BH and more conservative BY q-values include unsupported/failed planned tests as p=1.',
      '', 'Seven-day social/language associations after early-activity adjustment:',
      primary[['predictor','n','odds_ratio','ci95_low','ci95_high','p_value','q_bh_global','q_by_global']].round(5).to_string(index=False),
      '', 'LIMITS: exploratory associations in one subreddit/entry month; no held-out cohort or causal identification.',
      'Some first-week activity predictors are persistence measures, not explanations of motivation.',
      'Text is archived and can reflect later edits; VADER/keyword categories are imperfect proxies.',
      'Archived votes/flairs/moderation snapshots, all follow-up features, and unverified quantity claims are excluded.',
      'No activity in the archive does not establish account deletion, no reading, or an actual reason for leaving.',
      'Repeating related tests across windows/outcomes does not provide independent replication.']
    (out/'report.txt').write_text('\n'.join(lines)+'\n')
    # A portable local report with no raw usernames or comment text.
    import html
    adjustment_figure(table,out)
    imgs=''.join(f'<h2>{label}</h2><img src="{name}" style="max-width:100%">' for name,label in [
        ('adjustment_comparison.png','Community-response association before and after activity adjustment'),
        ('feature_correlations.png','Feature relationships'),('primary_odds_ratios.png','Adjusted seven-day associations')] if (out/name).exists())
    head='<html><head><meta charset="utf-8"><title>Reddit departure analysis</title><style>body{font-family:system-ui;margin:40px auto;max-width:1250px;padding:0 20px;color:#183044}table{border-collapse:collapse;font-size:12px}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap}h1,h2{color:#164b63}</style></head><body>'
    body='<h1>Early participation and later Reddit inactivity</h1><p>Exploratory analysis of 500 November 2017 r/Bitcoin newcomers. Associations do not establish why someone leaves.</p>'
    key=ok.loc[ok.window_days.eq(7)&ok.outcome.eq(PRIMARY)&ok.predictor.eq('d7_direct_replies_received')].set_index('specification')
    findings='<h2>Main observations</h2><ul><li>More early participation is associated with later retention.</li>'
    if {'baseline_adjusted','activity_adjusted'} <= set(key.index):
        findings+=f'<li>Reply counts have an odds ratio of {key.loc["baseline_adjusted","odds_ratio"]:.2f} before controlling early target activity, and {key.loc["activity_adjusted","odds_ratio"]:.2f} after adding that control.</li>'
    findings+=f'<li>{int(primary.q_bh_global.lt(.05).sum())} of {len(primary)} seven-day social/language models pass the global BH threshold after activity adjustment.</li></ul><p>This does not establish causation or prove community responses have no effect; activity and replies are measured during the same window.</p>'
    body+=findings+counts.round(2).to_html(index=False)+imgs+'<h2>Seven-day social/language models</h2>'+primary[['predictor','n','odds_ratio','ci95_low','ci95_high','p_value','q_bh_global','q_by_global']].round(5).to_html(index=False)
    body+='<h2>Methods and limitations</h2><pre>'+html.escape('\n'.join(lines[5:20]+lines[-6:]))+'</pre></body></html>'
    (out/'report.html').write_text(head+body)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=DEPARTURE_DATA)
    p.add_argument('--output',type=Path,default=(REPORTS_DIR/'departure_exploratory'))
    args=p.parse_args(argv);args.output.mkdir(parents=True,exist_ok=True)
    f,status=load_data(args.input)
    summaries_table=summaries(f,args.output)
    corr=correlations(f,args.output)
    table=regression_grid(f,args.output)
    summary=write_report(f,table,corr,summaries_table,status,args.output)
    provenance={'input_sha256':hashlib.sha256((args.input/'user_features.parquet').read_bytes()).hexdigest(),
       'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
       'statsmodels':sm.__version__,'windows':WINDOWS,'outcomes':OUTCOMES,'feature_suffixes':FEATURES,
       'run_config':json.loads((args.input/'config.json').read_text())}
    (args.output/'analysis_config.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(summary,indent=2));print('Report:',args.output/'report.html')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
