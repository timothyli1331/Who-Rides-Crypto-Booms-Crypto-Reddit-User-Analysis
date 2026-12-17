"""Binary community exposures and cross-fitted AIPW average risk differences.

No API calls, archive scans, score blending, or automatic causal claims.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .causal_ml import BASELINE, OUTCOME
from .project_paths import CAUSAL_DATA, DEPARTURE_DATA, REPORTS_DIR


def define_binary_exposure(table, counts, mode):
    """No-reply contrast uses counts only; negative contrast is among recipients."""
    if table.user_id.duplicated().any() or counts.user_id.duplicated().any():
        raise ValueError('User IDs must be unique.')
    if set(table.user_id)!=set(counts.user_id):
        raise ValueError('Reply counts must cover exactly the analysis cohort.')
    fields=['reply_count'] if mode=='no-reply' else ['reply_count','negative_count','unknown_count']
    data=table.drop(columns=[c for c in fields if c in table]).merge(
        counts[['user_id']+fields],on='user_id',validate='one_to_one')
    for col in fields:
        values=pd.to_numeric(data[col],errors='coerce')
        if values.isna().any() or (values<0).any() or (values%1!=0).any():
            raise ValueError('Reply counts must be observed nonnegative integers: '+col)
        data[col]=values.astype(int)
    if mode=='no-reply':
        data['binary_treatment']=data.reply_count.eq(0).astype(float)
        data['exposure_status']='classified'
    elif mode=='negative':
        if (data.negative_count+data.unknown_count>data.reply_count).any():
            raise ValueError('Negative and unknown counts exceed total replies.')
        data['binary_treatment']=np.nan
        data['exposure_status']='unknown_reply_treatment'
        no_reply=data.reply_count.eq(0)
        data.loc[no_reply,'exposure_status']='excluded_no_replies'
        negative=data.reply_count.gt(0)&data.negative_count.gt(0)
        nonnegative=data.reply_count.gt(0)&data.negative_count.eq(0)&data.unknown_count.eq(0)
        data.loc[negative,'binary_treatment']=1.
        data.loc[nonnegative,'binary_treatment']=0.
        data.loc[negative|nonnegative,'exposure_status']='classified'
    else:raise ValueError('Unknown exposure mode.')
    return data


def aipw_scores(y,t,e,m0,m1,clip=.025):
    """Orthogonal pseudo-outcome; clipping is explicit and audited by the caller."""
    if not 0<clip<.5:raise ValueError('Propensity clip must lie between zero and 0.5.')
    p=np.clip(np.asarray(e,dtype=float),clip,1-clip)
    return m1-m0+t*(y-m1)/p-(1-t)*(y-m0)/(1-p)


def estimate_binary_ate(table, *, seed=424, folds=5, trees=200, clip=.025, controls=None, split_by_week=False):
    """Cross-fitted AIPW ATE under identification assumptions; otherwise diagnostic.

    Complete-case population only. CATEs and subgroup searches are not performed.
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    controls=list(BASELINE if controls is None else controls)
    if not controls or len(set(controls))!=len(controls) or set(controls)-set(BASELINE):
        raise ValueError('Controls must be a nonempty, unique subset of the defined baseline features.')
    required=controls+['binary_treatment',OUTCOME]
    missing=[c for c in required if c not in table or table[c].isna().all()]
    if missing:raise ValueError('Required measurements unavailable: '+', '.join(missing))
    data=table.dropna(subset=required).copy()
    if len(data)<max(50,folds*10):raise ValueError('Too few complete cases.')
    if not data.binary_treatment.isin([0,1]).all() or not data[OUTCOME].isin([0,1]).all():
        raise ValueError('Treatment and outcome must be binary.')
    if not data.outcome_observation_complete.fillna(False).all():
        raise ValueError('Incomplete outcomes require a censoring-aware design.')
    if data.outcome_followup_days.nunique()!=1:
        raise ValueError('Unequal follow-up horizons require a censoring-aware design.')
    t=data.binary_treatment.to_numpy(dtype=int);y=data[OUTCOME].to_numpy(dtype=float)
    groups=np.bincount(t,minlength=2)
    if groups.min()<max(25,folds):raise ValueError('Need at least 25 complete users in each exposure group.')
    X=data[controls].to_numpy(dtype=float)
    if not np.isfinite(X).all():raise ValueError('Baseline controls must be finite.')
    e=np.zeros(len(data));m0=np.zeros(len(data));m1=np.zeros(len(data));fold_id=np.zeros(len(data),dtype=int)
    if split_by_week:
        weeks=pd.to_datetime(data.entry_utc,unit='s',utc=True).dt.strftime('%Y-%W')
        if weeks.nunique()<folds:raise ValueError('Too few entry weeks for grouped cross-fitting.')
        splits=StratifiedGroupKFold(folds,shuffle=True,random_state=seed).split(X,t,groups=weeks)
    else:
        splits=StratifiedKFold(folds,shuffle=True,random_state=seed).split(X,t)
    for k,(train,test) in enumerate(splits):
        if len(np.unique(t[train]))<2:raise ValueError('A training fold lacks both exposure arms; insufficient calendar support.')
        propensity=RandomForestClassifier(n_estimators=trees,min_samples_leaf=10,
            max_features=.8,random_state=seed+k,n_jobs=1)
        propensity.fit(X[train],t[train]);e[test]=propensity.predict_proba(X[test])[:,1]
        for group,pred in [(0,m0),(1,m1)]:
            rows=train[t[train]==group]
            model=RandomForestRegressor(n_estimators=trees,min_samples_leaf=10,
                max_features=.8,random_state=seed+k,n_jobs=1)
            model.fit(X[rows],y[rows]);pred[test]=model.predict(X[test])
        fold_id[test]=k
    scores=aipw_scores(y,t,e,m0,m1,clip=clip)
    theta=float(scores.mean());influence=scores-theta
    iid_se=float(np.std(influence,ddof=1)/np.sqrt(len(data)))
    clusters=pd.to_datetime(data.entry_utc,unit='s',utc=True).dt.strftime('%Y-%W')
    totals=pd.DataFrame({'cluster':clusters.to_numpy(),'influence':influence}).groupby('cluster').influence.sum()
    g=len(totals)
    cluster_se=float(np.sqrt(g/(g-1)*np.sum(totals.to_numpy()**2))/len(data)) if g>1 else None
    result={
        'method':'Cross-fitted augmented inverse probability weighting (AIPW)',
        'interpretation':'Adjusted average risk difference; ATE only under consistency, conditional exchangeability and positivity. Identification not approved.',
        'estimand':'E[Y(1)-Y(0)] in the retained complete-case population under identification assumptions',
        'cate_estimated':False,'outcome':OUTCOME,'controls':controls,
        'omitted_baseline_controls':[c for c in BASELINE if c not in controls],
        'n':len(data),'input_users':len(table),'excluded_incomplete':len(table)-len(data),
        'treated_users':int(groups[1]),'comparison_users':int(groups[0]),
        'unadjusted_risk_treated':float(y[t==1].mean()),'unadjusted_risk_comparison':float(y[t==0].mean()),
        'adjusted_risk_difference':theta,'adjusted_risk_difference_percentage_points':100*theta,
        'iid_se_diagnostic_only':iid_se,'calendar_week_clusters':g,'calendar_cluster_se_diagnostic_only':cluster_se,
        'cluster_ci95': [theta-1.96*cluster_se,theta+1.96*cluster_se] if g>=20 else None,
        'parameters':{'folds':folds,'seed':seed,'crossfit_split':'entry-week grouped' if split_by_week else 'individual stratified','propensity':'RandomForestClassifier',
            'outcome_models':'Separate RandomForestRegressor per treatment arm',
            'n_estimators':trees,'min_samples_leaf':10,'max_features':.8,'n_jobs':1,
            'propensity_clip':clip,'automatic_trimming':False,'sample_weighting':False},
        'overlap':{'raw_propensity_quantiles':{str(q):float(np.quantile(e,q)) for q in [0,.01,.1,.5,.9,.99,1]},
            'clipped_users':int(((e<clip)|(e>1-clip)).sum()),
            'raw_propensity_outside_0p1_0p9':int(((e<.1)|(e>.9)).sum())},
        'limitations':[
            'Unobserved motivation, topic, contribution quality and holdings can confound treatment and inactivity.',
            'Baseline controls precede exposure; participation and reactions within 72 hours can feed back.',
            'No reply has multiple causes and reply versions; consistency of a reply intervention is not established.',
            'Conditioning on receiving a reply changes the population and may induce selection bias.',
            'First 90-day gap confirmed by day 120 differs from permanent departure; silence may start during exposure measurement.',
            'Few entry-week clusters do not support reliable clustered intervals.',
            'Propensity clipping stabilizes weights but can introduce bias; inspect overlap before interpreting estimates.',
            'AIPW estimates can lie outside [-1,1] in finite samples; results are not clipped to look plausible.',
            'Human/LLM measurement error and complete-case exclusions can bias the negative-treatment comparison.']}
    audit=data[['user_id','entry_utc','binary_treatment',OUTCOME]].copy()
    audit['fold']=fold_id;audit['propensity_raw']=e;audit['propensity_used']=np.clip(e,clip,1-clip)
    audit['outcome_prediction_0']=m0;audit['outcome_prediction_1']=m1;audit['aipw_score']=scores
    return result,audit


def load_analysis(mode):
    from .community_causal import all_pairs,build_scores
    table=pd.read_parquet(CAUSAL_DATA/'dag_analysis_table.parquet')
    features=pd.read_parquet(DEPARTURE_DATA/'user_features.parquet')
    if not features.observation_complete.fillna(False).all():
        raise ValueError('Incomplete source observation: zero observed replies cannot establish no reply.')
    if set(features.user_id)!=set(table.user_id):raise ValueError('Source cohort mismatch.')
    provenance={'reply_window_hours':72,'source':'Existing local posts, comments and direct reply files',
        'new_archive_scans':0,'new_llm_calls':0,'outcome_horizon_days':120,
        'landmark':'Exposure assessed by entry + 72h; outcome is first confirmed gap by entry + 120d',
        'scope':'Direct replies to any target contribution; both contribution and reply must occur in [entry,entry+72h). Excludes self replies and AutoModerator.'}
    if mode=='no-reply':
        pairs=all_pairs()
        counts=table[['user_id']].copy()
        counts['reply_count']=counts.user_id.map(pairs.groupby('user_id').size()).fillna(0).astype(int)
        provenance['contrast']='T=1 no qualifying replies; T=0 at least one qualifying reply'
        provenance['requires_sentiment']=False
    else:
        pointer=CAUSAL_DATA/'community_judge_v1/latest_groq_run.txt'
        if not pointer.exists():raise ValueError('Complete the LLM judge workflow before negative-treatment analysis.')
        run=Path(pointer.read_text().strip())
        # Shared builder validates the frozen held-out evaluation, all predictions,
        # exact evidence and current source hashes. It makes no network calls/fits.
        scores,pairs,evaluation=build_scores(run)
        counts=scores[['user_id','contextual_reply_count','contextual_negative_replies','contextual_unknown_replies']].rename(
            columns={'contextual_reply_count':'reply_count','contextual_negative_replies':'negative_count','contextual_unknown_replies':'unknown_count'})
        provenance.update({'contrast':'Among recipients: T=1 any confirmed negative reply; T=0 all replies positive/neutral',
            'requires_sentiment':True,'judge_run':str(run),'label_source':'Contextual LLM with post-evaluation human overrides',
            'uncertainty_rule':'Any known negative establishes T=1 even if another reply is unknown. Without a known negative, any unknown reply leaves treatment missing.',
            'heldout_evaluation':evaluation})
    return define_binary_exposure(table,counts,mode),provenance


def grouped_cate(table,audit):
    """Prespecified group-conditional AIPW means, not individual causal forests.

    Groups use only pre-entry Reddit active days. No outcome-based subgroup search.
    """
    if table.user_id.duplicated().any() or audit.user_id.duplicated().any():
        raise ValueError('Duplicate users in CATE input.')
    data=audit.merge(table[['user_id','prior_active_days']],on='user_id',validate='one_to_one')
    if data.prior_active_days.isna().any():raise ValueError('Prior experience missing.')
    data['prior_experience_group']=pd.cut(data.prior_active_days,[-1,0,7,30,float('inf')],
        labels=['0 active days','1–7 active days','8–30 active days','31+ active days'])
    rows=[]
    for label,g in data.groupby('prior_experience_group',observed=True):
        n=len(g);n1=int(g.binary_treatment.eq(1).sum());n0=n-n1
        supported=n>=50 and min(n0,n1)>=25
        effect=float(g.aipw_score.mean()) if supported else None
        clusters=pd.to_datetime(g.entry_utc,unit='s',utc=True).dt.strftime('%Y-%W')
        k=clusters.nunique();se=None
        if supported and k>=20:
            totals=pd.DataFrame({'cluster':clusters.to_numpy(),'v':g.aipw_score.to_numpy()-effect}).groupby('cluster').v.sum()
            se=float(np.sqrt(k/(k-1)*np.sum(totals.to_numpy()**2))/n)
        rows.append({'prior_experience_group':str(label),'users':n,'treated':n1,'comparison':n0,
            'status':'estimated_exploratory' if supported else 'insufficient_group_support',
            'conditional_risk_difference':effect,
            'conditional_difference_percentage_points':100*effect if effect is not None else None,
            'calendar_week_clusters':int(k),'cluster_ci95_pointwise_diagnostic':
                [effect-1.96*se,effect+1.96*se] if se is not None else None,
            'clipped_users':int(g.propensity_raw.ne(g.propensity_used).sum())})
    return {'method':'Prespecified group average treatment effects (grouped CATE/GATE)',
        'moderator':'prior_active_days over the 90-day pre-entry lookback',
        'groups':['0','1–7','8–30','31+'],'estimation':'Mean cross-fitted AIPW score within baseline-defined group',
        'interpretation':'Exploratory conditional adjusted risk differences; causal interpretation requires identification assumptions.',
        'individual_cate_model':False,'automatic_subgroup_search':False,
        'simultaneous_inference':False,'warning':'Group differences are not established effect heterogeneity; intervals are pointwise diagnostics and depend on adequate cluster counts.',
        'groups_results':rows}


def load_expanded_table(path):
    path=Path(path)
    statuspath=path.parent/'combined_status.json'
    if not statuspath.exists():raise ValueError('Expanded table requires its complete combined_status.json.')
    status=json.loads(statuspath.read_text())
    if status.get('status')!='complete':raise ValueError('Expanded cohort preparation is incomplete.')
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest()!=status.get('table_sha256'):
        raise ValueError('Expanded table changed after its completion marker.')
    table=pd.read_parquet(path)
    if not table.outcome_observation_complete.fillna(False).all():raise ValueError('Incomplete expanded outcomes.')
    if not table.source_observation_complete.fillna(False).all():raise ValueError('Incomplete expanded sources.')
    counts=table[['user_id','canonical_reply_count']].rename(columns={'canonical_reply_count':'reply_count'})
    return define_binary_exposure(table,counts,'no-reply'),{
        'contrast':'T=1 no replies; T=0 at least one direct reply in first72h',
        'source':str(path),'completion_status':status,'new_llm_calls':0,'new_archive_scans':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['no-reply','negative'])
    parser.add_argument('--cate-by',choices=['prior-activity'],help='Also estimate prespecified group-conditional effects.')
    parser.add_argument('--table',type=Path,help='Complete combined expansion table; no-reply mode only.')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--omit-traffic',action='store_true',help='Explicit alternative adjustment set excluding preceding-hour traffic; no silent variable dropping.')
    args=parser.parse_args()
    if args.table and args.mode!='no-reply':parser.error('Expanded negative-treatment labels are not prepared; use the original cohort for negative analysis.')
    table,provenance=load_expanded_table(args.table) if args.table else load_analysis(args.mode)
    out=args.output or REPORTS_DIR/'community_binary'/('expanded_'+args.mode if args.table else args.mode)
    out.mkdir(parents=True,exist_ok=True)
    table[['user_id','reply_count','binary_treatment','exposure_status']].to_csv(out/'exposure_audit.csv',index=False)
    desc=table.groupby('exposure_status',dropna=False).size().to_dict()
    grouped=table.groupby('binary_treatment',dropna=False)[OUTCOME].agg(['count','mean']).reset_index()
    grouped.to_csv(out/'unadjusted_groups.csv',index=False)
    controls=[c for c in BASELINE if c!='prior_hour_distinct_authors'] if args.omit_traffic else BASELINE
    result,audit=estimate_binary_ate(table,controls=controls)
    if args.omit_traffic:
        result['limitations'].append('Prior-hour traffic is explicitly omitted; residual posting-context confounding may remain.')
    result['exposure_definition']=provenance;result['classification_counts']=desc
    audit.to_csv(out/'crossfit_predictions.csv',index=False)
    if args.cate_by:
        cate=grouped_cate(table,audit)
        (out/'cate_prior_experience.json').write_text(json.dumps(cate,indent=2)+'\n')
        pd.DataFrame(cate['groups_results']).to_csv(out/'cate_prior_experience.csv',index=False)
        result['grouped_cate_estimated']=True
        result['cate_estimated']=True
        result['individual_cate_estimated']=False
        print(json.dumps(cate,indent=2))
    (out/'ate_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    print('Saved results:',out)


if __name__=='__main__':main()
