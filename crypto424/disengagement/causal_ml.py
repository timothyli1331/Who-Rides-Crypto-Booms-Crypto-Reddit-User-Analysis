"""Cross-fitted partially linear DML. Assumptions require a separate DAG review.

The default is a diagnostic adjusted association, not an identified causal claim.
The composite reaction score is continuous; its slope is not a binary ATE.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

BASELINE = ['prior_reddit_comments','prior_reddit_posts','prior_active_days',
            'prior_subreddits','prior_other_crypto_events','initial_sentiment',
            'entry_hour_sin','entry_hour_cos','entry_weekday_sin','entry_weekday_cos',
            'entry_day_index','initial_is_submission','prior30d_return',
            'prior_hour_distinct_authors']
TREATMENT = 'connection_score'
OUTCOME = 'disengaged90_by_horizon'


def readiness(table, treatment=TREATMENT):
    required = BASELINE + [treatment, OUTCOME]
    return pd.DataFrame([{'variable': c, 'missing': int(table[c].isna().sum()) if c in table else len(table),
                          'role': 'outcome' if c == OUTCOME else 'exposure' if c == treatment else 'baseline'}
                         for c in required])


def fit_reaction_dml(table, *, seed=424, folds=5, causal_assumptions_approved=False, treatment=TREATMENT):
    """PLR slope E[(T-m(X))(Y-g(X))]/E[(T-m(X))²].

    Uses held-out predictions from random forests. No automatic control dropping,
    no future-language/participation adjustment, and no strong-arrow weighting.
    Complete-case estimation changes the population and is reported explicitly.
    Calendar clustering below is an approximate cohort-dependence diagnostic;
    many independent periods are required for reliable clustered inference.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    audit = readiness(table,treatment=treatment)
    entirely_missing = audit.loc[audit.missing.eq(len(table)), 'variable'].tolist()
    if entirely_missing:
        raise ValueError('Required measurements unavailable; no controls silently dropped: '+', '.join(entirely_missing))
    required = BASELINE+[treatment, OUTCOME]
    data = table.dropna(subset=required).copy()
    if len(data) < max(50, folds*10):
        raise ValueError('Too few complete cases for requested folds.')
    if not data[OUTCOME].isin([0,1]).all():
        raise ValueError('Binary horizon outcome required.')
    if data.outcome_followup_days.nunique() != 1:
        raise ValueError('Unequal horizons: use a censoring-aware survival design, not this binary model.')
    if not data.outcome_observation_complete.all():
        raise ValueError('Incomplete outcomes require a censoring-aware analysis.')
    X = data[BASELINE].astype(float).to_numpy()
    t, y = data[treatment].astype(float).to_numpy(), data[OUTCOME].astype(float).to_numpy()
    mt, my = np.zeros(len(data)), np.zeros(len(data))
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(X):
        for target, predictions in [(t,mt),(y,my)]:
            model = RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                                           max_features=.8, random_state=seed, n_jobs=1)
            model.fit(X[train], target[train]); predictions[test] = model.predict(X[test])
    v, u = t-mt, y-my
    denom = np.mean(v*v)
    if denom < 1e-5:
        raise ValueError('Insufficient residual exposure variation / overlap.')
    theta = np.mean(v*u)/denom
    influence = v*(u-theta*v)/denom
    se_iid = np.std(influence,ddof=1)/np.sqrt(len(data))
    clusters = pd.to_datetime(data.entry_utc,unit='s',utc=True).dt.strftime('%Y-%W')
    totals = pd.DataFrame({'score':influence,'cluster':clusters.to_numpy()}).groupby('cluster').score.sum()
    n_clusters = len(totals)
    cluster_se = float(np.sqrt(n_clusters/(n_clusters-1)*np.sum(totals.to_numpy()**2))/len(data)) if n_clusters>1 else None
    # Do not provide a reassuring causal CI from only a handful of calendar groups.
    reliable_cluster_ci = n_clusters >= 20
    return {'interpretation': 'causal PLR slope under approved assumptions' if causal_assumptions_approved else 'diagnostic adjusted PLR association; identification not approved',
            'exposure':treatment,'outcome':OUTCOME,'controls':BASELINE,'n':len(data),
            'measurement_source':sorted(data.connection_measure_source.dropna().unique().tolist()) if treatment=='connection_score' and 'connection_measure_source' in data else treatment,
            'excluded_incomplete_cases':len(table)-len(data),'folds':folds,'seed':seed,
            'slope_per_1_score_unit':float(theta),'slope_per_0p1_score_unit':float(.1*theta),
            'iid_se_diagnostic_only':float(se_iid),'calendar_week_clusters':n_clusters,
            'calendar_cluster_se_diagnostic_only':cluster_se,
            'cluster_ci95': [float(theta-norm.ppf(.975)*cluster_se),float(theta+norm.ppf(.975)*cluster_se)] if reliable_cluster_ci else None,
            'residual_exposure_variance':float(denom),
            'exposure_quantiles':{str(q):float(np.quantile(t,q)) for q in [0,.1,.25,.5,.75,.9,1]},
            'no_reply_score1_count':int(np.sum(t==1)),
            'known_exposure_scores_below_1_count':int(np.sum(t<1)),
            'outcome_rate_complete_cases':float(np.mean(y)),
            'limitations':['Composite-score interventions are not uniquely defined.',
                'Unobserved motivation, holdings and contribution content may confound reactions and retention.',
                'Repeated participation and replies during 72h create feedback not resolved by baseline adjustment.',
                'Cross-fitting does not make observational exposure randomized.',
                'Calendar cluster inference requires many periods; random folds are not forecasting validation.']}


if __name__=='__main__':
    import json
    from .project_paths import CAUSAL_DATA, REPORTS_DIR
    table=pd.read_parquet(CAUSAL_DATA/'dag_analysis_table.parquet')
    result=fit_reaction_dml(table)
    out=REPORTS_DIR/'causal_dag';out.mkdir(parents=True,exist_ok=True)
    (out/'reaction_dml_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
