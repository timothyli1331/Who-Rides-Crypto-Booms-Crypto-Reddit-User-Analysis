"""Read-only presentation and diagnostics for Final_Analysis.ipynb.

Default execution uses the portable reports/final_analysis/bundle only. It never
imports the extraction or API runners. Saved nuisance predictions reproduce the
published AIPW scores; sensitivity summaries do not refit models or prove causality.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

MODES=('no-reply','vader-negative','market-disappointment','rally-vs-calm')
LABELS={'no-reply':'No reply vs ≥1 reply','vader-negative':'VADER-negative vs nonnegative',
        'market-disappointment':'≥10% BTC decline vs no decline','rally-vs-calm':'Price rally vs price calm entry'}
GROUPS=['0 active days','1–7 active days','8–30 active days','31+ active days']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bundle(root=None):
    """Verify all bundled files before reading; raw source symlinks are not needed."""
    directory=(Path(root)/'reports/final_analysis/bundle' if root is not None
               else Path(__file__).resolve().parent/'resources/bundle')
    manifest=json.loads((directory/'manifest.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        path=directory/name
        if not path.is_file() or sha256(path)!=expected:
            raise ValueError('Missing or changed final-analysis artifact: '+name)
    return {'root':directory,'manifest':manifest,
        'cohort':json.loads((directory/'cohort.json').read_text()),
        'dag':json.loads((directory/'dag.json').read_text()),
        'judge':json.loads((directory/'judge_pilot.json').read_text()),
        'results':{m:json.loads((directory/(m+'_result.json')).read_text()) for m in MODES},
        'predictions':{m:pd.read_csv(directory/(m+'_predictions.csv')) for m in MODES},
        'gates':{m:json.loads((directory/(m+'_gate.json')).read_text()) for m in MODES},
        'calendar':{m:pd.read_csv(directory/(m+'_calendar.csv')) for m in MODES}}


def aipw_from_predictions(frame,clip=.025):
    """Recalculate scores from held-out predictions with an explicit clip."""
    if not 0<clip<.5:raise ValueError('clip must be in (0, .5)')
    e=frame.propensity_raw.clip(clip,1-clip)
    t=frame.binary_treatment;y=frame.outcome
    return frame.outcome_prediction_1-frame.outcome_prediction_0+t*(y-frame.outcome_prediction_1)/e-(1-t)*(y-frame.outcome_prediction_0)/(1-e)


def validate_results(bundle):
    """Cross-check published point estimates against saved row-level scores."""
    checks=[]
    for mode in MODES:
        r=bundle['results'][mode];p=bundle['predictions'][mode]
        reconstructed=aipw_from_predictions(p,r['parameters']['propensity_clip'])
        if len(p)!=r['n'] or not np.isfinite(reconstructed).all():raise ValueError('Invalid prediction rows: '+mode)
        if not np.allclose(reconstructed,p.aipw_score,atol=1e-9,rtol=1e-9):raise ValueError('Saved AIPW score mismatch: '+mode)
        if not np.isclose(reconstructed.mean(),r['adjusted_risk_difference'],atol=1e-9):raise ValueError('Published effect mismatch: '+mode)
        if int(p.binary_treatment.eq(1).sum())!=r['treated_users']:raise ValueError('Arm count mismatch: '+mode)
        weeks_per_fold=p.groupby('entry_week').fold.nunique().max()
        group_cv=r['parameters'].get('crossfit_split')=='entry-week grouped'
        if group_cv and weeks_per_fold!=1:raise ValueError('Entry-week fold leakage: '+mode)
        checks.append({'comparison':LABELS[mode],'users':len(p),'point estimate reproduced':True,
                       'week-grouped folds':group_cv,'folds':int(p.fold.nunique())})
    return pd.DataFrame(checks)


def results_table(bundle):
    rows=[]
    for mode in MODES:
        r=bundle['results'][mode];ci=r['cluster_ci95']
        rows.append({'comparison':LABELS[mode],'users':r['n'],'exposed':r['treated_users'],
            'comparison users':r['comparison_users'],
            'raw exposed %':100*r['unadjusted_risk_treated'],
            'raw comparison %':100*r['unadjusted_risk_comparison'],
            'raw difference pp':100*(r['unadjusted_risk_treated']-r['unadjusted_risk_comparison']),
            'adjusted difference pp':100*r['adjusted_risk_difference'],
            'approx. 95% interval pp':'withheld: shared market histories' if ci is None else f'{100*ci[0]:+.2f} to {100*ci[1]:+.2f}',
            'interpretation':'unstable market diagnostic' if mode in MODES[2:] else 'observational adjusted association'})
    return pd.DataFrame(rows)


def controls_table(bundle):
    controls=sorted(set(c for r in bundle['results'].values() for c in r['controls']))
    return pd.DataFrame([{'baseline variable':c,**{LABELS[m]:c in bundle['results'][m]['controls'] for m in MODES}} for c in controls])


def parameters_table(bundle):
    return pd.DataFrame([{ 'comparison':LABELS[m],**bundle['results'][m]['parameters'],
        'crossfit_split':bundle['results'][m]['parameters'].get('crossfit_split','individual stratified (historical fit)')} for m in MODES])


def overlap_table(bundle):
    rows=[]
    for mode in MODES:
        r=bundle['results'][mode];p=bundle['predictions'][mode]
        week=p.groupby('entry_week').binary_treatment.agg(['min','max'])
        rows.append({'comparison':LABELS[mode],'users':len(p),
            'clipped users':int(p.propensity_raw.ne(p.propensity_used).sum()),
            'clipped %':100*p.propensity_raw.ne(p.propensity_used).mean(),
            'propensity outside [0.1,0.9] %':100*((p.propensity_raw<.1)|(p.propensity_raw>.9)).mean(),
            'weeks with both arms':int(week['min'].ne(week['max']).sum()),'weeks represented':len(week)})
    return pd.DataFrame(rows)


def clipping_sensitivity(bundle,thresholds=(.01,.025,.05,.1)):
    rows=[]
    for mode in MODES:
        p=bundle['predictions'][mode]
        for clip in thresholds:
            scores=aipw_from_predictions(p,clip)
            rows.append({'mode':mode,'comparison':LABELS[mode],'clip':clip,'users':len(p),
                'adjusted difference pp':100*scores.mean(),
                'clipped %':100*((p.propensity_raw<clip)|(p.propensity_raw>1-clip)).mean()})
    return pd.DataFrame(rows)


def restricted_support_diagnostic(bundle,low=.1,high=.9):
    """Restricted saved-score mean: different population, not a refitted ATE."""
    rows=[]
    for mode in MODES:
        p=bundle['predictions'][mode];g=p.loc[p.propensity_raw.between(low,high)]
        rows.append({'comparison':LABELS[mode],'users retained':len(g),'retained %':100*len(g)/len(p),
            'exposed retained':int(g.binary_treatment.eq(1).sum()),
            'comparison retained':int(g.binary_treatment.eq(0).sum()),
            'restricted saved-score mean pp':100*g.aipw_score.mean() if len(g) else np.nan})
    return pd.DataFrame(rows)


def leave_week_out(bundle):
    """Delete one entry week's scores; nuisance models are NOT refitted."""
    rows=[]
    for mode in MODES:
        p=bundle['predictions'][mode]
        for week in sorted(p.entry_week.unique()):
            g=p.loc[p.entry_week.ne(week)]
            rows.append({'mode':mode,'comparison':LABELS[mode],'omitted week':week,
                'users retained':len(g),'saved-score mean pp':100*g.aipw_score.mean()})
    return pd.DataFrame(rows)


def plot_cohort(bundle):
    import matplotlib.pyplot as plt
    c=bundle['cohort'];fig,axs=plt.subplots(1,2,figsize=(11,3.8))
    months=list(c['by_month']);counts=list(c['by_month'].values())
    axs[0].bar(months,counts,color='#246b8e');axs[0].tick_params(axis='x',rotation=35)
    axs[0].set(title='Unique contributors by entry month',ylabel='Users')
    for x,y in enumerate(counts):axs[0].text(x,y+12,str(y),ha='center',fontsize=9)
    axs[0].set_ylim(0,max(counts)*1.18)
    labels=['First 90-day gap\nconfirmed by day 120','No first gap\nconfirmed by day 120']
    counts=[c['rolling_events'],c['unique_users']-c['rolling_events']]
    axs[1].bar(labels,counts,color=['#bd7141','#8ca6b6'])
    for i,n in enumerate(counts):axs[1].text(i,n+65,f'{n:,} ({n/c["unique_users"]:.1%})',ha='center')
    axs[1].set(title='Contribution inactivity, not permanent departure',ylabel='Users',ylim=(0,c['unique_users']))
    fig.tight_layout();return fig


def plot_dag(bundle):
    """Render the saved user DAG; proposals remain visibly distinguished."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    dag=bundle['dag'];fig,ax=plt.subplots(figsize=(15,8))
    for edge in dag['edges']:
        a=dag['nodes'][edge['source']]['position'];b=dag['nodes'][edge['target']]['position']
        proposed=edge['confidence']=='proposed'
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,
            linewidth=2 if edge['confidence']=='strong' else 1,
            linestyle='--' if proposed else '-',color='#a87035' if proposed else '#6b7b8a',
            shrinkA=43,shrinkB=47,connectionstyle='arc3,rad=0.04',zorder=1))
    for node in dag['nodes'].values():
        ax.text(*node['position'],node['label'],ha='center',va='center',fontsize=9,
            bbox={'boxstyle':'round,pad=.65','facecolor':'#eef4f7','edgecolor':'#6c899e'},zorder=2)
    ax.set(xlim=(-.04,1.07),ylim=(-.04,1.02));ax.axis('off')
    fig.suptitle('Assumed DAG: user sketch with explicit timing refinements',fontsize=15)
    fig.text(.08,.015,'Thicker arrows = user confidence, not estimated strength. Dashed orange arrows = proposed timing refinements.\nThe DAG was not learned from these data; identification remains unverified.',fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.96));return fig


def plot_rates(bundle):
    import matplotlib.pyplot as plt
    table=results_table(bundle);fig,ax=plt.subplots(figsize=(10,4.6));y=np.arange(len(table))
    ax.barh(y-.17,table['raw comparison %'],height=.3,color='#a8bbc8',label='Comparison')
    ax.barh(y+.17,table['raw exposed %'],height=.3,color='#246b8e',label='Exposed')
    for i,row in table.iterrows():
        for dy,key in [(-.17,'raw comparison %'),(.17,'raw exposed %')]:ax.text(row[key]+1,i+dy,f'{row[key]:.1f}%',va='center',fontsize=10)
    ax.set_yticks(y,table.comparison);ax.invert_yaxis();ax.set(xlim=(0,100),xlabel='Observed inactivity (%)',title='Raw rates: distinct populations and two outcome definitions')
    ax.legend(loc='lower left',bbox_to_anchor=(0,-.28),ncol=2,frameon=False)
    fig.tight_layout();return fig


def plot_grouped(bundle):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4.9),sharey=True)
    for ax,mode,color in zip(axs,MODES[:2],['#246b8e','#794c92']):
        rows=bundle['gates'][mode]['groups_results'];x=np.array([r['conditional_difference_percentage_points'] for r in rows])
        ci=np.array([r['cluster_ci95_pointwise_diagnostic'] for r in rows])*100
        ax.errorbar(x,np.arange(len(rows)),xerr=np.array([x-ci[:,0],ci[:,1]-x]),fmt='o',capsize=4,color=color)
        for i,r in enumerate(rows):ax.text(-14,i+.25,f'{x[i]:+.2f} pp; n={r["users"]:,}',fontsize=9)
        ax.axvline(0,color='gray',ls='--',lw=1);ax.set(title=LABELS[mode],xlabel='Adjusted difference (percentage points)',xlim=(-15,18),ylim=(3.55,-.45))
    axs[0].set_yticks(range(4),['0 prior Reddit active days','1–7 prior Reddit active days','8–30 prior Reddit active days','31+ prior Reddit active days'])
    fig.suptitle('Grouped effects by prior Reddit activity (approximate pointwise 95% intervals)',fontsize=12)
    fig.tight_layout();return fig


def plot_overlap(bundle):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(11,6.6))
    for ax,mode in zip(axs.flat,MODES):
        p=bundle['predictions'][mode]
        for arm,color,label in [(0,'#829eb0','Comparison'),(1,'#bd7141','Exposed')]:
            vals=p.loc[p.binary_treatment.eq(arm),'propensity_raw']
            ax.hist(vals,bins=np.linspace(0,1,21),weights=np.ones(len(vals))/len(vals),alpha=.6,color=color,label=label)
        ax.set(title=LABELS[mode],xlabel='Held-out probability of exposure',ylabel='Within-arm fraction')
        ax.axvline(.025,color='black',lw=.8,ls=':');ax.axvline(.975,color='black',lw=.8,ls=':')
    axs[0,0].legend(frameon=False);fig.tight_layout();return fig


def plot_calendar(bundle):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,7.2))
    for ax,mode in zip(axs.flat,MODES):
        p=bundle['predictions'][mode]
        counts=p.groupby(['entry_week','binary_treatment']).size().unstack(fill_value=0).reindex(columns=[0.,1.],fill_value=0)
        x=np.arange(len(counts));ax.bar(x,counts[0.],color='#829eb0',label='Comparison')
        ax.bar(x,counts[1.],bottom=counts[0.],color='#bd7141',label='Exposed')
        every=np.arange(0,len(x),4);ax.set_xticks(every,counts.index[every],rotation=35)
        ax.set(title=LABELS[mode],ylabel='Analyzed users',xlabel='Entry week')
    axs[0,0].legend(frameon=False,fontsize=9);fig.tight_layout();return fig


def plot_sensitivity(bundle):
    import matplotlib.pyplot as plt
    d=clipping_sensitivity(bundle);fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,modes,title in zip(axs,[MODES[:2],MODES[2:]],['Community comparisons','Market diagnostics: poor overlap']):
        for mode in modes:
            g=d.loc[d['mode'].eq(mode)]
            ax.plot(g['clip'],g['adjusted difference pp'],marker='o',label=LABELS[mode])
        ax.axhline(0,color='gray',lw=.8,ls='--');ax.axvline(.025,color='gray',lw=.8,ls=':')
        ax.set(title=title,xlabel='Probability clipping threshold',ylabel='Adjusted difference (pp)')
        ax.legend(fontsize=8,frameon=False)
    fig.tight_layout();return fig


def refit_local(root,output):
    """Explicit opt-in: rerun all four fits on local frozen inputs, never scans/APIs.

    Uses the established contrasts and adjustment sets. Outputs go to a separate
    directory; historical outputs remain unchanged. Not needed to read the notebook.
    """
    from .binary_community_analysis import load_expanded_table,estimate_binary_ate,grouped_cate
    from .dag_hypotheses import fit_one,write_json
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    tablepath=root/'data/causal/expansion_12000_v1/completed_snapshot/combined_analysis_table.parquet'
    if not tablepath.exists():raise FileNotFoundError('Local frozen source data are needed only for refitting; the portable notebook works without them.')
    table,_=load_expanded_table(tablepath)
    controls=[c for c in __import__(__package__+'.causal_ml',fromlist=['BASELINE']).BASELINE if c!='prior_hour_distinct_authors']
    result,audit=estimate_binary_ate(table,controls=controls)
    dest=output/'no-reply';dest.mkdir(exist_ok=True)
    write_json(dest/'ate_diagnostic.json',result);audit.to_csv(dest/'crossfit_predictions.csv',index=False)
    write_json(dest/'cate_prior_experience.json',grouped_cate(table,audit))
    for mode in MODES[1:]:fit_one(tablepath,mode,output)
    return output


def plot_estimation_workflow():
    """Explain the implemented three-forest estimator without inventing fitted trees."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    def box(x, y, text, color):
        ax.text(x, y, text, ha='center', va='center', fontsize=11,
                bbox=dict(boxstyle='round,pad=.65', facecolor=color, edgecolor='none'))
    def arrow(a, b):
        ax.annotate('', xy=b, xytext=a,
                    arrowprops=dict(arrowstyle='->', color='#526475', lw=1.5))
    box(.5, .90, 'Contributor table: baseline X, exposure T, inactivity Y', '#edf2f5')
    box(.5, .72, 'Five folds: train on four, predict the held-out fold', '#edf2f5')
    arrow((.5,.85),(.5,.77))
    for x, label in [(.17, 'Exposure classifier\ne(X): probability of T = 1'),
                     (.5, 'Comparison-arm regressor\nm0(X): inactivity risk if T = 0'),
                     (.83, 'Exposed-arm regressor\nm1(X): inactivity risk if T = 1')]:
        box(x, .49, label, '#dcebf3')
        arrow((.5,.66),(x,.57)); arrow((x,.41),(.5,.30))
    box(.5, .24, 'AIPW: predicted risk difference + weighted error corrections', '#f5e6d8')
    box(.5, .07, 'Average held-out scores → adjusted difference in inactivity', '#edf2f5')
    arrow((.5,.18),(.5,.12))
    fig.suptitle('Where decision trees fit into the analysis', fontsize=15)
    fig.text(.5,.01,'Each forest has 200 trees. Diagram shows the implemented workflow, not actual fitted tree structures.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95)); return fig


def plot_crossfit_design(bundle):
    """Show actual held-out fold counts and the repeated training/prediction pattern."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios':[1,1.5]})
    ax = axs[0]
    ax.imshow(np.eye(5), cmap=ListedColormap(['#e4e9ed','#246b8e']), vmin=0, vmax=1)
    for row in range(5):
        for col in range(5):
            ax.text(col,row,'Predict' if row==col else 'Train',ha='center',va='center',
                    color='white' if row==col else '#243746', fontsize=9)
    ax.set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),
           xlabel='Contributor fold',ylabel='Training round',title='Cross-fitting pattern (schematic)')
    counts=np.array([bundle['predictions'][m].groupby('fold').size().reindex(range(5),fill_value=0)
                     for m in MODES])
    image=axs[1].imshow(counts, cmap='Blues', aspect='auto', vmin=0, vmax=counts.max())
    for row in range(4):
        for col in range(5):
            axs[1].text(col,row,str(counts[row,col]),ha='center',va='center',
                        color='white' if counts[row,col]>counts.max()*.55 else '#243746')
    axs[1].set(xticks=range(5),xticklabels=range(1,6),yticks=range(4),
               yticklabels=['No reply','VADER tone','BTC decline','Rally / calm'],
               xlabel='Held-out fold',title='Actual users predicted in each fold')
    fig.colorbar(image,ax=axs[1],label='Users',shrink=.8)
    fig.text(.5,.02,'No reply: individual stratified folds. Later fits: entire entry weeks held together.',ha='center',fontsize=10)
    fig.subplots_adjust(left=.06,right=.96,bottom=.18,top=.88,wspace=.5); return fig


def plot_aipw_components(bundle):
    """Decompose each saved estimate exactly; these are not separate causal effects."""
    import matplotlib.pyplot as plt
    fig, axs=plt.subplots(2,2,figsize=(12,7.2))
    colors=['#829eb0','#bd7141','#794c92','#246b8e']
    for ax, mode in zip(axs.flat, MODES):
        p=bundle['predictions'][mode]
        clip=bundle['results'][mode]['parameters']['propensity_clip']
        e=p.propensity_raw.clip(clip,1-clip); t=p.binary_treatment; y=p.outcome
        values=100*np.array([(p.outcome_prediction_1-p.outcome_prediction_0).mean(),
                            (t*(y-p.outcome_prediction_1)/e).mean(),
                            (-(1-t)*(y-p.outcome_prediction_0)/(1-e)).mean()])
        values=np.r_[values,values.sum()]
        ax.bar(range(4),values,color=colors)
        for i,v in enumerate(values):
            ax.annotate(f'{v:+.2f}',(i,v),xytext=(0,5 if v>=0 else -5),
                        textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top',fontsize=10)
        ax.axhline(0,color='gray',lw=.8)
        ax.set_xticks(range(4),['Predicted\ndifference','Exposed\ncorrection','Comparison\ncorrection','Final\nestimate'])
        ax.set(title=LABELS[mode],ylabel='Percentage points'); ax.margins(y=.28)
    fig.suptitle('How the saved AIPW estimate is assembled',fontsize=14)
    fig.text(.5,.015,'First three bars sum to the fourth. Corrections can be negative. Market panels remain unstable diagnostics.',
             ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.95)); return fig


def plot_adjusted_comparisons(bundle):
    """Separate community intervals from market point estimates with no valid interval."""
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,4.4))
    for ax,modes,title in zip(axs,[MODES[:2],MODES[2:]],
                             ['Community associations','Market diagnostics: poor overlap']):
        for i,mode in enumerate(modes):
            r=bundle['results'][mode]
            raw=100*(r['unadjusted_risk_treated']-r['unadjusted_risk_comparison'])
            adjusted=100*r['adjusted_risk_difference']
            ax.plot([raw,adjusted],[i,i],color='#b5bdc4',lw=2)
            ax.scatter(raw,i,marker='s',s=45,color='#829eb0',label='Raw difference' if i==0 else None)
            ci=r['cluster_ci95']
            if ci is not None:
                lo,hi=np.array(ci)*100
                ax.errorbar(adjusted,i,xerr=[[adjusted-lo],[hi-adjusted]],fmt='o',capsize=4,
                            color='#246b8e',label='Adjusted + approx. 95% interval' if i==0 else None)
            else:
                ax.scatter(adjusted,i,marker='o',s=50,color='#bd7141',label='Adjusted; interval withheld' if i==0 else None)
            ax.annotate(f'{adjusted:+.2f} pp',(adjusted,i),xytext=(0,12),textcoords='offset points',ha='center')
        ax.axvline(0,color='gray',ls='--',lw=1)
        ax.set_yticks(range(2),[LABELS[m] for m in modes]); ax.set_ylim(1.55,-.55)
        ax.set(title=title,xlabel='Difference in inactivity (percentage points)'); ax.margins(x=.25)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,fontsize=9)
    fig.suptitle('Raw versus adjusted comparisons',fontsize=14)
    fig.text(.5,.015,'BTC decline uses days 30–120 inactivity; other contrasts use first rolling gap. Do not rank these as causal importance.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94)); return fig


def post_gap_resumption_count(bundle):
    """Read the historical post-gap count; it does not classify group returners."""
    return int(bundle['cohort']['returned_after_first_gap'])
