"""Prepare all observed early replies and compare contextual/VADER DML diagnostics."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from .project_paths import DEPARTURE_DATA,CAUSAL_DATA
from .financial_judge_dataset import scrub
from .community_judge_dataset import normalize_label,LABELS,EVIDENCE_LABELS
from .evaluate_financial_judge import validate_judgment
from .causal_ml import BASELINE,OUTCOME,fit_reaction_dml


def all_pairs(data_dir=DEPARTURE_DATA, *, window_hours=72):
    if not 0 < window_hours <= 30*24:
        raise ValueError('Reply window must be positive and at most the extracted30 days.')
    data_dir=Path(data_dir)
    own=pd.read_parquet(data_dir/'user_events.parquet')
    replies=pd.read_parquet(data_dir/'community_replies.parquet')
    users=pd.read_parquet(data_dir/'private_user_lookup.parquet')
    sub=json.loads((data_dir/'config.json').read_text())['subreddit']
    p=own.merge(users,on='author',validate='many_to_one')
    p=p.loc[p.subreddit.eq(sub)&p.created_utc.ge(p.entry_utc)&p.created_utc.lt(p.entry_utc+window_hours*3600)]
    p=p[['id','user_id','entry_utc','created_utc','author','text']].rename(columns={'id':'parent_id','created_utc':'parent_created_utc','author':'recipient_author','text':'parent_context'})
    r=replies.merge(p,on='parent_id',validate='many_to_one')
    r=r.loc[r.created_utc.ge(r.entry_utc)&r.created_utc.lt(r.entry_utc+window_hours*3600)&r.created_utc.ge(r.parent_created_utc)&r.author.ne(r.recipient_author)&r.author.ne('automoderator')].copy()
    r['target_text']=r.text.map(scrub);r['parent_context']=r.parent_context.map(scrub).fillna('')
    r['example_id']=r.id.map(lambda x:'conn_'+hashlib.sha256(x.encode()).hexdigest()[:16])
    r['target_truncated']=r.target_text.fillna('').str.len().gt(6000)
    r['parent_truncated']=r.parent_context.str.len().gt(5000)
    r['target_text']=r.target_text.str.slice(0,6000);r['parent_context']=r.parent_context.str.slice(0,5000)
    return r


def aggregate_scores(users,replies):
    rows=[]
    for uid in users:
        r=replies.loc[replies.user_id.eq(uid)]
        n=len(r);known=r.label.isin(['positive','negative','neutral']);k=int(known.sum());neg=int(r.label.eq('negative').sum())
        missing=n-k
        rows.append({'user_id':uid,'contextual_reply_count':n,'contextual_classifiable_replies':k,
          'contextual_unknown_replies':missing,'contextual_negative_replies':neg,
          'contextual_label_coverage':k/n if n else 1.,
          'connection_score_contextual':1. if not n else .75*neg/n if not missing else np.nan,
          'connection_score_contextual_lower':1. if not n else .75*neg/n,
          'connection_score_contextual_upper':1. if not n else .75*(neg+missing)/n})
    return pd.DataFrame(rows)


def build_scores(run_dir):
    run=Path(run_dir);assessment=run/'heldout_evaluation.json'
    if not assessment.exists():raise ValueError('Evaluate frozen-protocol held-out predictions before causal integration.')
    evaluation=json.loads(assessment.read_text())
    if evaluation.get('judged_reference_examples')!=60:raise ValueError('Complete resolved held-out evaluation is required.')
    if not (run/'frozen_protocol.json').exists():raise ValueError('Frozen judge protocol missing.')
    heldout_path=CAUSAL_DATA/'community_judge_v1/human_heldout.csv'
    if evaluation.get('human_reference_sha256')!=hashlib.sha256(heldout_path.read_bytes()).hexdigest():
        raise ValueError('Held-out human reference changed; reevaluate before building scores.')
    path=run/'all_predictions.jsonl'
    if not path.exists():raise FileNotFoundError('Run --split all before integration.')
    pairs=all_pairs();text_ids=set(pairs.loc[pairs.target_text.notna(),'example_id'])
    visible=['example_id','target_text','parent_context','target_truncated','parent_truncated']
    source_sha=hashlib.sha256(json.dumps(pairs.loc[pairs.target_text.notna(),visible].to_dict('records'),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if source_sha!=evaluation.get('run_config',{}).get('all_reply_inputs_sha256'):
        raise ValueError('Reply inputs differ from the evaluated run; rerun labeling for this source.')
    predictions=pd.read_json(path,lines=True)
    if predictions.example_id.duplicated().any() or set(predictions.example_id)!=text_ids:
        raise ValueError('All eligible text replies must have one prediction; pilot-only scores cannot stand in for all replies.')
    text_map=pairs.set_index('example_id').target_text
    for row in predictions.to_dict('records'):validate_judgment(row,text_map[row['example_id']],LABELS,EVIDENCE_LABELS)
    pairs=pairs.merge(predictions[['example_id','label','needs_human_review']],on='example_id',how='left',validate='one_to_one')
    # Retain model proposals separately. Human labels become reference overrides
    # only after held-out evaluation, never prompt inputs or fabricated model output.
    pairs['label_source']='llm'
    pairs.loc[pairs.target_text.isna(),'label_source']='unavailable_text'
    for name in ['human_calibration.csv','human_heldout.csv']:
        h=pd.read_csv(CAUSAL_DATA/'community_judge_v1'/name,keep_default_na=False)
        for row in h.to_dict('records'):
            a,b,ad=[normalize_label(row.get(c,'')) for c in ['human_label','reviewer_b_label','adjudicated_label']]
            if a and b and a!=b and not ad:chosen='unclear'
            else:chosen=ad or a or b
            if not chosen:continue
            mask=pairs.example_id.eq(row['example_id'])
            pairs.loc[mask,'label']=chosen;pairs.loc[mask,'label_source']='human_reference'
    pairs['model_needs_review']=pairs.needs_human_review.astype('boolean').fillna(True).astype(bool)
    pairs.loc[pairs.label_source.eq('llm')&pairs.model_needs_review,'label']='unclear'
    # Explicit unclear and missing remain unknown. A review flag is reported;
    # results are provisional until flagged model cases are adjudicated.
    users=pd.read_parquet(DEPARTURE_DATA/'user_features.parquet',columns=['user_id'])
    scores=aggregate_scores(users.user_id,pairs)
    score_path=run/'connection_scores_contextual.parquet'
    scores.to_parquet(score_path,index=False)
    pairs[['example_id','user_id','label','label_source','model_needs_review']].to_csv(run/'reply_label_provenance.csv',index=False)
    status={'status':'complete','users':len(scores),'text_eligible_replies_judged':len(predictions),
        'unknown_user_scores':int(scores.connection_score_contextual.isna().sum()),
        'prompt_sha256':evaluation.get('run_config',{}).get('prompt_sha256'),
        'human_reference_sha256':{name:hashlib.sha256((CAUSAL_DATA/'community_judge_v1'/name).read_bytes()).hexdigest()
                                 for name in ['human_calibration.csv','human_heldout.csv']},
        'scores_sha256':hashlib.sha256(score_path.read_bytes()).hexdigest(),
        'predictions_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'measurement_quality':'Held-out evaluated, not automatically validated; inspect agreement and coverage.'}
    (run/'contextual_scores_status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,indent=2))
    return scores,pairs,evaluation


def integrate(run_dir):
    run=Path(run_dir)
    scores,pairs,evaluation=build_scores(run)
    table=pd.read_parquet(CAUSAL_DATA/'dag_analysis_table.parquet')
    if 'connection_score_vader' not in table:table['connection_score_vader']=table.connection_score
    overlap=[c for c in scores if c!='user_id' and c in table]
    table=table.drop(columns=overlap).merge(scores,on='user_id',validate='one_to_one')
    table['connection_score']=table.connection_score_contextual
    table['connection_measure_source']='contextual_llm_human'
    table.to_parquet(run/'community_causal_table.parquet',index=False)
    common=table.dropna(subset=BASELINE+[OUTCOME,'connection_score_vader','connection_score_contextual'])
    results={'interpretation':'Exploratory adjusted associations, not identified causal effects or proof of reliable annotation.',
      'heldout_annotation_evaluation':evaluation,'matched_users':len(common),'total_users':len(table),
      'unknown_contextual_scores':int(table.connection_score_contextual.isna().sum()),
      'flagged_model_reply_count':int((pairs.label_source.eq('llm')&pairs.model_needs_review).sum()),
      'mixed_human_labels':'Mapped to unclear, not negative',
      'scope':'Existing entry-based first72h reactions and 120-day outcome; not a pre-departure causal design',
      'score_blending':'None. Separate exposures compared on the same complete users.'}
    if len(common)>=50:
        for name,treatment in [('vader','connection_score_vader'),('contextual','connection_score_contextual')]:
            try:results[name]=fit_reaction_dml(common,treatment=treatment)
            except ValueError as exc:results[name]={'model_status':'not_fitted','reason':str(exc)}
    else:results['model_status']='Too few matched complete users; no models fitted.'
    (run/'causal_comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2));return results
