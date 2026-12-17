"""Select the requested connection measurement without silently falling back."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


def select_connection_measure(table,out):
    out=Path(out);table=table.copy()
    if 'connection_score_vader' not in table:
        table['connection_score_vader']=table['connection_score']
    choices=json.loads((out/'metric_decisions.json').read_text())
    mode=choices.get('connection',{}).get('primary_measure','vader')
    if mode=='vader':
        table['connection_score']=table.connection_score_vader
        table['connection_measure_source']='vader_baseline'
        table['connection_measure_status']='legacy_measure'
        return table
    if mode!='contextual_llm_human':raise ValueError('Unknown primary connection measure: '+mode)
    table['connection_score']=np.nan
    table['connection_score_contextual']=np.nan
    table['connection_measure_source']='contextual_llm_human'
    table['connection_measure_status']='pending_heldout_evaluation_and_full_reply_labels'
    pointer=out/'community_judge_v1/latest_groq_run.txt'
    if not pointer.exists():return table
    run=Path(pointer.read_text().strip());status_path=run/'contextual_scores_status.json'
    if not status_path.exists():return table
    status=json.loads(status_path.read_text())
    if status.get('status')!='complete':return table
    prompt=(out/'community_judge_v1/judge_system_prompt.txt').read_text().strip()
    if status.get('prompt_sha256')!=hashlib.sha256(prompt.encode()).hexdigest():
        table['connection_measure_status']='stale_prompt_rebuild_scores';return table
    for name,sha in status.get('human_reference_sha256',{}).items():
        if hashlib.sha256((out/'community_judge_v1'/name).read_bytes()).hexdigest()!=sha:
            table['connection_measure_status']='stale_human_annotations_rebuild_scores';return table
    if status.get('predictions_sha256'):
        predictions=run/'all_predictions.jsonl'
        if not predictions.exists() or hashlib.sha256(predictions.read_bytes()).hexdigest()!=status['predictions_sha256']:
            table['connection_measure_status']='stale_predictions_rebuild_scores';return table
    score_path=run/'connection_scores_contextual.parquet'
    if not score_path.exists():return table
    if hashlib.sha256(score_path.read_bytes()).hexdigest()!=status.get('scores_sha256'):
        raise ValueError('Contextual score artifact changed; rebuild before use.')
    scores=pd.read_parquet(score_path)
    if scores.user_id.duplicated().any() or set(scores.user_id)!=set(table.user_id):
        raise ValueError('Contextual score cohort differs from the analysis cohort.')
    overlap=[c for c in scores if c!='user_id' and c in table]
    table=table.drop(columns=overlap).merge(scores,on='user_id',validate='one_to_one')
    table['connection_score']=table.connection_score_contextual
    table['connection_measure_status']='complete_with_unknowns_preserved; heldout_quality_requires_review'
    return table
