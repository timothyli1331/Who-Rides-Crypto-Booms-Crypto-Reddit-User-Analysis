"""Inspect saved judge/model outputs; never calls an API, scans or fits models."""
from pathlib import Path
import argparse
import hashlib
import html
import json
import pandas as pd
from .project_paths import CAUSAL_DATA,REPORTS_DIR
from .community_judge_dataset import normalize_label
from .import_calibration_review import read_review_file


def load_run(dataset=None,run_dir=None):
    dataset=Path(dataset) if dataset else CAUSAL_DATA/'community_judge_v1'
    if run_dir is None:
        pointer=dataset/'latest_groq_run.txt'
        if not pointer.exists():raise FileNotFoundError('No Groq run found. Run calibration first.')
        run_dir=pointer.read_text().strip()
    run=Path(run_dir)
    if not (run/'run_config.json').exists():raise FileNotFoundError('Run configuration missing: '+str(run))
    return dataset,run


def saved_status(dataset=None,run_dir=None):
    dataset,run=load_run(dataset,run_dir)
    cfg=json.loads((run/'run_config.json').read_text())
    prompt=(dataset/'judge_system_prompt.txt').read_text().strip()
    stages={}
    for name in ['calibration_predictions.jsonl','calibration_evaluation.json','frozen_protocol.json',
                 'heldout_predictions.jsonl','heldout_evaluation.json','all_predictions.jsonl','causal_comparison.json']:
        p=run/name
        stages[name]={'exists':p.exists()}
        if p.exists() and p.suffix=='.jsonl':stages[name]['rows']=len(p.read_text().splitlines())
    result={'run_directory':str(run),'provider':cfg.get('provider'),'model':cfg.get('model_requested'),
        'prompt_matches_current_file':cfg.get('prompt_sha256')==hashlib.sha256(prompt.encode()).hexdigest(),
        'stages':stages}
    for split in ['calibration','heldout']:
        p=run/f'{split}_evaluation.json'
        if p.exists():
            r=json.loads(p.read_text());report=r.get('classification_report',{})
            result[split]={'reference_examples':r.get('judged_reference_examples'),
                'accuracy':report.get('accuracy'),
                'macro_f1_supported_classes':r.get('macro_f1_over_supported_human_classes'),
                'negative_precision':report.get('negative',{}).get('precision'),
                'negative_recall':report.get('negative',{}).get('recall'),
                'unclear_prediction_fraction':r.get('unclear_prediction_fraction'),
                'classes_without_human_support':r.get('classes_without_human_support',[]),
                'runner_abstentions':r.get('output_validation',{}).get('runner_abstention_count')}
    return result


def review_rows(dataset=None,run_dir=None,split='calibration'):
    dataset,run=load_run(dataset,run_dir)
    if split not in ['calibration','heldout']:raise ValueError('Invalid split')
    if split=='heldout' and not (run/'heldout_evaluation.json').exists():
        raise ValueError('Held-out labels stay blind until the frozen-protocol evaluation is complete.')
    predpath=run/f'{split}_predictions.jsonl'
    if not predpath.exists():raise FileNotFoundError('No saved predictions for '+split)
    catalog=pd.read_parquet(dataset/'annotation_catalog_private.parquet')
    catalog=catalog.loc[catalog.split.eq(split)]
    pred=pd.read_json(predpath,lines=True).rename(columns={'label':'judge_label'})
    human=pd.read_csv(dataset/f'human_{split}.csv',keep_default_na=False)
    human['human_reference_label']=human.human_label.map(normalize_label)
    for i,r in human.iterrows():
        b=normalize_label(r.get('reviewer_b_label',''));ad=normalize_label(r.get('adjudicated_label',''))
        a=r.human_reference_label
        if ad:human.loc[i,'human_reference_label']=ad
        elif b and a and b!=a:human.loc[i,'human_reference_label']=''
        elif b and not a:human.loc[i,'human_reference_label']=b
    frame=catalog[['example_id','parent_context','target_text','vader_compound']].merge(pred,on='example_id',validate='one_to_one')
    frame=frame.merge(human[['example_id','human_label','human_reference_label','notes']],on='example_id',validate='one_to_one')
    frame['disagrees']=frame.human_reference_label.ne('')&frame.human_reference_label.ne(frame.judge_label)
    audit=run/f'{split}_validation_summary.json'
    fallback=set(json.loads(audit.read_text()).get('runner_abstention_items',[])) if audit.exists() else set()
    frame['runner_abstention']=frame.example_id.isin(fallback)
    return frame


def export_review(dataset=None,run_dir=None,split='calibration'):
    dataset,run=load_run(dataset,run_dir)
    f=review_rows(dataset,run,split)
    queue=f.loc[f.disagrees|f.needs_human_review|f.runner_abstention].copy()
    out=REPORTS_DIR/'community_connection'/run.name;out.mkdir(parents=True,exist_ok=True)
    state_path=out/'review_export_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    # Review exports can contain human edits made in Excel. Never erase edits
    # that have not been brought back into the canonical annotation sheet.
    for old in [out/f'{split}_all_comparisons.csv',out/f'{split}_review_queue.csv']:
        if not old.exists():continue
        if state.get(old.name)==hashlib.sha256(old.read_bytes()).hexdigest():continue
        previous,_,_=read_review_file(old)
        if not {'example_id','human_label'}<=set(previous):
            raise ValueError('Existing review has an unexpected schema; preserve it before exporting again.')
        current=f.set_index('example_id')
        for r in previous.to_dict('records'):
            if r['example_id'] not in current.index:continue
            row=current.loc[r['example_id']]
            changed=normalize_label(r['human_label'])!=normalize_label(row.human_label)
            if 'human_reference_label' in r:
                changed=changed or normalize_label(r['human_reference_label'])!=row.human_reference_label
            changed=changed or str(r.get('notes','')).strip()!=str(row.notes).strip()
            if changed:raise ValueError('Unimported human review edits found in '+str(old)+'. Import/preserve this file before regenerating the review.')
    f.to_csv(out/f'{split}_all_comparisons.csv',index=False)
    queue.to_csv(out/f'{split}_review_queue.csv',index=False)
    esc=lambda value:html.escape(str(value),quote=True)
    cards=[]
    for r in queue.itertuples():
        cards.append('<article><h2>'+esc(r.example_id)+'</h2><p><b>Your label:</b> '+esc(r.human_label)+
            ' <b>Normalized:</b> '+esc(r.human_reference_label)+' <b>Judge:</b> '+esc(r.judge_label)+
            '</p><div class="pair"><section><h3>Newcomer contribution</h3><pre>'+esc(r.parent_context)+
            '</pre></section><section><h3>Reply being judged</h3><pre>'+esc(r.target_text)+
            '</pre></section></div><p><b>Judge rationale:</b> '+esc(r.rationale)+
            '</p><p><b>Your notes:</b> '+esc(r.notes)+'</p><p>Runner abstention: '+esc(r.runner_abstention)+'</p></article>')
    summary=json.dumps(saved_status(dataset,run).get(split,{}),indent=2)
    document='''<!doctype html><html><meta charset="utf-8"><title>Community judge review</title>
<style>body{font:16px system-ui;max-width:1200px;margin:35px auto;padding:0 20px;color:#182232;background:#f7f8fb}article{background:white;border:1px solid #cdd5df;border-radius:10px;padding:20px;margin:20px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}h2{font-size:17px}h3{font-size:16px}@media(max-width:750px){.pair{grid-template-columns:1fr}}</style>
<h1>Community-connection calibration/review</h1><p>Review existing results; no inference or model fitting occurs here. Mixed means ambiguous and maps to unclear. Do not change labels just to agree with the judge. Use held-out cases for evaluation, not prompt tuning.</p>'''
    document+='<pre>'+esc(summary)+'</pre>'+''.join(cards)+'</html>'
    page=out/f'{split}_review.html';page.write_text(document)
    for created in [out/f'{split}_all_comparisons.csv',out/f'{split}_review_queue.csv']:
        state[created.name]=hashlib.sha256(created.read_bytes()).hexdigest()
    state_path.write_text(json.dumps(state,indent=2)+'\n')
    print('Review page:',page);print('Review queue:',out/f'{split}_review_queue.csv')
    return page


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path);parser.add_argument('--run',type=Path)
    parser.add_argument('--export-review',action='store_true');parser.add_argument('--split',choices=['calibration','heldout'],default='calibration')
    args=parser.parse_args()
    if args.export_review:export_review(args.dataset,args.run,args.split)
    else:print(json.dumps(saved_status(args.dataset,args.run),indent=2))
