"""Validate model proposals and compare them with blind held-out human labels."""
from pathlib import Path
import argparse
import json
import hashlib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score
from .financial_judge_dataset import LABELS
from .project_paths import CAUSAL_DATA


def validate_judgment(item, target, labels=LABELS, evidence_labels=('positive','negative','mixed','neutral')):
    required={'example_id','label','evidence_quotes','rationale','needs_human_review'}
    if set(item)!=required:raise ValueError('Judgment fields do not match the schema.')
    if item['label'] not in labels:raise ValueError('Unknown annotation label.')
    if not isinstance(item['rationale'],str) or len(item['rationale'])>400:raise ValueError('Invalid rationale.')
    if not isinstance(item['needs_human_review'],bool):raise ValueError('Review flag must be boolean.')
    quotes=item['evidence_quotes']
    if not isinstance(quotes,list) or len(quotes)>3 or any(not isinstance(q,str) or not q or q not in target for q in quotes):
        raise ValueError('Evidence must be nonempty exact TARGET substrings, not parent text or invented quotations.')
    if item['label'] in evidence_labels and not quotes:
        raise ValueError('This label requires supporting target evidence.')
    if item['label']=='unclear' and not item['needs_human_review']:
        raise ValueError('Unclear judgments must be marked for human review.')


def evaluate(dataset, predictions, reference=None, labels=LABELS, evidence_labels=('positive','negative','mixed','neutral'), task='financial_experience', label_normalizer=None, reference_split='heldout', report_name='evaluation_report'):
    dataset=Path(dataset)
    catalog=pd.read_parquet(dataset/'annotation_catalog_private.parquet').set_index('example_id')
    records=[];seen=set()
    for line in Path(predictions).read_text().splitlines():
        if not line.strip():continue
        item=json.loads(line);eid=item.get('example_id')
        if eid in seen or eid not in catalog.index:raise ValueError('Duplicate or unknown example_id.')
        validate_judgment(item,catalog.loc[eid,'target_text'],labels,evidence_labels)
        if catalog.loc[eid,'target_truncated'] and not item['needs_human_review']:
            raise ValueError('Truncated target must be flagged for review.')
        seen.add(eid);records.append(item)
    pred=pd.DataFrame(records,columns=['example_id','label','evidence_quotes','rationale','needs_human_review'])
    if reference_split not in ['heldout','calibration']:raise ValueError('Invalid reference split.')
    reference_path=Path(reference) if reference else dataset/f'human_{reference_split}.csv'
    human=pd.read_csv(reference_path,keep_default_na=False)
    if human.example_id.duplicated().any():raise ValueError('Duplicate human review IDs.')
    if not set(human.example_id)<=set(catalog.index[catalog.split.eq(reference_split)]):
        raise ValueError('Evaluation reference IDs do not match the requested split.')
    gold=[];interrater=[]
    for r in human.to_dict('records'):
        a=str(r.get('human_label','')).strip();b=str(r.get('reviewer_b_label','')).strip()
        adjudicated=str(r.get('adjudicated_label','')).strip()
        if label_normalizer is not None:
            a,b,adjudicated=[label_normalizer(v) for v in [a,b,adjudicated]]
        for value in [a,b,adjudicated]:
            if value and value not in labels:raise ValueError('Invalid human label: '+value)
        if a and b:interrater.append((a,b))
        if a and b and a!=b and not adjudicated:continue
        chosen=adjudicated or a or b
        if chosen:gold.append({'example_id':r['example_id'],'human_reference_label':chosen})
    gold=pd.DataFrame(gold,columns=['example_id','human_reference_label'])
    if gold.empty:raise ValueError('No resolved human labels yet. Label and adjudicate the blind held-out sheet first.')
    merged=gold.merge(pred,on='example_id',how='inner',validate='one_to_one')
    if merged.empty:raise ValueError('No predictions match the resolved held-out reference.')
    y,p=merged.human_reference_label,merged.label
    report={'annotation_task':task,'reference_split':reference_split,'resolved_human_examples':len(gold),'human_sheet_rows':len(human),
      'human_reference_sha256':hashlib.sha256(reference_path.read_bytes()).hexdigest(),
      'predictions_sha256':hashlib.sha256(Path(predictions).read_bytes()).hexdigest(),
      'unlabeled_or_unresolved_human_rows':len(human)-len(gold),
      'judged_reference_examples':len(merged),'prediction_coverage_of_resolved_reference':len(merged)/len(gold),
      'unclear_prediction_fraction':float(p.eq('unclear').mean()),
      'classification_report':classification_report(y,p,labels=labels,output_dict=True,zero_division=0),
      'confusion_matrix':confusion_matrix(y,p,labels=labels).tolist(),'confusion_matrix_labels':labels,
      'interpretation':'Stratified pilot evaluation against human reference, not population accuracy or a causal result.',
      'model_provenance':'Record provider/model, prompt version and inference settings with your predictions.'}
    supported=[label for label in labels if int((y==label).sum())>0]
    report['classes_without_human_support']=[label for label in labels if label not in supported]
    report['macro_f1_over_supported_human_classes']=sum(report['classification_report'][label]['f1-score'] for label in supported)/len(supported)
    if interrater:
        a,b=zip(*interrater)
        report['human_reviewer_pair_count']=len(a)
        report['human_reviewer_exact_agreement']=sum(x==z for x,z in interrater)/len(a)
        report['human_reviewer_kappa']=float(cohen_kappa_score(a,b,labels=labels)) if len(set(a)|set(b))>1 else None
    joined=catalog.reset_index().merge(pred,on='example_id',how='inner').merge(gold,on='example_id',how='left')
    joined['disagrees_with_human']=joined.human_reference_label.notna()&joined.label.ne(joined.human_reference_label)
    review=joined.loc[joined.needs_human_review|joined.disagrees_with_human]
    review.to_csv(dataset/('model_review_queue.csv' if report_name=='evaluation_report' else report_name+'_review_queue.csv'),index=False)
    (dataset/(report_name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=CAUSAL_DATA/'financial_judge_v1')
    p.add_argument('--predictions',type=Path,required=True);p.add_argument('--reference',type=Path)
    a=p.parse_args();evaluate(a.dataset,a.predictions,a.reference)
