"""Evaluate contextual community-treatment proposals against human judgments."""
from pathlib import Path
import argparse
from .community_judge_dataset import LABELS,EVIDENCE_LABELS,normalize_label
from .evaluate_financial_judge import evaluate
from .project_paths import CAUSAL_DATA


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=CAUSAL_DATA/'community_judge_v1')
    p.add_argument('--predictions',type=Path,required=True);p.add_argument('--reference',type=Path)
    a=p.parse_args()
    evaluate(a.dataset,a.predictions,a.reference,labels=LABELS,evidence_labels=EVIDENCE_LABELS,task='community_connection',label_normalizer=normalize_label)
