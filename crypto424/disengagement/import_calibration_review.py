"""Import human calibration edits only, with encoding support and revision backups."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import io
import json
import pandas as pd
from .project_paths import CAUSAL_DATA
from .community_judge_dataset import normalize_label


def read_review_file(path,encoding=None):
    raw=Path(path).read_bytes()
    encodings=[encoding] if encoding else (['utf-16'] if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else ['utf-8-sig','cp1252','mac_roman'])
    for candidate in encodings:
        try:return pd.read_csv(io.BytesIO(raw),encoding=candidate,keep_default_na=False),candidate,raw
        except UnicodeError:continue
    raise ValueError('Cannot decode review file. Specify --encoding or save as CSV UTF-8.')


def import_review(path,dataset=None,encoding=None,label_column='human_label',dry_run=False):
    dataset=Path(dataset) if dataset else CAUSAL_DATA/'community_judge_v1'
    source=Path(path);review,used_encoding,raw=read_review_file(source,encoding)
    if not {'example_id',label_column}<=set(review):raise ValueError('Missing example_id or selected human label column.')
    if label_column in ['judge_label','label']:raise ValueError('Do not import model predictions as human labels.')
    if review.example_id.duplicated().any():raise ValueError('Duplicate review IDs; no annotations changed.')
    canonical=dataset/'human_calibration.csv'
    original=pd.read_csv(canonical,keep_default_na=False)
    if canonical.resolve()==source.resolve():raise ValueError('Source must be the edited review export, not the canonical calibration sheet.')
    if not set(review.example_id)<=set(original.example_id):raise ValueError('Review contains IDs outside calibration. Held-out annotations cannot be imported here.')
    updated=original.set_index('example_id',drop=False).copy();changes=[]
    for r in review.to_dict('records'):
        uid=r['example_id'];new_label=str(r[label_column]).strip()
        if new_label:normalize_label(new_label)  # validate, but preserve human wording/case
        new_notes=str(r.get('notes','')).strip()
        before_label=updated.loc[uid,'human_label'];before_notes=updated.loc[uid,'notes']
        if new_label:updated.loc[uid,'human_label']=new_label
        if new_notes:updated.loc[uid,'notes']=new_notes
        if before_label!=updated.loc[uid,'human_label'] or before_notes!=updated.loc[uid,'notes']:
            changes.append({'example_id':uid,'old_label':before_label,'new_label':updated.loc[uid,'human_label'],
                'old_notes':before_notes,'new_notes':updated.loc[uid,'notes']})
    counts=updated.human_label.map(normalize_label).value_counts().to_dict()
    summary={'source':str(source),'source_encoding':used_encoding,'review_rows':len(review),
      'changed_rows':len(changes),'canonical_rows':len(updated),'normalized_label_counts':counts,
      'canonical_rows_with_notes':int(updated.notes.astype(str).str.strip().ne('').sum()),
      'human_mixed_policy':'Preserved as written; normalizes to unclear, not neutral or negative',
      'heldout':'Not read or modified','model_predictions':'Not modified','dry_run':dry_run}
    if dry_run or not changes:
        print(json.dumps(summary,indent=2));return summary
    if source.read_bytes()!=raw:raise RuntimeError('The review changed during import. Save it and retry.')
    original_bytes=canonical.read_bytes()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup=dataset/'annotation_revisions'/stamp;backup.mkdir(parents=True)
    (backup/'human_calibration_before.csv').write_bytes(original_bytes)
    (backup/'edited_review_original.csv').write_bytes(raw)
    (backup/'human_edit_audit.json').write_text(json.dumps(changes,indent=2,ensure_ascii=False)+'\n')
    # Preserve the prior calibration metrics/reference version before reevaluation.
    for old in [dataset/'calibration_evaluation.json']:
        if old.exists():(backup/old.name).write_bytes(old.read_bytes())
    pointer=dataset/'latest_groq_run.txt'
    if pointer.exists():
        prior_report=Path(pointer.read_text().strip())/'calibration_evaluation.json'
        if prior_report.exists():(backup/'run_calibration_evaluation_before.json').write_bytes(prior_report.read_bytes())
    result=updated.loc[original.example_id].reset_index(drop=True)
    immutable=[c for c in original if c not in ['human_label','notes']]
    assert result[immutable].equals(original[immutable])
    temp=canonical.with_suffix('.import.tmp');result.to_csv(temp,index=False)
    if canonical.read_bytes()!=original_bytes:
        temp.unlink();raise RuntimeError('Canonical sheet changed during import; no overwrite performed.')
    temp.replace(canonical)
    summary['backup_directory']=str(backup)
    summary['reference_sha256']=hashlib.sha256(canonical.read_bytes()).hexdigest()
    (backup/'import_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2));return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path);p.add_argument('--encoding');p.add_argument('--label-column',default='human_label')
    p.add_argument('--dataset',type=Path);p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();import_review(a.file,a.dataset,a.encoding,a.label_column,a.dry_run)
