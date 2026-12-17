from .project_paths import PROJECT_ROOT, DEPARTURE_DATA, CAUSAL_DATA, REPORTS_DIR
"""Sequential, resumable multi-month pilot using user-approved cohort scope."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import pandas as pd
BASE=Path(__file__).resolve().parent


def reuse_subset(source,target,n=100,seed=424):
    source=Path(source);target=Path(target);target.mkdir(parents=True,exist_ok=True)
    status=json.loads((source/'run_status.json').read_text())
    if status.get('synthetic') or not status.get('observation_complete'):raise ValueError('Cannot reuse an incomplete or synthetic source.')
    users=pd.read_parquet(source/'user_features.parquet')
    users['selection_hash']=users.user_id.map(lambda x:hashlib.sha256(f'{seed}:{x}'.encode()).hexdigest())
    users=users.sort_values('selection_hash').head(n).drop(columns='selection_hash')
    if len(users)!=n:raise ValueError('Source cohort is smaller than requested subset.')
    selected=set(users.user_id)
    lookup=pd.read_parquet(source/'private_user_lookup.parquet')
    lookup=lookup.loc[lookup.user_id.isin(selected)]
    own=pd.read_parquet(source/'user_events.parquet');own=own.loc[own.author.isin(lookup.author)]
    tagged=own.merge(lookup[['author','entry_utc']],on='author',validate='many_to_one')
    sub=json.loads((source/'config.json').read_text())['subreddit']
    early=tagged.loc[tagged.subreddit.eq(sub)&tagged.created_utc.ge(tagged.entry_utc)&tagged.created_utc.lt(tagged.entry_utc+30*86400)]
    replies=pd.read_parquet(source/'community_replies.parquet')
    replies=replies.loc[replies.parent_id.isin(early.id)|replies.link_id.isin(early.loc[early.kind.eq('submission'),'id'])]
    tables={'user_features':users,'private_user_lookup':lookup,'user_events':own,'community_replies':replies}
    for name in ['user_activity_daily','first_event_engagement','position_claim_evidence']:
        f=pd.read_parquet(source/(name+'.parquet'));tables[name]=f.loc[f.user_id.isin(selected)]
    for name,f in tables.items():f.to_parquet(target/(name+'.parquet'),index=False)
    config=json.loads((source/'config.json').read_text());config['sample_users']=n
    (target/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    for name in ['feature_catalog.csv','predictor_groups.json','private_id_salt.txt']:
        shutil.copy2(source/name,target/name)
    (target/'private_id_salt.txt').chmod(0o600)
    state=status|{'users':n,'extraction_mode':'random_subset_of_completed_cohort','derived_from':str(source),
        'subset_seed':seed,'note':'No source-file sampling; full source follow-up from the selected original users is preserved.'}
    state['feature_report']=state.get('feature_report',{})|{'users':n}
    (target/'run_status.json').write_text(json.dumps(state,indent=2)+'\n')
    return state


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--start',action='store_true');args=p.parse_args(argv)
    root=CAUSAL_DATA;choices=json.loads((root/'metric_decisions.json').read_text())
    decision=choices['bubble']
    if decision.get('new_scan_authorization')!='Start pilot: 100 users per month, 2 rally and 2 calm months':raise ValueError('Pilot scope is not confirmed.')
    months=decision['cohort_months'];n=decision['sample_users_per_month'];plan=[]
    for regime in ['rally','calm']:
        for month in months[regime]:
            dest=root/'cohorts'/month
            reuse=month=='2017-11'
            plan.append({'cohort':month,'candidate_regime':regime,'requested_users':n,'output':str(dest),
                'reuse_existing_complete_cohort':reuse,'command':None if reuse else [sys.executable,'-m', 'crypto424.disengagement.departure',
                '--subreddit','bitcoin','--cohort',month,'--sample-users',str(n),'--seed','424','--output',str(dest)]})
    (root/'pilot_plan.json').write_text(json.dumps({'cohorts':plan,'scope':'four months, 100 users per month; months are regime-heavy candidates, actual user classification uses pre-entry prices',
        'causal_limitation':'Calendar, cohort composition and future market regimes differ; four months alone cannot resolve all period confounding.'},indent=2)+'\n')
    if not args.start:
        print(json.dumps(plan,indent=2));return 0
    logdir=root/'cohort_logs';logdir.mkdir(exist_ok=True)
    states=[]
    def save(current):
        (root/'pilot_status.json').write_text(json.dumps({'status':'running','cohorts':states,'current':current},indent=2)+'\n')
    try:
        for item in plan:
            month=item['cohort'];dest=Path(item['output']);existing=dest/'run_status.json'
            if existing.exists():
                old=json.loads(existing.read_text())
                if old.get('status')=='complete' and old.get('users')==n and old.get('observation_complete'):
                    states.append({'cohort':month,'status':'complete','reused':True});save(None);continue
            if item['reuse_existing_complete_cohort']:
                reuse_subset(DEPARTURE_DATA,dest,n,424)
                states.append({'cohort':month,'status':'complete','reused_original_500_user_cohort':True});save(None)
                print('Reused complete November cohort: 100 users.',flush=True)
                continue
            save(month);print('Starting cohort:',month,'log:',logdir/(month+'.log'),flush=True)
            with (logdir/(month+'.log')).open('a',buffering=1) as log:
                code=subprocess.run(item['command'],stdout=log,stderr=subprocess.STDOUT,cwd=Path(__file__).resolve().parents[2]).returncode
            states.append({'cohort':month,'status':'complete' if code==0 else 'failed','exit_code':code})
            save(None)
            if code:
                (root/'pilot_status.json').write_text(json.dumps({'status':'stopped_on_error','cohorts':states,'failed_cohort':month,'resume':'Rerun cohort_pilot.py --start; successful source files are cached.'},indent=2)+'\n')
                return code
        (root/'pilot_status.json').write_text(json.dumps({'status':'complete','cohorts':states,'users':n*len(plan)},indent=2)+'\n')
        print('Pilot extraction complete. Regime-specific comparison still requires exposure alignment and confounding checks.',flush=True)
        return 0
    except KeyboardInterrupt:
        (root/'pilot_status.json').write_text(json.dumps({'status':'interrupted','cohorts':states,'resume':'Rerun cohort_pilot.py --start.'},indent=2)+'\n')
        return 130


if __name__=='__main__':raise SystemExit(main())
