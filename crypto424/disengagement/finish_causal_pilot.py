from .project_paths import PROJECT_ROOT, DEPARTURE_DATA, CAUSAL_DATA, REPORTS_DIR
"""Wait for the approved extraction pilot, then prepare each cohort's metrics."""
from pathlib import Path
import argparse
import json
import shutil
import time
import pandas as pd
from .causal_support import prepare as prepare_text
from .causal_market import prepare as prepare_market
from .build_causal_dataset import build
BASE=Path(__file__).resolve().parent


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait',action='store_true');args=p.parse_args(argv)
    root=CAUSAL_DATA;statuspath=root/'pilot_status.json'
    while True:
        try:state=json.loads(statuspath.read_text())
        except (FileNotFoundError,json.JSONDecodeError):state={'status':'not_started'}
        if state['status']=='complete':break
        if state['status'] in ['stopped_on_error','interrupted']:
            print('Pilot extraction needs resuming. No incomplete outcomes will be processed.',flush=True);return 2
        if not args.wait:
            print('Pilot extraction is not complete; rerun with --wait or after it finishes.',flush=True);return 2
        print('Waiting for extraction:',state.get('current'),flush=True);time.sleep(30)
    choices=json.loads((root/'metric_decisions.json').read_text());frames=[];authors=[]
    for regime,months in choices['bubble']['cohort_months'].items():
        for month in months:
            data=root/'cohorts'/month;out=data/'causal';out.mkdir(exist_ok=True)
            shutil.copy2(root/'metric_decisions.json',out/'metric_decisions.json')
            shutil.copy2(root/'btc_daily_prices.csv',out/'btc_daily_prices.csv')
            print('Preparing cohort text and market:',month,flush=True)
            prepare_text(data,out,fetch_prices=False)
            prepare_market(data,out,choices['market']['exchange_reference_method'])
            build(data,out)
            frame=pd.read_parquet(out/'dag_analysis_table.parquet');frame['entry_cohort']=month;frame['candidate_month_regime']=regime;frames.append(frame)
            lookup=pd.read_parquet(data/'private_user_lookup.parquet');lookup['entry_cohort']=month;authors.append(lookup[['author','entry_cohort']])
    combined=pd.concat(frames,ignore_index=True);combined.to_parquet(root/'pilot_dag_analysis_table.parquet',index=False)
    combined.to_csv(root/'pilot_dag_analysis_table.csv',index=False)
    people=pd.concat(authors,ignore_index=True)
    final={'status':'prepared','rows':len(combined),'cohort_months':list(combined.entry_cohort.unique()),
        'repeated_authors_across_cohorts':int(people.author.duplicated().sum()),'causal_effects_estimated':False,
        'note':'Check individual regime, calendar confounding, overlap and measurement validation before estimating a causal contrast.'}
    (root/'pilot_preparation_status.json').write_text(json.dumps(final,indent=2)+'\n')
    print(json.dumps(final,indent=2),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
