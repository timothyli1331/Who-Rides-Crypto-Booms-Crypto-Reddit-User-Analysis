"""Wait for the current traffic scan, then refresh the table and DML diagnostic."""
import argparse
import json
import time
from .project_paths import CAUSAL_DATA, REPORTS_DIR
from .prepare_dag_analysis import prepare
from .causal_ml import fit_reaction_dml


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    out=REPORTS_DIR/'causal_dag';out.mkdir(parents=True,exist_ok=True)
    for _ in range(720):  # maximum six hours; fail explicitly instead of waiting forever
        path=CAUSAL_DATA/'traffic_status.json'
        try: state=json.loads(path.read_text())
        except (FileNotFoundError,json.JSONDecodeError):state={'status':'not_started'}
        if state['status']=='complete':break
        if not args.wait or state['status'] not in ['running']:
            raise RuntimeError('Traffic not complete: '+str(state))
        print('Waiting for traffic scan to complete.',flush=True);time.sleep(30)
    else:raise TimeoutError('Traffic scan did not finish within six hours; rerun to resume.')
    table=prepare()
    result=fit_reaction_dml(table,causal_assumptions_approved=False)
    (out/'reaction_dml_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
