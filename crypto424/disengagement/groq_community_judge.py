"""Resumable Groq Chat Completions runner; no SDK, archive scan, or hidden human labels.

Docs: https://console.groq.com/docs/structured-outputs
      https://console.groq.com/docs/api-reference
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import fcntl
import hashlib
import json
import os
import re
import time
import urllib.request
import urllib.error
from .project_paths import PROJECT_ROOT,CAUSAL_DATA
from .community_judge_dataset import LABELS,EVIDENCE_LABELS,normalize_label
from .community_causal import all_pairs,integrate,build_scores
from .evaluate_financial_judge import validate_judgment,evaluate

URL='https://api.groq.com/openai/v1/chat/completions'
USER_AGENT='COS424-CommunityJudge/1.0'
VALIDATION_POLICY={'version':1,'max_attempts':3,'failure':'runner_abstention_unclear_for_human_review'}


def request_headers(key, json_body=False):
    headers={'Authorization':'Bearer '+key,'Accept':'application/json','User-Agent':USER_AGENT}
    if json_body:headers['Content-Type']='application/json'
    return headers


def http_error_detail(exc,key):
    """Report provider codes without dumping request text, headers or secrets."""
    raw=exc.read(16384).decode('utf-8','replace')
    try:data=json.loads(raw)
    except (ValueError,TypeError):data={}
    if not isinstance(data,dict):data={}
    if data.get('error_code')==1010 or 'error code: 1010' in raw.lower():
        return 'Cloudflare 1010 (browser/client signature rejected). Check that the updated explicit User-Agent is being sent.'
    err=data.get('error',{})
    if not isinstance(err,dict):err={}
    code=str(err.get('code') or data.get('error_name') or '')
    kind=str(err.get('type') or '')
    # Codes/types are sufficient for permission diagnosis; provider messages can
    # contain generated text or request excerpts, so do not print them wholesale.
    details=' '.join(filter(None,[code,kind]))
    details=details.replace(key,'[REDACTED]') if key else details
    details=re.sub(r'gsk_[A-Za-z0-9_-]+','[REDACTED]',details)
    details=re.sub(r'[^A-Za-z0-9_ .-]','?',details)[:250]
    guidance={
      'model_permission_blocked_org':'Enable the model at https://console.groq.com/settings/limits.',
      'model_permission_blocked_project':'Enable the model at https://console.groq.com/settings/project/limits.'}
    return (details+' '+guidance.get(code,'')).strip() or 'No structured provider code returned; possible gateway/network restriction.'


def check_access(key,model):
    req=urllib.request.Request('https://api.groq.com/openai/v1/models',headers=request_headers(key))
    try:
        with urllib.request.urlopen(req,timeout=30) as response:data=json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'Groq access check HTTP {exc.code}: '+http_error_detail(exc,key)) from None
    ids={r.get('id') for r in data.get('data',[])}
    print(json.dumps({'model_list_access':'ok','requested_model':model,
        'model_listed':model in ids,'inference_calls':0,'reddit_text_sent':False},indent=2))


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def load_local_env(path):
    """Read only these two settings as literal values. Never execute shell code."""
    if not Path(path).exists():return
    for line in Path(path).read_text().splitlines():
        line=line.strip()
        if not line or line.startswith('#') or '=' not in line:continue
        name,value=line.removeprefix('export ').split('=',1)
        name=name.strip();value=value.strip()
        if name not in ['GROQ_API_KEY','GROQ_MODEL']:continue
        if len(value)>=2 and value[0]==value[-1] and value[0] in ['"',"'"]:value=value[1:-1]
        if not os.environ.get(name):os.environ[name]=value


def setup_key():
    from getpass import getpass
    import tempfile
    key=getpass('Groq API key (hidden): ').strip()
    if not key:raise ValueError('No key entered; nothing saved.')
    path=PROJECT_ROOT/'.env'
    old=path.read_text().splitlines() if path.exists() else []
    kept=[line for line in old if line.strip().removeprefix('export ').split('=',1)[0].strip()!='GROQ_API_KEY']
    kept.append('GROQ_API_KEY='+key)
    if not any(line.strip().startswith('GROQ_MODEL=') for line in kept):kept.append('GROQ_MODEL=openai/gpt-oss-120b')
    fd,tmp=tempfile.mkstemp(prefix='.env.',dir=PROJECT_ROOT)
    try:
        with os.fdopen(fd,'w') as handle:handle.write('\n'.join(kept)+'\n')
        os.replace(tmp,path);path.chmod(0o600)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()
    print('Key saved locally in .env with owner-only permissions. No API request made.')


def make_payload(model,effort,prompt,schema,item):
    # Use the portable strict-schema subset; local checks enforce quote counts,
    # rationale length and exact evidence even when not constrained server-side.
    wire_schema=json.loads(json.dumps(schema))
    wire_schema.get('properties',{}).get('rationale',{}).pop('maxLength',None)
    wire_schema.get('properties',{}).get('evidence_quotes',{}).pop('maxItems',None)
    return {'model':model,'messages':[{'role':'system','content':prompt},
        {'role':'user','content':json.dumps(item,ensure_ascii=False)}],
        'temperature':0,'reasoning_effort':effort,'include_reasoning':False,
        'max_completion_tokens':2048,
        'response_format':{'type':'json_schema','json_schema':{
            'name':'community_treatment','strict':True,'schema':wire_schema}}}


def extract_judgment(response,item):
    choices=response.get('choices',[])
    if len(choices)!=1 or choices[0].get('finish_reason')!='stop':
        raise ValueError('Groq response incomplete; no judgment saved.')
    message=choices[0].get('message',{})
    if message.get('refusal') or not isinstance(message.get('content'),str):
        raise ValueError('Groq returned no usable judgment; no label saved.')
    judgment=json.loads(message['content'])
    if not isinstance(judgment,dict):raise ValueError('Judgment must be a JSON object.')
    if judgment.get('example_id')!=item['example_id']:raise ValueError('Returned ID does not match request.')
    validate_judgment(judgment,item['target_text'],LABELS,EVIDENCE_LABELS)
    if item['target_truncated'] and not judgment['needs_human_review']:
        raise ValueError('Truncated target was not flagged for human review.')
    return judgment


def request_validated(payload,key,item):
    """Keep exact-quote checks; retry invalid output, then explicitly abstain.

    Transport/authentication errors still stop the run. They are not mislabeled
    as ambiguous text. Model attempts and usage remain auditable in each cache.
    """
    current=json.loads(json.dumps(payload));attempts=[]
    for index in range(VALIDATION_POLICY['max_attempts']):
        response=request(current,key)
        attempt={'request_sha256':digest(current),'response_id':response.get('id'),
                 'model_resolved':response.get('model'),'usage':response.get('usage')}
        try:
            judgment=extract_judgment(response,item)
        except (ValueError,TypeError) as exc:
            attempt['validation_error']=str(exc)
            attempts.append(attempt)
            print(f'Validation repair {index+1}/{VALIDATION_POLICY["max_attempts"]}: {item["example_id"]}',flush=True)
            if index+1<VALIDATION_POLICY['max_attempts']:
                # No human labels are consulted. Re-issue the same target and
                # parent with a correction instruction under the same rubric.
                current=json.loads(json.dumps(payload))
                current['messages'].append({'role':'user','content':
                    'The previous response failed validation: '+str(exc)+
                    ' Return a corrected JSON object using the original schema and example_id. '
                    'Copy each evidence quote verbatim from target_text only: preserve spelling, '
                    'punctuation, capitalization and whitespace; do not use parent_context or paraphrases. '
                    'Keep rationale under 400 characters and at most 3 evidence quotes. '
                    'If evidence is insufficient, use label unclear, evidence_quotes [], '
                    'needs_human_review true. Do not invent or change source text.'+
                    f' This is correction attempt {index+1}.'})
                continue
            judgment={'example_id':item['example_id'],'label':'unclear','evidence_quotes':[],
                'rationale':'Runner abstention: repeated model-output validation failure; human review required.',
                'needs_human_review':True}
            validate_judgment(judgment,item['target_text'],LABELS,EVIDENCE_LABELS)
            return judgment,attempts,True
        else:
            attempt['validation_error']=None;attempts.append(attempt)
            return judgment,attempts,False


def retry_seconds(value):
    """Parse Retry-After seconds or Groq reset durations such as 2m59.56s."""
    value=str(value or '').strip()
    try:
        seconds=float(value)
    except ValueError:
        parts=re.findall(r'(\d+(?:\.\d+)?)(ms|h|m|s)',value)
        if not parts or ''.join(n+unit for n,unit in parts)!=value:return None
        seconds=sum(float(n)*{'ms':.001,'s':1,'m':60,'h':3600}[unit] for n,unit in parts)
    return seconds if 0<=seconds<float('inf') else None


def request(payload,key):
    req=urllib.request.Request(URL,data=json.dumps(payload).encode(),method='POST',
        headers=request_headers(key,json_body=True))
    waited=0
    for attempt in range(10):
        try:
            with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code==429:
                delay=retry_seconds(exc.headers.get('Retry-After'))
                if delay is None:
                    resets=[retry_seconds(exc.headers.get(name)) for name in
                            ['x-ratelimit-reset-tokens','x-ratelimit-reset-requests']]
                    delay=max((v for v in resets if v is not None),default=min(60,5*2**attempt))
                delay=max(1,delay+1)
                if attempt<9 and waited+delay<=600:
                    print(f'Groq token/request rate limit: waiting {delay:.1f}s before retry '
                          f'{attempt+1}/9. Completed judgments are saved.',flush=True)
                    time.sleep(delay);waited+=delay;continue
                raise RuntimeError(f'Groq rate limit persists (suggested wait {delay:.1f}s). '
                    'Completed judgments are saved. Wait for your account limit to reset, '
                    'then rerun the same label command to resume; do not run use-llm/compare yet.') from None
            if exc.code in [500,502,503,504] and attempt<2:
                time.sleep(5*(attempt+1));continue
            raise RuntimeError(f'Groq HTTP {exc.code}: '+http_error_detail(exc,key)) from None
        except (urllib.error.URLError,TimeoutError):
            raise RuntimeError('Network/timeout: stopping with saved checkpoints. A timed-out request may still have been billed; rerun to resume.') from None


def plan(dataset,model,effort):
    if model not in ['openai/gpt-oss-120b','openai/gpt-oss-20b']:
        raise ValueError('This runner supports strict JSON with openai/gpt-oss-120b or openai/gpt-oss-20b on Groq. Set GROQ_MODEL accordingly.')
    dataset=Path(dataset);prompt=(dataset/'judge_system_prompt.txt').read_text().strip()
    schema=json.loads((dataset/'judgment_schema.json').read_text())
    if schema['properties']['label']['enum']!=LABELS:raise ValueError('Refresh requests/schema for the current label vocabulary.')
    all_rows=all_pairs()
    visible=['example_id','target_text','parent_context','target_truncated','parent_truncated']
    items=all_rows.loc[all_rows.target_text.notna(),visible].to_dict('records')
    source_hash=digest(items)
    config={'provider':'Groq','endpoint':URL,'model_requested':model,'reasoning_effort':effort,
        'temperature':0,'max_completion_tokens':2048,'tools_enabled':False,
        'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'schema_sha256':digest(schema),
        'all_reply_inputs_sha256':source_hash,'labels':LABELS}
    config['qualifying_reply_count']=len(all_rows)
    run=dataset/'judge_runs'/('groq_'+digest(config)[:16])
    return prompt,schema,items,config,run


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=CAUSAL_DATA/'community_judge_v1')
    parser.add_argument('--setup-key',action='store_true')
    parser.add_argument('--check-access',action='store_true',help='Read-only model-list/key check; sends no Reddit text and performs no inference.')
    parser.add_argument('--model');parser.add_argument('--effort',choices=['low','medium','high'])
    parser.add_argument('--split',choices=['calibration','heldout','all'],default='calibration')
    parser.add_argument('--limit',type=int);parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--freeze',action='store_true');parser.add_argument('--evaluate',action='store_true')
    parser.add_argument('--evaluate-calibration',action='store_true')
    parser.add_argument('--integrate',action='store_true')
    parser.add_argument('--build-scores',action='store_true',help='Build complete-reply contextual scores without fitting a model.')
    args=parser.parse_args(argv)
    if args.setup_key:setup_key();return
    load_local_env(PROJECT_ROOT/'.env')
    model=args.model or os.environ.get('GROQ_MODEL') or 'openai/gpt-oss-120b'
    if args.check_access:
        key=os.environ.get('GROQ_API_KEY')
        if not key:raise RuntimeError('Missing GROQ_API_KEY; run --setup-key first.')
        check_access(key,model);return
    effort=args.effort or 'low'
    prompt,schema,all_items,config,run=plan(args.dataset,model,effort)
    # Existing valid first-attempt caches retain their identity. Record the
    # validation policy separately and freeze it with the inference protocol.
    config['validation_policy']=VALIDATION_POLICY
    run.mkdir(parents=True,exist_ok=True);(run/'cache').mkdir(exist_ok=True)
    (run/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('Run directory:',run,flush=True)
    (args.dataset/'latest_groq_run.txt').write_text(str(run)+'\n')
    frozen=run/'frozen_protocol.json'
    if frozen.exists() and json.loads(frozen.read_text())['config']!=config:
        raise ValueError('Frozen protocol differs from current configuration; do not mix evaluation protocols.')
    if args.evaluate_calibration:
        path=run/'calibration_predictions.jsonl'
        count=len(path.read_text().splitlines()) if path.exists() else 0
        if count!=60:
            cached=len(list((run/'cache').glob('*.json')))
            raise SystemExit(f'Calibration not complete: {count}/60 predictions in the output file; {cached} cached judgments. Run/resume: python -m crypto424.disengagement.groq_community_judge --split calibration')
        report=evaluate(args.dataset,path,labels=LABELS,evidence_labels=EVIDENCE_LABELS,
            task='community_connection',label_normalizer=normalize_label,
            reference_split='calibration',report_name='calibration_evaluation')
        report['run_config']=config
        audit=run/'calibration_validation_summary.json'
        if audit.exists():
            report['output_validation']=json.loads(audit.read_text())
            print('Runner abstentions requiring human review:',report['output_validation']['runner_abstention_count'])
        (run/'calibration_evaluation.json').write_text(json.dumps(report,indent=2)+'\n');return
    if args.freeze:
        # Require a full calibration pass before declaring the protocol frozen.
        path=run/'calibration_predictions.jsonl'
        if not path.exists() or len(path.read_text().splitlines())!=60 or not (run/'calibration_evaluation.json').exists():
            raise ValueError('Complete and evaluate all 60 calibration judgments before --freeze.')
        if not frozen.exists():frozen.write_text(json.dumps({'config':config,'frozen_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
        print('Protocol frozen; do not tune it using held-out answers.');return
    if args.evaluate:
        if not frozen.exists():raise ValueError('Freeze the protocol before held-out evaluation.')
        path=run/'heldout_predictions.jsonl'
        if not path.exists() or len(path.read_text().splitlines())!=60:raise ValueError('Complete 60 held-out predictions before --evaluate.')
        report=evaluate(args.dataset,path,labels=LABELS,evidence_labels=EVIDENCE_LABELS,
            task='community_connection',label_normalizer=normalize_label)
        report['run_config']=config;report['prediction_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        report['binary_negative_treatment_note']='Only negative counts; human Mixed normalizes to unclear.'
        audit=run/'heldout_validation_summary.json'
        if audit.exists():
            report['output_validation']=json.loads(audit.read_text())
            print('Runner abstentions requiring human review:',report['output_validation']['runner_abstention_count'])
        (run/'heldout_evaluation.json').write_text(json.dumps(report,indent=2)+'\n');return
    if args.integrate:
        integrate(run);return
    if args.build_scores:
        build_scores(run);return
    if args.split=='all':items=all_items
    else:
        requests=[json.loads(s) for s in (args.dataset/f'llm_inputs_{args.split}.jsonl').read_text().splitlines()]
        if any(r['messages'][0]['content'].strip()!=prompt for r in requests):raise ValueError('Refresh JSONL requests after editing the prompt.')
        items=[json.loads(r['messages'][1]['content']) for r in requests]
    if args.limit is not None:
        if args.limit<1:raise ValueError('Limit must be positive.')
        items=items[:args.limit]
    if args.dry_run:
        print(json.dumps({'items':len(items),'all_text_eligible_replies':len(all_items),
            'all_qualifying_replies':config['qualifying_reply_count'],'key_configured':bool(os.environ.get('GROQ_API_KEY')),
            'network_calls':0,'model':model,'effort':effort,'split':args.split},indent=2));return
    if args.split in ['heldout','all'] and not frozen.exists():raise ValueError('Use --freeze after calibration before heldout/all.')
    key=os.environ.get('GROQ_API_KEY')
    if not key:raise RuntimeError('Missing GROQ_API_KEY. Add it locally to the project .env or your environment; do not paste it into chat.')
    results=[];usage=[]
    with (run/'runner.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This judge run is already active; do not start a duplicate.') from None
        for i,item in enumerate(items,1):
            payload=make_payload(model,effort,prompt,schema,item);sha=digest(payload)
            path=run/'cache'/(item['example_id']+'.json')
            if path.exists():
                cache=json.loads(path.read_text())
                if cache['request_sha256']!=sha:raise ValueError('Cached request mismatch; do not reuse stale judgments.')
                judgment=cache['judgment'];validate_judgment(judgment,item['target_text'],LABELS,EVIDENCE_LABELS)
            else:
                judgment,attempts,fallback=request_validated(payload,key,item)
                usage_totals={name:sum((a.get('usage') or {}).get(name,0) or 0 for a in attempts)
                              for name in ['prompt_tokens','completion_tokens','total_tokens']}
                usage_totals['request_count']=len(attempts)
                cache={'request_sha256':sha,'judgment':judgment,'response_id':attempts[-1]['response_id'],
                    'model_resolved':attempts[-1]['model_resolved'],'usage':usage_totals,
                    'attempts':attempts,'validation_policy':VALIDATION_POLICY,
                    'validation_fallback':fallback,
                    'judgment_source':'runner_abstention' if fallback else 'groq_model',
                    'completed_utc':datetime.now(timezone.utc).isoformat()}
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(cache,ensure_ascii=False));tmp.replace(path)
            results.append(judgment);usage.append(cache.get('usage'))
            print(f'{args.split}: {i}/{len(items)} {item["example_id"]}',flush=True)
        # All individual outputs remain checkpointed if interrupted earlier.
        target=run/f'{args.split}_predictions.jsonl'
        tmp=target.with_suffix('.tmp');tmp.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in results)+'\n');tmp.replace(target)
        (run/f'{args.split}_usage.json').write_text(json.dumps(usage,indent=2)+'\n')
        fallback_ids=[];repair_ids=[]
        for row in results:
            cached=json.loads((run/'cache'/(row['example_id']+'.json')).read_text())
            if cached.get('validation_fallback'):fallback_ids.append(row['example_id'])
            if len(cached.get('attempts',[]))>1:repair_ids.append(row['example_id'])
        (run/f'{args.split}_validation_summary.json').write_text(json.dumps({
            'items':len(results),'repair_items':repair_ids,'runner_abstention_items':fallback_ids,
            'runner_abstention_count':len(fallback_ids),'policy':VALIDATION_POLICY},indent=2)+'\n')
    print('Saved:',target)


if __name__=='__main__':main()
