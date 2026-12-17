"""Rank archived posts+comments in the project's crypto candidate pool.

Uses small Arctic Shift monthly-count responses, never comment text. Cached
responses are reusable. Candidate membership is a research choice, not an
exhaustive classifier of all cryptocurrency communities.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
import pandas as pd
from .project_constants import SUBS_ALL

from .project_paths import PROJECT_ROOT
ROOT=PROJECT_ROOT
API='https://arctic-shift.photon-reddit.com/api/time_series'
HISTORICAL_ADDITIONS=['neo','iota','raiblocks','nanocurrency','dashpay','nem','eos',
 'garlicoin','vertcoin','bitconnect','decred','arkecosystem','siacoin','digibyte',
 'makerdao','chainlink']


def read_counts(payload, start, stop):
    if not isinstance(payload,dict) or not isinstance(payload.get('data'),list):
        raise ValueError('Invalid API response, not a zero count.')
    rows=[]
    for row in payload['data']:
        stamp=pd.to_datetime(row['date'],unit='s',utc=True)
        value=row['value']
        if not isinstance(value,(int,float)) or value<0:
            raise ValueError('Invalid count')
        if start<=stamp<stop:rows.append((stamp,int(value)))
    return rows


def rank(start='2015-01-01', stop='2019-01-01', workers=2, metric='contributions', exclude=None):
    begin,end=pd.Timestamp(start,tz='UTC'),pd.Timestamp(stop,tz='UTC')
    if begin>=end or begin.day!=1 or end.day!=1:
        raise ValueError('Use increasing first-of-month UTC boundaries.')
    candidates=sorted(set(SUBS_ALL)|set(HISTORICAL_ADDITIONS))
    signature=hashlib.sha256(json.dumps([start,stop]).encode()).hexdigest()[:16]
    out=ROOT/'data/reference/historical_subreddit_ranking'/signature
    out.mkdir(parents=True,exist_ok=True)
    (out/'candidate_subreddits.json').write_text(json.dumps(candidates,indent=2)+'\n')
    tasks=[(sub,kind) for sub in candidates for kind in ['comments','posts']]
    def fetch(task):
        sub,kind=task;path=out/f'{sub}_{kind}.json'
        if path.exists():payload=json.loads(path.read_text())
        else:
            params={'key':f'r/{sub}/{kind}/count','precision':'month','after':start,'before':stop}
            url=API+'?'+urllib.parse.urlencode(params)
            for attempt in range(3):
                try:
                    req=urllib.request.Request(url,headers={'User-Agent':'COS424-historical-community-counts/1.0'})
                    with urllib.request.urlopen(req,timeout=30) as response:payload=json.load(response)
                    read_counts(payload,begin,end)
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(payload));tmp.replace(path)
                    time.sleep(1.)  # conservative request rate across two workers
                    break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2**attempt)
        rows=read_counts(payload,begin,end)
        return {'subreddit':sub,'kind':kind,'count':sum(value for _,value in rows),
                'months_returned':len(rows),'empty_response':not bool(rows)}
    records=[]
    with ThreadPoolExecutor(max_workers=max(1,min(workers,2))) as pool:
        for i,row in enumerate(pool.map(fetch,tasks),1):
            records.append(row)
            print(f'{i}/{len(tasks)} {row["subreddit"]} {row["kind"]}: {row["count"]}',flush=True)
    detail=pd.DataFrame(records);detail.to_csv(out/'response_audit.csv',index=False)
    table=detail.pivot(index='subreddit',columns='kind',values='count').reset_index()
    table['contributions']=table.comments+table.posts
    if metric not in ['comments','posts','contributions']:raise ValueError('Invalid ranking metric')
    table=table.sort_values([metric,'subreddit'],ascending=[False,True]).reset_index(drop=True)
    existing=ROOT/'data/reference/tracked_subreddits.json'
    if exclude is None:
        exclude=json.loads(existing.read_text()).get('excluded_from_tracking',[]) if existing.exists() else []
    exclude=sorted({s.lower() for s in exclude})
    table.to_csv(out/'all_candidates.csv',index=False)
    table=table.loc[~table.subreddit.isin(exclude)].reset_index(drop=True)
    table.insert(0,'rank',table.index+1)
    if table.loc[9,metric]<=0:raise ValueError('Fewer than ten communities have observed activity.')
    table.to_csv(out/'ranking.csv',index=False)
    selection={'subreddits':table.head(10).subreddit.tolist(),'start_inclusive':start,'stop_exclusive':stop,
        'metric':metric,'candidate_count':len(candidates),'candidate_pool':'Existing research list plus explicit historical-community supplements; see candidate_subreddits.json',
        'excluded_from_tracking':exclude,
        'ranking_csv':str((out/'ranking.csv').relative_to(ROOT)),
        'source':API,'source_documentation':'https://github.com/ArthurHeitmann/arctic_shift/blob/master/api/README.md',
        'retrieved_utc':datetime.now(timezone.utc).isoformat(),
        'limitations':['Observed archived activity, not verified complete historical Reddit activity.',
            'Empty successful series count as zero observed activity and are recorded in response_audit.csv.',
            'Counts include bots/deleted authors; no human-only activity claim.',
            'Ranking is within the candidate pool, not every crypto-related subreddit.',
            'Newcomer and cohort caches from the old tracked list must be rebuilt.']}
    path=ROOT/'data/reference/tracked_subreddits.json'
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(selection,indent=2)+'\n');tmp.replace(path)
    print(table.head(10).to_string(index=False),flush=True)
    print('Selected list saved:',path,flush=True)
    return table


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',default='2015-01-01');p.add_argument('--stop',default='2019-01-01')
    p.add_argument('--metric',choices=['comments','posts','contributions'],default='contributions')
    p.add_argument('--exclude',nargs='*',default=None,help='Excluded comparison communities; omitted preserves saved exclusions.')
    a=p.parse_args();rank(a.start,a.stop,metric=a.metric,exclude=a.exclude)
