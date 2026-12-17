"""Resumable, column-limited archive scan for PRE-entry distinct-author traffic.

Stores hashed author identifiers and timestamps, never comment bodies. No final
traffic measurement is written until all required source files have succeeded.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import pandas as pd
from .departure import connection_for, run_stage, read_view, atomic_json, atomic_parquet, overlaps
from .project_paths import DEPARTURE_DATA, CAUSAL_DATA


def preceding_authors(times, authors, entry):
    """Window [entry-3600, entry): same-timestamp and later events are excluded."""
    import numpy as np
    times, authors = np.asarray(times), np.asarray(authors)
    return int(len(np.unique(authors[(times >= entry-3600) & (times < entry)])))


def run(data_dir=DEPARTURE_DATA, out=CAUSAL_DATA):
    data_dir, out = Path(data_dir), Path(out)
    users = pd.read_parquet(data_dir/'private_user_lookup.parquet')
    cfg = json.loads((data_dir/'config.json').read_text())
    manifest = json.loads((data_dir/'source_manifest.json').read_text())
    if manifest['coverage'] != 'all_listed_source_files':
        raise ValueError('Traffic requires a complete source inventory.')
    low, high = int(users.entry_utc.min())-3600, int(users.entry_utc.max())
    start, stop = pd.to_datetime([low,high],unit='s',utc=True)
    selected = [i for i in manifest['files'] if overlaps(i,start,stop+pd.Timedelta(seconds=1))]
    signature = hashlib.sha256(json.dumps({'source':manifest['revision'],'files':[i['key'] for i in selected],
        'low':low,'high':high,'sub':cfg['subreddit'],'definition':'distinct_identifiable_authors_v1'},sort_keys=True).encode()).hexdigest()[:16]
    cache = out/'traffic_scan'/signature; cache.mkdir(parents=True,exist_ok=True)
    args = SimpleNamespace(output=cache,memory='1GB',threads=1,temp_gb=2,max_output_gb=2)
    c = connection_for(args,remote=any(i['path'].startswith('hf:') for i in selected))
    salt = (data_dir/'private_id_salt.txt').read_text().strip()
    atomic_json({'status':'running','source_revision':manifest['revision'],'source_files':len(selected),
                 'definition':'distinct identifiable authors in target subreddit during [entry-1h, entry)',
                 'anonymous_deleted_authors':'excluded because distinct identity is unavailable'},out/'traffic_status.json')
    def query(item):
        return ('''SELECT created_utc, sha256(? || lower(author)) AS author_hash
                   FROM read_parquet(?) WHERE lower(subreddit)=?
                   AND created_utc>=? AND created_utc<?
                   AND author IS NOT NULL AND lower(author) NOT IN ('[deleted]','')''',
                [salt,item['path'],cfg['subreddit'].lower(),low,high])
    try:
        paths = run_stage(args,c,'pre_entry_authors',selected,query)
        read_view(c,'traffic_events',paths)
        all_events = c.execute('SELECT DISTINCT created_utc, author_hash FROM traffic_events ORDER BY created_utc').df()
        rows = []
        times, authors = all_events.created_utc.to_numpy(), all_events.author_hash.to_numpy()
        import numpy as np
        for r in users.itertuples():
            left,right = np.searchsorted(times,[r.entry_utc-3600,r.entry_utc],side='left')
            rows.append({'user_id':r.user_id,'prior_hour_distinct_authors':int(len(np.unique(authors[left:right])))})
        atomic_parquet(pd.DataFrame(rows),out/'pre_entry_traffic.parquet')
        atomic_json({'status':'complete','users':len(rows),'source_files':len(selected),
            'source_revision':manifest['revision'],'definition':'distinct identifiable authors in [entry-1h, entry)',
            'includes_posts_and_comments':True,'includes_identifiable_bots':True,
            'excludes_unidentifiable_deleted_authors':True},out/'traffic_status.json')
    except Exception as exc:
        from .departure import safe_error_message
        atomic_json({'status':'incomplete','error':safe_error_message(exc),'resume':'rerun same command; completed checkpoints are retained'},out/'traffic_status.json')
        raise
    finally:
        c.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DEPARTURE_DATA)
    p.add_argument('--output',type=Path,default=CAUSAL_DATA)
    a=p.parse_args();run(a.data_dir,a.output)
