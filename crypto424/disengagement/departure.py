from .project_paths import PROJECT_ROOT, DEPARTURE_DATA, CAUSAL_DATA, REPORTS_DIR
#!/usr/bin/env python3
"""Extract sampled newcomers' complete observable histories and early social experiences."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import uuid
import duckdb
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from .features import build_features, CRYPTO_SUBS

BASE = Path(__file__).resolve().parent
SCHEMA_VERSION = 'departure-v2'

class ResourceBudgetError(RuntimeError):
    pass

def safe_error_message(exc):
    text=str(exc)
    token=os.environ.get('HF_TOKEN')
    if token: text=text.replace(token,'[REDACTED]')
    text=re.sub(r'hf_[A-Za-z0-9]+','[REDACTED]',text)
    text=re.sub(r'(?i)Bearer\s+[^\s,;]+','Bearer [REDACTED]',text)
    text=re.sub(r'(https?://[^\s?]+)\?[^\s]+',r'\1?[REDACTED]',text)
    return text[:1200]
EVENT_COLUMNS = ['id', 'author', 'subreddit', 'created_utc', 'text', 'score',
                 'parent_id', 'link_id', 'num_comments', 'author_flair_text', 'kind',
                 'title', 'body', 'post_flair', 'distinguished', 'post_url']


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str) + '\n')
    tmp.replace(path)


def disk_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())


def budget(args):
    used = disk_bytes(args.output)
    if used > args.max_output_gb * 1024**3:
        raise ResourceBudgetError(f'Output quota exceeded ({used/1024**3:.2f} GiB). Raise --max-output-gb or choose a smaller user sample.')
    allow_low_disk = getattr(args, 'allow_low_disk', False) or os.environ.get('COS424_ALLOW_LOW_DISK') == '1'
    if not allow_low_disk and shutil.disk_usage(args.output).free < 512 * 1024**2:
        raise ResourceBudgetError('Less than 512 MiB of disk space remains. Free space before resuming.')


def atomic_parquet(frame, path, args=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if args:
        budget(args)
    tmp = path.with_suffix('.tmp')
    frame.to_parquet(tmp, index=False, compression='zstd')
    tmp.replace(path)
    if args:
        budget(args)


def read_view(connection, name, paths, empty_columns=None):
    if paths:
        connection.read_parquet([str(p) for p in paths], union_by_name=True).create_view(name, replace=True)
    elif empty_columns is not None:
        connection.register(name, pd.DataFrame(columns=empty_columns))
    else:
        raise RuntimeError(f'No files for required table {name}.')


def connection_for(args, remote=False):
    c = duckdb.connect()
    c.execute('SET memory_limit=' + literal(args.memory))
    c.execute(f'SET threads={args.threads}')
    c.execute('SET preserve_insertion_order=false')
    temp = args.output / 'temporary'
    temp.mkdir(exist_ok=True)
    c.execute('SET temp_directory=' + literal(temp))
    c.execute('SET max_temp_directory_size=' + literal(f'{args.temp_gb}GB'))
    if remote:
        # Remote Parquet range reads; no full-source download cache is created here.
        c.register_filesystem(HfFileSystem(token=os.environ.get('HF_TOKEN') or None))
    return c


def time_bounds(args):
    period = pd.Period(args.cohort, freq='M')
    start = pd.Timestamp(period.start_time, tz='UTC')
    end = pd.Timestamp((period + 1).start_time, tz='UTC')
    return start - pd.Timedelta(days=args.lookback_days), start, end, end + pd.Timedelta(days=args.followup_days)


def inventory(args):
    study_start, entry_start, entry_end, study_end = time_bounds(args)
    stamp = args.output / 'source_manifest.json'
    if stamp.exists():
        manifest = json.loads(stamp.read_text())
        if args.source_dir:
            for item in manifest['files']:
                path = Path(item['path'])
                if not path.exists() or path.stat().st_size != item['size'] or path.stat().st_mtime_ns != item['mtime_ns']:
                    raise RuntimeError('A local source file changed. Use a new output folder for a new source snapshot.')
        return manifest
    remote = not bool(args.source_dir)
    api = HfApi(token=os.environ.get('HF_TOKEN') or None) if remote else None
    revision = api.dataset_info(args.repo).sha if remote else 'local'
    files = []
    missing = []
    for period in pd.period_range(study_start.date(), (study_end - pd.Timedelta(seconds=1)).date(), freq='M'):
        month = str(period)
        for kind in ['comments', 'submissions']:
            prefix = f'data/{kind}/{period.year:04d}/{period.month:02d}'
            if remote:
                try:
                    items = [x for x in api.list_repo_tree(args.repo, path_in_repo=prefix, repo_type='dataset',
                        revision=revision, recursive=True) if hasattr(x, 'size') and x.path.endswith('.parquet')]
                except Exception as exc:
                    raise RuntimeError(f'Cannot list {prefix}: {type(exc).__name__}. Check source access and archive coverage.') from None
                current = [{'path': f'hf://datasets/{args.repo}@{revision}/{x.path}',
                    'key': x.path, 'size': x.size, 'kind': kind, 'month': month} for x in items]
            else:
                paths = sorted((args.source_dir / prefix).glob('*.parquet'))
                current = [{'path': str(p.resolve()), 'key': str(p.relative_to(args.source_dir)),
                    'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns, 'kind': kind, 'month': month} for p in paths]
            if not current:
                missing.append(prefix)
            # Preview is an access test, never sufficient for a departure label.
            if args.preview_files_per_month:
                current = sorted(current, key=lambda x: hashlib.sha256((str(args.seed)+x['key']).encode()).hexdigest())[:args.preview_files_per_month]
            files.extend(current)
    if missing:
        raise RuntimeError('Missing required archive month(s): ' + ', '.join(missing) + '. No inactivity labels will be created.')
    manifest = {'repo': args.repo if remote else None, 'revision': revision,
                'coverage': 'preview_incomplete' if args.preview_files_per_month else 'all_listed_source_files', 'files': files}
    atomic_json(manifest, stamp)
    return manifest


def overlaps(item, start, stop):
    p = pd.Period(item['month'], freq='M')
    return pd.Timestamp(p.start_time, tz='UTC') < stop and pd.Timestamp((p+1).start_time, tz='UTC') > start


def canonical(kind):
    if kind == 'comments':
        return """SELECT CASE WHEN starts_with(id, 't1_') THEN id ELSE 't1_' || id END AS id,
          lower(author) AS author, lower(subreddit) AS subreddit, created_utc,
          body AS text, score,
          parent_id, link_id, NULL::BIGINT AS num_comments,
          author_flair_text, 'comment' AS kind, NULL::VARCHAR AS title, body,
          NULL::VARCHAR AS post_flair, distinguished, NULL::VARCHAR AS post_url FROM read_parquet(?)"""
    return """SELECT CASE WHEN starts_with(id, 't3_') THEN id ELSE 't3_' || id END AS id,
          lower(author) AS author, lower(subreddit) AS subreddit, created_utc,
          concat_ws('\n', title, selftext) AS text, score,
          NULL::VARCHAR AS parent_id, NULL::VARCHAR AS link_id, num_comments,
          author_flair_text, 'submission' AS kind, title, selftext AS body,
          link_flair_text AS post_flair, NULL::VARCHAR AS distinguished, url AS post_url FROM read_parquet(?)"""


def author_filter():
    return "author IS NOT NULL AND lower(author) NOT IN ('[deleted]', 'automoderator', '')"


def run_stage(args, c, name, files, query):
    directory = args.output / 'checkpoints' / name
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    total = len(files)
    for index, item in enumerate(files, 1):
        key = hashlib.sha256(item['key'].encode()).hexdigest()[:24]
        path = directory / (key + '.parquet')
        valid_cache = False
        if path.exists():
            try:
                pq.ParquetFile(path)  # footer check, without loading the table
                valid_cache = True
            except Exception:
                pass
        if not valid_cache:
            budget(args)
            print(f'{name}: {index}/{total} {item["key"]}', flush=True)
            for attempt in range(3):
                try:
                    sql, params = query(item)
                    frame = c.execute(sql, params).df()
                    atomic_parquet(frame, path, args)
                    break
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    if isinstance(exc, ResourceBudgetError) or attempt == 2:
                        atomic_json({'stage': name, 'source': item['key'], 'error_type': type(exc).__name__, 'error_message': safe_error_message(exc)}, args.output / 'last_error.json')
                        raise RuntimeError(f'{name} failed at {item["key"]}: {type(exc).__name__}: {safe_error_message(exc)}. Completed files are saved; rerun to resume.') from None
                    time.sleep(2 ** attempt)
        elif index == 1 or index % 50 == 0 or index == total:
            print(f'{name}: {index}/{total} cached', flush=True)
        outputs.append(path)
        atomic_json({'stage': name, 'completed_files': index, 'total_files': total,
                     'last_source': item['key']}, args.output / 'progress.json')
    return outputs


def discover(args, c, files):
    start, entry_start, entry_end, _ = time_bounds(args)
    relevant = [x for x in files if overlaps(x, start, entry_end)]
    def query(item):
        sql = f"""SELECT lower(author) AS author, min(created_utc)::BIGINT AS first_utc
          FROM read_parquet(?) WHERE lower(subreddit)=? AND created_utc >= ? AND created_utc < ?
          AND {author_filter()} GROUP BY lower(author)"""
        return sql, [item['path'], args.subreddit, int(start.timestamp()), int(entry_end.timestamp())]
    parts = run_stage(args, c, '01_discovery', relevant, query)
    read_view(c, 'discovery_parts', parts)
    c.execute('CREATE OR REPLACE TEMP TABLE first_observed AS SELECT author, min(first_utc)::BIGINT AS entry_utc FROM discovery_parts GROUP BY author')
    if args.exclude_bot_suffix:
        bot = "AND NOT regexp_matches(author, 'bot$', 'i')"
    else:
        bot = ''
    candidate_count = c.execute(f'SELECT count(*) FROM first_observed WHERE entry_utc>=? AND entry_utc<? {bot}',
                              [int(entry_start.timestamp()), int(entry_end.timestamp())]).fetchone()[0]
    selected = c.execute(f"""SELECT author, entry_utc FROM first_observed
      WHERE entry_utc>=? AND entry_utc<? {bot}
      ORDER BY md5(author || ?) LIMIT ?""", [int(entry_start.timestamp()), int(entry_end.timestamp()), str(args.seed), args.sample_users]).df()
    if selected.empty:
        raise RuntimeError('No eligible newcomers found. In preview mode this may reflect incomplete discovery; expand the preview or run a full scan.')
    salt_path = args.output / 'private_id_salt.txt'
    if not salt_path.exists():
        salt_path.write_text(uuid.uuid4().hex)
        salt_path.chmod(0o600)
    salt = salt_path.read_text().strip()
    selected['user_id'] = selected.author.map(lambda a: hashlib.sha256((salt+':'+a).encode()).hexdigest()[:24])
    atomic_parquet(selected, args.output / 'private_user_lookup.parquet', args)
    c.register('selected_users', selected)
    atomic_json({'eligible_candidates': candidate_count, 'sampled_users': len(selected),
        'seed': args.seed, 'newcomer_definition': f'No observed target-subreddit comments or submissions in the preceding {args.lookback_days}-day lookback; not necessarily first-ever participation.',
        'coverage': 'preview_incomplete' if args.preview_files_per_month else 'all_listed_source_files'}, args.output / 'cohort_summary.json')
    print(f'Sampled {len(selected)} users from {candidate_count} observed newcomers.', flush=True)
    return selected


def histories(args, c, files):
    start, _, _, end = time_bounds(args)
    def query(item):
        sql = f"""WITH events AS ({canonical(item['kind'])})
          SELECT e.* FROM events e JOIN selected_users u ON e.author=u.author
          WHERE e.created_utc>=? AND e.created_utc<?
            AND e.created_utc>=u.entry_utc-? AND e.created_utc<u.entry_utc+?"""
        return sql, [item['path'], int(start.timestamp()), int(end.timestamp()), args.lookback_days*86400, args.followup_days*86400]
    parts = run_stage(args, c, '02_histories', files, query)
    read_view(c, 'history_parts', parts)
    # Some archives can repeat IDs: retain one record per type-specific fullname.
    c.execute('''CREATE OR REPLACE TEMP VIEW histories AS
        SELECT * EXCLUDE (dedupe_rank) FROM (
        SELECT *, row_number() OVER (PARTITION BY id ORDER BY created_utc, author) AS dedupe_rank
        FROM history_parts) WHERE dedupe_rank=1''')
    return parts


def incoming_replies(args, c, files):
    _, entry_start, entry_end, _ = time_bounds(args)
    c.execute('''CREATE OR REPLACE TEMP TABLE early_targets AS
      SELECT h.id, h.kind, h.author, h.created_utc, u.user_id, u.entry_utc
      FROM histories h JOIN selected_users u ON h.author=u.author
      WHERE h.subreddit=? AND h.created_utc>=u.entry_utc AND h.created_utc<u.entry_utc+30*86400''', [args.subreddit])
    target_count = c.execute('SELECT count(*) FROM early_targets').fetchone()[0]
    if not target_count:
        raise RuntimeError('No early target activity was recovered. Check extraction coverage before labeling users.')
    relevant = [x for x in files if x['kind']=='comments' and overlaps(x, entry_start, entry_end+pd.Timedelta(days=30))]
    def query(item):
        sql = f"""WITH events AS ({canonical('comments')}) SELECT e.* FROM events e
        WHERE e.subreddit=? AND e.created_utc>=? AND e.created_utc<?
        AND (EXISTS (SELECT 1 FROM early_targets t WHERE e.parent_id=t.id
                    AND e.created_utc>=t.created_utc AND e.created_utc<t.entry_utc+30*86400)
          OR EXISTS (SELECT 1 FROM early_targets t WHERE t.kind='submission' AND e.link_id=t.id
                    AND e.created_utc>=t.created_utc AND e.created_utc<t.entry_utc+30*86400))"""
        return sql, [item['path'], args.subreddit, int(entry_start.timestamp()), int((entry_end+pd.Timedelta(days=30)).timestamp())]
    parts = run_stage(args, c, '03_replies', relevant, query)
    read_view(c, 'reply_parts', parts, EVENT_COLUMNS)
    c.execute('''CREATE OR REPLACE TEMP VIEW replies AS
        SELECT * EXCLUDE (dedupe_rank) FROM (
        SELECT *, row_number() OVER (PARTITION BY id ORDER BY created_utc) AS dedupe_rank
        FROM reply_parts) WHERE dedupe_rank=1''')
    return parts


def report_plan(args, manifest):
    start, entry_start, entry_end, end = time_bounds(args)
    files = manifest['files']
    discovery = [x for x in files if overlaps(x,start,entry_end)]
    replies = [x for x in files if x['kind']=='comments' and overlaps(x,entry_start,entry_end+pd.Timedelta(days=30))]
    plan = {'source_revision': manifest['revision'], 'subreddit': args.subreddit,
      'cohort': args.cohort, 'requested_sample_users': args.sample_users, 'preview': bool(args.preview_files_per_month),
      'study_start_utc': str(start), 'study_end_exclusive_utc': str(end),
      'source_files': len(files), 'source_compressed_GB': round(sum(x['size'] for x in files)/1e9,2),
      'passes': {'discovery_files':len(discovery),'history_files':len(files),'reply_files':len(replies)},
      'sum_compressed_GB_across_passes': round(sum(x['size'] for x in discovery+files+replies)/1e9,2),
      'note': 'Metadata sizes are source sizes, not an exact download estimate. Column projection and range reads may reduce transfer. Full source archives are not saved locally.',
      'configured_memory':args.memory,'temporary_disk_limit_GB':args.temp_gb,'output_quota_GiB':args.max_output_gb}
    atomic_json(plan,args.output/'scan_plan.json')
    print(json.dumps(plan,indent=2),flush=True)
    return plan


def create_demo(args):
    """Small complete synthetic archive; exercises real extraction queries."""
    root = args.output / 'demo_source'
    if (root / 'complete.json').exists() and json.loads((root / 'complete.json').read_text()).get('version')==SCHEMA_VERSION:
        return root
    start, entry_start, entry_end, end = time_bounds(args)
    t = int(entry_start.timestamp())
    records_c, records_s = [], []
    def comment(id,author,day,body,sub=None,parent='t3_external',link='t3_external',score=1):
        records_c.append({'id':id,'author':author,'subreddit':sub or args.subreddit,
            'created_utc':t+int(day*86400),'body':body,'score':score,'parent_id':parent,
            'link_id':link,'author_flair_text':None,'distinguished':None})
    def post(id,author,day,title,body):
        records_s.append({'id':id,'author':author,'subreddit':args.subreddit,'created_utc':t+int(day*86400),
            'title':title,'selftext':body,'score':5,'num_comments':99,'author_flair_text':None,'link_flair_text':None,'url':'https://reddit.com/r/'+args.subreddit+'/comments/'+id})
    post('a0','alice',0,'How do I start?','I hold 0.25 BTC. Can someone explain wallets?')
    comment('a1','alice',1,'Thanks, this helps!',parent='t1_r1',link='t3_a0')
    comment('r1','helper',.5,'Welcome! Here is how a wallet works.',parent='t3_a0',link='t3_a0')
    comment('r2','skeptic',2,'That is a stupid question.',parent='t1_a1',link='t3_a0',score=-1)
    comment('a2','alice',45,'Still learning about wallets')
    comment('b0','bob',2,'I bought 2 ETH and I am bullish')
    comment('b1','bob',3,'Can someone help me?')
    comment('b2','bob',50,'Trying Ethereum instead',sub='ethereum')
    comment('c0','carol',3,'Just here to learn')
    comment('d0','dave',5,'Hello everyone')
    comment('d1','dave',55,'Great bread recipe',sub='baking')
    comment('old0','oldtimer',-30,'I was already here')
    comment('old1','oldtimer',1,'Still here')
    comment('h0','helper',-20,'Earlier participation')
    # Broad prior Reddit experience, without prior target-community activity.
    comment('bp','bob',-10,'My first sourdough',sub='baking')
    comment('ap','alice',-20,'Python question?',sub='learnpython')
    comment('am','AutoModerator',4,'Automated message')
    comment('del','[deleted]',5,'[deleted]')
    comments=pd.DataFrame(records_c);posts=pd.DataFrame(records_s)
    for period in pd.period_range(start.date(),(end-pd.Timedelta(seconds=1)).date(),freq='M'):
        lo=int(pd.Timestamp(period.start_time,tz='UTC').timestamp())
        hi=int(pd.Timestamp((period+1).start_time,tz='UTC').timestamp())
        for kind,frame in [('comments',comments),('submissions',posts)]:
            directory=root/f'data/{kind}/{period.year:04d}/{period.month:02d}'
            directory.mkdir(parents=True,exist_ok=True)
            frame.loc[frame.created_utc.between(lo,hi-1)].to_parquet(directory/'000.parquet',index=False)
    atomic_json({'synthetic': True, 'version': SCHEMA_VERSION}, root / 'complete.json')
    return root


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subreddit',default='bitcoin')
    p.add_argument('--cohort',default='2017-11',help='Entry month YYYY-MM')
    p.add_argument('--sample-users',type=int,default=500)
    p.add_argument('--seed',type=int,default=424)
    p.add_argument('--lookback-days',type=int,default=90)
    p.add_argument('--followup-days',type=int,default=120)
    p.add_argument('--memory',default='2GB')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--temp-gb',type=int,default=1)
    p.add_argument('--max-output-gb',type=float,default=2)
    p.add_argument('--allow-low-disk',action='store_true',help='Bypass the512MiB free-space guard; output and temporary-size caps still apply.')
    p.add_argument('--repo',default='open-index/arctic')
    p.add_argument('--source-dir',type=Path,help='Optional local archive root containing data/comments and data/submissions')
    p.add_argument('--output',type=Path,default=DEPARTURE_DATA)
    p.add_argument('--preview-files-per-month',type=int,default=0,help='Access/feature preview only: limits source files and disables all departure labels')
    p.add_argument('--exclude-bot-suffix',action='store_true',help='Optional heuristic: omit usernames ending in bot from candidate sampling')
    p.add_argument('--prices',type=Path,help='Optional CSV date,price for target crypto; completed prior-day returns only')
    p.add_argument('--plan',action='store_true',help='List source files and estimate work; do not scan comment bodies')
    p.add_argument('--demo',action='store_true',help='Run a complete tiny synthetic archive without network')
    args=p.parse_args(argv)
    args.subreddit=args.subreddit.lower().removeprefix('r/').strip()
    if not args.subreddit or '/' in args.subreddit:
        p.error('Provide one subreddit name, e.g. bitcoin.')
    if args.sample_users<1 or args.lookback_days<1 or args.followup_days<31 or args.threads<1 or args.temp_gb<1 or args.max_output_gb<=0 or args.preview_files_per_month<0:
        p.error('Choose positive sizes; follow-up must be at least 31 days.')
    try:
        _,_,_,end=time_bounds(args)
        if end>=pd.Timestamp.now(tz='UTC'):
            p.error('Follow-up must end before today; choose a historical cohort.')
    except ValueError:
        p.error('Invalid cohort month; use YYYY-MM.')
    if args.demo and args.output==DEPARTURE_DATA:
        args.output=(PROJECT_ROOT/'data/demo_departure')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    if args.source_dir:
        args.source_dir=args.source_dir.resolve()
    return args


def main(argv=None):
    args=parse_args(argv)
    if args.allow_low_disk:
        os.environ['COS424_ALLOW_LOW_DISK']='1'
    if os.environ.get('COS424_ALLOW_LOW_DISK')=='1':
        print('Low-disk override enabled:512MiB free-space guard disabled; actual disk-full errors still stop safely.',flush=True)
    if args.demo:
        args.source_dir=create_demo(args)
        print('SYNTHETIC DEMO: no real users or findings.',flush=True)
    config={'schema_version':SCHEMA_VERSION,'subreddit':args.subreddit,'cohort':args.cohort,
      'sample_users':args.sample_users,'seed':args.seed,'lookback_days':args.lookback_days,
      'followup_days':args.followup_days,'repo':args.repo,'source_dir':str(args.source_dir) if args.source_dir else None,
      'preview_files_per_month':args.preview_files_per_month,'exclude_bot_suffix':args.exclude_bot_suffix,
      'synthetic':args.demo,'prices':str(args.prices.resolve()) if args.prices else None}
    cp=args.output/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=config:
        print('Configuration differs from this output folder. Choose --output with a new folder to keep checkpoints consistent.',file=sys.stderr)
        return 1
    atomic_json(config,cp)
    status=args.output/'run_status.json'
    atomic_json({'status':'planning' if args.plan else 'running','synthetic':args.demo},status)
    c=None
    try:
        manifest=inventory(args)
        report_plan(args,manifest)
        if args.plan:
            atomic_json({'status':'plan_ready','synthetic':args.demo},status)
            return 0
        c=connection_for(args,remote=not bool(args.source_dir))
        selected=discover(args,c,manifest['files'])
        histories(args,c,manifest['files'])
        incoming_replies(args,c,manifest['files'])
        complete=not bool(args.preview_files_per_month)
        # All three stages must finish successfully; a failure never becomes zero activity.
        feature_report=build_features(args,c,selected,observation_complete=complete)
        # Consolidated filtered outputs; full remote archives are never written here.
        for view, name in [('histories', 'user_events'), ('replies', 'community_replies')]:
            budget(args)
            target=args.output/(name+'.parquet')
            temp=target.with_suffix('.tmp')
            c.execute('COPY (SELECT * FROM '+view+') TO '+literal(temp)+' (FORMAT PARQUET, COMPRESSION ZSTD)')
            temp.replace(target)
            budget(args)
        final={'status':'complete' if complete else 'preview_only','synthetic':args.demo,
          'observation_complete':complete,'users':len(selected),'source_revision':manifest['revision'],
          'feature_report':feature_report,'disk_GiB':round(disk_bytes(args.output)/1024**3,3)}
        atomic_json(final,status)
        print(f'Finished: {final["status"]}. Data saved to {args.output}',flush=True)
        return 0 if complete else 2
    except KeyboardInterrupt:
        atomic_json({'status':'interrupted','synthetic':args.demo,'observation_complete':False},status)
        print('\nInterrupted. Rerun the same command to resume completed source files.',flush=True)
        return 130
    except Exception as exc:
        message=str(exc) if isinstance(exc,(RuntimeError,ValueError)) else type(exc).__name__
        atomic_json({'status':'failed','synthetic':args.demo,'observation_complete':False,'message':message},status)
        print(message,file=sys.stderr)
        return 1
    finally:
        if c is not None:
            c.close()


if __name__=='__main__':
    raise SystemExit(main())
