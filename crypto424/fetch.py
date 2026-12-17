"""Downloads from the Arctic Shift mirror on Hugging Face, via DuckDB.

Every function reads only the columns it needs and writes each month to its own file,
so an interrupted run can be resumed by calling it again.
"""
import glob
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import duckdb
import pandas as pd

from .config import AUTH, BOTS, DUCK_TMP, FIRST_MONTH, LAST_MONTH, REPO, STEP5, SUBS
from .timeutil import dash, months


def list_months(repo=REPO):
    """All 'YYYY/MM' comment months available in the mirror."""
    from huggingface_hub import list_repo_files
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.startswith("data/comments/")]
    return sorted({"/".join(f.split("/")[2:4]) for f in files}), files


def connect(token=None, memory="2.5GB", threads=2, temp_dir=None):
    """DuckDB connection with memory caps and (optionally) the HF token for higher rate limits."""
    c = duckdb.connect()
    if token:
        c.sql(f"CREATE SECRET hf (TYPE huggingface, TOKEN '{token}')")
    c.sql(f"SET memory_limit='{memory}'; SET threads={threads}; "
          "SET preserve_insertion_order=false; SET enable_progress_bar=false")
    if temp_dir:
        c.sql(f"SET temp_directory='{temp_dir}'")
    return c


def with_retries(fn, label, tries=6, base_wait=30):
    """Run fn(); on HTTP 429 wait with exponential backoff and try again."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if "429" not in str(e) or i == tries - 1:
                raise
            wait = base_wait * 2 ** i + random.uniform(0, 10)
            print(f"429 on {label}, waiting {wait:.0f}s")
            time.sleep(wait)


def month_glob(ym, repo=REPO):
    return f"hf://datasets/{repo}/data/comments/{ym}/*.parquet"


# --- Author files (tracked subs, one file per month) -----------------------------------
def clean_partial(auth_dir=AUTH):
    """Resets half downloaded files after failed imports: removes unreadable parquet files
    and .tmp files (partial writes from the cutoff)."""
    os.makedirs(auth_dir, exist_ok=True)
    for f in glob.glob(f"{auth_dir}/*.parquet"):
        try:
            pd.read_parquet(f)
        except Exception:
            print("removing", f)
            os.remove(f)
    for f in glob.glob(f"{auth_dir}/*.tmp"):
        os.remove(f)


def done_months(auth_dir=AUTH):
    return {os.path.basename(f)[:7] for f in glob.glob(f"{auth_dir}/*.parquet")}


def fetch_month(ym, auth_dir=AUTH, subs=SUBS, bots=BOTS, token=None, memory="2.5GB", threads=2,
                repo=REPO):
    """(author, sub, n) for one month in the tracked subs. ym is 'YYYY/MM'."""
    tag = dash(ym)
    dst = f"{auth_dir}/{tag}.parquet"
    if os.path.exists(dst):
        return tag, "skip"
    t = time.time()
    tmp = dst + ".tmp"

    def run():
        c = connect(token, memory, threads, DUCK_TMP)
        c.sql(f"""
          COPY (SELECT author, lower(subreddit) AS sub, count(*) AS n
                FROM read_parquet('{month_glob(ym, repo)}')
                WHERE lower(subreddit) IN {tuple(subs)} AND author NOT IN {tuple(bots)}
                GROUP BY 1, 2)
          TO '{tmp}' (FORMAT parquet)""")
        c.close()

    with_retries(run, ym)
    os.rename(tmp, dst)                     # only a finished file gets the real name
    return tag, f"{time.time() - t:.0f}s"


def fetch_author_files(month_list, auth_dir=AUTH, start="2015/01", workers=2, **kw):
    """Fetch every month from `start` onward that isn't on disk yet, in parallel.

    Import in parallel, manage memory limits: workers=2, memory 2.5GB, threads=2
    (3 × 2.5 GB ≈ 7.5 GB, leaves headroom).
    """
    os.makedirs(auth_dir, exist_ok=True)
    for f in glob.glob(f"{auth_dir}/*.tmp"):
        os.remove(f)          # partial writes from the cutoff
    todo = [m for m in month_list if m >= start and dash(m) not in done_months(auth_dir)]
    print(f"{len(done_months(auth_dir))} done, {len(todo)} remaining")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(fetch_month, m, auth_dir, **kw) for m in todo]):
            print(*f.result())


def check_months(auth_dir=AUTH, first=FIRST_MONTH, last=LAST_MONTH, tail=6):
    """Assert every month is present and print the volume of the last few months."""
    need = months(first, last)
    missing = [m for m in need if m not in done_months(auth_dir)]
    print("missing months:", missing or "none")
    assert not missing, "fetch the missing months before continuing"
    vol = pd.Series({m: pd.read_parquet(f"{auth_dir}/{m}.parquet", columns=["n"]).n.sum()
                     for m in need[-tail:]})
    print(vol.to_string())
    print(f"{need[-1]} vs average of the 3 months before: {vol.iloc[-1] / vol.iloc[-4:-1].mean():.2f}")
    return vol


# --- Full Reddit histories of sampled users (Step 5) -----------------------------------
def scan_histories(groups, month_list, out_dir=STEP5, token=None, workers=2,
                   tmp_authors="/content/sample_authors.parquet", repo=REPO):
    """All comments (author, sub, n) by the sampled authors in each month, one file per month."""
    os.makedirs(out_dir, exist_ok=True)
    groups[["author"]].to_parquet(tmp_authors)      # local file every thread can read

    def scan(ym):
        dst = f"{out_dir}/{dash(ym)}.parquet"
        if os.path.exists(dst):
            return ym, "skip"
        t = time.time()

        def run():
            c = connect(token)
            df = c.sql(f"""
                SELECT author, lower(subreddit) AS sub, count(*) AS n
                FROM read_parquet('{month_glob(ym, repo)}')
                WHERE author IN (SELECT author FROM '{tmp_authors}')
                GROUP BY 1, 2""").df()
            c.close()
            return df

        with_retries(run, ym).assign(month=ym).to_parquet(dst)
        return ym, f"{time.time() - t:.0f}s"

    with ThreadPoolExecutor(workers) as ex:
        for ym, status in ex.map(scan, month_list):
            print(ym, status)
    return pd.concat(pd.read_parquet(f"{out_dir}/{dash(m)}.parquet") for m in month_list)


# --- Comment counts per subreddit, all of Reddit ---------------------------------------
def sub_counts(ym, token=None, memory="6GB", bots=BOTS, repo=REPO):
    """Comments per subreddit in one month ('YYYY/MM'), excluding bots."""
    def run():
        c = connect(token, memory=memory, threads=4)
        out = c.sql(f"""SELECT lower(subreddit) AS sub, count(*) AS n
                        FROM read_parquet('{month_glob(ym, repo)}')
                        WHERE author NOT IN {tuple(bots)}
                        GROUP BY 1""").df()
        c.close()
        return out
    return with_retries(run, ym)
