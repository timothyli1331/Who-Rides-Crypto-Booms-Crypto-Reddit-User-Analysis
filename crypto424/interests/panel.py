"""Download the random panel of ALL Reddit commenters used for the who-joins analysis.

The panel is every author with md5_number(author) % 50 == 0: about 1 in 50 commenters, the same
people every month (the 1-in-200 panel used earlier is a subset). One file per month,
``YYYY-MM_base.parquet`` with (author, sub, n). Months already on disk are skipped, so an
interrupted scan resumes. Each 2016-2020 month took 3-10 minutes on Adroit; Colab is similar.
Uses the group's DuckDB helpers in ``fetch.py`` (unchanged).
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

from ..config import BOTS, DUCK_TMP
from ..fetch import connect, month_glob, with_retries
from . import settings as S


def needed_months(cohorts=S.COHORTS):
    return sorted({m for spec in cohorts.values() for m in spec["profile"]})


def scan(month_list=None, out_dir=S.PANEL_DIR, mod=S.PANEL_MOD, token=None, workers=2, bots=BOTS):
    """Scan each 'YYYY-MM' month that is not on disk yet. Needs internet (Colab, or Adroit's Vis Jupyter)."""
    month_list = month_list or needed_months()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(DUCK_TMP, exist_ok=True)

    def one(m):
        dst = f"{out_dir}/{m}_base.parquet"
        if os.path.exists(dst):
            return m, "skip"
        t = time.time()
        tmp = dst + ".tmp"

        def run():
            c = connect(token, temp_dir=DUCK_TMP)
            c.sql(f"""
              COPY (SELECT author, lower(subreddit) AS sub, count(*) AS n
                    FROM read_parquet('{month_glob(m.replace("-", "/"))}')
                    WHERE md5_number(author) % {mod} = 0 AND author NOT IN {tuple(bots)}
                    GROUP BY 1, 2)
              TO '{tmp}' (FORMAT parquet)""")
            c.close()

        with_retries(run, m)
        os.rename(tmp, dst)
        return m, f"{time.time() - t:.0f}s"

    with ThreadPoolExecutor(workers) as ex:
        for m, status in ex.map(one, month_list):
            print(m, status)


def missing(month_list=None, out_dir=S.PANEL_DIR):
    month_list = month_list or needed_months()
    return [m for m in month_list if not os.path.exists(f"{out_dir}/{m}_base.parquet")]
