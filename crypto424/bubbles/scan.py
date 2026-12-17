"""Optional Part IV-B: one Reddit-wide scan, and the full versions of the decomposition, the origins
(against typical Reddit users) and the destinations of leavers.

The scan keeps, for every month, one row per (author, subreddit) with the comment count for two
sets of authors: everyone who ever commented in the tracked subreddits (the "crypto universe")
and a fixed 1-in-200 random sample of all commenters (``base = True``; ``md5_number(author) % 200 = 0``,
the same people every month). It reuses the group's DuckDB helpers in ``fetch`` and writes each
month to its own file, so it can be stopped and resumed. Expect roughly 50-300 MB per month.
Part III's 1-in-50 panel (``interests/panel.py``) uses the same md5 rule; its 1-in-200 subset is
this baseline for the months it covers.
"""
import glob
import os
import time

import numpy as np
import pandas as pd

from .. import fetch
from ..config import BOTS, DUCK_TMP, REPO
from ..timeutil import months, slash
from . import decompose as D
from . import origins as O
from . import profiles as P
from . import settings as S
from .labels import mname, mnum


# --- The scan -----------------------------------------------------------------------------
def write_universe(act, path=S.UNIVERSE_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame({"author": sorted(act.author.unique())}).to_parquet(path)
    return path


def scan_month(month, token=None, scan_dir=S.SCAN_DIR, universe=S.UNIVERSE_FILE, base_mod=S.BASE_MOD,
               memory="2.5GB", threads=2, temp_dir=DUCK_TMP, repo=REPO):
    """Scan one month ('YYYY-MM'); skipped if its file exists."""
    os.makedirs(scan_dir, exist_ok=True)
    dst = f"{scan_dir}/{month}.parquet"
    if os.path.exists(dst):
        return month, "skip"
    tmp, t = dst + ".tmp", time.time()

    def run():
        c = fetch.connect(token, memory, threads, temp_dir)
        c.sql(f"""
          COPY (SELECT author, lower(subreddit) AS sub, count(*) AS n,
                       (md5_number(author) % {base_mod} = 0) AS base
                FROM read_parquet('{fetch.month_glob(slash(month), repo)}')
                WHERE author NOT IN {tuple(BOTS)}
                  AND (author IN (SELECT author FROM read_parquet('{universe}'))
                       OR md5_number(author) % {base_mod} = 0)
                GROUP BY 1, 2, 4)
          TO '{tmp}' (FORMAT parquet)""")
        c.close()

    fetch.with_retries(run, month)
    os.rename(tmp, dst)
    return month, f"{time.time() - t:.0f}s"


def scan(month_list=None, token=None, workers=2, **kw):
    from concurrent.futures import ThreadPoolExecutor
    month_list = month_list or months(*S.SCAN_MONTHS)
    for f in glob.glob(f"{kw.get('scan_dir', S.SCAN_DIR)}/*.tmp"):
        os.remove(f)
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(lambda m: scan_month(m, token, **kw), month_list):
            print(*r)


def missing(month_list=None, scan_dir=S.SCAN_DIR):
    month_list = month_list or months(*S.SCAN_MONTHS)
    return [m for m in month_list if not os.path.exists(f"{scan_dir}/{m}.parquet")]


# --- Reading the scan -----------------------------------------------------------------------
class MonthStore:
    """Reads scan files with DuckDB, loading only the authors asked for."""

    def __init__(self, folder=S.SCAN_DIR):
        self.folder = folder

    def months(self):
        return sorted(os.path.basename(f)[:7] for f in glob.glob(f"{self.folder}/*.parquet"))

    def files(self, end, w, offset=0):
        k = mnum(end) - offset
        fs = [f"{self.folder}/{mname(j)}.parquet" for j in range(k - w + 1, k + 1)]
        return [f for f in fs if os.path.exists(f)]

    def window(self, end, w, offset=0, authors=None, base=False):
        """Activity summed over months end-offset-w+1 .. end-offset for `authors` and/or the baseline."""
        import duckdb
        fs = self.files(end, w, offset)
        if not fs:
            return pd.DataFrame({"author": pd.Series(dtype=object), "sub": pd.Series(dtype=object),
                                 "n": pd.Series(dtype="int64"), "base": pd.Series(dtype=bool)})
        con, cond = duckdb.connect(), []
        if authors is not None:
            con.register("wanted", pd.DataFrame({"author": pd.Series(list(authors), dtype=object)}))
            cond.append("author IN (SELECT author FROM wanted)")
        if base:
            cond.append("base")
        d = con.sql(f"SELECT author, sub, sum(n)::BIGINT AS n, bool_or(base) AS base FROM read_parquet({fs}) "
                    f"WHERE {' OR '.join(cond) or 'TRUE'} GROUP BY author, sub").df()
        con.close()
        return d


def profile_sums(store, z, out_dir=S.SUMS_DIR, exclude=(), dims=S.DIMS):
    """Per author and month: n_scored and n*score for each dimension, outside `exclude`."""
    import duckdb
    os.makedirs(out_dir, exist_ok=True)
    zz = z[list(dims)].rename_axis("sub").reset_index()
    ex = pd.DataFrame({"sub": sorted({s.lower() for s in exclude})})
    for m in store.months():
        dst = f"{out_dir}/{m}.parquet"
        if os.path.exists(dst):
            continue
        con = duckdb.connect()
        con.register("Z", zz)
        con.register("EX", ex)
        sums = ", ".join(f"sum(h.n * Z.{d}) AS {d}" for d in dims)
        con.sql(f"""COPY (SELECT h.author, bool_or(h.base) AS base, sum(h.n)::BIGINT AS n_scored, {sums}
                     FROM read_parquet('{store.folder}/{m}.parquet') h JOIN Z ON h.sub = Z.sub
                     WHERE h.sub NOT IN (SELECT sub FROM EX) GROUP BY h.author) TO '{dst}' (FORMAT parquet)""")
        con.close()


def _window_sums(sums_dir, m, window, dims):
    fs = [f"{sums_dir}/{mname(j)}.parquet" for j in range(mnum(m) - window + 1, mnum(m) + 1)]
    fs = [f for f in fs if os.path.exists(f)]
    if not fs:
        return None
    d = pd.concat([pd.read_parquet(f) for f in fs])
    return d.groupby("author").agg(base=("base", "max"), n_scored=("n_scored", "sum"), **{x: (x, "sum") for x in dims})


def rolling_profiles(act, month_list, sums_dir=S.SUMS_DIR, window=S.PROFILE_WINDOW,
                     min_comments=S.MIN_SCORED_COMMENTS, dims=S.DIMS):
    """Profile of every crypto-active author in month t from non-crypto activity in t-window+1..t."""
    out = []
    for m in month_list:
        d = _window_sums(sums_dir, m, window, dims)
        if d is None:
            continue
        d = d[d.index.isin(set(act.loc[act.month == m, "author"])) & (d.n_scored >= min_comments)]
        p = d[list(dims)].div(d.n_scored, axis=0).assign(n_scored=d.n_scored, month=m)
        out.append(p.rename_axis("author").reset_index().set_index(["author", "month"]))
    return pd.concat(out)


def baseline_profile(month_list, sums_dir=S.SUMS_DIR, window=S.PROFILE_WINDOW,
                     min_comments=S.MIN_SCORED_COMMENTS, dims=S.DIMS):
    """Mean profile of the baseline ('typical Reddit') users, month by month."""
    rows = {}
    for m in month_list:
        d = _window_sums(sums_dir, m, window, dims)
        if d is not None:
            d = d[d.base & (d.n_scored >= min_comments)]
            rows[m] = d[list(dims)].div(d.n_scored, axis=0).mean()
    return pd.DataFrame(rows).T.rename_axis("month").reset_index()


def cohort_vs_baseline(store, cohort, exclude=(), window=3, offset=1, sub_to_cluster=None, label="anchor"):
    """Share statistics for a cohort (one anchor month per author) and for the baseline in the same
    calendar windows, weighted so each anchor month counts as often as it has cohort members.
    offset=1 -> the `window` months before the anchor; offset=-window -> the months after it."""
    ex = {s.lower() for s in exclude}
    G = B = None
    for m, grp in cohort.groupby(label):
        h = store.window(m, window, offset=offset, authors=grp.author, base=True)
        h = h[~h["sub"].isin(ex)]
        base_auth = set(h.loc[h.base.astype(bool), "author"])
        if sub_to_cluster is not None:
            h = O.to_clusters(h, sub_to_cluster)
        sg = O.share_stats(h, grp.author)
        nb = h[h.author.isin(base_auth)].author.nunique()
        if sg[1]["N"] == 0 or nb == 0:
            continue
        G, B = O.add_stats(G, sg), O.add_stats(B, O.share_stats(h, base_auth, weight=sg[1]["N"] / nb))
    if G is None:
        raise ValueError("No cohort activity in the scanned months for these windows.")
    return G, B


# --- Full analyses ---------------------------------------------------------------------------
def full_decomposition(act, z, crypto, store=None, sums_dir=S.SUMS_DIR):
    store = store or MonthStore()
    profile_sums(store, z, sums_dir, exclude=crypto)
    ms = [m for m in store.months() if mnum(m) - (S.PROFILE_WINDOW - 1) >= mnum(store.months()[0])]
    prof = rolling_profiles(act, ms, sums_dir)
    cov = (prof.groupby(level="month").size() / act[act.month.isin(ms)].groupby("month").size()).rename("coverage")
    dec = D.decompose(prof, act)
    return {"full_decomposition_monthly": dec, "full_decomposition_periods": D.period_totals(dec),
            "full_profile_coverage": cov.reset_index(), "full_baseline_profile": baseline_profile(ms, sums_dir)}


COHORTS = {"calm 2016 (Jun–Aug)": ("2016-06", "2016-08"), "peak 2017 (Nov–Jan)": ("2017-11", "2018-01"),
           "calm 2019 (Jun–Aug)": ("2019-06", "2019-08"), "run-up 2021 (Jan–May)": ("2021-01", "2021-05"),
           "late 2021 (Oct–Nov)": ("2021-10", "2021-11")}


def full_origins(entries, crypto, sub_to_cluster, store=None, cohorts=COHORTS):
    """Each newcomer's 3 months before entry vs typical users in the same months (clusters and subreddits)."""
    store = store or MonthStore()
    have, out = set(store.months()), []
    for name, (a, b) in cohorts.items():
        coh = entries[entries.month.between(a, b)].rename(columns={"month": "anchor"})
        coh = coh[coh.anchor.map(lambda m: mname(mnum(m) - 3) in have)]
        if coh.empty:
            continue
        for level, cl, mu in [("cluster", sub_to_cluster, S.MIN_USERS_CLUSTER), ("sub", None, 100)]:
            t = O.lift_from_stats(*cohort_vs_baseline(store, coh, crypto, 3, 1, cl), mu)
            out.append(t.rename_axis("name").reset_index().assign(cohort=name, level=level))
    return {"full_origins": pd.concat(out, ignore_index=True)} if out else {}


LEAVE = {"2017 peak": "2017-11", "2021 run-up peak": "2021-02", "2021 peak": "2021-09"}


def full_destinations(act, crypto, sub_to_cluster, store=None, windows=LEAVE, lapse=6):
    """Leavers: active in a peak window, last tracked-subreddit month L within 6 months after it, then
    silent for at least `lapse` months. Where they are in L+1..L+3, against their communities in the
    3 months before the window and against typical users in the same months."""
    from .labels import window_split
    store = store or MonthStore()
    kmax, cats, lifts = act.k.max(), [], []
    for name, start in windows.items():
        lab = window_split(act, start)
        ka, kb = mnum(start), mnum(start) + S.WINDOW_LEN - 1
        aa = act.loc[act.author.isin(lab.index), ["author", "k"]]
        L = aa[aa.k.between(ka, kb + 6)].groupby("author").k.max()
        aa = aa.join(L.rename("L"), on="author")
        nxt = aa[aa.k > aa.L].groupby("author").k.min().reindex(L.index)
        L = L[(nxt.isna() | (nxt - L > lapse)) & (L + lapse <= kmax)]
        coh = pd.DataFrame({"author": L.index, "anchor": L.map(mname).values, "status": lab.reindex(L.index).values})
        post = pd.concat([store.window(m, 3, offset=-3, authors=g.author) for m, g in coh.groupby("anchor")])
        pre = store.window(mname(ka - 1), 3, authors=coh.author)
        res = O.destinations(pre, post, set(), coh.author, crypto, focus=S.MEME)
        res["status"] = coh.set_index("author").status
        tab = pd.crosstab(res.category, res.status, normalize="columns")
        meme = res.groupby("status")[[f"in_{m}" for m in S.MEME]].mean()
        cats.append(tab.rename_axis("category").reset_index().melt(id_vars="category", var_name="status",
                                                                     value_name="share").assign(window=name))
        cats.append(meme.reset_index().melt(id_vars="status", var_name="category", value_name="share")
                    .assign(window=name))
        try:
            t = O.lift_from_stats(*cohort_vs_baseline(store, coh, crypto, 3, -3, sub_to_cluster), S.MIN_USERS_CLUSTER)
            lifts.append(t.rename_axis("cluster").reset_index().assign(window=name))
        except ValueError:
            pass
    out = {"full_destinations": pd.concat(cats, ignore_index=True)}
    if lifts:
        out["full_destination_lifts"] = pd.concat(lifts, ignore_index=True)
    return out


def full_entry_profiles(act, entries, z, crypto, store=None, ref=S.ENTRY_REF):
    """Newcomers' pre-entry profiles by entry subreddit, within the same entry month."""
    from .entry import fe_gap
    store = store or MonthStore()
    rows = []
    for m in store.months()[3:]:
        who = entries.loc[entries.month == m, "author"]
        if who.empty:
            continue
        h = store.window(m, 3, offset=1, authors=who)
        rows.append(P.profile(h.assign(month=m), z, exclude=crypto, min_comments=S.MIN_SCORED_COMMENTS)
                    .reset_index())
    if not rows:
        return {}
    pp = pd.concat(rows).merge(entries[["author", "month", "entry_sub"]], on=["author", "month"])
    fx = pd.concat({d: fe_gap(pp, d, ref=ref, min_n=100).set_index("entry_sub") for d in S.DIMS}, names=["dimension"])
    return {"full_entry_profiles": fx.reset_index()}
