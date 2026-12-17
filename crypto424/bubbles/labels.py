"""Who is active each month: newcomers, recent joiners, returners and stayers.

The rules are the group's (``Activity.newcomers``, ``placebo.split_existing``), applied to every
month and, for peak windows, to the same 3-month windows as Part I. ``check_against_group()``
confirms on real data that the window labels equal ``placebo.split_existing``.
"""
import glob
import os

import numpy as np
import pandas as pd

from ..timeutil import months, shift
from . import settings as S


# --- Months as integers -------------------------------------------------------------------
def mnum(m):
    """'2017-12' -> months since year 0, so gaps are subtraction."""
    m = str(m).replace("/", "-")
    return int(m[:4]) * 12 + int(m[5:7]) - 1


def mname(k):
    return f"{k // 12}-{k % 12 + 1:02d}"


# --- Inputs -------------------------------------------------------------------------------
def is_bot(author, heavy=()):
    """Part III's rule: [deleted], AutoModerator, names ending in 'bot', heavy accounts."""
    a = str(author)
    return a.lower() in {"[deleted]", "automoderator"} or a.lower().endswith("bot") or a in heavy


def load_panel(auth_dir=S.AUTH, first=S.FIRST_MONTH, last=S.LAST_MONTH, max_monthly=S.MAX_MONTHLY):
    """All tracked-subreddit activity (author, sub, n, month), bots removed.

    Heavy accounts are those above `max_monthly` comments in any month (about 100 a day).
    """
    files = [f for f in sorted(glob.glob(f"{auth_dir}/*.parquet"))
             if first <= os.path.basename(f)[:7] <= last]
    df = pd.concat([pd.read_parquet(f, columns=["author", "sub", "n"]).assign(month=os.path.basename(f)[:7])
                    for f in files], ignore_index=True)
    um = df.groupby(["author", "month"]).n.sum()
    heavy = set(um[um > max_monthly].index.get_level_values(0))
    names = pd.Series(df.author.unique())
    bots = set(names[names.map(lambda a: is_bot(a, heavy))])
    bad = df.author.isin(bots)
    info = {"author_months_files": len(files), "authors": df.author.nunique(), "bot_accounts": len(bots),
            "bot_comment_share": float(df.n[bad].sum() / df.n.sum()), "comments": int(df.n.sum())}
    return df[~bad].reset_index(drop=True), info


# --- Monthly labels -----------------------------------------------------------------------
def monthly_labels(panel, seen=(), prior=S.PRIOR, exist_gap=S.EXIST_GAP):
    """One row per active author-month with its label (see settings.STATUSES).

    first: first month in the tracked subreddits since 2015; authors in `seen` (2010-2014) get
    2014-12 as in cohorts.first_month_all. gap: months since the author's previous active month.
    Labels are only unambiguous from settings.SERIES_START on (see that setting).
    """
    act = panel.groupby(["author", "month"], as_index=False).n.sum()
    act["k"] = act.month.map(mnum)
    act = act.sort_values(["author", "k"]).reset_index(drop=True)
    seen = set(seen)
    first_k = act.groupby("author").k.transform("min")
    first_k = first_k.where(~act.author.isin(seen), mnum("2014-12"))
    prev = act.groupby("author").k.shift()
    prev = prev.where(prev.notna() | ~act.author.isin(seen), mnum("2014-12"))
    act["first"] = first_k.map(mname)
    act["gap"] = act.k - prev                        # NaN for newcomers
    age = act.k - first_k                            # months since first month
    existing = age > exist_gap                       # first month < t - 12
    active_before = act.gap <= prior                 # a comment in t-6 .. t-1
    act["status"] = np.select([age == 0, ~existing, active_before], ["newcomer", "recent joiner", "stayer"],
                              "returner")
    return act


def composition(act, start=S.SERIES_START):
    """Monthly counts and shares of each label among active authors."""
    c = act[act.month >= start].pivot_table(index="month", columns="status", values="author",
                                            aggfunc="count", fill_value=0)
    c = c.reindex(columns=S.STATUSES, fill_value=0)
    c["active"] = c.sum(axis=1)
    for s in S.STATUSES:
        c["share_" + s] = c[s] / c.active
    return c


def lapse_sensitivity(panel, seen, act6, month_list, lapses=(3, 6, 12)):
    """Returner share of active authors in `month_list` for several lapse cut-offs."""
    out = {}
    for L in lapses:
        a = act6 if L == S.PRIOR else monthly_labels(panel, seen, prior=L)
        out[f"lapse {L}"] = composition(a).reindex(month_list)["share_returner"]
    return pd.DataFrame(out).rename_axis("month")


# --- Peak windows (Part I's definition) --------------------------------------------------
def window_split(act, start, window_len=S.WINDOW_LEN, prior=S.PRIOR, exist_gap=S.EXIST_GAP):
    """Everyone active in the window starting at `start`, labelled as in placebo.split_existing:
    newcomer (first month in the window), recent joiner (first month 1-12 months before the
    window), stayer / returner (existing users active / not active in the 6 months before it)."""
    s = mnum(start)
    w = act[act.k.between(s, s + window_len - 1)]
    first = w.groupby("author")["first"].first().map(mnum)
    before = set(act.loc[act.k.between(s - prior, s - 1), "author"])
    lab = pd.Series(np.select([first >= s, first >= s - exist_gap, first.index.isin(before)],
                              ["newcomer", "recent joiner", "stayer"], "returner"), index=first.index)
    return lab


def followup(act, lab, start, n_months=S.FOLLOW_MONTHS, window_len=S.WINDOW_LEN):
    """Share of each group active in each calendar month after the window (calendar-matched)."""
    end = mnum(start) + window_len - 1
    ms = [mname(k) for k in range(end + 1, min(end + n_months, act.k.max()) + 1)]
    a = act[act.month.isin(ms)][["author", "month"]]
    a = a.assign(g=a.author.map(lab)).dropna()
    n = lab.value_counts()
    t = a.groupby(["month", "g"]).author.nunique().unstack().div(n, axis=1).reindex(ms)
    return t


def window_tables(act, windows=S.WINDOWS):
    """Counts, follow-up shares and mean ratios to stayers for each peak window."""
    counts, follow, ratios = [], [], []
    for name, start in windows.items():
        lab = window_split(act, start)
        c = lab.value_counts().reindex(S.STATUSES, fill_value=0)
        old = c["stayer"] + c["returner"]
        counts.append(pd.DataFrame({"window": name, "start": start, "status": c.index, "authors": c.values,
                                    "share_of_existing": [np.nan, np.nan, c["returner"] / old, c["stayer"] / old]}))
        f = followup(act, lab, start)
        long = f.reset_index().melt(id_vars="month", var_name="status", value_name="active_share")
        follow.append(long.assign(window=name))
        for s in ["newcomer", "recent joiner", "returner"]:
            ratios.append({"window": name, "status": s, "mean_ratio_to_stayers": float((f[s] / f["stayer"]).mean()),
                           "months": len(f)})
    return pd.concat(counts, ignore_index=True), pd.concat(follow, ignore_index=True), pd.DataFrame(ratios)


def check_against_group(act, starts=None):
    """Compare window_split with the group's own placebo.split_existing on the same authors.

    Builds a cohorts.Activity from `act` (bots removed, pre-2015 authors at 2014-12) and returns
    one row per window with the number of authors whose label differs (should be 0).
    """
    from ..cohorts import Activity
    from ..placebo import split_existing
    starts = starts or list(S.WINDOWS.values())
    first = act.groupby("author")["first"].first()
    ids = pd.Index(first.index)
    active = {m: np.sort(ids.get_indexer(g.author.unique())) for m, g in act.groupby("month")}
    A = Activity(ids, first.to_numpy(), active)
    rows = []
    for start in starts:
        mine = window_split(act, start)
        old, stay, ret = split_existing(A, start)
        new = A.newcomers(months(start, shift(start, S.WINDOW_LEN - 1)))
        grp = pd.Series("recent joiner", index=A.ids[A.active_in(months(start, shift(start, S.WINDOW_LEN - 1)))])
        grp[A.ids[new]] = "newcomer"
        grp[A.ids[stay]] = "stayer"
        grp[A.ids[ret]] = "returner"
        rows.append({"window start": start, "authors": len(grp),
                     "labels differing from placebo.split_existing": int((mine.reindex(grp.index) != grp).sum())})
    return pd.DataFrame(rows)


# --- Step 5 existing users (Part III's split) -------------------------------------------
def step5_roles(groups, act, anchor=S.STEP5_ANCHOR, prior=S.PRIOR):
    """Step 5 roles as in Part III: existing users active in Dec 2017 are stayers if they
    commented in Jun-Nov 2017 and returners otherwise. Newcomer groups keep their names."""
    k = mnum(anchor)
    at = set(act.loc[act.k == k, "author"])
    before = set(act.loc[act.k.between(k - prior, k - 1), "author"])
    g = groups.copy()
    ex = g.group == "existing"
    g.loc[ex, "role"] = np.where(g.loc[ex, "author"].isin(before), "stayer", "returner")
    g.loc[ex & ~g.author.isin(at), "role"] = np.nan          # bots removed / not active at the anchor
    g.loc[g.group == "peak_new", "role"] = "peak newcomer"
    g.loc[g.group == "calm_new", "role"] = "calm newcomer"
    return g
