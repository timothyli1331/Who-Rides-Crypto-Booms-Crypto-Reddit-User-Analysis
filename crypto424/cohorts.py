"""First month per author, and an integer-indexed monthly activity table."""
import glob
import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AUTH, FIRST_MONTH, LAST_MONTH, OUT
from .timeutil import months


# --- First month per author ------------------------------------------------------------
def load_seen(out=OUT):
    """2010–2014 authors from the first run (active in the tracked subs before the author files)."""
    return pickle.load(open(f"{out}/seen.pkl", "rb"))


def first_month_2015_2018(out=OUT, auth_dir=AUTH, last="2018-12"):
    """First month for authors new in 2015-2018, plus a monthly summary table (first analysis).

    Pre-2015 authors are excluded from the returned Series, as in the original analysis.
    """
    seen = load_seen(out)
    first, rows = {}, []
    for f in sorted(glob.glob(f"{auth_dir}/*.parquet")):
        tag = os.path.basename(f)[:7]
        if tag > last:
            break
        d = pd.read_parquet(f)
        a = set(d.author)
        new = a - seen
        seen |= a
        first.update({u: tag for u in new})
        rows.append({"month": tag, "comments": d.n.sum(), "authors": len(a), "new_authors": len(new)})
    ts = pd.DataFrame(rows)
    ts["new_share"] = ts.new_authors / ts.authors
    first = pd.Series(first, name="first_month")
    first.to_frame().to_parquet(f"{out}/first_month_2015_2018.parquet")
    return first, ts


def early_first_months(out=OUT):
    """Exact first months for 2010-2014 authors from the new_YYYY-MM.parquet files."""
    files = sorted(glob.glob(f"{out}/early_2010_2014/new_*.parquet") + glob.glob(f"{out}/new_*.parquet"))
    early = {}
    for f in files:
        tag = os.path.basename(f)[4:11]
        for a in pd.read_parquet(f).author:
            if a not in early or tag < early[a]:
                early[a] = tag
    print(f"{len(files)} early newcomer files, {len(early):,} authors with exact pre-2015 first month")
    return early


def first_month_all(out=OUT, auth_dir=AUTH, last=LAST_MONTH, rebuild=False):
    """First month for every author, 2010-2022. Pre-2015 authors without an exact month get '2014-12'.

    Loads first_month_all.parquet if it exists (unless rebuild=True). Returns (Series, monthly table or None).
    """
    path = f"{out}/first_month_all.parquet"
    if os.path.exists(path) and not rebuild:
        print("loaded", path)
        return pd.read_parquet(path)["first_month"], None
    seen = load_seen(out)
    early = early_first_months(out)
    first_map = {a: early.get(a, "2014-12") for a in seen}          # everyone seen before the author files;
                                                                    # pre-2015 users without exact month get 2014-12
    rows = []
    for f in sorted(glob.glob(f"{auth_dir}/*.parquet")):
        tag = os.path.basename(f)[:7]
        if tag > last:
            break
        d = pd.read_parquet(f, columns=["author", "n"])
        new = set(d.author) - seen
        seen |= new
        first_map.update({a: tag for a in new})
        rows.append({"month": tag, "authors": d.author.nunique(), "new_authors": len(new),
                     "comments": int(d.n.sum())})
    first = pd.Series(first_map, name="first_month").sort_index()
    ts = pd.DataFrame(rows)
    ts["new_share"] = ts.new_authors / ts.authors
    first.to_frame().to_parquet(path)
    print(f"{len(first):,} authors with a first month | months {first.min()} → {first.max()}")
    return first, ts


# --- Activity index --------------------------------------------------------------------
@dataclass
class Activity:
    """Authors as integer ids, their first month, and who was active in each month."""
    ids: pd.Index                  # id -> author name
    first: np.ndarray              # id -> first month ('YYYY-MM')
    active: dict                   # month -> sorted array of active ids

    # groups of ids
    def newcomers(self, window):
        """Authors whose first comment falls in any month of `window`."""
        return np.flatnonzero(np.isin(self.first, list(window)))

    def active_in(self, window):
        arrs = [self.active[m] for m in window if m in self.active]
        return np.unique(np.concatenate(arrs)) if arrs else np.array([], dtype=int)

    def existing(self, before, window):
        """First comment before `before` and active in any month of `window`."""
        return np.intersect1d(np.flatnonzero(self.first < before), self.active_in(window),
                              assume_unique=True)

    def share(self, group, month):
        """Share of `group` active in `month`."""
        if len(group) == 0 or month not in self.active:
            return np.nan
        return np.isin(group, self.active[month], assume_unique=True).mean()

    def names(self, group):
        return set(self.ids[group])


def load_activity(first, auth_dir=AUTH, start=FIRST_MONTH, end=LAST_MONTH):
    """Build the activity index for the authors in `first` over start..end."""
    ids = pd.Index(first.index)                               # author -> integer id
    active = {}                                               # month -> sorted unique author ids (fast lookups)
    for m in months(start, end):
        a = pd.read_parquet(f"{auth_dir}/{m}.parquet", columns=["author"]).author.unique()
        i = ids.get_indexer(a)
        active[m] = np.sort(i[i >= 0])
    print(f"{len(ids):,} authors, {len(active)} months of activity")
    return Activity(ids, first.to_numpy(), active)
