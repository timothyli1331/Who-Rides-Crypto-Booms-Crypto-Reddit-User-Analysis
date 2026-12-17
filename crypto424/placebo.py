"""Placebo windows: is a bubble window's retention unusual compared with every ordinary window?"""
import numpy as np
import pandas as pd

from .config import (EXIST_GAP, FIRST_MONTH, HORIZONS, LAST_MONTH, MIN_COHORT, PRIOR, TEST_WINDOWS,
                     WINDOW_LEN)
from .timeutil import BUBBLE_MONTHS, months, shift


def _window(start):
    w = months(start, shift(start, WINDOW_LEN - 1))
    return w, w[-1]


def _follow_in_bubble(end, horizons):
    return bool(set(months(shift(end, 1), shift(end, max(horizons)))) & BUBBLE_MONTHS)


# --- Newcomers vs all existing users ---------------------------------------------------
def window_stats(act, start, horizons=HORIZONS, last=LAST_MONTH):
    """Calendar-matched newcomer/existing ratios for the window starting at `start`."""
    w, end = _window(start)
    new = act.newcomers(w)
    old = act.existing(shift(start, -EXIST_GAP), w)
    row = {"start": start, "end": end, "n_new": len(new), "n_existing": len(old)}
    for h in horizons:
        m = shift(end, h)
        if m > last or len(new) == 0 or len(old) == 0:
            row[f"new_{h}"] = row[f"old_{h}"] = row[f"ratio_{h}"] = np.nan
            continue
        a, b = act.share(new, m), act.share(old, m)
        row.update({f"new_{h}": a, f"old_{h}": b, f"ratio_{h}": a / b})
    row["window_in_bubble"] = bool(set(w) & BUBBLE_MONTHS)
    row["followup_in_bubble"] = _follow_in_bubble(end, horizons)
    return row


def placebo_table(act, horizons=HORIZONS, first=FIRST_MONTH, last=LAST_MONTH, min_cohort=MIN_COHORT):
    """window_stats for every window, with loose (window avoids bubbles) and strict
    (window and follow-up avoid bubbles) placebo pools."""
    starts = months(shift(first, EXIST_GAP), shift(last, -(WINDOW_LEN - 1) - 1))
    pw = pd.DataFrame([window_stats(act, s, horizons, last) for s in starts])
    big = (pw.n_new >= min_cohort) & (pw.n_existing >= min_cohort)
    pw["pool_loose"] = big & ~pw.window_in_bubble
    pw["pool_strict"] = big & ~pw.window_in_bubble & ~pw.followup_in_bubble
    print(f"{len(pw)} windows | loose pool: {pw.pool_loose.sum()} | strict pool: {pw.pool_strict.sum()}")
    return pw


def empirical_p(x, ref):
    """One-sided: share of placebo windows with a ratio at least as low (with +1 smoothing)."""
    return (1 + (ref <= x).sum()) / (1 + len(ref))


def test_windows(pw, tests=TEST_WINDOWS, horizons=HORIZONS, pools=("pool_strict", "pool_loose")):
    """Test ratio vs placebo distribution: median, 5th pct, empirical p, z."""
    rows = []
    for label, start in tests.items():
        t = pw.set_index("start").loc[start]
        for pool in pools:
            ref = pw[pw[pool]]
            for h in horizons:
                x, r = t[f"ratio_{h}"], ref[f"ratio_{h}"].dropna()
                if np.isnan(x) or len(r) == 0:
                    continue
                rows.append({"test window": label, "pool": pool.replace("pool_", ""), "h": h,
                             "test ratio": x, "placebo median": r.median(),
                             "placebo 5th pct": r.quantile(0.05), "n placebo": len(r),
                             "p (ratio this low)": empirical_p(x, r),
                             "z": (x - r.mean()) / r.std()})
    return pd.DataFrame(rows)


def nonoverlapping_p(pw, tests=TEST_WINDOWS, horizons=HORIZONS):
    """Robustness: strict pool restricted to non-overlapping windows (every WINDOW_LEN-th start)."""
    pw_no = pw.iloc[::WINDOW_LEN]
    out = {}
    for label, start in tests.items():
        t = pw.set_index("start").loc[start]
        ref = pw_no[pw_no.pool_strict & (pw_no.start != start)]
        out[label] = {h: round(empirical_p(t[f"ratio_{h}"], ref[f"ratio_{h}"].dropna()), 3)
                      for h in horizons if not np.isnan(t[f"ratio_{h}"])}
        print(label, "| non-overlapping strict pool p-values:", out[label], f"(n={len(ref)})")
    return out


# --- Stayers vs returners --------------------------------------------------------------
def split_existing(act, start, prior=PRIOR):
    """Existing users of the window split into stayers (active in the `prior` months before
    the window) and returners (inactive then)."""
    w, _ = _window(start)
    old = act.existing(shift(start, -EXIST_GAP), w)
    before = act.active_in(months(shift(start, -prior), shift(start, -1)))
    inside = np.isin(old, before)
    return old, old[inside], old[~inside]


def window_split(act, start, horizons=HORIZONS, last=LAST_MONTH, prior=PRIOR):
    """Retention of newcomers, stayers and returners for one window."""
    w, end = _window(start)
    old, stay, ret = split_existing(act, start, prior)
    new = act.newcomers(w)
    rows = []
    for h in horizons:
        m = shift(end, h)
        if m > last:
            continue
        sh = lambda g: act.share(g, m)
        rows.append({"h": h, "newcomers": sh(new), "stayers": sh(stay), "returners": sh(ret),
                     "ratio vs all existing": sh(new) / sh(old), "ratio vs stayers": sh(new) / sh(stay),
                     "share returners": len(ret) / len(old)})
    return pd.DataFrame(rows).set_index("h").round(3)


def window_stats3(act, start, horizons=HORIZONS, last=LAST_MONTH, prior=PRIOR, min_cohort=MIN_COHORT):
    """Newcomers ÷ stayers and returners ÷ stayers for one window, plus the returner share."""
    w, end = _window(start)
    old, stay, ret = split_existing(act, start, prior)
    new = act.newcomers(w)
    row = {"start": start, "n_new": len(new), "n_stay": len(stay), "n_ret": len(ret),
           "share_returners": len(ret) / max(len(old), 1)}
    for h in horizons:
        m = shift(end, h)
        if m > last or min(len(new), len(stay), len(ret)) == 0:
            row[f"new_vs_stay_{h}"] = row[f"ret_vs_stay_{h}"] = np.nan
            continue
        s = act.share(stay, m)
        row[f"new_vs_stay_{h}"] = act.share(new, m) / s
        row[f"ret_vs_stay_{h}"] = act.share(ret, m) / s
    row["strict"] = (not (set(w) & BUBBLE_MONTHS) and not _follow_in_bubble(end, horizons)
                     and len(new) >= min_cohort and len(stay) >= min_cohort)
    return row


def placebo_table3(act, horizons=HORIZONS, first=FIRST_MONTH, last=LAST_MONTH, prior=PRIOR):
    starts = months(shift(first, max(EXIST_GAP, prior)), shift(last, -WINDOW_LEN))
    return pd.DataFrame([window_stats3(act, s, horizons, last, prior) for s in starts])


def rank_test(p3, stat, start, horizons=HORIZONS):
    """Test window vs strict pool: value, median, rank (1 = lowest), z."""
    t, ref = p3.set_index("start").loc[start], p3[p3.strict]
    rows = []
    for h in horizons:
        col = f"{stat}_{h}" if h is not None else stat
        x, r = t.get(col, np.nan), ref[col].dropna()
        if np.isnan(x):
            continue
        rows.append({"stat": stat, "h": h, "value": x, "placebo median": r.median(),
                     "rank": int((r < x).sum()) + 1, "of": len(r) + 1,
                     "z": (x - r.mean()) / r.std()})
    return rows


def test_three_groups(p3, tests=TEST_WINDOWS, horizons=HORIZONS):
    """new_vs_stay, ret_vs_stay and share_returners for every test window, as one table."""
    rows = []
    for label, start in tests.items():
        for stat in ("new_vs_stay", "ret_vs_stay"):
            rows += [{"test window": label, **r} for r in rank_test(p3, stat, start, horizons)]
        rows += [{"test window": label, **r} for r in rank_test(p3, "share_returners", start, [None])]
    return pd.DataFrame(rows)
