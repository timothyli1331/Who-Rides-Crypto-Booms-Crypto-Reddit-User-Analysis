"""Raw and calendar-matched retention, built on cohorts.Activity."""
import pandas as pd

from .config import HORIZONS
from .timeutil import shift


def retention(act, group, end_month, horizons=HORIZONS):
    """Share of `group` active exactly h months after `end_month`."""
    return {h: act.share(group, shift(end_month, h)) for h in horizons}


def retention_table(act, cohorts, horizons=HORIZONS):
    """cohorts: {label: (group ids, window end month)} -> DataFrame (rows = horizons)."""
    return pd.DataFrame({lab: retention(act, g, end, horizons) for lab, (g, end) in cohorts.items()}
                        ).rename_axis("months after window")


def calendar_matched(act, new, old, end_month=None, horizons=None, calendar=None):
    """Active share of newcomers vs existing users in the same calendar month, and their ratio.

    Give either `end_month` + `horizons` (months after the window) or an explicit `calendar` list.
    """
    if calendar is None:
        calendar = [shift(end_month, h) for h in horizons]
        keys = list(horizons)
    else:
        keys = list(calendar)
    rows = []
    for k, m in zip(keys, calendar):
        a, b = act.share(new, m), act.share(old, m)
        rows.append({"key": k, "month": m, "newcomers": a, "existing": b, "ratio": a / b})
    return pd.DataFrame(rows).set_index("key")


def bubble_vs_calm(act, bub_new, bub_old, bub_end, calm_new, calm_old, calm_end, horizons):
    """Calendar-matched ratios for a bubble and a calm cohort, and bubble ratio ÷ calm ratio."""
    all_h = list(range(1, max(horizons) + 1))
    cm_bub = calendar_matched(act, bub_new, bub_old, bub_end, all_h)
    cm_calm = calendar_matched(act, calm_new, calm_old, calm_end, all_h)
    summary = pd.DataFrame({"bubble month": cm_bub.month, "bubble ratio": cm_bub.ratio,
                            "calm month": cm_calm.month, "calm ratio": cm_calm.ratio})
    summary["bubble ÷ calm"] = summary["bubble ratio"] / summary["calm ratio"]
    return summary.loc[horizons], cm_bub, cm_calm
