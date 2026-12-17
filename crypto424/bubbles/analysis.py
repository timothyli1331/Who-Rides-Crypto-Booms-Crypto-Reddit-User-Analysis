"""Recompute every Part IV table from the group's Drive inputs (about 5 minutes, ~4 GB RAM).

Inputs in ``OUT`` (crypto_feas): authors/YYYY-MM.parquet, seen.pkl, step5_groups.parquet,
step5_hist.parquet, step5_user_scores.parquet, community_clusters.parquet; and scores.csv in
``SOCIAL_DIM_DIR``. ``run()`` returns the same tables as ``saved.load()``.
"""
import os
import pickle

import numpy as np
import pandas as pd

from ..social import load_scores
from . import decompose as D
from . import entry as E
from . import labels as L
from . import origins as O
from . import profiles as P
from . import settings as S

LAPSE_MONTHS = ["2017-12", "2018-01", "2021-05", "2021-11", "2022-01"]


def inputs(out=S.OUT, social_dir=S.SOCIAL_DIM_DIR):
    """Load everything once; returns a dict (panel, act, seen, groups, hist, user, z, clusters, crypto)."""
    panel, info = L.load_panel(f"{out}/authors")
    seen = pickle.load(open(f"{out}/seen.pkl", "rb"))
    act = L.monthly_labels(panel, seen)
    hist = pd.read_parquet(f"{out}/step5_hist.parquet")
    hist["month"] = hist.month.str.replace("/", "-")
    groups = pd.read_parquet(f"{out}/step5_groups.parquet")
    check_step5(groups, hist)
    sub_to_cluster, crypto = O.load_clusters(f"{out}/community_clusters.parquet")
    return {"panel": panel, "info": info, "seen": seen, "act": act,
            "groups": groups, "hist": hist,
            "user": pd.read_parquet(f"{out}/step5_user_scores.parquet"),
            "z": load_scores(social_dir), "sub_to_cluster": sub_to_cluster, "crypto": crypto}


def check_step5(groups, hist, min_share=0.5):
    """step5_hist must hold the histories of the users in step5_groups (same Step 5 run).
    Each sample's pre-entry coverage was 30-60%; a re-drawn sample without re-fetched histories
    drops to a few percent."""
    have = set(hist.author)
    cov = groups.groupby("group").author.apply(lambda a: a.isin(have).mean())
    if (cov < min_share * cov.max()).any() or cov.min() < 0.2:
        raise ValueError("step5_groups.parquet does not match step5_hist.parquet (share of each group with "
                         "a history: " + ", ".join(f"{g} {v:.0%}" for g, v in cov.items()) +
                         "). Restore both files from the same Step 5 run.")
    return cov


def run(out=S.OUT, social_dir=S.SOCIAL_DIM_DIR, save_dir=S.SAVE_DIR, verbose=True, data=None):
    X = data or inputs(out, social_dir)
    act, panel = X["act"], X["panel"]
    T = {"run_info": pd.DataFrame([X["info"]])}
    say = print if verbose else (lambda *a: None)

    # 1. Composition
    T["composition"] = L.composition(act).reset_index()
    T["lapse_sensitivity"] = L.lapse_sensitivity(panel, X["seen"], act, LAPSE_MONTHS).reset_index()
    say("composition done")

    # 2. Peak windows, follow-up, and the check against the group's code
    T["window_counts"], T["window_followup"], T["window_ratios"] = L.window_tables(act)
    T["group_check"] = L.check_against_group(act)
    roles = L.step5_roles(X["groups"], act)
    T["step5_roles"] = roles.groupby(["group", "role"], dropna=False).size().rename("users").reset_index()
    T["role_profiles"], T["role_tests"] = P.role_profiles(X["user"], roles)
    say("windows and roles done")

    # 3. Entry point
    e = E.add_retention(E.entry_points(panel, act), act)
    T["entry_counts"], T["entry_retention_raw"] = E.era_tables(e)
    T["entry_gaps"] = E.retention_gaps(e)
    T["entry_profile_gap"], T["entry_profile_means"] = E.profile_gap(X["user"], e)
    say("entry point done")

    # 4. Where newcomers come from (Step 5 sample; baseline = existing users in the same months)
    G = lambda g: X["groups"].loc[X["groups"].group == g, "author"]
    hist, crypto = X["hist"], X["crypto"]
    hnc = hist[~hist["sub"].str.lower().isin(crypto)]
    hcl = O.to_clusters(hnc, X["sub_to_cluster"])
    W = S.ORIGIN_WINDOWS
    comps = {"2017 peak newcomers vs existing users": ("peak_new", "existing"),
             "2016 calm newcomers vs existing users": ("calm_new", "existing")}
    cl_tabs, sub_tabs, n_rows = [], [], []
    for name, (g, b) in comps.items():
        wg, wb = W[g], W[g]          # base measured in the group's own window
        t = O.share_lift(hcl[hcl.month.between(*wg)], G(g), hcl[hcl.month.between(*wb)], G(b), S.MIN_USERS_CLUSTER)
        cl_tabs.append(t.rename_axis("cluster").reset_index().assign(comparison=name))
        s = O.participation_lift(hnc[hnc.month.between(*wg)], G(g), hnc[hnc.month.between(*wb)], G(b),
                                 S.MIN_USERS_CLUSTER if g == "calm_new" else S.MIN_USERS_SUB)
        sub_tabs.append(s.rename_axis("sub").reset_index().assign(comparison=name))
        n_rows.append({"comparison": name, "users_group": t.attrs["N_g"], "users_base": t.attrs["N_b"]})
    T["origins_clusters"], T["origins_subs"] = pd.concat(cl_tabs, ignore_index=True), pd.concat(sub_tabs, ignore_index=True)
    T["origins_n"] = pd.DataFrame(n_rows)
    other = hist[hist["sub"].str.lower().isin(crypto - {s.lower() for s in S.SUBS})]
    rows = []
    for g, win in W.items():
        on = hist[hist.month.between(*win) & hist.author.isin(G(g))].author.nunique()
        k = other[other.month.between(*win) & other.author.isin(G(g))].author.nunique()
        rows.append({"group": g, "window": f"{win[0]} to {win[1]}", "reddit_active": on, "used_other_crypto": k,
                     "share": k / on})
    T["prior_other_crypto"] = pd.DataFrame(rows)
    say("origins done")

    # 5. Where leavers go (2016 calm cohort)
    calm = G("calm_new")
    pre, post = hist[hist.month.between(*S.DEST_PRE)], hist[hist.month.between(*S.DEST_POST)]
    crypto_post = set(act.loc[act.month.between(*S.DEST_POST), "author"])
    dest = O.destinations(pre, post, crypto_post, calm, crypto, focus=("wallstreetbets",))
    tab = pd.crosstab(dest.category, dest.had_pre, normalize="columns").reindex(O.CATEGORIES)
    tab.columns = ["not active before entry" if not c else "active on Reddit before entry" for c in tab.columns]
    tab["all"] = dest.category.value_counts(normalize=True).reindex(O.CATEGORIES)
    T["destinations"] = tab.rename_axis("category").reset_index()
    both = dest[dest.had_pre & (dest.post_noncrypto > 0)]
    T["destinations_summary"] = pd.DataFrame([
        {"measure": "users", "leavers": int((~dest.stayed).sum()), "stayers": int(dest.stayed.sum())},
        {"measure": "users active on Reddit before entry", "leavers": int((~dest.stayed & dest.had_pre).sum()),
         "stayers": int((dest.stayed & dest.had_pre).sum())},
        {"measure": "median share of later non-crypto comments in pre-entry communities",
         "leavers": both.loc[~both.stayed, "old_share"].median(), "stayers": both.loc[both.stayed, "old_share"].median()},
        {"measure": "share on r/wallstreetbets", "leavers": dest.loc[~dest.stayed, "in_wallstreetbets"].mean(),
         "stayers": dest.loc[dest.stayed, "in_wallstreetbets"].mean()}])
    say("destinations done")

    # 6. Decomposition with the within-crypto proxy profile
    prof = P.profile(panel, X["z"], exclude=(), min_comments=1)
    dec = D.decompose(prof, act[act.month >= S.SERIES_START])
    T["decomposition_monthly"] = dec
    T["decomposition_periods"] = D.period_totals(dec)
    say("decomposition done")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for k, v in T.items():
            v.to_csv(f"{save_dir}/{k}.csv", index=False)
        say("tables written to", save_dir)
    return T, X


def compare(a, b, atol=1e-9):
    """Largest absolute difference between two sets of tables (numeric columns, matched rows)."""
    rows = []
    for k in sorted(set(a) & set(b)):
        if k.startswith("_"):
            continue
        x, y = a[k].reset_index(drop=True), b[k].reset_index(drop=True)
        num = [c for c in x.columns if c in y.columns and pd.api.types.is_numeric_dtype(x[c])]
        diff = float(np.nanmax(np.abs(x[num].to_numpy(float) - y[num].to_numpy(float)))) if num and len(x) == len(y) else np.nan
        rows.append({"table": k, "rows": len(x), "same_rows": len(x) == len(y), "max_abs_diff": diff,
                     "match": len(x) == len(y) and (np.isnan(diff) or diff <= atol)})
    return pd.DataFrame(rows)
