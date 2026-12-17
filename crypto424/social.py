"""Waller & Anderson social dimensions: load scores, sample users, score them, compare groups."""
import csv

import numpy as np
import pandas as pd
from scipy import stats

from .config import (AUTH, CALM16, DIMS, EXIST17_BEFORE, MIN_SCORED_COMMENTS, OUT, PEAK17,
                     SKEPTIC, SOCIAL_DIM_DIR, STEP5_N, STEP5_WINDOWS, SUBS_OTHER)

GROUP_ORDER = ["peak_new", "calm_new", "existing"]


# --- Social-dimensions dataset (github.com/CSSLab/social-dimensions) -------------------
def load_scores(path=SOCIAL_DIM_DIR):
    """Subreddit z-scores (rebuilt in case of restart): scores z-scored across all communities,
    indexed by lowercase subreddit."""
    scores = pd.read_csv(f"{path}/scores.csv").set_index("community")
    z = (scores - scores.mean()) / scores.std()
    z.index = z.index.str.lower()
    return z


def load_dataset(path=SOCIAL_DIM_DIR):
    """Raw scores, the 150-d embedding (rows = communities) and the seed-pair definitions."""
    import yaml
    # 1. Community scores: one row per subreddit, z-scores per dimension
    scores = pd.read_csv(f"{path}/scores.csv").set_index("community")
    # 2. Embedding: TensorBoard-projector format.
    #    The metadata HAS a header row; the vectors file has NO header.
    #    Row i of the vectors corresponds to row i of the metadata.
    # TensorBoard-projector format: metadata has a header row, vectors don't; rows line up.
    meta = pd.read_csv(f"{path}/embedding-metadata.tsv", sep="\t", quoting=csv.QUOTE_NONE)
    vecs = pd.read_csv(f"{path}/embedding-vectors.tsv", sep="\t", header=None).to_numpy(np.float32)
    assert len(meta) == len(vecs), (len(meta), len(vecs))
    emb = pd.DataFrame(vecs, index=meta["community"])
    # 3. Seed pairs used to build each axis
    with open(f"{path}/social_dimensions.yaml") as f:
        dims = yaml.safe_load(f.read().replace("\t", "  "))["dimensions"]
    return scores, emb, dims


# --- Sampling the three groups ---------------------------------------------------------
def sample_groups(first, n=STEP5_N, seed=0, auth_dir=AUTH, peak=PEAK17, calm=CALM16,
                  exist_before=EXIST17_BEFORE, exist_month="2017-12", out=OUT):
    """Sample n from each of the three groups: peak newcomers, calm newcomers,
    and existing users at the peak (active in `exist_month`)."""
    p = first[first.isin(peak)].sample(n, random_state=seed).index
    c = first[first.isin(calm)].sample(n, random_state=seed).index
    active = set(pd.read_parquet(f"{auth_dir}/{exist_month}.parquet").author)
    old = first[first < exist_before].index.intersection(list(active))
    e = pd.Index(old).to_series().sample(n, random_state=seed).index
    groups = pd.concat([pd.DataFrame({"author": p, "group": "peak_new"}),
                        pd.DataFrame({"author": c, "group": "calm_new"}),
                        pd.DataFrame({"author": e, "group": "existing"})])
    if out:
        groups.to_parquet(f"{out}/step5_groups.parquet")           # keep a copy on Drive
    return groups


def pre_entry(hist, groups, windows=STEP5_WINDOWS):
    """Keep each group's own pre-entry window only."""
    h = hist.merge(groups, on="author")
    return h[[m in windows[g] for m, g in zip(h.month, h.group)]]


# --- Scoring ---------------------------------------------------------------------------
def score_users(h, exclude, z, dims=DIMS, min_comments=MIN_SCORED_COMMENTS):
    """Drop crypto subs (`exclude`), keep scored subs, then comment-weighted average per user,
    keeping users with at least `min_comments` scored comments."""
    d = h[~h["sub"].isin(exclude)].join(z[dims], on="sub", how="inner")
    for k in dims:
        d[k + "_w"] = d[k] * d.n
    agg = d.groupby(["group", "author"]).agg(n=("n", "sum"), **{k + "_w": (k + "_w", "sum") for k in dims})
    for k in dims:
        agg[k] = agg[k + "_w"] / agg.n
    return agg[agg.n >= min_comments][dims + ["n"]].reset_index()


def coverage(user, groups):
    cov = pd.DataFrame({"scored": user.groupby("group").size(), "sampled": groups.groupby("group").size()})
    cov["coverage"] = cov.scored / cov.sampled
    return cov


def cohen_d(x, y):
    return (x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2)


def compare_groups(user, dims=DIMS):
    """Comparison table: means ± SE per group, Cohen's d and Welch p for peak vs calm and peak vs existing."""
    rows = []
    for k in dims:
        a, c, e = (user.loc[user.group == g, k] for g in GROUP_ORDER)
        rows.append({"dim": k,
                     "peak_new": f"{a.mean():+.3f} ± {a.sem():.3f}",
                     "calm_new": f"{c.mean():+.3f} ± {c.sem():.3f}",
                     "existing": f"{e.mean():+.3f} ± {e.sem():.3f}",
                     "d(peak−calm)": round(cohen_d(a, c), 2),
                     "p(peak−calm)": f"{stats.ttest_ind(a, c, equal_var=False).pvalue:.1e}",
                     "d(peak−exist)": round(cohen_d(a, e), 2),
                     "p(peak−exist)": f"{stats.ttest_ind(a, e, equal_var=False).pvalue:.1e}"})
    return pd.DataFrame(rows)


def exclusion_robustness(h, z, exclusions, dims=DIMS):
    """Group means and counts under different crypto-exclusion lists, e.g.
    {"exclude 10 tracked": SUBS, "exclude all 124": SUBS_ALL}."""
    rob = []
    for label, excl in exclusions.items():
        u = score_users(h, excl, z, dims)
        m = u.groupby("group")[dims].mean()
        m["scored"] = u.groupby("group").size()
        m["exclusion"] = label
        rob.append(m.reset_index())
    return pd.concat(rob).set_index(["exclusion", "group"]).round(3)


# --- Prior activity in other crypto subs -----------------------------------------------
def prior_crypto_activity(h, groups, other=SUBS_OTHER, skeptic=SKEPTIC):
    """How many sampled 'newcomers' were already active in the 114 other crypto subs."""
    n = groups.groupby("group").size()
    other_all = h[h["sub"].isin(other)].groupby("group").author.nunique()
    other_nosk = h[h["sub"].isin(set(other) - set(skeptic))].groupby("group").author.nunique()
    prior = pd.DataFrame({"sampled": n,
                          "active in other crypto subs": other_all.reindex(n.index, fill_value=0),
                          "excl. r/Buttcoin": other_nosk.reindex(n.index, fill_value=0)})
    prior["share"] = prior["active in other crypto subs"] / prior.sampled
    prior["share excl. Buttcoin"] = prior["excl. r/Buttcoin"] / prior.sampled
    return prior


def top_other_crypto(h, group="peak_new", other=SUBS_OTHER, k=10):
    return (h[(h.group == group) & h["sub"].isin(other)]
            .groupby("sub").agg(users=("author", "nunique"), comments=("n", "sum"))
            .sort_values("users", ascending=False).head(k))


# --- Embedding coverage in later years -------------------------------------------------
def scored_share(counts, z, exclude):
    """Share of comments outside `exclude` that fall in scored communities."""
    d = counts[~counts["sub"].isin(exclude)].copy()          # outside crypto, as in the scoring
    d["scored"] = d["sub"].isin(z.index)
    return d, d.loc[d.scored, "n"].sum() / d.n.sum()


def unscored_tail(d, ks=(10, 50, 200, 1000)):
    """How much coverage would rise if the top-k unscored communities were scored."""
    unscored = d[~d.scored].sort_values("n", ascending=False)
    cum = unscored.n.cumsum() / unscored.n.sum()
    base, total = d.loc[d.scored, "n"].sum(), d.n.sum()
    rows = [{"top k unscored": k, "share of unscored comments": cum.iloc[k - 1],
             "coverage if scored": (base + unscored.n.iloc[:k].sum()) / total} for k in ks]
    return pd.DataFrame(rows), unscored
