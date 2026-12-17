"""Where newcomers come from and where leavers go, from Reddit-wide activity.

The unit is the user: each user's comments are normalised to shares, so a heavy commenter counts
no more than a light one, and a group that is simply less active does not look under-represented
everywhere. Topic clusters come from ``community_clusters.parquet`` via Part III's loader.
"""
import numpy as np
import pandas as pd

from . import settings as S


def load_clusters(path=S.CLUSTERS_FILE):
    """(sub -> cluster name without the crypto cluster, the full crypto set) via Part III."""
    from ..interests.segments import load_clusters as _load
    cl, names, crypto = _load(path)
    return cl["name"], crypto | {s.lower() for s in S.SUBS}


def to_clusters(hist, sub_to_cluster):
    """Replace each subreddit by its cluster name; unclustered subreddits drop out."""
    h = hist.assign(sub=hist["sub"].str.lower().map(sub_to_cluster)).dropna(subset=["sub"])
    keys = [c for c in ["author", "sub", "month", "base"] if c in h]
    return h.groupby(keys, as_index=False).n.sum()


# --- Average comment shares ---------------------------------------------------------------
def share_stats(hist, authors, weight=1.0):
    """Per-subreddit sums of w*share and w*share^2 and user counts, plus totals.
    Users with no activity in `hist` are not counted."""
    h = hist[hist.author.isin(set(authors))].groupby(["author", "sub"], as_index=False).n.sum()
    s = h.n / h.groupby("author").n.transform("sum")
    st = pd.DataFrame({"sub": h["sub"], "sw": s * weight, "s2w": s ** 2 * weight, "users": 1}).groupby("sub").sum()
    N = h.author.nunique()
    return st, {"W": N * weight, "W2": N * weight ** 2, "N": N}


def add_stats(a, b):
    if a is None:
        return b
    return a[0].add(b[0], fill_value=0), {k: a[1][k] + b[1][k] for k in a[1]}


def lift_from_stats(g, b, min_users=30):
    """lift = average share in g / average share in b, delta-method 95% CI (effective n for
    weighted baselines); excess_pp = difference in percentage points."""
    (sg, mg), (sb, mb) = g, b
    t = pd.DataFrame({"users_g": sg.users, "users_b": sb.users}).fillna(0)
    t = t[(t.users_g + t.users_b) >= min_users]
    est = {}
    for tag, st, m in [("g", sg, mg), ("b", sb, mb)]:
        mean = st.sw.reindex(t.index).fillna(0) / m["W"]
        var = (st.s2w.reindex(t.index).fillna(0) / m["W"] - mean ** 2).clip(lower=0)
        est[tag] = (mean, np.sqrt(var / (m["W"] ** 2 / m["W2"])))
    t["share_g"], t["share_b"] = est["g"][0], est["b"][0]
    t["lift"] = t.share_g / t.share_b
    se = np.sqrt((est["g"][1] / t.share_g) ** 2 + (est["b"][1] / t.share_b) ** 2)
    t["lo"], t["hi"] = t.lift * np.exp(-1.96 * se), t.lift * np.exp(1.96 * se)
    t["excess_pp"] = 100 * (t.share_g - t.share_b)
    t.attrs.update(N_g=mg["N"], N_b=mb["N"])
    return t.sort_values("lift", ascending=False)


def share_lift(hist_g, authors_g, hist_b, authors_b, min_users=30):
    return lift_from_stats(share_stats(hist_g, authors_g), share_stats(hist_b, authors_b), min_users)


def participation_lift(hist_g, authors_g, hist_b, authors_b, min_users=60):
    """Share of users who commented in each subreddit at least once, group vs base (add-half)."""
    def part(h, a):
        h = h[h.author.isin(set(a))]
        return h.groupby("sub").author.nunique(), h.author.nunique()
    ug, Ng = part(hist_g, authors_g)
    ub, Nb = part(hist_b, authors_b)
    t = pd.DataFrame({"users_g": ug, "users_b": ub}).fillna(0)
    t = t[(t.users_g + t.users_b) >= min_users]
    xg, xb = t.users_g + 0.5, t.users_b + 0.5
    t["p_g"], t["p_b"] = xg / (Ng + 1), xb / (Nb + 1)
    t["lift"] = t.p_g / t.p_b
    se = np.sqrt(1 / xg - 1 / (Ng + 1) + 1 / xb - 1 / (Nb + 1))
    t["lo"], t["hi"] = np.exp(np.log(t.lift) - 1.96 * se), np.exp(np.log(t.lift) + 1.96 * se)
    t.attrs.update(N_g=Ng, N_b=Nb)
    return t.sort_values("lift", ascending=False)


# --- Leavers -------------------------------------------------------------------------------
CATEGORIES = ["stayed in tracked crypto", "left: other crypto subs only", "left: back to old communities",
              "left: mostly new communities", "left: silent on Reddit"]


def destinations(pre, post, crypto_post, authors, crypto, focus=("wallstreetbets",), old_share=S.OLD_SHARE):
    """Where each author is in a later window. Categories (exclusive): stayed in the tracked
    subreddits; left -> other crypto subreddits only; left -> silent; left -> at least `old_share`
    of later non-crypto comments in subreddits used before entry; left -> mostly new subreddits."""
    tracked = {s.lower() for s in S.SUBS}
    extra = {s.lower() for s in crypto} - tracked
    pre = pre.assign(sub=pre["sub"].str.lower())
    post = post.assign(sub=post["sub"].str.lower())
    post = post[post.author.isin(set(authors))]
    pre_subs = pre[~pre["sub"].isin(tracked | extra)].groupby("author")["sub"].agg(set)
    nonc = post[~post["sub"].isin(tracked | extra)]
    old = nonc[np.array([s in pre_subs.get(a, set()) for a, s in zip(nonc.author, nonc["sub"])], dtype=bool)]
    r = pd.DataFrame(index=pd.Index(list(authors), name="author"))
    r["stayed"] = r.index.isin(set(crypto_post))
    r["post_total"] = post.groupby("author").n.sum().reindex(r.index).fillna(0)
    r["post_noncrypto"] = nonc.groupby("author").n.sum().reindex(r.index).fillna(0)
    r["post_other_crypto"] = post[post["sub"].isin(extra)].groupby("author").n.sum().reindex(r.index).fillna(0)
    r["old_share"] = (old.groupby("author").n.sum().reindex(r.index).fillna(0) / r.post_noncrypto
                      ).where(r.post_noncrypto > 0)
    r["had_pre"] = r.index.isin(pre_subs.index)
    for f in focus:
        r["in_" + f] = r.index.isin(set(post.loc[post["sub"] == f, "author"]))
    r["category"] = np.select([r.stayed, (r.post_other_crypto > 0) & (r.post_noncrypto == 0), r.post_total == 0,
                               r.old_share >= old_share], [CATEGORIES[0], CATEGORIES[1], CATEGORIES[4], CATEGORIES[2]],
                              CATEGORIES[3])
    return r
