"""Social profiles from community scores, and the Step 5 role comparison."""
import pandas as pd
from scipy import stats

from ..social import cohen_d
from . import settings as S

ROLE_ORDER = ["peak newcomer", "returner", "stayer", "calm newcomer"]


def profile(hist, z, exclude=(), min_comments=1, by=("author", "month"), dims=S.DIMS):
    """Comment-weighted mean community z-score per author (and month). `z` comes from
    social.load_scores(); subreddits in `exclude` are dropped first."""
    ex = {s.lower() for s in exclude}
    h = hist.assign(sub=hist["sub"].str.lower())
    h = h[~h["sub"].isin(ex)].join(z[list(dims)], on="sub", how="inner")
    w = h[list(dims)].multiply(h.n, axis=0)
    w[list(by)] = h[list(by)]
    w["n"] = h.n
    g = w.groupby(list(by)).sum()
    out = g[list(dims)].div(g.n, axis=0)
    out["n_scored"] = g.n
    return out[out.n_scored >= min_comments]


def role_profiles(user, roles, dims=S.DIMS):
    """Mean, SE and n of each Step 5 role on each dimension, and pairwise effect sizes."""
    u = user.merge(roles[["author", "group", "role"]], on=["author", "group"]).dropna(subset=["role"])
    means = (u.groupby("role")[list(dims)].agg(["mean", "sem", "size"]).stack(level=0, future_stack=True)
             .rename_axis(["role", "dimension"]).reset_index().rename(columns={"size": "n"}))
    rows = []
    pairs = [("returner", "stayer"), ("returner", "peak newcomer"), ("peak newcomer", "stayer")]
    for k in dims:
        g = {r: u.loc[u.role == r, k] for r in ROLE_ORDER}
        row = {"dimension": k}
        for a, b in pairs:
            row[f"d({a} − {b})"] = cohen_d(g[a], g[b])
            row[f"p({a} − {b})"] = stats.ttest_ind(g[a], g[b], equal_var=False).pvalue
        rows.append(row)
    return means, pd.DataFrame(rows)
