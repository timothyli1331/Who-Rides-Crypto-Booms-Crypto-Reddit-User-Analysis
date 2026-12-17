"""Entry point: the tracked subreddit each newcomer entered through, and how long they stayed."""
import numpy as np
import pandas as pd

from . import settings as S
from .labels import mname, mnum


def entry_points(panel, act, start=S.ENTRY_START):
    """Entry subreddit = the tracked subreddit with most comments in the newcomer's first month
    (ties alphabetical); n_subs = tracked subreddits used that month."""
    new = act.loc[(act.status == "newcomer") & (act.month >= start), ["author", "month"]]
    d = panel.merge(new, on=["author", "month"]).sort_values(["author", "n", "sub"], ascending=[True, False, True])
    e = d.groupby("author").agg(entry_sub=("sub", "first"), n_subs=("sub", "nunique"),
                                first_comments=("n", "sum"), month=("month", "first")).reset_index()
    return e


def add_retention(e, act, horizons=S.ENTRY_HORIZONS):
    """active h months after the entry month (any tracked subreddit); NaN when not yet observed."""
    ak = set(zip(act.author, act.k))
    last = act.k.max()
    k = e.month.map(mnum)
    for h in horizons:
        obs = k + h <= last
        e[f"r{h}"] = np.where(obs, [(a, kk + h) in ak for a, kk in zip(e.author, k)], np.nan)
    return e


def era_tables(e, eras=S.ERAS):
    """Entry-subreddit counts and raw retention in each era."""
    e = e.assign(era="other months")
    for name, (a, b) in eras.items():
        e.loc[e.month.between(a, b), "era"] = name
    counts = pd.crosstab(e.entry_sub, e.era).reset_index().melt(id_vars="entry_sub", var_name="era",
                                                                value_name="newcomers")
    r = e[e.era != "other months"].groupby(["era", "entry_sub"])
    raw = r[[c for c in e.columns if c.startswith("r") and c[1:].isdigit()]].mean().join(r.size().rename("n"))
    return counts, raw.reset_index()


def fe_gap(e, var, group_col="entry_sub", ref=S.ENTRY_REF, fe="month", min_n=S.ENTRY_MIN_N):
    """Difference in `var` between each group and `ref` within the same entry month.

    Linear model var ~ group dummies + entry-month fixed effects, estimated by demeaning within
    entry month (identical to OLS with month dummies). Standard errors are clustered by entry
    month (HC1 when there are fewer than 10 months).
    """
    d = e.dropna(subset=[var])
    keep = d[group_col].value_counts()
    d = d[d[group_col].isin(keep[keep >= min_n].index)]
    gs = sorted(set(d[group_col]) - {ref})
    X = pd.get_dummies(d[group_col]).reindex(columns=gs, fill_value=False).astype(float)
    y = d[var].astype(float)
    f = d[fe].to_numpy()
    Xd, yd = X - X.groupby(f).transform("mean"), y - y.groupby(f).transform("mean")
    inv = np.linalg.inv(Xd.T.to_numpy() @ Xd.to_numpy())
    beta = inv @ (Xd.T.to_numpy() @ yd.to_numpy())
    u = yd.to_numpy() - Xd.to_numpy() @ beta
    sc = Xd.multiply(u, axis=0)
    S_ = sc.groupby(f).sum().to_numpy()
    if S_.shape[0] < 10:
        S_ = sc.to_numpy()
    G = S_.shape[0]
    se = np.sqrt(np.diag(inv @ (S_.T @ S_) @ inv * G / (G - 1)))
    return pd.DataFrame({group_col: gs, "diff": beta, "lo": beta - 1.96 * se, "hi": beta + 1.96 * se,
                         "n": [int((d[group_col] == g).sum()) for g in gs]}).sort_values("diff")


def retention_gaps(e, horizons=S.ENTRY_HORIZONS, ref=S.ENTRY_REF):
    """fe_gap for every horizon, plus the reference subreddit's raw rate."""
    out = []
    for h in horizons:
        g = fe_gap(e, f"r{h}", ref=ref)
        out.append(g.assign(h=h, ref_rate=e.loc[e.entry_sub == ref, f"r{h}"].mean(),
                            months=e.dropna(subset=[f"r{h}"]).month.nunique()))
    return pd.concat(out, ignore_index=True)


def profile_gap(user, e, dims=S.DIMS, a="dogecoin", b=S.ENTRY_REF):
    """Step 5 profiles: entrants via `a` minus entrants via `b`, with Step 5 group fixed effects (HC1)."""
    import statsmodels.formula.api as smf
    p = user.merge(e[["author", "entry_sub"]], on="author")     # rows are (group, author): an author can be in two groups
    p = p[p.entry_sub.isin([a, b])]
    rows = []
    for k in dims:
        r = smf.ols(f"{k} ~ C(entry_sub, Treatment('{b}')) + C(group)", data=p).fit(cov_type="HC1")
        name = [x for x in r.params.index if a in x][0]
        lo, hi = r.conf_int().loc[name]
        rows.append({"dimension": k, "diff": r.params[name], "lo": lo, "hi": hi, "p": r.pvalues[name],
                     f"n_{a}": int((p.entry_sub == a).sum()), f"n_{b}": int((p.entry_sub == b).sum())})
    means = p.groupby(["group", "entry_sub"])[list(dims)].mean().join(
        p.groupby(["group", "entry_sub"]).size().rename("n")).reset_index()
    return pd.DataFrame(rows), means
