"""Does joining during a bubble cause faster departure? Newcomer table, M0-M2, g-computation."""
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

from .config import (AUTH, COVARS, COVARS_PRE, H_LIST, LAST_MONTH, SAMPLE_PER_MONTH,
                     SEED)
from .timeutil import BUBBLE_MONTHS, months, shift


# --- One row per sampled newcomer ------------------------------------------------------
def newcomer_table(act, auth_dir=AUTH, h_list=H_LIST, start="2016-01", last=LAST_MONTH,
                   per_month=SAMPLE_PER_MONTH, seed=SEED, prior=6, gap=12):
    """Sample up to `per_month` newcomers per entry month and build covariates and outcomes.

    retained_h      active in a tracked sub in entry month + h (outcome)
    stayer_share_h  share of that month's stayers active in entry month + h (market proxy)
    inflow          log(new authors this month ÷ trailing 12-month average)
    """
    rng = np.random.default_rng(seed)
    entry_months = months(start, shift(last, -max(h_list)))
    n_new, rows = {}, []
    for m in entry_months:
        new_ids = act.newcomers([m])
        n_new[m] = len(new_ids)
        if len(new_ids) == 0:
            continue
        take = rng.choice(new_ids, min(per_month, len(new_ids)), replace=False)
        d = pd.read_parquet(f"{auth_dir}/{m}.parquet")
        d = d[d.author.isin(set(act.ids[take]))]
        feat = d.groupby("author").agg(comments=("n", "sum"), n_subs=("sub", "nunique"))
        feat["entry_sub"] = (d.sort_values("n", ascending=False).drop_duplicates("author")
                             .set_index("author")["sub"])

        # stayers for this entry month: first comment 12+ months earlier, active now and in the prior 6 months
        before = act.active_in(months(shift(m, -prior), shift(m, -1)))
        old = np.intersect1d(np.flatnonzero(act.first < shift(m, -gap)), act.active[m], assume_unique=True)
        stay = old[np.isin(old, before)]

        feat["entry_month"] = m
        idx = act.ids.get_indexer(feat.index)
        for h in h_list:
            out = shift(m, h)
            feat[f"retained_{h}"] = np.isin(idx, act.active[out]).astype(int)
            feat[f"stayer_share_{h}"] = act.share(stay, out) if len(stay) else np.nan
        rows.append(feat.reset_index())

    df = pd.concat(rows, ignore_index=True)
    # market "hotness" at entry: new authors this month vs the trailing 12-month average
    nn = pd.Series(n_new)
    df["inflow"] = df.entry_month.map(np.log(nn / nn.rolling(12, min_periods=6).mean().shift(1)))
    df["bubble"] = df.entry_month.isin(BUBBLE_MONTHS).astype(int)
    df["t"] = df.entry_month.map({m: i for i, m in enumerate(entry_months)})
    df["cal_month"] = df.entry_month.str[5:7]
    for h in h_list:
        s = df[f"stayer_share_{h}"].clip(1e-3, 1 - 1e-3)
        df[f"stayer_logit_{h}"] = np.log(s / (1 - s))
    df["log_comments"] = np.log1p(df.comments)
    print(f"{len(df):,} newcomers from {df.entry_month.nunique()} entry months "
          f"({df.loc[df.bubble == 1, 'entry_month'].nunique()} bubble months)")
    return df


def covariate_balance(df, h_list=H_LIST):
    return df.groupby("bubble")[["comments", "n_subs"] +
                                [f"retained_{h}" for h in h_list]].mean().round(3)


# --- Estimation ------------------------------------------------------------------------
def fit(formula, data, cluster="entry_month"):
    """Logistic regression with standard errors clustered by entry month; keeps the design for g-computation."""
    y, X = patsy.dmatrices(formula, data, return_type="dataframe")
    res = sm.Logit(y, X).fit(disp=0, cov_type="cluster",
                             cov_kwds={"groups": pd.factorize(data.loc[X.index, cluster])[0]})
    res.design_info, res.rows = X.design_info, X.index
    return res


def ate(res, data, treat="bubble", draws=1000, batch=50, seed=0):
    """Average change in P(retained) if every newcomer had joined in a bubble vs not
    (g-computation), with a 95% interval from coefficient draws."""
    d = data.loc[res.rows]
    X1 = np.asarray(patsy.build_design_matrices([res.design_info], d.assign(**{treat: 1}))[0], dtype=np.float32)
    X0 = np.asarray(patsy.build_design_matrices([res.design_info], d.assign(**{treat: 0}))[0], dtype=np.float32)
    sig = lambda z: 1 / (1 + np.exp(-z))
    b = res.params.values
    point = float((sig(X1 @ b) - sig(X0 @ b)).mean())
    if draws <= 1:
        return point, np.nan, np.nan
    B = np.random.default_rng(seed).multivariate_normal(b, res.cov_params().values, draws).astype(np.float32)
    sims = np.empty(draws)
    for i in range(0, draws, batch):                       # batch × n matrices instead of draws × n
        Bb = B[i:i + batch].T
        sims[i:i + batch] = (sig(X1 @ Bb) - sig(X0 @ Bb)).mean(axis=0)
    lo, hi = np.percentile(sims, [2.5, 97.5])
    return point, lo, hi


def model_formulas(h, covars=COVARS, treat="bubble"):
    y = f"retained_{h}"
    return {"M0 raw":           f"{y} ~ {treat}",
            "M1 total effect":  f"{y} ~ {treat} + {covars}",
            "M2 direct effect": f"{y} ~ {treat} + {covars} + stayer_logit_{h}"}


def run_models(df, h_list=H_LIST, covars=COVARS):
    """M0-M2 at each horizon: odds ratio, p, Δ P(retained) with 95% CI, baseline retention."""
    results = []
    for h in h_list:
        d = df.dropna(subset=[f"stayer_logit_{h}"])
        for name, f in model_formulas(h, covars).items():
            r = fit(f, d)
            est, lo, hi = ate(r, d)
            results.append({"horizon (months)": h, "model": name, "bubble OR": np.exp(r.params["bubble"]),
                            "p (bubble)": r.pvalues["bubble"], "Δ P(retained)": est,
                            "95% CI low": lo, "95% CI high": hi, "baseline retention": d[f"retained_{h}"].mean()})
    return pd.DataFrame(results)


def inflow_robustness(df, h_list=H_LIST, covars=COVARS):
    """Continuous 'hotness' at entry instead of the bubble label (M1 and M2)."""
    rows = []
    for h in h_list:
        d = df.dropna(subset=[f"stayer_logit_{h}", "inflow"])
        y = f"retained_{h}"
        for name, f in {"M1 total": f"{y} ~ inflow + {covars}",
                        "M2 direct": f"{y} ~ inflow + {covars} + stayer_logit_{h}"}.items():
            r = fit(f, d)
            ci = r.conf_int().loc["inflow"]
            rows.append({"horizon": h, "model": name, "coef per log-unit inflow": r.params["inflow"],
                         "95% CI": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]", "p": r.pvalues["inflow"]})
    return pd.DataFrame(rows)


def adjustment_ablation(df, h_list=H_LIST, covars=COVARS, covars_pre=COVARS_PRE):
    """Δ P with time controls only, with first-month user type, and time + market."""
    rows = []
    for h in h_list:
        d = df.dropna(subset=[f"stayer_logit_{h}"])
        y = f"retained_{h}"
        for name, f in {"M1a time only":         f"{y} ~ bubble + {covars_pre}",
                        "M1 + first-month type": f"{y} ~ bubble + {covars}",
                        "M2a time + market":     f"{y} ~ bubble + {covars_pre} + stayer_logit_{h}"}.items():
            r = fit(f, d)
            est, lo, hi = ate(r, d)
            rows.append({"h": h, "model": name, "Δ P(retained)": est, "CI low": lo, "CI high": hi})
    return pd.DataFrame(rows)


def cluster_bootstrap(formula, data, reps=300, block=1, seed=0):
    """Δ P point estimates over resampled entry months (optionally blocks of consecutive months)."""
    rng = np.random.default_rng(seed)
    ms = np.array(sorted(data.entry_month.unique()))
    groups = {m: g for m, g in data.groupby("entry_month")}
    starts = np.arange(len(ms) - block + 1)
    n_blocks = int(np.ceil(len(ms) / block))
    est = []
    for _ in range(reps):
        pick = np.concatenate([ms[s:s + block] for s in rng.choice(starts, n_blocks)])[:len(ms)]
        bd = pd.concat([groups[m].assign(entry_month=f"{m}_{k}") for k, m in enumerate(pick)],
                       ignore_index=True)
        try:
            est.append(ate(fit(formula, bd), bd, draws=1)[0])
        except Exception:
            continue                                  # e.g. a resample with no bubble months
    est = np.array(est)
    return {"mean": est.mean(), "se": est.std(), "ci_low": np.percentile(est, 2.5),
            "ci_high": np.percentile(est, 97.5), "reps": len(est)}
