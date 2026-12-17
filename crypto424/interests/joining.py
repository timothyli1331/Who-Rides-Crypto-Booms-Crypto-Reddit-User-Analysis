"""Who joins: which ordinary Redditors start commenting in the tracked crypto subreddits.

Population: the 1-in-50 random panel of ALL Reddit commenters (``panel.scan``), active in a
3-month profile window, who had never commented in the tracked subs and made no comment in any
crypto subreddit during the window. Outcome: first comment in the tracked subs in the 9 months
after the window (``first_month_all.parquet``). Features: activity, Hellinger topic shares, and
the nearest who-stays segment. Models are fit on the 2017 run-up and applied unchanged to the
2016 and 2019 calm periods and the 2021 run-up.

``run()`` reproduces the saved tables: random numbers come from one generator in the reported order.
"""
import os
import time

import numpy as np
import pandas as pd

from ..timeutil import months
from . import settings as S
from .segments import is_bot, load_clusters, wilson


# --- Inputs -------------------------------------------------------------------------------
def load_panel_month(m, panel_dir=S.PANEL_DIR):
    f = f"{panel_dir}/{m}_base.parquet"
    return pd.read_parquet(f, columns=["author", "sub", "n"]) if os.path.exists(f) else None


def load_centroids(path):
    cent = pd.read_csv(path, index_col=0)
    cent.columns = [int(c) for c in cent.columns]
    return cent


def build_cohort(name, spec, first, clusters, cl_ids, crypto, cent, panel_dir=S.PANEL_DIR,
                 max_monthly=S.MAX_MONTHLY, min_clustered=S.MIN_CLUSTERED, verbose=True):
    """One row per at-risk panel user: activity, Hellinger topic shares, segment, joined, join month."""
    parts = {m: load_panel_month(m, panel_dir) for m in spec["profile"]}
    missing = [m for m, d in parts.items() if d is None]
    if missing:
        if verbose:
            print(f"{name}: skipped, panel months missing: {missing}")
        return None
    h = pd.concat([d.assign(month=m) for m, d in parts.items()], ignore_index=True)
    h["author"] = h.author.astype(str)
    h["sub"] = h["sub"].str.lower()
    tot = h.groupby(["author", "month"]).n.sum()
    heavy = set(tot[tot > max_monthly].index.get_level_values(0))
    h = h[~h.author.map(lambda a: is_bot(a, heavy))]
    n_all = h.author.nunique()
    lo, hi = spec["outcome"]
    fmo = h.author.map(first)
    already = set(h.author[fmo.notna() & (fmo < lo)])          # had joined the tracked subs before
    h["crypto"] = h["sub"].isin(crypto)
    pre_crypto = set(h.author[h.crypto]) - already            # crypto-sub comments in the window
    h = h[~h.author.isin(already | pre_crypto)]
    nc = h[~h.crypto]
    g = nc.groupby("author")
    U = pd.DataFrame({"comments": g.n.sum(), "subs": g["sub"].nunique(), "active_months": g.month.nunique()})
    nc = nc.assign(cluster=nc["sub"].map(clusters["cluster"]))
    shares = (nc.dropna(subset=["cluster"]).astype({"cluster": int}).groupby(["author", "cluster"]).n.sum()
                .unstack(fill_value=0).reindex(index=U.index, columns=cl_ids, fill_value=0))
    clustered = shares.sum(axis=1)
    U["clustered"] = clustered
    U["unclustered_share"] = 1 - clustered / U.comments
    Sh = shares.to_numpy(float)
    c = clustered.to_numpy()[:, None]
    H = np.sqrt(np.divide(Sh, c, out=np.zeros_like(Sh), where=c > 0))
    C = cent.reindex(columns=cl_ids, fill_value=0)
    d2 = ((H[:, None, :] - C.to_numpy()[None]) ** 2).sum(-1)
    U["segment"] = np.where((clustered >= min_clustered).to_numpy(), np.array(C.index)[d2.argmin(1)], S.LIGHT_JOIN)
    fj = U.index.to_series().map(first)
    U["joined"] = (fj.notna() & (fj >= lo) & (fj <= hi)).astype(int).to_numpy()
    U["join_month"] = np.where(U.joined == 1, fj, None)
    U["cohort"] = name
    if verbose:
        print(f"{name}: {n_all:,} panel users active in {spec['profile'][0]}..{spec['profile'][-1]}; dropped "
              f"{len(already):,} already in the tracked subs and {len(pre_crypto):,} with crypto-sub comments; "
              f"{len(U):,} at risk, {U.joined.sum():,} joined ({U.joined.mean():.2%}).")
    return U.join(pd.DataFrame(H, index=U.index, columns=[f"h_{c}" for c in cl_ids]))


# --- Features and models ------------------------------------------------------------------
ACT = ["log_comments", "log_subs", "active_months", "unclustered_share"]


def design(U, cl_ids, segments):
    X = pd.DataFrame(index=U.index)
    X["log_comments"] = np.log1p(U.comments)
    X["log_subs"] = np.log1p(U.subs)
    X["active_months"] = U.active_months
    X["unclustered_share"] = U.unclustered_share
    X["light_history"] = (U.segment == S.LIGHT_JOIN).astype(int)
    for s in segments[1:]:                          # first segment is the reference
        X[f"seg_{s}"] = (U.segment == s).astype(int)
    return pd.concat([X, U[[f"h_{c}" for c in cl_ids]]], axis=1)


def models(cl_ids, segments, seed=S.SEED):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    hc = [f"h_{c}" for c in cl_ids]
    seg = [f"seg_{s}" for s in segments[1:]]

    def logit():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return {
        "Activity only": (ACT + ["light_history"], logit),
        "Segment + activity": (ACT + seg, logit),
        "Interest profile (L1 logistic)": (ACT + ["light_history"] + hc, lambda: make_pipeline(
            StandardScaler(), LogisticRegressionCV(Cs=8, penalty="l1", solver="liblinear", cv=3,
                                                   scoring="neg_log_loss", max_iter=2000))),
        "Interest profile (boosted trees)": (ACT + ["light_history"] + hc, lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=seed)),
    }


def metrics(y, p):
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    if y.sum() in (0, len(y)):
        return dict(auc=np.nan, ap=np.nan, base_rate=y.mean(), top10_lift=np.nan, brier=np.nan)
    top = p >= np.quantile(p, 0.9)
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), base_rate=y.mean(),
                top10_lift=y[top].mean() / y.mean(), brier=brier_score_loss(y, p))


def boot_auc(y, preds, reps, rng):
    """Paired bootstrap AUCs for several prediction vectors on the same users."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    out = {k: [] for k in preds}
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(i)):
            continue
        for k, p in preds.items():
            out[k].append(roc_auc_score(y[i], np.asarray(p)[i]))
    return {k: np.array(v) for k, v in out.items()}


# --- Tables -------------------------------------------------------------------------------
def join_rates(data, segments):
    rows = []
    for name, U in data.items():
        for s in ["All"] + segments:
            d = U if s == "All" else U[U.segment == s]
            k = int(d.joined.sum())
            lo, hi = wilson(k, len(d))
            rows.append(dict(cohort=name, segment=s, users=len(d), joined=k,
                             join_rate=k / len(d) if len(d) else np.nan, ci_low=lo, ci_high=hi))
    rates = pd.DataFrame(rows)
    allr = rates[rates.segment == "All"].set_index("cohort").join_rate
    rates["relative_to_all"] = rates.join_rate / rates.cohort.map(allr)
    return rates


def runup_vs_calm(rates, segments, pairs=S.PAIRS):
    """Run-up join rate / calm join rate per segment, with log-scale 95% intervals."""
    R = rates.set_index(["cohort", "segment"])
    rows = []
    for pname, (up, calm) in pairs.items():
        if up not in R.index.get_level_values(0) or calm not in R.index.get_level_values(0):
            continue
        for s in ["All"] + segments:
            a, b = R.loc[(up, s)], R.loc[(calm, s)]
            if b.joined == 0 or a.joined == 0:
                continue
            rr = a.join_rate / b.join_rate
            se = np.sqrt(1 / a.joined - 1 / a.users + 1 / b.joined - 1 / b.users)
            rows.append(dict(cohort=pname, segment=s, ratio=rr, ci_low=rr * np.exp(-1.96 * se),
                             ci_high=rr * np.exp(1.96 * se), runup_joined=int(a.joined), calm_joined=int(b.joined)))
    return pd.DataFrame(rows)


def predict(data, cl_ids, cl_names, segments, rng, train=S.TRAIN, boot=S.JOIN_BOOT, seed=S.SEED, verbose=True):
    """5-fold CV on the training period, then the training-period models on every other period."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    M = models(cl_ids, segments, seed)
    Utr = data[train]
    Xtr, ytr = design(Utr, cl_ids, segments), Utr.joined.to_numpy()
    perf, oof, gains = [], {}, pd.DataFrame()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    for mname, (cols, make) in M.items():
        t = time.time()
        pr = np.zeros(len(ytr))
        for tr, te in cv.split(Xtr, ytr):
            pr[te] = make().fit(Xtr.iloc[tr][cols], ytr[tr]).predict_proba(Xtr.iloc[te][cols])[:, 1]
        oof[mname] = pr
        perf.append(dict(test=f"{train}, 5-fold CV", model=mname, users=len(ytr), joined=int(ytr.sum()),
                         **metrics(ytr, pr)))
        if verbose:
            print(f"CV {mname}: AUC {perf[-1]['auc']:.3f} ({time.time() - t:.0f}s)")
    B = boot_auc(ytr, oof, boot, rng)
    for r in perf:
        r["auc_ci_low"], r["auc_ci_high"] = np.percentile(B[r["model"]], [2.5, 97.5])
    g = []
    for a, b in [("Activity only", "Segment + activity"), ("Activity only", "Interest profile (L1 logistic)"),
                 ("Activity only", "Interest profile (boosted trees)"),
                 ("Segment + activity", "Interest profile (L1 logistic)")]:
        dlt = B[b] - B[a]
        g.append(dict(baseline=a, richer=b, auc_gain=roc_auc_score(ytr, oof[b]) - roc_auc_score(ytr, oof[a]),
                      ci_low=np.percentile(dlt, 2.5), ci_high=np.percentile(dlt, 97.5),
                      share_of_boot_below_0=(dlt <= 0).mean()))
    gains = pd.DataFrame(g)
    fitted = {m: make().fit(Xtr[cols], ytr) for m, (cols, make) in M.items()}
    for name, U in data.items():
        if name == train:
            continue
        Xte, yte = design(U, cl_ids, segments), U.joined.to_numpy()
        preds = {m: fitted[m].predict_proba(Xte[cols])[:, 1] for m, (cols, _) in M.items()}
        Bt = boot_auc(yte, preds, boot, rng) if yte.sum() >= 5 else {}
        for m, pr in preds.items():
            ci = np.percentile(Bt[m], [2.5, 97.5]) if m in Bt and len(Bt[m]) else (np.nan, np.nan)
            perf.append(dict(test=f"train {train}, test {name}", model=m, users=len(yte), joined=int(yte.sum()),
                             **metrics(yte, pr), auc_ci_low=ci[0], auc_ci_high=ci[1]))
    l1 = fitted["Interest profile (L1 logistic)"]
    coef = pd.Series(l1[-1].coef_[0], index=M["Interest profile (L1 logistic)"][0])
    lab = {**{f"h_{c}": cl_names[c] for c in cl_ids}, "log_comments": "Comments (log)",
           "log_subs": "Subreddits (log)", "active_months": "Active months (of 3)",
           "unclustered_share": "Share in small subs", "light_history": "Light history (<5 comments)"}
    coefs = pd.DataFrame({"feature": [lab[c] for c in coef.index], "coef_per_sd": coef.values,
                          "odds_ratio_per_sd": np.exp(coef.values)}).sort_values("coef_per_sd", ascending=False)
    return pd.DataFrame(perf), gains, coefs


def timing(data, segments, cohorts=S.COHORTS):
    """Monthly joining rate among users not yet joined, and the share of joiners arriving at the peak."""
    haz, peak = [], []
    for name, U in data.items():
        spec = cohorts[name]
        for s in ["All"] + segments:
            d = U if s == "All" else U[U.segment == s]
            at_risk = len(d)
            for k, m in enumerate(months(*spec["outcome"]), 1):
                j = int((d.join_month == m).sum())
                haz.append(dict(cohort=name, segment=s, month=m, month_index=k, at_risk=at_risk, joined=j,
                                hazard_per_1000=1000 * j / at_risk if at_risk else np.nan))
                at_risk -= j
            if spec["peak"]:
                jd = d[d.joined == 1]
                k = int(jd.join_month.between(*spec["peak"]).sum())
                lo, hi = wilson(k, len(jd))
                peak.append(dict(cohort=name, segment=s, joiners=len(jd), joined_at_peak=k,
                                 peak_share=k / len(jd) if len(jd) else np.nan, ci_low=lo, ci_high=hi,
                                 peak=f"{spec['peak'][0]}..{spec['peak'][1]}"))
    return pd.DataFrame(haz), pd.DataFrame(peak)


# --- Are run-up arrivals less selective? ----------------------------------------------------
def gain_test(D, cl_ids, train=S.TRAIN, pairs=S.PAIRS, boot=S.JOIN_BOOT, max_neg=S.GAIN_MAX_NEG,
              seed=S.SEED, verbose=True):
    """AUC gain of interests over activity alone in each period, three ways (in-period CV, in-period
    CV with equal numbers of joiners, the training-period model), and run-up minus calm differences.
    AUC is unchanged by randomly thinning non-joiners, so each period keeps all joiners plus up to
    ``max_neg`` non-joiners. The L1 penalty is chosen once on the training period and kept constant
    per user at other sample sizes."""
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    hc = [f"h_{c}" for c in cl_ids]
    act = ACT + ["light_history"]
    full = act + hc
    order = [c for c in S.COHORTS if c in set(D.cohort)]
    state = {"C": None, "n": None}

    def design_g(U):
        X = pd.DataFrame(index=U.index)
        X["log_comments"] = np.log1p(U.comments)
        X["log_subs"] = np.log1p(U.subs)
        X["active_months"] = U.active_months
        X["unclustered_share"] = U.unclustered_share
        X["light_history"] = (U.segment == S.LIGHT_JOIN).astype(int)
        return pd.concat([X, U[hc]], axis=1)

    def m_act():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

    def m_l1(n=None):
        if state["C"] is None:
            return make_pipeline(StandardScaler(), LogisticRegressionCV(
                Cs=8, penalty="l1", solver="liblinear", cv=3, scoring="neg_log_loss", max_iter=2000))
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=state["C"] * state["n"] / n, penalty="l1", solver="liblinear", max_iter=2000))

    def thin(U, n_neg, n_pos=None):
        pos, neg = U[U.joined == 1], U[U.joined == 0]
        if n_pos is not None and len(pos) > n_pos:
            pos = pos.sample(n_pos, random_state=1)
        if len(neg) > n_neg:
            neg = neg.sample(n_neg, random_state=1)
        return pd.concat([pos, neg])

    def boot_gain(y, pa, pf):
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        g = np.empty(boot)
        for r in range(boot):
            i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            g[r] = roc_auc_score(y[i], pf[i]) - roc_auc_score(y[i], pa[i])
        return g

    def cv_preds(X, y):
        pa, pf = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            pa[te] = m_act().fit(X.iloc[tr][act], y[tr]).predict_proba(X.iloc[te][act])[:, 1]
            pf[te] = m_l1(len(tr)).fit(X.iloc[tr][full], y[tr]).predict_proba(X.iloc[te][full])[:, 1]
        return pa, pf

    U0 = thin(D[D.cohort == train], max_neg)
    fit0 = m_l1().fit(design_g(U0)[full], U0.joined.to_numpy())
    state["C"], state["n"] = float(fit0[-1].C_[0]), len(U0)
    rows, draws = [], {}

    def record(setting, cohort, y, pa, pf):
        g = boot_gain(y, pa, pf)
        draws[setting, cohort] = g
        a, f = roc_auc_score(y, pa), roc_auc_score(y, pf)
        rows.append(dict(setting=setting, cohort=cohort, joiners=int(y.sum()), auc_activity=a, auc_interest=f,
                         gain=f - a, ci_low=np.percentile(g, 2.5), ci_high=np.percentile(g, 97.5)))
        if verbose:
            print(f"{setting:<22} {cohort:<12} gain {f - a:+.3f}")

    for c in order:
        U = thin(D[D.cohort == c], max_neg)
        y = U.joined.to_numpy()
        record("in-period CV", c, y, *cv_preds(design_g(U), y))
    n_min = int(D.groupby("cohort").joined.sum().reindex(order).min())
    for c in order:
        U = thin(D[D.cohort == c], n_min * 40, n_pos=n_min)
        y = U.joined.to_numpy()
        record("in-period CV, equal n", c, y, *cv_preds(design_g(U), y))
    Utr = D[D.cohort == train]
    Xtr, ytr = design_g(Utr), Utr.joined.to_numpy()
    fa, ff = m_act().fit(Xtr[act], ytr), m_l1(len(ytr)).fit(Xtr[full], ytr)
    for c in order:
        if c == train:
            continue
        U = thin(D[D.cohort == c], max_neg)
        X, y = design_g(U), U.joined.to_numpy()
        record("2017 model", c, y, fa.predict_proba(X[act])[:, 1], ff.predict_proba(X[full])[:, 1])
    gains = pd.DataFrame(rows)

    comp = []
    G = gains.set_index(["setting", "cohort"]).gain

    def compare(setting, ups, calms, label):
        if not all((setting, c) in draws for c in ups + calms):
            return
        est = np.mean([G[setting, c] for c in ups]) - np.mean([G[setting, c] for c in calms])
        d = np.mean([draws[setting, c] for c in ups], axis=0) - np.mean([draws[setting, c] for c in calms], axis=0)
        comp.append(dict(setting=setting, comparison=label, runup_minus_calm=est, ci_low=np.percentile(d, 2.5),
                         ci_high=np.percentile(d, 97.5), share_of_draws_at_or_above_0=(d >= 0).mean()))

    for s in ["in-period CV", "in-period CV, equal n"]:
        for up, calm in pairs.values():
            compare(s, [up], [calm], f"{up} vs {calm}")
        compare(s, [u for u, _ in pairs.values()], [c for _, c in pairs.values()], "both run-ups vs both calm periods")
    compare("2017 model", ["2021 run-up"], ["2019 calm"], "2021 run-up vs 2019 calm")
    compare("2017 model", ["2021 run-up"], ["2016 calm", "2019 calm"], "2021 run-up vs both calm periods")
    return gains, pd.DataFrame(comp)


# --- Whole pipeline -------------------------------------------------------------------------
def run(first, centroids, out=S.OUT, panel_dir=S.PANEL_DIR, save_dir=S.JOIN_OUT, seed=S.SEED,
        with_gain_test=True, verbose=True):
    """Recompute every who-joins table. ``first``: author -> first tracked month (cohorts.first_month_all);
    ``centroids``: path to segment_centroids.csv (packaged copy or a fresh segments.run()).
    Takes about 10 minutes for the models and 5-10 more for the gain test."""
    rng = np.random.default_rng(seed)
    first = first.astype(str).str.replace("/", "-").str[:7]
    first.index = first.index.astype(str)
    clusters, cl_names, crypto = load_clusters(f"{out}/community_clusters.parquet")
    cl_ids = list(cl_names.index)
    cent = load_centroids(centroids)
    segments = list(cent.index) + [S.LIGHT_JOIN]
    data = {n: d for n, s in S.COHORTS.items()
            if (d := build_cohort(n, s, first, clusters, cl_ids, crypto, cent, panel_dir, verbose=verbose)) is not None}
    if S.TRAIN not in data:
        raise FileNotFoundError(f"The {S.TRAIN} panel months are missing from {panel_dir}; run panel.scan() first.")
    tables = {"join_rate_by_segment": join_rates(data, segments)}
    tables["runup_vs_calm"] = runup_vs_calm(tables["join_rate_by_segment"], segments)
    perf, gains, coefs = predict(data, cl_ids, cl_names, segments, rng, seed=seed, verbose=verbose)
    tables.update({"prediction_performance_join": perf, "auc_gains_cv": gains, "l1_coefficients": coefs})
    tables["monthly_hazard"], tables["peak_share_by_segment"] = timing(data, segments)
    D = pd.concat(data.values()).rename_axis("author").reset_index()
    if with_gain_test:
        tables["gain_tests"], tables["gain_comparisons"] = gain_test(D, cl_ids, seed=seed, verbose=verbose)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(f"{save_dir}/{name}.csv", index=False)
    return tables, D
