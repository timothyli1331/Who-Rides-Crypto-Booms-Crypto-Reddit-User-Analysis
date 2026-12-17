"""Who stays: interest segments of Step 5 users and their retention.

Each sampled user (peak newcomers, calm newcomers, existing users) is described by the topics of
their non-crypto comments in the 3 months before entry: the share of those comments in each of 59
topic clusters, square-root (Hellinger) transformed. Weighted k-means groups these profiles into
segments. Retention by segment, a Kitagawa decomposition of retention gaps, and cross-validated
prediction test whether pre-entry interests explain who stays.

``run()`` reproduces the saved tables exactly: it draws all random numbers from one generator, in
the order used for the reported run.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..timeutil import months, shift
from . import settings as S


# --- Inputs -----------------------------------------------------------------------------
def load_clusters(path=S.CLUSTERS_FILE, crypto_subs=S.SUBS_ALL):
    """Topic clusters without the crypto cluster, cluster names, and the full crypto set
    (the 124 crypto subreddits plus the subreddits in the "Other crypto" cluster)."""
    cl = pd.read_parquet(path)
    cl.index = cl.index.str.lower()
    crypto = set(crypto_subs) | set(cl.index[cl.name == S.CRYPTO_CLUSTER])
    cl = cl[cl.name != S.CRYPTO_CLUSTER]
    names = cl.drop_duplicates("cluster").set_index("cluster")["name"].sort_index()
    return cl, names, crypto


def needed_months(peak=S.PEAK17, calm=S.CALM16, anchor=S.ANCHOR_EXIST, prior=S.PRIOR, win=S.RETAIN_WIN):
    ms = set(months(calm[0], shift(calm[-1], win[1]))) | set(months(peak[0], shift(peak[-1], win[1])))
    ms |= set(months(shift(anchor, -prior), shift(anchor, win[1])))
    return sorted(ms)


def load_months(auth_dir, month_list, max_monthly=S.MAX_MONTHLY):
    """Tracked-sub activity per month, the active (non-bot) authors per month, and the heavy accounts."""
    act = {m: pd.read_parquet(f"{auth_dir}/{m}.parquet") for m in month_list}
    heavy = set()
    for d in act.values():
        tot = d.groupby("author").n.sum()
        heavy |= set(tot[tot > max_monthly].index)
    active = {m: set(d.author[~d.author.map(lambda a: is_bot(a, heavy))]) for m, d in act.items()}
    return act, active, heavy


def is_bot(author, heavy=()):
    a = str(author)
    return a.lower() in {"[deleted]", "automoderator"} or a.lower().endswith("bot") or a in heavy


# --- One row per sampled user -------------------------------------------------------------
def user_table(groups, act, active, heavy, peak=S.PEAK17, calm=S.CALM16, anchor_exist=S.ANCHOR_EXIST,
               prior=S.PRIOR, win=S.RETAIN_WIN):
    """Role, anchor month, months-1..6 activity, retention and first-month activity per user."""
    groups = groups[~groups.author.map(lambda a: is_bot(a, heavy))]
    rows = []
    for author, grp in groups[["author", "group"]].itertuples(index=False):
        if grp == "existing":
            anchor = anchor_exist if author in active[anchor_exist] else None
            before = months(shift(anchor_exist, -prior), shift(anchor_exist, -1))
            role = "Stayers" if any(author in active[p] for p in before) else "Returners"
        else:
            window = peak if grp == "peak_new" else calm
            anchor = next((m for m in window if author in active[m]), None)
            role = "Peak newcomers" if grp == "peak_new" else "Calm newcomers"
        if anchor is None:
            continue
        r = {"author": author, "group": grp, "role": role, "anchor": anchor}
        for h in range(1, win[1] + 1):
            r[f"active_{h}"] = int(author in active[shift(anchor, h)])
        r["retained"] = int(any(r[f"active_{h}"] for h in range(win[0], win[1] + 1)))
        rows.append(r)
    U = pd.DataFrame(rows)
    first = []
    for m in U.anchor.unique():
        d = act[m]
        d = d[d.author.isin(U.loc[U.anchor == m, "author"])]
        f = d.groupby("author").agg(fm_comments=("n", "sum"), fm_subs=("sub", "nunique"))
        f["entry_sub"] = d.sort_values("n", ascending=False).drop_duplicates("author").set_index("author")["sub"]
        first.append(f.assign(anchor=m).reset_index())
    return U.merge(pd.concat(first), on=["author", "anchor"], how="left"), groups


def profiles(U, groups, hist, clusters, cl_names, crypto, windows=S.STEP5_WINDOWS,
             min_clustered=S.MIN_CLUSTERED):
    """Pre-entry activity and topic shares. Returns U with history labels, and the share table
    (rows = (author, group), columns = cluster ids, values = comment counts)."""
    hist = hist.assign(sub=hist["sub"].str.lower())
    hg = hist.merge(groups, on="author")
    hg = hg[[m in set(windows[g]) for m, g in zip(hg.month, hg.group)]]
    hg = hg.assign(crypto=hg["sub"].isin(crypto), cluster=hg["sub"].map(clusters["cluster"]))
    nc = hg[~hg.crypto]
    feat = pd.DataFrame({
        "pre_comments": nc.groupby(["author", "group"]).n.sum(),
        "pre_subs": nc.groupby(["author", "group"])["sub"].nunique(),
        "pre_crypto": hg[hg.crypto].groupby(["author", "group"]).n.sum()}).fillna(0)
    shares = (nc.dropna(subset=["cluster"]).groupby(["author", "group", "cluster"]).n.sum()
                .unstack(fill_value=0).reindex(columns=cl_names.index, fill_value=0))
    clustered = shares.sum(axis=1)
    U = U.merge(feat.reset_index(), on=["author", "group"], how="left").fillna(
        {"pre_comments": 0, "pre_subs": 0, "pre_crypto": 0})
    U["clustered"] = U.set_index(["author", "group"]).index.map(clustered).fillna(0).to_numpy()
    U["history"] = np.select([U.pre_comments == 0, U.clustered < min_clustered],
                             ["No comments", "Light history"], "Profiled")
    return U, shares


# --- Segments -----------------------------------------------------------------------------
@dataclass
class SegmentFit:
    k: int
    selection: pd.DataFrame      # stability of each k
    model: object                # fitted KMeans
    prof: pd.DataFrame           # profiled users with seg_id and segment
    X: np.ndarray                # Hellinger profiles of prof
    w: np.ndarray                # sample weights (equal total weight per Step 5 group)
    S: np.ndarray                # shares of prof
    seg_mean: pd.DataFrame       # segment x cluster mean shares
    names: dict                  # seg_id -> name
    order: list                  # segment display order, incl. light/no-comment labels
    cl_names: pd.Series

    def centroids(self):
        """Segment centres in Hellinger space: the weighted mean profile of each segment's members
        (rows = segment names, columns = cluster ids). Used to place any Redditor in a segment."""
        segs = sorted(self.prof.segment.unique())
        lab = self.prof.segment.to_numpy()
        C = [np.average(self.X[lab == s], axis=0, weights=self.w[lab == s]) for s in segs]
        return pd.DataFrame(C, columns=[str(c) for c in self.cl_names.index],
                            index=pd.Index(segs, name="segment"))


def _fit_km(k, X, w, seed):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X, sample_weight=w)


def fit_segments(U, shares, cl_names, rng, seed=S.SEED, k_range=S.K_RANGE, k_pick=S.K_PICK,
                 k_boot=S.K_BOOT):
    """Choose k by bootstrap stability (adjusted Rand index), fit, describe and name the segments."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    prof = U[U.history == "Profiled"].copy()
    Sh = shares.loc[list(zip(prof.author, prof.group))].to_numpy(float)
    Sh = Sh / Sh.sum(axis=1, keepdims=True)
    X = np.sqrt(Sh)
    w = prof.group.map(1 / prof.group.value_counts()).to_numpy()
    w = w / w.mean()
    sel = []
    sil_idx = rng.choice(len(X), min(4000, len(X)), replace=False)
    for k in k_range:
        ref = _fit_km(k, X, w, seed)
        aris = []
        for b in range(k_boot):
            i = rng.choice(len(X), len(X), replace=True)
            aris.append(adjusted_rand_score(ref.labels_, _fit_km(k, X[i], w[i], b + 1).predict(X)))
        sel.append({"k": k, "stability (mean ARI)": np.mean(aris), "ARI 10th pct": np.percentile(aris, 10),
                    "silhouette": silhouette_score(X[sil_idx], ref.labels_[sil_idx])})
    sel = pd.DataFrame(sel)
    K = int(sel[sel.k.between(*k_pick)].sort_values(["stability (mean ARI)", "k"], ascending=[False, True]).k.iloc[0])
    km = _fit_km(K, X, w, seed)
    prof["seg_id"] = km.labels_
    seg_mean = pd.DataFrame(Sh, index=prof.index, columns=cl_names.index).groupby(prof.seg_id).mean()
    names = {}
    for s in seg_mean.index:
        top = seg_mean.loc[s].idxmax()
        name = S.NAME_MAP.get(cl_names[top], cl_names[top]) if seg_mean.loc[s].max() >= S.DIFFUSE else S.BROAD_NAME
        while name in names.values():          # keep names unique if two segments share a top cluster
            name += " (2)"
        names[s] = name
    prof["segment"] = prof.seg_id.map(names)
    sizes = prof.segment.value_counts()
    order = sizes.index.tolist() + [S.LIGHT, S.NO_COMMENTS]
    return SegmentFit(K, sel, km, prof, X, w, Sh, seg_mean, names, order, cl_names)


def label_users(U, fit):
    U = U.copy()
    U["segment"] = U.history.map({"No comments": S.NO_COMMENTS, "Light history": S.LIGHT})
    U.loc[fit.prof.index, "segment"] = fit.prof.segment
    return U


def describe(fit, w_overall=None):
    """Each segment's top clusters and most over-represented clusters."""
    overall = np.average(fit.S, axis=0, weights=fit.w)
    lift = fit.seg_mean / overall
    rows = []
    for s in fit.seg_mean.index:
        top = fit.seg_mean.loc[s].sort_values(ascending=False).head(4)
        over = lift.loc[s][fit.seg_mean.loc[s] > 0.02].sort_values(ascending=False).head(3).index
        rows.append({"seg_id": s, "name": fit.names[s], "users": int((fit.prof.seg_id == s).sum()),
                     "top clusters (share)": "; ".join(f"{fit.cl_names[c]} {v:.0%}" for c, v in top.items()),
                     "most over-represented (lift)": "; ".join(f"{fit.cl_names[c]} ×{lift.loc[s, c]:.1f}" for c in over)})
    return pd.DataFrame(rows)


def profile_table(fit):
    """Segment x cluster mean shares for the two largest clusters of each segment (for the heatmap)."""
    cols = []
    for s in fit.seg_mean.index:
        cols += [c for c in fit.seg_mean.loc[s].sort_values(ascending=False).index[:2] if c not in cols]
    order = [s for name in fit.order for s in fit.seg_mean.index if fit.names[s] == name]
    M = fit.seg_mean.loc[order, cols].copy()
    M.index = [fit.names[s] for s in order]
    M.columns = [fit.cl_names[c] for c in cols]
    M.insert(0, "users", [int((fit.prof.seg_id == s).sum()) for s in order])
    return M.rename_axis("segment").reset_index()


# --- Who arrives from which segment, and who stays ------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def segment_mix(U, order, rng, roles=S.ROLES, boot=S.BOOT):
    """Share of each group in each segment, with bootstrap intervals over users."""
    code = U.segment.map({c: i for i, c in enumerate(order)}).to_numpy()
    rows = []
    for role in roles:
        cr = code[(U.role == role).to_numpy()]
        p = np.bincount(cr, minlength=len(order)) / len(cr)
        bs = np.array([np.bincount(rng.choice(cr, len(cr)), minlength=len(order)) / len(cr) for _ in range(boot)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows += [{"role": role, "segment": c, "share": p[i], "lo": lo[i], "hi": hi[i], "n": len(cr)}
                 for i, c in enumerate(order)]
    return pd.DataFrame(rows)


def retention_by_segment(U, order, roles=S.ROLES):
    rows = []
    for role in roles:
        for c in order:
            d = U[(U.role == role) & (U.segment == c)]
            lo, hi = wilson(d.retained.sum(), len(d))
            rows.append({"role": role, "segment": c, "retained": d.retained.mean() if len(d) else np.nan,
                         "lo": lo, "hi": hi, "n": len(d)})
    return pd.DataFrame(rows)


def kitagawa(ca, ya, cb, yb, K):
    """Symmetric Kitagawa split of a rate gap into composition and within-segment rate parts."""
    na, nb = np.bincount(ca, minlength=K), np.bincount(cb, minlength=K)
    ma, mb = na / na.sum(), nb / nb.sum()
    ra = np.divide(np.bincount(ca, weights=ya, minlength=K), na, out=np.full(K, np.nan), where=na > 0)
    rb = np.divide(np.bincount(cb, weights=yb, minlength=K), nb, out=np.full(K, np.nan), where=nb > 0)
    ra, rb = np.where(np.isnan(ra), rb, ra), np.where(np.isnan(rb), ra, rb)
    comp = np.nansum((ma - mb) * (ra + rb) / 2)
    rate = np.nansum((ra - rb) * (ma + mb) / 2)
    return comp + rate, comp, rate


COMPARISONS = [("Peak newcomers", "Stayers"), ("Peak newcomers", "Calm newcomers"), ("Returners", "Stayers")]


def decompose(U, order, rng, comparisons=COMPARISONS, boot=S.BOOT):
    code = U.segment.map({c: i for i, c in enumerate(order)}).to_numpy()
    y = U.retained.to_numpy()
    rows = []
    for a, b in comparisons:
        ia, ib = (U.role == a).to_numpy(), (U.role == b).to_numpy()
        ca, ya, cb, yb = code[ia], y[ia], code[ib], y[ib]
        est = kitagawa(ca, ya, cb, yb, len(order))
        bs = []
        for _ in range(boot):
            i, j = rng.integers(0, len(ca), len(ca)), rng.integers(0, len(cb), len(cb))
            bs.append(kitagawa(ca[i], ya[i], cb[j], yb[j], len(order)))
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        for t, part in enumerate(["total gap", "composition", "rate"]):
            rows.append({"comparison": f"{a} − {b}", "part": part, "pp": 100 * est[t],
                         "lo": 100 * lo[t], "hi": 100 * hi[t]})
    return pd.DataFrame(rows)


# --- Does pre-entry activity predict who stays? -----------------------------------------------
def retention_features(U, shares, cl_names):
    """Nested feature sets for newcomers: first month; + Reddit history; + interests."""
    N = U[U.role.isin(["Peak newcomers", "Calm newcomers"])].reset_index(drop=True)
    top_entry = N.entry_sub.value_counts()
    top_entry = top_entry[top_entry >= 50].index
    F0 = pd.DataFrame({"log_fm_comments": np.log1p(N.fm_comments), "fm_subs": N.fm_subs,
                       "peak_era": (N.role == "Peak newcomers").astype(int)})
    F0 = F0.join(pd.get_dummies(N.entry_sub.where(N.entry_sub.isin(top_entry), "other"), prefix="entry", dtype=int))
    F1 = F0.assign(no_comments=(N.history == "No comments").astype(int),
                   light=(N.history == "Light history").astype(int),
                   log_pre_comments=np.log1p(N.pre_comments), log_pre_subs=np.log1p(N.pre_subs),
                   any_pre_crypto=(N.pre_crypto > 0).astype(int))
    sh = shares.reindex(list(zip(N.author, N.group))).fillna(0).to_numpy(float)
    tot = sh.sum(axis=1, keepdims=True)
    H = np.sqrt(np.divide(sh, tot, out=np.zeros_like(sh), where=tot > 0))
    F2 = F1.join(pd.DataFrame(H, columns=[f"int_{cl_names[c]}" for c in cl_names.index]))
    return N, {"First month": F0, "+ Reddit history": F1, "+ Interests": F2}


def retention_models(seed=S.SEED):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "Logistic (L1)": lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=[0.003, 0.01, 0.03, 0.1, 0.3, 1], penalty="l1", solver="saga", scoring="neg_log_loss",
            cv=5, max_iter=4000, random_state=seed)),
        "Boosted trees": lambda: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=seed)}


def predict_retention(N, feats, models):
    """Leave-one-entry-month-out predictions; returns the performance table and the predictions."""
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    y, folds = N.retained.to_numpy(), N.anchor.to_numpy()
    preds, perf = {}, []
    for mname, mk in models.items():
        for fname, F in feats.items():
            p = np.zeros(len(F))
            for m in np.unique(folds):
                tr, te = folds != m, folds == m
                mdl = mk().fit(F.values[tr], y[tr])
                p[te] = mdl.predict_proba(F.values[te])[:, 1]
            preds[(mname, fname)] = p
            perf.append({"model": mname, "features": fname, "AUC": roc_auc_score(y, p),
                         "avg precision": average_precision_score(y, p), "log loss": log_loss(y, p)})
    return pd.DataFrame(perf), preds


def prediction_gains(N, preds, models, rng, reps=1000):
    """AUC gain of each added feature set, with paired bootstrap intervals."""
    from sklearn.metrics import roc_auc_score
    y = N.retained.to_numpy()
    rows = []
    for mname in models:
        for a, b in [("+ Reddit history", "First month"), ("+ Interests", "+ Reddit history")]:
            pa, pb = preds[(mname, a)], preds[(mname, b)]
            d = []
            for _ in range(reps):
                i = rng.integers(0, len(y), len(y))
                if y[i].min() == y[i].max():
                    continue
                d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"model": mname, "step": f"{b} → {a}",
                         "ΔAUC": roc_auc_score(y, pa) - roc_auc_score(y, pb), "95% CI low": lo, "95% CI high": hi})
    return pd.DataFrame(rows)


def k_robustness(U, fit, seed=S.SEED, ks=range(3, 9)):
    """Composition share of the peak-newcomer vs stayer gap when the number of segments changes."""
    rows = []
    ia, ib = (U.role == "Peak newcomers").to_numpy(), (U.role == "Stayers").to_numpy()
    y = U.retained.to_numpy()
    for kk in ks:
        lab = pd.Series(_fit_km(kk, fit.X, fit.w, seed).labels_, index=fit.prof.index).astype(str)
        seg_k = U.history.map({"No comments": "none", "Light history": "light"}).copy()
        seg_k.loc[fit.prof.index] = lab
        ck = seg_k.map({c: i for i, c in enumerate(sorted(seg_k.unique()))}).to_numpy()
        tot, comp, rate = kitagawa(ck[ia], y[ia], ck[ib], y[ib], ck.max() + 1)
        rows.append({"k": kk, "gap (pp)": 100 * tot, "composition (pp)": 100 * comp, "rate (pp)": 100 * rate,
                     "composition share of gap": comp / tot})
    return pd.DataFrame(rows)


# --- Whole pipeline ---------------------------------------------------------------------------
def run(out=S.OUT, auth_dir=None, save_dir=S.SEG_OUT, seed=S.SEED, verbose=True):
    """Recompute every who-stays table from the Drive inputs. Returns (tables, U, fit).

    Inputs: step5_groups.parquet, step5_hist.parquet, community_clusters.parquet and the monthly
    author files. Takes a few minutes, mostly the stability check and the retention models.
    """
    import os
    auth_dir = auth_dir or f"{out}/authors"
    rng = np.random.default_rng(seed)
    clusters, cl_names, crypto = load_clusters(f"{out}/community_clusters.parquet")
    act, active, heavy = load_months(auth_dir, needed_months())
    groups = pd.read_parquet(f"{out}/step5_groups.parquet")
    U, groups = user_table(groups, act, active, heavy)
    U, shares = profiles(U, groups, pd.read_parquet(f"{out}/step5_hist.parquet"), clusters, cl_names, crypto)
    fit = fit_segments(U, shares, cl_names, rng, seed)
    U = label_users(U, fit)
    if verbose:
        print(f"{len(U):,} users; {len(fit.prof):,} profiled; chosen k = {fit.k}")
    tables = {"k_selection": fit.selection, "segment_descriptions": describe(fit),
              "segment_profiles": profile_table(fit)}
    tables["segment_mix"] = segment_mix(U, fit.order, rng)
    tables["retention_by_segment"] = retention_by_segment(U, fit.order)
    tables["decomposition"] = decompose(U, fit.order, rng)
    N, feats = retention_features(U, shares, cl_names)
    models = retention_models(seed)
    tables["prediction_performance"], preds = predict_retention(N, feats, models)
    tables["prediction_gains"] = prediction_gains(N, preds, models, rng)
    tables["robustness_k"] = k_robustness(U, fit, seed)
    tables["segment_centroids"] = fit.centroids().reset_index()
    tables["retention_overall"] = (U.groupby("role").agg(users=("author", "size"), retained=("retained", "mean"))
                                     .reindex(S.ROLES).reset_index())
    hist_share = pd.crosstab(U.role, U.history, normalize="index").reindex(S.ROLES)
    tables["history_by_role"] = hist_share.reset_index()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(f"{save_dir}/{name}.csv", index=False)
    return tables, U, fit
