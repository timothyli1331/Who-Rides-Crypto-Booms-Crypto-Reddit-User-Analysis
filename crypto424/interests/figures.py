"""Figures for Part III. Every function takes the result tables (saved or recomputed) and returns the
figure. Figures are only written to disk when ``SAVE_DIR`` is set (the notebook sets it when
recomputing), so the default saved-results path never creates folders on Drive."""
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from ..plots import GRID, INK, MUTED, save as _group_save
from . import settings as S

SAVE_DIR = None          # e.g. f"{OUT}/figures"; None = show only


def save(fig, name):
    return _group_save(fig, name if SAVE_DIR else None, fig_dir=SAVE_DIR or ".")

# Group colours (peak orange, calm green, existing blue) plus gold; checked for colour-vision
# deficiency in every pairing. Calm periods are green/blue, run-ups orange/gold.
ROLE_COL = {"Peak newcomers": "#eb6834", "Calm newcomers": "#1baf7a", "Stayers": "#2a78d6", "Returners": "#d9b300"}
PERIOD_COL = {"2016 calm": "#1baf7a", "2017 run-up": "#eb6834", "2019 calm": "#2a78d6", "2021 run-up": "#d9b300",
              "2017 run-up vs 2016 calm": "#eb6834", "2021 run-up vs 2019 calm": "#d9b300"}
SETTING_COL = {"in-period CV": "#2a78d6", "in-period CV, equal n": "#1baf7a", "2017 model": "#d9b300"}
MODEL_ORDER = ["Activity only", "Segment + activity", "Interest profile (L1 logistic)",
               "Interest profile (boosted trees)"]


def _style(ax, xlabel=None):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)


def _legend_below(ax, labels=None, n=3):
    """Legend in its own strip under the plot, so it never covers data."""
    h, l = ax.get_legend_handles_labels()
    fig = ax.figure
    fig.legend(h, labels or l, frameon=False, fontsize=8.5, ncol=n, loc="lower left",
               bbox_to_anchor=(0.01, 0.0), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.6 / fig.get_figheight(), 1, 1))


def _dot_rows(ax, df, cats, groups, val, lo, hi, colors, key="cohort", scale=1.0):
    off = np.linspace(-0.22, 0.22, len(groups)) if len(groups) > 1 else [0]
    for g, o in zip(groups, off):
        d = df[df[key] == g].set_index("segment").reindex(cats)
        y = np.arange(len(cats))[::-1] - o                      # first group on top, as in the legend
        ax.hlines(y, d[lo] * scale, d[hi] * scale, color=colors[g], lw=2, alpha=0.6)
        ax.plot(d[val] * scale, y, "o", ms=7, color=colors[g], mec="white", mew=1.5, label=g)
    ax.set_yticks(np.arange(len(cats))[::-1])
    ax.set_yticklabels(cats, color=INK, fontsize=9)


def _order(df, col="segment", first=("All",), last=(S.LIGHT, S.NO_COMMENTS, S.LIGHT_JOIN)):
    seen = list(dict.fromkeys(df[col]))
    return ([c for c in first if c in seen] + [c for c in seen if c not in first and c not in last]
            + [c for c in last if c in seen])


# --- Who stays ------------------------------------------------------------------------------
def segment_profiles(prof, name="p3_segment_profiles"):
    """Heatmap: average share of each segment's comments in the clusters that define the segments."""
    M = prof.set_index("segment").drop(columns="users")
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(M.shape[0]), [f"{s} (n={n:,})" for s, n in zip(M.index, prof.users)])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.3 else "#222222")
    ax.spines[:].set_visible(False)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, format=lambda x, _: f"{x:.0%}").outline.set_visible(False)
    ax.set_title("What each segment talked about before crypto (share of non-crypto comments)", loc="left", fontsize=11)
    fig.tight_layout()
    return save(fig, name)


def _role_panel(ax, df, value, roles, cats, title, xlabel, legend_loc="upper right"):
    ys = np.arange(len(cats))[::-1]
    off = np.linspace(-0.27, 0.27, len(roles))
    for k, role in enumerate(roles):
        d = df[df.role == role].set_index("segment").reindex(cats)
        ax.errorbar(d[value], ys + off[k], xerr=[d[value] - d.lo, d.hi - d[value]], fmt="o", ms=5.5,
                    color=ROLE_COL[role], ecolor=ROLE_COL[role], elinewidth=1.6, capsize=0, label=role,
                    markeredgecolor="white", markeredgewidth=0.8)
    ax.set_yticks(ys, cats)
    for y in ys[::2]:
        ax.axhspan(y - 0.5, y + 0.5, color="#f3f3f1", zorder=0, lw=0)
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc=legend_loc, fontsize=9)


def segment_mix(mix, name="p3_segment_mix"):
    cats = list(dict.fromkeys(mix.segment))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    _role_panel(ax, mix, "share", S.ROLES, cats, "Where each group came from on Reddit, 3 months before entry",
                "Share of the group (95% bootstrap CI)")
    fig.tight_layout()
    return save(fig, name)


def retention_by_segment(ret, stayers_overall, name="p3_retention_by_segment"):
    cats = list(dict.fromkeys(ret.segment))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    _role_panel(ax, ret, "retained", ["Peak newcomers", "Calm newcomers", "Returners"], cats,
                "Retention barely differs by where newcomers came from", "Active again in months 4–6 (95% CI)",
                legend_loc="center right")
    ax.axvline(stayers_overall, color=ROLE_COL["Stayers"], lw=1.4, ls="--")
    ax.text(stayers_overall, len(cats) - 0.45, " stayers overall", color="#333333", fontsize=8.5, va="bottom")
    fig.tight_layout()
    return save(fig, name)


def decomposition_prediction(dec, perf, name="p3_decomposition_prediction"):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    comps = list(dict.fromkeys(dec.comparison))
    for i, c in enumerate(comps):
        d = dec[dec.comparison == c].set_index("part")
        for j, (part, colr) in enumerate([("composition", "#84b9f3"), ("rate", "#1757ac")]):
            yy = i + (j - 0.5) * 0.38
            v = d.loc[part, "pp"]
            ax.barh(yy, v, height=0.34, color=colr, label=part if i == 0 else None)
            ax.plot([d.loc[part, "lo"], d.loc[part, "hi"]], [yy, yy], color="#333333", lw=1.1)
            ax.text(min(v, d.loc[part, "lo"]) - 1.5, yy, f"{v:+.1f}", ha="right", va="center", fontsize=8.5,
                    color="#333333")
    labels = [f"{c.split(' − ')[0]} vs {c.split(' − ')[1].lower()}\n(gap "
              f"{dec[(dec.comparison == c) & (dec.part == 'total gap')].pp.iloc[0]:+.1f} pp)" for c in comps]
    ax.set_yticks(range(len(comps)), labels, fontsize=9)
    ax.axvline(0, color="#9c9c9c", lw=0.8)
    ax.set_xlim(min(-52, dec.lo.min() - 6), 4)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Contribution to the retention gap (percentage points, 95% CI)")
    ax.set_title("Retention gaps come from behavior, not from segment mix", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="center left")
    ax = axes[1]
    fs = list(dict.fromkeys(perf.features))
    for k, (mname, colr) in enumerate([("Logistic (L1)", "#2a78d6"), ("Boosted trees", "#eb6834")]):
        v = perf[perf.model == mname].set_index("features").loc[fs, "AUC"]
        ax.plot(range(len(fs)), v.values, "-o", color=colr, lw=2, ms=7, label=mname, markeredgecolor="white")
        for x, val in enumerate(v.values):
            ax.text(x, val + (0.0025 if k == 0 else -0.0025), f"{val:.3f}", ha="center",
                    va="bottom" if k == 0 else "top", fontsize=8.5, color="#333333")
    lo, hi = perf.AUC.min(), perf.AUC.max()
    ax.set_ylim(lo - 0.015, hi + 0.015)
    ax.set_xlim(-0.35, len(fs) - 0.65)
    ax.set_xticks(range(len(fs)), fs)
    ax.set_ylabel("Out-of-fold AUC")
    ax.grid(axis="x", visible=False)
    ax.set_title("Pre-entry interests add almost nothing to prediction", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    return save(fig, name)


# --- Who joins ------------------------------------------------------------------------------
def join_rates(rates, name="p3_join_rate_by_segment"):
    cats = _order(rates)
    groups = list(dict.fromkeys(rates.cohort))
    fig, ax = plt.subplots(figsize=(7.5, (0.42 + 0.06 * len(groups)) * len(cats) + 1.9))
    _dot_rows(ax, rates, cats, groups, "join_rate", "ci_low", "ci_high", PERIOD_COL, scale=100)
    _style(ax, "Joined the tracked crypto subs within 9 months (% of panel users, 95% CI)")
    ax.set_title("Who arrives: join rate by pre-period interest segment", loc="left", color=INK, fontsize=11)
    _legend_below(ax, n=len(groups))
    return save(fig, name)


def runup_vs_calm(rr, min_calm_joiners=5, name="p3_runup_vs_calm"):
    rt = rr[rr.calm_joined >= min_calm_joiners] if "calm_joined" in rr else rr   # summary tables are pre-filtered
    cats = _order(rt)
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(cats) + 1.9))
    _dot_rows(ax, rt, cats, list(dict.fromkeys(rt.cohort)), "ratio", "ci_low", "ci_high", PERIOD_COL)
    ax.set_xscale("log")
    ax.minorticks_off()
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if rt.ci_low.min() / 1.5 <= t <= rt.ci_high.max() * 1.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"×{t}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if (rt.segment == "All").any():
        ax.axvline(float(rt[rt.segment == "All"].ratio.mean()), color=MUTED, lw=1, ls=":")
    _style(ax, "Join rate in the run-up ÷ join rate in the calm period before it (log scale, 95% CI; dotted = all users)")
    ax.set_title("Who the run-up adds: rise in joining by segment", loc="left", color=INK, fontsize=11)
    _legend_below(ax, n=2)
    return save(fig, name)


def relative_rates(rel, name="p3_relative_join_rates"):
    """Each segment's join rate relative to its period's average (1 = average)."""
    cats = _order(rel)
    groups = [g for g in PERIOD_COL if g in set(rel.cohort)]
    fig, ax = plt.subplots(figsize=(7.5, (0.42 + 0.06 * len(groups)) * len(cats) + 1.9))
    off = np.linspace(-0.22, 0.22, len(groups))
    for g, o in zip(groups, off):
        d = rel[rel.cohort == g].set_index("segment").reindex(cats)
        ax.plot(d.relative_to_all, np.arange(len(cats))[::-1] - o, "o", ms=7, color=PERIOD_COL[g], mec="white",
                mew=1.5, label=g)
    ax.axvline(1, color=MUTED, lw=1, ls=":")
    ax.set_yticks(np.arange(len(cats))[::-1])
    ax.set_yticklabels(cats, color=INK, fontsize=9)
    _style(ax, "Join rate relative to the period average (1 = average)")
    ax.set_title("Who arrives: the same segments lead in calm and run-up periods", loc="left", color=INK, fontsize=11)
    _legend_below(ax, n=len(groups))
    return save(fig, name)


def monthly_hazard(haz, name="p3_monthly_hazard"):
    hz = haz[haz.segment == "All"]
    groups = [g for g in S.COHORTS if g in set(hz.cohort)]
    nc = 2 if len(groups) == 4 else len(groups)
    nr = int(np.ceil(len(groups) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.0 * nr), sharey=True, squeeze=False)
    for ax, g in zip(axes.flat, groups):
        d = hz[hz.cohort == g]
        ax.plot(d.month_index, d.hazard_per_1000, "-o", color=PERIOD_COL[g], lw=2, ms=6, mec="white", mew=1.2)
        ax.set_xticks(d.month_index)
        ax.set_xticklabels([pd.Period(m, "M").strftime("%b\n%y") for m in d.month], fontsize=8)
        _style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_title(g, loc="left", color=INK, fontsize=10)
    for row in axes:
        row[0].set_ylabel("New joiners per 1,000 at risk", color=MUTED, fontsize=9)
    fig.suptitle("When they arrive: monthly joining rate among panel users", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    return save(fig, name)


def peak_share(peak, min_joiners=10, name="p3_peak_share"):
    pk = peak[peak.joiners >= min_joiners]
    cats = _order(pk)
    groups = [g for g in S.COHORTS if g in set(pk.cohort)]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(cats) + 1.9))
    _dot_rows(ax, pk, cats, groups, "peak_share", "ci_low", "ci_high", PERIOD_COL, scale=100)
    _style(ax, "Share of each segment's joiners who arrived in the peak months (%, 95% CI)")
    ax.set_title("Timing: joiners arriving at the price peak, by segment", loc="left", color=INK, fontsize=11)
    _legend_below(ax, n=len(groups))
    return save(fig, name)


def model_performance(perf, train=S.TRAIN, name="p3_model_performance"):
    pf = perf.dropna(subset=["auc"]).copy()
    pf["cohort"] = pf.test.map(lambda t: t.split("test ")[-1] if "test " in t else train)
    pf["segment"] = pf.model
    groups = list(dict.fromkeys(pf.cohort))
    fig, ax = plt.subplots(figsize=(7.5, 3.2 + 0.25 * len(groups)))
    _dot_rows(ax, pf, [m for m in MODEL_ORDER if m in set(pf.model)], groups, "auc", "auc_ci_low", "auc_ci_high",
              PERIOD_COL)
    ax.axvline(0.5, color=MUTED, lw=1, ls=":")
    _style(ax, "AUC (0.5 = chance), 95% bootstrap CI")
    ax.set_title("Predicting who joins: model performance", loc="left", color=INK, fontsize=11)
    _legend_below(ax, [f"{g} ({'5-fold CV' if g == train else 'trained on 2017'})" for g in groups], n=2)
    return save(fig, name)


ACTIVITY_FEATURES = {"Comments (log)", "Subreddits (log)", "Active months (of 3)", "Share in small subs",
                     "Light history (<5 comments)"}


def interest_odds(coefs, k=10, name="p3_interest_odds"):
    """Strongest topic predictors of joining (activity terms are listed separately in the table)."""
    cf = coefs[(coefs.coef_per_sd != 0) & ~coefs.feature.isin(ACTIVITY_FEATURES)]
    cf = pd.concat([cf.head(k), cf.tail(k)]).drop_duplicates().sort_values("coef_per_sd")
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(cf) + 1.3))
    ax.barh(np.arange(len(cf)), cf.odds_ratio_per_sd - 1, left=1, height=0.6,
            color=np.where(cf.coef_per_sd > 0, "#2a78d6", "#eb6834"))
    ax.axvline(1, color=MUTED, lw=1)
    ax.set_yticks(np.arange(len(cf)))
    ax.set_yticklabels(cf.feature, color=INK, fontsize=9)
    _style(ax, "Odds ratio for joining per 1 SD more of this topic, holding activity fixed (L1 logistic, 2017)")
    ax.set_title("Which interests predict joining", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    return save(fig, name)


def interest_gain(gains, name="p3_interest_gain"):
    order = list(dict.fromkeys(gains.cohort))
    order = [c for c in S.COHORTS if c in order]
    settings = [s for s in SETTING_COL if s in set(gains.setting)]
    fig, ax = plt.subplots(figsize=(7.5, 0.75 * len(order) + 1.9))
    off = dict(zip(settings, np.linspace(-0.22, 0.22, len(settings))))
    for s in settings:
        g = gains[gains.setting == s].set_index("cohort").reindex(order)
        y = np.arange(len(order))[::-1] - off[s]
        ax.hlines(y, g.ci_low, g.ci_high, color=SETTING_COL[s], lw=2, alpha=0.6)
        ax.plot(g.gain, y, "o", ms=7, color=SETTING_COL[s], mec="white", mew=1.5, label=s)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(np.arange(len(order))[::-1])
    ax.set_yticklabels(order, color=INK, fontsize=9.5)
    _style(ax, "AUC gain from interests over activity alone (95% bootstrap CI)")
    ax.set_title("How much interests help predict who joins, by period", loc="left", color=INK, fontsize=11)
    _legend_below(ax, n=3)
    return save(fig, name)
