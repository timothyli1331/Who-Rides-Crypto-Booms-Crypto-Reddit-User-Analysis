"""Figures for Part IV. Every function takes result tables (saved or recomputed) and returns the
figure. Figures are only written to disk when ``SAVE_DIR`` is set, as in Part III."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..plots import GRID, INK, MUTED, save as _group_save
from . import settings as S

SAVE_DIR = None          # e.g. f"{OUT}/figures"; None = show only

# Part III's role colours (peak orange, calm green, stayers blue, returners gold) plus purple for
# recent joiners; checked for colour-vision deficiency in stacking order. Gold is low-contrast on
# white, so every figure also labels groups in a legend or table.
COL = {"newcomer": "#eb6834", "recent joiner": "#8a5cf5", "returner": "#d9b300", "stayer": "#2a78d6",
       "peak newcomer": "#eb6834", "calm newcomer": "#1baf7a", "churn": "#a3a29c"}
LAB = {"newcomer": "Newcomers", "recent joiner": "Recent joiners", "returner": "Returners", "stayer": "Stayers"}
DLAB = {"age": "Age (older →)", "gender": "Gender (feminine →)", "partisan": "Partisan (right →)",
        "affluence": "Affluence (affluent →)", "edginess": "Edginess (edgier →)"}
BANDS = [("2017-04-01", "2018-01-31", "2017 run-up"), ("2020-10-01", "2021-05-31", "2021 run-up"),
         ("2021-08-01", "2021-11-30", "late-2021 peak")]


def save(fig, name):
    return _group_save(fig, name if SAVE_DIR else None, fig_dir=SAVE_DIR or ".")


def _ts(idx):
    return pd.to_datetime(pd.Index(idx) + "-01")


def _shade(ax, label=True):
    for a, b, name in BANDS:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=MUTED, alpha=0.08, lw=0)
        if label:
            ax.text(pd.Timestamp(a), 1.0, f" {name}", transform=ax.get_xaxis_transform(), va="bottom",
                    fontsize=8, color=MUTED)


def composition(comp, name="p4_composition"):
    """Stacked active authors by label, and newcomer / recent-joiner / returner shares."""
    c = comp.set_index("month")
    x = _ts(c.index)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    bottom = np.zeros(len(c))
    for s in ["stayer", "returner", "recent joiner", "newcomer"]:
        a1.fill_between(x, bottom / 1e3, (bottom + c[s]) / 1e3, color=COL[s], lw=0, label=LAB[s], step="mid")
        bottom = bottom + c[s].to_numpy()
    a1.set_ylabel("Active authors (thousands)")
    a1.set_title("Who is active in the tracked crypto subreddits each month", pad=16)
    a1.legend(loc="upper left", ncol=4, fontsize=8.5)
    _shade(a1)
    for s in ["newcomer", "recent joiner", "returner"]:
        a2.plot(x, c["share_" + s], color=COL[s], lw=2, label=LAB[s])
    a2.set(ylabel="Share of active authors", ylim=(0, None))
    a2.legend(loc="upper left", fontsize=8.5, ncol=3)
    _shade(a2, label=False)
    a2.xaxis.set_major_locator(mdates.YearLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return save(fig, name)


def window_followup(follow, counts, name="p4_window_followup"):
    """Share of each group commenting in each calendar month after each peak window."""
    wins = list(dict.fromkeys(follow.window))
    fig, axes = plt.subplots(1, len(wins), figsize=(4.2 * len(wins), 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    n = counts.set_index(["window", "status"]).authors
    for ax, w in zip(axes, wins):
        f = follow[follow.window == w].pivot(index="month", columns="status", values="active_share")
        for s in ["stayer", "recent joiner", "returner", "newcomer"]:
            ax.plot(_ts(f.index), f[s], color=COL[s], lw=2, label=f"{LAB[s]} ({n[(w, s)]:,})")
        ax.set(title=w, ylim=(0, follow.active_share.max() * 1.05))
        ax.legend(fontsize=7.5, loc="upper right")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axes[0].set_ylabel("Share commenting in tracked subreddits")
    fig.tight_layout()
    return save(fig, name)


def role_profiles(means, dims=S.DIMS, name="p4_role_profiles"):
    """Step 5 roles: mean community z-score per dimension with 95% CIs."""
    order = ["peak newcomer", "returner", "stayer", "calm newcomer"]
    m = means.set_index(["role", "dimension"])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for o, off in zip(order, [-0.27, -0.09, 0.09, 0.27]):
        mu = np.array([m.loc[(o, d), "mean"] for d in dims])
        se = np.array([m.loc[(o, d), "sem"] for d in dims])
        nn = int(m.loc[(o, dims[0]), "n"])
        ax.errorbar(mu, np.arange(len(dims)) + off, xerr=1.96 * se, fmt="o", ms=5, capsize=3,
                    color=COL[o if o in COL else o], label=f"{o.capitalize()}s (n={nn:,})")
    ax.axvline(0, color="gray", lw=.8, ls="--")
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels([DLAB[d] for d in dims])
    ax.invert_yaxis()
    ax.set(xlabel="Mean community z-score (0 = average Reddit community)",
           title="Social profile outside crypto by role (Step 5, 95% CI)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    fig.tight_layout()
    return save(fig, name)


def entry_retention(gaps, horizons=(6, 12), name="p4_entry_retention"):
    """Retention difference vs r/Bitcoin entrants in the same entry month, with 95% CIs."""
    fig, axes = plt.subplots(1, len(horizons), figsize=(5 * len(horizons), 3.8), sharey=True)
    order = gaps[gaps.h == horizons[0]].sort_values("diff").entry_sub.tolist()
    meme = {"dogecoin", "satoshistreetbets", "cryptomoonshots"}
    for ax, h in zip(np.atleast_1d(axes), horizons):
        g = gaps[gaps.h == h].set_index("entry_sub").reindex(order)
        y = np.arange(len(g))
        c = [COL["newcomer"] if s in meme else COL["stayer"] for s in g.index]
        ax.hlines(y, g.lo * 100, g.hi * 100, color=c, lw=2)
        ax.scatter(g["diff"] * 100, y, color=c, s=36, zorder=3)
        ax.axvline(0, color="gray", lw=.8, ls="--")
        ax.set(title=f"Active {h} months later (r/Bitcoin entrants: {g.ref_rate.iloc[0]:.1%})",
               xlabel="Difference vs r/Bitcoin entrants, same entry month (pp)")
    np.atleast_1d(axes)[0].set_yticks(range(len(order)))
    np.atleast_1d(axes)[0].set_yticklabels([f"r/{s}" for s in order])
    fig.tight_layout()
    return save(fig, name)


def origins(clusters, top=8, bottom=6, name="p4_origins"):
    """Topic clusters over- and under-represented before entry, one panel per comparison."""
    comps = list(dict.fromkeys(clusters.comparison))
    fig, axes = plt.subplots(1, len(comps), figsize=(5.6 * len(comps), 4.8))
    for ax, cmp_ in zip(np.atleast_1d(axes), comps):
        t = clusters[clusters.comparison == cmp_].sort_values("lift", ascending=False)
        s = pd.concat([t.head(top), t.tail(bottom)]).iloc[::-1]
        y = np.arange(len(s))
        c = [COL["newcomer"] if v > 1 else COL["stayer"] for v in s.lift]
        ax.hlines(y, s.lo, s.hi, color=c, lw=2)
        ax.scatter(s.lift, y, color=c, s=30, zorder=3)
        ax.axvline(1, color="gray", lw=.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4])
        ax.set_xticklabels(["¼×", "½×", "1×", "2×", "4×"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(0.12, 6)
        ax.set_yticks(y)
        ax.set_yticklabels(s.cluster, fontsize=8)
        ax.set(title=cmp_, xlabel="Lift in share of comments (95% CI)")
    fig.suptitle("Communities over- and under-represented before entry (crypto communities excluded)", y=1.02)
    fig.tight_layout()
    return save(fig, name)


def destinations(dest, name="p4_destinations"):
    """Where the 2016 calm cohort was 12-16 months after entry."""
    from .origins import CATEGORIES
    cols = ["active on Reddit before entry", "not active before entry"]
    t = dest.set_index("category").reindex(CATEGORIES)[cols]
    colors = [COL["stayer"], "#5f9be6", COL["returner"], COL["newcomer"], COL["churn"]]
    fig, ax = plt.subplots(figsize=(8, 2.7))
    for i, col in enumerate(cols):
        left = 0
        for cat, c in zip(CATEGORIES, colors):
            v = t.loc[cat, col]
            ax.barh(i, v, left=left, color=c, edgecolor="white", lw=2, label=cat if i == 0 else None)
            if v > 0.06:
                ax.text(left + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if c != COL["returner"] else INK)
            left += v
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Active on Reddit\nbefore entry", "Not active\nbefore entry"])
    ax.set(xlim=(0, 1), xlabel="Share of 2016 calm newcomers, Aug–Oct 2017",
           title="Where the 2016 cohort was 12–16 months later")
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.38), frameon=False)
    ax.grid(False)
    fig.tight_layout()
    return save(fig, name)


def decomposition(monthly, periods, dims=("age", "edginess"), title=None, name="p4_decomposition"):
    """Fig. 4c analogue: the level of the mean profile, and each period's change split by source."""
    fig, axes = plt.subplots(2, len(dims), figsize=(5.4 * len(dims), 6.6), gridspec_kw={"height_ratios": [1, 1.2]})
    axes = np.atleast_2d(axes).reshape(2, len(dims))
    parts = [("within", "Existing users changing", COL["stayer"]), ("newcomer", "Newcomers", COL["newcomer"]),
             ("recent joiner", "Recent joiners", COL["recent joiner"]), ("returner", "Returners", COL["returner"]),
             ("churn", "Other churn (intermittent + exits)", COL["churn"])]
    pnames = list(dict.fromkeys(periods.period))
    for j, d in enumerate(dims):
        m = monthly[monthly.dim == d].set_index("month")
        ax = axes[0, j]
        ax.plot(_ts(m.index), m.level, color=INK, lw=1.8)
        _shade(ax, label=False)
        ax.set(title=DLAB[d], ylabel="Mean profile of active authors" if j == 0 else None)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax = axes[1, j]
        t = periods[periods.dim == d].set_index("period").reindex(pnames)
        t["churn"] = t.intermittent + t.exit
        x, w = np.arange(len(t)), 0.16
        for i, (c, lab, col) in enumerate(parts):
            ax.bar(x + (i - 2) * w, t[c], width=w, color=col, label=lab, edgecolor="white", lw=0.8)
        ax.scatter(x, t.change, marker="D", color=INK, s=30, zorder=3, label="Total change")
        ax.axhline(0, color=MUTED, lw=.8)
        ax.set_xticks(x)
        ax.set_xticklabels(pnames, fontsize=7.5)
        if j == 0:
            ax.set_ylabel("Contribution to change (z-score units)")
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title or "What moved the average profile of active authors", y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, name)
