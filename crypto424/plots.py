"""Figure style and every figure in the project. Each function returns the figure and,
if `name` is given, saves it as FIG/<name>.png."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .config import BUBBLE_PERIODS, DIMS, FIG, TEST_WINDOWS
from .placebo import empirical_p

COL = {"existing": "#2a78d6", "peak_new": "#eb6834", "calm_new": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e6e5e1"
LAB = {"existing": "Existing users",
       "peak_new": "Peak newcomers (Nov 2017–Jan 2018)",
       "calm_new": "Calm newcomers (Jun–Aug 2016)"}
ORDER = ["existing", "peak_new", "calm_new"]
DLAB = {"age": "Age (older →)", "gender": "Gender (feminine →)", "partisan": "Partisan (right →)",
        "affluence": "Affluence (affluent →)", "edginess": "Edginess (edgier →)"}
PEAK = ("2017-11-01", "2018-01-31")
CALM = ("2016-06-01", "2016-08-31")
COL_TEST = {"2017 peak (Nov 17–Jan 18)": "#eb6834", "2021 peak (Sep–Nov 21)": "#b84a1f"}


def setup(fig_dir=FIG):
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "legend.frameon": False})


def save(fig, name, fig_dir=FIG, show=True):
    if name:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(f"{fig_dir}/{name}.png", bbox_inches="tight", dpi=200)
    if show:
        plt.show()
    return fig


def shade_windows(ax, label=True):
    for (a, b), g, name in [(CALM, "calm_new", "calm"), (PEAK, "peak_new", "peak")]:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=COL[g], alpha=0.12, lw=0)
        if label:
            ax.text(pd.Timestamp(a), 0.02, f" {name}", transform=ax.get_xaxis_transform(),
                    va="bottom", fontsize=8, color=MUTED)


def raw_retention(table, peak_col="peak", calm_col="calm", name="fig1_raw_retention"):
    """table: DataFrame indexed by horizon with peak and calm retention columns."""
    h = list(table.index)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(h, table[peak_col], "o-", color=COL["peak_new"], lw=2, label=LAB["peak_new"])
    ax.plot(h, table[calm_col], "o-", color=COL["calm_new"], lw=2, label=LAB["calm_new"])
    ax.annotate("calm cohort reactivates\nduring 2017 run-up", xy=(h[-1], table[calm_col].iloc[-1]),
                xytext=(7.3, 0.17), arrowprops=dict(arrowstyle="->", color="gray"), color="gray", fontsize=9)
    ax.set(xticks=h, xlabel="Months after cohort window", ylabel="Share active in tracked subreddits",
           title="Raw retention: peak vs calm newcomers")
    ax.legend(frameon=False)
    return save(fig, name)


def group_means(user, dims=DIMS, name="fig4_group_means"):
    """Mean community z-score per group with 95% CIs."""
    fig, ax = plt.subplots(figsize=(7, 4))
    off = {"existing": -0.22, "peak_new": 0, "calm_new": 0.22}
    for g in ORDER:
        d = user[user.group == g]
        m, se = d[dims].mean(), d[dims].sem()
        ax.errorbar(m, np.arange(len(dims)) + off[g], xerr=1.96 * se, fmt="o", color=COL[g],
                    capsize=3, label=LAB[g])
    ax.axvline(0, color="gray", lw=.8, ls="--")
    ax.set_yticks(range(len(dims)))
    ax.set_yticklabels([DLAB[k] for k in dims])
    ax.invert_yaxis()
    ax.set(xlabel="Mean community z-score (0 = average Reddit community)",
           title="Social profile from activity outside crypto (95% CI)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    return save(fig, name)


def placebo(pw, h=6, tests=TEST_WINDOWS, name="fig_placebo_windows"):
    """Ratio over time (left) and the strict placebo distribution with the test windows (right)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2, 1]})
    a1.plot(pd.to_datetime(pw.start), pw[f"ratio_{h}"], color=MUTED, lw=1.5)
    for a, b in BUBBLE_PERIODS:
        a1.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.offsets.MonthEnd(0), color="#eb6834", alpha=0.10, lw=0)
    by_start = pw.set_index("start")
    for label, start in tests.items():
        v = by_start.loc[start, f"ratio_{h}"]
        if not np.isnan(v):
            a1.plot(pd.Timestamp(start), v, "o", ms=9, color=COL_TEST.get(label, INK), mec="white",
                    mew=1.5, label=label)
    a1.set(title=f"Newcomers ÷ existing users, {h} months after each 3-month window",
           xlabel="Window start", ylabel="Active-share ratio", ylim=(0, None))
    a1.legend(frameon=False, fontsize=8)

    ref = pw.loc[pw.pool_strict, f"ratio_{h}"].dropna()
    a2.hist(ref, bins=20, color="#c9c8c3")
    for label, start in tests.items():
        v = by_start.loc[start, f"ratio_{h}"]
        if not np.isnan(v):
            a2.axvline(v, color=COL_TEST.get(label, INK), lw=2)
            a2.text(v, a2.get_ylim()[1] * 0.92, f" p={empirical_p(v, ref):.3f}",
                    color=COL_TEST.get(label, INK), fontsize=8)
    a2.set(title=f"Placebo windows (strict pool, n={len(ref)})", xlabel="Active-share ratio", ylabel="Windows")
    return save(fig, name)


# --- DAG -------------------------------------------------------------------------------
DAG_NODES = {   # name: (x, y, label, style)
    "C": (0.12, 0.78, "User type\n(first-month intensity,\n# subreddits, entry sub)", "measured"),
    "U": (0.12, 0.30, "Unmeasured motivation\n(curiosity vs speculation)", "unmeasured"),
    "T": (0.42, 0.54, "Joined during\na bubble", "treatment"),
    "M": (0.66, 0.30, "Market after entry\n(crash) — proxied by\nstayers' activity", "mediator"),
    "Y": (0.87, 0.54, "Still active\nh months later", "outcome"),
    "S": (0.66, 0.86, "Platform trends,\nseason", "measured"),
    "K": (0.42, 0.10, "Scoreable\n(≥5 scored comments)", "collider"),
}
DAG_EDGES = [("C", "T"), ("C", "Y"), ("U", "T"), ("U", "Y"), ("T", "Y"), ("T", "M"), ("M", "Y"),
             ("S", "T"), ("S", "Y"), ("T", "K"), ("C", "K")]
DAG_STYLE = {"treatment": ("#fde3d6", "#eb6834", "-"), "outcome": ("#d9e7f7", "#2a78d6", "-"),
             "measured": ("#efefec", "#6b6a66", "-"), "unmeasured": ("#ffffff", "#6b6a66", "--"),
             "mediator": ("#fff4d6", "#c99a1e", "-"), "collider": ("#f3e6f7", "#8a4fa3", "-")}


def dag(nodes=DAG_NODES, edges=DAG_EDGES, name="fig_dag"):
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.04, 1)
    ax.axis("off")
    W, H = 0.20, 0.14
    for x, y, lab, st in nodes.values():
        fc, ec, ls = DAG_STYLE[st]
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.012,rounding_size=0.02",
                                    fc=fc, ec=ec, lw=1.8, ls=ls, zorder=2))
        ax.text(x, y, lab, ha="center", va="center", fontsize=9, zorder=3)

    def edge_pt(a, b):   # point on box a's border toward b
        (x1, y1), (x2, y2) = nodes[a][:2], nodes[b][:2]
        dx, dy = x2 - x1, y2 - y1
        s = min((W / 2 + 0.012) / abs(dx) if dx else 9, (H / 2 + 0.012) / abs(dy) if dy else 9)
        return x1 + dx * s, y1 + dy * s

    for a, b in edges:
        main = (a, b) == ("T", "Y")
        ax.add_patch(FancyArrowPatch(edge_pt(a, b), edge_pt(b, a), arrowstyle="-|>", mutation_scale=14,
                                     lw=2.2 if main else 1.3, color="#eb6834" if main else "#4a4945",
                                     ls="--" if "U" in (a, b) else "-", zorder=1))
    ax.text(0.645, 0.548, "direct effect", fontsize=8, color="#eb6834", ha="center", va="bottom")
    ax.text(0.5, -0.02, "Solid border = measured · dashed = unmeasured · purple = collider (don't condition on it) · "
            "yellow = mediator", ha="center", fontsize=8, color=MUTED)
    ax.set_title("Causal assumptions: bubble timing and newcomer retention", loc="left", fontsize=12)
    return save(fig, name)
