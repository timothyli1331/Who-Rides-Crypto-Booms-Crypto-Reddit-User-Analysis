"""Melitz-Polanec decomposition of the month-to-month change in the mean profile of active authors
(Waller & Anderson Fig. 4c analogue).

For consecutive months t-1, t with profiled active sets P: continuing C = P_t ∩ P_{t-1},
entrants E = P_t \\ P_{t-1}, exits X = P_{t-1} \\ P_t, and
  M_t − M_{t−1} = (C_t − C_{t−1})                                  existing users changing
                + Σ_type s_type,t (E_type,t − C_t)                   entry, by label in month t
                − s_X,t−1 (X_t−1 − C_{t−1})                          exit
Entrant types are the month-t labels (newcomer, recent joiner, returner) and 'intermittent'
(a stayer who skipped t−1). The identity is exact; ``check`` is the remainder.
"""
import pandas as pd

from . import settings as S
from .labels import mname

TERMS = ["within", "newcomer", "recent joiner", "returner", "intermittent", "exit"]


def decompose(prof, act, dims=S.DIMS):
    p = prof[list(dims)].join(act.set_index(["author", "month"])[["status", "k"]], how="inner").reset_index()
    by_k = {k: g.set_index("author") for k, g in p.groupby("k")}
    ks = sorted(by_k)
    rows = []
    for k0, k1 in zip(ks[:-1], ks[1:]):
        if k1 != k0 + 1:
            continue
        a, b = by_k[k0], by_k[k1]
        cont = a.index.intersection(b.index)
        ent, ext = b.loc[b.index.difference(a.index)], a.loc[a.index.difference(b.index)]
        mC1, mC0 = b.loc[cont, list(dims)].mean(), a.loc[cont, list(dims)].mean()
        etype = ent.status.replace({"stayer": "intermittent"})
        terms = {"within": mC1 - mC0}
        counts = {"n_t": len(b), "n_continuing": len(cont), "n_exit": len(ext)}
        for t in ["newcomer", "recent joiner", "returner", "intermittent"]:
            g = ent[etype == t]
            counts["n_" + t] = len(g)
            terms[t] = (len(g) / len(b)) * (g[list(dims)].mean() - mC1) if len(g) else 0 * mC1
        terms["exit"] = -(len(ext) / len(a)) * (ext[list(dims)].mean() - mC0) if len(ext) else 0 * mC0
        level, change = b[list(dims)].mean(), b[list(dims)].mean() - a[list(dims)].mean()
        for d in dims:
            rows.append({"month": mname(k1), "dim": d, "level": level[d], "change": change[d],
                         **{t: v[d] for t, v in terms.items()}, **counts})
    out = pd.DataFrame(rows)
    out["check"] = out.change - out[TERMS].sum(axis=1)
    return out


def period_totals(dec, periods=S.PERIODS):
    """Monthly terms summed over each named period (Fig. 4c-style bars)."""
    cols = ["change"] + TERMS
    out = [dec[dec.month.between(a, b)].groupby("dim")[cols].sum().reset_index().assign(period=name)
           for name, (a, b) in periods.items()]
    return pd.concat(out, ignore_index=True)
