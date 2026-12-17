"""Packaged Part III results: the tables from the reported runs (Dec 2026), checked on load.

``load()`` verifies every file against ``resources/saved/manifest.json`` (SHA-256) and returns a
dict of DataFrames. ``validate()`` cross-checks the tables against each other (for example, that
each Kitagawa decomposition adds up and each join rate equals joiners / users). Nothing here reads
Drive, downloads or fits.

Who stays (Step 5 users; run of segments.run() on the group's Drive inputs):
  k_selection, segment_descriptions, segment_profiles, segment_centroids, history_by_role,
  segment_mix, retention_overall, retention_by_segment, decomposition, prediction_performance,
  prediction_gains, robustness_k
Who joins (1-in-50 panel; Adroit run of the same code as joining.run()):
  join_rate_by_segment, runup_vs_calm, prediction_performance_join, auc_gains_cv, l1_coefficients,
  monthly_hazard, peak_share_by_segment, gain_tests, gain_comparisons
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "resources" / "saved"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root=ROOT):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    tables = {}
    for name, expected in manifest["files_sha256"].items():
        path = root / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError("Missing or changed Part III result file: " + name)
        tables[name.removesuffix(".csv")] = pd.read_csv(path)
    tables["_manifest"] = manifest
    return tables


def validate(t):
    """Internal consistency checks; raises on failure, returns a summary table."""
    checks = []

    def check(what, ok):
        if not ok:
            raise ValueError("Part III check failed: " + what)
        checks.append({"check": what, "passed": True})

    if "decomposition" in t:
        d = t["decomposition"].pivot(index="comparison", columns="part", values="pp")
        check("Kitagawa parts add up to each retention gap",
              np.allclose(d["composition"] + d["rate"], d["total gap"], atol=1e-6))
    if "retention_by_segment" in t and "retention_overall" in t:
        r = t["retention_by_segment"].dropna(subset=["retained"])
        w = (r.retained * r.n).groupby(r.role).sum() / r.n.groupby(r.role).sum()
        o = t["retention_overall"].set_index("role").retained
        check("segment retention rates average to each group's overall rate", np.allclose(w, o.reindex(w.index)))
    if "segment_mix" in t:
        check("segment shares sum to 1 in every group",
              np.allclose(t["segment_mix"].groupby("role").share.sum(), 1))
    if "join_rate_by_segment" in t:
        j = t["join_rate_by_segment"]
        check("join rates equal joiners / users", np.allclose(j.join_rate, j.joined / j.users))
        seg = j[j.segment != "All"].groupby("cohort")[["users", "joined"]].sum()
        tot = j[j.segment == "All"].set_index("cohort")[["users", "joined"]]
        check("segment counts add up to each period's total", (seg.reindex(tot.index) == tot).all().all())
        if "runup_vs_calm" in t and len(t["runup_vs_calm"]):
            R = j.set_index(["cohort", "segment"]).join_rate
            rr = t["runup_vs_calm"]
            pairs = {"2017 run-up vs 2016 calm": ("2017 run-up", "2016 calm"),
                     "2021 run-up vs 2019 calm": ("2021 run-up", "2019 calm")}
            exp = [R[(pairs[p][0], s)] / R[(pairs[p][1], s)] for p, s in zip(rr.cohort, rr.segment)]
            check("run-up ÷ calm ratios match the join-rate table", np.allclose(rr.ratio, exp))
    if "prediction_performance_join" in t and "auc_gains_cv" in t:
        p = t["prediction_performance_join"]
        cv = p[p.test.str.contains("CV")].set_index("model").auc
        g = t["auc_gains_cv"]
        check("cross-validated AUC gains match the performance table (to the printed 3 decimals)",
              np.allclose(g.auc_gain, [cv[r] - cv[b] for r, b in zip(g.richer, g.baseline)], atol=2e-3))
        check("every AUC lies inside its 95% interval and between 0 and 1",
              (p.auc.between(0, 1) & (p.auc_ci_low <= p.auc + 1e-9) & (p.auc <= p.auc_ci_high + 1e-9)).all())
    if "panel50_periods" in t:
        p = t["panel50_periods"].set_index("cohort")
        check("panel join rates equal joiners / users", np.allclose(p.join_rate, p.joined / p.at_risk))
        if "runup_vs_calm" in t:
            rr = t["runup_vs_calm"].set_index(["cohort", "segment"]).ratio
            for up, calm in [("2017 run-up", "2016 calm"), ("2021 run-up", "2019 calm")]:
                key = (f"{up} vs {calm}", "All")
                if key in rr.index:
                    check(f"{up} ÷ {calm} ratio (all users) matches the period counts",
                          abs(rr[key] - p.join_rate[up] / p.join_rate[calm]) < 0.05)
    if "gain_tests" in t:
        g = t["gain_tests"]
        check("gain = interest AUC − activity AUC", np.allclose(g.gain, g.auc_interest - g.auc_activity))
    if "monthly_hazard" in t:
        h = t["monthly_hazard"]
        jj = h.groupby(["cohort", "segment"]).joined.sum()
        if "join_rate_by_segment" in t:
            j = t["join_rate_by_segment"].set_index(["cohort", "segment"]).joined
            check("monthly joiners add up to each segment's joiners", (jj == j.reindex(jj.index)).all())
    return pd.DataFrame(checks)
