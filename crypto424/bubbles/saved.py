"""Packaged Part IV results: the tables from ``analysis.run()`` on the group's Drive inputs
(Dec 2026), checked on load.

``load()`` verifies every file against ``resources/saved/manifest.json`` (SHA-256) and returns a
dict of DataFrames. ``validate()`` cross-checks the tables (for example, that the decomposition
adds up and the window labels equal the group's ``placebo.split_existing``). Nothing here reads
Drive, downloads or fits.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import settings as S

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
            raise ValueError("Missing or changed Part IV result file: " + name)
        tables[name.removesuffix(".csv")] = pd.read_csv(path)
    tables["_manifest"] = manifest
    return tables


def write(tables, root=ROOT, note=""):
    """Write tables and a fresh manifest (used once to package a recomputed run)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for k, v in tables.items():
        if k.startswith("_"):
            continue
        v.to_csv(root / f"{k}.csv", index=False)
        files[f"{k}.csv"] = sha256(root / f"{k}.csv")
    (root / "manifest.json").write_text(json.dumps({"note": note, "files_sha256": files}, indent=1))


def validate(t):
    """Internal consistency checks; raises on failure, returns a summary table."""
    checks = []

    def check(what, ok):
        if not ok:
            raise ValueError("Part IV check failed: " + what)
        checks.append({"check": what, "passed": True})

    c = t["composition"]
    check("monthly labels add up to the active authors", (c[S.STATUSES].sum(axis=1) == c.active).all())
    check("monthly label shares add up to 1", np.allclose(c[["share_" + s for s in S.STATUSES]].sum(axis=1), 1))
    g = t["group_check"]
    check("window labels equal the group's placebo.split_existing in every window",
          (g["labels differing from placebo.split_existing"] == 0).all())
    w = t["window_counts"]
    ex = w[w.status.isin(["stayer", "returner"])]
    check("stayer and returner shares of existing users add up to 1",
          np.allclose(ex.groupby("window").share_of_existing.sum(), 1))
    d = t["decomposition_monthly"]
    check("decomposition parts add up to each monthly change (to 1e-9)", d.check.abs().max() < 1e-9)
    p = t["decomposition_periods"]
    terms = ["within", "newcomer", "recent joiner", "returner", "intermittent", "exit"]
    check("period totals add up", np.allclose(p[terms].sum(axis=1), p.change))
    for k in ["origins_clusters"]:
        o = t[k]
        check(f"{k}: lift = share_g / share_b and lies inside its CI",
              np.allclose(o.lift, o.share_g / o.share_b) & (o.lo <= o.lift + 1e-12).all() & (o.lift <= o.hi + 1e-12).all())
    eg = t["entry_gaps"]
    check("entry retention gaps lie inside their CIs", ((eg.lo <= eg["diff"]) & (eg["diff"] <= eg.hi)).all())
    de = t["destinations"]
    check("leaver categories add up to 1 in every column",
          np.allclose(de.drop(columns="category").sum(), 1))
    r = t["step5_roles"]
    check("Step 5 roles cover all 15,000 sampled rows", r.users.sum() == 15000)
    return pd.DataFrame(checks)
