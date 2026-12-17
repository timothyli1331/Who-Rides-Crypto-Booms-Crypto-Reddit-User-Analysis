"""Focused tests for Part IV (synthetic data; no Drive inputs or network)."""
import numpy as np
import pandas as pd
import pytest

from crypto424.bubbles import decompose as D, labels as L, origins as O, saved, scan
from crypto424.bubbles.labels import mname, mnum


def _panel(rows):
    return pd.DataFrame(rows, columns=["author", "sub", "n", "month"])


def test_monthly_labels_follow_group_rules():
    p = _panel([("new", "bitcoin", 1, "2017-12"),
                ("recent", "bitcoin", 1, "2017-06"), ("recent", "bitcoin", 1, "2017-12"),
                ("stay", "bitcoin", 1, "2016-01"), ("stay", "bitcoin", 1, "2017-06"), ("stay", "bitcoin", 1, "2017-12"),
                ("ret", "bitcoin", 1, "2016-01"), ("ret", "bitcoin", 1, "2017-05"), ("ret", "bitcoin", 1, "2017-12"),
                ("old", "bitcoin", 1, "2017-12")])
    a = L.monthly_labels(p, seen={"old"}).set_index(["author", "month"]).status
    assert a[("new", "2017-12")] == "newcomer"
    assert a[("recent", "2017-12")] == "recent joiner"          # first month 6 months earlier
    assert a[("stay", "2017-12")] == "stayer"                   # comment in Jun 2017 (within t-6..t-1)
    assert a[("ret", "2017-12")] == "returner"                  # last comment May 2017: 6 silent months
    assert a[("old", "2017-12")] == "returner"                  # 2010-2014 author, silent since 2014-12


def test_window_labels_equal_placebo_split_existing():
    rng = np.random.default_rng(0)
    ms = [mname(k) for k in range(mnum("2015-01"), mnum("2018-12") + 1)]
    rows = [(f"u{i}", "bitcoin", 1, m) for i in range(400) for m in ms if rng.random() < 0.12]
    act = L.monthly_labels(_panel(rows), seen={f"u{i}" for i in range(20)})
    chk = L.check_against_group(act, ["2017-11", "2018-03"])
    assert (chk["labels differing from placebo.split_existing"] == 0).all()


def test_decomposition_is_exact():
    rng = np.random.default_rng(1)
    rows = []
    for m in [mname(k) for k in range(mnum("2016-01"), mnum("2016-12") + 1)]:
        for i in rng.choice(300, 120, replace=False):
            rows.append((f"u{i}", m, rng.normal(), rng.normal()))
    prof = pd.DataFrame(rows, columns=["author", "month", "age", "edginess"]).set_index(["author", "month"])
    p = _panel([(a, "bitcoin", 1, m) for a, m in prof.index])
    act = L.monthly_labels(p)
    dec = D.decompose(prof, act, dims=["age", "edginess"])
    assert dec.check.abs().max() < 1e-12


def test_lift_matches_direct_mean_shares():
    h = pd.DataFrame({"author": ["a", "a", "b", "c", "c", "d"], "sub": ["x", "y", "x", "y", "y", "x"],
                      "n": [1, 3, 2, 5, 1, 4]})
    t = O.share_lift(h, ["a", "b"], h, ["c", "d"], min_users=0)
    assert np.isclose(t.loc["x", "share_g"], (0.25 + 1) / 2) and np.isclose(t.loc["x", "share_b"], (0 + 1) / 2)


def test_scan_readers_on_synthetic_store(tmp_path):
    pytest.importorskip("duckdb")
    rng = np.random.default_rng(2)
    folder = tmp_path / "reddit_hist"
    folder.mkdir()
    subs = ["askreddit", "nba", "programming", "bitcoin"]
    ms = [mname(k) for k in range(mnum("2017-06"), mnum("2018-06") + 1)]
    for m in ms:
        d = pd.DataFrame({"author": [f"u{i}" for i in range(60)] * 2, "sub": rng.choice(subs, 120),
                          "n": rng.integers(1, 5, 120)})
        d = d.groupby(["author", "sub"], as_index=False).n.sum()
        d["base"] = d.author.isin([f"u{i}" for i in range(40, 60)])
        d.to_parquet(folder / f"{m}.parquet")
    store = scan.MonthStore(str(folder))
    w = store.window("2017-12", 3, authors=["u1"])
    assert set(w.author) == {"u1"}
    z = pd.DataFrame({"age": [0.1, -0.5, 0.7], "gender": 0.0, "partisan": 0.0, "affluence": 0.0, "edginess": 0.2},
                     index=pd.Index(["askreddit", "nba", "programming"], name="community"))
    scan.profile_sums(store, z, str(tmp_path / "sums"), exclude=["bitcoin"])
    act = L.monthly_labels(_panel([(f"u{i}", "bitcoin", 1, m) for i in range(40) for m in ms]))
    prof = scan.rolling_profiles(act, ["2017-12"], str(tmp_path / "sums"), window=3, min_comments=1)
    hist = pd.concat([store.window(m, 1, authors=[f"u{i}" for i in range(40)]).assign(month="x")
                      for m in ["2017-10", "2017-11", "2017-12"]])
    from crypto424.bubbles.profiles import profile
    direct = profile(hist.assign(month="2017-12"), z, exclude=["bitcoin"])
    both = prof.join(direct, rsuffix="_d", how="inner")
    assert len(both) == 40 and np.allclose(both.age, both.age_d)
    coh = pd.DataFrame({"author": [f"u{i}" for i in range(10)], "anchor": "2018-01"})
    g, b = scan.cohort_vs_baseline(store, coh, exclude=["bitcoin"], window=3, offset=1)
    t = O.lift_from_stats(g, b, min_users=0)
    assert set(t.index) <= set(subs) and (t.lift > 0).all()


def test_packaged_tables_load_and_validate():
    t = saved.load()
    assert saved.validate(t).passed.all()
