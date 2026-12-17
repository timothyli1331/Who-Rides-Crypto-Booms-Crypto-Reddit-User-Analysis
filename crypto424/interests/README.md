# Interest segments: who joins and who stays (Part III)

Heidi Hu's part of the project. Group modules are unchanged; everything here imports them.

## Main pathway (no Drive data, downloads or fits)

```python
from crypto424.interests import saved, figures as F3
res = saved.load()          # packaged tables, checked against resources/saved/manifest.json
saved.validate(res)         # cross-checks between tables
F3.runup_vs_calm(res["runup_vs_calm"])
```

## Recomputing (needs the group's Drive inputs in `crypto_feas`)

```python
from crypto424 import cohorts
from crypto424.interests import segments, joining, panel
seg_tables, users, fit = segments.run()        # step5_groups, step5_hist, community_clusters, authors/
panel.scan(token=HF_TOKEN)                     # 12 panel months, ~3-10 min each; resumable
first_all, _ = cohorts.first_month_all()
join_tables, panel_users = joining.run(first_all, centroids=f"{OUT}/heidi_segments/segment_centroids.csv")
```

`segments.run()` reproduces the packaged who-stays tables exactly (seed 0; one random generator used
in the reported order). `joining.run()` is the code of the Adroit runs (`join_model.py` and
`gain_test.py`), checked to reproduce their outputs on test data.

## Packaged tables (`resources/saved/`)

| Files | Source |
|---|---|
| `k_selection`, `segment_*`, `history_by_role`, `retention_*`, `decomposition`, `prediction_performance`, `prediction_gains`, `robustness_k` | `segments.run()` on the Drive inputs |
| `segment_centroids` | centres used by every who-joins run |
| `panel50_*`, `runup_vs_calm`, `prediction_performance_join`, `auc_gains_cv` | 1-in-50 panel run on Adroit (Dec 2), transcribed from its summary, rounded as printed |
| `panel200_monthly_hazard`, `panel200_peak_share_by_segment` | 1-in-200 panel run on Adroit (Dec 2), three periods |

The full 1-in-50 tables (per-segment join-rate intervals, monthly timing, all coefficients) and the
gain test are produced by `joining.run()`; they were not exported from Adroit.

## Expected Drive layout (only for recomputing)

`crypto_feas/step5_groups.parquet`, `step5_hist.parquet`, `community_clusters.parquet`,
`first_month_all.parquet`, `authors/YYYY-MM.parquet`, and the panel months in
`heidi_scan/extracts_b50/YYYY-MM_base.parquet` (`panel.scan()` writes them there).
