# Who drives bubbles (Part IV)

Eric's part of the project. Group modules are unchanged; everything here imports them.

## Main pathway (no Drive data, downloads or fits)

```python
from crypto424.bubbles import saved, figures as F4
res = saved.load()          # packaged tables, checked against resources/saved/manifest.json
saved.validate(res)         # cross-checks, incl. agreement with placebo.split_existing
F4.composition(res["composition"])
```

## Recomputing (needs the group's Drive inputs in `crypto_feas`)

```python
from crypto424.bubbles import analysis
tables, data = analysis.run()            # about 3 minutes, ~4 GB RAM
analysis.compare(saved.load(), tables)   # reproduces the packaged tables exactly
```

`analysis.inputs()` reads `authors/`, `seen.pkl`, `step5_groups.parquet`, `step5_hist.parquet`,
`step5_user_scores.parquet`, `community_clusters.parquet` and the social-dimensions `scores.csv`.
It checks that `step5_groups` matches `step5_hist` (the files must come from the same Step 5 run).

## Optional Reddit-wide scan (Part IV-B)

```python
from crypto424.bubbles import scan
scan.write_universe(data["act"])         # everyone who ever commented in the tracked subreddits
scan.scan(token=HF_TOKEN)                # 2016-01..2022-08, resumable; about 10-20 GB on disk
scan.full_decomposition(data["act"], data["z"], data["crypto"])
```

## Definitions (shared with Parts I and III)

| Label (author active in month t) | Rule | Group code |
|---|---|---|
| Newcomer | first month in the 10 tracked subreddits is t | `Activity.newcomers` |
| Recent joiner | first month 1–12 months before t | neither newcomer nor existing in `placebo` |
| Stayer | first month more than 12 months before t, and a comment in t−6..t−1 | `placebo.split_existing` |
| Returner | first month more than 12 months before t, no comment in t−6..t−1 | `placebo.split_existing` |

Peak windows use the same 3-month windows as Part I; `labels.check_against_group()` confirms the
labels equal `placebo.split_existing`. Step 5 stayers/returners follow Part III (active in Dec 2017,
split on Jun–Nov 2017).

## Packaged tables (`resources/saved/`)

All from `analysis.run()` on the group's inputs, with the original Step 5 files (28 Nov 2026).

| Files | Section |
|---|---|
| `composition`, `lapse_sensitivity` | 1. Monthly composition |
| `window_counts`, `window_followup`, `window_ratios`, `group_check` | 2. Peak windows |
| `step5_roles`, `role_profiles`, `role_tests` | 3. Step 5 profiles |
| `entry_counts`, `entry_retention_raw`, `entry_gaps`, `entry_profile_gap`, `entry_profile_means` | 4. Entry point |
| `origins_clusters`, `origins_subs`, `origins_n`, `prior_other_crypto` | 5. Origins |
| `destinations`, `destinations_summary` | 6. Destinations |
| `decomposition_monthly`, `decomposition_periods` | 7. Decomposition (within-crypto proxy) |
| `run_info` | panel size and bot removal |
