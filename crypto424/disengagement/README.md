# Contributor-level reply and inactivity study

This subpackage contains every Python module from the original project's
`pipeline/` directory. Algorithms and research definitions are retained. Imports
are package-relative; subprocess entry points use `python -m` so they work in
Colab rather than depending on Mac Python environments.

## Main pathway

```python
from crypto424.disengagement import final_analysis as analysis
bundle = analysis.load_bundle()
analysis.validate_results(bundle)
analysis.results_table(bundle)
fig = analysis.plot_estimation_workflow()
```

`load_bundle()` reads `resources/bundle/`, verifies its SHA256 manifest, and
loads four contrasts' saved numeric predictions and aggregate metadata.
An explicit `load_bundle(root)` still supports the original
`root/reports/final_analysis/bundle/` layout. No default call fits a forest,
collects source files or calls an LLM.

## What each layer does

- `rolling_disengagement.spell_summary`: sort contributions and identify the
  first completed gap. Contributions before the deadline reset the clock;
  later returns do not erase an already completed gap. Incomplete scans keep
  outcomes unknown.
- `study_windows`: validate study timing and optionally remeasure outcomes and
  exposures from complete local histories. Time settings are immutable records;
  changing one does not change an existing fitted estimate.
- `binary_community_analysis.define_binary_exposure`: create binary groups and
  preserve missing classifications. No reply is a count, independent of tone.
- `binary_community_analysis.estimate_binary_ate`: five-fold held-out predictions
  from a random-forest exposure classifier and two outcome regressors, then
  augmented inverse probability weighting. The average score is an adjusted
  risk difference; causal meaning needs additional identification assumptions.
- `dag_hypotheses.contrast`: select VADER/price/rally groups, adjustment variables,
  and the distinct post-day-30 outcome for BTC decline.
- `final_analysis`: validate saved predictions, plot results and diagnostics,
  and provide an explicit separate-output refit wrapper.

The other modules retain collection, extraction, price preparation, traffic,
annotation, calibration, historical social measures and deadline-snapshot tools.
They are available for optional work and are not silently invoked by main.

## Raw-data workspace on Drive

Before importing optional modules, set the root in the main setup cell or:

```python
import os
os.environ['CRYPTO424_DISENGAGEMENT_ROOT'] = '/content/drive/MyDrive/crypto424_project/disengagement_workspace'
```

Expected original layout:

```text
disengagement_workspace/
  data/
    departure/          # original complete user_features, user_events, replies, config, lookups
    causal/
      expansion_12000_v1/
        expansion_plan.json
        completed_snapshot/
          combined_analysis_table.parquet
          combined_status.json
          dag_hypotheses/  # prepared local inputs and optional cached minute-price features
    price_checks/
    reference/          # optional updated historical subreddit selection
  reports/              # optional fitted outputs and remeasurement variants
```

Copy real resource folders, not Mac symlinks. Raw data are not included because
the original links no longer resolve. The packaged bundle supports the final
presentation, not reconstruction of unavailable raw history or forest internals.
Active shared settings come directly from `crypto424/config.py`. The old ranked
selection remains in resources for provenance; it does not select a different ten
for new group features.

Refits also need packages from `crypto424/requirements-colab.txt`. Existing plan JSONs
may contain machine-specific absolute data paths and old child-process commands;
regenerate plans for the new workspace rather than reusing a Mac plan verbatim.
Raw extraction remains a large resumable task that may exceed Colab session limits.
No missing input is silently fabricated or substituted.

## Command-line examples (explicit optional work)

From the folder containing `crypto424/`:

```text
python -m crypto424.disengagement.departure --help
python -m crypto424.disengagement.binary_community_analysis --help
python -m crypto424.disengagement.dag_hypotheses --help
```

The judge modules require an explicit Groq key/protocol/human review workflow.
They are retained for the pilot; LLM labels do not enter the final four AIPW
estimates. The package contains no API keys, .env, usernames or raw reply text
in its saved-result bundle. Numeric row-level artifacts remain research data,
not a formal anonymity guarantee.

## Complete historical source

`source_archive.zip` preserves original pipeline modules, helper scripts,
notebooks, tests, documentation and shell runners. This is provenance material,
not an installed dependency. Old notebook path setup and Mac kernel registration
scripts inside it are not Colab entry points. Use `main.ipynb` and package modules
for the combined workflow.

Focused tests can also be run from the project folder with:
`python -m unittest discover -s crypto424/disengagement/tests -v`.

## Shared group definitions

`group_definitions.py` delegates newcomer/existing membership, the six-calendar-month
stayer/returner split and exact-month retention to the existing group modules.
`definitions_table()` documents the source of each measure. `group_retention_table`
uses the default three-month window; `align_local_snapshot` uses the single-month
entry convention of `causal.newcomer_table` and requires the original raw mappings.
The saved bundle cannot supply those mappings. See `crypto424/DEFINITION_ALIGNMENT.md`.

The gap-study fields `activity_window_start_day`, `activity_window_end_day` and
`post_gap_resumption_days` have explicit names to distinguish them from the group's
monthly retention and pre-window returners. `price_feasibility` now delegates to
the group's `prices.configure`/`prices.run` API. Original notebook-global S6_*
settings and old optional window parameter names are preserved in the source archive.
