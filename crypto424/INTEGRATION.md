# Integration record

## Preserved

- All 11 supplied group Python modules are byte-for-byte unchanged, including
  `config.py`, `causal.py`, `plots.py` and `prices.py`.
- All group research prose remains. Original code cells retain their computational
  statements within explicit execution guards, except for setup/path adaptations
  described below. Original group outputs were cleared so stale execution results
  are not presented as a new combined run.
- All 36 original contributor-level pipeline modules are integrated under
  `crypto424/disengagement/`; package imports keep their namespace separate.
- The original numeric bundle is copied byte-for-byte, including its manifest.
- The complete original code and notebook history is in `source_archive.zip`.

## Notebook changes

- One Colab setup mounts Drive when applicable, finds the package beside the
  notebook, and defines independent group-analysis/download switches.
- Default Run all reproduces the final contributor-level study from packaged
  saved predictions. It does not require legacy group inputs or credentials.
- Group sections remain in Part I. Downloads, cache cleanup, source previews,
  coverage scans and price feasibility calls require the download switch.
- Social reference initialization moves before first scoring; it reuses an
  existing reference or clones only when downloads are enabled. It never changes
  the working directory. The old early score read is optional; saved histories
  are loaded when remote rebuilding is disabled.
- Wrapped original final expressions are explicitly displayed so Colab tables
  still appear inside guarded blocks.
- Part II incorporates the full final notebook: study definitions, AIPW formula,
  DAG, results, subgroup estimates, model explanation figures, support/weighting
  diagnostics, judge evaluation, limitations and optional refit cells.
- Additional notes distinguish monthly retention from rolling inactivity, clarify
  the historical status of group prose, and state assumptions behind causal labels.

## Supporting code changes

- Pipeline imports become relative imports; subprocess calls use module entry
  points and the project package directory as their working directory.
- Raw paths use CRYPTO424_DISENGAGEMENT_ROOT with a normal Drive workspace.
- Saved-bundle loading defaults to packaged resources. Optional root-based
  loading still supports the original layout.
- Active added helpers now import the group subreddit lists directly. Historical
  rankings remain provenance; see DEFINITION_ALIGNMENT.md for the consistency audit.
- `crypto424/colab.py` provides small environment and reference-setup helpers.
- Five existing contributor-level test files are adapted for package imports;
  an additional integration suite compares shared definitions with the actual group code.
- `INTEGRATION_MANIFEST.json` records original hashes and module mappings.

## Validation scope

See `VALIDATION.json` for performed checks and results. Hosted Google Colab,
Drive permissions, group raw inputs, new archive extraction, paid inference and
real-data refits require the corresponding services/resources and are not implied
by local execution. The original Mac data links were broken before this work;
the portable final results are sufficient for the default presentation path.

## Definition alignment update

See `crypto424/DEFINITION_ALIGNMENT.md` for the subsequent audit, renamed day-window
fields, shared group classification adapter and removal of duplicate price logic.
Saved AIPW results retain their original sample/outcome; changing those definitions
requires separate raw-data remeasurement and fitting. Group Python modules remain unchanged.

## Part III addition (interest segments)

- New subpackage `crypto424/interests/` (Heidi Hu): who stays (interest segments of the Step 5
  samples, retention, Kitagawa decomposition, retention prediction) and who joins (a 1-in-50 random
  panel of all commenters, join rates, run-up vs calm ratios, prediction, timing).
- Group modules and the contributor-level subpackage are unchanged; Part III only imports
  `config`, `fetch`, `plots`, `timeutil` and `cohorts`.
- Default notebook path reads packaged result tables (`interests/resources/saved/`, SHA-256
  manifest) and redraws them; `RUN_INTEREST_ANALYSES` / `RUN_INTEREST_DOWNLOADS` recompute.
- Notebook: Part III appended after Part II; one row added to the opening study table; the
  setup cell's archive hash updated for the new archive.
- See `interests/README.md` and the `part3_interests` entries in `INTEGRATION_MANIFEST.json`
  and `disengagement/VALIDATION.json`.

## Part IV addition (who drives bubbles)

- New subpackage `crypto424/bubbles/` (Eric): newcomers, recent joiners, returners and stayers month by
  month; calendar-matched follow-up after three peak windows; Step 5 returner profiles; entry
  subreddits and within-month retention gaps; where newcomers come from and where leavers go; a
  Melitz–Polanec decomposition of the mean profile (Waller & Anderson Fig. 4c analogue); and an
  optional Reddit-wide scan (`bubbles/scan.py`) for the full versions.
- Definitions are the group's: newcomers as in `Activity.newcomers`, stayers/returners as in
  `placebo.split_existing` (existing = first month more than `EXIST_GAP` months earlier, split on the
  `PRIOR` months before), applied to every month; authors first seen in the 12 months before are
  "recent joiners". `bubbles.labels.check_against_group()` confirms the peak-window labels equal
  `placebo.split_existing` author for author. The Step 5 split follows Part III.
- Group modules, the contributor-level subpackage and Part III are unchanged; Part IV imports
  `config`, `timeutil`, `cohorts`, `placebo`, `social`, `fetch`, `plots` and Part III's cluster loader
  and bot rule.
- Default notebook path reads packaged result tables (`bubbles/resources/saved/`, SHA-256 manifest)
  and redraws them; `RUN_BUBBLE_ANALYSES` recomputes them from the Drive inputs and compares;
  `RUN_BUBBLE_SCAN` runs the optional scan.
- `analysis.inputs()` stops if `step5_groups.parquet` does not match `step5_hist.parquet`.
- Notebook: Part IV appended after Part III; one row added to the opening study table; the setup
  cell's archive hash updated for the new archive.
