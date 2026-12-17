# Definition consistency audit

Our existing group code is the source for shared cohort definitions. Our contributor-level addition now calls that code when assigning those labels. The group's eleven original Python modules remain byte-for-byte unchanged.

| Concept | Shared definition and source | Change in our added code |
|---|---|---|
| Newcomer | First observed comment across `config.SUBS` in the analysis window; `Activity.newcomers` | Group labels require the actual group first-month/activity index; a 90-day r/Bitcoin absence is no longer described as sufficient |
| Existing user | First month strictly earlier than window start minus `EXIST_GAP` (12 months), active in window; `Activity.existing` | Adapter uses the existing cutoff; authors exactly at the cutoff remain outside this cohort |
| Stayer | Existing user with at least one comment in any of the preceding `PRIOR` (6) calendar months; `placebo.split_existing` | Reuses the group function; does not require activity every month or equate staying with absence of a future gap |
| Returner | Existing user active in window with no comments in the preceding six calendar months | Reserved for the group's pre-window classification; later activity after a gap is called post-gap resumption |
| Retention | Any comment in the single month `h` months after window end; `retention.retention` | Shared monthly outcomes use the actual group function; any activity during days 30–120 has a separate day-window name |
| Window origin | Placebo defaults to three-month windows; `causal.newcomer_table` uses one-month entry windows | Adapter makes window length explicit and matches the single-entry-month convention for the sampled snapshot |
| Bubble entry | Calendar months from `config.BUBBLE_PERIODS`; initial peak/calm cohort windows remain separate | Price-rally/price-calm comparisons are explicitly named as price regimes, not duplicates of calendar bubble models |
| Tracked and excluded subreddits | `config.SUBS` and `config.SUBS_ALL` | Active added helpers import the group lists instead of selecting an alternate historical top ten |

## Overlapping code

- `crypto424/causal.py` already implements monthly bubble/non-bubble models. Our price-regime contrast is a different exposure, outcome and sample, so it is not presented as replication of the calendar model.
- `crypto424/prices.py` already implements Step 6 price feasibility. The added `price_feasibility.py` now delegates to it; its former notebook-global calculation is preserved only in the source archive. Active callers use `configure(...)` and `run()`.
- Added legacy plot helpers delegate to `crypto424/plots.py` for the shared figure setup and peak/calm shading.
- The added notebook displays the existing `p3` table if Part I ran rather than recomputing those group results.

## Gap-study names

The gap study's optional parameter/output names now identify what they measure:

- `activity_window_start_day`, `activity_window_end_day`, `active_in_day_window`.
- `post_gap_resumption_days`, `resumed_after_gap_in_window`, `resumption_window_fully_observed`.
- `resumed_after_first_gap` is the clear spelling for the gap helper's outcome. The historical raw field `returned_after_first_disengagement` remains as a compatibility alias; it never denotes group returner status.
- Newly generated features use `target_lookback_status`, distinguishing the target-subreddit recruitment check from group newcomer membership.

These names replace earlier ambiguous optional-day-window argument names; the main notebook and active tests are updated together. Historical source notebooks in the archive retain their original APIs.

## What can be recomputed now

The small saved bundle contains predictions, coarse entry weeks and aggregate metadata. It has no authors, exact entry dates or six-month comment histories. It therefore cannot recover group stayer/returner labels or exact-month retention, and the original 5,952-person AIPW results have not been represented as estimates under those definitions.

`group_definitions.align_local_snapshot(root, group_out)` performs a real separate remeasurement when the raw user-ID/author mapping and original group monthly inputs are restored. It calls the group cohort/retention code, preserves unknown authors and missing follow-up, and leaves the saved estimates intact. It does not refit models. A new analysis restricted to group newcomers requires explicitly filtering the aligned table and fitting a specification using the monthly outcome.

Tests compare the adapter to the actual group implementations, including strict age cutoffs, one-month versus three-month origins, single-month retention, missing observations and post-gap resumption. The default notebook is executed locally with network access blocked; hosted Colab and unavailable raw-data remeasurement are outside that execution check.
