"""First observed 90-day inactivity spell, with explicit administrative censoring."""
import numpy as np
import pandas as pd

DAY = 86400


def spell_summary(times, entry, observed_end, complete=True, gap_days=90):
    """Observe [entry, observed_end); entry is itself a target contribution.

    A contribution strictly before the deadline resets it. Once a deadline is
    reached, a later return does not erase that first disengagement episode.
    `event_by_horizon` is unknown when an incomplete scan found no event.
    """
    entry, observed_end = float(entry), float(observed_end)
    if observed_end < entry or gap_days <= 0:
        raise ValueError('Invalid observation window or gap length')
    ts = np.unique(np.r_[entry, np.asarray(list(times), dtype=float)])
    ts = ts[np.isfinite(ts) & (ts >= entry) & (ts < observed_end)]
    gap = gap_days * DAY
    event, last_before = np.nan, np.nan
    # Missing source files can contain clock-resetting activity: never label
    # gaps as established when the scan is incomplete.
    if complete:
        for i, last in enumerate(ts):
            next_time = ts[i + 1] if i + 1 < len(ts) else observed_end
            if next_time - last >= gap:
                event, last_before = last + gap, last
                break
    last = float(ts[-1]) if len(ts) else entry
    event_observed = bool(np.isfinite(event))
    return {
        'disengaged90_by_horizon': int(event_observed) if complete else pd.NA,
        'disengagement90_event_utc': event,
        'last_contribution_before_first_gap_utc': last_before,
        'last_target_contribution_utc': last,
        'days_since_last_contribution_at_end': (observed_end-last)/DAY,
        'disengaged90_at_observation_end': bool(observed_end-last >= gap) if complete else pd.NA,
        'resumed_after_first_gap': bool(np.any(ts >= event)) if event_observed else False if complete else pd.NA,
        # Legacy snapshot field: post-gap resumption, never the group's returner cohort.
        'returned_after_first_disengagement': bool(np.any(ts >= event)) if event_observed else False if complete else pd.NA,
        'duration_to_event_or_censor_days': ((event if event_observed else observed_end)-entry)/DAY,
        'event_observed': event_observed if complete else pd.NA,
        'administratively_censored': not event_observed if complete else pd.NA,
        'outcome_observation_complete': bool(complete),
        'outcome_followup_days': (observed_end-entry)/DAY,
    }


def build_outcomes(events, lookup, features, subreddit):
    own = events.loc[events.subreddit.str.lower().eq(subreddit.lower())]
    own = own.merge(lookup[['author','user_id']], on='author', validate='many_to_one')
    grouped = {uid: g.created_utc.to_numpy() for uid,g in own.groupby('user_id')}
    rows = []
    for r in features.itertuples(index=False):
        result = spell_summary(grouped.get(r.user_id, []), r.entry_utc,
                               r.entry_utc+r.followup_days*DAY,
                               bool(r.observation_complete))
        rows.append({'user_id': r.user_id, **result})
    return pd.DataFrame(rows)
