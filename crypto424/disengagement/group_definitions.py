"""Use the group's monthly definitions when classifying the added study.

The frozen r/Bitcoin bundle has no author identifiers or exact entry dates, so it
cannot establish these group memberships. Use a real Activity index and an
explicit user-to-author mapping, or restore the raw snapshot with align_local_snapshot.
No remote reads, fits, or archive scans occur in this module.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .. import config as C, cohorts, placebo, retention
from ..timeutil import months, shift, bubble_months


def definitions_table():
    """Display the group's definitions alongside explicitly distinct gap measures."""
    return pd.DataFrame([
        ('Newcomer', 'First observed comment across the configured tracked subreddits falls in the analysis window.',
         'cohorts.Activity.newcomers'),
        ('Existing user', f'First comment strictly before window start minus {C.EXIST_GAP} months, and active in the window.',
         'cohorts.Activity.existing'),
        ('Stayer', f'Existing user with at least one comment in any of the previous {C.PRIOR} calendar months; not necessarily every month.',
         'placebo.split_existing'),
        ('Returner', f'Existing user active in the window with no comments in the previous {C.PRIOR} calendar months.',
         'placebo.split_existing'),
        ('Monthly retention at h', 'Any comment in the single calendar month h months after the analysis window ends.',
         'retention.retention'),
        ('Bubble entry month', 'Entry month belongs to config.BUBBLE_PERIODS; historical peak/calm cohort windows remain separately named.',
         'timeutil.bubble_months'),
        ('Newly observed r/Bitcoin contributor (saved study)', 'No observed r/Bitcoin post/comment since 90 days before cohort-month start; not equivalent to the group newcomer label.',
         'departure.discover / resources/bundle/cohort.json'),
        ('Resumed after inactivity gap (saved study)', 'A later r/Bitcoin contribution after a confirmed 90-day gap; not a group returner classification.',
         'rolling_disengagement.spell_summary'),
        ('Activity in a day interval', 'Any r/Bitcoin post/comment inside a stated day interval; not monthly retention or stayer status.',
         'study_windows.outcome_for_times'),
        ('Price rally / price calm', 'Prior 30-day BTC return >=30% / between -10% and +10%; not the calendar bubble/non-bubble contrast.',
         'dag_hypotheses.contrast'),
    ], columns=['measure', 'definition', 'source'])


def group_memberships(act, start, *, window_length=None, prior=None):
    """Classify an Activity index using the group's existing membership rules.

    Default window length is the placebo analysis's WINDOW_LEN. A one-month window
    follows causal.newcomer_table's entry-month convention. Complete monthly
    observation is required before an absence can establish a returner label.
    """
    length = C.WINDOW_LEN if window_length is None else window_length
    prior = C.PRIOR if prior is None else prior
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ValueError('window_length must be a positive whole number of months.')
    if isinstance(prior, bool) or not isinstance(prior, int) or prior < 1:
        raise ValueError('prior must be a positive whole number of months.')
    window = months(start, shift(start, length-1))
    baseline = months(shift(start, -prior), shift(start, -1))
    missing = [m for m in baseline + window if m not in act.active]
    if missing:
        raise ValueError('Monthly coverage missing; cannot classify stayers/returners: '+', '.join(missing))
    newcomers = act.newcomers(window)
    if length == placebo.WINDOW_LEN:
        existing, stayers, returners = placebo.split_existing(act, start, prior=prior)
    else:
        # The same Activity methods and predicates used inside causal.newcomer_table.
        existing = act.existing(shift(start, -C.EXIST_GAP), window)
        active_before = act.active_in(baseline)
        seen = np.isin(existing, active_before)
        stayers, returners = existing[seen], existing[~seen]
    return {'newcomers':newcomers, 'existing':existing, 'stayers':stayers,
            'returners':returners, 'window':window, 'end':window[-1]}


def group_retention_table(act, start, *, horizons=None, window_length=None):
    """Delegate monthly retention to retention.retention_table; no second estimator."""
    horizons = C.HORIZONS if horizons is None else horizons
    groups = group_memberships(act, start, window_length=window_length)
    populations = {name:(groups[name], groups['end'])
                   for name in ['newcomers','existing','stayers','returners']}
    return retention.retention_table(act, populations, horizons=horizons)


def annotate_group_definitions(table, author_lookup, act, start, *, horizons=None, window_length=None):
    """Join actual group membership and monthly outcomes onto an added-study table.

    Keeps input rows, including unclassifiable authors. It does not promote a
    90-day-lookback contributor to group newcomer, impute absent monthly files,
    change the frozen AIPW outcome, or emit the private lookup's author column.
    """
    horizons = C.H_LIST if horizons is None else list(horizons)
    required = {'user_id'}
    if not required <= set(table) or not {'user_id','author'} <= set(author_lookup):
        raise ValueError('Need user_id in the table and an explicit user_id/author lookup.')
    if table.user_id.duplicated().any() or author_lookup.user_id.duplicated().any():
        raise ValueError('User IDs must be unique before adding group definitions.')
    if not set(table.user_id) <= set(author_lookup.user_id):
        raise ValueError('Author lookup must cover every sampled user.')
    if any(isinstance(h,bool) or not isinstance(h,int) or h<1 for h in horizons):
        raise ValueError('Monthly retention horizons must be positive whole months.')
    groups = group_memberships(act,start,window_length=window_length)
    lookup = author_lookup[['user_id','author']].rename(columns={'author':'_mapped_author'})
    result = table.merge(lookup,on='user_id',how='left',validate='one_to_one')
    ids = act.ids.get_indexer(result._mapped_author)
    known = ids >= 0
    active = known & np.isin(ids,act.active_in(groups['window']))
    status = np.full(len(result),'unknown_author',dtype=object)
    status[known] = 'inactive_in_window'
    status[active] = 'other_active'  # Too recent for the group's existing-user cutoff.
    for name,label in [('newcomers','newcomer'),('stayers','stayer'),('returners','returner')]:
        status[known & np.isin(ids,groups[name])] = label
    result['group_cohort_status'] = status
    result['group_window_start'] = start
    result['group_window_end'] = groups['end']
    result['group_bubble_window_start'] = start in bubble_months(C.BUBBLE_PERIODS)
    for h in horizons:
        target = shift(groups['end'],h)
        result[f'group_retained_{h}m'] = pd.array([
            retention.retention(act,[int(uid)],groups['end'],horizons=[h])[h]
            if uid>=0 and active[i] else np.nan for i,uid in enumerate(ids)
        ],dtype='Float64')
        result[f'group_retention_month_{h}m'] = target
    return result.drop(columns=['_mapped_author'])


def align_local_snapshot(root, group_out, *, horizons=None):
    """Remeasure sampled rows under the group's single-entry-month convention.

    Requires restored raw user-ID/author lookups and existing group author files.
    Loads only sampled authors into Activity. No model is refitted and no original
    estimate is relabeled; this returns a separate analysis table.
    """
    horizons = C.H_LIST if horizons is None else list(horizons)
    if not horizons or any(isinstance(h,bool) or not isinstance(h,int) or h<1 for h in horizons):
        raise ValueError('Monthly horizons must be positive whole months.')
    root, group_out = Path(root), Path(group_out)
    base = root/'data/causal/expansion_12000_v1'
    paths = [base/'completed_snapshot/combined_analysis_table.parquet',
             base/'completed_snapshot/combined_status.json', base/'expansion_plan.json',
             group_out/'first_month_all.parquet']
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Group-aligned remeasurement needs original inputs: '+', '.join(missing))
    table = pd.read_parquet(paths[0])
    status = json.loads(paths[1].read_text())
    plan = json.loads(paths[2].read_text())
    lookups = []
    for item in plan['cohorts']:
        if item['month'] not in status['included_months']:
            continue
        p = Path(item['data'])/'private_user_lookup.parquet'
        if not p.is_file():
            raise FileNotFoundError('Restore the original contributor-to-author lookup: '+str(p))
        lookups.append(pd.read_parquet(p,columns=['user_id','author']))
    if not lookups:
        raise ValueError('No source cohorts correspond to the saved snapshot.')
    lookup = pd.concat(lookups,ignore_index=True)
    lookup = lookup.loc[lookup.user_id.isin(table.user_id)]
    if lookup.user_id.duplicated().any():
        raise ValueError('Source lookup contains repeated user IDs; resolve the cohort mapping first.')
    first = pd.read_parquet(paths[3])['first_month']
    first = first.loc[first.index.isin(lookup.author)]
    entry_month = pd.to_datetime(table.entry_utc,unit='s',utc=True).dt.strftime('%Y-%m')
    start = shift(entry_month.min(),-C.PRIOR)
    end = shift(entry_month.max(),max(horizons))
    if end > C.LAST_MONTH:
        raise ValueError('Requested monthly follow-up exceeds the group archive end.')
    needed = [group_out/'authors'/f'{m}.parquet' for m in months(start,end)]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError('Monthly activity inputs missing; no absences inferred: '+', '.join(missing))
    act = cohorts.load_activity(first,auth_dir=str(group_out/'authors'),start=start,end=end)
    frames = [annotate_group_definitions(table.loc[entry_month.eq(m)],lookup,act,m,
                                        horizons=horizons,window_length=1)
              for m in sorted(entry_month.unique())]
    aligned = pd.concat(frames,ignore_index=True)
    if len(aligned)!=len(table) or aligned.user_id.duplicated().any():
        raise ValueError('Group-aligned sample no longer matches the original sampled rows.')
    aligned.attrs['definition_note'] = (
        'Group newcomer/stayer/returner and exact-month retention labels, using a one-month '
        'entry window as in causal.newcomer_table. The source sample remains the selected '
        'r/Bitcoin cohort, not the full group newcomer population. Original gap estimates are unchanged.')
    return aligned
