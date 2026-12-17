import unittest
from dataclasses import replace
import pandas as pd
from crypto424.disengagement.study_windows import StudyWindows,outcome_for_times,validate_local_coverage,DAY

class StudyWindowsTests(unittest.TestCase):
    def test_gap_resets_and_exact_deadline_return_is_preserved(self):
        w=StudyWindows()
        self.assertEqual(outcome_for_times([0,89*DAY],0,120,w)['disengaged_by_horizon'],0)
        r=outcome_for_times([0,90*DAY],0,120,w)
        self.assertEqual(r['disengaged_by_horizon'],1)
        self.assertTrue(r['resumed_after_gap_in_window'])

    def test_custom_gap_changes_classification_without_extending_data(self):
        w=replace(StudyWindows(),inactivity_days=60)
        self.assertEqual(outcome_for_times([0,70*DAY],0,120,w)['disengaged_by_horizon'],1)
        self.assertEqual(outcome_for_times([0,70*DAY],0,120,StudyWindows())['disengaged_by_horizon'],0)

    def test_return_window_censoring_is_unknown_not_negative(self):
        w=replace(StudyWindows(),followup_days=100,activity_window_end_day=100,post_gap_resumption_days=30)
        r=outcome_for_times([0],0,120,w)
        self.assertTrue(pd.isna(r['resumed_after_gap_in_window']))
        self.assertFalse(r['resumption_window_fully_observed'])
        r=outcome_for_times([0,95*DAY],0,120,w)
        self.assertTrue(r['resumed_after_gap_in_window'])

    def test_return_after_requested_window_does_not_count(self):
        w=replace(StudyWindows(),post_gap_resumption_days=3)
        self.assertFalse(outcome_for_times([0,95*DAY],0,120,w)['resumed_after_gap_in_window'])

    def test_retention_bounds_are_explicit_and_followup_not_invented(self):
        w=StudyWindows()
        self.assertTrue(outcome_for_times([0,30*DAY],0,120,w)['active_in_day_window'])
        self.assertFalse(outcome_for_times([0,120*DAY],0,120,w)['active_in_day_window'])
        with self.assertRaisesRegex(ValueError,'coverage'):outcome_for_times([0],0,100,w)

    def test_source_limitations_and_invalid_windows_fail_clearly(self):
        for w in [replace(StudyWindows(),newcomer_lookback_days=60),
                  replace(StudyWindows(),baseline_lookback_days=60),
                  replace(StudyWindows(),followup_days=150),
                  replace(StudyWindows(),reply_window_hours=721)]:
            with self.assertRaises(ValueError):validate_local_coverage(w)
        for kwargs in [{'inactivity_days':0},{'activity_window_end_day':20},{'post_gap_resumption_days':-1}]:
            with self.assertRaises(ValueError):StudyWindows(**kwargs)

if __name__=='__main__':unittest.main()
