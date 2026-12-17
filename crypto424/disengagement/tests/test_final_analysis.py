"""Focused checks for saved-score reconstruction and the portable report bundle."""
import copy
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from crypto424.disengagement.final_analysis import (aipw_from_predictions,load_bundle,validate_results,
                            clipping_sensitivity,restricted_support_diagnostic,leave_week_out)

class FinalAnalysisTests(unittest.TestCase):
    def example(self):
        return pd.DataFrame({'binary_treatment':[0,0,1,1],'outcome':[0,1,1,1],
            'propensity_raw':[.5]*4,'outcome_prediction_0':[0.]*4,'outcome_prediction_1':[0.]*4})

    def test_score_recovers_randomized_difference_with_wrong_outcome_models(self):
        self.assertAlmostEqual(aipw_from_predictions(self.example()).mean(),.5)

    def test_clipping_extremes_is_finite_and_invalid_clip_rejected(self):
        f=self.example();f['propensity_raw']=[0,1,0,1]
        self.assertTrue(np.isfinite(aipw_from_predictions(f)).all())
        for clip in [0,.5,1]:
            with self.assertRaises(ValueError):aipw_from_predictions(f,clip)

    def test_shipped_bundle_reproduces_point_estimates_and_preserves_cv_design(self):
        b=load_bundle();checks=validate_results(b)
        self.assertEqual(checks.users.tolist(),[5952,2781,5952,3159])
        self.assertEqual(checks['week-grouped folds'].tolist(),[False,True,True,True])
        for f in b['predictions'].values():
            self.assertFalse(set(f.columns)&{'user_id','author','text','entry_utc','parent_context'})

    def test_corrupted_saved_scores_are_rejected(self):
        b=load_bundle()
        b['predictions']['no-reply'].loc[0,'aipw_score']+=1
        with self.assertRaisesRegex(ValueError,'score mismatch'):validate_results(b)

    def test_diagnostics_do_not_mutate_primary_results(self):
        b=load_bundle()
        original=copy.deepcopy(b['results'])
        c=clipping_sensitivity(b)
        self.assertEqual(len(c),16)
        self.assertTrue((restricted_support_diagnostic(b)['retained %']<=100).all())
        self.assertEqual(leave_week_out(b).groupby('mode').size().to_dict(),
            {mode:f.entry_week.nunique() for mode,f in b['predictions'].items()})
        self.assertEqual(b['results'],original)

if __name__=='__main__':unittest.main()
