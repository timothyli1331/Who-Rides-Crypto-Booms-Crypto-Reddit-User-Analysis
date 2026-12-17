import unittest
import numpy as np
import pandas as pd
from crypto424.disengagement.binary_community_analysis import define_binary_exposure,aipw_scores,estimate_binary_ate
from crypto424.disengagement.causal_ml import BASELINE,OUTCOME

class BinaryCommunityTests(unittest.TestCase):
    def test_no_reply_includes_removed_text_and_multiple_replies(self):
        table=pd.DataFrame({'user_id':['a','b','c']})
        counts=pd.DataFrame({'user_id':['c','a','b'],'reply_count':[7,0,1]})
        result=define_binary_exposure(table,counts,'no-reply')
        self.assertEqual(result.binary_treatment.tolist(),[1.,0.,0.])

    def test_negative_comparison_excludes_no_replies_and_preserves_unknown(self):
        counts=pd.DataFrame({'user_id':list('abcde'),'reply_count':[0,2,2,2,2],
            'negative_count':[0,0,1,0,1],'unknown_count':[0,0,0,1,1]})
        result=define_binary_exposure(counts[['user_id']],counts,'negative')
        self.assertTrue(pd.isna(result.binary_treatment.iloc[0]))
        self.assertEqual(result.exposure_status.iloc[0],'excluded_no_replies')
        self.assertEqual(result.binary_treatment.iloc[1],0.)
        self.assertEqual(result.binary_treatment.iloc[2],1.)
        self.assertTrue(pd.isna(result.binary_treatment.iloc[3]))
        self.assertEqual(result.binary_treatment.iloc[4],1.)

    def test_count_coverage_and_consistency_are_required(self):
        table=pd.DataFrame({'user_id':['a','b']})
        with self.assertRaises(ValueError):
            define_binary_exposure(table,pd.DataFrame({'user_id':['a'],'reply_count':[0]}),'no-reply')
        bad=pd.DataFrame({'user_id':['a','b'],'reply_count':[1,1],
            'negative_count':[1,0],'unknown_count':[1,0]})
        with self.assertRaises(ValueError):define_binary_exposure(table,bad,'negative')

    def test_aipw_recovers_risk_difference_with_correct_propensity(self):
        # Balanced randomized assignment; deliberately incorrect outcome models.
        t=np.array([0.,0.,1.,1.]);y=np.array([0.,1.,1.,1.])
        values=aipw_scores(y,t,np.full(4,.5),np.zeros(4),np.zeros(4))
        self.assertAlmostEqual(values.mean(),.5)

    def test_aipw_clips_zero_propensity_without_infinities(self):
        result=aipw_scores(np.array([0.,1.]),np.array([0.,1.]),
            np.array([0.,1.]),np.zeros(2),np.zeros(2))
        self.assertTrue(np.isfinite(result).all())

    def test_synthetic_crossfit_audit_and_small_cluster_guard(self):
        rng=np.random.default_rng(424);n=250
        data=pd.DataFrame({c:rng.normal(size=n) for c in BASELINE})
        data['user_id']=[str(i) for i in range(n)]
        data['entry_utc']=1509494400+np.arange(n)*100
        data['binary_treatment']=np.tile([0,1],n//2)
        data[OUTCOME]=rng.binomial(1,.2+.4*data.binary_treatment)
        data['outcome_observation_complete']=True;data['outcome_followup_days']=120
        result,audit=estimate_binary_ate(data,trees=10)
        self.assertEqual(result['n'],n);self.assertEqual(audit.fold.nunique(),5)
        self.assertIsNone(result['cluster_ci95']);self.assertFalse(result['cate_estimated'])
        self.assertGreater(result['adjusted_risk_difference'],.15)
        self.assertEqual(len(audit),n)
        data[BASELINE[0]]=np.nan
        with self.assertRaisesRegex(ValueError,'unavailable'):estimate_binary_ate(data,trees=10)

if __name__=='__main__':unittest.main()
