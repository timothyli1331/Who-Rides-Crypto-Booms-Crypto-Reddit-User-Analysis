import unittest
import numpy as np
import pandas as pd
from crypto424.disengagement.dag_hypotheses import local_user_measures, contrast, DAY
from crypto424.disengagement.binary_community_analysis import estimate_binary_ate
from crypto424.disengagement.causal_ml import BASELINE,OUTCOME

class FakeVader:
    def polarity_scores(self,text):return {'compound':-.05 if text=='bad' else .7}

class DagHypothesesTests(unittest.TestCase):
    def inputs(self):
        return pd.DataFrame({'user_id':list('abcd'),'prior30d_return':[.30,-.10,.10,.29],
            'vader_reply_count':[0,2,1,1],'vader_negative_count':[0,1,0,0],
            'vader_unknown_count':[0,1,1,0],OUTCOME:[1,0,1,0],
            'inactive_entire_days30_120':[0,1,0,1]})

    def test_rally_thresholds_and_no_descendant_controls(self):
        data,controls,meta=contrast(self.inputs(),'rally-vs-calm')
        self.assertEqual(data.binary_treatment.iloc[:3].tolist(),[1.,0.,0.])
        self.assertTrue(pd.isna(data.binary_treatment.iloc[3]))
        for name in ['prior30d_return','initial_sentiment','initial_is_submission','entry_hour_sin','prior_hour_distinct_authors']:
            self.assertNotIn(name,controls)
        self.assertIn('entry_day_index',controls)
        self.assertEqual(data[OUTCOME].tolist(),[1,0,1,0])

    def test_vader_excludes_no_reply_and_preserves_unknown(self):
        data,controls,_=contrast(self.inputs(),'vader-negative')
        self.assertTrue(pd.isna(data.binary_treatment.iloc[0]))
        self.assertEqual(data.binary_treatment.iloc[1],1.)
        self.assertTrue(pd.isna(data.binary_treatment.iloc[2]))
        self.assertEqual(data.binary_treatment.iloc[3],0.)
        self.assertIn('initial_sentiment',controls)

    def test_market_uses_separate_post_exposure_outcome_and_keeps_missing(self):
        market=pd.DataFrame({'user_id':list('abcd'),'market_drop10_first30d':[True,False,pd.NA,True],
            'entry_reference_price_usdt':[100]*4,'first30d_minute_coverage_complete':[True,True,False,True]})
        data,_,meta=contrast(self.inputs(),'market-disappointment',market)
        self.assertEqual(data[OUTCOME].tolist(),[0,1,0,1])
        self.assertEqual(data.original_rolling_outcome.tolist(),[1,0,1,0])
        self.assertTrue(pd.isna(data.binary_treatment.iloc[2]))
        self.assertIn('day30-landmark',meta['outcome_definition'])
        with self.assertRaisesRegex(ValueError,'daily closes'):contrast(self.inputs(),'market-disappointment')

    def test_landmark_boundaries_and_vader_missing_text(self):
        features=pd.DataFrame({'user_id':list('abcd'),'entry_utc':[0]*4})
        own=pd.DataFrame({'user_id':['a','b','c','d','d'],
            'created_utc':[30*DAY,120*DAY,30*DAY-1,3*DAY-1,3*DAY]})
        pairs=pd.DataFrame({'user_id':['a','a','b','c'],
            'text':['bad','[removed]','[deleted]','great']})
        r=local_user_measures(features,own,pairs,FakeVader()).set_index('user_id')
        self.assertEqual(r.inactive_entire_days30_120.tolist(),[0.,1.,1.,1.])
        self.assertEqual(r.loc['a','vader_negative_count'],1)
        self.assertEqual(r.loc['a','vader_unknown_count'],1)
        self.assertEqual(r.loc['b','vader_unknown_count'],1)
        self.assertEqual(r.loc['d','vader_reply_count'],0)
        self.assertEqual(r.loc['d','early_contributions_days0_3'],1)
        self.assertEqual(r.loc['d','contributions_days3_30'],1)

    def test_week_grouped_crossfit_has_no_week_leakage(self):
        rng=np.random.default_rng(424);n=300
        data=pd.DataFrame({c:rng.normal(size=n) for c in BASELINE})
        data['user_id']=[str(i) for i in range(n)]
        # Monday entries; twelve rows per week, both treatments each week.
        data['entry_utc']=1514764800+(np.arange(n)//12)*7*DAY
        data['binary_treatment']=np.arange(n)%2
        data[OUTCOME]=rng.binomial(1,.2+.4*data.binary_treatment)
        data['outcome_observation_complete']=True;data['outcome_followup_days']=120
        result,audit=estimate_binary_ate(data,trees=5,split_by_week=True)
        self.assertEqual(audit.groupby('entry_utc').fold.nunique().max(),1)
        self.assertEqual(audit.fold.nunique(),5)
        self.assertEqual(result['parameters']['crossfit_split'],'entry-week grouped')
        self.assertEqual(result['n'],n)

if __name__=='__main__':unittest.main()
