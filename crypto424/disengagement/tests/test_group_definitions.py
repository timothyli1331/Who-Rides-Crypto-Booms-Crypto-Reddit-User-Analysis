"""Check added definitions against the actual group implementations."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from crypto424 import cohorts, placebo, retention, causal, prices, config as C
from crypto424.timeutil import months
from crypto424.disengagement import group_definitions as shared
from crypto424.disengagement import project_constants, features, price_feasibility
from crypto424.disengagement.rolling_disengagement import spell_summary, DAY

class GroupDefinitionTests(unittest.TestCase):
    def activity(self):
        ids=pd.Index(['new','stay','return','recent','outside','exact_cutoff'])
        first=np.array(['2017-11','2016-01','2016-01','2017-03','2016-01','2016-11'])
        active={m:np.array([],dtype=int) for m in months('2017-05','2018-04')}
        active['2017-05']=np.array([1])
        active['2017-11']=np.array([0,1,2,3,5])
        active['2018-02']=np.array([0,2])
        active['2018-04']=np.array([1,2])
        return cohorts.Activity(ids,first,active)

    def test_default_memberships_equal_group_outputs(self):
        act=self.activity();got=shared.group_memberships(act,'2017-11')
        old,stay,ret=placebo.split_existing(act,'2017-11')
        for key,value in [('existing',old),('stayers',stay),('returners',ret)]:
            np.testing.assert_array_equal(got[key],value)
        np.testing.assert_array_equal(got['stayers'],[1])
        np.testing.assert_array_equal(got['returners'],[2])
        self.assertNotIn(5,got['existing'])

    def test_retention_uses_exact_month_after_window_end(self):
        act=self.activity();got=shared.group_retention_table(act,'2017-11',horizons=[3])
        expected=retention.retention(act,[0],'2018-01',horizons=[3])[3]
        self.assertEqual(got.loc[3,'newcomers'],expected)
        self.assertEqual(expected,0)  # February activity is not April retention.

    def test_sample_labels_preserve_unknowns_and_distinguish_post_gap_resumption(self):
        table=pd.DataFrame({'user_id':list('abcdefg')})
        lookup=pd.DataFrame({'user_id':list('abcdefg'),
          'author':['new','stay','return','recent','outside','exact_cutoff','missing']})
        got=shared.annotate_group_definitions(table,lookup,self.activity(),'2017-11',horizons=[3])
        self.assertEqual(got.group_cohort_status.tolist(),
          ['newcomer','stayer','returner','other_active','inactive_in_window','other_active','unknown_author'])
        self.assertEqual(got.group_retained_3m.iloc[:3].tolist(),[0.,1.,1.])
        self.assertTrue(pd.isna(got.group_retained_3m.iloc[-1]))
        self.assertNotIn('author',got)
        self.assertTrue(spell_summary([0,95*DAY],0,120*DAY)['resumed_after_first_gap'])
        self.assertEqual(got.group_cohort_status.iloc[1],'stayer')

    def test_missing_months_do_not_imply_absence(self):
        act=self.activity();del act.active['2017-06']
        with self.assertRaisesRegex(ValueError,'coverage missing'):
            shared.group_memberships(act,'2017-11')
        act=self.activity();del act.active['2018-04']
        got=shared.group_retention_table(act,'2017-11',horizons=[3])
        self.assertTrue(got.loc[3].isna().all())

    def test_one_month_convention_matches_causal_module(self):
        act=self.activity()
        with tempfile.TemporaryDirectory() as d:
            pd.DataFrame({'author':['new'],'sub':['bitcoin'],'n':[1]}).to_parquet(Path(d)/'2017-11.parquet')
            original=causal.newcomer_table(act,auth_dir=d,h_list=[3],start='2017-11',last='2018-02')
        got=shared.group_retention_table(act,'2017-11',horizons=[3],window_length=1)
        self.assertEqual(got.loc[3,'newcomers'],original.retained_3.mean())
        self.assertEqual(got.loc[3,'stayers'],original.stayer_share_3.iloc[0])

    def test_new_features_use_group_configuration(self):
        self.assertEqual(project_constants.SUBS,C.SUBS)
        self.assertEqual(project_constants.SUBS_ALL,C.SUBS_ALL)
        self.assertEqual(features.CRYPTO_SUBS,set(C.SUBS_ALL))
        self.assertIsNone(project_constants.TRACKED_SELECTION)

    def test_price_feasibility_reuses_group_implementation(self):
        self.assertIs(price_feasibility.configure,prices.configure)
        self.assertIs(price_feasibility.run,prices.run)
        self.assertIs(price_feasibility.clean_prices,prices.clean_prices)
        with self.assertRaisesRegex(ValueError,'explicit'):
            price_feasibility.s6_feasibility()

    def test_missing_author_inputs_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError,'explicit'):
            shared.annotate_group_definitions(pd.DataFrame({'user_id':['a']}),pd.DataFrame(),self.activity(),'2017-11')
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(FileNotFoundError,'original inputs'):
                shared.align_local_snapshot(d,d)

if __name__=='__main__':unittest.main()
