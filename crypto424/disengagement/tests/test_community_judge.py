import unittest
from crypto424.disengagement.community_judge_dataset import LABELS,EVIDENCE_LABELS,negative_treatment,normalize_label
from crypto424.disengagement.evaluate_financial_judge import validate_judgment


class CommunityJudgeTests(unittest.TestCase):
    def test_dismissal_and_hostility_count_negative_ambiguity_stays_unknown(self):
        for label in ['dismissive_exclusionary','hostile']:self.assertTrue(negative_treatment(label))
        for label in ['positive','neutral']:self.assertFalse(negative_treatment(label))
        self.assertIsNone(negative_treatment('unclear'))
        self.assertIsNone(negative_treatment('Mixed'))

    def test_financial_specific_labels_not_accepted_as_interpersonal_labels(self):
        item={'example_id':'c','label':'not_present','evidence_quotes':['price fell'],
              'rationale':'Bad news.','needs_human_review':False}
        with self.assertRaises(ValueError):validate_judgment(item,'The price fell.',LABELS,EVIDENCE_LABELS)

    def test_parent_only_evidence_not_accepted(self):
        item={'example_id':'c','label':'negative','evidence_quotes':['idiot'],
              'rationale':'Personal insult.','needs_human_review':False}
        with self.assertRaises(ValueError):validate_judgment(item,'Here is how to recover your account.',LABELS,EVIDENCE_LABELS)
        item['label']='positive';item['evidence_quotes']=['how to recover your account']
        validate_judgment(item,'Here is how to recover your account.',LABELS,EVIDENCE_LABELS)

    def test_human_labels_case_and_legacy_aliases(self):
        self.assertEqual(normalize_label(' Positive '),'positive')
        self.assertEqual(normalize_label('Negative'),'negative')
        self.assertEqual(normalize_label('Mixed'),'unclear')
        self.assertEqual(normalize_label('Unclear'),'unclear')
        self.assertEqual(normalize_label('Supportive'),'positive')
        self.assertEqual(normalize_label('Hostile'),'negative')


if __name__=='__main__':unittest.main()
