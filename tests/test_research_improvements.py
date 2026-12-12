"""Focused checks for leakage, encoding preservation, and experimental selection."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from essay_scoring.data import Essay
from essay_scoring.experimental.features import repair_text, ENCODING_VERSION, ridge_pipeline
from essay_scoring.experimental.han import EarlyStopping, fit_experimental_han, vocabulary_for
from essay_scoring.experimental.robustness import sample_validation, probes, evaluate_suite


class EncodingTests(unittest.TestCase):
    def test_mixed_utf8_before_cp1252_and_preserve_unknown(self):
        text='aren\x92t '+bytes.fromhex('e2809d').decode('latin1')+' \x81 \x9d typo mispelled'
        expected='aren’t ” \x81 \x9d typo mispelled'
        self.assertEqual(repair_text(text),expected)
        self.assertEqual(repair_text(expected),expected)

    def test_pipeline_repairs_identically_at_fit_and_predict(self):
        model=ridge_pipeline(encoding=ENCODING_VERSION)
        model.fit(['aren\x92t many words','different content here'],[1,3])
        np.testing.assert_array_equal(model.predict(['aren\x92t many words']),model.predict(['aren’t many words']))


class TrainOnlyFeatures(unittest.TestCase):
    def test_validation_does_not_fit_vocabulary_or_scaler(self):
        model=ridge_pipeline(length=True,chars=True)
        model.fit(['alpha beta','alpha beta gamma delta'],[1,2])
        branches=dict(model['features'].transformer_list)
        mean=branches['length']['scale'].mean_.copy()
        model.predict(['validationonly '*100])
        self.assertNotIn('validationonly',branches['word'].vocabulary_)
        self.assertAlmostEqual(mean[0],3)
        np.testing.assert_array_equal(mean,branches['length']['scale'].mean_)


class HANControls(unittest.TestCase):
    def test_matched_cpu_control_equals_production_training(self):
        from essay_scoring.models.han import fit_han
        torch.set_num_threads(2)
        train=[Essay(1,'First example essay.',2),Essay(2,'Another training essay.',4)]
        val=[Essay(3,'Validation example.',3)]
        original,_=fit_han(train,val,(0,6),epochs=2,batch_size=2,seed=42,device='cpu')
        experimental=fit_experimental_han(train,val,(0,6),vocabulary=vocabulary_for(train),epochs=2,batch_size=2,seed=42)
        self.assertEqual(original['vocabulary'],experimental['vocabulary'])
        for key in original['weights']:
            torch.testing.assert_close(original['weights'][key],experimental['weights'][key],rtol=0,atol=0)

    def test_early_stopping_min_delta_and_true_best_restore(self):
        torch.set_num_threads(2)
        train=[Essay(1,'Train vocabulary.',0),Essay(2,'More train words.',1)]
        val=[Essay(3,'Unseenvalidation.',0)]
        vocab=vocabulary_for(train)
        with patch('essay_scoring.experimental.han._predict',side_effect=[[.5],[.49995],[.6],[.7]]):
            ckpt=fit_experimental_han(train,val,(0,1),vocabulary=vocab,epochs=20,patience=3,batch_size=2)
        self.assertEqual(ckpt['training']['epochs'],4)
        self.assertEqual(ckpt['training']['best_epoch'],2)
        self.assertNotIn('unseenvalidation',ckpt['vocabulary'])
        self.assertEqual(ckpt['max_sentences'],48)


class RobustnessProtocol(unittest.TestCase):
    def test_sampling_deterministic_validation_only(self):
        train=[Essay(i,'word '*i,i%4) for i in range(1,40)]
        val=[Essay(100+i,'text '*i,i%4) for i in range(1,40)]
        a=sample_validation(val,train,(0,3));b=sample_validation(val,train,(0,3))
        self.assertEqual(a,b);self.assertEqual(len(a),12)
        self.assertTrue(set(e.essay_id for e in a)<=set(e.essay_id for e in val))
        self.assertEqual(len(set(e.essay_id for e in a)),12)

    def test_length_matched_probes_and_noop_denominators(self):
        text='One sentence with four words. A different second sentence.'
        suite=probes(text,['keyword'],42)
        for key in ('sentence_repetition_length_matched','off_topic_length_matched','gibberish'):
            self.assertEqual(len(text.split()),len(suite[key][0].split()))
        rows=[{'essay_id':1,'transformation':'original','eligible':True,'changed':False,'quality_preserving_intent':True,'text':'a'},
              {'essay_id':1,'transformation':'paragraph_shuffle','eligible':False,'changed':False,'quality_preserving_intent':False,'text':'a'}]
        _,summary=evaluate_suite(rows,lambda texts:[1.]*len(texts),(0,3))
        self.assertEqual(summary['paragraph_shuffle']['valid_denominator'],0)
        self.assertIsNone(summary['paragraph_shuffle']['inflation_rate_gt_5pct'])


class CrossPromptIsolation(unittest.TestCase):
    def test_target_never_loaded_and_source_targets_normalized(self):
        from essay_scoring.experimental.cross_prompt import prepare_source_fold,denormalize_target
        from essay_scoring.data import SCORE_RANGES
        called=[]
        def fake(data,manifest,source):
            called.append(source)
            low,high=SCORE_RANGES[source]
            return {'train':[Essay(source,'Source train text.',high)],'validation':[Essay(100+source,'Validationonly.',low)]},'same-sha'
        with patch('essay_scoring.experimental.cross_prompt.load_training_split',side_effect=fake):
            pooled,vocabulary=prepare_source_fold(3)
        self.assertNotIn(3,called);self.assertEqual(len(called),7)
        self.assertTrue(all(e.normalized_score==1 for e in pooled['train']))
        self.assertTrue(all(e.normalized_score==0 for e in pooled['validation']))
        self.assertNotIn('validationonly',vocabulary)
        self.assertEqual(denormalize_target(0.5,8),30)


if __name__=='__main__':unittest.main()
