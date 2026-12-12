import tempfile
import unittest
from pathlib import Path

import torch
from essay_scoring.data import Essay
from essay_scoring.models.han import HANRegressor,fit_han,_pad_batch
from essay_scoring.experimental.han import vocabulary_for
from essay_scoring.experimental.semantic_han import (initialize,config_for,fit,restore,state_hash,length_pairs,disruptions)


class SemanticHANTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.train=[Essay(1,'First sentence. Another sentence.',0),Essay(2,'Different sentence. More words here.',3)]
        self.validation=[Essay(3,'Validationonly text.',1),Essay(4,'Another validation text.',2)]
        self.vocabulary=vocabulary_for(self.train)

    def test_h00_matches_production_weights_and_training(self):
        original,metrics=fit_han(self.train,self.validation,(0,3),epochs=2,batch_size=16,seed=42,device='cpu')
        new,orders=fit(self.train,self.validation,(0,3),self.vocabulary,'H00',epochs=2)
        for key,value in original['weights'].items():torch.testing.assert_close(value,new['weights'][key],rtol=0,atol=0)
        self.assertEqual(original['training']['best_epoch'],new['training']['best_epoch'])
        self.assertNotIn('validationonly',new['vocabulary'])
        self.assertEqual(len(orders),2)

    def test_shared_initialization_and_padding_all_pooling_branches(self):
        tokens=_pad_batch([[[2,3],[4]],[[2]]])
        baseline=initialize(self.vocabulary,config_for('H00'),42)
        for experiment in ('H01','H02','H03','H08','H09'):
            model=initialize(self.vocabulary,config_for(experiment),42)
            self.assertEqual(state_hash(baseline,True),state_hash(model,True))
            model.eval()
            padded=torch.nn.functional.pad(tokens,(0,3,0,2))
            torch.testing.assert_close(model(tokens),model(padded),atol=1e-6,rtol=1e-6)
            model.train();model(tokens).sum().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertEqual(model(tokens).shape,(2,))

    def test_identical_glove_initialization_pad_unk_and_frozen(self):
        matrix=torch.randn(len(self.vocabulary)+2,100);matrix[0].zero_()
        frozen=initialize(self.vocabulary,config_for('H05'),42,matrix)
        trained=initialize(self.vocabulary,config_for('H06'),42,matrix)
        torch.testing.assert_close(frozen.embedding.weight,trained.embedding.weight,rtol=0,atol=0)
        self.assertFalse(frozen.embedding.weight.requires_grad)
        self.assertTrue(trained.embedding.weight.requires_grad)
        self.assertEqual(float(frozen.embedding.weight[0].norm()),0)

    def test_pair_criteria_usage_and_determinism(self):
        essays=[Essay(i,'word '*20,i%4) for i in range(30)]
        pairs,stats=length_pairs(essays,(0,3));self.assertEqual(pairs,length_pairs(essays,(0,3))[0])
        self.assertLessEqual(stats['max_essay_reuse'],2)
        for p in pairs:
            self.assertLessEqual(p['relative_length_difference'],.1)
            self.assertGreaterEqual(p['normalized_score_difference'],.2)
            self.assertGreater(essays[p['high_index']].score,essays[p['low_index']].score)

    def test_ranking_and_coherence_keep_update_and_regression_budget(self):
        control,orders=fit(self.train,self.validation,(0,3),self.vocabulary,'H00',epochs=1)
        pairs,_=length_pairs(self.train,(0,3))
        for experiment in ('H07','H09'):
            checkpoint,actual=fit(self.train,self.validation,(0,3),self.vocabulary,experiment,epochs=1,batch_orders=orders,pairs=pairs)
            self.assertEqual(actual,orders)
            self.assertEqual(checkpoint['training']['optimizer_updates'],control['training']['optimizer_updates'])
            self.assertEqual(checkpoint['training']['supervised_exposures'],control['training']['supervised_exposures'])
            self.assertGreaterEqual(checkpoint['training']['history'][0]['auxiliary_loss'],0)

    def test_disruptions_change_the_visible_token_input(self):
        from essay_scoring.models.han import _sentences
        essays=[Essay(i,' '.join(f'Sentence {i} number {j} has distinct words.' for j in range(65)),i%4) for i in range(12)]
        for i,(_,text) in disruptions(essays).items():
            self.assertNotEqual(_sentences(text,48,64),_sentences(essays[i].text,48,64))

    def test_disruption_noops_and_checkpoint_serialization(self):
        changed=disruptions(self.train)
        for index,(family,text) in changed.items():
            self.assertNotEqual(text,self.train[index].text)
            self.assertEqual(len(text.split()),len(self.train[index].text.split()))
        model=initialize(self.vocabulary,config_for('H08'),42).eval()
        checkpoint={'weights':model.state_dict(),'config':config_for('H08'),'vocabulary':self.vocabulary}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.pt';torch.save(checkpoint,path)
            loaded=restore(torch.load(path,weights_only=True))
        tokens=_pad_batch([[[2,3]],[[4]]]);torch.testing.assert_close(model(tokens),loaded(tokens),rtol=0,atol=0)
        with torch.inference_mode():
            d=loaded.diagnostics(tokens)
        self.assertTrue(all(0<=x<=1 for x in d['direct_pooling_unk_mass']))


if __name__=='__main__':unittest.main()
