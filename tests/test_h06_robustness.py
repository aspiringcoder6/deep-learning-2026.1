import unittest
import torch
from essay_scoring.data import Essay
from essay_scoring.experimental.han import vocabulary_for
from essay_scoring.experimental.semantic_han import fit,config_for,initialize
from essay_scoring.experimental.h06_robustness import fit_h06,token_dropout,repetition_loss,repetition_pool


class H06RobustnessTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.train=[Essay(1,'First sentence. More ideas here.',0),Essay(2,'Other ideas. Different closing.',3)]
        self.val=[Essay(3,'A validationonly response.',1),Essay(4,'Another response.',2)]
        self.vocab=vocabulary_for(self.train)
        self.matrix=initialize(self.vocab,config_for('H06'),42).embedding.weight.detach().clone()

    def test_regression_control_matches_existing_h06(self):
        orders=[[0,1],[1,0]]
        old,_=fit(self.train,self.val,(0,3),self.vocab,'H06',matrix=self.matrix,epochs=2,batch_orders=orders)
        new,_=fit_h06(self.train,self.val,(0,3),self.vocab,self.matrix,orders,'CONTROL')
        for key in old['weights']:torch.testing.assert_close(old['weights'][key],new['weights'][key],rtol=0,atol=0)
        self.assertEqual(old['training']['best_epoch'],new['training']['best_epoch'])

    def test_teacher_detached_and_epsilon(self):
        original=torch.tensor([.4],requires_grad=True);repeated=torch.tensor([.6],requires_grad=True)
        loss=repetition_loss(repeated,original);loss.backward()
        self.assertIsNone(original.grad);self.assertGreater(float(repeated.grad),0)
        self.assertEqual(float(repetition_loss(torch.tensor([.41]),torch.tensor([.4]))),0)

    def test_dropout_preserves_padding_structure_and_only_eligible_tokens(self):
        tokens=torch.tensor([[[0,2,1],[3,4,0]],[[2,0,0],[0,0,0]]])
        changed,counts=token_dropout(tokens,1.,torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(tokens.eq(0),changed.eq(0)))
        self.assertTrue(torch.equal(tokens.ne(0).any(-1),changed.ne(0).any(-1)))
        self.assertEqual(counts['replaced'],counts['eligible']);self.assertEqual(int(changed[0,0,2]),1)
        a,_=token_dropout(tokens,.03,torch.Generator().manual_seed(42));b,_=token_dropout(tokens,.03,torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(a,b))

    def test_repetition_pool_excludes_raw_and_visible_noops(self):
        from essay_scoring.models.han import _encode,_sentences
        pool,counts,audit=repetition_pool(self.train,self.vocab)
        self.assertTrue(pool)
        for i,tokens in pool.items():self.assertNotEqual(tokens,_encode(_sentences(self.train[i].text,48,64),self.vocab))
        self.assertTrue(all(r['raw_changed'] and r['visible_changed'] for r in audit if r['essay_id'] in [self.train[i].essay_id for i in pool]))

    def test_budgets_and_validation_vocabulary_unchanged(self):
        orders=[[0,1]]
        for experiment in ('H11','H12a','H12b','H13'):
            pairs=[{'high_index':1,'low_index':0}]
            ckpt,_=fit_h06(self.train,self.val,(0,3),self.vocab,self.matrix,orders,experiment,pairs=pairs)
            self.assertEqual(ckpt['training']['optimizer_updates'],1)
            self.assertEqual(ckpt['training']['supervised_exposures'],2)
            self.assertNotIn('validationonly',ckpt['vocabulary'])
            self.assertEqual(ckpt['config'],config_for('H06'))


if __name__=='__main__':unittest.main()
