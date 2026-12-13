import hashlib
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from essay_scoring.experimental.traits import (
    _asappp_labels, _native_labels, ASAPPP_BLOB_SHA, TRAITS
)
from essay_scoring.experimental.prompt_trait import (
    ModelConfig, PromptTraitModel, PromptTraitPredictor, prompt_token_ids, segment_spans,
    explain_prediction, FEATURE_COUNT
)

class TestTraitLabels(unittest.TestCase):
    def test_duplicate_conflicts_and_held_aside(self):
        data=("EssayID,Content,Organization,Word Choice,Sentence Fluency,Conventions\n"
              "1,4,3,3,3,3\n1,5,3,3,3,3\n2,6,6,6,6,6\n3,bad,bad,bad,bad,bad\n").encode()
        sha=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);(p/"Prompt-1.csv").write_bytes(data)
            with patch("essay_scoring.experimental.traits.ASAPPP_BLOB_SHA",(sha,)+ASAPPP_BLOB_SHA[1:]):
                labels,audit=_asappp_labels(p,1,{1,2})
            self.assertNotIn(1,labels);self.assertNotIn(3,labels)
            self.assertEqual(labels[2]["content"],1.0)
            self.assertEqual(audit["conflicting_allowed_ids"],1)
    def test_native_rater_mean_and_trait_mapping(self):
        rows=("essay_id\tessay_set\trater1_trait1\trater2_trait1\trater1_trait2\trater2_trait2\n"
              "17\t7\t3\t1\t0\t2\n18\t7\tbad\tbad\tbad\tbad\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"tiny.tsv";p.write_bytes(rows)
            labels=_native_labels(p,{7:{17}})
        self.assertAlmostEqual(labels[7][17]["content"],2/3)
        self.assertAlmostEqual(labels[7][17]["organization"],1/3)
        self.assertNotIn(18,labels[7])
        self.assertNotIn("style",labels[7][17])

class TestPromptTraitModel(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(42)
        self.cfg=ModelConfig(hidden=16,max_chunks=8,max_words=16,embedding_size=100,dropout=0.)
        self.vocab={"dog":2,"is":3,"computers":4,"help":5,"students":6,"libraries":7}
        self.model=PromptTraitModel(len(self.vocab)+2,prompt_token_ids(self.vocab),self.cfg)
        self.stats={str(s):{"mean":[0.]*FEATURE_COUNT,"std":[1.]*FEATURE_COUNT,"train_n":1} for s in range(1,9)}
    def test_prompt_head_shapes_and_backpropagation(self):
        tokens=torch.tensor([[[2,3,0],[4,0,0]],[[5,6,0],[0,0,0]]])
        p=torch.tensor([0,1]);features=torch.zeros(2,FEATURE_COUNT)
        out=self.model(tokens,p,features)
        self.assertEqual(tuple(out["traits"].shape),(2,len(TRAITS)))
        self.assertTrue(torch.isfinite(out["score"]).all())
        loss=out["score"].mean()+out["traits"].mean()+out["relevance_logit"].mean()+out["adequacy_logit"].mean()
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.embedding.weight.grad).all())
    def test_trained_heads_only_and_attribution(self):
        checkpoint={"kind":"prompt-trait-offline-v1","config":asdict(self.cfg),"weights":self.model.state_dict(),
                    "vocabulary":self.vocab,"length_stats":self.stats,"training":{"mode":"robust"}}
        pred=PromptTraitPredictor(checkpoint)
        row=pred.infer(["Computers help students."],1)[0]
        self.assertEqual(len(row["traits"]),5)
        self.assertFalse(row["signals_calibrated"])
        self.assertIsNotNone(row["adequacy_signal"])
        self.assertIsNone(pred.infer(["The cyclist left."],3)[0]["adequacy_signal"])
        self.assertIsNone(pred.infer(["I waited."],7)[0]["relevance_signal"])
        self.assertIsNone(pred.infer(["She is a dog."],8)[0]["relevance_signal"])
        text="Computers help students. Libraries are important."
        out=explain_prediction(pred,text,1)
        self.assertEqual(out["status"],"experimental_unvalidated_feedback")
        self.assertEqual(len(out["spans"]),2)
        for span in out["spans"]:
            self.assertEqual(span["text"],text[span["start"]:span["end"]])
            self.assertAlmostEqual(span["delta_raw"],out["prediction"]["score"]-span["score_without_span"])
        checkpoint["training"]={"mode":"holistic"}
        control=PromptTraitPredictor(checkpoint).infer(["She is a dog"],1)[0]
        self.assertEqual(control["traits"],{})
        self.assertIsNone(control["adequacy_signal"])
    def test_paragraph_offsets(self):
        text="First paragraph.\n\nSecond paragraph."
        spans=segment_spans(text)
        self.assertEqual([text[a:b].strip() for a,b in spans],["First paragraph.","Second paragraph."])

class TestResidualTraitModel(unittest.TestCase):
    def test_initial_adapter_preserves_original_score(self):
        from essay_scoring.experimental.residual_traits import ResidualTraitModel
        torch.manual_seed(42)
        x=torch.randn(4,73);base=torch.tensor([-2.,0.,1.,3.])
        for debiased in (False,True):
            model=ResidualTraitModel(73,debias_length=debiased).eval()
            self.assertTrue(torch.equal(model(x,base)["score"],base.sigmoid()))
    def test_debiased_direct_count_features_do_not_change_score_or_traits(self):
        from essay_scoring.experimental.residual_traits import ResidualTraitModel
        torch.manual_seed(42)
        model=ResidualTraitModel(73,debias_length=True).eval()
        with torch.no_grad():model.residual.weight.fill_(.1)
        x=torch.randn(2,73);y=x.clone();y[:,64:67]+=5.
        base=torch.tensor([.2,-.3]);a=model(x,base);b=model(y,base)
        self.assertTrue(torch.allclose(a["score"],b["score"]))
        self.assertTrue(torch.allclose(a["traits"],b["traits"]))
        self.assertFalse(torch.allclose(a["adequacy_logit"],b["adequacy_logit"]))

if __name__=="__main__":unittest.main()
