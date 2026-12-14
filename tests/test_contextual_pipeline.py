"""Offline contract tests; use a toy tokenizer/encoder, never fit real models."""
from contextlib import nullcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from essay_scoring.contextual.prepare import SpanAligner,make_record
from essay_scoring.contextual.schema import TRAITS,SCORE_HEADS,fit_length_stats,EFFECTIVENESS,sha256_file
from essay_scoring.contextual.inputs import ContextCollator,InputConfig,text_windows,input_spans
from essay_scoring.contextual.model import ContextualAES,ModelConfig,FrozenFeatureCache,encoder_weight_hash
from essay_scoring.contextual.objectives import document_loss,span_loss,pair_loss,class_weights
from essay_scoring.contextual.schedule import rotate,make_schedule,describe_schedule,TrainingData,TaskBatch
from essay_scoring.contextual.evaluation import evaluate_documents,evaluate_spans
from essay_scoring.contextual.predictor import review,ordinal_distribution
from essay_scoring.contextual.training import atomic_save,atomic_json,load_checkpoint,verified_best,canonical_hash,train_stage,gradient_step,make_optimizer,summarized

class FakeEncoding(dict):
    def __init__(self,sequence_ids=None,**kwargs):
        super().__init__(**kwargs);self._sequence_ids=sequence_ids
    def sequence_ids(self):return self._sequence_ids

class FakeFastTokenizer:
    is_fast=True;pad_token_id=0;model_max_length=512
    def __init__(self):self.vocab={};self.reverse={}
    def _tokenize(self,text):
        ids=[];offsets=[]
        for m in re.finditer(r"\w+|[^\w\s]",text):
            key=m.group().casefold()
            if key not in self.vocab:
                self.vocab[key]=len(self.vocab)+4;self.reverse[self.vocab[key]]=key
            ids.append(self.vocab[key]);offsets.append((m.start(),m.end()))
        return ids,offsets
    def encode(self,text,**kw):return self._tokenize(text)[0]
    def decode(self,ids,**kw):return " ".join(self.reverse.get(i,"?") for i in ids)
    def num_special_tokens_to_add(self,pair=False):return 3 if pair else 2
    def __call__(self,text,other=None,**kw):
        a,offsets=self._tokenize(text)
        if other is None:return FakeEncoding(input_ids=a,offset_mapping=offsets)
        b,_=self._tokenize(other)
        limit=kw["max_length"]-len(b)-3
        if limit<0:raise ValueError("Overlong essay")
        a=a[:limit]
        ids=[1]+a+[2]+b+[2]
        seq=[None]+[0]*len(a)+[None]+[1]*len(b)+[None]
        return FakeEncoding(seq,input_ids=ids,attention_mask=[1]*len(ids),token_type_ids=[0]*(len(a)+2)+[1]*(len(b)+1))

class ToyEncoder(nn.Module):
    def __init__(self,h=12):
        super().__init__();self.config=SimpleNamespace(hidden_size=h,max_position_embeddings=512)
        self.embedding=nn.Embedding(4096,h)
        self.encoder=nn.Module();self.encoder.layer=nn.ModuleList([nn.Linear(h,h),nn.Linear(h,h)])
        self.register_buffer("scalar_buffer",torch.tensor(7.))
    def forward(self,input_ids,attention_mask,token_type_ids=None,return_dict=True):
        x=self.embedding(input_ids)
        context=(x*attention_mask.unsqueeze(-1)).sum(1,keepdim=True)/attention_mask.sum(1,keepdim=True).clamp_min(1).unsqueeze(-1)
        for layer in self.encoder.layer:x=torch.tanh(layer(x+context))
        return SimpleNamespace(last_hidden_state=x)

def ctx(key,essay_set=0,source="",ref="",task="independent"):
    return {"id":key,"essay_set":essay_set,"prompt_title":key,
            "prompt":"Explain the effects of computers and provide relevant evidence.",
            "rubric":"Content clarity organization relevant evidence.",
            "source_text":source,"source_reference":ref,
            "source_kind":"full_passage" if source else "reference_only" if ref else "none",
            "source_required":task=="source","task":task,"provenance":"toy"}

def record(key,text,context,s=0,labels=None,traits=None):
    r=make_record(key,text,context,essay_set=s,score_labels=labels,traits=traits)
    r["group_id"]=key;return r

def add_span(row,a,b,eff=1,role=3):
    sp={"start":a,"end":b,"effectiveness":eff,"role":role,"span_sha256":sha256(row["text"][a:b].encode()).hexdigest()}
    row["spans"].append(sp);return sp

class ContextualContractTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(123)
        self.contexts={
            "asap1_1":ctx("asap1_1",1),
            "asap1_3":ctx("asap1_3",3,source="The cyclist crossed abandoned settlements. The heat depleted his water and hills slowed him down. He did not find a working water pump.",task="source"),
            "ext":ctx("ext",ref="The Challenge of Exploring Venus",task="source"),
            "other":ctx("other")}
        self.a=record("a","Computers help students. They provide useful information.", "asap1_1",1,{"asap1_1":9},[.8]*len(TRAITS))
        self.b=record("b","Computers are sometimes useful.", "asap1_1",1,{"asap1_1":3},[None]*len(TRAITS))
        self.c=record("c","The cyclist was exhausted by heat and hills. Water was scarce.","asap1_3",3,{"asap1_3":3},[.7]*len(TRAITS))
        self.e=record("e","A clear claim. Relevant and specific evidence.","ext",0,{"asap2":5,"persuade":5})
        self.sp=add_span(self.e,15,len(self.e["text"]),2,3)
        self.rows=[self.a,self.b,self.c,self.e]
        self.stats=fit_length_stats(self.rows)
        self.tokenizer=FakeFastTokenizer()
        self.cfg=InputConfig(max_sequence=128,essay_tokens=48,overlap=8,max_chunks=8,source_tokens=20,source_overlap=4,source_top_k=2)
        self.collator=ContextCollator(self.tokenizer,self.contexts,self.stats,self.cfg)
        self.model=ContextualAES(ToyEncoder(),ModelConfig(document_dim=24,document_layers=1,heads=4,dropout=0.,max_chunks=8,encoder_microbatch=2))
        self.model.configure_encoder(0);self.model.eval()
    def test_exact_and_ambiguous_alignment(self):
        a=SpanAligner("One phrase. Exact words here. One phrase.")
        self.assertEqual(a.align(12,27,"Exact words here")[:2],(12,28))
        self.assertIsNone(SpanAligner("One phrase. One phrase.").align("","", "One phrase."))
        w=SpanAligner("First line.\nNext   phrase.")
        b=w.align("","","Next phrase.")
        self.assertEqual(w.text[b[0]:b[1]],"Next   phrase.")
    def test_token_and_passage_coverage(self):
        t=" ".join("w"+str(i) for i in range(180))
        windows,coverage,limited=text_windows(self.tokenizer,t,20,5,3)
        self.assertTrue(limited);self.assertLess(coverage,1.)
        self.assertEqual(windows[0]["start"],0);self.assertEqual(windows[-1]["end"],len(t))
        for w in windows:self.assertEqual(w["text"],t[w["start"]:w["end"]])
        t="First sentence. More detail.\r\n\r\nSecond paragraph."
        self.assertEqual([t[a:b] for a,b in input_spans(t)],["First sentence.","More detail.","Second paragraph."])
        self.assertEqual([t[a:b] for a,b in input_spans(t,"paragraph")],["First sentence. More detail.","Second paragraph."])
    def test_context_sources_are_not_confused(self):
        context,retrieved=self.collator.builder._context(self.contexts["ext"],self.e["text"])
        self.assertIn("title only",context);self.assertNotIn("Reading evidence:",context);self.assertFalse(retrieved)
        context,retrieved=self.collator.builder._context(self.contexts["asap1_3"],self.c["text"])
        self.assertIn("Reading evidence:",context);self.assertTrue(retrieved)
        for r in retrieved:self.assertEqual(r["text"],self.contexts["asap1_3"]["source_text"][r["start"]:r["end"]])
        batch=self.collator.documents([self.c,self.e])
        self.assertTrue(batch["coverage"][0]["source_conditioned"])
        self.assertFalse(batch["coverage"][1]["source_conditioned"])
        self.assertTrue(batch["essay_mask"].any(1).all())
        self.assertTrue((batch["essay_mask"]<=batch["attention_mask"].bool()).all())
    def test_document_ordinal_losses_and_length_isolation(self):
        batch=self.collator.documents(self.rows)
        out=self.model.documents(batch)
        self.assertEqual(out["traits"].shape,(len(self.rows),len(TRAITS)))
        for head,(lo,hi) in SCORE_HEADS.items():
            self.assertEqual(out["ordinal"][head].shape,(len(self.rows),hi-lo))
            self.assertTrue((out["ordinal"][head][:,:-1]>=out["ordinal"][head][:,1:]).all())
            self.assertAlmostEqual(sum(ordinal_distribution(out["ordinal"][head][0].detach())),1.,places=5)
        modified={**batch,"length_features":batch["length_features"]+9.}
        other=self.model.documents(modified)
        self.assertTrue(torch.equal(other["traits"],out["traits"]))
        for head in SCORE_HEADS:self.assertTrue(torch.equal(other["scores"][head],out["scores"][head]))
        self.assertFalse(torch.equal(other["adequacy_logit"],out["adequacy_logit"]))
        loss,parts=document_loss(out,batch)
        self.assertTrue(torch.isfinite(loss))
        # Synthetic graph contract only: no optimizer or parameter update.
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.heads["asap1_1"].latent.weight.grad).all())
        self.assertFalse(any(p.grad is not None for p in self.model.encoder.parameters()))
    def test_span_and_pair_contracts(self):
        batch=self.collator.spans([(self.e,self.sp)])
        out=self.model.spans(batch)
        self.assertEqual(tuple(out["effectiveness"].shape),(1,3))
        self.assertEqual(tuple(out["roles"].shape),(1,7))
        self.assertTrue(torch.isfinite(span_loss(out,batch,class_weights([self.e]))[0]))
        p={"positive_id":"a","negative_id":"b","negative_context_id":"asap1_1","head":"asap1_1","kind":"human_length_rank","higher_is_shorter":False}
        q={"positive_id":"e","negative_id":"e","negative_context_id":"other","head":"asap2","kind":"wrong_prompt"}
        batch=self.collator.pairs([p,q],{r["id"]:r for r in self.rows})
        self.assertEqual([r["context_id"] for r in batch["records"]],["asap1_1","ext","asap1_1","other"])
        self.assertEqual(batch["records"][3]["text"],self.e["text"])
        self.assertEqual(batch["records"][2]["score_labels"],{})
        self.assertTrue(torch.isfinite(pair_loss(self.model.documents(batch),batch)[0]))
    def test_real_gradient_step_aggregates_by_task_name(self):
        # Exercise the genuine accumulation/backward/optimizer path on the
        # tiny fixture, not the downloaded encoder or any student dataset.
        p={"positive_id":"a","negative_id":"b","negative_context_id":"asap1_1","head":"asap1_1","kind":"human_length_rank","higher_is_shorter":False}
        q={"positive_id":"e","negative_id":"e","negative_context_id":"other","head":"asap2","kind":"wrong_prompt"}
        data=SimpleNamespace(target_index={r["id"]:r for r in (self.a,self.b,self.c)},external_index={"e":self.e})
        group=[TaskBatch("external_documents",[self.e]),TaskBatch("external_spans",[(self.e,self.sp)]),TaskBatch("external_pairs",[q]),
               TaskBatch("target_documents",[self.a,self.b,self.c]),TaskBatch("target_pairs",[p]),TaskBatch("replay_documents",[self.e]),
               TaskBatch("replay_spans",[(self.e,self.sp)]),TaskBatch("external_documents",[self.e])]
        settings={"lr_heads":3e-4,"lr_encoder":1.5e-5,"weight_decay":.01}
        losses=json.loads((Path(__file__).resolve().parents[1]/"configs/contextual-training-v1.json").read_text(encoding="utf8"))["losses"]
        encoder_before=encoder_weight_hash(self.model.encoder)
        trainable_before={name:p.detach().clone() for name,p in self.model.named_parameters() if p.requires_grad}
        self.model.train()
        optimizer=make_optimizer(self.model,settings)
        scaler=torch.amp.GradScaler("cuda",enabled=False)
        running={}
        skipped,norm=gradient_step(self.model,optimizer,scaler,settings,SimpleNamespace(max_grad_norm=1.),group,
                                  self.collator,data,losses,class_weights([self.e]),None,nullcontext,running)
        self.assertFalse(skipped);self.assertTrue(math.isfinite(norm))
        self.assertEqual(set(running),{batch.task for batch in group})
        self.assertEqual(running["external_documents"]["batches"],2)
        self.assertEqual(sum(stats["batches"] for stats in running.values()),len(group))
        json.dumps(summarized(running),allow_nan=False)
        self.assertEqual(encoder_weight_hash(self.model.encoder),encoder_before)
        self.assertTrue(any(not torch.equal(trainable_before[n],p) for n,p in self.model.named_parameters() if p.requires_grad))
    def test_frozen_cache_and_partial_freeze(self):
        batch=self.collator.documents([self.a,self.c])
        with tempfile.TemporaryDirectory() as directory:
            fp=encoder_weight_hash(self.model.encoder)
            cache=FrozenFeatureCache(Path(directory)/"cache.sqlite",fp,self.model.raw_dim)
            a=self.model.encode_windows(batch,cache);b=self.model.encode_windows(batch,cache)
            self.assertTrue(torch.equal(a,b));self.assertGreater(cache.hits,0)
            cache.close()
        self.model.configure_encoder(1)
        self.assertTrue(all(p.requires_grad for p in self.model.encoder.encoder.layer[-1].parameters()))
        self.assertTrue(all(not p.requires_grad for p in self.model.encoder.encoder.layer[0].parameters()))
    def test_validation_metrics_and_review(self):
        rank={"positive_id":"a","negative_id":"b","head":"asap1_1","kind":"human_length_rank","higher_is_shorter":True}
        m,pred=evaluate_documents(self.model,self.collator,[self.a,self.b],2,rank_pairs=[rank])
        self.assertEqual(len(pred),2);self.assertEqual(m["higher_score_shorter_pairs"],1)
        self.assertIsNotNone(m["trait_normalized_mae"])
        m=evaluate_spans(self.model,self.collator,[(self.e,self.sp)],1)
        self.assertEqual(m["effectiveness"]["n"],1)
        text="Computers help learning. More detail is important."
        result=review(self.model,self.collator,text,1,nullcontext,batch_size=1)
        self.assertEqual(len(result["passages"]),2);self.assertEqual(result["passage_ablation_count"],2)
        for p in result["passages"]:
            self.assertEqual(p["text"],text[p["start"]:p["end"]])
            d=p["removal_sensitivity"]
            self.assertAlmostEqual(d["original_minus_without_passage"],result["raw_model_score_diagnostic"]-d["score_after_removal"],places=3)
        tiny=review(self.model,self.collator,"She is a dog.",1,nullcontext)
        self.assertEqual(tiny["score_status"],"manual_review_required");self.assertIsNone(tiny["score"])
        self.assertIsNotNone(tiny["raw_model_score_diagnostic"])
        short=review(self.model,self.collator,"Heat depleted water.",3,nullcontext)
        self.assertNotIn("insufficient_text_for_full_essay_review",short["review_flags"])
    def test_schedule_rotation_and_checkpoint_integrity(self):
        pool=list(range(19))
        self.assertEqual(rotate(pool,7,0,17),rotate(pool,7,0,17))
        covered=set(sum([rotate(pool,7,e,17) for e in range(3)],[]))
        self.assertEqual(covered,set(pool))
        data=SimpleNamespace(external_train=[self.e],target_train=[self.a,self.b],train_spans=[(self.e,self.sp)],
                             external_pairs=[],target_pairs=[{}])
        cfg={"doc_batch":2,"span_batch":2,"pair_batch":1,"span_per_epoch":0,"pairs_per_epoch":0,
             "target_span_replay":1,"target_doc_replay":1,"accum":2,"pretrain_epochs":2,"finetune_epochs":3}
        schedule=make_schedule(data,cfg,"finetune",0,42)
        self.assertEqual({t.task for t in schedule},{"target_documents","target_pairs","replay_spans","replay_documents"})
        self.assertEqual(describe_schedule(data,cfg,"finetune",42)["planned_optimizer_steps"],6)
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);stage=out/"finetune";stage.mkdir();run_id=canonical_hash({"test":True});path=stage/"best.pt"
            atomic_save(path,{"version":1,"run_id":run_id,"stage":"finetune","kind":"best","epoch":1,"model":self.model.state_dict()})
            h=sha256_file(path)
            atomic_json(stage/"best.json",{"run_id":run_id,"stage":"finetune","checkpoint_sha256":h,"epoch":1})
            atomic_json(stage/"complete.json",{"run_id":run_id,"best_checkpoint_sha256":h})
            loaded,_=verified_best(out,run_id,"finetune")
            self.assertEqual(loaded["epoch"],1)
            with self.assertRaises(ValueError):load_checkpoint(path,run_id,"pretrain","best")

    def test_runner_resume_without_parameter_updates(self):
        # Emulate completed optimizer boundaries, never call optimizer.step or
        # backward. Exercise the real stage checkpoint/resume and handoff code.
        data=SimpleNamespace(external_train=[self.e],external_validation=[self.e],target_train=[self.a,self.b],
            target_validation=[self.a,self.b],train_spans=[(self.e,self.sp)],validation_spans=[(self.e,self.sp)],
            external_pairs=[],target_pairs=[],validation_pairs=[{"kind":"human_length_rank","positive_id":"a",
                "negative_id":"b","head":"asap1_1","higher_is_shorter":True}])
        settings={"doc_batch":1,"span_batch":1,"pair_batch":1,"span_per_epoch":0,"pairs_per_epoch":0,
                  "target_span_replay":1,"target_doc_replay":1,"span_val_limit":0,"cache_frozen":False,
                  "accum":1,"pretrain_epochs":1,"finetune_epochs":1,"pretrain_unfreeze_last":0,
                  "finetune_unfreeze_last":0,"lr_heads":.0003,"lr_encoder":.00001,"weight_decay":.01}
        args=SimpleNamespace(seed=42,warmup_ratio=.05,save_every=1,log_every=1000,max_grad_norm=1.)
        meta={"run_id":"toy-resume","identity":{"gradient_checkpointing":False}}
        original={k:v.clone() for k,v in self.model.state_dict().items()}
        calls=[0]
        def boundary(model,optimizer,scaler,settings,args,group,collator,data,losses,weights,cache,amp,running):
            calls[0]+=1
            if calls[0]==2:raise KeyboardInterrupt()
            for task in group:
                m=running.setdefault(task.task,{"batches":0,"loss":0.})
                m["batches"]+=1
            return True,0.
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);plan=describe_schedule(data,settings,"pretrain",args.seed)
            with patch("essay_scoring.contextual.training.gradient_step",side_effect=boundary):
                with self.assertRaises(KeyboardInterrupt):
                    train_stage(args,"pretrain",self.model,self.collator,data,settings,{},meta,run,torch.device("cpu"),"fp32",plan)
                saved=load_checkpoint(run/"pretrain"/"last.pt",meta["run_id"],"pretrain","last")
                self.assertEqual(saved["cursor"],1)
                train_stage(args,"pretrain",self.model,self.collator,data,settings,{},meta,run,torch.device("cpu"),"fp32",plan)
                plan=describe_schedule(data,settings,"finetune",args.seed)
                train_stage(args,"finetune",self.model,self.collator,data,settings,{},meta,run,torch.device("cpu"),"fp32",plan)
            verified_best(run,meta["run_id"],"finetune")
        for k,v in self.model.state_dict().items():self.assertTrue(torch.equal(v,original[k]))

    def test_toy_training_checkpoint_real_optimizer_resume(self):
        # Test actual optimizer state and mixed-task loss summaries through an
        # interrupted two-stage run, exclusively on the synthetic fixture.
        p={"positive_id":"a","negative_id":"b","negative_context_id":"asap1_1","head":"asap1_1","kind":"human_length_rank","higher_is_shorter":True}
        q={"positive_id":"e","negative_id":"e","negative_context_id":"other","head":"asap2","kind":"wrong_prompt"}
        data=SimpleNamespace(external_train=[self.e],external_validation=[self.e],target_train=[self.a,self.b],
            target_validation=[self.a,self.b],train_spans=[(self.e,self.sp)],validation_spans=[(self.e,self.sp)],
            external_pairs=[q],target_pairs=[p],validation_pairs=[p],external_index={"e":self.e},target_index={"a":self.a,"b":self.b})
        settings={"doc_batch":1,"span_batch":1,"pair_batch":1,"span_per_epoch":0,"pairs_per_epoch":0,
                  "target_span_replay":1,"target_doc_replay":1,"span_val_limit":0,"cache_frozen":True,
                  "accum":2,"pretrain_epochs":1,"finetune_epochs":1,"pretrain_unfreeze_last":0,
                  "finetune_unfreeze_last":0,"lr_heads":.0003,"lr_encoder":.00001,"weight_decay":.01}
        losses=json.loads((Path(__file__).resolve().parents[1]/"configs/contextual-training-v1.json").read_text(encoding="utf8"))["losses"]
        args=SimpleNamespace(seed=42,warmup_ratio=.05,save_every=1,log_every=1000,max_grad_norm=1.)
        meta={"run_id":"toy-optimizer-resume","identity":{"gradient_checkpointing":False}}
        encoder_before=encoder_weight_hash(self.model.encoder)
        calls=[0]
        def interrupt_once(*a,**kw):
            calls[0]+=1
            if calls[0]==2:raise KeyboardInterrupt()
            return gradient_step(*a,**kw)
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);plan=describe_schedule(data,settings,"pretrain",args.seed)
            with patch("essay_scoring.contextual.training.gradient_step",side_effect=interrupt_once):
                with self.assertRaises(KeyboardInterrupt):
                    train_stage(args,"pretrain",self.model,self.collator,data,settings,losses,meta,run,torch.device("cpu"),"fp32",plan)
            saved=load_checkpoint(run/"pretrain"/"last.pt",meta["run_id"],"pretrain","last")
            self.assertEqual(saved["cursor"],2);self.assertEqual(saved["global_step"],1)
            self.assertTrue(saved["optimizer"]["state"])
            self.assertTrue(all(isinstance(key,str) for key in saved["running"]))
            for stage in ("pretrain","finetune"):
                plan=describe_schedule(data,settings,stage,args.seed)
                train_stage(args,stage,self.model,self.collator,data,settings,losses,meta,run,torch.device("cpu"),"fp32",plan)
                verified_best(run,meta["run_id"],stage)
                saved=load_checkpoint(run/stage/"last.pt",meta["run_id"],stage,"last")
                self.assertEqual(saved["global_step"],plan["planned_optimizer_steps"])
                self.assertEqual(saved["skipped_steps"],0)
        self.assertEqual(encoder_weight_hash(self.model.encoder),encoder_before)

if __name__=="__main__":unittest.main()
