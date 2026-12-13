"""Frozen-H06 residual trait adapters for the eight fixed prompts.

The new score is baseline logit plus a bounded learned residual. The original
checkpoint is immutable. Auxiliary scores/signals and span sensitivities remain
experimental until independently calibrated and reviewed.
"""
import hashlib
import json
from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F

from essay_scoring.data import SCORE_RANGES
from essay_scoring.models.han import HANPredictor, _sentences, _encode, _pad_batch
from essay_scoring.prompts import PROMPTS
from essay_scoring.experimental.prompt_trait import (
    FULL_ESSAYS, FEATURE_COUNT, raw_features, scale_features, words
)
from essay_scoring.experimental.traits import TRAITS, SET_TRAITS, TRAIT_BOUNDS

COMMON = set("a an the its of on to for is are be in and or it at using with by from your their this that explain position story experience".split())

class FrozenHANFeatures:
    def __init__(self,bundle,essay_set):
        self.essay_set=essay_set;root=Path(bundle)
        catalog=json.loads((root/"application-models.json").read_text(encoding="utf8"))
        e=next(x for x in catalog["models"] if x["essay_set"]==essay_set and x["model"]=="han")
        path=root/f"set-{essay_set}"/e["run_directory"]/"model.pt"
        self.sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if self.sha!=e["checkpoint_sha256"]:raise ValueError("H06 checkpoint hash mismatch")
        self.base=HANPredictor.from_path(path,SCORE_RANGES[essay_set],device="cpu");self.base.model.eval()
        self.vocab=self.base.vocabulary
        self.prompt_words=set(words(PROMPTS[essay_set][1]))-COMMON
        known=[self.vocab[w] for w in self.prompt_words if w in self.vocab]
        with torch.no_grad():
            self.prompt_vector=(self.base.model.embedding(torch.tensor(known,dtype=torch.long)).mean(0)
                                if known else torch.zeros(self.base.model.embedding.embedding_dim))
        self.dimension=self.base.model.score.in_features+FEATURE_COUNT+4

    @torch.no_grad()
    def encode(self,texts,stats,*,feature_override=None,batch_size=32):
        all_features=[];all_logits=[]
        for start in range(0,len(texts),batch_size):
            batch=texts[start:start+batch_size]
            tokens=_pad_batch([_encode(_sentences(t,self.base.max_sentences,self.base.max_words),self.vocab) for t in batch])
            docs=self.base.model.encode_document(tokens)
            logits=self.base.model.score(docs).squeeze(-1)
            mask=tokens.ge(2);nonpad=tokens.ne(0)
            em=self.base.model.embedding(tokens)
            avg=(em*mask.unsqueeze(-1)).sum((1,2))/mask.sum((1,2)).clamp_min(1).unsqueeze(-1)
            cosine=F.cosine_similarity(avg,self.prompt_vector.unsqueeze(0),dim=-1).unsqueeze(-1)
            coverage=(mask.sum((1,2))/nonpad.sum((1,2)).clamp_min(1)).unsqueeze(-1)
            overlap=torch.tensor([[len(set(words(t))&self.prompt_words)/max(1,len(self.prompt_words))] for t in batch],dtype=torch.float32)
            length=feature_override[start:start+len(batch)] if feature_override is not None else [scale_features(raw_features(t),self.essay_set,stats) for t in batch]
            x=torch.cat((docs,torch.tensor(length,dtype=torch.float32),cosine,coverage,overlap,logits.sigmoid().unsqueeze(-1)),dim=-1)
            all_features.append(x.cpu());all_logits.append(logits.cpu())
        if not texts:return torch.empty((0,self.dimension)),torch.empty(0)
        return torch.cat(all_features),torch.cat(all_logits)

class ResidualTraitModel(nn.Module):
    def __init__(self,feature_dim,hidden=64,debias_length=False):
        super().__init__()
        self.debias_length=debias_length
        self.length_start=feature_dim-FEATURE_COUNT-4
        self.representation=nn.Sequential(nn.Linear(feature_dim,hidden),nn.LayerNorm(hidden),
                                       nn.GELU(),nn.Dropout(.20),nn.Linear(hidden,hidden//2),nn.GELU())
        self.residual=nn.Linear(hidden//2,1)
        self.trait=nn.Linear(hidden//2,len(TRAITS))
        self.relevance=nn.Linear(hidden//2,1)
        self.adequacy=nn.Linear(hidden//2+(FEATURE_COUNT if debias_length else 0),1)
        # Exact zero-residual baseline before training.
        nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)
    def forward(self,x,base_logits):
        length=x[:,self.length_start:self.length_start+FEATURE_COUNT]
        scoring_input=x
        if self.debias_length:
            scoring_input=x.clone()
            # Remove direct log word/unique-word/sentence counts from score/trait/relevance.
            # Keep observable repetition ratios, with all length signals available to adequacy only.
            scoring_input[:,self.length_start:self.length_start+3]=0.
        hidden=self.representation(scoring_input)
        adequacy_input=torch.cat((hidden,length),dim=-1) if self.debias_length else hidden
        adjustment=3.*self.residual(hidden).squeeze(-1).tanh()
        return {"score":(base_logits+adjustment).sigmoid(),"delta_logit":adjustment,
                "traits":self.trait(hidden).sigmoid(),"relevance_logit":self.relevance(hidden).squeeze(-1),
                "adequacy_logit":self.adequacy(adequacy_input).squeeze(-1)}

class ResidualPredictor:
    def __init__(self,root,bundle,essay_set,*,verify_adapter=True):
        self.essay_set=essay_set
        run=Path(root)/f"set-{essay_set}"; path=run/"adapter.pt"
        if verify_adapter:
            meta=json.loads((run/"run.json").read_text(encoding="utf-8"))
            if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["adapter_sha256"]:
                raise ValueError("Adapter checkpoint hash mismatch")
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        if checkpoint.get("kind")!="residual-trait-offline-v1" or checkpoint["essay_set"]!=essay_set:
            raise ValueError("Wrong residual adapter checkpoint.")
        self.encoder=FrozenHANFeatures(bundle,essay_set)
        if self.encoder.sha!=checkpoint["base_sha256"]:raise ValueError("Residual parent mismatch")
        self.stats=checkpoint["length_stats"]
        self.model=ResidualTraitModel(self.encoder.dimension,checkpoint["hidden"],checkpoint.get("debias_length",False));self.model.load_state_dict(checkpoint["weights"]);self.model.eval()
    @torch.no_grad()
    def infer(self,texts,essay_set,*,features=None,batch_size=32):
        if essay_set!=self.essay_set:raise ValueError("Load matching fixed-prompt adapter.")
        x,logits=self.encoder.encode(texts,self.stats,feature_override=features,batch_size=batch_size)
        out=self.model(x,logits)
        lo,hi=SCORE_RANGES[essay_set];tlo,thi=TRAIT_BOUNDS[essay_set]
        result=[]
        for i,score in enumerate(out["score"].tolist()):
            result.append({"score":lo+(hi-lo)*score,"normalized_score":score,
                "baseline_score":lo+(hi-lo)*float(logits[i].sigmoid()),
                "traits":{t:{"score":tlo+(thi-tlo)*float(out["traits"][i,j]),"min":tlo,"max":thi}
                          for j,t in enumerate(TRAITS) if t in SET_TRAITS[essay_set]},
                "relevance_signal":float(out["relevance_logit"][i].sigmoid()) if essay_set<=6 else None,
                "adequacy_signal":float(out["adequacy_logit"][i].sigmoid()) if essay_set in FULL_ESSAYS else None,
                "signals_calibrated":False,"source_passage_conditioned":False})
        return result
    def predict(self,texts,essay_set):
        return [r["score"] for r in self.infer(texts,essay_set)]
