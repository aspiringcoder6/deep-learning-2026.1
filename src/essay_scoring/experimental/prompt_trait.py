"""Experimental shared fixed-prompt scorer with trait heads and diagnostic attribution.

Offline pilot: GloVe-derived vectors from verified local H06 checkpoints, a local
word-context CNN and document Transformer. This is NOT a pretrained language
model, a calibrated rejection system, or a human-validated sentence grader.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import math
import re

import torch
from torch import nn

from essay_scoring.data import SCORE_RANGES
from essay_scoring.models.han import WORD, SENTENCE_BREAK, _sentences, _encode, _pad_batch
from essay_scoring.prompts import PROMPTS
from essay_scoring.experimental.traits import TRAITS, SET_TRAITS, TRAIT_BOUNDS

FULL_ESSAYS = (1,2,7,8)
FEATURE_COUNT = 5

@dataclass(frozen=True)
class ModelConfig:
    embedding_size: int = 100
    hidden: int = 64
    max_chunks: int = 48
    max_words: int = 64
    dropout: float = .2
    length_in_score: bool = False

def words(text):
    return WORD.findall(text.casefold())

def raw_features(text):
    tokens=words(text); counts=Counter(tokens)
    distinct=len(counts); n=len(tokens)
    sentences=[" ".join(words(s)) for s in SENTENCE_BREAK.split(text)]
    sentences=[s for s in sentences if s]
    repetition=(len(sentences)-len(set(sentences)))/max(1,len(sentences))
    return [math.log1p(n),math.log1p(distinct),math.log1p(len(sentences)),
            repetition,max(counts.values(),default=0)/max(1,n)]

def fit_feature_stats(records):
    stats={}
    for s in SCORE_RANGES:
        rows=[raw_features(r.essay.text) for r in records if r.essay_set==s]
        if not rows:raise ValueError(f"No training essays for set {s}")
        means=[sum(row[i] for row in rows)/len(rows) for i in range(FEATURE_COUNT)]
        std=[max(.01,math.sqrt(sum((row[i]-means[i])**2 for row in rows)/len(rows))) for i in range(FEATURE_COUNT)]
        stats[str(s)]={"mean":means,"std":std,"train_n":len(rows)}
    return stats

def scale_features(raw,s,stats):
    group=stats[str(s)]
    return [max(-3.,min(3.,(v-m)/sd)) for v,m,sd in zip(raw,group["mean"],group["std"],strict=True)]

def vocabulary_for(records,cfg,max_vocab=40000):
    counts=Counter()
    for r in records:
        for chunk in _sentences(r.essay.text,cfg.max_chunks,cfg.max_words):counts.update(chunk)
    for _,summary in PROMPTS.values():counts.update(words(summary))
    return {w:i for i,(w,_) in enumerate(counts.most_common(max_vocab),start=2)}

def prompt_token_ids(vocab):
    rows=[[vocab.get(w,1) for w in words(PROMPTS[s][1])] for s in range(1,9)]
    width=max(map(len,rows))
    return torch.tensor([row+[0]*(width-len(row)) for row in rows],dtype=torch.long)

def initialize_embeddings(vocab,bundle,seed=42):
    """Merge aligned GloVe-initialized/fine-tuned vectors; no validation/test text."""
    bundle=Path(bundle)
    config=json.loads((bundle/"application-models.json").read_text(encoding="utf-8"))
    catalog=[e for e in config["models"] if e["model"]=="han"]
    if sorted(e["essay_set"] for e in catalog)!=list(range(1,9)):
        raise ValueError("Expected eight trusted H06 checkpoints.")
    gen=torch.Generator().manual_seed(seed)
    matrix=torch.randn(len(vocab)+2,100,generator=gen)*.1
    sums=torch.zeros_like(matrix);counts=torch.zeros(len(vocab)+2,1)
    sources=[]
    for entry in catalog:
        p=bundle/f"set-{entry['essay_set']}"/entry["run_directory"]/"model.pt"
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest!=entry["checkpoint_sha256"]:raise ValueError("Checkpoint hash mismatch")
        c=torch.load(p,map_location="cpu",weights_only=True)
        source=c["weights"]["embedding.weight"];sv=c["vocabulary"]
        if source.ndim!=2 or source.shape[1]!=100:raise ValueError("Unexpected embedding shape")
        matched=[(vocab[w],j) for w,j in sv.items() if w in vocab]
        if matched:
            dst,src=zip(*matched)
            sums[torch.tensor(dst)] += source[torch.tensor(src)]
            counts[torch.tensor(dst)] += 1
        sources.append({"essay_set":entry["essay_set"],"sha256":digest,"matched":len(matched)})
    known=counts[:,0]>0;matrix[known]=sums[known]/counts[known]
    matrix[0].zero_()
    return matrix,{"source":"verified H06 GloVe100 fine-tuned vectors, averaged for overlapping words",
                  "covered_words":int(known.sum()),"vocabulary_size":len(vocab),"checkpoints":sources,
                  "initial_matrix_sha256":hashlib.sha256(matrix.contiguous().numpy().tobytes()).hexdigest()}

def tokenize(text,vocab,cfg):
    return _encode(_sentences(text,cfg.max_chunks,cfg.max_words),vocab)

class PromptTraitModel(nn.Module):
    def __init__(self,vocabulary_size,prompt_ids,cfg=ModelConfig()):
        super().__init__()
        self.cfg=cfg;d=cfg.hidden
        self.embedding=nn.Embedding(vocabulary_size,cfg.embedding_size,padding_idx=0)
        self.word_proj=nn.Linear(cfg.embedding_size,d)
        self.local_context=nn.Conv1d(d,d,3,padding=1)
        self.word_norm=nn.LayerNorm(d)
        self.word_attention=nn.Linear(d,1)
        self.chunk_proj=nn.Linear(2*d,d)
        self.prompt_identity=nn.Embedding(8,d)
        self.prompt_proj=nn.Sequential(nn.Linear(cfg.embedding_size+d,d),nn.LayerNorm(d))
        self.position=nn.Embedding(cfg.max_chunks,d)
        self.document_context=nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=2*d,
                        dropout=cfg.dropout,batch_first=True,activation="gelu",norm_first=False)
        self.query=nn.Linear(d,d)
        self.keys=nn.Linear(d,d)
        self.representation=nn.Sequential(nn.Linear(3*d,d),nn.LayerNorm(d),nn.GELU(),nn.Dropout(cfg.dropout))
        score_in=d+(FEATURE_COUNT if cfg.length_in_score else 0)
        self.holistic=nn.Sequential(nn.Linear(score_in,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,1))
        self.trait_head=nn.Linear(d,len(TRAITS))
        self.relevance=nn.Linear(d,1)
        self.adequacy=nn.Sequential(nn.Linear(d+FEATURE_COUNT,d//2),nn.GELU(),nn.Linear(d//2,1))
        self.register_buffer("prompt_tokens",prompt_ids.long())
        self.register_buffer("trait_applicable",torch.tensor([[t in SET_TRAITS[s] for t in TRAITS] for s in range(1,9)],dtype=torch.bool))

    def forward(self,tokens,prompt_idx,features):
        word_mask=tokens.ne(0);chunk_mask=word_mask.any(-1)
        if not chunk_mask.any(-1).all():raise ValueError("Every essay must have at least one chunk")
        selected=tokens[chunk_mask];selected_mask=word_mask[chunk_mask]
        w=self.word_proj(self.embedding(selected))
        w=w*selected_mask.unsqueeze(-1)
        residual=self.local_context(w.transpose(1,2)).transpose(1,2)
        w=self.word_norm(w+nn.functional.gelu(residual))
        attention=self.word_attention(w).squeeze(-1).masked_fill(~selected_mask,-torch.inf).softmax(-1)
        weighted=(w*attention.unsqueeze(-1)).sum(1)
        avg=(w*selected_mask.unsqueeze(-1)).sum(1)/selected_mask.sum(1,keepdim=True)
        enc=self.chunk_proj(torch.cat((weighted,avg),dim=-1))

        documents=enc.new_zeros((*chunk_mask.shape,enc.shape[-1]))
        documents[chunk_mask]=enc
        pp=self.prompt_tokens[prompt_idx];pm=pp.ne(0)
        pv=(self.embedding(pp)*pm.unsqueeze(-1)).sum(1)/pm.sum(1,keepdim=True).clamp_min(1)
        prompt=self.prompt_proj(torch.cat((pv,self.prompt_identity(prompt_idx)),dim=-1))
        pos=self.position(torch.arange(tokens.shape[1],device=tokens.device))[None,:,:]
        contextual=self.document_context(documents+pos+prompt[:,None,:],src_key_padding_mask=~chunk_mask)
        logits=(self.keys(contextual)*self.query(prompt)[:,None,:]).sum(-1)/math.sqrt(self.cfg.hidden)
        weights=logits.masked_fill(~chunk_mask,-torch.inf).softmax(-1)
        pooled=(contextual*weights.unsqueeze(-1)).sum(1)
        mean=(contextual*chunk_mask.unsqueeze(-1)).sum(1)/chunk_mask.sum(1,keepdim=True)
        h=self.representation(torch.cat((pooled,mean,prompt),dim=-1))
        score_input=torch.cat((h,features),dim=-1) if self.cfg.length_in_score else h
        return {"score":self.holistic(score_input).squeeze(-1).sigmoid(),
                "traits":self.trait_head(h).sigmoid(),
                "relevance_logit":self.relevance(h).squeeze(-1),
                "adequacy_logit":self.adequacy(torch.cat((h,features),dim=-1)).squeeze(-1)}

def make_inputs(texts,sets,vocab,cfg,stats,feature_override=None):
    enc=[tokenize(t,vocab,cfg) for t in texts]
    features=feature_override if feature_override is not None else [scale_features(raw_features(t),s,stats) for t,s in zip(texts,sets,strict=True)]
    return _pad_batch(enc),torch.tensor([s-1 for s in sets],dtype=torch.long),torch.tensor(features,dtype=torch.float32)

class PromptTraitPredictor:
    def __init__(self,checkpoint,device="cpu"):
        if checkpoint.get("kind")!="prompt-trait-offline-v1":raise ValueError("Incompatible checkpoint")
        self.checkpoint=checkpoint;self.device=torch.device(device)
        self.vocabulary=checkpoint["vocabulary"];self.cfg=ModelConfig(**checkpoint["config"])
        self.stats=checkpoint["length_stats"]
        self.model=PromptTraitModel(len(self.vocabulary)+2,prompt_token_ids(self.vocabulary),self.cfg)
        self.model.load_state_dict(checkpoint["weights"]);self.model.to(self.device).eval()

    @classmethod
    def from_path(cls,path,device="cpu"):
        return cls(torch.load(path,map_location="cpu",weights_only=True),device)

    @torch.inference_mode()
    def infer(self,texts,essay_set,*,features=None,batch_size=32):
        if essay_set not in SCORE_RANGES:raise ValueError("Only the original eight prompts are supported")
        result=[];lo,hi=SCORE_RANGES[essay_set];tlo,thi=TRAIT_BOUNDS[essay_set]
        for start in range(0,len(texts),batch_size):
            batch=texts[start:start+batch_size];s=[essay_set]*len(batch)
            input_items=make_inputs(batch,s,self.vocabulary,self.cfg,self.stats,
                       feature_override=None if features is None else features[start:start+batch_size])
            out=self.model(*(x.to(self.device) for x in input_items))
            values={k:v.detach().cpu().tolist() for k,v in out.items()}
            for i,score in enumerate(values["score"]):
                mode=self.checkpoint.get("training",{}).get("mode")
                result.append({"score":lo+(hi-lo)*score,"normalized_score":score,
                    "traits":{t:{"score":tlo+(thi-tlo)*values["traits"][i][j],"min":tlo,"max":thi} for j,t in enumerate(TRAITS) if t in SET_TRAITS[essay_set]} if mode in ("joint","robust") else {},
                    "relevance_signal":float(torch.sigmoid(out["relevance_logit"][i]).cpu()) if mode=="robust" and essay_set<=6 else None,
                    "adequacy_signal":float(torch.sigmoid(out["adequacy_logit"][i]).cpu()) if mode=="robust" and essay_set in FULL_ESSAYS else None,
                    "signals_calibrated":False,"source_passage_conditioned":False})
        return result

    def predict(self,texts,essay_set):
        return [r["score"] for r in self.infer(texts,essay_set)]

def segment_spans(text):
    """Use original offsets; prefer paragraphs, then sentences. No rewritten essay text."""
    candidates=[]
    for m in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*",text):
        if m.group().strip():candidates.append((m.start(),m.end()))
    if len(candidates)<2:
        candidates=[];last=0
        for m in SENTENCE_BREAK.finditer(text):
            if text[last:m.start()].strip():candidates.append((last,m.start()))
            last=m.end()
        if text[last:].strip():candidates.append((last,len(text)))
    return candidates

def explain_prediction(predictor,text,essay_set,max_spans=30):
    """Leave-one-span-out score sensitivity. Not human-validated quality evidence."""
    if not text.strip():raise ValueError("Essay is empty")
    original=predictor.infer([text],essay_set)[0]
    all_spans=segment_spans(text)
    spans=all_spans[:max_spans]
    features=scale_features(raw_features(text),essay_set,predictor.stats)
    valid=[];variants=[]
    for start,end in spans:
        candidate=(text[:start]+" "+text[end:]).strip()
        if not words(candidate):continue
        valid.append((start,end));variants.append(candidate)
    modified=predictor.infer(variants,essay_set,features=[features]*len(variants)) if variants else []
    lo,hi=SCORE_RANGES[essay_set]
    attrs=[]
    span_counts=Counter(" ".join(words(text[a:b])) for a,b in all_spans)
    for (start,end),other in zip(valid,modified,strict=True):
        delta=original["score"]-other["score"]; normalized=delta/(hi-lo)
        trait_deltas=[]
        for key,full in original["traits"].items():
            if key not in other["traits"]:continue
            change=full["score"]-other["traits"][key]["score"]
            norm=change/(full["max"]-full["min"])
            trait_deltas.append({"trait":key,"delta_raw":change,"delta_normalized":norm})
        trait_deltas.sort(key=lambda t:abs(t["delta_normalized"]),reverse=True)
        phrase=" ".join(words(text[start:end]))
        attrs.append({"start":start,"end":end,"text":text[start:end],"score_without_span":other["score"],
            "delta_raw":delta,"delta_normalized":normalized,"trait_deltas":trait_deltas,
            "exact_repeated_span":bool(phrase and span_counts[phrase]>1),
            "model_sensitivity":"positive" if normalized>.02 else "negative" if normalized<-.02 else "small"})
    attrs.sort(key=lambda r:abs(r["delta_raw"]),reverse=True)
    tokens=words(text)
    return {"essay_set":essay_set,"prediction":original,"spans":attrs,
            "status":"experimental_unvalidated_feedback","span_count_total":len(all_spans),"span_count_analyzed":len(attrs),"span_limit":max_spans,
            "input_diagnostics":{"word_count":len(tokens),"unique_word_count":len(set(tokens)),
                "length_z_from_train":features[0],"source_required":essay_set in (3,4,5,6),
                "source_passage_conditioned":original.get("source_passage_conditioned",False)},
            "limitation":"Score sensitivity after omission with explicit length features held constant; not additive or human-validated strong/weak judgments. Context and visible chunk count still change."}
