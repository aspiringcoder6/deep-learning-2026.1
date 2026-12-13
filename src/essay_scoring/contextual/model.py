"""Hierarchical, fixed-prompt contextual AES with separate ordinal and discourse heads."""
from contextlib import nullcontext
from dataclasses import dataclass, asdict
import hashlib
import inspect
import math
from pathlib import Path
import sqlite3

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .schema import SCORE_HEADS, TRAITS, EFFECTIVENESS, DISCOURSE_ROLES, FEATURE_DIM

@dataclass(frozen=True)
class ModelConfig:
    document_dim: int=192
    document_layers: int=2
    heads: int=4
    dropout: float=.15
    max_chunks: int=32
    encoder_microbatch: int=8
    def __post_init__(self):
        if self.document_dim%self.heads or self.document_layers<1 or self.encoder_microbatch<1:
            raise ValueError("Invalid hierarchical model shape")

class OrdinalHead(nn.Module):
    """Monotonically ordered cumulative score thresholds; continuous expected score."""
    def __init__(self,dim,bounds):
        super().__init__()
        self.low,self.high=bounds;self.steps=self.high-self.low
        self.latent=nn.Linear(dim,1)
        self.first=nn.Parameter(torch.tensor(-1.8))
        gap=3.6/max(1,self.steps-1)
        self.raw_gaps=nn.Parameter(torch.full((max(0,self.steps-1),),math.log(math.expm1(gap))))
    def forward(self,h):
        offsets=torch.cat((self.first.new_zeros(1),F.softplus(self.raw_gaps).cumsum(0)))
        return self.latent(h)- (self.first+offsets)[None,:]
    @staticmethod
    def normalized_score(logits):
        return logits.float().sigmoid().mean(-1)

def encoder_weight_hash(encoder):
    h=hashlib.sha256()
    for name,value in sorted(encoder.state_dict().items()):
        h.update(name.encode());t=value.detach().cpu().contiguous()
        h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

class FrozenFeatureCache:
    """Float16 CPU cache of deterministic frozen encoder windows; no text is stored."""
    def __init__(self,path,fingerprint,dimension):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        self.dimension=dimension
        self.db=sqlite3.connect(path,timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL");self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY,value BLOB NOT NULL)")
        expected=f"{fingerprint}:{dimension}"
        row=self.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
        if row is None:self.db.execute("INSERT INTO meta VALUES ('identity',?)",(expected,));self.db.commit()
        elif row[0]!=expected:raise ValueError("Frozen feature cache identity differs; choose a different run/cache.")
        self.hits=0;self.misses=0

    def keys(self,batch):
        keys=[]
        for i,att in enumerate(batch["attention_mask"]):
            n=int(att.sum())
            h=hashlib.sha256()
            for field in ("input_ids","token_type_ids","essay_mask"):
                h.update(batch[field][i,:n].contiguous().numpy().tobytes())
            keys.append(h.hexdigest())
        return keys

    def get(self,key):
        row=self.db.execute("SELECT value FROM features WHERE key=?",(key,)).fetchone()
        if row is None:self.misses+=1;return None
        x=np.frombuffer(row[0],dtype=np.float16)
        if x.size!=self.dimension:raise ValueError("Corrupted frozen feature vector")
        self.hits+=1
        return torch.from_numpy(x.astype(np.float32,copy=True))

    def put_many(self,keys,values):
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO features VALUES (?,?)",
                [(k,sqlite3.Binary(v.detach().cpu().to(torch.float16).numpy().tobytes())) for k,v in zip(keys,values,strict=True)])

    def close(self):self.db.close()

class ContextualAES(nn.Module):
    def __init__(self,encoder,cfg=ModelConfig()):
        super().__init__()
        self.encoder=encoder;self.cfg=cfg
        h=int(encoder.config.hidden_size);d=cfg.document_dim
        self.raw_dim=2*h
        self.window_projection=nn.Sequential(nn.Linear(2*h,d),nn.LayerNorm(d),nn.GELU(),nn.Dropout(cfg.dropout))
        self.position=nn.Embedding(cfg.max_chunks,d)
        self.prompt_identity=nn.Embedding(9,d) # external=0, known fixed target prompts=1..8
        self.task_identity=nn.Embedding(3,d)
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=cfg.heads,dim_feedforward=2*d,dropout=cfg.dropout,
                                        activation="gelu",batch_first=True,norm_first=False)
        self.document_encoder=nn.TransformerEncoder(layer,num_layers=cfg.document_layers,enable_nested_tensor=False)
        self.attention=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1,bias=False))
        self.representation=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d),nn.GELU(),nn.Dropout(cfg.dropout))
        self.heads=nn.ModuleDict({name:OrdinalHead(d,b) for name,b in SCORE_HEADS.items()})
        self.trait_head=nn.Linear(d,len(TRAITS))
        self.relevance_head=nn.Linear(d,1)
        # The holistic/trait branches never receive explicit raw length features.
        self.adequacy_head=nn.Sequential(nn.Linear(d+FEATURE_DIM,d//2),nn.GELU(),nn.Linear(d//2,1))
        self.effectiveness_head=nn.Linear(d,len(EFFECTIVENESS))
        self.discourse_head=nn.Linear(d,len(DISCOURSE_ROLES))
        self.encoder_frozen=False
        self.use_token_types="token_type_ids" in inspect.signature(encoder.forward).parameters

    def configure_encoder(self,last_layers):
        for param in self.encoder.parameters():param.requires_grad_(False)
        if last_layers==-1:
            for param in self.encoder.parameters():param.requires_grad_(True)
        elif last_layers>0:
            stack=getattr(self.encoder,"encoder",None)
            layers=getattr(stack,"layer",None)
            if layers is None:layers=getattr(getattr(self.encoder,"transformer",None),"layer",None)
            if layers is None or last_layers>len(layers):raise ValueError("Cannot unfreeze requested transformer layers for this backbone")
            for layer in layers[-last_layers:]:
                for param in layer.parameters():param.requires_grad_(True)
        elif last_layers<0:raise ValueError("Use -1 for full encoder or 0..N for partial tuning")
        self.encoder_frozen=not any(p.requires_grad for p in self.encoder.parameters())
        if self.encoder_frozen:self.encoder.eval()

    def train(self,mode=True):
        super().train(mode)
        if self.encoder_frozen:self.encoder.eval()
        return self

    def _encode_indices(self,batch,indices):
        device=self.window_projection[0].weight.device
        chunks=[]
        context=torch.no_grad if self.encoder_frozen else nullcontext
        for start in range(0,len(indices),self.cfg.encoder_microbatch):
            ix=indices[start:start+self.cfg.encoder_microbatch]
            tensor_ix=torch.as_tensor(ix,dtype=torch.long)
            inputs={k:batch[k][tensor_ix].to(device) for k in ("input_ids","attention_mask")}
            if self.use_token_types:inputs["token_type_ids"]=batch["token_type_ids"][tensor_ix].to(device)
            with context():
                out=self.encoder(**inputs,return_dict=True)
                states=out.last_hidden_state
                mask=batch["essay_mask"][tensor_ix].to(device)
                mean=(states*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
                v=torch.cat((states[:,0],mean),dim=-1)
            chunks.append(v.float())
        return torch.cat(chunks,dim=0)

    def encode_windows(self,batch,cache=None):
        n=batch["input_ids"].shape[0];device=self.window_projection[0].weight.device
        if cache is None:return self._encode_indices(batch,list(range(n)))
        if not self.encoder_frozen:raise ValueError("Cannot cache a changing encoder")
        keys=cache.keys(batch);values=[cache.get(k) for k in keys]
        missing=[i for i,v in enumerate(values) if v is None]
        if missing:
            computed=self._encode_indices(batch,missing).detach().cpu().to(torch.float16).float()
            cache.put_many([keys[i] for i in missing],computed)
            for idx,v in zip(missing,computed,strict=True):values[idx]=v
        return torch.stack(values).to(device)

    def represent(self,batch,cache=None,span_mode=False):
        raw=self.encode_windows(batch,cache)
        vec=self.window_projection(raw)
        device=vec.device;owner=batch["owner"].to(device);position=batch["position"].to(device)
        n=len(batch["counts"]);width=max(batch["counts"])
        if width>self.cfg.max_chunks:raise ValueError("Window count exceeds configured limit")
        x=vec.new_zeros((n,width,vec.shape[-1]));mask=torch.zeros((n,width),dtype=torch.bool,device=device)
        x[owner,position]=vec;mask[owner,position]=True
        if not mask.any(-1).all():raise ValueError("Every document/span needs a window")
        prompt_ids=batch["essay_sets"].to(device)
        # Discourse supervision is external. Avoid unseen prompt embeddings when
        # that head is transferred to the eight original tasks.
        if span_mode:prompt_ids=torch.zeros_like(prompt_ids)
        prompt=self.prompt_identity(prompt_ids);task=self.task_identity(batch["task_ids"].to(device))
        positional=self.position(torch.arange(width,device=device))[None,:,:]
        contextual=self.document_encoder(x+positional+prompt[:,None,:]+task[:,None,:],src_key_padding_mask=~mask)
        a=self.attention(contextual).squeeze(-1).masked_fill(~mask,-torch.inf).softmax(-1)
        weighted=(contextual*a.unsqueeze(-1)).sum(1)
        mean=(contextual*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        return self.representation(torch.cat((weighted,mean),dim=-1))

    def documents(self,batch,cache=None):
        h=self.represent(batch,cache)
        logits={name:head(h) for name,head in self.heads.items()}
        length=batch["length_features"].to(h.device)
        return {"ordinal":logits,"scores":{name:OrdinalHead.normalized_score(v) for name,v in logits.items()},
                "traits":self.trait_head(h).float().sigmoid(),"relevance_logit":self.relevance_head(h).squeeze(-1),
                "adequacy_logit":self.adequacy_head(torch.cat((h,length),dim=-1)).squeeze(-1)}

    def spans(self,batch,cache=None):
        h=self.represent(batch,cache,span_mode=True)
        return {"effectiveness":self.effectiveness_head(h),"roles":self.discourse_head(h)}
