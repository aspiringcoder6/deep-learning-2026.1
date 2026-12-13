"""Masked multi-corpus/trait losses, supervised span labels, and honest ranking targets."""
from collections import Counter
import math
import torch
from torch.nn import functional as F

from .schema import SCORE_HEADS, TRAITS, EFFECTIVENESS, DISCOURSE_ROLES

def _zero(out):
    return out["traits"].float().sum()*0.

def document_loss(out,batch,trait_weight=.40,ordinal_weight=.30,human_signal_weight=.10):
    rows=batch["records"];device=out["traits"].device;n=len(rows)
    sums=torch.zeros(n,device=device,dtype=torch.float32)
    counts=torch.zeros_like(sums)
    for head,(lo,hi) in SCORE_HEADS.items():
        idx=[i for i,r in enumerate(rows) if head in r["score_labels"]]
        if not idx:continue
        ix=torch.tensor(idx,dtype=torch.long,device=device)
        target=torch.tensor([rows[i]["score_labels"][head] for i in idx],dtype=torch.float32,device=device)
        logits=out["ordinal"][head][ix].float()
        labels=(target[:,None]>torch.arange(lo,hi,device=device)[None,:]).float()
        ord_loss=F.binary_cross_entropy_with_logits(logits,labels,reduction="none").mean(-1)
        mse=(out["scores"][head][ix].float()-(target-lo)/(hi-lo)).square()
        per=(1-ordinal_weight)*mse+ordinal_weight*ord_loss
        sums=sums.index_add(0,ix,per);counts=counts.index_add(0,ix,torch.ones_like(per))
    supervised=counts>0
    if not supervised.any():raise ValueError("Document batch has no human holistic scores")
    # Overlapping essays with two domain labels count ONCE, not twice.
    holistic=(sums[supervised]/counts[supervised]).mean()
    t=torch.tensor([[0. if x is None else x for x in r["traits"]] for r in rows],dtype=torch.float32,device=device)
    mask=torch.tensor([[x is not None for x in r["traits"]] for r in rows],dtype=torch.bool,device=device)
    observed=mask.sum(-1)>0
    err=((out["traits"].float()-t).square()*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    trait=err[observed].mean() if observed.any() else _zero(out)
    signal=_zero(out);adherence=TRAITS.index("prompt_adherence");content=TRAITS.index("content")
    idx=[i for i,r in enumerate(rows) if r["essay_set"] in (3,4,5,6) and r["traits"][adherence] is not None]
    if idx:
        ix=torch.tensor(idx,device=device)
        signal=signal+F.mse_loss(out["relevance_logit"][ix].float().sigmoid(),t[ix,adherence])
    idx=[i for i,r in enumerate(rows) if r["essay_set"] in (1,2,7,8) and r["traits"][content] is not None]
    if idx:
        ix=torch.tensor(idx,device=device)
        signal=signal+F.mse_loss(out["adequacy_logit"][ix].float().sigmoid(),t[ix,content])
    total=holistic+trait_weight*trait+human_signal_weight*signal
    return total,{"holistic":holistic,"traits":trait,"human_signals":signal}

def class_weights(rows):
    eff=Counter();role=Counter()
    for r in rows:
        for s in r["spans"]:eff[s["effectiveness"]]+=1;role[s["role"]]+=1
    def weight(count,k):
        raw=torch.tensor([1/math.sqrt(max(1,count[i])) for i in range(k)],dtype=torch.float32)
        return (raw/raw.mean()).clamp(.4,3.0)
    return weight(eff,len(EFFECTIVENESS)),weight(role,len(DISCOURSE_ROLES))

def span_loss(out,batch,weights,role_weight=.30):
    device=out["effectiveness"].device
    eff=F.cross_entropy(out["effectiveness"].float(),batch["effectiveness"].to(device),weight=weights[0].to(device))
    role=F.cross_entropy(out["roles"].float(),batch["roles"].to(device),weight=weights[1].to(device))
    return eff+role_weight*role,{"effectiveness":eff,"role":role}

def pair_loss(out,batch,rank_weight=.30,signal_weight=.15):
    pairs=batch["pairs"];n=len(pairs);device=out["traits"].device
    terms=[];weights=[];signals=[]
    for i,p in enumerate(pairs):
        pos=out["scores"][p["head"]][i].float()
        neg=out["scores"][p["head"]][i+n].float()
        human=p["kind"]=="human_length_rank"
        margin=.10 if human else .25 if p["kind"]=="wrong_prompt" else .30
        reference=pos if human else pos.detach() # never inflate an original score to satisfy a weak pair
        terms.append(F.relu(pos.new_tensor(margin)-(reference-neg)))
        weights.append(1.5 if human and p.get("higher_is_shorter") else 1.)
        if not human:
            name="relevance_logit" if p["kind"]=="wrong_prompt" else "adequacy_logit"
            logits=torch.stack((out[name][i],out[name][i+n])).float()
            labels=torch.tensor([1.,0.],device=device)
            signals.append(F.binary_cross_entropy_with_logits(logits,labels))
    w=torch.tensor(weights,device=device);rank=(torch.stack(terms)*w).sum()/w.sum()
    signals=torch.stack(signals).mean() if signals else _zero(out)
    return rank_weight*rank+signal_weight*signals,{"rank":rank,"weak_signals":signals}
