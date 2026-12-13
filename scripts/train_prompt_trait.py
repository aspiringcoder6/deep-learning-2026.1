"""Train a versioned, fixed-prompt multi-trait experimental model (validation only)."""
import argparse
from dataclasses import asdict
import csv
import json
import math
import random
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from essay_scoring.data import SCORE_RANGES
from essay_scoring.experimental.prompt_trait import (
    FULL_ESSAYS, ModelConfig, PromptTraitModel, fit_feature_stats, initialize_embeddings,
    prompt_token_ids, raw_features, scale_features, tokenize, vocabulary_for, words
)
from essay_scoring.experimental.semantic_diagnostics import probe_results, score_metrics, length_bins
from essay_scoring.experimental.traits import load_trait_splits, TRAITS
from essay_scoring.models.han import _pad_batch

def enc_record(r,vocab,cfg,stats):
    f=raw_features(r.essay.text)
    return {"record":r,"tokens":tokenize(r.essay.text,vocab,cfg),
            "raw":f,"features":scale_features(f,r.essay_set,stats),"set":r.essay_set,
            "score":r.normalized_score,"traits":r.traits}

def batch_inputs(rows,device):
    return (_pad_batch([r["tokens"] for r in rows]).to(device),
            torch.tensor([r["set"]-1 for r in rows],dtype=torch.long,device=device),
            torch.tensor([r["features"] for r in rows],dtype=torch.float32,device=device))

def supervised_loss(output,batch,device,mode):
    target=torch.tensor([r["score"] for r in batch],dtype=torch.float32,device=device)
    reg=F.mse_loss(output["score"],target)
    if mode=="holistic":return reg,reg*0.
    labels=torch.tensor([[0. if v is None else v for v in r["traits"]] for r in batch],dtype=torch.float32,device=device)
    mask=torch.tensor([[v is not None for v in r["traits"]] for r in batch],dtype=torch.bool,device=device)
    trait=((output["traits"]-labels).square()*mask).sum()/mask.sum().clamp_min(1)
    return reg,trait

def negative_examples(batch,rng,vocab,cfg,stats,max_examples=6):
    """Only high-rated training parents. Weakly supervised pairs, no invented grades."""
    candidates=[i for i,r in enumerate(batch) if r["score"]>=.60 and r["traits"][0] is not None and r["traits"][0]>=.60
                and (r["set"] not in (3,4,5,6) or (r["traits"][TRAITS.index("prompt_adherence")] or 0)>=.60)]
    rng.shuffle(candidates);pairs=[]
    for i in candidates[:max_examples]:
        row=batch[i];s=row["set"];text=row["record"].essay.text
        kinds=[]
        if s in (1,2,3,4,5,6):kinds.append("wrong_prompt")
        if s in FULL_ESSAYS and len(words(text))>=60:kinds.extend(("truncated","repetition"))
        if not kinds:continue
        kind=rng.choice(kinds);neg_set=s
        if kind=="wrong_prompt":
            options=[x for x in ((1,2) if s in (1,2) else (3,4,5,6)) if x!=s]
            neg_set=rng.choice(options);neg_text=text;raw=row["raw"];tok=row["tokens"]
        else:
            toks=words(text)
            if kind=="truncated":
                neg_text=" ".join(toks[:rng.randint(4,8)])
            else:
                frag=" ".join(toks[:min(12,len(toks))])
                neg_text=". ".join([frag]*max(5,min(50,len(toks)//max(1,len(frag.split())))))+"."
            tok=tokenize(neg_text,vocab,cfg);raw=raw_features(neg_text)
            if tok==row["tokens"]:continue
        pairs.append((i,kind,{"tokens":tok,"set":neg_set,"features":scale_features(raw,neg_set,stats)}))
    return pairs

def auxiliary_loss(model,output,pairs,device):
    if not pairs:return output["score"].sum()*0.,{"wrong_prompt":0,"truncated":0,"repetition":0}
    neg=model(*batch_inputs([r for _,_,r in pairs],device))
    idx=torch.tensor([i for i,_,_ in pairs],device=device)
    kinds=[k for _,k,_ in pairs]
    margin=torch.tensor([.25 if k=="wrong_prompt" else .30 for k in kinds],device=device)
    # Do not artificially increase the original prediction to satisfy the margin.
    rank=F.relu(margin-(output["score"][idx].detach()-neg["score"])).mean()
    loss=.20*rank
    for family,head in (("wrong_prompt","relevance_logit"),("development","adequacy_logit")):
        positions=[j for j,k in enumerate(kinds) if (k=="wrong_prompt")== (family=="wrong_prompt")]
        if positions:
            selected=torch.tensor(positions,device=device)
            positive=output[head][idx[selected]]
            negative=neg[head][selected]
            logits=torch.cat((positive,negative));targets=torch.cat((torch.ones_like(positive),torch.zeros_like(negative)))
            loss=loss+.12*F.binary_cross_entropy_with_logits(logits,targets)
    return loss,{k:kinds.count(k) for k in ("wrong_prompt","truncated","repetition")}

@torch.inference_mode()
def evaluate(model,records,device,batch_size,train_records=None):
    model.eval();all_preds=[];all_traits=[]
    for start in range(0,len(records),batch_size):
        b=records[start:start+batch_size];out=model(*batch_inputs(b,device))
        all_preds.extend(out["score"].cpu().tolist());all_traits.extend(out["traits"].cpu().tolist())
    metrics={};predictions=[]
    for s,bounds in SCORE_RANGES.items():
        indices=[i for i,r in enumerate(records) if r["set"]==s]
        if not indices:continue
        lo,hi=bounds
        actual=[records[i]["record"].essay.score for i in indices]
        values=[lo+all_preds[i]*(hi-lo) for i in indices]
        m=score_metrics(actual,values,bounds)
        trait_errors={}
        for j,t in enumerate(TRAITS):
            errors=[abs(records[i]["traits"][j]-all_traits[i][j]) for i in indices if records[i]["traits"][j] is not None]
            if errors:trait_errors[t]={"normalized_mae":statistics.mean(errors),"n":len(errors)}
        m["trait_normalized_mae"]=trait_errors;m["n"]=len(indices)
        if train_records is not None:
            m["length"]=length_bins([r["record"].essay for r in train_records if r["set"]==s],
                       [records[i]["record"].essay for i in indices],values,bounds)
        metrics[str(s)]=m
        predictions.extend({"essay_set":s,"essay_id":records[i]["record"].essay.essay_id,
                   "actual":records[i]["record"].essay.score,"prediction":value} for i,value in zip(indices,values,strict=True))
    macro={}
    for k in ("qwk","nmse","mae"):
        vals=[m[k] for m in metrics.values() if m[k] is not None]
        macro[k]=statistics.mean(vals) if vals else None
    return {"macro":macro,"per_set":metrics},predictions

@torch.inference_mode()
def diagnostics(model,vocab,cfg,stats,device):
    model.eval();all_results={}
    for s,(lo,hi) in SCORE_RANGES.items():
        def predict(texts):
            rows=[{"tokens":tokenize(t,vocab,cfg),"set":s,"features":scale_features(raw_features(t),s,stats)} for t in texts]
            out=model(*batch_inputs(rows,device))
            return [lo+(hi-lo)*p for p in out["score"].cpu().tolist()]
        all_results[str(s)]=probe_results(s,predict)
    macro={k:statistics.mean(r[k]["normalized"] for r in all_results.values()) for k in all_results["1"] if k!="demo_reference"}
    return {"per_set":all_results,"macro_normalized":macro,"scope":"authored ungraded probes; not human scores"}

def subset(records,max_per_set,seed):
    if not max_per_set:return records
    out=[];rng=random.Random(seed)
    for s in SCORE_RANGES:
        group=[r for r in records if r.essay_set==s]
        rng.shuffle(group);out.extend(group[:max_per_set])
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--mode",choices=("holistic","joint","robust"),default="robust")
    p.add_argument("--data",type=Path,default=Path("data/raw/training_set_rel3.tsv"))
    p.add_argument("--splits",type=Path,default=Path("data/splits"))
    p.add_argument("--traits",type=Path,default=Path("data/external/asap-plus-plus"))
    p.add_argument("--bundle",type=Path,default=Path("outputs/application/selected-v1"))
    p.add_argument("--epochs",type=int,default=3);p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--length-in-score",action="store_true")
    p.add_argument("--max-train-per-set",type=int,default=0,help="smoke only")
    p.add_argument("--max-val-per-set",type=int,default=0,help="smoke only")
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    if args.out.exists():raise FileExistsError("Choose a new experiment output directory")
    if args.epochs<1 or args.batch_size<1 or args.threads<1:raise ValueError("Invalid training budget")
    torch.set_num_threads(args.threads);random.seed(args.seed);torch.manual_seed(args.seed)
    device=torch.device(args.device)
    splits,audit=load_trait_splits(args.data,args.splits,args.traits)
    raw_train=subset(splits["train"],args.max_train_per_set,args.seed)
    raw_val=subset(splits["validation"],args.max_val_per_set,args.seed)
    cfg=ModelConfig(length_in_score=args.length_in_score)
    stats=fit_feature_stats(raw_train);vocab=vocabulary_for(raw_train,cfg)
    print("Data ready: train",len(raw_train),"validation",len(raw_val),"vocabulary",len(vocab),flush=True)
    matrix,initialization=initialize_embeddings(vocab,args.bundle,args.seed)
    train=[enc_record(r,vocab,cfg,stats) for r in raw_train]
    val=[enc_record(r,vocab,cfg,stats) for r in raw_val]
    model=PromptTraitModel(len(vocab)+2,prompt_token_ids(vocab),cfg)
    with torch.no_grad():model.embedding.weight.copy_(matrix)
    model.to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    args.out.mkdir(parents=True)
    history=[];best=float("inf");best_ep=None
    metadata={"mode":args.mode,"seed":args.seed,"batch_size":args.batch_size,"device":str(device),
        "threads":args.threads,"epochs_requested":args.epochs,"lr":.001,"trait_weight":.45,
        "robust_rank_weight":.20,"robust_binary_weight":.12,
        "train_n":len(train),"validation_n":len(val),"smoke":bool(args.max_train_per_set or args.max_val_per_set),
        "environment":{k:version(k) for k in ("torch","numpy","scikit-learn")},
        "scope":"train/validation only; experimental offline architecture; no test inference",
        "initialization":initialization,"trait_audit":audit}
    ckpt_path=args.out/"model.pt"
    start_time=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        t=time.perf_counter();model.train()
        rng=random.Random(args.seed+epoch);order=list(range(len(train)));rng.shuffle(order)
        totals={"loss":0.,"regression":0.,"trait":0.,"auxiliary":0.};exposures={"wrong_prompt":0,"truncated":0,"repetition":0}
        for step,start in enumerate(range(0,len(order),args.batch_size),1):
            batch=[train[i] for i in order[start:start+args.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            out=model(*batch_inputs(batch,device))
            reg,trait=supervised_loss(out,batch,device,args.mode)
            aux=reg*0.
            if args.mode=="robust":
                pairs=negative_examples(batch,rng,vocab,cfg,stats)
                aux,counts=auxiliary_loss(model,out,pairs,device)
                for k,v in counts.items():exposures[k]+=v
            loss=reg+.45*trait+aux
            if not torch.isfinite(loss):raise ValueError("Nonfinite training loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            for key,value in (("loss",loss),("regression",reg),("trait",trait),("auxiliary",aux)):
                totals[key]+=float(value.detach())*len(batch)
            if step%100==0:print(f"epoch {epoch} step {step}/{math.ceil(len(train)/args.batch_size)}",flush=True)
        metric,preds=evaluate(model,val,device,args.batch_size,train)
        if args.mode=="holistic":
            # No auxiliary supervision in the matched control.
            for per_set in metric["per_set"].values():per_set.pop("trait_normalized_mae",None)
        diag=diagnostics(model,vocab,cfg,stats,device)
        row={"epoch":epoch,"losses":{k:v/len(train) for k,v in totals.items()},"negative_pairs":exposures,
            "validation":metric,"probes":diag["macro_normalized"],"seconds":time.perf_counter()-t}
        history.append(row)
        (args.out/"training_history.json").write_text(json.dumps(history,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(f"epoch {epoch}: macro={metric['macro']} probes={diag['macro_normalized']} seconds={row['seconds']:.1f}",flush=True)
        if metric["macro"]["nmse"]<best:
            best=metric["macro"]["nmse"];best_ep=epoch
            state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            checkpoint={"kind":"prompt-trait-offline-v1","config":asdict(cfg),"weights":state,"vocabulary":vocab,
                      "length_stats":stats,"training":{**metadata,"best_epoch":epoch}}
            tmp=args.out/"model.tmp.pt";torch.save(checkpoint,tmp);tmp.replace(ckpt_path)
            with (args.out/"validation_predictions.csv").open("w",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(preds[0]));w.writeheader();w.writerows(preds)
            report={"status":"experimental_not_promoted","training":{**metadata,"best_epoch":epoch},
                    "validation":metric,"probes":diag}
            (args.out/"run.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Completed",args.out,"best epoch",best_ep,"macro NMSE",best,"time",time.perf_counter()-start_time,flush=True)

if __name__=="__main__":main()
