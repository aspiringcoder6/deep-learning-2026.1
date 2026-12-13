"""Fit trait-aware, bounded residual refinements on frozen, verified H06 encoders."""
import argparse
import csv
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from essay_scoring.data import SCORE_RANGES
from essay_scoring.experimental.prompt_trait import FULL_ESSAYS, fit_feature_stats, words
from essay_scoring.experimental.residual_traits import FrozenHANFeatures, ResidualTraitModel, ResidualPredictor
from essay_scoring.experimental.semantic_diagnostics import score_metrics, probe_results, length_bins
from essay_scoring.experimental.traits import load_trait_splits, TRAITS

def good(r):
    return r.normalized_score>=.6 and r.traits[0] is not None and r.traits[0]>=.6 and (
        r.essay_set not in (3,4,5,6) or (r.traits[TRAITS.index("prompt_adherence")] or 0)>=.6
    )

def negative_bank(train,all_train,essay_set,seed,per_type):
    """Train-only high-content parents; corpus-generated weak ranking labels."""
    rng=random.Random(seed)
    eligible=[i for i,r in enumerate(train) if good(r)]
    rng.shuffle(eligible)
    output=[]
    if essay_set in (1,2,3,4,5,6):
        genre=(1,2) if essay_set in (1,2) else (3,4,5,6)
        donors=[(r,len(words(r.essay.text))) for r in all_train if r.essay_set in genre and r.essay_set!=essay_set and good(r)]
        if donors:
            for ix in eligible[:per_type]:
                length=len(words(train[ix].essay.text))
                donor,_=min(rng.sample(donors,min(16,len(donors))),key=lambda d:abs(d[1]-length))
                output.append((ix,"wrong_prompt",donor.essay.text))
    if essay_set in FULL_ESSAYS:
        long=[ix for ix in eligible if len(words(train[ix].essay.text))>=60][:per_type]
        for ix in long:
            tokens=words(train[ix].essay.text)
            output.append((ix,"truncated"," ".join(tokens[:rng.randint(4,8)])))
            frag=" ".join(tokens[:min(12,len(tokens))])
            repeated=". ".join([frag]*max(5,min(50,len(tokens)//max(1,len(frag.split())))))+"."
            output.append((ix,"repetition",repeated))
    return output

def length_rank_pairs(path,records,essay_set):
    index={r.essay.essay_id:i for i,r in enumerate(records)}
    pairs=[];conflicts=0
    with path.open(newline="",encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["split"]!="train" or int(row["essay_set"])!=essay_set:continue
            a,b=index[int(row["high_id"])],index[int(row["low_id"])]
            hi,lo=records[a],records[b]
            if hi.normalized_score-lo.normalized_score<.20-1e-9:raise ValueError("Unexpected ranking gap")
            al,bl=len(hi.essay.text.split()),len(lo.essay.text.split())
            if abs(al-bl)/max(1,(al+bl)/2)>.100000001:raise ValueError("Unexpected length pair")
            pairs.append((a,b))
            if al<bl:
                pairs.append((a,b));conflicts+=1
    return pairs,conflicts

def matrix_labels(records):
    target=torch.tensor([r.normalized_score for r in records],dtype=torch.float32)
    traits=torch.tensor([[v if v is not None else 0. for v in r.traits] for r in records],dtype=torch.float32)
    mask=torch.tensor([[v is not None for v in r.traits] for r in records],dtype=torch.bool)
    return target,traits,mask

@torch.no_grad()
def eval_predictions(model,x,base,records,essay_set):
    model.eval()
    out=model(x,base);lo,hi=SCORE_RANGES[essay_set]
    pred=[lo+(hi-lo)*v for v in out["score"].tolist()]
    actual=[r.essay.score for r in records]
    m=score_metrics(actual,pred,(lo,hi))
    m["traits"]={}
    for j,t in enumerate(TRAITS):
        vals=[abs(r.traits[j]-float(out["traits"][i,j])) for i,r in enumerate(records) if r.traits[j] is not None]
        if vals:m["traits"][t]={"normalized_mae":statistics.mean(vals),"n":len(vals)}
    return m,pred

def fit_one(essay_set,train,validation,all_train,stats,args,audit):
    tick=time.perf_counter();lo,hi=SCORE_RANGES[essay_set]
    rng=random.Random(args.seed+essay_set);torch.manual_seed(args.seed+essay_set)
    dir=args.out/f"set-{essay_set}";dir.mkdir()
    encoder=FrozenHANFeatures(args.bundle,essay_set)
    tx,tbase=encoder.encode([r.essay.text for r in train],stats,batch_size=args.encoder_batch)
    vx,vbase=encoder.encode([r.essay.text for r in validation],stats,batch_size=args.encoder_batch)
    targets,traits,mask=matrix_labels(train)
    negatives=negative_bank(train,all_train,essay_set,args.seed+essay_set,args.neg_per_type)
    nx,nbase=encoder.encode([n[2] for n in negatives],stats,batch_size=args.encoder_batch)
    actual=[r.essay.score for r in validation]
    base_predictions=[lo+(hi-lo)*v for v in vbase.sigmoid().tolist()]
    baseline=score_metrics(actual,base_predictions,(lo,hi))
    model=ResidualTraitModel(encoder.dimension,debias_length=args.debiased);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rank_pairs,rank_conflicts=length_rank_pairs(args.rank_pairs,train,essay_set) if args.debiased else ([],0)
    history=[];best=float("inf");best_state=None;best_epoch=0
    counts={k:sum(n[1]==k for n in negatives) for k in ("wrong_prompt","truncated","repetition")}
    print(f"set{essay_set} encoded train={len(train)} val={len(validation)} negative={counts} baseline QWK={baseline['qwk']:.4f}",flush=True)
    for epoch in range(1,args.epochs+1):
        model.train();order=list(range(len(train)));rng.shuffle(order)
        neg_order=list(range(len(negatives)));rng.shuffle(neg_order);cursor=0
        rank_order=list(range(len(rank_pairs)));rng.shuffle(rank_order);rank_cursor=0
        for start in range(0,len(train),args.batch_size):
            idx=torch.tensor(order[start:start+args.batch_size])
            optimizer.zero_grad(set_to_none=True)
            out=model(tx[idx],tbase[idx])
            regression=F.mse_loss(out["score"],targets[idx])
            distill=F.mse_loss(out["score"],tbase[idx].sigmoid())
            trait=((out["traits"]-traits[idx]).square()*mask[idx]).sum()/mask[idx].sum().clamp_min(1)
            loss=regression+.40*distill+.35*trait
            ni=neg_order[cursor:cursor+24];cursor+=len(ni)
            if ni:
                neg_index=torch.tensor(ni);parents=torch.tensor([negatives[i][0] for i in ni])
                positive=model(tx[parents],tbase[parents]);negative=model(nx[neg_index],nbase[neg_index])
                kinds=[negatives[i][1] for i in ni]
                margin=torch.tensor([.25 if k=="wrong_prompt" else .30 for k in kinds])
                loss=loss+.25*F.relu(margin-(positive["score"].detach()-negative["score"])).mean()
                for wrong,head in ((True,"relevance_logit"),(False,"adequacy_logit")):
                    sub=[j for j,k in enumerate(kinds) if (k=="wrong_prompt")==wrong]
                    if sub:
                        positions=torch.tensor(sub);a=positive[head][positions];b=negative[head][positions]
                        logits=torch.cat((a,b));labels=torch.cat((torch.ones_like(a),torch.zeros_like(b)))
                        loss=loss+.12*F.binary_cross_entropy_with_logits(logits,labels)
            selected=rank_order[rank_cursor:rank_cursor+48];rank_cursor+=len(selected)
            if selected:
                high,low=zip(*(rank_pairs[i] for i in selected))
                high_idx=torch.tensor(high);low_idx=torch.tensor(low)
                combined=torch.cat((high_idx,low_idx))
                ranked=model(tx[combined],tbase[combined])["score"]
                n=len(selected);loss=loss+.15*F.relu(.10-(ranked[:n]-ranked[n:])).mean()
            if not torch.isfinite(loss):raise ValueError("Nonfinite adapter loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True);optimizer.step()
        m,preds=eval_predictions(model,vx,vbase,validation,essay_set)
        history.append({"epoch":epoch,"qwk":m["qwk"],"nmse":m["nmse"],"mae":m["mae"]})
        if m["nmse"]<best:
            best=m["nmse"];best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    metrics,pred=eval_predictions(model,vx,vbase,validation,essay_set)
    checkpoint={"kind":"residual-trait-offline-v1","essay_set":essay_set,"base_sha256":encoder.sha,
                "hidden":64,"length_stats":stats,"weights":best_state,"debias_length":args.debiased,
                "training":{"seed":args.seed,"epochs":args.epochs,"best_epoch":best_epoch,"trait_weight":.35,
                            "distillation_weight":.40,"rank_weight":.25,"binary_weight":.12,"length_rank_weight":.15 if args.debiased else 0.,
                            "length_rank_pairs_with_conflict_oversampling":len(rank_pairs),"length_conflict_pairs":rank_conflicts,
                            "scope":"experimental, train/validation only; frozen H06 parent; uncalibrated"}}
    path=dir/"adapter.pt";torch.save(checkpoint,path)
    predictor=ResidualPredictor(args.out,args.bundle,essay_set,verify_adapter=False)
    diag=probe_results(essay_set,lambda texts:predictor.predict(texts,essay_set))
    metrics["length"]=length_bins([r.essay for r in train],[r.essay for r in validation],pred,(lo,hi))
    result={"essay_set":essay_set,"status":"experimental_not_promoted","baseline":baseline,
            "metrics":metrics,"probes":diag,"negative_counts":counts,"train_n":len(train),"validation_n":len(validation),
            "history":history,"best_epoch":best_epoch,"base_sha256":encoder.sha,"debias_length":args.debiased,
            "length_rank_pairs_with_conflict_oversampling":len(rank_pairs),"length_conflict_pairs":rank_conflicts,
            "adapter_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"seconds":time.perf_counter()-tick}
    (dir/"run.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    predictions=[{"essay_set":essay_set,"essay_id":r.essay.essay_id,"actual":r.essay.score,"prediction":p,"baseline_prediction":b}
                 for r,p,b in zip(validation,pred,base_predictions,strict=True)]
    print(f"set{essay_set}: adapter QWK={metrics['qwk']:.4f} NMSE={metrics['nmse']:.6f} short={diag['very_short_unrelated']['score']:.3f} unrelated={diag['fluent_unrelated']['score']:.3f} seconds={result['seconds']:.1f}",flush=True)
    return result,predictions

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bundle",type=Path,default=Path("outputs/application/selected-v1"))
    p.add_argument("--data",type=Path,default=Path("data/raw/training_set_rel3.tsv"))
    p.add_argument("--splits",type=Path,default=Path("data/splits"))
    p.add_argument("--traits",type=Path,default=Path("data/external/asap-plus-plus"))
    p.add_argument("--epochs",type=int,default=20);p.add_argument("--batch-size",type=int,default=96)
    p.add_argument("--encoder-batch",type=int,default=32);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--neg-per-type",type=int,default=192);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--debiased",action="store_true",help="Mask direct word, unique word and sentence counts from scoring; use train-only human-ranked length pairs.")
    p.add_argument("--rank-pairs",type=Path,default=Path("reports/han-optimization-v1/length_matched_pairs.csv"))
    p.add_argument("--sets",nargs="+",type=int,choices=range(1,9),default=list(range(1,9)))
    args=p.parse_args()
    if args.out.exists():raise FileExistsError("Choose a new residual experiment directory")
    if len(set(args.sets))!=len(args.sets) or min(args.epochs,args.batch_size,args.encoder_batch,args.threads)<1:raise ValueError("Invalid budget")
    torch.set_num_threads(args.threads)
    splits,audit=load_trait_splits(args.data,args.splits,args.traits);train=splits["train"];validation=splits["validation"]
    stats=fit_feature_stats(train);args.out.mkdir(parents=True)
    records=[];predictions=[]
    for s in args.sets:
        row,pred=fit_one(s,[r for r in train if r.essay_set==s],[r for r in validation if r.essay_set==s],train,stats,args,audit)
        records.append(row);predictions.extend(pred)
    macro={}
    for source in ("baseline","metrics"):
        macro[source]={k:statistics.mean(x[source][k] for x in records) for k in ("qwk","nmse","mae")}
    macro["probe_normalized"]={k:statistics.mean(r["probes"][k]["normalized"] for r in records) for k in records[0]["probes"] if k!="demo_reference"}
    report={"status":"experimental_not_promoted","scope":"validation and authored diagnostics; no test",
            "seed":args.seed,"epochs":args.epochs,"debias_length":args.debiased,"trait_audit":audit,"macro":macro,"records":records}
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with (args.out/"validation_predictions.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
    print(json.dumps(macro,indent=2),flush=True)

if __name__=="__main__":main()
