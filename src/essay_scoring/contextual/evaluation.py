"""Validation-only measurements for holistic, trait, length rank and passage heads."""
from collections import defaultdict
from contextlib import nullcontext
import statistics
import torch

from essay_scoring.metrics import evaluate_scores,clip_scores
from .schema import SCORE_HEADS, TRAITS, EFFECTIVENESS, DISCOURSE_ROLES

def _corr(a,b):
    try:return statistics.correlation(a,b)
    except statistics.StatisticsError:return None

@torch.no_grad()
def evaluate_documents(model,collator,records,batch_size,cache=None,amp_context=nullcontext,rank_pairs=()):
    model.eval();by_head=defaultdict(list);by_trait=defaultdict(list);trait_all=[];index={}
    coverage=[];limited=0;source=0
    for start in range(0,len(records),batch_size):
        rows=records[start:start+batch_size];batch=collator.documents(rows)
        with amp_context():out=model.documents(batch,cache)
        coverage.extend(x["token_coverage"] for x in batch["coverage"])
        limited+=sum(x["window_limit_applied"] for x in batch["coverage"])
        source+=sum(x["source_conditioned"] for x in batch["coverage"])
        scores={h:v.detach().cpu().tolist() for h,v in out["scores"].items()}
        traits=out["traits"].detach().cpu().tolist()
        for i,r in enumerate(rows):
            index[r["id"]]={}
            for head,actual in r["score_labels"].items():
                lo,hi=SCORE_HEADS[head]
                pred=lo+(hi-lo)*scores[head][i]
                index[r["id"]][head]=pred
                by_head[head].append((r["id"],actual,pred,r["word_count"]))
            for j,t in enumerate(TRAITS):
                a=r["traits"][j]
                if a is not None:
                    error=abs(a-traits[i][j])
                    by_trait[f"set_{r['essay_set']}:{t}"].append(error);trait_all.append(error)
    metrics={};predictions=[]
    for head,rows in sorted(by_head.items()):
        bounds=SCORE_HEADS[head];actual=[x[1] for x in rows];pred=clip_scores([x[2] for x in rows],bounds)
        m=evaluate_scores(actual,pred,bounds)
        m["nmse"]=m["mse"]/(bounds[1]-bounds[0])**2
        m["mae"]=statistics.mean(abs(a-p) for a,p in zip(actual,pred,strict=True))
        m["n"]=len(rows);lengths=[x[3] for x in rows]
        m["prediction_length_corr"]=_corr(lengths,pred)
        m["residual_length_corr"]=_corr(lengths,[p-a for p,a in zip(pred,actual,strict=True)])
        metrics[head]=m
        predictions.extend({"id":row[0],"head":head,"actual":row[1],"prediction":p} for row,p in zip(rows,pred,strict=True))
    macro={}
    for k in ("qwk","nmse","mae","prediction_length_corr","residual_length_corr"):
        v=[m[k] for m in metrics.values() if m[k] is not None]
        macro[k]=statistics.mean(v) if v else None
    rank=[];shorter=[]
    for p in rank_pairs:
        if p["kind"]!="human_length_rank":raise ValueError("Nonhuman validation pair")
        a=index[p["positive_id"]][p["head"]];b=index[p["negative_id"]][p["head"]];ok=a>b
        rank.append(ok)
        if p.get("higher_is_shorter"):shorter.append(ok)
    result={"macro":macro,"per_head":metrics,
            "trait_normalized_mae":statistics.mean(trait_all) if trait_all else None,
            "per_trait":{k:{"n":len(v),"normalized_mae":statistics.mean(v)} for k,v in by_trait.items()},
            "length_matched_pair_accuracy":statistics.mean(rank) if rank else None,"length_matched_pairs":len(rank),
            "higher_score_shorter_accuracy":statistics.mean(shorter) if shorter else None,"higher_score_shorter_pairs":len(shorter),
            "coverage":{"mean_token_coverage":statistics.mean(coverage) if coverage else None,
                        "window_limited_documents":limited,"source_conditioned_documents":source},
            "scope":"validation only, no original held-out test"}
    return result,predictions

def _confusion_metrics(confusion):
    n=sum(sum(r) for r in confusion);k=len(confusion)
    f=[]
    for i in range(k):
        tp=confusion[i][i];support=sum(confusion[i]);pred=sum(row[i] for row in confusion)
        if support:f.append(2*tp/max(1,support+pred))
    return {"accuracy":sum(confusion[i][i] for i in range(k))/max(1,n),
            "macro_f1":statistics.mean(f) if f else 0.,"n":n,"confusion":confusion}

@torch.no_grad()
def evaluate_spans(model,collator,refs,batch_size,cache=None,amp_context=nullcontext):
    model.eval();ce=[[0]*len(EFFECTIVENESS) for _ in EFFECTIVENESS];cr=[[0]*len(DISCOURSE_ROLES) for _ in DISCOURSE_ROLES]
    ordinal_error=0;coverage=[];limited=0
    for start in range(0,len(refs),batch_size):
        items=refs[start:start+batch_size];batch=collator.spans(items)
        with amp_context():out=model.spans(batch,cache)
        e=out["effectiveness"].argmax(-1).cpu().tolist();r=out["roles"].argmax(-1).cpu().tolist()
        for i,(_,sp) in enumerate(items):
            a,b=sp["effectiveness"],sp["role"];ce[a][e[i]]+=1;cr[b][r[i]]+=1;ordinal_error+=abs(a-e[i])
        coverage.extend(x["token_coverage"] for x in batch["coverage"])
        limited+=sum(x["window_limit_applied"] for x in batch["coverage"])
    eff=_confusion_metrics(ce);eff["ordinal_mae"]=ordinal_error/max(1,eff["n"])
    return {"effectiveness":eff,"role":_confusion_metrics(cr),"effectiveness_labels":EFFECTIVENESS,"role_labels":DISCOURSE_ROLES,
            "mean_token_coverage":statistics.mean(coverage) if coverage else None,"window_limited_spans":limited,
            "scope":"PERSUADE validation passage labels only; not target-prompt span validation"}
