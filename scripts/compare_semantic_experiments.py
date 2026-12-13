"""Compare fixed validation results and a post-training authored quality-order challenge."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch
from essay_scoring.data import SCORE_RANGES,load_training_split
from essay_scoring.metrics import clip_scores
from essay_scoring.models.han import HANPredictor
from essay_scoring.models.ridge import load_ridge
from essay_scoring.experimental.prompt_trait import PromptTraitPredictor
from essay_scoring.experimental.residual_traits import ResidualPredictor
from essay_scoring.experimental.semantic_diagnostics import score_metrics

def corr(a,b):
    try:return statistics.correlation(a,b)
    except statistics.StatisticsError:return None

def read_pred(path,model=None):
    out={}
    with path.open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if model is not None and row["model"]!=model:continue
            key=(int(row["essay_set"]),int(row["essay_id"]))
            if key in out:raise ValueError(f"Duplicate prediction {key} in {path}")
            out[key]=(int(row["actual"]),float(row["prediction"]))
    return out

def read_pairs(path):
    with path.open(newline="",encoding="utf-8") as f:return [r for r in csv.DictReader(f) if r["split"]=="validation"]

def quality_comparison(p,actual,length,pairs):
    if set(p)!=set(actual):raise ValueError("Validation prediction ID mismatch")
    if any(p[k][0]!=actual[k] for k in p):raise ValueError("Validation label mismatch")
    by_set={}
    for s,bounds in SCORE_RANGES.items():
        keys=[k for k in actual if k[0]==s]
        truth=[actual[k] for k in keys];pred=clip_scores([p[k][1] for k in keys],bounds)
        result=score_metrics(truth,pred,bounds)
        lens=[length[k] for k in keys]
        result["prediction_length_corr"]=corr(lens,pred)
        result["human_length_corr"]=corr(lens,truth)
        result["residual_length_corr"]=corr(lens,[v-a for v,a in zip(pred,truth,strict=True)])
        ranking=[];conflict=[]
        for pair in pairs:
            if int(pair["essay_set"])!=s:continue
            hi=(s,int(pair["high_id"]));lo=(s,int(pair["low_id"]))
            if actual[hi]<=actual[lo]:raise ValueError("Pair score labels inconsistent")
            ok=p[hi][1]>p[lo][1]
            ranking.append(ok)
            if length[hi]<length[lo]:conflict.append(ok)
        result["length_matched_pair_accuracy"]=statistics.mean(ranking) if ranking else None
        result["length_conflict_pair_accuracy"]=statistics.mean(conflict) if conflict else None
        result["length_matched_pair_n"]=len(ranking);result["length_conflict_pair_n"]=len(conflict)
        by_set[str(s)]=result
    macro={}
    for field in ("qwk","nmse","mae","prediction_length_corr","human_length_corr","residual_length_corr",
                  "length_matched_pair_accuracy","length_conflict_pair_accuracy"):
        values=[r[field] for r in by_set.values() if r[field] is not None]
        macro[field]=statistics.mean(values) if values else None
    return {"macro":macro,"sets":by_set}

def compare_challenge(args):
    spec=json.loads(args.challenge.read_text(encoding="utf8"))
    entries=json.loads((args.bundle/"application-models.json").read_text())
    shared=PromptTraitPredictor.from_path(args.shared/"model.pt")
    results={name:[] for name in ("han","ridge","shared","residual")}
    for case in spec["cases"]:
        s=case["essay_set"];texts=[case["good"],case["fragment"],case["wrong"]]
        models={}
        for name in ("han","ridge"):
            e=next(x for x in entries["models"] if x["essay_set"]==s and x["model"]==name)
            base=args.bundle/f"set-{s}"/e["run_directory"]/("model.pt" if name=="han" else "model.pkl")
            if hashlib.sha256(base.read_bytes()).hexdigest()!=e["checkpoint_sha256"]:raise ValueError("Base checksum mismatch")
            m=HANPredictor.from_path(base,SCORE_RANGES[s],device="cpu") if name=="han" else load_ridge(base)
            models[name]=m.predict(texts)
        models["shared"]=shared.predict(texts,s)
        models["residual"]=ResidualPredictor(args.residual,args.bundle,s).predict(texts,s)
        bounds=SCORE_RANGES[s];lo,hi=bounds
        for name,values in models.items():
            a,b,c=clip_scores(values,bounds)
            results[name].append({"essay_set":s,"good":a,"fragment":b,"wrong":c,
                "good_over_fragment":a>b,"good_over_wrong":a>c,"wrong_normalized":(c-lo)/(hi-lo)})
        print(f"challenge set{s}: "+str({k:[round(float(x),3) for x in v] for k,v in models.items()}),flush=True)
    return {name:{"cases":cases,"correct_orders":sum(int(c["good_over_fragment"])+int(c["good_over_wrong"]) for c in cases),
                  "total_orders":2*len(cases),"correct_vs_long_wrong_source":sum(c["good_over_wrong"] for c in cases if c["essay_set"] in (3,4,5,6))}
            for name,cases in results.items()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bundle",type=Path,default=Path("outputs/application/selected-v1"))
    p.add_argument("--baseline",type=Path,default=Path("reports/semantic-baseline-v1"))
    p.add_argument("--shared",type=Path,default=Path("outputs/semantic-experiments/robust-seed42-v1"))
    p.add_argument("--residual",type=Path,default=Path("outputs/semantic-experiments/residual-seed42-v1"))
    p.add_argument("--challenge",type=Path,default=Path("configs/semantic-authored-challenge-v1.json"))
    args=p.parse_args()
    if args.out.exists():raise FileExistsError("Choose a new output")
    torch.set_num_threads(2)
    actual={};length={}
    for s in SCORE_RANGES:
        split,_=load_training_split(Path("data/raw/training_set_rel3.tsv"),Path(f"data/splits/set-{s}-v1.json"),s)
        for e in split["validation"]:actual[s,e.essay_id]=e.score;length[s,e.essay_id]=len(e.text.split())
    pairs=read_pairs(Path("reports/han-optimization-v1/length_matched_pairs.csv"))
    preds={"han":read_pred(args.baseline/"validation_predictions.csv","han"),
           "ridge":read_pred(args.baseline/"validation_predictions.csv","ridge"),
           "shared":read_pred(args.shared/"validation_predictions.csv"),
           "residual":read_pred(args.residual/"validation_predictions.csv")}
    results={name:quality_comparison(preds[name],actual,length,pairs) for name in preds}
    challenge=compare_challenge(args)
    report={"scope":"same frozen validation IDs, authored post-training challenge; no test inference; no human labels for the challenge",
            "models":results,"authored_challenge":challenge}
    args.out.mkdir(parents=True)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# Semantic experiment comparison","",report["scope"],"",
           "| Model | Macro QWK | Macro NMSE | Length-matched pair accuracy | High-score-shorter accuracy | Prediction-length correlation | Authored pair orders |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name,r in results.items():
        m=r["macro"];c=challenge[name]
        lines.append(f"| {name} | {m['qwk']:.4f} | {m['nmse']:.5f} | {m['length_matched_pair_accuracy']:.3f} | {m['length_conflict_pair_accuracy']:.3f} | {m['prediction_length_corr']:.3f} | {c['correct_orders']}/{c['total_orders']} |")
    lines.extend(["","The authored challenge contains stronger, short undeveloped, and fluent but wrong responses written after training. Relative orders are diagnostic expectations, not human-assigned grades. Do not use this challenge for model selection or claim unbiased generalization from selected validation metrics."])
    (args.out/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines),flush=True)

if __name__=="__main__":main()
