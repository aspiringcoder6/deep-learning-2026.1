"""Reproduce selected-v1 scoring and measure semantic failure probes; validation only."""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from essay_scoring.data import SCORE_RANGES, load_training_split
from essay_scoring.metrics import clip_scores
from essay_scoring.models.han import HANPredictor
from essay_scoring.models.ridge import load_ridge
from essay_scoring.experimental.semantic_diagnostics import score_metrics, probe_results, length_bins

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",type=Path,default=Path("outputs/application/selected-v1"))
    p.add_argument("--data",type=Path,default=Path("data/raw/training_set_rel3.tsv"))
    p.add_argument("--splits",type=Path,default=Path("data/splits"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new report directory.")
    torch.set_num_threads(args.threads)
    config=json.loads((args.bundle/"application-models.json").read_text(encoding="utf-8"))
    splits={}
    for s in SCORE_RANGES:
        splits[s],_=load_training_split(args.data,args.splits/f"set-{s}-v1.json",s)
    records=[]; predictions=[]
    for entry in config["models"]:
        s=entry["essay_set"]; name=entry["model"]; bounds=SCORE_RANGES[s]
        rd=args.bundle/f"set-{s}"/entry["run_directory"]
        path=rd/("model.pt" if name=="han" else "model.pkl")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
        model=HANPredictor.from_path(path,bounds,device="cpu") if name=="han" else load_ridge(path)
        train,v=splits[s]["train"],splits[s]["validation"]
        actual=[e.score for e in v]
        pred=clip_scores(model.predict([e.text for e in v]),bounds)
        metrics=score_metrics(actual,pred,bounds)
        probes=probe_results(s,model.predict)
        rec={"essay_set":s,"model":name,"configuration":entry["configuration"],"checkpoint_sha256":entry["checkpoint_sha256"],
            "validation_n":len(v),"metrics":metrics,"probes":probes,
            "difference_from_catalog":{"qwk":metrics["qwk"]-entry["validation_qwk"],"mse":metrics["mse"]-entry["validation_mse"]},
            "length":length_bins(train,v,pred,bounds)}
        records.append(rec)
        predictions.extend({"essay_set":s,"model":name,"essay_id":e.essay_id,"actual":e.score,"prediction":p} for e,p in zip(v,pred,strict=True))
        print(f"set{s} {name} QWK={metrics['qwk']:.5f} NMSE={metrics['nmse']:.6f} short={probes['very_short_unrelated']['score']:.3f} unrelated={probes['fluent_unrelated']['score']:.3f}",flush=True)
    macro={}
    for name in ("han","ridge"):
        subset=[x for x in records if x["model"]==name]
        macro[name]={k:statistics.mean(x["metrics"][k] for x in subset) for k in ("qwk","nmse","mae")}
        macro[name]["probe_mean_normalized"]={k:statistics.mean(x["probes"][k]["normalized"] for x in subset) for k in subset[0]["probes"] if k!="demo_reference"}
    result={"scope":"fresh validation inference and authored ungraded diagnostics, no test",
            "environment":{k:version(k) for k in ("torch","numpy","scikit-learn")},
            "python":sys.version.split()[0],"bundle":str(args.bundle),"macro":macro,"records":records}
    args.out.mkdir(parents=True)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (args.out/"validation_predictions.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
    print(json.dumps(macro,indent=2))

if __name__=="__main__":
    main()
