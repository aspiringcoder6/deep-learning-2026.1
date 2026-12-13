"""Explain a local experimental prompt-trait checkpoint without changing the demo."""
import argparse
import json
from pathlib import Path
import torch
from essay_scoring.experimental.prompt_trait import PromptTraitPredictor, explain_prediction
from essay_scoring.experimental.residual_traits import ResidualPredictor

def main():
    p=argparse.ArgumentParser()
    model=p.add_mutually_exclusive_group(required=True)
    model.add_argument("--checkpoint",type=Path)
    model.add_argument("--residual-root",type=Path)
    p.add_argument("--bundle",type=Path,default=Path("outputs/application/selected-v1"))
    p.add_argument("--essay-set",type=int,choices=range(1,9),required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--essay-file",type=Path)
    group.add_argument("--text")
    p.add_argument("--max-spans",type=int,default=30)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.max_spans<1:raise ValueError("max-spans must be positive")
    torch.set_num_threads(2)
    text=args.essay_file.read_text(encoding="utf-8") if args.essay_file else args.text
    predictor=PromptTraitPredictor.from_path(args.checkpoint) if args.checkpoint else ResidualPredictor(args.residual_root,args.bundle,args.essay_set)
    result=explain_prediction(predictor,text,args.essay_set,args.max_spans)
    payload=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x",encoding="utf-8") as f:f.write(payload)
    else:print(payload,end="")
if __name__=="__main__":main()
