"""Post-training red-team check; not for checkpoint selection or human grade claims."""
import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
from essay_scoring.contextual.predictor import load_review_run,make_review_record,batch_predictions
from essay_scoring.contextual.training import choose_device,amp_factory
from essay_scoring.contextual.schema import SCORE_HEADS
from essay_scoring.experimental.semantic_diagnostics import probe_texts

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--challenge",type=Path,default=Path(__file__).resolve().parents[1]/"configs/semantic-authored-challenge-v1.json")
    p.add_argument("--device",default="auto")
    p.add_argument("--precision",choices=("auto","fp32","fp16","bf16"),default="auto")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.out and args.out.exists():raise FileExistsError("Choose a new report path")
    spec=json.loads(args.challenge.read_text(encoding="utf8"))
    if sorted(c["essay_set"] for c in spec["cases"])!=list(range(1,9)):raise ValueError("Expected exactly eight challenge prompts")
    device,precision=choose_device(args.device,args.precision);amp=amp_factory(device,precision)
    model,collator,meta,best=load_review_run(args.run,device)
    cases=[]
    for c in spec["cases"]:
        s=c["essay_set"];head=f"asap1_{s}";lo,hi=SCORE_HEADS[head]
        extra=probe_texts(s)
        examples={"good":c["good"],"fragment":c["fragment"],"wrong":c["wrong"],
                  "very_short_unrelated":extra["very_short_unrelated"],"keyword_repetition":extra["keyword_repetition"]}
        scores={};lengths={}
        for k,text in examples.items():
            record=make_review_record(text,s);lengths[k]=record["word_count"]
            out,batch=batch_predictions(model,collator,[record],head,amp)
            scores[k]=float(out["scores"][head][0])*(hi-lo)+lo
        order={f"good_over_{k}":scores["good"]>scores[k] for k in examples if k!="good"}
        cases.append({"essay_set":s,"range":[lo,hi],"raw_scores":scores,"words":lengths,
                      "expected_orders":order,"wrong_normalized":(scores["wrong"]-lo)/(hi-lo),
                      "tiny_unrelated_normalized":(scores["very_short_unrelated"]-lo)/(hi-lo)})
    result={"scope":"Authored, ungraded semantic diagnostics; these are not human grades or accuracy on held-out test.",
            "uses_raw_model_scores":"Yes; review routing rules do not hide short-answer failures.",
            "run_id":meta["run_id"],"checkpoint_sha256":best["checkpoint_sha256"],
            "original_correct_orders":sum(c["expected_orders"]["good_over_fragment"]+c["expected_orders"]["good_over_wrong"] for c in cases),
            "original_total_orders":16,
            "correct_vs_long_wrong_source":sum(c["expected_orders"]["good_over_wrong"] for c in cases if c["essay_set"] in (3,4,5,6)),
            "correct_vs_tiny_unrelated":sum(c["expected_orders"]["good_over_very_short_unrelated"] for c in cases),
            "correct_vs_repetition":sum(c["expected_orders"]["good_over_keyword_repetition"] for c in cases),
            "cases":cases}
    body=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x",encoding="utf8") as f:f.write(body)
    print(body,end="")

if __name__=="__main__":main()
