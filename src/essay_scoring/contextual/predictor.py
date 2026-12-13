"""Experimental passage review using completed, validation-selected contextual weights.

This CLI reports model sensitivity, not a causal decomposition of human scores.
Passage class labels are transferred from PERSUADE and require target-domain
human validation. No LLM service or external essay upload is used.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from .schema import TRAITS,SCORE_HEADS,EFFECTIVENESS,DISCOURSE_ROLES,raw_features
from .inputs import ContextCollator,InputConfig,input_spans
from .model import ContextualAES,ModelConfig
from .training import choose_device,amp_factory,verified_best,verify_resource_files,canonical_hash,read_json,PROJECT
from essay_scoring.experimental.traits import SET_TRAITS,TRAIT_BOUNDS
from essay_scoring.metrics import round_scores

FULL_ESSAY_SETS=(1,2,7,8)

def load_review_run(run,device):
    run=Path(run);meta=read_json(run/"run_config.json")
    if meta["run_id"]!=canonical_hash(meta["identity"]):raise ValueError("Run identity mismatch")
    verify_resource_files(run,meta)
    state,best=verified_best(run,meta["run_id"],"finetune")
    try:from transformers import AutoModel,AutoTokenizer,AutoConfig
    except ImportError as e:raise RuntimeError("Install requirements-contextual.txt first") from e
    config=AutoConfig.from_pretrained(run/"encoder_config",local_files_only=True,trust_remote_code=False)
    tokenizer=AutoTokenizer.from_pretrained(run/"tokenizer",local_files_only=True,use_fast=True,trust_remote_code=False)
    settings=meta["identity"]["settings"]
    model=ContextualAES(AutoModel.from_config(config,trust_remote_code=False),ModelConfig(**settings["model"]))
    model.load_state_dict(state["model"],strict=True)
    model.configure_encoder(0);model.to(device);model.eval()
    collator=ContextCollator(tokenizer,read_json(run/"contexts.json"),read_json(run/"length_stats.json"),InputConfig(**settings["input"]))
    return model,collator,meta,best

def make_review_record(text,essay_set):
    n,feat=raw_features(text)
    return {"id":"review","text":text,"essay_set":essay_set,"context_id":f"asap1_{essay_set}",
            "word_count":n,"length_features":feat,"score_labels":{},"traits":[None]*len(TRAITS),"spans":[]}

def ordinal_distribution(logits):
    cumulative=logits.float().sigmoid()
    return torch.cat((1-cumulative[:1],cumulative[:-1]-cumulative[1:],cumulative[-1:])).clamp_min(0).cpu().tolist()

def batch_predictions(model,collator,records,head,amp):
    batch=collator.documents(records)
    with amp():out=model.documents(batch)
    return out,batch

def select_ablations(n,max_count):
    if not max_count or n<=max_count:return set(range(n))
    if max_count==1:return {n//2}
    return {round(i*(n-1)/(max_count-1)) for i in range(max_count)}

@torch.no_grad()
def review(model,collator,text,essay_set,amp,*,granularity="sentence",batch_size=2,max_ablations=40,delta_threshold=.015):
    if not text.strip():raise ValueError("An essay cannot be blank")
    if essay_set not in range(1,9):raise ValueError("Choose one of the original eight topics")
    if batch_size<1 or max_ablations<0 or not 0<=delta_threshold<=1:raise ValueError("Invalid review settings")
    model.eval();head=f"asap1_{essay_set}";lo,hi=SCORE_HEADS[head];scale=hi-lo
    tlo,thi=TRAIT_BOUNDS[essay_set]
    record=make_review_record(text,essay_set);context=collator.contexts[head]
    whole,batch=batch_predictions(model,collator,[record],head,amp)
    normalized=float(whole["scores"][head][0]);raw=lo+scale*normalized
    trait_norm=whole["traits"][0].float().cpu().tolist()
    trait_indices=[i for i,t in enumerate(TRAITS) if t in SET_TRAITS[essay_set]]
    traits={TRAITS[i]:{"predicted":round(tlo+(thi-tlo)*trait_norm[i],3),"range":[tlo,thi]} for i in trait_indices}
    groups=input_spans(text,granularity)
    passages=[]
    for start in range(0,len(groups),batch_size):
        bounds=groups[start:start+batch_size]
        items=[(record,{"start":a,"end":b}) for a,b in bounds]
        span_batch=collator.passages(items)
        with amp():span_out=model.spans(span_batch)
        eff=span_out["effectiveness"].float().softmax(-1).cpu().tolist()
        roles=span_out["roles"].float().softmax(-1).cpu().tolist()
        for i,(a,b) in enumerate(bounds):
            retrieved={}
            for j,owner in enumerate(span_batch["owner"].tolist()):
                if i!=owner:continue
                for source in span_batch["window_meta"][j]["retrieved_source"]:
                    key=(source["start"],source["end"])
                    if key not in retrieved or retrieved[key]["retrieval_score"]<source["retrieval_score"]:retrieved[key]=source
            candidates=sorted(retrieved.values(),key=lambda s:(-s["retrieval_score"],s["start"]))[:3]
            passages.append({"index":start+i+1,"start":a,"end":b,"text":text[a:b],
                "coverage":span_batch["coverage"][i],
                "passage_effectiveness_transfer":{"label":EFFECTIVENESS[max(range(len(eff[i])),key=lambda j:eff[i][j])],
                    "probabilities":{k:round(v,5) for k,v in zip(EFFECTIVENESS,eff[i],strict=True)}},
                "discourse_role_transfer":{"label":DISCOURSE_ROLES[max(range(len(roles[i])),key=lambda j:roles[i][j])],
                    "probabilities":{k:round(v,5) for k,v in zip(DISCOURSE_ROLES,roles[i],strict=True)}},
                "retrieved_reading_candidates":candidates,
                "removal_sensitivity":None,"model_signal":"not_ablated"})
    chosen=select_ablations(len(groups),max_ablations)
    variants=[];variant_indices=[]
    for j,(a,b) in enumerate(groups):
        if j not in chosen:continue
        # Deletion may alter structure; keep explicit adequacy-length inputs
        # fixed to isolate model content sensitivity, not a word-count rule.
        reduced=(text[:a].rstrip()+" "+text[b:].lstrip()).strip()
        if not reduced:
            passages[j]["model_signal"]="entire_response_removal_not_meaningful";continue
        variant={**record,"id":f"removed:{j}","text":reduced}
        variants.append(variant);variant_indices.append(j)
    for start in range(0,len(variants),batch_size):
        rows=variants[start:start+batch_size]
        out,variant_batch=batch_predictions(model,collator,rows,head,amp)
        scores=out["scores"][head].float().cpu().tolist();tt=out["traits"].float().cpu().tolist()
        for i,s in enumerate(scores):
            j=variant_indices[start+i];delta=normalized-s
            signal="supports_model_score" if delta>delta_threshold else "weakens_model_score" if delta<-delta_threshold else "small_or_uncertain_change"
            passages[j]["model_signal"]=signal
            passages[j]["removal_sensitivity"]={
                "original_minus_without_passage":round(delta*scale,5),
                "normalized_delta":round(delta,6),
                "score_after_removal":round(lo+scale*s,5),
                "trait_deltas":{TRAITS[k]:round((trait_norm[k]-tt[i][k])*(thi-tlo),5) for k in trait_indices},
                "coverage_after_removal":variant_batch["coverage"][i]["token_coverage"]}
            if batch["coverage"][0]["window_limit_applied"] or variant_batch["coverage"][i]["window_limit_applied"]:
                passages[j]["model_signal"]="uncertain_window_coverage"
    strong=sorted([p for p in passages if p["model_signal"]=="supports_model_score"],
                  key=lambda p:-p["removal_sensitivity"]["normalized_delta"])
    weak=sorted([p for p in passages if p["model_signal"]=="weakens_model_score"],
                key=lambda p:p["removal_sensitivity"]["normalized_delta"])
    flags=[]
    # Only a conservative review routing rule for full-length essay tasks,
    # NOT a grade cap and NOT applicable to short source-based answers.
    if essay_set in FULL_ESSAY_SETS and record["word_count"]<=8:flags.append("insufficient_text_for_full_essay_review")
    if record["length_features"][3]>=.60:flags.append("substantial_sentence_repetition_review")
    if batch["coverage"][0]["window_limit_applied"]:flags.append("incomplete_token_coverage_review")
    return {
        "essay_set":essay_set,"prompt_title":context["prompt_title"],"assignment":context["prompt"],
        "source_kind":context["source_kind"],"word_count":record["word_count"],
        "score_status":"manual_review_required" if flags else "experimental_prediction",
        "score":None if flags else round(raw,4),
        "rounded_score":None if flags else round_scores([raw])[0],
        "score_range":[lo,hi],"raw_model_score_diagnostic":round(raw,4),"review_flags":flags,
        "ordinal_score_distribution":{str(lo+i):round(p,6) for i,p in enumerate(ordinal_distribution(whole["ordinal"][head][0]))},
        "traits":traits,"document_coverage":batch["coverage"][0],
        "auxiliary_signals":{"relevance":round(float(whole["relevance_logit"][0].sigmoid()),5) if essay_set in (1,2,3,4,5,6) else None,
                             "adequacy":round(float(whole["adequacy_logit"][0].sigmoid()),5) if essay_set in FULL_ESSAY_SETS else None,
                             "interpretation":"auxiliary training targets; not calibrated probabilities or grades"},
        "score_supporting_passage_indices":[p["index"] for p in strong],
        "score_weakening_passage_indices":[p["index"] for p in weak],
        "passages":passages,"passage_ablation_count":sum(p["removal_sensitivity"] is not None for p in passages),
        "granularity":granularity,"minimum_normalized_delta":delta_threshold,
        "limitations":[
            "A positive removal delta means removing this text lowered this model's score. A negative delta means removal raised it. Deltas are not additive points, human-rater reasons, or causal evidence.",
            "Discourse roles and effectiveness were supervised on PERSUADE argumentative/explanatory passages; transfer to original prompts, particularly narratives, is unvalidated.",
            "Retrieved reading snippets are possible context for checking evidence, not verification of factual support or entailment.",
            "The full-essay <=8-word review flag and repetition flag are explicit routing rules, not learned penalties; raw model predictions remain available for diagnostics.",
            "Only original prompts 1-8 are supported. Validated target-domain passage feedback and final held-out scoring require further evaluation."]}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run",type=Path,default=PROJECT/"outputs/contextual-aes-laptop-v1")
    p.add_argument("--essay-set",type=int,choices=range(1,9),required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--file",type=Path,help="UTF-8 essay")
    source.add_argument("--text",help="Essay string")
    p.add_argument("--device",default="auto");p.add_argument("--precision",choices=("auto","fp32","fp16","bf16"),default="auto")
    p.add_argument("--granularity",choices=("sentence","paragraph"),default="sentence")
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--max-ablations",type=int,default=40,help="0: ablate every passage")
    p.add_argument("--delta-threshold",type=float,default=.015)
    p.add_argument("--json-out",type=Path,help="Write to a new JSON file instead of stdout")
    args=p.parse_args(argv)
    if args.file:
        with args.file.open(encoding="utf-8-sig",newline="") as f:text=f.read()
    else:text=args.text
    device,precision=choose_device(args.device,args.precision)
    model,collator,meta,best=load_review_run(args.run,device)
    result=review(model,collator,text,args.essay_set,amp_factory(device,precision),
                  granularity=args.granularity,batch_size=args.batch_size,max_ablations=args.max_ablations,
                  delta_threshold=args.delta_threshold)
    result["checkpoint"]={"run_id":meta["run_id"],"epoch":best["epoch"],"sha256":best["checkpoint_sha256"],
                          "validation_selection_value":best["selection_value"]}
    body=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if args.json_out:
        with args.json_out.open("x",encoding="utf8",newline="\n") as f:f.write(body)
        print(f"Review: {args.json_out} (status={result['score_status']}, score={result['score']})")
    else:
        # Windows terminal output may use a legacy encoding.
        if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf8")
        print(body,end="")

if __name__=="__main__":main()
