"""Prepare deduplicated external quality/discourse and original fixed-prompt data."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import random
import re
from pathlib import Path

from essay_scoring.data import SCORE_RANGES
from essay_scoring.prompts import PROMPTS
from essay_scoring.experimental.traits import load_trait_splits, TRAITS
from .schema import (VERSION, SCORE_HEADS, EFFECTIVENESS, DISCOURSE_ROLES, PreparedBundle,
                     canonical_sha, clean_context, raw_features, fit_length_stats, sha256_file,
                     tokens, normalized_text, write_json, write_jsonl)
from .dedupe import group_and_filter, split_groups

ASAP2_SHA="ff4e86d460c7a5309317d57b9463cc9d532d613866f9c250ba3df03aeddf1cb4"
PERSUADE_SHA="f61319edd8bf16a982711ea0399fad59c05afaec05cdf0767f16a2c05c467e23"
ASAP2_URL="https://github.com/scrosseye/ASAP_2.0"
PERSUADE_URL="https://github.com/scrosseye/persuade_corpus_2.0"
ASAPPP_URL="https://lwsam.github.io/ASAP%2B%2B/lrec2018.html"
FULL_ESSAY_SETS=(1,2,7,8)
ARG_RUBRIC="Address the assigned task with a clear position, relevant specific reasons and supporting evidence, coherent organization, precise language, sentence fluency and conventions. Do not reward repetition by itself."
SOURCE_RUBRIC="Accurately answer the question using relevant specific information from the supplied reading, explain the connection between evidence and the response, maintain clarity and prompt adherence. Do not reward unsupported claims or copying by itself."
NARRATIVE_RUBRIC="Develop a focused experience with meaningful specific details, logically sequenced events, reflection or significance, appropriate style, language and conventions."

def _score(v):
    x=int(v)
    if not 1<=x<=6:raise ValueError("External holistic score outside 1-6")
    return x

def _ws(text):return " ".join(text.split())

def _trim_bounds(text,a,b):
    while a<b and text[a].isspace():a+=1
    while b>a and text[b-1].isspace():b-=1
    return a,b

def _locations(haystack,needle,limit=256):
    result=[];start=0
    while len(result)<limit:
        i=haystack.find(needle,start)
        if i<0:return result
        result.append(i);start=i+1
    return result

class SpanAligner:
    """Resolve original character offsets without rewriting or fuzzy-labeling text."""
    def __init__(self,text):
        self.text=text;self.shift=None;self._norm=None

    def _choose(self,candidates,reported):
        candidates=sorted(set(candidates))
        if len(candidates)==1:return candidates[0]
        if not candidates or reported is None:return None
        expected=reported+(self.shift or 0)
        ranked=sorted((abs(a-expected),a,b) for a,b in candidates)
        tolerance=8 if self.shift is not None else 4
        if ranked[0][0]<=tolerance and ranked[0][0]<ranked[1][0]:
            return ranked[0][1],ranked[0][2]
        return None

    def _finish(self,bounds,reported,mode,needle):
        a,b=bounds
        if _ws(self.text[a:b])!=_ws(needle) or not 0<=a<b<=len(self.text):
            return None
        if reported is not None:self.shift=a-reported
        return a,b,mode

    def align(self,reported_start,reported_end,annotated):
        needle=annotated.strip()
        if not needle:return None
        try:
            sx,ex=float(reported_start),float(reported_end)
            if not sx.is_integer() or not ex.is_integer():raise ValueError()
            x,y=int(sx),int(ex)
        except (ValueError,TypeError,OverflowError):
            x=y=None
        if x is not None:
            valid=[]
            # Author offsets are predominantly inclusive; accept only text-verified variants.
            for a,b in ((x,y+1),(x,y),(x-1,y),(x-1,y+1)):
                if 0<=a<b<=len(self.text):
                    a,b=_trim_bounds(self.text,a,b)
                    if a<b and self.text[a:b]==needle:valid.append((a,b))
            result=self._choose(valid,x)
            if result:return self._finish(result,x,"reported_offset",needle)
        positions=_locations(self.text,needle)
        exact=self._choose([(i,i+len(needle)) for i in positions],x)
        if exact:return self._finish(exact,x,"unique_exact_search" if len(positions)==1 else "disambiguated_exact_search",needle)
        # When only formatting differs, preserve an exact character map to the original.
        if self._norm is None:
            parts=[];starts=[];ends=[];prev=None
            for m in re.finditer(r"\S+",self.text):
                if prev is not None:parts.append(" ");starts.append(prev);ends.append(m.start())
                for i,ch in enumerate(m.group(),m.start()):
                    parts.append(ch);starts.append(i);ends.append(i+1)
                prev=m.end()
            self._norm=("".join(parts),starts,ends)
        norm,starts,ends=self._norm;query=_ws(needle)
        matches=_locations(norm,query)
        mapped=[(starts[i],ends[i+len(query)-1]) for i in matches]
        bounds=self._choose(mapped,x)
        if bounds:return self._finish(bounds,x,"whitespace_equivalent_search",needle)
        return None

def make_context(contexts,*,title,prompt,source,task,essay_set=0,rubric=None,provenance=""):
    prompt=clean_context(prompt);source=clean_context(source)
    source_required=task=="source"
    if not prompt:raise ValueError("Missing writing assignment")
    if source_required and not source:raise ValueError(f"Missing required reading passage: {title}")
    key=(f"asap1_{essay_set}" if essay_set else "ext_"+hashlib.sha256(
        json.dumps([title,prompt,source,task],ensure_ascii=False).encode()).hexdigest()[:24])
    # The verified PERSUADE release supplies titles/citations, not the article bodies.
    # ASAP2 uses those same references. Only original 3-6 have complete passages.
    source_kind="full_passage" if source and essay_set else "reference_only" if source else "none"
    ctx={"id":key,"prompt_title":title,"prompt":prompt,"rubric":rubric or (SOURCE_RUBRIC if source_required else ARG_RUBRIC),
         "source_text":source if source_kind=="full_passage" else "",
         "source_reference":source if source_kind=="reference_only" else "",
         "source_kind":source_kind,"source_required":source_required,"task":task,"essay_set":essay_set,"provenance":provenance}
    if key in contexts and contexts[key]!=ctx:
        # A shared external context may be used by two corpus labels. Retain documented combined provenance.
        old=contexts[key]
        if any(old[k]!=ctx[k] for k in ctx if k!="provenance"):raise ValueError("Context ID conflict")
    else:contexts[key]=ctx
    return key

def make_record(eid,text,ctx,*,essay_set=0,score_labels=None,traits=None,aliases=None):
    if not text.strip():raise ValueError("Blank essay")
    n,feat=raw_features(text)
    return {"id":eid,"context_id":ctx,"essay_set":essay_set,"text":text,"text_sha256":canonical_sha(text),
            "word_count":n,"length_features":feat,"score_labels":score_labels or {},
            "traits":list(traits) if traits is not None else [None]*len(TRAITS),
            "spans":[],"aliases":aliases or []}

def read_persuade(path,contexts):
    required={"essay_id","competition_set","full_text","holistic_essay_score","discourse_start","discourse_end",
              "discourse_text","discourse_type","discourse_effectiveness","task","source_text","prompt_name","assignment"}
    records={};by_prompt_source={};meta={};span_maps={};conflicts=defaultdict(set);bad=set()
    audit=Counter();alignment=Counter();last=None;aligner=None
    with path.open(encoding="utf-8-sig",newline="") as file:
        reader=csv.DictReader(file)
        if not required.issubset(reader.fieldnames or []):raise ValueError("PERSUADE columns differ from release")
        for row in reader:
            audit["rows"]+=1;i=row["essay_id"];text=row["full_text"]
            if row["competition_set"]!="train":raise ValueError("Non-training PERSUADE row in training file")
            task="source" if row["task"]=="Text dependent" else "independent" if row["task"]=="Independent" else None
            if task is None:raise ValueError("Unknown PERSUADE task")
            if i not in records:
                if not text.strip():bad.add(i);audit["blank_essays"]+=1;continue
                ctx=make_context(contexts,title=row["prompt_name"],prompt=row["assignment"],source=row["source_text"],task=task,provenance=PERSUADE_URL)
                rec=make_record("ext:p:"+i,text,ctx,score_labels={"persuade":_score(row["holistic_essay_score"])},aliases=[{"corpus":"persuade","essay_id":i}])
                records[i]=rec;span_maps[i]={};meta[i]=(row["prompt_name"],row["task"],row["holistic_essay_score"],row["assignment"],row["source_text"])
                pname=normalized_text(row["prompt_name"]);source=contexts[ctx]["source_reference"]
                if pname in by_prompt_source and by_prompt_source[pname]!=source:raise ValueError("Ambiguous source passage for external prompt")
                by_prompt_source[pname]=source
            elif records[i]["text"]!=text or meta[i]!=(row["prompt_name"],row["task"],row["holistic_essay_score"],row["assignment"],row["source_text"]):
                bad.add(i);audit["inconsistent_essay_rows"]+=1
            if i in bad:continue
            if last!=i:aligner=SpanAligner(records[i]["text"]);last=i
            eff=(row["discourse_effectiveness"] or "").strip();kind=(row["discourse_type"] or "").strip()
            if not eff:
                audit["unlabeled_discourse_rows"]+=1;continue
            audit["labeled_discourse_rows"]+=1
            if eff not in EFFECTIVENESS or kind not in DISCOURSE_ROLES:
                audit["unsupported_discourse_labels"]+=1;continue
            aligned=aligner.align(row["discourse_start"],row["discourse_end"],row["discourse_text"])
            if not aligned:audit["unresolved_spans"]+=1;continue
            a,b,mode=aligned;alignment[mode]+=1
            key=(a,b)
            span={"start":a,"end":b,"role":DISCOURSE_ROLES.index(kind),"effectiveness":EFFECTIVENESS.index(eff),
                  "span_sha256":hashlib.sha256(text[a:b].encode()).hexdigest()}
            if key in conflicts[i]:audit["already_conflicted_span_rows"]+=1;continue
            if key in span_maps[i]:
                if span_maps[i][key]==span:audit["duplicate_identical_span_rows"]+=1
                else:conflicts[i].add(key);span_maps[i].pop(key,None);audit["conflicting_spans"]+=1
            else:span_maps[i][key]=span
            if audit["rows"]%50000==0:print(f"PERSUADE alignment: rows={audit['rows']} essays={len(records)}",flush=True)
    retained={}
    for i,r in records.items():
        if i in bad:continue
        r["spans"]=sorted(span_maps[i].values(),key=lambda v:(v["start"],v["end"]))
        retained[i]=r
    audit["unique_essay_ids"]=len(records);audit["excluded_conflicting_or_blank_essays"]=len(bad)
    audit["retained_essays"]=len(retained);audit["verified_spans"]=sum(len(r["spans"]) for r in retained.values())
    audit["essays_with_verified_spans"]=sum(bool(r["spans"]) for r in retained.values())
    return retained,by_prompt_source,dict(audit),dict(alignment)

def merge_asap2(path,persuade,source_registry,contexts):
    required={"essay_id","score","full_text","set","assignment","prompt_name","task"}
    records=list(persuade.values());audit=Counter();used=set()
    index={(r["text_sha256"],normalized_text(contexts[r["context_id"]]["prompt_title"])):r for r in records}
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not required.issubset(reader.fieldnames or []):raise ValueError("ASAP2 columns differ from release")
        for row in reader:
            audit["rows"]+=1;i=row["essay_id"];title=normalized_text(row["prompt_name"]);text=row["full_text"];score=_score(row["score"])
            if row["set"]!="train":raise ValueError("Non-training ASAP2 data")
            if i in used:raise ValueError("Duplicate ASAP2 essay ID")
            used.add(i)
            if not text.strip():audit["blank_essays"]+=1;continue
            fp=canonical_sha(text)
            existing=persuade.get(i) or index.get((fp,title))
            if existing:
                if existing["text_sha256"]!=fp or normalized_text(contexts[existing["context_id"]]["prompt_title"])!=title:
                    raise ValueError("Conflicting cross-corpus essay ID/text/prompt")
                if "asap2" in existing["score_labels"]:raise ValueError("Duplicate ASAP2 label for same essay")
                existing["score_labels"]["asap2"]=score
                existing["aliases"].append({"corpus":"asap2","essay_id":i})
                audit["merged_overlap"]+=1
                audit["exact_raw_text_overlap"]+=existing["text"]==text
                audit["same_holistic_overlap"]+=existing["score_labels"]["persuade"]==score
                continue
            if row["task"]!="Text dependent":raise ValueError("Unexpected ASAP2 task")
            if title not in source_registry or not source_registry[title]:raise ValueError(f"No approved source for ASAP2 prompt {row['prompt_name']}")
            ctx=make_context(contexts,title=row["prompt_name"],prompt=row["assignment"],source=source_registry[title],task="source",
                             provenance=ASAP2_URL+"; matching reading title/citation from "+PERSUADE_URL)
            record=make_record("ext:a:"+i,text,ctx,score_labels={"asap2":score},aliases=[{"corpus":"asap2","essay_id":i}])
            records.append(record);audit["asap2_only"]+=1
    audit["distinct_external_before_near_duplicate_grouping"]=len(records)
    return records,dict(audit)

def original_contexts(contexts,context_dir):
    provenance=json.loads((context_dir/"provenance.json").read_text(encoding="utf8"))
    expected={}
    for item in provenance["files"]:
        p=Path(item["normalized"])
        expected[(p.parent.name,p.name)]=item["normalized_sha256"]
    def read(kind,name):
        p=context_dir/kind/name
        if sha256_file(p)!=expected.get((kind,name)):raise ValueError(f"Normalized source checksum mismatch: {p}")
        return p.read_text(encoding="utf8").strip()
    metas={}
    for s in range(1,9):
        source=""
        if s<=6:
            guide=read("guidelines",f"Prompt-{s}-Guidelines.txt")
            m=re.search(r"(?mi)^Attributes\s*$",guide)
            if not m:raise ValueError(f"Cannot locate assignment boundary in guideline {s}")
            prompt=re.sub(r"(?is)^Prompt\s+\d+\s+Prompt\s+","",guide[:m.start()]).strip()
            if not prompt:raise ValueError("Empty extracted assignment")
            provenance_text=ASAPPP_URL+"; author guideline assignment, concise trait criteria; local research use"
        else:
            prompt=PROMPTS[s][1]
            prompt+=(" Develop a specific sequence of events and explain its significance; keep focus on patience." if s==7
                     else " Develop a true narrative with events and details in which laughter plays a meaningful role.")
            provenance_text="Project's verified prompt paraphrase; original native trait rubric, no full assignment in ASAP++"
        if s in (3,4,5,6):source=read("sources",f"Prompt-{s}.txt")
        task="source" if source else "narrative" if s in (7,8) else "independent"
        rubric=SOURCE_RUBRIC if source else NARRATIVE_RUBRIC if s in (7,8) else ARG_RUBRIC
        key=make_context(contexts,title=PROMPTS[s][0],prompt=prompt,source=source,task=task,essay_set=s,rubric=rubric,provenance=provenance_text)
        metas[s]=key
    return metas

def read_target(args,contexts):
    ctx=original_contexts(contexts,args.contexts)
    splits,audit=load_trait_splits(args.asap1,args.splits,args.traits)
    rows={}
    for split,items in splits.items():
        rows[split]=[]
        for item in items:
            s=item.essay_set;e=item.essay
            r=make_record(f"target:{s}:{e.essay_id}",e.text,ctx[s],essay_set=s,score_labels={f"asap1_{s}":e.score},traits=item.traits,
                          aliases=[{"corpus":"asap1","essay_id":e.essay_id,"essay_set":s}])
            r["group_id"]=r["id"] # Preserve original frozen ID manifests, not a new split.
            rows[split].append(r)
    return rows,audit

def strong(r):
    s=r["essay_set"];lo,hi=SCORE_RANGES[s];score=r["score_labels"][f"asap1_{s}"]
    return (score-lo)/(hi-lo)>=.60 and r["traits"][0] is not None and r["traits"][0]>=.60 and (
        s not in (3,4,5,6) or (r["traits"][TRAITS.index("prompt_adherence")] or 0)>=.60)

def target_pairs(rows,pair_file,seed,n_per_kind):
    output={"train":[],"validation":[]}
    ids={k:{r["id"]:r for r in v} for k,v in rows.items()}
    with pair_file.open(encoding="utf8",newline="") as f:
        for pair in csv.DictReader(f):
            split=pair["split"]
            if split not in output:continue
            s=int(pair["essay_set"]);h=f"asap1_{s}";a=f"target:{s}:{int(pair['high_id'])}";b=f"target:{s}:{int(pair['low_id'])}"
            hi,lo=ids[split][a],ids[split][b];bounds=SCORE_RANGES[s]
            if (hi["score_labels"][h]-lo["score_labels"][h])/(bounds[1]-bounds[0])<.20-1e-9:
                raise ValueError("Human rank label gap changed")
            # Match the original frozen pair metric (whitespace-delimited word counts).
            n,m=len(hi["text"].split()),len(lo["text"].split())
            if abs(n-m)/max(1,(n+m)/2)>.100000001:raise ValueError("Human rank length gap changed")
            output[split].append({"positive_id":a,"negative_id":b,"negative_context_id":hi["context_id"],"head":h,
                                  "kind":"human_length_rank","higher_is_shorter":n<m})
    rng=random.Random(seed)
    by_set={s:[r for r in rows["train"] if r["essay_set"]==s and strong(r)] for s in SCORE_RANGES}
    for s,group in by_set.items():
        selected=group.copy();rng.shuffle(selected);h=f"asap1_{s}"
        if s in FULL_ESSAY_SETS:
            valid=[r for r in selected if r["word_count"]>=60][:n_per_kind]
            for r in valid:
                w=tokens(r["text"]);fragment=" ".join(w[:rng.randint(4,8)])
                phrase=" ".join(w[:min(12,len(w))])
                repeat=". ".join([phrase]*max(5,min(50,len(w)//max(1,len(phrase.split())))))+"."
                for kind,variant in (("truncated",fragment),("repetition",repeat)):
                    output["train"].append({"positive_id":r["id"],"negative_text":variant,"negative_context_id":r["context_id"],"head":h,"kind":kind})
        peers=(1,2) if s in (1,2) else (3,4,5,6) if s in (3,4,5,6) else ()
        donors=[r for t in peers if t!=s for r in by_set[t]]
        if donors:
            for r in selected[:n_per_kind]:
                d=min(rng.sample(donors,min(16,len(donors))),key=lambda x:abs(x["word_count"]-r["word_count"]))
                output["train"].append({"positive_id":r["id"],"negative_id":d["id"],"negative_context_id":r["context_id"],"head":h,"kind":"wrong_prompt"})
    return output

def external_pairs(train,contexts,seed,n_per_prompt):
    rng=random.Random(seed);groups=defaultdict(list);options=defaultdict(list)
    for r in train:
        c=contexts[r["context_id"]];title=normalized_text(c["prompt_title"]);task=c["task"]
        if r["context_id"] not in options[task]:options[task].append(r["context_id"])
        if max(r["score_labels"].values())>=4:groups[(task,title)].append(r)
    result=[]
    for (task,title),group in sorted(groups.items()):
        rng.shuffle(group);different=[ctx for ctx in options[task] if normalized_text(contexts[ctx]["prompt_title"])!=title]
        if not different:continue
        for r in group[:n_per_prompt]:
            head="persuade" if "persuade" in r["score_labels"] else "asap2"
            if r["score_labels"][head]<4:continue
            result.append({"positive_id":r["id"],"negative_id":r["id"],"negative_context_id":rng.choice(different),"head":head,"kind":"wrong_prompt"})
    return result

def stats(rows):
    result={"essays":len(rows),"contexts":len({r["context_id"] for r in rows}),"head_labels":Counter(),
            "effectiveness":Counter(),"discourse_roles":Counter(),"traits":Counter(),"by_target_prompt":Counter(),
            "source_context_essays":0}
    for r in rows:
        result["head_labels"].update(r["score_labels"].keys())
        if r["essay_set"]:result["by_target_prompt"][str(r["essay_set"])]+=1
        for t,v in zip(TRAITS,r["traits"],strict=True):
            if v is not None:result["traits"][t]+=1
        for sp in r["spans"]:
            result["effectiveness"][EFFECTIVENESS[sp["effectiveness"]]]+=1;result["discourse_roles"][DISCOURSE_ROLES[sp["role"]]]+=1
    result["span_labels"]=sum(result["effectiveness"].values())
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asap2",type=Path,default=Path("data/external/ASAP_2_Final_github_train.csv"))
    p.add_argument("--persuade",type=Path,default=Path("data/external/persuade_corpus_2.0_train.csv"))
    p.add_argument("--asap1",type=Path,default=Path("data/raw/training_set_rel3.tsv"))
    p.add_argument("--splits",type=Path,default=Path("data/splits"))
    p.add_argument("--traits",type=Path,default=Path("data/external/asap-plus-plus"))
    p.add_argument("--contexts",type=Path,default=Path("data/external/asap-plus-plus/context/normalized"))
    p.add_argument("--length-pairs",type=Path,default=Path("reports/han-optimization-v1/length_matched_pairs.csv"))
    p.add_argument("--out",type=Path,default=Path("data/processed/contextual-v1"))
    p.add_argument("--report",type=Path,default=Path("reports/contextual-preparation-v1/summary.json"))
    p.add_argument("--seed",type=int,default=42);p.add_argument("--external-val-fraction",type=float,default=.10)
    p.add_argument("--target-negatives-per-kind",type=int,default=192)
    p.add_argument("--external-negatives-per-prompt",type=int,default=96)
    args=p.parse_args()
    if args.out.exists() or args.report.exists():raise FileExistsError("Choose a new prepared output/report path")
    csv.field_size_limit(max(csv.field_size_limit(),20_000_000))
    hashes={"asap2":sha256_file(args.asap2),"persuade":sha256_file(args.persuade),"asap1":sha256_file(args.asap1)}
    if hashes["asap2"]!=ASAP2_SHA or hashes["persuade"]!=PERSUADE_SHA:
        raise ValueError("Training corpus hashes differ from the verified author release copies")
    print("External training file checksums verified",flush=True)
    contexts={}
    persuade,source_registry,p_audit,alignment=read_persuade(args.persuade,contexts)
    print("Passages aligned:",p_audit,alignment,flush=True)
    external,a_audit=merge_asap2(args.asap2,persuade,source_registry,contexts)
    print("External corpus merge:",a_audit,flush=True)
    external,d_audit=group_and_filter(external,args.asap1)
    train,val=split_groups(external,contexts,args.seed,args.external_val_fraction)
    target,t_audit=read_target(args,contexts)
    t_pairs=target_pairs(target,args.length_pairs,args.seed,args.target_negatives_per_kind)
    e_pairs=external_pairs(train,contexts,args.seed,args.external_negatives_per_prompt)
    length_stats=fit_length_stats(train+target["train"])
    files={"external_train.jsonl":train,"external_validation.jsonl":val,
           "target_train.jsonl":target["train"],"target_validation.jsonl":target["validation"],
           "external_pairs_train.jsonl":e_pairs,"target_pairs_train.jsonl":t_pairs["train"],
           "target_pairs_validation.jsonl":t_pairs["validation"]}
    summary={}
    for k,rows in (("external_train",train),("external_validation",val),("target_train",target["train"]),("target_validation",target["validation"])):
        summary[k]=stats(rows);summary[k]["source_context_essays"]=sum(bool(contexts[r["context_id"]]["source_text"]) for r in rows)
    for k,rows in (("external_train",train),("external_validation",val),("target_train",target["train"]),("target_validation",target["validation"])):
        summary[k]["source_reference_essays"]=sum(bool(contexts[r["context_id"]]["source_reference"]) for r in rows)
    summary["pair_counts"]={k:dict(Counter(r["kind"] for r in rows)) for k,rows in files.items() if "_pairs_" in k}
    print("Prepared split counts:",{k:(v["essays"],v.get("span_labels")) for k,v in summary.items() if k!="pair_counts"},flush=True)
    args.out.mkdir(parents=True)
    file_meta={}
    for name,rows in files.items():
        path=args.out/name;write_jsonl(path,rows);file_meta[name]={"rows":len(rows),"bytes":path.stat().st_size,"sha256":sha256_file(path)}
    for name,obj in (("contexts.json",contexts),("length_stats.json",length_stats)):
        path=args.out/name;write_json(path,obj);file_meta[name]={"bytes":path.stat().st_size,"sha256":sha256_file(path)}
    manifest={"schema_version":VERSION,"seed":args.seed,"external_validation_fraction":args.external_val_fraction,
              "source_hashes":hashes,"sources":{"asap2":ASAP2_URL,"persuade":PERSUADE_URL,"asappp":ASAPPP_URL},
              "persuade_audit":p_audit,"alignment":alignment,"merge_audit":a_audit,"duplicate_audit":d_audit,
              "target_trait_audit":t_audit,"original_split_hashes":{str(s):sha256_file(args.splits/f"set-{s}-v1.json") for s in SCORE_RANGES},
              "length_pair_file_sha256":sha256_file(args.length_pairs),"normalized_context_provenance_sha256":sha256_file(args.contexts/"provenance.json"),
              "summary":summary,"files":file_meta,
              "policies":{"external_split":"stratified essay groups; no writer IDs available; only author training CSVs",
                          "overlap":"one canonical matched essay, separate known corpus labels; no demographic columns",
                          "target_split":"frozen original IDs; no holdout examples or grades exported",
                          "span_labels":"verified exact/whitespace-equivalent character offsets; uncertain labels excluded",
                          "synthetic_rank":"train-only weak supervision, no invented holistic scores; human validation pairs used for metrics only",
                          "source_context":"original sets 3-6 have full reading passages; external source fields are references only",
                          "all_training":"not executed by preparation"}}
    write_json(args.out/"manifest.json",manifest)
    validation=PreparedBundle(args.out).validate()
    args.report.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.report,{"status":"PASS","prepared_path":str(args.out),"manifest_sha256":sha256_file(args.out/"manifest.json"),
                            "verification":validation,**manifest})
    print("PREPARATION PASS. Prepared data only; no model training.",flush=True)

if __name__=="__main__":main()
