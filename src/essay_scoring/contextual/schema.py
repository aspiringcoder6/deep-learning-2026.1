"""Versioned local dataset schema, label mappings and integrity checks."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from essay_scoring.data import SCORE_RANGES
from essay_scoring.experimental.traits import TRAITS

VERSION = 1
SCORE_HEADS = {"asap2": (1,6), "persuade": (1,6),
               **{f"asap1_{s}": bounds for s,bounds in SCORE_RANGES.items()}}
EFFECTIVENESS = ("Ineffective", "Adequate", "Effective")
DISCOURSE_ROLES = ("Lead", "Position", "Claim", "Evidence", "Counterclaim", "Rebuttal", "Concluding Statement")
WORD = re.compile(r"@\w+|[^\W_]+(?:['’][^\W_]+)*")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
FEATURE_DIM = 5

def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()

def normalized_text(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())

def canonical_sha(text):
    return hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest()

def tokens(text):
    return WORD.findall(unicodedata.normalize("NFKC",text).casefold())

def lexical_sha(text):
    return hashlib.sha256(" ".join(tokens(text)).encode("utf-8")).hexdigest()

def clean_context(text):
    """Normalize context only; NEVER rewrite the essay text used by span offsets."""
    text=unicodedata.normalize("NFKC",text).replace("\u200b","").replace("\ufeff","")
    pages=[]
    for page in text.split("\f"):
        paragraphs=re.split(r"\n\s*\n",page.strip())
        pages.append("\n\n".join(" ".join(p.split()) for p in paragraphs if p.strip()))
    return "\n\n".join(p for p in pages if p)

def raw_features(text):
    w=tokens(text);n=len(w);counts=Counter(w)
    sentences=[" ".join(tokens(s)) for s in SENTENCE_BREAK.split(text)]
    sentences=[s for s in sentences if s]
    repeats=(len(sentences)-len(set(sentences)))/max(1,len(sentences))
    values=[math.log1p(n),math.log1p(len(counts)),math.log1p(len(sentences)),
            repeats,max(counts.values(),default=0)/max(1,n)]
    return n,values

def fit_length_stats(records):
    """Train-only context statistics; fallback by target/external domain."""
    groups={}
    for row in records:
        for key in (row["context_id"],"target" if row["essay_set"] else "external"):
            acc=groups.setdefault(key,{"n":0,"sum":[0.]*FEATURE_DIM,"ss":[0.]*FEATURE_DIM})
            acc["n"]+=1
            for j,value in enumerate(row["length_features"]):
                acc["sum"][j]+=value;acc["ss"][j]+=value*value
    result={}
    for key,g in groups.items():
        n=g["n"];mean=[s/n for s in g["sum"]]
        std=[max(.01,math.sqrt(max(0.,q/n-m*m))) for q,m in zip(g["ss"],mean,strict=True)]
        result[key]={"mean":mean,"std":std,"n":n}
    return result

def scaled_features(record,stats):
    key=record["context_id"]
    group=stats.get(key,stats.get("target" if record["essay_set"] else "external"))
    if group is None:raise ValueError("No training length statistics for this domain")
    return [max(-3.,min(3.,(v-m)/sd)) for v,m,sd in
            zip(record["length_features"],group["mean"],group["std"],strict=True)]

def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line_no,line in enumerate(f,1):
            try:yield json.loads(line)
            except json.JSONDecodeError as error:raise ValueError(f"Invalid JSONL: {path}:{line_no}") from error

def write_jsonl(path,rows):
    with Path(path).open("x",encoding="utf-8",newline="\n") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")

def write_json(path,obj):
    with Path(path).open("x",encoding="utf-8",newline="\n") as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")

class PreparedBundle:
    """Self-contained local training inputs. Original held-out test is absent."""
    FILES=("external_train.jsonl","external_validation.jsonl","target_train.jsonl","target_validation.jsonl",
           "external_pairs_train.jsonl","target_pairs_train.jsonl","target_pairs_validation.jsonl","contexts.json","length_stats.json")
    def __init__(self,root,verify=True):
        self.root=Path(root)
        self.manifest=json.loads((self.root/"manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema_version")!=VERSION:raise ValueError("Unknown prepared data schema")
        if set(self.manifest["files"])!=set(self.FILES):raise ValueError("Unexpected prepared file registry")
        if verify:
            for name in self.FILES:
                meta=self.manifest["files"][name];path=self.root/name
                if not path.is_file() or path.stat().st_size!=meta["bytes"] or sha256_file(path)!=meta["sha256"]:
                    raise ValueError(f"Prepared data checksum mismatch: {name}")
        self.contexts=json.loads((self.root/"contexts.json").read_text(encoding="utf-8"))
        self.length_stats=json.loads((self.root/"length_stats.json").read_text(encoding="utf-8"))
        self.manifest_sha256=sha256_file(self.root/"manifest.json")
        self._rows={}
    def rows(self,domain,split):
        if domain not in ("external","target") or split not in ("train","validation"):raise ValueError("Only prepared train/validation are supported")
        key=f"{domain}_{split}.jsonl"
        if key not in self._rows:self._rows[key]=list(read_jsonl(self.root/key))
        return self._rows[key]
    def pairs(self,domain,split="train"):
        if domain not in ("external","target") or split not in ("train","validation") or (domain=="external" and split!="train"):
            raise ValueError("Unsupported pair split")
        key=f"{domain}_pairs_{split}.jsonl"
        if key not in self._rows:self._rows[key]=list(read_jsonl(self.root/key))
        return self._rows[key]

    def validate(self,strict_text_hashes=True):
        all_ids=set();groups={};counts={}
        for domain in ("external","target"):
            for split in ("train","validation"):
                rows=self.rows(domain,split);ids=set();f=f"{domain}_{split}"
                counts[f]={"essays":len(rows),"spans":0,"head_labels":Counter(),"trait_labels":0,"source_context_essays":0,"source_reference_essays":0}
                for r in rows:
                    if r["id"] in all_ids:raise ValueError(f"Duplicate essay ID: {r['id']}")
                    all_ids.add(r["id"]);ids.add(r["id"])
                    c=self.contexts[r["context_id"]];group=r["group_id"]
                    prev=groups.setdefault((domain,group),split)
                    if prev!=split:raise ValueError("Duplicate group crossed split boundary")
                    if not isinstance(r["text"],str) or not r["text"].strip():raise ValueError("Empty essay")
                    if strict_text_hashes and canonical_sha(r["text"])!=r["text_sha256"]:raise ValueError("Essay fingerprint mismatch")
                    if domain=="target" and r["essay_set"] not in SCORE_RANGES:raise ValueError("Target prompt out of range")
                    if domain=="external" and r["essay_set"]!=0:raise ValueError("External essay has target prompt")
                    if domain=="target" and set(r["score_labels"])!={f"asap1_{r['essay_set']}"}:raise ValueError("Target rubric mislabel")
                    if domain=="external" and not set(r["score_labels"]).issubset({"asap2","persuade"}):raise ValueError("External label head misassigned")
                    if not r["score_labels"]:raise ValueError("Missing holistic label")
                    for head,value in r["score_labels"].items():
                        lo,hi=SCORE_HEADS[head]
                        if type(value) is not int or not lo<=value<=hi:raise ValueError("Score outside rubric")
                        counts[f]["head_labels"][head]+=1
                    if len(r["traits"])!=len(TRAITS) or any(v is not None and (not math.isfinite(v) or not 0<=v<=1) for v in r["traits"]):
                        raise ValueError("Invalid masked trait targets")
                    counts[f]["trait_labels"]+=sum(v is not None for v in r["traits"])
                    if c.get("source_kind") not in ("full_passage","reference_only","none"):
                        raise ValueError("Context must explicitly declare source coverage")
                    if bool(c["source_text"])!=(c["source_kind"]=="full_passage") or bool(c["source_reference"])!=(c["source_kind"]=="reference_only"):
                        raise ValueError("Inconsistent source coverage")
                    counts[f]["source_context_essays"]+=bool(c["source_text"])
                    counts[f]["source_reference_essays"]+=bool(c["source_reference"])
                    seen=set()
                    for sp in r["spans"]:
                        a,b=sp["start"],sp["end"]
                        if (a,b) in seen or not 0<=a<b<=len(r["text"]):raise ValueError("Invalid or duplicate span")
                        seen.add((a,b))
                        if sp["role"] not in range(len(DISCOURSE_ROLES)) or sp["effectiveness"] not in range(len(EFFECTIVENESS)):
                            raise ValueError("Invalid discourse label")
                        if strict_text_hashes and hashlib.sha256(r["text"][a:b].encode()).hexdigest()!=sp["span_sha256"]:
                            raise ValueError("Passage offsets/text drift")
                        counts[f]["spans"]+=1
                if len(rows)!=self.manifest["files"][f+".jsonl"]["rows"]:raise ValueError("Prepared row count differs")
                if not ids:raise ValueError("Empty prepared split")
                counts[f]["head_labels"]=dict(counts[f]["head_labels"])
            for split in (("train",) if domain=="external" else ("train","validation")):
                index={r["id"]:r for r in self.rows(domain,split)}
                pairs=self.pairs(domain,split)
                for p in pairs:
                    if p["positive_id"] not in index:raise ValueError("Pair parent outside its split")
                    if p.get("negative_id") and p["negative_id"] not in index:raise ValueError("Pair donor outside its split")
                    if not p.get("negative_id") and not p.get("negative_text"):raise ValueError("Missing variant text")
                    if p["negative_context_id"] not in self.contexts:raise ValueError("Pair missing context")
                    if p["head"] not in index[p["positive_id"]]["score_labels"]:raise ValueError("Rank head mismatched")
                    if p["kind"]=="human_length_rank":
                        if not p.get("negative_id") or p["head"] not in index[p["negative_id"]]["score_labels"]:raise ValueError("Missing human comparison")
                        if index[p["positive_id"]]["score_labels"][p["head"]] <= index[p["negative_id"]]["score_labels"][p["head"]]:
                            raise ValueError("Incorrect human rank")
                key=f"{domain}_pairs_{split}.jsonl"
                if len(pairs)!=self.manifest["files"][key]["rows"]:raise ValueError("Pair row count differs")
                counts[key]=len(pairs)
        return counts
