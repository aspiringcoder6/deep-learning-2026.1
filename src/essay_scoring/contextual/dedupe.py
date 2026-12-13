"""Group near-duplicate essays before splitting; exclude external target-text overlaps.

The target-data scan uses text fingerprints and hashed shingles only, including
the protected original holdout; it never reads/uses grades or exports test text.
Bottom-k LSH is a conservative near-duplicate heuristic, not exhaustive proof.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import csv
import hashlib
import heapq
import random
from pathlib import Path

from .schema import canonical_sha, lexical_sha, tokens

SHINGLE_SIZE=5
SKETCH_SIZE=32
MIN_SHARED=5
MAX_BUCKET=96
JACCARD_THRESHOLD=.90

def shingles(words):
    if len(words)<20:return set()
    return {int.from_bytes(hashlib.blake2b(" ".join(words[i:i+SHINGLE_SIZE]).encode(),digest_size=8).digest(),"big")
            for i in range(len(words)-SHINGLE_SIZE+1)}

def sketch(hashes):
    return heapq.nsmallest(SKETCH_SIZE,hashes)

def jaccard(a,b):
    n=len(a&b);d=len(a)+len(b)-n
    return n/d if d else 0.

class Union:
    def __init__(self,n):self.p=list(range(n))
    def find(self,i):
        while self.p[i]!=i:self.p[i]=self.p[self.p[i]];i=self.p[i]
        return i
    def merge(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.p[max(a,b)]=min(a,b)

def group_and_filter(records,target_tsv):
    csv.field_size_limit(max(csv.field_size_limit(),20_000_000))
    target_exact=set();target_lex=set();target_sets=[];target_lens=[];buckets={}
    def index(k,keys):
        for h in keys:
            arr=buckets.setdefault(h,[])
            # A common shingle cannot create an unbounded Cartesian product.
            if len(arr)<=MAX_BUCKET:arr.append(k)
    with Path(target_tsv).open(encoding="latin-1",newline="") as f:
        reader=csv.DictReader(f,delimiter="\t")
        for row in reader:
            # Deliberately do not access domain labels or any rater columns.
            text=row["essay"];w=tokens(text)
            target_exact.add(canonical_sha(text));target_lex.add(hashlib.sha256(" ".join(w).encode()).hexdigest())
            h=shingles(w);k=len(target_sets)
            target_sets.append(h);target_lens.append(len(w));index(-1-k,sketch(h))
    print(f"Contamination index: hash-only scan of {len(target_sets)} original ASAP essays",flush=True)
    union=Union(len(records));ext_lengths=[];ext_sketch=[];lex_groups={};exact_groups={}
    direct_excluded=set();near_excluded=set()
    for i,r in enumerate(records):
        text=r["text"];w=tokens(text);lx=hashlib.sha256(" ".join(w).encode()).hexdigest()
        fp=r["text_sha256"];ext_lengths.append(len(w))
        h=shingles(w);sk=sketch(h);ext_sketch.append(sk);index(i,sk)
        if fp in target_exact or lx in target_lex:direct_excluded.add(i)
        if lx in lex_groups:union.merge(i,lex_groups[lx])
        else:lex_groups[lx]=i
        if fp in exact_groups:union.merge(i,exact_groups[fp])
        else:exact_groups[fp]=i
        if (i+1)%5000==0:print(f"Near-duplicate signatures: {i+1}/{len(records)} external essays",flush=True)
    @lru_cache(maxsize=192)
    def ext_shingles(i):return shingles(tokens(records[i]["text"]))
    compared=0;near_external=0;near_target=0
    for i,sk in enumerate(ext_sketch):
        if not sk:continue
        hits=Counter()
        for h in sk:
            arr=buckets[h]
            if len(arr)>MAX_BUCKET:continue
            hits.update(k for k in arr if k<i and k!=i)
        a=None
        for k,n in hits.items():
            if n<MIN_SHARED:continue
            other_len=target_lens[-1-k] if k<0 else ext_lengths[k]
            if min(ext_lengths[i],other_len)/max(1,ext_lengths[i],other_len)<.80:continue
            if k>=0 and union.find(i)==union.find(k):continue
            if k<0 and i in direct_excluded:continue
            if a is None:a=ext_shingles(i)
            b=target_sets[-1-k] if k<0 else ext_shingles(k)
            compared+=1
            if jaccard(a,b)>=JACCARD_THRESHOLD:
                if k<0:near_excluded.add(i);near_target+=1
                else:union.merge(i,k);near_external+=1
    bad_roots={union.find(i) for i in direct_excluded|near_excluded}
    groups=defaultdict(list)
    for i,r in enumerate(records):
        if union.find(i) not in bad_roots:groups[union.find(i)].append(r)
    kept=[];size_hist=Counter()
    for group in groups.values():
        gid="external:"+hashlib.sha256("\n".join(sorted(r["id"] for r in group)).encode()).hexdigest()[:24]
        for r in group:r["group_id"]=gid;kept.append(r)
        size_hist[len(group)]+=1
    audit={"target_hash_only_rows":len(target_sets),"external_before":len(records),"external_after":len(kept),
           "direct_target_matches":len(direct_excluded),"near_target_matches":len(near_excluded-direct_excluded),
           "excluded_entire_groups":len(records)-len(kept),"verified_near_external_edges":near_external,
           "verified_near_target_edges":near_target,"candidate_jaccard_comparisons":compared,
           "group_size_histogram":dict(sorted(size_hist.items())),"group_count":len(groups),
           "policy":{"canonical_and_lexical_hash":True,"shingle_words":SHINGLE_SIZE,"bottom_k":SKETCH_SIZE,
                     "minimum_shared_sketch_hashes":MIN_SHARED,"max_bucket":MAX_BUCKET,
                     "jaccard_threshold":JACCARD_THRESHOLD,"near_duplicate_check_is_heuristic":True,
                     "holdout_text_used_only_for_hash_based_contamination_exclusion":True}}
    print("Duplicate/contamination audit:",audit,flush=True)
    return kept,audit

def split_groups(records,contexts,seed=42,fraction=.10):
    """Stratify essay groups by representative prompt and grade; retain group integrity."""
    if not 0<fraction<.5:raise ValueError("Validation fraction must be between 0 and .5")
    grouped=defaultdict(list)
    for row in records:grouped[row["group_id"]].append(row)
    strata=defaultdict(list)
    for gid,group in sorted(grouped.items()):
        representative=max(group,key=lambda r:(bool(r["spans"]),len(r["score_labels"]),r["id"]))
        ctx=contexts[representative["context_id"]]
        score=representative["score_labels"].get("persuade",representative["score_labels"].get("asap2"))
        strata[(ctx["prompt_title"],score)].append(gid)
    rng=random.Random(seed);val=set()
    for key,gids in sorted(strata.items()):
        rng.shuffle(gids)
        n=round(len(gids)*fraction)
        if len(gids)>=5:n=max(1,n)
        n=min(n,max(0,len(gids)-1))
        val.update(gids[:n])
    train=[];validation=[]
    for row in sorted(records,key=lambda r:r["id"]):
        (validation if row["group_id"] in val else train).append(row)
    if not train or not validation:raise ValueError("Empty external split")
    return train,validation
