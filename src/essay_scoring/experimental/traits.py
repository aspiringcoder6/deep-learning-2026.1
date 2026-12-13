"""Join legitimate auxiliary essay-trait targets to frozen ASAP train/validation IDs."""
from dataclasses import dataclass
import csv
import hashlib
import io
import json
from pathlib import Path

from essay_scoring.data import Essay, SCORE_RANGES, load_training_split

TRAITS = (
    "content", "organization", "word_choice", "sentence_fluency", "conventions",
    "prompt_adherence", "language", "narrativity", "style", "voice",
)
SET_TRAITS = {
    1: TRAITS[:5], 2: TRAITS[:5],
    3: ("content", "prompt_adherence", "language", "narrativity"),
    4: ("content", "prompt_adherence", "language", "narrativity"),
    5: ("content", "prompt_adherence", "language", "narrativity"),
    6: ("content", "prompt_adherence", "language", "narrativity"),
    7: ("content", "organization", "style", "conventions"),
    8: ("content", "organization", "voice", "word_choice", "sentence_fluency", "conventions"),
}
TRAIT_BOUNDS = {
    1:(1,6), 2:(1,6), 3:(0,3), 4:(0,3), 5:(0,4), 6:(0,4),
    # Sets 7 and 8 use mean of rater1 and rater2 on per-rater scales,
    # not adjudicated trait scores or a sum of traits as the holistic target.
    7:(0,3), 8:(1,6),
}
ASAPPP_BLOB_SHA = (
    "6598027d3ee214e8db8d418b426aa373ae158a71",
    "44d39b971fcb57accc9be436a06938ba0385e7d2",
    "661af051eefbff4d7bc94cc38bd3608d4334d2e9",
    "026f9a934a375d243d3b68f209faa850ab6b3c0a",
    "8f199a539faeca1f84b4a0cb377a79aef5fd8832",
    "3b8f385864f77364c2fe4fae1d2200bd056e53a9",
)
ASAPPP_COLUMNS = {
    "Content":"content", "Organization":"organization", "Word Choice":"word_choice",
    "Sentence Fluency":"sentence_fluency", "Conventions":"conventions",
    "Prompt Adherence":"prompt_adherence", "Language":"language", "Narrativity":"narrativity",
}

@dataclass(frozen=True)
class TraitEssay:
    essay_set: int
    essay: Essay
    traits: tuple[float | None, ...]

    @property
    def normalized_score(self):
        lo,hi=SCORE_RANGES[self.essay_set]
        return (self.essay.score-lo)/(hi-lo)

def _norm(value, bounds):
    lo,hi=bounds
    if not lo<=value<=hi:
        raise ValueError(f"Auxiliary trait outside declared rubric: {value} not in {bounds}")
    return (value-lo)/(hi-lo)

def _asappp_labels(directory, essay_set, allowed):
    path=directory/f"Prompt-{essay_set}.csv"
    raw=path.read_bytes()
    blob=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if blob!=ASAPPP_BLOB_SHA[essay_set-1]:
        raise ValueError(f"ASAP++ author blob mismatch: {path}")
    rows=csv.DictReader(io.StringIO(raw.decode("utf-8-sig"),newline=""))
    fields=rows.fieldnames
    if not fields or set(ASAPPP_COLUMNS.get(x) for x in fields[1:])!=set(SET_TRAITS[essay_set]):
        raise ValueError(f"Unexpected columns in {path}")
    by_id={}
    conflicts=set()
    for row in rows:
        eid=int(row[fields[0]])
        # Do not read or validate auxiliary values for held-out IDs.
        if eid not in allowed:continue
        current={ASAPPP_COLUMNS[k]:_norm(float(row[k]),TRAIT_BOUNDS[essay_set]) for k in fields[1:] if row[k].strip()}
        if eid in by_id and current!=by_id[eid]:
            conflicts.add(eid)
        else:by_id[eid]=current
    for eid in conflicts:
        by_id.pop(eid,None)
    return by_id,{"file":path.name,"git_blob_sha":blob,"sha256":hashlib.sha256(raw).hexdigest(),
                  "unavailable_allowed_ids":len(allowed-set(by_id)),"conflicting_allowed_ids":len(conflicts)}

def _native_labels(path, allowed_by_set):
    raw=path.read_bytes()
    try:text=raw.decode("utf-8-sig")
    except UnicodeDecodeError:text=raw.decode("latin-1")
    result={7:{},8:{}}
    for row in csv.DictReader(io.StringIO(text,newline=""),delimiter="\t"):
        s=int(row["essay_set"])
        if s not in allowed_by_set:continue
        eid=int(row["essay_id"])
        if eid not in allowed_by_set[s]:continue
        labels={}
        for ix,trait in enumerate(SET_TRAITS[s],1):
            a,b=(row.get(f"rater{r}_trait{ix}","").strip() for r in (1,2))
            if a and b:
                av,bv=float(a),float(b)
                _norm(av,TRAIT_BOUNDS[s]);_norm(bv,TRAIT_BOUNDS[s])
                labels[trait]=_norm((av+bv)/2,TRAIT_BOUNDS[s])
        result[s][eid]=labels
    return result

def load_trait_splits(data_path: Path, split_dir: Path, trait_dir: Path):
    """Only train/validation text and labels are materialized; all 8 original manifests are checked."""
    splits={};allowed={};fingerprints=set()
    for s in SCORE_RANGES:
        split,fingerprint=load_training_split(data_path,split_dir/f"set-{s}-v1.json",s)
        fingerprints.add(fingerprint);splits[s]=split
        allowed[s]={e.essay_id for e in split["train"]+split["validation"]}
    if len(fingerprints)!=1:raise ValueError("Inconsistent dataset fingerprints")
    labels={};audit={}
    for s in range(1,7):
        labels[s],audit[s]=_asappp_labels(trait_dir,s,allowed[s])
    labels.update(_native_labels(data_path,{s:allowed[s] for s in (7,8)}))
    result={"train":[],"validation":[]}
    for s in SCORE_RANGES:
        if s not in audit:audit[s]={"source":"native original rater1/rater2 mean","unavailable_allowed_ids":len(allowed[s]-set(labels[s]))}
        for split in result:
            records=[TraitEssay(s,e,tuple(labels[s].get(e.essay_id,{}).get(t) for t in TRAITS)) for e in splits[s][split]]
            result[split].extend(records)
            audit[s][split+"_count"]=len(records)
            audit[s][split+"_has_traits"]=sum(any(t is not None for t in e.traits) for e in records)
    return result,{"dataset_sha256":next(iter(fingerprints)),"sets":audit,
                   "trait_order":TRAITS,"native_target_policy":"mean first two raters, native per-rater range; third retained in raw file only"}
