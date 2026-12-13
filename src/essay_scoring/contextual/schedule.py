"""Reproducible task mixing and rotating coverage without loading held-out data."""
from collections import Counter
from dataclasses import dataclass
import math
import random

@dataclass
class TaskBatch:
    task: str
    items: list

class TrainingData:
    """The only examples reachable by the runner come from PreparedBundle."""
    def __init__(self,bundle):
        self.external_train=bundle.rows("external","train")
        self.external_validation=bundle.rows("external","validation")
        self.target_train=bundle.rows("target","train")
        self.target_validation=bundle.rows("target","validation")
        self.external_pairs=bundle.pairs("external","train")
        self.target_pairs=bundle.pairs("target","train")
        self.validation_pairs=bundle.pairs("target","validation")
        self.external_index={r["id"]:r for r in self.external_train}
        self.target_index={r["id"]:r for r in self.target_train}
        self.train_spans=[(r,s) for r in self.external_train for s in r["spans"]]
        self.validation_spans=[(r,s) for r in self.external_validation for s in r["spans"]]

def rotate(pool,cap,epoch,seed):
    """Each consecutive slice of the same shuffled cycle is visited before repeating."""
    order=list(range(len(pool)))
    random.Random(seed).shuffle(order)
    if cap>0 and cap<len(order):
        start=(epoch*cap)%len(order)
        order=(order+order)[start:start+cap]
    random.Random(seed+1000003*(epoch+1)).shuffle(order)
    return [pool[i] for i in order]

def make_schedule(data,settings,stage,epoch,seed):
    tasks=[]
    def add(name,pool,batch_size,cap,salt):
        if not pool:return
        chosen=rotate(pool,cap,epoch,seed+salt)
        tasks.extend(TaskBatch(name,chosen[i:i+batch_size]) for i in range(0,len(chosen),batch_size))
    if stage=="pretrain":
        add("external_documents",data.external_train,settings["doc_batch"],0,11)
        add("external_spans",data.train_spans,settings["span_batch"],settings["span_per_epoch"],13)
        add("external_pairs",data.external_pairs,settings["pair_batch"],settings["pairs_per_epoch"],17)
    elif stage=="finetune":
        add("target_documents",data.target_train,settings["doc_batch"],0,23)
        add("target_pairs",data.target_pairs,settings["pair_batch"],settings["pairs_per_epoch"],29)
        if settings["target_span_replay"]:
            add("replay_spans",data.train_spans,settings["span_batch"],settings["target_span_replay"],31)
        if settings["target_doc_replay"]:
            add("replay_documents",data.external_train,settings["doc_batch"],settings["target_doc_replay"],37)
    else:raise ValueError("Unknown training stage")
    random.Random(seed+1009*(epoch+1)+(0 if stage=="pretrain" else 59)).shuffle(tasks)
    if not tasks:raise ValueError("Empty training schedule")
    return tasks

def describe_schedule(data,settings,stage,seed):
    # Pool sizes and batch counts are constant across epochs.
    batches=make_schedule(data,settings,stage,0,seed)
    per_task={}
    for b in batches:
        m=per_task.setdefault(b.task,{"examples":0,"batches":0})
        m["examples"]+=len(b.items);m["batches"]+=1
    steps=math.ceil(len(batches)/settings["accum"])
    epochs=settings[stage+"_epochs"]
    return {"epochs":epochs,"batches_per_epoch":len(batches),
            "optimizer_steps_per_epoch":steps,"planned_optimizer_steps":steps*epochs,"tasks":per_task}

def validation_span_sample(data,limit,seed):
    if not limit or limit>=len(data.validation_spans):return data.validation_spans
    # Use one fixed, train-independent stratified validation sample across epochs.
    labels={}
    for item in data.validation_spans:labels.setdefault(item[1]["effectiveness"],[]).append(item)
    total=len(data.validation_spans);rng=random.Random(seed+903)
    exact={k:limit*len(v)/total for k,v in labels.items()}
    counts={k:int(x) for k,x in exact.items()}
    for k in sorted(counts,key=lambda k:exact[k]-counts[k],reverse=True)[:limit-sum(counts.values())]:counts[k]+=1
    refs=[]
    for k,v in sorted(labels.items()):refs.extend(rng.sample(v,counts[k]))
    return refs
