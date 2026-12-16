"""Prompt, rubric, and source-conditioned contextual-encoder inputs.

Exact essay and discourse offsets are preserved. The source retriever only uses
reading passages supplied with assignments; it never retrieves student answers.
"""
from collections import Counter
from dataclasses import asdict, dataclass
import math
import re

import torch

from .schema import tokens, raw_features, scaled_features, SENTENCE_BREAK, TRAITS

TASK_IDS={"independent":0,"source":1,"narrative":2}
STOP=set("a an the is it its are be was were to of in that this for on and or by at as from with which who what when how you your their they them his her he she have has had would should can could write response essay explain describe include using specific support answer".split())

@dataclass(frozen=True)
class InputConfig:
    max_sequence: int=320
    essay_tokens: int=144
    overlap: int=32
    max_chunks: int=32
    source_tokens: int=72
    source_overlap: int=16
    source_top_k: int=2
    neighbor_words: int=18
    def __post_init__(self):
        if self.max_sequence<128 or not 24<=self.essay_tokens<=self.max_sequence-64:
            raise ValueError("Sequence/chunk budget leaves insufficient space for the assignment.")
        if not 0<=self.overlap<self.essay_tokens or self.max_chunks<2:
            raise ValueError("Invalid essay overlap/window limit")
        if not 0<=self.source_overlap<self.source_tokens or self.source_top_k<1:
            raise ValueError("Invalid source retrieval window")

def text_windows(tokenizer,text,budget,overlap,cap=None):
    """Offsets from FAST subword tokenizer; include first and last if capped."""
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,return_attention_mask=False,truncation=False,verbose=False)
    offsets=encoded["offset_mapping"]
    n=len(offsets)
    if not n:
        return [{"start":0,"end":len(text),"text":text or "[UNK]","token_start":0,"token_end":0}],1.,False
    windows=[];start=0
    while start<n:
        end=min(n,start+budget)
        locations=[(a,b) for a,b in offsets[start:end] if b>a]
        if locations:
            a,b=locations[0][0],locations[-1][1]
            windows.append({"start":a,"end":b,"text":text[a:b],"token_start":start,"token_end":end})
        if end==n:break
        start=end-overlap
    trunc=bool(cap and len(windows)>cap)
    if trunc:
        selected=sorted({round(i*(len(windows)-1)/(cap-1)) for i in range(cap)})
        windows=[windows[i] for i in selected]
    merged=[];covered=0
    for w in windows:
        a,b=w["token_start"],w["token_end"]
        if not merged or a>merged[-1][1]:merged.append([a,b])
        else:merged[-1][1]=max(merged[-1][1],b)
    covered=sum(b-a for a,b in merged)
    return windows or [{"start":0,"end":len(text),"text":text,"token_start":0,"token_end":n}],min(1.,covered/max(1,n)),trunc

def input_spans(text,granularity="sentence"):
    """Sentence/paragraph offsets into the exact original, including CRLF files."""
    if granularity not in ("sentence","paragraph"):raise ValueError("Unknown span granularity")
    boundaries=SENTENCE_BREAK if granularity=="sentence" else re.compile(r"\r?\n[^\S\n]*\r?\n+")
    pieces=[];last=0
    def add(a,b):
        while a<b and text[a].isspace():a+=1
        while b>a and text[b-1].isspace():b-=1
        if a<b:pieces.append((a,b))
    for m in boundaries.finditer(text):
        add(last,m.start());last=m.end()
    add(last,len(text))
    return pieces

class SourceRetriever:
    """Small deterministic, prompt-aware BM25-like retriever, with exact source offsets."""
    def __init__(self,tokenizer,context,cfg,*,windows=None,prompt_weight=.5):
        self.windows=[];self.counts=[];self.df=Counter()
        if context["source_text"]:
            if windows is None:
                windows,_,_=text_windows(tokenizer,context["source_text"],cfg.source_tokens,cfg.source_overlap)
            self.windows=windows
            for w in self.windows:
                c=Counter(x for x in tokens(w["text"]) if x not in STOP)
                self.counts.append(c);self.df.update(c.keys())
        self.avg=sum(sum(c.values()) for c in self.counts)/max(1,len(self.counts))
        self.prompt=set(tokens(context["prompt"]))-STOP
        self.prompt_weight=prompt_weight
    def retrieve(self,text,k):
        if not self.windows:return []
        query=Counter({w:2. for w in set(tokens(text))-STOP})
        if self.prompt_weight:
            for w in self.prompt:query[w]+=self.prompt_weight
        scores=[]
        for i,c in enumerate(self.counts):
            size=sum(c.values());score=0.
            for w,q in query.items():
                tf=c.get(w,0)
                if tf:
                    idf=math.log(1+(len(self.counts)-self.df[w]+.5)/(self.df[w]+.5))
                    score+=q*idf*tf*2.2/(tf+1.2*(.25+.75*size/max(1,self.avg)))
            scores.append((score,i))
        selected=sorted(scores,key=lambda x:(-x[0],x[1]))[:k]
        return [{"start":self.windows[i]["start"],"end":self.windows[i]["end"],"text":self.windows[i]["text"],
                 "retrieval_score":float(score)} for score,i in selected]

class WindowBuilder:
    def __init__(self,tokenizer,contexts,cfg):
        if not tokenizer.is_fast:raise ValueError("A Hugging Face FAST tokenizer with sequence offsets is required.")
        self.tokenizer=tokenizer;self.contexts=contexts;self.cfg=cfg
        self.retrievers={}
        self.special=tokenizer.num_special_tokens_to_add(pair=True)
        self.context_limit=cfg.max_sequence-cfg.essay_tokens-self.special-6
        if self.context_limit<36:raise ValueError("Context token budget too small")

    def _clip(self,text,budget,tail=False):
        if budget<=0:return ""
        ids=self.tokenizer.encode(text,add_special_tokens=False,truncation=False,verbose=False)
        if len(ids)<=budget:return text
        if tail and budget>=12:
            h=budget//2
            return self.tokenizer.decode(ids[:h],skip_special_tokens=True)+" ... "+self.tokenizer.decode(ids[-(budget-h-3):],skip_special_tokens=True)
        return self.tokenizer.decode(ids[:budget],skip_special_tokens=True)

    def _context(self,ctx,chunk,neighbor=None):
        budget=self.context_limit
        retrieved=[]
        if ctx["source_text"]:
            retriever=self.retrievers.get(ctx["id"])
            if retriever is None:
                retriever=SourceRetriever(self.tokenizer,ctx,self.cfg);self.retrievers[ctx["id"]]=retriever
            retrieved=retriever.retrieve(chunk,self.cfg.source_top_k)
        if retrieved:
            task_budget=max(24,int(budget*.38));rule_budget=max(12,int(budget*.17))
            neighbor_budget=min(16,budget//8) if neighbor else 0
            source_budget=max(12,budget-task_budget-rule_budget-neighbor_budget-14)
            text="Assignment: "+self._clip(ctx["prompt"],task_budget,tail=True)
            if neighbor:text+="\nNearby writing: "+self._clip(neighbor,neighbor_budget)
            text+="\nCriteria: "+self._clip(ctx["rubric"],rule_budget)
            # Divide evidence budget so a second retrieved candidate is not
            # silently discarded by concatenation and prefix truncation.
            per=max(6,(source_budget-2*(len(retrieved)-1))//len(retrieved))
            query=set(tokens(chunk))-STOP
            excerpts=[]
            for candidate in retrieved:
                subwindows,_,_=text_windows(self.tokenizer,candidate["text"],per,max(0,per//3))
                best=max(subwindows,key=lambda w:len(query.intersection(tokens(w["text"]))))
                excerpts.append(best["text"])
            text+="\nReading evidence: "+" | ".join(excerpts)
        else:
            rule_budget=min(32,max(12,int(budget*.24)))
            neighbor_budget=min(28,budget//5) if neighbor else 0
            reference=ctx.get("source_reference","")
            ref_budget=min(24,budget//5) if reference else 0
            task_budget=max(24,budget-rule_budget-neighbor_budget-ref_budget-14)
            text="Assignment: "+self._clip(ctx["prompt"],task_budget,tail=True)
            if reference:text+="\nAssigned reading (title only): "+self._clip(reference,ref_budget)
            if neighbor:text+="\nNearby writing: "+self._clip(neighbor,neighbor_budget)
            text+="\nCriteria: "+self._clip(ctx["rubric"],rule_budget)
        # For rare tokenization differences, only the context may be truncated.
        # The pair encoder keeps the essay/span window intact.
        return text,retrieved

    def windows(self,record,span=None):
        ctx=self.contexts[record["context_id"]];whole=record["text"];offset_base=0;neighbor=None
        if span is None:text=whole
        else:
            a,b=span["start"],span["end"]
            if not 0<=a<b<=len(whole):raise ValueError("Invalid labeled span")
            text=whole[a:b];offset_base=a
            neighbor=" ".join(whole[:a].split()[-self.cfg.neighbor_words:])+ " [SPAN] "+" ".join(whole[b:].split()[:self.cfg.neighbor_words])
        windows,coverage,truncated=text_windows(self.tokenizer,text,self.cfg.essay_tokens,self.cfg.overlap,self.cfg.max_chunks)
        result=[]
        for w in windows:
            chunk=w["text"] or "[UNK]"
            context,retrieved=self._context(ctx,chunk,neighbor)
            pair=self.tokenizer(context,chunk,add_special_tokens=True,max_length=self.cfg.max_sequence,
                                truncation="only_first",return_attention_mask=True)
            seq=pair.sequence_ids()
            ids=pair["input_ids"]
            essay_mask=[1 if v==1 else 0 for v in seq]
            if len(ids)>self.cfg.max_sequence or len(essay_mask)!=len(ids) or not any(essay_mask):
                raise ValueError("Pair tokenizer failed to preserve an essay/span sequence.")
            result.append({"input_ids":ids,"token_type_ids":pair.get("token_type_ids",[0]*len(ids)),
                           "essay_mask":essay_mask,"start":offset_base+w["start"],"end":offset_base+w["end"],
                           "retrieved_source":retrieved})
        return result,{"token_coverage":coverage,"window_limit_applied":truncated,
                       "window_count":len(result),"source_conditioned":bool(ctx["source_text"])}

class ContextCollator:
    def __init__(self,tokenizer,contexts,length_stats,cfg):
        self.tokenizer=tokenizer;self.contexts=contexts;self.length_stats=length_stats
        self.builder=WindowBuilder(tokenizer,contexts,cfg)
    def _batch(self,items):
        # items: (essay record, optional exact target passage)
        encoded=[];owner=[];position=[];coverage=[];records=[];counts=[]
        for i,(r,sp) in enumerate(items):
            windows,info=self.builder.windows(r,sp)
            coverage.append(info);records.append(r);counts.append(len(windows))
            for pos,w in enumerate(windows):
                encoded.append(w);owner.append(i);position.append(pos)
        if not encoded:raise ValueError("Empty document/span batch")
        width=max(len(w["input_ids"]) for w in encoded)
        pad_id=self.tokenizer.pad_token_id
        if pad_id is None:raise ValueError("Tokenizer has no padding token")
        ids=torch.full((len(encoded),width),pad_id,dtype=torch.long)
        att=torch.zeros_like(ids);types=torch.zeros_like(ids);mask=torch.zeros_like(ids,dtype=torch.bool)
        for i,w in enumerate(encoded):
            l=len(w["input_ids"]);ids[i,:l]=torch.tensor(w["input_ids"]);att[i,:l]=1
            types[i,:l]=torch.tensor(w["token_type_ids"]);mask[i,:l]=torch.tensor(w["essay_mask"],dtype=torch.bool)
        features=torch.tensor([scaled_features(r,self.length_stats) for r in records],dtype=torch.float32)
        return {"input_ids":ids,"attention_mask":att,"token_type_ids":types,"essay_mask":mask,
                "owner":torch.tensor(owner,dtype=torch.long),"position":torch.tensor(position,dtype=torch.long),
                "counts":counts,"essay_sets":torch.tensor([r["essay_set"] for r in records],dtype=torch.long),
                "task_ids":torch.tensor([TASK_IDS[self.contexts[r["context_id"]]["task"]] for r in records],dtype=torch.long),
                "length_features":features,"records":records,"coverage":coverage,
                "window_meta":[{"start":w["start"],"end":w["end"],"retrieved_source":w["retrieved_source"]} for w in encoded]}
    def documents(self,records):
        return self._batch([(r,None) for r in records])
    def passages(self,records_and_spans):
        return self._batch(records_and_spans)
    def spans(self,records_and_spans):
        b=self.passages(records_and_spans)
        b["effectiveness"]=torch.tensor([sp["effectiveness"] for _,sp in records_and_spans],dtype=torch.long)
        b["roles"]=torch.tensor([sp["role"] for _,sp in records_and_spans],dtype=torch.long)
        return b
    def pairs(self,pairs,index):
        positives=[];negatives=[]
        for p in pairs:
            a=index[p["positive_id"]];positives.append(a)
            donor=index[p["negative_id"]] if p.get("negative_id") else None
            text=donor["text"] if donor is not None else p["negative_text"]
            # Compare the same grade head. A wrong-context or synthetic response
            # has no invented human score, even if it originated from a real essay.
            n,feat=raw_features(text)
            b={"id":"pair-negative:"+a["id"],"essay_set":a["essay_set"],"context_id":p["negative_context_id"],"text":text,
               "length_features":feat,"word_count":n,"score_labels":{},"traits":[None]*len(TRAITS),"spans":[]}
            negatives.append(b)
        batch=self.documents(positives+negatives);batch["pairs"]=pairs
        return batch
