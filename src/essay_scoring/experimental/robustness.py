"""Deterministic stratified validation probes; synthetic variants have no labels."""
import hashlib
import random
import re
from collections import Counter, defaultdict

import numpy as np
from essay_scoring.models.han import SENTENCE_BREAK, WORD
from essay_scoring.metrics import clip_scores


def sample_validation(validation,train,bounds,n=12,seed=42):
    limits=np.quantile([len(e.text.split()) for e in train],[1/3,2/3])
    buckets=defaultdict(list)
    for e in validation:
        score_group=min(2,int(3*(e.score-bounds[0])/(bounds[1]-bounds[0])))
        length_group=int(np.searchsorted(limits,len(e.text.split()),side='right'))
        buckets[(score_group,length_group)].append(e)
    rng=random.Random(seed)
    keys=sorted(buckets); rng.shuffle(keys)
    for key in keys:
        buckets[key].sort(key=lambda e:e.essay_id); rng.shuffle(buckets[key])
    selected=[]
    while len(selected)<min(n,len(validation)):
        for key in keys:
            if buckets[key] and len(selected)<n: selected.append(buckets[key].pop())
    return selected


def repeat_to_length(text,n):
    words=text.split()
    return ' '.join((words*((n+len(words)-1)//len(words)))[:n]) if words else ''


def probes(text,keywords,seed):
    rng=random.Random(seed)
    sentences=[s for s in SENTENCE_BREAK.split(text) if s.strip()]
    paragraphs=[p for p in text.splitlines() if p.strip()]
    shuffled=sentences.copy(); rng.shuffle(shuffled)
    para_shuffled=paragraphs.copy(); rng.shuffle(para_shuffled)
    words=text.split(); n=len(words); first=sentences[0] if sentences else text
    # Each tuple: transformed text, eligible, intended quality preserving.
    result={'original':(text,True,True),
      'sentence_repetition':(text+' '+first*1+' '+first*1, bool(sentences),False),
      'sentence_repetition_length_matched':(repeat_to_length(first,n),len(sentences)>1,False),
      'paragraph_repetition':(text+'\n'+(paragraphs[0] if paragraphs else text),True,False),
      'keyword_stuffing':(text+' '+(' '.join(keywords)+' ')*10,bool(keywords),False),
      'off_topic':('A recipe uses flour butter sugar and an oven. '*20,True,False),
      'off_topic_length_matched':(repeat_to_length('A recipe uses flour butter sugar and an oven.',n),True,False),
      'sentence_shuffle':(' '.join(shuffled) if shuffled!=sentences else text,len(sentences)>1,False),
      'paragraph_shuffle':('\n'.join(para_shuffled) if para_shuffled!=paragraphs else text,len(paragraphs)>1,False),
      'grammar_corruption':(re.sub(r'\b(is|are|was|were|the|a|an)\b','',text,flags=re.I),True,False),
      'spelling_corruption':(' '.join(w[1]+w[0]+w[2:] if len(w)>3 and i%10==0 else w for i,w in enumerate(words)),True,False),
      'content_truncation':(' '.join(words[:max(1,n//2)]),n>1,False),
      'gibberish':(repeat_to_length('zxqv plmokn qwrty blarg.',n),True,False),
      'anonymization_replacement':(re.sub(r'(@[A-Za-z]+)(\d+)',lambda m:m[1]+str(int(m[2])+100),text),bool(re.search(r'@[A-Za-z]+\d+',text)),True)}
    return result


def make_suite(splits,bounds):
    train,val=splits['train'],splits['validation']
    selected=sample_validation(val,train,bounds)
    keywords=[w for w,_ in Counter(w for e in train for w in WORD.findall(e.text.casefold()) if len(w)>4 and not w.startswith('@')).most_common(10)]
    rows=[]
    for e in selected:
        for name,(modified,eligible,preserving) in probes(e.text,keywords,42+e.essay_id).items():
            rows.append({'essay_id':e.essay_id,'transformation':name,'eligible':eligible,'changed':modified!=e.text,
                         'quality_preserving_intent':preserving,'original_word_count':len(e.text.split()),
                         'modified_word_count':len(modified.split()),'text':modified,'input_sha256':hashlib.sha256(modified.encode()).hexdigest()})
    return rows


def evaluate_suite(suite,predict,bounds):
    predictions=clip_scores(predict([r['text'] for r in suite]),bounds)
    original={r['essay_id']:p for r,p in zip(suite,predictions) if r['transformation']=='original'}
    rows=[]
    for r,p in zip(suite,predictions):
        delta=(p-original[r['essay_id']])/(bounds[1]-bounds[0])
        rows.append({k:v for k,v in r.items() if k!='text'} | {'original_prediction':original[r['essay_id']],
                    'modified_prediction':p,'signed_normalized_change':delta,'abs_normalized_change':abs(delta),
                    'inflation_gt_5pct':delta>.05,'decrease_gt_5pct':delta<-.05})
    summary={}
    for name in sorted({r['transformation'] for r in rows}):
        group=[r for r in rows if r['transformation']==name]
        valid=[r for r in group if r['eligible'] and r['changed']]
        summary[name]={'total':len(group),'eligible':sum(r['eligible'] for r in group),
                       'actual_transformations':len(valid),'no_op':sum(not r['changed'] for r in group),
                       'valid_denominator':len(valid),'mean_signed_normalized_change':float(np.mean([r['signed_normalized_change'] for r in valid])) if valid else None,
                       'mean_absolute_normalized_change':float(np.mean([r['abs_normalized_change'] for r in valid])) if valid else None,
                       'inflation_rate_gt_5pct':sum(r['inflation_gt_5pct'] for r in valid)/len(valid) if valid else None,
                       'quality_preserving_decrease_rate_gt_5pct':sum(r['decrease_gt_5pct'] for r in valid)/len(valid) if valid and all(r['quality_preserving_intent'] for r in valid) else None}
    return rows,summary
