"""Read-only validation diagnostics. Never train HAN or read test labels.
Run: .venv/bin/python scripts/research_diagnostics.py --out reports/research-v1
"""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import random
import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.neighbors import NearestNeighbors
from essay_scoring.data import SCORE_RANGES, load_training_split, canonical_text
from essay_scoring.metrics import clip_scores, round_scores, evaluate_scores
from essay_scoring.models.han import HANPredictor, _sentences, WORD, SENTENCE_BREAK, truncation_statistics
from essay_scoring.models.ridge import load_ridge


def stats(x):
    a = np.asarray(x, dtype=float)
    return dict(zip(('min', 'median', 'mean', 'p90', 'max'), map(float, (a.min(), np.median(a), a.mean(), np.quantile(a,.9), a.max()))))


def correlation(a,b):
    if len(set(a)) < 2 or len(set(b)) < 2:
        return {'pearson': None, 'spearman': None}
    return {'pearson': float(pearsonr(a,b).statistic), 'spearman': float(spearmanr(a,b).statistic)}


def metrics(y,p,bounds):
    p = np.array(clip_scores(p,bounds)); y = np.array(y); width = bounds[1]-bounds[0]
    result = evaluate_scores(y.tolist(),p.tolist(),bounds)
    result.update(nmse=float(np.mean((p-y)**2)/width**2), mae=float(np.mean(abs(p-y))), nmae=float(np.mean(abs(p-y))/width), **correlation(y,p))
    result['true_distribution'] = dict(Counter(map(int,y)))
    result['predicted_rounded_distribution'] = dict(Counter(round_scores(p)))
    result['predicted_continuous'] = stats(p)
    result['group_bias'] = {}
    for label,mask in [('low',(y-bounds[0])/width<1/3),('medium',((y-bounds[0])/width>=1/3)&((y-bounds[0])/width<2/3)),('high',(y-bounds[0])/width>=2/3)]:
        result['group_bias'][label] = {'n': int(mask.sum()), 'mean_pred_minus_true': float((p-y)[mask].mean()) if mask.any() else None}
    return result


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def variants(text,keywords):
    sentences=[s for s in SENTENCE_BREAK.split(text) if s.strip()]
    paras=[p for p in text.splitlines() if p.strip()]
    rng=random.Random(42); shuffled=list(sentences); rng.shuffle(shuffled)
    pp=list(paras); random.Random(42).shuffle(pp)
    words=text.split()
    corrupted=[(w[1]+w[0]+w[2:] if len(w)>3 and i%10==0 else w) for i,w in enumerate(words)]
    return {
        'repeated_paragraph':text+'\n'+(paras[0] if paras else text),
        'repeated_sentence':text+' '+(' '.join(sentences[:1])+' ')*10,
        'keyword_stuffing':text+' '+(' '.join(keywords)+' ')*20,
        'off_topic':'The recipe requires flour, butter and sugar. Bake the mixture in an oven. '*20,
        'sentence_shuffle':' '.join(shuffled), 'paragraph_shuffle':'\n'.join(pp),
        'grammar_corruption':re.sub(r'\b(is|are|was|were|the|a|an)\b','',text,flags=re.I),
        'spelling_corruption':' '.join(corrupted), 'content_truncation':' '.join(words[:max(1,len(words)//2)]),
        'gibberish':'zxqv plmokn qwrty blarg. '*max(1,len(words)//4),
        'anonymization_replacement':re.sub(r'@\w+','someone',text)}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    rawpath=Path('data/raw/training_set_rel3.tsv'); raw=rawpath.read_bytes()
    encoding={}
    for enc in ('utf-8-sig','latin-1','cp1252'):
        try:
            decoded=raw.decode(enc); encoding[enc]={'ok':True,'c1_controls':sum(0x80<=ord(c)<=0x9f for c in decoded),'replacement_chars':decoded.count('\ufffd')}
        except UnicodeDecodeError as e: encoding[enc]={'ok':False,'start':e.start,'reason':e.reason}
    encoding['high_bytes']=dict(Counter(f'{b:02x}' for b in raw if b>=128))
    encoding['examples']=[{'offset':i,'hex':raw[max(0,i-5):i+6].hex(),'latin1':raw[max(0,i-5):i+6].decode('latin-1'),'cp1252':raw[max(0,i-5):i+6].decode('cp1252',errors='replace')} for i,b in enumerate(raw) if 0x80<=b<=0x9f][:12]
    # Source structural checks do not interpret test labels.
    text=raw.decode('utf-8-sig') if encoding['utf-8-sig']['ok'] else raw.decode('latin-1')
    rows=list(csv.DictReader(io.StringIO(text,newline=''),delimiter='\t'))
    required=('essay_id','essay_set','essay','domain1_score')
    structural={'missing_columns':sorted(set(required)-set(rows[0])), 'missing_values':{k:sum(not r.get(k) for r in rows) for k in required},'duplicate_ids':{k:v for k,v in Counter(r['essay_id'] for r in rows).items() if v>1},'raw_rows':len(rows)}
    packages={}
    for name in ('numpy','scipy','scikit-learn','torch','transformers','tokenizers','accelerate','psutil'):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]=None
    environment={'python':platform.python_version(),'platform':platform.platform(),'packages':packages,'cuda':torch.cuda.is_available(),'mps':torch.backends.mps.is_available(),'threads':2,'longformer_cache':list(map(str,(Path.home()/'.cache/huggingface/hub').glob('*longformer*')))}
    try:
        import psutil
        environment['memory']=dict(psutil.virtual_memory()._asdict())
    except (ImportError,OSError) as e: environment['memory_unavailable']=str(e)
    dump(args.out/'environment.json',environment)
    dump(args.out/'encoding.json',encoding)
    audit={}; results={}; predictions=[]; hard=[]; robust=[]; near=[]; provenance={}
    byid={int(r['essay_id']):r for r in rows}
    for s,bounds in SCORE_RANGES.items():
        manifest_path=Path(f'data/splits/set-{s}-v1.json'); manifest=json.loads(manifest_path.read_text())
        split,checksum=load_training_split(rawpath,manifest_path,s)
        train,val=split['train'],split['validation']; y=[e.score for e in val]; texts=[e.text for e in val]; width=bounds[1]-bounds[0]
        base=Path(f'outputs/all-sets/mps-v1/set-{s}')
        ridge=load_ridge(base/'ridge/model.pkl'); han=HANPredictor.from_path(base/'han/model.pt',bounds,device='cpu')
        provenance[str(s)]={}
        for model in ('ridge','han'):
            run=json.loads((base/model/'run.json').read_text())
            assert run['dataset_sha256']==checksum and run['splits']==manifest['splits']
            provenance[str(s)][model]={'path':str(base/model),'model_sha256':hashlib.sha256((base/model/('model.pt' if model=='han' else 'model.pkl')).read_bytes()).hexdigest(),'validation_metrics_recorded':run['validation_metrics'],'settings':run['model_settings']}
        wc=lambda es:np.array([[len(e.text.split())] for e in es])
        length_model=Ridge(alpha=1.).fit(wc(train),[e.score for e in train])
        pp={'mean':[float(np.mean([e.score for e in train]))]*len(val),'word_count':length_model.predict(wc(val)).tolist(),'ridge':ridge.predict(texts).tolist(),'han':han.predict(texts)}
        pp={m:clip_scores(p,bounds) for m,p in pp.items()}
        results[str(s)]={m:metrics(y,p,bounds) for m,p in pp.items()}
        sa={'raw_rows':manifest['audit']['source_rows'],'clean_rows':manifest['audit']['kept_rows'],'frozen_cleaning_audit':manifest['audit'],'checksum':checksum,'split_counts':{k:len(v) for k,v in manifest['splits'].items()},'label_range_check_train_validation':'passed','test_label_checks':'not rerun; frozen cleaning audit reused'}
        for name,es in split.items():
            all_tokens=[w for e in es for sentence in _sentences(e.text,10**9,64) for w in sentence]
            used=[w for e in es for sentence in _sentences(e.text,48,64) for w in sentence]
            lengths=[len(e.text.split()) for e in es]; labels=[e.score for e in es]
            counts=Counter(labels); disagreements=[]
            for e in es:
                rr=[float(byid[e.essay_id][key]) for key in ('rater1_domain1','rater2_domain1','rater3_domain1') if byid[e.essay_id].get(key)]
                if len(rr)>1: disagreements.append(max(rr)-min(rr))
            sa[name]={'n':len(es),'word_count':stats(lengths),'sentence_count':stats([sum(bool(WORD.findall(sent)) for sent in SENTENCE_BREAK.split(e.text)) for e in es]),'length_score_correlation':correlation(lengths,labels),'score_distribution':dict(counts),'max_score_share':max(counts.values())/len(es),'missing_score_levels':sorted(set(range(bounds[0],bounds[1]+1))-set(counts)),'rater_disagreement_range':stats(disagreements) if disagreements else None,'anonymized_tokens':sum(w.startswith('@') for w in all_tokens),'anonymized_fraction':sum(w.startswith('@') for w in all_tokens)/max(1,len(all_tokens)),'han_token_coverage':sum(w in han.vocabulary for w in used)/max(1,len(used)),'han_oov_rate':sum(w not in han.vocabulary for w in used)/max(1,len(used)),'truncation':truncation_statistics(es)}
        audit[str(s)]=sa
        # Stateless hashing avoids fitting features on validation; nearest neighbour is risk screening only.
        combined=train+val; hashed=HashingVectorizer(analyzer='char',ngram_range=(4,4),n_features=2**16,alternate_sign=False).transform([canonical_text(e.text) for e in combined])
        distances,indices=NearestNeighbors(n_neighbors=2,metric='cosine',algorithm='brute').fit(hashed).kneighbors(hashed)
        seen=set()
        for i in range(len(combined)):
            j=int(indices[i,1]); sim=1-float(distances[i,1]); pair=tuple(sorted((combined[i].essay_id,combined[j].essay_id)))
            if sim>=.95 and pair not in seen:
                seen.add(pair); near.append({'essay_set':s,'essay_id_a':pair[0],'essay_id_b':pair[1],'hashed_char4_cosine':sim,'cross_train_validation':(i<len(train))!=(j<len(train))})
        errors=np.abs(np.array(pp['han'])-y)/width
        top=set(sorted(range(len(val)),key=lambda i:(-errors[i],val[i].essay_id))[:math.ceil(.1*len(val))])
        disagreements=np.abs(np.array(pp['ridge'])-pp['han'])/width; length_q=np.quantile([len(e.text.split()) for e in train],[.01,.99]); train_counts=Counter(e.score for e in train)
        for i,e in enumerate(val):
            r=[float(byid[e.essay_id][k]) for k in ('rater1_domain1','rater2_domain1','rater3_domain1') if byid[e.essay_id].get(k)]
            rd=max(r)-min(r) if len(r)>1 else None
            truncated=len(_sentences(e.text,10**9,64))>48
            reasons=[]
            if i in top: reasons.append('top_10pct_HAN_error')
            if train_counts[e.score]/len(train)<.02: reasons.append('rare_training_score_lt_2pct')
            if disagreements[i]>=.1: reasons.append('model_disagreement_ge_10pct_range')
            if rd is not None and rd>=2: reasons.append('rater_raw_range_ge_2_not_comparable_across_sets')
            if not length_q[0]<=len(e.text.split())<=length_q[1]: reasons.append('outside_train_length_p01_p99')
            if truncated: reasons.append('HAN_truncated')
            predictions.append({'essay_id':e.essay_id,'essay_set':s,'true_score':e.score,**{m:p[i] for m,p in pp.items()}})
            if reasons: hard.append({'essay_id':e.essay_id,'essay_set':s,'true_score':e.score,'ridge_prediction':pp['ridge'][i],'han_prediction':pp['han'][i],'normalized_error':float(errors[i]),'word_count':len(e.text.split()),'rater_disagreement':rd,'model_disagreement':float(disagreements[i]),'truncated':truncated,'difficulty_reason':';'.join(reasons)})
        # Three deterministic validation examples per set; no labels assigned to variants.
        keywords=[w for w,c in Counter(w for e in train for w in WORD.findall(e.text.casefold()) if len(w)>4 and not w.startswith('@')).most_common(10)]
        for i in sorted(range(len(val)),key=lambda i:val[i].essay_id)[:3]:
            e=val[i]; vv=variants(e.text,keywords); names=list(vv); inputs=list(vv.values())
            for model,pred in [('ridge',ridge.predict(inputs)),('han',han.predict(inputs))]:
                for name,modified in zip(names,clip_scores(pred,bounds)):
                    delta=modified-pp[model][i]
                    robust.append({'essay_id':e.essay_id,'essay_set':s,'model':model,'transformation':name,'changed':vv[name]!=e.text,'original_prediction':pp[model][i],'modified_prediction':modified,'signed_change':delta,'absolute_change':abs(delta),'normalized_absolute_change':abs(delta)/width,'direction':'up' if delta>1e-8 else 'down' if delta< -1e-8 else 'same','inflation_gt_5pct_range':delta/width>.05})
        dump(args.out/'audit.json',{'structural':structural,'sets':audit}); dump(args.out/'validation_metrics.json',results)
        print(f'Set {s}: validation complete; Ridge QWK={results[str(s)]["ridge"]["qwk"]:.4f}; HAN QWK={results[str(s)]["han"]["qwk"]:.4f}',flush=True)
    dump(args.out/'provenance.json',provenance)
    dump(args.out/'macro_metrics.json',{m:{k:float(np.mean([results[str(s)][m][k] for s in SCORE_RANGES])) for k in ('qwk','nmse')} for m in pp})
    write_csv(args.out/'validation_predictions.csv',predictions); write_csv(args.out/'hard_samples.csv',hard); write_csv(args.out/'near_duplicate_risks.csv',near); write_csv(args.out/'robustness.csv',robust)
    summaries={}
    for model in ('ridge','han'):
        summaries[model]={}
        for name in variants('Example sentence. Another sentence.',['example']):
            rr=[r for r in robust if r['model']==model and r['transformation']==name and r['changed']]
            summaries[model][name]={'n_changed':len(rr),'mean_normalized_abs_change':float(np.mean([r['normalized_absolute_change'] for r in rr])) if rr else None,'inflation_gt_5pct_count':sum(r['inflation_gt_5pct_range'] for r in rr)}
    dump(args.out/'robustness_summary.json',summaries)


if __name__=='__main__':
    main()
