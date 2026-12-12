"""Sequential prompt-specific HAN experiments. No test inference or production promotion."""
import argparse
import csv
import hashlib
import json
import pickle
import platform
import resource
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr,spearmanr
from essay_scoring.data import SCORE_RANGES,load_training_split
from essay_scoring.models.han import _prediction_loader
from essay_scoring.experimental.han import vocabulary_for
from essay_scoring.experimental.semantic_han import (fit,restore,predict,config_for,initialize,length_pairs,disruptions)
from essay_scoring.experimental.robustness import evaluate_suite,probes,sample_validation,make_suite
from essay_scoring.metrics import evaluate_scores,clip_scores


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def csv_out(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',newline='',encoding='utf8') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def split_for(s):return load_training_split(Path('data/raw/training_set_rel3.tsv'),Path(f'data/splits/set-{s}-v1.json'),s)[0]


def metrics(y,p,bounds):
    p=clip_scores(p,bounds);m=evaluate_scores(y,p,bounds);width=bounds[1]-bounds[0]
    m.update(nmse=m['mse']/width**2,mae=float(np.mean(abs(np.array(y)-p))));m['nmae']=m['mae']/width;return m


def corr(a,b,kind='pearson'):
    return float((pearsonr if kind=='pearson' else spearmanr)(a,b).statistic) if len(set(a))>1 and len(set(b))>1 else None


def rss():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system()=='Darwin' else value*1024)


def name_for(exp,s,seed):return f'{exp}-set-{s}-seed-{seed}'


def protected():
    files=[Path('data/raw/training_set_rel3.tsv')]
    for root in ('data/splits','outputs/all-sets/mps-v1','reports/research-v1','reports/improvements-v1','src/essay_scoring/models'):
        files.extend(p for p in Path(root).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.extend(Path('src/essay_scoring')/n for n in ('data.py','metrics.py','__main__.py','demo.py'))
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def init(args):
    args.out.mkdir(parents=True,exist_ok=False)
    dump(args.out/'protected_before.json',protected())
    pair_rows=[];train_pairs={};val_pairs={};vocabularies={}
    for s,bounds in SCORE_RANGES.items():
        split=split_for(s);vocabularies[s]=vocabulary_for(split['train'])
        train,ts=length_pairs(split['train'],bounds);val,vs=length_pairs(split['validation'],bounds)
        train_pairs[s]={'pairs':train,'statistics':ts};val_pairs[s]={'pairs':val,'statistics':vs}
        pair_rows.extend({'essay_set':s,'split':group,**p} for group,pairs in [('train',train),('validation',val)] for p in pairs)
    dump(args.out/'training_pairs.json',train_pairs);dump(args.out/'validation_pairs.json',val_pairs)
    dump(args.out/'vocabularies.json',vocabularies);csv_out(args.out/'length_matched_pairs.csv',pair_rows)
    input_file=Path('reports/improvements-v1/robustness_inputs.json')
    old=(json.loads(input_file.read_text()) if input_file.exists() else
         [{'essay_set':s,**row} for s,bounds in SCORE_RANGES.items()
          for row in make_suite(split_for(s),bounds)])
    dump(args.out/'robustness_inputs.json',old)
    dump(args.out/'environment.json',{'python':platform.python_version(),'platform':platform.platform(),'torch':torch.__version__,
         'cuda':torch.cuda.is_available(),'mps':torch.backends.mps.is_available(),'threads':2,'disk_free_bytes':shutil.disk_usage('.').free,
         'test_inference_enabled':False,'device':'cpu','epochs':5,'batch_size':16,'seed_screening':42})


def smoke_branch(args,experiment):
    from essay_scoring.models.han import HANRegressor,_pad_batch,fit_han
    vocab={'first':2,'essay':3,'another':4,'text':5};cfg=config_for(experiment,args.components)
    matrix=None
    if experiment in ('H05','H06'):
        generator=torch.Generator().manual_seed(42);matrix=torch.randn(6,100,generator=generator);matrix[0].zero_()
    model=initialize(vocab,cfg,42,matrix)
    tokens=_pad_batch([[[2,3],[4]],[[5]]]);model.eval()
    with torch.no_grad():
        out=model(tokens);padded=nn_pad(tokens);np.testing.assert_allclose(out.numpy(),model(padded).numpy(),atol=1e-6,rtol=1e-6)
    model.train();toy_prediction=model(tokens)
    loss=torch.nn.functional.mse_loss(toy_prediction,torch.tensor([.2,.8]))
    if experiment=='H07' or 'H07' in args.components:loss=loss+.10*torch.relu(.10-(toy_prediction[0]-toy_prediction[1]))
    if cfg['coherence']:loss=loss+.10*torch.nn.functional.binary_cross_entropy_with_logits(model.coherence(model.encode_document(tokens)).squeeze(-1),torch.tensor([1.,0.]))
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    state={'weights':model.state_dict(),'config':cfg,'vocabulary':vocab}
    restored=restore(state);model.eval()
    torch.testing.assert_close(model(tokens),restored(tokens),rtol=0,atol=0)
    if experiment=='H00':
        original=HANRegressor(6);torch.manual_seed(42);original=HANRegressor(6)
        for key,value in original.state_dict().items():torch.testing.assert_close(value,initialize(vocab,cfg,42).state_dict()[key],atol=0,rtol=0)
    # Representative timed backward using long training essays, not the toy examples.
    from essay_scoring.models.han import _encode,_sentences
    split=split_for(8);vocabulary=json.loads((args.out/'vocabularies.json').read_text())['8']
    actual=initialize(vocabulary,cfg,42)
    longest=sorted(split['train'],key=lambda e:len(e.text.split()),reverse=True)[:16]
    batch=_pad_batch([_encode(_sentences(e.text,48,64),vocabulary) for e in longest])
    start=time.perf_counter();value=actual(batch);l=value.square().mean()
    if experiment=='H07' or 'H07' in args.components:l=l+.10*torch.relu(.10-(value-actual(batch.flip(0)))).mean()
    if cfg['coherence']:
        documents=actual.encode_document(batch.flip(1));l=l+.10*torch.nn.functional.binary_cross_entropy_with_logits(actual.coherence(documents).squeeze(-1),torch.zeros(len(documents)))
    l.backward();elapsed=time.perf_counter()-start
    result={'experiment':experiment,'padding_invariant':True,'reload_equivalent':True,'finite_forward_backward':True,
            'representative_batch_seconds':elapsed,'process_peak_rss_bytes':rss(),
            'cost_scope':'forward/backward on 16 longest train set8 essays; no optimizer step; auxiliary overhead measured in actual fits'}
    path=args.out/'smokes'/f'{experiment}.json'
    if not path.exists():dump(path,result)


def nn_pad(tokens):return torch.nn.functional.pad(tokens,(0,3,0,2))


def run_one(args,experiment,s,seed):
    key=name_for(experiment,s,seed);path=args.out/'checkpoints'/f'{key}.pt'
    if path.exists():raise FileExistsError(path)
    split=split_for(s);train,val=split['train'],split['validation'];bounds=SCORE_RANGES[s]
    vocabulary=json.loads((args.out/'vocabularies.json').read_text())[str(s)]
    orders=None
    if experiment!='H00':orders=json.loads((args.out/'batch_orders'/f'H00-set-{s}-seed-{seed}.json').read_text())
    matrix=None
    if experiment in ('H05','H06') or any(c in ('H05','H06') for c in args.components):matrix=torch.load(args.out/'glove_matrices'/f'set-{s}-seed-{seed}.pt',weights_only=True)
    pairs=json.loads((args.out/'training_pairs.json').read_text())[str(s)]['pairs']
    if experiment=='H07' and len(pairs)<8:
        dump(args.out/'blockers'/f'{key}.json',{'reason':'Fewer than 8 valid training pairs; criteria not relaxed','pairs':len(pairs)});return
    ckpt,actual_orders=fit(train,val,bounds,vocabulary,experiment,seed=seed,batch_orders=orders,matrix=matrix,pairs=pairs,components=args.components)
    ckpt['training']['process_peak_rss_bytes']=rss()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:torch.save(ckpt,f)
    if experiment=='H00':dump(args.out/'batch_orders'/f'{key}.json',actual_orders)
    else:assert actual_orders==orders
    csv_out(args.out/'training_histories'/f'{key}.csv',ckpt['training']['history'])
    dump(args.out/'experiment_configs'/f'{key}.json',{'experiment':experiment,'essay_set':s,'seed':seed,'config':ckpt['config'],
         'fixed':{'chunks':48,'words':64,'hidden':32,'dropout':.2,'optimizer':'AdamW','lr':.001,'weight_decay':.01,
                  'epochs':5,'batch_size':16,'checkpoint_selection':'min validation normalized MSE'},
         'ranking':{'margin':.1,'weight':.1,'max_pairs_per_update':4} if experiment=='H07' or 'H07' in args.components else None,
         'coherence':{'weight':.1,'score_regression_on_originals_only':True,'synthetic_labels_are_human_coherence':False} if experiment=='H09' or 'H09' in args.components else None,
         'training':ckpt['training'],'test_inference':False})
    model=restore(ckpt);tick=time.perf_counter();pred=predict(model,vocabulary,[e.text for e in val],bounds);seconds=time.perf_counter()-tick
    csv_out(args.out/'validation_predictions'/f'{key}.csv',[{'essay_id':e.essay_id,'actual':e.score,'prediction':p} for e,p in zip(val,pred)])
    result=evaluate(args,s,key,ckpt,model,pred,seconds)
    dump(args.out/'results'/f'{key}.json',result)
    print('COMPLETED',key,result['metrics'],flush=True)


def evaluate(args,s,key,ckpt,model,pred,infer_seconds):
    split=split_for(s);bounds=SCORE_RANGES[s];val=split['validation'];vocab=ckpt['vocabulary'];y=[e.score for e in val]
    pairs=json.loads((args.out/'validation_pairs.json').read_text())[str(s)]['pairs']
    accuracy=[float(pred[p['high_index']]>pred[p['low_index']]+1e-8) for p in pairs]
    ties=sum(abs(pred[p['high_index']]-pred[p['low_index']])<=1e-8 for p in pairs)
    lengths=[len(e.text.split()) for e in val];residual=(np.array(pred)-y).tolist()
    groups={};cuts=np.quantile([len(e.text.split()) for e in split['train']],[1/3,2/3]);index=np.searchsorted(cuts,lengths,side='right')
    for i,name in enumerate(('short','medium','long')):
        actual=[a for a,g in zip(y,index) if g==i];p=[a for a,g in zip(pred,index) if g==i]
        groups[name]={'n':len(actual),'metrics':metrics(actual,p,bounds) if actual else None}
    suite=[r for r in json.loads((args.out/'robustness_inputs.json').read_text()) if r['essay_set']==s]
    tick=time.perf_counter();rows,summary=evaluate_suite(suite,lambda texts:predict(model,vocab,texts,bounds),bounds)
    robust_seconds=time.perf_counter()-tick
    for transformation,values in summary.items():
        rr=[r for r in rows if r['transformation']==transformation and (r['changed'] and r['eligible'] or transformation=='original')]
        normalized=[(r['modified_prediction']-bounds[0])/(bounds[1]-bounds[0]) for r in rr]
        values['mean_absolute_normalized_score']=float(np.mean(normalized)) if normalized else None
        values['normalized_score_quantiles']={str(q):float(np.quantile(normalized,q)) for q in (.5,.9,.95)} if normalized else None
    csv_out(args.out/'robustness_predictions'/f'{key}.csv',rows)
    diagnostics=[]
    selected=[r for r in suite if r['transformation'] in ('original','gibberish','off_topic_length_matched','paragraph_repetition')]
    batches=_prediction_loader([r['text'] for r in selected],vocab,48,64,16);offset=0
    with torch.inference_mode():
        for tokens in batches:
            values=model.diagnostics(tokens)
            for i in range(len(tokens)):
                diagnostics.append({'essay_id':selected[offset+i]['essay_id'],'transformation':selected[offset+i]['transformation'],
                                    **{k:v[i] for k,v in values.items()},'unk_embedding_norm':float(model.embedding.weight[1].norm()),
                                    'pad_embedding_norm':float(model.embedding.weight[0].norm())})
            offset+=len(tokens)
    csv_out(args.out/'abnormal_diagnostics'/f'{key}.csv',diagnostics)
    repeat=[r for r in rows if r['transformation'] in ('sentence_repetition','paragraph_repetition','sentence_repetition_length_matched') and r['eligible'] and r['changed']]
    coherence_metrics={}
    if model.coherence is not None:
        from sklearn.metrics import roc_auc_score,balanced_accuracy_score
        families={}
        for r in suite:
            if r['transformation'] in ('sentence_shuffle','sentence_repetition_length_matched') and r['eligible'] and r['changed']:
                families.setdefault(r['transformation'],[]).append((r['essay_id'],r['text']))
        for index,(family,text) in disruptions(val,seed=107).items():
            if family=='same_prompt_sentence_replacement':families.setdefault(family,[]).append((val[index].essay_id,text))
        by_id={e.essay_id:e.text for e in val}
        for family,examples in families.items():
            inputs=[by_id[i] for i,_ in examples]+[text for _,text in examples]
            probability=[]
            with torch.inference_mode():
                for tokens in _prediction_loader(inputs,vocab,48,64,16):
                    probability.extend(model.coherence(model.encode_document(tokens)).squeeze(-1).sigmoid().tolist())
            binary=[1]*len(examples)+[0]*len(examples)
            coherence_metrics[family]={'pairs':len(examples),'synthetic_auc':float(roc_auc_score(binary,probability)),
                'synthetic_balanced_accuracy_at_0_5':float(balanced_accuracy_score(binary,np.array(probability)>=.5)),
                'unseen_transformation_family':family=='sentence_repetition_length_matched',
                'human_coherence_accuracy':False,'all_pairs_length_matched':all(len(by_id[i].split())==len(text.split()) for i,text in examples)}
    return {'coherence_validation':coherence_metrics,'key':key,'essay_set':s,'experiment':ckpt['experiment'],'seed':ckpt['training']['seed'],'metrics':metrics(y,pred,bounds),
       'pairwise_accuracy':float(np.mean(accuracy)) if accuracy else None,'pair_count':len(pairs),'prediction_ties':ties,
       'prediction_length_correlation':corr(lengths,pred),'prediction_length_spearman':corr(lengths,pred,'spearman'),
       'residual_length_correlation':corr(lengths,residual),'residual_length_spearman':corr(lengths,residual,'spearman'),
       'length_groups':groups,'length_boundaries':cuts.tolist(),'robustness':summary,
       'repetition_inflation_rate':sum(r['inflation_gt_5pct'] for r in repeat)/len(repeat) if repeat else None,
       'gibberish_mean_normalized_score':summary['gibberish']['mean_absolute_normalized_score'],
       'train_seconds':ckpt['training']['train_seconds'],'inference_latency_ms':infer_seconds/len(val)*1000,
       'inference_scope':'batched validation wall time / essays; includes tokenization, not cold load',
       'robustness_seconds':robust_seconds,'parameter_count':ckpt['training']['parameter_count'],
       'trainable_parameter_count':ckpt['training']['trainable_parameter_count'],
       'model_size_mib':(args.out/'checkpoints'/f'{key}.pt').stat().st_size/2**20,
       'checkpoint_path':str(args.out/'checkpoints'/f'{key}.pt'),'training':ckpt['training']}


def train_stage(args):
    if 'H10' in args.experiments:
        decisions=json.loads((args.out/'preliminary_screening.json').read_text())['decisions']
        passed={r['experiment'] for r in decisions if r['preliminary_pass']}
        if not set(args.components)<=passed:raise ValueError('H10 components must pass independent multiobjective screening')
    for experiment in args.experiments:
        smoke_branch(args,experiment)
        for seed in args.seeds:
            for s in args.sets:run_one(args,experiment,s,seed)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['init','train']);ap.add_argument('--out',type=Path,default=Path('reports/han-optimization-v1'))
    ap.add_argument('--experiments',nargs='+',default=['H00']);ap.add_argument('--sets',nargs='+',type=int,default=list(range(1,9)))
    ap.add_argument('--seeds',nargs='+',type=int,default=[42]);ap.add_argument('--components',nargs='*',default=[]);args=ap.parse_args();torch.set_num_threads(2)
    if args.stage=='init':init(args)
    else:train_stage(args)


if __name__=='__main__':main()
