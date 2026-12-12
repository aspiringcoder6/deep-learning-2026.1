"""H11-H14 runner: reuse H06 controls, vocabularies, GloVe matrices, and frozen pairs."""
import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from essay_scoring.data import SCORE_RANGES
from essay_scoring.models.han import _pad_batch,_encode,_sentences,SENTENCE_BREAK,WORD,_prediction_loader
from essay_scoring.experimental.semantic_han import initialize,config_for,restore,predict
from essay_scoring.experimental.h06_robustness import fit_h06,token_dropout,repetition_loss,repeat_variant
from essay_scoring.experimental.robustness import sample_validation,probes,repeat_to_length,evaluate_suite,make_suite
from optimize_han import dump,csv_out,split_for,rss,evaluate

OLD=Path('reports/han-optimization-v1')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def snapshot():
    files=[Path('data/raw/training_set_rel3.tsv')]
    for folder in ('data/splits','reports/research-v1','reports/improvements-v1','reports/han-optimization-v1','outputs/all-sets/mps-v1','src/essay_scoring/models'):
        files.extend(p for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for file in ('data.py','metrics.py','demo.py','__main__.py'):files.append(Path('src/essay_scoring')/file)
    files.extend(Path(p) for p in json.loads((OLD/'provenance.json').read_text())['source_sha256'])
    return {str(p):sha(p) for p in sorted(set(files))}


def pair_groups(essays,pairs,prediction):
    groups={'all':[],'higher_longer':[],'higher_shorter':[],'near_identical_le_1pct':[],'all_length_conflicting':[]}
    for p in pairs:
        hi,lo=p['high_index'],p['low_index'];a,b=len(essays[hi].text.split()),len(essays[lo].text.split())
        groups['all'].append(p)
        key='near_identical_le_1pct' if p['relative_length_difference']<=.01+1e-12 else 'higher_longer' if a>b else 'higher_shorter'
        groups[key].append(p)
        if a<b:groups['all_length_conflicting'].append(p)
    result={}
    for name,ps in groups.items():
        high=[p['high_index'] for p in ps];low=[p['low_index'] for p in ps]
        result[name]={'pair_count':len(ps),'unique_essays':len(set(high+low)),
                      'accuracy':float(np.mean([prediction[h]>prediction[l]+1e-8 for h,l in zip(high,low)])) if ps else None,
                      'ties':sum(abs(prediction[h]-prediction[l])<=1e-8 for h,l in zip(high,low))}
    return result


def held_suite(s,bounds):
    split=split_for(s);selected=sample_validation(split['validation'],split['train'],bounds,n=12,seed=20261214)
    inputs=[]
    for e in selected:
        text=e.text;words=text.split();n=len(words);sentences=[v for v in SENTENCE_BREAK.split(text) if v.strip()]
        rng=random.Random(731+e.essay_id);shuffled=words.copy();rng.shuffle(shuffled)
        # Recipes distinct from training's internal or prefix sentence/block duplication.
        interleaved=' '.join(v for sentence in sentences for v in (sentence,sentence))
        cyclic=' '.join(sentences[1:]+sentences[:1]) if len(sentences)>1 else text
        variants={'original':text,'alternating_sentence_duplicates':interleaved,
                  'cyclic_repeat_length_matched':repeat_to_length(cyclic+' '+cyclic,n),
                  'word_order_shuffle_length_matched':' '.join(shuffled),
                  'offtopic_weather_length_matched':repeat_to_length('Weather forecasts describe rain wind clouds and temperature patterns.',n),
                  'novel_gibberish_length_matched':repeat_to_length('vzxq zzpkl qxvjk trqzx.',n)}
        for name,modified in variants.items():
            inputs.append({'essay_set':s,'essay_id':e.essay_id,'transformation':name,'eligible':True,'changed':modified!=text,
                           'quality_preserving_intent':name=='original','text':modified,'input_sha256':hashlib.sha256(modified.encode()).hexdigest()})
    return inputs


def init(args):
    args.out.mkdir(parents=True,exist_ok=False);dump(args.out/'protected_before.json',snapshot())
    for name in ('training_pairs.json','validation_pairs.json'):
        dump(args.out/name,json.loads((OLD/name).read_text()))
    vocabulary_file=OLD/'vocabularies.json'
    from essay_scoring.experimental.han import vocabulary_for
    vocabularies=(json.loads(vocabulary_file.read_text()) if vocabulary_file.exists() else
                  {str(s):vocabulary_for(split_for(s)['train']) for s in SCORE_RANGES})
    dump(args.out/'vocabularies.json',vocabularies)
    input_file=OLD/'robustness_inputs.json'
    previous=(json.loads(input_file.read_text()) if input_file.exists() else
              [{'essay_set':s,**row} for s,bounds in SCORE_RANGES.items()
               for row in make_suite(split_for(s),bounds)])
    dump(args.out/'robustness_inputs.json',previous)
    inputs=[];overlap=[]
    for s,bounds in SCORE_RANGES.items():
        current=held_suite(s,bounds);inputs+=current
        a={r['essay_id'] for r in previous if r['essay_set']==s};b={r['essay_id'] for r in current}
        overlap.append({'essay_set':s,'overlap_ids':sorted(a&b),'new_sample_n':len(b)})
    dump(args.out/'held_aside_inputs.json',inputs)
    dump(args.out/'protocol.json',{'selection_seed':42,'held_sample_seed':20261214,'held_overlap':overlap,
      'near_identical_pair_rule':'relative word-count difference <= 0.01; other disjoint groups split by length sign',
      'conflict_metric':'all strictly shorter higher-score essays, including near-identical cases',
      'screening':{'max_relative_nmse_degradation':.02,'max_qwk_degradation':.01,'max_pairwise_degradation':.01,
                   'require_repetition_inflation_reduction':True,'require_conflict_accuracy_improvement':True,
                   'require_gibberish_absolute_score_reduction':True,'max_offtopic_score_degradation':.02},
      'five_epoch_protocol':True,'test_inference':False,'architecture':'unchanged H06 GloVe100 trainable',
      'H11':{'epsilon':.02,'lambda_rep':.10,'max_additional_essays_per_update':4},
      'H12a':{'training_token_dropout':.01},'H12b':{'training_token_dropout':.03},
      'H13':{'margin':.10,'lambda_rank':.10,'max_additional_pairs_per_update':4},
      'held_aside_for_selection':False,'preliminary_selection_uses_existing_suite_only':True})


def smoke(args,experiment):
    vocab={'a':2,'b':3,'c':4};matrix=torch.randn(5,100,generator=torch.Generator().manual_seed(42));matrix[0].zero_()
    model=initialize(vocab,config_for('H06'),42,matrix);tokens=_pad_batch([[[2,3],[4]],[[3]]])
    model.eval();torch.testing.assert_close(model(tokens),model(torch.nn.functional.pad(tokens,(0,3,0,2))),rtol=1e-6,atol=1e-6)
    model.train();p=model(tokens);loss=(p-torch.tensor([.2,.8])).square().mean()
    if experiment=='H11':loss=loss+.1*repetition_loss(model(tokens.flip(0)),p)
    if experiment in ('H12a','H12b'):
        changed,counters=token_dropout(tokens,.01 if experiment=='H12a' else .03,torch.Generator().manual_seed(42));assert torch.equal(tokens.eq(0),changed.eq(0))
        loss=model(changed).square().mean()
    if experiment=='H13':loss=loss+.1*torch.relu(.1-(p[0]-p[1]))
    start=time.perf_counter();loss.backward();assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    checkpoint={'weights':model.state_dict(),'vocabulary':vocab,'config':config_for('H06')};model.eval()
    torch.testing.assert_close(model(tokens),restore(checkpoint)(tokens),atol=0,rtol=0)
    dump(args.out/'smokes'/f'{experiment}.json',{'finite_loss_and_gradients':True,'padding_masks':True,'reload_equivalent':True,
          'toy_backward_seconds':time.perf_counter()-start,'peak_process_rss_bytes':rss()})


def evaluate_extra(args,key,s,ckpt,model,prediction):
    val=split_for(s)['validation'];pairs=json.loads((args.out/'validation_pairs.json').read_text())[str(s)]['pairs']
    groups=pair_groups(val,pairs,prediction)
    held=[r for r in json.loads((args.out/'held_aside_inputs.json').read_text()) if r['essay_set']==s]
    # Exclude model-input no-ops as well as raw-text no-ops for the new sample.
    originals={r['essay_id']:_encode(_sentences(r['text'],48,64),ckpt['vocabulary']) for r in held if r['transformation']=='original'}
    for r in held:
        if r['transformation']!='original':r['changed']=r['changed'] and _encode(_sentences(r['text'],48,64),ckpt['vocabulary'])!=originals[r['essay_id']]
    rows,summary=evaluate_suite(held,lambda texts:predict(model,ckpt['vocabulary'],texts,SCORE_RANGES[s]),SCORE_RANGES[s])
    width=SCORE_RANGES[s][1]-SCORE_RANGES[s][0];low=SCORE_RANGES[s][0]
    for name,values in summary.items():
        scores=[(r['modified_prediction']-low)/width for r in rows if r['transformation']==name and (r['eligible'] and r['changed'] or name=='original')]
        values['absolute_normalized_score_mean']=float(np.mean(scores)) if scores else None
        values['absolute_normalized_score_quantiles']={str(q):float(np.quantile(scores,q)) for q in (.5,.9,.95)} if scores else None
    csv_out(args.out/'held_aside_predictions'/f'{key}.csv',rows)
    return {'pair_groups':groups,'held_aside':summary}


def run(args,experiment,s,seed):
    key=f'{experiment}-set-{s}-seed-{seed}';path=args.out/'checkpoints'/f'{key}.pt'
    if path.exists():raise FileExistsError(path)
    split=split_for(s);vocab=json.loads((args.out/'vocabularies.json').read_text())[str(s)]
    matrix=torch.load(OLD/'glove_matrices'/f'set-{s}-seed-{seed}.pt',weights_only=True)
    order=json.loads((OLD/'batch_orders'/f'H00-set-{s}-seed-{seed}.json').read_text())
    pairs=json.loads((args.out/'training_pairs.json').read_text())[str(s)]['pairs']
    ckpt,audit=fit_h06(split['train'],split['validation'],SCORE_RANGES[s],vocab,matrix,order,experiment,seed,pairs,args.components)
    old=json.loads((OLD/'results'/f'H06-set-{s}-seed-{seed}.json').read_text())
    assert ckpt['training']['initial_backbone_sha256']==old['training']['initial_backbone_sha256']
    assert ckpt['training']['optimizer_updates']==old['training']['optimizer_updates']
    assert ckpt['training']['supervised_exposures']==old['training']['supervised_exposures']
    ckpt['training']['process_peak_rss_bytes']=rss()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:torch.save(ckpt,f)
    csv_out(args.out/'training_histories'/f'{key}.csv',ckpt['training']['history'])
    if audit:csv_out(args.out/'repetition_generation'/f'{key}.csv',audit)
    dump(args.out/'experiment_configs'/f'{key}.json',{'experiment':experiment,'essay_set':s,'seed':seed,'architecture':ckpt['config'],
         'training':ckpt['training'],'supervised_target':'domain1_score, originals only except authorized limited token dropout',
         'initialization_and_budgets_match_H06':True,'test_inference':False})
    model=restore(ckpt);start=time.perf_counter();pred=predict(model,vocab,[e.text for e in split['validation']],SCORE_RANGES[s]);seconds=time.perf_counter()-start
    csv_out(args.out/'validation_predictions'/f'{key}.csv',[{'essay_id':e.essay_id,'actual':e.score,'prediction':p} for e,p in zip(split['validation'],pred)])
    result=evaluate(args,s,key,ckpt,model,pred,seconds)
    result.update(evaluate_extra(args,key,s,ckpt,model,pred));dump(args.out/'results'/f'{key}.json',result)
    print('COMPLETED',key,result['metrics'],flush=True)


def references(args):
    for s in SCORE_RANGES:
        for exp in ('H00','H06'):
            for seed in (42,43,44):
                key=f'{exp}-set-{s}-seed-{seed}';r=json.loads((OLD/'results'/f'{key}.json').read_text())
                pred=[float(row['prediction']) for row in csv.DictReader((OLD/'validation_predictions'/f'{key}.csv').open())]
                ckpt=torch.load(OLD/'checkpoints'/f'{key}.pt',weights_only=True);model=restore(ckpt)
                r.update(evaluate_extra(args,key,s,ckpt,model,pred));dump(args.out/'references'/f'{key}.json',r)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['init','train','references']);ap.add_argument('--out',type=Path,default=Path('reports/han-robustness-v1'))
    ap.add_argument('--experiments',nargs='+',default=['H11','H12a','H12b','H13']);ap.add_argument('--sets',nargs='+',type=int,default=list(range(1,9)))
    ap.add_argument('--seeds',nargs='+',type=int,default=[42]);ap.add_argument('--components',nargs='*',default=[]);args=ap.parse_args();torch.set_num_threads(2)
    if args.stage=='init':init(args)
    elif args.stage=='references':references(args)
    else:
        if 'H14' in args.experiments:
            passed=json.loads((args.out/'selection.json').read_text())['shortlisted']
            if not set(args.components)<=set(passed):raise ValueError('H14 requires independent screening evidence')
        for experiment in args.experiments:
            if not (args.out/'smokes'/f'{experiment}.json').exists():smoke(args,experiment)
            for seed in args.seeds:
                for s in args.sets:run(args,experiment,s,seed)


if __name__=='__main__':main()
