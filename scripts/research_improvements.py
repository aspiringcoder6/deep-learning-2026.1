"""Targeted validation experiments. No test inference; every artifact path is new.
Stages: init, ridge, smoke, han, robustness, feasibility, cross-prompt, verify.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import pickle
import platform
import resource
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from essay_scoring.data import SCORE_RANGES, load_training_split
from essay_scoring.metrics import evaluate_scores, clip_scores
from essay_scoring.models.han import HANPredictor, WORD, _sentences
from essay_scoring.models.ridge import load_ridge
from essay_scoring.experimental.features import ridge_pipeline, ENCODING_VERSION, repair_text, encoding_changes
from essay_scoring.experimental.han import vocabulary_for, truncation, training_smoke, fit_experimental_han
from essay_scoring.experimental.robustness import make_suite, evaluate_suite


def dump(path,value):
    with path.open('x',encoding='utf8') as f: json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n')


def csv_write(path,rows):
    with path.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def peak_memory():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'process_peak_rss_bytes':int(value if platform.system()=='Darwin' else value*1024),
            'scope':'process lifetime high-water RSS, includes previous fits/inference, not model-exclusive or GPU memory'}


def get_split(s):
    return load_training_split(Path('data/raw/training_set_rel3.tsv'),Path(f'data/splits/set-{s}-v1.json'),s)[0]


def metric(y,p,bounds):
    p=clip_scores(p,bounds); width=bounds[1]-bounds[0]
    result=evaluate_scores(y,p,bounds)
    result.update(nmse=result['mse']/width**2,mae=float(np.mean(np.abs(np.array(y)-p))))
    result['nmae']=result['mae']/width
    return result


def compare(y,control,variant,bounds,n_bootstrap=1000):
    width=bounds[1]-bounds[0]; y=np.array(y); a=np.array(clip_scores(control,bounds)); b=np.array(clip_scores(variant,bounds))
    ca,cb=metric(y.tolist(),a,bounds),metric(y.tolist(),b,bounds)
    rng=np.random.default_rng(42); deltas=[]
    for _ in range(n_bootstrap):
        ids=rng.integers(0,len(y),len(y)); deltas.append(float(np.mean(((b-y)**2-(a-y)**2)[ids])/width**2))
    improvement=(ca['nmse']-cb['nmse'])/ca['nmse'] if ca['nmse'] else None
    return {'relative_nmse_improvement':improvement,'qwk_delta':cb['qwk']-ca['qwk'],
            'preliminary_accuracy_pass':improvement is not None and improvement>=.02 and cb['qwk']-ca['qwk']>=-.01,
            'paired_bootstrap_nmse_delta_95pct':np.quantile(deltas,[.025,.975]).tolist(),
            'bootstrap_resamples':n_bootstrap,'bootstrap_seed':42,'robustness_gate':'pending expanded suite; selection uncertainty not included'}


def snapshot():
    files=[Path('data/raw/training_set_rel3.tsv')]
    for root in ('data/splits','outputs/all-sets/mps-v1','reports/research-v1','src/essay_scoring/models'):
        files.extend(p for p in Path(root).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.extend(Path('src/essay_scoring')/name for name in ('data.py','metrics.py','__main__.py','demo.py','prompts.py'))
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def init(args):
    args.out.mkdir(parents=True,exist_ok=False)
    dump(args.out/'protected_before.json',snapshot())
    raw=Path('data/raw/training_set_rel3.tsv').read_bytes()
    undefined={f'{b:02x}':{'count':raw.count(bytes([b])),
                'examples':[{'offset':i,'hex':raw[max(0,i-4):i+5].hex()} for i,c in enumerate(raw) if c==b][:4]}
                for b in (0x81,0x8d,0x8f,0x90,0x9d)}
    dump(args.out/'encoding_byte_inspection.json',{'undefined_cp1252':undefined,
        'observed_utf8_sequences':{h:raw.count(bytes.fromhex(h)) for h in ('e28099','e2809c','e2809d','e280a6','c3bc')},
        'policy':ENCODING_VERSION,'unknown_policy':'preserve verbatim; no ignore or replacement fallback'})


def save_ridge(args,s,name,config):
    split=get_split(s); tr,va=split['train'],split['validation']; bounds=SCORE_RANGES[s]
    directory=args.out/'ridge'/f'set-{s}'/name; directory.mkdir(parents=True,exist_ok=False)
    pipeline=ridge_pipeline(**config); tick=time.perf_counter()
    pipeline.fit([e.text for e in tr],[e.score for e in tr]); train_seconds=time.perf_counter()-tick
    tick=time.perf_counter(); pred=clip_scores(pipeline.predict([e.text for e in va]),bounds); seconds=time.perf_counter()-tick
    with (directory/'model.pkl').open('xb') as f: pickle.dump(pipeline,f)
    reloaded=load_ridge(directory/'model.pkl'); np.testing.assert_allclose(pred,clip_scores(reloaded.predict([e.text for e in va]),bounds),rtol=0,atol=1e-12)
    y=[e.score for e in va]; control=load_ridge(Path(f'outputs/all-sets/mps-v1/set-{s}/ridge/model.pkl')).predict([e.text for e in va])
    record={'experiment':name,'essay_set':s,'config':config,'metrics':metric(y,pred,bounds),
            'vs_existing_ridge':compare(y,control,pred,bounds),'train_seconds':train_seconds,'validation_inference_seconds':seconds,
            'memory':peak_memory(),'feature_count':int(pipeline['ridge'].n_features_in_),
            'train_ids':[e.essay_id for e in tr],'validation_ids':[e.essay_id for e in va],'test_inference':False,
            'dataset_sha256':hashlib.sha256(Path('data/raw/training_set_rel3.tsv').read_bytes()).hexdigest()}
    dump(directory/'run.json',record); csv_write(directory/'validation_predictions.csv',[{'essay_id':e.essay_id,'actual':e.score,'prediction':p} for e,p in zip(va,pred)])
    print(f'{name} set{s}: NMSE={record["metrics"]["nmse"]:.6f}, QWK={record["metrics"]["qwk"]:.4f}, fit={train_seconds:.2f}s',flush=True)
    return record,pred


def ridge(args):
    records={}; predictions={}
    # E0 precedes all E1 experiments. Repair never changes membership or labels.
    split=get_split(3); changes=[]
    for group,essays in split.items():
        for e in essays:
            mappings,unknown=encoding_changes(e.text); fixed=repair_text(e.text)
            changes.append({'split':group,'essay_id':e.essay_id,'score':e.score,'changed':fixed!=e.text,
                'mapping_counts':mappings,'unknown_C1_preserved':unknown,
                'han_tokens_changed':WORD.findall(e.text.casefold())!=WORD.findall(fixed.casefold()),
                'original_sha256':hashlib.sha256(e.text.encode()).hexdigest(),'repair_sha256':hashlib.sha256(fixed.encode()).hexdigest()})
    dump(args.out/'encoding_changes.json',changes)
    for name,config in [('E0-original',{}),('E0-repair',{'encoding':ENCODING_VERSION})]:
        records[name],predictions[name]=save_ridge(args,3,name,config)
    dump(args.out/'encoding_comparison.json',compare([e.score for e in split['validation']],predictions['E0-original'],predictions['E0-repair'],SCORE_RANGES[3]))
    selected={}
    for s in (2,3):
        candidates=[]
        for alpha in (.1,1.,10.):
            name=f'E1a-alpha-{alpha:g}'; rec,_=save_ridge(args,s,name,{'alpha':alpha}); candidates.append(rec)
        best=min(candidates,key=lambda r:(r['metrics']['nmse'],-r['metrics']['qwk'],r['config']['alpha']))
        selected[s]={'alpha':best['config']['alpha'],'experiment':best['experiment'],'metrics':best['metrics']}
    dump(args.out/'ridge_selection.json',selected)
    for s in (2,3):
        rec,_=save_ridge(args,s,'E1b-word-char',{'alpha':selected[s]['alpha'],'chars':True})
        parent=args.out/'ridge'/f'set-{s}'/selected[s]['experiment']/'validation_predictions.csv'
        old=[float(r['prediction']) for r in csv.DictReader(parent.open())]
        new=[float(r['prediction']) for r in csv.DictReader((args.out/'ridge'/f'set-{s}'/'E1b-word-char'/'validation_predictions.csv').open())]
        dump(args.out/f'E1b-set-{s}-paired.json',compare([e.score for e in get_split(s)['validation']],old,new,SCORE_RANGES[s]))
    for s in (1,3,5):
        for name,config in [('E1c-length',{'length_only':True}),('E1c-tfidf',{}),('E1c-tfidf-length',{'length':True})]:
            save_ridge(args,s,name,config)


def smoke(args):
    split=get_split(8); vocabulary=vocabulary_for(split['train'],48)
    result=training_smoke(split['train'],SCORE_RANGES[8],vocabulary)
    result.update(memory=peak_memory(),device='cpu',threads=torch.get_num_threads(),
                  budget_policy='Proceed if measured longest-batch median <= 2s; at most 20 epochs per run, no grids')
    result['practical']=float(np.median(result['batch_seconds']))<=2.
    dump(args.out/'han_smoke.json',result); print(json.dumps(result),flush=True)


def han(args):
    smoke=json.loads((args.out/'han_smoke.json').read_text())
    if not smoke['practical']:
        dump(args.out/'han_blocker.json',{'reason':'Measured long-batch median exceeds 2s research budget','smoke':smoke}); return
    split=get_split(8); tr,va=split['train'],split['validation']; bounds=SCORE_RANGES[8]; vocabulary=vocabulary_for(tr,48)
    vocab96=vocabulary_for(tr,96)
    vocab_report={'train48_size':len(vocabulary),'train96_size':len(vocab96),'new_tokens':len(set(vocab96)-set(vocabulary)),
                  'same_mapping':vocab96==vocabulary,'changed_existing_ids':sum(vocab96.get(k)!=v for k,v in vocabulary.items()),
                  'comparison_vocabulary':'fixed train48 for both E2a and E2b','sha256':hashlib.sha256(json.dumps(vocabulary,sort_keys=True).encode()).hexdigest()}
    dump(args.out/'vocabulary_comparison.json',vocab_report)
    if any(seed != 42 for seed in args.seeds):
        initial=list((args.out/'han'/'seed-42').glob('*/run.json'))
        if not any(json.loads(p.read_text()).get('vs_matched_cpu_control',{}).get('preliminary_accuracy_pass',False) for p in initial):
            raise ValueError('Extra seeds require a promising seed42 ablation; none passed.')
    configs=[('E2-control48',48,5,None),('E2a-chunks96',96,5,None),('E2b-early-stop',48,20,3)]
    existing=HANPredictor.from_path(Path('outputs/all-sets/mps-v1/set-8/han/model.pt'),bounds,device='cpu')
    old=existing.predict([e.text for e in va]); y=[e.score for e in va]
    for seed in args.seeds:
        for name,chunks,epochs,patience in configs:
            directory=args.out/'han'/f'seed-{seed}'/name; directory.mkdir(parents=True,exist_ok=False)
            checkpoint=fit_experimental_han(tr,va,bounds,vocabulary=vocabulary,seed=seed,max_chunks=chunks,epochs=epochs,patience=patience)
            torch.save(checkpoint,directory/'model.pt')
            predictor=HANPredictor.from_path(directory/'model.pt',bounds,device='cpu'); tick=time.perf_counter()
            pred=predictor.predict([e.text for e in va]); infer_seconds=time.perf_counter()-tick
            record={'experiment':name,'essay_set':8,'training':checkpoint['training'],'max_chunks':chunks,'max_words':64,
                    'metrics':metric(y,pred,bounds),'vs_existing_han':compare(y,old,pred,bounds),
                    'truncation':{group:truncation(es,chunks) for group,es in split.items()},'memory':peak_memory(),
                    'validation_inference_seconds':infer_seconds,'test_inference':False,'vocabulary':vocab_report}
            groups={}
            for label,mask in [('previously_truncated',[len(_sentences(e.text,10**9,64))>48 for e in va]),('not_previously_truncated',[len(_sentences(e.text,10**9,64))<=48 for e in va])]:
                yy=[a for a,flag in zip(y,mask) if flag]; pp=[a for a,flag in zip(pred,mask) if flag]
                groups[label]={'n':len(yy),'metrics':metric(yy,pp,bounds)}
            record['validation_subgroups']=groups
            if name!='E2-control48':
                control_dir=args.out/'han'/f'seed-{seed}'/'E2-control48'
                control=[float(r['prediction']) for r in csv.DictReader((control_dir/'validation_predictions.csv').open())]
                record['vs_matched_cpu_control']=compare(y,control,pred,bounds)
            dump(directory/'run.json',record)
            csv_write(directory/'validation_predictions.csv',[{'essay_id':e.essay_id,'actual':e.score,'prediction':p} for e,p in zip(va,pred)])
            csv_write(directory/'training_history.csv',checkpoint['training']['history'])
    # The first five epochs must agree for the same seed/input; early stopping is the only change.
    for seed in args.seeds:
        root=args.out/'han'/f'seed-{seed}'
        a=json.loads((root/'E2-control48/run.json').read_text())['training']['history']
        b=json.loads((root/'E2b-early-stop/run.json').read_text())['training']['history']
        for x,z in zip(a,b):
            assert abs(x['train_normalized_mse']-z['train_normalized_mse'])<1e-12
            assert abs(x['validation_normalized_mse']-z['validation_normalized_mse'])<1e-12


def robustness(args):
    summaries={}; probe_manifest=[]
    for s,bounds in SCORE_RANGES.items():
        split=get_split(s); suite=make_suite(split,bounds)
        probe_manifest.extend({'essay_set':s,**r} for r in suite)
        # All models see identical raw probes; repair is serialized inside the repaired pipeline.
        models={'existing-ridge':load_ridge(Path(f'outputs/all-sets/mps-v1/set-{s}/ridge/model.pkl')),
                'existing-han':HANPredictor.from_path(Path(f'outputs/all-sets/mps-v1/set-{s}/han/model.pt'),bounds,device='cpu')}
        for run in sorted((args.out/'ridge'/f'set-{s}').glob('*/run.json')):
            record=json.loads(run.read_text())
            # Shortlist all accuracy-screen survivors + E0 pair + E1c comparisons; do not tune thresholds.
            if record['vs_existing_ridge']['preliminary_accuracy_pass'] or record['experiment'].startswith(('E0','E1c')):
                models[record['experiment']]=load_ridge(run.parent/'model.pkl')
        if s==8:
            for run in sorted((args.out/'han').glob('seed-*/*/run.json')):
                models[run.parent.parent.name+'/'+run.parent.name]=HANPredictor.from_path(run.parent/'model.pt',bounds,device='cpu')
        for name,model in models.items():
            tick=time.perf_counter(); rows,summary=evaluate_suite(suite,model.predict,bounds)
            key=f'set-{s}/'+name; summaries[key]={'transformations':summary,'inference_seconds':time.perf_counter()-tick,'memory':peak_memory()}
            directory=args.out/'robustness'/f'set-{s}'/name; directory.mkdir(parents=True,exist_ok=False)
            csv_write(directory/'predictions.csv',rows)
            print(f'Robustness {key}: {len(rows)} probes',flush=True)
    dump(args.out/'robustness_inputs.json',probe_manifest)
    dump(args.out/'robustness_summary.json',summaries)


def signals(args):
    from essay_scoring.experimental.input_diagnostics import InputDiagnostics
    suite=json.loads((args.out/'robustness_inputs.json').read_text()); rows=[]
    for s in SCORE_RANGES:
        train=get_split(s)['train']; detector=InputDiagnostics().fit([e.text for e in train])
        group=[r for r in suite if r['essay_set']==s]
        values=detector.measure([r['text'] for r in group])
        rows.extend({'essay_set':s,'essay_id':r['essay_id'],'transformation':r['transformation'],**v} for r,v in zip(group,values))
    csv_write(args.out/'input_diagnostic_signals.csv',rows)


def feasibility(args):
    packages={}
    for name in ('torch','numpy','scikit-learn','transformers','tokenizers','accelerate'):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]=None
    cache=Path.home()/'.cache/huggingface/hub'
    cache_dirs=list(cache.glob('*longformer*')) if cache.exists() else []
    disk=shutil.disk_usage('.')
    result={'python':platform.python_version(),'platform':platform.platform(),'packages':packages,
            'cuda':torch.cuda.is_available(),'mps':torch.backends.mps.is_available(),'disk_free_bytes':disk.free,
            'cache_paths':list(map(str,cache_dirs)),'memory':peak_memory(),'weight_downloaded':False,'full_finetuning':False}
    if not packages['transformers'] or not packages['tokenizers'] or not cache_dirs:
        result['status']='blocked'; result['blocker']='Missing transformers/tokenizers and/or no local Longformer checkpoint. No dependencies installed or large download authorized.'
    else:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tick=time.perf_counter()
        try:
            tok=AutoTokenizer.from_pretrained('allenai/longformer-base-4096',local_files_only=True)
            model=AutoModelForSequenceClassification.from_pretrained('allenai/longformer-base-4096',local_files_only=True,num_labels=1,problem_type='regression')
            essay=get_split(8)['train'][0]
            batch=tok(essay.text,return_tensors='pt',padding='max_length',truncation=True,max_length=512)
            mask=torch.zeros_like(batch['input_ids']); mask[:,0]=1
            out=model(**batch,global_attention_mask=mask,labels=torch.tensor([essay.score/60.]))
            assert out.logits.shape==(1,1) and torch.isfinite(out.loss)
            out.loss.backward(); assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            result.update(status='passed',seconds=time.perf_counter()-tick,normalized_mse=float(out.loss),memory=peak_memory())
        except (OSError,ImportError,RuntimeError) as e: result.update(status='blocked',blocker=str(e))
    dump(args.out/'longformer_feasibility.json',result)


def cross_prompt(args):
    folds=[]
    for target in (3,8):
        sources=[s for s in SCORE_RANGES if s!=target]; pools={}; val={}
        for s in sources:
            manifest=json.loads(Path(f'data/splits/set-{s}-v1.json').read_text())
            pools[s]=manifest['splits']['train']; val[s]=manifest['splits']['validation']
        from essay_scoring.experimental.cross_prompt import prepare_source_fold
        pooled,vocabulary=prepare_source_fold(target)
        assert all(e.source_set != target for group in pooled.values() for e in group)
        assert all(0 <= e.normalized_score <= 1 for group in pooled.values() for e in group)
        folds.append({'source_preparation_executed':True,'source_sample_counts':{k:len(v) for k,v in pooled.items()},
                      'source_train_vocabulary_size':len(vocabulary),
                      'target_set':target,'source_sets':sources,'source_train_ids':pools,'source_validation_ids':val,
                      'target_test_inference_enabled':False,'target_essay_loading_enabled':False,
                      'normalization':'(domain1_score - source_min)/(source_max-source_min)',
                      'target_bounds':list(SCORE_RANGES[target]),'inverse_mapping':'target_min + z*(target_max-target_min)',
                      'fit_scope':'source train only','selection':'macro source-validation NMSE; QWK secondary',
                      'shared_han':{'embedding':64,'hidden':32,'chunks':48,'words':64,'vocabulary':'top30k from source train only','head':'single sigmoid'},
                      'prompt_aware_longformer':{'status':'proposal only','metadata':'official full prompt/rubric/source required','global_attention':'CLS and section boundaries'},
                      'metadata_status':'Only short paraphrases available in src/essay_scoring/prompts.py; not official full metadata'})
    dump(args.out/'lopo_source_preparation.json',folds)


def verify(args):
    before=json.loads((args.out/'protected_before.json').read_text()); after=snapshot()
    changed=[name for name,h in before.items() if after.get(name)!=h]
    assert not changed, changed
    for run in (args.out/'ridge').glob('set-*/*/run.json'):
        record=json.loads(run.read_text());s=record['essay_set'];manifest=json.loads(Path(f'data/splits/set-{s}-v1.json').read_text())
        assert set(record['train_ids'])==set(manifest['splits']['train'])
        assert set(record['validation_ids'])==set(manifest['splits']['validation'])
        assert not record['test_inference']
        assert not set(record['train_ids'])&set(record['validation_ids'])
    dump(args.out/'verification.json',{'protected_files_checked':len(before),'changed_protected_files':changed,'test_inference':False,
                                     'ridge_train_validation_ids_verified':True,'experimental_scope_only':True})


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['init','ridge','smoke','han','robustness','feasibility','cross-prompt','signals','verify'])
    ap.add_argument('--out',type=Path,default=Path('reports/improvements-v1'));ap.add_argument('--seeds',type=int,nargs='+',default=[42]); args=ap.parse_args()
    torch.set_num_threads(2)
    stages={'init':init,'ridge':ridge,'smoke':smoke,'han':han,'robustness':robustness,'feasibility':feasibility,'cross-prompt':cross_prompt,'signals':signals,'verify':verify}
    stages[args.stage](args)


if __name__=='__main__': main()
