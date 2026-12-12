"""Package validation-selected HAN H06 and Ridge pairs without training/test inference."""
import argparse
import csv
import hashlib
import io
import json
import shutil
from argparse import Namespace
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from essay_scoring.__main__ import finalize,_read_selection
from essay_scoring.artifacts import text_sha256
from essay_scoring.data import SCORE_RANGES,load_training_split
from essay_scoring.models.han import HANPredictor
from essay_scoring.models.ridge import load_ridge
from essay_scoring.experimental.semantic_han import restore,predict
from essay_scoring.metrics import clip_scores,evaluate_scores


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path,value):
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def ridge_candidates(s,policy):
    candidates=[]
    directory=Path(f'outputs/all-sets/mps-v1/set-{s}/ridge')
    r=json.loads((directory/'run.json').read_text());m=r['validation_metrics']
    candidates.append({'path':directory/'model.pkl','metadata':directory/'run.json','metrics':m,'name':'original-word-tfidf',
                       'settings':{'word_ngram_range':[1,2],'word_features':30000,'alpha':1.,'length_feature':False,'encoding':'original'},
                       'predictions':None,'fingerprint':r['dataset_sha256']})
    for f in sorted(Path(f'reports/improvements-v1/ridge/set-{s}').glob('*/run.json')):
        r=json.loads(f.read_text());config=r['config']
        if config.get('length_only') or config.get('encoding','original')!='original':continue
        if policy=='robustness' and config.get('length'):continue
        candidates.append({'path':f.parent/'model.pkl','metadata':f,'metrics':r['metrics'],'name':r['experiment'],
                           'settings':{'word_ngram_range':[1,2],'word_features':30000,'alpha':config.get('alpha',1.),
                                       'character_ngram_range':[3,5] if config.get('chars') else None,
                                       'character_features':30000 if config.get('chars') else None,
                                       'length_feature':config.get('length',False),'length_scaling':'train-only StandardScaler' if config.get('length') else None,'encoding':'original'},
                           'predictions':f.parent/'validation_predictions.csv','fingerprint':r['dataset_sha256']})
    return candidates


def han_candidates(s):
    candidates=[]
    for seed in (42,43,44):
        key=f'H06-set-{s}-seed-{seed}';root=Path('reports/han-optimization-v1')
        r=json.loads((root/'results'/f'{key}.json').read_text())
        candidates.append({'path':root/'checkpoints'/f'{key}.pt','metadata':root/'results'/f'{key}.json',
                           'metrics':r['metrics'],'name':key,'seed':seed,'predictions':root/'validation_predictions'/f'{key}.csv'})
    return candidates


def choose(candidates):
    # Deterministic ties prefer higher QWK, then source name; selection never opens test data.
    return min(candidates,key=lambda c:(c['metrics']['mse'],-c['metrics']['qwk'],c['name']))


def prepare(destination,ridge_policy):
    destination=destination.resolve()
    if destination.exists():raise FileExistsError(f'Choose a new bundle path: {destination}')
    destination.parent.mkdir(parents=True,exist_ok=True)
    sources={};catalog=[]
    with TemporaryDirectory(dir=destination.parent,prefix='.application-bundle-') as temp:
        staging=Path(temp)/'bundle';staging.mkdir()
        for s,bounds in SCORE_RANGES.items():
            manifest_file=Path(f'data/splits/set-{s}-v1.json');manifest=json.loads(manifest_file.read_text())
            split,fingerprint=load_training_split(Path('data/raw/training_set_rel3.tsv'),manifest_file,s)
            val=split['validation'];texts=[e.text for e in val];actual=[e.score for e in val]
            parent=staging/f'set-{s}';parent.mkdir()
            for model,candidate in [('han',choose(han_candidates(s))),('ridge',choose(ridge_candidates(s,ridge_policy)))]:
                source=candidate['path'];sources[str(source)]=sha(source);sources[str(candidate['metadata'])]=sha(candidate['metadata'])
                name=f'han-h06-seed-{candidate["seed"]}' if model=='han' else 'ridge-'+candidate['name']
                run_dir=parent/name;run_dir.mkdir()
                if model=='han':
                    old=torch.load(source,map_location='cpu',weights_only=True)
                    if old['config']!={'embedding_size':100,'word_pool':'attention','sentence_pool':'attention','self_attention':False,'coherence':False,'frozen':False}:
                        raise ValueError('Unexpected H06 architecture')
                    settings={'architecture':'HAN H06','embedding_size':100,'embedding_initialization':'GloVe6B100','embedding_trainable':True,
                              'hidden_size':32,'dropout':.2,'max_sentences':48,'max_words':64,'epochs':5,'batch_size':16,
                              'optimizer':'AdamW','learning_rate':.001,'weight_decay':.01,'loss':'normalized MSE','best_epoch':old['training']['best_epoch']}
                    # H06 has exactly the original HAN state keys, so no architecture changes are needed in the app.
                    portable={'weights':old['weights'],'vocabulary':old['vocabulary'],'max_sentences':48,'max_words':64,
                              'model_config':{'embedding_size':100,'hidden_size':32},'score_bounds':list(bounds),'training':old['training']}
                    torch.save(portable,run_dir/'model.pt')
                    old_pred=predict(restore(old),old['vocabulary'],texts,bounds)
                    new_pred=HANPredictor.from_path(run_dir/'model.pt',bounds,device='cpu').predict(texts)
                    seed=candidate['seed']
                else:
                    if candidate['fingerprint']!=fingerprint:raise ValueError('Ridge dataset differs')
                    settings=candidate['settings'];seed=42
                    shutil.copyfile(source,run_dir/'model.pkl')
                    old_pred=load_ridge(source).predict(texts).tolist();new_pred=load_ridge(run_dir/'model.pkl').predict(texts).tolist()
                np.testing.assert_allclose(old_pred,new_pred,atol=1e-6,rtol=1e-6)
                if candidate['predictions']:
                    saved=list(csv.DictReader(candidate['predictions'].open()))
                    if [int(r['essay_id']) for r in saved]!=[e.essay_id for e in val]:raise ValueError('Saved validation IDs differ')
                    np.testing.assert_allclose(clip_scores(new_pred,bounds),[float(r['prediction']) for r in saved],atol=1e-6,rtol=1e-6)
                met=evaluate_scores(actual,new_pred,bounds)
                for key in ('qwk','mse'):
                    if not np.isclose(met[key],candidate['metrics'][key],atol=1e-6,rtol=1e-6):raise ValueError('Validation metrics changed')
                model_file=run_dir/('model.pt' if model=='han' else 'model.pkl')
                selection={'source_checkpoint':str(source),'source_metadata':str(candidate['metadata']),
                           'source_checkpoint_sha256':sources[str(source)],'method':'minimum validation NMSE per set, QWK secondary',
                           'family':'HAN H06 only; seeds42/43/44' if model=='han' else 'word/word-char/word-length TF-IDF Ridge; excludes length-only and encoding ablations',
                           'ridge_policy':ridge_policy,'test_inference':False}
                run={'essay_set':s,'model':model,'seed':seed,'split_version':manifest['version'],
                     'dataset_sha256':fingerprint,'manifest_sha256':text_sha256(manifest_file),'splits':manifest['splits'],
                     'validation_metrics':met,'model_settings':settings,'application_selection':selection,
                     'environment':{n:version(n) for n in ('numpy','scikit-learn','torch')},
                     'checkpoint_verification':{'checkpoint_sha256':sha(model_file),'validation_samples':len(val),
                        'max_absolute_reload_difference':float(max(abs(a-b) for a,b in zip(old_pred,new_pred))),
                        'reloaded_validation_metrics':met}}
                if model=='han':run['split_seed']=manifest['seed']
                json_write(run_dir/'run.json',run)
                with redirect_stdout(io.StringIO()):
                    finalize(Namespace(run_dir=run_dir,manifest=manifest_file,note=f'Application integration: {candidate["name"]}; validation NMSE selection only; ridge policy {ridge_policy}.'))
                entry={'essay_set':s,'model':model,'configuration':candidate['name'],'training_seed':seed,'split_seed':manifest['seed'],
                       'validation_qwk':met['qwk'],'validation_mse':met['mse'],'validation_nmse':met['mse']/(bounds[1]-bounds[0])**2,
                       'run_directory':name,'source_checkpoint':str(source),'checkpoint_sha256':sha(model_file)}
                catalog.append(entry);print(f'Packaged set{s} {model}: {candidate["name"]}',flush=True)
            _read_selection(parent/'final-selection.json',manifest_file)
        if any(sha(Path(p))!=h for p,h in sources.items()):raise ValueError('Historical source artifact changed')
        summary={'policy':{'ridge':ridge_policy,'han':'H06, best validation NMSE seed per prompt','no_test_inference':True,
                          'ensemble':False,'metrics_scope':'selected checkpoints on validation; not three-seed means or test metrics',
                          'selection_optimism':'Validation was reused for selection; metrics are not an unbiased generalization estimate'},
                 'models':catalog,'source_artifacts_sha256':sources,
                 'macro_validation':{model:{key:float(np.mean([r[key] for r in catalog if r['model']==model])) for key in ('validation_qwk','validation_nmse')} for model in ('han','ridge')}}
        json_write(staging/'application-models.json',summary)
        staging.rename(destination)
    return summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-root',type=Path,default=Path('outputs/application/selected-v1'))
    ap.add_argument('--ridge-policy',choices=['accuracy','robustness'],default='accuracy');args=ap.parse_args();torch.set_num_threads(2)
    result=prepare(args.output_root,args.ridge_policy);print(json.dumps(result['macro_validation'],indent=2))


if __name__=='__main__':main()
