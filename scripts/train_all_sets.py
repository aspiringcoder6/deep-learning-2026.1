"""Train/lock/test eight independent prompt-specific Ridge/HAN pairs.

Uses the existing guarded CLI, never overwrites the original set-1/v2 runs.
Default: CPU; --device mps/cuda/auto enables GPU for HAN. Ridge and test evaluation remain CPU.
Seed 42, HAN 5 epochs/batch 16, two numerical threads.
Resume reuses compatible completed runs and results, without rerunning test.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=Path('outputs/all-sets/v1'))
    p.add_argument('--report-dir',type=Path,default=Path('reports/all-sets/v1'))
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--device',choices=('cpu','mps','cuda','auto'),default='cpu',
                   help='HAN training device; Ridge and final test evaluation stay on CPU.')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(argv)
    if min(a.epochs,a.batch_size,a.threads)<1:p.error('epochs, batch-size and threads must be positive')
    if a.output_root.resolve()==Path('outputs/set-1').resolve():p.error('Use a separate experiment root')
    return a


def resolve_device(requested):
    if requested == 'cpu':
        return 'cpu'
    import torch
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    available = torch.cuda.is_available() if requested == 'cuda' else torch.backends.mps.is_available()
    if not available:
        raise ValueError('Requested GPU device is unavailable: ' + requested)
    return requested


def verify_result(result,manifest,run_dir):
    from essay_scoring.metrics import evaluate_scores,round_scores
    from essay_scoring.data import SCORE_RANGES
    run=json.loads((run_dir/'run.json').read_text());ids=manifest['splits']['test'];rows=result['predictions']
    assert [r['essay_id'] for r in rows]==ids and len(ids)==len(set(ids))
    assert result['test_sample_count']==len(ids) and result['inference_device']=='cpu'
    assert result['artifact_sha256']['checkpoint']==sha(run_dir/('model.pkl' if run['model']=='ridge' else 'model.pt'))
    assert result['artifact_sha256']['run_metadata']==sha(run_dir/'run.json')
    assert result['artifact_sha256']['final_selection']==sha(run_dir.parent/'final-selection.json')
    assert result['artifact_sha256']['dataset']==manifest['dataset_sha256']
    bounds=SCORE_RANGES[run['essay_set']];pred=[r['predicted_score'] for r in rows]
    assert all(math.isfinite(x) and bounds[0]<=x<=bounds[1] for x in pred)
    assert round_scores(pred)==[r['rounded_score'] for r in rows]
    assert evaluate_scores([r['actual_score'] for r in rows],pred,bounds)==result['test_metrics']
    assert not set(ids)&set(manifest['splits']['train']+manifest['splits']['validation'])


def main(argv=None):
    a=arguments(argv)
    plan={'sets':list(range(1,9)),'models':['ridge','han'],'device':a.device,'seed':a.seed,
          'epochs':a.epochs,'batch_size':a.batch_size,'threads':a.threads,
          'output_root':str(a.output_root),'report_dir':str(a.report_dir)}
    if a.dry_run:
        print(json.dumps(plan,indent=2));return
    device=resolve_device(a.device)
    plan['device']=device
    for path in [a.output_root,a.report_dir]:
        if path.exists() and not a.resume:raise ValueError('Destination exists; choose fresh paths or --resume: '+str(path))
    a.report_dir.mkdir(parents=True,exist_ok=a.resume);a.output_root.mkdir(parents=True,exist_ok=a.resume)
    config=a.report_dir/'configuration.json'
    if config.exists():assert json.loads(config.read_text())==plan,'Resume configuration differs'
    else:config.write_text(json.dumps(plan,indent=2)+'\n')
    env={**os.environ,'PYTHONUNBUFFERED':'1',**{k:str(a.threads) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']}}
    log=(a.report_dir/'execution.log').open('a');start=time.perf_counter()
    def emit(s):print(s,flush=True);log.write(s+'\n');log.flush()
    def cli(args):
        cmd=[sys.executable,'-m','essay_scoring',*map(str,args)];emit('$ '+__import__('shlex').join(cmd));t=time.perf_counter()
        p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
        for line in p.stdout:emit(line.rstrip())
        rc=p.wait();emit(f'exit_code={rc}; wall_seconds={time.perf_counter()-t:.6f}')
        if rc:raise RuntimeError('CLI failed: '+str(args))
    from essay_scoring.__main__ import _selection_entry,_read_selection
    from essay_scoring.artifacts import matches_text_sha256
    from essay_scoring.data import SCORE_RANGES
    summary={'status':'RUNNING','configuration':plan,'sets':{},'errors':[],
             'limitations':['Independent prompt-specific models, not one universal scorer or an off-topic detector.',
             'Set 1 frozen test was inspected in previous approved work; no test-driven tuning or reselection is performed here.',
             'Sets 3–6 depend on source passages; set 2 uses domain1_score only, not its additional domain2 label.',
             'QWK is undefined when the metric denominator is zero; null is preserved. Raw MSE scales differ across sets.']}
    manifests=[]
    for essay_set in range(1,9):
        manifest_file=Path(f'data/splits/set-{essay_set}-v1.json')
        if not manifest_file.exists():cli(['prepare','--essay-set',essay_set,'--seed',a.seed])
        manifest=json.loads(manifest_file.read_text());assert manifest['seed']==a.seed
        manifests.append((essay_set,manifest_file,manifest))
    for essay_set,manifest_file,manifest in manifests:
        try:
            emit(f'=== SET {essay_set}/8 ===')
            parent=a.output_root/f'set-{essay_set}';parent.mkdir(exist_ok=True)
            for model in ['ridge','han']:
                run_dir=parent/model
                if run_dir.exists():
                    assert a.resume
                    _selection_entry(run_dir,manifest_file)
                    run=json.loads((run_dir/'run.json').read_text());assert run['seed']==a.seed and run['essay_set']==essay_set and run['model']==model
                    if model=='han':assert run['model_settings']['epochs']==a.epochs and run['model_settings']['batch_size']==a.batch_size and run['model_settings']['device']==device
                    emit('Reused verified completed run: '+str(run_dir))
                else:
                    cli(['train','--essay-set',essay_set,'--model',model,'--seed',a.seed,'--device',device if model=='han' else 'cpu','--epochs',a.epochs,'--batch-size',a.batch_size,'--run-dir',run_dir])
            # Both checkpoints are selected from validation before any test inference.
            for model in ['ridge','han']:
                note=f'{model.upper()} fixed all-set experiment; checkpoint selected using training/validation only; paired held-out comparison.'
                cli(['finalize','--run-dir',parent/model,'--manifest',manifest_file,'--note',note])
            state=_read_selection(parent/'final-selection.json',manifest_file);assert set(state['selections'])=={'ridge','han'}
            pair={}
            for model in ['ridge','han']:
                run_dir=parent/model;dest=run_dir/'test-results.json'
                if not dest.exists():cli(['evaluate','--final-model','--run-dir',run_dir,'--manifest',manifest_file,'--device','cpu','--output',dest])
                else:emit('Reused test evidence without inference: '+str(dest))
                result=json.loads(dest.read_text());verify_result(result,manifest,run_dir)
                assert matches_text_sha256(manifest_file,result['artifact_sha256']['manifest'])
                run=json.loads((run_dir/'run.json').read_text())
                pair[model]={'run_dir':str(run_dir),'validation_metrics':run['validation_metrics'],'test_metrics':result['test_metrics'],'checkpoint_sha256':result['artifact_sha256']['checkpoint'],'training_seconds':run['training_seconds'],'checkpoint_reload':run['checkpoint_verification'],'environment':run['environment']}
            r=json.loads((parent/'ridge/test-results.json').read_text())['predictions'];h=json.loads((parent/'han/test-results.json').read_text())['predictions']
            csvpath=a.report_dir/f'set-{essay_set}-test-predictions.csv'
            with csvpath.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['essay_id','actual_score','ridge_predicted_score','ridge_rounded_score','han_predicted_score','han_rounded_score'])
                for x,y in zip(r,h,strict=True):
                    assert x['essay_id']==y['essay_id'] and x['actual_score']==y['actual_score']
                    w.writerow([x['essay_id'],x['actual_score'],x['predicted_score'],x['rounded_score'],y['predicted_score'],y['rounded_score']])
            summary['sets'][str(essay_set)]={'status':'PASS','score_range':list(SCORE_RANGES[essay_set]),'split_counts':{k:len(v) for k,v in manifest['splits'].items()},'manifest':str(manifest_file),'manifest_sha256':sha(manifest_file),'models':pair}
            emit('Completed set '+str(essay_set))
        except Exception:
            error=__import__('traceback').format_exc();emit(error);summary['errors'].append({'essay_set':essay_set,'error':error})
        (a.report_dir/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    summary['status']='PASS' if len(summary['sets'])==8 and not summary['errors'] else 'FAIL';summary['wall_seconds']=time.perf_counter()-start
    (a.report_dir/'results.json').write_text(json.dumps(summary,indent=2)+'\n');emit('All-set outcome: '+summary['status']);log.close()
    if summary['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
