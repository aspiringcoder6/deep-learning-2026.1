"""Aggregate saved validation-only HAN experiments and paired uncertainty."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr,spearmanr
from essay_scoring.data import SCORE_RANGES
from optimize_han import dump,csv_out,split_for,metrics,corr

FIELDS=('experiment_id','essay_set','seed','qwk','mse','nmse','mae','nmae','pairwise_accuracy','pair_count',
        'prediction_length_correlation','residual_length_correlation','repetition_inflation_rate',
        'gibberish_mean_normalized_score','parameter_count','trainable_parameter_count','train_seconds','inference_latency_ms','model_size_mib','checkpoint_path',
        'prediction_ties','prediction_length_spearman','residual_length_spearman')


def aggregate(root):
    results=[json.loads(p.read_text()) for p in sorted((root/'results').glob('*.json'))]
    comparison=[];robust=[];macros=[]
    for r in results:
        row={'experiment_id':r['experiment'],'essay_set':r['essay_set'],'seed':r['seed'],**r['metrics']}
        row.update({k:r[k] for k in FIELDS if k in r});comparison.append(row)
        for name,values in r['robustness'].items():
            robust.append({'experiment_id':r['experiment'],'essay_set':r['essay_set'],'seed':r['seed'],'transformation':name,
                          **{k:v for k,v in values.items() if k!='normalized_score_quantiles'},
                          **{f'normalized_score_p{int(q*100)}':(values.get('normalized_score_quantiles') or {}).get(str(q)) for q in (.5,.9,.95)}})
    for experiment,seed in sorted({(r['experiment'],r['seed']) for r in results}):
        group=[r for r in results if r['experiment']==experiment and r['seed']==seed]
        row={'experiment_id':experiment,'seed':seed,'sets_completed':len(group)}
        for key in ('qwk','mse','nmse','mae','nmae','pairwise_accuracy','repetition_inflation_rate','gibberish_mean_normalized_score'):
            vals=[r['metrics'][key] if key in r['metrics'] else r[key] for r in group]
            row[key]=float(np.mean([v for v in vals if v is not None]))
        row['train_seconds_total']=sum(r['train_seconds'] for r in group);macros.append(row)
    return results,comparison,robust,macros


def bootstrap(root,results,experiment,seed=42,n=1000):
    rng=np.random.default_rng(42);differences={'nmse':[],'qwk':[],'pairwise_accuracy':[]}
    pooled={}
    by_set={s:{key:[] for key in differences} for s in range(1,9)}
    pairs=json.loads((root/'validation_pairs.json').read_text())
    for s in range(1,9):
        a=list(csv.DictReader((root/'validation_predictions'/f'H00-set-{s}-seed-{seed}.csv').open()))
        b=list(csv.DictReader((root/'validation_predictions'/f'{experiment}-set-{s}-seed-{seed}.csv').open()))
        assert [r['essay_id'] for r in a]==[r['essay_id'] for r in b]
        pooled[s]=(np.array([int(r['actual']) for r in a]),np.array([float(r['prediction']) for r in a]),np.array([float(r['prediction']) for r in b]))
    for repeat in range(n):
        per_set={k:[] for k in differences}
        for s,(y,a,b) in pooled.items():
            ids=rng.integers(0,len(y),len(y));width=SCORE_RANGES[s][1]-SCORE_RANGES[s][0]
            nmse_delta=float(np.mean(((b-y)**2-(a-y)**2)[ids])/width**2)
            per_set['nmse'].append(nmse_delta);by_set[s]['nmse'].append(nmse_delta)
            ma=metrics(y[ids].tolist(),a[ids].tolist(),SCORE_RANGES[s]);mb=metrics(y[ids].tolist(),b[ids].tolist(),SCORE_RANGES[s])
            if ma['qwk'] is not None and mb['qwk'] is not None:
                per_set['qwk'].append(mb['qwk']-ma['qwk']);by_set[s]['qwk'].append(mb['qwk']-ma['qwk'])
            # Vertex/essay bootstrap: reuse counts shared across every pair incident on an essay.
            multiplicity=np.bincount(ids,minlength=len(y));pa=pairs[str(s)]['pairs'];denom=0;delta=0.
            for p in pa:
                h,l=p['high_index'],p['low_index'];weight=int(multiplicity[h])*int(multiplicity[l])
                denom+=weight;delta+=weight*(float(b[h]>b[l]+1e-8)-float(a[h]>a[l]+1e-8))
            if denom:
                per_set['pairwise_accuracy'].append(delta/denom);by_set[s]['pairwise_accuracy'].append(delta/denom)
        for key in differences:differences[key].append(float(np.mean(per_set[key])))
    return {'experiment':experiment,'seed':seed,'resamples':n,'bootstrap_seed':42,
            'method':'within-set paired essay resampling; pair accuracy uses shared vertex multiplicity product, not independent edge resampling',
            'conditional_on_frozen_pairs_and_validation_selection':True,
            'intervals_95pct_delta_variant_minus_H00':{key:np.quantile(v,[.025,.975]).tolist() for key,v in differences.items()},
            'by_set_intervals_95pct':{s:{key:np.quantile(v,[.025,.975]).tolist() if v else None for key,v in values.items()} for s,values in by_set.items()}}


def shortlist(root,macros):
    screen=[r for r in macros if r['seed']==42 and r['sets_completed']==8]
    base=next(r for r in screen if r['experiment_id']=='H00');candidates=[];decisions=[]
    for r in screen:
        if r['experiment_id']=='H00':continue
        tests={'qwk_up':r['qwk']>base['qwk'],'nmse_down':r['nmse']<base['nmse'],
               'pairwise_not_worse_gt_1pp':r['pairwise_accuracy']>=base['pairwise_accuracy']-.01,
               'repetition_not_worse_gt_2pp':r['repetition_inflation_rate']<=base['repetition_inflation_rate']+.02,
               'gibberish_not_worse_gt_2pct_range':r['gibberish_mean_normalized_score']<=base['gibberish_mean_normalized_score']+.02,
               'one_abnormal_metric_improves':r['repetition_inflation_rate']<base['repetition_inflation_rate'] or r['gibberish_mean_normalized_score']<base['gibberish_mean_normalized_score']}
        passed=all(tests.values());decisions.append({'experiment':r['experiment_id'],'criteria':tests,'preliminary_pass':passed})
        if passed:candidates.append(r)
    chosen=[r['experiment_id'] for r in sorted(candidates,key=lambda r:r['nmse'])[:2]]
    return {'criteria_timing':'defined before all branches completed; screening, not significance or production promotion',
            'decisions':decisions,'finalists':chosen,'control':'H00','seeds_to_repeat':[43,44] if chosen else []}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['screen','final']);ap.add_argument('--out',type=Path,default=Path('reports/han-optimization-v1'));args=ap.parse_args()
    results,comparison,robust,macros=aggregate(args.out)
    if args.stage=='screen':
        dump(args.out/'preliminary_screening.json',shortlist(args.out,macros))
        for r in macros:print(r)
        return
    pilot_records=[]
    for path in (args.out/'pilots').glob('*/results/*.json'):
        pilot=json.loads(path.read_text());pilot_records.append(pilot)
        row={'experiment_id':pilot['experiment']+'-pilot-invisible-perturbations','essay_set':pilot['essay_set'],'seed':pilot['seed'],**pilot['metrics']}
        row.update({key:pilot[key] for key in FIELDS if key in pilot})
        row['checkpoint_path']=str(path.parent.parent/'checkpoints'/Path(pilot['checkpoint_path']).name)
        comparison.append(row)
    csv_out(args.out/'comparison.csv',[{key:r.get(key) for key in FIELDS} for r in comparison])
    dump(args.out/'pilot_runs.json',[{'key':r['key'],'metrics':r['metrics'],'train_seconds':r['train_seconds'],'included_in_model_selection':False} for r in pilot_records])
    csv_out(args.out/'macro_metrics.csv',macros);csv_out(args.out/'robustness_summary.csv',robust)
    diagnostic_rows=[]
    for experiment,seed in sorted({(r['experiment'],r['seed']) for r in results}):
        records=[]
        for path in (args.out/'abnormal_diagnostics').glob(f'{experiment}-set-*-seed-{seed}.csv'):
            records.extend(csv.DictReader(path.open()))
        for family in sorted({r['transformation'] for r in records}):
            group=[r for r in records if r['transformation']==family]
            row={'experiment':experiment,'seed':seed,'transformation':family,'n':len(group)}
            for key in ('unk_ratio','direct_pooling_unk_mass','unk_embedding_norm','document_norm','regression_logit','normalized_score','pad_embedding_norm'):
                values=[float(r[key]) for r in group]
                row[key+'_mean']=float(np.mean(values));row[key+'_median']=float(np.median(values));row[key+'_p90']=float(np.quantile(values,.9))
            row['sigmoid_saturation_fraction']=sum(float(r['normalized_score'])<=.01 or float(r['normalized_score'])>=.99 for r in group)/len(group)
            diagnostic_rows.append(row)
    csv_out(args.out/'abnormal_diagnostic_summary.csv',diagnostic_rows)
    summary={}
    for experiment in sorted({r['experiment_id'] for r in macros}):
        group=[r for r in macros if r['experiment_id']==experiment and r['sets_completed']==8]
        summary[experiment]={'seeds':[r['seed'] for r in group],
         'metrics':{key:{'mean':float(np.mean([r[key] for r in group])),
                         'sample_std':float(np.std([r[key] for r in group],ddof=1)) if len(group)>1 else None}
                    for key in ('qwk','nmse','pairwise_accuracy','repetition_inflation_rate','gibberish_mean_normalized_score')}}
    dump(args.out/'seed_stability.json',summary)
    per_set_stability=[]
    for experiment,s in sorted({(r['experiment'],r['essay_set']) for r in results}):
        group=[r for r in results if r['experiment']==experiment and r['essay_set']==s]
        row={'experiment':experiment,'essay_set':s,'seeds':';'.join(str(r['seed']) for r in group),'n_seeds':len(group)}
        for key in ('qwk','mse','nmse','mae','nmae','pairwise_accuracy','repetition_inflation_rate','gibberish_mean_normalized_score'):
            values=[r['metrics'][key] if key in r['metrics'] else r[key] for r in group]
            row[key+'_mean']=float(np.mean(values));row[key+'_sample_std']=float(np.std(values,ddof=1)) if len(values)>1 else None
        per_set_stability.append(row)
    csv_out(args.out/'per_set_seed_stability.csv',per_set_stability)
    for experiment in json.loads((args.out/'preliminary_screening.json').read_text())['finalists']:
        dump(args.out/'bootstrap'/f'{experiment}-seed42.json',bootstrap(args.out,results,experiment))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
