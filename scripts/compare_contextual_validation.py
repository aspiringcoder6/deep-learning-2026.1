"""Compare completed contextual scores on identical, frozen validation IDs.

The 50/50 blend is a fixed diagnostic, not a tuned/deployed ensemble. No
original held-out test data, new training, or checkpoint selection is involved.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
from compare_semantic_experiments import quality_comparison, read_pairs, read_pred
from essay_scoring.contextual.schema import PreparedBundle, sha256_file
from essay_scoring.data import SCORE_RANGES


def target_predictions(path):
    predictions = {}
    with path.open(encoding='utf8') as file:
        for line in file:
            row = json.loads(line)
            domain, s, eid = row['id'].split(':')
            key = (int(s), int(eid))
            if domain != 'target' or row['head'] != f'asap1_{s}' or key in predictions:
                raise ValueError('Invalid or duplicate target validation prediction')
            predictions[key] = (int(row['actual']), float(row['prediction']))
    return predictions


def compare_bootstrap(models, actual, comparison, count, seed=42):
    """Paired samples within each prompt; conditional on validation selection."""
    rng = np.random.default_rng(seed)
    comparisons = [('contextual', 'residual'), ('contextual', 'han'), ('fixed_blend', 'residual')]
    differences = {key: {'qwk': [], 'nmse': []} for key in comparisons}
    for s, (lo, hi) in SCORE_RANGES.items():
        keys = sorted(k for k in actual if k[0] == s)
        labels = np.asarray([actual[k] for k in keys], dtype=np.float64)
        sample = rng.integers(0, len(keys), size=(count, len(keys)))
        y = labels[sample]
        statistics = {}
        for name in {n for a, b in comparisons for n in (a, b)}:
            scores = np.clip(np.asarray([models[name][k][1] for k in keys]), lo, hi)[sample]
            rounded = np.floor(scores + .5)
            expected = (y*y).mean(axis=1) + (rounded*rounded).mean(axis=1) - 2*y.mean(axis=1)*rounded.mean(axis=1)
            observed = ((y-rounded)**2).mean(axis=1)
            ratio = np.divide(observed, expected, out=np.full(count, np.nan), where=expected>0)
            statistics[name] = {'qwk': 1-ratio, 'nmse': ((y-scores)**2).mean(axis=1)/(hi-lo)**2}
        for key in comparisons:
            for metric in ('qwk','nmse'):
                differences[key][metric].append(statistics[key[0]][metric]-statistics[key[1]][metric])
    result = {}
    for key, metrics in differences.items():
        result['-'.join(key)] = {}
        for metric, values in metrics.items():
            macro = np.nanmean(np.stack(values), axis=0)
            macro = macro[np.isfinite(macro)]
            result['-'.join(key)][metric] = {
                'observed_delta': comparison[key[0]]['macro'][metric]-comparison[key[1]]['macro'][metric],
                'ci95': np.quantile(macro, [.025,.975]).tolist(), 'replicates': len(macro)}
    return {'scope':'Conditional paired validation bootstrap, not independent test confidence intervals',
            'seed':seed,'n_bootstrap':count,'comparisons':result}


def passage_diagnostics(metrics):
    matrix = np.asarray(metrics['effectiveness']['confusion'], dtype=float)
    n = matrix.sum(); labels = metrics['effectiveness_labels']; classes = {}
    for i, label in enumerate(labels):
        support = matrix[i].sum(); predicted = matrix[:,i].sum(); tp=matrix[i,i]
        precision = tp/predicted if predicted else 0.; recall = tp/support if support else 0.
        classes[label] = {'support':int(support),'predicted':int(predicted),'precision':float(precision),
                          'recall':float(recall),'f1':float(2*precision*recall/(precision+recall)) if precision+recall else 0.}
    return {'scope':'External PERSUADE validation only, not original-prompt passage labels',
            'accuracy':metrics['effectiveness']['accuracy'],'macro_f1':metrics['effectiveness']['macro_f1'],
            'majority_class_accuracy':float(matrix.sum(axis=1).max()/n),'classes':classes,
            'role_macro_f1':metrics['role']['macro_f1'],'confusion':matrix.astype(int).tolist()}


def challenge_summary(previous, challenge):
    by_set = {c['essay_set']:c for c in previous['residual']['cases']}
    fixed = []
    for c in challenge['cases']:
        s = c['essay_set']; old = by_set[s]
        blend = {k:.5*(old[k]+c['raw_scores'][k]) for k in ('good','fragment','wrong')}
        fixed.append({'essay_set':s,'scores':blend,'good_over_fragment':blend['good']>blend['fragment'],
                      'good_over_wrong':blend['good']>blend['wrong']})
    return {'scope':'Authored ordering diagnostics, not calibrated human scores or a model-selection criterion',
            **{name:{'correct_orders':v['correct_orders'],'total_orders':v['total_orders'],
                     'correct_vs_long_wrong_source':v['correct_vs_long_wrong_source']} for name,v in previous.items()},
            'contextual':{'correct_orders':challenge['original_correct_orders'],'total_orders':challenge['original_total_orders'],
                          'correct_vs_long_wrong_source':challenge['correct_vs_long_wrong_source'],
                          'correct_vs_tiny_unrelated':challenge['correct_vs_tiny_unrelated'],
                          'correct_vs_repetition':challenge['correct_vs_repetition']},
            'fixed_blend':{'correct_orders':sum(int(c['good_over_fragment'])+int(c['good_over_wrong']) for c in fixed),
                           'total_orders':2*len(fixed),'correct_vs_long_wrong_source':sum(c['good_over_wrong'] for c in fixed if c['essay_set'] in (3,4,5,6)),
                           'cases':fixed}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'outputs/contextual-aes-nli-frozen-v1')
    parser.add_argument('--prepared',type=Path,default=ROOT/'data/processed/contextual-v1')
    parser.add_argument('--challenge',type=Path,default=ROOT/'reports/contextual-evaluation-v1/authored-challenge.json')
    parser.add_argument('--out',type=Path,default=ROOT/'reports/contextual-evaluation-v1/post-training-comparison.json')
    parser.add_argument('--bootstrap',type=int,default=1000)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError('Choose a new report path.')
    if args.bootstrap<100:raise ValueError('Use at least 100 bootstrap replicates.')
    meta=json.loads((args.run/'run_config.json').read_text(encoding='utf8'))
    best=json.loads((args.run/'finetune/best.json').read_text(encoding='utf8'))
    done=json.loads((args.run/'finetune/complete.json').read_text(encoding='utf8'))
    if best['run_id']!=meta['run_id'] or done['best_checkpoint_sha256']!=best['checkpoint_sha256']:
        raise ValueError('Run is not complete or checkpoint metadata differs.')
    if sha256_file(args.run/'finetune/best.pt')!=best['checkpoint_sha256']:
        raise ValueError('Selected checkpoint hash differs.')
    bundle=PreparedBundle(args.prepared)
    if bundle.manifest_sha256!=meta['identity']['prepared_manifest_sha256']:
        raise ValueError('Prepared data differs from the run.')
    actual={};length={}
    for r in bundle.rows('target','validation'):
        _,s,eid=r['id'].split(':');key=(int(s),int(eid))
        actual[key]=r['score_labels'][f'asap1_{s}'];length[key]=len(r['text'].split())
    pairs=read_pairs(ROOT/'reports/han-optimization-v1/length_matched_pairs.csv')
    base=ROOT/'reports/semantic-baseline-v1/validation_predictions.csv'
    exp=ROOT/'outputs/semantic-experiments'
    predictions={'han':read_pred(base,'han'),'ridge':read_pred(base,'ridge'),
                 'shared':read_pred(exp/'robust-seed42-v1/validation_predictions.csv'),
                 'residual':read_pred(exp/'residual-seed42-v1/validation_predictions.csv'),
                 'length_debiased':read_pred(exp/'residual-debiased-seed42-v2/validation_predictions.csv'),
                 'contextual':target_predictions(args.run/'finetune/best_validation_predictions.jsonl')}
    for name, pred in predictions.items():
        if set(pred)!=set(actual) or any(pred[key][0]!=actual[key] for key in actual):
            raise ValueError(f'{name} predictions do not match the frozen validation set.')
    # Pre-specified constant mixture; no per-topic or challenge tuning.
    predictions['fixed_blend']={key:(actual[key],.5*(predictions['contextual'][key][1]+predictions['residual'][key][1])) for key in actual}
    results={name:quality_comparison(p,actual,length,pairs) for name,p in predictions.items()}
    for metric in ('qwk','nmse'):
        if abs(results['contextual']['macro'][metric]-best['metrics']['document']['macro'][metric])>1e-8:
            raise ValueError(f'Training metric {metric} did not recompute from saved predictions.')
    previous=json.loads((ROOT/'reports/semantic-comparison-v1/summary.json').read_text(encoding='utf8'))
    challenge=json.loads(args.challenge.read_text(encoding='utf8'))
    if challenge['checkpoint_sha256']!=best['checkpoint_sha256'] or challenge['run_id']!=meta['run_id']:
        raise ValueError('Challenge evaluated a different checkpoint.')
    report={'scope':'Same 1,294 prepared original validation essays and human length-matched pairs; no held-out test or new training.',
            'checkpoint_sha256':best['checkpoint_sha256'],'run_id':meta['run_id'],'validation_essays':len(actual),
            'validation_length_pairs':len(pairs),'word_count_definition':'whitespace split; matches prior comparison',
            'models':results,'passage':passage_diagnostics(best['metrics']['passage']),
            'authored_challenge':challenge_summary(previous['authored_challenge'],challenge),
            'paired_bootstrap':compare_bootstrap(predictions,actual,results,args.bootstrap),
            'fixed_blend_policy':'50% validation-selected contextual score + 50% prior residual score; diagnostic only, not a released model.'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf8') as file:json.dump(report,file,indent=2,allow_nan=False);file.write('\n')
    for name,data in results.items():
        m=data['macro'];print(f'{name:16s} QWK={m["qwk"]:.4f} NMSE={m["nmse"]:.5f} length-pair={m["length_matched_pair_accuracy"]:.3f} high-shorter={m["length_conflict_pair_accuracy"]:.3f} pred-length={m["prediction_length_corr"]:.3f}')
    print('Comparison saved:',args.out)


if __name__=='__main__':main()
