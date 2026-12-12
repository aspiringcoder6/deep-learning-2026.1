"""Additional fixed validation robustness sample after preliminary selection; no training."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from essay_scoring.data import SCORE_RANGES
from essay_scoring.models.han import WORD
from essay_scoring.experimental.robustness import sample_validation,probes,evaluate_suite
from essay_scoring.experimental.semantic_han import restore,predict
from optimize_han import split_for,dump,csv_out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('reports/han-optimization-v1'));args=ap.parse_args();torch.set_num_threads(2)
    selection=json.loads((args.out/'preliminary_screening.json').read_text())
    finalists=selection['finalists'];old=json.loads((args.out/'robustness_inputs.json').read_text())
    all_inputs=[];summary=[];overlap=[]
    for s,bounds in SCORE_RANGES.items():
        split=split_for(s);train,val=split['train'],split['validation'];selected=sample_validation(val,train,bounds,n=12,seed=20261212)
        keywords=[w for w,_ in Counter(w for e in train for w in WORD.findall(e.text.casefold()) if len(w)>4 and not w.startswith('@')).most_common(10)]
        inputs=[]
        for e in selected:
            for name,(text,eligible,preserving) in probes(e.text,keywords,107+e.essay_id).items():
                inputs.append({'essay_set':s,'essay_id':e.essay_id,'transformation':name,'eligible':eligible,'changed':text!=e.text,
                   'quality_preserving_intent':preserving,'text':text,'input_sha256':hashlib.sha256(text.encode()).hexdigest()})
        all_inputs+=inputs
        old_ids={r['essay_id'] for r in old if r['essay_set']==s};new_ids={e.essay_id for e in selected}
        overlap.append({'essay_set':s,'old_sample_n':len(old_ids),'new_sample_n':len(new_ids),'overlap_ids':sorted(old_ids&new_ids)})
        for experiment in ['H00']+finalists:
            for seed in (42,43,44):
                path=args.out/'checkpoints'/f'{experiment}-set-{s}-seed-{seed}.pt'
                if not path.exists():continue
                checkpoint=torch.load(path,weights_only=True);model=restore(checkpoint)
                rows,metrics=evaluate_suite(inputs,lambda texts:predict(model,checkpoint['vocabulary'],texts,bounds),bounds)
                csv_out(args.out/'finalist_robustness_predictions'/f'{experiment}-set-{s}-seed-{seed}.csv',rows)
                for family,values in metrics.items():
                    valid=[r for r in rows if r['transformation']==family and r['eligible'] and r['changed']]
                    scores=[(r['modified_prediction']-bounds[0])/(bounds[1]-bounds[0]) for r in valid]
                    summary.append({'experiment':experiment,'essay_set':s,'seed':seed,'transformation':family,**values,
                                    'mean_absolute_normalized_score':sum(scores)/len(scores) if scores else None})
    dump(args.out/'finalist_robustness_inputs.json',all_inputs)
    dump(args.out/'finalist_sample_overlap.json',{'sampling_seed':20261212,'overlap':overlap,'used_for_hyperparameter_selection':False})
    csv_out(args.out/'finalist_robustness_summary.csv',summary)


if __name__=='__main__':main()
