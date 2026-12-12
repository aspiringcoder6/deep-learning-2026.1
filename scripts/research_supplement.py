"""Supplementary diagnostics; run after research_diagnostics.py with --out matching its output directory."""
import argparse
import csv,io,json,re,hashlib,math
from collections import Counter
from pathlib import Path
from essay_scoring.data import load_training_split,SCORE_RANGES,canonical_text
from essay_scoring.models.han import WORD
parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,default=Path('reports/research-v1')); args=parser.parse_args()
p=args.out; raw=Path('data/raw/training_set_rel3.tsv').read_bytes(); rows=list(csv.DictReader(io.StringIO(raw.decode('latin1')),delimiter='\t')); byid={int(r['essay_id']):r for r in rows}
# Alternative is diagnostic only: map defined C1 bytes as cp1252 and preserve undefined bytes.
def diagnostic_decode(t):
 out=[]
 for c in t:
  if 128<=ord(c)<=159:
   try:c=c.encode('latin1').decode('cp1252')
   except UnicodeDecodeError:pass
  out.append(c)
 return ''.join(out)
extra={}
for s in SCORE_RANGES:
 split,_=load_training_split(Path('data/raw/training_set_rel3.tsv'),Path(f'data/splits/set-{s}-v1.json'),s)
 es=split['train']+split['validation']; texts=[e.text for e in es]
 counts=Counter(canonical_text(t) for t in texts); exact=Counter(texts)
 altered=[t for t in texts if WORD.findall(t.casefold())!=WORD.findall(diagnostic_decode(t).casefold())]
 extra[s]={'scope':'train+validation only','literal_duplicate_excess':sum(c-1 for c in exact.values()),'canonical_duplicate_excess_after_cleaning':sum(c-1 for c in counts.values()),'essays_with_C1_controls':sum(any(128<=ord(c)<=159 for c in t) for t in texts),'tokenization_changed_by_diagnostic_C1_mapping':len(altered),'raw_conflicting_duplicate_ids_from_manifest':json.loads(Path(f'data/splits/set-{s}-v1.json').read_text())['audit']['conflicting_score_essay_ids']}
(p/'supplementary_audit.json').write_text(json.dumps(extra,indent=2)+'\n')
# Check recorded/reloaded validation metrics on CPU, allowing accelerator rounding differences.
m=json.loads((p/'validation_metrics.json').read_text()); prov=json.loads((p/'provenance.json').read_text()); checks=[]
for s in m:
 for model in ('ridge','han'):
  old=prov[s][model]['validation_metrics_recorded']; new=m[s][model]; checks.append({'set':s,'model':model,'mse_delta':abs(new['mse']-old['mse']),'qwk_delta':abs(new['qwk']-old['qwk'])})
  assert abs(new['mse']-old['mse'])<1e-3
 assert abs(m[s]['han']['nmse']-m[s]['han']['mse']/(SCORE_RANGES[int(s)][1]-SCORE_RANGES[int(s)][0])**2)<1e-12
hard=list(csv.DictReader((p/'hard_samples.csv').open())); val=list(csv.DictReader((p/'validation_predictions.csv').open())); assert len(val)==1294
assert all(int(r['essay_id']) in json.loads(Path(f'data/splits/set-{r["essay_set"]}-v1.json').read_text())['splits']['validation'] for r in hard)
(p/'verification.json').write_text(json.dumps({'validation_rows':len(val),'hard_rows':len(hard),'all_hard_samples_validation_only':True,'metric_reproduction':checks},indent=2)+'\n')
# Text-free, reproducible observations for hard representative validation samples.
reps=[]
for s in ('8','2','3'):
 candidates=sorted([r for r in hard if r['essay_set']==s],key=lambda r:-float(r['normalized_error']))[:2]
 for r in candidates:
  t=byid[int(r['essay_id'])]['essay']; tokens=WORD.findall(t.casefold()); sentences=[x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+',t) if x.strip()]
  reps.append({**r,'observable_sentence_count':len(sentences),'distinct_token_fraction':len(set(tokens))/max(1,len(tokens)),'repeated_exact_sentences':sum(n-1 for n in Counter(sentences).values()),'C1_control_count':sum(128<=ord(c)<=159 for c in t)})
(p/'representative_samples.json').write_text(json.dumps(reps,indent=2)+'\n')
print(json.dumps(extra,indent=2)); print('representatives',json.dumps(reps,indent=2))
