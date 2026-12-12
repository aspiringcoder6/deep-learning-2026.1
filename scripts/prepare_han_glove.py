"""Validate official GloVe100 once and extract vectors for all train-only vocabularies.
Download/extract commands are separate; this script never downloads embeddings.
"""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from essay_scoring.models.han import _sentences
from essay_scoring.data import load_training_split
from optimize_han import dump,csv_out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('reports/han-optimization-v1'))
    ap.add_argument('--file',type=Path,default=Path('data/external/glove.6B.100d.txt'))
    ap.add_argument('--url',default='existing local file; original download source unverified')
    ap.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);ap.add_argument('--allow-extra-unk',action='store_true');args=ap.parse_args()
    vocabs=json.loads((args.out/'vocabularies.json').read_text());needed=set(w for v in vocabs.values() for w in v)
    required={};seen=set();rows=0;malformed=[];duplicates=[];nonfinite=[];reserved_rows=[];digest=hashlib.sha256();tick=time.perf_counter()
    with args.file.open('rb') as file:
        for line in file:
            digest.update(line);rows+=1
            parts=line.decode('utf8').strip().split(maxsplit=1)
            if len(parts)!=2:malformed.append(rows);continue
            word,raw=parts;vector=np.fromstring(raw,sep=' ',dtype=np.float32)
            if len(vector)!=100:malformed.append(rows);continue
            if not np.isfinite(vector).all():nonfinite.append(rows)
            if word in seen:duplicates.append(word)
            seen.add(word)
            if word=='<unk>':reserved_rows.append(rows)
            if word in needed and word!='<unk>':required[word]=vector.copy()
    validation={'file':str(args.file),'url':args.url,'sha256':digest.hexdigest(),'rows':rows,'unique_tokens':len(seen),
                'dimension':100,'malformed_rows':malformed,'duplicate_tokens':duplicates,'nonfinite_rows':nonfinite,
                'required_union_size':len(needed),'found_required_tokens':len(required),'scan_seconds':time.perf_counter()-tick,
                'scan_count_this_execution':1,'prior_validation_scan':(args.out/'glove_validation.json').exists(),'seeds':args.seeds,
                'reserved_extra_unk_rows':reserved_rows,'lexical_vectors':len(seen)-len(reserved_rows),
                'extra_unk_policy':'exclude explicit final <unk> lookup; preserve downloaded source, HAN UNK remains deterministic random'}
    valid_count=rows==400000 and not reserved_rows or args.allow_extra_unk and rows==400001 and reserved_rows==[400001]
    validation['verified_expected_400000_lexical_vectors']=bool(valid_count)
    dump(args.out/('glove_validated_view.json' if args.allow_extra_unk else 'glove_validation.json'),validation)
    if not valid_count or malformed or duplicates or nonfinite:raise ValueError('GloVe validation failed; archive must be retained')
    # Save compact union cache for later seeds; never scan the original vector file again.
    cache=args.out/'glove_required_vectors.pt'
    with cache.open('xb') as file:torch.save({w:torch.from_numpy(v) for w,v in required.items()},file)
    coverage=[]
    for s,vocab in vocabs.items():
        train=load_training_split(Path('data/raw/training_set_rel3.tsv'),Path(f'data/splits/set-{s}-v1.json'),int(s))[0]['train']
        counts=Counter(w for e in train for sentence in _sentences(e.text,48,64) for w in sentence)
        coverage.append({'essay_set':int(s),'vocabulary_size':len(vocab),'matched_vocabulary':sum(w in required for w in vocab),
                         'vocabulary_coverage':sum(w in required for w in vocab)/len(vocab),
                         'token_frequency_weighted_coverage':sum(n for w,n in counts.items() if w in required)/sum(counts.values()),
                         'anonymized_vocabulary':sum(w.startswith('@') for w in vocab),
                         'anonymized_matches':sum(w.startswith('@') and w in required for w in vocab)})
        for seed in args.seeds:
            torch.manual_seed(seed);matrix=torch.nn.Embedding(len(vocab)+2,100,padding_idx=0).weight.detach().clone()
            for word,index in vocab.items():
                if word in required:matrix[index]=torch.from_numpy(required[word])
            matrix[0].zero_();path=args.out/'glove_matrices'/f'set-{s}-seed-{seed}.pt';path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as file:torch.save(matrix,file)
    csv_out(args.out/'embedding_coverage.csv',coverage)
    # A new output directory may reuse the already validated local source without downloading.
    if not (args.out/'glove_download.json').exists():
        earlier=Path('reports/han-optimization-v1/glove_download.json')
        record=json.loads(earlier.read_text()) if earlier.exists() else {}
        if record.get('vector_sha256')==digest.hexdigest():
            record={**record,'local_validated_reuse':True,'prior_provenance':str(earlier),'download_performed_this_run':False}
        else:
            record={'actual_url':args.url,'archive_sha256':None,'vector_sha256':digest.hexdigest(),
                    'raw_rows':rows,'lexical_vectors':validation['lexical_vectors'],'full_vector_scans':1,
                    'download_performed_this_run':False,'archive_removed_after_verification':False}
        dump(args.out/'glove_download.json',record)
    print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
