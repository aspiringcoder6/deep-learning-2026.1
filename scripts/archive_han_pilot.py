"""Preserve an invalidated *new* run before a corrected rerun; never overwrites."""
import argparse
import hashlib
from pathlib import Path
from optimize_han import dump


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('reports/han-optimization-v1'))
    ap.add_argument('--key',required=True);ap.add_argument('--reason',required=True);args=ap.parse_args()
    key=args.key
    result=args.out/'results'/f'{key}.json'
    if not result.exists():raise FileNotFoundError(result)
    destination=args.out/'pilots'/key;destination.mkdir(parents=True,exist_ok=False)
    relocated=[]
    for directory in ('checkpoints','experiment_configs','results','training_histories','validation_predictions','robustness_predictions','abnormal_diagnostics'):
        for source in (args.out/directory).glob(key+'.*'):
            target=destination/directory/source.name;target.parent.mkdir(parents=True,exist_ok=True)
            digest=hashlib.sha256(source.read_bytes()).hexdigest();source.rename(target)
            assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
            relocated.append({'original_path':str(source),'preserved_path':str(target),'sha256':digest})
    dump(destination/'relocation.json',{'reason':args.reason,'artifacts':relocated,'original_bytes_preserved':True})


if __name__=='__main__':main()
