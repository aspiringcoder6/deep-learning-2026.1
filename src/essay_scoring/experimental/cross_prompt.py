"""Source-only LOPO preparation. No training or target/test loader exists here."""
from dataclasses import dataclass
from pathlib import Path
from essay_scoring.data import SCORE_RANGES, load_training_split
from essay_scoring.experimental.han import vocabulary_for


@dataclass(frozen=True)
class SourceEssay:
    essay_id: int
    source_set: int  # bookkeeping only; not a model input feature
    text: str
    normalized_score: float


def prepare_source_fold(held_out, data=Path('data/raw/training_set_rel3.tsv')):
    if held_out not in SCORE_RANGES:
        raise ValueError('Unknown target prompt')
    pooled={'train':[], 'validation':[]}
    checksums=set()
    for source,bounds in SCORE_RANGES.items():
        if source==held_out:
            continue
        split,checksum=load_training_split(data,Path(f'data/splits/set-{source}-v1.json'),source)
        checksums.add(checksum)
        for group in pooled:
            pooled[group].extend(SourceEssay(e.essay_id,source,e.text,(e.score-bounds[0])/(bounds[1]-bounds[0])) for e in split[group])
    if len(checksums)!=1:
        raise ValueError('Source dataset checksums differ')
    vocabulary=vocabulary_for(pooled['train'],48)
    return pooled,vocabulary


def denormalize_target(normalized,held_out):
    low,high=SCORE_RANGES[held_out]
    return low+max(0.,min(1.,float(normalized)))*(high-low)
