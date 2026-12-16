"""Local assigned readings and passages to check against an essay."""

from pathlib import Path

from essay_scoring.contextual.inputs import SourceRetriever, input_spans
from essay_scoring.contextual.source_evidence import SOURCE_SETS, retrieve_claims
from essay_scoring.prompts import SOURCE_URL

DEFAULT_SOURCE_DIR = Path("data/external/asap-plus-plus/context/normalized/sources")


def assigned_reading(source_dir, essay_set, essay=None):
    if essay_set not in SOURCE_SETS:
        raise ValueError("Choose a source-based prompt (3–6).")
    try:
        source = (source_dir / f"Prompt-{essay_set}.txt").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        source = ""

    result = {"essay_set": essay_set, "source_url": SOURCE_URL, "text": source or None, "matches": []}
    if not source or essay is None:
        return result

    windows = [
        {"start": start, "end": end, "text": source[start:end]}
        for start, end in input_spans(source)
    ]
    retriever = SourceRetriever(None, {"source_text": source, "prompt": ""}, None,
                                windows=windows, prompt_weight=0)
    # Keep matching work bounded while retaining exact offsets in the reviewed essay.
    essay_spans = input_spans(essay)[:30]
    claims = retrieve_claims(retriever, essay[:essay_spans[-1][1]]) if essay_spans else []
    matches = sorted(
        ((claim, claim["evidence"][0]) for claim in claims),
        key=lambda match: (-match[1]["retrieval_score"], match[0]["span"][0]),
    )
    used = set()
    for claim, excerpt in matches:
        span = (excerpt["start"], excerpt["end"])
        if span in used:
            continue
        used.add(span)
        result["matches"].append({
            "essay_span": claim["span"],
            "source_span": span,
        })
        if len(result["matches"]) == 3:
            break
    return result
