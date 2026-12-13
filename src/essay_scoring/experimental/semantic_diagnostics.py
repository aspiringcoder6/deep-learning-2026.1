"""Controlled diagnostics for the eight original prompts (no test essays)."""
from pathlib import Path
from statistics import mean
from essay_scoring.data import SCORE_RANGES
from essay_scoring.metrics import clip_scores, evaluate_scores

KEYWORDS = {
    1: "computers technology society", 2: "libraries books censorship",
    3: "cyclist setting journey", 4: "Saeng decision hibiscus",
    5: "memoir family mood", 6: "airship docking Empire State",
    7: "patience experience", 8: "laughter experience",
}
FRAGMENTS = {
    1: "Computers can help students learn, but they can also distract them.",
    2: "Libraries should let readers make their own choices about books.",
    3: "The setting affects the cyclist's journey.",
    4: "Saeng makes a decision at the end of the story.",
    5: "The memoir describes the family's feelings.",
    6: "The airship faced difficulties docking at the building.",
    7: "I learned how important it is to be patient.",
    8: "My friends and I laughed together.",
}

def probe_texts(essay_set: int) -> dict[str, str]:
    """Authored ungraded diagnostics; not human-scored examples."""
    base = {
        "very_short_unrelated": "She is a dog",
        "fluent_unrelated": "The dog is friendly. We walk with our dog every day. She loves playing in the park.",
        "short_topic_fragment": FRAGMENTS[essay_set],
        "keyword_repetition": " ".join([KEYWORDS[essay_set]] * 12),
        "nonwords": "วึบ qzplm xxyrrr fnoool glerp zzzvff qprx vjrrm",
    }
    sample = Path(f"demo/examples/all-sets/set-{essay_set}.txt")
    if sample.is_file():
        base["demo_reference"] = sample.read_text(encoding="utf-8").strip()
    return base

def score_metrics(actual, predicted, bounds):
    pred = clip_scores(predicted, bounds)
    result = evaluate_scores(actual, pred, bounds)
    span = bounds[1] - bounds[0]
    result["mae"] = mean(abs(a - p) for a, p in zip(actual, pred, strict=True))
    result["nmse"] = result["mse"] / span ** 2
    result["mean_prediction"] = mean(pred)
    result["mean_actual"] = mean(actual)
    return result

def probe_results(essay_set, predict):
    bounds = SCORE_RANGES[essay_set]
    probes = probe_texts(essay_set)
    values = clip_scores(predict(list(probes.values())), bounds)
    return {
        label: {"score": value, "normalized": (value - bounds[0]) / (bounds[1] - bounds[0])}
        for label, value in zip(probes, values, strict=True)
    }

def length_bins(train, validation, predicted, bounds):
    lengths = sorted(len(e.text.split()) for e in train)
    q = [lengths[int((len(lengths)-1)*x)] for x in (.25,.5,.75)]
    groups = [[] for _ in range(4)]
    for e,p in zip(validation,clip_scores(predicted,bounds),strict=True):
        b=sum(len(e.text.split())>t for t in q)
        groups[b].append((e.score,p))
    result=[]
    for i,g in enumerate(groups):
        result.append({"quartile":i+1,"count":len(g),
            "mae":mean(abs(a-p) for a,p in g) if g else None,
            "signed_error":mean(p-a for a,p in g) if g else None})
    return {"train_word_count_quartiles":q,"validation_bins":result}
