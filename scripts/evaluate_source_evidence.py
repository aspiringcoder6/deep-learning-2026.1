"""Compare claim-level NLI evidence against the fixed residual–contextual blend."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from compare_contextual_validation import target_predictions
from compare_semantic_experiments import quality_comparison, read_pairs, read_pred
from essay_scoring.contextual.inputs import InputConfig, SourceRetriever
from essay_scoring.contextual.predictor import batch_predictions, load_review_run, make_review_record
from essay_scoring.contextual.schema import PreparedBundle, sha256_file
from essay_scoring.contextual.source_evidence import (
    SOURCE_SETS, TOP_K, CONTRADICTION_THRESHOLD, ENTAILMENT_VETO,
    MAX_NORMALIZED_PENALTY, NLI_CACHE, NLI_REVISION, adjusted_score, load_evidence,
)
from essay_scoring.contextual.training import amp_factory, choose_device, read_json
from essay_scoring.data import SCORE_RANGES
from essay_scoring.experimental.residual_traits import ResidualPredictor

NLI = ROOT / NLI_CACHE / NLI_REVISION


def challenge_rows(path, contexts):
    spec = read_json(path)
    cases = spec["cases"]
    ids = {case["id"] for case in cases}
    if len(ids) != len(cases) or {c["essay_set"] for c in cases} != set(SOURCE_SETS):
        raise ValueError("Expected unique challenge IDs covering sets 3–6")
    for case in cases:
        essay_set = case["essay_set"]
        source = contexts[f"asap1_{essay_set}"]["source_text"]
        anchor = case["anchor"]
        if not anchor or source.count(anchor) != 1:
            raise ValueError(f'Missing or ambiguous source anchor for {case["id"]}')
        start = source.index(anchor)
        supported, contradicted = case["supported"], case["contradicted"]
        extra = case["extension"]
        answers = {
            "equal_length_supported": f"{supported} {extra}",
            "short_supported": supported,
            "longer_contradicted": f"{contradicted} {extra}",
        }
        sizes = {key: len(text.split()) for key, text in answers.items()}
        if not sizes["short_supported"] < sizes["equal_length_supported"] == sizes["longer_contradicted"]:
            raise ValueError(f'Challenge length control failed for {case["id"]}')
        yield case, answers, [start, start + len(anchor)]


def write_review(path, challenge):
    review_fields = (
        "pair_id", "essay_set", "response_a", "response_b", "rater_1_a", "rater_1_b",
        "rater_2_a", "rater_2_b", "adjudicated_a", "adjudicated_b", "notes",
    )
    rng = Random(42)
    rows = []
    for case, answers, _ in challenge:
        for j, version in enumerate(("equal_length_supported", "short_supported"), start=1):
            options = [answers[version], answers["longer_contradicted"]]
            rng.shuffle(options)
            rows.append({
                "pair_id": f'{case["id"]}-{j}', "essay_set": case["essay_set"],
                "response_a": options[0], "response_b": options[1],
            })
    rng.shuffle(rows)
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=review_fields)
        writer.writeheader()
        writer.writerows(rows)


def hits(windows, gold):
    return any(start <= gold[0] and gold[1] <= end for start, end in windows)


@torch.inference_mode()
def evaluate_challenge(args, challenge, model, collator, amp, evidence, config):
    by_set = {
        s: ResidualPredictor(args.residual, args.bundle, s) for s in SOURCE_SETS
    }
    original = {
        s: SourceRetriever(collator.builder.tokenizer, collator.contexts[f"asap1_{s}"], config)
        for s in SOURCE_SETS
    }
    rows = []
    for case, answers, gold in challenge:
        essay_set = case["essay_set"]
        head = f"asap1_{essay_set}"
        low, high = SCORE_RANGES[essay_set]
        bounds = (low, high)
        names, texts = zip(*answers.items())
        residual = by_set[essay_set].predict(list(texts), essay_set)
        records = [make_review_record(text, essay_set) for text in texts]
        out, _ = batch_predictions(model, collator, records, head, amp)
        contextual = [low + (high - low) * p for p in out["scores"][head].tolist()]
        fixed = dict(zip(names, ((a + b) / 2 for a, b in zip(residual, contextual, strict=True)), strict=True))
        results = dict(zip(names, evidence.score([(essay_set, text) for text in texts]), strict=True))
        adjusted = {name: adjusted_score(fixed[name], bounds, result["signal"]) for name, result in results.items()}
        retrieval = {}
        for name, claim in (("equal_length_supported", case["supported"]), ("longer_contradicted", case["contradicted"])):
            full = original[essay_set].retrieve(answers[name], TOP_K)
            full_spans = [[hit["start"], hit["end"]] for hit in full]
            claim_rows = results[name]["claims"]
            first = next((row for row in claim_rows if row["claim_span"] == [0, len(claim)]), None)
            claim_spans = [item["source_span"] for item in first["evidence"]] if first else []
            retrieval[name] = {
                "original_top1": hits(full_spans[:1], gold), "original_top3": hits(full_spans, gold),
                "claim_top1": hits(claim_spans[:1], gold), "claim_top3": hits(claim_spans, gold),
            }
        rows.append({
            "id": case["id"], "essay_set": essay_set, "gold_source_span": gold, "retrieval": retrieval,
            "scores": {"fixed_blend": fixed, "with_evidence": adjusted}, "evidence": results,
        })
    return rows


def challenge_summary(rows):
    summary = {}
    for name in ("fixed_blend", "with_evidence"):
        counts = {}
        for kind in ("equal_length_supported", "short_supported"):
            gaps = [row["scores"][name][kind] - row["scores"][name]["longer_contradicted"] for row in rows]
            counts[kind] = {"correct": sum(gap > 0 for gap in gaps), "ties": sum(gap == 0 for gap in gaps),
                            "total": len(gaps), "mean_margin": mean(gaps)}
        summary[name] = counts
    return {
        "rank": summary,
        "retrieval_gold_anchor_hits": {
            name: sum(item[name] for row in rows for item in row["retrieval"].values())
            for name in ("original_top1", "original_top3", "claim_top1", "claim_top3")
        },
        "retrieval_queries": 2 * len(rows),
        "flagged": {
            variant: sum(row["evidence"][variant]["signal"] > 0 for row in rows)
            for variant in ("equal_length_supported", "short_supported", "longer_contradicted")
        },
    }


def evaluate_validation(args, data, evidence):
    docs = data.rows("target", "validation")
    docs = {(r["essay_set"], int(r["id"].split(":")[-1])): r for r in docs}
    actual = {k: r["score_labels"][f"asap1_{k[0]}"] for k, r in docs.items()}
    length = {k: len(r["text"].split()) for k, r in docs.items()}
    residual = read_pred(args.residual / "validation_predictions.csv")
    contextual = target_predictions(args.run / "finetune/best_validation_predictions.jsonl")
    for scores in (residual, contextual):
        if scores.keys() != actual.keys() or any(scores[k][0] != actual[k] for k in actual):
            raise ValueError("Base predictions differ from the prepared validation rows")
    fixed = {k: (y, (residual[k][1] + contextual[k][1]) / 2) for k, y in actual.items()}
    adjusted = fixed.copy()
    flags = {s: 0 for s in SOURCE_SETS}
    keys = [key for key in actual if key[0] in SOURCE_SETS]
    for start in range(0, len(keys), 24):
        group = keys[start:start + 24]
        result = evidence.score([(s, docs[s, eid]["text"]) for s, eid in group])
        for (s, eid), row in zip(group, result, strict=True):
            signal = row["signal"]
            flags[s] += signal > 0
            label, score = fixed[s, eid]
            adjusted[s, eid] = (label, adjusted_score(score, SCORE_RANGES[s], signal))
        print(f"Source validation {min(len(keys), start + len(group))}/{len(keys)}", flush=True)
    pairs = read_pairs(args.pairs)
    metrics = {name: quality_comparison(p, actual, length, pairs) for name, p in (
        ("fixed_blend", fixed), ("with_evidence", adjusted),
    )}
    for model in metrics.values():
        model["source_macro"] = {
            name: mean(model["sets"][str(essay_set)][name] for essay_set in SOURCE_SETS)
            for name in model["macro"]
        }
    return {"validation_essays": len(actual), "source_validation_essays": len(keys),
            "flagged_by_prompt": flags, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"outputs/contextual-aes-nli-frozen-v1")
    parser.add_argument("--prepared", type=Path, default=ROOT/"data/processed/contextual-v1")
    parser.add_argument("--bundle", type=Path, default=ROOT/"outputs/application/selected-v1")
    parser.add_argument("--residual", type=Path, default=ROOT/"outputs/semantic-experiments/residual-seed42-v1")
    parser.add_argument("--pairs", type=Path, default=ROOT/"reports/han-optimization-v1/length_matched_pairs.csv")
    parser.add_argument("--challenge", type=Path, default=ROOT/"configs/source-evidence-challenge-v1.json")
    parser.add_argument("--nli", type=Path, default=NLI)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto", choices=("auto", "fp32", "fp16", "bf16"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--challenge-only", action="store_true")
    parser.add_argument("--review-out", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for path in (args.out, args.review_out):
        if path and path.exists():
            raise FileExistsError(path)
    torch.set_num_threads(2)
    device, precision = choose_device(args.device, args.precision)
    amp = amp_factory(device, precision)
    prepared = PreparedBundle(args.prepared)
    settings = read_json(args.run/"run_config.json")["identity"]
    if prepared.manifest_sha256 != settings["prepared_manifest_sha256"]:
        raise ValueError("Validation bundle differs from the contextual run")
    contexts = read_json(args.run/"contexts.json")
    challenge = list(challenge_rows(args.challenge, contexts))
    config = InputConfig(**settings["settings"]["input"])
    model, collator, _, best = load_review_run(args.run, device)
    evidence = load_evidence(args.nli, contexts, config, device, amp, args.batch_size)
    rows = evaluate_challenge(args, challenge, model, collator, amp, evidence, config)
    del model, collator
    validation = None if args.challenge_only else evaluate_validation(args, prepared, evidence)
    report = {
        "scope": "Validation scoring and newly authored controlled pairs. No human judgments on authored pairs yet.",
        "provenance": {
            "checkpoint_sha256": best["checkpoint_sha256"], "validation_manifest_sha256": prepared.manifest_sha256,
            "contextual_validation_predictions_sha256": sha256_file(args.run/"finetune/best_validation_predictions.jsonl"),
            "residual_validation_predictions_sha256": sha256_file(args.residual/"validation_predictions.csv"),
            "challenge_sha256": sha256_file(args.challenge), "nli_checkpoint": str(args.nli.name),
            "device": device.type, "precision": precision,
        },
        "policy": {"top_k": TOP_K, "contradiction_threshold": CONTRADICTION_THRESHOLD,
                   "entailment_veto": ENTAILMENT_VETO, "max_normalized_penalty": MAX_NORMALIZED_PENALTY},
        "challenge": {"summary": challenge_summary(rows), "cases": rows},
        "validation": validation,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    if args.review_out:
        args.review_out.parent.mkdir(parents=True, exist_ok=True)
        write_review(args.review_out, challenge)
    print(json.dumps(report["challenge"]["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
