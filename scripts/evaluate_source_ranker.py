"""Fit small frozen-score adapters on source prompts and evaluate the held-out pairs."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from compare_contextual_validation import target_predictions
from compare_semantic_experiments import quality_comparison, read_pairs, read_pred
from evaluate_source_evidence import NLI, ROOT, challenge_rows, load_evidence
from essay_scoring.contextual.inputs import InputConfig
from essay_scoring.contextual.predictor import batch_predictions, load_review_run, make_review_record
from essay_scoring.contextual.schema import PreparedBundle, sha256_file
from essay_scoring.contextual.source_evidence import SOURCE_SETS, adjusted_score
from essay_scoring.contextual.training import amp_factory, choose_device, read_json
from essay_scoring.data import SCORE_RANGES
from essay_scoring.experimental.residual_traits import ResidualPredictor
from essay_scoring.experimental.source_ranker import FEATURE_ORDER, MAX_CHANGE, correct_score, evidence_features, ranker_input

SEED = 42
BASE_FEATURES = 6


def select_training(data):
    rng = Random(SEED)
    docs = {r["id"]: r for r in data.rows("target", "train") if r["essay_set"] in SOURCE_SETS}
    groups = defaultdict(list)
    for p in data.pairs("target", "train"):
        if p["kind"] == "human_length_rank" and p["positive_id"] in docs and p["negative_id"] in docs:
            groups[docs[p["positive_id"]]["essay_set"], p["higher_is_shorter"]].append(p)
    anchors = []
    pairs = []
    for s in SOURCE_SETS:
        choices = sorted(k for k, row in docs.items() if row["essay_set"] == s)
        anchors.extend(rng.sample(choices, 96))
        for shorter in (False, True):
            choices = groups[s, shorter]
            pairs.extend(rng.sample(choices, min(24, len(choices))))
    ids = set(anchors)
    ids.update(p[k] for p in pairs for k in ("positive_id", "negative_id"))
    return [docs[k] for k in sorted(ids)], anchors, pairs


def make_proxy_training(path, contexts, challenge):
    held_claims = {
        text.casefold() for case, _, _ in challenge for text in (case["supported"], case["contradicted"])
    }
    rows = []
    pairs = []
    for i, case in enumerate(read_json(path)["cases"]):
        s = case["essay_set"]
        lo, hi = case["oracle_source_offsets"]
        if s not in SOURCE_SETS or not 0 <= lo < hi <= len(contexts[f"asap1_{s}"]["source_text"]):
            raise ValueError("Invalid archived source evidence")
        claims = {item["expected"]: item["claim"] for item in case["claims"]}
        positive, negative = claims["entailment"], claims["contradiction"]
        if positive.casefold() in held_claims or negative.casefold() in held_claims:
            raise ValueError("An authored challenge claim appeared in training")
        p, n = f"proxy:{s}:{i}:supported", f"proxy:{s}:{i}:contradicted"
        for key, text in ((p, positive), (n, negative)):
            rows.append({**make_review_record(text, s), "id": key})
        pairs.append((p, n))
    return rows, pairs


@torch.inference_mode()
def predict_frozen(rows, model, collator, amp, residual_root, bundle, *, batch_size):
    results = {}
    for s in SOURCE_SETS:
        dataset = [r for r in rows if r["essay_set"] == s]
        texts = [r["text"] for r in dataset]
        residual = ResidualPredictor(residual_root, bundle, s).predict(texts, s)
        head = f"asap1_{s}"
        low, high = SCORE_RANGES[s]
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start:start + batch_size]
            out, _ = batch_predictions(model, collator, batch, head, amp)
            contextual = out["scores"][head].tolist()
            for i, (row, c) in enumerate(zip(batch, contextual, strict=True)):
                results[row["id"]] = ((residual[start + i] - low) / (high - low), c)
        print(f"Frozen base scores for set {s}: {len(dataset)}", flush=True)
    return results


def collect_evidence(rows, evidence, contexts, audit_path):
    data = {}
    audit = defaultdict(list)
    for start in range(0, len(rows), 24):
        chunk = rows[start:start + 24]
        results = evidence.score([(r["essay_set"], r["text"]) for r in chunk])
        for r, result in zip(chunk, results, strict=True):
            s, key = r["essay_set"], r["id"]
            data[key] = (evidence_features(result), result["signal"])
            if audit_path and key.startswith("target:") and s in (3, 6) and result["claims"]:
                group = (s, bool(result["signal"]))
                if len(audit[group]) < 3:
                    claim = max(result["claims"], key=lambda item: (
                        item["signal"], item["evidence"][0]["probabilities"]["contradiction"]
                    ))
                    a, b = claim["claim_span"]
                    x, y = claim["evidence"][0]["source_span"]
                    source = contexts[f"asap1_{s}"]["source_text"]
                    audit[group].append({
                        "id": key, "essay_set": s, "flagged": group[1],
                        "claim": r["text"][a:b], "evidence": source[x:y],
                        "score": r["score_labels"][f"asap1_{s}"],
                    })
        if start % 120 == 0 or start + len(chunk) == len(rows):
            print(f"Evidence features: {start + len(chunk)}/{len(rows)}", flush=True)
    if audit_path:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("x", encoding="utf8") as f:
            json.dump([item for group in audit.values() for item in group], f, ensure_ascii=False, indent=2)
    return data


def dataset_tensors(rows, base, evidence):
    x, y, offsets = [], [], []
    for r in rows:
        s, key = r["essay_set"], r["id"]
        residual, contextual = base[key]
        features, score = ranker_input(s, residual, contextual, evidence[key][0])
        x.append(features)
        offsets.append(score)
        low, high = SCORE_RANGES[s]
        y.append((r["score_labels"].get(f"asap1_{s}", low) - low) / (high - low))
    return tuple(torch.tensor(values, dtype=torch.float32) for values in (x, y, offsets))


def fit(x, y, offsets, anchors, real_pairs, proxy_pairs, *, width, rank_weight):
    weight = torch.nn.Parameter(torch.zeros(width))
    optimizer = torch.optim.Adam([weight], lr=.03)
    positive, negative, real_weights = (torch.tensor(values) for values in zip(*real_pairs))
    positive, negative = positive.long(), negative.long()
    proxy_pos, proxy_neg = (torch.tensor(values, dtype=torch.long) for values in zip(*proxy_pairs))
    for _ in range(220):
        optimizer.zero_grad()
        correction = MAX_CHANGE * torch.tanh(x[:, :width] @ weight)
        scores = offsets + correction
        grade_loss = (scores[anchors] - y[anchors]).square().mean()
        loss = grade_loss + .08 * correction.square().mean() + .001 * weight.square().sum()
        if rank_weight:
            gaps = scores[positive] - scores[negative]
            real_rank = (.1 * F.softplus(-gaps / .1) * real_weights).sum() / real_weights.sum()
            proxy_rank = .1 * F.softplus((.05 - scores[proxy_pos] + scores[proxy_neg]) / .1).mean()
            loss = loss + rank_weight * real_rank + .03 * proxy_rank
        loss.backward()
        optimizer.step()
    return weight.detach()


def validation_base(rows, residual_path, contextual_path):
    residual = read_pred(residual_path)
    contextual = target_predictions(contextual_path)
    keys = {(r["essay_set"], int(r["id"].rsplit(":", 1)[1])) for r in rows}
    if residual.keys() != keys or contextual.keys() != keys:
        raise ValueError("Saved validation predictions do not match the prepared essay IDs")
    result = {}
    for r in rows:
        s, raw = r["essay_set"], r["id"]
        key = (s, int(raw.rsplit(":", 1)[1]))
        low, high = SCORE_RANGES[s]
        if residual[key][0] != contextual[key][0] or residual[key][0] != r["score_labels"][f"asap1_{s}"]:
            raise ValueError("Saved validation grades differ")
        result[raw] = tuple((p[key][1] - low) / (high - low) for p in (residual, contextual))
    return result


def score_rows(rows, base, evidence, weights):
    x, _, offsets = dataset_tensors(rows, base, evidence)
    result = {"fixed_blend": {}, "fixed_evidence_penalty": {}, **{name: {} for name in weights}}
    adjusted = {
        name: correct_score(x, offsets, weight).tolist()
        for name, weight in weights.items()
    }
    for i, row in enumerate(rows):
        s, key = row["essay_set"], row["id"]
        lo, hi = SCORE_RANGES[s]
        fixed = lo + (hi - lo) * sum(base[key]) / 2
        result["fixed_blend"][key] = fixed
        result["fixed_evidence_penalty"][key] = adjusted_score(fixed, (lo, hi), evidence[key][1])
        for name, scores in adjusted.items():
            result[name][key] = lo + (hi - lo) * scores[i] if s in SOURCE_SETS else fixed
    return result


def compare_validation(rows, scores, pair_path):
    actual, lengths = {}, {}
    for r in rows:
        s, key = r["essay_set"], int(r["id"].rsplit(":", 1)[1])
        actual[s, key] = r["score_labels"][f"asap1_{s}"]
        lengths[s, key] = len(r["text"].split())
    pairs = read_pairs(pair_path)
    report = {}
    for name, output in scores.items():
        preds = {k: (y, output[f"target:{k[0]}:{k[1]}"]) for k, y in actual.items()}
        metrics = quality_comparison(preds, actual, lengths, pairs)
        metrics["source_macro"] = {
            k: mean(metrics["sets"][str(s)][k] for s in SOURCE_SETS)
            for k in metrics["macro"]
        }
        report[name] = metrics
    return report


def paired_intervals(rows, scores):
    """Paired percentile intervals conditional on the fitted models and validation split."""
    rng = np.random.default_rng(SEED)
    reps = 2000
    by_prompt = defaultdict(list)
    for s in SOURCE_SETS:
        items = [r for r in rows if r["essay_set"] == s]
        lo, hi = SCORE_RANGES[s]
        sample = rng.integers(0, len(items), size=(reps, len(items)))
        y = np.asarray([r["score_labels"][f"asap1_{s}"] for r in items], dtype=float)[sample]
        stats = {}
        for name, outputs in scores.items():
            raw = np.asarray([outputs[r["id"]] for r in items])[sample]
            rounded = np.floor(raw + .5)
            expect = (y * y).mean(axis=1) + (rounded * rounded).mean(axis=1) - 2 * y.mean(axis=1) * rounded.mean(axis=1)
            distance = ((y - rounded) ** 2).mean(axis=1)
            ratio = np.divide(distance, expect, out=np.full(reps, np.nan), where=expect > 0)
            stats[name] = (1 - ratio, ((y - raw) ** 2).mean(axis=1) / (hi - lo) ** 2)
        for name, (qwk, nmse) in stats.items():
            if name != "fixed_blend":
                baseline_qwk, baseline_nmse = stats["fixed_blend"]
                by_prompt[name].append((qwk - baseline_qwk, nmse - baseline_nmse))
    return {
        name: dict(zip(("qwk_delta_ci95", "nmse_delta_ci95"),
                       np.nanquantile(np.mean(values, axis=0), [.025, .975], axis=1).T.tolist(), strict=True))
        for name, values in by_prompt.items()
    }


def compare_challenge(challenge, scores):
    report = []
    for case, _, _ in challenge:
        key = case["id"]
        row = {"id": key, "essay_set": case["essay_set"], "scores": {}}
        for name, out in scores.items():
            row["scores"][name] = {
                kind: out[f"holdout:{key}:{kind}"]
                for kind in ("equal_length_supported", "short_supported", "longer_contradicted")
            }
        report.append(row)
    return {
        "cases": report,
        "counts": {
            name: {
                kind: sum(row["scores"][name][kind] > row["scores"][name]["longer_contradicted"] for row in report)
                for kind in ("equal_length_supported", "short_supported")
            }
            for name in scores
        },
    }


def compare_provisional_review(report, path):
    with path.open(encoding="utf8", newline="") as f:
        ratings = {row["case_id"]: row for row in csv.DictReader(f)}
    if set(ratings) != {case["id"] for case in report["cases"]}:
        raise ValueError("Provisional review keys do not match held-out cases")
    agreement = {}
    for model in report["counts"]:
        by_type = {}
        for short, rating_column in (("short_supported", "short_vs_longer_preference"),
                                     ("equal_length_supported", "equal_length_preference")):
            agrees = []
            for case in report["cases"]:
                expected = ratings[case["id"]][rating_column]
                if expected in ("tie", "uncertain"):
                    continue
                if expected not in ("supported", "longer_contradicted"):
                    raise ValueError(f"Invalid provisional preference {expected}")
                scores = case["scores"][model]
                gap = scores[short] - scores["longer_contradicted"]
                agrees.append(gap > 0 if expected == "supported" else gap < 0)
            by_type[short] = {"agrees": sum(agrees), "decided": len(agrees)}
        agreement[model] = by_type
    return {"scope": "Single assistant's rubric preferences. Excludes ties and uncertain cases.",
            "review_sha256": sha256_file(path), "agreement": agreement}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    p.add_argument("--nli-batch-size", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit-out", type=Path)
    p.add_argument("--provisional-review", type=Path, default=ROOT / "reports/source-ranker-v1/provisional-review.csv")
    args = p.parse_args()
    if args.nli_batch_size < 1:
        p.error("--nli-batch-size must be positive")
    for path in (args.out, args.audit_out):
        if path and path.exists():
            raise FileExistsError(path)
    torch.set_num_threads(2)
    run = ROOT / "outputs/contextual-aes-nli-frozen-v1"
    residual_root = ROOT / "outputs/semantic-experiments/residual-seed42-v1"
    bundle = ROOT / "outputs/application/selected-v1"
    challenge_path = ROOT / "configs/source-evidence-challenge-v1.json"
    proxy_path = ROOT / "reports/contextual-evaluation-v1/source-nli-probe.json"
    data = PreparedBundle(ROOT / "data/processed/contextual-v1")
    contexts = read_json(run / "contexts.json")
    identity = read_json(run / "run_config.json")["identity"]
    if identity["prepared_manifest_sha256"] != data.manifest_sha256:
        raise ValueError("Incompatible contextual run")
    train, anchors, real_pairs = select_training(data)
    validation = data.rows("target", "validation")
    if {row["id"] for row in train} & {row["id"] for row in validation}:
        raise ValueError("Training and validation overlap")
    challenge = list(challenge_rows(challenge_path, contexts))
    proxy, proxy_pairs = make_proxy_training(proxy_path, contexts, challenge)
    holdout = [
        {**make_review_record(text, c["essay_set"]), "id": f'holdout:{c["id"]}:{name}'}
        for c, answers, _ in challenge for name, text in answers.items()
    ]
    device, precision = choose_device(args.device, args.precision)
    amp = amp_factory(device, precision)
    model, collator, _, checkpoint = load_review_run(run, device)
    base = predict_frozen(train + proxy, model, collator, amp, residual_root, bundle, batch_size=4)
    base.update(predict_frozen(holdout, model, collator, amp, residual_root, bundle, batch_size=3))
    del model, collator
    base.update(validation_base(
        validation, residual_root / "validation_predictions.csv", run / "finetune/best_validation_predictions.jsonl",
    ))
    evidence = load_evidence(NLI, contexts, InputConfig(**identity["settings"]["input"]), device, amp, args.nli_batch_size)
    train_evidence = collect_evidence(train + proxy, evidence, contexts, args.audit_out)
    training = train + proxy
    x, y, offsets = dataset_tensors(training, base, train_evidence)
    index = {row["id"]: i for i, row in enumerate(training)}
    anchor_indices = [index[key] for key in anchors]
    rank_indices = [
        (index[pair["positive_id"]], index[pair["negative_id"]], 1.5 if pair["higher_is_shorter"] else 1.)
        for pair in real_pairs
    ]
    proxy_indices = [(index[a], index[b]) for a, b in proxy_pairs]
    weights = {}
    for name, width, rank_weight in (
        ("calibration_only", BASE_FEATURES, 0.0),
        ("evidence_holistic", x.shape[1], 0.0),
        ("evidence_rank", x.shape[1], .30),
    ):
        weights[name] = fit(x, y, offsets, anchor_indices, rank_indices, proxy_indices, width=width, rank_weight=rank_weight)
    print("Fitted all heads using train inputs only.", flush=True)
    target_evidence = collect_evidence(validation + holdout, evidence, contexts, None)
    scores = score_rows(validation + holdout, base, target_evidence, weights)
    report = {
        "scope": "Train-only head fitting. Existing validation and authored cases held out from fitting.",
        "training": {"essays": len(train), "holistic_anchors": len(anchors), "human_rank_pairs": len(real_pairs),
                     "archived_proxy_rank_pairs": len(proxy_pairs), "seed": SEED},
        "evaluation": {"essays": len(validation), "source_essays": sum(r["essay_set"] in SOURCE_SETS for r in validation)},
        "inputs": {"contextual_checkpoint_sha256": checkpoint["checkpoint_sha256"],
                   "prepared_manifest_sha256": data.manifest_sha256, "authored_challenge_sha256": sha256_file(challenge_path),
                   "proxy_training_source_sha256": sha256_file(proxy_path), "nli_revision": NLI.name,
                   "device": device.type, "precision": precision},
        "feature_order": FEATURE_ORDER,
        "max_score_correction_fraction": MAX_CHANGE,
        "weights": {name: weight.tolist() for name, weight in weights.items()},
        "validation": compare_validation(validation, scores, ROOT / "reports/han-optimization-v1/length_matched_pairs.csv"),
        "source_validation_paired_intervals": paired_intervals(validation, scores),
        "challenge": compare_challenge(challenge, scores),
    }
    if args.provisional_review.is_file():
        report["challenge"]["provisional_review"] = compare_provisional_review(report["challenge"], args.provisional_review)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["challenge"]["counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
