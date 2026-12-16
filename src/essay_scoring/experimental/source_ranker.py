"""Serve the fitted source ranker as a separate, local research experiment."""

import math
from statistics import mean

import torch

from essay_scoring.contextual.predictor import batch_predictions, load_review_run, make_review_record
from essay_scoring.contextual.source_evidence import NLI_CACHE, NLI_REVISION, SOURCE_SETS, load_evidence
from essay_scoring.contextual.training import amp_factory, choose_device, read_json
from essay_scoring.data import SCORE_RANGES
from essay_scoring.experimental.residual_traits import ResidualPredictor

FEATURE_ORDER = (
    "blend_centered", "contextual_minus_residual", "prompt3", "prompt4", "prompt5", "prompt6",
    "max_contradiction_with_support_discount", "mean_contradiction_with_support_discount", "mean_entailment",
)
MAX_CHANGE = .15


def evidence_features(result):
    claims = result["claims"]
    if not claims:
        return (0.0, 0.0, 0.0)
    entailment = [
        max(hit["probabilities"]["entailment"] for hit in item["evidence"]) for item in claims
    ]
    contradiction = [
        item["evidence"][0]["probabilities"]["contradiction"] * (1 - ent)
        for item, ent in zip(claims, entailment, strict=True)
    ]
    return (max(contradiction), mean(contradiction), mean(entailment))


def ranker_input(essay_set, residual, contextual, features):
    blend = (residual + contextual) / 2
    prompt = [int(essay_set == candidate) for candidate in SOURCE_SETS]
    return [blend - .5, contextual - residual, *prompt, *features], blend


def correct_score(features, blend, weights):
    return (blend + MAX_CHANGE * torch.tanh(features[..., :len(weights)] @ weights)).clamp(0, 1)


class SourceRanker:
    def __init__(self, root, bundle, report_path):
        artifact = read_json(report_path)
        inputs = artifact["inputs"]
        weights = artifact["weights"]["evidence_rank"]
        if (tuple(artifact["feature_order"]) != FEATURE_ORDER or len(weights) != len(FEATURE_ORDER)
                or not all(math.isfinite(value) for value in weights)
                or artifact["max_score_correction_fraction"] != MAX_CHANGE
                or inputs["nli_revision"] != NLI_REVISION):
            raise ValueError("Incompatible source ranker artifact")

        device, precision = choose_device("auto", "auto")
        self.amp = amp_factory(device, precision)
        self.model, self.collator, meta, checkpoint = load_review_run(
            root / "outputs/contextual-aes-nli-frozen-v1", device,
        )
        if (inputs["contextual_checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
                or inputs["prepared_manifest_sha256"] != meta["identity"]["prepared_manifest_sha256"]):
            raise ValueError("Source ranker was fitted on a different contextual run")
        self.evidence = load_evidence(root / NLI_CACHE / NLI_REVISION, self.collator.contexts,
                                      self.collator.builder.cfg, device, self.amp, 16)
        self.residual_root = root / "outputs/semantic-experiments/residual-seed42-v1"
        self.bundle = bundle
        self.residuals = {}
        self.weights = torch.tensor(weights, dtype=torch.float32)

    @torch.inference_mode()
    def score(self, essay_set, essay):
        if essay_set not in SOURCE_SETS:
            raise ValueError("Choose a source-based prompt (3–6).")
        if essay_set not in self.residuals:
            self.residuals[essay_set] = ResidualPredictor(self.residual_root, self.bundle, essay_set)
        low, high = SCORE_RANGES[essay_set]
        scale = high - low
        residual = (self.residuals[essay_set].predict([essay], essay_set)[0] - low) / scale
        head = f"asap1_{essay_set}"
        output, _ = batch_predictions(self.model, self.collator, [make_review_record(essay, essay_set)], head, self.amp)
        contextual = float(output["scores"][head][0])
        [evidence] = self.evidence.score([(essay_set, essay)])
        items, blend = ranker_input(essay_set, residual, contextual, evidence_features(evidence))
        score = float(correct_score(torch.tensor(items), blend, self.weights))
        return {
            "status": "experimental",
            "essay_set": essay_set,
            "rubric": {"min": low, "max": high},
            "score": low + scale * score,
            "blend_score": low + scale * blend,
        }
