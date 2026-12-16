"""Experimental claim-level source evidence for ASAP-AES sets 3–6."""

from .inputs import SourceRetriever, input_spans, text_windows
from .schema import tokens

SOURCE_SETS = (3, 4, 5, 6)
TOP_K = 3
CONTRADICTION_THRESHOLD = 0.90
ENTAILMENT_VETO = 0.80
MAX_NORMALIZED_PENALTY = 0.10
NLI_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
NLI_CACHE = "outputs/contextual-install/huggingface/hub/models--cross-encoder--nli-deberta-v3-small/snapshots"


def sentence_windows(tokenizer, text):
    """Index overlapping sentence pairs, keeping offsets in the original text."""
    spans = input_spans(text)
    windows = {}
    for i, (start, end) in enumerate(spans):
        if i + 1 < len(spans) and text[end:spans[i + 1][0]].count("\n") < 2:
            end = spans[i + 1][1]
        chunks, _, _ = text_windows(tokenizer, text[start:end], 96, 24)
        for chunk in chunks:
            a, b = start + chunk["start"], start + chunk["end"]
            windows[a, b] = {"start": a, "end": b, "text": text[a:b]}
    return list(windows.values())


def retrieve_claims(retriever, text):
    claims = []
    for start, end in input_spans(text):
        claim = text[start:end]
        if len(tokens(claim)) < 4:
            continue
        evidence = [window for window in retriever.retrieve(claim, TOP_K) if window["retrieval_score"] > 0]
        if evidence:
            claims.append({"span": [start, end], "text": claim, "evidence": evidence})
    return claims


def contradiction_signal(probabilities):
    """Require top-hit contradiction and veto when any retrieved passage supports the claim."""
    if not probabilities or max(p["entailment"] for p in probabilities) >= ENTAILMENT_VETO:
        return 0.0
    score = probabilities[0]["contradiction"]
    return score if score >= CONTRADICTION_THRESHOLD else 0.0


def adjusted_score(base_score, bounds, signal):
    low, high = bounds
    return max(low, base_score - (high - low) * MAX_NORMALIZED_PENALTY * signal)


class ClaimEvidence:
    def __init__(self, tokenizer, contexts, input_config, predict_nli):
        self.score_pairs = predict_nli
        self.retrievers = {}
        for essay_set in SOURCE_SETS:
            context = contexts[f"asap1_{essay_set}"]
            source = context["source_text"]
            if not source:
                raise ValueError(f"Missing source passage for essay set {essay_set}")
            self.retrievers[essay_set] = SourceRetriever(
                tokenizer, context, input_config,
                windows=sentence_windows(tokenizer, source), prompt_weight=0.0,
            )

    def score(self, documents):
        claims = [
            retrieve_claims(self.retrievers[essay_set], text) if essay_set in self.retrievers else []
            for essay_set, text in documents
        ]
        pairs = [
            (candidate["text"], claim["text"])
            for document in claims for claim in document for candidate in claim["evidence"]
        ]
        predictions = self.score_pairs(pairs)
        cursor = 0
        results = []
        for document in claims:
            audited = []
            for claim in document:
                candidates = claim["evidence"]
                probabilities = predictions[cursor:cursor + len(candidates)]
                cursor += len(candidates)
                audited.append({
                    "claim_span": claim["span"],
                    "evidence": [
                        {"source_span": [item["start"], item["end"]], "probabilities": row}
                        for item, row in zip(candidates, probabilities, strict=True)
                    ],
                    "signal": contradiction_signal(probabilities),
                })
            results.append({"claims": audited, "signal": max((row["signal"] for row in audited), default=0.0)})
        if cursor != len(predictions):
            raise ValueError("NLI prediction count did not match evidence candidates")
        return results


def load_evidence(path, contexts, config, device, amp, batch_size):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    labels = {int(index): name.casefold() for index, name in model.config.id2label.items()}
    if set(labels.values()) != {"contradiction", "entailment", "neutral"} or len(labels) != 3:
        raise ValueError(f"Unexpected NLI labels: {labels}")
    model.to(device).eval()

    @torch.inference_mode()
    def predict(pairs):
        probabilities = []
        for start in range(0, len(pairs), batch_size):
            premises, hypotheses = zip(*pairs[start:start + batch_size])
            batch = tokenizer(list(premises), list(hypotheses), padding=True,
                              truncation=True, max_length=256, return_tensors="pt").to(device)
            with amp():
                logits = model(**batch).logits
            probabilities.extend(
                {labels[i]: p for i, p in enumerate(row)}
                for row in logits.float().softmax(dim=-1).tolist()
            )
        return probabilities

    return ClaimEvidence(tokenizer, contexts, config, predict)
