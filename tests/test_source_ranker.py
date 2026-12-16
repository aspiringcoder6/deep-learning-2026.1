import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_source_ranker import evidence_features, fit, score_rows


class SourceRankerTests(unittest.TestCase):
    def test_learned_adjustment_stays_on_source_prompts(self):
        rows = [
            {"essay_set": 1, "id": "ordinary", "score_labels": {}},
            {"essay_set": 3, "id": "source", "score_labels": {}},
        ]
        base = {r["id"]: (.4, .6) for r in rows}
        evidence = {r["id"]: ((.8, .6, .1), 0.) for r in rows}
        results = score_rows(rows, base, evidence, {"candidate": torch.ones(9)})
        self.assertEqual(results["candidate"]["ordinary"], results["fixed_blend"]["ordinary"])
        self.assertGreater(results["candidate"]["source"], results["fixed_blend"]["source"])

    def test_unavailable_evidence_and_supported_claim(self):
        self.assertEqual(evidence_features({"claims": []}), (0., 0., 0.))
        value = evidence_features({"claims": [{"evidence": [
            {"probabilities": {"contradiction": .95, "entailment": .01}},
            {"probabilities": {"contradiction": .01, "entailment": .99}},
        ]}]})
        self.assertAlmostEqual(value[0], .0095)
        self.assertAlmostEqual(value[2], .99)

    def test_training_can_increase_preference(self):
        features = torch.tensor([[.4, .1, 1., 0., 0., 0., 0., 0., .9],
                                 [-.2, -.1, 1., 0., 0., 0., .9, .9, 0.]])
        target = torch.tensor([.9, .2])
        baseline = torch.tensor([.6, .5])
        weights = fit(features, target, baseline, [0, 1], [(0, 1, 1.)], [(0, 1)],
                      width=9, rank_weight=.3)
        self.assertTrue(torch.isfinite(weights).all())
        corrections = features @ weights
        self.assertGreater(float(corrections[0]), float(corrections[1]))
