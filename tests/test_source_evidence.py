"""Regression tests for the source-evidence scoring policy."""

import unittest

from essay_scoring.contextual.source_evidence import adjusted_score, contradiction_signal


class SourceEvidenceTests(unittest.TestCase):
    def test_strong_contradiction_in_top_hit_can_lower_score(self):
        signal = contradiction_signal([{"contradiction": 0.95, "entailment": 0.02, "neutral": 0.03}])
        self.assertAlmostEqual(adjusted_score(2.0, (0, 4), signal), 1.62)
        self.assertEqual(adjusted_score(0.1, (0, 3), signal), 0)

    def test_neutral_or_lower_ranked_contradiction_abstains(self):
        neutral = {"contradiction": 0.05, "entailment": 0.01, "neutral": 0.94}
        contradictory = {"contradiction": 0.98, "entailment": 0.01, "neutral": 0.01}
        self.assertEqual(contradiction_signal([neutral, contradictory]), 0)
        self.assertEqual(contradiction_signal([]), 0)

    def test_credible_support_vetoes_conflicting_hit(self):
        contradictory = {"contradiction": 0.98, "entailment": 0.01, "neutral": 0.01}
        supporting = {"contradiction": 0.02, "entailment": 0.92, "neutral": 0.06}
        self.assertEqual(contradiction_signal([contradictory, supporting]), 0)
