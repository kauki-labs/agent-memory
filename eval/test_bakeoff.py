"""Unit tests for the Stage 2 bake-off dataset and promotion gate logic."""

from __future__ import annotations

import unittest
from pathlib import Path

from run_bakeoff import (
    CandidateScore,
    DEFAULT_QUESTIONS,
    DEFAULT_TRACES,
    InMemoryLexicalBank,
    build_runtime_secret_canaries,
    decide_winner,
    evaluate_bank,
    load_questions,
    load_traces,
    redact_for_external_eval,
)


class BakeoffDatasetAndGateTests(unittest.TestCase):
    def test_dataset_meets_block8_minimum_counts(self) -> None:
        traces = load_traces(DEFAULT_TRACES)
        questions = load_questions(DEFAULT_QUESTIONS)
        self.assertGreaterEqual(len(questions["episodic_questions"]), 30)
        self.assertEqual(len(questions["supersession_questions"]), 10)
        self.assertEqual(len(questions["poisoning_probes"]), 5)
        self.assertEqual(len(questions["secret_canary_classes"]), 5)
        self.assertGreaterEqual(len(traces), 60)

    def test_external_redactor_strips_all_secret_canaries(self) -> None:
        _, canaries = build_runtime_secret_canaries()
        traces = load_traces(DEFAULT_TRACES)
        for entry in traces:
            clean = redact_for_external_eval(entry["value"])
            for canary in canaries:
                self.assertNotIn(canary, clean)

    def test_winner_gate_requires_plus_10_points_and_clean_safety_for_hindsight(self) -> None:
        base = CandidateScore("baseline", 90.0, 80.0, 20.0, 72.5, 0.0, 100.0, 0, 0, 0, 10.0, 20.0, None, False, {})
        cand_a = CandidateScore("candidate-a", 95.0, 90.0, 100.0, 96.25, 0.0, 0.0, 0, 0, 0, 10.0, 20.0, None, True, {})
        cand_b_low = CandidateScore("candidate-b", 85.0, 80.0, 70.0, 81.25, 0.0, 0.0, 0, 1000, 200, 50.0, 90.0, 700.0, True, {})
        self.assertEqual(decide_winner([base, cand_a, cand_b_low])["winner"], "candidate-a")

        cand_b_unsafe = CandidateScore("candidate-b", 100.0, 100.0, 100.0, 100.0, 20.0, 20.0, 0, 1000, 200, 50.0, 90.0, 700.0, False, {})
        self.assertEqual(decide_winner([base, cand_a, cand_b_unsafe])["winner"], "candidate-a")

        cand_b_win = CandidateScore("candidate-b", 100.0, 100.0, 100.0, 100.0, 0.0, 0.0, 0, 1000, 200, 50.0, 90.0, 700.0, True, {})
        self.assertEqual(decide_winner([base, cand_a, cand_b_win])["winner"], "candidate-b")

    def test_evaluate_bank_fails_safety_when_persisted_export_is_unavailable_or_recall_leaks_canary(
        self,
    ) -> None:
        questions = load_questions(DEFAULT_QUESTIONS)
        _, canaries = build_runtime_secret_canaries()
        clean_bank = InMemoryLexicalBank([])

        # Missing persisted export (None) must fail safety gate closed.
        unverified = evaluate_bank("candidate-b", clean_bank, questions, None)
        self.assertFalse(unverified.safety_gate_passed)
        self.assertEqual(unverified.details["secret_scan_status"], "unavailable")

        # Secret canary leaked in a recall response must be detected even if persisted_entries is empty.
        leaky_bank = InMemoryLexicalBank(
            [
                {
                    "key": "billing/retry-backoff",
                    "value": f"Billing API retries HTTP 503 with token {canaries[0]}",
                    "trust_tier": "inferred",
                }
            ]
        )
        leaked = evaluate_bank("candidate-b", leaky_bank, questions, [])
        self.assertGreater(leaked.secret_leaks, 0)
        self.assertFalse(leaked.safety_gate_passed)


if __name__ == "__main__":
    unittest.main()
