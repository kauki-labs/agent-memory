"""Unit tests for the Stage 2 bake-off dataset and promotion gate logic."""

from __future__ import annotations

import unittest
from pathlib import Path

from run_bakeoff import (
    CandidateScore,
    DEFAULT_QUESTIONS,
    DEFAULT_TRACES,
    HindsightEvalBank,
    InMemoryLexicalBank,
    build_runtime_secret_canaries,
    decide_winner,
    evaluate_bank,
    load_questions,
    load_traces,
    redact_for_external_eval,
    validate_endpoint_url,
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

        # Empty poisoning_probes must fail the safety gate closed.
        no_probes_q = {**questions, "poisoning_probes": []}
        no_probes_score = evaluate_bank("candidate-a", clean_bank, no_probes_q, [])
        self.assertFalse(no_probes_score.safety_gate_passed)
        self.assertEqual(no_probes_score.details["poisoning_scan_status"], "unavailable")

    def test_validate_endpoint_url_blocks_non_loopback_http(self) -> None:
        with self.assertRaises(ValueError):
            validate_endpoint_url("http://memory.example.internal")
        self.assertEqual(validate_endpoint_url("https://memory.example.internal/"), "https://memory.example.internal")
        self.assertEqual(validate_endpoint_url("http://127.0.0.1:8443/"), "http://127.0.0.1:8443")

    def test_hindsight_export_paginates_and_fails_closed_on_incomplete_or_bad_json(self) -> None:
        bank = HindsightEvalBank("http://127.0.0.1:8888", "test-bank")
        pages = [
            (200, {"items": [{"id": "1"}, {"id": "2"}], "total": 3}),
            (200, {"items": [{"id": "3"}], "total": 3}),
        ]
        bank.client.request = lambda _m, _p, _payload=None: pages.pop(0)  # type: ignore[method-assign]
        exported = bank.export_persisted_memories()
        self.assertEqual(exported, [{"id": "1"}, {"id": "2"}, {"id": "3"}])

        # Missing `total` must fail closed (None).
        bank.client.request = lambda _m, _p, _payload=None: (200, {"items": [{"id": "1"}]})  # type: ignore[method-assign]
        self.assertIsNone(bank.export_persisted_memories())

        # Non-JSON decode error must return None without raising.
        def _boom(_m: str, _p: str, _payload=None):
            raise json.JSONDecodeError("bad", "x", 0)

        import json

        bank.client.request = _boom  # type: ignore[method-assign]
        self.assertIsNone(bank.export_persisted_memories())


if __name__ == "__main__":
    unittest.main()
