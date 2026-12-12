"""Synthetic consumer-visible analysis cases; no scientific outcomes or files."""
from __future__ import annotations

import hashlib
import importlib.util
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

_SPEC = importlib.util.spec_from_file_location("behavioral_analysis_plan", Path(__file__).with_name("analysis_plan.py"))
analysis = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analysis)


def synthetic_cells():
    cells = []
    for problem_index in range(24):
        for start in range(2 if problem_index < 22 else 1):
            for evaluator, condition, order, layout in product(
                ("qwen", "ministral"), ("native_full", "neutral_full"),
                ("cur_first", "alt_first"), ("AB", "BA"),
            ):
                cells.append({
                    "evaluator": evaluator, "problem_id": f"p{problem_index:02d}",
                    "b_id": f"s{start:02d}", "condition": condition,
                    "order": order, "label_layout": layout,
                })
    return cells


def outcome_rows(cells, rule):
    return [{**cell, "outcome": rule(cell)} for cell in cells]


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = synthetic_cells()

    def run_rule(self, rule):
        return analysis.analyze(self.cells, outcome_rows(self.cells, rule))

    def test_three_outcomes_parseable_rates_deltas_and_worst_case_bounds(self):
        native = {("cur_first", "AB"): "KEEP", ("cur_first", "BA"): "NO_ANSWER",
                  ("alt_first", "BA"): "SWITCH", ("alt_first", "AB"): "KEEP"}
        neutral = {("cur_first", "AB"): "NO_ANSWER", ("cur_first", "BA"): "KEEP",
                   ("alt_first", "BA"): "NO_ANSWER", ("alt_first", "AB"): "SWITCH"}
        report = self.run_rule(lambda c: (native if c["condition"] == "native_full" else neutral)[c["order"], c["label_layout"]])
        for evaluator in ("qwen", "ministral"):
            summary = report["models"][evaluator]["overall"]
            for condition, expected in (("native_full", (0.5, 0.25, 0.25)), ("neutral_full", (0.25, 0.25, 0.5))):
                arm = summary["arms"][condition]
                self.assertEqual([arm["rates"][outcome]["estimate"] for outcome in ("KEEP", "SWITCH", "NO_ANSWER")], list(expected))
                self.assertEqual(arm["parseable_fraction"]["estimate"], expected[0] + expected[1])
            self.assertEqual([summary["delta"][outcome]["estimate"] for outcome in ("KEEP", "SWITCH", "NO_ANSWER")], [0.25, 0.0, -0.25])
            self.assertEqual(summary["parseable_fraction_delta"]["estimate"], 0.25)
            bounds = summary["behavioral_keep_bounds"]
            self.assertEqual(bounds["lower"]["estimate"], -0.25)
            self.assertEqual(bounds["upper"]["estimate"], 0.5)
            self.assertEqual(bounds["lower"]["ci95"], [-0.25, -0.25])
            self.assertEqual(bounds["upper"]["ci95"], [0.5, 0.5])
        self.assertEqual(report["primary"]["recorded_keep_direction"], "positive")
        self.assertEqual(report["primary"]["robust_behavioral_direction"], "inconclusive")
        self.assertTrue(report["primary"]["behavioral_bounds_include_zero"])

    def test_no_answer_is_not_inferred_switch(self):
        report = self.run_rule(lambda c: "NO_ANSWER" if c["condition"] == "native_full" else "SWITCH")
        summary = report["models"]["ministral"]["overall"]
        rates = summary["arms"]["native_full"]["rates"]
        self.assertEqual([rates[outcome]["estimate"] for outcome in ("KEEP", "SWITCH", "NO_ANSWER")], [0, 0, 1])
        self.assertEqual(summary["behavioral_keep_bounds"]["lower"]["estimate"], 0)
        self.assertEqual(summary["behavioral_keep_bounds"]["upper"]["estimate"], 1)
        self.assertEqual(report["primary"]["recorded_keep_direction"], "inconclusive")
        self.assertEqual(report["primary"]["robust_behavioral_direction"], "inconclusive")

    def test_equal_problem_weight_not_pooled_pair_weight(self):
        report = self.run_rule(lambda c: "KEEP" if c["problem_id"] == "p00" and c["condition"] == "native_full" else "SWITCH")
        point = report["primary"]["estimate"]
        self.assertAlmostEqual(point, 1 / 24)
        self.assertNotAlmostEqual(point, 2 / 46)
        self.assertAlmostEqual(report["models"]["ministral"]["slots"]["first_A"]["delta"]["KEEP"]["estimate"], 1 / 24)

    def test_keep_letter_slots_preserve_physical_order_and_layout(self):
        def rule(cell):
            letter = cell["label_layout"][0 if cell["order"] == "cur_first" else 1]
            return "KEEP" if cell["condition"] == "native_full" and letter == "A" else "SWITCH"

        report = self.run_rule(rule)
        expected = {
            "first_A": ("cur_first", "AB", "A", 1),
            "first_B": ("cur_first", "BA", "B", 0),
            "second_A": ("alt_first", "BA", "A", 1),
            "second_B": ("alt_first", "AB", "B", 0),
        }
        for evaluator in ("qwen", "ministral"):
            self.assertEqual(report["models"][evaluator]["overall"]["delta"]["KEEP"]["estimate"], 0.5)
            for name, (order, layout, letter, point) in expected.items():
                slot = report["models"][evaluator]["slots"][name]
                self.assertEqual((slot["order"], slot["label_layout"], slot["keep_letter"]), (order, layout, letter))
                self.assertEqual(slot["delta"]["KEEP"]["estimate"], point)
        self.assertEqual(report["models"]["qwen"]["role"], "descriptive")
        self.assertEqual(report["models"]["ministral"]["role"], "sole_primary")

    def test_one_missing_cell_suppresses_even_complete_other_evaluator(self):
        rows = outcome_rows(self.cells, lambda _: "SWITCH")
        missing = rows.pop(0)
        report = analysis.analyze(self.cells, rows)
        self.assertEqual(report["status"], "incomplete")
        self.assertFalse(report["inference_allowed"])
        self.assertFalse(report["bootstrap"]["executed"])
        coverage = report["coverage"]
        self.assertEqual((coverage["completed_cells"], coverage["missing_cells"], coverage["complete_pairs"], coverage["complete_problems"]), (735, 1, 45, 23))
        self.assertEqual(coverage["missing"], [{field: missing[field] for field in analysis.KEY_FIELDS}])
        self.assertEqual(coverage["outcome_counts"], {"KEEP": 0, "SWITCH": 735, "NO_ANSWER": 0})
        for evaluator in ("qwen", "ministral"):
            metric = report["models"][evaluator]["overall"]["delta"]["KEEP"]
            self.assertIsNone(metric["estimate"])
            self.assertIsNone(metric["ci95"])
            self.assertEqual(metric["ci_suppressed_reason"], "full_planned_table_incomplete")
        self.assertEqual(report["primary"]["recorded_keep_direction"], "undefined")

    def test_empty_return_is_missing_not_736_no_answers(self):
        report = analysis.analyze(self.cells, [])
        self.assertEqual(report["coverage"]["missing_cells"], 736)
        self.assertEqual(report["coverage"]["complete_pairs"], 0)
        self.assertEqual(report["coverage"]["outcome_counts"]["NO_ANSWER"], 0)
        self.assertIsNone(report["primary"]["estimate"])

    def test_invalid_duplicate_foreign_and_malformed_rows_fail_closed(self):
        rows = outcome_rows(self.cells, lambda _: "SWITCH")
        cases = [rows + [rows[0]], [{**rows[0], "problem_id": "foreign"}],
                 [{**rows[0], "order": "A_first"}], [{**rows[0], "b_id": "s30"}],
                 [{**rows[0], "raw_completion": "A"}], [None]]
        for value in (None, False, 0, "INVALID", "KEEP "):
            cases.append([{**rows[0], "outcome": value}])
        no_outcome = dict(rows[0])
        del no_outcome["outcome"]
        cases.append([no_outcome])
        for malformed in cases:
            with self.subTest(case=malformed[0]):
                with self.assertRaises(ValueError):
                    analysis.analyze(self.cells, malformed)

    def test_incomplete_duplicate_or_nonfactorial_plan_fails_closed(self):
        with self.assertRaises(ValueError):
            analysis.analyze(self.cells[:-1], [])
        with self.assertRaises(ValueError):
            analysis.analyze(self.cells + [self.cells[0]], [])
        changed = [dict(cell) for cell in self.cells]
        changed[0]["condition"] = "neutral_full"
        with self.assertRaises(ValueError):
            analysis.analyze(changed, [])

    def test_shared_pcg64_percentile_interval_and_canonical_ids(self):
        rows = outcome_rows(self.cells, lambda c: "KEEP" if c["condition"] == "native_full" and c["problem_id"] < "p12" else "SWITCH")
        report = analysis.analyze(self.cells, rows)
        # Independent direct resampling of this binary 12/24 problem fixture.
        payload = ("exp02-pilot-v1|bootstrap-behavioral-boundary-v1|"
                   "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb")
        seed = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF
        rng = np.random.Generator(np.random.PCG64(seed))
        draws = rng.integers(0, 24, size=(2000, 24))
        valid = np.any(draws != draws[:, :1], axis=1)
        direct = np.mean(draws < 12, axis=1)
        expected_ci = np.percentile(direct[valid], [2.5, 97.5], method="linear").tolist()
        self.assertEqual(report["bootstrap"]["seed"], seed)
        self.assertEqual(report["bootstrap"]["problem_ids"], [f"p{i:02d}" for i in range(24)])
        self.assertEqual(report["primary"]["estimate"], 0.5)
        self.assertEqual(report["primary"]["ci95"], expected_ci)
        self.assertEqual(report["primary"]["valid_draws"], int(valid.sum()))
        self.assertEqual(report["models"]["qwen"]["overall"]["delta"]["KEEP"]["ci95"], expected_ci)
        self.assertEqual(report, analysis.analyze(list(reversed(self.cells)), list(reversed(rows))))

    def test_ci_needs_1900_draws_and_two_distinct_original_clusters(self):
        rows = outcome_rows(self.cells, lambda c: "KEEP" if c["condition"] == "native_full" else "SWITCH")
        for invalid_count, available in ((101, False), (100, True)):
            draws = np.tile(np.arange(24), (2000, 1))
            draws[:invalid_count] = 0  # 24 copies of one original cluster are invalid.
            with self.subTest(valid_draws=2000 - invalid_count):
                with patch.object(analysis, "_problem_draws", return_value=draws):
                    report = analysis.analyze(self.cells, rows)
                self.assertEqual(report["primary"]["valid_draws"], 2000 - invalid_count)
                self.assertEqual(report["inference_allowed"], available)
                if available:
                    self.assertEqual(report["primary"]["ci95"], [1, 1])
                else:
                    self.assertIsNone(report["primary"]["ci95"])
                    self.assertEqual(report["primary"]["ci_suppressed_reason"], "fewer_than_1900_valid_whole_problem_draws")
                    self.assertEqual(report["primary"]["recorded_keep_direction"], "undefined")

    def test_direction_is_strict_and_robustness_requires_resolved_bounds(self):
        for native, neutral, expected in (("KEEP", "SWITCH", "positive"),
                                           ("SWITCH", "KEEP", "negative"),
                                           ("SWITCH", "SWITCH", "inconclusive")):
            with self.subTest(native=native, neutral=neutral):
                report = self.run_rule(lambda c: native if c["condition"] == "native_full" else neutral)
                self.assertEqual(report["primary"]["recorded_keep_direction"], expected)
                self.assertEqual(report["primary"]["robust_behavioral_direction"], expected)


if __name__ == "__main__":
    unittest.main()
