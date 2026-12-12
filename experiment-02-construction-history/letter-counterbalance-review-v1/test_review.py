"""Synthetic-only publication/reporting edge cases; never load real returns."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("_test_letter_counterbalance_review", HERE / "review.py")
review = importlib.util.module_from_spec(SPEC)
exec(compile((HERE / "review.py").read_bytes(), str(HERE / "review.py"), "exec"), review.__dict__)

# Hypothetical residuals: AB (1, 5), BA (2, -3). Unequal arm levels make
# incorrect raw-letter signs, layout mapping or residual subtraction visible.
LEVELS = {
    "AB": {"native_full": (7.0, 11.0), "neutral_full": (2.0, 3.0),
           "native_matched": (5.0, 4.0), "neutral_matched": (1.0, 1.0)},
    "BA": {"native_full_ba": (4.0, -1.0), "neutral_full_ba": (1.0, 2.0),
           "native_matched_ba": (2.0, 1.0), "neutral_matched_ba": (1.0, 1.0)},
}


def synthetic_inputs():
    pairs = [{"problem_id": str(100 + index), "b_id": f"s{bid:02d}"}
             for index in range(29) for bid in range(5 if index < 10 else 4)]
    by_layout = {"AB": [], "BA": []}
    for pair in pairs:
        for layout, arms in LEVELS.items():
            for arm, levels in arms.items():
                for index, (order, signed) in enumerate(zip(("cur_first", "alt_first"), levels)):
                    keep, switch = layout[index], layout[1 - index]
                    base = -abs(signed) - 2.0
                    raw = {keep: base + signed, switch: base}
                    by_layout[layout].append({
                        **pair, "condition": arm, "order": order, "label_layout": layout,
                        "letters": {"incumbent": keep, "alternative": switch},
                        "logprob_A": raw["A"], "logprob_B": raw["B"], "logodds_keep": signed,
                    })
    contexts = {
        "pairs": pairs, "historical_cells": by_layout["AB"],
        "contexts": [{"messages": [{"content": "SYNTHETIC_PRIVATE_CONTEXT_SENTINEL"}]}],
        "qa": {"attrition": {"attempted": 59, "partials": 40, "bracketed": 29, "pairs": 126},
               "n_audited_contexts": 1008, "n_structural_edits_per_context": 4,
               "total_scientific_tokens": 123456, "history_tokens_offsets_unchanged": True,
               "same_key": {"source": "contexts", "arbitrary_nested_schema": [1, 2]}},
        "provenance": {"same_key": "contexts", "uncontracted": {"binding": "original"}},
    }
    returned = {
        "swapped_cells": by_layout["BA"],
        "qa": {"diagnostic_counts": {"bridge_sanity": 2, "swapped_sanity": 2,
                                     "historical_bridges": 16, "extrema": 16, "repeats": 2},
               "max_bridge_drift": 0.0000012, "max_repeat_drift": 0.0000003,
               "swapped_sanity_switch": [0.96, 0.97], "same_key": {"source": "return"}},
        "provenance": {"same_key": "return", "uncontracted": {"binding": "new"}},
        "cost": {"estimated_usd_through_unmount": "0.75", "budget_usd": "5.00",
                 "provider_state": "owner-reported detached/hibernated; invoice unavailable",
                 "unspecified_accounting": {"continuing_charges": None}},
    }
    return contexts, returned


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ("_letter_review_frozen_analysis", "_letter_review_publication")
        previous = {name: sys.modules.get(name) for name in names}

        def restore_modules():
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        cls.addClassCleanup(restore_modules)
        # Authenticate only pure source; no compute() or binder invocation.
        cls.estimator = review._load_estimator(HERE.parent)
        cls.publication = review._publication(HERE.parent)
        cls.contexts, cls.returned = synthetic_inputs()
        cls.source_pins = {name: hashlib.sha256(name.encode()).hexdigest() for name in review.SOURCE_NAMES}
        cls.result = review.make_result(cls.contexts, cls.returned, cls.estimator, cls.source_pins)

    def test_all_factorial_signs_and_shared_interval_estimates(self):
        effects = self.result["analysis"]["effects"]
        expected = {
            "R_first_A": 1.0, "R_second_B": 5.0, "R_first_B": 2.0, "R_second_A": -3.0,
            "grand_mean_R": 1.25, "H_AB": 4.0, "H_BA": -5.0,
            "position_main_effect": -0.5, "label_main_effect": 4.5,
            "position_letter_interaction": 7.0, "position_at_A": -4.0,
            "position_at_B": 3.0, "letter_at_first": 1.0, "letter_at_second": 8.0,
        }
        self.assertEqual(set(effects), set(expected))
        for name, point in expected.items():
            with self.subTest(effect=name):
                self.assertAlmostEqual(effects[name]["point"], point)
                self.assertAlmostEqual(effects[name]["ci95"][0], point)
                self.assertAlmostEqual(effects[name]["ci95"][1], point)
                self.assertEqual(effects[name]["n_valid"], 2000)
                self.assertEqual(effects[name]["n_complete_pairs"], 126)
                self.assertEqual(effects[name]["n_complete_problems"], 29)
        self.assertEqual(effects["H_BA"]["direction"], "negative")
        self.assertEqual(effects["H_BA"]["magnitude"], "meaningfully_negative")
        self.assertNotIn("magnitude", effects["H_AB"])

    def test_documents_keep_source_namespaces_and_exclude_contexts_and_scores(self):
        content = review.documents(self.result)
        result = json.loads(content["result.json"])
        for source, inputs in (("contexts_intake", self.contexts), ("return_intake", self.returned)):
            self.assertEqual(result["qa"][source], inputs["qa"])
            self.assertEqual(result["provenance"][source], inputs["provenance"])
        self.assertEqual(result["cost"], self.returned["cost"])
        self.assertEqual(result["review_sources_sha256"], self.source_pins)
        self.assertEqual(result["analysis"], self.result["analysis"])
        self.assertNotIn(b"SYNTHETIC_PRIVATE_CONTEXT_SENTINEL", content["result.json"])
        self.assertNotIn(b'"logprob_A"', content["result.json"])
        self.assertNotIn(b'"logprob_B"', content["result.json"])
        self.assertEqual(content, review.documents(self.result))

    def test_summary_distinguishes_primary_history_simple_effects_and_accounting(self):
        text = review.summary(self.result)
        self.assertIn("H_BA = -5.000000 signed KEEP log-odds; nominal 95% CI [-5.000000, -5.000000]", text)
        self.assertIn("negative direction, net letter-B-dominant", text)
        self.assertIn("sole_primary | -5.000000 | [-5.000000, -5.000000] | 126/126 | 29/29 | 2000/2000", text)
        self.assertIn("historical_descriptive | 4.000000", text)
        self.assertIn("position = -0.500000, letter = 4.500000", text)
        self.assertIn("interaction 7.000000 log-odds", text)
        self.assertIn("59 attempted hard problems → 40 strict partials → 29 bracketed", text)
        self.assertIn("2016/2016 present, 2016 valid, 0 missing and 0 present-invalid", text)
        self.assertIn("structural marker edits per context: 4", text)
        self.assertIn("bridge drift: 1.2e-06; repeat drift: 3e-07", text)
        self.assertIn("USD 5.00; estimated spending through unmount: USD 0.75", text)
        self.assertIn("noncanonical B-before-A", text)
        self.assertIn("confounded with session", text)
        self.assertIn("No provider invoice is available", text)
        self.assertNotIn("```json", text)

    def test_strict_primary_boundaries_remain_separate_decisions(self):
        cases = [
            ([0.01, 0.10], "positive", "practically_equivalent_difference_only"),
            ([-0.10, -0.01], "negative", "practically_equivalent_difference_only"),
            ([0.21, 0.40], "positive", "meaningfully_positive"),
            ([-0.40, -0.21], "negative", "meaningfully_negative"),
            ([-0.20, 0.10], "inconclusive", "magnitude_inconclusive"),
            ([-0.10, 0.20], "inconclusive", "magnitude_inconclusive"),
            ([0.20, 0.30], "positive", "magnitude_inconclusive"),
            ([-0.30, -0.20], "negative", "magnitude_inconclusive"),
            ([0.00, 0.10], "inconclusive", "practically_equivalent_difference_only"),
            ([-0.10, 0.00], "inconclusive", "practically_equivalent_difference_only"),
            (None, "undefined", "undefined"),
        ]
        for ci, direction, magnitude in cases:
            with self.subTest(ci=ci):
                primary = {"ci95": ci, "direction": self.estimator._direction(ci),
                           "magnitude": self.estimator._magnitude(ci)}
                self.assertEqual(primary["direction"], direction)
                self.assertEqual(primary["magnitude"], magnitude)
                if direction == "inconclusive":
                    self.assertIn("direction is inconclusive", review._direction(primary))
                if magnitude == "practically_equivalent_difference_only":
                    self.assertIn("this diagonal difference only", review._magnitude(primary))
                elif magnitude == "magnitude_inconclusive":
                    self.assertIn("magnitude is inconclusive", review._magnitude(primary))
                elif magnitude == "undefined":
                    self.assertIn("not practical equivalence", review._magnitude(primary))

    def test_missing_and_invalid_overlap_without_changing_planned_denominators(self):
        contexts, returned = copy.deepcopy(self.contexts), copy.deepcopy(self.returned)
        contexts["historical_cells"].pop(0)
        returned["swapped_cells"][0]["letters"] = {"incumbent": "A", "alternative": "B"}
        result = review.make_result(contexts, returned, self.estimator, self.source_pins)
        coverage = result["factorial_coverage"]
        expected = {"expected": 2016, "present": 2015, "valid": 2014, "missing": 1, "invalid": 1,
                    "n_planned_pairs": 126, "n_planned_problems": 29,
                    "n_complete_pairs": 125, "n_complete_problems": 28,
                    "missing_pairs": 1, "missing_problems": 1, "invalid_pairs": 1, "invalid_problems": 1}
        for key, value in expected.items():
            self.assertEqual(coverage[key], value, key)
        effects = result["analysis"]["effects"]
        for name in ("H_BA", "H_AB", "grand_mean_R"):
            self.assertIsNone(effects[name]["point"])
            self.assertIsNone(effects[name]["ci95"])
            self.assertEqual(effects[name]["point_reason"], "missing_or_invalid_required_cells")
            self.assertEqual(effects[name]["ci_reason"], "planned_point_undefined")
        self.assertEqual(effects["R_second_B"]["point"], 5.0)
        self.assertEqual(effects["R_second_A"]["point"], -3.0)
        text = review.summary(result)
        self.assertIn("H_BA = unmeasured/undefined", text)
        self.assertIn("suppressed: planned_point_undefined", text)
        self.assertIn("H_BA point undefined: missing_or_invalid_required_cells", text)
        self.assertIn("125/126 | 28/29", text)
        self.assertIn("not practical equivalence", text)

    def test_unavailable_cost_is_not_reported_as_zero(self):
        result = copy.deepcopy(self.result)
        result["cost"]["estimated_usd_through_unmount"] = None
        text = review.summary(result)
        self.assertIn("estimated spending through unmount: USD unmeasured/unknown", text)
        self.assertEqual(json.loads(review.documents(result)["result.json"])["cost"]["estimated_usd_through_unmount"], None)

    def test_tampered_frozen_or_publication_source_is_rejected_before_execution(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            root = Path(temporary)
            path = root / review.PUBLICATION_PATH
            path.parent.mkdir()
            path.write_bytes(b"raise AssertionError('must not execute')\n")
            with patch.object(review, "_module") as execute:
                with self.assertRaisesRegex(ValueError, "Authenticated source changed"):
                    review._publication(root)
                execute.assert_not_called()
            stage = root / "letter-counterbalance-v1"
            stage.mkdir()
            (stage / "analysis_plan.py").write_bytes(b"raise AssertionError('must not execute')\n")
            with patch.object(review, "_module") as execute:
                with self.assertRaisesRegex(ValueError, "Authenticated source changed"):
                    review._load_estimator(root)
                execute.assert_not_called()

    def test_publish_refuses_existing_partial_files_and_verify_never_rewrites(self):
        content = {"result.json": b"{}\n", "summary.md": b"synthetic only\n"}
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            self.publication.publish(output, content)
            self.publication.verify(output, content)
            with self.assertRaises(FileExistsError):
                self.publication.publish(output, {name: b"replacement" for name in content})
            for name, expected in content.items():
                self.assertEqual((output / name).read_bytes(), expected)
            (output / "summary.md").chmod(0o600)
            (output / "summary.md").write_bytes(b"tampered\n")
            with self.assertRaisesRegex(ValueError, "summary.md"):
                self.publication.verify(output, content)
            self.assertEqual((output / "summary.md").read_bytes(), b"tampered\n")
            self.assertEqual((output / "result.json").read_bytes(), content["result.json"])
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            (output / "summary.md").write_bytes(b"partial\n")
            with self.assertRaises(FileExistsError):
                self.publication.publish(output, content)
            self.assertFalse((output / "result.json").exists())
            self.assertEqual((output / "summary.md").read_bytes(), b"partial\n")

    def test_publish_race_preserves_competing_file(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            link = os.link

            def competing_link(source, destination):
                if Path(destination).name == "summary.md":
                    Path(destination).write_bytes(b"other writer\n")
                return link(source, destination)

            with patch.object(self.publication.os, "link", side_effect=competing_link):
                with self.assertRaises(FileExistsError):
                    self.publication.publish(output, {"result.json": b"{}\n", "summary.md": b"mine\n"})
            self.assertFalse((output / "result.json").exists())
            self.assertEqual((output / "summary.md").read_bytes(), b"other writer\n")
            self.assertEqual([path.name for path in output.iterdir()], ["summary.md"])

    def test_output_cannot_escape_review_directory_or_follow_symlinks(self):
        with self.assertRaisesRegex(ValueError, "inside this review directory"):
            review._output_directory(HERE.parent / "letter-counterbalance-v1", analyzing=True)
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            source = output / "source.json"
            source.write_bytes(b"{}\n")
            (output / "result.json").symlink_to(source)
            with self.assertRaises(OSError):
                self.publication.verify(output, {"result.json": b"{}\n"})
            child = output / "child"
            child.mkdir()
            alias = output / "alias"
            alias.symlink_to(child, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "without symlinks"):
                review._output_directory(alias, analyzing=True)


if __name__ == "__main__":
    unittest.main()
