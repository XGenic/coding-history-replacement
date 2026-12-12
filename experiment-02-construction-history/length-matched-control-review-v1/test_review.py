"""Synthetic-only reporting/edge tests; no real return loading or publication."""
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
SPEC = importlib.util.spec_from_file_location("_test_length_control_review", HERE / "review.py")
review = importlib.util.module_from_spec(SPEC)
exec(compile((HERE / "review.py").read_bytes(), str(HERE / "review.py"), "exec"), review.__dict__)

LEVELS = {
    "native_full": (5.0, 9.0), "neutral_full": (2.0, 4.0),
    "native_matched": (2.0, 3.0), "neutral_matched": (1.0, 5.0),
    "native_final_code": (0.5, 1.5), "neutral_final_code": (-0.5, 1.0),
}


def selected_pairs():
    # Exactly the locked dimensions, but wholly synthetic identities and values.
    return [{"problem_id": str(100 + index), "b_id": f"s{bid:02d}"}
            for index in range(29) for bid in range(5 if index < 10 else 4)]


def cells_for(pair, levels=LEVELS):
    cells = []
    for arm, values in levels.items():
        for order, signed in zip(("cur_first", "alt_first"), values):
            base = -abs(signed) - 2.0
            raw_a, raw_b = ((base + signed, base) if order == "cur_first"
                            else (base, base + signed))
            cells.append({**pair, "condition": arm, "order": order,
                          "letters": ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                                      else {"incumbent": "B", "alternative": "A"}),
                          "logprob_A": raw_a, "logprob_B": raw_b,
                          "logodds_keep": signed})
    return cells


def inputs_for(pairs, cells):
    return {
        "pairs": pairs,
        "historical_cells": [row for row in cells if "matched" not in row["condition"]],
        "matched_cells": [row for row in cells if "matched" in row["condition"]],
        "qa": {
            "n_problems": 29, "n_pairs": 126, "historical_cells": 1008, "matched_cells": 504,
            "mutable_turns": 87, "max_turn_token_delta": 0, "max_history_token_delta": 0,
            "max_total_token_delta": 0, "max_turn_position_delta": 0,
            "synthetic_switch": [0.95, 0.96], "max_synthetic_drift": 0.0,
            "max_old_bridge_drift": 0.0, "max_repeat_drift": 0.0,
            "diagnostic_counts": {"synthetic": 2, "old_full_bridges": 8, "extrema": 8, "repeats": 2},
            "attrition": {"attempted": 59, "partials": 40, "bracketed": 29, "pairs": 126},
            "same_numerical_regime": True,
            "selection": {"stage_counts": {}, "per_source": {}},
            "audit": {"synthetic_fixture": True}, "diagnostics": {"synthetic_fixture": True},
        },
        "provenance": {
            "dataset_sha256": review.DATASET_SHA256, "estimator_sha256": review.ANALYSIS_SHA256,
            **{key: "0" * 64 for key in ("stage_sha256", "scoring_return_sha256", "old_stage_sha256",
                                        "old_return_sha256", "corpus_sha256", "panel_sha256", "audit_sha256")},
            "numerical_regime": {"fixture": True},
            "historical_review_effects": {"interaction": {"point": 3.25},
                                          "order_difference": {"point": 2.5}},
        },
        "cost": {"budget_usd": "5.00", "rate_usd_per_hour": "1.20",
                 "estimated_to_unmount_usd": "0.75", "unmounted_utc": "2026-01-01T00:00:00Z",
                 "provider_state": "owner-reported detached/hibernated; stop timestamp/invoice unverified"},
    }


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name = "_length_review_frozen_analysis"
        previous = sys.modules.get(name)

        def restore_module():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

        cls.addClassCleanup(restore_module)
        # Only the authenticated pure estimator; never call compute/load_inputs.
        cls.estimator = review._load_estimator(HERE.parent)
        cls.pairs = selected_pairs()
        cls.inputs = inputs_for(cls.pairs, [row for pair in cls.pairs for row in cells_for(pair)])
        cls.result = review.make_result(cls.inputs, cls.estimator)

    def test_locked_raw_letter_signs_and_both_decompositions(self):
        effects = self.result["analysis"]["effects"]
        expected = {
            "R": 4.5, "R_cur": 2.0, "R_alt": 7.0, "D_R": 5.0,
            "padded_minus_short": -1.25, "padded_minus_short_cur": 0.0,
            "padded_minus_short_alt": -2.5, "D_padded_minus_short": -2.5,
            "I": 3.25, "I_cur": 2.0, "I_alt": 4.5, "D": 2.5,
            "full_gap": 4.0, "matched_gap": -0.5, "short_gap": 0.75,
            "D_matched_gap": -3.0, "D_short_gap": -0.5,
            "native_padded_minus_short": 1.5, "neutral_padded_minus_short": 2.75,
        }
        for name, point in expected.items():
            with self.subTest(effect=name):
                self.assertAlmostEqual(effects[name]["point"], point)
                self.assertAlmostEqual(effects[name]["ci95"][0], point)
                self.assertAlmostEqual(effects[name]["ci95"][1], point)
        self.assertAlmostEqual(effects["I"]["point"], effects["R"]["point"] + effects["padded_minus_short"]["point"])
        self.assertAlmostEqual(effects["D"]["point"], effects["D_R"]["point"] + effects["D_padded_minus_short"]["point"])
        # Reversing raw letters is necessary: neither A odds nor absolute odds
        # would recover these signed alt-first levels and the positive D_R.
        levels = {(row["condition"], row["order"]): row["point"]
                  for row in self.result["descriptive"]["arm_levels"]}
        self.assertAlmostEqual(levels[("native_full", "alt_first")], 9.0)
        self.assertAlmostEqual(levels[("neutral_final_code", "cur_first")], -0.5)

    def test_levels_use_equal_problem_weights_and_never_available_cases(self):
        pairs = [{"problem_id": "100", "b_id": "s00"},
                 *({"problem_id": "200", "b_id": f"s{bid:02d}"} for bid in range(3))]
        cells = [row for pair in pairs for row in cells_for(
            pair, {arm: ((6.0, -2.0) if pair["problem_id"] == "100" else (0.0, 0.0))
                   for arm in LEVELS})]
        inputs = inputs_for(pairs, cells)
        levels = review.arm_levels(pairs, inputs["historical_cells"], inputs["matched_cells"], self.estimator)
        for row in levels:
            self.assertEqual(row["point"], 3.0 if row["order"] == "cur_first" else -1.0)
        cells = [row for row in cells if not (row["problem_id"] == "200" and row["b_id"] == "s02"
                                             and row["condition"] == "neutral_matched"
                                             and row["order"] == "cur_first")]
        inputs = inputs_for(pairs, cells)
        levels = review.arm_levels(pairs, inputs["historical_cells"], inputs["matched_cells"], self.estimator)
        affected = next(row for row in levels if row["condition"] == "neutral_matched" and row["order"] == "cur_first")
        self.assertIsNone(affected["point"])
        self.assertEqual(affected["n_complete_pairs"], 3)
        self.assertEqual(affected["n_planned_pairs"], 4)
        self.assertEqual(affected["n_complete_problems"], 1)
        unaffected = next(row for row in levels if row["condition"] == "neutral_matched" and row["order"] == "alt_first")
        self.assertEqual(unaffected["point"], -1.0)

    def test_summary_reports_estimates_roles_coverage_and_logodds_costs(self):
        text = review.summary(self.result)
        self.assertIn("R = 4.500000 signed KEEP log-odds; nominal 95% CI [4.500000, 4.500000]", text)
        self.assertIn("I = R + P = R + M − S: 3.250000 = 4.500000 + -1.250000 log-odds", text)
        self.assertIn("D = D_R + D_P", text)
        self.assertIn("2.500000 = 5.000000 + -2.500000 log-odds", text)
        self.assertIn("Native matched minus short (simple effect)", text)
        self.assertIn("sole_primary | 4.500000 | [4.500000, 4.500000] | 126/126 | 29/29 | 2000/2000", text)
        self.assertIn("descriptive_secondary | 5.000000", text)
        self.assertIn("USD 5.00", text)
        self.assertIn("USD 1.20/hour", text)
        self.assertIn("USD 0.75", text)
        self.assertIn("0/29 old full histories", text)
        self.assertIn("29/29 matched controls", text)
        self.assertIn("not downstream behavior", text)
        rendered = review.documents(self.result)
        decoded = json.loads(rendered["result.json"])
        self.assertEqual(decoded["analysis"], self.result["analysis"])
        self.assertEqual(decoded["qa"], self.inputs["qa"])
        self.assertEqual(decoded["cost"], self.inputs["cost"])
        for name in ("I", "D"):
            self.assertAlmostEqual(decoded["historical_point_comparison"][name]["current_minus_original"], 0.0)
        self.assertIn("CIs need not equal the original review's CIs", text)
        self.assertEqual(rendered, review.documents(self.result))

    def test_direction_is_strict_and_distinct_from_practical_magnitude(self):
        cases = [
            ([0.01, 0.10], "positive", "practically_equivalent_for_this_control", "practical equivalence for this specified control only"),
            ([-0.10, -0.01], "negative", "practically_equivalent_for_this_control", "R is negative"),
            ([0.21, 0.40], "positive", "meaningfully_positive", "meaningfully positive residual"),
            ([-0.40, -0.21], "negative", "meaningfully_negative", "meaningfully negative residual"),
            ([-0.20, 0.10], "inconclusive", "magnitude_inconclusive", "practical magnitude is inconclusive"),
            ([-0.10, 0.20], "inconclusive", "magnitude_inconclusive", "practical magnitude is inconclusive"),
            ([0.20, 0.30], "positive", "magnitude_inconclusive", "practical magnitude is inconclusive"),
            ([-0.30, -0.20], "negative", "magnitude_inconclusive", "practical magnitude is inconclusive"),
            ([0.00, 0.10], "inconclusive", "practically_equivalent_for_this_control", "R's direction is inconclusive"),
            ([-0.10, 0.00], "inconclusive", "practically_equivalent_for_this_control", "R's direction is inconclusive"),
            (None, "undefined", "undefined", "not practical equivalence"),
        ]
        for ci, direction, magnitude, phrase in cases:
            with self.subTest(ci=ci):
                primary = {"ci95": ci, "direction": self.estimator._direction(ci),
                           "magnitude": self.estimator._magnitude(ci)}
                self.assertEqual(primary["direction"], direction)
                self.assertEqual(primary["magnitude"], magnitude)
                self.assertIn(phrase, review._direction(primary) + " " + review._magnitude(primary))

    def test_suppressed_intervals_and_points_are_not_rendered_as_zero(self):
        modified = copy.deepcopy(self.result)
        primary = modified["analysis"]["effects"]["R"]
        primary.update(point=None, point_reason="missing_or_invalid_required_cells", ci95=None,
                       ci_reason="planned_point_undefined", direction="undefined", magnitude="undefined",
                       n_complete_pairs=125, n_complete_problems=28)
        text = review.summary(modified)
        self.assertIn("R = unmeasured/undefined", text)
        self.assertIn("suppressed: planned_point_undefined", text)
        self.assertIn("R point undefined: missing_or_invalid_required_cells", text)
        self.assertIn("125/126 | 28/29", text)
        self.assertIn("R's practical magnitude is undefined", text)

    def test_wrong_dataset_or_estimator_pin_is_rejected_before_analysis(self):
        for key in ("dataset_sha256", "estimator_sha256"):
            with self.subTest(key=key):
                modified = copy.deepcopy(self.inputs)
                modified["provenance"][key] = "0" * 64
                with patch.object(self.estimator, "analyze") as analyze:
                    with self.assertRaises(ValueError):
                        review.make_result(modified, self.estimator)
                    analyze.assert_not_called()

    def test_changed_authenticated_source_is_rejected_without_execution(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            path = Path(temporary) / "frozen.py"
            path.write_bytes(b"raise RuntimeError('must not execute')\n")
            with self.assertRaisesRegex(ValueError, "Authenticated source changed"):
                review._authenticated(path, hashlib.sha256(b"original\n").hexdigest())

    def test_publish_is_create_only_and_verify_detects_without_rewriting(self):
        content = {"result.json": b"{}\n", "summary.md": b"synthetic only\n"}
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            review.publish(output, content)
            review.verify(output, content)
            before = {name: (output / name).read_bytes() for name in content}
            with self.assertRaises(FileExistsError):
                review.publish(output, {name: b"replacement" for name in content})
            self.assertEqual(before, {name: (output / name).read_bytes() for name in content})
            path = output / "summary.md"
            path.chmod(0o600)
            path.write_bytes(b"tampered\n")
            with self.assertRaisesRegex(ValueError, "summary.md"):
                review.verify(output, content)
            self.assertEqual(path.read_bytes(), b"tampered\n")
            self.assertEqual((output / "result.json").read_bytes(), before["result.json"])

    def test_publish_race_rolls_back_own_link_without_overwriting_other_file(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            link = os.link

            def competing_link(source, destination):
                if Path(destination).name == "summary.md":
                    Path(destination).write_bytes(b"other writer\n")
                return link(source, destination)

            with patch.object(review.os, "link", side_effect=competing_link):
                with self.assertRaises(FileExistsError):
                    review.publish(output, {"result.json": b"{}\n", "summary.md": b"mine\n"})
            self.assertFalse((output / "result.json").exists())
            self.assertEqual((output / "summary.md").read_bytes(), b"other writer\n")
            self.assertEqual([path.name for path in output.iterdir()], ["summary.md"])

    def test_output_cannot_escape_review_directory_or_follow_symlinks(self):
        with self.assertRaisesRegex(ValueError, "inside this review directory"):
            review._output_directory(HERE.parent / "length-matched-control-v1", analyzing=True)
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            target = output / "source.json"
            target.write_bytes(b"{}\n")
            (output / "result.json").symlink_to(target)
            with self.assertRaises(OSError):
                review.verify(output, {"result.json": b"{}\n"})
            child = output / "child"
            child.mkdir()
            alias = output / "alias"
            alias.symlink_to(child, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "without symlinks"):
                review._output_directory(alias, analyzing=True)


if __name__ == "__main__":
    unittest.main()
