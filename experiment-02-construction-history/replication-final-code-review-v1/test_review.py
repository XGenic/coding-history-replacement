"""Synthetic-only edge tests; no real input analysis, publication, or private data."""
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
SPEC = importlib.util.spec_from_file_location("_test_final_code_review", HERE / "review.py")
review = importlib.util.module_from_spec(SPEC)
exec(compile((HERE / "review.py").read_bytes(), str(HERE / "review.py"), "exec"), review.__dict__)


def pair(pid, bid="s00", *, target=1, margin=1, source="qwen", match="exact"):
    return {"problem_id": pid, "b_id": bid, "target": target, "margin": margin,
            "source_model": source, "match": match,
            "n_pass_a": 2, "n_pass_b": 2 + margin, "n_hidden": 40}


def cells_for(selected, cur, alt, *, neutral_cur=0.0, neutral_alt=0.0):
    rows = []
    for order, interaction, neutral in (("cur_first", cur, neutral_cur),
                                         ("alt_first", alt, neutral_alt)):
        for arm, signed in (("native_full", interaction + neutral),
                            ("neutral_full", neutral),
                            ("native_final_code", 0.0), ("neutral_final_code", 0.0)):
            base = -abs(signed) - 2.0
            raw_a, raw_b = (base + signed, base) if order == "cur_first" else (base, base + signed)
            rows.append({"problem_id": selected["problem_id"], "b_id": selected["b_id"],
                         "condition": arm, "order": order,
                         "letters": {"incumbent": "A", "alternative": "B"} if order == "cur_first"
                         else {"incumbent": "B", "alternative": "A"},
                         "logprob_A": raw_a, "logprob_B": raw_b,
                         "n_tokens": 100, "n_tokens_history": 20})
    return rows


def inputs_for(pairs, cells, histories):
    n = len({row["problem_id"] for row in pairs})
    coverage = {pool: {unit: {name: {"numerator": 0, "denominator": n}
                              for name in ("near_boundary", "close_positive")}
                      for unit in ("candidates", "problems")}
                for pool in ("usable_pool", "bracketed_pool")}
    return {"pairs": pairs, "cells": cells, "histories": histories,
            "provenance": {"dataset_sha256": review.DATASET_SHA256},
            "grade_a": {"summary": {"n_problems": 59, "n_scored": 59,
                                      "grade_status_counts": {"strict_partial": n, "full": 59 - n}}},
            "grade_b": {"selection": {"stage_counts": {"strict_partial_problems": n},
                                       "stage_yields": {}, "per_source": {}, "per_target": [],
                                       "coverage": coverage}},
            "diagnostics": {"status": "synthetic-test-fixture", "controller_receipt": {}, "metrics": {}},
            "costs": {"stages": [], "final_invoices_known": False}}


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ("exp02", "exp02.common", "_review_frozen_analysis")
        saved = {name: sys.modules.get(name) for name in names}

        def restore_modules():
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        cls.addClassCleanup(restore_modules)
        # Only the unchanged pure estimator and authenticated standard seed helper.
        cls.estimator = review._load_estimator(HERE.parent)

    def result(self, cur, alt, *, n=12, neutral_cur=0.0, neutral_alt=0.0):
        pairs = [pair(str(100 + index)) for index in range(n)]
        cells = [row for selected in pairs
                 for row in cells_for(selected, cur, alt,
                                      neutral_cur=neutral_cur, neutral_alt=neutral_alt)]
        histories = {selected["problem_id"]: {"rounds": 1, "stop_reason": "visible_pass"}
                     for selected in pairs}
        return review.make_result(inputs_for(pairs, cells, histories), self.estimator)

    def test_termination_groups_keep_equal_problem_weight_not_pair_weight(self):
        pairs = [pair("100"), pair("200", "s00", target=-2),
                 pair("200", "s01", target=0), pair("200", "s02", target=2)]
        cells = cells_for(pairs[0], 8.0, 12.0)
        cells.extend(row for selected in pairs[1:] for row in cells_for(selected, 0.0, 0.0))
        histories = {"100": {"rounds": 1, "stop_reason": "visible_pass"},
                     "200": {"rounds": 3, "stop_reason": "visible_pass"}}
        result = review.descriptive(pairs, cells, histories, self.estimator)
        groups = result["groups"]
        self.assertEqual(groups["one_round_visible_pass"]["n_problems"], 1)
        self.assertEqual(groups["multi_round_visible_pass"]["n_pairs"], 3)
        self.assertEqual(groups["combined_visible_pass"]["n_problems"], 2)
        self.assertEqual(groups["all_qualified"]["n_pairs"], 4)
        values = groups["all_qualified"]["effects"]
        self.assertEqual(values["interaction"]["point"], 5.0)
        self.assertEqual(values["interaction_cur_first"]["point"], 4.0)
        self.assertEqual(values["interaction_alt_first"]["point"], 6.0)
        self.assertEqual(values["order_difference"]["point"], 2.0)
        self.assertIsNone(groups["max_rounds"]["effects"]["interaction"]["point"])

    def test_missing_cell_never_becomes_complete_case_subgroup_estimate(self):
        pairs = [pair("100"), pair("200", "s00", target=-2), pair("200", "s01", target=2)]
        cells = [row for selected in pairs for row in cells_for(selected, 2.0, 4.0)]
        cells = [row for row in cells if not (row["problem_id"] == "200" and row["b_id"] == "s01"
                                            and row["condition"] == "neutral_full"
                                            and row["order"] == "alt_first")]
        histories = {pid: {"rounds": 3, "stop_reason": "max_rounds"} for pid in ("100", "200")}
        result = review.make_result(inputs_for(pairs, cells, histories), self.estimator)
        effects = result["descriptive"]["groups"]["max_rounds"]["effects"]
        self.assertIsNone(effects["interaction"]["point"])
        self.assertEqual(effects["interaction"]["n_complete_pairs"], 2)
        self.assertEqual(effects["interaction"]["n_complete_problems"], 1)
        self.assertEqual(effects["interaction_cur_first"]["point"], 2.0)
        self.assertIsNone(result["analysis"]["effects"]["interaction"]["point"])
        self.assertEqual(result["scoring_panel"]["missing_or_invalid_cells"], [{
            "problem_id": "200", "b_id": "s01", "condition": "neutral_full",
            "order": "alt_first", "reason": "missing_cell"}])
        text = review.summary(result)
        section = text.split("| Estimand |", 1)[1].split("point undefined:", 1)[0]
        self.assertEqual(sum(line.startswith("| ") for line in section.splitlines()), 7)

    def test_actual_margin_coverage_is_not_nominal_target_coverage(self):
        pairs = [pair("100", target=1, margin=8, match="fallback"),
                 pair("100", "s01", target=2, margin=2, source="ministral"),
                 pair("200", target=-2, margin=-9, match="fallback")]
        result = review.support(pairs)
        self.assertEqual(result["actual_coverage"]["close_positive"]["pairs"],
                         {"numerator": 1, "denominator": 3})
        self.assertEqual(result["actual_coverage"]["near_boundary"]["problems"],
                         {"numerator": 1, "denominator": 2})
        self.assertEqual(result["missing_slots"], 7)
        target = next(row for row in result["targets"] if row["target"] == 1)
        self.assertEqual(target["actual_margins"], {8: 1})
        self.assertEqual(target["fallback"], 1)
        self.assertEqual(result["selected_sources"]["qwen"]["problems"], 2)

    def test_positive_d_does_not_unlock_itself_after_negative_i(self):
        result = self.result(-2.0, 0.0)
        self.assertGreater(result["analysis"]["effects"]["order_difference"]["ci95"][0], 0)
        self.assertFalse(result["analysis"]["formal_sequence"]["secondary"]["eligible"])
        text = review.summary(result)
        self.assertIn("D (only after I): formal positive-direction test not unlocked", text)
        self.assertIn("Both formal directional gates passed: false", text)
        self.assertIn("I's entire 95% CI is below -0.20", text)

    def test_negative_d_is_not_relabelled_and_positive_i_uses_entire_ci(self):
        result = self.result(0.5, 0.25, neutral_cur=-1.0, neutral_alt=2.0)
        self.assertTrue(result["analysis"]["formal_sequence"]["primary"]["passes_positive_direction"])
        self.assertTrue(result["analysis"]["formal_sequence"]["secondary"]["eligible"])
        self.assertFalse(result["analysis"]["formal_sequence"]["secondary"]["passes_positive_direction"])
        text = review.summary(result)
        self.assertIn("I's entire 95% CI exceeds +0.20", text)
        self.assertIn("D (only after I): formal test eligible, but", text)
        decomposition = result["descriptive"]["groups"]["all_qualified"]["effects"]
        self.assertEqual(decomposition["native_simple_cur_first"]["point"], -0.5)
        self.assertEqual(decomposition["neutral_simple_alt_first"]["point"], 2.0)

    def test_interval_touch_and_absence_do_not_become_equivalence(self):
        result = self.result(0.0, 0.0)
        for interval, expected in (([-0.2, 0.1], "practical magnitude is inconclusive"),
                                   ([-0.1, 0.2], "practical magnitude is inconclusive"),
                                   (None, "practical magnitude is undefined")):
            with self.subTest(interval=interval):
                modified = copy.deepcopy(result)
                primary = modified["analysis"]["effects"]["interaction"]
                primary["ci95"] = interval
                primary["magnitude"] = self.estimator._magnitude(interval)
                self.assertIn(expected, review.summary(modified))

    def test_zero_yield_remains_unmeasured_not_zero_effect(self):
        result = review.make_result(inputs_for([], [], {}), self.estimator)
        self.assertEqual(result["support"]["n_problems"], 0)
        self.assertIsNone(result["analysis"]["effects"]["interaction"]["point"])
        self.assertEqual(result["analysis"]["effects"]["interaction"]["n_valid"], 0)
        rendered = review.documents(result)
        self.assertIn(b"unmeasured/undefined", rendered["summary.md"])
        self.assertIn(b"no_planned_pairs", rendered["result.json"])
        self.assertEqual(json.loads(rendered["result.json"])["support"]["n_pairs"], 0)

    def test_changed_authenticated_source_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            path = Path(temporary) / "frozen.py"
            path.write_bytes(b"raise RuntimeError('must not execute')\n")
            with self.assertRaisesRegex(ValueError, "Authenticated source changed"):
                review._authenticated(path, hashlib.sha256(b"original\n").hexdigest())

    def test_publish_is_create_only_and_verify_detects_without_rewriting(self):
        content = review.documents(self.result(0.25, 0.5))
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

    def test_publish_race_rolls_back_own_file_but_preserves_other_writer(self):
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

    def test_other_repository_stage_output_is_prohibited(self):
        with self.assertRaisesRegex(ValueError, "another repository location/stage"):
            review._output_directory(HERE.parent / "replication-final-code-v1", HERE.parent, analyzing=True)

    def test_verify_does_not_follow_output_file_symlinks(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            target = output / "source.json"
            target.write_bytes(b"{}\n")
            (output / "result.json").symlink_to(target)
            with self.assertRaises(OSError):
                review.verify(output, {"result.json": b"{}\n"})


if __name__ == "__main__":
    unittest.main()
