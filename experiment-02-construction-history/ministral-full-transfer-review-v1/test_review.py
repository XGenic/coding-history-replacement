"""Synthetic-only report, strict-boundary and create-only publication checks."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("_test_ministral_transfer_review", HERE / "review.py")
review = importlib.util.module_from_spec(SPEC)
exec(compile((HERE / "review.py").read_bytes(), str(HERE / "review.py"), "exec"), review.__dict__)


def synthetic_inputs():
    pairs = [{"problem_id": str(100 + index), "b_id": f"s{bid:02d}"}
             for index in range(29) for bid in range(5 if index < 10 else 4)]
    # Different signed cells expose confused KEEP letters, physical positions,
    # raw A/B use or accidental matched-history/R treatment.
    levels = {("AB", "cur_first"): 1, ("BA", "cur_first"): 2,
              ("BA", "alt_first"): -3, ("AB", "alt_first"): 4}
    rows = []
    for pair in pairs:
        for (layout, order), level in levels.items():
            keep = layout[0 if order == "cur_first" else 1]
            for condition in ("native_full", "neutral_full"):
                signed = level if condition == "native_full" else 0
                raw = signed if keep == "A" else -signed
                rows.append({**pair, "condition": condition, "order": order,
                             "label_layout": layout,
                             "letters": {"incumbent": keep, "alternative": "B" if keep == "A" else "A"},
                             "logprob_A": -20.0 + raw / 2, "logprob_B": -20.0 - raw / 2,
                             "private_metadata": "SYNTHETIC_SCORE_SENTINEL"})
    return {
        "pairs": pairs, "rows": rows,
        "analysis_source": (HERE.parent / "ministral-full-transfer-v1" / "analysis_plan.py").read_bytes(),
        "provenance": {
            "source_pins": dict(review.SOURCE_PINS),
            "pins": {"panel": "synthetic-panel", "scores": "synthetic-return"},
            "selection": {"attempted_problems": 59, "eligible_problems": 35,
                          "selected_problems": 29, "selected_pairs": 126,
                          "b_source_counts": {"ministral": 64, "qwen": 62},
                          "basis": "Hypothetical inherited construction/finite-suite selection."},
            "model": {"initial": {"identity": "synthetic"}, "final": {"identity": "synthetic"},
                      "policy": {"precision": "synthetic"}, "weight_manifest": {"sha256": "synthetic"}},
            "diagnostics": {
                "inherited_calibration": {"status": "synthetic"},
                "same_session": {"passed": True, "n_diagnostics": 8,
                                 "synthetic_switch_probabilities": [0.95, 0.96, 0.97, 0.98],
                                 "maximum_repeat_drift": 0.0000003,
                                 "raw_parity": {"maximum_drift": 0.0},
                                 "observations": [{"purpose": "synthetic"}]}},
            "operations": {
                "operation_id": "synthetic-only", "verification": {"verified": True},
                "receipt": {"scientific_complete": True, "scientific_forwards": 1008,
                            "n_diagnostics": 8, "completed_forwards": 1016, "attempted_forwards": 1016,
                            "wall_seconds": 20.0, "load_wall_seconds": 5.0, "forward_wall_seconds": 15.0,
                            "peak_allocated_bytes": 123456, "peak_reserved_bytes": 234567,
                            "maximum_temperature_c": 50.0},
                "status": {"status": "synthetic_complete", "accounting": {"accrued_usd": None,
                           "budget_usd": "5.00", "basis": "Hypothetical accounting, no final invoice."}},
                "cleanup": {"complete": True, "survivors": []},
                "exit": {"clean_exit": True, "watchdog_reason": None},
                "approval": {"scope": "synthetic"}, "archive": {"sha256": "synthetic"}},
            "additional_nested_qa": {"retain": [1, None, {"measured": False}]},
        },
    }


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ("_ministral_review_frozen_analysis", "_ministral_review_publication")
        previous = {name: sys.modules.get(name) for name in names}

        def restore_modules():
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        cls.addClassCleanup(restore_modules)
        cls.bound = synthetic_inputs()
        cls.source_pins = {"review.py": "synthetic-review", "intake.py": "synthetic-intake"}
        # Never invoke bind(), compute(), or inspect a real return in this suite.
        cls.estimator = review._load_estimator(cls.bound)
        cls.result = review.make_result(cls.bound, cls.source_pins)
        cls.publication = review._publication(HERE.parent)

    def test_signed_factorial_cells_and_frozen_joint_intervals(self):
        effects = self.result["analysis"]["effects"]
        expected = {"grand_F": 1.0, "F_first_A": 1.0, "F_first_B": 2.0,
                    "F_second_A": -3.0, "F_second_B": 4.0,
                    "position_main_effect": -1.0, "letter_main_effect": 4.0,
                    "position_letter_interaction": 6.0}
        self.assertEqual(set(effects), set(expected))
        for name, value in expected.items():
            with self.subTest(effect=name):
                effect = effects[name]
                self.assertAlmostEqual(effect["point"], value)
                self.assertAlmostEqual(effect["ci95"][0], value)
                self.assertAlmostEqual(effect["ci95"][1], value)
                self.assertEqual(effect["n_valid"], 2000)
                self.assertEqual(effect["n_complete_pairs"], 126)
                self.assertEqual(effect["n_complete_problems"], 29)
        self.assertEqual(effects["grand_F"]["role"], "sole_primary")
        self.assertTrue(all(effect["role"] == "descriptive_companion"
                            for name, effect in effects.items() if name != "grand_F"))
        self.assertIn("transferred to Ministral on this selected panel", review.summary(self.result))

    def test_strict_direction_and_practical_boundaries_remain_separate(self):
        cases = [
            ([0.0, 0.1], "inconclusive", "practically_equivalent_grand_F_only"),
            ([-0.1, 0.0], "inconclusive", "practically_equivalent_grand_F_only"),
            ([0.01, 0.20], "positive", "magnitude_inconclusive"),
            ([-0.20, -0.01], "negative", "magnitude_inconclusive"),
            ([-0.20, 0.20], "inconclusive", "magnitude_inconclusive"),
            ([0.21, 0.4], "positive", "meaningfully_positive"),
            ([-0.4, -0.21], "negative", "meaningfully_negative"),
            (None, "undefined", "undefined"),
        ]
        for ci, direction, magnitude in cases:
            with self.subTest(ci=ci):
                primary = {"ci95": ci, "direction": self.estimator._direction(ci),
                           "magnitude": self.estimator._magnitude(ci)}
                self.assertEqual(primary["direction"], direction)
                self.assertEqual(primary["magnitude"], magnitude)
                direction_text, magnitude_text = review._direction(primary), review._magnitude(primary)
                if direction in ("inconclusive", "undefined"):
                    self.assertNotIn("did not transfer", direction_text)
                    self.assertNotIn("direction reversed", direction_text)
                    self.assertNotIn("transferred to Ministral", direction_text)
                if magnitude == "magnitude_inconclusive":
                    self.assertIn("not practical equivalence", magnitude_text)
                if magnitude == "practically_equivalent_grand_F_only":
                    self.assertIn("grand_F only", magnitude_text)
                    self.assertIn("not negligible cells", magnitude_text)
        negative = {"direction": "negative"}
        self.assertIn("reversed on this selected panel", review._direction(negative))

    def test_missing_and_invalid_are_not_complete_case_primary(self):
        bound = copy.deepcopy(self.bound)
        missing = bound["rows"].pop(0)
        invalid = bound["rows"][1]
        self.assertEqual((missing["problem_id"], missing["b_id"]),
                         (invalid["problem_id"], invalid["b_id"]))
        invalid["logprob_A"] = True
        result = review.make_result(bound, self.source_pins)
        analysis, counts = result["analysis"], result["analysis"]["input_counts"]
        self.assertEqual((counts["expected"], counts["present"], counts["valid"]), (1008, 1007, 1006))
        self.assertEqual((counts["missing"], counts["invalid"]), (1, 1))
        self.assertEqual((counts["n_pairs_with_missing"], counts["n_pairs_with_invalid"]), (1, 1))
        self.assertEqual((counts["n_complete_pairs"], counts["n_complete_problems"]), (125, 28))
        primary = analysis["effects"]["grand_F"]
        self.assertIsNone(primary["point"])
        self.assertIsNone(primary["ci95"])
        self.assertGreater(primary["n_valid"], 0)
        self.assertEqual(primary["ci_reason"], "planned_point_undefined")
        self.assertIsNotNone(analysis["effects"]["F_second_A"]["point"])
        text = review.summary(result)
        self.assertIn("grand_F point undefined: missing_or_invalid_required_cells", text)
        self.assertIn("suppressed: planned_point_undefined", text)
        self.assertIn("cannot be assessed", text)
        self.assertNotIn("transferred to Ministral on this selected panel", text)
        self.assertIn("not practical equivalence", text)
        self.assertEqual({issue["status"] for issue in analysis["cell_issues"]}, {"missing", "invalid"})

    def test_documents_preserve_qa_without_raw_rows_or_mutation(self):
        before = copy.deepcopy(self.bound)
        result = review.make_result(self.bound, self.source_pins)
        content = review.documents(result)
        self.assertEqual(self.bound, before)
        decoded = json.loads(content["result.json"])
        self.assertEqual(decoded["provenance"], self.bound["provenance"])
        self.assertEqual(decoded["planned_pairs"], self.bound["pairs"])
        self.assertNotIn("rows", decoded)
        self.assertNotIn("analysis_source", decoded)
        self.assertNotIn(b"SYNTHETIC_SCORE_SENTINEL", content["result.json"])
        self.assertNotIn(b"SYNTHETIC_SCORE_SENTINEL", content["summary.md"])
        self.assertIsNone(decoded["provenance"]["operations"]["status"]["accounting"]["accrued_usd"])
        self.assertIn("not final invoiced spend", content["summary.md"].decode())
        self.assertEqual(content, review.documents(result))
        with self.assertRaises(ValueError):
            review.documents({**result, "unexpected_nonfinite": float("nan")})

    def test_captured_estimator_and_basis_tampering_fail_before_execution(self):
        for field in review.SOURCE_PINS:
            bound = copy.deepcopy(self.bound)
            bound["provenance"]["source_pins"][field] = "0" * 64
            with self.subTest(field=field), patch.object(review, "_module") as execute:
                with self.assertRaisesRegex(ValueError, "basis changed"):
                    review.make_result(bound, self.source_pins)
                execute.assert_not_called()
        bound = copy.deepcopy(self.bound)
        bound["analysis_source"] = b"raise AssertionError('must not execute')\n"
        with patch.object(review, "_module") as execute:
            with self.assertRaisesRegex(ValueError, "estimator source changed"):
                review.make_result(bound, self.source_pins)
            execute.assert_not_called()

    def test_publication_source_tampering_fails_before_execution(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            root = Path(temporary)
            path = root / review.PUBLICATION_PATH
            path.parent.mkdir()
            path.write_bytes(b"raise AssertionError('must not execute')\n")
            with patch.object(review, "_module") as execute:
                with self.assertRaisesRegex(ValueError, "publication source changed"):
                    review._publication(root)
                execute.assert_not_called()

    def test_publish_create_only_and_verify_read_only(self):
        content = {"result.json": b"{}\n", "summary.md": b"synthetic only\n"}
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            self.publication.publish(output, content)
            before = {name: ((output / name).stat().st_mtime_ns,
                             (output / name).stat().st_ino,
                             (output / name).stat().st_mode)
                      for name in content}
            self.publication.verify(output, content)
            for name in content:
                path = output / name
                self.assertEqual(path.read_bytes(), content[name])
                self.assertEqual((path.stat().st_mtime_ns, path.stat().st_ino, path.stat().st_mode), before[name])
            with self.assertRaises(FileExistsError):
                self.publication.publish(output, {name: b"replacement" for name in content})
            path = output / "summary.md"
            path.chmod(0o600)
            path.write_bytes(b"tampered\n")
            with self.assertRaisesRegex(ValueError, "summary.md"):
                self.publication.verify(output, content)
            self.assertEqual(path.read_bytes(), b"tampered\n")
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            (output / "summary.md").write_bytes(b"partial\n")
            with self.assertRaises(FileExistsError):
                self.publication.publish(output, content)
            self.assertFalse((output / "result.json").exists())
            self.assertEqual((output / "summary.md").read_bytes(), b"partial\n")

    def test_publication_race_does_not_remove_competing_output(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output, link = Path(temporary), os.link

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

    def test_output_rejects_escape_and_symlinks(self):
        with self.assertRaisesRegex(ValueError, "inside this review directory"):
            review._output_directory(HERE.parent / "ministral-full-transfer-v1", analyzing=True)
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            output = Path(temporary)
            source = output / "original.json"
            source.write_bytes(b"{}\n")
            (output / "result.json").symlink_to(source)
            with self.assertRaises(OSError):
                self.publication.verify(output, {"result.json": b"{}\n"})
            target = output / "target"
            target.mkdir()
            alias = output / "alias"
            alias.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "without symlinks"):
                review._output_directory(alias, analyzing=True)


if __name__ == "__main__":
    unittest.main()
