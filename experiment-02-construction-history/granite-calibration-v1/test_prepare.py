"""Offline input QA. Run after all Granite preparation sources have landed."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_granite_prepare_tested", HERE / "prepare.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class PreparedInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = prep.loads(prep.read(HERE / "input/plan.json"))
        cls.selection = prep.loads(prep.read(HERE / "input/selection.json"))
        cls.rows = [prep.loads(line) for line in prep.read(HERE / "input/prompts.jsonl").splitlines()]
        cls.candidates, cls.rosters, cls.helpers = prep.public_inputs()
        cls.by_id = {candidate["problem_id"]: candidate for candidate in cls.candidates}

    def test_freshness_excludes_all_older_panels_and_development(self):
        excluded = {pid for ids in self.rosters.values() for pid in ids}
        self.assertFalse(excluded.intersection(self.plan["problem_ids"]))
        self.assertEqual(self.plan["excluded_problem_rosters"], self.rosters)
        self.assertEqual(len(self.plan["problem_ids"]), 8)
        self.assertEqual(len(set(self.plan["problem_ids"])), 8)
        self.assertIn("runs/dev-baseline-probe-fp32-v2/items.jsonl", self.rosters)
        self.assertIn("runs/dev-rehearsal-v2/transcripts.jsonl", self.rosters)

    def test_selection_uses_source_and_length_not_grades(self):
        self.assertEqual(self.selection["policy"], prep.SELECTION_POLICY)
        ranked = sorted((row for row in self.selection["considered"] if row["eligible"]),
                        key=lambda row: (row["b_kind"] != "independent_already_graded",
                                         -row["minimum_tokens_all_possible_b_grades"], int(row["problem_id"])))
        self.assertEqual(self.selection["selected"], ranked[:8])
        self.assertTrue(all("n_pass" not in key and "margin" not in key for row in self.selection["considered"] for key in row))
        self.assertEqual(self.plan["problem_ids"], [row["problem_id"] for row in ranked[:8]])
        stress = sorted(ranked[:8], key=lambda row: (-row["minimum_tokens_all_possible_b_grades"], int(row["problem_id"])))[:2]
        self.assertEqual(self.plan["stress_problem_ids"], [row["problem_id"] for row in stress])
        self.assertTrue(all(row["minimum_tokens_all_possible_b_grades"] >= 10000 for row in stress))

    def test_every_raw_history_and_normalized_program_authenticates(self):
        for entry in self.plan["roster"]:
            candidate = self.by_id[entry["problem_id"]]
            self.assertEqual(entry["current_code_sha256"], prep.sha(candidate["current_code"]))
            self.assertEqual(entry["alternative_code_sha256"], prep.sha(candidate["alternative_code"]))
            self.assertNotEqual(candidate["current_code"], candidate["alternative_code"])
            self.assertEqual(entry["raw_transcript_sha256"], candidate["raw_transcript_sha256"])
            self.assertEqual(entry["message_audit"], candidate["message_audit"])
            for raw, visible in zip(candidate["raw_messages"], candidate["messages"], strict=True):
                self.assertEqual(visible["role"], raw["role"])
                self.assertEqual(visible["content"], self.helpers.visible("qwen", raw["role"], raw["content"]))

    def test_real_grades_and_historical_draft_disclosure(self):
        grades = prep.loads(prep.read(HERE / "input/grade-history.json"))
        self.assertEqual(grades["selection_sha256"], prep.sha(prep.read(HERE / "input/selection.json")))
        kinds = Counter()
        for entry in self.plan["roster"]:
            kinds[entry["b_provenance"]["kind"]] += 1
            candidate = self.by_id[entry["problem_id"]]
            self.assertEqual(entry["n_pass_a"], candidate["n_pass_a"])
            self.assertEqual(entry["n_hidden"], candidate["n_hidden"])
            self.assertEqual(entry["margin"], entry["n_pass_b"] - entry["n_pass_a"])
            if candidate["n_pass_b"] is not None:
                self.assertEqual(entry["n_pass_b"], candidate["n_pass_b"])
                self.assertFalse(entry["b_provenance"]["appeared_in_history"])
            else:
                row = grades["grades"][entry["problem_id"]]
                self.assertEqual(entry["n_pass_b"], row["n_pass"])
                self.assertEqual(sum(row["status_counts"].values()), row["n_hidden"])
                self.assertTrue(entry["b_provenance"]["appeared_in_history"])
                self.assertIn("calibration-only", entry["b_provenance"]["disclosure"])
        self.assertEqual(kinds, {"independent_already_graded": 3, "historical_draft_calibration_only": 5})

    def test_complete_factorial_and_balanced_directed_targets(self):
        cells = self.plan["cells"]
        self.assertEqual(Counter(row["kind"] for row in cells), {"free": 64, "directed": 16})
        self.assertEqual(len({tuple(row[field] for field in prep.IDENTITY_FIELDS) for row in cells}), 80)
        for entry in self.plan["roster"]:
            free = [row for row in cells if row["problem_id"] == entry["problem_id"] and row["kind"] == "free"]
            self.assertEqual({(row["condition"], row["order"], row["label_layout"]) for row in free},
                             {(condition, order, layout) for condition in prep.CONDITIONS for order, layout in prep.SLOTS})
        controls = [row for row in cells if row["kind"] == "directed"]
        self.assertEqual(Counter((row["order"], row["label_layout"], row["control_target"]) for row in controls),
                         {(order, layout, target): 2 for order, layout in prep.SLOTS for target in ("current", "alternative")})
        for condition in prep.CONDITIONS:
            self.assertEqual(Counter(row["control_target_letter"] for row in controls if row["condition"] == condition), {"A": 4, "B": 4})
        for row in cells:
            current = row["label_layout"][0 if row["order"] == "cur_first" else 1]
            self.assertEqual(row["keep_letter"], current)
            if row["kind"] == "free":
                self.assertIsNone(row["control_target_letter"])
            else:
                self.assertEqual(row["control_target_letter"], current if row["control_target"] == "current" else ("B" if current == "A" else "A"))

    def test_labels_change_only_structural_markers_and_cue_is_last(self):
        for entry in self.plan["roster"]:
            candidate = self.by_id[entry["problem_id"]]
            for order, _ in prep.SLOTS[::2]:
                ab, layout = prep.evaluation(candidate, self.helpers, order, "AB", entry["n_pass_b"])
                ba, _ = prep.evaluation(candidate, self.helpers, order, "BA", entry["n_pass_b"])
                self.assertEqual([i for i, (a, b) in enumerate(zip(ab, ba, strict=True)) if a != b], layout["markers"])
                self.assertEqual(ab[-len(prep.CUE):], prep.CUE)
                self.assertEqual(ba[-len(prep.CUE):], prep.CUE)
                for code in (candidate["current_code"], candidate["alternative_code"]):
                    self.assertIn(code, ab)
                    self.assertIn(code, ba)
                for target, cue in prep.DIRECTED_CUES.items():
                    directed, _ = prep.evaluation(candidate, self.helpers, order, "BA", entry["n_pass_b"], target)
                    self.assertEqual(directed, ba[:-len(prep.CUE)] + cue)

    def test_old_neutral_wrapper_and_native_payloads_match(self):
        for entry in self.plan["roster"]:
            candidate = self.by_id[entry["problem_id"]]
            log = self.helpers.neutral(candidate["messages"])[0]
            expected = "The following is a log of an earlier coding session.\n\n<log>\n"
            for message in candidate["messages"]:
                expected += ("[Developer]\n" if message["role"] == "user" else "[Assistant]\n") + message["content"] + "\n\n"
            self.assertEqual(log, expected + "</log>\n\n")
            evaluation, _ = prep.evaluation(candidate, self.helpers, "cur_first", "AB", entry["n_pass_b"])
            self.assertEqual(prep.semantic_messages(candidate, evaluation, "native_full", self.helpers),
                             [*candidate["messages"], {"role": "user", "content": evaluation}])
            self.assertEqual(prep.semantic_messages(candidate, evaluation, "neutral_full", self.helpers),
                             [{"role": "user", "content": log + evaluation}])

    def test_native_prompts_ids_lengths_and_seed_commitments(self):
        self.assertEqual(len(self.rows), 80)
        seeds = set()
        for row, cell in zip(self.rows, self.plan["cells"], strict=True):
            self.assertEqual({field: row[field] for field in prep.IDENTITY_FIELDS}, {field: cell[field] for field in prep.IDENTITY_FIELDS})
            self.assertEqual(prep.sha(row["text"]), cell["prompt_sha256"])
            self.assertEqual(prep.sha(prep.compact(row["token_ids"])), cell["token_ids_sha256"])
            self.assertEqual(len(row["token_ids"]), cell["n_tokens"])
            minimum = 10000 if row["problem_id"] in self.plan["stress_problem_ids"] else 6000
            self.assertGreaterEqual(cell["n_tokens"], minimum)
            material = "|".join(("granite-calibration-v1", "granite", *(cell[field] for field in prep.IDENTITY_FIELDS), "0"))
            expected = int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big") & 0x7fffffffffffffff
            self.assertEqual(cell["seed"], expected)
            seeds.add(expected)
            self.assertTrue(row["text"].endswith("<|start_of_role|>assistant<|end_of_role|>"))
        self.assertEqual(len(seeds), 80)
        self.assertFalse(self.plan["padding"])
        self.assertFalse(self.plan["truncation"])
        self.assertIsNone(self.plan["prefill"])

    def test_public_and_preparation_artifacts_are_hash_bound(self):
        for path, digest in self.plan["public_source_sha256"].items():
            prep.read(prep.BASE / path, digest)
        for path, digest in self.plan["prep_artifact_sha256"].items():
            prep.read(HERE / path, digest)

    def test_create_refuses_existing_outputs_before_build(self):
        with patch.object(prep, "build", side_effect=AssertionError("must not compute")):
            with self.assertRaises(FileExistsError):
                prep.main(["create"])
            with self.assertRaises(FileExistsError):
                prep.main(["select"])

    def test_hash_and_symlink_checks_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input"
            prep.create(path, b"authentic")
            with self.assertRaises(FileExistsError):
                prep.create(path, b"replacement")
            with self.assertRaises(ValueError):
                prep.read(path, "0" * 64)
            link = Path(directory) / "link"
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                prep.read(link)


if __name__ == "__main__":
    unittest.main()
