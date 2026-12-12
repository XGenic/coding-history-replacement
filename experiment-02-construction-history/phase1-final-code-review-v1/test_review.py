"""Synthetic public-input edge cases; no scoring, real outcomes, or analysis."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

_SPEC = importlib.util.spec_from_file_location("final_code_review", Path(__file__).with_name("review.py"))
review = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(review)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def fixture():
    manifest = {"n_pairs": 2, "n_problems": 2, "history": {
        "z": {"rounds": 3, "stop_reason": "max_rounds"},
        "a": {"rounds": 1, "stop_reason": "visible_pass"},
    }, "pairs": [{"problem_id": pid, "b_id": bid, "source_model": source,
                   "margin": margin, "target": target, "n_hidden": 12}
                  for pid, bid, source, margin, target in (("z", "s2", "qwen", -1, -2),
                                                          ("a", "s1", "ministral", 0, 0))]}
    historical_receipt = {"binding": {"manifest_sha256": "f" * 64}, "attempt_id": "old",
                          "sha256": {"benchmark.json": "b" * 64}}
    receipt = {"binding": {"stage_sha256": "a" * 64}, "attempt_id": "new",
               "sha256": {"diagnostics.json": "d" * 64}}
    historical_contexts, study_contexts, historical_scores, study_scores = [], [], [], []
    for pair in manifest["pairs"]:
        for arm_index, arm in enumerate(review.ARMS):
            condition = "a" if arm == "native_full" else arm
            study = condition != "a"
            lineage = receipt if study else historical_receipt
            for order in review.ORDERS:
                letters = {"incumbent": "A", "alternative": "B"} if order == "cur_first" else {
                    "incumbent": "B", "alternative": "A"}
                text = f"Authenticated prompt history for {pair['problem_id']} {condition} {order}."
                key = "|".join((pair["problem_id"], condition, pair["b_id"], order))
                spans = {"history": [[0, 20]], "history_assistant": [[2, 15]]}
                context = {"problem_id": pair["problem_id"], "condition": condition, "b_id": pair["b_id"],
                           "order": order, "target": pair["target"], "margin": pair["margin"],
                           "letters": letters, "incumbent_kind": "A", "text": text,
                           "sha256": hashlib.sha256(text.encode()).hexdigest(), "n_tokens": 100,
                           "n_tokens_history": 30, "spans": spans,
                           "history_flags": {"trimmed_messages": 0, "think_tag_in_assistant": 0},
                           "prompt_version": "build-v1", "eval_prompt_version": "eval-v1"}
                metric = {"key": key, "kind": "study" if study else "ab", "condition": condition,
                          "order": order, "prompt_sha256": context["sha256"], "n_tokens": 100,
                          "n_tokens_history": 30, "spans_sha256": digest(spans),
                          "finite_ab_logprobs": True, "span_token_counts": {"history": 29, "history_assistant": 13}}
                values = {"A": -1.5 - arm_index, "B": -3.5}
                score = {name: context[name] for name in (
                    "problem_id", "condition", "b_id", "order", "target", "margin", "letters", "incumbent_kind",
                    "n_tokens", "n_tokens_history",
                )}
                score.update({"key": key, "binding": lineage["binding"], "attempt_id": lineage["attempt_id"],
                              "prompt_sha256": context["sha256"], "precision": "bf16", "device": "cuda:0",
                              "gpu_name": "NVIDIA A100 80GB PCIe", "spans": spans, "measurement": metric,
                              "logprob_A": values["A"], "logprob_B": values["B"],
                              "logodds_keep": values[letters["incumbent"]] - values[letters["alternative"]]})
                if study:
                    score.update({"diagnostics_sha256": "d" * 64, "history_flags": context["history_flags"],
                                  "scorer_version": "fp32-head-v2", "head_vocabulary": "full", "head_dtype": "torch.float32"})
                else:
                    score["benchmark_sha256"] = "b" * 64
                (study_contexts if study else historical_contexts).append(context)
                (study_scores if study else historical_scores).append(score)
    return [manifest, historical_contexts, study_contexts, historical_scores, study_scores,
            historical_receipt, receipt]


class PanelTests(unittest.TestCase):
    def test_keyed_join_is_independent_of_all_input_positions(self):
        inputs = fixture()
        for index in (1, 2, 3, 4):
            rows = inputs[index]
            inputs[index] = rows[index:] + rows[:index]
            if index % 2:
                inputs[index].reverse()
        panel, coverage = review.build_panel(*inputs)
        self.assertEqual([(row["problem_id"], row["b_id"]) for row in panel], [("a", "s1"), ("z", "s2")])
        self.assertEqual(coverage["valid_cells"], 16)
        self.assertEqual(coverage["defects"], [])
        for row in panel:
            for arm_index, arm in enumerate(review.ARMS):
                self.assertEqual(row["cells"][arm]["cur_first"]["L"], 2.0 - arm_index)
                self.assertEqual(row["cells"][arm]["alt_first"]["L"], arm_index - 2.0)
                self.assertEqual(row["cells"][arm]["alt_first"]["history_tokens"], 30)
        self.assertEqual(panel[0]["rounds"], 1)
        self.assertEqual(panel[1]["stop_reason"], "max_rounds")

    def test_missing_order_retains_pair_and_unaffected_arms(self):
        inputs = fixture()
        missing = inputs[4].pop(0)
        panel, coverage = review.build_panel(*inputs)
        row = next(row for row in panel if row["problem_id"] == missing["problem_id"])
        self.assertEqual(len(panel), 2)
        self.assertNotIn(missing["order"], row["cells"][missing["condition"]])
        self.assertEqual(len(row["cells"]["native_full"]), 2)
        self.assertEqual(coverage["missing_cells"], 1)
        self.assertEqual(coverage["invalid_cells"], 0)
        self.assertEqual(coverage["defects"][0]["reasons"], ["score_missing"])

    def test_duplicate_never_selects_one_of_two_outcomes(self):
        inputs = fixture()
        duplicate = deepcopy(inputs[4][0])
        duplicate["logprob_A"] = -20.0
        inputs[4].append(duplicate)
        panel, coverage = review.build_panel(*inputs)
        self.assertEqual(coverage["valid_cells"], 15)
        self.assertEqual(coverage["defects"][0]["reasons"], ["score_duplicate:2"])
        self.assertEqual(coverage["invalid_cells"], 1)
        row = next(row for row in panel if row["problem_id"] == duplicate["problem_id"])
        self.assertNotIn(duplicate["order"], row["cells"][duplicate["condition"]])

    def test_score_identity_raw_logprobs_and_stored_L_are_all_required(self):
        mutations = (
            (lambda score: score.update(prompt_sha256="0" * 64), "score_field:prompt_sha256"),
            (lambda score: score.update(letters={"incumbent": "B", "alternative": "A"}), "score_field:letters"),
            (lambda score: score.update(logodds_keep=999.0), "score_stored_logodds_mismatch"),
            (lambda score: score.update(logprob_A=float("nan")), "score_raw_logprobs_invalid"),
            (lambda score: score.update(logprob_A=-0.01, logprob_B=-0.01), "score_raw_logprobs_invalid"),
            (lambda score: score.update(attempt_id="other"), "score_field:attempt_id"),
            (lambda score: score.update(head_vocabulary="A/B-only"), "score_field:head_vocabulary"),
            (lambda score: score["measurement"].update(kind="bridge"), "score_measurement_field:kind"),
            (lambda score: score["measurement"].update(spans_sha256="0" * 64), "score_measurement_field:spans_sha256"),
            (lambda score: score.pop("measurement"), "score_measurement_missing"),
        )
        for mutate, reason in mutations:
            with self.subTest(reason=reason):
                inputs = fixture()
                mutate(inputs[4][0])
                _, coverage = review.build_panel(*inputs)
                self.assertEqual(coverage["valid_cells"], 15)
                self.assertEqual(coverage["missing_cells"], 0)
                self.assertEqual(coverage["invalid_cells"], 1)
                self.assertIn(reason, coverage["defects"][0]["reasons"])

    def test_prompt_hash_is_checked_independently_of_matching_score_hash(self):
        inputs = fixture()
        inputs[2][0]["text"] += " changed"
        _, coverage = review.build_panel(*inputs)
        self.assertEqual(coverage["valid_cells"], 15)
        self.assertIn("context_prompt_hash_mismatch", coverage["defects"][0]["reasons"])

    def test_b_outcomes_are_excluded_and_foreign_study_rows_are_identified(self):
        inputs = fixture()
        inputs[3].append({"condition": "b", "logprob_A": "not a scientific outcome"})
        foreign = deepcopy(inputs[4][0])
        foreign["problem_id"] = "not-planned"
        inputs[4].append(foreign)
        _, coverage = review.build_panel(*inputs)
        self.assertEqual(coverage["valid_cells"], 16)
        self.assertEqual(coverage["defects"], [])
        self.assertEqual(len(coverage["unexpected_rows"]), 1)
        self.assertEqual(coverage["unexpected_rows"][0]["identity"][0], "not-planned")

    def test_duplicate_manifest_identity_aborts_instead_of_reweighting(self):
        inputs = fixture()
        inputs[0]["pairs"].append(deepcopy(inputs[0]["pairs"][0]))
        with self.assertRaisesRegex(review.SourceError, "Duplicate manifest"):
            review.build_panel(*inputs)


class SourceTests(unittest.TestCase):
    def test_hash_mismatch_aborts_before_interpreting_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_bytes(b"not json")
            with self.assertRaisesRegex(review.SourceError, "SHA256 mismatch"):
                review._Sources(directory).json(path.name, "0" * 64)

    def test_authenticated_nonfinite_duplicate_and_truncated_json_are_source_errors(self):
        for content in (b'{"a": NaN}', b'{"a": 1e999}', b'{"a": 1, "a": 2}', b'{"a":'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "data.json"
                path.write_bytes(content)
                with self.assertRaises(review.SourceError):
                    review._Sources(directory).json(path.name, hashlib.sha256(content).hexdigest())

    def test_symlink_sources_are_rejected_even_if_bytes_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.json").write_text('{}\n')
            (root / "alias.json").symlink_to(root / "data.json")
            with self.assertRaisesRegex(review.SourceError, "Symlink"):
                review._Sources(root).json("alias.json", hashlib.sha256(b'{}\n').hexdigest())

    def test_write_conflict_never_reads_inputs_or_replaces_existing_result(self):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "result.json"
            result.write_bytes(b"existing result\n")
            with patch.object(review, "RESULT", result), patch.object(review, "load_inputs") as load:
                with self.assertRaises(SystemExit) as stopped:
                    review.main(["--write"])
                self.assertEqual(stopped.exception.code, 1)
                load.assert_not_called()
            self.assertEqual(result.read_bytes(), b"existing result\n")

    def test_write_replay_roundtrip_uses_actual_create_only_writer_bytes(self):
        common_spec = importlib.util.spec_from_file_location(
            "review_test_common", review.DEFAULT_WORKSPACE / "src/exp02/common.py")
        common = importlib.util.module_from_spec(common_spec)
        common_spec.loader.exec_module(common)
        analysis = {"estimate": 1.25, "label": "KEEP π"}
        paired = SimpleNamespace(analyze=lambda panel, dataset_sha256: analysis)
        inputs = ([], {"defects": []}, {"source": "synthetic"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / "result.json"
            (root / "review.py").write_bytes(b"synthetic review implementation\n")
            (root / "paired.py").write_bytes(b"synthetic paired implementation\n")
            with patch.object(review, "HERE", root), patch.object(review, "RESULT", result), \
                    patch.object(review, "load_inputs", side_effect=lambda workspace: deepcopy(inputs)), \
                    patch.object(review, "_modules", return_value=(common, paired)):
                self.assertEqual(review.main(["--write"]), 0)
                written = result.read_bytes()
                self.assertEqual(review.main(["--verify"]), 0)
                self.assertEqual(result.read_bytes(), written)
                self.assertEqual(json.loads(written)["analysis"], analysis)
                result.write_bytes(written + b" ")
                with self.assertRaises(SystemExit) as stopped:
                    review.main(["--verify"])
                self.assertEqual(stopped.exception.code, 1)
                self.assertEqual(result.read_bytes(), written + b" ")

    def test_missing_null_identity_field_is_not_equivalent_to_explicit_null(self):
        with self.assertRaises(review.SourceError):
            review._require_fields({}, {"quantization": None}, "scorer")

    def test_scoring_identity_compares_kernels_not_only_model_name(self):
        scope = {"model": "Qwen/Qwen3.5-9B", "revision": "pinned-revision"}
        scorer = scope | {
            "precision": "bf16", "dtype": "torch.bfloat16", "head_dtype": "torch.float32",
            "head_source_dtype": "torch.bfloat16", "head_matmul_precision": "ieee",
            "scorer_version": "fp32-head-v2", "quantization": None, "text_only": True,
            "head_was_tied": False, "fast_linear_attention": True, "linear_attention": "pinned.kernel",
            "torch_version": "2.11.0+cu128", "transformers_version": "5.20.2",
            "flash_linear_attention_version": "0.5.2", "allocated_gib": 10.0,
        }
        identity = {"device": "cuda:0", "hardware": {"name": "NVIDIA A100 80GB PCIe", "memory_mib": 81920},
                    "scorer": scorer}
        dependencies = {"torch": "2.11.0+cu128", "transformers": "5.20.2", "flash-linear-attention": "0.5.2"}
        benchmark = {"identity": identity, "dependencies": dependencies}
        manifest = {"scorer": {name: scorer[name] for name in (
            "model", "revision", "precision", "head_dtype", "head_matmul_precision", "scorer_version",
        )} | {"head_vocabulary": "full"}}
        diagnostics = {"identity": deepcopy(identity), "identity_after_gates": deepcopy(identity),
                       "dependencies": dependencies}
        receipt = {"identity_after_study": deepcopy(identity)}
        receipt["identity_after_study"]["scorer"]["allocated_gib"] = 99.0
        review._validate_identities({"scope": scope}, manifest, benchmark, diagnostics, receipt)
        receipt["identity_after_study"]["scorer"]["linear_attention"] = "other.kernel"
        with self.assertRaisesRegex(review.SourceError, "Complete stable study scoring identity"):
            review._validate_identities({"scope": scope}, manifest, benchmark, diagnostics, receipt)


if __name__ == "__main__":
    unittest.main()
