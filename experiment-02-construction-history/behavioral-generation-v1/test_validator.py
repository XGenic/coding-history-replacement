"""Synthetic-only verifier counterexamples; never loads weights or study outputs."""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def load_source(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
validator = load_source("synthetic_behavior_validator", HERE / "validator.py")
# The authoritative grammar is immutable; do not replace it with a test parser.
parser = load_source("synthetic_frozen_parser", HERE.parent / "behavioral-boundary-v1" / "parser.py")
STAGE_PIN = "1" * 64


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class NativeSyntheticTokenizer:
    """Small explicit native vocabulary, including byte and special cases."""
    pieces = {0: "synthetic", 1: "A", 2: "B", 3: "<eos>", 4: " ", 5: "<special>", 6: "<byte:ff>", 7: "x"}
    decoded = {**pieces, 6: "\ufffd"}

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens is not False:
            raise AssertionError("special token insertion is forbidden")
        return {"synthetic": [0], "A": [1], "B": [2]}[text]

    def convert_ids_to_tokens(self, token_id):
        return self.pieces.get(token_id)

    def convert_tokens_to_ids(self, piece):
        return next((token_id for token_id, value in self.pieces.items() if value == piece), None)

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens is not False or clean_up_tokenization_spaces is not False:
            raise AssertionError("lossy decoder flags are forbidden")
        # Undefined padded ID 8 deliberately models a decoder silently skipping it.
        return "".join(self.decoded.get(token_id, "") for token_id in ids)


TOKENIZER = NativeSyntheticTokenizer()
MODEL = {"label_ids": {"A": 1, "B": 2}, "stop_ids": [3], "vocab_size": 9,
         "max_position_embeddings": 1024, "hf_id": "synthetic-only", "revision": "synthetic-only"}


def synthetic_runtime_fixture(runtime, model_policy):
    """Portable identity-gate fixture, with fake model/source/shard pins only."""
    fake_pins = {
        evaluator: {"hf_id": "synthetic-only/" + evaluator, "revision": "synthetic-no-checkpoint",
                    "tree_sha256": "7" * 64}
        for evaluator in validator.EVALUATORS
    }
    policy = {
        "schema": runtime.SCHEMA, "precision": deepcopy(runtime.PRECISION),
        "execution": deepcopy(runtime.EXECUTION),
        "runtime": {"python": "3.13.13", "versions": deepcopy(runtime.VERSIONS),
                    "transformers_sources_sha256": {"models/qwen3_5/modeling_qwen3_5.py": "8" * 64}},
        "models": {},
    }
    for evaluator in validator.EVALUATORS:
        policy["models"][evaluator] = {
            **deepcopy(model_policy), **fake_pins[evaluator], "tokenizer_vocab_size": 6,
            "metadata": {"config.json": {"sha256": "9" * 64}, "tokenizer.json": {"sha256": "a" * 64}},
            "text_config": {"hidden_size": 2, "tie_word_embeddings": False},
            "model_class": "SyntheticOnlyNativeModel", "backbone_class": "SyntheticOnlyBackbone",
            "text_mapping": {"lm_head.weight": "synthetic.safetensors", "backbone.weight": "synthetic.safetensors"},
            "parameter_elements": 28, "excluded_tensors": [],
            "shards": {"synthetic.safetensors": {"lfs_sha256": "b" * 64, "size": 84}},
        }
    identities = {}
    for evaluator, entry in policy["models"].items():
        head_elements = entry["vocab_size"] * entry["text_config"]["hidden_size"]
        dtype_elements = {"float32": head_elements, "bfloat16": entry["parameter_elements"] - head_elements}
        identities[evaluator] = {
            "schema": runtime.SCHEMA + "-identity", "evaluator": evaluator,
            "policy_sha256": sha(compact(policy)), "runtime": deepcopy(policy["runtime"]),
            "hf_id": entry["hf_id"], "revision": entry["revision"], "tree_sha256": entry["tree_sha256"],
            "config_sha256": entry["metadata"]["config.json"]["sha256"],
            "tokenizer_sha256": entry["metadata"]["tokenizer.json"]["sha256"],
            "stop_ids": entry["stop_ids"], "vocab_size": entry["vocab_size"],
            "max_position_embeddings": entry["max_position_embeddings"],
            "precision": deepcopy(runtime.PRECISION), "execution": deepcopy(runtime.EXECUTION),
            "qwen_kernels": ({**runtime._kernel_policy(policy["runtime"]),
                              "observed_calls": {name: 1 for name in runtime.QWEN_FUNCTIONS}}
                             if evaluator == "qwen" else None),
            "device": {"name": "synthetic test-only CUDA device", "uuid": "01234567-89ab-cdef-0123-456789abcdef",
                       "capability": [8, 0], "total_memory_bytes": 2**20, "visible_devices": 1},
            "loading": {
                "model_class": entry["model_class"], "backbone_class": entry["backbone_class"],
                "parameter_tensors": len(entry["text_mapping"]), "parameter_elements": entry["parameter_elements"],
                "parameter_bytes": 4 * head_elements + 2 * dtype_elements["bfloat16"],
                "parameter_elements_by_dtype": dtype_elements, "device": "cuda:0",
                "head_shape": [entry["vocab_size"], entry["text_config"]["hidden_size"]],
                "head_dtype": "float32", "head_tied": False,
                "rotary_class": "Qwen3_5TextRotaryEmbedding" if evaluator == "qwen" else "Ministral3RotaryEmbedding",
                "rotary_dtype": "float32", "all_parameters_loaded": True, "no_meta_tensors": True,
                "text_mapping_sha256": sha(compact(entry["text_mapping"])), "excluded_tensor_count": 0,
            },
            "shards": {"synthetic.safetensors": {
                "sha256": "b" * 64, "bytes_verified": 84, "descriptor_stat": [1, 1, 0o100644, 1, 84, 1, 1],
                "held_descriptor": True,
            }},
            "evidence": "loader-observed; externally authenticated receipt required; JSON is not independent attestation",
        }
    return policy, identities, fake_pins


def payload(ids=(1, 3)):
    ids = list(ids)
    first = ids[0]
    piece = TOKENIZER.convert_ids_to_tokens(first)
    return {
        "token_ids": ids, "finish_reason": "eos" if ids[-1] == 3 else "length",
        "text": TOKENIZER.decode(ids[:-1] if ids[-1] == 3 else ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        "first_token": {"id": first, "piece": piece,
                        "piece_utf8_b64": base64.b64encode(piece.encode("utf-8")).decode("ascii") if piece is not None else "",
                        "text": TOKENIZER.decode([first], skip_special_tokens=False, clean_up_tokenization_spaces=False)},
        "first_logprob": {"A": -2.0, "B": -3.0},
    }


def approval(mode, run_dir, *, reference=None):
    science = mode == "science"
    created = "2026-12-10T00:02:00Z" if science else "2026-12-10T00:00:00Z"
    return {
        "schema": "behavioral-generation-approval-v1", "stage_sha256": STAGE_PIN,
        "mode": mode, "approval_id": "synthetic-" + mode,
        "created_utc": created, "not_before_utc": created, "expires_utc": "2026-12-10T00:10:00Z",
        "host": {"hostname": "synthetic", "machine_id_sha256": "2" * 64, "gpu_uuid": "synthetic-gpu", "gpu_name": "synthetic"},
        "paths": {"stage": str(run_dir.parent / "stage"), "run_dir": str(run_dir), "python": "/synthetic/python", "python_realpath": "/synthetic/python-real"},
        "budget": {"currency": "USD", "all_in_hourly_rate": 1.0, "accrued_spend": 2.0,
                   "as_of_utc": "2026-12-10T00:00:00Z", "cap": 10.0},
        "limits": {"wall_seconds": 120, "kill_utc": "2026-12-10T00:10:00Z", "provider_deadline_utc": "2026-12-10T00:11:00Z",
                   "max_gpu_temperature_c": 90, "min_free_disk_bytes": 1000},
        "supervision": {"operator": "synthetic", "provider_stop_owner": "synthetic", "accounting_owner": "synthetic", "disconnect_safe": True},
        "calibration": reference,
    }


def operations(mode, count, status):
    science = mode == "science"
    return {
        "attempt_id": "synthetic-" + mode, "controller_pid": 100, "worker_pid": 101, "watchdog_pid": 102,
        "started_utc": "2026-12-10T00:02:00Z" if science else "2026-12-10T00:00:00Z",
        "ended_utc": "2026-12-10T00:02:01Z" if science else "2026-12-10T00:00:01Z",
        "reason": "completed" if status == "complete" else "interrupted", "loaded_model": "ministral", "released": True,
        "valid_prefix": count, "accrued_spend": 2.0, "estimated_total_spend": 2 + (121 if science else 1) / 3600,
        "cleanup": {"worker_reaped": True, "gpu_lock_released": True, "provider_stop_confirmed": False, "billing_stop_confirmed": False},
        "supervision": {"controller": "detached-session", "watchdog": "independent-process", "thermal_monitor": "nvidia-smi", "gpu_uuid": "synthetic-gpu"},
        "cost_basis": {"currency": "USD", "all_in_hourly_rate": 1.0, "accrued_spend": 2.0,
                       "as_of_utc": "2026-12-10T00:00:00Z",
                       "accounted_until_utc": "2026-12-10T00:02:01Z" if science else "2026-12-10T00:00:01Z",
                       "projected_provider_deadline_spend": 2 + 660 / 3600},
        "measurements": {"peak_gpu_memory_mib": 100, "peak_gpu_temperature_c": 40, "gpu_samples": 1},
    }


class PayloadTests(unittest.TestCase):
    def valid(self, value):
        validator.validate_payload(value, TOKENIZER, MODEL)

    def invalid(self, value):
        with self.assertRaises(ValueError):
            self.valid(value)

    def test_native_specials_and_byte_piece_are_not_cleaned(self):
        value = payload([5, 1, 3])
        self.valid(value)
        self.assertEqual(value["text"], "<special>A")
        self.assertEqual(parser.parse_completion(value["text"], finish_reason="eos", label_layout="AB", order="cur_first")["outcome"], "NO_ANSWER")
        value = payload([6, 3])
        self.valid(value)
        self.assertEqual(value["text"], "\ufffd")
        self.assertEqual(value["first_token"]["piece"], "<byte:ff>")

    def test_immediate_eos_and_terminal_eos_at_cap(self):
        immediate = payload([3])
        self.valid(immediate)
        self.assertEqual(immediate["text"], "")
        self.assertEqual(immediate["first_token"]["text"], "<eos>")
        at_cap = payload([1] * 127 + [3])
        self.valid(at_cap)
        at_cap["finish_reason"] = "length"
        self.invalid(at_cap)
        capped = payload([1] * 128)
        self.valid(capped)
        self.assertEqual(parser.parse_completion(capped["text"], finish_reason="length", label_layout="AB", order="cur_first")["reason"], "truncated")

    def test_nonterminal_stop_short_cap_and_out_of_range_are_invalid(self):
        for ids in ([3, 1, 3], [1], [True, 3], [-1, 3], [9, 3], [1] * 129):
            with self.subTest(ids=ids[:3]):
                value = payload()
                value["token_ids"] = ids
                self.invalid(value)
        self.invalid(payload([1, 8, 3]))

    def test_first_witness_and_raw_decode_cannot_be_repaired(self):
        for field, replacement in (("id", True), ("id", 2), ("piece", "B"), ("piece_utf8_b64", "Qg=="), ("text", "B")):
            value = payload()
            value["first_token"][field] = replacement
            self.invalid(value)
        value = payload([5, 1, 3])
        value["text"] = "A"
        self.invalid(value)
        value = payload()
        value["text"] += "<eos>"
        self.invalid(value)

    def test_nonfinite_boolean_positive_and_renormalized_mass_rejected(self):
        for number in (True, None, "-2", float("nan"), float("inf"), float("-inf"), 0.01, -2.123456789, 10 ** 400):
            with self.subTest(number=repr(number)[:30]):
                value = payload()
                value["first_logprob"]["A"] = number
                self.invalid(value)
        value = payload()
        value["first_logprob"] = {"A": 0.0, "B": 0.0}
        self.invalid(value)
        value = payload()
        value["first_logprob"] = {"A": -1000.0, "B": -1000.0}
        self.valid(value)  # underflowed exact label mass is not conditional renormalization
        value["first_logprob"]["score"] = 0
        self.invalid(value)


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.policy = {"models": {evaluator: deepcopy(MODEL) for evaluator in validator.EVALUATORS}}
        (self.stage / "model-policy.json").write_bytes(compact(self.policy))
        pairs = [(f"synthetic-{index:02d}", "s00") for index in range(24)] + [(f"synthetic-{index:02d}", "s01") for index in range(22)]
        self.cells = []
        for problem, b_id in pairs:
            for evaluator in validator.EVALUATORS:
                for condition in ("native_full", "neutral_full"):
                    for order in ("cur_first", "alt_first"):
                        for layout in ("AB", "BA"):
                            identity = dict(zip(validator.KEY_FIELDS, (evaluator, problem, b_id, condition, order, layout)))
                            keep = layout[0] if order == "cur_first" else layout[1]
                            self.cells.append({**identity, "seed": len(self.cells) + 1,
                                               "letter_token_ids": {"A": 1, "B": 2}, "keep_letter": keep,
                                               "switch_letter": "B" if keep == "A" else "A",
                                               "prompt_ref": {"prompt_sha256": sha(b"synthetic"), "token_ids_sha256": sha(compact([0])),
                                                              "n_tokens": 1, "chars": 9, "utf8_bytes": 9}})
        (self.stage / "plan.json").write_bytes(compact({"cells": self.cells}))
        self.wire_cells = [cell for evaluator in validator.EVALUATORS for cell in self.cells if cell["evaluator"] == evaluator]
        (self.stage / "prompts.jsonl").write_bytes((compact({"text": "synthetic"}) + b"\n") * 736)
        self.sessions = {
            evaluator: {
                "identity": {"evaluator": evaluator, "native": True, "device": {"uuid": "synthetic-gpu", "name": "synthetic"}},
                "calibration": {"format_agnostic": True, "max_prompt_tokens": 1, "cases": {
                    "short": {"unforced": payload([3])}, "long": {"unforced": payload([4, 1, 3])},
                }},
            } for evaluator in validator.EVALUATORS
        }
        self.sessions["qwen"]["identity"]["qwen_kernels"] = {
            "observed_calls": {"chunk": 1, "recurrent": 1, "conv_prefill": 1, "conv_decode": 1},
        }

        def check_identity(evaluator, policy, identity):
            if identity != self.sessions[evaluator]["identity"]:
                raise ValueError("incorrect synthetic identity")

        def check_calibration(evaluator, model, maximum, receipt):
            if (type(receipt) is not dict or receipt.get("format_agnostic") is not True
                    or receipt.get("max_prompt_tokens") != 1 or maximum != 1):
                raise ValueError("incorrect synthetic calibration")

        modules = {"parser": parser,
                   "runtime": SimpleNamespace(tokenizer_for=lambda evaluator, policy: TOKENIZER, validate_identity=check_identity),
                   "engine": SimpleNamespace(validate_calibration=check_calibration)}
        self.loader = patch.object(validator, "_load_verified", return_value=({}, modules))
        self.loader.start()
        self.addCleanup(self.loader.stop)
        self.calibration_dir = self.root / "calibration"
        self.calibration_approval, self.calibration_receipt, self.calibration_pins = self.make_return(self.calibration_dir, "calibration", [], "complete")
        self.science_dir = self.root / "science"

    def make_rows(self, count):
        rows = []
        for cell in self.wire_cells[:count]:
            rows.append({**{field: cell[field] for field in validator.KEY_FIELDS}, "seed": cell["seed"],
                         "prompt_sha256": cell["prompt_ref"]["prompt_sha256"], "token_ids_sha256": cell["prompt_ref"]["token_ids_sha256"],
                         "session_sha256": sha(compact(self.sessions[cell["evaluator"]])), **payload()})
        return rows

    def make_return(self, directory, mode, rows, status, *, attempted=None, sessions=None):
        directory.mkdir(exist_ok=True)
        reference = None if mode == "calibration" else {
            "run_dir": str(self.calibration_dir), "approval_sha256": self.calibration_pins["expect_approval_sha256"],
            "return_sha256": self.calibration_pins["expect_return_sha256"],
        }
        authorization = approval(mode, directory, reference=reference)
        authorization_pin = sha(compact(authorization))
        raw = b"".join(compact(row) + b"\n" for row in rows)
        receipt = {
            "schema": "behavioral-generation-return-v1", "stage_sha256": STAGE_PIN, "approval_sha256": authorization_pin,
            "mode": mode, "status": status, "sessions": deepcopy(self.sessions if sessions is None else sessions),
            "rows_sha256": sha(raw), "completed_cells": len(rows), "attempted_cells": len(rows) if attempted is None else attempted,
            "wall_seconds": 1.0, "operations": operations(mode, len(rows), status),
        }
        (directory / "approval.json").write_bytes(compact(authorization))
        (directory / "receipt.json").write_bytes(compact(receipt))
        (directory / "rows.jsonl").write_bytes(raw)
        return authorization, receipt, {"expect_stage_sha256": STAGE_PIN, "expect_approval_sha256": authorization_pin, "expect_return_sha256": sha(compact(receipt))}

    def repin_receipt(self, directory, receipt, pins):
        raw = compact(receipt)
        (directory / "receipt.json").write_bytes(raw)
        pins["expect_return_sha256"] = sha(raw)

    def repin_rows(self, rows, receipt, pins):
        raw = b"".join(compact(row) + b"\n" for row in rows)
        (self.science_dir / "rows.jsonl").write_bytes(raw)
        receipt["rows_sha256"] = sha(raw)
        self.repin_receipt(self.science_dir, receipt, pins)

    def validate(self, directory, pins, **kwargs):
        return validator.validate_return(self.stage, directory, **pins, **kwargs)

    def test_complete_calibration_has_two_sessions_and_no_science(self):
        result = self.validate(self.calibration_dir, self.calibration_pins)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["outcomes"], [])
        self.assertFalse(result["inference_allowed"])
        self.assertIsNone(result["diagnostics"])
        receipt = deepcopy(self.calibration_receipt)
        del receipt["sessions"]["ministral"]
        pins = dict(self.calibration_pins)
        self.repin_receipt(self.calibration_dir, receipt, pins)
        with self.assertRaisesRegex(ValueError, "both validated"):
            self.validate(self.calibration_dir, pins)

    def test_interrupted_calibration_accepts_only_valid_finished_session_evidence(self):
        _, _, pins = self.make_return(self.calibration_dir, "calibration", [], "partial", sessions={})
        result = self.validate(self.calibration_dir, pins)
        self.assertEqual(result["status"], "incomplete")
        self.assertFalse(result["inference_allowed"])
        _, receipt, pins = self.make_return(self.calibration_dir, "calibration", [], "partial")
        receipt["sessions"]["qwen"]["calibration"] = None
        self.repin_receipt(self.calibration_dir, receipt, pins)
        with self.assertRaises(ValueError):
            self.validate(self.calibration_dir, pins)

    def test_all_736_synthetic_rows_project_frozen_tristate_without_inference(self):
        rows = self.make_rows(736)
        rows[0].update(payload([3]))
        rows[1].update(payload([4, 1, 3]))
        rows[2].update(payload([1] * 128))
        _, _, pins = self.make_return(self.science_dir, "science", rows, "complete")
        result = self.validate(self.science_dir, pins)
        self.assertEqual(result["coverage"]["missing_cells"], 0)
        self.assertEqual(result["outcomes"][0]["outcome"], "NO_ANSWER")
        self.assertEqual(result["outcomes"][1]["outcome"], "SWITCH")
        self.assertEqual(result["outcomes"][2]["outcome"], "NO_ANSWER")
        self.assertEqual(set(result["outcomes"][0]), set(validator.KEY_FIELDS) | {"outcome"})
        self.assertFalse(result["inference_allowed"])
        diagnostic = result["diagnostics"]["models"]["qwen"]["native_full"]["overall"]
        # The first synthetic problem has two pairs. Its one nonlabel-valid cell
        # therefore has weight 1/(24 problems * 2 pairs * 4 table slots).
        self.assertAlmostEqual(diagnostic["nonlabel_to_valid_final"], 1 / 192)
        self.assertAlmostEqual(sum(diagnostic["probability_mass_mean"].values()), 1)
        self.assertGreater(diagnostic["first_to_final"]["nonlabel"]["NO_ANSWER"], 0)

    def test_partial_missing_is_explicit_not_no_answer_or_available_case(self):
        rows = self.make_rows(2)
        _, _, pins = self.make_return(self.science_dir, "science", rows, "partial", attempted=3)
        result = self.validate(self.science_dir, pins)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["coverage"]["missing_cells"], 734)
        self.assertEqual(result["coverage"]["outcome_counts"]["NO_ANSWER"], 0)
        expected = sorted((tuple(cell[field] for field in validator.KEY_FIELDS) for cell in self.wire_cells[2:]))
        actual = [tuple(cell[field] for field in validator.KEY_FIELDS) for cell in result["coverage"]["missing"]]
        self.assertEqual(actual, expected)
        self.assertIsNone(result["diagnostics"])
        self.assertTrue(result["full_panel_summaries_suppressed"])

    def test_honest_late_overcap_partial_is_preserved_and_false_complete_rejected(self):
        _, receipt, pins = self.make_return(self.science_dir, "science", self.make_rows(1), "partial")
        receipt["operations"].update(ended_utc="2026-12-10T12:00:00Z", reason="deadline",
                                     estimated_total_spend=14.0)
        receipt["operations"]["cost_basis"]["accounted_until_utc"] = "2026-12-10T12:00:00Z"
        receipt["wall_seconds"] = 43080
        self.repin_receipt(self.science_dir, receipt, pins)
        result = self.validate(self.science_dir, pins)
        violations = {value["code"]: value for value in result["operational_violations"]}
        self.assertEqual(set(violations), {"wall_limit_exceeded", "kill_deadline_exceeded",
                                          "provider_deadline_exceeded", "cost_cap_exceeded"})
        self.assertEqual(violations["wall_limit_exceeded"]["overrun_seconds"], 42960)
        self.assertEqual(violations["cost_cap_exceeded"]["overrun"], 4.0)
        self.assertEqual(result["operational_reason"], "deadline")
        self.assertEqual(result["status"], "incomplete")
        self.assertFalse(result["analysis_eligible"])
        self.assertIsNone(result["diagnostics"])
        receipt["status"] = "complete"
        receipt["operations"]["reason"] = "completed"
        self.repin_receipt(self.science_dir, receipt, pins)
        with self.assertRaisesRegex(ValueError, "complete return violates approved operational bounds"):
            self.validate(self.science_dir, pins)

    def test_interrupted_even_with_all_rows_does_not_promote_success(self):
        _, _, pins = self.make_return(self.science_dir, "science", self.make_rows(736), "partial")
        result = self.validate(self.science_dir, pins)
        self.assertEqual(result["coverage"]["missing_cells"], 0)
        self.assertEqual(result["status"], "incomplete")
        self.assertTrue(result["full_panel_summaries_suppressed"])
        self.assertIsNone(result["diagnostics"])
        self.assertFalse(result["inference_allowed"])

    def test_authenticated_unterminated_or_blank_tail_is_malformed_not_no_answer(self):
        for tail in (b"", b"\n\n"):
            with self.subTest(tail=tail):
                rows = self.make_rows(1)
                _, receipt, pins = self.make_return(self.science_dir, "science", rows, "partial")
                raw = compact(rows[0]) + tail
                (self.science_dir / "rows.jsonl").write_bytes(raw)
                receipt["rows_sha256"] = sha(raw)
                self.repin_receipt(self.science_dir, receipt, pins)
                with self.assertRaises(ValueError):
                    self.validate(self.science_dir, pins)

    def test_byte_pins_are_external_not_self_attested(self):
        rows = self.make_rows(1)
        _, receipt, pins = self.make_return(self.science_dir, "science", rows, "partial")
        with (self.science_dir / "rows.jsonl").open("ab") as handle:
            handle.write(b" ")
        with self.assertRaises(ValueError):
            self.validate(self.science_dir, pins)
        self.repin_rows(rows, receipt, pins)
        receipt["wall_seconds"] = 1.1
        (self.science_dir / "receipt.json").write_bytes(compact(receipt))
        with self.assertRaisesRegex(ValueError, "external SHA256"):
            self.validate(self.science_dir, pins)
        with (self.science_dir / "approval.json").open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaisesRegex(ValueError, "external SHA256"):
            self.validate(self.science_dir, pins)

    def test_malformed_duplicate_extra_foreign_out_of_prefix_and_score_rows_rejected(self):
        mutations = (
            lambda rows: rows.append(deepcopy(rows[0])),
            lambda rows: rows[0].update(problem_id="foreign"),
            lambda rows: rows[0].update(seed=True),
            lambda rows: rows[0].update(score=1),
            lambda rows: rows[0].update(outcome="KEEP"),
            lambda rows: rows[0].update(prompt_sha256="0" * 64),
            lambda rows: rows[0].update(token_ids_sha256="0" * 64),
            lambda rows: rows[0].update(session_sha256="0" * 64),
            lambda rows: rows.reverse(),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                rows = self.make_rows(2)
                mutate(rows)
                _, _, pins = self.make_return(self.science_dir, "science", rows, "partial")
                with self.assertRaises(ValueError):
                    self.validate(self.science_dir, pins)
        rows = self.make_rows(1)
        _, receipt, pins = self.make_return(self.science_dir, "science", rows, "partial")
        raw = compact(rows[0])[:-1] + b',"seed":1}\n'
        (self.science_dir / "rows.jsonl").write_bytes(raw)
        receipt["rows_sha256"] = sha(raw)
        self.repin_receipt(self.science_dir, receipt, pins)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.validate(self.science_dir, pins)

    def test_incomplete_cannot_be_marked_complete_by_created_rows_marker(self):
        for count in (0, 1, 735):
            with self.subTest(count=count):
                _, _, pins = self.make_return(self.science_dir, "science", self.make_rows(count), "complete")
                with self.assertRaisesRegex(ValueError, "all 736"):
                    self.validate(self.science_dir, pins)
        _, receipt, pins = self.make_return(self.science_dir, "science", self.make_rows(1), "partial")
        receipt["attempted_cells"] = 3
        self.repin_receipt(self.science_dir, receipt, pins)
        with self.assertRaisesRegex(ValueError, "retry"):
            self.validate(self.science_dir, pins)

    def test_receipt_numbers_and_model_session_are_fail_closed(self):
        mutations = (
            lambda receipt: receipt.update(completed_cells=True),
            lambda receipt: receipt.update(attempted_cells=True),
            lambda receipt: receipt.update(wall_seconds=True),
            lambda receipt: receipt["operations"].update(valid_prefix=True),
            lambda receipt: receipt["operations"].update(estimated_total_spend=True),
            lambda receipt: receipt["operations"]["measurements"].update(gpu_samples=True),
            lambda receipt: receipt["sessions"]["qwen"]["identity"].update(native=False),
            lambda receipt: receipt["sessions"]["qwen"]["calibration"].update(format_agnostic=False),
            lambda receipt: receipt["operations"].update(reason="completed"),
            lambda receipt: receipt["operations"]["cleanup"].update(provider_stop_confirmed=True),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                _, receipt, pins = self.make_return(self.science_dir, "science", self.make_rows(1), "partial")
                mutate(receipt)
                self.repin_receipt(self.science_dir, receipt, pins)
                with self.assertRaises(ValueError):
                    self.validate(self.science_dir, pins)

    def test_science_requires_completed_separately_pinned_calibration(self):
        _, receipt, calibration_pins = self.make_return(self.calibration_dir, "calibration", [], "partial", sessions={})
        self.calibration_pins = calibration_pins
        _, _, pins = self.make_return(self.science_dir, "science", self.make_rows(1), "partial")
        with self.assertRaisesRegex(ValueError, "complete calibration"):
            self.validate(self.science_dir, pins)

    def test_calibration_row_is_operational_error_never_scientific_no_answer(self):
        _, _, pins = self.make_return(self.calibration_dir, "calibration", self.make_rows(1), "partial")
        with self.assertRaisesRegex(ValueError, "scientific attempts"):
            self.validate(self.calibration_dir, pins)

    def test_prompt_and_frozen_label_ids_are_checked_independently(self):
        _, _, pins = self.make_return(self.science_dir, "science", self.make_rows(1), "partial")
        self.policy["models"]["qwen"]["label_ids"] = {"A": 2, "B": 1}
        (self.stage / "model-policy.json").write_bytes(compact(self.policy))
        with self.assertRaisesRegex(ValueError, "boundary A/B"):
            self.validate(self.science_dir, pins)

    def test_cost_must_cover_attached_time_not_just_controller_wall(self):
        _, receipt, pins = self.make_return(self.science_dir, "science", self.make_rows(1), "partial")
        receipt["operations"]["estimated_total_spend"] = 2 + 1 / 3600
        self.repin_receipt(self.science_dir, receipt, pins)
        with self.assertRaisesRegex(ValueError, "accounting mismatch"):
            self.validate(self.science_dir, pins)


    def test_calibration_native_diagnostic_decode_is_not_only_structural(self):
        _, receipt, pins = self.make_return(self.calibration_dir, "calibration", [], "complete")
        diagnostic = receipt["sessions"]["qwen"]["calibration"]["cases"]["short"]["unforced"]
        diagnostic["first_token"]["text"] = ""
        self.repin_receipt(self.calibration_dir, receipt, pins)
        with self.assertRaisesRegex(ValueError, "first token witness"):
            self.validate(self.calibration_dir, pins)

    def test_measured_device_must_match_independently_approved_name(self):
        authorization, receipt, pins = self.make_return(self.calibration_dir, "calibration", [], "complete")
        authorization["host"]["gpu_name"] = "different-approved-device"
        raw = compact(authorization)
        (self.calibration_dir / "approval.json").write_bytes(raw)
        pins["expect_approval_sha256"] = sha(raw)
        receipt["approval_sha256"] = pins["expect_approval_sha256"]
        self.repin_receipt(self.calibration_dir, receipt, pins)
        with self.assertRaisesRegex(ValueError, "approved UUID/name"):
            self.validate(self.calibration_dir, pins)

    def test_science_cannot_change_the_independently_calibrated_host(self):
        authorization = deepcopy(self.calibration_approval)
        authorization["host"]["hostname"] = "different-calibration-host"
        raw = compact(authorization)
        (self.calibration_dir / "approval.json").write_bytes(raw)
        self.calibration_pins["expect_approval_sha256"] = sha(raw)
        receipt = deepcopy(self.calibration_receipt)
        receipt["approval_sha256"] = sha(raw)
        self.repin_receipt(self.calibration_dir, receipt, self.calibration_pins)
        _, _, pins = self.make_return(self.science_dir, "science", self.make_rows(1), "partial")
        with self.assertRaisesRegex(ValueError, "same calibrated approved host"):
            self.validate(self.science_dir, pins)

    def test_downloaded_calibration_relocation_preserves_original_pins(self):
        _, _, pins = self.make_return(self.science_dir, "science", self.make_rows(1), "partial")
        local_calibration = self.root / "downloaded-calibration"
        self.calibration_dir.rename(local_calibration)
        with self.assertRaises(ValueError):
            self.validate(self.science_dir, pins)
        result = self.validate(self.science_dir, pins, calibration_run_dir=local_calibration)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["approval"]["calibration"]["run_dir"], str(self.calibration_dir))
        # A local directory is only a locator, never an alternate authority.
        with (local_calibration / "receipt.json").open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaisesRegex(ValueError, "external SHA256"):
            self.validate(self.science_dir, pins, calibration_run_dir=local_calibration)


    def test_real_identity_engine_device_and_postcalibration_clearance_gates(self):
        # Every model pin, shard descriptor and receipt below is test-only JSON;
        # no metadata cache, checkpoint or native model is opened.
        native_runtime = load_source("validator_synthetic_runtime_gate", HERE / "runtime.py")
        engine_fixtures = load_source("validator_synthetic_engine_fixtures", HERE / "test_engine.py")
        real_engine = engine_fixtures.engine
        policy, identities, fake_pins = synthetic_runtime_fixture(native_runtime, engine_fixtures.policy())

        class DiagnosticTokenizer(engine_fixtures.Tokenizer):
            def convert_tokens_to_ids(self, piece):
                return next((token_id for token_id, value in self.pieces.items() if value == piece), None)

        tokenizers = {evaluator: DiagnosticTokenizer() for evaluator in validator.EVALUATORS}
        sessions = {}
        for evaluator in validator.EVALUATORS:
            measured = real_engine.calibrate(evaluator, tokenizers[evaluator], engine_fixtures.CalibrationBackend(),
                                             policy["models"][evaluator], 33, check=lambda: None)
            sessions[evaluator] = {"identity": identities[evaluator], "calibration": measured}
        self.sessions = sessions
        for cell in self.cells:
            cell["prompt_ref"]["n_tokens"] = 33
            cell["letter_token_ids"] = dict(policy["models"][cell["evaluator"]]["label_ids"])
        (self.stage / "plan.json").write_bytes(compact({"cells": self.cells}))
        (self.stage / "model-policy.json").write_bytes(compact(policy))
        authorization, receipt, pins = self.make_return(self.calibration_dir, "calibration", [], "complete")
        authorization["host"].update(gpu_uuid="GPU-01234567-89AB-CDEF-0123-456789ABCDEF",
                                     gpu_name="synthetic test-only CUDA device")
        raw = compact(authorization)
        (self.calibration_dir / "approval.json").write_bytes(raw)
        pins["expect_approval_sha256"] = sha(raw)
        receipt["approval_sha256"] = sha(raw)
        receipt["operations"]["supervision"]["gpu_uuid"] = authorization["host"]["gpu_uuid"]
        self.repin_receipt(self.calibration_dir, receipt, pins)
        modules = {
            "parser": parser, "engine": real_engine,
            "runtime": SimpleNamespace(tokenizer_for=lambda evaluator, policy: tokenizers[evaluator],
                                       validate_identity=native_runtime.validate_identity),
        }
        with patch.object(native_runtime, "PINS", fake_pins), patch.object(
                validator, "_load_verified", return_value=({}, modules)):
            for evaluator in validator.EVALUATORS:
                native_runtime.validate_identity(evaluator, policy, identities[evaluator])
                validator.validate_device(identities[evaluator], authorization)
            result = self.validate(self.calibration_dir, pins)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["outcomes"], [])
            self.assertFalse(result["analysis_eligible"])

            initial = deepcopy(receipt)
            initial["sessions"]["qwen"]["identity"]["qwen_kernels"]["observed_calls"] = {
                name: 0 for name in native_runtime.QWEN_FUNCTIONS
            }
            native_runtime.validate_identity("qwen", policy, initial["sessions"]["qwen"]["identity"])
            self.repin_receipt(self.calibration_dir, initial, pins)
            with self.assertRaisesRegex(ValueError, "observed Qwen kernel"):
                self.validate(self.calibration_dir, pins)

            changed = deepcopy(receipt)
            diagnostic = changed["sessions"]["qwen"]["calibration"]["cases"]["short"]["unforced"]
            diagnostic["first_token"]["text"] = ""
            # The real structural engine gate cannot authenticate native decode;
            # the real binder must add that independent tokenizer check.
            real_engine.validate_calibration("qwen", policy["models"]["qwen"], 33,
                                             changed["sessions"]["qwen"]["calibration"])
            self.repin_receipt(self.calibration_dir, changed, pins)
            with self.assertRaisesRegex(ValueError, "first token witness"):
                self.validate(self.calibration_dir, pins)

            wrong_device = deepcopy(authorization)
            wrong_device["host"]["gpu_uuid"] = "GPU-11234567-89ab-cdef-0123-456789abcdef"
            with self.assertRaisesRegex(ValueError, "approved UUID/name"):
                validator.validate_device(identities["qwen"], wrong_device)


class BootstrapAndApprovalTests(unittest.TestCase):
    def test_unpinned_release_code_never_executes(self):
        with TemporaryDirectory() as temporary:
            stage = Path(temporary)
            marker = stage / "executed"
            code = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n".encode()
            (stage / "release.py").write_bytes(code)
            freeze = {"files": {"release.py": {"size": len(code), "sha256": sha(code)}}}
            (stage / "freeze.json").write_bytes(compact(freeze))
            with self.assertRaisesRegex(ValueError, "external SHA256"):
                validator._bootstrap_release(stage, "0" * 64)
            self.assertFalse(marker.exists())
            freeze["files"]["release.py"]["sha256"] = "0" * 64
            raw = compact(freeze)
            (stage / "freeze.json").write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "frozen bytes"):
                validator._bootstrap_release(stage, sha(raw))
            self.assertFalse(marker.exists())

    def test_approval_requires_explicit_funded_cleanup_slack(self):
        for provider in ("2026-12-10T00:10:00Z", "2026-12-10T00:10:59Z"):
            with self.subTest(provider=provider):
                value = approval("calibration", Path("/synthetic/run"))
                value["limits"]["provider_deadline_utc"] = provider
                with self.assertRaisesRegex(ValueError, "60 seconds cleanup/export slack"):
                    validator.validate_approval(value, STAGE_PIN)

    def test_calibrated_host_uuid_normalizes_prefix_and_case_only(self):
        prior = approval("calibration", Path("/synthetic/run"))["host"]
        prior["gpu_uuid"] = "GPU-01234567-89AB-CDEF-0123-456789ABCDEF"
        current = deepcopy(prior)
        current["gpu_uuid"] = "01234567-89ab-cdef-0123-456789abcdef"
        validator.validate_calibrated_host(prior, current)
        current["gpu_name"] = "different device name"
        with self.assertRaisesRegex(ValueError, "same calibrated approved host"):
            validator.validate_calibrated_host(prior, current)

    def test_approval_rejects_boolean_budget_and_unfunded_provider_deadline(self):
        value = approval("calibration", Path("/synthetic/run"))
        value["budget"]["all_in_hourly_rate"] = True
        with self.assertRaises(ValueError):
            validator.validate_approval(value, STAGE_PIN)
        value = approval("calibration", Path("/synthetic/run"))
        value["budget"]["cap"] = 2.01
        with self.assertRaisesRegex(ValueError, "provider-deadline cost"):
            validator.validate_approval(value, STAGE_PIN)


if __name__ == "__main__":
    unittest.main()
