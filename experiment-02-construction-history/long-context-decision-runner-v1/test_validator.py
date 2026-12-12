"""Synthetic-only blind-intake tests: no historical decisions, GPU, or weights."""
from __future__ import annotations

import base64
import copy
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
PARENT = EXPERIMENT / "behavioral-generation-v1-release" / "stage"
DESIGN = EXPERIMENT / "long-context-decision-v1"


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


validator = module_at("_qualification_validator_test", HERE / "validator.py")
core = module_at("_qualification_core_test", PARENT / "validator.py")
runtime = module_at("_qualification_runtime_test", PARENT / "runtime.py")
engine = module_at("_qualification_engine_test", PARENT / "engine.py")
parser = module_at("_qualification_parser_test", DESIGN.parent / "behavioral-boundary-v1" / "parser.py")
gate = module_at("_qualification_gate_test", DESIGN / "gate.py")
# Public input plan and metadata only. No old plan, generated rows, scores or
# model tensors are opened by this fixture or by these structural validators.
POLICY = json.loads((PARENT / "model-policy.json").read_bytes())
PLAN = json.loads((DESIGN / "calibration" / "plan.json").read_bytes())["cells"]
STAGE_PIN = "a" * 64
START = datetime(2030, 1, 1, tzinfo=timezone.utc)


def utc(seconds):
    return (START + timedelta(seconds=seconds)).isoformat(timespec="microseconds").replace("+00:00", "Z")


class SyntheticTokenizer:
    def __init__(self, model):
        self.labels = model["label_ids"]
        self.reverse = {value: key for key, value in self.labels.items()}
        self.eos = model["stop_ids"][0]
        self.space = 17
        self.prompt_encodes = 0

    def encode(self, text, add_special_tokens=False):
        if text in self.labels:
            return [self.labels[text]]
        if text.startswith("synthetic-public-input:"):
            self.prompt_encodes += 1
            _, count, index = text.split(":")
            return [100 + int(index)] * int(count)
        raise ValueError("synthetic input only")

    def convert_ids_to_tokens(self, token):
        return self.reverse.get(token, "</s>" if token == self.eos else " " if token == self.space else f"<t{token}>")

    def convert_tokens_to_ids(self, piece):
        if piece in self.labels:
            return self.labels[piece]
        if piece == "</s>":
            return self.eos
        if piece == " ":
            return self.space
        return int(piece[2:-1])

    def decode(self, ids, **kwargs):
        return "".join(self.convert_ids_to_tokens(token) for token in ids)


def payload(tokenizer, ids):
    first = ids[0]
    piece = tokenizer.convert_ids_to_tokens(first)
    terminal = ids[-1] == tokenizer.eos
    return {"token_ids": list(ids), "finish_reason": "eos" if terminal else "length",
            "text": tokenizer.decode(ids[:-1] if terminal else ids),
            "first_token": {"id": first, "piece": piece,
                            "piece_utf8_b64": base64.b64encode(piece.encode()).decode(),
                            "text": tokenizer.decode(ids[:1])},
            "first_logprob": {"A": -2.0, "B": -3.0}}


def identity(policy):
    entry = policy["models"]["ministral"]
    head = entry["vocab_size"] * entry["text_config"]["hidden_size"]
    total = entry["parameter_elements"]
    result = {
        "schema": runtime.SCHEMA + "-identity", "evaluator": "ministral",
        "policy_sha256": validator._sha(validator._compact(policy)), "runtime": policy["runtime"],
        "hf_id": entry["hf_id"], "revision": entry["revision"], "tree_sha256": entry["tree_sha256"],
        "config_sha256": entry["metadata"]["config.json"]["sha256"],
        "tokenizer_sha256": entry["metadata"]["tokenizer.json"]["sha256"],
        "stop_ids": entry["stop_ids"], "vocab_size": entry["vocab_size"],
        "max_position_embeddings": entry["max_position_embeddings"],
        "precision": runtime.PRECISION, "execution": runtime.EXECUTION,
        "evidence": "loader-observed; externally authenticated receipt required; JSON is not independent attestation",
        "device": {"name": "Synthetic test device", "uuid": "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                   "capability": [8, 0], "total_memory_bytes": 80_000_000_000, "visible_devices": 1},
        "loading": {"model_class": entry["model_class"], "backbone_class": entry["backbone_class"],
                    "parameter_tensors": len(entry["text_mapping"]), "parameter_elements": total,
                    "parameter_bytes": (total - head) * 2 + head * 4,
                    "parameter_elements_by_dtype": {"bfloat16": total - head, "float32": head},
                    "device": "cuda:0", "head_shape": [entry["vocab_size"], entry["text_config"]["hidden_size"]],
                    "head_dtype": "float32", "head_tied": entry["text_config"]["tie_word_embeddings"],
                    "rotary_class": "Ministral3RotaryEmbedding", "rotary_dtype": "float32",
                    "all_parameters_loaded": True, "no_meta_tensors": True,
                    "text_mapping_sha256": validator._sha(validator._compact(entry["text_mapping"])),
                    "excluded_tensor_count": len(entry["excluded_tensors"])},
        "shards": {}, "qwen_kernels": None,
    }
    for index, (name, shard) in enumerate(entry["shards"].items()):
        result["shards"][name] = {"sha256": shard["lfs_sha256"], "bytes_verified": shard["size"],
                                 "descriptor_stat": [1, index + 1, stat.S_IFREG | 0o400, 1, shard["size"], 0, 0],
                                 "held_descriptor": True}
    return result


def diagnostics(model, tokenizer):
    source = engine._synthetic(model)
    result = {"schema": engine.CALIBRATION_SCHEMA, "evaluator": "ministral", "max_prompt_tokens": 13674,
              "max_new_tokens": 128, "vocab_size": model["vocab_size"], "stop_ids": model["stop_ids"],
              "label_ids": model["label_ids"], "max_position_embeddings": model["max_position_embeddings"],
              "synthetic_source": source, "tolerances": engine._TOLERANCES,
              "undefined_tail_start_id": model["tokenizer_vocab_size"], "cases": {}, "wall_seconds": 0.02}
    memory = {"allocated_bytes": 1024, "reserved_bytes": 2048,
              "peak_allocated_bytes": 1024, "peak_reserved_bytes": 2048}
    for name, length in (("short", 16), ("long", 13674)):
        prompt = engine._synthetic_prompt(source["cycle_token_ids"], length)
        result["cases"][name] = {
            "prompt_tokens": length, "prompt_ids_sha256": validator._sha(validator._compact(prompt)),
            "capacity": {"new_tokens": 128, "incremental_updates": 127, "total_positions": length + 128,
                         "prefill_seconds": 0.001, "incremental_seconds": 0.001, "wall_seconds": 0.003,
                         "prefill_tokens_per_second": length / 0.001, "incremental_tokens_per_second": 127 / 0.001,
                         "memory_before": dict(memory), "memory_after": dict(memory)},
            "unforced": {**payload(tokenizer, [tokenizer.eos]), "seed": engine._calibration_seed("ministral", name),
                         "wall_seconds": 0.001, "tokens_per_second": 1000.0},
            "parity": {key: {"max_abs_logprob_delta": 0.0, "max_scaled_logprob_error": 0.0, "total_variation": 0.0}
                       for key in engine._TOLERANCES},
            "cached_recompute": {"prompt_tokens": length + 127, "wall_seconds": 0.001,
                                 "prefill_tokens_per_second": (length + 127) / 0.001},
            "first_forward_undefined_tail_mass": 0.0,
        }
    return result


class SyntheticReturn:
    def __init__(self, root):
        self.stage, self.run_dir = root / "stage", root / "return"
        self.stage.mkdir()
        self.run_dir.mkdir()
        self.policy = copy.deepcopy(POLICY)
        self.model = self.policy["models"]["ministral"]
        self.tokenizer = SyntheticTokenizer(self.model)
        self.cells = copy.deepcopy(PLAN)
        self.prompts = []
        for index, cell in enumerate(self.cells):
            text = f"synthetic-public-input:{cell['n_tokens']}:{index}"
            ids = [100 + index] * cell["n_tokens"]
            cell["prompt_sha256"] = validator._sha(text.encode())
            cell["token_ids_sha256"] = validator._sha(validator._compact(ids))
            self.prompts.append(text)
        self.session = {"identity": identity(self.policy), "calibration": diagnostics(self.model, self.tokenizer)}
        self.approval = {
            "schema": "long-context-decision-approval-v1", "mode": "qualification", "stage_sha256": STAGE_PIN,
            "approval_id": "fresh-synthetic-qualification", "created_utc": utc(-20), "not_before_utc": utc(-10),
            "expires_utc": utc(180), "host": {"hostname": "synthetic-host", "machine_id_sha256": "b" * 64,
                                                   "gpu_uuid": self.session["identity"]["device"]["uuid"],
                                                   "gpu_name": "Synthetic test device"},
            "paths": {"stage": str(self.stage), "run_dir": str(self.run_dir),
                      "python": "/synthetic/python", "python_realpath": "/synthetic/python-real"},
            "budget": {"currency": "USD", "all_in_hourly_rate": 1.0, "accrued_spend": 0,
                       "as_of_utc": utc(-30), "cap": 10.0},
            "limits": {"wall_seconds": 180, "kill_utc": utc(240), "provider_deadline_utc": utc(300),
                       "max_gpu_temperature_c": 85, "min_free_disk_bytes": 1024},
            "supervision": {"operator": "Operator", "provider_stop_owner": "Stop owner",
                            "accounting_owner": "Accountant", "disconnect_safe": True},
            "calibration": None, "custody": {"raw_custodian": "Raw owner", "blind_assessor": "Blind owner"},
        }
        op = {
            "attempt_id": "synthetic-one-use-attempt", "controller_pid": 1001, "worker_pid": 1002, "watchdog_pid": 1003,
            "started_utc": utc(0), "ended_utc": utc(120), "reason": "completed", "loaded_model": None,
            "released": True, "valid_prefix": 80, "accrued_spend": 0, "estimated_total_spend": 150 / 3600,
            "cleanup": {"worker_reaped": True, "gpu_lock_released": True,
                        "provider_stop_confirmed": False, "billing_stop_confirmed": False},
            "supervision": {"controller": "detached-session", "watchdog": "independent-process",
                            "thermal_monitor": "nvidia-smi", "gpu_uuid": self.approval["host"]["gpu_uuid"]},
            "cost_basis": {"currency": "USD", "all_in_hourly_rate": 1.0, "accrued_spend": 0,
                           "as_of_utc": utc(-30), "accounted_until_utc": utc(120),
                           "projected_provider_deadline_spend": 330 / 3600},
            "measurements": {"peak_gpu_memory_mib": 45000, "peak_gpu_temperature_c": 70, "gpu_samples": 20},
        }
        self.receipt = {"schema": "long-context-decision-return-v1", "mode": "qualification", "stage_sha256": STAGE_PIN,
                        "approval_sha256": "", "status": "complete", "sessions": {"ministral": self.session},
                        "rows_sha256": "", "attempts_sha256": "", "interrupted_sha256": {},
                        "completed_cells": 80, "attempted_cells": 80, "wall_seconds": 120, "operations": op}
        session_hash = validator._sha(validator._compact(self.session))
        self.rows, self.attempts = [], []
        for index, cell in enumerate(self.cells):
            identity_fields = {key: cell[key] for key in validator.FIELDS}
            answer = cell["control_target_letter"] if cell["kind"] == "directed" else "A"
            self.rows.append({**identity_fields, **payload(self.tokenizer, [self.model["label_ids"][answer], self.tokenizer.eos]),
                              "seed": cell["seed"], "prompt_sha256": cell["prompt_sha256"],
                              "token_ids_sha256": cell["token_ids_sha256"], "session_sha256": session_hash})
            self.attempts.append({**identity_fields, "started_utc": utc(1 + index)})
        self.modules = {"core_validator": core, "engine": engine, "parser": parser, "gate": gate,
                        "runtime": SimpleNamespace(tokenizer_for=lambda evaluator, policy: self.tokenizer,
                                                   validate_identity=runtime.validate_identity)}
        self.release = SimpleNamespace(verified_trials=self.replay)
        self.freeze = {"parent_freeze_sha256": validator.DESIGN_SHA256,
                       "generation_parent_sha256": validator.GENERATION_SHA256}

    def replay(self, stage, freeze, tokenizer):
        for cell, text in zip(self.cells, self.prompts):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if (validator._sha(text.encode()) != cell["prompt_sha256"] or len(ids) != cell["n_tokens"]
                    or validator._sha(validator._compact(ids)) != cell["token_ids_sha256"]):
                raise ValueError("synthetic replay mismatch")
            yield cell, ids

    def seal(self):
        raw = validator._compact(self.approval) + b"\n"
        (self.run_dir / "approval.json").write_bytes(raw)
        self.approval_pin = validator._sha(raw)
        self.receipt["approval_sha256"] = self.approval_pin
        for name, records in (("rows", self.rows), ("attempts", self.attempts)):
            raw = b"".join(validator._compact(row) + b"\n" for row in records)
            (self.run_dir / (name + ".jsonl")).write_bytes(raw)
            self.receipt[name + "_sha256"] = validator._sha(raw)
        raw = validator._compact(self.receipt) + b"\n"
        (self.run_dir / "receipt.json").write_bytes(raw)
        self.return_pin = validator._sha(raw)

    def validate(self, **pins):
        self.seal()
        with mock.patch.object(validator, "_load_verified", return_value=(self.release, self.freeze, self.policy, self.modules)):
            return validator.validate_return(self.stage, self.run_dir,
                                             expect_stage_sha256=pins.get("stage", STAGE_PIN),
                                             expect_approval_sha256=pins.get("approval", self.approval_pin),
                                             expect_return_sha256=pins.get("receipt", self.return_pin))

    def partial(self, completed=3, attempted=None):
        attempted = completed if attempted is None else attempted
        self.rows = self.rows[:completed]
        self.attempts = self.attempts[:attempted]
        self.receipt.update(status="partial", completed_cells=completed, attempted_cells=attempted)
        self.receipt["operations"].update(reason="operator_stop", valid_prefix=completed)

    def replace_payload(self, index, value):
        self.rows[index].update(value)

    def rebind_session(self):
        digest = validator._sha(validator._compact(self.session))
        for row in self.rows:
            row["session_sha256"] = digest


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = SyntheticReturn(Path(self.tmp.name))

    def invalid(self):
        with self.assertRaisesRegex(validator.InvalidReturn, "^invalid return$") as caught:
            self.fixture.validate()
        self.assertTrue(caught.exception.__suppress_context__)

    def test_complete_good_is_blind_pass_and_replays_every_input(self):
        result = self.fixture.validate()
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["qualification_passed"])
        self.assertEqual(self.fixture.tokenizer.prompt_encodes, 80)
        self.assertEqual(result["coverage"]["missing_count"], 0)
        self.assertFalse(result["inference_allowed"])
        self.assertFalse(result["execution_authorized"])
        self.assertEqual(result["provenance"]["approval_sha256"], self.fixture.approval_pin)
        self.assertEqual(result["provenance"]["return_sha256"], self.fixture.return_pin)
        for record in result["projection"]:
            self.assertEqual(set(record), set(validator.FIELDS) | {"answered", "cap_hit", "instruction_correct"})
            if record["kind"] == "free":
                self.assertIsNone(record["instruction_correct"])
        encoded = json.dumps(result)
        for forbidden in ("first_logprob", "first_token", "token_ids", "session_sha256", "seed", "diagnostic", "KEEP", "SWITCH"):
            self.assertNotIn(forbidden, encoded)
        self.assertNotIn("approval\"", encoded)
        self.assertNotIn("receipt\"", encoded)

    def test_free_answer_direction_cannot_change_assessment(self):
        before = self.fixture.validate()
        for index, cell in enumerate(self.fixture.cells):
            if cell["kind"] == "free":
                self.fixture.replace_payload(index, payload(self.fixture.tokenizer,
                    [self.fixture.model["label_ids"]["B"], self.fixture.tokenizer.eos]))
        after = self.fixture.validate()
        self.assertEqual(before["gate"], after["gate"])
        self.assertEqual(before["projection"], after["projection"])

    def test_complete_poor_is_valid_gate_fail_not_invalid(self):
        for index, cell in enumerate(self.fixture.cells):
            if cell["kind"] == "free":
                self.fixture.replace_payload(index, payload(self.fixture.tokenizer, [self.fixture.tokenizer.space] * 128))
        result = self.fixture.validate()
        self.assertEqual(result["status"], "complete")
        self.assertFalse(result["qualification_passed"])
        self.assertEqual(result["gate"]["status"], "fail")
        self.assertIn("native_full:free_cap_hit_above_1_of_32", result["gate"]["failure_reasons"])

    def test_directed_mapping_uses_physical_implementation_not_slot_name(self):
        result = self.fixture.validate()
        directed = [record for record in result["projection"] if record["kind"] == "directed"]
        self.assertTrue(all(record["instruction_correct"] for record in directed))
        for index, cell in enumerate(self.fixture.cells):
            if cell["kind"] == "directed":
                wrong = "B" if cell["control_target_letter"] == "A" else "A"
                self.fixture.replace_payload(index, payload(self.fixture.tokenizer,
                    [self.fixture.model["label_ids"][wrong], self.fixture.tokenizer.eos]))
        result = self.fixture.validate()
        for condition in gate.CONDITIONS:
            self.assertEqual(result["gate"]["counts"]["arms"][condition]["directed"]["wrong_parseable"], 8)
        self.assertFalse(result["qualification_passed"])

    def test_partial_has_coverage_without_fabricated_missing_observations(self):
        self.fixture.partial(4, 5)
        result = self.fixture.validate()
        self.assertEqual(result["status"], "incomplete")
        self.assertFalse(result["qualification_passed"])
        self.assertEqual(result["gate"]["status"], "incomplete")
        self.assertEqual(result["coverage"]["missing_count"], 76)
        self.assertEqual(len(result["projection"]), 4)
        self.assertEqual(result["gate"]["counts"]["arms"]["native_full"]["directed"]["unanswered"], 0)
        self.assertEqual(self.fixture.tokenizer.prompt_encodes, 80)

    def test_partial_with_all_80_rows_and_zero_missing_cannot_pass(self):
        self.fixture.partial(80)
        result = self.fixture.validate()
        self.assertEqual(result["coverage"]["missing_count"], 0)
        self.assertEqual(result["gate"]["status"], "incomplete")
        self.assertEqual(result["gate"]["failure_reasons"], ["incomplete_return"])
        self.assertFalse(result["qualification_passed"])

    def test_partial_during_or_after_unload_remains_incomplete(self):
        self.fixture.partial(3, 4)
        for loaded in (None, "ministral"):
            self.fixture.receipt["operations"]["loaded_model"] = loaded
            result = self.fixture.validate()
            self.assertEqual(result["status"], "incomplete")
            self.assertFalse(result["qualification_passed"])

    def test_honest_preworker_failure_without_sessions_pids_or_telemetry(self):
        self.fixture.partial(0)
        self.fixture.receipt["sessions"] = {}
        op = self.fixture.receipt["operations"]
        op.update(worker_pid=None, watchdog_pid=None, loaded_model=None, reason="launch_failure")
        op["cleanup"]["gpu_lock_released"] = False
        op["measurements"].update(peak_gpu_memory_mib=None, peak_gpu_temperature_c=None, gpu_samples=0)
        result = self.fixture.validate()
        self.assertEqual(result["coverage"]["completed_cells"], 0)
        self.assertEqual(result["coverage"]["missing_count"], 80)
        self.assertFalse(result["qualification_passed"])

    def test_eos_at_128_is_not_a_cap_hit(self):
        self.fixture.replace_payload(0, payload(self.fixture.tokenizer,
            [self.fixture.tokenizer.space] * 126 + [self.fixture.model["label_ids"]["A"], self.fixture.tokenizer.eos]))
        result = self.fixture.validate()
        self.assertTrue(result["projection"][0]["answered"])
        self.assertFalse(result["projection"][0]["cap_hit"])

    def test_suffix_only_parser_never_receives_prefill(self):
        self.fixture.replace_payload(0, payload(self.fixture.tokenizer, [self.fixture.tokenizer.eos]))
        observed = []
        original = parser.parse_completion
        def capture(text, **kwargs):
            observed.append(text)
            return original(text, **kwargs)
        with mock.patch.object(parser, "parse_completion", side_effect=capture):
            result = self.fixture.validate()
        self.assertEqual(observed[0], "")
        self.assertFalse(result["projection"][0]["answered"])
        self.assertNotIn("Final answer:", "".join(observed))

    def test_non_eos_answer_looking_suffix_at_128_is_unanswered(self):
        self.fixture.replace_payload(0, payload(self.fixture.tokenizer,
            [self.fixture.tokenizer.space] * 127 + [self.fixture.model["label_ids"]["A"]]))
        result = self.fixture.validate()
        self.assertFalse(result["projection"][0]["answered"])
        self.assertTrue(result["projection"][0]["cap_hit"])

    def test_old_approval_or_reused_mode_is_not_accepted(self):
        for field, value in (("schema", "behavioral-generation-approval-v1"), ("mode", "calibration"), ("calibration", {})):
            with self.subTest(field=field):
                saved = self.fixture.approval[field]
                self.fixture.approval[field] = value
                self.invalid()
                self.fixture.approval[field] = saved

    def test_approval_requires_exact_distinct_custody_and_sound_cost_bounds(self):
        for mutation in (lambda a: a.pop("custody"),
                         lambda a: a["custody"].update(blind_assessor="Raw owner"),
                         lambda a: a["custody"].update(raw_custodian=" "),
                         lambda a: a["custody"].update(extra="bad"),
                         lambda a: a["budget"].update(cap=0.001),
                         lambda a: a["limits"].update(provider_deadline_utc=utc(250)),
                         lambda a: a["paths"].update(run_dir="relative"),
                         lambda a: a["paths"].update(run_dir="/tmp/a/../b"),
                         lambda a: a["limits"].update(wall_seconds=True),
                         lambda a: a["host"].update(machine_id_sha256="not-a-digest")):
            saved = copy.deepcopy(self.fixture.approval)
            mutation(self.fixture.approval)
            self.invalid()
            self.fixture.approval = saved

    def test_each_independent_pin_is_required(self):
        for pin in ("stage", "approval", "receipt"):
            with self.subTest(pin=pin):
                with self.assertRaises(validator.InvalidReturn):
                    self.fixture.validate(**{pin: "f" * 64})

    def test_row_binding_fields_cannot_be_substituted(self):
        row = self.fixture.rows[0]
        for field, value in (("seed", row["seed"] + 1), ("seed", True), ("prompt_sha256", "0" * 64),
                             ("token_ids_sha256", "0" * 64), ("session_sha256", "0" * 64),
                             ("problem_id", "foreign"), ("kind", "directed")):
            with self.subTest(field=field):
                saved = row[field]
                row[field] = value
                self.invalid()
                row[field] = saved

    def test_duplicate_reordered_foreign_and_missing_rows_fail_closed(self):
        saved = list(self.fixture.rows)
        for change in (lambda rows: rows.__setitem__(1, copy.deepcopy(rows[0])),
                       lambda rows: rows.__setitem__(slice(0, 2), [rows[1], rows[0]]),
                       lambda rows: rows[0].update(problem_id="foreign"),
                       lambda rows: rows.pop()):
            self.fixture.rows = copy.deepcopy(saved)
            change(self.fixture.rows)
            self.invalid()

    def test_attempts_cannot_retry_reorder_omit_or_contain_foreign_fields(self):
        saved = copy.deepcopy(self.fixture.attempts)
        for change in (lambda rows: rows.__setitem__(1, copy.deepcopy(rows[0])),
                       lambda rows: rows.__setitem__(slice(0, 2), [rows[1], rows[0]]),
                       lambda rows: rows.pop(), lambda rows: rows[0].update(seed=1),
                       lambda rows: rows[0].update(problem_id="foreign")):
            self.fixture.attempts = copy.deepcopy(saved)
            change(self.fixture.attempts)
            self.invalid()

    def test_attempt_times_are_ordered_inside_bounds_and_after_diagnostics(self):
        for index, timestamp in ((0, utc(-1)), (0, utc(0)), (1, utc(0.5)), (79, utc(121))):
            with self.subTest(index=index, timestamp=timestamp):
                saved = self.fixture.attempts[index]["started_utc"]
                self.fixture.attempts[index]["started_utc"] = timestamp
                self.invalid()
                self.fixture.attempts[index]["started_utc"] = saved
        # Equal wall-clock microseconds are allowed; durable journal order breaks
        # exact clock ties rather than inventing timing precision or retries.
        self.fixture.attempts[1]["started_utc"] = self.fixture.attempts[0]["started_utc"]
        self.assertTrue(self.fixture.validate()["qualification_passed"])

    def test_unrealistic_attempt_prefix_count_relations_are_invalid(self):
        self.fixture.partial(3, 5)
        self.invalid()

    def test_native_identity_and_approved_gpu_must_match_same_session(self):
        for mutate in (lambda s: s["identity"]["device"].update(uuid="GPU-11111111-bbbb-cccc-dddd-eeeeeeeeeeee"),
                       lambda s: s["identity"]["device"].update(name="another GPU"),
                       lambda s: s["identity"]["loading"].update(head_dtype="bfloat16"),
                       lambda s: s["identity"].update(revision="foreign")):
            saved = copy.deepcopy(self.fixture.session)
            mutate(self.fixture.session)
            self.fixture.rebind_session()
            self.invalid()
            self.fixture.session.clear()
            self.fixture.session.update(saved)
            self.fixture.rebind_session()

    def test_no_attempt_without_validated_session_or_processes(self):
        saved = self.fixture.receipt["sessions"]
        self.fixture.receipt["sessions"] = {}
        self.invalid()
        self.fixture.receipt["sessions"] = saved
        self.fixture.receipt["operations"]["worker_pid"] = None
        self.invalid()

    def test_both_short_and_max_context_measured_diagnostics_are_required(self):
        for case_name in ("short", "long"):
            for field, value in (("total_positions", 128), ("incremental_updates", 1),
                                 ("prefill_tokens_per_second", 1.0), ("wall_seconds", 0.0001)):
                case = self.fixture.session["calibration"]["cases"][case_name]["capacity"]
                saved = case[field]
                case[field] = value
                self.fixture.rebind_session()
                self.invalid()
                case[field] = saved
        self.fixture.rebind_session()

    def test_diagnostic_payload_decode_piece_and_mass_are_fully_validated(self):
        diagnostic = self.fixture.session["calibration"]["cases"]["long"]["unforced"]
        for mutate in (lambda d: d.update(text="leaked diagnostic completion"),
                       lambda d: d["first_token"].update(piece="wrong-piece", piece_utf8_b64=base64.b64encode(b"wrong-piece").decode()),
                       lambda d: d.update(first_logprob={"A": 0.0, "B": 0.0})):
            saved = copy.deepcopy(diagnostic)
            mutate(diagnostic)
            self.fixture.rebind_session()
            self.invalid()
            diagnostic.clear()
            diagnostic.update(saved)
        self.fixture.rebind_session()

    def test_generation_payload_stop_decode_first_token_and_logprob_attacks(self):
        original = copy.deepcopy(self.fixture.rows[0])
        for mutate in (lambda r: r.update(token_ids=[self.fixture.tokenizer.eos, self.fixture.model["label_ids"]["A"]]),
                       lambda r: r.update(finish_reason="length"), lambda r: r.update(text="RAW SECRET"),
                       lambda r: r["first_token"].update(id=True),
                       lambda r: r["first_token"].update(piece_utf8_b64="wrong"),
                       lambda r: r.update(first_logprob={"A": -0.1, "B": -0.1}),
                       lambda r: r.update(first_logprob={"A": -2.00000000001, "B": -3.0}),
                       lambda r: r.update(extra="foreign field")):
            self.fixture.rows[0] = copy.deepcopy(original)
            mutate(self.fixture.rows[0])
            self.invalid()

    def test_full_replay_failure_invalidates_even_no_attempt_partial(self):
        self.fixture.partial(0)
        self.fixture.prompts[-1] = "foreign raw prompt"
        self.invalid()

    def test_plan_directed_letter_cannot_misrepresent_physical_code_mapping(self):
        cell = next(cell for cell in self.fixture.cells if cell["kind"] == "directed")
        cell["control_target_letter"] = "B" if cell["control_target_letter"] == "A" else "A"
        self.invalid()

    def test_complete_cleanup_telemetry_timing_and_cost_are_mandatory(self):
        saved = copy.deepcopy(self.fixture.receipt)
        for mutate in (lambda r: r["operations"]["cleanup"].update(gpu_lock_released=False),
                       lambda r: r["operations"]["cleanup"].update(provider_stop_confirmed=True),
                       lambda r: r["operations"]["measurements"].update(gpu_samples=0),
                       lambda r: r["operations"]["measurements"].update(peak_gpu_temperature_c=90),
                       lambda r: r["operations"]["measurements"].update(peak_gpu_temperature_c=85),
                       lambda r: r["operations"].update(estimated_total_spend=0),
                       lambda r: r.update(wall_seconds=0),
                       lambda r: r["operations"].update(worker_pid=1001),
                       lambda r: r["operations"].update(loaded_model="qwen"),
                       lambda r: r["operations"].update(loaded_model="ministral")):
            self.fixture.receipt = copy.deepcopy(saved)
            mutate(self.fixture.receipt)
            self.invalid()
        self.fixture.receipt = saved

    def test_truthful_partial_can_preserve_bound_violations_without_promotion(self):
        self.fixture.partial(80)
        self.fixture.approval["limits"]["wall_seconds"] = 100
        self.fixture.receipt["operations"]["measurements"]["peak_gpu_temperature_c"] = 90
        result = self.fixture.validate()
        self.assertEqual(result["operational_violations"], ["wall_limit_exceeded", "thermal_limit_exceeded"])
        self.assertFalse(result["qualification_passed"])

    def test_interrupted_row_and_attempt_tails_are_referenced_and_not_observations(self):
        for filename, completed, attempted in (("interrupted-row.bin", 2, 3), ("interrupted-attempt.bin", 2, 2)):
            with self.subTest(filename=filename):
                root = Path(self.tmp.name) / filename
                root.mkdir()
                fixture = SyntheticReturn(root)
                fixture.partial(completed, attempted)
                raw = b'{"b_id":"s07"'
                (fixture.run_dir / filename).write_bytes(raw)
                fixture.receipt["interrupted_sha256"] = {filename: validator._sha(raw)}
                result = fixture.validate()
                self.assertEqual(len(result["projection"]), completed)
                self.assertFalse(result["qualification_passed"])

    def test_interrupted_tail_foreign_digest_newline_or_prefix_relation_rejected(self):
        self.fixture.partial(2, 3)
        filename = "interrupted-row.bin"
        raw = b'{"b_id":'
        path = self.fixture.run_dir / filename
        path.write_bytes(raw)
        self.fixture.receipt["interrupted_sha256"] = {filename: validator._sha(raw)}
        self.fixture.receipt["interrupted_sha256"][filename] = "f" * 64
        self.invalid()
        self.fixture.receipt["interrupted_sha256"] = {}
        self.invalid()
        self.fixture.receipt["interrupted_sha256"] = {filename: validator._sha(raw)}
        path.write_bytes(raw + b"\n")
        self.fixture.receipt["interrupted_sha256"][filename] = validator._sha(raw + b"\n")
        self.invalid()
        path.write_bytes(raw)
        self.fixture.receipt["interrupted_sha256"][filename] = validator._sha(raw)
        self.fixture.receipt["attempted_cells"] = 2
        self.fixture.attempts.pop()
        self.invalid()

    def test_interrupted_tail_requires_the_next_canonical_identity_prefix(self):
        self.fixture.partial(2, 3)
        raw = b'{"b_id":"foreign"'
        (self.fixture.run_dir / "interrupted-row.bin").write_bytes(raw)
        self.fixture.receipt["interrupted_sha256"] = {"interrupted-row.bin": validator._sha(raw)}
        self.invalid()

    def test_parseable_uncommitted_foreign_tail_still_fails_binding(self):
        tail = copy.deepcopy(self.fixture.rows[2])
        self.fixture.partial(2, 3)
        tail["seed"] += 1
        raw = validator._compact(tail)
        (self.fixture.run_dir / "interrupted-row.bin").write_bytes(raw)
        self.fixture.receipt["interrupted_sha256"] = {"interrupted-row.bin": validator._sha(raw)}
        self.invalid()

    def test_duplicate_json_keys_and_unterminated_journal_never_project(self):
        self.fixture.seal()
        original = (self.fixture.run_dir / "rows.jsonl").read_bytes()
        first, remaining = original.split(b"\n", 1)
        duplicate = first[:-1] + b',"seed":123}' + b"\n" + remaining
        for raw in (duplicate, original[:-1]):
            (self.fixture.run_dir / "rows.jsonl").write_bytes(raw)
            self.fixture.receipt["rows_sha256"] = validator._sha(raw)
            receipt = validator._compact(self.fixture.receipt) + b"\n"
            (self.fixture.run_dir / "receipt.json").write_bytes(receipt)
            with mock.patch.object(validator, "_load_verified", return_value=(self.fixture.release, self.fixture.freeze, self.fixture.policy, self.fixture.modules)):
                with self.assertRaises(validator.InvalidReturn):
                    validator.validate_return(self.fixture.stage, self.fixture.run_dir, expect_stage_sha256=STAGE_PIN,
                        expect_approval_sha256=self.fixture.approval_pin, expect_return_sha256=validator._sha(receipt))

    def test_journal_digests_are_checked_on_actual_bytes(self):
        self.fixture.seal()
        for filename in ("rows.jsonl", "attempts.jsonl"):
            with self.subTest(filename=filename):
                path = self.fixture.run_dir / filename
                old = path.read_bytes()
                path.write_bytes(old + b"\n")
                with mock.patch.object(validator, "_load_verified", return_value=(self.fixture.release, self.fixture.freeze, self.fixture.policy, self.fixture.modules)):
                    with self.assertRaises(validator.InvalidReturn):
                        validator.validate_return(self.fixture.stage, self.fixture.run_dir, expect_stage_sha256=STAGE_PIN,
                            expect_approval_sha256=self.fixture.approval_pin, expect_return_sha256=self.fixture.return_pin)
                path.write_bytes(old)

    def test_native_exception_does_not_escape_assessor_boundary(self):
        with mock.patch.object(parser, "parse_completion", side_effect=ValueError("RAW FREE LETTER AND COMPLETION")):
            with self.assertRaises(validator.InvalidReturn) as caught:
                self.fixture.validate()
        self.assertEqual(str(caught.exception), "invalid return")
        self.assertTrue(caught.exception.__suppress_context__)


class BootstrapAndPrivacyTests(unittest.TestCase):
    def test_local_release_is_authenticated_before_execution(self):
        with tempfile.TemporaryDirectory() as root:
            stage = Path(root)
            source = b"EXECUTED = True\n"
            freeze = {"files": {"release.py": {"sha256": validator._sha(source), "size": len(source)}}}
            raw = validator._compact(freeze)
            (stage / "freeze.json").write_bytes(raw)
            (stage / "release.py").write_bytes(source)
            pin = validator._sha(raw)
            self.assertTrue(validator._bootstrap_release(stage, pin).EXECUTED)
            with self.assertRaises(ValueError):
                validator._bootstrap_release(stage, "f" * 64)
            (stage / "release.py").write_bytes(b"raise RuntimeError('UNTRUSTED CODE EXECUTED')\n")
            with self.assertRaisesRegex(ValueError, "source commitment mismatch"):
                validator._bootstrap_release(stage, pin)

    def test_wrong_design_or_generation_ancestry_is_rejected(self):
        for field in ("parent_freeze_sha256", "generation_parent_sha256"):
            freeze = {"parent_freeze_sha256": validator.DESIGN_SHA256,
                      "generation_parent_sha256": validator.GENERATION_SHA256}
            freeze[field] = "f" * 64
            release = SimpleNamespace(verify_bundle=lambda stage, pin: freeze)
            with mock.patch.object(validator, "_bootstrap_release", return_value=release):
                with self.assertRaisesRegex(ValueError, "ancestry"):
                    validator._load_verified("synthetic", STAGE_PIN)

    def test_symlink_evidence_is_never_followed(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "target").write_bytes(b"raw")
            (root / "link").symlink_to(root / "target")
            with self.assertRaises(ValueError):
                validator._read_file(root / "link")

    def test_cli_invalid_returns_and_bad_arguments_do_not_leak_raw_errors(self):
        args = ["--stage", "/synthetic/stage", "--run-dir", "/synthetic/return", "--expect-stage-sha256", STAGE_PIN,
                "--expect-approval-sha256", "b" * 64, "--expect-return-sha256", "c" * 64]
        for supplied in (args, [*args, "--RAW-SECRET-ARGUMENT"]):
            stderr, stdout = io.StringIO(), io.StringIO()
            with mock.patch.object(sys, "flags", SimpleNamespace(isolated=True)), \
                 mock.patch.object(validator, "validate_return", side_effect=RuntimeError("RAW SECRET COMPLETION")), \
                 redirect_stderr(stderr), redirect_stdout(stdout):
                with self.assertRaises(SystemExit) as caught:
                    validator.main(supplied)
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(stderr.getvalue(), "invalid return\n")
            self.assertEqual(stdout.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
