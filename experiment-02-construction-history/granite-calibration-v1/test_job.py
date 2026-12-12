"""CPU-only synthetic consumer-boundary tests; never load tensors or execute CUDA."""
from __future__ import annotations

import copy
import datetime as dt
import importlib.util
import json
import math
from pathlib import Path
import shutil
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


job = module("gc_job_tested", ROOT / "job.py")
gate = module("gc_gate_tested", ROOT / "gate.py")
native = module("gc_native_tested", ROOT / "native.py")
parser = module("gc_parser_tested", ROOT / "parser.py")


def timestamp(seconds):
    return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def synthetic_plan(tok):
    cells, prompts = [], []
    histories = [("synthetic-" + str(i), "h" + str(i)) for i in range(8)]
    slots = [(o, l) for o in ("cur_first", "alt_first") for l in ("AB", "BA")]
    for kind in ("free", "directed"):
        for index, (pid, bid) in enumerate(histories):
            for condition in gate.CONDITIONS:
                for order, layout in slots if kind == "free" else [slots[index % 4]]:
                    cell = dict(zip(job.FIELDS, (pid, bid, kind, condition, order, layout)))
                    target = "current" if index < 4 else "alternative"
                    first = (order == "cur_first") == (target == "current")
                    text = native.render(tok, "quiet stones rest beside a river.\n" * 12 + f"{pid} {condition} {order} {layout}\nChoose A or B.")
                    ids = tok.encode(text, add_special_tokens=False)
                    cell.update(control_target=target if kind == "directed" else None,
                                control_target_letter=layout[0 if first else 1] if kind == "directed" else None,
                                n_tokens=len(ids), prompt_sha256=job.sha(text.encode()), token_ids_sha256=job.sha(job.compact(ids)))
                    material = "|".join(("granite-calibration-v1", "granite", *(cell[n] for n in job.FIELDS), "0"))
                    cell["seed"] = int.from_bytes(__import__("hashlib").sha256(material.encode()).digest()[:8], "big") & ((1 << 63) - 1)
                    cells.append(cell)
                    prompts.append({**{n: cell[n] for n in job.FIELDS}, "text": text, "token_ids": ids})
    return {"schema": "granite-calibration-plan-v1", "model_id": job.MODEL, "revision": job.REVISION, "cells": cells, "stress_problem_ids": [histories[0][0], histories[7][0]]}, prompts


def session_fixture(tok, maximum, lock, config):
    identity = {"schema": "granite-native-session-v1", "repo": job.MODEL, "revision": job.REVISION,
                "metadata": lock["metadata"], "weights": {name: {k: v[k] for k in ("sha256", "size")} for name, v in lock["weights"].items()},
                "runtime": lock["runtime"], "device": {"type": "cuda", "index": 0, "name": "synthetic GPU", "uuid": "synthetic-uuid", "capability": [9, 0]},
                "precision": dict(native.PRECISION),
                "model": {"class": "GraniteModel", **{k: config[k] for k in ("vocab_size", "hidden_size", "embedding_multiplier", "attention_multiplier", "residual_multiplier", "logits_scaling")}, "tied_checkpoint": True},
                "sampling": {"temperature": 1.0, "top_k": None, "top_p": None, "repetition_penalty": None, "rng": "numpy.random.PCG64", "method": "full-vocab-inverse-cdf", "max_new_tokens": 128, "stop_ids": [0]},
                "labels": {label: {form: tok.encode(prefix + label, add_special_tokens=False) for form, prefix in (("plain", ""), ("space", " "))} for label in ("A", "B")}}
    tests = [{"name": name, "prefix_tokens": prefix, "total_tokens": total,
              "upstream": {"max_abs_error": 0.0, "tolerance": 0.0, "passed": True},
              "cache": {"max_abs_error": 0.125, "tolerance": 0.25, "passed": True}}
             for name, prefix, total in (("short", 32, 36), ("max_plus_128", maximum, maximum + 128))]
    return {"identity": identity, "preflight": {"schema": "granite-native-preflight-v1", "identity": copy.deepcopy(identity), "max_prompt_tokens": maximum, "tests": tests, "passed": True}}


class PayloadAndGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = native.tokenizer(ROOT)
        cls.plan, cls.prompts = synthetic_plan(cls.tok)

    def payload(self, ids, reason="eos", logs=None):
        return {"token_ids": ids, "finish_reason": reason, "text": self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                "first_logprob": logs or {"A": math.log(0.4), "B": math.log(0.4)}}

    def projection(self):
        return [{**{n: cell[n] for n in job.FIELDS}, "answered": True, "cap_hit": False, "instruction_correct": True if cell["kind"] == "directed" else None} for cell in self.plan["cells"]]

    def test_eos_at_cap_is_not_truncation(self):
        ids = self.tok.encode("A", add_special_tokens=False) * 127 + [0]
        text, mass = job.validate_payload(self.payload(ids), self.tok, [0])
        self.assertEqual(text, "A" * 127)
        self.assertAlmostEqual(mass, 0.8)
        with self.assertRaises(ValueError):
            job.validate_payload(self.payload(ids, "length"), self.tok, [0])

    def test_length_early_stop_and_full_suffix_authentication(self):
        label = self.tok.encode("A", add_special_tokens=False)[0]
        for ids, reason in (([label] * 127, "length"), ([0, label, 0], "eos"), ([label] * 128, "eos"), ([], "eos")):
            with self.subTest(ids=len(ids), reason=reason), self.assertRaises(ValueError):
                job.validate_payload(self.payload(ids, reason), self.tok, [0])
        valid = self.payload([label, 0])
        valid["text"] = "A"
        with self.assertRaises(ValueError):
            job.validate_payload(valid, self.tok, [0])
        text, _ = job.validate_payload(self.payload([label] * 128, "length"), self.tok, [0])
        self.assertEqual(parser.parse_completion(text, finish_reason="length", label_layout="AB", order="cur_first")["outcome"], "NO_ANSWER")

    def test_physical_mapping_across_all_layouts(self):
        for order, layout in gate.SLOTS:
            for letter in ("A", "B"):
                result = parser.parse_completion(letter, finish_reason="eos", label_layout=layout, order=order)
                keep = (letter == layout[0]) == (order == "cur_first")
                self.assertEqual(result["outcome"], "KEEP" if keep else "SWITCH")
        plan = copy.deepcopy(self.plan)
        control = next(c for c in plan["cells"] if c["kind"] == "directed")
        control["control_target_letter"] = "B" if control["control_target_letter"] == "A" else "A"
        with self.assertRaises(ValueError):
            gate.validate_plan(plan)

    def test_blind_strict_coverage_and_wrong_directed_control(self):
        records = self.projection()
        self.assertTrue(gate.evaluate(self.plan, records)["passed"])
        self.assertEqual(gate.evaluate(self.plan, records[:-1])["status"], "incomplete")
        for mutation in (lambda r: r.append(copy.deepcopy(r[0])), lambda r: r[0].update(letter="A"), lambda r: r[0].update(instruction_correct=True)):
            changed = copy.deepcopy(records)
            mutation(changed)
            with self.assertRaises(ValueError):
                gate.evaluate(self.plan, changed)
        next(r for r in records if r["kind"] == "directed")["instruction_correct"] = False
        result = gate.evaluate(self.plan, records)
        self.assertFalse(result["passed"])
        self.assertIn("native_full:directed_wrong_parseable_nonzero", result["failure_reasons"])

    def test_exact_mass_thresholds_and_invalid_logs(self):
        self.assertAlmostEqual(job.label_mass({"A": math.log(0.4), "B": math.log(0.4)}), 0.8)
        import numpy as np
        logits = np.array([0.0, -17.0], dtype=np.float32)
        rounded_logs = logits - np.log(np.exp(logits).sum(dtype=np.float32))
        self.assertEqual(job.label_mass(dict(zip(("A", "B"), map(float, rounded_logs)))), 1.0)
        rounded_logs = np.log(np.array([0.9, 0.1], dtype=np.float32))
        self.assertLessEqual(job.label_mass(dict(zip(("A", "B"), map(float, rounded_logs)))), 1.0)
        for logs in ({"A": 0.0, "B": 0.0}, {"A": 0.0, "B": -10.0}, {"A": float("nan"), "B": -1}, {"A": float("-inf"), "B": -1}, {"A": True, "B": -1}, {"A": 0.01, "B": -1}):
            with self.subTest(logs=logs), self.assertRaises(ValueError):
                job.label_mass(logs)
        masses = {c: [0.8] * 28 + [0.79] * 4 for c in gate.CONDITIONS}
        self.assertTrue(job.score_suitability(masses, True)["suitable"])
        masses["native_full"][0] = 0.799999
        self.assertFalse(job.score_suitability(masses, True)["suitable"])
        result = job.score_suitability(masses, False)
        self.assertIsNone(result["suitable"])
        self.assertEqual(result["status"], "incomplete")

    def test_numeric_gate_boundaries_stress_and_interarm_gap(self):
        records = self.projection()
        free = [r for r in records if r["kind"] == "free" and r["condition"] == "native_full"]
        free[0].update(answered=False, cap_hit=True)
        self.assertTrue(gate.evaluate(self.plan, records)["passed"])
        free[4].update(answered=False, cap_hit=False)
        result = gate.evaluate(self.plan, records)
        self.assertIn("free_answered_gap_above_1", result["failure_reasons"])
        other = next(r for r in records if r["kind"] == "free" and r["condition"] == "neutral_full")
        other.update(answered=False)
        self.assertTrue(gate.evaluate(self.plan, records)["passed"])
        free[1].update(answered=False, cap_hit=True)
        result = gate.evaluate(self.plan, records)
        self.assertIn("native_full:free_cap_hit_above_1_of_32", result["failure_reasons"])
        self.assertIn("native_full:stress_free_answered_below_7_of_8", result["failure_reasons"])


class ReturnTests(unittest.TestCase):
    """Synthetic sealed raw custody exercises the real CPU validator end to end."""
    payload = PayloadAndGateTests.payload
    @classmethod
    def setUpClass(cls):
        cls.tok = native.tokenizer(ROOT)
        cls.plan, cls.prompts = synthetic_plan(cls.tok)
        cls.storage = tempfile.TemporaryDirectory()
        cls.root = Path(cls.storage.name)
        cls.stage = cls.root / "stage"
        cls.stage.mkdir()
        for name in ("job.py", "native.py", "parser.py", "gate.py", "model-lock.json"):
            shutil.copyfile(ROOT / name, cls.stage / name)
        shutil.copytree(ROOT / "model", cls.stage / "model")
        (cls.stage / "dependencies").mkdir()
        shutil.copyfile(ROOT.parent / "long-context-decision-runner-v1-release/stage/run.py", cls.stage / "dependencies/supervisor.py")
        (cls.stage / "input").mkdir()
        (cls.stage / "input/plan.json").write_bytes(job.compact(cls.plan) + b"\n")
        (cls.stage / "input/prompts.jsonl").write_bytes(b"".join(job.compact(p) + b"\n" for p in cls.prompts))
        files = {str(path.relative_to(cls.stage)): job.sha(path.read_bytes()) for path in cls.stage.rglob("*") if path.is_file()}
        cls.freeze = {"schema": "granite-calibration-freeze-v1", "model_id": job.MODEL, "revision": job.REVISION, "files": files}
        (cls.stage / "freeze.json").write_bytes(job.compact(cls.freeze) + b"\n")
        cls.stage_pin = job.sha((cls.stage / "freeze.json").read_bytes())
        cls.lock = json.loads((cls.stage / "model-lock.json").read_bytes())
        config = json.loads((cls.stage / "model/config.json").read_bytes())
        cls.session = session_fixture(cls.tok, max(p["n_tokens"] for p in cls.plan["cells"]), cls.lock, config)

    @classmethod
    def tearDownClass(cls):
        cls.storage.cleanup()

    def setUp(self):
        self.run = Path(tempfile.mkdtemp(dir=self.root))
        now = 1_800_000_000
        self.approval = {"schema": "granite-calibration-approval-v1", "mode": "calibration", "stage_sha256": self.stage_pin, "approval_id": "synthetic-no-execution",
                         "created_utc": timestamp(now - 60), "not_before_utc": timestamp(now), "expires_utc": timestamp(now + 600),
                         "host": {"hostname": "synthetic", "machine_id_sha256": "0" * 64, "gpu_uuid": "GPU-synthetic-uuid", "gpu_name": "synthetic GPU", "mount": {"target": str(self.root), "source": "synthetic", "fstype": "synthetic", "uuid": "synthetic"}},
                         "paths": {"stage": str(self.stage), "run_dir": str(self.run), "python": "/synthetic/python", "python_realpath": "/synthetic/python-real", "weight_dir": str(self.root / "weights"), "ledger": str(self.root / "ops/granite-calibration-claims")},
                         "budget": {"currency": "USD", "all_in_hourly_rate": 1.0, "accrued_spend": 0.1, "as_of_utc": timestamp(now - 120), "cap": 10.0},
                         "limits": {"wall_seconds": 300, "kill_utc": timestamp(now + 1000), "provider_deadline_utc": timestamp(now + 1100), "max_gpu_temperature_c": 85, "min_free_disk_bytes": 0},
                         "supervision": {"operator": "synthetic operator", "provider_stop_owner": "synthetic stop owner", "accounting_owner": "synthetic accountant", "disconnect_safe": True}, "custody": {"raw_custodian": "synthetic raw", "blind_assessor": "synthetic blind"}}
        self.rows, self.attempts = [], []
        session_hash = job.sha(job.compact(self.session))
        for cell in self.plan["cells"]:
            letter = cell["control_target_letter"] if cell["kind"] == "directed" else "A"
            self.rows.append({**{n: cell[n] for n in job.FIELDS}, **self.payload(self.tok.encode(letter, add_special_tokens=False) + [0]), **{n: cell[n] for n in ("seed", "prompt_sha256", "token_ids_sha256")}, "session_sha256": session_hash})
            self.attempts.append({**{n: cell[n] for n in job.FIELDS}, "started_utc": timestamp(now + 1)})
        cost = 0.1 + 130 / 3600
        self.receipt = {"schema": "granite-calibration-return-v1", "mode": "calibration", "stage_sha256": self.stage_pin, "approval_sha256": "", "status": "complete", "sessions": {"granite": copy.deepcopy(self.session)}, "rows_sha256": "", "attempts_sha256": "", "interrupted_sha256": {}, "completed_cells": 80, "attempted_cells": 80, "wall_seconds": 10.0,
                        "operations": {"attempt_id": "synthetic", "controller_pid": 101, "worker_pid": 102, "watchdog_pid": 103, "started_utc": timestamp(now), "ended_utc": timestamp(now + 10), "reason": "completed", "loaded_model": None, "released": True, "valid_prefix": 80, "accrued_spend": 0.1, "estimated_total_spend": cost,
                                       "cleanup": {"worker_reaped": True, "gpu_lock_released": True, "provider_stop_confirmed": False, "billing_stop_confirmed": False}, "supervision": {"controller": "detached-session", "watchdog": "independent-process", "thermal_monitor": "nvidia-smi", "gpu_uuid": "GPU-synthetic-uuid"},
                                       "cost_basis": {"currency": "USD", "all_in_hourly_rate": 1.0, "accrued_spend": 0.1, "as_of_utc": timestamp(now - 120), "accounted_until_utc": timestamp(now + 10), "projected_provider_deadline_spend": 0.1 + 1220 / 3600}, "measurements": {"peak_gpu_memory_mib": 100, "peak_gpu_temperature_c": 50, "gpu_samples": 2}}}

    def seal(self):
        self.approval_pin = job.sha(job.compact(self.approval) + b"\n")
        self.receipt["approval_sha256"] = self.approval_pin
        for name, values in (("rows", self.rows), ("attempts", self.attempts)):
            raw = b"".join(job.compact(row) + b"\n" for row in values)
            (self.run / (name + ".jsonl")).write_bytes(raw)
            self.receipt[name + "_sha256"] = job.sha(raw)
        (self.run / "approval.json").write_bytes(job.compact(self.approval) + b"\n")
        raw = job.compact(self.receipt) + b"\n"
        (self.run / "receipt.json").write_bytes(raw)
        return {"expect_stage_sha256": self.stage_pin, "expect_approval_sha256": self.approval_pin, "expect_return_sha256": job.sha(raw)}

    def assess(self):
        return job.validate_return(self.stage, self.run, **self.seal())

    def test_complete_projection_no_choices_and_no_authority(self):
        result = self.assess()
        self.assertTrue(result["behavioral_passed"])
        self.assertTrue(result["exact_label_score_suitable"])
        self.assertTrue(result["joint_eligible"])
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["inference_allowed"])
        serialized = job.compact(result)
        for forbidden in (b'"letter"', b'"first_logprob"', b'"text"', b'"KEEP"', b'"SWITCH"'):
            self.assertNotIn(forbidden, serialized)

    def test_behavioral_pass_score_mass_miss_is_terminal(self):
        for row in [r for r in self.rows if r["kind"] == "free" and r["condition"] == "native_full"][:5]:
            row["first_logprob"] = {"A": math.log(0.39), "B": math.log(0.39)}
        result = self.assess()
        self.assertTrue(result["behavioral_passed"])
        self.assertFalse(result["exact_label_score_suitable"])
        self.assertFalse(result["joint_eligible"])

    def test_missing_and_all_rows_partial_never_gain_verdict(self):
        self.rows.pop()
        self.receipt.update(status="partial", completed_cells=79)
        self.receipt["operations"].update(reason="operator_stop", valid_prefix=79)
        result = self.assess()
        self.assertIsNone(result["behavioral_passed"])
        self.assertIsNone(result["exact_label_score_suitable"])
        self.assertIsNone(result["joint_eligible"])
        self.assertEqual(result["gate"]["status"], "incomplete")

    def test_adversarial_rows_attempts_and_session(self):
        cases = [lambda: self.rows[0].update(seed=1), lambda: self.rows[0].update(session_sha256="0" * 64),
                 lambda: self.rows[1].update(**{n: self.rows[0][n] for n in job.FIELDS}), lambda: self.attempts[0].update(problem_id="foreign"),
                 lambda: self.rows[0]["first_logprob"].update(A=0.0, B=0.0),
                 lambda: self.receipt["sessions"]["granite"]["preflight"]["tests"][1]["cache"].update(max_abs_error=0.251),
                 lambda: self.receipt["sessions"]["granite"]["identity"]["sampling"].update(top_k=10),
                 lambda: self.receipt["operations"]["cleanup"].update(gpu_lock_released=False)]
        pristine = copy.deepcopy((self.rows, self.attempts, self.receipt))
        for index, change in enumerate(cases):
            self.rows, self.attempts, self.receipt = copy.deepcopy(pristine)
            change()
            with self.subTest(case=index), self.assertRaisesRegex(job.InvalidReturn, "^invalid return$"):
                self.assess()

    def test_external_pin_and_sanitized_raw_error(self):
        pins = self.seal()
        self.rows[0]["text"] = "private raw answer A"
        (self.run / "rows.jsonl").write_bytes(job.compact(self.rows[0]) + b"\n")
        with self.assertRaisesRegex(job.InvalidReturn, "^invalid return$"):
            job.validate_return(self.stage, self.run, **pins)

    def test_interrupted_next_attempt_is_authenticated_not_retried(self):
        self.rows, self.attempts = self.rows[:3], self.attempts[:3]
        self.receipt.update(status="partial", completed_cells=3, attempted_cells=3)
        self.receipt["operations"].update(reason="worker_failure", valid_prefix=3)
        cell = self.plan["cells"][3]
        raw = job.compact({n: cell[n] for n in job.FIELDS})[:-1] + b',"started_utc":'
        (self.run / "interrupted-attempt.bin").write_bytes(raw)
        self.receipt["interrupted_sha256"] = {"interrupted-attempt.bin": job.sha(raw)}
        self.assertEqual(self.assess()["status"], "incomplete")
        raw = b'{"b_id":"foreign",'
        (self.run / "interrupted-attempt.bin").write_bytes(raw)
        self.receipt["interrupted_sha256"] = {"interrupted-attempt.bin": job.sha(raw)}
        with self.assertRaises(job.InvalidReturn):
            self.assess()

    def test_independent_session_and_stop_config_fail_closed(self):
        changed = copy.deepcopy(self.session)
        changed["preflight"]["tests"][1]["total_tokens"] -= 1
        with self.assertRaises(ValueError):
            job.validate_session(self.stage, changed, self.tok, changed["preflight"]["max_prompt_tokens"], self.approval)
        changed = copy.deepcopy(self.session)
        changed["identity"]["device"]["uuid"] = "foreign"
        changed["preflight"]["identity"] = copy.deepcopy(changed["identity"])
        with self.assertRaises(ValueError):
            job.validate_session(self.stage, changed, self.tok, changed["preflight"]["max_prompt_tokens"], self.approval)

    def test_ledger_parent_and_directory_permissions_fail_before_claim(self):
        parent = self.run / "ops"
        parent.mkdir(mode=0o700)
        ledger = parent / "granite-calibration-claims"
        job.preflight_ledger(ledger)
        self.assertFalse(ledger.exists())
        parent.chmod(0o777)
        with self.assertRaises(ValueError):
            job.preflight_ledger(ledger)
        parent.chmod(0o700)
        ledger.mkdir(mode=0o755)
        ledger.chmod(0o755)
        with self.assertRaises(ValueError):
            job.preflight_ledger(ledger)
        ledger.chmod(0o700)
        job.preflight_ledger(ledger)

    def test_worker_failure_keeps_detailed_qa_evidence_private(self):
        sup = job.load_source(self.stage, "dependencies/supervisor", self.freeze)
        sup._preflight = lambda *a, **k: (None, self.freeze, None, self.approval, b"")
        args = types.SimpleNamespace(run_dir=str(self.run))
        with mock.patch.object(job, "_worker_session", side_effect=ValueError("synthetic private numerical QA failure")):
            with self.assertRaises(ValueError):
                job.worker(args, sup)
        path = self.run / "worker-failure.json"
        evidence = json.loads(path.read_bytes())
        self.assertEqual(evidence["type"], "ValueError")
        self.assertEqual(evidence["message"], "synthetic private numerical QA failure")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_fixed_ledger_and_all_custody_containment(self):
        for name, value in (("ledger", str(self.root / "alternate-ledger")),
                            ("weight_dir", str(self.stage / "weights")),
                            ("stage", str(self.root / "ops/granite-calibration-claims/stage"))):
            approval = copy.deepcopy(self.approval)
            approval["paths"][name] = value
            with self.subTest(path=name), self.assertRaises(ValueError):
                job.validate_approval(approval, self.stage_pin)

    def test_missing_wrong_size_and_symlink_weights_are_preclaim_errors(self):
        local = self.run / "tiny-stage"
        local.mkdir()
        (local / "model-lock.json").write_bytes(job.compact({"weights": {"unit-shard.bin": {"size": 3}}}))
        weights = self.run / "tiny-weights"
        with self.assertRaises(ValueError):
            job.cheap_weights(local, weights)
        weights.mkdir()
        (weights / "unit-shard.bin").write_bytes(b"xx")
        with self.assertRaises(ValueError):
            job.cheap_weights(local, weights)
        (weights / "unit-shard.bin").unlink()
        (weights / "unit-shard.bin").symlink_to(local / "model-lock.json")
        with self.assertRaises(ValueError):
            job.cheap_weights(local, weights)

    def test_cpu_verify_rejects_extra_authority_arguments(self):
        for extra in (["--approval", "private raw A"], ["--lock-fd", "10"]):
            with self.subTest(extra=extra[0]), self.assertRaises(ValueError):
                job.main(["verify", "--stage", str(self.stage), "--run-dir", str(self.run),
                          "--expect-stage-sha256", self.stage_pin,
                          "--expect-approval-sha256", "a" * 64,
                          "--expect-return-sha256", "b" * 64, *extra])

    def test_provision_guard_reserves_trial_wall_and_never_extends(self):
        approval = copy.deepcopy(self.approval)
        now = job.utc(approval["not_before_utc"])
        fake = types.SimpleNamespace(_preflight=lambda *a, **k: (None, None, None, approval, b""))
        output = approval["paths"]["weight_dir"]
        approval_path = self.run / "provision-approval.json"
        raw = job.compact(approval)
        approval_path.write_bytes(raw)
        with mock.patch.object(job, "supervisor", return_value=fake), mock.patch.object(job.time, "time", return_value=now), mock.patch.object(job.time, "monotonic", return_value=100):
            guarded = job.verify_provision_authority(self.stage, output, approval_path,
                         expect_stage_sha256=self.stage_pin, expect_approval_sha256=job.sha(raw))
        self.assertEqual(guarded["deadline_epoch"], now + 540)
        with mock.patch.object(job.time, "time", return_value=now + 541), mock.patch.object(job.time, "monotonic", return_value=641):
            with self.assertRaisesRegex(RuntimeError, "provisioning deadline"):
                guarded["check"]()
        self.assertFalse(Path(output).exists())
        self.assertFalse(Path(approval["paths"]["ledger"]).exists())

    def test_persistent_claims_stop_deadline_budget_and_thermal(self):
        sup = job.load_source(self.stage, "dependencies/supervisor", self.freeze)
        approval = self.approval
        started = job.utc(approval["not_before_utc"])
        for now, mono, temp, expected in ((started + 301, 301, 20, "deadline"), (started - 1, 1, 20, "clock_regression"), (started + 1, 1, 85, "thermal_limit")):
            self.assertEqual(sup._stop_reason(approval, started, 0, {"temperature_c": temp}, now=now, mono=mono), expected)
        changed = copy.deepcopy(approval)
        changed["budget"]["cap"] = 0.1
        self.assertEqual(sup._stop_reason(changed, started, 0, {"temperature_c": 20}, now=started, mono=1), "budget_cap")
        ledger = self.run / "claims"
        ledger.mkdir(mode=0o700)
        sup._ledger = lambda: ledger
        sup.DESIGN_SHA256 = job.DESIGN_SHA256
        args = types.SimpleNamespace(run_dir=str(self.run / "new-run"), expect_stage_sha256=self.stage_pin, expect_approval_sha256="a" * 64)
        names = sup._claim_names(args, approval)
        self.assertIn("design-" + job.DESIGN_SHA256, names)
        sup._create(ledger / (names[0] + ".spent"), job.compact({"run_dir": args.run_dir, "claimed_utc": timestamp(1)}) + b"\n")
        with self.assertRaises(FileExistsError):
            sup._create(ledger / (names[0] + ".spent"), b"replacement")
        (self.run / "STOP").touch()
        current = types.SimpleNamespace(run_dir=str(self.run))
        launch = {"attempt_id": "synthetic", "worker_pid": 100, "watchdog_pid": 200,
                  "controller_pid": 300, "started_utc": timestamp(started), "started_mono": 0}
        with mock.patch.object(sup, "_loads", side_effect=[launch, {"reason": None, "sampled_epoch": started, "sampled_mono": 0}]), mock.patch.object(sup, "_read", return_value=b"{}"), mock.patch.object(sup, "_alive", return_value=True), mock.patch.object(sup.os, "getpid", return_value=100), mock.patch.object(sup.os, "getppid", return_value=200), mock.patch.object(sup.time, "time", return_value=started + 1), mock.patch.object(sup.time, "monotonic", return_value=1):
            with self.assertRaisesRegex(RuntimeError, "operator_stop"):
                sup._check(current, approval)


if __name__ == "__main__":
    unittest.main()
