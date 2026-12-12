"""Synthetic CPU-only controller checks; no real authority, tokenizer or weights."""
from __future__ import annotations
from contextlib import contextmanager

import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location("behavioral_run_under_test", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


def stamp(seconds):
    return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def authority(now):
    # Deliberately incomplete and synthetic: never passes the public validator.
    return {"approval_id": "synthetic-not-study", "mode": "calibration",
            "not_before_utc": stamp(now - 10), "expires_utc": stamp(now + 10),
            "host": {"gpu_uuid": "SYNTHETIC-NOT-A-GPU", "gpu_name": "synthetic"},
            "budget": {"currency": "USD", "all_in_hourly_rate": 1.0,
                       "accrued_spend": 0.25, "as_of_utc": stamp(now - 60), "cap": 2.0},
            "limits": {"kill_utc": stamp(now + 30), "provider_deadline_utc": stamp(now + 60),
                       "wall_seconds": 20.0, "max_gpu_temperature_c": 80,
                       "min_free_disk_bytes": 0}}


class ControllerTests(unittest.TestCase):
    def test_invalid_stage_cannot_reach_gpu_or_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            (stage / "freeze.json").write_bytes(b"{}\n")
            with patch.object(run, "_gpu", side_effect=AssertionError("GPU reached")), \
                 patch.object(run.subprocess, "Popen", side_effect=AssertionError("process launched")):
                with self.assertRaises(ValueError):
                    run.main(["calibrate", "--stage", str(stage), "--run-dir", str(stage / "new-run"),
                              "--approval", str(stage / "absent-approval.json"),
                              "--expect-stage-sha256", "0" * 64,
                              "--expect-approval-sha256", "1" * 64])
            self.assertFalse((stage / "new-run").exists())

    def test_approval_pin_is_independent(self):
        with tempfile.TemporaryDirectory() as temporary:
            approval = Path(temporary) / "approval.json"
            approval.write_bytes(b'{"approval_id":"synthetic-not-study"}\n')
            with self.assertRaisesRegex(ValueError, "approval SHA-256"):
                run._pinned_approval(approval, "0" * 64)

    def test_create_only_path_and_approval_id_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            approval = authority(time.time())
            first, second = parent / "first", parent / "second"
            run._claim(first, approval, b"synthetic", "0" * 64, "1" * 64)
            with self.assertRaises(FileExistsError):
                run._claim(first, approval, b"synthetic", "0" * 64, "1" * 64)
            with self.assertRaises(FileExistsError):
                run._claim(second, approval, b"changed bytes", "0" * 64, "2" * 64)
            self.assertFalse((second / "rows.jsonl").exists())
            self.assertEqual((first / "approval.json").read_bytes(), b"synthetic")

    def test_deadline_temperature_and_clock_are_format_agnostic(self):
        now = time.time()
        approval = authority(now)
        sample = {"temperature_c": 40}
        self.assertEqual(run._stop_reason(approval, now, 100.0, sample, now=now, mono=121.0), "deadline")
        self.assertEqual(run._stop_reason(approval, now, 100.0, {"temperature_c": 80}, now=now, mono=100.1), "thermal_limit")
        self.assertEqual(run._stop_reason(approval, now, 100.0, sample, now=now - 1, mono=100.1), "clock_regression")

    def test_journal_preserves_complete_prefix_and_interrupted_tail(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            complete = b'{"synthetic":"non-scientific fixture"}\n'
            tail = b'{"interrupted":'
            (directory / "rows.jsonl").write_bytes(complete + tail)
            self.assertEqual(run._trim_rows(directory), 1)
            self.assertEqual((directory / "rows.jsonl").read_bytes(), complete)
            self.assertEqual((directory / "interrupted-row.bin").read_bytes(), tail)

    def test_start_window_is_checked_once_and_pinned_for_delayed_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            now = time.time()
            approval = authority(now)
            approval.update(not_before_utc=stamp(now - 20), expires_utc=stamp(now - 10))
            args = types.SimpleNamespace(run_dir=str(directory),
                                         expect_stage_sha256="0" * 64, expect_approval_sha256="1" * 64)
            record = {"stage_sha256": args.expect_stage_sha256,
                      "approval_sha256": args.expect_approval_sha256,
                      "started_utc": stamp(now - 15), "started_mono": time.monotonic() - 15}
            run._atomic(directory / "authorization.json", record)
            self.assertEqual(run._authorized_start(args, approval), record)
            with self.assertRaises(ValueError):
                run._start_window(approval, now)
            args.expect_approval_sha256 = "2" * 64
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                run._authorized_start(args, approval)

    def test_late_or_overfunded_success_is_preserved_as_partial(self):
        for failure in ("late_completion", "budget_overrun"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                now = time.time()
                approval = authority(now)
                if failure == "budget_overrun":
                    approval["budget"]["cap"] = approval["budget"]["accrued_spend"] + 0.00001
                args = types.SimpleNamespace(run_dir=str(directory), mode="calibration",
                                             expect_stage_sha256="0" * 64, expect_approval_sha256="1" * 64)
                (directory / "rows.jsonl").write_bytes(b"")
                (directory / "attempts.jsonl").write_bytes(b"")
                run._atomic(directory / "sessions.json", {
                    "qwen": {"synthetic": "not a real model receipt"},
                    "ministral": {"synthetic": "not a real model receipt"}})
                launch = {"attempt_id": "synthetic-not-study", "controller_pid": 1,
                          "worker_pid": 2, "watchdog_pid": 3,
                          "started_utc": stamp(now - (30 if failure == "late_completion" else 1))}
                monitor = {"peak_gpu_memory_mib": 12, "peak_gpu_temperature_c": 40, "gpu_samples": 1}
                run._finalize(args, approval, launch, monitor, released=True, reason="completed")
                receipt = json.loads((directory / "receipt.json").read_bytes())
                self.assertEqual(receipt["status"], "partial")
                self.assertEqual(receipt["operations"]["reason"], failure)
                self.assertEqual(set(receipt["sessions"]), {"qwen", "ministral"})

    def test_pair_major_plan_uses_stable_evaluator_blocks(self):
        original = Path(__file__).parent.parent / "behavioral-boundary-v1" / "plan.json"
        plan = json.loads(original.read_bytes())
        blocks = run._cell_blocks(plan)
        self.assertEqual([evaluator for evaluator, _ in blocks], ["qwen", "ministral"])
        self.assertEqual(sum(len(cells) for _, cells in blocks), 736)
        self.assertGreater(len({cell["b_id"] for cell in plan["cells"]}), 1)
        # The original indices, rather than a running block counter, bind prompts.
        for evaluator, cells in blocks:
            self.assertEqual([index for index, _ in cells],
                             [index for index, cell in enumerate(plan["cells"])
                              if cell["evaluator"] == evaluator])
            self.assertTrue(all(plan["cells"][index] is cell for index, cell in cells))

    def test_interleaved_prompt_lines_bind_original_indices(self):
        cells = [{"evaluator": evaluator, "problem_id": problem}
                 for problem in ("one", "two") for evaluator in ("qwen", "ministral")]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with open(directory / "prompts.jsonl", "wb") as stream:
                for index in range(len(cells)):
                    stream.write(run._json({"text": "synthetic-" + str(index)}) + b"\n")
            blocks = run._cell_blocks({"cells": cells})
            qwen = list(run._prompts_for(directory, blocks[0][1], len(cells)))
            ministral = list(run._prompts_for(directory, blocks[1][1], len(cells)))
            self.assertEqual([text for _, text in qwen], ["synthetic-0", "synthetic-2"])
            self.assertEqual([text for _, text in ministral], ["synthetic-1", "synthetic-3"])

    def test_guardian_kills_hung_cpu_worker_and_exports_truthful_partial(self):
        self._guardian_case("deadline")

    def test_guardian_thermal_trip_does_not_wait_for_worker_cooperation(self):
        self._guardian_case("thermal_limit")

    def test_controller_reaps_hung_worker_when_guardian_dies(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            approval = authority(time.time())
            args = types.SimpleNamespace(stage=str(directory), run_dir=str(directory),
                                         approval=str(directory / "approval.json"), mode="calibration",
                                         expect_stage_sha256="0" * 64, expect_approval_sha256="1" * 64)
            (directory / "rows.jsonl").write_bytes(b"")
            (directory / "attempts.jsonl").write_bytes(b"")
            run._atomic(directory / "authorization.json", {
                "stage_sha256": args.expect_stage_sha256,
                "approval_sha256": args.expect_approval_sha256,
                "started_utc": run._utc(), "started_mono": time.monotonic()})
            run._atomic(directory / "worker-state.json", {"loaded_model": "qwen"})
            child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"],
                                     start_new_session=True)
            class DeadGuardian:
                pid = 999999999
                def __init__(self, *args, **kwargs):
                    pass
                def wait(self):
                    launch = json.loads((directory / "launch.json").read_bytes())
                    launch.update(watchdog_pid=self.pid)
                    run._atomic(directory / "launch.json", launch)
                    return 1
            real_open = os.open
            lock_fd = real_open(directory / "synthetic-lock", os.O_CREAT | os.O_RDWR, 0o600)
            def local_lock(path, flags, mode=0o777):
                if str(path).startswith("/tmp/behavioral-generation-gpu-"):
                    return os.dup(lock_fd)
                return real_open(path, flags, mode)
            try:
                with patch.object(run, "_preflight", return_value=(None, None, None, approval, b"synthetic")), \
                     patch.object(run, "_gpu_idle"), \
                     patch.object(run.signal, "signal"), \
                     patch.object(run, "_child_pids", return_value=[child.pid]), \
                     patch.object(run.ctypes, "CDLL", return_value=types.SimpleNamespace(prctl=lambda *args: 0)), \
                     patch.object(run.os, "open", side_effect=local_lock), \
                     patch.object(run.subprocess, "Popen", DeadGuardian):
                    self.assertEqual(run._controller(args), 1)
                child.returncode = -signal.SIGKILL
                receipt = json.loads((directory / "receipt.json").read_bytes())
                self.assertEqual(receipt["status"], "partial")
                self.assertEqual(receipt["operations"]["reason"], "watchdog_lost")
                self.assertTrue(receipt["operations"]["released"])
                with self.assertRaises(ProcessLookupError):
                    os.kill(child.pid, 0)
            finally:
                os.close(lock_fd)
                if child.poll() is None:
                    child.kill()
                    child.wait()

    def test_calibration_gates_both_models_without_opening_study_prompts(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            cells = [{"evaluator": evaluator, "prompt_ref": {"n_tokens": length}}
                     for length in (3, 7) for evaluator in ("qwen", "ministral")]
            run._atomic(directory / "plan.json", {"cells": cells})
            run._atomic(directory / "model-policy.json", {"models": {"qwen": {}, "ministral": {}}})
            run._atomic(directory / "launch.json", {"worker_pid": os.getpid(), "watchdog_pid": os.getpid()})
            run._atomic(directory / "monitor.json", {})
            (directory / "rows.jsonl").write_bytes(b"")
            (directory / "attempts.jsonl").write_bytes(b"")
            active, gated = [], []
            @contextmanager
            def model_session(evaluator, policy):
                self.assertEqual(active, [])
                active.append(evaluator)
                try:
                    yield types.SimpleNamespace(identity={"synthetic": evaluator})
                finally:
                    active.pop()
            runtime = types.SimpleNamespace(
                tokenizer_for=lambda *args: object(), model_session=model_session,
                validate_identity=lambda *args: None)
            def calibrate(evaluator, tokenizer, backend, policy, max_prompt, *, check):
                gated.append((evaluator, max_prompt))
                return {"synthetic": "non-scientific diagnostics"}
            engine = types.SimpleNamespace(calibrate=calibrate, validate_calibration=lambda *args: None)
            validator = types.SimpleNamespace(validate_device=lambda *args: None)
            release = types.SimpleNamespace(load_module=lambda stage, name, freeze:
                                             {"runtime": runtime, "engine": engine}[name])
            args = types.SimpleNamespace(stage=str(directory), run_dir=str(directory), mode="calibration")
            with patch.object(run, "_preflight", return_value=(release, {}, validator, {}, b"synthetic")), \
                 patch.object(run, "_check"):
                self.assertEqual(run._worker(args), 0)
            self.assertFalse((directory / "prompts.jsonl").exists())
            self.assertEqual(gated, [("qwen", 7), ("ministral", 7)])
            self.assertEqual(active, [])
            self.assertEqual(set(json.loads((directory / "sessions.json").read_bytes())), {"qwen", "ministral"})
            self.assertEqual(json.loads((directory / "worker-state.json").read_bytes()), {"loaded_model": None})
            self.assertEqual((directory / "attempts.jsonl").read_bytes(), b"")
            self.assertEqual((directory / "rows.jsonl").read_bytes(), b"")

    def _guardian_case(self, failure):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            now = time.time()
            approval = authority(now)
            if failure == "deadline":
                approval["limits"]["wall_seconds"] = 0.001
            args = types.SimpleNamespace(stage=str(directory), run_dir=str(directory),
                                         approval=str(directory / "approval.json"), mode="calibration",
                                         expect_stage_sha256="0" * 64, expect_approval_sha256="1" * 64)
            (directory / "rows.jsonl").write_bytes(b"")
            (directory / "attempts.jsonl").write_bytes(b"")
            run._atomic(directory / "sessions.json", {})
            run._atomic(directory / "worker-state.json", {"loaded_model": "qwen"})
            run._atomic(directory / "launch.json", {"attempt_id": "synthetic-not-study",
                        "controller_pid": os.getpid(), "worker_pid": None, "watchdog_pid": None,
                        "started_utc": stamp(now), "started_mono": time.monotonic() - 0.1})
            args.lock_fd = os.open(directory / "synthetic-lock", os.O_CREAT | os.O_RDWR, 0o600)
            validator = types.SimpleNamespace(validate_approval=lambda *args: None)
            release = types.SimpleNamespace(load_module=lambda *args: validator)
            sample = {"name": "synthetic", "temperature_c": 85 if failure == "thermal_limit" else 40,
                      "memory_mib": 12}
            # Real separate CPU process blocks without calling check(); guardian must kill it.
            command = [sys.executable, "-I", "-c", "import time; time.sleep(60)"]
            with patch.object(run, "_bootstrap", return_value=(release, {})), \
                 patch.object(run, "_pinned_approval", return_value=(approval, b"synthetic")), \
                 patch.object(run, "_command", return_value=command), \
                 patch.object(run, "_gpu", return_value=sample):
                run._watchdog(args)
            receipt = json.loads((directory / "receipt.json").read_bytes())
            self.assertEqual(receipt["status"], "partial")
            self.assertEqual(receipt["operations"]["reason"], failure)
            self.assertEqual(receipt["operations"]["loaded_model"], "qwen")
            self.assertTrue(receipt["operations"]["released"])
            self.assertTrue(receipt["operations"]["cleanup"]["gpu_lock_released"])
            self.assertFalse(receipt["operations"]["cleanup"]["provider_stop_confirmed"])
            self.assertFalse(receipt["operations"]["cleanup"]["billing_stop_confirmed"])
            self.assertEqual(receipt["completed_cells"], 0)
            self.assertEqual(receipt["operations"]["measurements"]["gpu_samples"], 1)
            self.assertGreater(receipt["operations"]["estimated_total_spend"], approval["budget"]["accrued_spend"])
            with self.assertRaises(ProcessLookupError):
                os.kill(receipt["operations"]["worker_pid"], 0)
            self.assertEqual((directory / "receipt.sha256").read_text().strip(),
                             run._sha((directory / "receipt.json").read_bytes()))


if __name__ == "__main__":
    unittest.main()
