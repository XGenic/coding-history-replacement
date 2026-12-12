"""Bounded CPU-only tests: no weights, GPU probes, or network requests."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import datetime as dt
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = _load(ROOT / "run.py", "decision_runner_test")


def _parent_module(name):
    # Only pinned executable sources, never predecessor returns or scores.
    stage = ROOT.parent / "behavioral-generation-v1-release" / "stage"
    frozen_raw = (stage / "freeze.json").read_bytes()
    if hashlib.sha256(frozen_raw).hexdigest() != "ee9c8f0293f49488edb9d854488f763479821b7ef78955e31991b04437c3f174":
        raise AssertionError("test's vetted source freeze changed")
    frozen = json.loads(frozen_raw)
    source = stage / (name + ".py")
    if hashlib.sha256(source.read_bytes()).hexdigest() != frozen["files"][source.name]["sha256"]:
        raise AssertionError("test's vetted executable source changed")
    return _load(source, "decision_test_parent_" + name)


def _when(delta=0):
    return (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=delta)).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _approval(stage, output):
    return {
        "schema": "long-context-decision-approval-v1", "mode": "qualification",
        "approval_id": "synthetic-not-authority", "stage_sha256": "a" * 64,
        "created_utc": _when(-20), "not_before_utc": _when(-10), "expires_utc": _when(60),
        "paths": {"stage": str(stage), "run_dir": str(output),
                  "python": os.path.abspath(sys.executable), "python_realpath": os.path.realpath(sys.executable)},
        "host": {"hostname": os.uname().nodename, "machine_id_sha256": "c" * 64,
                 "gpu_uuid": "GPU-synthetic", "gpu_name": "synthetic CPU fixture"},
        "budget": {"currency": "USD", "all_in_hourly_rate": 1, "accrued_spend": 0,
                   "as_of_utc": _when(-30), "cap": 1},
        "limits": {"kill_utc": _when(120), "provider_deadline_utc": _when(180),
                   "wall_seconds": 30, "max_gpu_temperature_c": 80, "min_free_disk_bytes": 0},
        "supervision": {"operator": "operator", "provider_stop_owner": "provider owner",
                        "accounting_owner": "account owner", "disconnect_safe": True},
        "calibration": None, "custody": {"raw_custodian": "custodian", "blind_assessor": "assessor"},
    }


def _args(stage, output, command="_worker", approval=None):
    return SimpleNamespace(stage=str(stage), run_dir=str(output), command=command,
                           approval=str(approval or output / "approval.json"),
                           expect_stage_sha256="a" * 64, expect_approval_sha256="b" * 64,
                           expect_return_sha256=None, lock_fd=None)


def _evidence(args, approval):
    output = Path(args.run_dir)
    output.mkdir(mode=0o700)
    start, mono = run._utc(), time.monotonic()
    authorization = {"stage_sha256": args.expect_stage_sha256, "approval_sha256": args.expect_approval_sha256,
                     "started_utc": start, "started_mono": mono}
    launch = {"attempt_id": "synthetic-attempt", "controller_pid": os.getppid(),
              "watchdog_pid": None, "worker_pid": None, "started_utc": start, "started_mono": mono}
    for name, raw in (("approval.json", run._json(approval)), ("rows.jsonl", b""), ("attempts.jsonl", b"")):
        run._create(output / name, raw)
    for name, value in (("authorization.json", authorization), ("launch.json", launch),
                        ("sessions.json", {}), ("worker-state.json", {"loaded_model": None}),
                        ("monitor.json", run._empty_monitor())):
        run._atomic(output / name, value)
    return launch


class PrivateFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="decision-runner-test-")
        self.processes = []
        self.cleanup_nested_worker = False
        self.base = Path(self.temporary.name)
        self.stage = self.base / "stage with spaces"
        self.stage.mkdir()
        self.output = self.base / "private output"
        self.args = _args(self.stage, self.output)
        self.approval = _approval(self.stage, self.output)
        self.launch = _evidence(self.args, self.approval)

    def tearDown(self):
        # A regression must not strand even the synthetic sleeping children.
        for child in self.processes:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=2)
        if self.cleanup_nested_worker and (self.output / "launch.json").exists():
            launch = json.loads((self.output / "launch.json").read_bytes())
            for field in ("worker_pid", "watchdog_pid"):
                if type(launch[field]) is int:
                    try:
                        os.killpg(launch[field], signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        self.temporary.cleanup()

    def receipt(self, output=None):
        return json.loads(((output or self.output) / "receipt.json").read_bytes())

    def authority(self):
        return (None, {}, None, self.approval, run._json(self.approval))

    def lock(self):
        fd = os.open(self.base / "gpu.lock", os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd


class ClaimsAndAuthority(PrivateFixture):
    def test_claim_covers_other_run_parents_and_never_signals_prior_run(self):
        ledger = self.base / "ledger"
        ledger.mkdir(mode=0o700)
        first = self.base / "parent one"
        second = self.base / "parent two"
        first.mkdir()
        second.mkdir()
        a1 = _args(self.stage, first / "run", "qualify")
        a2 = _args(self.stage, second / "run", "qualify")
        a2.expect_approval_sha256 = "d" * 64
        p1 = _approval(self.stage, Path(a1.run_dir))
        p2 = _approval(self.stage, Path(a2.run_dir))
        p2["approval_id"] = "another approval"
        with mock.patch.object(run, "_ledger", return_value=ledger), mock.patch.object(run, "_terminate") as kill:
            run._claim(a1, p1, run._json(p1))
            before = (Path(a1.run_dir) / "launch.json").read_bytes()
            with self.assertRaises(FileExistsError):
                run._claim(a2, p2, run._json(p2))
            kill.assert_not_called()
        self.assertEqual((Path(a1.run_dir) / "launch.json").read_bytes(), before)
        self.assertFalse((Path(a1.run_dir) / "receipt.json").exists())
        denied = self.receipt(Path(a2.run_dir))
        self.assertEqual((denied["status"], denied["operations"]["reason"]), ("partial", "claim_failure"))
        self.assertIsNone(denied["operations"]["worker_pid"])
        self.assertFalse(denied["operations"]["cleanup"]["gpu_lock_released"])

    def test_rebuilt_stage_and_fresh_approval_cannot_repeat_frozen_design(self):
        ledger = self.base / "ledger"
        ledger.mkdir(mode=0o700)
        first = _args(self.stage, self.base / "first", "qualify")
        second = _args(self.stage, self.base / "second", "qualify")
        second.expect_stage_sha256, second.expect_approval_sha256 = "d" * 64, "e" * 64
        first_approval = _approval(self.stage, Path(first.run_dir))
        fresh_approval = _approval(self.stage, Path(second.run_dir))
        fresh_approval["approval_id"] = "fresh-rebuilt-package-approval"
        fresh_approval["stage_sha256"] = second.expect_stage_sha256
        with mock.patch.object(run, "_ledger", return_value=ledger):
            run._claim(first, first_approval, run._json(first_approval))
            with self.assertRaises(FileExistsError):
                run._claim(second, fresh_approval, run._json(fresh_approval))
        self.assertEqual(self.receipt(Path(second.run_dir))["operations"]["reason"], "claim_failure")
        design_claim = ledger / ("design-" + run.DESIGN_SHA256 + ".spent")
        self.assertEqual(json.loads(design_claim.read_bytes())["run_dir"], first.run_dir)
        self.assertFalse((ledger / ("stage-" + second.expect_stage_sha256 + ".spent")).exists())

    def test_denied_preflight_does_not_claim_or_probe_gpu(self):
        self.args.command = "qualify"
        self.approval["host"]["hostname"] = "different-approved-host"
        with mock.patch.object(run, "_authority", return_value=self.authority()), \
                mock.patch.object(run, "_claim") as claim, mock.patch.object(run, "_gpu") as gpu:
            with self.assertRaises(ValueError):
                run._launch(self.args)
            claim.assert_not_called()
            gpu.assert_not_called()

    def test_near_expiry_launch_keeps_bound_authority_in_all_internal_commands(self):
        self.approval["expires_utc"] = _when(-1)
        authorization = json.loads((self.output / "authorization.json").read_bytes())
        authorization["started_utc"] = _when(-2)
        authorization["started_mono"] -= 2
        self.approval["limits"]["wall_seconds"] = 3
        self.approval["limits"]["kill_utc"] = _when(1)
        run._atomic(self.output / "authorization.json", authorization)
        ledger = self.base / "bound-ledger"
        ledger.mkdir(mode=0o700)
        for name in run._claim_names(self.args, self.approval):
            run._create(ledger / (name + ".spent"), run._json({
                "run_dir": str(self.output), "claimed_utc": _when(-1.5)}))
        for command in ("_controller", "_watchdog", "_worker"):
            self.args.command = command
            with self.subTest(command=command), mock.patch.object(run, "_authority", return_value=self.authority()), \
                    mock.patch.object(run, "_ledger", return_value=ledger):
                self.assertEqual(run._preflight(self.args, host=False), self.authority())
        self.approval["limits"]["kill_utc"] = _when(-0.5)
        with mock.patch.object(run, "_authority", return_value=self.authority()), \
                mock.patch.object(run, "_ledger", return_value=ledger):
            with self.assertRaisesRegex(ValueError, "deadline"):
                run._preflight(self.args, host=False)

    def test_conflicted_run_cannot_be_revived_with_internal_controller(self):
        ledger = self.base / "ownership-ledger"
        ledger.mkdir(mode=0o700)
        first = _args(self.stage, self.base / "owner", "qualify")
        denied = _args(self.stage, self.base / "conflict", "_controller")
        denied.expect_approval_sha256 = "d" * 64
        approval = _approval(self.stage, Path(denied.run_dir))
        with mock.patch.object(run, "_ledger", return_value=ledger):
            run._claim(first, self.approval, run._json(self.approval))
            with self.assertRaises(FileExistsError):
                run._claim(denied, approval, run._json(approval))
            with mock.patch.object(run, "_authority", return_value=(None, {}, None, approval, b"{}")), \
                    mock.patch.object(run, "_gpu") as gpu:
                with self.assertRaisesRegex(ValueError, "does not own"):
                    run._controller(denied)
                gpu.assert_not_called()
        self.assertFalse((Path(denied.run_dir) / "controller.claim").exists())

    def test_insufficient_full_wall_headroom_refuses_before_any_claim(self):
        args = _args(self.stage, self.base / "too-late", "qualify")
        approval = _approval(self.stage, Path(args.run_dir))
        approval["limits"]["kill_utc"] = _when(5)
        authority = (None, {}, None, approval, run._json(approval))
        with mock.patch.object(run, "_authority", return_value=authority), \
                mock.patch.object(run, "_claim") as claim, mock.patch.object(run, "_gpu") as gpu:
            with self.assertRaisesRegex(ValueError, "headroom"):
                run._launch(args)
            claim.assert_not_called()
            gpu.assert_not_called()
        with mock.patch.object(run, "_ledger") as ledger:
            with self.assertRaisesRegex(ValueError, "headroom"):
                run._claim(args, approval, run._json(approval))
            ledger.assert_not_called()
        self.assertFalse(Path(args.run_dir).exists())

    def test_launch_failure_is_partial_and_cannot_be_retried(self):
        ledger = self.base / "ledger"
        ledger.mkdir(mode=0o700)
        args = _args(self.stage, self.base / "new-run", "qualify")
        approval = _approval(self.stage, Path(args.run_dir))
        authority = (None, {}, None, approval, run._json(approval))
        with mock.patch.object(run, "_preflight", return_value=authority), \
                mock.patch.dict(os.environ, {"TMUX": "synthetic-test"}), \
                mock.patch.object(run.subprocess, "run"), mock.patch.object(run, "_gpu_idle"), \
                mock.patch.object(run, "_ledger", return_value=ledger), mock.patch.object(run, "_subreaper"), \
                mock.patch.object(run.subprocess, "Popen", side_effect=OSError("private error")) as spawn:
            with self.assertRaises(OSError):
                run._launch(args)
            with self.assertRaises(FileExistsError):
                run._launch(args)
            self.assertEqual(spawn.call_count, 1)
        receipt = self.receipt(Path(args.run_dir))
        self.assertEqual(receipt["operations"]["reason"], "launch_failure")
        self.assertEqual(receipt["completed_cells"], 0)
        self.assertIsNone(receipt["operations"]["watchdog_pid"])
        self.assertTrue(receipt["operations"]["released"])
        self.assertFalse(receipt["operations"]["cleanup"]["gpu_lock_released"])
        self.assertEqual(stat.S_IMODE(Path(args.run_dir).stat().st_mode), 0o700)
        for path in Path(args.run_dir).iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_authority_rejects_wrong_stage_path_before_gpu_access(self):
        approval = copy.deepcopy(self.approval)
        approval["paths"]["stage"] = str(self.base / "foreign stage")
        validator = SimpleNamespace(validate_approval=lambda *args: None)
        release = SimpleNamespace(load_module=lambda stage, name, freeze: validator)
        with mock.patch.object(run, "_bootstrap", return_value=(release, {})), \
                mock.patch.object(run, "_pinned_approval", return_value=(approval, b"{}")), \
                mock.patch.object(run, "_gpu") as gpu:
            with self.assertRaises(ValueError):
                run._preflight(self.args, host=True)
            gpu.assert_not_called()

    def test_commands_preserve_paths_with_spaces_and_no_model_knobs(self):
        argv = run._command(self.args, "_worker")
        self.assertEqual(argv[3], str(self.stage / "run.py"))
        self.assertEqual(argv[argv.index("--run-dir") + 1], str(self.output))
        self.assertNotIn("--mode", argv)
        with self.assertRaisesRegex(ValueError, "invalid runner arguments"):
            run.main(["qualify", "--stage", str(self.stage), "--run-dir", str(self.output),
                      "--expect-stage-sha256", "a" * 64, "--expect-approval-sha256", "b" * 64,
                      "--approval", "approval.json", "--model", "DO-NOT-ECHO"])


class LauncherCustody(PrivateFixture):
    def launch_case(self, kind):
        # Run the outer subreaper in its own process, never in unittest itself.
        self.output = self.base / "custodied-run"
        args = _args(self.stage, self.output, "qualify")
        approval = _approval(self.stage, self.output)
        ledger, lock_path = self.base / "custody-ledger", self.base / "custody-gpu.lock"
        ledger.mkdir(mode=0o700)
        loader = ("import importlib.util,sys,os,json,subprocess,signal,time; "
                  f"s=importlib.util.spec_from_file_location('r',{str(ROOT / 'run.py')!r}); "
                  "r=importlib.util.module_from_spec(s); s.loader.exec_module(r); ")
        if kind == "stage-recheck":
            (self.stage / "freeze.json").write_bytes(b"{}")
            controller = loader + (
                "from types import SimpleNamespace; "
                f"a=SimpleNamespace(**{dict(vars(args), command='_controller')!r}); r._controller(a)")
        elif kind == "active-watchdog":
            self.cleanup_nested_worker = True
            ready = self.base / "guardian-ready"
            guardian = loader + (
                f"r._gpu_lock_path=lambda approval:r.Path({str(lock_path)!r}); fd=r._lock_gpu({{}}); "
                "w=subprocess.Popen([sys.executable,'-I','-B','-c','import time; time.sleep(60)'],start_new_session=True); "
                f"p=r.Path({str(self.output / 'launch.json')!r}); l=r._loads(r._read(p)); "
                "l.update(controller_pid=os.getppid(),watchdog_pid=os.getpid(),worker_pid=w.pid); r._atomic(p,l); "
                f"r._create(r.Path({str(ready)!r}),b'ready'); time.sleep(60)")
            controller = loader + (
                f"\ng=subprocess.Popen([sys.executable,'-I','-B','-c',{guardian!r}],start_new_session=True)\n"
                "until=time.monotonic()+3\n"
                f"while not r.Path({str(ready)!r}).exists():\n"
                "    if time.monotonic() >= until: raise RuntimeError('synthetic guardian startup failed')\n"
                "    time.sleep(0.01)\n"
                "os.kill(os.getpid(),signal.SIGKILL)\n")
        else:
            controller = "import os,signal; os.kill(os.getpid(),signal.SIGKILL)"
        wrapper = loader + (
            "from types import SimpleNamespace; "
            f"a=SimpleNamespace(**{vars(args)!r}); p={approval!r}; "
            "r._preflight=lambda *a,**k:(None,{},None,p,r._json(p)); "
            "os.environ['TMUX']='synthetic-custody-test'; r.subprocess.run=lambda *a,**k:None; "
            "r._gpu_idle=lambda value:None; "
            f"r._ledger=lambda:r.Path({str(ledger)!r}); "
            f"r._gpu_lock_path=lambda approval:r.Path({str(lock_path)!r}); "
            f"r._command=lambda *a:[sys.executable,'-I','-B','-c',{controller!r}]; "
            "sys.exit(0 if r._launch(a)==1 else 9)")
        result = subprocess.run([sys.executable, "-I", "-B", "-c", wrapper],
                                capture_output=True, timeout=8)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        messages = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([message["state"] for message in messages],
                         ["supervising-not-completed", "terminal-receipt-sealed"])
        self.assertEqual(messages[-1]["status"], "partial")
        self.assertEqual(result.stderr, b"")
        receipt = self.receipt()
        self.assertEqual(receipt["status"], "partial")
        self.assertEqual(receipt["operations"]["reason"], "controller_lost")
        self.assertEqual(receipt["operations"]["controller_pid"], messages[0]["controller_pid"])
        self.assertTrue(receipt["operations"]["released"])
        self.assertTrue(receipt["operations"]["cleanup"]["gpu_lock_released"])
        self.assertEqual((receipt["attempted_cells"], receipt["completed_cells"]), (0, 0))
        self.assertEqual(receipt["sessions"], {})
        self.assertTrue((ledger / ("design-" + run.DESIGN_SHA256 + ".spent")).exists())
        for path in self.output.iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        return receipt

    def test_immediate_pre_watchdog_controller_sigkill_seals_partial(self):
        receipt = self.launch_case("sigkill")
        self.assertIsNone(receipt["operations"]["watchdog_pid"])
        self.assertIsNone(receipt["operations"]["worker_pid"])
        self.assertFalse((self.output / "controller.claim").exists())
        exit_record = json.loads((self.output / "controller-exit.json").read_bytes())
        self.assertEqual(exit_record["returncode"], -signal.SIGKILL)

    def test_controller_stage_recheck_failure_still_seals_private_partial(self):
        receipt = self.launch_case("stage-recheck")
        self.assertIsNone(receipt["operations"]["worker_pid"])
        self.assertIn(b"stage pin mismatch", (self.output / "controller.log").read_bytes())

    def test_controller_death_reaps_active_guardian_and_grandchild_before_export(self):
        receipt = self.launch_case("active-watchdog")
        for field in ("watchdog_pid", "worker_pid"):
            pid = receipt["operations"][field]
            self.assertGreater(pid, 0)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        self.assertTrue((self.output / "launcher-custody.json").exists())


class JournalsAndTerminalRecords(PrivateFixture):
    def test_interrupted_row_tail_is_preserved_and_committed(self):
        run._append(self.output / "attempts.jsonl", {"started": "synthetic"})
        tail = b'{"private-suffix":"unterminated'
        with open(self.output / "rows.jsonl", "ab") as stream:
            stream.write(tail)
        run._finalize(self.args, self.approval, self.launch, run._empty_monitor(),
                      released=True, lock_released=False, reason="worker_failure")
        receipt = self.receipt()
        self.assertEqual((receipt["completed_cells"], receipt["attempted_cells"]), (0, 1))
        self.assertEqual((self.output / "interrupted-row.bin").read_bytes(), tail)
        self.assertEqual(receipt["interrupted_sha256"], {"interrupted-row.bin": run._sha(tail)})
        self.assertEqual(receipt["rows_sha256"], run._sha(b""))
        self.assertEqual(receipt["attempts_sha256"], run._file_sha(self.output / "attempts.jsonl"))
        before = (self.output / "receipt.json").read_bytes()
        run._finalize(self.args, self.approval, self.launch, run._empty_monitor(),
                      released=True, lock_released=True, reason="completed")
        self.assertEqual((self.output / "receipt.json").read_bytes(), before)

    def test_interrupted_attempt_does_not_invent_an_attempt(self):
        tail = b'{"started_utc":"not-yet-durable"}'
        with open(self.output / "attempts.jsonl", "ab") as stream:
            stream.write(tail)
        run._finalize(self.args, self.approval, self.launch, run._empty_monitor(),
                      released=True, lock_released=False, reason="worker_failure")
        receipt = self.receipt()
        self.assertEqual((receipt["attempted_cells"], receipt["completed_cells"]), (0, 0))
        self.assertEqual(receipt["interrupted_sha256"], {"interrupted-attempt.bin": run._sha(tail)})
        self.assertEqual((self.output / "interrupted-attempt.bin").read_bytes(), tail)

    def test_eighty_rows_on_worker_failure_remain_partial(self):
        for index in range(80):
            run._append(self.output / "attempts.jsonl", {"index": index})
            run._append(self.output / "rows.jsonl", {"index": index})
        run._atomic(self.output / "sessions.json", {"ministral": {"identity": {}, "calibration": {}}})
        run._finalize(self.args, self.approval, self.launch, run._empty_monitor(),
                      released=True, lock_released=True, reason="worker_failure")
        receipt = self.receipt()
        self.assertEqual(receipt["completed_cells"], 80)
        self.assertEqual(receipt["status"], "partial")
        self.assertEqual(receipt["operations"]["reason"], "worker_failure")

    def test_no_worker_success_does_not_fabricate_pids_or_monitoring(self):
        run._finalize(self.args, self.approval, self.launch, run._empty_monitor(),
                      released=True, lock_released=False, reason="controller_failure")
        receipt = self.receipt()
        self.assertIsNone(receipt["operations"]["watchdog_pid"])
        self.assertIsNone(receipt["operations"]["worker_pid"])
        self.assertEqual(receipt["operations"]["measurements"], {
            "peak_gpu_memory_mib": None, "peak_gpu_temperature_c": None, "gpu_samples": 0})
        self.assertFalse(receipt["operations"]["cleanup"]["gpu_lock_released"])
        self.assertEqual(receipt["sessions"], {})
        self.assertEqual((self.output / "receipt.sha256").read_text().strip(),
                         run._file_sha(self.output / "receipt.json"))


class Supervision(PrivateFixture):
    def watchdog(self, *, controller_lost=False, gpu_failure=False, denied=False):
        self.args.command = "_watchdog"
        self.args.lock_fd = self.lock()
        sample = {"uuid": "GPU-synthetic", "name": "synthetic CPU fixture", "temperature_c": 30,
                  "memory_mib": 1, "total_memory_mib": 2}
        preflight = mock.Mock(side_effect=ValueError("denied")) if denied else mock.Mock(return_value=self.authority())
        gpu = mock.Mock(side_effect=ValueError("probe failed")) if gpu_failure else mock.Mock(return_value=sample)
        alive = mock.Mock(side_effect=[True, False]) if controller_lost else run._alive
        actual_popen = subprocess.Popen
        def spawn(*args, **kwargs):
            child = actual_popen(*args, **kwargs)
            self.processes.append(child)
            return child
        command = [sys.executable, "-I", "-B", "-c", "import time; time.sleep(60)"]
        with mock.patch.object(run, "_authority", return_value=self.authority()), \
                mock.patch.object(run, "_preflight", preflight), mock.patch.object(run, "_gpu", gpu), \
                mock.patch.object(run, "_command", return_value=command), mock.patch.object(run, "_alive", alive), \
                mock.patch.object(run, "_gpu_lock_path", return_value=self.base / "gpu.lock"), \
                mock.patch.object(run.subprocess, "Popen", side_effect=spawn):
            result = run._watchdog(self.args)
        receipt = self.receipt()
        pid = receipt["operations"]["worker_pid"]
        if pid is not None:
            with self.assertRaises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
        self.assertTrue(receipt["operations"]["cleanup"]["worker_reaped"])
        self.assertTrue(receipt["operations"]["cleanup"]["gpu_lock_released"])
        self.assertEqual(receipt["status"], "partial")
        return result, receipt

    def test_stop_kills_and_reaps_actual_sleeping_worker(self):
        run._create(self.output / "STOP", b"")
        result, receipt = self.watchdog()
        self.assertEqual(result, 1)
        self.assertEqual(receipt["operations"]["reason"], "operator_stop")
        self.assertGreater(receipt["operations"]["worker_pid"], 0)

    def test_kernel_deadline_kills_actual_worker_without_gpu(self):
        self.approval["limits"]["wall_seconds"] = 0.08
        before = time.monotonic()
        result, receipt = self.watchdog()
        self.assertEqual(result, 1)
        self.assertEqual(receipt["operations"]["reason"], "deadline")
        self.assertLess(time.monotonic() - before, 3)

    def test_controller_loss_is_terminal_and_reaped(self):
        _, receipt = self.watchdog(controller_lost=True)
        self.assertEqual(receipt["operations"]["reason"], "controller_lost")

    def test_disk_reserve_failure_kills_and_reaps_worker(self):
        with mock.patch.object(run.os, "statvfs", return_value=SimpleNamespace(f_bavail=0, f_frsize=1)):
            self.approval["limits"]["min_free_disk_bytes"] = 1
            _, receipt = self.watchdog()
        self.assertEqual(receipt["operations"]["reason"], "disk_reserve")

    def test_monitor_failure_is_terminal_and_reaped(self):
        _, receipt = self.watchdog(gpu_failure=True)
        self.assertEqual(receipt["operations"]["reason"], "monitor_failure")
        self.assertEqual(receipt["operations"]["measurements"]["gpu_samples"], 0)

    def test_denied_watchdog_never_spawns_worker(self):
        with mock.patch.object(run.subprocess, "Popen") as spawn:
            _, receipt = self.watchdog(denied=True)
            spawn.assert_not_called()
        self.assertIsNone(receipt["operations"]["worker_pid"])
        self.assertEqual(receipt["operations"]["reason"], "watchdog_failure")

    def test_unreaped_worker_is_not_reported_as_successful_cleanup(self):
        self.args.command, self.args.lock_fd = "_watchdog", self.lock()
        run._create(self.output / "STOP", b"")
        process = mock.Mock(pid=900000001)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("synthetic", 12), 0]
        sample = {"name": "synthetic CPU fixture", "temperature_c": 30, "memory_mib": 1}
        with mock.patch.object(run, "_authority", return_value=self.authority()), \
                mock.patch.object(run, "_preflight", return_value=self.authority()), \
                mock.patch.object(run.subprocess, "Popen", return_value=process), \
                mock.patch.object(run, "_gpu", return_value=sample), mock.patch.object(run, "_terminate"), \
                mock.patch.object(run, "_gpu_lock_path", return_value=self.base / "gpu.lock"):
            run._watchdog(self.args)
        receipt = self.receipt()
        self.assertFalse(receipt["operations"]["released"])
        self.assertFalse(receipt["operations"]["cleanup"]["worker_reaped"])
        self.assertFalse(receipt["operations"]["cleanup"]["gpu_lock_released"])
        self.assertEqual(process.wait.call_count, 2)

    def test_subreaper_recovers_real_worker_when_watchdog_exits(self):
        self.cleanup_nested_worker = True
        # Separate process: do not turn the unittest process into a subreaper.
        loader = ("import importlib.util,sys,os,json,subprocess,fcntl; "
                  f"s=importlib.util.spec_from_file_location('r',{str(ROOT / 'run.py')!r}); "
                  "r=importlib.util.module_from_spec(s); s.loader.exec_module(r); ")
        guardian = loader + (
            "w=subprocess.Popen([sys.executable,'-I','-B','-c','import time; time.sleep(60)'],start_new_session=True); "
            f"p=r.Path({str(self.output / 'launch.json')!r}); l=r._loads(r._read(p)); "
            "l.update(watchdog_pid=os.getpid(),worker_pid=w.pid); r._atomic(p,l); os._exit(7)")
        args_dict = vars(self.args).copy()
        args_dict["command"] = "_controller"
        wrapper = loader + (
            "from types import SimpleNamespace; os.setsid(); "
            f"a=SimpleNamespace(**{args_dict!r}); p={self.approval!r}; "
            "r._authority=lambda a:(None,{},None,p,b'{}'); r._preflight=lambda *a,**k:None; r._claims_owned=lambda *a:None; "
            "r._gpu_idle=lambda value:None; "
            f"fd=os.open({str(self.base / 'controller-gpu.lock')!r},os.O_RDWR|os.O_CREAT,0o600); "
            "fcntl.flock(fd,fcntl.LOCK_EX); r._lock_gpu=lambda approval:fd; "
            f"r._command=lambda *a:[sys.executable,'-I','-B','-c',{guardian!r}]; "
            "sys.exit(0 if r._controller(a)==1 else 3)")
        result = subprocess.run([sys.executable, "-I", "-B", "-c", wrapper],
                                capture_output=True, timeout=6)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        receipt = self.receipt()
        self.assertEqual(receipt["operations"]["reason"], "watchdog_lost")
        self.assertTrue(receipt["operations"]["released"])
        self.assertTrue(receipt["operations"]["cleanup"]["gpu_lock_released"])
        self.assertIsNotNone(receipt["operations"]["worker_pid"])
        with self.assertRaises(ProcessLookupError):
            os.kill(receipt["operations"]["worker_pid"], 0)

    def test_stale_heartbeat_blocks_worker(self):
        self.launch.update(worker_pid=os.getpid(), watchdog_pid=os.getppid(), controller_pid=os.getppid())
        run._atomic(self.output / "launch.json", self.launch)
        monitor = run._empty_monitor()
        monitor.update(sampled_epoch=time.time() - 10, sampled_mono=time.monotonic() - 10)
        run._atomic(self.output / "monitor.json", monitor)
        with self.assertRaisesRegex(RuntimeError, "heartbeat stale"):
            run._check(self.args, self.approval)

    def test_unrelated_descriptor_cannot_stand_in_for_inherited_gpu_lock(self):
        expected = self.base / "expected.lock"
        expected.touch(mode=0o600)
        fd = self.lock()
        try:
            with mock.patch.object(run, "_gpu_lock_path", return_value=expected):
                with self.assertRaisesRegex(ValueError, "did not inherit"):
                    run._inherited_lock(fd, self.approval)
        finally:
            os.close(fd)

    def test_time_cost_thermal_and_clock_limits_are_independent(self):
        start, mono = time.time(), time.monotonic()
        quiet = {"temperature_c": 30}
        self.assertEqual(run._stop_reason(self.approval, start, mono, quiet,
                                         now=start - 1, mono=mono), "clock_regression")
        self.assertEqual(run._stop_reason(self.approval, start, mono, quiet,
                                         now=start + 1, mono=mono + 31), "deadline")
        self.assertEqual(run._stop_reason(self.approval, start, mono, {"temperature_c": 80},
                                         now=start + 1, mono=mono + 1), "thermal_limit")
        self.approval["budget"]["cap"] = 0.00001
        self.assertEqual(run._stop_reason(self.approval, start, mono, quiet,
                                         now=start + 1, mono=mono + 1), "budget_cap")


class Tokenizer:
    all_special_ids = [0]
    pieces = ("</s>", "A", "B", "n")

    def encode(self, text, **kwargs):
        return [{"A": 1, "B": 2}.get(text, 3)]

    def convert_ids_to_tokens(self, token):
        return self.pieces[token]

    def convert_tokens_to_ids(self, piece):
        return self.pieces.index(piece)

    def decode(self, tokens, **kwargs):
        return "".join(self.pieces[token] for token in tokens)


class WorkerSampling(PrivateFixture):
    @classmethod
    def setUpClass(cls):
        cls.engine_source = _parent_module("engine")
        cls.core = _parent_module("validator")

    def setup_worker(self, *, fail_draw=None, bad_qa=False):
        np = self.engine_source.np
        events = []
        token = Tokenizer()
        model = {"vocab_size": 4, "stop_ids": [0], "label_ids": {"A": 1, "B": 2},
                 "max_position_embeddings": 14000}
        policy = {"models": {"ministral": model}}
        trials = []
        for index in range(80):
            ids = [3] * (13674 if index == 0 else 1)
            cell = dict(zip(run.FIELDS, (str(1000 + index), "s01", "free", "native_full", "cur_first", "AB")))
            cell.update(seed=0, n_tokens=len(ids), prompt_sha256=run._sha(b"synthetic input"),
                        token_ids_sha256=run._sha(run._json(ids)))
            material = "|".join(("long-context-decision-v1", "ministral", *(cell[field] for field in run.FIELDS), "0"))
            cell["seed"] = int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big") & 0x7fffffffffffffff
            trials.append((cell, ids))
        owner = self

        class Backend:
            identity = {"device": {"uuid": "GPU-synthetic", "name": "synthetic CPU fixture"}}
            calls = 0
            closed_states = 0
            durable_attempts = 0

            def begin(self, ids):
                owner.assertIn("qa-validated", events)
                self.calls += 1
                # This records actual fsync completion, not just an append call.
                owner.assertEqual(self.durable_attempts, self.calls)
                if self.calls == fail_draw:
                    raise ValueError("PRIVATE-SAMPLER-FAILURE")
                backend = self
                class State:
                    def logprobs(self):
                        return np.log(np.full(4, 0.25, dtype=np.float32))
                    def advance(self, token):
                        pass
                    def close(self):
                        backend.closed_states += 1
                return State()

            def assert_verified(self):
                events.append("identity-held")

        backend = Backend()

        @contextmanager
        def model_session(evaluator, actual_policy):
            self.assertEqual(evaluator, "ministral")
            self.assertIs(actual_policy, policy)
            events.append("open-model")
            try:
                yield backend
            finally:
                events.append("close-model")

        def calibrate(evaluator, actual_tokenizer, actual_backend, actual_model, max_prompt, *, check):
            self.assertIs(actual_tokenizer, token)
            self.assertIs(actual_backend, backend)
            self.assertEqual(max_prompt, 13674)
            events.append("qa")
            if bad_qa:
                raise ValueError("PRIVATE-QA-FAILURE")
            check()
            return {"synthetic-qa": True}

        def validate_calibration(*args):
            events.append("qa-validated")

        engine = SimpleNamespace(**{name: getattr(self.engine_source, name) for name in
                                 ("_require_numpy", "_policy", "_prompt_ids", "_completion", "MAX_NEW_TOKENS")})
        engine.calibrate, engine.validate_calibration = calibrate, validate_calibration
        engine.generate = mock.Mock(side_effect=AssertionError("old seed namespace must never be used"))
        runtime = SimpleNamespace(tokenizer_for=lambda *args: token, model_session=model_session,
                                  validate_identity=lambda *args: events.append("validate-identity"))
        release = SimpleNamespace(load_module=lambda stage, name, freeze: {"runtime": runtime, "engine": engine}[name],
                                  verify_runtime=lambda *args: policy,
                                  verified_trials=lambda *args: iter(trials))
        authority = (release, {}, self.core, self.approval, run._json(self.approval))
        return authority, trials, backend, events, engine

    def invoke_worker(self, authority, backend):
        actual_fsync = os.fsync
        def fsync(fd):
            actual_fsync(fd)
            if os.readlink("/proc/self/fd/" + str(fd)) == str(self.output / "attempts.jsonl"):
                backend.durable_attempts = len((self.output / "attempts.jsonl").read_bytes().splitlines())
        with mock.patch.object(run, "_preflight", return_value=authority), \
                mock.patch.object(run, "_check"), mock.patch.object(run.os, "fsync", side_effect=fsync):
            return run._worker(self.args)

    def test_actual_frozen_sampler_uses_new_seeds_and_durable_attempts(self):
        authority, trials, backend, events, engine = self.setup_worker()
        self.assertEqual(self.invoke_worker(authority, backend), 0)
        rows = [json.loads(raw) for raw in (self.output / "rows.jsonl").read_bytes().splitlines()]
        attempts = [json.loads(raw) for raw in (self.output / "attempts.jsonl").read_bytes().splitlines()]
        self.assertEqual([tuple(row[field] for field in run.FIELDS) for row in rows],
                         [tuple(cell[field] for field in run.FIELDS) for cell, _ in trials])
        self.assertEqual(len(attempts), 80)
        session = json.loads((self.output / "sessions.json").read_bytes())["ministral"]
        for row, (cell, _) in zip(rows, trials):
            uniform = float(self.engine_source.np.random.Generator(self.engine_source.np.random.PCG64(cell["seed"])).random())
            expected_first = self.engine_source._inverse_cdf(
                self.engine_source.np.log(self.engine_source.np.full(4, 0.25, dtype=self.engine_source.np.float32)), uniform)
            self.assertEqual(row["token_ids"][0], expected_first)
            self.assertEqual(row["seed"], cell["seed"])
            self.assertEqual(row["session_sha256"], run._sha(run._json(session)))
            self.assertNotIn("Final answer:", row["text"])
        engine.generate.assert_not_called()
        self.assertEqual(backend.calls, backend.closed_states)
        self.assertEqual(events[-1], "close-model")
        self.assertEqual(json.loads((self.output / "worker-state.json").read_bytes()), {"loaded_model": None})

    def test_sampler_failure_has_one_trailing_attempt_and_no_retry(self):
        authority, trials, backend, events, engine = self.setup_worker(fail_draw=2)
        with self.assertRaisesRegex(ValueError, "PRIVATE-SAMPLER-FAILURE"):
            self.invoke_worker(authority, backend)
        self.assertEqual(backend.calls, 2)
        self.assertEqual(len((self.output / "rows.jsonl").read_bytes().splitlines()), 1)
        self.assertEqual(len((self.output / "attempts.jsonl").read_bytes().splitlines()), 2)
        self.assertEqual(events[-1], "close-model")
        evidence = json.loads((self.output / "worker-failure.json").read_bytes())
        self.assertIn("PRIVATE-SAMPLER-FAILURE", evidence["message"])
        self.assertEqual(stat.S_IMODE((self.output / "worker-failure.json").stat().st_mode), 0o600)
        with self.assertRaises(FileExistsError):
            self.invoke_worker(authority, backend)
        self.assertEqual(backend.calls, 2)

    def test_interrupted_model_loading_retains_potentially_loaded_model(self):
        authority, _, backend, events, _ = self.setup_worker()
        runtime = authority[0].load_module(self.stage, "runtime", {})
        @contextmanager
        def failed_loading(*args):
            raise RuntimeError("PRIVATE-LOADING-FAILURE")
            yield
        runtime.model_session = failed_loading
        with self.assertRaisesRegex(RuntimeError, "PRIVATE-LOADING-FAILURE"):
            self.invoke_worker(authority, backend)
        self.assertEqual(json.loads((self.output / "worker-state.json").read_bytes()),
                         {"loaded_model": "ministral"})
        self.assertEqual(backend.calls, 0)
        self.assertEqual((self.output / "attempts.jsonl").read_bytes(), b"")

    def test_failed_same_session_qa_prevents_all_real_draws(self):
        authority, _, backend, events, _ = self.setup_worker(bad_qa=True)
        with self.assertRaisesRegex(ValueError, "PRIVATE-QA-FAILURE"):
            self.invoke_worker(authority, backend)
        self.assertEqual(backend.calls, 0)
        self.assertEqual((self.output / "attempts.jsonl").read_bytes(), b"")
        self.assertEqual(json.loads((self.output / "sessions.json").read_bytes()), {})
        self.assertEqual(events[-1], "close-model")

    def test_last_bad_trial_is_denied_before_opening_weights(self):
        authority, trials, backend, events, _ = self.setup_worker()
        trials[-1][0]["seed"] ^= 1
        with self.assertRaisesRegex(ValueError, "seed mismatch"):
            self.invoke_worker(authority, backend)
        self.assertNotIn("open-model", events)
        self.assertEqual(backend.calls, 0)
        self.assertEqual((self.output / "attempts.jsonl").read_bytes(), b"")

    def test_wrong_token_commitment_is_denied_before_opening_weights(self):
        authority, trials, backend, events, _ = self.setup_worker()
        trials[-1][0]["token_ids_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "trial IDs mismatch"):
            self.invoke_worker(authority, backend)
        self.assertNotIn("open-model", events)
        self.assertEqual(backend.calls, 0)

    def test_changed_device_after_qa_prevents_first_draw(self):
        authority, _, backend, events, engine = self.setup_worker()
        original = engine.validate_calibration
        def change_device(*args):
            original(*args)
            backend.identity = {"device": {"uuid": "GPU-foreign", "name": "synthetic CPU fixture"}}
        engine.validate_calibration = change_device
        with self.assertRaises(ValueError):
            self.invoke_worker(authority, backend)
        self.assertEqual(backend.calls, 0)
        self.assertEqual((self.output / "attempts.jsonl").read_bytes(), b"")


class StageAndPublicOutput(PrivateFixture):
    def test_modified_release_is_rejected_before_execution(self):
        source = b"raise AssertionError('UNTRUSTED RELEASE EXECUTED')\n"
        (self.stage / "release.py").write_bytes(source)
        frozen = {"files": {"release.py": {"sha256": "0" * 64}}}
        raw = run._json(frozen)
        (self.stage / "freeze.json").write_bytes(raw)
        with mock.patch.object(run.sys, "flags", SimpleNamespace(isolated=1)), \
                mock.patch.object(run.sys, "dont_write_bytecode", True):
            with self.assertRaisesRegex(ValueError, "release source pin mismatch"):
                run._bootstrap(self.stage, run._sha(raw))

    def test_symlinked_stage_is_denied(self):
        alias = self.base / "stage alias"
        alias.symlink_to(self.stage, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            run._safe(alias)

    def test_verify_prints_only_safe_validator_result(self):
        safe = {"status": "incomplete", "completed_cells": 0, "qualification_passed": False}
        validator = SimpleNamespace(validate_return=mock.Mock(return_value=safe))
        release = SimpleNamespace(load_module=lambda *args: validator)
        stdout = io.StringIO()
        with mock.patch.object(run, "_bootstrap", return_value=(release, {})), \
                mock.patch.object(run, "_gpu", side_effect=AssertionError("CPU verify probed GPU")), \
                mock.patch("sys.stdout", stdout):
            result = run.main(["verify", "--stage", str(self.stage), "--run-dir", str(self.output),
                               "--expect-stage-sha256", "a" * 64, "--expect-approval-sha256", "b" * 64,
                               "--expect-return-sha256", "c" * 64])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(stdout.getvalue()), safe)

    def test_cli_failures_do_not_echo_private_paths_or_arguments(self):
        secret = "PRIVATE-RAW-TOKEN-DO-NOT-ECHO"
        cases = (["verify", "--stage", secret, "--run-dir", secret,
                  "--expect-stage-sha256", "a" * 64, "--expect-approval-sha256", "b" * 64,
                  "--expect-return-sha256", "c" * 64],
                 ["verify", "--unknown", secret])
        for argv in cases:
            with self.subTest(argv=argv):
                result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "run.py"), *argv],
                                        capture_output=True, timeout=3)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, b"")
                self.assertNotIn(secret.encode(), result.stderr)
                self.assertEqual(result.stderr, b"qualification runner failed; retain private evidence\n")


if __name__ == "__main__":
    unittest.main()
