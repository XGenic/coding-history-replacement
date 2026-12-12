"""Synthetic-only launcher contracts and real detached Linux/tmux process tests.

No study input, model, GPU, network, paid host, sandbox, or provider action runs.
The real dispatch/warden/cleanup/export code executes against a temporary mirror;
only the job's server/generation implementation is a harmless child fixture.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

STAGE = Path(__file__).resolve().parent
SOURCE = (STAGE / "launch.sh").read_text()
PRIMITIVES = SOURCE.split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON\n", 1)[0]
PIN = "a" * 64


def load_launcher(name="synthetic_b_launcher"):
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    exec(compile(PRIMITIVES, str(STAGE / "launch.sh"), "exec"), module.__dict__)
    return module


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def approval(now, pin=PIN, model="qwen"):
    return {
        "schema": "replication-final-code-b-v1-approval-v1", "run_id": "replication-final-code-b-v1",
        "model": model, "stage_sha256": pin, "authorized": True,
        "operator": "synthetic operator", "lifecycle_owner": "synthetic billing owner",
        "billing_anchor_authority": "synthetic authoritative invoice fixture",
        "billing_anchor_utc": stamp(now - 3600), "accrued_usd": "2.00", "all_in_budget_usd": "20.00",
        "gpu_usd_per_hour": "1.41", "volume_usd_per_hour": "0.09", "other_usd_per_hour": "0",
        "fixed_remaining_usd": "0.25", "shutdown_reserve_usd": "0.50", "shutdown_headroom_seconds": 600,
        "job_deadline_utc": stamp(now + 3600), "provider_stop_deadline_utc": stamp(now + 4200),
        "controller_verified_predecessor": model == "ministral",
        "predecessor_export_manifest_sha256": "b" * 64 if model == "ministral" else None,
    }


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.launcher = load_launcher()
        self.now = 1_800_000_000
        self.value = approval(self.now)

    def test_elapsed_dollars_and_stop_headroom_count_toward_total(self):
        result = self.launcher.approve(self.value, "qwen", PIN, self.now)
        self.assertEqual(Decimal(result["projected_all_in_usd"]), Decimal("6.00"))
        self.assertEqual(result["deadline_utc_epoch"], self.now + 3600)
        # A cap that covers a fresh hour but not already running/idle time fails.
        self.value["all_in_budget_usd"] = "4.50"
        with self.assertRaisesRegex(ValueError, "All-in budget"):
            self.launcher.approve(self.value, "qwen", PIN, self.now)

    def test_whole_job_is_at_most_four_hours_and_does_not_reset_after_startup(self):
        self.value["all_in_budget_usd"] = "40"
        self.value["job_deadline_utc"] = stamp(self.now + 8 * 3600)
        self.value["provider_stop_deadline_utc"] = stamp(self.now + 8 * 3600 + 600)
        result = self.launcher.approve(self.value, "qwen", PIN, self.now)
        self.assertEqual(result["deadline_utc_epoch"], self.now + 14400)
        reservation = {"deadline_utc_epoch": self.now + 120, "deadline_monotonic": 1020}
        with patch.object(self.launcher.time, "time", return_value=self.now + 100), \
                patch.object(self.launcher.time, "monotonic", return_value=1000):
            self.assertEqual(self.launcher.remaining(reservation, final=True), 20)
            with self.assertRaises(self.launcher.Interrupted):
                self.launcher.deadline(reservation)
        # A forward wall-clock jump also stops, even with monotonic time left.
        with patch.object(self.launcher.time, "time", return_value=self.now + 121), \
                patch.object(self.launcher.time, "monotonic", return_value=900):
            with self.assertRaises(self.launcher.Interrupted):
                self.launcher.deadline(reservation, final=True)

    def test_missing_wrong_stage_or_implicit_approval_is_rejected(self):
        for mutation in ({"authorized": False}, {"authorized": 1}, {"stage_sha256": "b" * 64},
                         {"model": "ministral"}, {"lifecycle_owner": ""}, {"extra": True}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.launcher.approve(self.value | mutation, "qwen", PIN, self.now)
        missing = dict(self.value)
        del missing["billing_anchor_authority"]
        with self.assertRaises(ValueError):
            self.launcher.approve(missing, "qwen", PIN, self.now)
        with self.assertRaisesRegex(ValueError, "approval"):
            self.launcher.parse_args(["/fixture/stage/launch.sh", "--launch", "qwen",
                                      "--expect-stage-sha256", PIN])
        args = self.launcher.parse_args(["/fixture/stage/launch.sh", "--launch", "qwen",
                                        "--expect-stage-sha256", PIN, "--approval", "/fixture/approval.json"])
        self.assertEqual((args.action, args.model), ("--launch", "qwen"))

    def test_invalid_rates_elapsed_anchor_and_absolute_deadlines_fail(self):
        changes = ({"gpu_usd_per_hour": "1.40"}, {"volume_usd_per_hour": "0"},
                   {"all_in_budget_usd": "NaN"}, {"accrued_usd": 0},
                   {"billing_anchor_utc": stamp(self.now + 1)},
                   {"job_deadline_utc": stamp(self.now + 59)},
                   {"job_deadline_utc": "2099-01-01T00:00:00+00:00"},
                   {"provider_stop_deadline_utc": stamp(self.now + 3650)},
                   {"shutdown_headroom_seconds": 599}, {"shutdown_reserve_usd": "0"})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.launcher.approve(self.value | change, "qwen", PIN, self.now)

    def test_ministral_needs_separate_controller_verified_predecessor_approval(self):
        for change in ({"controller_verified_predecessor": False},
                       {"predecessor_export_manifest_sha256": None},
                       {"predecessor_export_manifest_sha256": "host supplied"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.launcher.approve(approval(self.now, model="ministral") | change,
                                      "ministral", PIN, self.now)

    def test_check_has_no_host_or_output_side_effects(self):
        argv = ["python", "/synthetic/experiment/replication-final-code-b-v1/launch.sh", "--check", "qwen",
                "--expect-stage-sha256", PIN]
        with patch.object(self.launcher.sys, "argv", argv), \
                patch.object(self.launcher, "authenticate", return_value=(None, {})) as authenticate, \
                patch.object(self.launcher.subprocess, "run") as run, \
                patch.object(self.launcher, "host_paths", side_effect=AssertionError("host probe")), \
                patch.object(self.launcher, "write_json", side_effect=AssertionError("write")), \
                patch.object(self.launcher, "assert_free_port", side_effect=AssertionError("port probe")), \
                patch.object(self.launcher, "read_json", side_effect=AssertionError("host output read")):
            self.assertEqual(self.launcher.main(), 0)
        authenticate.assert_called_once_with(Path("/synthetic/experiment"), PIN, installed=True)
        args = run.call_args.args[0]
        self.assertIn("--check", args)
        self.assertNotIn("--generate", args)
        self.assertEqual(args[0], sys.executable)


class ReservationTests(unittest.TestCase):
    def setUp(self):
        self.launcher = load_launcher()
        self.temp = tempfile.TemporaryDirectory(prefix="b-lock-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def test_duplicate_source_and_unresolved_other_source_fail_closed(self):
        (self.base / "qwen").mkdir()
        with self.assertRaisesRegex(ValueError, "Permanent"):
            self.launcher.require_available(self.base, "qwen")
        (self.base / "active.json").write_text('{"model":"qwen","state":"unknown"}')
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            self.launcher.require_available(self.base, "ministral")

    def test_unstarted_failed_or_unclean_qwen_cannot_unlock_ministral(self):
        with self.assertRaises(FileNotFoundError):
            self.launcher.certified_predecessor(self.base, "ministral", PIN)
        qwen = self.base / "qwen"
        qwen.mkdir()
        (qwen / "reservation.json").write_text(json.dumps({"token": "x", "stage_sha256": PIN}))
        for status, code, cleanup in (("running", None, False), ("failed", 1, True), ("verified", 0, False)):
            (qwen / "exit.json").write_text(json.dumps({"model": "qwen", "token": "x", "status": status,
                                                        "exit_code": code, "cleanup_complete": cleanup}))
            with self.subTest(status=status, cleanup=cleanup), self.assertRaises(ValueError):
                self.launcher.certified_predecessor(self.base, "ministral", PIN)
        (qwen / "exit.json").write_text(json.dumps({"model": "qwen", "token": "x", "status": "verified",
                                                    "exit_code": 0, "cleanup_complete": True}))
        with self.assertRaisesRegex(ValueError, "certified Qwen"):
            self.launcher.certified_predecessor(self.base, "ministral", "b" * 64)
        # A claimed exit without an actual verified export is insufficient.
        with self.assertRaises(FileNotFoundError):
            self.launcher.certified_predecessor(self.base, "ministral", PIN)


DRIVER = r'''
import importlib.util, json, os, signal, sys, time
from pathlib import Path
root, action, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location('actual_b_launcher_primitives', root / 'primitives.py')
l = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l)
operation = root / 'ops/qwen'
r = l.read_json(operation / 'reservation.json')
plan = l.read_json(root / l.RUN_ID / 'plan.json')

def pid_code(name):
    return ('import os; from pathlib import Path; r=Path("/proc/self/stat").read_text(); '
            'Path(' + repr(str(root / name)) + ').write_text(str(os.getpid())+" "+r[r.rfind(")")+2:].split()[19]); ')

class DummyJob(l.Supervisor):
    def pipeline(self):
        stubborn = mode == 'timeout'
        grandchild = pid_code('grandchild.pid') + ('import signal; signal.signal(signal.SIGTERM,signal.SIG_IGN); ' if stubborn else '') + 'import time; time.sleep(60)'
        server = pid_code('server.pid') + 'import subprocess,sys,time; '
        if stubborn:
            server += 'import signal; signal.signal(signal.SIGTERM,signal.SIG_IGN); '
        server += 'subprocess.Popen([sys.executable,"-I","-B","-c",' + repr(grandchild) + '],start_new_session=True); '
        server += 'time.sleep(' + ('0.3' if mode == 'server-loss' else '60') + ')'
        client = pid_code('client.pid') + 'import time; time.sleep(' + ('0.7' if mode in ('positive','export-failure') else '60') + '); print("synthetic-client-complete",flush=True)'
        with (operation / 'dummy-server.log').open('xb') as output:
            self.server = self.spawn([sys.executable,'-I','-B','-c',server], output)
        (root / 'ready').write_text('real pane detached; dummy server owned')
        if mode == 'supervisor-crash':
            # Ensure escaped child exists before deliberately losing its parent.
            end = time.monotonic() + 1
            while not (root / 'grandchild.pid').exists():
                if time.monotonic() > end:
                    raise RuntimeError('dummy grandchild failed to start')
                time.sleep(.01)
            os.kill(os.getpid(), signal.SIGKILL)
        self.run_owned([sys.executable,'-I','-B','-c',client], 'dummy-client.log', monitor_server=True)
        run = root / 'runs' / l.RUN_ID
        run.mkdir(parents=True)
        for name in l.output_names('qwen'):
            (run / name).write_text('{"synthetic":true}\n')
        certification = {'action':'verify-block','source_model':'qwen','n_starts':525,'n_completed':525,
                         'binding':{'stage_sha256':r['stage_sha256']},
                         'sha256':{name:l.sha(run/name) for name in l.output_names('qwen')}}
        l.write_json(operation / 'verify.json', certification)
        return certification

if action == 'dispatch':
    l.dispatch_tmux(root, operation, r, [sys.executable,'-I','-B',str(root/'driver.py'),str(root),'run',mode])
    (root / 'dispatch-returned').write_text('detached real path')
    if mode == 'positive':
        time.sleep(30)
else:
    def fail_export(*args):
        raise RuntimeError('synthetic export interruption')
    code = l.run_warden(root, operation, r, plan, worker_type=DummyJob,
                        exporter=fail_export if mode == 'export-failure' else None)
    (root / 'warden-result.json').write_text(json.dumps({'code':code}))
    raise SystemExit(code)
'''


class RealDetachedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform != "linux" or shutil.which("tmux") is None:
            raise RuntimeError("Real Linux/tmux gate unavailable; do not report this test as passed")

    def setUp(self):
        self.launcher = load_launcher()
        self.temp = tempfile.TemporaryDirectory(prefix="rb-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.operation = self.root / "ops/qwen"
        self.operation.mkdir(parents=True, mode=0o700)
        (self.root / "primitives.py").write_text(PRIMITIVES)
        (self.root / "driver.py").write_text(DRIVER)
        self.socket = self.operation / "tmux.sock"
        self.addCleanup(self.stop_tmux)
        stage = self.root / self.launcher.RUN_ID
        stage.mkdir()
        files = {}
        for name, raw in (("launch.sh", b"synthetic public launcher source\n"),
                          ("release.py", b"# synthetic public release\n"),
                          ("checkpoint_b.py", b"# synthetic public checkpoint\n"),
                          ("public_problems.jsonl", b'{"id":"synthetic"}\n')):
            (stage / name).write_bytes(raw)
            files[f"{self.launcher.RUN_ID}/{name}"] = {"sha256": hashlib.sha256(raw).hexdigest(),
                                                       "size": len(raw), "mode": 0o644}
        raw_plan = json.dumps({"files": files}, sort_keys=True).encode()
        (stage / "plan.json").write_bytes(raw_plan)
        self.plan = {"files": files}
        self.pin = hashlib.sha256(raw_plan).hexdigest()
        now = time.time()
        value = approval(now, self.pin)
        self.launcher.write_json(self.operation / "approval.json", value)
        self.reservation = {
            "run_id": self.launcher.RUN_ID, "model": "qwen", "stage_sha256": self.pin,
            "token": "c" * 32, "boot_id": self.launcher.boot_id(), "dispatch_utc_epoch": now,
            "deadline_utc_epoch": now + self.launcher.FINALIZE_SECONDS + 5,
            "deadline_monotonic": time.monotonic() + self.launcher.FINALIZE_SECONDS + 5,
            "approval_sha256": self.launcher.sha(self.operation / "approval.json"),
            "tmux_socket": str(self.socket), "tmux_session": "synthetic-public-b",
        }
        self.launcher.write_json(self.operation / "reservation.json", self.reservation)
        self.launcher.write_json(self.root / "ops/active.json", self.reservation)

    def stop_tmux(self):
        subprocess.run(["tmux", "-S", str(self.socket), "kill-server"], env=self.launcher.environment(),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3, check=False)

    def wait_file(self, name, timeout=10):
        path = self.root / name
        end = time.monotonic() + timeout
        while not path.exists():
            if time.monotonic() >= end:
                log = self.operation / "run.log"
                self.fail(f"No {name}; {log.read_text() if log.exists() else 'no warden log'}")
            time.sleep(0.01)
        return path

    def dispatch(self, mode, *, disconnect=False):
        if mode == "timeout":
            # Work expires in <1s, while its fixed 30s finalization reserve remains.
            self.reservation["deadline_utc_epoch"] = time.time() + self.launcher.FINALIZE_SECONDS + .9
            self.reservation["deadline_monotonic"] = time.monotonic() + self.launcher.FINALIZE_SECONDS + .9
            for path in (self.operation / "reservation.json", self.root / "ops/active.json"):
                path.write_text(json.dumps(self.reservation))
        args = [sys.executable, "-I", "-B", str(self.root / "driver.py"), str(self.root), "dispatch", mode]
        submitter = subprocess.Popen(args, env=self.launcher.environment(), start_new_session=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            if disconnect:
                self.wait_file("dispatch-returned")
                self.wait_file("ready")
                os.killpg(submitter.pid, signal.SIGHUP)
                self.assertEqual(submitter.wait(timeout=3), -signal.SIGHUP)
            else:
                stdout = submitter.communicate(timeout=4)[0]
                self.assertEqual(submitter.returncode, 0, stdout.decode())
        finally:
            if submitter.poll() is None:
                os.killpg(submitter.pid, signal.SIGKILL)
                submitter.wait(timeout=3)
        return json.loads(self.wait_file("warden-result.json").read_text())

    def assert_owned_gone(self, *, client=True):
        names = ["server.pid", "grandchild.pid"] + (["client.pid"] if client else [])
        for name in names:
            pid, started = self.wait_file(name).read_text().split()
            self.assertFalse(self.launcher.same_process(int(pid), started), f"Owned {name} survived cleanup")

    def test_real_detach_survives_submitter_disconnect_and_exports_only_public_allowlist(self):
        result = self.dispatch("positive", disconnect=True)
        self.assertEqual(result["code"], 0)
        self.assert_owned_gone()
        self.assertFalse((self.root / "ops/active.json").exists())
        exported = self.operation / "export"
        checked = self.launcher.verify_export(exported, "qwen", self.pin, require_complete=True)
        self.assertTrue(checked["integrity_verified"])
        self.assertEqual(self.launcher.certified_predecessor(self.root / "ops", "ministral", self.pin),
                         self.launcher.sha(exported / "export-manifest.json"))
        self.assertFalse(any(path.name.endswith(".log") for path in exported.rglob("*")))
        with self.assertRaisesRegex(ValueError, "Permanent"):
            self.launcher.require_available(self.root / "ops", "qwen")
        (exported / f"runs/{self.launcher.RUN_ID}/bpool-qwen.jsonl").write_text("tampered\n")
        with self.assertRaisesRegex(ValueError, "hash/size"):
            self.launcher.verify_export(exported, "qwen", self.pin)

    def test_deadline_kills_uncooperative_server_client_and_escaped_grandchild(self):
        foreign = subprocess.Popen([sys.executable, "-I", "-B", "-c", "import time; time.sleep(60)"],
                                   start_new_session=True)
        try:
            result = self.dispatch("timeout")
            self.assertEqual(result["code"], 124)
            self.assert_owned_gone()
            self.assertIsNone(foreign.poll(), "Cleanup touched an unrelated process")
        finally:
            foreign.terminate()
            foreign.wait(timeout=3)
        checked = self.launcher.verify_export(self.operation / "export", "qwen", self.pin)
        self.assertEqual(checked["status"], "failed")
        self.assertTrue(checked["cleanup_complete"])
        self.assertEqual(len(checked["missing_public_outputs"]), 5)
        with self.assertRaises(ValueError):
            self.launcher.certified_predecessor(self.root / "ops", "ministral", self.pin)

    def test_server_loss_cleans_orphans_and_never_certifies_qwen(self):
        result = self.dispatch("server-loss")
        self.assertNotEqual(result["code"], 0)
        self.assert_owned_gone()
        exit_row = self.launcher.read_json(self.operation / "exit.json")
        self.assertIn("llama-server exited", exit_row["error"])
        with self.assertRaises(ValueError):
            self.launcher.certified_predecessor(self.root / "ops", "ministral", self.pin)

    def test_warden_cleans_groups_after_abrupt_job_supervisor_exit(self):
        result = self.dispatch("supervisor-crash")
        self.assertEqual(result["code"], 128 + signal.SIGKILL)
        self.assert_owned_gone(client=False)
        checked = self.launcher.verify_export(self.operation / "export", "qwen", self.pin)
        self.assertEqual(checked["status"], "failed")
        self.assertTrue(checked["cleanup_complete"])
        with self.assertRaises(ValueError):
            self.launcher.certified_predecessor(self.root / "ops", "ministral", self.pin)

    def test_failed_export_keeps_global_active_unresolved(self):
        result = self.dispatch("export-failure")
        self.assertNotEqual(result["code"], 0)
        self.assert_owned_gone()
        self.assertTrue((self.root / "ops/active.json").exists())
        self.assertTrue((self.operation / "finalize-error.json").exists())
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            self.launcher.require_available(self.root / "ops", "ministral")


if __name__ == "__main__":
    unittest.main()
