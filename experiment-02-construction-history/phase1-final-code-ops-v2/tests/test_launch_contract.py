"""Offline controller contracts; only disposable inert checkpoint fixtures run."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
SOURCE = Path(__file__).resolve().parents[1] / "launch.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


class Fixture:
    """A sealed local release, with no original result values or host resources."""
    def __init__(self, owner):
        self.tmp = tempfile.TemporaryDirectory(prefix="ops2-")
        owner.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        spec = importlib.util.spec_from_file_location("ops2_contract_launcher", SOURCE)
        self.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launcher)
        self.ops = self.home / "ops"
        self.original = self.home / "original"
        self.base = self.home / "staging"
        self.stage = self.base / self.launcher.OPERATION_ID
        self.science = self.base / self.launcher.SCIENCE_ID
        for path in (self.ops, self.original, self.stage, self.science):
            path.mkdir(parents=True)
        (self.stage / "launch.py").write_bytes(SOURCE.read_bytes())
        self.marker = self.base / "checkpoint-executed.json"
        checkpoint = '''import json, os, sys
from pathlib import Path
base = Path(__file__).parent.parent
(base / "checkpoint-executed.json").write_text(json.dumps({"torch": os.environ.get("USE_TORCH"), "path": sys.path, "offline": os.environ.get("HF_HUB_OFFLINE")}))
if "--verify-complete" in sys.argv:
    print((base / "runs/phase1-final-code-v1/receipt.json").read_text())
else:
    print(json.dumps({"run_id": "phase1-final-code-v1", "stage_sha256": sys.argv[-1], "n_problems": 10, "n_pairs": 46, "n_study": 276, "bridge_forward_count": 40, "benchmark_forward_count": 10, "forward_count": 326, "paid_continuation": False}))
'''
        (self.science / "checkpoint.py").write_text(checkpoint, encoding="utf-8")
        self.launcher.CHECKPOINT_SHA256 = sha(self.science / "checkpoint.py")
        (self.base / "src").mkdir()
        (self.base / "src" / "pinned.py").write_text("# sealed dependency\n", encoding="utf-8")
        put(self.science / "freeze.json", {
            "schema": self.launcher.SCIENCE_ID + "-freeze", "run_id": self.launcher.SCIENCE_ID,
            "members_sha256": {"checkpoint.py": self.launcher.CHECKPOINT_SHA256},
            "dependencies_sha256": {"src/pinned.py": sha(self.base / "src/pinned.py")},
        })
        self.launcher.SCIENCE_SHA256 = sha(self.science / "freeze.json")
        self.launcher._STAGE, self.launcher._BASE = self.stage, self.base
        self.reseal()

    def reseal(self):
        put(self.stage / "freeze.json", {
            "schema": self.launcher.OPERATION_ID + "-freeze",
            "operation_id": self.launcher.OPERATION_ID, "science_id": self.launcher.SCIENCE_ID,
            "science_freeze_sha256": self.launcher.SCIENCE_SHA256,
            "science_archive_sha256": self.launcher.SCIENCE_ARCHIVE_SHA256,
            "members_sha256": {p.relative_to(self.stage).as_posix(): sha(p)
                               for p in self.stage.rglob("*") if p.is_file() and p.name != "freeze.json"},
        })
        self.digest = sha(self.stage / "freeze.json")

    def paid(self, owner):
        destination = self.ops / ("deploy-" + self.launcher.OPERATION_ID + "-" + self.digest[:12])
        self.base.rename(destination)
        self.base = destination
        self.stage = destination / self.launcher.OPERATION_ID
        self.science = destination / self.launcher.SCIENCE_ID
        self.marker = destination / "checkpoint-executed.json"
        self.launcher._STAGE, self.launcher._BASE = self.stage, self.base
        environment = patch.dict(os.environ, OPS=str(self.ops), EXP=str(self.original))
        environment.start()
        owner.addCleanup(environment.stop)
        self.paths = self.launcher._paid_paths(self.digest)
        self.paths.old_deployment.mkdir()
        self.paths.old_operation.mkdir()
        (self.paths.old_operation / "job-started").mkdir()
        self.old_token = "a" * 32
        put(self.paths.old_operation / "reservation.json", {
            "stage_sha256": self.launcher.SCIENCE_SHA256, "token": self.old_token,
            "boot_id": "prior-boot", "deadline_monotonic": 123.0, "whole_job_seconds": 1200,
            "tmux_session": "final-code-" + self.old_token[:12],
        })
        put(self.paths.old_operation / "status.json", {
            "stage_sha256": self.launcher.SCIENCE_SHA256, "stage": "preflight", "status": "failed",
            "exit_code": 129, "error": "Supervisor interrupted by signal 1",
        })
        (self.paths.old_operation / "run.log").write_text("123.000 --check start\n", encoding="utf-8")
        return self.paths

    def artifacts(self):
        root = self.base / "runs" / self.launcher.SCIENCE_ID
        attempt = "b" * 32
        put(root / "start.json", {"attempt_id": attempt})
        put(root / "diagnostics.json", {"fixture": "inert"})
        (root / "scores.jsonl").write_text("{}\n", encoding="utf-8")
        (root / "thermal.jsonl").write_text("{}\n", encoding="utf-8")
        receipt = {"status": "complete", "run_id": self.launcher.SCIENCE_ID,
                   "attempt_id": attempt, "paid_continuation": False,
                   "binding": {"stage_sha256": self.launcher.SCIENCE_SHA256},
                   "sha256": {name: sha(root / name) for name in self.launcher.FILES if name != "receipt.json"}}
        put(root / "receipt.json", receipt)
        files = self.launcher._verified_artifacts(receipt, root)
        self.metadata = self.home / "transferred-metadata"
        common = dict(self.launcher._binding(self.digest), status="verified", attempt_id=attempt,
                      receipt_sha256=sha(root / "receipt.json"), token="c" * 32, paid_continuation=False)
        put(self.metadata / "status.json", dict(common, schema=self.launcher.OPERATION_ID + "-status",
                                               stage="export-gate", exit_code=0, error=None, boot_id="completed-boot"))
        put(self.metadata / "export-allowlist.json",
            dict(common, schema=self.launcher.OPERATION_ID + "-export", files=files))
        return root, receipt


class SealAndPortableTests(unittest.TestCase):
    def test_default_help_is_harmless_without_environment_or_freeze(self):
        fixture = Fixture(self)
        (fixture.stage / "freeze.json").unlink()
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(fixture.launcher.main([]), 0)
        self.assertIn("--check", output.getvalue())
        self.assertFalse(fixture.marker.exists())
        self.assertEqual(list(fixture.ops.iterdir()), [])

    def test_check_uses_staged_checkpoint_isolated_python_and_offline_environment(self):
        fixture = Fixture(self)
        host_source = fixture.home / "host-imports"
        host_source.mkdir()
        with patch.dict(os.environ, PYTHONPATH=str(host_source), USE_TORCH="1", OPS="", EXP=""):
            result = fixture.launcher._check(fixture.digest)
        observed = json.loads(fixture.marker.read_text())
        self.assertNotIn(str(host_source), observed["path"])
        self.assertEqual(observed["torch"], "0")
        self.assertEqual(observed["offline"], "1")
        self.assertEqual((result["n_problems"], result["n_pairs"], result["n_study"],
                          result["bridge_forward_count"], result["benchmark_forward_count"],
                          result["forward_count"]), (10, 46, 276, 40, 10, 326))
        self.assertEqual(result["science_freeze_sha256"], fixture.launcher.SCIENCE_SHA256)
        self.assertEqual(result["release_sha256"], fixture.digest)
        self.assertFalse(result["paid_launch"])
        self.assertFalse(result["paid_continuation"])
        self.assertEqual(list(fixture.ops.iterdir()), [])

    def test_every_seal_is_checked_before_science_execution(self):
        for relative in ("phase1-final-code-ops-v2/launch.py", "phase1-final-code-ops-v2/freeze.json",
                         "phase1-final-code-v1/checkpoint.py", "phase1-final-code-v1/freeze.json", "src/pinned.py"):
            with self.subTest(relative=relative):
                fixture = Fixture(self)
                path = fixture.base / relative
                path.write_bytes(path.read_bytes() + b"\n# changed\n")
                with self.assertRaises((ValueError, json.JSONDecodeError)):
                    fixture.launcher._check(fixture.digest)
                self.assertFalse(fixture.marker.exists())

    def test_extra_operational_executable_is_not_silently_unsealed(self):
        fixture = Fixture(self)
        (fixture.stage / "unapproved.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "complete source/doc/test tree"):
            fixture.launcher._check(fixture.digest)
        self.assertFalse(fixture.marker.exists())

    def test_symlinked_science_dependency_cannot_reuse_an_authenticated_hash(self):
        fixture = Fixture(self)
        dependency = fixture.base / "src/pinned.py"
        outside = fixture.home / "outside.py"
        dependency.rename(outside)
        dependency.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "Symlinked"):
            fixture.launcher._check(fixture.digest)
        self.assertFalse(fixture.marker.exists())

    def test_nonregular_science_dependency_is_rejected_without_open_blocking(self):
        fixture = Fixture(self)
        dependency = fixture.base / "src/pinned.py"
        dependency.unlink()
        os.mkfifo(dependency)
        with self.assertRaisesRegex(ValueError, "Non-regular"):
            fixture.launcher._check(fixture.digest)
        self.assertFalse(fixture.marker.exists())

    def test_controller_digest_and_json_duplicate_keys_are_rejected(self):
        fixture = Fixture(self)
        with self.assertRaises(ValueError):
            fixture.launcher._check("0" * 64)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fixture.launcher._loads('{"release_sha256":"a","release_sha256":"b"}')
        self.assertFalse(fixture.marker.exists())

    def test_public_verifier_requires_explicit_operations_metadata(self):
        fixture = Fixture(self)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
            fixture.launcher.main(["--verify-complete", "--expect-release-sha256", fixture.digest])
        self.assertEqual(result.exception.code, 2)
        self.assertFalse(fixture.marker.exists())


class PaidGateTests(unittest.TestCase):
    def test_original_experiment_cannot_be_used_as_deployment(self):
        fixture = Fixture(self)
        with patch.dict(os.environ, OPS=str(fixture.ops), EXP=str(fixture.base)):
            with self.assertRaisesRegex(ValueError, "release-addressed"):
                fixture.launcher._launch(fixture.digest)
        self.assertEqual(list(fixture.ops.iterdir()), [])

    def test_terminal_status_must_be_exact_failed_preflight(self):
        for change in ({"stage": "run"}, {"status": "running"}, {"exit_code": 0},
                       {"stage_sha256": "0" * 64}, {"error": "another failure"}):
            with self.subTest(change=change):
                fixture = Fixture(self)
                paths = fixture.paid(self)
                status = fixture.launcher._read(paths.old_operation / "status.json")
                put(paths.old_operation / "status.json", dict(status, **change))
                with self.assertRaisesRegex(ValueError, "terminal failed preflight"):
                    fixture.launcher._launch(fixture.digest)
                self.assertFalse(paths.operation.exists())

    def test_prior_reservation_must_match_original_science_and_invocation(self):
        for change in ({"stage_sha256": "0" * 64}, {"token": "short"},
                       {"tmux_session": "unrelated"}, {"whole_job_seconds": 1}, {"boot_id": ""}):
            with self.subTest(change=change):
                fixture = Fixture(self)
                paths = fixture.paid(self)
                reservation = fixture.launcher._read(paths.old_operation / "reservation.json")
                put(paths.old_operation / "reservation.json", dict(reservation, **change))
                with self.assertRaisesRegex(ValueError, "Original reservation"):
                    fixture.launcher._launch(fixture.digest)
                self.assertFalse(paths.operation.exists())

    def test_any_old_forward_or_result_evidence_blocks_a_new_claim(self):
        for kind in ("old-export", "old-run", "old-verify", "old-results", "original-results", "new-results", "log-forward"):
            with self.subTest(kind=kind):
                fixture = Fixture(self)
                paths = fixture.paid(self)
                if kind in ("old-export", "old-run", "old-verify"):
                    name = {"old-export": "export-allowlist.json", "old-run": "run.json", "old-verify": "verify.json"}[kind]
                    put(paths.old_operation / name, {})
                elif kind == "log-forward":
                    with (paths.old_operation / "run.log").open("a") as stream:
                        stream.write("124.000 --run start\n")
                else:
                    base = {"old-results": paths.old_deployment, "original-results": paths.original_exp,
                            "new-results": paths.deployment}[kind]
                    (base / "runs" / fixture.launcher.SCIENCE_ID).mkdir(parents=True)
                with self.assertRaises((ValueError, FileExistsError)):
                    fixture.launcher._launch(fixture.digest)
                self.assertFalse(paths.operation.exists())

    def test_dispatch_failure_leaves_permanent_claim_and_cannot_be_retried(self):
        fixture = Fixture(self)
        paths = fixture.paid(self)
        with patch.object(fixture.launcher.subprocess, "Popen", side_effect=FileNotFoundError("inert missing tmux")):
            with self.assertRaisesRegex(RuntimeError, "permanent reservation"):
                fixture.launcher._launch(fixture.digest)
        reservation = fixture.launcher._read(paths.operation / "reservation.json")
        self.assertTrue(fixture.launcher._token(reservation["token"]))
        self.assertEqual(reservation["release_sha256"], fixture.digest)
        self.assertEqual(reservation["science_freeze_sha256"], fixture.launcher.SCIENCE_SHA256)
        self.assertTrue((paths.operation / "dispatch-error.json").is_file())
        status = fixture.launcher._read(paths.operation / "status.json")
        self.assertEqual((status["status"], status["stage"]), ("failed", "dispatch"))
        self.assertEqual(status["token"], reservation["token"])
        self.assertEqual(status["release_sha256"], fixture.digest)
        self.assertFalse((paths.operation / "export-allowlist.json").exists())
        with self.assertRaises(FileExistsError):
            fixture.launcher._launch(fixture.digest)
        self.assertEqual(fixture.launcher._read(paths.operation / "reservation.json"), reservation)
        self.assertFalse(fixture.marker.exists())

    def test_reaped_tmux_client_is_never_signalled(self):
        class Reaped:
            pid = 123
            returncode = 0

        fixture = Fixture(self)
        with patch.object(fixture.launcher.os, "killpg") as kill:
            fixture.launcher._stop_owned(Reaped())
        kill.assert_not_called()

    def test_only_live_owned_child_group_is_terminated(self):
        class Live:
            pid = 321
            returncode = None
            waited = False

            def wait(self, timeout):
                self.waited = True
                self.returncode = -signal.SIGKILL
                return self.returncode

        fixture = Fixture(self)
        child = Live()
        with patch.object(fixture.launcher.os, "killpg") as kill:
            fixture.launcher._stop_owned(child)
        kill.assert_called_once_with(child.pid, signal.SIGKILL)
        self.assertTrue(child.waited)

    def test_exited_scientific_leader_cannot_leave_a_live_group_descendant(self):
        fixture = Fixture(self)
        for exit_code in (0, 73):
            with self.subTest(exit_code=exit_code):
                child_file = fixture.home / f"child-{exit_code}.pid"
                program = (
                    "import os, subprocess, sys; from pathlib import Path; "
                    "p = subprocess.Popen([sys.executable, '-I', '-B', '-c', 'import time; time.sleep(60)']); "
                    f"Path({str(child_file)!r}).write_text(str(p.pid)); os._exit({exit_code})"
                )
                leader = subprocess.Popen([sys.executable, "-I", "-B", "-c", program],
                                          start_new_session=True, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
                self.addCleanup(fixture.launcher._stop_owned, leader)
                self.assertEqual(fixture.launcher._wait_scientific(leader), exit_code)
                child_pid = int(child_file.read_text())
                deadline = time.monotonic() + 2
                while True:
                    try:
                        state = Path(f"/proc/{child_pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
                    except FileNotFoundError:
                        state = "gone"
                    if state in ("Z", "gone") or time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
                self.assertIn(state, ("Z", "gone"), "scientific descendant remained live after leader exit")

    def test_internal_reservation_cannot_move_between_boots_or_extend_deadline(self):
        fixture = Fixture(self)
        paths = fixture.paid(self)
        token = "e" * 32
        reservation = dict(fixture.launcher._binding(fixture.digest), schema=fixture.launcher.OPERATION_ID + "-reservation",
                           token=token, boot_id=fixture.launcher._boot_id(), whole_job_seconds=1200,
                           tmux_session="ops2-" + token[:12], tmux_socket=str(paths.socket),
                           deployment=str(paths.deployment), original_exp=str(paths.original_exp), python=paths.python,
                           deadline_monotonic=time.monotonic() + 1200)
        for change in ({"boot_id": "different-boot"}, {"release_sha256": "0" * 64},
                       {"deadline_monotonic": time.monotonic() + 2400}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                fixture.launcher._reservation_matches(dict(reservation, **change), paths, fixture.digest, token)


class ExportBindingTests(unittest.TestCase):
    def test_portable_complete_replay_binds_both_seals_and_the_same_receipt_attempt(self):
        fixture = Fixture(self)
        root, receipt = fixture.artifacts()
        with patch.dict(os.environ, OPS="", EXP=""):
            result = fixture.launcher._verify_complete(fixture.digest, fixture.metadata)
        self.assertTrue(result["operations_verified"])
        self.assertEqual(result["receipt_sha256"], sha(root / "receipt.json"))
        self.assertEqual(result["attempt_id"], receipt["attempt_id"])
        self.assertEqual(result["science_freeze_sha256"], fixture.launcher.SCIENCE_SHA256)
        self.assertEqual(result["release_sha256"], fixture.digest)
        self.assertEqual(list(fixture.ops.iterdir()), [])

    def test_stale_or_cross_attempt_metadata_is_rejected(self):
        changes = ({"release_sha256": "0" * 64}, {"science_freeze_sha256": "0" * 64},
                   {"attempt_id": "d" * 32}, {"receipt_sha256": "0" * 64},
                   {"token": "d" * 32}, {"status": "failed"})
        for filename in ("status.json", "export-allowlist.json"):
            for change in changes:
                with self.subTest(filename=filename, change=change):
                    fixture = Fixture(self)
                    fixture.artifacts()
                    record = fixture.launcher._read(fixture.metadata / filename)
                    put(fixture.metadata / filename, dict(record, **change))
                    with self.assertRaisesRegex(ValueError, "Operational status/export"):
                        fixture.launcher._verify_complete(fixture.digest, fixture.metadata)

    def test_unverified_extra_or_modified_scientific_artifact_is_rejected(self):
        for action in ("extra", "modified", "missing"):
            with self.subTest(action=action):
                fixture = Fixture(self)
                root, receipt = fixture.artifacts()
                if action == "extra":
                    put(root / "private.json", {})
                elif action == "modified":
                    (root / "scores.jsonl").write_text('{"changed":true}\n', encoding="utf-8")
                else:
                    (root / "thermal.jsonl").unlink()
                with self.assertRaises(ValueError):
                    fixture.launcher._verify_complete(fixture.digest, fixture.metadata)

    def test_allowlist_must_be_exact_fixed_five_hashes(self):
        fixture = Fixture(self)
        fixture.artifacts()
        allowlist = fixture.launcher._read(fixture.metadata / "export-allowlist.json")
        allowlist["files"][0]["path"] = "../private-data"
        put(fixture.metadata / "export-allowlist.json", allowlist)
        with self.assertRaisesRegex(ValueError, "Operational status/export"):
            fixture.launcher._verify_complete(fixture.digest, fixture.metadata)


if __name__ == "__main__":
    unittest.main()
