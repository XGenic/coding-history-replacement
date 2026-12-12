#!/usr/bin/env python3
"""Linux, real-tmux operational regressions; exclusively disposable CPU fixtures.

Run from the experiment root:
  python -I -B -m unittest discover -s phase1-final-code-ops-v2/tests -p test_real_tmux.py -v

Every science member/dependency is authenticated before copying to a temporary
release. Only its checkpoint is replaced by the visibly inert program below;
that member, the complete science freeze, and the copied launcher are resealed.
The original archive provenance pin remains unchanged. The watchdog is shortened
only in that copied launcher. No production source, host path, mount, model,
network, private data, SSH, environment override, or scientific --run is used.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest


OPERATION = "phase1-final-code-ops-v2"
SCIENCE = "phase1-final-code-v1"
SOURCE = Path(__file__).resolve().parents[1]
FILES = ("start.json", "diagnostics.json", "scores.jsonl", "thermal.jsonl", "receipt.json")
TMUX = shutil.which("tmux")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def wait_for(probe, description, timeout=6):
    deadline = time.monotonic() + timeout
    while True:
        value = probe()
        if value:
            return value
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"Timed out waiting for {description}")
        # Poll only observable readiness/death; no elapsed sleep establishes order.
        select.select([], [], [], min(0.01, remaining))


def process(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "state": fields[0], "pgid": int(fields[2]),
                "start_ticks": int(fields[19])}
    except FileNotFoundError:
        return None


def alive(identity):
    current = process(identity["pid"])
    return bool(current and current["start_ticks"] == identity["start_ticks"]
                and current["state"] not in ("Z", "X"))


def constants(source):
    return {node.targets[0].id: ast.literal_eval(node.value)
            for node in ast.parse(source).body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("SCIENCE_SHA256", "SCIENCE_ARCHIVE_SHA256", "CHECKPOINT_SHA256")}


def patch_constants(source, replacements):
    """Patch literal assignments in a scratch copy, never the production file."""
    lines = source.splitlines(keepends=True)
    edits = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in replacements:
                edits.append((node.lineno - 1, node.end_lineno,
                              f"{target.id} = {replacements[target.id]!r}\n"))
    if len(edits) != len(replacements):
        raise AssertionError("Scratch fixture could not identify all sealed constants")
    for start, end, replacement in reversed(edits):
        lines[start:end] = [replacement]
    return "".join(lines)


# This program is the ONLY checkpoint executable in each copied science release.
# Its outputs explicitly say they are not model/scientific results. It verifies
# the complete resealed science manifest before every inert action.
CHECKPOINT = r'''"""INERT CPU OPERATIONAL FIXTURE: not a scientific checkpoint or result."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid

CONTROL = Path(__CONTROL__)
BLOCK_RUN = __BLOCK_RUN__
STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent / "runs" / "phase1-final-code-v1"
FILES = ("start.json", "diagnostics.json", "scores.jsonl", "thermal.jsonl", "receipt.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(name, value):
    path = CONTROL / name
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, sort_keys=True) + "\n")
    pending.replace(path)


def identity():
    fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": os.getpid(), "pgid": os.getpgrp(), "start_ticks": int(fields[19])}


assert len(sys.argv) == 4 and sys.argv[2] == "--expect-stage-sha256"
action, expected = sys.argv[1], sys.argv[3]
assert action in ("--check", "--run", "--verify-complete")
assert sha(STAGE / "freeze.json") == expected, "Must consume SCIENCE seal, not OPS2 seal"
freeze = json.loads((STAGE / "freeze.json").read_text())
for name, digest in freeze["members_sha256"].items():
    assert sha(STAGE / name) == digest
for name, digest in freeze["dependencies_sha256"].items():
    assert sha(STAGE.parent / name) == digest
terminal_fds = []
for item in Path("/proc/self/fd").iterdir():
    try:
        target = os.readlink(item)
    except FileNotFoundError:
        continue
    if target.startswith("/dev/pts/") or target == "/dev/tty":
        terminal_fds.append(target)
assert not terminal_fds, "Checkpoint must not inherit a pane FD and hide the last-slave bug"
record = dict(identity(), action=action, terminal_fds=terminal_fds,
              stdin=os.readlink("/proc/self/fd/0"), science_sha256=expected,
              boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
with (CONTROL / "calls.jsonl").open("a") as stream:
    stream.write(json.dumps(record, sort_keys=True) + "\n")
    stream.flush()
    os.fsync(stream.fileno())
if action == "--check":
    publish("check-started.json", record)
    # A FIFO makes the disconnect-before-return ordering deterministic.
    with (CONTROL / "preflight-gate").open("rb", buffering=0) as gate:
        assert gate.read(1) == b"G"
    for unused in range(2000):
        hashlib.sha256(b"inert offline CPU preflight").digest()
    import time
    publish("check-finished.json", dict(record, finished_monotonic=time.monotonic()))
    result = {"inert_operational_fixture": True, "not_scientific_output": True}
elif action == "--run" and BLOCK_RUN:
    # One owned child creates a real descendant in the checkpoint's process group.
    child_source = r"""
import json, os, signal, subprocess, sys
from pathlib import Path
control = Path(sys.argv[1])
grandchild_source = r'from pathlib import Path; import json,os,signal,sys; fields=Path("/proc/self/stat").read_text().rsplit(")",1)[1].split(); p=Path(sys.argv[1]); q=p.with_suffix(".pending"); q.write_text(json.dumps({"pid":os.getpid(),"pgid":os.getpgrp(),"start_ticks":int(fields[19])})); q.replace(p); signal.pause()'
grandchild = subprocess.Popen([sys.executable, "-I", "-B", "-c", grandchild_source, str(control / "grandchild.json")])
fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
p = control / "child.json"
q = p.with_suffix(".pending")
q.write_text(json.dumps({"pid":os.getpid(),"pgid":os.getpgrp(),"start_ticks":int(fields[19])}))
q.replace(p)
grandchild.wait()
"""
    child = subprocess.Popen([sys.executable, "-I", "-B", "-c", child_source, str(CONTROL)])
    publish("run-blocked.json", record)
    child.wait()
    raise AssertionError("Watchdog must terminate the inert blocked checkpoint")
elif action == "--run":
    ROOT.mkdir(parents=True, exist_ok=False)
    attempt = uuid.uuid4().hex
    common = {"inert_operational_fixture": True, "not_scientific_output": True,
              "run_id": "phase1-final-code-v1", "attempt_id": attempt,
              "binding": {"stage_sha256": expected}, "paid_continuation": False}
    for name in FILES[:-1]:
        (ROOT / name).write_text(json.dumps(dict(common, artifact=name), sort_keys=True) + "\n")
    result = dict(common, schema="phase1-final-code-v1-checkpoint", status="complete",
                  n_pairs=46, n_problems=10, n_study=276, forward_count=326,
                  analysis="not-performed", sha256={name: sha(ROOT / name) for name in FILES[:-1]})
    (ROOT / "receipt.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    publish("inert-run-crossed.json", record)
else:
    assert {item.name for item in ROOT.iterdir()} == set(FILES)
    result = json.loads((ROOT / "receipt.json").read_text())
    assert result["binding"]["stage_sha256"] == expected
    assert all(sha(ROOT / name) == digest for name, digest in result["sha256"].items())
print(json.dumps(result, sort_keys=True), flush=True)
'''


WRAPPER = r'''import json, os, signal, subprocess, sys
from pathlib import Path
signal.signal(signal.SIGHUP, signal.SIG_DFL)
result = subprocess.run(json.loads(sys.argv[2]), cwd=sys.argv[3],
                        capture_output=True, text=True, timeout=8)
value = {"pid":os.getpid(), "sid":os.getsid(0), "pgid":os.getpgrp(),
         "foreground_pgid":os.tcgetpgrp(0), "tty":os.ttyname(0),
         "isatty":os.isatty(0), "returncode":result.returncode,
         "stdout":result.stdout, "stderr":result.stderr}
path = Path(sys.argv[1])
pending = path.with_suffix(".pending")
pending.write_text(json.dumps(value))
pending.replace(path)
while True:
    signal.pause()
'''


class ControllingPty:
    def __init__(self, fixture):
        self.fixture = fixture
        script = fixture.base / "submitter.py"
        script.write_text(WRAPPER, encoding="utf-8")
        self.pid, self.master = pty.fork()
        if self.pid == 0:
            try:
                os.execve(sys.executable,
                          [sys.executable, "-I", "-B", str(script),
                           str(fixture.control / "submitter.json"),
                           json.dumps(fixture.command("--launch")), str(fixture.original)],
                          fixture.env)
            finally:
                os._exit(127)
        self.status = None

    def poll(self):
        if self.status is None:
            waited, status = os.waitpid(self.pid, os.WNOHANG)
            if waited:
                self.status = status
        return self.status is not None

    def disconnect(self):
        os.close(self.master)
        self.master = None
        wait_for(self.poll, "the controlling-PTY submitter's SIGHUP exit")
        return self.status

    def close(self):
        if self.master is not None:
            os.close(self.master)
            self.master = None
        if not self.poll():
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(self.pid, 0)
            self.status = 0


class Fixture:
    def __init__(self, owner, *, watchdog=15, block_run=False):
        self.temp = tempfile.TemporaryDirectory(prefix="ops2-tmux-")
        self.base = Path(self.temp.name)
        owner.addCleanup(self.close)
        self.ops = self.base / "o"
        self.original = self.base / "original-host-experiment"
        self.control = self.base / "control"
        self.operation = self.ops / OPERATION
        self.socket = self.operation / "tmux.sock"
        self.identities = []
        for path in (self.ops, self.original / ".venv/bin", self.control):
            path.mkdir(parents=True)
        self.python = self.original / ".venv/bin/python"
        self.python.symlink_to(Path(sys.executable).resolve())
        self.host_metadata = self.original / "tools/llama_cpp_build.json"
        self.host_metadata.parent.mkdir()
        self.host_metadata.write_text('{"fixture":"do not overwrite host metadata"}\n')
        self.host_metadata_bytes = self.host_metadata.read_bytes()
        os.mkfifo(self.control / "preflight-gate", mode=0o600)
        build = self.base / "staging"
        science_stage = build / SCIENCE
        science_stage.mkdir(parents=True)
        source = (SOURCE / "launch.py").read_text(encoding="utf-8")
        pins = constants(source)
        original_freeze_path = SOURCE.parent / SCIENCE / "freeze.json"
        if sha(original_freeze_path) != pins["SCIENCE_SHA256"]:
            raise AssertionError("Test requires the original fully pinned science freeze")
        freeze = json.loads(original_freeze_path.read_text())
        for source_root, target_root, members in (
                (SOURCE.parent / SCIENCE, science_stage, freeze["members_sha256"]),
                (SOURCE.parent, build, freeze["dependencies_sha256"])):
            for name, expected in members.items():
                source_path = source_root / name
                if sha(source_path) != expected:
                    raise AssertionError(f"Original science member differs from its seal: {name}")
                destination = target_root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_path, destination)
        if freeze["members_sha256"]["checkpoint.py"] != pins["CHECKPOINT_SHA256"]:
            raise AssertionError("Original checkpoint pin does not match science seal")
        checkpoint = science_stage / "checkpoint.py"
        checkpoint.write_text(CHECKPOINT.replace("__CONTROL__", repr(str(self.control)))
                              .replace("__BLOCK_RUN__", repr(block_run)), encoding="utf-8")
        checkpoint_sha = sha(checkpoint)
        freeze["members_sha256"]["checkpoint.py"] = checkpoint_sha
        write_json(science_stage / "freeze.json", freeze)
        self.science_digest = sha(science_stage / "freeze.json")
        ops_stage = build / OPERATION
        ops_stage.mkdir()
        launcher = ops_stage / "launch.py"
        launcher.write_text(patch_constants(source, {
            "SCIENCE_SHA256": self.science_digest,
            "CHECKPOINT_SHA256": checkpoint_sha,
            "WHOLE_JOB_SECONDS": watchdog,
        }), encoding="utf-8")
        write_json(ops_stage / "freeze.json", {
            "schema": "phase1-final-code-ops-v2-freeze", "operation_id": OPERATION,
            "science_id": SCIENCE, "science_freeze_sha256": self.science_digest,
            "science_archive_sha256": pins["SCIENCE_ARCHIVE_SHA256"],
            "members_sha256": {"launch.py": sha(launcher)},
            "scope": {"fixture_only": True, "checkpoint": "inert CPU operational fixture",
                      "original_science_freeze_sha256": pins["SCIENCE_SHA256"]},
        })
        self.digest = sha(ops_stage / "freeze.json")
        self.deployment = self.ops / f"deploy-{OPERATION}-{self.digest[:12]}"
        build.rename(self.deployment)
        self.launcher = self.deployment / OPERATION / "launch.py"
        self.root = self.deployment / "runs" / SCIENCE
        self.old_deployment = self.ops / f"deploy-{SCIENCE}-{self.science_digest[:12]}"
        self.old_deployment.mkdir()
        self.prior = self.ops / SCIENCE
        (self.prior / "job-started").mkdir(parents=True)
        token = "a" * 32
        write_json(self.prior / "reservation.json", {
            "stage_sha256": self.science_digest, "token": token,
            "boot_id": BOOT_ID.read_text().strip(),
            "deadline_monotonic": max(1, time.monotonic() - 1),
            "whole_job_seconds": 1200, "tmux_session": "final-code-" + token[:12],
            "billing_control": "none; release provider explicitly later",
        })
        write_json(self.prior / "status.json", {
            "stage_sha256": self.science_digest, "stage": "preflight", "status": "failed",
            "exit_code": 129, "error": "Supervisor interrupted by signal 1",
            "billing_control": "none; release provider explicitly later",
        })
        (self.prior / "run.log").write_text("1796361059.123 --check start\n", encoding="utf-8")
        self.prior_snapshot = self.snapshot_prior()
        self.env = dict(os.environ, OPS=str(self.ops), EXP=str(self.original),
                        TERM="xterm-256color", PYTHONDONTWRITEBYTECODE="1")
        for key in ("TMUX", "TMUX_PANE", "PYTHONPATH", "PYTHONHOME"):
            self.env.pop(key, None)
        if len(os.fsencode(self.socket)) >= 100:
            raise AssertionError("Private fixture socket exceeds the portable Unix socket bound")

    def snapshot_prior(self):
        return {str(path.relative_to(self.prior)): path.read_bytes() if path.is_file() else None
                for path in self.prior.rglob("*")}

    def command(self, action):
        return [str(self.python), "-I", "-B", str(self.launcher), action,
                "--expect-release-sha256", self.digest]

    def invoke(self, action):
        return subprocess.run(self.command(action), cwd=self.original, env=self.env,
                              capture_output=True, text=True, timeout=8)

    def json(self, path):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def marker(self, name):
        value = wait_for(lambda: self.json(self.control / name), name)
        if "start_ticks" in value:
            self.identities.append(value)
        return value

    def calls(self):
        path = self.control / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def final_status(self):
        def final():
            value = self.json(self.operation / "status.json")
            return value if value and value.get("status") in ("failed", "verified") else None
        return wait_for(final, "terminal operation status")

    def release_preflight(self):
        def writer():
            try:
                return os.open(self.control / "preflight-gate", os.O_WRONLY | os.O_NONBLOCK)
            except OSError as error:
                if error.errno == 6:  # ENXIO: checkpoint has not opened the FIFO reader yet.
                    return None
                raise
        fd = wait_for(writer, "blocked preflight FIFO reader")
        try:
            os.write(fd, b"G")
        finally:
            os.close(fd)

    def server(self):
        reservation = json.loads((self.operation / "reservation.json").read_text())
        result = subprocess.run([TMUX, "-S", str(self.socket), "-f", "/dev/null",
                                 "display-message", "-p", "-t", reservation["tmux_session"], "#{pid}"],
                                capture_output=True, text=True, timeout=3, env=self.env)
        if result.returncode:
            raise AssertionError(f"Private real tmux server unavailable: {result.stderr}")
        identity = process(int(result.stdout.strip()))
        if not identity:
            raise AssertionError("Private tmux server disappeared")
        self.identities.append(identity)
        return identity

    def close(self):
        # Never use a default/shared tmux server, a global process match, or a host path.
        if getattr(self, "socket", None) and self.socket.exists():
            subprocess.run([TMUX, "-S", str(self.socket), "-f", "/dev/null", "kill-server"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        records = list(getattr(self, "identities", []))
        control = getattr(self, "control", None)
        if control and control.exists():
            records.extend(self.calls())
            for name in ("child.json", "grandchild.json", "run-blocked.json"):
                value = self.json(control / name)
                if value and "start_ticks" in value:
                    records.append(value)
        for record in records:
            if alive(record):
                try:
                    if record["pid"] == record["pgid"]:
                        os.killpg(record["pgid"], signal.SIGKILL)
                    else:
                        os.kill(record["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.temp.cleanup()


@unittest.skipUnless(sys.platform.startswith("linux") and TMUX and BOOT_ID.exists(),
                     "Requires Linux /proc, PTYs, and a real local tmux executable")
class RealTmuxTests(unittest.TestCase):
    def assert_untouched(self, fixture):
        self.assertEqual(fixture.snapshot_prior(), fixture.prior_snapshot)
        self.assertEqual(fixture.host_metadata.read_bytes(), fixture.host_metadata_bytes)
        self.assertFalse((fixture.original / "runs" / SCIENCE).exists())
        self.assertFalse((fixture.old_deployment / "runs" / SCIENCE).exists())

    def assert_seals(self, fixture, document):
        self.assertEqual(document["release_sha256"], fixture.digest)
        self.assertEqual(document["science_freeze_sha256"], fixture.science_digest)
        self.assertEqual(document["operation_id"], OPERATION)
        self.assertEqual(document["science_id"], SCIENCE)
        reservation = json.loads((fixture.operation / "reservation.json").read_text())
        self.assertEqual(document["token"], reservation["token"])

    def assert_stopped(self, *identities):
        wait_for(lambda: all(not alive(item) for item in identities), "owned process-tree termination")
        for item in identities:
            self.assertFalse(alive(item), item)

    def test_actual_submitter_pty_hangup_survives_preflight_and_exports_once(self):
        f = Fixture(self)
        wrapper = ControllingPty(f)
        self.addCleanup(wrapper.close)
        started = f.marker("check-started.json")
        submitted = f.marker("submitter.json")
        self.assertEqual(submitted["returncode"], 0, submitted)
        self.assertEqual(json.loads(submitted["stdout"])["status"], "detached")
        self.assertTrue(submitted["isatty"])
        self.assertEqual(submitted["pid"], wrapper.pid)
        self.assertEqual(submitted["pid"], submitted["sid"])
        self.assertEqual(submitted["pgid"], submitted["foreground_pgid"])
        self.assertTrue(submitted["tty"].startswith("/dev/pts/"))
        self.assertEqual(started["terminal_fds"], [])
        self.assertEqual(started["stdin"], "/dev/null")
        self.assertEqual(started["boot_id"], BOOT_ID.read_text().strip())
        server = f.server()
        handshake = json.loads((f.operation / "supervisor.json").read_text())
        self.assert_seals(f, handshake)
        self.assertEqual(handshake["boot_id"], BOOT_ID.read_text().strip())
        supervisor = process(handshake["pid"])
        self.assertIsNotNone(supervisor)
        f.identities.append(supervisor)
        descriptors = Path(f"/proc/{supervisor['pid']}/fd")
        self.assertEqual(os.readlink(descriptors / "0"), "/dev/null")
        self.assertEqual(os.readlink(descriptors / "1"), str(f.operation / "run.log"))
        self.assertEqual(os.readlink(descriptors / "2"), str(f.operation / "run.log"))
        pane_fds = [fd for fd in descriptors.iterdir()
                    if os.readlink(fd).startswith("/dev/pts/")]
        self.assertTrue(pane_fds, "Supervisor must retain a real pane FD while logging")
        for fd in pane_fds:
            info = Path(f"/proc/{supervisor['pid']}/fdinfo/{fd.name}").read_text()
            flags = int(next(line.split()[1] for line in info.splitlines()
                             if line.startswith("flags:")), 8)
            self.assertTrue(flags & os.O_CLOEXEC, "Pane keeper must not reach a checkpoint")
        lost_status = wrapper.disconnect()  # Actual last master close, not os.kill(SIGHUP).
        self.assertTrue(os.WIFSIGNALED(lost_status), lost_status)
        self.assertEqual(os.WTERMSIG(lost_status), signal.SIGHUP)
        disconnected_at = time.monotonic()
        self.assertTrue(alive(started))
        self.assertTrue(alive(server))
        self.assertFalse((f.control / "check-finished.json").exists())
        reservation_bytes = (f.operation / "reservation.json").read_bytes()
        duplicate = f.invoke("--launch")
        self.assertNotEqual(duplicate.returncode, 0, duplicate.stdout)
        self.assertEqual((f.operation / "reservation.json").read_bytes(), reservation_bytes)
        self.assertEqual([row["action"] for row in f.calls()], ["--check"])
        f.release_preflight()
        finished = f.marker("check-finished.json")
        self.assertGreater(finished["finished_monotonic"], disconnected_at)
        status = f.final_status()
        self.assertEqual(status["status"], "verified", status)
        self.assertEqual(status["exit_code"], 0, status)
        self.assert_seals(f, status)
        f.marker("inert-run-crossed.json")
        self.assertEqual([row["action"] for row in f.calls()],
                         ["--check", "--run", "--verify-complete"])
        self.assertTrue(all(row["terminal_fds"] == [] for row in f.calls()))
        self.assertTrue(all(row["science_sha256"] == f.science_digest for row in f.calls()))
        log = (f.operation / "run.log").read_text()
        self.assertIn("--check start", log)
        self.assertIn("--check verified exit", log)
        self.assertIn("--run verified exit", log)
        self.assertIn("--verify-complete verified exit", log)
        exported = json.loads((f.operation / "export-allowlist.json").read_text())
        self.assert_seals(f, exported)
        self.assertEqual({path.name for path in f.root.iterdir()}, set(FILES))
        self.assertEqual([row["path"] for row in exported["files"]],
                         [f"runs/{SCIENCE}/{name}" for name in FILES])
        for row in exported["files"]:
            self.assertEqual(row["sha256"], sha(f.deployment / row["path"]))
        receipt = json.loads((f.root / "receipt.json").read_text())
        self.assertTrue(receipt["not_scientific_output"])
        self.assertEqual(status["attempt_id"], receipt["attempt_id"])
        self.assertEqual(exported["attempt_id"], receipt["attempt_id"])
        self.assertEqual(status["receipt_sha256"], sha(f.root / "receipt.json"))
        self.assertEqual(exported["receipt_sha256"], status["receipt_sha256"])
        self.assertNotEqual(f.invoke("--launch").returncode, 0)
        self.assertEqual(len(f.calls()), 3)
        self.assert_untouched(f)

    def test_killing_only_private_tmux_server_keeps_real_hup_fatal_and_claim_permanent(self):
        f = Fixture(self)
        dispatched = f.invoke("--launch")
        self.assertEqual(dispatched.returncode, 0, dispatched.stderr)
        started = f.marker("check-started.json")
        server = f.server()
        claim = (f.operation / "reservation.json").read_bytes()
        # Signal only this fixture's exact real server PID; no supervisor signal.
        os.kill(server["pid"], signal.SIGTERM)
        status = f.final_status()
        self.assertEqual(status["status"], "failed", status)
        self.assertEqual(status["stage"], "preflight", status)
        self.assertEqual(status["exit_code"], 129, status)
        self.assertEqual(status["error"], "Supervisor interrupted by signal 1")
        self.assert_seals(f, status)
        self.assert_stopped(started, server)
        self.assertFalse((f.control / "check-finished.json").exists())
        self.assertFalse((f.control / "inert-run-crossed.json").exists())
        self.assertFalse(f.root.exists())
        self.assertFalse((f.operation / "export-allowlist.json").exists())
        self.assertNotEqual(f.invoke("--launch").returncode, 0)
        self.assertEqual((f.operation / "reservation.json").read_bytes(), claim)
        self.assertEqual([row["action"] for row in f.calls()], ["--check"])
        self.assert_untouched(f)

    def test_one_shortened_watchdog_kills_owned_child_and_descendant_without_retry(self):
        f = Fixture(self, watchdog=3, block_run=True)
        unrelated = subprocess.Popen([sys.executable, "-I", "-B", "-c",
                                      "import signal; signal.pause()"], start_new_session=True)
        def stop_unrelated():
            if unrelated.poll() is None:
                unrelated.kill()
            unrelated.wait(timeout=2)
        self.addCleanup(stop_unrelated)
        dispatched = f.invoke("--launch")
        self.assertEqual(dispatched.returncode, 0, dispatched.stderr)
        f.marker("check-started.json")
        reservation = json.loads((f.operation / "reservation.json").read_text())
        # Spend half the existing whole-job budget behind the preflight gate.
        # A watchdog incorrectly restarted for --run will miss the bound below.
        wait_for(lambda: time.monotonic() >= reservation["deadline_monotonic"] - 1.5,
                 "preflight's share of the single whole-job deadline", timeout=3)
        f.release_preflight()
        checkpoint = f.marker("run-blocked.json")
        child = f.marker("child.json")
        descendant = f.marker("grandchild.json")
        self.assertNotEqual(checkpoint["pid"], child["pid"])
        self.assertNotEqual(child["pid"], descendant["pid"])
        self.assertEqual(checkpoint["pgid"], checkpoint["pid"])
        self.assertEqual(child["pgid"], checkpoint["pid"])
        self.assertEqual(descendant["pgid"], checkpoint["pid"])
        status = f.final_status()
        self.assertLess(time.monotonic(), reservation["deadline_monotonic"] + 0.75,
                        "The watchdog must not restart its budget for the run stage")
        self.assertEqual(status["status"], "failed", status)
        self.assertEqual(status["stage"], "run", status)
        self.assertEqual(status["exit_code"], 124, status)
        self.assert_seals(f, status)
        self.assert_stopped(checkpoint, child, descendant)
        self.assertIsNone(unrelated.poll(), "Watchdog must not kill an unrelated session")
        self.assertFalse(f.root.exists())
        self.assertFalse((f.operation / "export-allowlist.json").exists())
        self.assertNotEqual(f.invoke("--launch").returncode, 0)
        self.assertEqual([row["action"] for row in f.calls()], ["--check", "--run"])
        self.assert_untouched(f)

    def test_ambiguous_predecessor_status_claim_or_old_attempt_refuses_before_dispatch(self):
        f = Fixture(self)
        reservation_path = f.prior / "reservation.json"
        status_path = f.prior / "status.json"
        original_reservation = reservation_path.read_bytes()
        original_status = status_path.read_bytes()
        mutations = (
            ("not-failed-preflight", status_path, {"stage": "run"}),
            ("not-genuine-hup", status_path, {"exit_code": 0}),
            ("wrong-science", status_path, {"stage_sha256": "0" * 64}),
            ("ambiguous-claim", reservation_path, {"token": "b" * 32}),
        )
        for name, path, update in mutations:
            with self.subTest(name=name):
                value = json.loads(path.read_text())
                value.update(update)
                write_json(path, value)
                try:
                    result = f.invoke("--launch")
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(f.operation.exists())
                    self.assertEqual(f.calls(), [])
                finally:
                    reservation_path.write_bytes(original_reservation)
                    status_path.write_bytes(original_status)
        for root in (f.old_deployment / "runs" / SCIENCE, f.original / "runs" / SCIENCE):
            with self.subTest(old_attempt=str(root)):
                root.mkdir(parents=True)
                try:
                    result = f.invoke("--launch")
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(f.operation.exists())
                    self.assertEqual(f.calls(), [])
                finally:
                    root.rmdir()
        with self.subTest(missing_start_claim=True):
            (f.prior / "job-started").rmdir()
            try:
                result = f.invoke("--launch")
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertFalse(f.operation.exists())
                self.assertEqual(f.calls(), [])
            finally:
                (f.prior / "job-started").mkdir()
        log_path = f.prior / "run.log"
        original_log = log_path.read_bytes()
        for invalid_log in ("", "1796361059.123 --check start\n1796361060.123 --run start\n",
                            "1796361059.123 --check start\n1796361060.123 --check verified exit\n"):
            with self.subTest(ambiguous_prior_log=invalid_log):
                log_path.write_text(invalid_log, encoding="utf-8")
                try:
                    result = f.invoke("--launch")
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(f.operation.exists())
                    self.assertEqual(f.calls(), [])
                finally:
                    log_path.write_bytes(original_log)
        for name in ("run.json", "verify.json", "export-allowlist.json"):
            with self.subTest(old_scoring_or_export=name):
                path = f.prior / name
                write_json(path, {"inert_fixture_only": True})
                try:
                    result = f.invoke("--launch")
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(f.operation.exists())
                    self.assertEqual(f.calls(), [])
                finally:
                    path.unlink()
        self.assert_untouched(f)


if __name__ == "__main__":
    unittest.main()
