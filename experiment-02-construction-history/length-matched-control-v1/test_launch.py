"""CPU-only synthetic operational fixtures. No weights, credentials or host access.

Real tmux tests run the production launch logic in a separately sealed, explicitly
inert fixture with short literal deadlines. They never prepare a study release or
run a scientific checkpoint. Missing real tmux is a failing prerequisite, not a skip.
Run: python -B -m unittest discover -s length-matched-control-v1 -p test_launch.py
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from decimal import Decimal
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import pty
import shutil
import signal
import subprocess
import stat
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

RUN_ID = "length-matched-control-v1"
SOURCE = Path(__file__).parent / "launch.sh"
FILES = ("start.json", "identity.json", "diagnostics.json", "attempts.jsonl", "scores.jsonl",
         "thermal.jsonl", "result.json", "receipt.json")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def rehash_synthetic_export(directory):
    """Rehash inert fixture artifacts, including their synthetic receipt."""
    science = directory / "science"
    receipt = json.loads((science / "receipt.json").read_text())
    assert receipt["fixture_only"] is True
    receipt["files_sha256"] = {name: sha(science / name) for name in FILES if name != "receipt.json"}
    dump(science / "receipt.json", receipt)
    manifest = json.loads((directory / "export-manifest.json").read_text())
    manifest["files_sha256"] = {name: sha(directory / name) for name in manifest["files_sha256"]}
    dump(directory / "export-manifest.json", manifest)
    hashes = dict(manifest["files_sha256"], **{"export-manifest.json": sha(directory / "export-manifest.json")})
    (directory / "public-output.sha256").write_text(
        "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)), encoding="ascii")


def load_module(path):
    name = "_synthetic_launch_" + str(time.monotonic_ns())
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def short_source(source):
    """Change only literal timing constants in a disposable synthetic copy."""
    replacements = {"WHOLE_JOB_SECONDS": 30, "EXPORT_RESERVE_SECONDS": 3,
                    "VERIFY_RESERVE_SECONDS": 1, "TERM_SECONDS": 0.1, "KILL_SECONDS": 0.2}
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in replacements):
            key = node.targets[0].id
            lines[node.lineno - 1:node.end_lineno] = [f"{key} = {replacements[key]!r}\n"]
    return "".join(lines)


# These are intentionally NOT scientific outputs. No production scorer, release,
# torch, model, GPU, network, hidden tests, historical results or credentials exist
# anywhere in the fixture. All fixture payloads carry an explicit synthetic label.
RELEASE = '''"""INERT synthetic fixture release; never valid for a study."""
import json
from pathlib import Path

def verify_payload(root, pin):
    value = json.loads((Path(root) / "length-matched-control-v1/freeze.json").read_text())
    assert value["fixture_only"] is True
    return value

load_freeze = verify_payload
'''
ESCAPED = r'''import json, os, signal, sys, time
# Double-fork and setsid intentionally escape both the checkpoint's process group
# and its direct ancestry. The production watchdog must adopt this orphan.
pid = os.fork()
if pid:
    os._exit(0)
os.setsid()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
fields = open('/proc/self/stat').read().rsplit(')', 1)[1].split()
with open(sys.argv[1], 'w') as f:
    json.dump({'pid': os.getpid(), 'start_ticks': int(fields[19]), 'state': fields[0]}, f)
while True:
    time.sleep(0.02)
'''
CHECKPOINT = r'''"""INERT CPU checkpoint: NO SCIENTIFIC RESULT OR INFERENCE."""
import argparse, hashlib, json, os, pathlib, subprocess, sys, time
C = pathlib.Path(os.environ['MATCHED_LAUNCH_FIXTURE_CONTROL'])
FILES = __FILES__
p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
for a in ('--check', '--run', '--verify-complete'):
    g.add_argument(a, action='store_true')
p.add_argument('--expect-stage-sha256', required=True)
p.add_argument('--output-root')
a = p.parse_args()
assert os.environ['HF_HUB_OFFLINE'] == '1'
assert os.environ['TRANSFORMERS_OFFLINE'] == '1'
assert os.environ['HOST_IDENTITY_SENTINEL'] == 'unchanged-synthetic-host-env'
assert os.environ['EXP'] == str(C / 'original')
assert os.environ['HF_HOME'] == str(C / 'cache')
assert os.environ['HF_HUB_CACHE'] == str(C / 'cache/hub')
def dump(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + '\n')
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if a.check:
    assert os.environ['USE_TORCH'] == '0'
    assert 'EXP02_MATCHED_SUPERVISOR_TOKEN' not in os.environ
    # CPU check is truly read-only, even in this fixture.
    print(json.dumps({'fixture_only': True, 'checked': True}))
elif a.run:
    assert os.environ['USE_TORCH'] == '1', 'legacy CPU USE_TORCH leaked into paid child'
    reservation = json.loads((pathlib.Path(os.environ['OPS']) / 'length-matched-control-v1/reservation.json').read_text())
    assert os.environ['EXP02_MATCHED_SUPERVISOR_TOKEN'] == reservation['token']
    out = pathlib.Path(a.output_root)
    out.mkdir(parents=True)
    operation = pathlib.Path(os.environ['OPS']) / 'length-matched-control-v1'
    fields = ('pid', 'ppid', 'pgid', 'start_ticks')
    identities = {
        role + '_identity': {key: json.loads((operation / (role + '.json')).read_text())['identity'][key]
                             for key in fields}
        for role in ('supervisor', 'watchdog')}
    dump(out / 'start.json', {
        'fixture_only': True, 'run_id': 'length-matched-control-v1',
        'binding': {'stage_sha256': a.expect_stage_sha256},
        'authorization': {'run_id': 'length-matched-control-v1', 'stage_sha256': a.expect_stage_sha256,
                          'operation_token': reservation['token'], 'approval_sha256': reservation['approval_sha256'],
                          **identities}})
    (out / 'attempts.jsonl').write_text('{"fixture_only":true,"state":"started"}\n')
    subprocess.Popen([sys.executable, '-I', '-B', '-c', __ESCAPED__, str(C / 'escaped.json')],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, start_new_session=True)
    dump(C / 'run-started.json', {'fixture_only': True, 'pid': os.getpid()})
    while not (C / 'release').exists():
        time.sleep(0.02)
    for name in FILES:
        if name not in ('receipt.json', 'start.json'):
            dump(out / name, {'fixture_only': True, 'artifact': name, 'not_scientific_result': True})
    dump(out / 'receipt.json', {'fixture_only': True, 'files_sha256': {
        name: sha(out / name) for name in FILES if name != 'receipt.json'}})
    print(json.dumps({'fixture_only': True, 'finished': True}))
else:
    assert os.environ['USE_TORCH'] == '0'
    assert 'EXP02_MATCHED_SUPERVISOR_TOKEN' not in os.environ
    out = pathlib.Path(a.output_root)
    assert {x.name for x in out.iterdir()} == set(FILES), 'not exact flat scientific fixture'
    receipt = json.loads((out / 'receipt.json').read_text())
    assert receipt['fixture_only'] is True
    assert receipt['files_sha256'] == {name: sha(out / name) for name in FILES if name != 'receipt.json'}
    print(json.dumps({'fixture_only': True, 'verified_complete': True}))
'''


class Fixture:
    def __init__(self, owner, *, seconds=25):
        self.temp = tempfile.TemporaryDirectory(prefix="mops-")
        self.base = Path(self.temp.name)
        owner.addCleanup(self.close)
        self.root, self.ops, self.control = self.base / "e", self.base / "o", self.base / "c"
        self.stage = self.root / RUN_ID
        for path in (self.stage, self.ops, self.control / "cache/hub", self.control / "original"):
            path.mkdir(parents=True)
        self.launcher = self.stage / "launch.sh"
        self.launcher.write_text(short_source(SOURCE.read_text()), encoding="utf-8")
        self.module = load_module(self.launcher)
        self.launcher.chmod(0o755)
        checkpoint = CHECKPOINT.replace(
            "__FILES__", repr(FILES)).replace("__ESCAPED__", repr(ESCAPED))
        (self.stage / "checkpoint.py").write_text(checkpoint, encoding="utf-8")
        (self.stage / "release.py").write_text(RELEASE, encoding="utf-8")
        for name in self.module.PAYLOAD_FILES:
            if not (self.stage / name).exists():
                (self.stage / name).write_text('{"fixture_only":true}\n', encoding="utf-8")
        dump(self.stage / "freeze.json", {
            "fixture_only": True,
            "files": {f"{RUN_ID}/{name}": {"sha256": sha(self.stage / name)}
                      for name in self.module.PAYLOAD_FILES},
            "external_dependencies_sha256": {},
        })
        self.pin = sha(self.stage / "freeze.json")
        self.op = self.ops / RUN_ID
        self.socket = self.op / "tmux.sock"
        self.output = self.root / "runs" / RUN_ID
        self.export = self.op / "public-export"
        self.approval = self.base / "original-approval.json"
        mounts = []
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            raw = line.split(" - ", 1)[0].split()[4]
            mount = Path(raw.replace("\\040", " ").replace("\\134", "\\"))
            if self.base.is_relative_to(mount):
                mounts.append(mount)
        mount = max(mounts, key=lambda path: len(path.parts))
        actual = self.module._mount(mount)
        now = int(time.time())
        self.approved = {
            "schema": RUN_ID + "-approval-v1", "approval_id": "INERT-SYNTHETIC-NOT-A-STUDY-AUTHORIZATION",
            "stage_sha256": self.pin, "deployment_root": str(self.root), "hostname": self.module.socket.gethostname(),
            "host_boot_id": self.module._boot(), "host_machine_id_sha256": sha("/etc/machine-id"),
            "python_executable": sys.executable, "volume_mount": str(mount),
            "volume_source": actual["source"], "volume_fstype": actual["fstype"],
            "hf_home": str(self.control / "cache"), "hf_hub_cache": str(self.control / "cache/hub"),
            "stop_owner": "synthetic fixture; no allocation exists", "export_owner": "synthetic fixture",
            "rate_evidence": "synthetic arithmetic only; no provider, charge or permission",
            "approved_at_unix": now - 1, "expires_at_unix": now + 60, "accounting_as_of_unix": now - 3600,
            "job_deadline_unix": now + seconds, "provider_stop_by_unix": now + seconds + 600,
            "budget_usd": "100", "accrued_usd": "0.50", "gpu_usd_per_hour": "1.41",
            "volume_usd_per_hour": "0.04", "ip_usd_per_hour": "0.01", "other_usd_per_hour": "0.02",
            "authorized_scientific_cells": 504, "authorized_diagnostic_forwards": 20,
        }
        dump(self.approval, self.approved)
        self.env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH")
                    if key in os.environ}
        self.env.update(OPS=str(self.ops), EXP=str(self.control / "original"),
                        HF_HOME=str(self.control / "cache"), HF_HUB_CACHE=str(self.control / "cache/hub"),
                        HOST_IDENTITY_SENTINEL="unchanged-synthetic-host-env", USE_TORCH="0",
                        MATCHED_LAUNCH_FIXTURE_CONTROL=str(self.control),
                        PYTHONDONTWRITEBYTECODE="1", TERM="xterm-256color")
        self.pty_pid = self.pty_fd = None

    def command(self, action):
        command = [sys.executable, "-I", "-B", str(self.launcher), action, "--expect-stage-sha256", self.pin]
        if action in ("--launch", "--verify-export"):
            command.extend(("--approval", str(self.approval)))
        if action == "--verify-export":
            command.extend(("--export-root", str(self.export)))
        return command

    def invoke(self, action):
        return subprocess.run(self.command(action), cwd=self.root, env=self.env, capture_output=True,
                              text=True, timeout=10)

    def read(self, path):
        try:
            return json.loads(Path(path).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def wait(self, probe, label, timeout=9):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            value = probe()
            if value:
                return value
            time.sleep(0.01)
        log = (self.op / "run.log").read_text() if (self.op / "run.log").exists() else "no job log"
        raise AssertionError(f"Timed out: {label}; {log}")

    def marker(self, name):
        return self.wait(lambda: self.read(self.control / name), name)

    def launched(self):
        result = self.invoke("--launch")
        if result.returncode:
            raise AssertionError(result.stderr)
        self.marker("run-started.json")
        self.escaped = self.marker("escaped.json")
        return result

    def archived(self):
        self.wait(lambda: (self.op / "archive.json").is_file(), "public archive")
        return self.read(self.op / "status.json")

    def stopped(self, identity):
        self.wait(lambda: not self.module._same(identity), "owned escaped descendant exit")

    def terminal_submit(self):
        pid, master = pty.fork()
        if pid == 0:
            try:
                result = self.invoke("--launch")
                dump(self.control / "submitter.json", {"returncode": result.returncode,
                     "stdout": result.stdout, "stderr": result.stderr, "isatty": os.isatty(0)})
                while True:
                    signal.pause()
            finally:
                os._exit(1)
        self.pty_pid, self.pty_fd = pid, master
        submitted = self.marker("submitter.json")
        if submitted["returncode"]:
            raise AssertionError(submitted)
        self.marker("run-started.json")
        self.escaped = self.marker("escaped.json")
        return submitted

    def disconnect(self):
        os.close(self.pty_fd)
        self.pty_fd = None
        _, status = os.waitpid(self.pty_pid, 0)
        self.pty_pid = None
        return status

    def close(self):
        if self.pty_fd is not None:
            self.disconnect()
        if self.socket.exists() and shutil.which("tmux"):
            subprocess.run(["tmux", "-S", str(self.socket), "kill-server"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        # Fixture cleanup targets ONLY identities created by this disposable test.
        record = self.read(self.control / "escaped.json")
        if record and self.module._same(record):
            self.module._signal_identity(record, signal.SIGKILL)
        self.temp.cleanup()


class ContractTests(unittest.TestCase):
    def test_create_only_handshake_is_atomic_durable_and_replay_safe(self):
        module = load_module(SOURCE)
        with tempfile.TemporaryDirectory(prefix="handshake-") as directory:
            path = Path(directory) / "watchdog.json"
            value = {"fixture_only": True, "token": "a" * 32, "payload": list(range(10000))}
            real_fsync = os.fsync
            observed = []

            def observe_before_publication(fd):
                if stat.S_ISREG(os.fstat(fd).st_mode):
                    # Deterministically observe the reader-visible name after
                    # writing but before durability/publication, without racing.
                    observed.append(path.exists())
                    self.assertFalse(path.exists(), "Reader can see an in-progress handshake")
                return real_fsync(fd)

            with patch.object(module.os, "fsync", side_effect=observe_before_publication):
                module._write(path, value)
            self.assertEqual(observed, [False])
            self.assertEqual(module._json(path), value)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                module._write(path, {"fixture_only": True, "replay": True})
            self.assertEqual(path.read_bytes(), before)

    def test_real_pidfd_self_probe_and_owned_child_kill(self):
        module = load_module(SOURCE)
        module._signal_identity(module._identity(os.getpid()), 0)
        child = subprocess.Popen([sys.executable, "-I", "-B", "-c", "import time; time.sleep(10)"],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
        identity = module._identity(child.pid)
        try:
            module._signal_identity(identity, signal.SIGKILL)
            self.assertEqual(child.wait(timeout=2), -signal.SIGKILL)
        finally:
            if child.poll() is None:
                module._signal_identity(identity, signal.SIGKILL)
                child.wait(timeout=2)

    def test_default_help_has_no_process_socket_or_write(self):
        module = load_module(SOURCE)
        output = io.StringIO()
        with patch.object(module.subprocess, "run", side_effect=AssertionError("process")), \
             patch.object(module.socket, "socket", side_effect=AssertionError("socket")), \
             patch.object(module.os, "open", side_effect=AssertionError("write/open")), redirect_stdout(output):
            self.assertEqual(module.main([]), 0)
        self.assertIn("does not stop billing", output.getvalue())

    def test_check_authenticates_before_executing_and_is_read_only(self):
        f = Fixture(self)
        before = {str(path.relative_to(f.base)): sha(path) for path in f.base.rglob("*") if path.is_file()}
        result = f.invoke("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        after = {str(path.relative_to(f.base)): sha(path) for path in f.base.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(f.op.exists())
        (f.stage / "checkpoint.py").write_text("raise AssertionError('UNAUTHENTICATED EXECUTION')\n")
        result = f.invoke("--check")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Frozen payload differs", result.stderr)
        self.assertFalse(f.op.exists())

    def test_budget_includes_accrual_volume_ip_and_stop_lag(self):
        f = Fixture(self)
        now = int(time.time())
        accounting = f.module._accounting(f.approved, now)
        self.assertEqual(Decimal(accounting["all_in_usd_per_hour"]), Decimal("1.48"))
        self.assertGreaterEqual(Decimal(accounting["accrued_usd"]), Decimal("1.98"))
        f.approved["budget_usd"] = "1.99"
        dump(f.approval, f.approved)
        with self.assertRaisesRegex(ValueError, "accrued/projected"):
            f.module._approval(f.approval, f.pin, at=now)

    def test_absolute_deadline_headroom_and_fresh_approval(self):
        for change in ({"provider_stop_by_unix": int(time.time()) + 30},
                       {"job_deadline_unix": int(time.time()) + 3601},
                       {"expires_at_unix": int(time.time()) - 2},
                       {"accounting_as_of_unix": int(time.time()) + 1}):
            with self.subTest(change=change):
                f = Fixture(self)
                f.approved.update(change)
                dump(f.approval, f.approved)
                with self.assertRaises(ValueError):
                    f.module._approval(f.approval, f.pin)

    def test_mismatched_actual_mount_fails_before_reservation(self):
        f = Fixture(self)
        f.approved["volume_source"] += "-not-actual"
        dump(f.approval, f.approved)
        result = f.invoke("--launch")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Actual host, mount", result.stderr)
        self.assertFalse(f.op.exists())

    def test_only_exact_new_stage_allocation_is_authorized(self):
        f = Fixture(self)
        at = f.approved["approved_at_unix"] + 1
        for scientific, diagnostic in ((1008, 12), (504, 19), (503, 20), (True, 20), (504, True)):
            with self.subTest(scientific=scientific, diagnostic=diagnostic):
                value = dict(f.approved, authorized_scientific_cells=scientific,
                             authorized_diagnostic_forwards=diagnostic)
                dump(f.approval, value)
                with self.assertRaisesRegex(ValueError, "schema/allocation"):
                    f.module._approval(f.approval, f.pin, at=at)
        self.assertFalse(f.op.exists())

    def test_actual_explicit_rate_is_not_reused_from_old_host(self):
        f = Fixture(self)
        at = f.approved["approved_at_unix"] + 1
        value = dict(f.approved, gpu_usd_per_hour="2.17")
        dump(f.approval, value)
        self.assertEqual(f.module._approval(f.approval, f.pin, at=at), value)
        for rate in ("0", "-1", "NaN", "Infinity"):
            with self.subTest(rate=rate):
                dump(f.approval, dict(value, gpu_usd_per_hour=rate))
                with self.assertRaises(ValueError):
                    f.module._approval(f.approval, f.pin, at=at)
        self.assertFalse(f.op.exists())

    def test_production_deadline_and_stop_headroom_are_absolute(self):
        f = Fixture(self)
        production = load_module(SOURCE)
        at = f.approved["approved_at_unix"] + 1
        value = dict(f.approved, job_deadline_unix=at + 3600, provider_stop_by_unix=at + 4200)
        dump(f.approval, value)
        self.assertEqual(production._approval(f.approval, f.pin, at=at), value)
        for change in ({"job_deadline_unix": at + 3601, "provider_stop_by_unix": at + 4201},
                       {"provider_stop_by_unix": at + 4199}):
            with self.subTest(change=change):
                dump(f.approval, dict(value, **change))
                with self.assertRaisesRegex(ValueError, "deadline/stop headroom"):
                    production._approval(f.approval, f.pin, at=at)

    def test_no_direct_run_or_launch_without_explicit_approval(self):
        f = Fixture(self)
        commands = [f.command("--run"), f.command("--launch")[:-2]]
        for command in commands:
            with self.subTest(command=command):
                result = subprocess.run(command, cwd=f.root, env=f.env, capture_output=True,
                                        text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(f.op.exists())
                self.assertFalse(f.output.exists())

    def test_authenticates_outcome_blind_payload_before_cpu_check(self):
        for name in ("PROTOCOL.md", "analysis_plan.py", "corpus.txt", "diagnostics.py", "audit.json"):
            with self.subTest(name=name):
                f = Fixture(self)
                (f.stage / name).unlink()
                result = f.invoke("--check")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(f.op.exists())
                self.assertFalse(f.output.exists())


class RealTmuxTests(unittest.TestCase):
    def test_complete_science_cannot_move_between_valid_operations(self):
        donor, recipient = Fixture(self), Fixture(self)
        self.assertEqual(donor.pin, recipient.pin)
        for fixture in (donor, recipient):
            (fixture.control / "release").touch()
            fixture.launched()
            self.assertEqual(fixture.archived()["status"], "complete")
            valid = fixture.invoke("--verify-export")
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertEqual(json.loads(valid.stdout)["status"], "verified-complete")
        self.assertNotEqual(donor.read(donor.op / "reservation.json")["token"],
                            recipient.read(recipient.op / "reservation.json")["token"])
        # Both source science directories independently verified successfully,
        # with byte-identical staged executables and distinct authorized tmux jobs.
        shutil.copytree(donor.export / "science", recipient.export / "science", dirs_exist_ok=True)
        rehash_synthetic_export(recipient.export)
        result = recipient.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Scientific operation authorization differs", result.stderr)

    def test_rehashed_complete_authorization_must_match_operation_records(self):
        fixture = Fixture(self)
        (fixture.control / "release").touch()
        fixture.launched()
        self.assertEqual(fixture.archived()["status"], "complete")
        original = fixture.export
        paths = [
            ("authorization", "operation_token"), ("authorization", "approval_sha256"),
            ("authorization", "stage_sha256"), ("binding", "stage_sha256"),
            *[("authorization", role + "_identity", field)
              for role in ("supervisor", "watchdog") for field in ("pid", "ppid", "pgid", "start_ticks")],
        ]
        for index, fields in enumerate(paths):
            with self.subTest(fields=fields):
                fixture.export = fixture.base / f"mismatch-{index}"
                shutil.copytree(original, fixture.export)
                start = fixture.read(fixture.export / "science/start.json")
                cursor = start
                for field in fields[:-1]:
                    cursor = cursor[field]
                previous = cursor[fields[-1]]
                cursor[fields[-1]] = (previous + 1 if type(previous) is int else
                                     ("0" if previous[0] != "0" else "1") + previous[1:])
                dump(fixture.export / "science/start.json", start)
                rehash_synthetic_export(fixture.export)
                result = fixture.invoke("--verify-export")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Scientific operation authorization differs", result.stderr)
        for role in ("supervisor", "watchdog"):
            with self.subTest(record=role):
                fixture.export = fixture.base / ("unbound-" + role)
                shutil.copytree(original, fixture.export)
                path = fixture.export / ("ops-" + role + ".json")
                record = fixture.read(path)
                token = record["token"]
                record["token"] = ("0" if token[0] != "0" else "1") + token[1:]
                dump(path, record)
                rehash_synthetic_export(fixture.export)
                result = fixture.invoke("--verify-export")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("operational binding differs", result.stderr)
        fixture.export = original
        valid = fixture.invoke("--verify-export")
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertEqual(json.loads(valid.stdout)["status"], "verified-complete")

    @classmethod
    def setUpClass(cls):
        if not sys.platform.startswith("linux") or not shutil.which("tmux"):
            raise RuntimeError("Real local tmux and Linux /proc are required; no fake/skip gate")
        module = load_module(SOURCE)
        module._signal_identity(module._identity(os.getpid()), 0)

    def test_disconnect_preserves_job_cleans_orphan_and_verifies_mirrored_export(self):
        f = Fixture(self)
        submitted = f.terminal_submit()
        self.assertTrue(submitted["isatty"])
        status = f.disconnect()  # Actual last controlling PTY-master close, not a simulated signal.
        self.assertTrue(os.WIFSIGNALED(status))
        self.assertEqual(os.WTERMSIG(status), signal.SIGHUP)
        reservation = (f.op / "reservation.json").read_bytes()
        duplicate = f.invoke("--launch")
        self.assertNotEqual(duplicate.returncode, 0)
        self.assertEqual((f.op / "reservation.json").read_bytes(), reservation)
        (f.control / "release").touch()
        terminal = f.archived()
        self.assertEqual(terminal["status"], "complete", terminal)
        f.stopped(f.escaped)
        receipt = f.read(f.op / "archive.json")
        self.assertEqual(receipt["sha256"], sha(f.op / "public-export.tar"))
        self.assertLessEqual(receipt["archived_at_unix"], f.approved["job_deadline_unix"])
        # Move a public copy away from the operation: verifier must not depend on
        # host cache paths or the original run directory for scientific verification.
        mirror = f.base / "mirror"
        mirror.mkdir()
        with tarfile.open(f.op / "public-export.tar") as archive:
            archive.extractall(mirror, filter="data")
        self.assertEqual({path.name for path in (mirror / "science").iterdir()}, set(FILES))
        shutil.rmtree(f.output)
        f.export = mirror
        result = f.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "verified-complete")
        (mirror / "science/scores.jsonl").write_text('{"fixture_only":true,"corrupted":true}\n')
        result = f.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum differs", result.stderr)

    def test_deadline_terminates_fresh_and_escaped_groups_and_preserves_partial(self):
        f = Fixture(self, seconds=7)
        f.launched()
        terminal = f.archived()
        self.assertEqual(terminal["status"], "incomplete", terminal)
        f.stopped(f.escaped)
        self.assertFalse((f.export / "science/receipt.json").exists())
        result = f.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["scientific_complete"])
        (f.export / "science/attempts.jsonl").write_text("corrupt partial\n")
        result = f.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum differs", result.stderr)
        # Even recomputed transport hashes cannot turn a failed synthetic run
        # into a clean exit. No real result or certificate is involved here.
        exit_record = f.read(f.export / "ops-exit.json")
        exit_record["clean_exit"] = True
        dump(f.export / "ops-exit.json", exit_record)
        manifest = f.read(f.export / "export-manifest.json")
        manifest["files_sha256"] = {name: sha(f.export / name) for name in manifest["files_sha256"]}
        dump(f.export / "export-manifest.json", manifest)
        hashes = dict(manifest["files_sha256"], **{"export-manifest.json": sha(f.export / "export-manifest.json")})
        (f.export / "public-output.sha256").write_text(
            "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)), encoding="ascii")
        result = f.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("completion claims disagree", result.stderr)
        duplicate = f.invoke("--launch")
        self.assertNotEqual(duplicate.returncode, 0)

    def test_supervisor_sigkill_leaves_watchdog_to_kill_escaped_descendants(self):
        f = Fixture(self)
        f.launched()
        worker = f.wait(lambda: f.read(f.op / "supervisor.json"), "supervisor handshake")["identity"]
        f.module._signal_identity(worker, signal.SIGKILL)
        terminal = f.archived()
        self.assertEqual(terminal["status"], "incomplete", terminal)
        self.assertEqual(terminal["worker_returncode"], 128 + signal.SIGKILL)
        f.stopped(f.escaped)
        self.assertFalse((f.export / "science/receipt.json").exists())
        result = f.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "verified-partial")

    def test_tmux_server_loss_cleans_owned_descendants(self):
        f = Fixture(self)
        f.launched()
        server = subprocess.run(["tmux", "-S", str(f.socket), "display-message", "-p", "#{pid}"],
                                env=f.env, text=True, capture_output=True, check=True, timeout=3)
        identity = f.module._identity(int(server.stdout.strip()))
        f.module._signal_identity(identity, signal.SIGKILL)
        terminal = f.archived()
        self.assertEqual(terminal["status"], "incomplete", terminal)
        f.stopped(f.escaped)
        self.assertFalse((f.export / "science/receipt.json").exists())


if __name__ == "__main__":
    unittest.main()
