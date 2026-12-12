"""Bounded CPU-only operational fixtures; never a scorer or a real host operation.

Real tmux, when exercised, owns only a private socket and synthetic descendants
inside a TemporaryDirectory. No weights, torch, network, remote host or release
preparation is used. Run this file's unittest discovery, not the project suite.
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
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

RUN_ID = "ministral-full-score-v1"
SOURCE = Path(__file__).parent / "launch.sh"
FILES = ("start.json", "identity.json", "attempts.jsonl", "diagnostics.json", "scores.jsonl", "receipt.json")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def load_module(path):
    name = "_synthetic_science_launch_" + str(time.monotonic_ns())
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def short_source(source):
    """Only fixture timing literals change; no production source transformation."""
    replacements = {"WHOLE_JOB_SECONDS": 15, "EXPORT_RESERVE_SECONDS": 1,
                    "VERIFY_RESERVE_SECONDS": 1, "TERM_SECONDS": 0.1, "KILL_SECONDS": 0.2}
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in replacements):
            lines[node.lineno - 1:node.end_lineno] = [f"{node.targets[0].id} = {replacements[node.targets[0].id]!r}\n"]
    return "".join(lines)


RELEASE = '''"""INERT fixture release; never a science or study release."""
import hashlib, json, stat, sys
from pathlib import Path
_CPU_GUARD_INSTALLED = False

def install_cpu_guard():
    global _CPU_GUARD_INSTALLED
    present = {name: value for name, value in tuple(sys.modules.items())
               if name == 'torch' or name.startswith('torch.')}
    if present == {'torch': None}:
        _CPU_GUARD_INSTALLED = True
        return
    if present:
        raise ValueError('CPU guard refuses an imported real torch')
    sys.modules['torch'] = None
    _CPU_GUARD_INSTALLED = True

def verify_payload(root, pin):
    value = json.loads((Path(root) / 'ministral-full-score-v1/freeze.json').read_text())
    assert value['fixture_only'] is True
    for name, entry in value['files'].items():
        path = Path(root) / name
        data = path.read_bytes()
        if (hashlib.sha256(data).hexdigest() != entry['sha256']
                or len(data) != entry['size'] or stat.S_IMODE(path.stat().st_mode) != entry['mode']):
            raise ValueError('Frozen payload differs: ' + name)
    return value

def load_freeze(root, pin):
    assert _CPU_GUARD_INSTALLED and sys.modules['torch'] is None
    return verify_payload(root, pin)
'''
ESCAPED = '''import json, os, signal, sys, time
if os.fork():
    os._exit(0)
os.setsid()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
fields = open('/proc/self/stat').read().rsplit(')', 1)[1].split()
with open(sys.argv[1], 'w') as stream:
    json.dump({'fixture_only': True, 'pid': os.getpid(), 'start_ticks': int(fields[19])}, stream)
while True:
    time.sleep(0.02)
'''
CHECKPOINT = r'''"""INERT CPU fixture: no model, inference or scientific results."""
import argparse, hashlib, importlib.machinery, importlib.util, json, os, pathlib, subprocess, sys, time
C = pathlib.Path(os.environ['FULL_SCORE_LAUNCH_FIXTURE_CONTROL'])
RUN_ID = 'ministral-full-score-v1'
FILES = ('start.json', 'identity.json', 'attempts.jsonl', 'diagnostics.json', 'scores.jsonl', 'receipt.json')
p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
for action in ('--check', '--run', '--verify-complete'):
    g.add_argument(action, action='store_true')
p.add_argument('--expect-stage-sha256', required=True)
p.add_argument('--output-root')
a = p.parse_args()
assert os.environ['HF_HUB_OFFLINE'] == '1'
assert os.environ['TRANSFORMERS_OFFLINE'] == '1'
def dump(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n')
def emit(value):
    print(json.dumps(value, sort_keys=True, separators=(',', ':')))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if a.check:
    assert os.environ['USE_TORCH'] == '0'
    assert 'EXP02_FULL_SCORE_SUPERVISOR_TOKEN' not in os.environ
    while (C / 'hang-check').exists():
        time.sleep(0.02)
    emit({'action':'check','run_id':RUN_ID,'stage_sha256':a.expect_stage_sha256,
          'n_diagnostics':8,'scientific_forwards':1008,'forward_count':1016,'scientific_complete':False,
          'binding':{'stage_sha256':a.expect_stage_sha256,'fixture_only':True},
          'paid_execution_authorized':False})
elif a.run:
    assert os.environ['USE_TORCH'] == '1'
    assert os.environ['HOST_IDENTITY_SENTINEL'] == 'unchanged-synthetic-host-env'
    assert os.environ['EXP'] == str(C / 'original')
    assert os.environ['HF_HOME'] == str(C / 'cache')
    assert os.environ['HF_HUB_CACHE'] == str(C / 'cache/hub')
    root = pathlib.Path(__file__).parent.parent
    path = pathlib.Path(__file__).parent / 'launch.sh'
    loader = importlib.machinery.SourceFileLoader('_fixture_authorizer', str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    launch = importlib.util.module_from_spec(spec)
    loader.exec_module(launch)
    authorization = launch.authorize_checkpoint(root, a.expect_stage_sha256, pathlib.Path(a.output_root))
    assert os.environ['USE_TORCH'] == '1' and 'torch' not in sys.modules
    out = pathlib.Path(a.output_root)
    out.mkdir(parents=True)
    dump(out / 'start.json', {'fixture_only':True,'run_id':RUN_ID,
         'binding':{'stage_sha256':a.expect_stage_sha256,
                    'fixture_only':not (C / 'mismatch-binding').exists()},'authorization':authorization})
    (out / 'attempts.jsonl').write_text('{"fixture_only":true,"state":"started"}\n')
    subprocess.Popen([sys.executable,'-I','-B',str(C / 'escaped.py'),str(C / 'escaped.json')],
                     stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,start_new_session=True)
    dump(C / 'run-started.json', {'fixture_only':True,'pid':os.getpid()})
    while not (C / 'release').exists():
        time.sleep(0.02)
    for name in ('identity.json','diagnostics.json'):
        dump(out / name, {'fixture_only':True,'not_scientific_result':True,'artifact':name})
    (out / 'scores.jsonl').write_text('{"fixture_only":true,"not_scientific_result":true}\n')
    dump(out / 'receipt.json', {'fixture_only':True,'scientific_complete':True,'scientific_forwards':1008,
         'files_sha256':{name:sha(out / name) for name in FILES if name != 'receipt.json'}})
    sys.stdout.write((out / 'receipt.json').read_text())
else:
    assert os.environ['USE_TORCH'] == '0'
    assert 'EXP02_FULL_SCORE_SUPERVISOR_TOKEN' not in os.environ
    out = pathlib.Path(a.output_root)
    assert {path.name for path in out.iterdir()} == set(FILES)
    receipt = json.loads((out / 'receipt.json').read_text())
    assert receipt['fixture_only'] is True
    assert receipt['files_sha256'] == {name:sha(out / name) for name in FILES if name != 'receipt.json'}
    start = json.loads((out / 'start.json').read_text())
    emit({'action':'verify-complete','run_id':RUN_ID,'stage_sha256':a.expect_stage_sha256,
          'approval_sha256':start['authorization']['approval_sha256'],'n_diagnostics':8,
          'scientific_forwards':1008,'receipt_sha256':sha(out / 'receipt.json'),'scientific_complete':True})
'''


class Fixture:
    def __init__(self, owner, *, seconds=12):
        self.temp = tempfile.TemporaryDirectory(prefix="scoreops-")
        self.base = Path(self.temp.name)
        owner.addCleanup(self.close)
        self.root, self.ops, self.control = self.base / "e", self.base / "o", self.base / "c"
        self.stage = self.root / RUN_ID
        for path in (self.stage, self.ops, self.control / "cache/hub", self.control / "original"):
            path.mkdir(parents=True)
        self.launcher = self.stage / "launch.sh"
        self.launcher.write_text(short_source(SOURCE.read_text()), encoding="utf-8")
        self.launcher.chmod(0o755)
        self.module = load_module(self.launcher)
        (self.stage / "checkpoint.py").write_text(CHECKPOINT)
        (self.stage / "release.py").write_text(RELEASE)
        (self.control / "escaped.py").write_text(ESCAPED)
        for name in self.module.PAYLOAD_FILES:
            if not (self.stage / name).exists():
                (self.stage / name).write_text('{"fixture_only":true}\n')
            (self.stage / name).chmod(0o755 if name == "launch.sh" else 0o644)
        dump(self.stage / "freeze.json", {"fixture_only": True,
             "files": {f"{RUN_ID}/{name}": {"sha256": sha(self.stage / name), "size": (self.stage / name).stat().st_size,
                                            "mode": stat.S_IMODE((self.stage / name).stat().st_mode)}
                       for name in self.module.PAYLOAD_FILES}})
        (self.stage / "freeze.json").chmod(0o644)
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
            "schema": RUN_ID + "-approval-v1", "approval_id": "INERT-FIXTURE-NOT-SPENDING-PERMISSION",
            "stage_sha256": self.pin, "deployment_root": str(self.root), "hostname": self.module.socket.gethostname(),
            "host_boot_id": self.module._boot(), "host_machine_id_sha256": sha("/etc/machine-id"),
            "python_executable": sys.executable, "volume_mount": str(mount),
            "volume_source": actual["source"], "volume_fstype": actual["fstype"],
            "hf_home": str(self.control / "cache"), "hf_hub_cache": str(self.control / "cache/hub"),
            "stop_owner": "fixture; no allocation exists", "export_owner": "fixture",
            "rate_evidence": "synthetic arithmetic only; no provider, charge or permission",
            "approved_at_unix": now - 1, "expires_at_unix": now + 60, "accounting_as_of_unix": now - 3600,
            "job_deadline_unix": now + seconds, "provider_stop_by_unix": now + seconds + 600,
            "budget_usd": "100", "accrued_usd": "0.50", "gpu_usd_per_hour": "1.41",
            "volume_usd_per_hour": "0.04", "ip_usd_per_hour": "0.01", "other_usd_per_hour": "0.02",
            "authorized_scientific_cells": 1008, "authorized_diagnostic_forwards": 8}
        dump(self.approval, self.approved)
        self.env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH") if key in os.environ}
        self.env.update(OPS=str(self.ops), EXP=str(self.control / "original"),
                        HF_HOME=str(self.control / "cache"), HF_HUB_CACHE=str(self.control / "cache/hub"),
                        HOST_IDENTITY_SENTINEL="unchanged-synthetic-host-env", USE_TORCH="0",
                        FULL_SCORE_LAUNCH_FIXTURE_CONTROL=str(self.control),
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
        return subprocess.run(self.command(action), cwd=self.root, env=self.env,
                              capture_output=True, text=True, timeout=8)

    def read(self, path):
        try:
            return json.loads(Path(path).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def wait(self, probe, label, timeout=7):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            value = probe()
            if value:
                return value
            time.sleep(0.01)
        log = (self.op / "run.log").read_text() if (self.op / "run.log").exists() else "no job log"
        raise AssertionError(f"Timed out: {label}; {log}")

    def launched(self):
        result = self.invoke("--launch")
        if result.returncode:
            raise AssertionError(result.stderr)
        self.wait(lambda: self.read(self.control / "run-started.json"), "run child")
        self.escaped = self.wait(lambda: self.read(self.control / "escaped.json"), "escaped child")
        return result

    def archived(self):
        self.wait(lambda: (self.op / "archive.json").is_file(), "public archive")
        return self.read(self.op / "status.json")

    def reserve_without_dispatch(self):
        with patch.dict(os.environ, self.env, clear=True), \
             patch.object(self.module.shutil, "which", return_value="/inert-tmux"), \
             patch.object(self.module.subprocess, "run", side_effect=subprocess.TimeoutExpired("fixture", 0.01)):
            with unittest.TestCase().assertRaisesRegex(RuntimeError, "NEVER retry"):
                self.module._launch(self.root, self.pin, self.approval)
        return self.read(self.op / "reservation.json")

    def rehash(self, *, receipt=False):
        if receipt:
            path = self.export / "science/receipt.json"
            value = self.read(path)
            assert value["fixture_only"] is True
            value["files_sha256"] = {name: sha(self.export / "science" / name)
                                    for name in FILES if name != "receipt.json"}
            dump(path, value)
            # A changed receipt must also remain bound to captured real run bytes.
            (self.export / "ops-run.json").write_bytes(path.read_bytes())
            verified = self.read(self.export / "ops-verify.json")
            verified["receipt_sha256"] = sha(path)
            dump(self.export / "ops-verify.json", verified)
        manifest = self.read(self.export / "export-manifest.json")
        manifest["files_sha256"] = {name: sha(self.export / name) for name in manifest["files_sha256"]}
        dump(self.export / "export-manifest.json", manifest)
        hashes = dict(manifest["files_sha256"], **{"export-manifest.json": sha(self.export / "export-manifest.json")})
        (self.export / "public-output.sha256").write_text(
            "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)))

    def close(self):
        if self.pty_fd is not None:
            os.close(self.pty_fd)
            self.pty_fd = None
        if self.pty_pid is not None:
            os.waitpid(self.pty_pid, 0)
            self.pty_pid = None
        if self.socket.exists() and shutil.which("tmux"):
            subprocess.run(["tmux", "-S", str(self.socket), "kill-server"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        record = self.read(self.control / "escaped.json")
        if record and self.module._same(record):
            self.module._signal_identity(record, signal.SIGKILL)
        for module in self.module._RELEASE_MODULES.values():
            if module._CPU_GUARD_INSTALLED and sys.modules.get("torch", ...) is None:
                del sys.modules["torch"]
            sys.modules.pop(module.__name__, None)
        self.temp.cleanup()


class ContractTests(unittest.TestCase):
    def test_create_only_handshake_publishes_after_fsync_and_refuses_replay(self):
        module = load_module(SOURCE)
        with tempfile.TemporaryDirectory(prefix="score-handshake-") as directory:
            path = Path(directory) / "watchdog.json"
            real_fsync = os.fsync
            observed = []
            def before_publication(fd):
                if stat.S_ISREG(os.fstat(fd).st_mode):
                    observed.append(path.exists())
                return real_fsync(fd)
            with patch.object(module.os, "fsync", side_effect=before_publication):
                module._write(path, {"fixture_only": True})
            self.assertEqual(observed, [False])
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                module._write(path, {"replay": True})
            self.assertEqual(path.read_bytes(), before)

    def test_help_does_not_open_write_socket_or_start_process(self):
        module = load_module(SOURCE)
        with patch.object(module.subprocess, "run", side_effect=AssertionError("process")), \
             patch.object(module.socket, "socket", side_effect=AssertionError("socket")), \
             patch.object(module.os, "open", side_effect=AssertionError("open")), redirect_stdout(io.StringIO()):
            self.assertEqual(module.main([]), 0)

    def test_check_is_read_only_and_tamper_stops_before_execution(self):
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

    def test_approval_only_accepts_exact_integer_1008_eight(self):
        f = Fixture(self)
        at = f.approved["approved_at_unix"] + 1
        self.assertEqual(f.module._approval(f.approval, f.pin, at=at), f.approved)
        for study, diagnostic in ((0, 8), (1007, 8), (1009, 8), (1008, 7), (1008, 9), (False, 8), (1008.0, 8), (1008, True), (1008, 8.0)):
            with self.subTest(study=study, diagnostic=diagnostic):
                dump(f.approval, dict(f.approved, authorized_scientific_cells=study,
                                     authorized_diagnostic_forwards=diagnostic))
                with self.assertRaisesRegex(ValueError, "schema/allocation"):
                    f.module._approval(f.approval, f.pin, at=at)

    def test_cap_counts_accrual_all_rates_and_provider_stop_headroom(self):
        f = Fixture(self)
        now = f.approved["approved_at_unix"] + 1
        accounting = f.module._accounting(f.approved, now)
        self.assertEqual(Decimal(accounting["all_in_usd_per_hour"]), Decimal("1.48"))
        self.assertGreaterEqual(Decimal(accounting["accrued_usd"]), Decimal("1.98"))
        dump(f.approval, dict(f.approved, budget_usd="1.99"))
        with self.assertRaisesRegex(ValueError, "accrued/projected"):
            f.module._approval(f.approval, f.pin, at=now)

    def test_production_deadline_expiry_and_headroom_boundaries(self):
        f = Fixture(self)
        production = load_module(SOURCE)
        at = f.approved["approved_at_unix"] + 1
        value = dict(f.approved, job_deadline_unix=at + 3000, provider_stop_by_unix=at + 3600)
        dump(f.approval, value)
        self.assertEqual(production._approval(f.approval, f.pin, at=at), value)
        for change in ({"job_deadline_unix": at + 3001, "provider_stop_by_unix": at + 3601},
                       {"provider_stop_by_unix": at + 3599},
                       {"job_deadline_unix": at + 420}, {"expires_at_unix": at - 1},
                       {"accounting_as_of_unix": at + 1}):
            with self.subTest(change=change):
                dump(f.approval, dict(value, **change))
                with self.assertRaises(ValueError):
                    production._approval(f.approval, f.pin, at=at)

    def test_no_manual_paid_launch_or_environment_only_authorization(self):
        f = Fixture(self)
        for action in ("--run", "--launch"):
            command = f.command(action)
            if action == "--launch":
                command = command[:-2]
            result = subprocess.run(command, cwd=f.root, env=f.env, capture_output=True, timeout=3)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(f.op.exists())
        with patch.dict(os.environ, dict(f.env, EXP02_FULL_SCORE_SUPERVISOR_TOKEN="a" * 32), clear=True):
            with self.assertRaises(FileNotFoundError):
                f.module.authorize_checkpoint(f.root, f.pin, f.output)
        self.assertFalse(f.output.exists())

    def test_uncertain_transport_spends_permanent_reservation(self):
        f = Fixture(self)
        f.reserve_without_dispatch()
        before = (f.op / "reservation.json").read_bytes()
        result = f.invoke("--launch")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((f.op / "reservation.json").read_bytes(), before)
        self.assertFalse(f.output.exists())

    def test_paid_authorizer_preserves_environment_and_imported_torch(self):
        f = Fixture(self)
        reservation = f.reserve_without_dispatch()
        supervisor = {"pid": 111, "ppid": 222, "pgid": 111, "start_ticks": 10}
        watchdog = {"pid": 222, "ppid": 333, "pgid": 222, "start_ticks": 9}
        sentinel = object()
        with patch.dict(os.environ, dict(f.env, USE_TORCH="1",
                         EXP02_FULL_SCORE_SUPERVISOR_TOKEN=reservation["token"]), clear=True), \
             patch.dict(sys.modules, {"torch": sentinel}), \
             patch.object(f.module, "_live_role", side_effect=[supervisor, watchdog]):
            before = dict(os.environ)
            auth = f.module.authorize_checkpoint(f.root, f.pin, f.output)
            self.assertEqual(dict(os.environ), before)
            self.assertIs(sys.modules["torch"], sentinel)
            self.assertEqual(auth["supervisor_identity"], supervisor)
            self.assertEqual(auth["watchdog_identity"], watchdog)

    def test_authorizer_rejects_wrong_output_expired_deadline_and_fake_parent(self):
        f = Fixture(self)
        reservation = f.reserve_without_dispatch()
        with patch.dict(os.environ, dict(f.env, EXP02_FULL_SCORE_SUPERVISOR_TOKEN=reservation["token"]), clear=True):
            with self.assertRaisesRegex(ValueError, "exact reserved"):
                f.module.authorize_checkpoint(f.root, f.pin, f.base / "elsewhere")
            with patch.object(f.module.time, "monotonic", return_value=reservation["job_deadline_monotonic"]):
                with self.assertRaisesRegex(TimeoutError, "interval expired"):
                    f.module.authorize_checkpoint(f.root, f.pin, f.output)
            dump(f.op / "supervisor.json", dict(f.module._binding(f.pin, reservation),
                 identity={"pid": 999999999, "ppid": 1, "pgid": 1, "start_ticks": 1}))
            with self.assertRaisesRegex(ValueError, "Actual live supervisor"):
                f.module.authorize_checkpoint(f.root, f.pin, f.output)

    def test_live_pid_with_forged_role_record_cannot_authorize_its_command(self):
        f = Fixture(self)
        reservation = f.reserve_without_dispatch()
        actual = f.module._identity(os.getpid())
        dump(f.op / "supervisor.json", dict(f.module._binding(f.pin, reservation), identity=actual))
        with self.assertRaisesRegex(ValueError, "command is not the reserved launcher"):
            f.module._live_role(f.op, "supervisor", f.pin, reservation, actual)

    def test_half_open_stage_cutoff_never_dispatches(self):
        f = Fixture(self)
        with patch.dict(os.environ, f.env, clear=True), patch.object(f.module.time, "monotonic", return_value=100), \
             patch.object(f.module.subprocess, "Popen", side_effect=AssertionError("late dispatch")):
            with self.assertRaisesRegex(TimeoutError, "No execution time"):
                f.module._run_stage(f.root, f.pin, "--check", f.op, f.output, 100)
        self.assertFalse(f.output.exists())


class RealTmuxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not sys.platform.startswith("linux") or not shutil.which("tmux"):
            raise RuntimeError("Owned real tmux fixtures require local Linux /proc and tmux")

    def test_check_run_binding_mismatch_exports_only_partial_without_continuation(self):
        f = Fixture(self)
        (f.control / "mismatch-binding").touch()
        (f.control / "release").touch()
        f.launched()
        self.assertEqual(f.archived()["status"], "incomplete")
        worker = f.read(f.op / "worker-result.json")
        self.assertFalse(worker["scientific_complete"])
        self.assertIn("check/run frozen binding differs", worker["error"])
        self.assertFalse((f.export / "ops-verify.json").exists())
        result = f.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "verified-partial")

    def test_disconnect_survives_cleans_escape_and_portable_export_replays(self):
        f = Fixture(self)
        pid, master = pty.fork()
        if pid == 0:
            try:
                result = f.invoke("--launch")
                dump(f.control / "submitter.json", {"returncode": result.returncode, "stderr": result.stderr})
                while True:
                    signal.pause()
            finally:
                os._exit(1)
        f.pty_pid, f.pty_fd = pid, master
        submitted = f.wait(lambda: f.read(f.control / "submitter.json"), "detached dispatch")
        self.assertEqual(submitted["returncode"], 0, submitted)
        f.wait(lambda: f.read(f.control / "run-started.json"), "real authorized child")
        escaped = f.wait(lambda: f.read(f.control / "escaped.json"), "escaped child")
        os.close(master)
        f.pty_fd = None
        _, status = os.waitpid(pid, 0)
        f.pty_pid = None
        self.assertTrue(os.WIFSIGNALED(status))
        self.assertEqual(os.WTERMSIG(status), signal.SIGHUP)
        (f.control / "release").touch()
        self.assertEqual(f.archived()["status"], "complete")
        f.wait(lambda: not f.module._same(escaped), "escaped process cleanup")
        archive = f.read(f.op / "archive.json")
        self.assertEqual(archive["sha256"], sha(f.op / "public-export.tar"))
        mirror = f.base / "mirror"
        mirror.mkdir()
        with tarfile.open(f.op / "public-export.tar") as stream:
            stream.extractall(mirror, filter="data")
        self.assertEqual({path.name for path in (mirror / "science").iterdir()}, set(FILES))
        portable = f.base / "portable"
        portable.mkdir()
        shutil.copytree(f.stage, portable / RUN_ID)
        shutil.rmtree(f.root)
        shutil.rmtree(f.control / "cache")
        f.root, f.stage = portable, portable / RUN_ID
        f.launcher, f.export = f.stage / "launch.sh", mirror
        for key in ("OPS", "EXP", "HF_HOME", "HF_HUB_CACHE", "HOST_IDENTITY_SENTINEL"):
            f.env.pop(key, None)
        result = f.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        verified = json.loads(result.stdout)
        self.assertTrue(verified["scientific_complete"])
        (mirror / "science/diagnostics.json").write_text('{"fixture_only":true,"corrupt":true}\n')
        result = f.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum differs", result.stderr)

    def test_rehashed_stdout_forgery_extra_files_and_authorization_are_rejected(self):
        f = Fixture(self)
        (f.control / "release").touch()
        f.launched()
        self.assertEqual(f.archived()["status"], "complete")
        original = f.export
        for index, name in enumerate(("ops-check.json", "ops-run.json", "ops-verify.json")):
            with self.subTest(stdout=name):
                f.export = f.base / f"stdout-{index}"
                shutil.copytree(original, f.export)
                dump(f.export / name, {"fixture_only": True, "forged_success": True})
                f.rehash()
                result = f.invoke("--verify-export")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("bytes differ", result.stderr)
        f.export = f.base / "authorization"
        shutil.copytree(original, f.export)
        start = f.read(f.export / "science/start.json")
        start["authorization"]["operation_token"] = "0" * 32
        dump(f.export / "science/start.json", start)
        f.rehash(receipt=True)
        result = f.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("operation authorization differs", result.stderr)
        f.export = f.base / "binding"
        shutil.copytree(original, f.export)
        start = f.read(f.export / "science/start.json")
        start["binding"]["fixture_only"] = False
        dump(f.export / "science/start.json", start)
        f.rehash(receipt=True)
        result = f.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("check/run frozen binding differs", result.stderr)
        f.export = f.base / "extra"
        shutil.copytree(original, f.export)
        (f.export / "science/scores-table.jsonl").write_text("not a permitted artifact\n")
        result = f.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("allowlist differs", result.stderr)

    def test_deadline_cleans_escaped_groups_and_partial_cannot_claim_success(self):
        f = Fixture(self, seconds=5)
        f.launched()
        self.assertEqual(f.archived()["status"], "incomplete")
        f.wait(lambda: not f.module._same(f.escaped), "deadline descendant cleanup")
        self.assertFalse((f.export / "science/receipt.json").exists())
        result = f.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["scientific_complete"])
        before = (f.op / "reservation.json").read_bytes()
        self.assertNotEqual(f.invoke("--launch").returncode, 0)
        self.assertEqual((f.op / "reservation.json").read_bytes(), before)
        record = f.read(f.export / "ops-exit.json")
        record["clean_exit"] = True
        dump(f.export / "ops-exit.json", record)
        f.rehash()
        result = f.invoke("--verify-export")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("completion claims disagree", result.stderr)

    def test_worker_sigkill_and_check_timeout_export_only_partial(self):
        f = Fixture(self)
        f.launched()
        identity = f.read(f.op / "supervisor.json")["identity"]
        f.module._signal_identity(identity, signal.SIGKILL)
        self.assertEqual(f.archived()["status"], "incomplete")
        f.wait(lambda: not f.module._same(f.escaped), "killed worker descendants")
        result = f.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "verified-partial")
        waiting = Fixture(self)
        (waiting.control / "hang-check").touch()
        dispatched = waiting.invoke("--launch")
        self.assertEqual(dispatched.returncode, 0, dispatched.stderr)
        self.assertEqual(waiting.archived()["status"], "incomplete")
        self.assertFalse(waiting.output.exists())
        result = waiting.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["scientific_complete"])

    def test_tmux_server_loss_triggers_owned_tree_cleanup(self):
        f = Fixture(self)
        f.launched()
        result = subprocess.run(["tmux", "-S", str(f.socket), "display-message", "-p", "#{pid}"],
                                env=f.env, text=True, capture_output=True, check=True, timeout=2)
        f.module._signal_identity(f.module._identity(int(result.stdout.strip())), signal.SIGKILL)
        self.assertEqual(f.archived()["status"], "incomplete")
        f.wait(lambda: not f.module._same(f.escaped), "tmux loss descendant cleanup")
        self.assertFalse((f.export / "science/receipt.json").exists())

    def test_completed_worker_without_certified_cleanup_is_verified_partial_only(self):
        f = Fixture(self)
        (f.control / "release").touch()
        f.launched()
        self.assertEqual(f.archived()["status"], "complete")
        self.assertTrue(f.read(f.export / "ops-worker-result.json")["complete"])
        cleanup = f.read(f.export / "ops-cleanup.json")
        cleanup.update(complete=False, survivors=[{"pid": 999999999, "start_ticks": 1}])
        dump(f.export / "ops-cleanup.json", cleanup)
        status = f.read(f.export / "ops-status.json")
        status.update(status="incomplete", exit_code=1, scientific_complete=False, cleanup_complete=False,
                      error="INERT fixture: cleanup cannot be certified")
        dump(f.export / "ops-status.json", status)
        exit_record = f.read(f.export / "ops-exit.json")
        exit_record.update(clean_exit=False, cleanup_complete=False)
        dump(f.export / "ops-exit.json", exit_record)
        manifest = f.read(f.export / "export-manifest.json")
        manifest["scientific_complete"] = False
        dump(f.export / "export-manifest.json", manifest)
        f.rehash()
        result = f.invoke("--verify-export")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "verified-partial")
        self.assertFalse(report["scientific_complete"])
        self.assertFalse(report["cleanup_complete"])
        self.assertEqual(report["missing_science_files"], [])


if __name__ == "__main__":
    unittest.main()
