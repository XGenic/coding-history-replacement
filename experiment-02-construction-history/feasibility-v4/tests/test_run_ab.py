"""CPU-only host-launcher tests; temporary scorers never import the study runtime."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import types

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "run_ab.sh"
DIGEST = "a" * 64


def source():
    return SCRIPT.read_text().split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON", 1)[0]


def forbidden(*args, **kwargs):
    pytest.fail("An unexpected external process was attempted")


@pytest.fixture
def host(tmp_path, monkeypatch):
    module = types.ModuleType("checkpoint_ab_host_test")
    exec(compile(source(), str(SCRIPT), "exec"), module.__dict__)
    exp, ops = tmp_path / "experiment with spaces", tmp_path / "ops with spaces"
    exp.mkdir()
    ops.mkdir()
    (exp / "feasibility-v4").mkdir()
    runner = module.HostRunner(exp / "feasibility-v4/run_ab.sh", exp, ops, DIGEST)
    monkeypatch.setattr(module.subprocess, "run", forbidden)
    monkeypatch.setattr(module.subprocess, "Popen", forbidden)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/fake/tmux")
    monkeypatch.setattr(module, "boot_id", lambda: "test-boot")
    return types.SimpleNamespace(module=module, runner=runner, exp=exp, ops=ops)


def reserve(host, monkeypatch, *, deadline=None, boot="test-boot"):
    module, runner = host.module, host.runner
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: None)
    runner.launch()
    reservation = json.loads((runner.base / "launch.json").read_text())
    # Only synthetic reservations are changed; production exposes no timeout knob.
    reservation.update(boot_id=boot)
    if deadline is not None:
        reservation["deadline_monotonic"] = deadline
    (runner.base / "launch.json").write_text(json.dumps(reservation))
    return reservation["token"]


@pytest.mark.parametrize("args", [[], ["--help"], ["-h"]])
def test_default_and_help_do_not_source_the_mounted_environment(args):
    result = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=2)
    assert result.returncode == 0
    assert "--launch DIGEST" in result.stdout
    assert "NEVER stops provider billing" in result.stdout
    assert result.stderr == ""


@pytest.mark.parametrize("args", [
    ["--launch"], ["--check"], ["--launch", "A" * 64], ["--check", "a" * 63],
    ["--launch", DIGEST + "\n"], ["--launch", DIGEST, "extra"], ["--run-ab", DIGEST],
    ["--_supervise", DIGEST, "bad-token"], ["--help", DIGEST],
])
def test_invalid_cli_fails_before_reading_the_host_environment(args):
    result = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=2)
    assert result.returncode == 2
    assert "env.sh" not in result.stderr


@pytest.mark.parametrize("digest", [None, "", "0" * 63, "F" * 64, "a" * 64 + "\n"])
def test_digest_is_strict_before_any_process(host, digest):
    with pytest.raises(host.module.RunnerError, match="controller-held"):
        host.module.HostRunner(host.runner.script, host.exp, host.ops, digest)
    assert list(host.ops.iterdir()) == []


def test_check_is_read_only_cpu_offline_and_forwards_trusted_digest(host, monkeypatch):
    calls = []

    class Checked:
        returncode = 0

        def communicate(self, *, timeout):
            assert timeout == host.module.CHECK_SECONDS
            return '{"status": "ready"}', None

    def popen(args, **kwargs):
        calls.append((args, kwargs))
        return Checked()

    monkeypatch.setenv("USE_TORCH", "1")
    monkeypatch.setattr(host.module.subprocess, "Popen", popen)
    monkeypatch.setattr(host.module, "stop_groups", lambda *args: True)
    assert host.runner.check() == {"status": "ready"}
    args, options = calls.pop()
    assert args == [str(host.exp / ".venv/bin/python"), "feasibility-v4/checkpoint_ab.py",
                    "--check", "--expect-stage-sha256", DIGEST]
    assert options["cwd"] == host.exp
    assert options["start_new_session"] is True
    assert options["env"]["USE_TORCH"] == "0"
    assert options["env"]["HF_HUB_OFFLINE"] == "1"
    assert options["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert options["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert list(host.ops.iterdir()) == []
    assert not (host.exp / "runs").exists()


def test_check_failure_reaps_owned_group_and_never_reserves(host, monkeypatch):
    process = types.SimpleNamespace(returncode=9, communicate=lambda **kwargs: ("", None))
    stopped = []
    monkeypatch.setattr(host.module.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(host.module, "stop_groups", lambda groups, deadline: stopped.extend(groups) or True)
    with pytest.raises(host.module.CommandFailed) as error:
        host.runner.check()
    assert error.value.code == 9
    assert stopped == [process]
    assert not host.runner.base.exists()


def test_launch_requires_tmux_before_claiming(host, monkeypatch):
    monkeypatch.setattr(host.module.shutil, "which", lambda name: None)
    with pytest.raises(host.module.RunnerError, match="tmux"):
        host.runner.launch()
    assert not host.runner.base.exists()


@pytest.mark.parametrize("state", ["empty", "partial", "failed", "complete", "symlink"])
def test_any_prior_run_refuses_paid_launch(host, state):
    root = host.runner.root
    root.parent.mkdir()
    if state == "symlink":
        root.symlink_to(host.ops, target_is_directory=True)
    else:
        root.mkdir()
        if state != "empty":
            (root / "outcome.json").write_text(json.dumps({"status": state}))
    with pytest.raises(host.module.RunnerError, match="Prior a/b run"):
        host.runner.launch()
    assert not host.runner.base.exists()


def test_symlinked_runs_refuses_launch(host):
    (host.exp / "runs").symlink_to(host.ops, target_is_directory=True)
    with pytest.raises(host.module.RunnerError, match="symlinked runs"):
        host.runner.launch()
    assert list(host.ops.iterdir()) == []


@pytest.mark.parametrize("state", ["empty", "failed", "complete", "stale", "symlink"])
def test_any_reservation_is_permanent_and_never_auto_removed(host, state):
    if state == "symlink":
        host.runner.base.symlink_to(host.exp, target_is_directory=True)
    else:
        host.runner.base.mkdir()
        if state != "empty":
            (host.runner.base / "exit.json").write_text(json.dumps({"status": state}))
    with pytest.raises(host.module.RunnerError, match="Prior/unresolved"):
        host.runner.launch()
    assert host.runner.base.exists()


def test_launch_detaches_once_and_atomic_claim_excludes_competitor(host, monkeypatch):
    calls = []
    competitor = host.module.HostRunner(host.runner.script, host.exp, host.ops, DIGEST)

    def tmux(args, **kwargs):
        calls.append((args, kwargs))
        with pytest.raises(host.module.RunnerError, match="Prior/unresolved"):
            competitor.launch()

    monkeypatch.setattr(host.module.subprocess, "run", tmux)
    result = host.runner.launch()
    assert result["status"] == "detached"
    assert result["stage_sha256"] == DIGEST
    reservation = json.loads((host.runner.base / "launch.json").read_text())
    args, options = calls.pop()
    assert args[:5] == ["tmux", "new-session", "-d", "-s", reservation["tmux_session"]]
    command, redirect = args[5].split(" >> ", 1)
    assert shlex.split(command) == ["bash", str(host.runner.script), "--_supervise", DIGEST,
                                    reservation["token"]]
    assert shlex.split(redirect) == [str(host.runner.base / "run.log"), "2>&1"]
    assert options["cwd"] == host.exp
    assert options["check"] is True
    assert 0 < options["timeout"] <= host.module.WHOLE_JOB_SECONDS
    assert not host.runner.root.exists()


def test_ambiguous_tmux_failure_keeps_reservation_and_diagnostics(host, monkeypatch):
    def failed(args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(host.module.subprocess, "run", failed)
    with pytest.raises(subprocess.CalledProcessError):
        host.runner.launch()
    assert (host.runner.base / "dispatch-error.json").is_file()
    assert not (host.runner.base / "RC").exists()
    with pytest.raises(host.module.RunnerError, match="Prior/unresolved"):
        host.runner.launch()


def test_internal_supervisor_requires_matching_reservation(host, monkeypatch):
    reserve(host, monkeypatch)
    with pytest.raises(host.module.RunnerError, match="reservation"):
        host.runner.supervise("b" * 32)
    assert not (host.runner.base / "supervisor.json").exists()


def test_supervisor_cannot_be_dispatched_twice(host, monkeypatch):
    token = reserve(host, monkeypatch)
    host.module.write_json(host.runner.base / "supervisor.json", {"pid": 1})
    with pytest.raises(FileExistsError):
        host.runner.supervise(token)
    assert not (host.runner.base / "preflight.json").exists()


@pytest.mark.parametrize("stale_boot,expired,expected", [(True, False, 1), (False, True, 124)])
def test_stale_or_expired_handoff_never_starts_scorer(host, monkeypatch, stale_boot, expired, expected):
    token = reserve(host, monkeypatch, boot="old-boot" if stale_boot else "test-boot",
                    deadline=host.module.time.monotonic() - 1 if expired else None)
    assert host.runner.supervise(token) == expected
    receipt = json.loads((host.runner.base / "exit.json").read_text())
    assert receipt["cleanup_verified"] is True
    assert (host.runner.base / "RC").read_text() == f"{expected}\n"
    assert not (host.runner.base / "export-allowlist.json").exists()
    assert host.runner.base.exists()


def test_signal_during_dispatch_registers_child_before_cleanup(host, monkeypatch):
    token = reserve(host, monkeypatch)
    process = types.SimpleNamespace(pid=123, returncode=None)
    cleaned = []

    def dispatch(*args, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        return process

    monkeypatch.setattr(host.module.subprocess, "Popen", dispatch)
    monkeypatch.setattr(host.module, "stop_groups", lambda groups, deadline: cleaned.extend(groups) or True)
    assert host.runner.supervise(token) == 143
    assert cleaned == [process]
    assert json.loads((host.runner.base / "exit.json").read_text())["cleanup_verified"] is True
    assert not (host.runner.base / "export-allowlist.json").exists()


def wait_for(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    pytest.fail("Temporary detached harness did not reach the requested state")


def running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.fixture
def harness(tmp_path):
    """Run the production Python core, fake tmux and a stdlib-only fake scorer.

    Only the generated test driver overrides timing constants. No production flag
    or environment variable bypasses the 20-minute budget, trust or runtime gates.
    """
    fixtures = []

    def make(*, mode="complete", budget=4, gate=False, check_delay=0, score_delay=0):
        base = tmp_path / str(len(fixtures))
        exp, ops, bin_dir = base / "experiment with spaces", base / "ops with spaces", base / "bin"
        for directory in (exp / "feasibility-v4", exp / ".venv/bin", ops, bin_dir):
            directory.mkdir(parents=True, exist_ok=True)
        (exp / ".venv/bin/python").symlink_to(sys.executable)
        driver = base / "driver.py"
        driver.write_text(
            "import os, sys, types\n"
            "module = types.ModuleType('test_host')\n"
            f"exec(compile({source()!r}, {str(SCRIPT)!r}, 'exec'), module.__dict__)\n"
            f"module.WHOLE_JOB_SECONDS = {budget!r}\n"
            "module.TERM_SECONDS = 0.15\nmodule.KILL_SECONDS = 0.15\n"
            "try:\n"
            "    raise SystemExit(module.main(sys.argv[1:]))\n"
            "except module.StopRequested as error:\n"
            "    print(error.message, file=sys.stderr)\n"
            "    raise SystemExit(error.code)\n"
            "except (OSError, ValueError, module.RunnerError, module.subprocess.SubprocessError) as error:\n"
            "    print(error, file=sys.stderr)\n"
            "    raise SystemExit(2)\n"
        )
        script = exp / "feasibility-v4/run_ab.sh"
        script.write_text("#!/bin/bash\nexec " + shlex.join([sys.executable, str(driver), str(script)]) + ' "$@"\n')
        tmux = bin_dir / "tmux"
        tmux.write_text(
            f"#!{sys.executable}\nimport json, os, pathlib, subprocess, sys\n"
            "assert sys.argv[1:4] == ['new-session', '-d', '-s']\n"
            f"base = pathlib.Path({str(base)!r})\n"
            "(base / 'tmux-args.json').write_text(json.dumps(sys.argv[1:]))\n"
            "with open(os.devnull, 'wb') as sink:\n"
            "    child = subprocess.Popen(['bash', '-c', sys.argv[-1]], stdin=subprocess.DEVNULL,\n"
            "                             stdout=sink, stderr=sink, start_new_session=True)\n"
            "(base / 'detached.pid').write_text(str(child.pid))\n"
        )
        tmux.chmod(0o755)
        scorer = exp / "feasibility-v4/checkpoint_ab.py"
        scorer.write_text(
            "import json, os, pathlib, signal, subprocess, sys, time\n"
            f"exp, base = pathlib.Path({str(exp)!r}), pathlib.Path({str(base)!r})\n"
            f"mode, gate = {mode!r}, {gate!r}\n"
            "action = sys.argv[1]\n"
            f"assert sys.argv[2:] == ['--expect-stage-sha256', {DIGEST!r}]\n"
            "assert pathlib.Path.cwd() == exp\n"
            "with (base / 'calls.jsonl').open('a') as stream:\n"
            "    stream.write(json.dumps({'action': action, 'torch': os.environ['USE_TORCH'],\n"
            "                              'offline': os.environ['HF_HUB_OFFLINE']}) + '\\n')\n"
            f"root = exp / 'runs/{RUN_ID_LITERAL}'\n"
            "if action == '--check':\n"
            f"    time.sleep({check_delay!r})\n"
            "    print('runtime warning', file=sys.stderr, flush=True)\n"
            "    if mode == 'reject-check': sys.exit(3)\n"
            "    if mode == 'timeout-check': time.sleep(60)\n"
            "    print(json.dumps({'status': 'ready'}))\n"
            "elif action == '--run-ab':\n"
            "    root.mkdir(parents=True, exist_ok=False)\n"
            "    (root / 'scores_ab.partial.jsonl').write_text('partial\\n')\n"
            "    (base / 'scorer.pid').write_text(str(os.getpid()))\n"
            "    if mode == 'fail-scoring': sys.exit(7)\n"
            "    if mode == 'timeout-scoring':\n"
            "        signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "        child_code = ('import os,pathlib,signal,time; '\n"
            "                      'signal.signal(signal.SIGTERM, signal.SIG_IGN); '\n"
            "                      f'pathlib.Path({str(base / \"child.pid\")!r}).write_text(str(os.getpid())); '\n"
            "                      'time.sleep(60)')\n"
            "        subprocess.Popen([sys.executable, '-c', child_code])\n"
            "        time.sleep(60)\n"
            "    while gate and not (base / 'release').exists(): time.sleep(0.01)\n"
            f"    time.sleep({score_delay!r})\n"
            f"    for name in {FILES_LITERAL!r}:\n"
            "        (root / name).write_text(json.dumps({'name': name}) + '\\n')\n"
            "    if mode == 'extra-file': (root / 'private.json').write_text('not exportable')\n"
            "    if mode == 'symlink-file':\n"
            "        (root / 'scores_ab.jsonl').unlink()\n"
            "        (root / 'scores_ab.jsonl').symlink_to(base / 'calls.jsonl')\n"
            "    print(json.dumps({'status': 'complete'}))\n"
            "elif action == '--verify-complete':\n"
            f"    assert not (pathlib.Path({str(ops)!r}) / {RUN_ID_LITERAL!r} / 'export-allowlist.json').exists()\n"
            "    if mode == 'fail-verify': sys.exit(8)\n"
            "    if mode == 'timeout-verify': time.sleep(60)\n"
            "    print(json.dumps({'status': 'complete' if mode != 'incomplete-verify' else 'failed'}))\n"
            "else: raise AssertionError(action)\n"
        )
        env = dict(os.environ, EXP=str(exp), OPS=str(ops), PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                   USE_TORCH="0", PYTHONDONTWRITEBYTECODE="1")
        value = types.SimpleNamespace(base=base, exp=exp, ops=ops, script=script, env=env,
                                      operation=ops / RUN_ID_LITERAL, root=exp / "runs" / RUN_ID_LITERAL)
        fixtures.append(value)
        return value

    yield make
    # Failed assertions must not strand even these fake detached test processes.
    for item in fixtures:
        for filename in ("scorer.pid", "detached.pid"):
            path = item.base / filename
            if path.exists():
                try:
                    os.killpg(int(path.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass


RUN_ID_LITERAL = "feasibility-hard-v4-checkpoint-ab"
FILES_LITERAL = (
    "start.json", "benchmark.json", "thermal.jsonl", "scores_ab.partial.jsonl",
    "scores_ab.jsonl", "receipt.json", "outcome.json",
)


def launch(item):
    result = subprocess.run(["bash", str(item.script), "--launch", DIGEST], env=item.env,
                            capture_output=True, text=True, timeout=3)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "detached"
    return result


def finished(item):
    wait_for(lambda: (item.operation / "RC").exists())
    return json.loads((item.operation / "exit.json").read_text())


def test_detached_job_survives_launcher_exit_and_exports_only_after_verification(harness):
    item = harness(gate=True)
    launch(item)  # This caller has exited while the detached fake scorer stays blocked.
    wait_for(lambda: (item.base / "scorer.pid").exists())
    assert not (item.operation / "RC").exists()
    assert not (item.operation / "export-allowlist.json").exists()
    (item.base / "release").touch()
    receipt = finished(item)
    assert receipt["exit_code"] == 0 and receipt["cleanup_verified"] is True
    assert (item.operation / "RC").read_text() == "0\n"
    calls = [json.loads(line) for line in (item.base / "calls.jsonl").read_text().splitlines()]
    assert [row["action"] for row in calls] == ["--check", "--run-ab", "--verify-complete"]
    assert [row["torch"] for row in calls] == ["0", "1", "0"]
    assert all(row["offline"] == "1" for row in calls)
    manifest = json.loads((item.operation / "export-allowlist.json").read_text())
    expected = {f"runs/{RUN_ID_LITERAL}/{name}" for name in FILES_LITERAL}
    assert set(manifest["experiment_relative"]) == expected
    assert set(manifest["sha256"]) == expected
    for relative, digest in manifest["sha256"].items():
        assert hashlib.sha256((item.exp / relative).read_bytes()).hexdigest() == digest
    lines = (item.operation / "public-output.sha256").read_text().splitlines()
    assert {line.split("  ", 1)[1] for line in lines} == expected
    events = [json.loads(line) for line in (item.operation / "progress.jsonl").read_text().splitlines()]
    assert [row["exit_code"] for row in events if row["event"] == "child-exit"] == [0, 0, 0]
    assert events[-1]["event"] == "exit"
    rerun = subprocess.run(["bash", str(item.script), "--launch", DIGEST], env=item.env,
                           capture_output=True, text=True, timeout=2)
    assert rerun.returncode != 0
    assert (item.operation / "launch.json").exists()


@pytest.mark.parametrize("mode,expected,actions", [
    ("reject-check", 3, ["--check"]),
    ("fail-scoring", 7, ["--check", "--run-ab"]),
    ("fail-verify", 8, ["--check", "--run-ab", "--verify-complete"]),
    ("incomplete-verify", 1, ["--check", "--run-ab", "--verify-complete"]),
    ("extra-file", 1, ["--check", "--run-ab", "--verify-complete"]),
    ("symlink-file", 1, ["--check", "--run-ab", "--verify-complete"]),
])
def test_failure_retains_diagnostics_and_never_publishes_export_or_resubmits(harness, mode, expected, actions):
    item = harness(mode=mode)
    launch(item)
    receipt = finished(item)
    assert receipt["exit_code"] == expected
    assert receipt["cleanup_verified"] is True
    assert (item.operation / "RC").read_text() == f"{expected}\n"
    assert not (item.operation / "export-allowlist.json").exists()
    assert not (item.operation / "public-output.sha256").exists()
    assert [json.loads(line)["action"] for line in (item.base / "calls.jsonl").read_text().splitlines()] == actions
    if "--run-ab" in actions:
        assert (item.root / "scores_ab.partial.jsonl").exists()
    rerun = subprocess.run(["bash", str(item.script), "--launch", DIGEST], env=item.env,
                           capture_output=True, text=True, timeout=2)
    assert rerun.returncode != 0


@pytest.mark.parametrize("mode", ["timeout-check", "timeout-scoring", "timeout-verify"])
def test_one_detached_deadline_covers_check_scoring_and_verifier(harness, mode):
    item = harness(mode=mode, budget=1.2)
    started = time.monotonic()
    launch(item)
    receipt = finished(item)
    assert receipt["exit_code"] == 124
    assert receipt["cleanup_verified"] is True
    assert time.monotonic() - started < 3
    assert not (item.operation / "export-allowlist.json").exists()
    for name in ("scorer.pid", "child.pid"):
        if (item.base / name).exists():
            assert not running(int((item.base / name).read_text()))


def test_deadline_is_not_reset_after_fresh_check_or_scoring(harness):
    item = harness(mode="timeout-verify", budget=1.5, check_delay=0.35, score_delay=0.35)
    launch(item)
    receipt = finished(item)
    assert receipt["exit_code"] == 124
    assert receipt["stage"] == "verify-complete"
    assert receipt["elapsed_seconds"] < 2.1


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_supervisor_interruption_kills_owned_descendants_not_unrelated_processes(harness, signum):
    item = harness(mode="timeout-scoring", budget=5)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        launch(item)
        wait_for(lambda: (item.base / "child.pid").exists())
        supervisor = json.loads((item.operation / "supervisor.json").read_text())["pid"]
        os.kill(supervisor, signum)
        receipt = finished(item)
        assert receipt["exit_code"] == 128 + signum
        assert receipt["cleanup_verified"] is True
        assert unrelated.poll() is None
        assert not running(int((item.base / "scorer.pid").read_text()))
        assert not running(int((item.base / "child.pid").read_text()))
        assert not (item.operation / "export-allowlist.json").exists()
        assert (item.operation / "launch.json").exists()
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=2)
