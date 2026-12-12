"""Host launcher boundaries, without tmux, servers, sockets or model execution."""

import json
from pathlib import Path
import shlex
import signal
import subprocess
import types

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "run_b.sh"
DIGEST = "a" * 64


def counts(qwen=0, ministral=0, *, qwen_export=None, ministral_export=None):
    exports = {"qwen": qwen_export, "ministral": ministral_export}
    return {"sources": {
        model: {"expected": 165, "completed": completed, "pending": 165 - completed,
                "export_ready": completed == 165 if exports[model] is None else exports[model]}
        for model, completed in (("qwen", qwen), ("ministral", ministral))
    }}


def forbidden(*args, **kwargs):
    pytest.fail("A real external process, server or network action was attempted")


@pytest.fixture
def host(tmp_path, monkeypatch):
    # Import the stdlib supervisor embedded in the sole staged shell component.
    # Executing definitions does not source the real host env.sh or invoke main.
    source = SCRIPT.read_text().split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON", 1)[0]
    module = types.ModuleType("checkpoint_b_host_test")
    exec(compile(source, str(SCRIPT), "exec"), module.__dict__)
    exp = tmp_path / "experiment with spaces"
    ops = tmp_path / "ops with spaces"
    exp.mkdir()
    ops.mkdir()
    (exp / "feasibility-v4").mkdir()
    runner = module.HostRunner(exp / "feasibility-v4/run_b.sh", exp, ops, DIGEST)
    monkeypatch.setattr(module.subprocess, "run", forbidden)
    monkeypatch.setattr(module.subprocess, "Popen", forbidden)
    monkeypatch.setattr(module.socket, "socket", forbidden)
    monkeypatch.setattr(module, "build_opener", forbidden)
    monkeypatch.setattr(module.shutil, "which", forbidden)
    monkeypatch.setattr(module.os, "killpg", forbidden)
    return types.SimpleNamespace(module=module, runner=runner, exp=exp, ops=ops)


def reserve(host):
    runner = host.runner
    runner.base.mkdir(parents=True)
    operation, token = "test-operation", "test-token"
    runner.op = runner.base / operation
    runner.op.mkdir()
    host.module.write_json(runner.active, {
        "operation": operation, "token": token, "stage_sha256": DIGEST,
        "deadline_monotonic": runner.hard_deadline,
    }, exclusive=True)
    return operation, token


class FakeProcess:
    def __init__(self, pid, *, returncode=None):
        self.pid = pid
        self.returncode = returncode
        self.alive = returncode is None

    def poll(self):
        return self.returncode


@pytest.fixture
def supervised(host, monkeypatch):
    module, runner = host.module, host.runner
    operation, token = reserve(host)
    handlers, alarms, stopped, commands = {}, [], [], []
    progress = {"qwen": 0, "ministral": 0}
    exports, actions = {}, []

    def register(sig, handler):
        old = handlers.get(sig, signal.SIG_DFL)
        handlers[sig] = handler
        return old

    def stop(processes, deadline):
        processes = list(processes)
        stopped.append(([p.pid for p in processes], deadline))
        for process in processes:
            process.alive = False
            process.returncode = -signal.SIGTERM
        return True

    def spawn(args, filename):
        commands.append((args, filename))
        process = FakeProcess(500 + len(commands))
        runner.owned.append(process)
        return process

    def run_json(action, filename, model=None, *, server=None):
        actions.append((action, model, server))
        if action == "--generate":
            if progress[model] < 165:
                assert server is not None and server.alive
            else:
                assert server is None
            progress[model] = 165
            exports[model + "_export"] = True
        return counts(**progress, **exports)

    monkeypatch.setattr(module.signal, "signal", register)
    monkeypatch.setattr(module.signal, "setitimer", lambda which, value: alarms.append(value))
    monkeypatch.setattr(module, "stop_groups", stop)
    monkeypatch.setattr(module, "assert_port_free", lambda: None)
    monkeypatch.setattr(runner, "spawn", spawn)
    monkeypatch.setattr(runner, "run_json", run_json)
    monkeypatch.setattr(runner, "ready", lambda server: None)
    for relative in module.PUBLIC_FILES:
        path = host.exp / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("public cached data\n")
    host.operation, host.token = operation, token
    host.handlers, host.alarms = handlers, alarms
    host.stopped, host.commands, host.progress = stopped, commands, progress
    host.exports, host.actions = exports, actions
    return host


def test_check_is_read_only_and_forwards_controller_digest(host, monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, json.dumps(counts(qwen=12)))

    monkeypatch.setattr(host.module.subprocess, "run", run)
    before = sorted(str(path.relative_to(host.exp)) for path in host.exp.rglob("*"))
    assert host.runner.check() == counts(qwen=12)
    assert not host.runner.base.exists()
    assert sorted(str(path.relative_to(host.exp)) for path in host.exp.rglob("*")) == before
    assert calls[0][0][-3:] == ["--check", "--expect-stage-sha256", DIGEST]
    assert calls[0][1]["timeout"] == 60


@pytest.mark.parametrize("action", ["check", "launch"])
def test_unresolved_operation_is_never_resubmitted(host, action):
    reserve(host)
    before = host.runner.active.read_bytes()
    with pytest.raises(host.module.RunnerError, match="Unresolved prior operation"):
        getattr(host.runner, action)()
    assert host.runner.active.read_bytes() == before
    assert {path.name for path in host.runner.base.iterdir()} == {"test-operation", "active.json"}


def test_failed_authenticated_preflight_creates_nothing_and_starts_nothing(host, monkeypatch):
    def reject(*args, **kwargs):
        raise subprocess.CalledProcessError(2, args[0], stderr="stage digest mismatch")

    monkeypatch.setattr(host.module.subprocess, "run", reject)
    with pytest.raises(subprocess.CalledProcessError):
        host.runner.launch()
    assert not host.runner.base.exists()
    assert not (host.exp / "runs").exists()


@pytest.mark.parametrize("invalid", [
    {"sources": {}}, counts(qwen=-1), counts(ministral=166),
    {"sources": {"qwen": {"expected": 165, "completed": 0, "pending": True},
                 "ministral": counts()["sources"]["ministral"]}},
])
def test_malformed_source_counts_fail_before_reserving(host, monkeypatch, invalid):
    monkeypatch.setattr(host.module.subprocess, "run", lambda args, **kwargs:
                        subprocess.CompletedProcess(args, 0, json.dumps(invalid)))
    with pytest.raises(host.module.RunnerError):
        host.runner.launch()
    assert not host.runner.base.exists()


def test_authorized_launch_is_detached_and_does_not_itself_start_a_model(host, monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, json.dumps(counts()))

    monkeypatch.setattr(host.module.subprocess, "run", run)
    monkeypatch.setattr(host.module.shutil, "which", lambda name: "/usr/bin/tmux")
    result = host.runner.launch()
    assert result["status"] == "detached"
    tmux = calls[1][0]
    assert tmux[:3] == ["tmux", "new-session", "-d"]
    command = shlex.split(tmux[-1])
    assert command[:4] == ["bash", str(host.runner.script), "--_supervise", DIGEST]
    assert command[-3:] == [">", str(Path(result["operation"]) / "run.log"), "2>&1"]
    reservation = json.loads(host.runner.active.read_text())
    receipt = json.loads((Path(result["operation"]) / "receipt.json").read_text())
    assert reservation["stage_sha256"] == DIGEST
    assert receipt["whole_job_seconds"] == 5400
    assert not (host.exp / "runs").exists()


def test_ambiguous_tmux_failure_retains_reservation_and_refuses_relaunch(host, monkeypatch):
    def run(args, **kwargs):
        if args[0] == "tmux":
            raise subprocess.TimeoutExpired(args, 1)
        return subprocess.CompletedProcess(args, 0, json.dumps(counts()))

    monkeypatch.setattr(host.module.subprocess, "run", run)
    monkeypatch.setattr(host.module.shutil, "which", lambda name: "/usr/bin/tmux")
    with pytest.raises(subprocess.TimeoutExpired):
        host.runner.launch()
    assert host.runner.active.exists()
    monkeypatch.setattr(host.module.subprocess, "run", forbidden)
    with pytest.raises(host.module.RunnerError, match="Unresolved prior operation"):
        host.runner.launch()


@pytest.mark.parametrize("completed_qwen,expected_models", [(0, ["qwen", "ministral"]),
                                                           (165, ["ministral"])])
def test_sources_run_in_order_with_fixed_slots_and_preserve_existing_cache(
        supervised, completed_qwen, expected_models):
    host = supervised
    host.progress["qwen"] = completed_qwen
    before = {path: (host.exp / path).read_bytes() for path in host.module.PUBLIC_FILES}
    assert host.runner.supervise(host.operation, host.token) == 0
    serves = [args for args, _ in host.commands]
    assert [args[args.index("--model") + 1] for args in serves] == expected_models
    for args in serves:
        model = args[args.index("--model") + 1]
        assert args[args.index("--n-parallel") + 1] == {"qwen": "8", "ministral": "4"}[model]
        assert args[args.index("--ctx-per-slot") + 1] == "16384"
        assert args[args.index("--port") + 1] == "8080"
        assert args[1:3] == ["-m", "exp02.llm_server"]
    assert {path: (host.exp / path).read_bytes() for path in before} == before
    assert not host.runner.active.exists()
    receipt = json.loads((host.runner.op / "exit.json").read_text())
    assert receipt["exit_code"] == 0 and receipt["cleanup_verified"] is True
    exported = (host.runner.op / "public-output.sha256").read_text().splitlines()
    assert {line.split("  ", 1)[1] for line in exported} == set(host.module.PUBLIC_FILES)
    allowlist = json.loads((host.runner.op / "export-allowlist.json").read_text())
    assert set(allowlist["experiment_relative"]) == set(host.module.PUBLIC_FILES)
    assert "export-allowlist.json" in allowlist["operation_relative"]
    assert "exit.json" in allowlist["operation_relative"]
    assert ".generation.lock" not in allowlist["operation_relative"]


def test_all_complete_sources_never_probe_port_or_start_server(supervised, monkeypatch):
    host = supervised
    host.progress.update(qwen=165, ministral=165)
    monkeypatch.setattr(host.module, "assert_port_free", forbidden)
    monkeypatch.setattr(host.runner, "spawn", forbidden)
    assert host.runner.supervise(host.operation, host.token) == 0
    assert host.commands == []


def test_ambiguous_attempts_fail_supervisor_preflight_before_servers(supervised, monkeypatch):
    host = supervised

    def reject(*args, **kwargs):
        raise host.module.RunnerError("unmatched start; no replacement allowed")

    monkeypatch.setattr(host.runner, "run_json", reject)
    monkeypatch.setattr(host.runner, "spawn", forbidden)
    assert host.runner.supervise(host.operation, host.token) == 1
    receipt = json.loads((host.runner.op / "exit.json").read_text())
    assert receipt["stage"] == "preflight"
    assert "unmatched start" in receipt["error"]


def test_preexisting_port_owner_is_not_contacted_or_killed(supervised, monkeypatch):
    host = supervised

    def occupied():
        raise host.module.RunnerError("Port 8080 is occupied")

    monkeypatch.setattr(host.module, "assert_port_free", occupied)
    monkeypatch.setattr(host.runner, "spawn", forbidden)
    assert host.runner.supervise(host.operation, host.token) == 1
    assert all(not pids for pids, _ in host.stopped)
    assert not host.runner.active.exists()


@pytest.mark.parametrize("signum,expected_code", [(signal.SIGTERM, 143),
                                                 (signal.SIGINT, 130),
                                                 (signal.SIGHUP, 129),
                                                 (signal.SIGALRM, 124)])
def test_interrupt_cleans_both_client_and_server_without_resubmission(
        supervised, monkeypatch, signum, expected_code):
    host = supervised
    original = host.runner.run_json

    def interrupt(action, filename, model=None, *, server=None):
        if action == "--generate":
            host.runner.owned.append(FakeProcess(900))
            host.handlers[signum](signum, None)
        return original(action, filename, model, server=server)

    monkeypatch.setattr(host.runner, "run_json", interrupt)
    before = {path: (host.exp / path).read_bytes() for path in host.module.PUBLIC_FILES}
    assert host.runner.supervise(host.operation, host.token) == expected_code
    assert len(host.commands) == 1
    assert host.stopped[-1][0] == [501, 900]
    assert {path: (host.exp / path).read_bytes() for path in before} == before
    receipt = json.loads((host.runner.op / "exit.json").read_text())
    assert receipt["exit_code"] == expected_code and receipt["cleanup_verified"]
    assert not host.runner.active.exists()


def test_deadline_is_one_budget_not_reset_for_second_server(supervised, monkeypatch):
    host = supervised
    clock = [host.runner.hard_deadline - 5400]
    monkeypatch.setattr(host.module.time, "monotonic", lambda: clock[0])
    original = host.runner.run_json

    def advance(action, filename, model=None, *, server=None):
        result = original(action, filename, model, server=server)
        if action == "--generate" and model == "qwen":
            clock[0] += 4000
        if action == "--generate" and model == "ministral":
            clock[0] = host.runner.hard_deadline - host.module.CLEANUP_RESERVE
            host.handlers[signal.SIGALRM](signal.SIGALRM, None)
        return result

    monkeypatch.setattr(host.runner, "run_json", advance)
    assert host.runner.supervise(host.operation, host.token) == 124
    assert host.alarms == [5400 - host.module.CLEANUP_RESERVE, 0]
    assert all(deadline == host.runner.hard_deadline for _, deadline in host.stopped)
    assert len(host.commands) == 2


def test_unverified_cleanup_keeps_durable_guard(supervised, monkeypatch):
    host = supervised
    monkeypatch.setattr(host.runner, "ready", lambda server: (_ for _ in ()).throw(
        host.module.RunnerError("startup failed")))
    monkeypatch.setattr(host.module, "stop_groups", lambda processes, deadline: False)
    assert host.runner.supervise(host.operation, host.token) == 1
    assert host.runner.active.exists()
    receipt = json.loads((host.runner.op / "exit.json").read_text())
    assert receipt["cleanup_verified"] is False
    with pytest.raises(host.module.RunnerError, match="Unresolved prior operation"):
        host.runner.launch()


def test_same_reservation_cannot_dispatch_another_supervisor(supervised):
    host = supervised
    host.module.write_json(host.runner.op / "supervisor.json", {"pid": 123}, exclusive=True)
    with pytest.raises(FileExistsError):
        host.runner.supervise(host.operation, host.token)
    assert host.commands == []
    assert host.runner.active.exists()


def test_term_then_kill_is_bounded_and_only_targets_owned_groups(host, monkeypatch):
    module = host.module
    clock = [0.0]
    calls = []
    owned = [FakeProcess(111), FakeProcess(222)]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(module, "group_alive", lambda process: process.alive)

    def killpg(pid, signum):
        calls.append((pid, signum))
        if signum == signal.SIGKILL:
            process = next(p for p in owned if p.pid == pid)
            process.alive = False
            process.returncode = -signal.SIGKILL

    monkeypatch.setattr(module.os, "killpg", killpg)
    assert module.stop_groups(owned, 90 * 60)
    assert calls == [(111, signal.SIGTERM), (222, signal.SIGTERM),
                     (111, signal.SIGKILL), (222, signal.SIGKILL)]
    assert clock[0] <= module.TERM_SECONDS + module.KILL_SECONDS


def test_cleanup_uses_remaining_whole_job_budget_not_full_grace(host, monkeypatch):
    module = host.module
    clock = [5399.5]
    owned = FakeProcess(111)
    calls = []
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(module, "group_alive", lambda process: process.alive)

    def killpg(pid, signum):
        calls.append(signum)
        if signum == signal.SIGKILL:
            owned.alive = False
            owned.returncode = -signal.SIGKILL

    monkeypatch.setattr(module.os, "killpg", killpg)
    assert module.stop_groups([owned], 5400)
    assert calls == [signal.SIGTERM, signal.SIGKILL]
    assert clock[0] <= 5400


def test_occupied_bind_never_contacts_or_kills_listener(host, monkeypatch):
    class OccupiedSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def setsockopt(self, level, option, value):
            assert (level, option, value) == (host.module.socket.SOL_SOCKET,
                                             host.module.socket.SO_REUSEADDR, 1)

        def bind(self, address):
            assert address == ("127.0.0.1", 8080)
            raise OSError("Address already in use")

    monkeypatch.setattr(host.module.socket, "socket", lambda *args: OccupiedSocket())
    with pytest.raises(host.module.RunnerError, match="existing owner will not be touched"):
        host.module.assert_port_free()


@pytest.mark.parametrize("owner,loopback,accepted", [(123, True, True),
                                                    (999, True, False),
                                                    (123, False, False)])
def test_readiness_rejects_a_competing_or_non_loopback_listener(
        host, tmp_path, monkeypatch, owner, loopback, accepted):
    proc = tmp_path / "synthetic-proc"
    (proc / "net").mkdir(parents=True)
    address = "0100007F" if loopback else "00000000"
    row = f"0: {address}:1F90 00000000:0000 0A 0:0 00:0 0 1000 0 901 1\n"
    (proc / "net/tcp").write_text("header\n" + row)
    (proc / "net/tcp6").write_text("header\n")
    directory = proc / str(owner)
    (directory / "fd").mkdir(parents=True)
    (directory / "stat").write_text(f"{owner} (model server) S 1 {owner} {owner} 0 0")
    (directory / "fd/3").symlink_to("socket:[901]")
    real_path = Path

    def mapped_path(value):
        text = str(value)
        return proc / text.removeprefix("/proc/") if text.startswith("/proc/") else (
            proc if text == "/proc" else real_path(value))

    monkeypatch.setattr(host.module, "Path", mapped_path)
    if accepted:
        assert host.module.owned_listener(FakeProcess(123)) is True
    else:
        with pytest.raises(host.module.RunnerError, match="listener|exclusively owned"):
            host.module.owned_listener(FakeProcess(123))


def test_export_refuses_symlinks_instead_of_following_unrelated_data(supervised, tmp_path):
    host = supervised
    public = host.exp / host.module.PUBLIC_FILES[0]
    public.unlink()
    unrelated = tmp_path / "do-not-export"
    unrelated.write_text("not public B data")
    public.symlink_to(unrelated)
    with pytest.raises(host.module.RunnerError, match="symlinked public export"):
        host.runner.export_receipt()
    assert not (host.runner.op / "public-output.sha256").exists()


def test_signal_during_dispatch_cannot_strand_an_unregistered_child(supervised, monkeypatch):
    host = supervised
    runner = host.runner
    monkeypatch.setattr(runner, "spawn", types.MethodType(host.module.HostRunner.spawn, runner))

    def interrupted_popen(args, **kwargs):
        assert kwargs["start_new_session"] is True
        host.handlers[signal.SIGTERM](signal.SIGTERM, None)
        return FakeProcess(991)

    monkeypatch.setattr(host.module.subprocess, "Popen", interrupted_popen)
    assert runner.supervise(host.operation, host.token) == 143
    assert host.stopped[-1][0] == [991]
    assert json.loads((runner.op / "exit.json").read_text())["cleanup_verified"] is True


@pytest.mark.parametrize("action,model", [("--check", None), ("--generate", "qwen")])
def test_runtime_warning_does_not_corrupt_machine_json(host, monkeypatch, action, model):
    reserve(host)
    expected = counts(qwen=165 if model else 0)

    def popen(args, **kwargs):
        kwargs["stdout"].write((json.dumps(expected) + "\n").encode())
        kwargs["stdout"].flush()
        kwargs["stderr"].write(b"Offline tokenizer warning: fix_mistral_regex\n")
        kwargs["stderr"].flush()
        return FakeProcess(700, returncode=0)

    monkeypatch.setattr(host.module.subprocess, "Popen", popen)
    monkeypatch.setattr(host.module, "group_alive", lambda process: False)
    assert host.runner.run_json(action, "machine.json", model) == expected
    assert json.loads((host.runner.op / "machine.json").read_text()) == expected
    assert "Offline tokenizer warning" in (host.runner.op / "stderr.log").read_text()
    assert "stderr.log" in host.module.OP_FILES
    assert host.runner.owned == []


def test_time_wait_does_not_prevent_reusing_a_free_loopback_port(host, monkeypatch):
    class TimeWaitSocket:
        def __init__(self):
            self.reuse = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def setsockopt(self, level, option, value):
            assert (level, option, value) == (host.module.socket.SOL_SOCKET,
                                             host.module.socket.SO_REUSEADDR, 1)
            self.reuse = True

        def bind(self, address):
            assert address == ("127.0.0.1", 8080)
            if not self.reuse:
                raise OSError("TIME_WAIT: Address already in use")

    monkeypatch.setattr(host.module.socket, "socket", lambda *args: TimeWaitSocket())
    host.module.assert_port_free()


def test_completed_ledger_republishes_missing_export_without_starting_server(supervised, monkeypatch):
    host = supervised
    host.progress.update(qwen=165, ministral=165)
    host.exports["qwen_export"] = False
    monkeypatch.setattr(host.module, "assert_port_free", forbidden)
    monkeypatch.setattr(host.runner, "spawn", forbidden)
    before = {path: (host.exp / path).read_bytes() for path in host.module.PUBLIC_FILES}
    assert host.runner.supervise(host.operation, host.token) == 0
    assert [(model, server) for action, model, server in host.actions if action == "--generate"] == [
        ("qwen", None)
    ]
    assert host.exports["qwen_export"] is True
    assert host.commands == []
    assert {path: (host.exp / path).read_bytes() for path in before} == before
    receipt = json.loads((host.runner.op / "exit.json").read_text())
    assert receipt["exit_code"] == 0 and receipt["cleanup_verified"]


def test_cached_republication_must_pass_offline_export_readiness_check(supervised, monkeypatch):
    host = supervised
    host.progress.update(qwen=165, ministral=165)
    host.exports["qwen_export"] = False
    original = host.runner.run_json

    def stale_export(action, filename, model=None, *, server=None):
        if action == "--generate":
            return counts(qwen=165, ministral=165, qwen_export=False)
        return original(action, filename, model, server=server)

    monkeypatch.setattr(host.runner, "run_json", stale_export)
    monkeypatch.setattr(host.runner, "spawn", forbidden)
    monkeypatch.setattr(host.module, "assert_port_free", forbidden)
    assert host.runner.supervise(host.operation, host.token) == 1
    receipt = json.loads((host.runner.op / "exit.json").read_text())
    assert receipt["stage"] == "publish-cached-qwen"
    assert "export is incomplete" in receipt["error"]
