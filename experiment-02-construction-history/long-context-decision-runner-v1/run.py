#!/usr/bin/env python3
"""One-use, offline Ministral qualification; CPU-only blinded return verification.

Only the bounded private worker opens weights. Claims are permanent and shared
across run directories and stage copies for this UID on this host, under
/var/tmp/long-context-decision-claims-<uid>. They must never be reset for a retry.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
import traceback
import types
import uuid

FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
DESIGN_SHA256 = "d700a74e038057b832c2e2459db1b60500aa64b3978ec4236124d0b5533d4371"
MAX_PROMPT_TOKENS = 13674
TOTAL_CELLS = 80
GRACE_SECONDS = 12.0
HEARTBEAT_SECONDS = 5.0


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def _utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _seconds(value):
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("UTC timestamp must end in Z")
    return dt.datetime.fromisoformat(value[:-1] + "+00:00").timestamp()


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("symlink paths are forbidden")
    return path


def _read(path):
    path = _safe(path)
    if not path.is_file():
        raise ValueError("expected regular file")
    return path.read_bytes()


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _create(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        _sync_dir(Path(path).parent)


def _atomic(path, value):
    path = Path(path)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    _create(temporary, _json(value) + b"\n")
    os.replace(temporary, path)
    _sync_dir(path.parent)


def _publish(path, raw):
    """Create-only publication: a killed write never leaves a truncated receipt."""
    path = Path(path)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    _create(temporary, raw)
    os.link(temporary, path, follow_symlinks=False)
    temporary.unlink()
    _sync_dir(path.parent)


def _log(path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, "wb", buffering=0)


def _append(path, value):
    # The one writer fsyncs the attempt BEFORE the first backend call.
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
    with os.fdopen(fd, "wb", buffering=0) as stream:
        raw = memoryview(_json(value) + b"\n")
        while raw:
            written = stream.write(raw)
            if not written:
                raise OSError("journal short write")
            raw = raw[written:]
        os.fsync(stream.fileno())


def _private_dir(path):
    path = _safe(path)
    info = path.stat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError("evidence directory must be owner-only 0700")
    return path


def _bootstrap(stage, pin):
    """Authenticate release and this launcher before importing stage code."""
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError("use the approved Python with -I -B")
    stage = _safe(stage)
    raw = _read(stage / "freeze.json")
    if _sha(raw) != pin:
        raise ValueError("stage pin mismatch")
    freeze = _loads(raw)
    source = _read(stage / "release.py")
    if _sha(source) != freeze["files"]["release.py"]["sha256"]:
        raise ValueError("release source pin mismatch")
    module = types.ModuleType("_long_context_release_" + pin)
    module.__file__ = str(stage / "release.py")
    sys.modules[module.__name__] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    freeze = module.verify_bundle(stage, pin)
    if _safe(__file__) != stage / "run.py":
        raise ValueError("invoke run.py inside the authenticated stage")
    module.verify_runtime(stage, freeze)
    return module, freeze


def _pinned_approval(path, pin):
    raw = _read(path)
    if _sha(raw) != pin:
        raise ValueError("approval pin mismatch")
    return _loads(raw), raw


def _authority(args):
    release, freeze = _bootstrap(args.stage, args.expect_stage_sha256)
    validator = release.load_module(args.stage, "validator", freeze)
    core = release.load_module(args.stage, "core_validator", freeze)
    approval, raw = _pinned_approval(args.approval, args.expect_approval_sha256)
    validator.validate_approval(approval, args.expect_stage_sha256, core)
    for key, actual in (("stage", args.stage), ("run_dir", args.run_dir)):
        if str(_safe(actual)) != approval["paths"][key]:
            raise ValueError("approved path mismatch")
    if (os.path.abspath(sys.executable) != approval["paths"]["python"]
            or os.path.realpath(sys.executable) != approval["paths"]["python_realpath"]):
        raise ValueError("approved interpreter mismatch")
    return release, freeze, core, approval, raw


def _machine_id():
    return _sha(_read("/etc/machine-id"))


def _gpu(uuid_value):
    result = subprocess.run([
        "nvidia-smi", "--id=" + uuid_value,
        "--query-gpu=uuid,name,temperature.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=2)
    rows = [line for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError("approved GPU must resolve to exactly one device")
    fields = [field.strip() for field in rows[0].split(",")]
    if len(fields) != 5 or fields[0] != uuid_value:
        raise ValueError("GPU identity mismatch")
    sample = {"uuid": fields[0], "name": fields[1], "temperature_c": int(fields[2]),
              "memory_mib": int(fields[3]), "total_memory_mib": int(fields[4])}
    if (any(sample[key] < 0 for key in ("temperature_c", "memory_mib", "total_memory_mib"))
            or sample["total_memory_mib"] == 0
            or sample["memory_mib"] > sample["total_memory_mib"]):
        raise ValueError("invalid GPU telemetry")
    return sample


def _gpu_idle(uuid_value):
    result = subprocess.run(["nvidia-smi", "--id=" + uuid_value,
                             "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=2)
    if result.stdout.strip():
        raise ValueError("approved GPU already has a compute process")


def _start_window(approval, timestamp):
    if not (_seconds(approval["not_before_utc"]) <= timestamp < _seconds(approval["expires_utc"])):
        raise ValueError("outside approval start window")


def _authorized_start(args, approval):
    run_dir = _private_dir(args.run_dir)
    record = _loads(_read(run_dir / "authorization.json"))
    if (set(record) != {"stage_sha256", "approval_sha256", "started_utc", "started_mono"}
            or record["stage_sha256"] != args.expect_stage_sha256
            or record["approval_sha256"] != args.expect_approval_sha256):
        raise ValueError("launch authorization mismatch")
    _start_window(approval, _seconds(record["started_utc"]))
    if (type(record["started_mono"]) not in (int, float)
            or not 0 <= record["started_mono"] <= time.monotonic()
            or _seconds(record["started_utc"]) > time.time()):
        raise ValueError("launch clock mismatch")
    _claims_owned(args, approval)
    return record


def _stop_reason(approval, started_wall, started_mono, sample, *, now=None, mono=None):
    now = time.time() if now is None else now
    mono = time.monotonic() if mono is None else mono
    if now < started_wall or mono < started_mono:
        return "clock_regression"
    if (now >= _seconds(approval["limits"]["kill_utc"])
            or mono - started_mono >= approval["limits"]["wall_seconds"]):
        return "deadline"
    budget = approval["budget"]
    accrued = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (now - _seconds(budget["as_of_utc"])) / 3600
    if accrued >= budget["cap"]:
        return "budget_cap"
    if sample["temperature_c"] >= approval["limits"]["max_gpu_temperature_c"]:
        return "thermal_limit"
    return None


def _headroom(approval, *, now=None):
    now = time.time() if now is None else now
    if _seconds(approval["limits"]["kill_utc"]) - now < approval["limits"]["wall_seconds"]:
        raise ValueError("insufficient authorized wall-time headroom")


def _preflight(args, *, host, authority=None):
    result = _authority(args) if authority is None else authority
    _, _, _, approval, _ = result
    now = time.time()
    if args.command != "qualify":
        record = _authorized_start(args, approval)
        start, mono = _seconds(record["started_utc"]), record["started_mono"]
    else:
        _start_window(approval, now)
        _headroom(approval, now=now)
        start, mono = now, time.monotonic()
    reason = _stop_reason(approval, start, mono, {"temperature_c": 0})
    if reason:
        raise ValueError(reason)
    if host:
        if (os.uname().nodename != approval["host"]["hostname"]
                or _machine_id() != approval["host"]["machine_id_sha256"]):
            raise ValueError("approved host mismatch")
        sample = _gpu(approval["host"]["gpu_uuid"])
        if sample["name"] != approval["host"]["gpu_name"]:
            raise ValueError("approved GPU name mismatch")
        reason = _stop_reason(approval, start, mono, sample)
        if reason:
            raise ValueError(reason)
        usage = os.statvfs(_safe(args.run_dir).parent)
        if usage.f_bavail * usage.f_frsize < approval["limits"]["min_free_disk_bytes"]:
            raise ValueError("disk reserve")
    return result


def _claim_names(args, approval):
    return ("design-" + DESIGN_SHA256,
            "stage-" + args.expect_stage_sha256,
            "approval-" + args.expect_approval_sha256,
            "approval-id-" + _sha(approval["approval_id"].encode("utf-8")))


def _claims_owned(args, approval):
    ledger = _ledger()
    for name in _claim_names(args, approval):
        record = _loads(_read(ledger / (name + ".spent")))
        if (set(record) != {"run_dir", "claimed_utc"}
                or record["run_dir"] != str(_safe(args.run_dir))
                or _seconds(record["claimed_utc"]) > time.time()):
            raise ValueError("this run does not own its one-use claims")


def _ledger():
    path = _safe(Path("/var/tmp") / ("long-context-decision-claims-" + str(os.getuid())))
    try:
        path.mkdir(mode=0o700)
        _sync_dir(path.parent)
    except FileExistsError:
        pass
    return _private_dir(path)


def _claim(args, approval, raw):
    """No existing claim is removed, rewritten, or used to signal another run."""
    run_dir = _safe(args.run_dir)
    _start_window(approval, time.time())
    _headroom(approval)
    run_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    _sync_dir(run_dir.parent)
    started, started_mono = _utc(), time.monotonic()
    authorization = {"stage_sha256": args.expect_stage_sha256,
                     "approval_sha256": args.expect_approval_sha256,
                     "started_utc": started, "started_mono": started_mono}
    launch = {"attempt_id": uuid.uuid4().hex, "controller_pid": os.getpid(),
              "worker_pid": None, "watchdog_pid": None,
              "started_utc": started, "started_mono": started_mono}
    _create(run_dir / "approval.json", raw)
    _create(run_dir / "rows.jsonl", b"")
    _create(run_dir / "attempts.jsonl", b"")
    _create(run_dir / "authorization.json", _json(authorization) + b"\n")
    _atomic(run_dir / "launch.json", launch)
    _atomic(run_dir / "worker-state.json", {"loaded_model": None})
    _atomic(run_dir / "sessions.json", {})
    try:
        _start_window(approval, _seconds(started))
        _headroom(approval)
        ledger = _ledger()
        # O_EXCL linearizes independent launches, even in different directories.
        for name in _claim_names(args, approval):
            _create(ledger / (name + ".spent"),
                    _json({"run_dir": str(run_dir), "claimed_utc": _utc()}) + b"\n")
    except Exception:
        _finalize(args, approval, launch, _empty_monitor(), released=True,
                  lock_released=False, reason="claim_failure")
        raise
    return launch


def _command(args, internal):
    return [sys.executable, "-I", "-B", str(_safe(args.stage) / "run.py"), internal,
            "--stage", str(_safe(args.stage)), "--run-dir", str(_safe(args.run_dir)),
            "--approval", str(_safe(args.run_dir) / "approval.json"),
            "--expect-stage-sha256", args.expect_stage_sha256,
            "--expect-approval-sha256", args.expect_approval_sha256]


def _subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot establish subreaper")


def _best_effort_record(path, value):
    try:
        _atomic(path, value)
    except OSError:
        # A failed diagnostic write must not prevent process cleanup.
        pass


def _diagnostic(run_dir, phase, error):
    _best_effort_record(Path(run_dir) / (phase + "-failure.json"), {
        "type": type(error).__name__, "message": str(error),
        "traceback": traceback.format_exc(), "ended_utc": _utc()})


def _private_traceback():
    try:
        info = os.fstat(sys.stderr.fileno())
    except (OSError, ValueError):
        return
    if (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600):
        traceback.print_exc(file=sys.stderr)


def _launch(args):
    _, _, _, approval, raw = _preflight(args, host=True)
    if not os.environ.get("TMUX"):
        raise ValueError("supervised tmux session required")
    subprocess.run(["tmux", "display-message", "-p", "#{session_id}"],
                   check=True, capture_output=True, timeout=2)
    _gpu_idle(approval["host"]["gpu_uuid"])
    # Keep this outer custodian alive in tmux through the entire detached run.
    # It can recover even SIGKILL/stage-check failure before a watchdog exists.
    _subreaper()
    launch = _claim(args, approval, raw)
    previous_signals = {}
    def interrupted(signum, frame):
        stop = Path(args.run_dir) / "STOP"
        if not stop.exists():
            _create(stop, b"")
    try:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous_signals[sig] = signal.signal(sig, interrupted)
        try:
            with _log(Path(args.run_dir) / "controller.log") as log:
                child = subprocess.Popen(_command(args, "_controller"), stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=log, start_new_session=True, close_fds=True)
        except Exception as error:
            _diagnostic(args.run_dir, "launcher", error)
            _finalize(args, approval, launch, _empty_monitor(), released=True,
                      lock_released=False, reason="launch_failure")
            raise
        try:
            print(json.dumps({"controller_pid": child.pid, "state": "supervising-not-completed",
                              "provider_stop_automated": False}), flush=True)
            code = child.wait()
        except BaseException as error:
            _diagnostic(args.run_dir, "launcher", error)
            if child.poll() is None:
                _terminate(child.pid)
            code = child.wait()
            if not (Path(args.run_dir) / "receipt.json").exists() or _child_pids():
                _recover_controller(args, approval, child.pid, code)
            raise
        if not (Path(args.run_dir) / "receipt.json").exists() or _child_pids():
            _recover_controller(args, approval, child.pid, code)
        receipt = _loads(_read(Path(args.run_dir) / "receipt.json"))
        print(json.dumps({"controller_pid": child.pid, "state": "terminal-receipt-sealed",
                          "status": receipt["status"], "provider_stop_automated": False}), flush=True)
        return 0 if receipt["status"] == "complete" else 1
    finally:
        for sig, previous in previous_signals.items():
            signal.signal(sig, previous)


def _child_pids():
    pid = os.getpid()
    return [int(value) for value in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]


def _alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _terminate(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _read_optional(path, default):
    if not Path(path).exists():
        return default
    return _loads(_read(path))


def _empty_monitor():
    return {"reason": None, "sampled_epoch": 0.0, "sampled_mono": 0.0,
            "peak_gpu_memory_mib": None, "peak_gpu_temperature_c": None, "gpu_samples": 0}


def _check(args, approval):
    run_dir = Path(args.run_dir)
    launch = _loads(_read(run_dir / "launch.json"))
    monitor = _loads(_read(run_dir / "monitor.json"))
    if (launch["worker_pid"] != os.getpid() or launch["watchdog_pid"] != os.getppid()
            or not _alive(launch["watchdog_pid"]) or not _alive(launch["controller_pid"])):
        raise RuntimeError("supervision lost")
    if monitor["reason"] is not None:
        raise RuntimeError("watchdog stop")
    now, mono = time.time(), time.monotonic()
    if (not 0 <= now - monitor["sampled_epoch"] <= HEARTBEAT_SECONDS
            or not 0 <= mono - monitor["sampled_mono"] <= HEARTBEAT_SECONDS):
        raise RuntimeError("watchdog heartbeat stale")
    if _stop_reason(approval, _seconds(launch["started_utc"]), launch["started_mono"],
                    {"temperature_c": 0}, now=now, mono=mono):
        raise RuntimeError("authorization limit")
    if (run_dir / "STOP").exists():
        raise RuntimeError("operator_stop")


def _trim_journal(run_dir, name, interrupted):
    path = Path(run_dir) / name
    end, count = 0, 0
    with open(path, "rb") as stream:
        while raw := stream.readline():
            if not raw.endswith(b"\n"):
                tail = raw + stream.read()
                preserved = Path(run_dir) / interrupted
                if preserved.exists():
                    if _read(preserved) != tail:
                        raise ValueError("interrupted evidence changed")
                else:
                    _create(preserved, tail)
                break
            _loads(raw)
            end += len(raw)
            count += 1
    with open(path, "r+b") as stream:
        stream.truncate(end)
        stream.flush()
        os.fsync(stream.fileno())
    return count


def _file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finalize(args, approval, launch, monitor, *, released, lock_released, reason):
    # The export lock dies with its owner, so the subreaper can finish an export.
    run_dir = Path(args.run_dir)
    fd = os.open(run_dir / "export.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not (run_dir / "receipt.json").exists():
            _write_receipt(args, approval, launch, monitor, released=released,
                           lock_released=lock_released, reason=reason)
        if not (run_dir / "receipt.sha256").exists():
            _publish(run_dir / "receipt.sha256", (_file_sha(run_dir / "receipt.json") + "\n").encode("ascii"))
    finally:
        os.close(fd)


def _write_receipt(args, approval, launch, monitor, *, released, lock_released, reason):
    run_dir = Path(args.run_dir)
    count = _trim_journal(run_dir, "rows.jsonl", "interrupted-row.bin")
    attempts = _trim_journal(run_dir, "attempts.jsonl", "interrupted-attempt.bin")
    interrupted = {name: _file_sha(run_dir / name)
                   for name in ("interrupted-row.bin", "interrupted-attempt.bin")
                   if (run_dir / name).exists()}
    sessions = _read_optional(run_dir / "sessions.json", {})
    state = _read_optional(run_dir / "worker-state.json", {"loaded_model": None})
    ended = _utc()
    wall = time.monotonic() - launch["started_mono"]
    budget, limits = approval["budget"], approval["limits"]
    cost = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (_seconds(ended) - _seconds(budget["as_of_utc"])) / 3600
    projection = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (_seconds(limits["provider_deadline_utc"]) - _seconds(budget["as_of_utc"])) / 3600
    deadline = min(_seconds(launch["started_utc"]) + limits["wall_seconds"],
                   _seconds(limits["kill_utc"]), _seconds(limits["provider_deadline_utc"]))
    if reason == "completed" and (run_dir / "STOP").exists():
        reason = "operator_stop"
    in_time = (_seconds(launch["started_utc"]) <= _seconds(ended) <= deadline
               and 0 <= wall <= limits["wall_seconds"])
    complete = (reason == "completed" and released and lock_released
                and count == attempts == TOTAL_CELLS and not interrupted
                and set(sessions) == {"ministral"} and state["loaded_model"] is None
                and all(type(launch[key]) is int and launch[key] > 0
                        for key in ("controller_pid", "watchdog_pid", "worker_pid"))
                and monitor["gpu_samples"] > 0 and in_time and cost <= budget["cap"])
    if reason == "completed" and not complete:
        reason = ("late_completion" if not in_time else
                  "budget_overrun" if cost > budget["cap"] else "incomplete_worker_success")
    operations = {
        "attempt_id": launch["attempt_id"], "controller_pid": launch["controller_pid"],
        "worker_pid": launch["worker_pid"], "watchdog_pid": launch["watchdog_pid"],
        "started_utc": launch["started_utc"], "ended_utc": ended,
        "reason": reason, "loaded_model": state["loaded_model"], "released": released,
        "valid_prefix": count, "accrued_spend": budget["accrued_spend"],
        "estimated_total_spend": cost,
        "cleanup": {"worker_reaped": released, "gpu_lock_released": lock_released,
                    "provider_stop_confirmed": False, "billing_stop_confirmed": False},
        "supervision": {"controller": "detached-session", "watchdog": "independent-process",
                        "thermal_monitor": "nvidia-smi", "gpu_uuid": approval["host"]["gpu_uuid"]},
        "cost_basis": {**{key: budget[key] for key in ("currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc")},
                       "accounted_until_utc": ended, "projected_provider_deadline_spend": projection},
        "measurements": {key: monitor[key] for key in ("peak_gpu_memory_mib", "peak_gpu_temperature_c", "gpu_samples")}}
    receipt = {"schema": "long-context-decision-return-v1", "mode": "qualification",
               "stage_sha256": args.expect_stage_sha256, "approval_sha256": args.expect_approval_sha256,
               "status": "complete" if complete else "partial", "sessions": sessions,
               "rows_sha256": _file_sha(run_dir / "rows.jsonl"),
               "attempts_sha256": _file_sha(run_dir / "attempts.jsonl"),
               "interrupted_sha256": interrupted, "completed_cells": count,
               "attempted_cells": attempts, "wall_seconds": wall, "operations": operations}
    _publish(run_dir / "receipt.json", _json(receipt) + b"\n")


def _gpu_lock_path(approval):
    # Share the predecessor's cooperative lock as well as checking actual idle
    # compute processes; two different launchers must not race on one GPU.
    return _safe(Path("/tmp") / ("behavioral-generation-gpu-" + _sha(approval["host"]["gpu_uuid"].encode()) + ".lock"))


def _lock_gpu(approval):
    path = _gpu_lock_path(approval)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("unsafe cooperative GPU lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _inherited_lock(fd, approval):
    held = os.fstat(fd)
    expected = _gpu_lock_path(approval).stat()
    if (not stat.S_ISREG(held.st_mode) or held.st_uid != os.getuid()
            or stat.S_IMODE(held.st_mode) != 0o600
            or (held.st_dev, held.st_ino) != (expected.st_dev, expected.st_ino)):
        raise ValueError("watchdog did not inherit the approved GPU lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _reap_adopted(launch):
    # Never signal a stale/reused PID merely because it appears in a JSON file.
    children = _child_pids()
    if launch["worker_pid"] is None and len(children) == 1:
        launch["worker_pid"] = children[0]
    for pid in children:
        _terminate(pid)
    remaining = set(children)
    until = time.monotonic() + GRACE_SECONDS
    while remaining and time.monotonic() < until:
        for pid in tuple(remaining):
            try:
                waited, _ = os.waitpid(pid, os.WNOHANG)
                if waited == pid:
                    remaining.remove(pid)
            except ChildProcessError:
                if not _alive(pid):
                    remaining.remove(pid)
        if remaining:
            time.sleep(0.05)
    pid = launch["worker_pid"]
    released = not remaining and (pid is None or pid in children or not _alive(pid))
    return released, remaining


def _drain_adopted(args, launch):
    """Stop/reap only our actual descendants, including newly adopted children."""
    observed = {}
    until = time.monotonic() + GRACE_SECONDS
    while children := _child_pids():
        for pid in children:
            if pid in observed:
                continue
            role = None
            try:
                argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1]
                for candidate in ("watchdog", "worker"):
                    expected = [os.fsencode(part) for part in _command(args, "_" + candidate)]
                    if argv[:len(expected)] == expected:
                        role = candidate
                        if launch[candidate + "_pid"] is None:
                            launch[candidate + "_pid"] = pid
                        break
            except (FileNotFoundError, ProcessLookupError):
                pass
            observed[pid] = role
            _terminate(pid)
        _best_effort_record(Path(args.run_dir) / "launcher-custody.json", {
            "state": "reaping-adopted-processes",
            "processes": [{"pid": pid, "role": role} for pid, role in observed.items()],
            "sampled_utc": _utc()})
        blocking = time.monotonic() >= until
        for pid in children:
            try:
                os.waitpid(pid, 0 if blocking else os.WNOHANG)
            except ChildProcessError:
                pass
        if not blocking:
            time.sleep(0.05)
    # No journal is trimmed until every actual descendant has been reaped.


def _recover_controller(args, approval, controller_pid, returncode):
    run_dir = _private_dir(args.run_dir)
    if not (run_dir / "STOP").exists():
        try:
            _create(run_dir / "STOP", b"")
        except OSError as error:
            _diagnostic(run_dir, "launcher-stop", error)
    launch = _loads(_read(run_dir / "launch.json"))
    launch["controller_pid"] = controller_pid
    _best_effort_record(run_dir / "controller-exit.json", {
        "controller_pid": controller_pid, "returncode": returncode,
        "reason": "controller-exited-before-custody-complete", "observed_utc": _utc()})
    _drain_adopted(args, launch)
    _best_effort_record(run_dir / "launch.json", launch)
    lock_fd, lock_released = None, False
    try:
        lock_fd = _lock_gpu(approval)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_released = True
    except (OSError, ValueError) as error:
        _diagnostic(run_dir, "launcher-lock", error)
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
    _finalize(args, approval, launch, _read_optional(run_dir / "monitor.json", _empty_monitor()),
              released=True, lock_released=lock_released, reason="controller_lost")


def _controller(args):
    try:
        authority = _authority(args)
        approval = authority[3]
        # A conflicting/new directory must never control the actual claim owner's
        # processes. Establish ownership before creating any internal claim.
        _claims_owned(args, approval)
        run_dir = _private_dir(args.run_dir)
        _create(run_dir / "controller.claim", (_utc() + "\n").encode())
        launch = _loads(_read(run_dir / "launch.json"))
        launch["controller_pid"] = os.getpid()
        _atomic(run_dir / "launch.json", launch)
    except Exception:
        _private_traceback()
        raise
    lock_fd, watchdog = None, None
    released, lock_released, reason = True, False, "controller_failure"
    remaining = set()
    try:
        authorization = _authorized_start(args, approval)
        if any(launch[key] != authorization[key] for key in ("started_utc", "started_mono")):
            raise ValueError("controller launch clock binding mismatch")
        _preflight(args, host=True, authority=authority)
        if os.getsid(0) != os.getpid():
            raise ValueError("controller must own a detached session")
        _subreaper()
        lock_fd = _lock_gpu(approval)
        _gpu_idle(approval["host"]["gpu_uuid"])
        def interrupted(signum, frame):
            if not (run_dir / "STOP").exists():
                _create(run_dir / "STOP", b"")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        with _log(run_dir / "watchdog.log") as log:
            watchdog = subprocess.Popen(_command(args, "_watchdog") + ["--lock-fd", str(lock_fd)],
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                        start_new_session=True, pass_fds=(lock_fd,))
        code = watchdog.wait()
        launch = _loads(_read(run_dir / "launch.json"))
        launch["watchdog_pid"] = watchdog.pid
        if not (run_dir / "receipt.json").exists():
            released, remaining = _reap_adopted(launch)
            _atomic(run_dir / "launch.json", launch)
            reason = "watchdog_lost"
        else:
            return code
    except BaseException as error:
        _diagnostic(run_dir, "controller", error)
        if watchdog is not None:
            # Kill only our own live child, then recover its adopted model child.
            if watchdog.poll() is None:
                _terminate(watchdog.pid)
            watchdog.wait()
            launch = _loads(_read(run_dir / "launch.json"))
            launch["watchdog_pid"] = watchdog.pid
            released, remaining = _reap_adopted(launch)
    finally:
        if not (run_dir / "receipt.json").exists():
            if lock_fd is not None and released:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                lock_released = True
            _finalize(args, approval, launch, _read_optional(run_dir / "monitor.json", _empty_monitor()),
                      released=released, lock_released=lock_released, reason=reason)
        # A surviving uninterruptible child keeps the cooperative lock held.
        for pid in remaining:
            os.waitpid(pid, 0)
        if lock_fd is not None:
            os.close(lock_fd)
    return 1


def _watchdog(args):
    authority = _authority(args)
    approval = authority[3]
    run_dir = _private_dir(args.run_dir)
    _create(run_dir / "watchdog.claim", (_utc() + "\n").encode())
    _inherited_lock(args.lock_fd, approval)
    launch = _loads(_read(run_dir / "launch.json"))
    launch["watchdog_pid"] = os.getpid()
    _atomic(run_dir / "launch.json", launch)
    monitor = _empty_monitor()
    worker, reason, released, lock_released = None, None, True, False
    previous_alarm = None
    try:
        _preflight(args, host=True, authority=authority)
        if launch["controller_pid"] != os.getppid() or not _alive(launch["controller_pid"]):
            raise RuntimeError("controller lost before worker launch")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=approval["host"]["gpu_uuid"],
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
        with _log(run_dir / "worker.log") as log:
            worker = subprocess.Popen(_command(args, "_worker"), stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=log, start_new_session=True, env=env)
        released = False
        launch["worker_pid"] = worker.pid
        _atomic(run_dir / "launch.json", launch)
        # A kernel timer bounds a blocked forward independently of telemetry.
        def deadline(signum, frame):
            nonlocal reason
            reason = reason or "deadline"
            _terminate(worker.pid)
        previous_alarm = signal.signal(signal.SIGALRM, deadline)
        remaining = min(_seconds(approval["limits"]["kill_utc"]) - time.time(),
                        approval["limits"]["wall_seconds"] - (time.monotonic() - launch["started_mono"]))
        signal.setitimer(signal.ITIMER_REAL, max(0.0001, remaining))
        while True:
            if not _alive(launch["controller_pid"]):
                reason = reason or "controller_lost"
            if (run_dir / "STOP").exists():
                reason = reason or "operator_stop"
            try:
                sample = _gpu(approval["host"]["gpu_uuid"])
                if sample["name"] != approval["host"]["gpu_name"]:
                    raise ValueError("GPU identity changed")
                monitor["gpu_samples"] += 1
                for peak, field in (("peak_gpu_memory_mib", "memory_mib"), ("peak_gpu_temperature_c", "temperature_c")):
                    monitor[peak] = max(monitor[peak] or 0, sample[field])
                reason = reason or _stop_reason(approval, _seconds(launch["started_utc"]), launch["started_mono"], sample)
                reserve = os.statvfs(run_dir)
                if reserve.f_bavail * reserve.f_frsize < approval["limits"]["min_free_disk_bytes"]:
                    reason = reason or "disk_reserve"
            except Exception:
                reason = reason or "monitor_failure"
            monitor.update(reason=reason, sampled_epoch=time.time(), sampled_mono=time.monotonic())
            _atomic(run_dir / "monitor.json", monitor)
            code = worker.poll()
            if code is not None:
                released = True
                reason = reason or ("completed" if code == 0 else "worker_failure")
                break
            if reason:
                _terminate(worker.pid)
                try:
                    worker.wait(timeout=GRACE_SECONDS)
                    released = True
                except subprocess.TimeoutExpired:
                    pass
                break
            time.sleep(0.25)
    except BaseException:
        reason = reason or "watchdog_failure"
        if worker is not None and not released:
            _terminate(worker.pid)
            try:
                worker.wait(timeout=GRACE_SECONDS)
                released = True
            except subprocess.TimeoutExpired:
                pass
    finally:
        if previous_alarm is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_alarm)
        if released:
            fcntl.flock(args.lock_fd, fcntl.LOCK_UN)
            os.close(args.lock_fd)
            lock_released = True
        _finalize(args, approval, launch, monitor, released=released,
                  lock_released=lock_released, reason=reason or "watchdog_failure")
        if not released:
            # Do not claim successful cleanup when SIGKILL cannot reap a kernel wait.
            worker.wait()
            fcntl.flock(args.lock_fd, fcntl.LOCK_UN)
            os.close(args.lock_fd)
    return 0 if reason == "completed" else 1


def _seed(cell):
    if any(type(cell.get(field)) is not str or not cell[field] for field in FIELDS):
        raise ValueError("invalid qualification identity")
    material = "|".join(("long-context-decision-v1", "ministral", *(cell[field] for field in FIELDS), "0"))
    expected = int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") & 0x7fffffffffffffff
    if type(cell.get("seed")) is not int or cell["seed"] != expected:
        raise ValueError("qualification seed mismatch")
    return expected


def _sample(cell, prompt_ids, tokenizer, backend, model, engine, *, check):
    seed = _seed(cell)
    engine._require_numpy()
    engine._policy(model)
    engine._prompt_ids(prompt_ids, model["vocab_size"])
    if (len(prompt_ids) != cell["n_tokens"] or _sha(_json(prompt_ids)) != cell["token_ids_sha256"]
            or len(prompt_ids) + engine.MAX_NEW_TOKENS > model["max_position_embeddings"]):
        raise ValueError("verified input/capacity mismatch")
    # Deliberately bypass the predecessor's generate(): it binds OLD identities.
    return engine._completion(prompt_ids, tokenizer, backend, model, seed, check=check)


def _worker(args):
    release, freeze, core, approval, _ = _preflight(args, host=True)
    run_dir = _private_dir(args.run_dir)
    _create(run_dir / "worker.claim", (_utc() + "\n").encode())
    try:
        until = time.monotonic() + HEARTBEAT_SECONDS
        while not (run_dir / "monitor.json").exists():
            if time.monotonic() >= until:
                raise RuntimeError("watchdog did not start")
            time.sleep(0.02)
        check = lambda: _check(args, approval)
        check()
        runtime = release.load_module(args.stage, "runtime", freeze)
        engine = release.load_module(args.stage, "engine", freeze)
        policy = release.verify_runtime(args.stage, freeze)
        model = policy["models"]["ministral"]
        tokenizer = runtime.tokenizer_for("ministral", policy)
        # Verify EVERY input before any weight loading or real cell draw. Retain
        # only the 80 required ID lists, not duplicate text or a second encoding.
        trials = list(release.verified_trials(args.stage, freeze, tokenizer))
        if (len(trials) != TOTAL_CELLS or max(cell["n_tokens"] for cell, _ in trials) != MAX_PROMPT_TOKENS
                or len({tuple(cell[field] for field in FIELDS) for cell, _ in trials}) != TOTAL_CELLS):
            raise ValueError("sealed qualification panel mismatch")
        engine._require_numpy()
        engine._policy(model)
        if engine.MAX_NEW_TOKENS != 128 or MAX_PROMPT_TOKENS + 128 > model["max_position_embeddings"]:
            raise ValueError("frozen native capacity mismatch")
        for letter, token in model["label_ids"].items():
            if tokenizer.encode(letter, add_special_tokens=False) != [token]:
                raise ValueError("native label ID mismatch")
        for cell, ids in trials:
            _seed(cell)
            engine._prompt_ids(ids, model["vocab_size"])
            if len(ids) != cell["n_tokens"] or _sha(_json(ids)) != cell["token_ids_sha256"]:
                raise ValueError("verified trial IDs mismatch")
        check()
        # Loading itself may allocate GPU memory or be interrupted. Keep the
        # possibly-loaded model named until the native context exits cleanly.
        _atomic(run_dir / "worker-state.json", {"loaded_model": "ministral"})
        with runtime.model_session("ministral", policy) as backend:
            check()
            runtime.validate_identity("ministral", policy, backend.identity)
            core.validate_device(backend.identity, approval)
            diagnostics = engine.calibrate("ministral", tokenizer, backend, model, MAX_PROMPT_TOKENS, check=check)
            engine.validate_calibration("ministral", model, MAX_PROMPT_TOKENS, diagnostics)
            backend.assert_verified()
            runtime.validate_identity("ministral", policy, backend.identity)
            core.validate_device(backend.identity, approval)
            session = _loads(_json({"identity": backend.identity, "calibration": diagnostics}))
            _atomic(run_dir / "sessions.json", {"ministral": session})
            session_sha = _sha(_json(session))
            previous_started = None
            for cell, prompt_ids in trials:
                check()
                started = _utc()
                if previous_started is not None and _seconds(started) < _seconds(previous_started):
                    raise RuntimeError("clock regression")
                _append(run_dir / "attempts.jsonl", {**{field: cell[field] for field in FIELDS}, "started_utc": started})
                previous_started = started
                payload = _sample(cell, prompt_ids, tokenizer, backend, model, engine, check=check)
                core.validate_payload(payload, tokenizer, model)
                row = {**{field: cell[field] for field in FIELDS}, "seed": cell["seed"],
                       "prompt_sha256": cell["prompt_sha256"], "token_ids_sha256": cell["token_ids_sha256"],
                       "session_sha256": session_sha, **payload}
                _append(run_dir / "rows.jsonl", row)
            backend.assert_verified()
            runtime.validate_identity("ministral", policy, backend.identity)
            core.validate_device(backend.identity, approval)
            check()
        _atomic(run_dir / "worker-state.json", {"loaded_model": None})
        return 0
    except BaseException as error:
        # Diagnostic details, including numerical QA evidence, never go to the
        # terminal or blind assessor. This is a private raw-custodian artifact.
        _atomic(run_dir / "worker-failure.json", {"type": type(error).__name__,
                "message": str(error), "traceback": traceback.format_exc(), "ended_utc": _utc()})
        raise


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default errors echo arbitrary supplied argument values.
        raise ValueError("invalid runner arguments")


def main(argv=None):
    parser = _Parser(description=__doc__)
    parser.add_argument("command", choices=("qualify", "verify", "_controller", "_watchdog", "_worker"))
    parser.add_argument("--stage", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--expect-stage-sha256", required=True)
    parser.add_argument("--expect-approval-sha256", required=True)
    parser.add_argument("--approval")
    parser.add_argument("--expect-return-sha256")
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == "verify":
        if not args.expect_return_sha256 or args.approval or args.lock_fd is not None:
            parser.error("verify requires only independently retained return/stage/approval pins")
        release, freeze = _bootstrap(args.stage, args.expect_stage_sha256)
        result = release.load_module(args.stage, "validator", freeze).validate_return(
            args.stage, args.run_dir, expect_stage_sha256=args.expect_stage_sha256,
            expect_approval_sha256=args.expect_approval_sha256,
            expect_return_sha256=args.expect_return_sha256)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
        return 0
    if not args.approval or args.expect_return_sha256:
        parser.error("qualification requires --approval and independent stage/approval pins")
    if args.command == "qualify":
        if args.lock_fd is not None:
            parser.error("qualification does not accept a lock descriptor")
        return _launch(args)
    if (args.command == "_watchdog") != (args.lock_fd is not None):
        parser.error("only the watchdog requires an inherited lock descriptor")
    return {"_controller": _controller, "_watchdog": _watchdog, "_worker": _worker}[args.command](args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        # No raw token, prompt, logits, path or model/QA exception is public.
        print("qualification runner failed; retain private evidence", file=sys.stderr)
        raise SystemExit(1)
