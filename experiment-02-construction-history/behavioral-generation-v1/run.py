#!/usr/bin/env python3
"""Pinned, create-only offline-cache execution and CPU return verification.

No GPU library is imported by this module, its launcher, controller or watchdog.
Only the bounded worker may open a model session, after all authority checks.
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
import types
import uuid

FIELDS = ("evaluator", "problem_id", "b_id", "condition", "order", "label_layout")
EVALUATORS = ("qwen", "ministral")
GRACE_SECONDS = 12.0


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
        raise ValueError("expected a regular file: " + str(path))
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


def _append(path, value):
    # One writer; a killed write's incomplete tail is retained separately at export.
    with open(path, "ab", buffering=0) as stream:
        raw = memoryview(_json(value) + b"\n")
        while raw:
            written = stream.write(raw)
            if not written:
                raise OSError("journal short write")
            raw = raw[written:]
        os.fsync(stream.fileno())


def _bootstrap(stage, pin):
    """Authenticate release code *before* executing any local import."""
    if not sys.flags.isolated:
        raise ValueError("use the approved Python with -I -B")
    stage = _safe(stage)
    raw = _read(stage / "freeze.json")
    if _sha(raw) != pin:
        raise ValueError("stage SHA-256 mismatch")
    freeze = _loads(raw)
    expected = freeze["files"]["release.py"]["sha256"]
    source = _read(stage / "release.py")
    if _sha(source) != expected:
        raise ValueError("release source SHA-256 mismatch")
    module = types.ModuleType("_behavioral_release_" + pin)
    module.__file__ = str(stage / "release.py")
    sys.modules[module.__name__] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    freeze = module.verify_bundle(stage, pin)
    # Bind the actual CLI bytes too; the launcher contains only this stdlib bootstrap.
    if _safe(__file__) != stage / "run.py":
        raise ValueError("invoke the run.py inside the authenticated stage")
    module.verify_runtime(stage, freeze)
    return module, freeze


def _pinned_approval(path, pin):
    raw = _read(path)
    if _sha(raw) != pin:
        raise ValueError("approval SHA-256 mismatch")
    return _loads(raw), raw


def _machine_id():
    # Hash the exact local identifier bytes; never export the identifier itself.
    return _sha(_read("/etc/machine-id"))


def _gpu(uuid_value):
    command = ["nvidia-smi", "--id=" + uuid_value,
               "--query-gpu=uuid,name,temperature.gpu,memory.used,memory.total",
               "--format=csv,noheader,nounits"]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=2)
    rows = [line for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError("approved GPU must resolve to exactly one device")
    fields = [field.strip() for field in rows[0].split(",")]
    if len(fields) != 5 or fields[0] != uuid_value:
        raise ValueError("GPU identity mismatch")
    sample = {"uuid": fields[0], "name": fields[1], "temperature_c": int(fields[2]),
              "memory_mib": int(fields[3]), "total_memory_mib": int(fields[4])}
    if any(sample[name] < 0 for name in ("temperature_c", "memory_mib", "total_memory_mib")):
        raise ValueError("invalid GPU telemetry")
    return sample


def _gpu_idle(uuid_value):
    result = subprocess.run(["nvidia-smi", "--id=" + uuid_value,
                             "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=2)
    if result.stdout.strip():
        raise ValueError("approved GPU already has a compute process")


def _preflight(args, *, host):
    if not sys.flags.isolated:
        raise ValueError("use the approved Python with -I -B")
    release, freeze = _bootstrap(args.stage, args.expect_stage_sha256)
    validator = release.load_module(args.stage, "validator", freeze)
    approval, raw = _pinned_approval(args.approval, args.expect_approval_sha256)
    validator.validate_approval(approval, args.expect_stage_sha256)
    if approval["mode"] != args.mode:
        raise ValueError("approval mode mismatch")
    paths = approval["paths"]
    for key, actual in (("stage", args.stage), ("run_dir", args.run_dir)):
        if str(_safe(actual)) != paths[key]:
            raise ValueError("approved absolute " + key + " path mismatch")
    if (os.path.abspath(sys.executable) != paths["python"]
            or os.path.realpath(sys.executable) != paths["python_realpath"]):
        raise ValueError("approved logical/resolved interpreter mismatch")
    now = time.time()
    if args.command in ("calibrate", "science"):
        _start_window(approval, now)
    else:
        _authorized_start(args, approval)
    if now >= _seconds(approval["limits"]["kill_utc"]):
        raise ValueError("absolute kill deadline already reached")
    budget = approval["budget"]
    if budget["accrued_spend"] + budget["all_in_hourly_rate"] * (now - _seconds(budget["as_of_utc"])) / 3600 >= budget["cap"]:
        raise ValueError("approved budget is already exhausted")
    if args.mode == "science":
        prior = approval["calibration"]
        accepted = validator.validate_return(
            args.stage, prior["run_dir"], expect_stage_sha256=args.expect_stage_sha256,
            expect_approval_sha256=prior["approval_sha256"],
            expect_return_sha256=prior["return_sha256"])
        receipt, old_approval = accepted["receipt"], accepted["approval"]
        if (receipt["mode"] != "calibration" or receipt["status"] != "complete"
                or old_approval["approval_id"] == approval["approval_id"]
                or prior["approval_sha256"] == args.expect_approval_sha256
                or _seconds(approval["created_utc"]) < _seconds(receipt["operations"]["ended_utc"])):
            raise ValueError("science requires a fresh approval after completed pinned calibration")
        validator.validate_calibrated_host(old_approval["host"], approval["host"])
    if host:
        if os.uname().nodename != approval["host"]["hostname"] or _machine_id() != approval["host"]["machine_id_sha256"]:
            raise ValueError("approved machine identity mismatch")
        sample = _gpu(approval["host"]["gpu_uuid"])
        if sample["name"] != approval["host"]["gpu_name"]:
            raise ValueError("approved GPU name mismatch")
        if sample["temperature_c"] >= approval["limits"]["max_gpu_temperature_c"]:
            raise ValueError("GPU temperature is already at the approved limit")
        usage = os.statvfs(_safe(args.run_dir).parent)
        if usage.f_bavail * usage.f_frsize < approval["limits"]["min_free_disk_bytes"]:
            raise ValueError("insufficient approved disk reserve")
    return release, freeze, validator, approval, raw


def _start_window(approval, timestamp):
    if not (_seconds(approval["not_before_utc"]) <= timestamp < _seconds(approval["expires_utc"])):
        raise ValueError("approval start is outside its authorized window")


def _authorized_start(args, approval):
    record = _loads(_read(Path(args.run_dir) / "authorization.json"))
    if (set(record) != {"stage_sha256", "approval_sha256", "started_utc", "started_mono"}
            or record["stage_sha256"] != args.expect_stage_sha256
            or record["approval_sha256"] != args.expect_approval_sha256):
        raise ValueError("launch authorization binding mismatch")
    _start_window(approval, _seconds(record["started_utc"]))
    if _seconds(record["started_utc"]) > time.time() or record["started_mono"] > time.monotonic():
        raise ValueError("launch clock identity mismatch")
    return record


def _claim(run_dir, approval, raw, stage_pin, approval_pin):
    """Any failure consumes this exact path/approval; never remove these ledgers."""
    run_dir = _safe(run_dir)
    started = _utc()
    _start_window(approval, _seconds(started))
    authorization = {"stage_sha256": stage_pin, "approval_sha256": approval_pin,
                     "started_utc": started, "started_mono": time.monotonic()}
    run_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    _sync_dir(run_dir.parent)
    names = ["approval-" + approval_pin, "approval-id-" + _sha(approval["approval_id"].encode())]
    if approval["mode"] == "science":
        names.append("science-stage-" + stage_pin)
    for name in names:
        _create(run_dir.parent / (".behavioral-generation-" + name + ".spent"),
                _json({"run_dir": str(run_dir), "claimed_utc": _utc()}) + b"\n")
    _create(run_dir / "approval.json", raw)
    _create(run_dir / "rows.jsonl", b"")
    _create(run_dir / "attempts.jsonl", b"")
    _create(run_dir / "authorization.json", _json(authorization) + b"\n")


def _command(args, internal):
    return [sys.executable, "-I", "-B", str(_safe(args.stage) / "run.py"), internal,
            "--stage", str(_safe(args.stage)), "--run-dir", str(_safe(args.run_dir)),
            "--approval", str(_safe(args.run_dir) / "approval.json"),
            "--mode", args.mode, "--expect-stage-sha256", args.expect_stage_sha256,
            "--expect-approval-sha256", args.expect_approval_sha256]


def _launch(args):
    _, _, _, approval, raw = _preflight(args, host=True)
    if not os.environ.get("TMUX"):
        raise ValueError("launch from the explicitly supervised tmux session")
    subprocess.run(["tmux", "display-message", "-p", "#{session_id}"],
                   check=True, capture_output=True, timeout=2)
    _gpu_idle(approval["host"]["gpu_uuid"])
    _claim(args.run_dir, approval, raw, args.expect_stage_sha256, args.expect_approval_sha256)
    with open(Path(args.run_dir) / "controller.log", "xb", buffering=0) as log:
        child = subprocess.Popen(_command(args, "_controller"), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log, start_new_session=True, close_fds=True)
    print(json.dumps({"controller_pid": child.pid, "run_dir": str(_safe(args.run_dir)),
                      "state": "launched-not-completed", "provider_stop_automated": False}))
    return 0


def _child_pids():
    # A subreaper can find the model worker even if its guardian died between
    # fork and publishing the PID. This controller has no other live children.
    pid = os.getpid()
    return [int(value) for value in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _terminate(pid):
    # Worker owns a separate process group; SIGKILL also bounds a stuck forward.
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _stop_reason(approval, started_wall, started_mono, sample, *, now=None, mono=None):
    now = time.time() if now is None else now
    mono = time.monotonic() if mono is None else mono
    if now < started_wall:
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


def _check(args, approval):
    run_dir = Path(args.run_dir)
    monitor = _loads(_read(run_dir / "monitor.json"))
    if monitor["reason"] is not None:
        raise RuntimeError(monitor["reason"])
    if time.time() - monitor["sampled_epoch"] > 5:
        raise RuntimeError("watchdog heartbeat stale")
    if time.time() >= _seconds(approval["limits"]["kill_utc"]):
        raise RuntimeError("absolute deadline")
    if (run_dir / "STOP").exists():
        raise RuntimeError("operator_stop")


def _read_optional(path, default):
    try:
        return _loads(_read(path))
    except FileNotFoundError:
        return default
    except ValueError:
        if not Path(path).exists():
            return default
        raise


def _trim_rows(run_dir):
    """Retain only complete durable JSON lines; preserve an interrupted write."""
    path = Path(run_dir) / "rows.jsonl"
    end, count = 0, 0
    with open(path, "rb") as stream:
        while raw := stream.readline():
            if not raw.endswith(b"\n"):
                tail = raw + stream.read()
                preserved = Path(run_dir) / "interrupted-row.bin"
                if preserved.exists():
                    if _read(preserved) != tail:
                        raise ValueError("interrupted row evidence changed")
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


def _finalize(args, approval, launch, monitor, *, released, reason):
    # A process-death-released lock lets the controller recover an export whose
    # guardian died mid-write, without overwriting any completed receipt.
    lock = os.open(Path(args.run_dir) / "export.lock",
                   os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (Path(args.run_dir) / "receipt.json").exists():
            _write_receipt(args, approval, launch, monitor, released=released, reason=reason)
    finally:
        os.close(lock)


def _write_receipt(args, approval, launch, monitor, *, released, reason):
    run_dir = Path(args.run_dir)
    count = _trim_rows(run_dir)
    sessions = _read_optional(run_dir / "sessions.json", {})
    state = _read_optional(run_dir / "worker-state.json", {"loaded_model": None})
    attempts = 0
    with open(run_dir / "attempts.jsonl", "rb") as stream:
        for raw in stream:
            if raw.endswith(b"\n"):
                _loads(raw)
                attempts += 1
    ended = _utc()
    wall = max(0.0, _seconds(ended) - _seconds(launch["started_utc"]))
    budget = approval["budget"]
    cost = budget["accrued_spend"] + budget["all_in_hourly_rate"] * max(0.0, _seconds(ended) - _seconds(budget["as_of_utc"])) / 3600
    projection = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (_seconds(approval["limits"]["provider_deadline_utc"]) - _seconds(budget["as_of_utc"])) / 3600
    deadline = min(_seconds(launch["started_utc"]) + approval["limits"]["wall_seconds"],
                   _seconds(approval["limits"]["kill_utc"]),
                   _seconds(approval["limits"]["provider_deadline_utc"]))
    in_time = _seconds(launch["started_utc"]) <= _seconds(ended) <= deadline
    funded = cost <= budget["cap"]
    complete = (reason == "completed" and released and set(sessions) == set(EVALUATORS)
                and (count == 736 if args.mode == "science" else count == 0)
                and in_time and funded)
    if reason == "completed" and not complete:
        reason = ("late_completion" if not in_time else
                  "budget_overrun" if not funded else "incomplete_worker_success")
    operations = {
        "attempt_id": launch["attempt_id"], "controller_pid": launch["controller_pid"],
        "worker_pid": launch["worker_pid"], "watchdog_pid": launch["watchdog_pid"],
        "started_utc": launch["started_utc"], "ended_utc": ended,
        "reason": reason, "loaded_model": state["loaded_model"], "released": released,
        "valid_prefix": count, "accrued_spend": budget["accrued_spend"],
        "estimated_total_spend": cost,
        "cleanup": {"worker_reaped": released, "gpu_lock_released": released,
                    "provider_stop_confirmed": False, "billing_stop_confirmed": False},
        "supervision": {"controller": "detached-session", "watchdog": "independent-process",
                        "thermal_monitor": "nvidia-smi", "gpu_uuid": approval["host"]["gpu_uuid"]},
        "cost_basis": {**{key: budget[key] for key in ("currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc")},
                       "accounted_until_utc": ended, "projected_provider_deadline_spend": projection},
        "measurements": {"peak_gpu_memory_mib": monitor["peak_gpu_memory_mib"],
                         "peak_gpu_temperature_c": monitor["peak_gpu_temperature_c"],
                         "gpu_samples": monitor["gpu_samples"]}}
    receipt = {"schema": "behavioral-generation-return-v1", "stage_sha256": args.expect_stage_sha256,
               "approval_sha256": args.expect_approval_sha256, "mode": args.mode,
               "status": "complete" if complete else "partial", "sessions": sessions,
               "rows_sha256": _file_sha(run_dir / "rows.jsonl"), "completed_cells": count,
               "attempted_cells": attempts, "wall_seconds": wall, "operations": operations}
    raw = _json(receipt) + b"\n"
    _create(run_dir / "receipt.json", raw)
    _create(run_dir / "receipt.sha256", (_sha(raw) + "\n").encode("ascii"))


def _controller(args):
    _, _, _, approval, _ = _preflight(args, host=True)
    run_dir = Path(args.run_dir)
    _create(run_dir / "controller.claim", (_utc() + "\n").encode())
    # Become a Linux subreaper so guardian loss cannot strand its model child.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot establish worker subreaper")
    lock_path = Path("/tmp") / ("behavioral-generation-gpu-" + _sha(approval["host"]["gpu_uuid"].encode()) + ".lock")
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    lock_info = os.fstat(lock_fd)
    if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_uid != os.getuid():
        os.close(lock_fd)
        raise ValueError("unsafe cooperative GPU lock")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _gpu_idle(approval["host"]["gpu_uuid"])
        authorization = _authorized_start(args, approval)
        launch = {"attempt_id": uuid.uuid4().hex, "controller_pid": os.getpid(),
                  "worker_pid": None, "watchdog_pid": None,
                  "started_utc": authorization["started_utc"],
                  "started_mono": authorization["started_mono"]}
        _atomic(run_dir / "launch.json", launch)
        def interrupted(signum, frame):
            (run_dir / "STOP").touch(exist_ok=True)
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        with open(run_dir / "watchdog.log", "xb", buffering=0) as log:
            watchdog = subprocess.Popen(_command(args, "_watchdog") + ["--lock-fd", str(lock_fd)],
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                        start_new_session=True, pass_fds=(lock_fd,))
        code = watchdog.wait()
        if not (run_dir / "receipt.json").exists():
            launch = _loads(_read(run_dir / "launch.json"))
            pid = launch["worker_pid"]
            if type(pid) is not int:
                children = _child_pids()
                if len(children) > 1:
                    for child_pid in children:
                        _terminate(child_pid)
                    raise RuntimeError("unexpected adopted child roster; preserve launch failure evidence")
                if children:
                    pid = children[0]
                    launch.update(worker_pid=pid, watchdog_pid=watchdog.pid)
                    _atomic(run_dir / "launch.json", launch)
            if type(pid) is int:
                _terminate(pid)
                released = False
                until = time.monotonic() + GRACE_SECONDS
                while time.monotonic() < until:
                    try:
                        waited, _ = os.waitpid(pid, os.WNOHANG)
                        released = waited == pid
                    except ChildProcessError:
                        released = not _alive(pid)
                    if released:
                        break
                    time.sleep(0.05)
                monitor = _read_optional(run_dir / "monitor.json",
                    {"peak_gpu_memory_mib": None, "peak_gpu_temperature_c": None, "gpu_samples": 0})
                if released:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                _finalize(args, approval, launch, monitor, released=released, reason="watchdog_lost")
                if not released:
                    os.waitpid(pid, 0)
        return code
    finally:
        os.close(lock_fd)


def _watchdog(args):
    release, freeze = _bootstrap(args.stage, args.expect_stage_sha256)
    approval, _ = _pinned_approval(args.approval, args.expect_approval_sha256)
    release.load_module(args.stage, "validator", freeze).validate_approval(approval, args.expect_stage_sha256)
    run_dir = Path(args.run_dir)
    os.fstat(args.lock_fd)
    launch = _loads(_read(run_dir / "launch.json"))
    launch["watchdog_pid"] = os.getpid()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=approval["host"]["gpu_uuid"],
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    # The guardian is the worker's parent: it can kill AND reap independently.
    # The child waits for a heartbeat before importing any model code.
    with open(run_dir / "worker.log", "xb", buffering=0) as log:
        worker = subprocess.Popen(_command(args, "_worker"), stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=log, start_new_session=True, env=env)
    launch["worker_pid"] = worker.pid
    _atomic(run_dir / "launch.json", launch)
    monitor = {"reason": None, "sampled_epoch": 0.0, "peak_gpu_memory_mib": None,
               "peak_gpu_temperature_c": None, "gpu_samples": 0}
    reason, released = None, False
    # A kernel timer can kill a blocked forward even while nvidia-smi is waiting;
    # telemetry polling is not the clock that enforces the absolute cutoff.
    def deadline(signum, frame):
        nonlocal reason
        reason = reason or "deadline"
        _terminate(worker.pid)
    previous_alarm = signal.signal(signal.SIGALRM, deadline)
    remaining = min(_seconds(approval["limits"]["kill_utc"]) - time.time(),
                    approval["limits"]["wall_seconds"] - (time.monotonic() - launch["started_mono"]))
    signal.setitimer(signal.ITIMER_REAL, max(0.0001, remaining))
    try:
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
            monitor.update(reason=reason, sampled_epoch=time.time())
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
        _terminate(worker.pid)
        try:
            worker.wait(timeout=GRACE_SECONDS)
            released = True
        except subprocess.TimeoutExpired:
            pass
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous_alarm)
    if released:
        fcntl.flock(args.lock_fd, fcntl.LOCK_UN)
        os.close(args.lock_fd)
    _finalize(args, approval, launch, monitor, released=released, reason=reason)
    # An uninterruptible kernel wait may resist SIGKILL. Retain the lock, export
    # released=false, and require the named human to stop the host and billing.
    if not released:
        worker.wait()
        fcntl.flock(args.lock_fd, fcntl.LOCK_UN)
        os.close(args.lock_fd)
    return 0


def _verify_prompt(cell, text, tokenizer):
    ref = cell["prompt_ref"]
    raw = text.encode("utf-8")
    if (len(text) != ref["chars"] or len(raw) != ref["utf8_bytes"]
            or _sha(raw) != ref["prompt_sha256"]):
        raise ValueError("authenticated prompt commitment mismatch")
    ids = tokenizer.encode(text, add_special_tokens=False)
    if (not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids)
            or len(ids) != ref["n_tokens"]):
        raise ValueError("native prompt token metadata mismatch")
    if _sha(_json(ids)) != ref["token_ids_sha256"]:
        raise ValueError("native prompt token SHA-256 mismatch")
    for letter in ("A", "B"):
        if tokenizer.encode(letter, add_special_tokens=False) != [cell["letter_token_ids"][letter]]:
            raise ValueError("native label token identity mismatch")
    return ids


def _cell_blocks(plan):
    cells = plan["cells"]
    if {cell["evaluator"] for cell in cells} != set(EVALUATORS):
        raise ValueError("plan evaluator roster mismatch")
    return [(evaluator, [(index, cell) for index, cell in enumerate(cells)
                         if cell["evaluator"] == evaluator]) for evaluator in EVALUATORS]


def _prompts_for(stage, indexed_cells, total_cells):
    target = iter(indexed_cells)
    pending = next(target, None)
    count = 0
    with open(Path(stage) / "prompts.jsonl", "rb") as stream:
        for index, raw in enumerate(stream):
            count += 1
            if pending is None or index != pending[0]:
                continue
            record = _loads(raw)
            if set(record) != {"text"} or not isinstance(record["text"], str):
                raise ValueError("sealed prompt record shape mismatch")
            yield pending[1], record["text"]
            pending = next(target, None)
    if count != total_cells or pending is not None:
        raise ValueError("sealed prompt count mismatch")


def _worker(args):
    release, freeze, validator, approval, _ = _preflight(args, host=False)
    run_dir = Path(args.run_dir)
    _create(run_dir / "worker.claim", (_utc() + "\n").encode())
    until = time.monotonic() + 5
    while not (run_dir / "monitor.json").exists():
        if time.monotonic() >= until:
            raise RuntimeError("independent watchdog did not start")
        time.sleep(0.02)
    check = lambda: _check(args, approval)
    check()
    launch = _loads(_read(run_dir / "launch.json"))
    if launch["worker_pid"] != os.getpid() or not _alive(launch["watchdog_pid"]):
        raise RuntimeError("supervision identity mismatch")
    runtime = release.load_module(args.stage, "runtime", freeze)
    engine = release.load_module(args.stage, "engine", freeze)
    plan = _loads(_read(Path(args.stage) / "plan.json"))
    policy = _loads(_read(Path(args.stage) / "model-policy.json"))
    sessions = {}
    _atomic(run_dir / "sessions.json", sessions)
    _atomic(run_dir / "worker-state.json", {"loaded_model": None})
    # Preserve original relative order and prompt indices within evaluator blocks.
    for evaluator, indexed_cells in _cell_blocks(plan):
        check()
        tokenizer = runtime.tokenizer_for(evaluator, policy)
        max_prompt = max(cell["prompt_ref"]["n_tokens"] for _, cell in indexed_cells)
        _atomic(run_dir / "worker-state.json", {"loaded_model": evaluator})
        with runtime.model_session(evaluator, policy) as backend:
            check()
            runtime.validate_identity(evaluator, policy, backend.identity)
            validator.validate_device(backend.identity, approval)
            diagnostics = engine.calibrate(evaluator, tokenizer, backend, policy["models"][evaluator], max_prompt, check=check)
            engine.validate_calibration(evaluator, policy["models"][evaluator], max_prompt, diagnostics)
            runtime.validate_identity(evaluator, policy, backend.identity)
            sessions[evaluator] = _loads(_json({"identity": backend.identity, "calibration": diagnostics}))
            _atomic(run_dir / "sessions.json", sessions)
            session_sha = _sha(_json(sessions[evaluator]))
            if args.mode == "science":
                for cell, text in _prompts_for(args.stage, indexed_cells, len(plan["cells"])):
                    check()
                    prompt_ids = _verify_prompt(cell, text, tokenizer)
                    _append(run_dir / "attempts.jsonl", {**{field: cell[field] for field in FIELDS}, "started_utc": _utc()})
                    payload = engine.generate(cell, prompt_ids, tokenizer, backend, policy["models"][evaluator], check=check)
                    validator.validate_payload(payload, tokenizer, policy["models"][evaluator])
                    row = {**{field: cell[field] for field in FIELDS}, "seed": cell["seed"],
                           "prompt_sha256": cell["prompt_ref"]["prompt_sha256"],
                           "token_ids_sha256": cell["prompt_ref"]["token_ids_sha256"],
                           "session_sha256": session_sha, **payload}
                    _append(run_dir / "rows.jsonl", row)
        _atomic(run_dir / "worker-state.json", {"loaded_model": None})
        del tokenizer
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "science", "verify", "_controller", "_watchdog", "_worker"))
    parser.add_argument("--stage", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--expect-stage-sha256", required=True)
    parser.add_argument("--expect-approval-sha256", required=True)
    parser.add_argument("--approval")
    parser.add_argument("--expect-return-sha256")
    parser.add_argument("--calibration-run-dir", help="local relocated prior evidence, CPU verify only")
    parser.add_argument("--mode", choices=("calibration", "science"))
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args(argv)
    if args.command == "verify":
        if not args.expect_return_sha256:
            parser.error("verify requires independently retained --expect-return-sha256")
        release, freeze = _bootstrap(args.stage, args.expect_stage_sha256)
        validator = release.load_module(args.stage, "validator", freeze)
        result = validator.validate_return(args.stage, args.run_dir,
                    expect_stage_sha256=args.expect_stage_sha256,
                    expect_approval_sha256=args.expect_approval_sha256,
                    expect_return_sha256=args.expect_return_sha256,
                    calibration_run_dir=args.calibration_run_dir)
        print(json.dumps({"status": result["receipt"]["status"], "mode": result["receipt"]["mode"],
                          "completed_cells": result["receipt"]["completed_cells"],
                          "operational_reason": result["operational_reason"],
                          "operational_violations": result["operational_violations"],
                          "analysis_eligible": result["analysis_eligible"]}))
        return 0
    if args.calibration_run_dir:
        parser.error("--calibration-run-dir is CPU verification only")
    if not args.approval:
        parser.error("execution requires --approval and its independent digest")
    if args.command in ("calibrate", "science"):
        args.mode = "calibration" if args.command == "calibrate" else "science"
        return _launch(args)
    if not args.mode:
        parser.error("internal execution requires --mode")
    if args.command == "_watchdog" and args.lock_fd is None:
        parser.error("watchdog requires inherited lock descriptor")
    return {"_controller": _controller, "_watchdog": _watchdog, "_worker": _worker}[args.command](args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        raise SystemExit(1)
