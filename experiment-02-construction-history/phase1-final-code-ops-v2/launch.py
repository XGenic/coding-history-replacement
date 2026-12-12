"""Authenticated offline controller and detached, one-shot operational supervisor.

Help and --check never start paid work. --launch requires a fresh operator
payment authorization and the host gates in HANDOFF.md; it cannot resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

sys.dont_write_bytecode = True
OPERATION_ID = "phase1-final-code-ops-v2"
SCIENCE_ID = "phase1-final-code-v1"
SCIENCE_SHA256 = "1e9cd61808e1d1891d18547d5607cc9738d17cd2df371e1dd5d3be9b947c0e64"
SCIENCE_ARCHIVE_SHA256 = "5fc5e322f9a54061d00633569d77001a18f4828bd4909ed891e4df03bb7329e4"
CHECKPOINT_SHA256 = "3b97d5b911cbb48b3595ed4667646068053b7aaa2d0870e782c4f233b9eb5424"
WHOLE_JOB_SECONDS = 1200
FILES = ("start.json", "diagnostics.json", "scores.jsonl", "thermal.jsonl", "receipt.json")
_STAGE = Path(os.path.abspath(__file__)).parent
_BASE = _STAGE.parent
_BILLING = "none; release provider explicitly later"


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("An independent lowercase 64-hex SHA256 is required")
    return value


def _token(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"Symlinked path is forbidden: {path}")
    return path


def _relative(root, name):
    if (not isinstance(name, str) or not name or "\\" in name or "\x00" in name
            or PurePosixPath(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))):
        raise ValueError("Invalid frozen relative path")
    return _safe(root / name)


def _bytes(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Non-regular file: {path}")
        return stream.read()


def _sha(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Non-regular file: {path}")
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _loads(content):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError(f"Duplicate JSON key: {key}")
            value[key] = item
        return value

    def constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    return json.loads(content, object_pairs_hook=pairs, parse_constant=constant)


def _read(path):
    value = _loads(_bytes(path))
    if not isinstance(value, dict):
        raise ValueError(f"Expected one JSON object: {path}")
    return value


def _seal(release_sha256):
    """Authenticate every executable byte before importing or executing science."""
    _digest(release_sha256)
    if _STAGE.name != OPERATION_ID or _sha(_STAGE / "freeze.json") != release_sha256:
        raise ValueError("Operational freeze differs from the controller release SHA256")
    release = _read(_STAGE / "freeze.json")
    if (release.get("schema") != OPERATION_ID + "-freeze"
            or release.get("operation_id") != OPERATION_ID or release.get("science_id") != SCIENCE_ID
            or release.get("science_freeze_sha256") != SCIENCE_SHA256
            or release.get("science_archive_sha256") != SCIENCE_ARCHIVE_SHA256):
        raise ValueError("Wrong operational release or original science identity")
    members = release.get("members_sha256")
    if not isinstance(members, dict) or "launch.py" not in members:
        raise ValueError("Operational release omits the launcher")
    actual = set()
    for path in _STAGE.rglob("*"):
        _safe(path)
        if path.is_file():
            name = path.relative_to(_STAGE).as_posix()
            if name not in ("freeze.json", "handoff.tar.gz"):
                actual.add(name)
        elif not path.is_dir():
            raise ValueError("Non-regular operational release member")
    if actual != set(members):
        raise ValueError("Operational release members differ from the complete source/doc/test tree")
    for name, digest in members.items():
        if _sha(_relative(_STAGE, name)) != _digest(digest):
            raise ValueError(f"Operational release member changed: {name}")
    science_stage = _BASE / SCIENCE_ID
    if _sha(science_stage / "freeze.json") != SCIENCE_SHA256:
        raise ValueError("Original scientific freeze changed")
    science = _read(science_stage / "freeze.json")
    if science.get("schema") != SCIENCE_ID + "-freeze" or science.get("run_id") != SCIENCE_ID:
        raise ValueError("Wrong scientific freeze identity")
    if science.get("members_sha256", {}).get("checkpoint.py") != CHECKPOINT_SHA256:
        raise ValueError("Scientific freeze does not bind the exact original checkpoint")
    for field, root in (("members_sha256", science_stage), ("dependencies_sha256", _BASE)):
        hashes = science.get(field)
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError(f"Scientific freeze omits {field}")
        for name, digest in hashes.items():
            if _sha(_relative(root, name)) != _digest(digest):
                raise ValueError(f"Original scientific member changed: {name}")
    if _sha(science_stage / "checkpoint.py") != CHECKPOINT_SHA256:
        raise ValueError("Exact original scientific checkpoint changed")
    return release


def _environment(action):
    env = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME", "TMUX", "TMUX_PANE"):
        env.pop(name, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
               USE_TF="0", USE_FLAX="0", USE_TORCH="1" if action == "--run" else "0")
    return env


def _command(action):
    # -I excludes the host checkout/PYTHONPATH. The authenticated checkpoint adds
    # staged src/ and feasibility-v4/ and verifies its helper import locations.
    return [sys.executable, "-I", "-B", str(_BASE / SCIENCE_ID / "checkpoint.py"), action,
            "--expect-stage-sha256", SCIENCE_SHA256]


def _science(action, release_sha256):
    _seal(release_sha256)
    result = subprocess.run(_command(action), cwd=_BASE, env=_environment(action),
                            stdout=subprocess.PIPE, check=True)
    value = _loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("Scientific checkpoint did not return one JSON object")
    return value


def _binding(release_sha256):
    return {"operation_id": OPERATION_ID, "science_id": SCIENCE_ID,
            "release_sha256": release_sha256, "science_freeze_sha256": SCIENCE_SHA256}


def _check(release_sha256):
    value = _science("--check", release_sha256)
    if (value.get("run_id") != SCIENCE_ID or value.get("stage_sha256") != SCIENCE_SHA256
            or value.get("paid_continuation") is not False):
        raise ValueError("Scientific preflight returned the wrong identity")
    return dict(value, **_binding(release_sha256), paid_launch=False)


def _boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json(path, value, *, replace=False):
    path = _safe(path)
    target = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp") if replace else path
    with target.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)
    _sync_directory(path.parent)


def _absent(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Prior or ambiguous state; no retry or resume: {path}")


def _paid_paths(release_sha256):
    if not os.environ.get("OPS") or not os.environ.get("EXP"):
        raise ValueError("Source the validated host environment before paid launch; OPS and EXP are required")
    ops = _safe(os.environ["OPS"])
    original = _safe(os.environ["EXP"])
    deployment = _safe(_BASE)
    if not ops.is_dir() or not original.is_dir():
        raise ValueError("OPS and the original host EXP must be existing directories")
    expected = ops / ("deploy-" + OPERATION_ID + "-" + release_sha256[:12])
    old = ops / ("deploy-" + SCIENCE_ID + "-" + SCIENCE_SHA256[:12])
    if deployment != expected or _STAGE != expected / OPERATION_ID:
        raise ValueError("Paid launcher must run from its fresh, release-addressed isolated deployment")
    if (original in (deployment, old) or deployment == old
            or os.path.samefile(original, deployment)):
        raise ValueError("Original EXP and both isolated deployments must be physically distinct")
    if not Path(sys.executable).is_absolute():
        raise ValueError("The existing runtime interpreter must be an absolute path")
    operation = ops / OPERATION_ID
    socket = operation / "tmux.sock"
    if len(os.fsencode(socket)) > 103:
        raise ValueError("Private tmux socket path is too long for a Unix socket")
    return SimpleNamespace(ops=ops, original_exp=original, deployment=deployment,
                           operation=operation, old_operation=ops / SCIENCE_ID,
                           old_deployment=old, root=deployment / "runs" / SCIENCE_ID,
                           python=sys.executable, socket=socket)


def _prior_failure(paths):
    """The predecessor may have failed only before scientific forward work."""
    old = _safe(paths.old_operation)
    if not old.is_dir() or not _safe(old / "job-started").is_dir():
        raise ValueError("Missing original permanent reservation or supervisor claim")
    reservation = _read(old / "reservation.json")
    status = _read(old / "status.json")
    token = reservation.get("token")
    deadline = reservation.get("deadline_monotonic")
    if (reservation.get("stage_sha256") != SCIENCE_SHA256 or not _token(token)
            or not isinstance(reservation.get("boot_id"), str) or not reservation["boot_id"]
            or isinstance(deadline, bool) or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline) or deadline <= 0
            or reservation.get("whole_job_seconds") != 1200
            or reservation.get("tmux_session") != "final-code-" + token[:12]):
        raise ValueError("Original reservation is ambiguous or bound to different science")
    expected = {"stage_sha256": SCIENCE_SHA256, "stage": "preflight", "status": "failed",
                "exit_code": 129, "error": "Supervisor interrupted by signal 1"}
    if any(status.get(key) != value for key, value in expected.items()):
        raise ValueError("Original operation is not the recorded terminal failed preflight")
    log = _bytes(old / "run.log").decode("utf-8")
    if (not re.search(r"(?m)^\d+\.\d+ --check start$", log)
            or any(marker in log for marker in ("--run", "--verify-complete", "--check verified exit"))):
        raise ValueError("Original operational log does not prove a preflight-only failure")
    for name in ("export-allowlist.json", "run.json", "verify.json"):
        _absent(old / name)
    if not _safe(paths.old_deployment).is_dir():
        raise ValueError("Original isolated deployment is missing")
    if (os.path.samefile(paths.old_deployment, paths.deployment)
            or os.path.samefile(paths.old_deployment, paths.original_exp)):
        raise ValueError("Original experiment and old/new deployments must be physically distinct")
    for base in (paths.old_deployment, paths.original_exp, paths.deployment):
        _safe(base / "runs")
        _absent(base / "runs" / SCIENCE_ID)


def _stop_owned(process):
    # A child not yet reaped reserves its PID/PGID, even after leader exit.
    # Never poll() here: it would reap the leader before group cleanup.
    # A successfully waited tmux dispatch client has returncode=0 and is skipped.
    if process is not None and process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=2)


def _wait_scientific(process):
    # Linux WNOWAIT leaves the dead leader reserved until every owned descendant
    # in its process group is stopped. A child that exits early cannot leak work.
    os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
    _stop_owned(process)
    return process.returncode


def _reservation_matches(reservation, paths, release_sha256, token):
    expected = dict(_binding(release_sha256), schema=OPERATION_ID + "-reservation", token=token,
                    boot_id=_boot_id(), whole_job_seconds=WHOLE_JOB_SECONDS,
                    tmux_session="ops2-" + token[:12], tmux_socket=str(paths.socket),
                    deployment=str(paths.deployment), original_exp=str(paths.original_exp), python=paths.python)
    if not _token(token) or any(reservation.get(k) != v for k, v in expected.items()):
        raise ValueError("Internal reservation does not match this release, boot and invocation")
    deadline = reservation.get("deadline_monotonic")
    if (isinstance(deadline, bool) or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline) or deadline <= 0
            or deadline > time.monotonic() + WHOLE_JOB_SECONDS):
        raise ValueError("Invalid whole-job monotonic deadline")
    return reservation


def _launch(release_sha256):
    _seal(release_sha256)
    paths = _paid_paths(release_sha256)
    _prior_failure(paths)
    _absent(paths.operation)
    token = uuid.uuid4().hex
    reservation = dict(_binding(release_sha256), schema=OPERATION_ID + "-reservation", token=token,
                       boot_id=_boot_id(), deadline_monotonic=time.monotonic() + WHOLE_JOB_SECONDS,
                       whole_job_seconds=WHOLE_JOB_SECONDS, tmux_session="ops2-" + token[:12],
                       tmux_socket=str(paths.socket), deployment=str(paths.deployment),
                       original_exp=str(paths.original_exp), python=paths.python, billing_control=_BILLING)
    # The directory is the sole permanent claim. No failure path ever removes it.
    paths.operation.mkdir(mode=0o700)
    _sync_directory(paths.ops)
    _write_json(paths.operation / "reservation.json", reservation)
    dispatch = None
    try:
        _absent(paths.socket)
        supervisor = [paths.python, "-I", "-B", str(_STAGE / "launch.py"), "--_supervise",
                      "--expect-release-sha256", release_sha256, "--_token", token]
        dispatch = subprocess.Popen(["tmux", "-S", str(paths.socket), "-f", "/dev/null", "new-session",
                                     "-d", "-s", reservation["tmux_session"], shlex.join(supervisor)],
                                    cwd=paths.deployment, env=_environment("--check"), start_new_session=True)
        rc = dispatch.wait(timeout=max(0.001, reservation["deadline_monotonic"] - time.monotonic()))
        if rc:
            raise RuntimeError(f"tmux dispatch exited {rc}")
        # A successful tmux client exit alone does not prove that the supervisor
        # authenticated its reservation. Confirm its durable boot/token handshake.
        handshake_deadline = min(reservation["deadline_monotonic"], time.monotonic() + 10)
        while True:
            handshake_path = paths.operation / "supervisor.json"
            if handshake_path.exists():
                handshake = _read(handshake_path)
                expected = dict(_binding(release_sha256), token=token, boot_id=reservation["boot_id"])
                if (any(handshake.get(k) != v for k, v in expected.items())
                        or not isinstance(handshake.get("pid"), int) or handshake["pid"] <= 0):
                    raise ValueError("Supervisor boot/token handshake mismatch")
                break
            if time.monotonic() >= handshake_deadline:
                raise TimeoutError("No authenticated supervisor startup confirmation")
            time.sleep(0.02)
    except Exception as exc:
        _stop_owned(dispatch)
        error = f"{type(exc).__name__}: {exc}"
        _write_json(paths.operation / "dispatch-error.json",
                    dict(_binding(release_sha256), token=token, error=error))
        # Do not overwrite a supervisor's newer running/terminal record if the
        # client failed after dispatch. Uncertainty never authorizes a retry.
        try:
            _write_json(paths.operation / "status.json",
                        dict(_binding(release_sha256), schema=OPERATION_ID + "-status",
                             token=token, boot_id=reservation["boot_id"], status="failed",
                             stage="dispatch", exit_code=1, error=error, paid_continuation=False,
                             billing_control=_BILLING))
        except FileExistsError:
            pass
        raise RuntimeError("Dispatch failed or is uncertain; permanent reservation forbids resubmission") from exc
    return dict(_binding(release_sha256), status="detached", token=token,
                operation=str(paths.operation), tmux_session=reservation["tmux_session"],
                tmux_socket=str(paths.socket), whole_job_seconds=WHOLE_JOB_SECONDS,
                paid_continuation=False, billing_control=_BILLING)


def _verified_artifacts(receipt, root):
    root = _safe(root)
    if not root.is_dir() or {p.name for p in root.iterdir()} != set(FILES):
        raise ValueError("Scientific export must contain exactly the five verified artifacts")
    hashes = {name: _sha(root / name) for name in FILES}
    stored = _read(root / "receipt.json")
    start = _read(root / "start.json")
    if (stored != receipt or receipt.get("status") != "complete" or receipt.get("run_id") != SCIENCE_ID
            or receipt.get("paid_continuation") is not False or not _token(receipt.get("attempt_id"))
            or start.get("attempt_id") != receipt["attempt_id"]
            or receipt.get("binding", {}).get("stage_sha256") != SCIENCE_SHA256
            or receipt.get("sha256") != {name: hashes[name] for name in FILES if name != "receipt.json"}):
        raise ValueError("Verifier receipt, attempt or scientific artifact hashes disagree")
    return [{"path": f"runs/{SCIENCE_ID}/{name}", "sha256": hashes[name]} for name in FILES]


def _verify_complete(release_sha256, operations_dir):
    receipt = _science("--verify-complete", release_sha256)
    files = _verified_artifacts(receipt, _BASE / "runs" / SCIENCE_ID)
    directory = _safe(operations_dir)
    status = _read(directory / "status.json")
    allowlist = _read(directory / "export-allowlist.json")
    receipt_sha256 = next(item["sha256"] for item in files if item["path"].endswith("/receipt.json"))
    expected = dict(_binding(release_sha256), status="verified", attempt_id=receipt["attempt_id"],
                    receipt_sha256=receipt_sha256, paid_continuation=False)
    if (status.get("schema") != OPERATION_ID + "-status" or status.get("stage") != "export-gate"
            or status.get("exit_code") != 0 or status.get("error") is not None
            or not _token(status.get("token")) or not isinstance(status.get("boot_id"), str)
            or not status["boot_id"] or allowlist.get("schema") != OPERATION_ID + "-export"
            or allowlist.get("token") != status["token"]
            or any(record.get(k) != v for record in (status, allowlist) for k, v in expected.items())
            or allowlist.get("files") != files):
        raise ValueError("Operational status/export metadata do not bind this release, receipt and attempt")
    return dict(_binding(release_sha256), status="verified", attempt_id=receipt["attempt_id"],
                receipt_sha256=receipt_sha256, token=status["token"], operations_verified=True,
                paid_continuation=False, receipt=receipt)


class _Interrupted(Exception):
    def __init__(self, signum):
        self.code = 124 if signum == signal.SIGALRM else 128 + signum
        super().__init__("Whole-job deadline reached" if signum == signal.SIGALRM
                         else f"Supervisor interrupted by signal {signum}")


class _Supervisor:
    def __init__(self, paths, reservation, release_sha256):
        self.paths, self.reservation, self.release_sha256 = paths, reservation, release_sha256
        self.current = None
        self.spawning = False
        self.pending_signal = None
        self.stage = "preflight"

    def interrupt(self, signum, frame):
        if self.spawning:
            self.pending_signal = signum
        else:
            raise _Interrupted(signum)

    def status(self, state, code=None, error=None, **extra):
        value = dict(_binding(self.release_sha256), schema=OPERATION_ID + "-status",
                     token=self.reservation["token"], boot_id=self.reservation["boot_id"],
                     stage=self.stage, status=state, exit_code=code, error=error,
                     paid_continuation=False, billing_control=_BILLING, **extra)
        _write_json(self.paths.operation / "status.json", value, replace=True)

    def checkpoint(self, action, name):
        _seal(self.release_sha256)
        print(f"{time.time():.3f} {action} start", flush=True)
        with (self.paths.operation / name).open("xb") as output:
            self.spawning = True
            try:
                self.current = subprocess.Popen(_command(action), cwd=self.paths.deployment,
                                                env=_environment(action), stdout=output,
                                                start_new_session=True)
            finally:
                self.spawning = False
            if self.pending_signal is not None:
                raise _Interrupted(self.pending_signal)
            rc = _wait_scientific(self.current)
            self.current = None
        if rc:
            raise RuntimeError(f"{action} failed with exit status {rc}")
        value = _read(self.paths.operation / name)
        if not isinstance(value, dict):
            raise ValueError("Scientific checkpoint did not return one JSON object")
        print(f"{time.time():.3f} {action} verified exit", flush=True)
        return value

    def execute(self):
        code, error, extra = 1, None, {}
        try:
            remaining = self.reservation["deadline_monotonic"] - time.monotonic()
            if remaining <= 0:
                raise _Interrupted(signal.SIGALRM)
            signal.setitimer(signal.ITIMER_REAL, remaining)
            self.status("running")
            _write_json(self.paths.operation / "supervisor.json",
                        dict(_binding(self.release_sha256), token=self.reservation["token"],
                             boot_id=self.reservation["boot_id"], pid=os.getpid()), replace=True)
            self.checkpoint("--check", "check.json")
            self.stage = "run"
            self.status("running")
            self.checkpoint("--run", "run.json")
            self.stage = "verify-complete"
            self.status("running")
            receipt = self.checkpoint("--verify-complete", "verify.json")
            self.stage = "export-gate"
            self.status("running")
            files = _verified_artifacts(receipt, self.paths.root)
            extra = {"attempt_id": receipt["attempt_id"],
                     "receipt_sha256": next(item["sha256"] for item in files
                                            if item["path"].endswith("/receipt.json"))}
            if time.monotonic() >= self.reservation["deadline_monotonic"]:
                raise _Interrupted(signal.SIGALRM)
            # All owned paid processes and CPU verification have finished within
            # the one deadline. Only durable publication remains.
            signal.setitimer(signal.ITIMER_REAL, 0)
            _write_json(self.paths.operation / "export-allowlist.json",
                        dict(_binding(self.release_sha256), schema=OPERATION_ID + "-export",
                             status="verified", token=self.reservation["token"],
                             paid_continuation=False, files=files, **extra))
            code = 0
        except _Interrupted as exc:
            code, error = exc.code, str(exc)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)
            try:
                _stop_owned(self.current)
            except Exception as exc:
                code, error = 1, f"Owned-process cleanup failed: {exc}"
            self.status("verified" if code == 0 else "failed", code, error, **extra)
        return code


def _supervise(release_sha256, token):
    _seal(release_sha256)
    paths = _paid_paths(release_sha256)
    reservation = _reservation_matches(_read(paths.operation / "reservation.json"), paths,
                                       release_sha256, token)
    _prior_failure(paths)
    # Retain a real pane handle BEFORE replacing *any* standard descriptor.
    # Without it tmux sees PTY EIO, destroys the pane and sends a kernel SIGHUP.
    pane_tty_fd = os.dup(1)
    os.set_inheritable(pane_tty_fd, False)
    try:
        if not os.isatty(pane_tty_fd):
            raise ValueError("Internal supervisor requires the real tmux pane PTY")
        (paths.operation / "job-started").mkdir(mode=0o700)
        _sync_directory(paths.operation)
        supervisor = _Supervisor(paths, reservation, release_sha256)
        for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, supervisor.interrupt)
        with (paths.operation / "run.log").open("x", encoding="utf-8", buffering=1) as log:
            sys.stdout.flush()
            sys.stderr.flush()
            null_fd = os.open(os.devnull, os.O_RDONLY)
            try:
                os.dup2(null_fd, 0)
            finally:
                os.close(null_fd)
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            return supervisor.execute()
    finally:
        os.close(pane_tty_fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="portable authenticated CPU-only preflight")
    actions.add_argument("--launch", action="store_true", help="explicit paid one-shot launch after host/operator gates")
    actions.add_argument("--verify-complete", action="store_true", help="portable science and operational export replay")
    actions.add_argument("--_supervise", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--expect-release-sha256")
    parser.add_argument("--operations-dir", help="transferred status.json and export-allowlist.json, required for verification")
    parser.add_argument("--_token", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not any((args.check, args.launch, args.verify_complete, args._supervise)):
        if any((args.expect_release_sha256, args.operations_dir, args._token)):
            parser.error("An explicit action is required")
        parser.print_help()
        return 0
    if not args.expect_release_sha256:
        parser.error("--expect-release-sha256 is required")
    if bool(args.operations_dir) != bool(args.verify_complete):
        parser.error("--operations-dir is required only with --verify-complete")
    if bool(args._token) != bool(args._supervise):
        parser.error("Internal token is required only for the supervisor")
    try:
        _digest(args.expect_release_sha256)
        if args._supervise:
            return _supervise(args.expect_release_sha256, args._token)
        result = (_check(args.expect_release_sha256) if args.check else
                  _launch(args.expect_release_sha256) if args.launch else
                  _verify_complete(args.expect_release_sha256, args.operations_dir))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
