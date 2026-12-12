#!/bin/bash
# Host-only; no action, provisioning, transfer or authorization is implicit.
set -Eeuo pipefail
case "${1:---help}" in
  --help|-h)
    [[ $# -le 1 ]] || { echo 'Help takes no arguments' >&2; exit 2; }
    cat <<'HELP'
On the already provisioned host, with the controller-held plan SHA256:
  bash feasibility-v4/run_ab.sh --check DIGEST
  bash feasibility-v4/run_ab.sh --launch DIGEST

Default/help does nothing. --check is CPU-only, offline and read-only.
--launch requires separate user budget authorization; it does not create it.
Uses /mnt/ikea-work/ops/env.sh (EXP, OPS), the mounted .venv and cached models.
A single permanent reservation prevents duplicate, failed or stale resubmission.
The detached host tmux job has ONE 20-minute deadline for fresh check, scoring
and verification, followed by at most seven seconds of owned-process cleanup.
Logs, progress.jsonl, exit.json and RC remain in $OPS/feasibility-hard-v4-checkpoint-ab.
Only successful verification publishes export-allowlist.json/public-output.sha256;
export ONLY its seven runs/feasibility-hard-v4-checkpoint-ab/ files, not a directory.
Verify the copied files on the controller with its trusted plan digest:
  .venv/bin/python feasibility-v4/checkpoint_ab.py --verify-complete \
    --expect-stage-sha256 DIGEST
Host hashes are transfer receipts, not authorization or controller trust anchors.
Tmux survives connection loss, not host loss. Cleanup NEVER stops provider billing.
No network, provisioning, allocation lifecycle action, resume or analysis is run.
HELP
    exit 0 ;;
  --check|--launch)
    [[ $# -eq 2 ]] || { echo 'Expected action and trusted plan SHA256' >&2; exit 2; } ;;
  --_supervise)
    [[ $# -eq 3 && $3 =~ ^[0-9a-f]{32}$ ]] || { echo 'Invalid internal reservation' >&2; exit 2; } ;;
  *) echo 'Use --check DIGEST or explicit --launch DIGEST; see --help' >&2; exit 2 ;;
esac
[[ $2 =~ ^[0-9a-f]{64}$ ]] || { echo 'Expected lowercase trusted 64-hex plan SHA256' >&2; exit 2; }
AB_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source /mnt/ikea-work/ops/env.sh
: "${EXP:?env.sh must set EXP}" "${OPS:?env.sh must set OPS}"
cd "$EXP"
export EXP OPS HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false USE_TORCH=1 USE_TF=0 USE_FLAX=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$EXP/src" EXP02_VRAM_GB=80
exec "$EXP/.venv/bin/python" - "$AB_SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")" "$@" <<'PYTHON'
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid

RUN_ID = "feasibility-hard-v4-checkpoint-ab"
WHOLE_JOB_SECONDS = 20 * 60
CHECK_SECONDS = 60
TERM_SECONDS = 5
KILL_SECONDS = 2
FILES = (
    "start.json", "benchmark.json", "thermal.jsonl", "scores_ab.partial.jsonl",
    "scores_ab.jsonl", "receipt.json", "outcome.json",
)


class RunnerError(Exception):
    pass


class StopRequested(BaseException):
    def __init__(self, code, message):
        self.code, self.message = code, message


class CommandFailed(RunnerError):
    def __init__(self, code):
        self.code = code if code > 0 else 128 - code
        super().__init__(f"Checkpoint command exited with status {code}")


def interruption(signum):
    return StopRequested(124 if signum == signal.SIGALRM else 128 + signum,
                         "Whole-job deadline reached" if signum == signal.SIGALRM
                         else f"Signal {signal.Signals(signum).name}")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    # Everything is new and exclusive. Failed/interrupted state is never reused.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def group_alive(process):
    process.poll()  # Reap our direct child before inspecting remaining descendants.
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return False
    # An orphan zombie cannot execute or hold the GPU; do not confuse it with a
    # live descendant on hosts whose init delays reaping. This launcher is Linux-only.
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(fields[2]) == process.pid and fields[0] != "Z":
            return True
    return False


def stop_groups(processes, deadline):
    # Only process groups created by this supervisor; never discover/kill other jobs.
    for sig, seconds in ((signal.SIGTERM, TERM_SECONDS), (signal.SIGKILL, KILL_SECONDS)):
        for process in processes:
            if group_alive(process):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
        until = min(time.monotonic() + seconds, deadline)
        while time.monotonic() < until:
            if not any(group_alive(process) for process in processes):
                return True
            time.sleep(min(0.05, max(0, until - time.monotonic())))
    return not any(group_alive(process) for process in processes)


class HostRunner:
    def __init__(self, script, exp, ops, digest):
        self.exp = Path(exp).resolve(strict=True)
        self.ops = Path(ops).resolve(strict=True)
        self.script = Path(script).resolve()
        if self.script != self.exp / "feasibility-v4/run_ab.sh":
            raise RunnerError("Run the staged feasibility-v4/run_ab.sh from its experiment root")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise RunnerError("A lowercase controller-held 64-hex plan SHA256 is mandatory")
        self.digest = digest
        self.python = str(self.exp / ".venv/bin/python")
        self.base = self.ops / RUN_ID
        self.root = self.exp / "runs" / RUN_ID
        self.owned = []
        self.logs = []
        self.stage = "reserved"
        self.dispatching = False
        self.pending_signal = None
        self.hard_deadline = None

    def command(self, action):
        return [self.python, "feasibility-v4/checkpoint_ab.py", action,
                "--expect-stage-sha256", self.digest]

    def environment(self, action):
        env = dict(os.environ)
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(self.exp / "src"),
                   EXP02_VRAM_GB="80", USE_TORCH="1" if action == "--run-ab" else "0")
        return env

    def no_run(self):
        if (self.exp / "runs").is_symlink():
            raise RunnerError("Refusing a symlinked runs directory")
        if self.root.exists() or self.root.is_symlink():
            raise RunnerError("Prior a/b run exists; no resume, overwrite or paid resubmission")

    def check(self):
        # Standalone check creates no operations, logs, reservations or run files.
        process = None
        previous = {}
        try:
            def interrupt(signum, frame):
                if self.dispatching:
                    self.pending_signal = signum
                else:
                    raise interruption(signum)
            previous = {sig: signal.signal(sig, interrupt)
                        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
            self.dispatching = True
            try:
                process = subprocess.Popen(self.command("--check"), cwd=self.exp,
                                           env=self.environment("--check"), stdout=subprocess.PIPE,
                                           text=True, start_new_session=True)
            finally:
                self.dispatching = False
                if self.pending_signal is not None:
                    signum, self.pending_signal = self.pending_signal, None
                    raise interruption(signum)
            output, _ = process.communicate(timeout=CHECK_SECONDS)
            if process.returncode:
                raise CommandFailed(process.returncode)
            value = json.loads(output)
            if not isinstance(value, dict):
                raise RunnerError("Checkpoint check did not return a JSON object")
            return value
        finally:
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            try:
                if process is not None and not stop_groups(
                        [process], time.monotonic() + TERM_SECONDS + KILL_SECONDS):
                    raise RunnerError("Read-only check process cleanup is unverified")
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)

    def launch(self):
        started = time.monotonic()
        self.no_run()
        if self.base.exists() or self.base.is_symlink():
            raise RunnerError(f"Prior/unresolved reservation: {self.base}; separate intervention required")
        if shutil.which("tmux") is None:
            raise RunnerError("Host tmux is required; nothing was started")
        token = uuid.uuid4().hex
        session = f"feasibility-ab-{token[:12]}"
        reservation = {
            "stage_sha256": self.digest, "token": token, "created_at": now(),
            "boot_id": boot_id(), "deadline_monotonic": started + WHOLE_JOB_SECONDS,
            "whole_job_seconds": WHOLE_JOB_SECONDS, "tmux_session": session,
            "billing_control": "none; cleanup does not stop provider billing",
        }
        # mkdir is the ONE atomic claim for concurrent launchers. Never remove it,
        # even on dispatch failure or success: unresolved/previous work stays excluded.
        self.base.mkdir(mode=0o700)
        sync_directory(self.ops)
        write_json(self.base / "launch.json", reservation)
        command = shlex.join(["bash", str(self.script), "--_supervise", self.digest, token])
        command += " >> " + shlex.quote(str(self.base / "run.log")) + " 2>&1"
        try:
            subprocess.run(["tmux", "new-session", "-d", "-s", session, command],
                           cwd=self.exp, check=True,
                           timeout=max(0.001, reservation["deadline_monotonic"] - time.monotonic()))
        except (OSError, subprocess.SubprocessError) as error:
            # tmux may have dispatched before reporting failure. Do not kill it,
            # clear its claim, write a conflicting job RC, or try a second launch.
            write_json(self.base / "dispatch-error.json", {"at": now(), "error": str(error)})
            raise
        return {"status": "detached", "operation": str(self.base), "tmux_session": session,
                "stage_sha256": self.digest, "whole_job_seconds": WHOLE_JOB_SECONDS}

    def mark(self, event, **fields):
        with (self.base / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"at": now(), "stage": self.stage, "event": event, **fields},
                                    sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(self.base)
        print(f"{now()} {self.stage}: {event}", flush=True)

    def run(self, action, filename, *, machine=False):
        self.stage = action.removeprefix("--")
        self.mark("start")
        self.dispatching = True
        path = self.base / filename
        errors = self.base / "stderr.log"
        try:
            with path.open("xb") as log, errors.open("ab") as stderr:
                process = subprocess.Popen(self.command(action), cwd=self.exp,
                                           env=self.environment(action), stdout=log, stderr=stderr,
                                           start_new_session=True)
            self.owned.append(process)
            self.logs.extend((path, errors))
        finally:
            self.dispatching = False
            if self.pending_signal is not None:
                signum, self.pending_signal = self.pending_signal, None
                raise interruption(signum)
        while process.poll() is None:
            if time.monotonic() >= self.hard_deadline:
                raise StopRequested(124, "Whole-job deadline reached")
            time.sleep(0.05)
        code = process.returncode
        self.mark("child-exit", pid=process.pid, exit_code=code)
        if not stop_groups([process], min(self.hard_deadline,
                                         time.monotonic() + TERM_SECONDS + KILL_SECONDS)):
            raise RunnerError("Child process group cleanup is unverified")
        self.owned.remove(process)
        if code:
            raise CommandFailed(code)
        if machine:
            value = json.loads(path.read_text())
            if not isinstance(value, dict):
                raise RunnerError("Checkpoint command did not return a JSON object")
            return value

    def export(self):
        if ((self.exp / "runs").is_symlink() or self.root.is_symlink()
                or not self.root.is_dir() or {path.name for path in self.root.iterdir()} != set(FILES)):
            raise RunnerError("Verified export must contain exactly the seven new a/b run files")
        hashes = {}
        for name in FILES:
            path = self.root / name
            if path.is_symlink() or not path.is_file():
                raise RunnerError(f"Not a regular a/b export file: {name}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[f"runs/{RUN_ID}/{name}"] = digest.hexdigest()
        with (self.base / "public-output.sha256").open("x") as stream:
            for relative, digest in hashes.items():
                stream.write(f"{digest}  {relative}\n")
            stream.flush()
            os.fsync(stream.fileno())
        write_json(self.base / "export-allowlist.json", {
            "stage_sha256": self.digest, "experiment_relative": list(hashes), "sha256": hashes,
            "verification": "checkpoint_ab.py --verify-complete succeeded; controller must reverify with its trusted plan digest",
        })

    def supervise(self, token):
        reservation = json.loads((self.base / "launch.json").read_text())
        if (not isinstance(token, str) or re.fullmatch(r"[0-9a-f]{32}", token) is None
                or reservation.get("token") != token or reservation.get("stage_sha256") != self.digest):
            raise RunnerError("Internal supervisor does not match the durable launch reservation")
        # A second supervisor can neither dispatch a child nor overwrite diagnostics.
        write_json(self.base / "supervisor.json", {"pid": os.getpid(), "started_at": now()})
        self.hard_deadline = reservation["deadline_monotonic"]
        start = self.hard_deadline - WHOLE_JOB_SECONDS
        exit_code, message, cleaned = 1, "", False

        def interrupt(signum, frame):
            if self.dispatching:
                self.pending_signal = signum
            else:
                raise interruption(signum)

        previous = {sig: signal.signal(sig, interrupt)
                    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        try:
            if reservation.get("boot_id") != boot_id():
                raise RunnerError("Stale launch reservation from another boot; no scoring")
            remaining = self.hard_deadline - time.monotonic()
            if remaining <= 0:
                raise StopRequested(124, "Whole-job deadline expired before supervisor startup")
            signal.setitimer(signal.ITIMER_REAL, remaining)
            self.no_run()
            self.run("--check", "preflight.json", machine=True)
            self.no_run()
            self.run("--run-ab", "scoring.log")
            verified = self.run("--verify-complete", "verify-complete.json", machine=True)
            if verified.get("status") != "complete":
                raise RunnerError("Successful verifier did not report a complete a/b run")
            self.stage = "export"
            self.mark("start")
            self.export()
            self.stage = "complete"
            self.mark("complete")
            exit_code = 0
        except StopRequested as error:
            exit_code, message = error.code, error.message
        except CommandFailed as error:
            exit_code, message = error.code, str(error)
        except (OSError, ValueError, KeyError, TypeError, RunnerError) as error:
            message = str(error)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            try:
                cleaned = stop_groups(self.owned, min(self.hard_deadline,
                                                     time.monotonic()) + TERM_SECONDS + KILL_SECONDS)
                if not cleaned:
                    exit_code = exit_code or 1
                    message = (message + "; " if message else "") + "Owned-process cleanup unverified"
                for path in set(self.logs):
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                self.mark("exit", exit_code=exit_code, cleanup_verified=cleaned, error=message)
                write_json(self.base / "exit.json", {
                    "at": now(), "exit_code": exit_code, "stage": self.stage,
                    "cleanup_verified": cleaned, "elapsed_seconds": time.monotonic() - start,
                    "error": message, "stage_sha256": self.digest,
                })
                with (self.base / "RC").open("x") as stream:
                    stream.write(f"{exit_code}\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                sync_directory(self.base)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        if message:
            print(message, file=sys.stderr, flush=True)
        return exit_code


def main(argv):
    script, action, digest, *internal = argv
    runner = HostRunner(script, os.environ["EXP"], os.environ["OPS"], digest)
    if action == "--_supervise" and len(internal) == 1:
        return runner.supervise(internal[0])
    if internal or action not in {"--check", "--launch"}:
        raise RunnerError("Choose --check DIGEST or explicit --launch DIGEST")
    value = runner.check() if action == "--check" else runner.launch()
    print(json.dumps(value, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except StopRequested as error:
        print(f"run_ab.sh: {error.message}", file=sys.stderr)
        raise SystemExit(error.code)
    except (OSError, ValueError, KeyError, TypeError, RunnerError, subprocess.SubprocessError) as error:
        print(f"run_ab.sh: {error}", file=sys.stderr)
        raise SystemExit(2)
PYTHON
