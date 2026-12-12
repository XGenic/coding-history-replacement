#!/usr/bin/env bash
# No provisioning, transfer, retry, resume, or provider lifecycle action.
set -Eeuo pipefail
MODE="${1:---help}"
case "$MODE" in
  --help|-h)
    [[ $# -le 1 ]] || { echo 'Help takes no arguments' >&2; exit 2; }
    cat <<'HELP'
Prepared-stage commands, from the experiment root:
  bash phase1-final-code-v1/launch.sh --check DIGEST
  bash phase1-final-code-v1/launch.sh --launch DIGEST

DIGEST is the independently held SHA-256 of phase1-final-code-v1/freeze.json.
Help has no effects. --check is portable, offline, read-only, and needs no OPS.
--launch is host-only and requires separate explicit paid-run authorization.
It sources the existing /mnt/ikea-work/ops/env.sh (EXP, OPS), uses the attached
volume's existing .venv and model cache, and changes no machine configuration.
One permanent atomic $OPS/phase1-final-code-v1 reservation forbids every retry,
including a failed/uncertain tmux dispatch, timeout, or earlier successful run.
A detached tmux job has ONE whole 20-minute deadline, including fresh preflight,
run, and portable verification. Only its own child process groups are killed.
Laptop disconnection does not stop tmux; host loss can. No automatic retry.
Logs and status.json remain in the reservation. Only a verified success creates
export-allowlist.json, naming exactly these five files (never copy a directory):
  runs/phase1-final-code-v1/start.json
  runs/phase1-final-code-v1/diagnostics.json
  runs/phase1-final-code-v1/scores.jsonl
  runs/phase1-final-code-v1/thermal.jsonl
  runs/phase1-final-code-v1/receipt.json
After copying only those files, use the trusted stage and controller-held digest:
  .venv/bin/python phase1-final-code-v1/checkpoint.py --verify-complete \
    --expect-stage-sha256 DIGEST
Host hashes are transfer receipts, not independent trust anchors. Cleanup does
NOT stop provider billing: explicitly release the provider separately later.
HELP
    exit 0 ;;
  --check|--launch)
    [[ $# -eq 2 ]] || { echo 'Expected action and trusted stage SHA-256' >&2; exit 2; } ;;
  --_supervise)
    [[ $# -eq 3 && $3 =~ ^[0-9a-f]{32}$ ]] || { echo 'Invalid internal reservation' >&2; exit 2; } ;;
  *) echo 'Use --help, --check DIGEST, or --launch DIGEST' >&2; exit 2 ;;
esac
DIGEST="$2"
[[ "$DIGEST" =~ ^[0-9a-f]{64}$ ]] || { echo 'Expected lowercase trusted 64-hex stage SHA-256' >&2; exit 2; }
STAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SCRIPT="$STAGE/launch.sh"
LOCAL_EXP="$(cd -- "$STAGE/.." && pwd -P)"
EXP="$LOCAL_EXP"
if [[ "$MODE" != --check ]]; then
  unset EXP OPS
  source /mnt/ikea-work/ops/env.sh
  : "${EXP:?env.sh must set EXP}" "${OPS:?env.sh must set OPS}"
  [[ "$(cd -- "$EXP" && pwd -P)" == "$LOCAL_EXP" ]] || { echo 'Run the attached-volume staged launcher' >&2; exit 2; }
fi
cd -- "$EXP"
PYTHON="$EXP/.venv/bin/python"
[[ -x "$PYTHON" ]] || { echo 'The prepared .venv/bin/python is required' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$EXP/src"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0 USE_TORCH=0
# Bootstrap outside checkpoint.py: authenticate the freeze and both executable
# entrypoints with shell sha256sum before importing or executing stage code.
if [[ "$MODE" != --_supervise ]]; then
ACTUAL="$(sha256sum -- "$STAGE/freeze.json")"
[[ "${ACTUAL%% *}" == "$DIGEST" ]] || { echo 'Stage freeze SHA-256 mismatch' >&2; exit 2; }
MEMBERS="$("$PYTHON" - "$STAGE/freeze.json" <<'PY'
import json, re, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    members = json.load(stream)["members_sha256"]
values = [members[name] for name in ("launch.sh", "checkpoint.py")]
if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in values):
    raise SystemExit("Invalid executable member hashes")
print(*values)
PY
)"
read -r LAUNCH_SHA CHECKPOINT_SHA <<< "$MEMBERS"
for NAME in launch.sh checkpoint.py; do
  EXPECTED="$LAUNCH_SHA"
  [[ "$NAME" != checkpoint.py ]] || EXPECTED="$CHECKPOINT_SHA"
  [[ ! -L "$STAGE/$NAME" && -f "$STAGE/$NAME" ]] || { echo 'Refusing non-regular stage entrypoint' >&2; exit 2; }
  ACTUAL="$(sha256sum -- "$STAGE/$NAME")"
  [[ "${ACTUAL%% *}" == "$EXPECTED" ]] || { echo "Stage $NAME SHA-256 mismatch" >&2; exit 2; }
done
fi
if [[ "$MODE" == --check ]]; then
  exec "$PYTHON" "$STAGE/checkpoint.py" --check --expect-stage-sha256 "$DIGEST"
fi
export EXP OPS
exec "$PYTHON" - "$SCRIPT" "$MODE" "$DIGEST" "${3:-}" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

RUN_ID = "phase1-final-code-v1"
SECONDS = 20 * 60
FILES = ("start.json", "diagnostics.json", "scores.jsonl", "thermal.jsonl", "receipt.json")
script, mode, digest, token = sys.argv[1:]
exp = Path(os.environ["EXP"]).resolve(strict=True)
ops = Path(os.environ["OPS"]).resolve(strict=True)
base = ops / RUN_ID
root = exp / "runs" / RUN_ID
python = str(exp / ".venv/bin/python")


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


if mode == "--launch":
    if (exp / "runs").is_symlink() or root.exists() or root.is_symlink():
        raise SystemExit("Prior output or symlinked runs directory: no resume or resubmission")
    token = uuid.uuid4().hex
    session = "final-code-" + token[:12]
    reservation = {"stage_sha256": digest, "token": token, "boot_id": boot_id(),
                   "deadline_monotonic": time.monotonic() + SECONDS,
                   "whole_job_seconds": SECONDS, "tmux_session": session,
                   "billing_control": "none; release provider explicitly later"}
    # This is the sole claim. It is NEVER removed, even if dispatch is uncertain.
    try:
        base.mkdir(mode=0o700)
    except FileExistsError:
        raise SystemExit("Prior/unresolved permanent reservation: no retry or resume")
    sync_directory(ops)
    write_json(base / "reservation.json", reservation)
    dispatch = None
    try:
        dispatch = subprocess.Popen(["tmux", "new-session", "-d", "-s", session,
                                     "bash", script, "--_supervise", digest, token],
                                    cwd=exp, start_new_session=True)
        try:
            rc = dispatch.wait(timeout=max(0.001, reservation["deadline_monotonic"] - time.monotonic()))
        finally:
            # The tmux client group is ours; a dispatched tmux session is separate.
            try:
                os.killpg(dispatch.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            dispatch.wait(timeout=2)
        if rc:
            raise subprocess.CalledProcessError(rc, "tmux new-session")
    except (OSError, subprocess.SubprocessError) as error:
        write_json(base / "dispatch-error.json", {"error": str(error), "stage_sha256": digest})
        # A dispatch may already have happened. Do not cancel, clear, or retry it.
        raise SystemExit("Tmux dispatch failed/uncertain; reservation remains permanent")
    print(json.dumps({"status": "detached", "operation": str(base), "tmux_session": session,
                      "stage_sha256": digest, "whole_job_seconds": SECONDS}, sort_keys=True))
    raise SystemExit(0)

with (base / "reservation.json").open(encoding="utf-8") as stream:
    reservation = json.load(stream)
if (reservation.get("token") != token or reservation.get("stage_sha256") != digest
        or reservation.get("boot_id") != boot_id()):
    raise SystemExit("Internal reservation does not match this host, stage and invocation")
try:
    (base / "job-started").mkdir(mode=0o700)
except FileExistsError:
    raise SystemExit("Supervisor already started; no duplicate or resume")

# All checkpoint children are session/process-group leaders owned by this job.
# One alarm spans all three commands; no per-command deadline resets or retries.
current = None
spawning = False
pending_signal = None
stage = "preflight"
code = 1
error = None


class Interrupted(Exception):
    def __init__(self, signum):
        self.code = 124 if signum == signal.SIGALRM else 128 + signum
        super().__init__("Whole-job deadline reached" if signum == signal.SIGALRM
                         else f"Supervisor interrupted by signal {signum}")


def interrupt(signum, frame):
    global pending_signal
    if spawning:
        pending_signal = signum
    else:
        raise Interrupted(signum)


def stop_owned():
    global current
    if current is None:
        return
    # Kill the complete owned group, including leftovers after its leader exits.
    # SIGKILL is intentional: nothing paid continues through a deadline/failed gate.
    try:
        os.killpg(current.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    current.wait(timeout=2)
    current = None


def checkpoint(action, log_name):
    global current, spawning, pending_signal
    print(f"{time.time():.3f} {action} start", flush=True)
    env = dict(os.environ, USE_TORCH="1" if action == "--run" else "0")
    with (base / log_name).open("xb") as output:
        spawning = True
        try:
            args = (["bash", script, "--check", digest] if action == "--check" else
                    [python, str(exp / RUN_ID / "checkpoint.py"), action,
                     "--expect-stage-sha256", digest])
            current = subprocess.Popen(args, cwd=exp, env=env, stdout=output,
                                       start_new_session=True)
        finally:
            spawning = False
        if pending_signal is not None:
            raise Interrupted(pending_signal)
        rc = current.wait()
    stop_owned()
    if rc:
        raise RuntimeError(f"{action} failed with exit status {rc}")
    with (base / log_name).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"{action} did not return one JSON object")
    print(f"{time.time():.3f} {action} verified exit", flush=True)
    return value


with (base / "run.log").open("x", encoding="utf-8", buffering=1) as log:
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupt)
    try:
        remaining = reservation["deadline_monotonic"] - time.monotonic()
        if remaining <= 0:
            raise Interrupted(signal.SIGALRM)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        checkpoint("--check", "check.json")
        stage = "run"
        checkpoint("--run", "run.json")
        stage = "verify-complete"
        receipt = checkpoint("--verify-complete", "verify.json")
        if receipt.get("status") != "complete" or receipt.get("paid_continuation") is not False:
            raise RuntimeError("Portable verifier did not confirm complete, non-continuing output")
        stage = "export-gate"
        if (exp / "runs").is_symlink() or root.is_symlink():
            raise RuntimeError("Refusing symlinked output root")
        files = []
        for name in FILES:
            path = root / name
            if path.is_symlink() or not path.is_file():
                raise RuntimeError(f"Missing or non-regular verified export: {name}")
            with path.open("rb") as stream:
                output_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            files.append({"path": f"runs/{RUN_ID}/{name}", "sha256": output_sha256})
        if time.monotonic() >= reservation["deadline_monotonic"]:
            raise Interrupted(signal.SIGALRM)
        # Paid work, verification and export validation have all completed in time.
        signal.setitimer(signal.ITIMER_REAL, 0)
        write_json(base / "export-allowlist.json", {"status": "verified", "stage_sha256": digest,
                                                   "files": files})
        code = 0
    except Interrupted as exc:
        code, error = exc.code, str(exc)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        try:
            stop_owned()
        except Exception as exc:
            code, error = 1, f"Owned-process cleanup failed: {exc}"
        if code:
            (base / "export-allowlist.json").unlink(missing_ok=True)
        write_json(base / "status.json", {"status": "verified" if code == 0 else "failed",
                                          "exit_code": code, "stage": stage, "error": error,
                                          "stage_sha256": digest,
                                          "billing_control": "none; release provider explicitly later"})
raise SystemExit(code)
PY
