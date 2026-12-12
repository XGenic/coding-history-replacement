#!/bin/bash
# Public-only host launcher. No action, including server startup, is the default.
set -Eeuo pipefail
case "${1:---help}" in
  --help|-h)
    cat <<'HELP'
Offline/read-only, on the provisioned host:
  bash feasibility-v4/run_b.sh --check CONTROLLER_STAGE_SHA256
Explicitly authorized paid launch, on that same host:
  bash feasibility-v4/run_b.sh --launch CONTROLLER_STAGE_SHA256

Uses /mnt/ikea-work/ops/env.sh (EXP and OPS), then detached host tmux.
The entire operation, including both servers, clients and cleanup, has one
90-minute deadline. Qwen runs before Ministral; complete sources are skipped.
An unresolved active operation is never killed, replaced or resubmitted.
Logs, exit.json, export-allowlist.json and public-output.sha256 are retained at
$OPS/feasibility-hard-v4-b/checkpoint-b/<operation>/. Export ONLY the files in
that operation's explicit allowlist, never a runs/ or ops/ directory recursively.
Verify copied public-output.sha256 on the controller against its trusted files,
then run (from the experiment root):
  .venv/bin/python feasibility-v4/checkpoint_b.py --verify-complete \
    --expect-stage-sha256 CONTROLLER_STAGE_SHA256
The controller-held digest, not a digest supplied by the host, is authoritative.
Tmux survives SSH disconnect, not host loss. Cleanup does NOT stop billing.
No provisioning, transfers, downloads or provider lifecycle actions are performed.
HELP
    exit 0 ;;
  --check|--launch) [[ $# -eq 2 ]] || { echo 'Expected action and controller stage SHA256' >&2; exit 2; } ;;
  --_supervise) [[ $# -eq 4 ]] || { echo 'Internal supervisor requires a launch reservation' >&2; exit 2; } ;;
  *) echo 'Use --check DIGEST or explicit --launch DIGEST; see --help' >&2; exit 2 ;;
esac
source /mnt/ikea-work/ops/env.sh
: "${EXP:?env.sh must set EXP}" "${OPS:?env.sh must set OPS}"
cd "$EXP"
export EXP OPS HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false USE_TORCH=0 USE_TF=0 USE_FLAX=0
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export EXP02_VRAM_GB=80 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$EXP/src"
exec "$EXP/.venv/bin/python" - "$EXP/feasibility-v4/run_b.sh" "$@" <<'PYTHON'
from __future__ import annotations

from contextlib import nullcontext

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener

WHOLE_JOB_SECONDS = 90 * 60
TERM_SECONDS = 5
KILL_SECONDS = 2
CLEANUP_RESERVE = TERM_SECONDS + KILL_SECONDS + 1
MODELS = (("qwen", 8), ("ministral", 4))
PUBLIC_FILES = tuple(
    f"runs/feasibility-hard-v4-b/{name}-{model}.{extension}"
    for model, _ in MODELS
    for name, extension in (("attempts", "jsonl"), ("bpool", "jsonl"), ("server_props", "json"))
)
OP_FILES = (
    "receipt.json", "supervisor.json", "launch-check.json", "preflight.json", "stages.jsonl", "run.log",
    "stderr.log",
    "check-qwen.json", "serve-qwen.log", "generate-qwen.log", "after-qwen.json",
    "check-ministral.json", "serve-ministral.log", "generate-ministral.log", "after-ministral.json",
    "verify-complete.json", "exit.json", "public-output.sha256", "export-allowlist.json",
)


class RunnerError(Exception):
    pass


class StopRequested(BaseException):
    def __init__(self, code, message):
        self.code = code
        self.message = message


def interruption(signum):
    return StopRequested(124 if signum == signal.SIGALRM else 128 + signum,
                         "Whole-job deadline reached" if signum == signal.SIGALRM
                         else f"Signal {signal.Signals(signum).name}")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, value, *, exclusive=False):
    # Reservations and final receipts must survive an ordinary host-side restart.
    if exclusive:
        with path.open("x") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    else:
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sources(value):
    result = value.get("sources") if isinstance(value, dict) else None
    if not isinstance(result, dict) or set(result) != {model for model, _ in MODELS}:
        raise RunnerError("Preflight must report exactly the Qwen and Ministral sources")
    for model, _ in MODELS:
        row = result[model]
        if (not isinstance(row, dict)
                or any(type(row.get(key)) is not int for key in ("expected", "completed", "pending"))
                or type(row.get("export_ready")) is not bool
                or row["expected"] != 165 or row["completed"] < 0 or row["pending"] < 0
                or row["completed"] + row["pending"] != 165):
            raise RunnerError(f"Invalid fixed 165-start public source counts: {model}")
    return result


def group_alive(process):
    try:
        os.killpg(process.pid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_groups(processes, hard_deadline):
    """Signal only new-session groups we spawned, never anything found by port."""
    processes = list(processes)
    for process in processes:
        if group_alive(process):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    until = min(time.monotonic() + TERM_SECONDS, hard_deadline - KILL_SECONDS)
    while time.monotonic() < until:
        for process in processes:
            process.poll()
        if not any(group_alive(process) for process in processes):
            return True
        time.sleep(0.05)
    for process in processes:
        if group_alive(process):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    until = min(time.monotonic() + KILL_SECONDS, hard_deadline)
    while time.monotonic() < until:
        for process in processes:
            process.poll()
        if not any(group_alive(process) for process in processes):
            return True
        time.sleep(0.05)
    for process in processes:
        process.poll()
    return not any(group_alive(process) for process in processes)


def assert_port_free():
    # Binding, rather than a health request, also catches wildcard listeners.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", 8080))
        except OSError as exc:
            raise RunnerError("Port 8080 is occupied; its existing owner will not be touched") from exc


def owned_listener(process):
    """Reject a startup race with an unrelated listener before contacting HTTP."""
    listeners = set()
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        for line in table.read_text().splitlines()[1:]:
            row = line.split()
            address, port = row[1].split(":")
            if port.upper() == "1F90" and row[3] == "0A":
                if table.name != "tcp" or address.upper() != "0100007F":
                    raise RunnerError("Port 8080 has a non-loopback or competing listener")
                listeners.add(row[9])
    if not listeners:
        return False
    sockets = set()
    for directory in Path("/proc").iterdir():
        if not directory.name.isdecimal():
            continue
        try:
            fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) != process.pid or int(fields[3]) != process.pid:
                continue
            for fd in (directory / "fd").iterdir():
                try:
                    link = os.readlink(fd)
                except FileNotFoundError:
                    continue
                if link.startswith("socket:["):
                    sockets.add(link[8:-1])
        except (FileNotFoundError, ProcessLookupError):
            continue
    if not listeners <= sockets:
        raise RunnerError("Port 8080 is not exclusively owned by this operation's server")
    return True


class HostRunner:
    def __init__(self, script, exp, ops, digest):
        self.script = Path(script).resolve()
        self.exp = Path(exp).resolve(strict=True)
        self.ops = Path(ops).resolve(strict=True)
        if self.script != self.exp / "feasibility-v4/run_b.sh":
            raise RunnerError("Run the staged feasibility-v4/run_b.sh from its experiment root")
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise RunnerError("A lowercase controller-held 64-hex stage SHA256 is mandatory")
        self.digest = digest
        self.base = self.ops / "feasibility-hard-v4-b/checkpoint-b"
        self.active = self.base / "active.json"
        self.python = str(self.exp / ".venv/bin/python")
        self.owned = []
        self.stage = "reserved"
        self.dispatching = False
        self.pending_signal = None
        self.op = None
        self.hard_deadline = time.monotonic() + WHOLE_JOB_SECONDS

    def command(self, action, model=None):
        args = [self.python, "feasibility-v4/checkpoint_b.py", action]
        if model:
            args.append(model)
        return args + ["--expect-stage-sha256", self.digest]

    def no_active(self):
        if self.active.exists() or self.active.is_symlink():
            raise RunnerError(f"Unresolved prior operation: {self.active}; inspect it, do not resubmit")

    def check(self):
        self.no_active()
        # No logs, locks, directories or HTTP here; public rendering loads offline tokenizers.
        result = subprocess.run(self.command("--check"), cwd=self.exp, check=True,
                                stdout=subprocess.PIPE, text=True, timeout=60)
        value = json.loads(result.stdout)
        sources(value)
        return value

    def launch(self):
        self.hard_deadline = time.monotonic() + WHOLE_JOB_SECONDS
        value = self.check()  # Authenticate the public stage before creating an operation.
        if shutil.which("tmux") is None:
            raise RunnerError("Host tmux is required; nothing was started")
        self.base.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        operation = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{token[:12]}"
        session = f"feasibility-b-{token[:12]}"
        reservation = {"operation": operation, "token": token, "stage_sha256": self.digest,
                       "created_at": now(), "deadline_monotonic": self.hard_deadline,
                       "whole_job_seconds": WHOLE_JOB_SECONDS, "tmux_session": session}
        # O_EXCL also arbitrates simultaneous launchers after their read-only checks.
        write_json(self.active, reservation, exclusive=True)
        self.op = self.base / operation
        self.op.mkdir()
        write_json(self.op / "receipt.json", {
            key: val for key, val in reservation.items() if key != "token"
        } | {"public_outputs": PUBLIC_FILES, "server_url": "http://127.0.0.1:8080",
             "models": [{"model": model, "slots": slots, "ctx_per_slot": 16384}
                        for model, slots in MODELS],
             "billing_control": "none; process cleanup does not stop provider billing"})
        write_json(self.op / "launch-check.json", value)
        command = shlex.join(["bash", str(self.script), "--_supervise", self.digest, operation, token])
        command += " > " + shlex.quote(str(self.op / "run.log")) + " 2>&1"
        # A tmux error may occur after pane dispatch. Leave the reservation unresolved.
        subprocess.run(["tmux", "new-session", "-d", "-s", session, command],
                       cwd=self.exp, check=True,
                       timeout=max(0.1, self.hard_deadline - time.monotonic() - CLEANUP_RESERVE))
        return {"status": "detached", "operation": str(self.op), "tmux_session": session,
                "stage_sha256": self.digest, "whole_job_seconds": WHOLE_JOB_SECONDS}

    def mark(self, stage):
        self.stage = stage
        with (self.op / "stages.jsonl").open("a") as stream:
            stream.write(json.dumps({"at": now(), "stage": stage}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(f"{now()} {stage}", flush=True)

    def spawn(self, args, filename, *, machine=False):
        # Do not let a signal strand a child between Popen and ownership registration.
        # Deferring the handler (not masking OS signals) leaves child masks unchanged.
        self.dispatching = True
        try:
            errors = ((self.op / "stderr.log").open("ab") if machine
                      else nullcontext(subprocess.STDOUT))
            with errors as error_stream, (self.op / filename).open("wb") as log:
                process = subprocess.Popen(args, cwd=self.exp, stdout=log, stderr=error_stream,
                                           start_new_session=True)
            self.owned.append(process)
        finally:
            self.dispatching = False
            if self.pending_signal is not None:
                signum, self.pending_signal = self.pending_signal, None
                raise interruption(signum)
        return process

    def wait(self, process, *, server=None):
        while process.poll() is None:
            if server is not None and server.poll() is not None:
                raise RunnerError("Owned model server exited during generation")
            if time.monotonic() >= self.hard_deadline - CLEANUP_RESERVE:
                raise StopRequested(124, "Whole-job deadline reached")
            time.sleep(0.1)
        code = process.returncode
        if not stop_groups([process], self.hard_deadline):
            raise RunnerError("Child process group did not finish bounded cleanup")
        self.owned.remove(process)
        if code:
            raise RunnerError(f"Command failed with exit status {code}; inspect {self.op}")

    def run_json(self, action, filename, model=None, *, server=None):
        process = self.spawn(self.command(action, model), filename, machine=True)
        self.wait(process, server=server)
        return json.loads((self.op / filename).read_text())

    def confirm_source(self, model):
        row = sources(self.run_json("--check", f"after-{model}.json"))[model]
        if row["pending"] or not row["export_ready"]:
            raise RunnerError(f"Source block or public export is incomplete after publication: {model}")

    def ready(self, server):
        opener = build_opener(ProxyHandler({}))  # Fixed loopback; never inherited HTTP proxies.
        ready_deadline = min(time.monotonic() + 300, self.hard_deadline - CLEANUP_RESERVE)
        while time.monotonic() < ready_deadline:
            if server.poll() is not None:
                raise RunnerError("Owned model server exited before readiness")
            if owned_listener(server):
                try:
                    with opener.open("http://127.0.0.1:8080/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok" and owned_listener(server):
                            return
                except (HTTPError, URLError, TimeoutError, ConnectionError):
                    pass
            time.sleep(0.2)
        raise RunnerError("Owned loopback server did not become healthy before its bounded deadline")

    def export_receipt(self):
        lines = []
        for relative in PUBLIC_FILES:
            path = self.exp / relative
            if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                raise RunnerError(f"Missing or symlinked public export: {relative}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            lines.append(f"{digest.hexdigest()}  {relative}\n")
        path = self.op / "public-output.sha256"
        with path.open("x") as stream:
            stream.writelines(lines)
            stream.flush()
            os.fsync(stream.fileno())

    def supervise(self, operation, token):
        reservation = json.loads(self.active.read_text())
        if (reservation.get("operation") != operation or reservation.get("token") != token
                or reservation.get("stage_sha256") != self.digest
                or Path(operation).name != operation or operation in {".", ".."}):
            raise RunnerError("Internal supervisor does not match the durable launch reservation")
        self.op = self.base / operation
        write_json(self.op / "supervisor.json", {"pid": os.getpid(), "started_at": now()},
                   exclusive=True)
        self.hard_deadline = reservation["deadline_monotonic"]
        start = self.hard_deadline - WHOLE_JOB_SECONDS
        exit_code = 1
        message = ""
        cleaned = False

        def interrupt(signum, frame):
            if self.dispatching:
                self.pending_signal = signum
                return
            raise interruption(signum)

        previous = {sig: signal.signal(sig, interrupt)
                    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
        try:
            remaining = self.hard_deadline - CLEANUP_RESERVE - time.monotonic()
            if remaining <= 0:
                raise StopRequested(124, "Whole-job deadline expired before supervisor startup")
            signal.setitimer(signal.ITIMER_REAL, remaining)
            self.mark("preflight")
            sources(self.run_json("--check", "preflight.json"))
            for model, slots in MODELS:
                self.mark(f"check-{model}")
                counts = sources(self.run_json("--check", f"check-{model}.json"))
                if counts[model]["pending"] == 0:
                    if not counts[model]["export_ready"]:
                        self.mark(f"publish-cached-{model}")
                        self.run_json("--generate", f"generate-{model}.log", model)
                        self.confirm_source(model)
                    else:
                        self.mark(f"skip-complete-{model}")
                    continue
                assert_port_free()
                self.mark(f"serve-{model}")
                server = self.spawn([self.python, "-m", "exp02.llm_server", "--model", model,
                                     "--n-parallel", str(slots), "--ctx-per-slot", "16384",
                                     "--port", "8080"], f"serve-{model}.log")
                self.ready(server)
                self.mark(f"generate-{model}")
                self.run_json("--generate", f"generate-{model}.log", model, server=server)
                self.mark(f"stop-{model}")
                if not stop_groups([server], self.hard_deadline):
                    raise RunnerError("Owned server did not finish bounded cleanup")
                self.owned.remove(server)
                self.confirm_source(model)
            self.mark("verify-complete")
            counts = sources(self.run_json("--verify-complete", "verify-complete.json"))
            if any(row["pending"] or not row["export_ready"] for row in counts.values()):
                raise RunnerError("Complete verification still reports pending starts or missing public exports")
            self.export_receipt()
            self.mark("complete")
            exit_code = 0
        except StopRequested as exc:
            exit_code, message = exc.code, exc.message
        except (OSError, ValueError, KeyError, TypeError, RunnerError, subprocess.SubprocessError) as exc:
            message = str(exc)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            try:
                cleaned = stop_groups(self.owned, self.hard_deadline)
                if not cleaned:
                    exit_code = exit_code or 1
                    message = (message + "; " if message else "") + "Cleanup unverified; reservation retained"
                write_json(self.op / "exit.json", {
                    "at": now(), "exit_code": exit_code, "stage": self.stage,
                    "cleanup_verified": cleaned, "elapsed_seconds": time.monotonic() - start,
                    "error": message, "stage_sha256": self.digest,
                })
                write_json(self.op / "export-allowlist.json", {
                    "experiment_relative": list(PUBLIC_FILES),
                    "operation_directory": str(self.op),
                    "operation_relative": [name for name in OP_FILES
                                           if name == "export-allowlist.json" or (self.op / name).is_file()],
                    "verification": "Use controller-held stage SHA256 with checkpoint_b.py --verify-complete; host hashes are transfer receipts, not authority",
                })
                if cleaned:
                    active = json.loads(self.active.read_text())
                    if active.get("operation") == operation and active.get("token") == token:
                        self.active.unlink()
                        fd = os.open(self.base, os.O_RDONLY | os.O_DIRECTORY)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        if message:
            print(message, file=sys.stderr, flush=True)
        return exit_code


def main(argv):
    script, action, digest, *internal = argv
    runner = HostRunner(script, os.environ["EXP"], os.environ["OPS"], digest)
    if action == "--_supervise":
        return runner.supervise(*internal)
    value = runner.check() if action == "--check" else runner.launch()
    print(json.dumps(value, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError, RunnerError, subprocess.SubprocessError) as exc:
        print(f"run_b.sh: {exc}", file=sys.stderr)
        raise SystemExit(2)
PYTHON
