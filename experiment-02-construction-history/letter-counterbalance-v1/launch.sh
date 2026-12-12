#!/bin/sh
""":"
exec python3 -I -B "$0" "$@"
":"""
# Offline verification and explicitly approved, one-attempt scoring supervision.
# Independent snapshot of the authenticated matched predecessor:
# freeze bed6db9c63ffa30ff25756b00d11b13796a74614f8cd80e00e710e1341a7afbb.
from __future__ import annotations

import argparse
import ctypes
from decimal import Decimal, InvalidOperation
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import time
import uuid

sys.dont_write_bytecode = True
RUN_ID = "letter-counterbalance-v1"
WHOLE_JOB_SECONDS = 4500
EXPORT_RESERVE_SECONDS = 180
VERIFY_RESERVE_SECONDS = 240
STOP_HEADROOM_SECONDS = 600
TERM_SECONDS = 3
KILL_SECONDS = 3
MAX_PUBLIC_BYTES = 128 * 1024 * 1024
MAX_LOG_BYTES = 4 * 1024 * 1024
SCIENTIFIC_FILES = ("start.json", "identity.json", "diagnostics.json", "attempts.jsonl",
                    "scores.jsonl", "thermal.jsonl", "result.json", "receipt.json")
FAILURE_FILES = SCIENTIFIC_FILES + ("failure.json",)
OPS_FILES = ("approval.json", "reservation.json", "preflight.json", "watchdog.json",
             "supervisor.json", "check.json", "run.json", "verify.json", "worker-result.json",
             "cleanup.json", "exit.json", "status.json", "run.log")
PAYLOAD_FILES = ("PROTOCOL.md", "analysis_plan.py", "stimuli.py", "diagnostics.py",
                 "checkpoint.py", "release.py", "launch.sh", "panel.json",
                 "contexts.jsonl", "audit.json", "diagnostic-plan.json")
BILLING = "Cleanup does not stop billing; the named owner must stop/release the provider allocation."
HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parent
_RELEASE_MODULES = {}
HELP = """No action is the default. No command provisions, connects to a host, downloads,
starts an HTTP server, or stops a provider allocation. --check is CPU-only,
read-only, opens no socket and performs no hardware/model probe.

From an authenticated public deployment, using its existing trusted Python:
  bash letter-counterbalance-v1/launch.sh --check --expect-stage-sha256 PIN
  bash letter-counterbalance-v1/launch.sh --launch --expect-stage-sha256 PIN \
    --approval /absolute/fresh-controller-approval.json
  bash letter-counterbalance-v1/launch.sh --verify-export \
    --expect-stage-sha256 PIN --approval /absolute/original-controller-approval.json \
    --export-root /absolute/unpacked-public-export

Source the already validated host environment and activate its pinned venv first.
The shell uses python3 from that environment; invoking this file with an absolute
trusted Python is also supported. Preserve EXP, OPS, HF_HOME and HF_HUB_CACHE;
no host env.sh, build metadata, caches or global settings are changed. Paid run
children get USE_TORCH=1 even when the caller used USE_TORCH=0 for CPU preparation.
All HF access is offline/local. Only checkpoint --run probes hardware/loads weights.

--launch alone spends permission, from a fresh absolute approval JSON. It binds
stage SHA, deployment, mounted volume/source/filesystem, boot/machine/hostname,
Python/cache paths, actual accrued accounting and actual volume/IP/other rates.
There is ONE permanent $OPS/letter-counterbalance-v1 reservation: do not
remove it, resume, replace or retry after an uncertain dispatch or any failure.
The private host-side real tmux job survives submitter/SSH disconnect, not host
loss. A subreaper watchdog supervises fresh sessions and escaped descendants;
worker failure, signal, tmux loss or deadline triggers cleanup and partial export.
The checkpoint alone owns the scientific lock; the launcher never acquires it.
Cleanup does not stop billing; the named owner must explicitly stop the allocation.
Exactly 38 fixed diagnostic forwards gate 1008 new BA study forwards (1046 maximum
total). Historical AB controls are never rerun. No X/B servers, health inference,
analysis, retries or automatic next stage are run.

Approval JSON schema (all fields required, no hidden environment overrides):
  schema: letter-counterbalance-v1-approval-v1
  approval_id, stage_sha256, deployment_root, hostname, host_boot_id,
  host_machine_id_sha256, python_executable, volume_mount, volume_source,
  volume_fstype, hf_home, hf_hub_cache, stop_owner, export_owner: strings
  approved_at_unix, expires_at_unix, accounting_as_of_unix,
  job_deadline_unix, provider_stop_by_unix: integer UTC epoch seconds
  budget_usd, accrued_usd, gpu_usd_per_hour, volume_usd_per_hour,
  ip_usd_per_hour, other_usd_per_hour: nonnegative decimal strings
  rate_evidence: nonempty public text explaining the actual GPU/volume/IP/other rates
  authorized_scientific_cells: 1008; authorized_diagnostic_forwards: 38
The approval expires within ten minutes of signing. gpu_usd_per_hour must be
positive and explicitly approved; actual volume, IP, other costs and
already-accrued charges count. No earlier host or rate approval authorizes this job.
The job ends by its absolute deadline (at most 75 minutes from launch, INCLUDING
cleanup/export), at least ten minutes before the absolute provider-stop deadline.
Budget projection includes all accounting accrual through that provider deadline.
Approve earlier shutdown, not a rolling deadline or reset-to-zero accounting.

Operation paths are printed on dispatch. Follow status.json/run.log on the host;
attach only to its printed PRIVATE socket/session if needed. Do not launch again.
Reserve the final three job minutes for cleanup/export; on-host --verify-complete
runs only with >=4 minutes remaining before that reserve; CPU preparation and
verification each have a four-minute timeout. Export occurs on failure as well:
missing data remain missing, never manufactured receipts/certificates.
Copy ONLY public-export.tar plus archive.json from the operation, never recursive
runs/, ops/, caches, raw grading data or historical runs. The archive is allowlisted,
contains public-output.sha256, export-manifest.json and flat science/ files; receipt.json
only when the checkpoint actually wrote one. Archive it before provider stop.

Controller: unpack into a new empty directory, compare archive.json's SHA with an
independently recorded transfer digest, and run --verify-export with the controller's
trusted PIN and ORIGINAL approval. It independently checks exact allowlists,
checksums, authorization, deadlines, cleanup/status/clean exit, and the local
checkpoint's portable complete verifier. A verified partial archive is NOT a
complete scientific result. Mirror the verified public archive to durable storage.
The named lifecycle owner must then explicitly stop/release (or approved hibernate)
the provider allocation and confirm billing/storage/IP disposition. Neither tmux
completion, GPU cleanup nor this script performs or proves provider shutdown.
"""


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("An independently held lowercase 64-hex SHA256 is required")
    return value


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError(f"Symlink is not an approved payload/output path: {path}")
    return path


def _relative(root, name):
    if (not isinstance(name, str) or not name or "\\" in name or "\x00" in name
            or Path(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))):
        raise ValueError("Unsafe relative file name")
    return _safe(Path(root) / name)


def _read_bytes(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Not a regular file: {path}")
        return stream.read()


def _sha(path):
    fd = os.open(_safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Not a regular file: {path}")
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
    def pairs(rows):
        value = {}
        for name, item in rows:
            if name in value:
                raise ValueError("Duplicate JSON key")
            value[name] = item
        return value
    def constant(value):
        raise ValueError("Nonfinite JSON value")
    result = json.loads(_read_bytes(path), object_pairs_hook=pairs, parse_constant=constant)
    if not isinstance(result, dict):
        raise ValueError("Expected one JSON object")
    return result


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, value, *, replace=False):
    path = _safe(path)
    data = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.new")
    try:
        with temporary.open("xb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            # Publish complete durable bytes atomically without replacing an
            # existing reservation/handshake on any replay or concurrent writer.
            os.link(temporary, path, follow_symlinks=False)
    finally:
        temporary.unlink(missing_ok=True)
    _sync(path.parent)


def _authenticate(root, pin, *, runtime):
    """Authenticate source bytes before import; retain the release-owned CPU guard."""
    # The launcher is always CPU-only. A separate exec starts the paid torch
    # process; never import runtime helpers with the caller's stale live flags.
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                      USE_TORCH="0", USE_TF="0", USE_FLAX="0", PYTHONDONTWRITEBYTECODE="1")
    root = _safe(root)
    stage = root / RUN_ID
    if _sha(stage / "freeze.json") != _digest(pin):
        raise ValueError("Stage freeze differs from external controller pin")
    freeze = _json(stage / "freeze.json")
    files, dependencies = freeze.get("files"), freeze.get("external_dependencies_sha256")
    expected = {f"{RUN_ID}/{name}" for name in PAYLOAD_FILES}
    if not isinstance(files, dict) or set(files) != expected or not isinstance(dependencies, dict):
        raise ValueError("Frozen executable/data allowlist differs")
    for name, entry in files.items():
        path = _relative(root, name)
        if not isinstance(entry, dict) or _sha(path) != _digest(entry.get("sha256")):
            raise ValueError(f"Frozen payload differs: {name}")
    for name, digest in dependencies.items():
        if _sha(_relative(root, name)) != _digest(digest):
            raise ValueError(f"Frozen external dependency differs: {name}")
    key = (str(stage), pin)
    module = _RELEASE_MODULES.get(key)
    if module is None:
        path = stage / "release.py"
        source = _read_bytes(path)
        if hashlib.sha256(source).hexdigest() != files[f"{RUN_ID}/release.py"]["sha256"]:
            raise ValueError("Release source changed before authenticated execution")
        name = "_letter_supervisor_release_" + hashlib.sha256(os.fsencode(stage)).hexdigest() + "_" + pin
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            # Never let a timestamp/size-valid stale pyc replace authenticated bytes.
            exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        _RELEASE_MODULES[key] = module
    if runtime:
        # Only this authenticated module may install and recognize its sentinel.
        # Reusing the module retains ownership on repeated authentication calls.
        module.install_cpu_guard()
    return (module.load_freeze if runtime else module.verify_payload)(root, pin)


def _environment(action):
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "TMUX", "TMUX_PANE", "EXP02_LETTER_SUPERVISOR_TOKEN"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0",
               USE_TORCH="1" if action == "--run" else "0")
    return env


def _checkpoint(root, pin, action, output_root=None):
    command = [sys.executable, "-I", "-B", str(Path(root) / RUN_ID / "checkpoint.py"), action,
               "--expect-stage-sha256", pin]
    if output_root is not None:
        command.extend(("--output-root", str(output_root)))
    return command


def _boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()


def _identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": int(pid), "ppid": int(fields[1]), "pgid": int(fields[2]),
                "start_ticks": int(fields[19]), "state": fields[0]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def _same(identity):
    current = _identity(identity["pid"])
    return bool(current and current["start_ticks"] == identity["start_ticks"]
                and current["state"] not in ("Z", "X"))


def _descendants():
    """Subreaper adoption retains double-forked/setsid children as owned children."""
    rows = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            row = _identity(int(entry.name))
            if row:
                rows[row["pid"]] = row
    owned = {os.getpid()}
    while True:
        extra = {pid for pid, row in rows.items() if row["ppid"] in owned} - owned
        if not extra:
            break
        owned.update(extra)
    return [rows[pid] for pid in owned if pid != os.getpid() and pid in rows]


_PIDFD_LIBC = None


def _libc_pidfd(name, syscall_number, *arguments):
    """Use kernel pidfds when the pinned Python omits its optional bindings."""
    global _PIDFD_LIBC
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Linux pidfd supervision is required")
    if _PIDFD_LIBC is None:
        _PIDFD_LIBC = ctypes.CDLL(None, use_errno=True)
    function = getattr(_PIDFD_LIBC, name, None)
    ctypes.set_errno(0)
    if function is not None:
        function.argtypes = [type(argument) for argument in arguments]
        function.restype = ctypes.c_int
        result = function(*arguments)
    else:
        # These two supported Linux architectures use the same syscall numbers.
        # Never substitute an ordinary PID signal on an unknown ABI/kernel.
        if os.uname().machine not in ("x86_64", "aarch64"):
            raise RuntimeError("No libc pidfd symbol or supported Linux syscall ABI")
        syscall = _PIDFD_LIBC.syscall
        syscall.restype = ctypes.c_long
        result = syscall(ctypes.c_long(syscall_number), *arguments)
    if result == -1:
        error = ctypes.get_errno()
        if not error:
            raise RuntimeError(f"{name} failed without errno")
        raise OSError(error, f"{name}: {os.strerror(error)}")
    return result


def _pidfd_open(pid):
    function = getattr(os, "pidfd_open", None)
    if function is not None:
        return function(pid, 0)
    return _libc_pidfd("pidfd_open", 434, ctypes.c_int(pid), ctypes.c_uint(0))


def _pidfd_send_signal(fd, sig):
    function = getattr(signal, "pidfd_send_signal", None)
    if function is not None:
        function(fd, sig, None, 0)
        return
    _libc_pidfd("pidfd_send_signal", 424, ctypes.c_int(fd), ctypes.c_int(sig),
                ctypes.c_void_p(None), ctypes.c_uint(0))


def _signal_identity(identity, sig):
    """PID descriptors prevent a stale /proc observation from targeting a reused PID."""
    try:
        fd = _pidfd_open(identity["pid"])
    except ProcessLookupError:
        return
    try:
        if _same(identity):
            _pidfd_send_signal(fd, sig)
    except ProcessLookupError:
        pass
    finally:
        os.close(fd)


def _reap():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                return
        except ChildProcessError:
            return


def _cleanup(deadline):
    seen = {}
    for sig, duration in ((signal.SIGTERM, TERM_SECONDS), (signal.SIGKILL, KILL_SECONDS)):
        until = min(deadline, time.monotonic() + duration)
        while True:
            rows = _descendants()
            for row in rows:
                seen[(row["pid"], row["start_ticks"])] = row
                _signal_identity(row, sig)
            _reap()
            live = [row for row in _descendants() if row["state"] not in ("Z", "X")]
            if not live:
                _reap()
                return {"complete": True, "survivors": [], "owned_identities": list(seen.values())}
            if time.monotonic() >= until:
                break
            time.sleep(0.02)
    return {"complete": False, "survivors": live, "owned_identities": list(seen.values())}


def _decimal(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a decimal string")
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid accounting amount: {label}") from exc
    if not number.is_finite() or number < 0:
        raise ValueError(f"Invalid nonnegative accounting amount: {label}")
    return number


def _approval(path, pin, *, at=None):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("Approval must be an absolute externally supplied file")
    value = _json(path)
    texts = ("approval_id", "stage_sha256", "deployment_root", "hostname", "host_boot_id",
             "host_machine_id_sha256", "python_executable", "volume_mount", "volume_source",
             "volume_fstype", "hf_home", "hf_hub_cache", "stop_owner", "export_owner", "rate_evidence")
    epochs = ("approved_at_unix", "expires_at_unix", "accounting_as_of_unix", "job_deadline_unix",
              "provider_stop_by_unix")
    money = ("budget_usd", "accrued_usd", "gpu_usd_per_hour", "volume_usd_per_hour",
             "ip_usd_per_hour", "other_usd_per_hour")
    expected = {"schema", "authorized_scientific_cells", "authorized_diagnostic_forwards", *texts, *epochs, *money}
    if (set(value) != expected or value["schema"] != RUN_ID + "-approval-v1"
            or value["stage_sha256"] != _digest(pin)
            or any(not isinstance(value[key], str) or not value[key].strip() for key in texts)
            or any(type(value[key]) is not int for key in epochs)
            or type(value["authorized_scientific_cells"]) is not int
            or value["authorized_scientific_cells"] != 1008
            or type(value["authorized_diagnostic_forwards"]) is not int
            or value["authorized_diagnostic_forwards"] != 38):
        raise ValueError("Wrong approval identity/schema/allocation")
    _digest(value["host_machine_id_sha256"])
    for key in ("deployment_root", "python_executable", "volume_mount", "hf_home", "hf_hub_cache"):
        if not Path(value[key]).is_absolute() or os.path.abspath(value[key]) != value[key]:
            raise ValueError(f"Approval path is not canonical absolute: {key}")
    at = time.time() if at is None else at
    if not (0 < value["approved_at_unix"] <= at <= value["expires_at_unix"]
            <= value["approved_at_unix"] + 600
            and 0 < value["accounting_as_of_unix"] <= value["approved_at_unix"]
            and EXPORT_RESERVE_SECONDS + VERIFY_RESERVE_SECONDS < value["job_deadline_unix"] - at <= WHOLE_JOB_SECONDS
            and value["provider_stop_by_unix"] - value["job_deadline_unix"] >= STOP_HEADROOM_SECONDS):
        raise ValueError("Approval expired or absolute deadline/stop headroom is invalid")
    amounts = {key: _decimal(value[key], key) for key in money}
    if amounts["gpu_usd_per_hour"] <= 0:
        raise ValueError("An explicitly approved positive actual GPU rate is required")
    rate = sum(amounts[key] for key in money if key.endswith("_per_hour"))
    exposure = amounts["accrued_usd"] + rate * Decimal(
        value["provider_stop_by_unix"] - value["accounting_as_of_unix"]) / Decimal(3600)
    if exposure > amounts["budget_usd"]:
        raise ValueError("All-in accrued/projected cost through provider stop exceeds approval")
    return value


def _accounting(approval, at):
    rate = sum(_decimal(approval[key], key) for key in
               ("gpu_usd_per_hour", "volume_usd_per_hour", "ip_usd_per_hour", "other_usd_per_hour"))
    accrued = _decimal(approval["accrued_usd"], "accrued_usd") + rate * Decimal(str(
        max(0, at - approval["accounting_as_of_unix"]))) / Decimal(3600)
    return {"as_of_unix": at, "accrued_usd": str(accrued), "all_in_usd_per_hour": str(rate),
            "budget_usd": approval["budget_usd"], "provider_stop_by_unix": approval["provider_stop_by_unix"],
            "basis": "Approved actual rates plus accrual, not a provider billing receipt"}


def _mount(path):
    def unescape(value):
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), value)
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields, details = left.split(), right.split()
        if Path(unescape(fields[4])) == path:
            matches.append({"mount": str(path), "source": unescape(details[1]), "fstype": details[0],
                            "device": fields[2], "options": fields[5]})
    if len(matches) != 1:
        raise ValueError("Approved persistent volume is not one actual unambiguous mount")
    return matches[0]


def _host_preflight(root, approval):
    root = _safe(root)
    ops = os.environ.get("OPS", "")
    if not ops or not Path(ops).is_absolute() or not _safe(ops).is_dir():
        raise ValueError("Preserve the host's existing absolute OPS directory")
    mount = _safe(approval["volume_mount"])
    actual = _mount(mount)
    if (actual["source"] != approval["volume_source"] or actual["fstype"] != approval["volume_fstype"]
            or root != Path(approval["deployment_root"])
            or socket.gethostname() != approval["hostname"] or _boot() != approval["host_boot_id"]
            or _sha(Path("/etc/machine-id")) != approval["host_machine_id_sha256"]
            or os.path.realpath(sys.executable) != os.path.realpath(approval["python_executable"])):
        raise ValueError("Actual host, mount, deployment or Python differs from approval")
    for key in ("HF_HOME", "HF_HUB_CACHE"):
        approved = approval[key.lower()]
        if os.environ.get(key) != approved or not _safe(approved).is_dir():
            raise ValueError(f"Preserve the approved existing {key} cache")
    for path in (root, _safe(ops), _safe(approval["hf_home"]), _safe(approval["hf_hub_cache"])):
        if not path.is_relative_to(mount) or path.stat().st_dev != mount.stat().st_dev:
            raise ValueError("Deployment, operation and caches must reside on the approved actual volume")
    if not os.environ.get("EXP") or not Path(os.environ["EXP"]).is_dir():
        raise ValueError("Preserve existing host EXP; no host identity/env replacement")
    return {"mount": actual, "hostname": socket.gethostname(), "boot_id": _boot(),
            "machine_id_sha256": approval["host_machine_id_sha256"], "deployment_root": str(root),
            "python_executable": sys.executable, "hf_home": approval["hf_home"],
            "hf_hub_cache": approval["hf_hub_cache"], "host_exp": os.environ["EXP"],
            "accounting": _accounting(approval, time.time()), "gpu_forwards": 0}


def _operation():
    if not os.environ.get("OPS") or not Path(os.environ["OPS"]).is_absolute():
        raise ValueError("Existing absolute OPS is required for paid/internal actions")
    return _safe(Path(os.environ["OPS"]) / RUN_ID)


def _binding(pin, reservation):
    return {"run_id": RUN_ID, "stage_sha256": pin, "token": reservation["token"],
            "approval_sha256": reservation["approval_sha256"], "boot_id": reservation["boot_id"]}


def _reserved(root, pin, token):
    op = _operation()
    reservation = _json(op / "reservation.json")
    if (not isinstance(token, str) or re.fullmatch("[0-9a-f]{32}", token) is None
            or reservation.get("token") != token or reservation.get("run_id") != RUN_ID
            or reservation.get("stage_sha256") != pin or reservation.get("boot_id") != _boot()
            or reservation.get("deployment_root") != str(root)
            or reservation.get("operation") != str(op)
            or reservation.get("tmux_socket") != str(op / "tmux.sock")
            or _sha(op / "approval.json") != reservation.get("approval_sha256")):
        raise ValueError("Internal boot/token/reservation authentication failed")
    approval = _approval(op / "approval.json", pin, at=reservation["created_at_unix"])
    if (reservation.get("job_deadline_unix") != approval["job_deadline_unix"]
            or reservation.get("provider_stop_by_unix") != approval["provider_stop_by_unix"]
            or not 0 < reservation.get("job_deadline_monotonic", 0) - reservation.get("created_monotonic", 0)
            <= WHOLE_JOB_SECONDS
            or abs((reservation["job_deadline_monotonic"] - reservation["created_monotonic"])
                   - (approval["job_deadline_unix"] - reservation["created_at_unix"])) > 0.001):
        raise ValueError("Reservation extended an absolute authorized deadline")
    return op, reservation, approval


def _launch(root, pin, approval_path):
    _authenticate(root, pin, runtime=True)
    approval = _approval(approval_path, pin)
    preflight = _host_preflight(root, approval)
    if not shutil.which("tmux"):
        raise ValueError("A real host tmux is required before making the permanent reservation")
    # Probe the actual kernel mechanism, not optional Python build features.
    _signal_identity(_identity(os.getpid()), 0)
    op = _operation()
    output = _safe(Path(root) / "runs" / RUN_ID)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Scientific output already exists; no retry or resume")
    socket_path = op / "tmux.sock"
    if len(os.fsencode(socket_path)) > 103:
        raise ValueError("Private tmux socket path exceeds the Unix socket bound")
    now, mono = time.time(), time.monotonic()
    # The sole launch claim is create-only and permanent. No failure removes it.
    op.mkdir(mode=0o700)
    _sync(op.parent)
    with (op / "approval.json").open("xb") as stream:
        stream.write(_read_bytes(approval_path))
        stream.flush()
        os.fsync(stream.fileno())
    if _json(op / "approval.json") != approval:
        raise ValueError("Approval changed during permanent reservation; no dispatch or retry")
    token = uuid.uuid4().hex
    reservation = {"schema": RUN_ID + "-reservation-v1", "run_id": RUN_ID, "stage_sha256": pin,
                   "token": token, "approval_sha256": _sha(op / "approval.json"), "boot_id": _boot(),
                   "created_at_unix": now, "created_monotonic": mono,
                   "job_deadline_unix": approval["job_deadline_unix"],
                   "job_deadline_monotonic": mono + approval["job_deadline_unix"] - now,
                   "provider_stop_by_unix": approval["provider_stop_by_unix"],
                   "deployment_root": str(root), "operation": str(op),
                   "python_executable": sys.executable, "tmux_socket": str(socket_path),
                   "tmux_session": "letter-" + token[:12], "accounting": _accounting(approval, now),
                   "billing_control": BILLING}
    _write(op / "reservation.json", reservation)
    _write(op / "preflight.json", dict(_binding(pin, reservation), **preflight))
    command = [sys.executable, "-I", "-B", str(Path(root) / RUN_ID / "launch.sh"), "--_watch",
               "--expect-stage-sha256", pin, "--_token", token]
    try:
        subprocess.run(["tmux", "-S", str(socket_path), "-f", "/dev/null", "new-session", "-d", "-s",
                        reservation["tmux_session"], shlex.join(command)], cwd=root,
                       env=_environment("--check"), start_new_session=True, check=True,
                       timeout=min(10, reservation["job_deadline_monotonic"] - time.monotonic()))
        until = min(reservation["job_deadline_monotonic"], time.monotonic() + 10)
        while True:
            if (op / "watchdog.json").exists():
                handshake = _json(op / "watchdog.json")
                if any(handshake.get(k) != v for k, v in _binding(pin, reservation).items()):
                    raise ValueError("Watchdog startup authentication differs")
                break
            if time.monotonic() >= until:
                raise TimeoutError("No authenticated watchdog startup confirmation")
            time.sleep(0.02)
    except Exception as exc:
        _write(op / "dispatch-error.json", {"error": f"{type(exc).__name__}: {exc}",
                                           **_binding(pin, reservation)})
        raise RuntimeError("Dispatch uncertain/failed: permanent reservation is spent; NEVER retry") from exc
    return {"status": "detached", **_binding(pin, reservation), "operation": str(op),
            "tmux_socket": str(socket_path), "tmux_session": reservation["tmux_session"],
            "job_deadline_unix": approval["job_deadline_unix"], "export": str(op / "public-export.tar"),
            "archive_receipt": str(op / "archive.json"), "billing_control": BILLING}


class _Interrupted(BaseException):
    pass


def _interrupt(signum, frame):
    raise _Interrupted(f"signal {signum}")


def _run_stage(root, pin, action, op, output, until):
    if action != "--run":
        until = min(until, time.monotonic() + VERIFY_RESERVE_SECONDS)
    _authenticate(root, pin, runtime=True)
    if time.monotonic() >= until:
        raise TimeoutError("No execution time remains before cleanup/export reserve")
    destination = op / {"--check": "check.json", "--run": "run.json", "--verify-complete": "verify.json"}[action]
    env = _environment(action)
    if action == "--run":
        reservation = _json(op / "reservation.json")
        _reserved(root, pin, reservation["token"])
        env["EXP02_LETTER_SUPERVISOR_TOKEN"] = reservation["token"]
    with destination.open("xb") as stream:
        process = subprocess.Popen(_checkpoint(root, pin, action, output), cwd=root,
                                   env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                   start_new_session=True)
        rc = process.wait(timeout=max(0.001, until - time.monotonic()))
    if rc:
        raise RuntimeError(f"{action} exited {rc}")
    return _json(destination)


def _worker(root, pin, token):
    _authenticate(root, pin, runtime=True)
    op, reservation, approval = _reserved(root, pin, token)
    watchdog = _json(op / "watchdog.json")
    parent = _identity(os.getppid())
    recorded = watchdog.get("identity", {})
    commandline = Path(f"/proc/{os.getppid()}/cmdline").read_bytes().split(b"\0")
    if (any(watchdog.get(k) != v for k, v in _binding(pin, reservation).items())
            or not parent or parent["pid"] != recorded.get("pid")
            or parent["start_ticks"] != recorded.get("start_ticks")
            or not _same(recorded) or b"--_watch" not in commandline
            or os.fsencode(Path(root) / RUN_ID / "launch.sh") not in commandline):
        raise ValueError("Internal worker requires its actual authenticated watchdog parent")
    _host_preflight(root, approval)  # Fresh actual mounted host/cache check before loading/scoring.
    _write(op / "supervisor.json", dict(_binding(pin, reservation), identity=_identity(os.getpid())))
    output = Path(root) / "runs" / RUN_ID
    until = reservation["job_deadline_monotonic"] - EXPORT_RESERVE_SECONDS
    result = {**_binding(pin, reservation), "complete": False, "stage": "check", "exit_code": 1}
    try:
        _run_stage(root, pin, "--check", op, output, until)
        result["stage"] = "run"
        _run_stage(root, pin, "--run", op, output, until - VERIFY_RESERVE_SECONDS)
        result["stage"] = "verify-complete"
        if until - time.monotonic() < VERIFY_RESERVE_SECONDS:
            raise TimeoutError("Scoring exited but on-host verification does not fit; export without completion claim")
        _run_stage(root, pin, "--verify-complete", op, output, until)
        result.update(complete=True, exit_code=0, stage="complete")
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["finished_at_unix"] = time.time()
    _write(op / "worker-result.json", result)
    return result["exit_code"]


def _copy(source, destination, deadline):
    total = 0
    fd = os.open(_safe(source), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as reader, destination.open("xb") as writer:
        if not stat.S_ISREG(os.fstat(reader.fileno()).st_mode):
            raise ValueError("Nonregular public export member")
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("Whole-job export deadline")
            chunk = reader.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_PUBLIC_BYTES:
                raise ValueError("Public artifact exceeds export size cap")
            writer.write(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    return total


def _export(root, pin, op, reservation, status, deadline):
    directory = op / "public-export"
    directory.mkdir(mode=0o700)
    (directory / "science").mkdir(mode=0o700)
    members = {}
    total = 0
    science = _safe(Path(root) / "runs" / RUN_ID)
    if science.exists():
        for path in science.iterdir():
            if path.name not in FAILURE_FILES or not path.is_file() or path.is_symlink():
                raise ValueError("Unexpected/nonregular scientific file; no recursive export allowed")
        for name in FAILURE_FILES:
            if (science / name).exists():
                exported = "science/" + name
                total += _copy(science / name, directory / exported, deadline)
                members[exported] = _sha(directory / exported)
    for name in OPS_FILES:
        source = op / name
        if source.exists():
            if name == "run.log" and source.stat().st_size > MAX_LOG_BYTES:
                raise ValueError("Operational log exceeds bounded public export size")
            exported = "ops-" + name
            total += _copy(source, directory / exported, deadline)
            members[exported] = _sha(directory / exported)
    if total > MAX_PUBLIC_BYTES:
        raise ValueError("Public export exceeds total bounded size")
    observed = {name.removeprefix("science/") for name in members if name.startswith("science/")}
    manifest = {"schema": RUN_ID + "-public-export-v1", **_binding(pin, reservation),
                "completion_claim": status["status"] == "complete", "files_sha256": members,
                "missing_scientific_files": sorted(set(SCIENTIFIC_FILES) - observed),
                "exported_at_unix": time.time(), "billing_control": BILLING}
    _write(directory / "export-manifest.json", manifest)
    hashes = dict(members, **{"export-manifest.json": _sha(directory / "export-manifest.json")})
    with (directory / "public-output.sha256").open("x", encoding="ascii") as stream:
        for name in sorted(hashes):
            stream.write(f"{hashes[name]}  {name}\n")
        stream.flush()
        os.fsync(stream.fileno())
    _sync(directory / "science")
    _sync(directory)
    archive = op / "public-export.tar"
    with tarfile.open(archive, "x", format=tarfile.USTAR_FORMAT) as tar:
        # Keep the flat scientific directory even when failure preceded all output.
        tar.add(directory / "science", arcname="science", recursive=False)
        for name in sorted((*hashes, "public-output.sha256")):
            if time.monotonic() >= deadline:
                raise TimeoutError("Whole-job archive deadline")
            tar.add(directory / name, arcname=name, recursive=False)
    with archive.open("rb") as stream:
        os.fsync(stream.fileno())
    _write(op / "archive.json", {**_binding(pin, reservation), "archive": archive.name,
                                "sha256": _sha(archive), "size": archive.stat().st_size,
                                "archived_at_unix": time.time(), "completion_claim": manifest["completion_claim"],
                                "provider_stop_by_unix": reservation["provider_stop_by_unix"],
                                "billing_control": BILLING})
    return directory


def _watch(root, pin, token):
    _authenticate(root, pin, runtime=True)
    op, reservation, approval = _reserved(root, pin, token)
    pane = os.dup(1)  # Preserve a real PTY before redirecting ANY standard descriptor.
    os.set_inheritable(pane, False)
    if not os.isatty(pane):
        os.close(pane)
        raise ValueError("Internal watchdog requires an actual detached tmux pane")
    # This parent owns the worker tree; setsid/double-fork cannot escape adoption.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        os.close(pane)
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER failed")
    (op / "job-started").mkdir(mode=0o700)
    deadline = reservation["job_deadline_monotonic"]
    worker_deadline = deadline - EXPORT_RESERVE_SECONDS
    result, reason, code = None, None, 1
    worker = None
    try:
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
            signal.signal(sig, _interrupt)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
        with (op / "run.log").open("x", encoding="utf-8", buffering=1) as log:
            null = os.open(os.devnull, os.O_RDONLY)
            os.dup2(null, 0)
            os.close(null)
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            _write(op / "watchdog.json", dict(_binding(pin, reservation), identity=_identity(os.getpid())))
            try:
                if (time.monotonic() >= worker_deadline
                        or time.time() >= approval["job_deadline_unix"] - EXPORT_RESERVE_SECONDS):
                    raise TimeoutError("Execution interval has ended; cleanup/export reserve starts")
                command = [sys.executable, "-I", "-B", str(Path(root) / RUN_ID / "launch.sh"), "--_worker",
                           "--expect-stage-sha256", pin, "--_token", token]
                worker = subprocess.Popen(command, cwd=root, env=_environment("--check"),
                                          stdin=subprocess.DEVNULL, start_new_session=True)
                # WNOWAIT leaves the worker's PID/PGID reserved until tree cleanup.
                while True:
                    # Execution is half-open: observing an exit at the cutoff
                    # cannot extend the authorized worker interval.
                    if (time.monotonic() >= worker_deadline
                            or time.time() >= approval["job_deadline_unix"] - EXPORT_RESERVE_SECONDS):
                        reason = "Absolute execution deadline; cleanup/export reserve starts"
                        break
                    observed = os.waitid(os.P_PID, worker.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                    if observed is not None:
                        code = observed.si_status if observed.si_code == os.CLD_EXITED else 128 + observed.si_status
                        break
                    time.sleep(0.02)
            except BaseException as exc:
                reason = f"{type(exc).__name__}: {exc}"
            finally:
                # Signals cannot interrupt tree termination. The short bounded cleanup
                # is completed before any public copying; never certify live processes.
                signal.setitimer(signal.ITIMER_REAL, 0)
                for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
                    signal.signal(sig, signal.SIG_IGN)
                cleanup = _cleanup(min(deadline, time.monotonic() + TERM_SECONDS + KILL_SECONDS))
                _write(op / "cleanup.json", dict(_binding(pin, reservation), **cleanup,
                                               finished_at_unix=time.time()))
                if worker:
                    # _cleanup reaped the owned worker, so do not poll a Popen whose
                    # PID might already be reusable. The WNOWAIT observation above is authoritative.
                    worker.returncode = code
            if (op / "worker-result.json").exists():
                result = _json(op / "worker-result.json")
                if any(result.get(k) != v for k, v in _binding(pin, reservation).items()):
                    reason = "Worker result binding differs"
            complete = bool(reason is None and code == 0 and cleanup["complete"] and result
                            and result.get("complete") is True and result.get("exit_code") == 0
                            and time.monotonic() < deadline and time.time() < approval["job_deadline_unix"])
            if not cleanup["complete"]:
                reason = "Owned descendants remain; cleanup not certified"
            status = {**_binding(pin, reservation), "schema": RUN_ID + "-status-v1",
                      "status": "complete" if complete else "incomplete", "exit_code": 0 if complete else 1,
                      "worker_returncode": code, "error": reason or (result or {}).get("error"),
                      "cleanup_complete": cleanup["complete"], "finished_at_unix": time.time(),
                      "job_deadline_unix": approval["job_deadline_unix"],
                      "accounting": _accounting(approval, time.time()), "billing_control": BILLING}
            _write(op / "exit.json", dict(_binding(pin, reservation), worker_returncode=code,
                                         clean_exit=complete, cleanup_complete=cleanup["complete"],
                                         watchdog_reason=reason, finished_at_unix=status["finished_at_unix"]))
            _write(op / "status.json", status)
            # Hard deadline remains active during bounded allowlisted copying/archive.
            signal.signal(signal.SIGALRM, _interrupt)
            signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
            _export(root, pin, op, reservation, status, deadline)
            return 0 if complete else 1
    except BaseException as exc:
        print(f"Public export/supervision failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        os.close(pane)


def _verify_export(root, pin, directory, approval_path):
    _authenticate(root, pin, runtime=False)
    directory = _safe(directory)
    entries = list(directory.iterdir())
    science = _safe(directory / "science")
    if (not science.is_dir()
            or any(path.is_symlink() or not (path.is_file() or path == science) for path in entries)):
        raise ValueError("Export requires allowlisted metadata and one flat science directory")
    science_entries = list(science.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in science_entries):
        raise ValueError("Scientific export must be flat regular files only")
    actual = {path.name for path in entries if path != science} | {
        "science/" + path.name for path in science_entries}
    manifest = _json(directory / "export-manifest.json")
    members = manifest.get("files_sha256")
    allowed = {"science/" + name for name in FAILURE_FILES} | {"ops-" + name for name in OPS_FILES}
    required = {"ops-approval.json", "ops-reservation.json", "ops-preflight.json", "ops-watchdog.json",
                "ops-cleanup.json", "ops-exit.json", "ops-status.json"}
    if (manifest.get("schema") != RUN_ID + "-public-export-v1" or not isinstance(members, dict)
            or not required <= set(members) <= allowed
            or actual != set(members) | {"export-manifest.json", "public-output.sha256"}):
        raise ValueError("Public export exact allowlist differs")
    for name, digest in members.items():
        if _sha(_relative(directory, name)) != _digest(digest):
            raise ValueError(f"Public export checksum differs: {name}")
    expected_hashes = dict(members, **{"export-manifest.json": _sha(directory / "export-manifest.json")})
    expected_checksums = "".join(f"{expected_hashes[name]}  {name}\n" for name in sorted(expected_hashes))
    if _read_bytes(directory / "public-output.sha256") != expected_checksums.encode("ascii"):
        raise ValueError("Public checksum inventory differs")
    if _sha(approval_path) != _sha(directory / "ops-approval.json"):
        raise ValueError("Export approval differs from independent original authorization")
    reservation = _json(directory / "ops-reservation.json")
    approval = _approval(approval_path, pin, at=reservation["created_at_unix"])
    binding = _binding(pin, reservation)
    observed = {name.removeprefix("science/") for name in members if name.startswith("science/")}
    if (reservation.get("run_id") != RUN_ID or reservation.get("stage_sha256") != pin
            or re.fullmatch("[0-9a-f]{32}", reservation.get("token", "")) is None
            or reservation.get("approval_sha256") != _sha(approval_path)
            or reservation.get("boot_id") != approval["host_boot_id"]
            or reservation.get("deployment_root") != approval["deployment_root"]
            or reservation.get("job_deadline_unix") != approval["job_deadline_unix"]
            or reservation.get("provider_stop_by_unix") != approval["provider_stop_by_unix"]
            or abs((reservation["job_deadline_monotonic"] - reservation["created_monotonic"])
                   - (approval["job_deadline_unix"] - reservation["created_at_unix"])) > 0.001
            or any(manifest.get(k) != v for k, v in binding.items())
            or manifest.get("missing_scientific_files") != sorted(set(SCIENTIFIC_FILES) - observed)):
        raise ValueError("Export reservation/manifest approval binding differs")
    operations = {}
    for name in required - {"ops-approval.json", "ops-reservation.json"}:
        value = _json(directory / name)
        if any(value.get(k) != v for k, v in binding.items()):
            raise ValueError(f"Export operational binding differs: {name}")
        operations[name] = value
    status, cleanup, exit_record, preflight = (
        operations["ops-status.json"], operations["ops-cleanup.json"],
        operations["ops-exit.json"], operations["ops-preflight.json"])
    if (any(preflight.get(key) != approval[field] for key, field in (
            ("hostname", "hostname"), ("boot_id", "host_boot_id"),
            ("machine_id_sha256", "host_machine_id_sha256"), ("deployment_root", "deployment_root"),
            ("hf_home", "hf_home"), ("hf_hub_cache", "hf_hub_cache")))
            or any(preflight.get("mount", {}).get(key) != approval[field] for key, field in (
                ("mount", "volume_mount"), ("source", "volume_source"), ("fstype", "volume_fstype")))):
        raise ValueError("Export actual host/volume/cache differs from independent approval")
    if (status.get("schema") != RUN_ID + "-status-v1" or status.get("status") not in ("complete", "incomplete")
            or type(cleanup.get("complete")) is not bool or not isinstance(cleanup.get("survivors"), list)
            or (cleanup["complete"] and cleanup["survivors"] != [])
            or status.get("cleanup_complete") is not cleanup["complete"]
            or exit_record.get("cleanup_complete") is not cleanup["complete"]
            or not reservation["created_at_unix"] <= cleanup["finished_at_unix"] <= status["finished_at_unix"]
            <= manifest["exported_at_unix"] <= approval["job_deadline_unix"]
            or not status["finished_at_unix"] <= status["accounting"]["as_of_unix"] <= approval["job_deadline_unix"]
            or exit_record.get("finished_at_unix") != status["finished_at_unix"]
            or exit_record.get("worker_returncode") != status.get("worker_returncode")
            or status.get("accounting") != _accounting(approval, status["accounting"]["as_of_unix"])):
        raise ValueError("Export clean-exit/deadline/accounting evidence is inconsistent")
    complete = status["status"] == "complete"
    if manifest.get("completion_claim") is not complete or exit_record.get("clean_exit") is not complete:
        raise ValueError("Export completion claims disagree")
    if complete:
        if cleanup["complete"] is not True or cleanup["survivors"]:
            raise ValueError("Complete export cannot certify failed owned-process cleanup")
        worker = _json(directory / "ops-worker-result.json")
        if (not set(SCIENTIFIC_FILES) <= observed or "failure.json" in observed
                or not {"ops-check.json", "ops-run.json", "ops-verify.json", "ops-supervisor.json"} <= set(members)
                or status.get("exit_code") != 0 or status.get("worker_returncode") != 0
                or exit_record.get("worker_returncode") != 0 or exit_record.get("watchdog_reason") is not None
                or status.get("error") is not None or worker.get("complete") is not True
                or worker.get("exit_code") != 0 or any(worker.get(k) != v for k, v in binding.items())):
            raise ValueError("Export claims completion without successful authenticated clean exit")
        supervisor = _json(directory / "ops-supervisor.json")
        watchdog = operations["ops-watchdog.json"]
        if any(supervisor.get(key) != value for key, value in binding.items()):
            raise ValueError("Export operational binding differs: ops-supervisor.json")
        identities = {}
        fields = ("pid", "ppid", "pgid", "start_ticks")
        for role, record in (("supervisor", supervisor), ("watchdog", watchdog)):
            identity = record.get("identity")
            if (not isinstance(identity, dict)
                    or any(type(identity.get(key)) is not int or identity[key] <= 0 for key in fields)):
                raise ValueError(f"Export {role} process identity is invalid")
            identities[role + "_identity"] = {key: identity[key] for key in fields}
        start = _json(science / "start.json")
        expected_authorization = {
            "run_id": RUN_ID, "stage_sha256": binding["stage_sha256"],
            "operation_token": reservation["token"], "approval_sha256": reservation["approval_sha256"],
            **identities,
        }
        if (start.get("run_id") != RUN_ID or not isinstance(start.get("binding"), dict)
                or start["binding"].get("stage_sha256") != binding["stage_sha256"]
                or start.get("authorization") != expected_authorization):
            raise ValueError("Scientific operation authorization differs from exported supervisor/reservation")
        # Invoke trusted local science with ONLY its strict flat scientific directory.
        checked = subprocess.run(_checkpoint(root, pin, "--verify-complete", science), cwd=root,
                                 env=_environment("--verify-complete"), capture_output=True, text=True,
                                 check=True, timeout=VERIFY_RESERVE_SECONDS)
        receipt = json.loads(checked.stdout)
        return {"status": "verified-complete", "scientific_complete": True, "stage_sha256": pin,
                "approval_sha256": binding["approval_sha256"], "receipt": receipt,
                "billing_control": BILLING}
    if status.get("exit_code") != 1 or exit_record.get("clean_exit") is not False:
        raise ValueError("Partial export falsely represents successful completion")
    return {"status": "verified-partial", "scientific_complete": False, "stage_sha256": pin,
            "approval_sha256": binding["approval_sha256"],
            "missing_scientific_files": manifest["missing_scientific_files"],
            "cleanup_complete": cleanup["complete"], "billing_control": BILLING}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Authenticated offline checks and one-attempt scoring supervision.", epilog=HELP,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_mutually_exclusive_group()
    for action in ("--check", "--launch", "--verify-export"):
        actions.add_argument(action, action="store_true")
    actions.add_argument("--_watch", action="store_true", help=argparse.SUPPRESS)
    actions.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--expect-stage-sha256")
    parser.add_argument("--approval")
    parser.add_argument("--export-root")
    parser.add_argument("--_token", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not any((args.check, args.launch, args.verify_export, args._watch, args._worker)):
        parser.print_help()
        return 0
    try:
        pin = _digest(args.expect_stage_sha256)
        if args.launch:
            if not args.approval or args.export_root or args._token:
                raise ValueError("--launch requires only PIN and explicit absolute --approval")
            value = _launch(ROOT, pin, args.approval)
        elif args.verify_export:
            if not args.approval or not args.export_root or args._token:
                raise ValueError("--verify-export requires --export-root and original absolute --approval")
            value = _verify_export(ROOT, pin, args.export_root, args.approval)
        elif args._watch or args._worker:
            if args.approval or args.export_root:
                raise ValueError("Internal actions require reserved authorization, not new approval")
            return (_watch if args._watch else _worker)(ROOT, pin, args._token)
        else:
            if args.approval or args.export_root or args._token:
                raise ValueError("--check accepts only the external stage pin")
            _authenticate(ROOT, pin, runtime=True)
            checked = subprocess.run(_checkpoint(ROOT, pin, "--check"), cwd=ROOT,
                                     env=_environment("--check"), capture_output=True, text=True,
                                     check=True, timeout=VERIFY_RESERVE_SECONDS)
            value = {"status": "checked", "paid_launch": False, "stage_sha256": pin,
                     "checkpoint": json.loads(checked.stdout)}
        print(json.dumps(value, sort_keys=True, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
