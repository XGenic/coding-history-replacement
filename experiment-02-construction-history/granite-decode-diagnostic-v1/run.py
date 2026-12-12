"""A separate, one-use synthetic diagnostic; never a v1 study launcher."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import time
import types

SCHEMA = "granite-decode-diagnostic"
MODE = "synthetic-decode-diagnostic-only"
RELEASE = ("engine.py", "run.py", "HANDOFF.md")
NATIVE_SHA256 = "801c5168b02dbb00946ee6ef57ac6367bc5a571fe7dda7daaea3ea35b3eab22a"
LOCK_SHA256 = "992bb735f00c4a724e4b68665f29bd6b3d1f17ce74b17ec93ea05c37591a0d9d"
REVISION = "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
MOUNT = "/mnt/ikea-work"
VOLUME_UUID = os.environ.get("EXP02_VOLUME_UUID", "")
STAGE = MOUNT + "/ops/granite-calibration-v1-20261211T0419Z/install/stage"
WEIGHTS = MOUNT + "/ops/granite-3.3-8b-51dd4bc2-weights"
PYTHON = MOUNT + "/ikea-effect/experiment-02-construction-history/.venv/bin/python"
PYTHON_REAL = os.environ.get("EXP02_PYTHON_REAL", "")
RUNS = MOUNT + "/ops/granite-decode-diagnostic-v1"
CLAIM = MOUNT + "/ops/granite-decode-diagnostic-v1.one-use.claim"
HOSTNAME = os.environ.get("EXP02_HOSTNAME", "")
MACHINE_SHA256 = os.environ.get("EXP02_MACHINE_SHA256", "")
GPU_NAME = "NVIDIA A100 80GB PCIe"
PRECISION = {"body": "bfloat16", "head": "float32", "log_softmax": "float32",
             "fp32_matmul": "ieee", "tf32": False, "autocast": False}
ARTIFACTS = ("approval.json", "SHA256SUMS", "model-lock.json", "claim.json", "launch.json",
             "worker.claim", "worker.log", "completion.json", "numerical/evidence.json",
             "numerical/logits.f32le")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(path):
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a unique regular file: " + str(path))
    return path.read_bytes()


def _loads(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _json(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _create(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())


def _keys(value, names):
    if type(value) is not dict or set(value) != set(names.split()):
        raise ValueError("Unexpected schema fields: " + names)


def _pin(raw, expected, label):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("An independent SHA-256 pin is required: " + label)
    if _sha(raw) != expected:
        raise ValueError(label + " SHA-256 mismatch")


def _date(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value):
        raise ValueError("Expected an explicit UTC timestamp")
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def _utc(epoch=None):
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Numeric approval limit outside allowed range")
    return value


def _operator_identity():
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", HOSTNAME)
            or not re.fullmatch(r"[0-9a-f]{64}", MACHINE_SHA256)
            or not re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", VOLUME_UUID)
            or not Path(PYTHON_REAL).is_absolute()):
        raise ValueError("Operator-supplied EXP02_HOSTNAME, EXP02_MACHINE_SHA256, "
                         "EXP02_VOLUME_UUID and EXP02_PYTHON_REAL are required")


def _approval(raw, approval_pin, manifest_pin, run_id, now=None):
    """Validate a diagnostic-only approval; archived returns need no live clock check."""
    _operator_identity()
    _pin(raw, approval_pin, "approval")
    value = _loads(raw)
    _keys(value, "schema mode run_id created_utc not_before_utc expires_utc code_manifest_sha256 host paths budget limits supervision")
    if (value["schema"] != SCHEMA + "-approval-v1" or value["mode"] != MODE
            or not re.fullmatch(r"granite-decode-diagnostic-v1-[A-Za-z0-9][A-Za-z0-9_-]{7,79}", run_id)
            or value["run_id"] != run_id or value["code_manifest_sha256"] != manifest_pin):
        raise ValueError("Not this explicitly approved diagnostic/run/code")
    if not isinstance(manifest_pin, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest_pin):
        raise ValueError("External code manifest pin is required")
    host = value["host"]
    _keys(host, "hostname machine_id_sha256 gpu_uuid gpu_name mount")
    if {k: host[k] for k in ("hostname", "machine_id_sha256", "gpu_name")} != {
            "hostname": HOSTNAME, "machine_id_sha256": MACHINE_SHA256, "gpu_name": GPU_NAME}:
        raise ValueError("Approval does not name the installed A100 host")
    if (not isinstance(host["gpu_uuid"], str)
            or not re.fullmatch(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", host["gpu_uuid"])):
        raise ValueError("Fresh approval must pin a canonical physical GPU UUID")
    _keys(host["mount"], "target source fstype uuid")
    if (host["mount"]["target"] != MOUNT or host["mount"]["uuid"] != VOLUME_UUID
            or host["mount"]["fstype"] != "ext4" or not isinstance(host["mount"]["source"], str)
            or not re.fullmatch(r"/dev/[A-Za-z0-9/_-]+", host["mount"]["source"])):
        raise ValueError("Wrong approved volume")
    if value["paths"] != {"stage": STAGE, "weight_dir": WEIGHTS, "python": PYTHON,
                           "python_realpath": PYTHON_REAL, "run_dir": RUNS + "/" + run_id}:
        raise ValueError("Only installed metadata, cached shards and a new diagnostic output are allowed")
    budget = value["budget"]
    _keys(budget, "currency all_in_hourly_rate cap accrued_spend resume_utc")
    if budget["currency"] != "USD" or budget["all_in_hourly_rate"] != 1.50:
        raise ValueError("Explicit all-in USD accounting at $1.50/h is required")
    _number(budget["cap"], 0.01, 0.50)
    _number(budget["accrued_spend"], 0, budget["cap"])
    limits = value["limits"]
    _keys(limits, "worker_wall_seconds cleanup_reserve_seconds kill_utc provider_deadline_utc max_gpu_temperature_c min_free_disk_bytes")
    for name, low, high in (("worker_wall_seconds", 300, 300), ("cleanup_reserve_seconds", 120, 3600),
                            ("max_gpu_temperature_c", 1, 83), ("min_free_disk_bytes", 5 * 1024**3, 10**15)):
        if type(limits[name]) is not int:
            raise ValueError("Integer limit required")
        _number(limits[name], low, high)
    supervision = value["supervision"]
    _keys(supervision, "operator provider_stop_owner tmux_session_id disconnect_safe")
    if (supervision["disconnect_safe"] is not True or any(
            not isinstance(supervision[key], str) or not supervision[key].strip()
            for key in ("operator", "provider_stop_owner", "tmux_session_id"))):
        raise ValueError("An accountable tmux operator and provider stop owner are required")
    created, start, expires = (_date(value[key]) for key in ("created_utc", "not_before_utc", "expires_utc"))
    resume = _date(budget["resume_utc"])
    kill, provider = (_date(limits[key]) for key in ("kill_utc", "provider_deadline_utc"))
    if not resume <= created <= start < expires <= kill <= provider:
        raise ValueError("Inconsistent resume/approval/cleanup deadlines")
    spend_deadline = resume + (budget["cap"] - budget["accrued_spend"]) * 3600 / budget["all_in_hourly_rate"]
    if provider > spend_deadline:
        raise ValueError("Provider billing-stop deadline itself exceeds the all-in budget from resume")
    if now is not None and not start <= now < expires:
        raise ValueError("Approval is not currently active")
    return value


def _window(approval, now):
    budget, limits = approval["budget"], approval["limits"]
    spend_deadline = _date(budget["resume_utc"]) + (budget["cap"] - budget["accrued_spend"]) * 3600 / budget["all_in_hourly_rate"]
    end = min(_date(approval["expires_utc"]), _date(limits["kill_utc"]),
              _date(limits["provider_deadline_utc"]), spend_deadline)
    if end - now < 300 + limits["cleanup_reserve_seconds"]:
        raise ValueError("Full 300-second worker window plus cleanup/unmount/hibernate reserve does not fit; no claim consumed")
    return 300


def _launch_deadline(launch, approval):
    """Check the original admitted window, never grant a fresh worker window."""
    start = _date(launch["started_utc"])
    hard = _date(launch["hard_deadline_utc"])
    if (type(launch["worker_wall_seconds"]) is not int
            or launch["worker_wall_seconds"] != _window(approval, start) or hard != start + 300):
        raise ValueError("Diagnostic does not preserve its fixed 300-second launch envelope")
    return start, hard


def _manifest(release_dir, pin, deployment=False):
    root = Path(release_dir)
    raw = _read(root / "SHA256SUMS")
    _pin(raw, pin, "release manifest")
    lines = raw.decode("ascii").splitlines()
    entries = {}
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  (engine\.py|run\.py|HANDOFF\.md)", line)
        if match is None or match[2] in entries:
            raise ValueError("Release manifest must list exactly engine.py, run.py and HANDOFF.md")
        entries[match[2]] = match[1]
    if set(entries) != set(RELEASE) or not raw.endswith(b"\n"):
        raise ValueError("Incomplete release manifest")
    for name, digest in entries.items():
        _pin(_read(root / name), digest, "release " + name)
    if deployment and set(p.name for p in root.iterdir()) != set(RELEASE) | {"SHA256SUMS"}:
        raise ValueError("Deployment directory must contain only the three release files and SHA256SUMS")
    return raw


def _module(name, path, digest=None):
    raw = _read(path)
    if digest is not None:
        _pin(raw, digest, name)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _sources(lock):
    return {"native.py": NATIVE_SHA256, "model-lock.json": LOCK_SHA256,
            lock["tree"]["path"]: lock["tree"]["sha256"],
            **{"model/" + key: digest for key, digest in lock["metadata"].items()}}


def _native(stage):
    stage = Path(stage)
    if stage.resolve() != stage or not stage.is_dir():
        raise ValueError("Stage must be an absolute real local directory")
    native = _module("diagnostic_authenticated_native", stage / "native.py", NATIVE_SHA256)
    lock, _ = native.metadata(stage)
    raw = _read(stage / "model-lock.json")
    _pin(raw, LOCK_SHA256, "model-lock")
    if len(lock["weights"]) != 4 or lock["revision"] != REVISION:
        raise ValueError("Not the four official cached Granite shards")
    return native, lock, raw


def _offline_environment():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")


def _live_environment():
    if os.environ.get("USE_TORCH", "AUTO").upper() not in {"AUTO", "1", "TRUE", "YES", "ON"}:
        raise ValueError("Conflicting USE_TORCH environment; no claim consumed")
    if any(os.environ.get(key, "0").upper() not in {"0", "FALSE", "NO", "OFF"} for key in ("USE_TF", "USE_FLAX")):
        raise ValueError("Conflicting TensorFlow/Flax environment; no claim consumed")
    _offline_environment()
    os.environ.update(USE_TORCH="1", USE_TF="0", USE_FLAX="0")


def _prelaunch(native, lock, approval):
    """Cheap checks before the one-use claim; never read weight payloads here."""
    native._runtime(lock)
    weights = Path(approval["paths"]["weight_dir"])
    if weights.resolve() != weights or not weights.is_dir() or {p.name for p in weights.iterdir()} != set(lock["weights"]):
        raise ValueError("Cache must contain exactly four real official shard files")
    for name, entry in lock["weights"].items():
        info = (weights / name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != entry["size"]:
            raise ValueError("Cached shard type/size differs; no download or partial retry")
    root = Path(approval["paths"]["run_dir"])
    if os.path.lexists(root) or (root.parent.exists() and root.parent.resolve() != root.parent):
        raise ValueError("Diagnostic output path must be unused and its parent real")


def rehearse(stage):
    """Replay the exact frozen tokenizer case without Torch, CUDA or any weights."""
    _offline_environment()
    if "torch" in sys.modules:
        raise ValueError("Run tokenizer rehearsal in a fresh -I -B CPU process")
    os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0")
    native, _, _ = _native(stage)
    engine = _module("diagnostic_engine", Path(__file__).resolve().with_name("engine.py"))
    return {"schema": SCHEMA + "-rehearsal-v1", "mode": MODE, "live": False,
            "native_sha256": NATIVE_SHA256, "model_lock_sha256": LOCK_SHA256,
            "case": engine.case(native, native.tokenizer(stage))}


def _command(args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=3).stdout.strip()


def _gpu(physical_uuid, idle=False):
    fields = [x.strip() for x in _command(["nvidia-smi", "--id=" + physical_uuid,
              "--query-gpu=uuid,name,temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]).split(",")]
    if len(fields) != 5 or fields[:2] != [physical_uuid, GPU_NAME]:
        raise ValueError("Live physical A100 UUID/name mismatch")
    result = dict(uuid=fields[0], name=fields[1], temperature_c=int(fields[2]),
                  memory_mib=int(fields[3]), total_memory_mib=int(fields[4]))
    if any(result[key] < 0 for key in ("temperature_c", "memory_mib", "total_memory_mib")) or result["total_memory_mib"] < 75000:
        raise ValueError("Invalid live A100 telemetry")
    if idle and (_command(["nvidia-smi", "--id=" + physical_uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
                 or result["memory_mib"] > 64):
        raise ValueError("Approved A100 is not idle")
    return result


def _synchronized_clock():
    if _command(["timedatectl", "show", "--property=NTPSynchronized", "--value"]) != "yes":
        raise ValueError("A synchronized UTC system clock is required before launch")


def _host(approval):
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError("Use the pinned Python with -I -B")
    _synchronized_clock()
    if (Path(sys.executable).absolute() != Path(PYTHON) or str(Path(sys.executable).resolve()) != PYTHON_REAL
            or socket.gethostname() != HOSTNAME or _sha(_read("/etc/machine-id")) != MACHINE_SHA256):
        raise ValueError("Live host/interpreter differs from approval")
    mount = _loads(_command(["findmnt", "--json", "--mountpoint", MOUNT, "--output", "TARGET,SOURCE,FSTYPE,UUID"]))
    if mount != {"filesystems": [approval["host"]["mount"]]}:
        raise ValueError("Real mounted volume identity differs from approval")
    for path in (MOUNT, STAGE, WEIGHTS, str(Path(RUNS).parent)):
        if Path(path).resolve() != Path(path) or not Path(path).is_dir():
            raise ValueError("Live path is not a real installed directory")
    if not os.environ.get("TMUX") or _command(["tmux", "display-message", "-p", "#{session_id}"]) != approval["supervision"]["tmux_session_id"]:
        raise ValueError("Launch must remain in the explicitly supervised tmux session")
    space = os.statvfs(MOUNT)
    if space.f_bavail * space.f_frsize < approval["limits"]["min_free_disk_bytes"]:
        raise ValueError("Insufficient cleanup/output disk reserve")


@contextmanager
def _gpu_lock(physical_uuid):
    path = "/tmp/behavioral-generation-gpu-" + _sha(physical_uuid.encode()) + ".lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1):
            raise ValueError("Unsafe shared cooperative GPU lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def _identity(identity, lock, approval):
    expected = {"schema": "granite-native-session-v1", "repo": lock["repo"], "revision": REVISION,
                "metadata": lock["metadata"], "runtime": lock["runtime"], "precision": PRECISION,
                "weights": {name: {key: entry[key] for key in ("sha256", "size")} for name, entry in lock["weights"].items()}}
    if type(identity) is not dict or any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError("Returned model/source/runtime/precision identity differs")
    if identity.get("device") != {"type": "cuda", "index": 0, "name": approval["host"]["gpu_name"],
                                  "uuid": approval["host"]["gpu_uuid"].lower().removeprefix("gpu-"), "capability": [8, 0]}:
        raise ValueError("Returned device is not the approved physical A100")


def _proof(path):
    raw = _read(path)
    return {"sha256": _sha(raw), "bytes": len(raw)}


def _tree(root, expected):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Return must be a real directory")
    found = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlink in diagnostic return")
        if path.is_file():
            found.add(path.relative_to(root).as_posix())
        elif not path.is_dir() or path.relative_to(root).as_posix() != "numerical":
            raise ValueError("Unexpected diagnostic return directory/entry")
    if found != set(expected):
        raise ValueError("Incomplete or extra diagnostic return artifacts")


def _binding(root, approval, approval_pin, manifest_pin, engine):
    """CPU-only checks shared by the supervisor and copied-return verifier."""
    lock_raw = _read(root / "model-lock.json")
    _pin(lock_raw, LOCK_SHA256, "returned model-lock")
    lock = _loads(lock_raw)
    sources = _sources(lock)
    launch, completed, claim, worker_claim = (_loads(_read(root / name)) for name in ("launch.json", "completion.json", "claim.json", "worker.claim"))
    _keys(launch, "schema run_id approval_sha256 code_manifest_sha256 sources started_utc hard_deadline_utc worker_wall_seconds host supervisor_pid")
    _keys(completed, "schema run_id approval_sha256 code_manifest_sha256 sources started_utc finished_utc identity numerical")
    expected_claim = {"schema": SCHEMA + "-claim-v1", "run_id": approval["run_id"],
                      "approval_sha256": approval_pin, "code_manifest_sha256": manifest_pin}
    if claim != expected_claim or worker_claim != {**expected_claim, "schema": SCHEMA + "-worker-claim-v1"}:
        raise ValueError("One-use claim does not bind this approved run")
    for entry, suffix in ((launch, "-launch-v1"), (completed, "-completion-v1")):
        if (entry["schema"] != SCHEMA + suffix or entry["run_id"] != approval["run_id"]
                or entry["approval_sha256"] != approval_pin or entry["code_manifest_sha256"] != manifest_pin
                or entry["sources"] != sources):
            raise ValueError("Returned run/code/source identity differs from approval")
    start, hard = _launch_deadline(launch, approval)
    end = _date(completed["finished_utc"])
    _approval(_read(root / "approval.json"), approval_pin, manifest_pin, approval["run_id"], start)
    if (not start <= _date(completed["started_utc"]) <= end <= hard
            or launch["host"] != approval["host"] or type(launch["supervisor_pid"]) is not int or launch["supervisor_pid"] <= 0):
        raise ValueError("Diagnostic exceeded its approved identity/time/budget envelope")
    evidence = engine.verify(root / "numerical")
    _identity(completed["identity"], lock, approval)
    if evidence.get("identity") != completed["identity"]:
        raise ValueError("Numerical evidence uses a different native session")
    expected_numerical = {name: _proof(root / "numerical" / name) for name in ("logits.f32le", "evidence.json")}
    if completed["numerical"] != expected_numerical:
        raise ValueError("Numerical bytes differ from completed worker receipt")
    return evidence


def verify(output_dir, approval_path, approval_pin, manifest_pin, return_pin, run_id):
    """Verify a complete copied return with three independent pins, entirely on CPU."""
    root = Path(output_dir)
    release = Path(__file__).resolve().parent
    manifest = _manifest(release, manifest_pin)
    approved_raw = _read(approval_path)
    approval = _approval(approved_raw, approval_pin, manifest_pin, run_id)
    _tree(root, (*ARTIFACTS, "return.json"))
    if _read(root / "approval.json") != approved_raw or _read(root / "SHA256SUMS") != manifest:
        raise ValueError("Returned approval/release differs from independently pinned originals")
    receipt_raw = _read(root / "return.json")
    _pin(receipt_raw, return_pin, "independent return")
    receipt = _loads(receipt_raw)
    _keys(receipt, "schema complete run_id approval_sha256 code_manifest_sha256 artifacts")
    if (receipt["schema"] != SCHEMA + "-return-v1" or receipt["complete"] is not True
            or receipt["run_id"] != run_id or receipt["approval_sha256"] != approval_pin
            or receipt["code_manifest_sha256"] != manifest_pin
            or receipt["artifacts"] != {name: _proof(root / name) for name in ARTIFACTS}):
        raise ValueError("Incomplete, corrupted or wrongly bound diagnostic return")
    engine = _module("diagnostic_engine", release / "engine.py")
    return _binding(root, approval, approval_pin, manifest_pin, engine)


def _context(args, live):
    release = Path(__file__).resolve().parent
    manifest = _manifest(release, args.manifest_sha256, deployment=live)
    raw = _read(args.approval)
    approval = _approval(raw, args.approval_sha256, args.manifest_sha256, args.run_id,
                         time.time() if live else None)
    if live:
        _host(approval)
        _live_environment()
    return release, manifest, raw, approval


def _worker(args):
    release, manifest, raw, approval = _context(args, live=True)
    root = Path(approval["paths"]["run_dir"])
    claim = _read(CLAIM)
    if claim != _read(root / "claim.json") or raw != _read(root / "approval.json") or manifest != _read(root / "SHA256SUMS"):
        raise ValueError("Missing or different consumed diagnostic claim")
    expected = {"schema": SCHEMA + "-claim-v1", "run_id": args.run_id,
                "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256}
    if _loads(claim) != expected:
        raise ValueError("Claim belongs to another diagnostic")
    info = os.fstat(args.lock_fd)
    lock_path = "/tmp/behavioral-generation-gpu-" + _sha(approval["host"]["gpu_uuid"].encode()) + ".lock"
    named = os.stat(lock_path, follow_symlinks=False)
    if (not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != (named.st_dev, named.st_ino)
            or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600):
        raise ValueError("Missing inherited cooperative GPU lock")
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    _create(root / "worker.claim", _json({**expected, "schema": SCHEMA + "-worker-claim-v1"}))
    launch = _loads(_read(root / "launch.json"))
    launched, hard = _launch_deadline(launch, approval)
    _approval(raw, args.approval_sha256, args.manifest_sha256, args.run_id, launched)
    deadline = hard - 5
    monotonic_deadline = time.monotonic() + max(0, deadline - time.time())

    def check():
        if time.time() >= deadline or time.monotonic() >= monotonic_deadline:
            raise ValueError("Diagnostic worker deadline reached; partial artifacts retained")

    _offline_environment()
    os.environ["CUDA_VISIBLE_DEVICES"] = approval["host"]["gpu_uuid"]
    native, lock, _ = _native(STAGE)
    engine = _module("diagnostic_engine", release / "engine.py")
    started = _utc()
    if _gpu(approval["host"]["gpu_uuid"], idle=True)["temperature_c"] >= approval["limits"]["max_gpu_temperature_c"]:
        raise ValueError("A100 temperature exceeds approval before model load")
    check()
    with native.model_session(STAGE, WEIGHTS, check) as backend:
        _identity(backend.identity, lock, approval)
        evidence = engine.run(native, backend, native.tokenizer(STAGE), check, root / "numerical")
        identity = backend.identity
        check()
    _manifest(release, args.manifest_sha256, deployment=True)
    _native(STAGE)
    check()
    if evidence.get("identity") != identity:
        raise ValueError("Engine returned a different device/model identity")
    _create(root / "completion.json", _json({"schema": SCHEMA + "-completion-v1", "run_id": args.run_id,
            "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256,
            "sources": _sources(lock), "started_utc": started, "finished_utc": _utc(), "identity": identity,
            "numerical": {name: _proof(root / "numerical" / name) for name in ("logits.f32le", "evidence.json")}}))
    return 0


def _stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def launch(args):
    release, manifest, raw, approval = _context(args, live=True)
    native, lock, lock_raw = _native(STAGE)
    _prelaunch(native, lock, approval)
    if not Path("/usr/bin/timeout").is_file():
        raise ValueError("GNU /usr/bin/timeout is required before consuming the one-use claim")
    with _gpu_lock(approval["host"]["gpu_uuid"]) as lock_fd:
        sample = _gpu(approval["host"]["gpu_uuid"], idle=True)
        if sample["temperature_c"] >= approval["limits"]["max_gpu_temperature_c"]:
            raise ValueError("A100 temperature exceeds approval")
        # The same fixed claim is used for every run ID. A partial run consumes it too.
        checked = time.time()
        _approval(raw, args.approval_sha256, args.manifest_sha256, args.run_id, checked)
        wall = _window(approval, checked)
        now = math.floor(checked)
        claim = _json({"schema": SCHEMA + "-claim-v1", "run_id": args.run_id,
                       "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256})
        _create(CLAIM, claim)
        parent = Path(RUNS)
        parent.mkdir(mode=0o700, exist_ok=True)
        if parent.resolve() != parent:
            raise ValueError("Diagnostic output parent must not be a symlink")
        root = Path(approval["paths"]["run_dir"])
        root.mkdir(mode=0o700)
        for name, data in (("approval.json", raw), ("SHA256SUMS", manifest), ("model-lock.json", lock_raw), ("claim.json", claim)):
            _create(root / name, data)
        _create(root / "launch.json", _json({"schema": SCHEMA + "-launch-v1", "run_id": args.run_id,
                "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256,
                "sources": _sources(lock), "started_utc": _utc(now), "hard_deadline_utc": _utc(now + wall),
                "worker_wall_seconds": wall, "host": approval["host"], "supervisor_pid": os.getpid()}))
        # timeout survives supervisor loss; its TERM+KILL window is at most wall seconds.
        remaining = math.floor(now + wall - 5 - time.time())
        if remaining < 1:
            raise ValueError("Worker window elapsed before spawn; retain consumed claim and do not retry")
        command = ["/usr/bin/timeout", "--signal=TERM", "--kill-after=5s", str(remaining) + "s",
                   PYTHON, "-I", "-B", str(release / "run.py"), "_worker", "--approval", str(root / "approval.json"),
                   "--approval-sha256", args.approval_sha256, "--manifest-sha256", args.manifest_sha256,
                   "--run-id", args.run_id, "--lock-fd", str(lock_fd)]
        log_fd = os.open(root / "worker.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(log_fd, "wb") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, pass_fds=(lock_fd,), start_new_session=True)
            try:
                while True:
                    try:
                        code = process.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        if (time.time() >= now + wall or _gpu(approval["host"]["gpu_uuid"])["temperature_c"] >= approval["limits"]["max_gpu_temperature_c"]):
                            raise ValueError("Diagnostic supervision deadline/temperature reached")
            except BaseException:
                _stop(process)
                raise
            log.flush()
            os.fsync(log.fileno())
        if code != 0:
            raise ValueError("Diagnostic worker failed (exit %s); retain partial output and do not retry" % code)
        _manifest(release, args.manifest_sha256, deployment=True)
        engine = _module("diagnostic_engine", release / "engine.py")
        _tree(root, ARTIFACTS)
        _binding(root, approval, args.approval_sha256, args.manifest_sha256, engine)
        receipt = _json({"schema": SCHEMA + "-return-v1", "complete": True, "run_id": args.run_id,
                         "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256,
                         "artifacts": {name: _proof(root / name) for name in ARTIFACTS}})
        _create(root / "return.json", receipt)
        return {"run_id": args.run_id, "output_dir": str(root), "return_sha256": _sha(receipt)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rehearsal = commands.add_parser("rehearse", help="offline authenticated tokenizer case only")
    rehearsal.add_argument("--stage", required=True)
    for name in ("launch", "verify", "_worker"):
        command = commands.add_parser(name, help=argparse.SUPPRESS if name == "_worker" else None)
        command.add_argument("--approval", required=True)
        command.add_argument("--approval-sha256", required=True)
        command.add_argument("--manifest-sha256", required=True)
        command.add_argument("--run-id", required=True)
        if name == "verify":
            command.add_argument("--output-dir", required=True)
            command.add_argument("--return-sha256", required=True)
        elif name == "_worker":
            command.add_argument("--lock-fd", required=True, type=int)
    args = parser.parse_args(argv)
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        parser.error("Invoke the project Python with -I -B")
    try:
        if args.command == "rehearse":
            result = rehearse(args.stage)
        elif args.command == "launch":
            result = launch(args)
        elif args.command == "_worker":
            return _worker(args)
        else:
            evidence = verify(args.output_dir, args.approval, args.approval_sha256,
                              args.manifest_sha256, args.return_sha256, args.run_id)
            result = {"schema": SCHEMA + "-verification-v1", "verified": True, "run_id": args.run_id,
                      "scope": MODE, "evidence": evidence}
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print("DENIED/INCOMPLETE: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
