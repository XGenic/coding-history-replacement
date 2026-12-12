#!/usr/bin/env python3
"""Offline create-only full-score release and independently pinned portable install.

Run this trusted controller copy, never code taken from an unauthenticated archive.
Preparation validates the original protocol and verified calibration, but runs no model.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace

RUN_ID = "ministral-full-score-v1"
PARENT_ID = "ministral-full-transfer-v1"
PARENT_SHA256 = "993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad"
CAL_ID = "ministral-calibration-v1"
CAL_SHA256 = "fc99bef6dc4cb7b905d24e6c0931200f693048a1dec3b799f349f4e5716f6f2c"
OPERATION_ID = "ministral-calibration-v1-operation-20261210T040554Z"
CAL_ARCHIVE_SHA256 = "2634bc71a7f95694bd9818954f3789eeebd059b44ae4d8788039e1633ec7a378"
CONTROLLER_SHA256 = "874d45c76534a156dd329d7d89391fcb6b7ff3dd665af357c447d8e97c432b4d"
CAL_RECEIPT_SHA256 = "0341551b96771fe1aa01a5e2da3c180923f14d2cdc062f3360b32585ac6ab4cf"
TOKEN_BANK_SHA256 = "a79fc34d689ba42e5100cf47ef896f298ab474dede20dc87f2107c0b5ae7a6b1"
POLICY_SHA256 = "503cdb7642af867e4b19368a5751afaec7effa51968483d55d2c26acaf91f17d"
CONTROLLER_SOURCES = ("release.py", "inputs.py", "checkpoint.py", "launch.sh")
GENERATED_SOURCES = ("backend.py", "weights.py", "cal_common.py", "cal_runtime.py")
SOURCE_FILES = (*CONTROLLER_SOURCES, *GENERATED_SOURCES)
DATA_FILES = ("plan.json", "weight-manifest.json", "runtime-policy.json", "panel.json",
              "contexts.jsonl", "tokens.u32le", "calibration-evidence.json")
FREEZE_PATH = RUN_ID + "/freeze.json"
PAYLOAD = tuple(RUN_ID + "/" + name for name in (*SOURCE_FILES, *DATA_FILES, "freeze.json"))
PUBLICATIONS = (*GENERATED_SOURCES, *DATA_FILES, "handoff.tar.gz", "release-receipt.json", "freeze.json")
COUNTS = {"n_problems": 29, "n_pairs": 126, "n_contexts": 1008, "diagnostic_forwards": 8,
          "scientific_forwards": 1008, "total_forwards": 1016, "total_tokens": 9870976,
          "min_tokens": 1943, "max_tokens": 14330}
INHERITED = {
    "weights.py": ("weights.py", "34c45b0d5a540fa26ce313c8c79ee2080783a771fdeca49667ae4b0fb0e5909a"),
    "cal_common.py": ("checkpoint.py", "a9558ad5e3ed7a6357d50d8cb6f9ab44fed8a70933675b6d569caa8a5df17cec"),
    "cal_runtime.py": ("release.py", "e7bcf846d47da464ec708d07041c72f7e3f3ac76862f39c271b7b56d5538ac25"),
}
BACKEND_SHA256 = "832178d69d225411b8c8c075665106227d146d846bd0600c3fb44616823af6e0"
UNCHANGED_DATA = {
    "tokens.u32le": TOKEN_BANK_SHA256,
    "plan.json": "9ea4a24a53c7ce8ef9ae29210f31854b6b55f24f3f2859b35dbcf719d51d2d91",
    "weight-manifest.json": "787f15f34eeff36a750f22a6d1ffcdbc298cde2606852f9d3092e86f1190caf2",
    "runtime-policy.json": POLICY_SHA256,
    "panel.json": "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c",
    "contexts.jsonl": "549588d909dd0487ee141e33c47c98253a45f432ccc001f72039071f98653c6a",
}
BACKEND_PATCHES = (
    (b"self._cases >= 8", b"self._cases >= 1016"),
    (b"Exactly eight ordered cases with first-case-only oracle are allowed",
     b"Exactly 1016 ordered cases with first-case-only oracle are allowed"),
)
EXPORT_FILES = frozenset({"calibration/" + name for name in
                         ("attempts.jsonl", "diagnostics.json", "identity.json", "receipt.json", "start.json")} | {
    "export-manifest.json", "ops-approval.json", "ops-check.json", "ops-cleanup.json", "ops-exit.json",
    "ops-preflight.json", "ops-reservation.json", "ops-run.json", "ops-run.log", "ops-status.json",
    "ops-supervisor.json", "ops-verify.json", "ops-watchdog.json", "ops-worker-result.json", "public-output.sha256"})
MAX_SMALL = 4 * 1024 * 1024
MAX_MEMBER = 48 * 1024 * 1024
MAX_TOTAL = 96 * 1024 * 1024
MAX_ARCHIVE = 40 * 1024 * 1024
MAX_EXPANDED = MAX_TOTAL + 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")
_AUTH_CACHE = {}


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("An independently held lowercase SHA-256 is required")
    return value


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def constant(_):
        raise ValueError("Nonfinite JSON value")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def relative(name):
    if (not isinstance(name, str) or not name or "\\" in name or "\0" in name
            or PurePosixPath(name).is_absolute() or str(PurePosixPath(name)) != name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Unsafe relative path")
    return name


def safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink path is forbidden")
    return path


def _fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_nlink, info.st_size, info.st_mode,
            info.st_mtime_ns, info.st_ctime_ns)


def _open(path, maximum=MAX_SMALL):
    fd = os.open(safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 <= info.st_size <= maximum:
            raise ValueError("Expected bounded, single-link regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def read(path, maximum=MAX_SMALL):
    path = safe(path)
    with _open(path, maximum) as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read(maximum + 1)
        if (len(raw) != before.st_size or _fingerprint(before) != _fingerprint(os.fstat(stream.fileno()))
                or _fingerprint(before) != _fingerprint(path.stat(follow_symlinks=False))):
            raise ValueError("File changed during reading")
    return raw


def mode(name):
    return 0o755 if name == RUN_ID + "/launch.sh" else 0o644


def sync(path):
    fd = os.open(safe(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create(path, raw, permissions=0o644):
    path = safe(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, permissions)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), permissions)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        sync(path.parent)
    except BaseException:
        path.unlink()
        raise


def _source_module(path, raw):
    """Execute authenticated captured bytes under their actual public filename."""
    name = "_ministral_full_score_" + Path(path).stem + "_" + sha(raw)
    module = ModuleType(name)
    module.__file__, module.__package__ = str(path), ""
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def derive_backend(raw, *, reverse=False):
    """The calibrated numerical source admits exactly this count/error-text delta."""
    if not reverse and sha(raw) != BACKEND_SHA256:
        raise ValueError("Calibrated backend preimage differs")
    for before, after in BACKEND_PATCHES:
        old, new = (after, before) if reverse else (before, after)
        if raw.count(old) != 1 or raw.count(new) != 0:
            raise ValueError("Backend count change is not a unique literal replacement")
        raw = raw.replace(old, new, 1)
    if reverse and sha(raw) != BACKEND_SHA256:
        raise ValueError("Derived backend contains changes beyond the approved count delta")
    return raw


def _validate_freeze(raw, pin):
    if sha(raw) != digest(pin):
        raise ValueError("Independent stage SHA-256 mismatch")
    freeze = loads(raw)
    keys = {"schema", "run_id", "parent_sha256", "calibration_stage_sha256", "calibration_receipt_sha256",
            "counts", "files", "external_dependencies_sha256", "external_libraries", "tokenizer",
            "runtime_policy_sha256", "scientific_forwards", "paid_execution_authorized", "inference_performed"}
    if (not isinstance(freeze, dict) or set(freeze) != keys or freeze["schema"] != RUN_ID + "-freeze-v1"
            or freeze["run_id"] != RUN_ID or freeze["parent_sha256"] != PARENT_SHA256
            or freeze["calibration_stage_sha256"] != CAL_SHA256
            or freeze["calibration_receipt_sha256"] != CAL_RECEIPT_SHA256
            or json_bytes(freeze["counts"]) != json_bytes(COUNTS) or freeze["external_dependencies_sha256"] != {}
            or freeze["runtime_policy_sha256"] != POLICY_SHA256
            or type(freeze["scientific_forwards"]) is not int or freeze["scientific_forwards"] != 0
            or freeze["paid_execution_authorized"] is not False or freeze["inference_performed"] is not False):
        raise ValueError("Wrong release schema, provenance, scope or policy")
    files = freeze["files"]
    if not isinstance(files, dict) or set(files) != set(PAYLOAD) - {FREEZE_PATH}:
        raise ValueError("Freeze must bind exactly fifteen nonseal public members")
    total = len(raw)
    for name, entry in files.items():
        if (not isinstance(entry, dict) or set(entry) != {"sha256", "size", "mode"}
                or type(entry["size"]) is not int or not 0 <= entry["size"] <= MAX_MEMBER
                or type(entry["mode"]) is not int or entry["mode"] != mode(name)):
            raise ValueError("Invalid member byte/mode binding")
        digest(entry["sha256"])
        total += entry["size"]
    for name, expected in UNCHANGED_DATA.items():
        if files[RUN_ID + "/" + name]["sha256"] != expected:
            raise ValueError("Original protocol/calibration input was changed")
    for name, (_, expected) in INHERITED.items():
        if files[RUN_ID + "/" + name]["sha256"] != expected:
            raise ValueError("Inherited calibrated helper was changed")
    if (files[RUN_ID + "/tokens.u32le"]["size"] != COUNTS["total_tokens"] * 4
            or total > MAX_TOTAL or json_bytes(freeze) != raw):
        raise ValueError("Noncanonical or oversized freeze/token bank")
    return freeze


def _validate_data(freeze, policy_raw, evidence_raw):
    policy, evidence = loads(policy_raw), loads(evidence_raw)
    if (sha(policy_raw) != POLICY_SHA256 or freeze["external_libraries"] != policy["runtime"]
            or freeze["tokenizer"] != policy["tokenizer"]):
        raise ValueError("Quoted runtime/tokenizer policy differs")
    if (not isinstance(evidence, dict) or evidence.get("schema") != RUN_ID + "-calibration-evidence-v1"
            or evidence.get("run_id") != RUN_ID or evidence.get("authorizes_execution") is not False
            or type(evidence.get("prior_scientific_forwards")) is not int or evidence["prior_scientific_forwards"] != 0):
        raise ValueError("Calibration evidence scope differs")
    provenance = evidence["provenance"]
    for key, expected in (("protocol_sha256", PARENT_SHA256), ("calibration_stage_sha256", CAL_SHA256),
                          ("operation_id", OPERATION_ID), ("controller_verify_sha256", CONTROLLER_SHA256),
                          ("archive_sha256", CAL_ARCHIVE_SHA256), ("receipt_sha256", CAL_RECEIPT_SHA256)):
        if provenance.get(key) != expected:
            raise ValueError("Calibration evidence provenance differs")
    return policy


def _validate_contents(contents, pin):
    if set(contents) != set(PAYLOAD):
        raise ValueError("Release contains a forbidden or missing member")
    freeze = _validate_freeze(contents[FREEZE_PATH], pin)
    for name, entry in freeze["files"].items():
        raw = contents[name]
        if len(raw) != entry["size"] or sha(raw) != entry["sha256"]:
            raise ValueError("Payload differs from frozen bytes")
    derive_backend(contents[RUN_ID + "/backend.py"], reverse=True)
    _validate_data(freeze, contents[RUN_ID + "/runtime-policy.json"], contents[RUN_ID + "/calibration-evidence.json"])
    return freeze


def _authenticate_file(path, entry, *, capture=False):
    """Reuse only a successful digest of the same stable open-file/stat identity."""
    path = safe(path)
    with _open(path, MAX_MEMBER) as stream:
        before = os.fstat(stream.fileno())
        identity = _fingerprint(before)
        if before.st_size != entry["size"] or stat.S_IMODE(before.st_mode) != entry["mode"]:
            raise ValueError("Installed payload size or mode differs")
        cache_key = (str(path), identity)
        if capture:
            raw = stream.read(MAX_MEMBER + 1)
            checksum = sha(raw)
        else:
            raw = None
            checksum = _AUTH_CACHE.get(cache_key)
            if checksum is None:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if (checksum != entry["sha256"] or identity != _fingerprint(os.fstat(stream.fileno()))
                or identity != _fingerprint(path.stat(follow_symlinks=False))):
            raise ValueError("Installed payload bytes changed or differ")
        _AUTH_CACHE[cache_key] = checksum
    return raw


def verify_payload(root, pin):
    """Standalone portable bytes/modes check; no runtime, cache, import, or env edits."""
    root = safe(root)
    freeze_raw = read(root / FREEZE_PATH)
    if stat.S_IMODE((root / FREEZE_PATH).stat().st_mode) != 0o644:
        raise ValueError("Freeze mode differs")
    freeze = _validate_freeze(freeze_raw, pin)
    data = {}
    captured = {"backend.py", "runtime-policy.json", "calibration-evidence.json"}
    for name, entry in freeze["files"].items():
        raw = _authenticate_file(root / relative(name), entry, capture=Path(name).name in captured)
        if raw is not None:
            data[Path(name).name] = raw
    derive_backend(data["backend.py"], reverse=True)
    _validate_data(freeze, data["runtime-policy.json"], data["calibration-evidence.json"])
    return freeze


def auth_module(root, pin, filename):
    if filename not in SOURCE_FILES:
        raise ValueError("Only an approved public source can be authenticated")
    freeze = verify_payload(root, pin)
    path = safe(Path(root) / RUN_ID / filename)
    raw = _authenticate_file(path, freeze["files"][RUN_ID + "/" + filename], capture=True)
    return _source_module(path, raw)


def install_cpu_guard():
    present = {name: module for name, module in tuple(sys.modules.items())
               if name == "torch" or name.startswith("torch.")}
    if present and not (set(present) == {"torch"} and present["torch"] is None):
        raise ValueError("CPU-only work requires no real torch modules")
    sys.modules["torch"] = None


def load_freeze(root, pin):
    """Authenticate current runtime and HF metadata only; never import or veto torch."""
    freeze = verify_payload(root, pin)
    stage = Path(root) / RUN_ID
    policy = loads(_authenticate_file(stage / "runtime-policy.json",
                                     freeze["files"][RUN_ID + "/runtime-policy.json"], capture=True))
    manifest = loads(_authenticate_file(stage / "weight-manifest.json",
                                       freeze["files"][RUN_ID + "/weight-manifest.json"], capture=True))
    runtime = auth_module(root, pin, "cal_runtime.py")
    runtime.verify_runtime(policy)
    weights = auth_module(root, pin, "weights.py")
    weights.check_metadata(manifest, policy)
    return freeze


def _original_stage(root, stage_id, pin, *, prefixed):
    stage = safe(Path(root) / stage_id)
    raw = read(stage / "freeze.json")
    if sha(raw) != pin or stat.S_IMODE((stage / "freeze.json").stat().st_mode) != 0o644:
        raise ValueError("Original stage freeze pin/mode differs")
    freeze = loads(raw)
    if freeze["run_id"] != stage_id or freeze["schema"] != stage_id + "-freeze-v1":
        raise ValueError("Original stage identity differs")
    def member(name, maximum=MAX_MEMBER):
        key = stage_id + "/" + name if prefixed else name
        entry = freeze["files"][key]
        raw = read(stage / relative(name), maximum)
        if (sha(raw) != entry["sha256"] or len(raw) != entry["size"]
                or stat.S_IMODE((stage / name).stat().st_mode) != entry["mode"]):
            raise ValueError("Original frozen input differs")
        return raw
    return stage, freeze, member


def _calibration_archive(operation):
    """Authenticate bounded original tar, its exact extraction, and both inventories."""
    raw = read(operation / "public-export.tar", MAX_SMALL)
    if sha(raw) != CAL_ARCHIVE_SHA256:
        raise ValueError("Verified calibration public archive differs")
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for member in archive:
            if member.isdir() and member.name.rstrip("/") == "calibration":
                if member.size or member.linkname or member.pax_headers:
                    raise ValueError("Unexpected calibration directory metadata")
                continue
            relative(member.name)
            if (member.name not in EXPORT_FILES or member.name in contents or not member.isfile()
                    or member.linkname or member.pax_headers or member.issparse()
                    or not 0 <= member.size <= MAX_SMALL):
                raise ValueError("Calibration archive contains an unapproved member")
            with archive.extractfile(member) as stream:
                contents[member.name] = stream.read(member.size + 1)
            if len(contents[member.name]) != member.size:
                raise ValueError("Truncated calibration archive member")
    if set(contents) != EXPORT_FILES:
        raise ValueError("Calibration archive member set differs")
    export = safe(operation / "export")
    found, found_dirs = set(), set()
    for directory, dirs, files in os.walk(export, followlinks=False):
        for name in dirs:
            safe(Path(directory) / name)
            found_dirs.add((Path(directory) / name).relative_to(export).as_posix())
        for name in files:
            path = safe(Path(directory) / name)
            found.add(path.relative_to(export).as_posix())
    if found != EXPORT_FILES or found_dirs != {"calibration"}:
        raise ValueError("Original calibration extraction contains unexpected files")
    for name, captured in contents.items():
        if read(export / name) != captured:
            raise ValueError("Original calibration extraction differs from archive")
    manifest = loads(contents["export-manifest.json"])
    pins = manifest["files_sha256"]
    if (set(pins) != EXPORT_FILES - {"export-manifest.json", "public-output.sha256"}
            or any(sha(contents[name]) != expected for name, expected in pins.items())):
        raise ValueError("Calibration export manifest does not bind actual archive bytes")
    expected_checksums = "".join(sha(contents[name]) + "  " + name + "\n"
                                 for name in sorted(EXPORT_FILES - {"public-output.sha256"})).encode()
    if contents["public-output.sha256"] != expected_checksums:
        raise ValueError("Calibration archive checksum inventory differs")
    return contents, manifest, len(raw)


def _calibration_evidence(root, cal_stage, cal_member, cal_runtime):
    operation = safe(Path(root) / OPERATION_ID)
    controller_raw = read(operation / "controller-verify.json")
    if sha(controller_raw) != CONTROLLER_SHA256:
        raise ValueError("Controller verified calibration receipt differs")
    controller = loads(controller_raw)
    if (controller["status"] != "verified-complete" or controller["calibration_complete"] is not True
            or controller["scientific_complete"] is not False or controller["stage_sha256"] != CAL_SHA256):
        raise ValueError("Controller calibration status differs")
    archive_metadata_raw = read(operation / "archive.json")
    archive_metadata = loads(archive_metadata_raw)
    approval_raw = read(operation / "approval.json")
    approval = loads(approval_raw)
    approval_sha = sha(approval_raw)
    contents, manifest, archive_size = _calibration_archive(operation)
    receipt_raw = contents["calibration/receipt.json"]
    if sha(receipt_raw) != CAL_RECEIPT_SHA256:
        raise ValueError("Verified calibration run receipt differs")
    receipt = loads(receipt_raw)
    start = loads(contents["calibration/start.json"])
    if (contents["ops-approval.json"] != approval_raw or controller["approval_sha256"] != approval_sha
            or archive_metadata["approval_sha256"] != approval_sha or manifest["approval_sha256"] != approval_sha
            or archive_metadata["sha256"] != CAL_ARCHIVE_SHA256 or archive_metadata["size"] != archive_size
            or archive_metadata["archive"] != "public-export.tar"
            or any(record["stage_sha256"] != CAL_SHA256 or record["run_id"] != CAL_ID
                   or record["calibration_complete"] is not True or record["scientific_complete"] is not False
                   for record in (archive_metadata, manifest))
            or approval["stage_sha256"] != CAL_SHA256 or approval["authorized_scientific_cells"] != 0
            or approval["authorized_diagnostic_forwards"] != 8
            or approval["schema"] != CAL_ID + "-approval-v1"
            or manifest["schema"] != CAL_ID + "-public-export-v1" or manifest["missing_calibration_files"] != []
            or start["authorization"]["approval_sha256"] != approval_sha
            or start["authorization"]["operation_token"] != archive_metadata["token"]
            or manifest["token"] != archive_metadata["token"]
            or manifest["boot_id"] != approval["host_boot_id"]
            or archive_metadata["boot_id"] != approval["host_boot_id"]):
        raise ValueError("Original approval/archive/calibrated stage binding differs")
    cal_runtime.verify_payload(root, CAL_SHA256)
    checkpoint = _source_module(cal_stage / "checkpoint.py", cal_member("checkpoint.py"))
    backend = _source_module(cal_stage / "backend.py", cal_member("backend.py"))
    weights = _source_module(cal_stage / "weights.py", cal_member("weights.py"))
    inputs = SimpleNamespace(root=Path(root), stage=cal_stage, pin=CAL_SHA256,
                             policy=loads(cal_member("runtime-policy.json")),
                             manifest=loads(cal_member("weight-manifest.json")),
                             plan=loads(cal_member("plan.json")), backend=backend, weights=weights)
    # This original verifier replays all raw gates, numerical oracle, weight receipt,
    # journal, thermal safety, exact contexts and original binding; it runs no model.
    verified = checkpoint._verify_output(inputs, operation / "export" / "calibration")
    if verified != controller["receipt"] or verified != loads(contents["ops-verify.json"]):
        raise ValueError("Original trusted calibration verifier disagrees with controller")
    identities = loads(contents["calibration/identity.json"])
    report = loads(contents["calibration/diagnostics.json"])
    regime = loads(json_bytes(identities["initial"]))
    regime["device"].pop("uuid")
    for key in ("wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
        regime["loading"].pop(key)
    measured_keys = ("wall_seconds", "load_wall_seconds", "forward_wall_seconds", "peak_allocated_bytes",
                     "peak_reserved_bytes", "maximum_temperature_c", "maximum_repeat_drift", "raw_parity")
    return {"schema": RUN_ID + "-calibration-evidence-v1", "run_id": RUN_ID,
            "prior_scientific_forwards": 0, "authorizes_execution": False,
            "provenance": {"protocol_sha256": PARENT_SHA256, "calibration_stage_sha256": CAL_SHA256,
                           "operation_id": OPERATION_ID, "controller_verify_sha256": sha(controller_raw),
                           "archive_sha256": CAL_ARCHIVE_SHA256, "archive_metadata_sha256": sha(archive_metadata_raw),
                           "approval_sha256": approval_sha, "receipt_sha256": sha(receipt_raw),
                           "generated_sources": {
                               **{name: {"source": CAL_ID + "/" + original, "source_sha256": expected,
                                         "sha256": expected, "transformation": "byte-identical"}
                                  for name, (original, expected) in INHERITED.items()},
                               "backend.py": {"source": CAL_ID + "/backend.py", "source_sha256": BACKEND_SHA256,
                                              "sha256": sha(derive_backend(cal_member("backend.py"))),
                                              "transformation": "score ceiling 8 -> 1016 and matching error text only"}},
                           "export_files_sha256": {name: sha(raw) for name, raw in sorted(contents.items())}},
            "regime": regime,
            "measurements": {**{key: receipt[key] for key in measured_keys},
                             "observations": [{"index": row["index"], "kind": row["context"]["kind"],
                                               "n_tokens": row["context"]["row"]["n_tokens"],
                                               "gate": row["gate"], "raw_logprob": row["raw_logprob"],
                                               "metrics": row["metrics"]} for row in report["observations"]]}}


def bundle(contents):
    target = io.BytesIO()
    with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0, compresslevel=6) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, raw in sorted(contents.items()):
                member = tarfile.TarInfo(name)
                member.size, member.mode, member.mtime = len(raw), mode(name), 0
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                archive.addfile(member, io.BytesIO(raw))
    return target.getvalue()


class _BoundedReader:
    def __init__(self, stream):
        self.stream, self.total = stream, 0

    def read(self, size=-1):
        raw = self.stream.read(min(MAX_EXPANDED - self.total + 1, size) if size >= 0
                               else MAX_EXPANDED - self.total + 1)
        self.total += len(raw)
        if self.total > MAX_EXPANDED:
            raise ValueError("Archive decompression exceeds byte bound")
        return raw


def inspect_archive(archive_path, *, expected_stage_sha256, expected_archive_sha256):
    """Hash before parsing; bounded stream, exact allowlist; never execute archive code."""
    raw = read(archive_path, MAX_ARCHIVE)
    if sha(raw) != digest(expected_archive_sha256):
        raise ValueError("Independent archive SHA-256 mismatch")
    contents, total = {}, 0
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as compressed:
        bounded = _BoundedReader(compressed)
        with tarfile.open(fileobj=bounded, mode="r|") as archive:
            for member in archive:
                relative(member.name)
                if (member.name not in PAYLOAD or member.name in contents or member.type != tarfile.REGTYPE
                        or member.linkname or member.pax_headers or member.issparse()
                        or not 0 <= member.size <= MAX_MEMBER or member.mode != mode(member.name)
                        or member.uid or member.gid or member.uname or member.gname or member.mtime):
                    raise ValueError("Unapproved archive member")
                total += member.size
                if total > MAX_TOTAL:
                    raise ValueError("Archive total byte bound exceeded")
                with archive.extractfile(member) as stream:
                    contents[member.name] = stream.read(member.size + 1)
                if len(contents[member.name]) != member.size:
                    raise ValueError("Truncated archive member")
        while bounded.read(1024 * 1024):
            pass
    freeze = _validate_contents(contents, expected_stage_sha256)
    if bundle(contents) != raw:
        raise ValueError("Noncanonical deterministic archive encoding")
    return freeze, contents


def _publish(target, entries, *, new_stage):
    """Commit freeze last; on failure remove only files this call actually created."""
    created, made_stage = [], False
    try:
        if new_stage:
            target.mkdir(mode=0o755)
            made_stage = True
            target.chmod(0o755)
            sync(target.parent)
        for name, raw in entries:
            path = target / name
            create(path, raw, mode(RUN_ID + "/" + name))
            created.append(path)
    except BaseException:
        for path in reversed(created):
            path.unlink()
        if made_stage:
            target.rmdir()
        sync(target.parent)
        raise


def prepare(root, *, output_root=None):
    """Controller-only, offline preparation; generated helpers never preexist/rewrite."""
    root = safe(root)
    source_stage = safe(root / RUN_ID)
    if not source_stage.is_dir():
        raise ValueError("Controller stage sources required")
    if output_root is None:
        target = source_stage
        if any(os.path.lexists(target / name) for name in PUBLICATIONS):
            raise FileExistsError("Create-only preparation refuses existing or partial publication")
    else:
        output_root = safe(output_root)
        if not output_root.is_dir() or any(output_root.iterdir()) or output_root in (root, source_stage):
            raise ValueError("Output root must already exist, be separate, and be empty")
        target = output_root / RUN_ID
    sources = {RUN_ID + "/" + name: read(source_stage / name) for name in CONTROLLER_SOURCES}
    if any(stat.S_IMODE((source_stage / name).stat().st_mode) != mode(RUN_ID + "/" + name)
           for name in CONTROLLER_SOURCES):
        raise ValueError("Controller source modes differ")
    install_cpu_guard()
    _, parent_freeze, parent_member = _original_stage(root, PARENT_ID, PARENT_SHA256, prefixed=False)
    cal_stage, _, cal_member = _original_stage(root, CAL_ID, CAL_SHA256, prefixed=True)
    # Authenticate originals before executing any helper or builder. The old release
    # is pinned by both its original freeze and an independently fixed source digest.
    for name, (original, expected) in INHERITED.items():
        raw = cal_member(original)
        if sha(raw) != expected:
            raise ValueError("Published calibration helper pin differs")
        sources[RUN_ID + "/" + name] = raw
    sources[RUN_ID + "/backend.py"] = derive_backend(cal_member("backend.py"))
    cal_runtime = _source_module(cal_stage / "release.py", sources[RUN_ID + "/cal_runtime.py"])
    evidence = _calibration_evidence(root, cal_stage, cal_member, cal_runtime)
    protocol_raw = parent_member("PROTOCOL.md")
    audit_raw = parent_member("audit.json")
    policy_raw = parent_member("compatibility.json")
    if policy_raw != cal_member("runtime-policy.json"):
        raise ValueError("Protocol and calibrated runtime policies differ")
    if parent_freeze["counts"] != {key: COUNTS[key] for key in
                                   ("n_problems", "n_pairs", "n_contexts", "total_tokens", "min_tokens", "max_tokens")}:
        raise ValueError("Original protocol panel/token counts differ")
    policy = loads(policy_raw)
    cal_runtime.verify_runtime(policy)
    weights = _source_module(cal_stage / "weights.py", sources[RUN_ID + "/weights.py"])
    manifest_raw = cal_member("weight-manifest.json")
    weights.check_metadata(loads(manifest_raw), policy)
    evidence["provenance"]["protocol_document_sha256"] = sha(protocol_raw)
    evidence["provenance"]["protocol_audit_sha256"] = sha(audit_raw)
    evidence["provenance"]["original_data_sources"] = {
        name: {"source": stage_id + "/" + original, "sha256": UNCHANGED_DATA[name]}
        for name, stage_id, original in (
            ("plan.json", CAL_ID, "plan.json"), ("weight-manifest.json", CAL_ID, "weight-manifest.json"),
            ("runtime-policy.json", PARENT_ID, "compatibility.json"), ("panel.json", PARENT_ID, "panel.json"),
            ("contexts.jsonl", PARENT_ID, "contexts.jsonl"))}
    contents = {**sources, RUN_ID + "/plan.json": cal_member("plan.json"),
                RUN_ID + "/weight-manifest.json": manifest_raw, RUN_ID + "/runtime-policy.json": policy_raw,
                RUN_ID + "/panel.json": parent_member("panel.json"),
                RUN_ID + "/contexts.jsonl": parent_member("contexts.jsonl"),
                RUN_ID + "/calibration-evidence.json": json_bytes(evidence)}
    # Stage every generated helper first. No builder ever resolves an ancestor or a
    # controller-stage derivative, and no temporary/synthetic input is published.
    with tempfile.TemporaryDirectory(prefix=".ministral-full-score-build-", dir=source_stage) as directory:
        work = Path(directory)
        stage = work / RUN_ID
        stage.mkdir()
        for name, raw in contents.items():
            create(work / name, raw, mode(name))
        common = _source_module(stage / "cal_common.py", sources[RUN_ID + "/cal_common.py"])
        runtime = _source_module(stage / "cal_runtime.py", sources[RUN_ID + "/cal_runtime.py"])
        builder = _source_module(stage / "inputs.py", sources[RUN_ID + "/inputs.py"])
        builder.build_tokens(stage / "contexts.jsonl", stage / "panel.json", stage / "plan.json", policy,
                             common, runtime, stage / "tokens.u32le")
        contents[RUN_ID + "/tokens.u32le"] = read(stage / "tokens.u32le", MAX_MEMBER)
        freeze = {"schema": RUN_ID + "-freeze-v1", "run_id": RUN_ID, "parent_sha256": PARENT_SHA256,
                  "calibration_stage_sha256": CAL_SHA256, "calibration_receipt_sha256": CAL_RECEIPT_SHA256,
                  "counts": dict(COUNTS), "external_dependencies_sha256": {},
                  "external_libraries": policy["runtime"], "tokenizer": policy["tokenizer"],
                  "runtime_policy_sha256": POLICY_SHA256, "scientific_forwards": 0,
                  "paid_execution_authorized": False, "inference_performed": False,
                  "files": {name: {"sha256": sha(raw), "size": len(raw), "mode": mode(name)}
                            for name, raw in sorted(contents.items())}}
        freeze_raw = json_bytes(freeze)
        pin = sha(freeze_raw)
        contents[FREEZE_PATH] = freeze_raw
        _validate_contents(contents, pin)
        create(work / FREEZE_PATH, freeze_raw)
        checkpoint = auth_module(work, pin, "checkpoint.py")
        checkpoint.check(work, pin)
    archive = bundle(contents)
    if len(archive) > MAX_ARCHIVE:
        raise ValueError("Archive byte bound exceeded")
    receipt = {"schema": RUN_ID + "-release-receipt-v1", "stage_sha256": pin,
               "archive_sha256": sha(archive), "archive_size": len(archive),
               "external_bootstrap_source_sha256": sha(sources[RUN_ID + "/release.py"]),
               "payload_members": len(PAYLOAD), "parent_sha256": PARENT_SHA256,
               "calibration_stage_sha256": CAL_SHA256, "calibration_receipt_sha256": CAL_RECEIPT_SHA256,
               "scientific_forwards": 0, "paid_execution_authorized": False, "inference_performed": False}
    for name in CONTROLLER_SOURCES:
        if (read(source_stage / name) != sources[RUN_ID + "/" + name]
                or stat.S_IMODE((source_stage / name).stat().st_mode) != mode(RUN_ID + "/" + name)):
            raise ValueError("Controller source changed during preparation")
    entries = []
    if output_root is not None:
        if any(output_root.iterdir()):
            raise FileExistsError("Output root changed during preparation")
        entries.extend((name, contents[RUN_ID + "/" + name]) for name in CONTROLLER_SOURCES)
    elif any(os.path.lexists(target / name) for name in PUBLICATIONS):
        raise FileExistsError("Publication appeared during preparation")
    entries.extend((name, contents[RUN_ID + "/" + name]) for name in (*GENERATED_SOURCES, *DATA_FILES))
    entries.extend((("handoff.tar.gz", archive), ("release-receipt.json", json_bytes(receipt)), ("freeze.json", freeze_raw)))
    _publish(target, entries, new_stage=output_root is not None)
    return receipt


def install(root, archive_path, *, expected_stage_sha256, expected_archive_sha256):
    root = safe(root)
    if not root.is_dir():
        raise ValueError("Install requires an existing public root")
    _, contents = inspect_archive(archive_path, expected_stage_sha256=expected_stage_sha256,
                                  expected_archive_sha256=expected_archive_sha256)
    target = safe(root / RUN_ID)
    if os.path.lexists(target):
        raise FileExistsError("Create-only install refuses any complete or partial existing stage")
    entries = [(Path(name).name, contents[name]) for name in sorted(contents) if name != FREEZE_PATH]
    entries.append(("freeze.json", contents[FREEZE_PATH]))
    _publish(target, entries, new_stage=True)
    return {"installed": True, "stage_sha256": expected_stage_sha256, "archive_sha256": expected_archive_sha256,
            "created_files": len(PAYLOAD), "paid_execution_authorized": False, "scientific_forwards": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--install", metavar="ARCHIVE", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parent.parent)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--expect-stage-sha256")
    parser.add_argument("--expect-archive-sha256")
    args = parser.parse_args(argv)
    if args.prepare and (args.expect_stage_sha256 is not None or args.expect_archive_sha256 is not None):
        parser.error("--prepare creates independent pins; replacement pins are forbidden")
    if not args.prepare and args.expect_stage_sha256 is None:
        parser.error("--verify/--install requires --expect-stage-sha256")
    if args.install is not None and args.expect_archive_sha256 is None:
        parser.error("--install requires --expect-archive-sha256")
    if args.install is None and args.expect_archive_sha256 is not None:
        parser.error("--expect-archive-sha256 applies only to --install")
    if args.output_root is not None and not args.prepare:
        parser.error("--output-root applies only to --prepare")
    try:
        if args.prepare:
            result = prepare(args.root, output_root=args.output_root)
        elif args.install is not None:
            result = install(args.root, args.install, expected_stage_sha256=args.expect_stage_sha256,
                             expected_archive_sha256=args.expect_archive_sha256)
        else:
            freeze = verify_payload(args.root, args.expect_stage_sha256)
            result = {"verified": True, "stage_sha256": args.expect_stage_sha256, "counts": freeze["counts"],
                      "portable_payload_only": True, "runtime_verified": False, "paid_execution_authorized": False}
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError,
            importlib.metadata.PackageNotFoundError):
        parser.exit(2, f"{parser.prog}: integrity or publication refused; no execution authorized\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
