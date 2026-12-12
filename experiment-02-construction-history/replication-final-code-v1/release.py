#!/usr/bin/env python3
"""Seal, inspect, or create-only install this public offline X-only release.

This module is stdlib-only. Authenticate its bytes independently before use.
It never imports study code, starts a server, reads weights, or performs grading.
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

RUN_ID = "replication-final-code-v1"
DATASET_VERSION = "lcb-v2-hard-replication-v1"
STAGE_FILES = ("PROTOCOL.md", "analysis_plan.py", "prepare.py", "checkpoint_x.py",
               "release.py", "launch.sh", "HANDOFF.md")
PUBLIC_FILES = ("roster.json", "public_problems.jsonl", "dataset.json")
OUTPUT_FILES = ("attempt.json", "server_props-qwen.json", "generation_identity-qwen.json",
                "transcripts.jsonl", "receipt.json")
CONTROL_FILES = ("reservation.json", "status.json", "export-allowlist.json")
PAYLOAD = tuple(sorted([f"{RUN_ID}/{name}" for name in STAGE_FILES]
                       + [f"runs/{RUN_ID}/{name}" for name in PUBLIC_FILES]))
FREEZE_PATH = f"{RUN_ID}/freeze.json"
MAX_MEMBER = 32 * 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024
MAX_ARCHIVE = 32 * 1024 * 1024
LLAMA_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
STATIC_DEPS = {"feasibility-v4/prepare.py", "feasibility-v4/checkpoint_x.py",
               "pyproject.toml", "requirements.txt", "models/gguf_manifest.json"}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("An independently held lowercase 64-hex SHA-256 is required")
    return value


def relative(name):
    if (not isinstance(name, str) or not name or "\\" in name or "\0" in name
            or PurePosixPath(name).is_absolute() or str(PurePosixPath(name)) != name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"Unsafe relative member: {name!r}")
    return name


def safe(path):
    path = Path(os.path.abspath(path))
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f"Symlink path is forbidden: {part}")
    return path


def regular(path):
    path = safe(path)
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_nlink != 1:
        raise ValueError(f"Expected a private regular file, not a link: {path}")
    return path


def sha(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    def constant(value):
        raise ValueError(f"Nonfinite JSON value: {value}")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def read(path, maximum=MAX_MEMBER):
    path = regular(path)
    if path.stat().st_size > maximum:
        raise ValueError(f"File exceeds release bound: {path}")
    return path.read_bytes()


def create(path, content, mode=0o600):
    fd = os.open(safe(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    sync(path.parent)


def sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _mode(name):
    return 0o755 if name == f"{RUN_ID}/launch.sh" else 0o644


def _dataset(raw, expected=None):
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not None and actual != digest(expected):
        raise ValueError("Controller dataset SHA-256 mismatch")
    dataset = loads(raw)
    if not isinstance(dataset, dict) or (dataset.get("run_id"), dataset.get("dataset_version"),
                                       dataset.get("split")) != (RUN_ID, DATASET_VERSION, "replication"):
        raise ValueError("Wrong replication run/dataset/split")
    ids = dataset.get("problem_ids")
    if not isinstance(ids, list) or len(ids) != 59 or any(not isinstance(x, str) for x in ids) or len(set(ids)) != 59:
        raise ValueError("Release requires exactly 59 distinct prospectively frozen IDs")
    for name in ("protocol_sha256", "roster_sha256", "public_problems_sha256"):
        digest(dataset.get(name))
    dependencies = dataset.get("implementation_sha256")
    if not isinstance(dependencies, dict) or len(dependencies) != 30:
        raise ValueError("Expected the exact 30 installed dependency pins")
    source = set()
    for name, value in dependencies.items():
        relative(name)
        digest(value)
        if name.startswith("src/exp02/") and len(PurePosixPath(name).parts) == 3 and name.endswith(".py"):
            source.add(name)
        elif name not in STATIC_DEPS:
            raise ValueError(f"Unapproved installed dependency: {name}")
    if len(source) != 25 or set(dependencies) != source | STATIC_DEPS:
        raise ValueError("Installed dependency inventory differs from the public contract")
    pins = dataset.get("dependency_pins")
    if (not isinstance(pins, dict) or pins.get("python") != "3.13.13"
            or pins.get("requirements_sha256") != dependencies["requirements.txt"]
            or pins.get("pyproject_sha256") != dependencies["pyproject.toml"]
            or pins.get("llama_cpp") != {"tag": "v0.7.0", "commit": LLAMA_COMMIT}):
        raise ValueError("Dependency identities do not bind the installed runtime")
    return dataset


def verify_dependencies(root, dataset, *, runtime=False):
    """Authenticate installed bytes before any exp02/legacy/stage import."""
    root = safe(root)
    dependencies = dataset["implementation_sha256"]
    source = safe(root / "src/exp02")
    inventory = {f"src/exp02/{path.name}" for path in source.glob("*.py")}
    if inventory != {name for name in dependencies if name.startswith("src/exp02/")}:
        raise ValueError("Installed exp02 source inventory differs from the freeze")
    for name, expected in dependencies.items():
        if sha(root / relative(name)) != expected:
            raise ValueError(f"Installed dependency SHA-256 mismatch: {name}")
    # Host-specific flags and absolute paths are intentionally NOT controller byte pins.
    build = loads(read(root / "tools/llama_cpp_build.json"))
    if not isinstance(build, dict) or build.get("commit") != LLAMA_COMMIT:
        raise ValueError("Existing host llama.cpp metadata commit mismatch")
    if runtime:
        if sys.version_info[:3] != (3, 13, 13) or Path(sys.prefix).resolve() != (root / ".venv").resolve(strict=True):
            raise ValueError("Use this installed EXP/.venv/bin/python, pinned Python 3.13.13")
        # Distribution metadata only: never import torch, transformers, or a model here.
        for line in read(root / "requirements.txt").decode("utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^ ;]+)", line)
            if match is None:
                raise ValueError("Requirements must remain exact version pins")
            name, version = match.groups()
            if importlib.metadata.version(name) != version:
                raise ValueError(f"Installed distribution version mismatch: {name}=={version}")
    return dataset


def _payload(root):
    contents = {name: read(root / name) for name in PAYLOAD}
    if sum(map(len, contents.values())) > MAX_TOTAL:
        raise ValueError("Public release exceeds total byte bound")
    dataset = _dataset(contents[f"runs/{RUN_ID}/dataset.json"])
    for field, name in (("protocol_sha256", f"{RUN_ID}/PROTOCOL.md"),
                        ("roster_sha256", f"runs/{RUN_ID}/roster.json"),
                        ("public_problems_sha256", f"runs/{RUN_ID}/public_problems.jsonl")):
        if hashlib.sha256(contents[name]).hexdigest() != dataset[field]:
            raise ValueError(f"Dataset and payload disagree: {name}")
    return contents, dataset


def _freeze(contents, dataset):
    return {"schema": RUN_ID + "-release-v1", "run_id": RUN_ID,
            "dataset_version": DATASET_VERSION, "split": "replication",
            "dataset_sha256": hashlib.sha256(contents[f"runs/{RUN_ID}/dataset.json"]).hexdigest(),
            "files": {name: {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw),
                             "mode": _mode(name)} for name, raw in sorted(contents.items())},
            "implementation_sha256": dataset["implementation_sha256"],
            "dependency_pins": dataset["dependency_pins"],
            "scope": "public X only; no private decoding, B, grading, scoring, or provider action"}


def _freeze_read(raw, expected):
    if hashlib.sha256(raw).hexdigest() != digest(expected):
        raise ValueError("Independent release freeze SHA-256 mismatch")
    value = loads(raw)
    files = value.get("files") if isinstance(value, dict) else None
    if (not isinstance(value, dict) or value.get("schema") != RUN_ID + "-release-v1" or value.get("run_id") != RUN_ID
            or value.get("dataset_version") != DATASET_VERSION or value.get("split") != "replication"
            or not isinstance(files, dict) or set(files) != set(PAYLOAD)):
        raise ValueError("Freeze does not contain precisely the ten public payload members")
    digest(value.get("dataset_sha256"))
    total = 0
    for name, entry in files.items():
        relative(name)
        if (not isinstance(entry, dict) or set(entry) != {"sha256", "size", "mode"}
                or type(entry["size"]) is not int or not 0 <= entry["size"] <= MAX_MEMBER
                or entry["mode"] != _mode(name)):
            raise ValueError(f"Invalid frozen member: {name}")
        digest(entry["sha256"])
        total += entry["size"]
    if total > MAX_TOTAL:
        raise ValueError("Release exceeds total byte bound")
    return value


def _bundle(contents, freeze_raw):
    target = io.BytesIO()
    with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0, compresslevel=9) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, raw in sorted(dict(contents, **{FREEZE_PATH: freeze_raw}).items()):
                member = tarfile.TarInfo(name)
                member.size, member.mode, member.mtime = len(raw), _mode(name), 0
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                archive.addfile(member, io.BytesIO(raw))
    return target.getvalue()


def inspect_archive(archive_path, *, expected_archive, expected_release, expected_dataset):
    """Bound and authenticate all members before creating any destination."""
    archive_raw = read(archive_path, MAX_ARCHIVE)
    if hashlib.sha256(archive_raw).hexdigest() != digest(expected_archive):
        raise ValueError("Independent archive SHA-256 mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(archive_raw), mode="rb") as compressed:
        expanded = compressed.read(MAX_TOTAL + 1024 * 1024 + 1)
    if len(expanded) > MAX_TOTAL + 1024 * 1024:
        raise ValueError("Archive decompression exceeds independent bound")
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(expanded), mode="r:") as archive:
        for member in archive:
            relative(member.name)
            if (member.name in contents or member.name not in set(PAYLOAD) | {FREEZE_PATH}
                    or member.type != tarfile.REGTYPE or member.linkname or member.pax_headers
                    or member.issparse() or not 0 <= member.size <= MAX_MEMBER
                    or member.mode != _mode(member.name) or member.uid or member.gid
                    or member.uname or member.gname or member.mtime):
                raise ValueError(f"Unapproved archive member/type/metadata: {member.name}")
            with archive.extractfile(member) as stream:
                contents[member.name] = stream.read()
    if set(contents) != set(PAYLOAD) | {FREEZE_PATH}:
        raise ValueError("Archive must contain ten payload members and one freeze control")
    freeze_raw = contents.pop(FREEZE_PATH)
    freeze = _freeze_read(freeze_raw, expected_release)
    for name, raw in contents.items():
        entry = freeze["files"][name]
        if len(raw) != entry["size"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Archive member size/SHA-256 mismatch: {name}")
    dataset = _dataset(contents[f"runs/{RUN_ID}/dataset.json"], expected_dataset)
    if freeze != _freeze(contents, dataset):
        raise ValueError("Release freeze differs from authenticated dataset/payload")
    if _bundle(contents, freeze_raw) != archive_raw:
        raise ValueError("Archive is not the deterministic canonical bundle")
    return freeze, contents, freeze_raw, dataset


def verify_installed(root, *, expected_release, expected_dataset, runtime=False):
    root = safe(root)
    freeze_raw = read(root / FREEZE_PATH)
    freeze = _freeze_read(freeze_raw, expected_release)
    contents, dataset = _payload(root)
    _dataset(contents[f"runs/{RUN_ID}/dataset.json"], expected_dataset)
    if freeze != _freeze(contents, dataset):
        raise ValueError("Installed release differs from its controller freeze")
    verify_dependencies(root, dataset, runtime=runtime)
    return freeze


def prepare(root):
    root = safe(root)
    target = root / RUN_ID
    # Both controls are create-only. Partial or existing publication is spent.
    for name in ("freeze.json", "handoff.tar.gz"):
        if (target / name).exists() or (target / name).is_symlink():
            raise FileExistsError(f"Release already published or partial; never overwrite: {target / name}")
    run = safe(root / "runs" / RUN_ID)
    if {p.name for p in run.iterdir()} != set(PUBLIC_FILES):
        raise ValueError("Release preparation requires precisely the three pristine public run files")
    contents, dataset = _payload(root)
    verify_dependencies(root, dataset)
    freeze_raw = json_bytes(_freeze(contents, dataset))
    bundle = _bundle(contents, freeze_raw)
    create(target / "freeze.json", freeze_raw, 0o644)
    create(target / "handoff.tar.gz", bundle, 0o644)
    return {"release_sha256": hashlib.sha256(freeze_raw).hexdigest(),
            "archive_sha256": hashlib.sha256(bundle).hexdigest(),
            "dataset_sha256": hashlib.sha256(contents[f"runs/{RUN_ID}/dataset.json"]).hexdigest(),
            "release_py_sha256": hashlib.sha256(contents[f"{RUN_ID}/release.py"]).hexdigest(),
            "payload_members": 10, "archive_members": 11}


def install(root, archive_path, *, expected_archive, expected_release, expected_dataset):
    root = safe(root)
    if not root.is_dir() or not safe(root / "runs").is_dir():
        raise ValueError("Install only into the already provisioned original EXP with existing runs/")
    freeze, contents, freeze_raw, dataset = inspect_archive(
        archive_path, expected_archive=expected_archive, expected_release=expected_release,
        expected_dataset=expected_dataset)
    verify_dependencies(root, dataset, runtime=True)
    stage, run = root / RUN_ID, root / "runs" / RUN_ID
    for path in (stage, run):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Fresh install refuses any existing destination: {path}")
    # Never extractall; no archive paths are used until the full whitelist is checked.
    # A partial installation remains evidence and cannot be retried or repaired here.
    stage.mkdir(mode=0o700)
    sync(root)
    run.mkdir(mode=0o700)
    sync(root / "runs")
    for name, raw in sorted(contents.items()):
        create(root / name, raw, _mode(name))
    create(root / FREEZE_PATH, freeze_raw, 0o644)
    verify_installed(root, expected_release=expected_release, expected_dataset=expected_dataset, runtime=True)
    return {"installed": True, "root": str(root), "payload_members": 10, "archive_members": 11,
            "paid_execution": False}


def verify(root, *, expected_release, expected_archive, expected_dataset):
    freeze = verify_installed(root, expected_release=expected_release, expected_dataset=expected_dataset)
    inspect_archive(root / RUN_ID / "handoff.tar.gz", expected_archive=expected_archive,
                    expected_release=expected_release, expected_dataset=expected_dataset)
    return {"verified": True, "release_sha256": expected_release, "archive_sha256": expected_archive,
            "dataset_sha256": freeze["dataset_sha256"], "payload_members": 10, "archive_members": 11,
            "paid_execution": False}


def verify_export(root, export_root, *, expected_release, expected_dataset):
    """Verify only the five permitted outputs plus three minimal OPS controls."""
    freeze = verify_installed(root, expected_release=expected_release, expected_dataset=expected_dataset,
                              runtime=True)
    export_root = safe(export_root)
    expected_files = ({f"runs/{RUN_ID}/{name}" for name in PUBLIC_FILES + OUTPUT_FILES}
                      | {f"ops/{RUN_ID}/{name}" for name in CONTROL_FILES})
    allowed_dirs = {"runs", f"runs/{RUN_ID}", "ops", f"ops/{RUN_ID}"}
    actual_files = set()
    for path in export_root.rglob("*"):
        name = path.relative_to(export_root).as_posix()
        safe(path)
        if path.is_dir():
            if name not in allowed_dirs:
                raise ValueError(f"Unexpected export directory: {name}")
        else:
            regular(path)
            actual_files.add(name)
    if actual_files != expected_files:
        raise ValueError("Export must contain precisely eight run files and three minimal OPS controls")
    run = export_root / "runs" / RUN_ID
    operation = export_root / "ops" / RUN_ID
    dataset = _dataset(read(run / "dataset.json"), expected_dataset)
    for name in PUBLIC_FILES:
        if sha(run / name) != freeze["files"][f"runs/{RUN_ID}/{name}"]["sha256"]:
            raise ValueError(f"Export changed an authenticated public input: {name}")
    controls = {name: loads(read(operation / name)) for name in CONTROL_FILES}
    if any(not isinstance(value, dict) for value in controls.values()):
        raise ValueError("Exported OPS controls must be JSON objects")
    reservation, status, allowlist = (controls[name] for name in CONTROL_FILES)
    token = reservation.get("token")
    if not isinstance(token, str) or re.fullmatch(r"[0-9a-f]{32}", token) is None:
        raise ValueError("Invalid exported one-shot reservation token")
    for control in controls.values():
        if (control.get("run_id") != RUN_ID
                or control.get("release_sha256") != expected_release
                or control.get("dataset_sha256") != expected_dataset or control.get("token") != token):
            raise ValueError("Exported OPS identity/token mismatch")
    if (reservation.get("whole_job_seconds") != 2700 or status.get("status") != "verified"
            or type(status.get("exit_code")) is not int or status.get("exit_code") != 0
            or status.get("paid_continuation") is not False
            or allowlist.get("status") != "verified" or allowlist.get("paid_continuation") is not False):
        raise ValueError("Export requires successful bounded terminal status; never retry a failure")
    expected_entries = [{"path": f"runs/{RUN_ID}/{name}", "sha256": sha(run / name)}
                        for name in OUTPUT_FILES]
    if allowlist.get("schema") != RUN_ID + "-export-v1" or allowlist.get("files") != expected_entries:
        raise ValueError("Export allowlist must bind exactly the five permitted output bytes")
    receipt = loads(read(run / "receipt.json"))
    expected_binding = {"run_id": RUN_ID, "dataset_version": DATASET_VERSION, "split": "replication",
                        "dataset_sha256": expected_dataset, "protocol_sha256": dataset["protocol_sha256"]}
    if (not isinstance(receipt, dict) or receipt.get("schema_version") != "replication-final-code-x-receipt-v1"
            or receipt.get("status") != "complete" or receipt.get("n_problems") != 59
            or receipt.get("n_complete") != 59 or receipt.get("problem_ids") != dataset["problem_ids"]
            or receipt.get("binding") != expected_binding
            or receipt.get("artifacts_sha256") != {name: sha(run / name)
                                                  for name in PUBLIC_FILES + OUTPUT_FILES[:-1]}):
        raise ValueError("Completion receipt does not bind all 59 problems and seven portable artifacts")
    return {"export_verified": True, "receipt_sha256": sha(run / "receipt.json"),
            "scientific_verification_required": "checkpoint_x.py --verify-complete on this exported run",
            "paid_execution": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "verify", "verify-installed", "install", "verify-export"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--export-root", type=Path)
    parser.add_argument("--expect-release-sha256")
    parser.add_argument("--expect-archive-sha256")
    parser.add_argument("--expect-sha256", help="controller-held dataset.json digest")
    args = parser.parse_args(argv)
    if not args.prepare and (not args.expect_release_sha256 or not args.expect_sha256):
        parser.error("Verification/install requires independent release and dataset SHA-256 pins")
    if (args.verify or args.install) and not args.expect_archive_sha256:
        parser.error("Archive verification/install requires an independent archive SHA-256 pin")
    if args.install and args.archive is None:
        parser.error("--install requires --archive")
    if args.verify_export and args.export_root is None:
        parser.error("--verify-export requires --export-root")
    try:
        if args.prepare:
            result = prepare(args.root)
        elif args.verify:
            result = verify(args.root, expected_release=args.expect_release_sha256,
                            expected_archive=args.expect_archive_sha256, expected_dataset=args.expect_sha256)
        elif args.install:
            result = install(args.root, args.archive, expected_release=args.expect_release_sha256,
                             expected_archive=args.expect_archive_sha256, expected_dataset=args.expect_sha256)
        elif args.verify_export:
            result = verify_export(args.root, args.export_root, expected_release=args.expect_release_sha256,
                                   expected_dataset=args.expect_sha256)
        else:
            freeze = verify_installed(args.root, expected_release=args.expect_release_sha256,
                                      expected_dataset=args.expect_sha256, runtime=True)
            result = {"verified": True, "dataset_sha256": freeze["dataset_sha256"], "paid_execution": False}
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, importlib.metadata.PackageNotFoundError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
