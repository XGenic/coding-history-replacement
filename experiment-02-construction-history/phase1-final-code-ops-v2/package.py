#!/usr/bin/env python3
"""Create or authenticate the offline OPS2 handoff; never execute its science."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile


OPERATION_ID = "phase1-final-code-ops-v2"
SCIENCE_ID = "phase1-final-code-v1"
SCIENCE_FREEZE_SHA256 = "1e9cd61808e1d1891d18547d5607cc9738d17cd2df371e1dd5d3be9b947c0e64"
SCIENCE_ARCHIVE_SHA256 = "5fc5e322f9a54061d00633569d77001a18f4828bd4909ed891e4df03bb7329e4"
OPS_MEMBERS = (
    "HANDOFF.md",
    "launch.py",
    "package.py",
    "tests/test_launch_contract.py",
    "tests/test_package.py",
    "tests/test_real_tmux.py",
)
SCIENCE_MEMBER_COUNT = 81
ARCHIVE_MEMBER_COUNT = SCIENCE_MEMBER_COUNT + len(OPS_MEMBERS) + 1
_HEX = re.compile(r"[0-9a-f]{64}\Z")


def _path(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        raise ValueError(f"Unsafe member path: {name!r}")
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or str(path) != name or any(p in (".", "..") for p in path.parts):
        raise ValueError(f"Unsafe member path: {name!r}")
    return name


def _regular(root: Path, name: str) -> Path:
    path = root
    parts = PurePosixPath(_path(name)).parts
    for index, part in enumerate(parts):
        path = path / part
        mode = path.lstat().st_mode
        expected = stat.S_ISREG if index == len(parts) - 1 else stat.S_ISDIR
        if not expected(mode):
            raise ValueError(f"Expected a real {'file' if index == len(parts) - 1 else 'directory'}: {path}")
    return path


def _hash_stream(stream) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return _hash_stream(stream)


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(raw: bytes) -> dict:
    value = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _hash_map(value) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("Expected a member hash map")
    for name, digest in value.items():
        _path(name)
        if not isinstance(digest, str) or not _HEX.fullmatch(digest):
            raise ValueError(f"Invalid SHA-256 for {name}")
    return value


def _science_hashes(raw: bytes) -> dict[str, str]:
    if hashlib.sha256(raw).hexdigest() != SCIENCE_FREEZE_SHA256:
        raise ValueError("Pinned science freeze SHA-256 mismatch")
    freeze = _json(raw)
    if freeze.get("schema") != "phase1-final-code-v1-freeze" or freeze.get("run_id") != SCIENCE_ID:
        raise ValueError("Wrong science freeze identity")
    expected = dict(_hash_map(freeze.get("dependencies_sha256")))
    for name, digest in _hash_map(freeze.get("members_sha256")).items():
        name = f"{SCIENCE_ID}/{name}"
        if name in expected:
            raise ValueError(f"Overlapping frozen science member: {name}")
        expected[name] = digest
    freeze_name = f"{SCIENCE_ID}/freeze.json"
    if freeze_name in expected:
        raise ValueError("Science freeze must not recursively freeze itself")
    expected[freeze_name] = SCIENCE_FREEZE_SHA256
    if len(expected) != SCIENCE_MEMBER_COUNT:
        raise ValueError("Science freeze must identify exactly 81 files")
    return expected


def _tar_members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    result = {}
    for member in archive.getmembers():
        name = _path(member.name)
        if not member.isfile() or member.issparse() or member.linkname:
            raise ValueError(f"Non-regular archive member: {name}")
        if name in result:
            raise ValueError(f"Duplicate archive member: {name}")
        result[name] = member
    return result


def _tar_bytes(archive: tarfile.TarFile, members: dict, name: str) -> bytes:
    if name not in members:
        raise ValueError(f"Missing archive member: {name}")
    with archive.extractfile(members[name]) as stream:
        return stream.read()


def _verify_tar_hashes(archive: tarfile.TarFile, members: dict, hashes: dict) -> None:
    for name, digest in hashes.items():
        if name not in members:
            raise ValueError(f"Missing archive member: {name}")
        with archive.extractfile(members[name]) as stream:
            if _hash_stream(stream) != digest:
                raise ValueError(f"Archive member SHA-256 mismatch: {name}")


@contextmanager
def _original_archive(root: Path):
    # Only the pinned package and freeze are read from prior work. Mutable live
    # science inputs, old operations and previous results are never consulted.
    freeze_raw = _regular(root, f"{SCIENCE_ID}/freeze.json").read_bytes()
    expected = _science_hashes(freeze_raw)
    path = _regular(root, f"{SCIENCE_ID}/handoff.tar.gz")
    with path.open("rb") as source:
        if _hash_stream(source) != SCIENCE_ARCHIVE_SHA256:
            raise ValueError("Pinned original science archive SHA-256 mismatch")
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r:gz") as archive:
            members = _tar_members(archive)
            if set(members) != set(expected) or len(members) != SCIENCE_MEMBER_COUNT:
                raise ValueError("Original science archive must contain exactly the 81 frozen files")
            if _tar_bytes(archive, members, f"{SCIENCE_ID}/freeze.json") != freeze_raw:
                raise ValueError("Archived and original pinned science freezes differ")
            _verify_tar_hashes(archive, members, expected)
            yield archive, members


def _ops_inputs(root: Path) -> dict[str, bytes]:
    stage = _regular_directory(root / OPERATION_ID)
    allowed = set(OPS_MEMBERS) | {"freeze.json", "handoff.tar.gz"}
    seen = set()
    for directory, directories, files in os.walk(stage, followlinks=False):
        for name in directories:
            path = Path(directory) / name
            if path.is_symlink() or path.relative_to(stage).as_posix() != "tests":
                raise ValueError(f"Unexpected operational directory: {path}")
        for name in files:
            path = Path(directory) / name
            relative = path.relative_to(stage).as_posix()
            if relative not in allowed:
                raise ValueError(f"Unexpected operational file: {relative}")
            _regular(stage, relative)
            seen.add(relative)
    if not set(OPS_MEMBERS).issubset(seen):
        raise ValueError(f"Missing operational sources: {sorted(set(OPS_MEMBERS) - seen)}")
    return {name: _regular(stage, name).read_bytes() for name in OPS_MEMBERS}


def _regular_directory(path: Path) -> Path:
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f"Expected a real directory: {path}")
    return path


def _make_freeze(ops: dict[str, bytes]) -> dict:
    return {
        "schema": "phase1-final-code-ops-v2-freeze",
        "operation_id": OPERATION_ID,
        "science_id": SCIENCE_ID,
        "science_freeze_sha256": SCIENCE_FREEZE_SHA256,
        "science_archive_sha256": SCIENCE_ARCHIVE_SHA256,
        "members_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in ops.items()},
    }


def _release(root: Path, ops: dict[str, bytes]) -> tuple[dict, bytes]:
    raw = _regular(root, f"{OPERATION_ID}/freeze.json").read_bytes()
    freeze = _json(raw)
    if raw != _json_bytes(_make_freeze(ops)):
        raise ValueError("Operational freeze differs from pinned lineage or current source bytes")
    return freeze, raw


class _HashWriter:
    def __init__(self, target=None):
        self.target = target
        self.digest = hashlib.sha256()

    def write(self, data):
        if self.target is not None and self.target.write(data) != len(data):
            raise OSError("Short archive write")
        self.digest.update(data)
        return len(data)

    def flush(self):
        if self.target is not None:
            self.target.flush()


def _write_bundle(science: tarfile.TarFile, members: dict, ops: dict[str, bytes], freeze_raw: bytes, target) -> str:
    additions = {f"{OPERATION_ID}/{name}": raw for name, raw in ops.items()}
    additions[f"{OPERATION_ID}/freeze.json"] = freeze_raw
    writer = _HashWriter(target)
    with gzip.GzipFile(filename="", mode="wb", fileobj=writer, compresslevel=9, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as output:
            for name in sorted(set(members) | set(additions)):
                info = tarfile.TarInfo(name)
                info.mode = 0o755 if name == f"{SCIENCE_ID}/launch.sh" else 0o644
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                if name in additions:
                    info.size = len(additions[name])
                    with io.BytesIO(additions[name]) as stream:
                        output.addfile(info, stream)
                else:
                    info.size = members[name].size
                    with science.extractfile(members[name]) as stream:
                        output.addfile(info, stream)
    return writer.digest.hexdigest()


def _report(freeze_raw: bytes, handoff_sha256: str) -> dict:
    return {
        "operation_id": OPERATION_ID,
        "science_id": SCIENCE_ID,
        "release_sha256": hashlib.sha256(freeze_raw).hexdigest(),
        "science_freeze_sha256": SCIENCE_FREEZE_SHA256,
        "science_archive_sha256": SCIENCE_ARCHIVE_SHA256,
        "handoff_sha256": handoff_sha256,
        "science_members": SCIENCE_MEMBER_COUNT,
        "archive_members": ARCHIVE_MEMBER_COUNT,
    }


def verify_package(root: Path) -> dict:
    """Authenticate local ops sources and the exact deterministic 88-file bundle."""
    root = Path(root)
    ops = _ops_inputs(root)
    freeze, freeze_raw = _release(root, ops)
    path = _regular(root, f"{OPERATION_ID}/handoff.tar.gz")
    with path.open("rb") as source:
        actual_digest = _hash_stream(source)
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r:gz") as archive:
            members = _tar_members(archive)
            science_raw = _tar_bytes(archive, members, f"{SCIENCE_ID}/freeze.json")
            science_hashes = _science_hashes(science_raw)
            hashes = dict(science_hashes)
            hashes.update({f"{OPERATION_ID}/{name}": digest for name, digest in freeze["members_sha256"].items()})
            hashes[f"{OPERATION_ID}/freeze.json"] = hashlib.sha256(freeze_raw).hexdigest()
            if set(members) != set(hashes) or len(members) != ARCHIVE_MEMBER_COUNT:
                raise ValueError("Handoff must contain exactly 81 science files and 7 operational files")
            _verify_tar_hashes(archive, members, hashes)
            science_members = {name: members[name] for name in science_hashes}
            if actual_digest != _write_bundle(archive, science_members, ops, freeze_raw, None):
                raise ValueError("Handoff differs from the deterministic archive bytes")
    return _report(freeze_raw, actual_digest)


def verify_release(root: Path, expect_release_sha256: str | None = None) -> dict:
    """Verify an extracted release without the original or combined archive."""
    root = Path(root)
    ops = _ops_inputs(root)
    freeze, raw = _release(root, ops)
    if expect_release_sha256 is not None:
        if not _HEX.fullmatch(expect_release_sha256) or hashlib.sha256(raw).hexdigest() != expect_release_sha256:
            raise ValueError("Expected release SHA-256 mismatch")
    science_raw = _regular(root, f"{SCIENCE_ID}/freeze.json").read_bytes()
    for name, digest in _science_hashes(science_raw).items():
        if _hash_file(_regular(root, name)) != digest:
            raise ValueError(f"Extracted science member SHA-256 mismatch: {name}")
    return freeze


def _create(path: Path, raw: bytes) -> None:
    with path.open("xb") as output:
        output.write(raw)
        output.flush()
        os.fsync(output.fileno())


def prepare(root: Path) -> dict:
    """Seal once. Existing complete releases are verified, never rewritten."""
    root = Path(root)
    ops = _ops_inputs(root)
    stage = root / OPERATION_ID
    freeze_path = stage / "freeze.json"
    archive_path = stage / "handoff.tar.gz"
    have_freeze = os.path.lexists(freeze_path)
    have_archive = os.path.lexists(archive_path)
    if have_freeze != have_archive:
        raise ValueError("Partial release exists; refusing to overwrite or complete it")
    freeze_raw = _json_bytes(_make_freeze(ops))
    with _original_archive(root) as (science, members):
        if have_freeze:
            return verify_package(root)
        # Exclusive creation deliberately leaves any interrupted/partial release
        # sealed against a later automatic repair or replacement.
        _create(freeze_path, freeze_raw)
        with archive_path.open("xb") as output:
            digest = _write_bundle(science, members, ops, freeze_raw, output)
            output.flush()
            os.fsync(output.fileno())
    return _report(freeze_raw, digest)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true", help="create freeze and deterministic archive once")
    action.add_argument("--verify", action="store_true", help="verify existing freeze, sources and deterministic archive")
    args = parser.parse_args(argv)
    if not (args.prepare or args.verify):
        parser.print_help()
        return 0
    root = Path(__file__).resolve().parents[1]
    try:
        result = prepare(root) if args.prepare else verify_package(root)
    except (OSError, ValueError, tarfile.TarError, EOFError) as exc:
        parser.exit(1, f"Release refused: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
