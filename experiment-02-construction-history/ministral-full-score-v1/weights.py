"""Offline checkpoint provenance, metadata checks and lifetime-bound raw-byte authentication.

The pinned controller tree is cached metadata, not a fresh or signed Hub proof.
Only streaming the complete shard and comparing its Git-LFS OID authenticates
weight content. Xet identifiers and cache filenames are never content checksums.
This module does not import torch or deserialize a checkpoint.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Iterator

MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "f6fae9795746f63c9be8344932f01275f3c63734"
TREE_SHA256 = "18b3acaad7413d747645d83d87238d43847c23f9d85cfb241d705eae492dd27d"
REPO_NAME = "models--" + MODEL_ID.replace("/", "--")
SHARD_NAMES = tuple(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5))
TOKENIZER_NAMES = frozenset({
    "SYSTEM_PROMPT.txt", "chat_template.jinja", "generation_config.json",
    "processor_config.json", "special_tokens_map.json", "tekken.json",
    "tokenizer.json", "tokenizer_config.json",
})
METADATA_NAMES = TOKENIZER_NAMES | {"config.json", "model.safetensors.index.json"}
FILE_NAMES = METADATA_NAMES | set(SHARD_NAMES)
MODEL = {"hf_id": MODEL_ID, "revision": REVISION}
_STAT_KEYS = ("device", "inode", "mode", "links", "size", "mtime_ns", "ctime_ns")
_NOFOLLOW = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW


def _json(raw: bytes) -> Any:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Non-finite JSON: {value}")))


def _hex(value: Any, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None


def _positive(value: Any) -> bool:
    return type(value) is int and value > 0


def _provenance() -> dict:
    return {
        "kind": "controller-cached-huggingface-tree",
        "tree_sha256": TREE_SHA256,
        "tree_relative_path": f"{REPO_NAME}/trees/{REVISION}.json",
        "fresh_remote_proof": False,
        "signed_proof": False,
        "content_checksum": "git-lfs-oid-sha256",
        "xet_and_cache_names_are_content_checksums": False,
        "lfs_pointer_git_blob_sha1_checked": True,
    }


def _pointer_git_sha1(oid: str, size: int) -> str:
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n".encode("ascii")
    return hashlib.sha1(f"blob {len(pointer)}\0".encode("ascii") + pointer).hexdigest()


def _cache_dir() -> Path:
    xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.environ.get("HF_HOME", xdg / "huggingface"))
    return Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub"))).expanduser().resolve(strict=True)


def snapshot_dir() -> Path:
    """Return the exact local revision; never resolve refs or download anything."""
    return _cache_dir() / REPO_NAME / "snapshots" / REVISION


def _manifest_from_tree(raw: bytes) -> dict:
    if hashlib.sha256(raw).hexdigest() != TREE_SHA256:
        raise ValueError("Cached repository tree SHA256 mismatch")
    tree = _json(raw)
    if not isinstance(tree, dict) or set(tree) != {"format_version", "files"} or tree["format_version"] != 1:
        raise ValueError("Unsupported cached repository tree")
    entries = tree["files"]
    if not isinstance(entries, dict) or not FILE_NAMES <= entries.keys():
        raise ValueError("Cached tree lacks required checkpoint files")
    files = {}
    for name in sorted(FILE_NAMES):
        source = entries[name]
        if not isinstance(source, dict) or not _positive(source.get("size")) or not _hex(source.get("blob_id"), 40):
            raise ValueError(f"Invalid tree file entry: {name}")
        entry = {"size": source["size"], "git_blob_sha1": source["blob_id"]}
        if "lfs_sha256" in source:
            if (not _hex(source["lfs_sha256"], 64) or source.get("lfs_size") != source["size"]
                    or _pointer_git_sha1(source["lfs_sha256"], source["size"]) != source["blob_id"]):
                raise ValueError(f"Standard Git-LFS pointer blob mismatch: {name}")
            entry["lfs_sha256"] = source["lfs_sha256"]
            if "xet_hash" in source:
                if not _hex(source["xet_hash"], 64):
                    raise ValueError(f"Invalid Xet identifier: {name}")
                entry["xet_hash"] = source["xet_hash"]
        elif name in SHARD_NAMES or "xet_hash" in source or "lfs_size" in source:
            raise ValueError(f"Missing genuine Git-LFS content OID: {name}")
        files[name] = entry
    manifest = {"schema": "ministral-calibration-v1-weights-v1", "model": dict(MODEL),
                "provenance": _provenance(), "shard_names": list(SHARD_NAMES), "files": files}
    _validate_manifest(manifest)
    return manifest


def build_manifest() -> dict:
    """Controller-only: read authenticated cached tree metadata, never weight bytes."""
    cache = _cache_dir()
    path = cache / REPO_NAME / "trees" / f"{REVISION}.json"
    # The complete byte pin is the evidence boundary, independent of cache names.
    return _manifest_from_tree(path.read_bytes())


def _validate_manifest(manifest: dict) -> None:
    if (not isinstance(manifest, dict)
            or set(manifest) != {"schema", "model", "provenance", "shard_names", "files"}
            or manifest["schema"] != "ministral-calibration-v1-weights-v1"
            or manifest["model"] != MODEL or manifest["provenance"] != _provenance()
            or manifest["shard_names"] != list(SHARD_NAMES)
            or not isinstance(manifest["files"], dict) or set(manifest["files"]) != FILE_NAMES):
        raise ValueError("Wrong pinned weight manifest or inventory")
    for name, entry in manifest["files"].items():
        if (not isinstance(entry, dict) or not {"size", "git_blob_sha1"} <= entry.keys()
                or set(entry) - {"size", "git_blob_sha1", "lfs_sha256", "xet_hash"}
                or not _positive(entry["size"]) or not _hex(entry["git_blob_sha1"], 40)):
            raise ValueError(f"Invalid manifest file: {name}")
        if "lfs_sha256" in entry:
            if (not _hex(entry["lfs_sha256"], 64)
                    or _pointer_git_sha1(entry["lfs_sha256"], entry["size"]) != entry["git_blob_sha1"]):
                raise ValueError(f"Invalid Git-LFS pointer evidence: {name}")
        elif name in SHARD_NAMES or "xet_hash" in entry:
            raise ValueError(f"Missing Git-LFS OID: {name}")
        if "xet_hash" in entry and not _hex(entry["xet_hash"], 64):
            raise ValueError(f"Invalid Xet metadata: {name}")


def _policy_pins(manifest: dict, policy: dict) -> dict[str, str]:
    _validate_manifest(manifest)
    if not isinstance(policy, dict) or not isinstance(policy.get("model"), dict):
        raise ValueError("Missing authenticated runtime policy")
    model = policy["model"]
    if {key: model.get(key) for key in MODEL} != MODEL:
        raise ValueError("Runtime policy model/revision mismatch")
    tokenizer = policy.get("tokenizer", {}).get("files")
    if not isinstance(tokenizer, dict) or set(tokenizer) != TOKENIZER_NAMES:
        raise ValueError("Runtime policy tokenizer inventory mismatch")
    pins = dict(tokenizer)
    pins.update({"config.json": model.get("config_sha256"),
                 "model.safetensors.index.json": model.get("index_sha256")})
    if any(not _hex(value, 64) for value in pins.values()):
        raise ValueError("Invalid runtime policy metadata checksum")
    shards = policy.get("checkpoint", {}).get("shards")
    if not isinstance(shards, dict) or set(shards) != set(SHARD_NAMES):
        raise ValueError("Runtime policy shard inventory mismatch")
    for name in SHARD_NAMES:
        if (not isinstance(shards[name], dict)
                or shards[name].get("local_size_bytes") != manifest["files"][name]["size"]):
            raise ValueError(f"Tree and parent original shard size disagree: {name}")
    for name, digest in pins.items():
        if "lfs_sha256" in manifest["files"][name] and manifest["files"][name]["lfs_sha256"] != digest:
            raise ValueError(f"Policy and tree metadata content OID disagree: {name}")
    return pins


def _fingerprint(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _Layout:
    """Directory-FD anchored access; cache directories below the approved root cannot be links."""
    def __init__(self):
        self.cache = _cache_dir()
        self.snapshot = self.cache / REPO_NAME / "snapshots" / REVISION
        self.directories: dict[tuple[str, ...], tuple[int, tuple[int, int, int]]] = {}
        try:
            self.directory(())
            self.directory((REPO_NAME, "snapshots", REVISION))
        except BaseException:
            self.close()
            raise

    def directory(self, parts: tuple[str, ...]) -> int:
        if parts in self.directories:
            return self.directories[parts][0]
        parent = self.directory(parts[:-1]) if parts else None
        fd = os.open(parts[-1] if parts else self.cache, _NOFOLLOW | os.O_DIRECTORY, dir_fd=parent)
        info = os.fstat(fd)
        self.directories[parts] = (fd, (info.st_dev, info.st_ino, info.st_mode))
        return fd

    def assert_unchanged(self) -> None:
        for parts, (_, expected) in self.directories.items():
            if parts:
                parent = self.directories[parts[:-1]][0]
                info = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
            else:
                info = self.cache.lstat()
            if (info.st_dev, info.st_ino, info.st_mode) != expected:
                raise ValueError("Checkpoint cache directory changed during verification")

    def open_file(self, name: str, entry: dict) -> _Opened:
        if name not in FILE_NAMES:
            raise ValueError("Unsafe checkpoint filename")
        nodes = []
        parent = self.directory((REPO_NAME, "snapshots", REVISION))
        leaf = name
        info = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
        if stat.S_ISLNK(info.st_mode):
            link = os.readlink(leaf, dir_fd=parent)
            if re.fullmatch(r"\.\./\.\./blobs/([0-9a-f]{40}|[0-9a-f]{64})", link) is None:
                raise ValueError(f"Unsafe snapshot cache link: {name}")
            nodes.append((parent, leaf, _fingerprint(info), link))
            parent = self.directory((REPO_NAME, "blobs"))
            leaf = link.rsplit("/", 1)[1]
            info = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                link = os.readlink(leaf, dir_fd=parent)
                xet = entry.get("xet_hash")
                if not _hex(xet, 64) or link != f"../../blobs/{xet[:2]}/{xet}":
                    raise ValueError(f"Unsafe shared Xet cache link: {name}")
                nodes.append((parent, leaf, _fingerprint(info), link))
                parent = self.directory(("blobs", xet[:2]))
                leaf = xet
                info = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink < 1
                or (name in SHARD_NAMES and info.st_nlink != 1)):
            raise ValueError(f"Checkpoint cache member is not a unique regular file: {name}")
        nodes.append((parent, leaf, _fingerprint(info), None))
        fd = os.open(leaf, _NOFOLLOW, dir_fd=parent)
        opened = _Opened(name, fd, nodes)
        try:
            opened.assert_unchanged()
            if os.fstat(fd).st_size != entry["size"]:
                raise ValueError(f"Checkpoint file size mismatch: {name}")
        except BaseException:
            os.close(fd)
            raise
        return opened

    def close(self) -> None:
        for fd, _ in reversed(list(self.directories.values())):
            os.close(fd)
        self.directories.clear()


class _Opened:
    def __init__(self, name: str, fd: int, nodes: list):
        self.name, self.fd, self.nodes = name, fd, nodes
        self.initial = nodes[-1][2]

    def assert_unchanged(self) -> None:
        if _fingerprint(os.fstat(self.fd)) != self.initial:
            raise ValueError(f"Checkpoint descriptor changed: {self.name}")
        for parent, leaf, expected, link in self.nodes:
            info = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
            if _fingerprint(info) != expected or (link is not None and os.readlink(leaf, dir_fd=parent) != link):
                raise ValueError(f"Checkpoint path changed: {self.name}")

    def stat_receipt(self) -> dict:
        return dict(zip(_STAT_KEYS, _fingerprint(os.fstat(self.fd))))


def _hash_file(opened: _Opened, entry: dict, *, capture: bool = False) -> tuple[str, bytes | None]:
    opened.assert_unchanged()
    sha256 = hashlib.sha256()
    git = hashlib.sha1(f"blob {entry['size']}\0".encode("ascii")) if "lfs_sha256" not in entry else None
    data = None
    if capture:
        if entry["size"] > 1024 * 1024:
            raise ValueError("Config/index JSON exceeds metadata bound")
        data = os.pread(opened.fd, entry["size"] + 1, 0)
        if len(data) != entry["size"]:
            raise ValueError(f"Metadata size changed: {opened.name}")
        sha256.update(data)
        if git is not None:
            git.update(data)
    else:
        buffer = bytearray(min(entry["size"], 1024 * 1024))
        view = memoryview(buffer)
        offset = 0
        while True:
            count = os.preadv(opened.fd, (view,), offset)
            if not count:
                break
            sha256.update(view[:count])
            if git is not None:
                git.update(view[:count])
            offset += count
            if offset > entry["size"]:
                raise ValueError(f"Checkpoint file grew: {opened.name}")
        if offset != entry["size"]:
            raise ValueError(f"Checkpoint byte count mismatch: {opened.name}")
    opened.assert_unchanged()
    digest = sha256.hexdigest()
    if "lfs_sha256" in entry:
        if digest != entry["lfs_sha256"]:
            raise ValueError(f"Whole-file Git-LFS SHA256 mismatch: {opened.name}")
    elif git.hexdigest() != entry["git_blob_sha1"]:
        raise ValueError(f"Metadata Git blob SHA1 mismatch: {opened.name}")
    return digest, data


def _check_index(index: Any, policy: dict) -> dict[str, str]:
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        raise ValueError("Malformed checkpoint index")
    expected = {}
    checkpoint = policy["checkpoint"]
    for group in ("text_mapping", "excluded_mapping"):
        rows = checkpoint.get(group)
        if not isinstance(rows, list):
            raise ValueError("Missing checkpoint mapping policy")
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get("serialized"), str)
                    or not row["serialized"] or row.get("shard") not in SHARD_NAMES
                    or row["serialized"] in expected):
                raise ValueError("Invalid/duplicate checkpoint key policy")
            expected[row["serialized"]] = row["shard"]
    if (index["weight_map"] != expected or set(expected.values()) != set(SHARD_NAMES)
            or checkpoint.get("indexed_tensor_count") != len(expected)):
        raise ValueError("Checkpoint index key/shard inventory mismatch")
    return expected


def _check_metadata(layout: _Layout, manifest: dict, policy: dict, held: list[_Opened]) -> dict:
    pins = _policy_pins(manifest, policy)
    files = {}
    index = None
    for name in sorted(METADATA_NAMES):
        opened = layout.open_file(name, manifest["files"][name])
        held.append(opened)
        digest, data = _hash_file(opened, manifest["files"][name], capture=name in {"config.json", "model.safetensors.index.json"})
        if digest != pins[name]:
            raise ValueError(f"Pinned runtime metadata SHA256 mismatch: {name}")
        if name == "config.json":
            if not isinstance(_json(data), dict):
                raise ValueError("Malformed checkpoint config")
        elif name == "model.safetensors.index.json":
            index = _json(data)
        files[name] = {"size": manifest["files"][name]["size"], "sha256": digest}
    result = {"schema": "ministral-calibration-v1-metadata-check-v1", "model": dict(MODEL),
              "snapshot": str(layout.snapshot), "files": files,
              "index_weight_map": _check_index(index, policy), "weight_content_verified": False}
    _assert_unique(held)
    return result


def _assert_unique(held: list[_Opened]) -> None:
    identities = [(item.initial[0], item.initial[1]) for item in held]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate/aliased checkpoint cache files")


def _assert_all(layout: _Layout, held: list[_Opened]) -> None:
    layout.assert_unchanged()
    for opened in held:
        opened.assert_unchanged()


def check_metadata(manifest: dict, policy: dict) -> dict:
    """Standalone --check: no tree, shard opens, runtime imports or network access."""
    _policy_pins(manifest, policy)
    layout = _Layout()
    held = []
    try:
        result = _check_metadata(layout, manifest, policy, held)
        _assert_all(layout, held)
        return result
    finally:
        for opened in held:
            os.close(opened.fd)
        layout.close()


@contextmanager
def verified_snapshot(manifest: dict, policy: dict) -> Iterator[tuple[Path, dict[str, Path], dict]]:
    """Authenticate all four complete raw shards before allowing any model load.

    Consumers must load only the supplied /proc/self/fd paths while this context
    is open, close the backend before exiting, and publish the mutable receipt
    only after successful exit. No shard is reopened by its cache pathname.
    """
    _policy_pins(manifest, policy)
    layout = _Layout()
    held = []
    receipt = {"schema": "ministral-calibration-v1-weight-receipt-v1", "model": dict(MODEL),
               "provenance": _provenance(), "snapshot": str(layout.snapshot),
               "metadata": {}, "shards": {}, "weight_content_verified": False,
               "complete": False}
    try:
        metadata = _check_metadata(layout, manifest, policy, held)
        receipt["metadata"] = metadata["files"]
        paths = {}
        for name in SHARD_NAMES:
            opened = layout.open_file(name, manifest["files"][name])
            held.append(opened)
            digest, _ = _hash_file(opened, manifest["files"][name])
            paths[name] = Path(f"/proc/self/fd/{opened.fd}")
            receipt["shards"][name] = {"size": manifest["files"][name]["size"],
                                        "sha256": digest, "bytes_verified": manifest["files"][name]["size"],
                                        "stat_before": opened.stat_receipt(), "stat_after": None}
        _assert_unique(held)
        _assert_all(layout, held)
        receipt["weight_content_verified"] = True
        try:
            yield layout.snapshot, paths, receipt
        finally:
            # A failure in the consumer does not waive cache lifetime checks.
            _assert_all(layout, held)
        for opened in held:
            if opened.name in receipt["shards"]:
                receipt["shards"][opened.name]["stat_after"] = opened.stat_receipt()
        receipt["complete"] = True
        try:
            validate_receipt(receipt, manifest, policy)
        except ValueError:
            receipt["complete"] = False
            raise
    finally:
        for opened in held:
            os.close(opened.fd)
        layout.close()


def validate_receipt(receipt: dict, manifest: dict, policy: dict) -> None:
    """Pure portable validation of a completed authentication record; no cache IO."""
    pins = _policy_pins(manifest, policy)
    if (not isinstance(receipt, dict)
            or set(receipt) != {"schema", "model", "provenance", "snapshot", "metadata", "shards",
                               "weight_content_verified", "complete"}
            or receipt["schema"] != "ministral-calibration-v1-weight-receipt-v1"
            or receipt["model"] != MODEL or receipt["provenance"] != _provenance()
            or receipt["complete"] is not True or receipt["weight_content_verified"] is not True
            or not isinstance(receipt["snapshot"], str) or not Path(receipt["snapshot"]).is_absolute()
            or not receipt["snapshot"].endswith(f"/{REPO_NAME}/snapshots/{REVISION}")
            or not isinstance(receipt["metadata"], dict) or set(receipt["metadata"]) != METADATA_NAMES
            or not isinstance(receipt["shards"], dict) or set(receipt["shards"]) != set(SHARD_NAMES)):
        raise ValueError("Invalid/incomplete whole-weight receipt")
    for name, digest in pins.items():
        if receipt["metadata"][name] != {"size": manifest["files"][name]["size"], "sha256": digest}:
            raise ValueError(f"Weight receipt metadata mismatch: {name}")
    identities = set()
    for name in SHARD_NAMES:
        entry = receipt["shards"][name]
        expected = manifest["files"][name]
        if (not isinstance(entry, dict)
                or set(entry) != {"size", "sha256", "bytes_verified", "stat_before", "stat_after"}
                or entry["size"] != expected["size"] or entry["bytes_verified"] != expected["size"]
                or type(entry["size"]) is not int or type(entry["bytes_verified"]) is not int
                or entry["sha256"] != expected["lfs_sha256"]
                or not isinstance(entry["stat_before"], dict) or set(entry["stat_before"]) != set(_STAT_KEYS)
                or entry["stat_before"] != entry["stat_after"]):
            raise ValueError(f"Weight receipt content/lifetime mismatch: {name}")
        before = entry["stat_before"]
        if (any(type(value) is not int or value < 0 for value in before.values())
                or not stat.S_ISREG(before["mode"]) or before["links"] != 1
                or before["size"] != expected["size"]):
            raise ValueError(f"Invalid weight receipt stat: {name}")
        identity = (before["device"], before["inode"])
        if identity in identities:
            raise ValueError("Duplicate weight receipt file identity")
        identities.add(identity)
