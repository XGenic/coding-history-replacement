#!/usr/bin/env python3
"""Create-only, CPU-only Granite publication and independently pinned installation.

  package.py --prepare --root EXP
  package.py --verify --stage RELEASE/stage --expect-stage-sha256 PIN
  package.py --rehearse --stage RELEASE/stage --expect-stage-sha256 PIN
  install.py --install stage.tar --output-dir NEW --expect-stage-sha256 PIN \
      --expect-archive-sha256 PIN --expect-installer-sha256 PIN

Retain all three printed SHA-256 pins independently of the copied release.
Compare install.py's SHA-256 before executing it. No action grants run authority.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tarfile
from types import ModuleType

RUN_ID = "granite-calibration-v1"
FREEZE_SCHEMA = "granite-calibration-freeze-v1"
MODEL_ID = "ibm-granite/granite-3.3-8b-instruct"
REVISION = "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
COUNT = 80
FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
SOURCE_FILES = ("package.py", "parser.py", "gate.py", "native.py", "job.py", "fetch_weights.py")
DOCUMENTS = ("PROTOCOL.md", "HANDOFF.md")
INPUT_FILES = ("input/plan.json", "input/prompts.jsonl")
MODEL_FILES = (".gitattributes", "README.md", "added_tokens.json", "config.json",
               "generation_config.json", "merges.txt", "model.safetensors.index.json",
               "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")
TREE_FILE = "model/upstream-tree.json"
SUPERVISOR_FILE = "dependencies/supervisor.py"
SUPERVISOR_SOURCE = "long-context-decision-runner-v1-release/stage/run.py"
SUPERVISOR_SHA256 = "9aeecaadfa6a4d147b05339a3aeca0ee46afc63afef9139d3915c27d6d02d963"
PARSER_SHA256 = "c76924167ae01c1401eabd842b70345419d1b05e900925562d02b6dbcd7c71b8"
PAYLOAD_FILES = frozenset((*SOURCE_FILES, *DOCUMENTS, *INPUT_FILES, "model-lock.json",
                           SUPERVISOR_FILE, TREE_FILE, *("model/" + name for name in MODEL_FILES)))
MAX_MEMBER = 64 * 1024 * 1024
MAX_TOTAL = 128 * 1024 * 1024
MAX_ARCHIVE = MAX_TOTAL + 1024 * 1024
MAX_FREEZE = 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("Independent lowercase SHA-256 pin required")
    return value


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def constant(value):
        raise ValueError("Nonfinite JSON constant: " + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink paths are forbidden")
    return path


def relative(name):
    if (not isinstance(name, str) or not name or "\\" in name or "\0" in name
            or PurePosixPath(name).is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Unsafe relative filename")
    return name


def read_bytes(path, maximum=MAX_MEMBER):
    fd = os.open(safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or not 0 <= before.st_size <= maximum):
            raise ValueError("Expected bounded, unlinked regular file")
        raw = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
        if (len(raw) != before.st_size
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("File changed while reading")
    return raw


def _hash_map(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("Public source and preparation artifact hash maps are required")
    for name, pin in value.items():
        relative(name)
        digest(pin)
    return value


def _model(contents):
    lock = loads(contents["model-lock.json"])
    if (lock.get("schema") != "granite-calibration-model-lock-v1"
            or lock.get("repo") != MODEL_ID or lock.get("revision") != REVISION
            or set(lock.get("metadata", {})) != set(MODEL_FILES)
            or set(lock.get("metadata_size", {})) != set(MODEL_FILES)):
        raise ValueError("Foreign or incomplete Granite metadata lock")
    total = 0
    for name in MODEL_FILES:
        raw = contents["model/" + name]
        if sha(raw) != digest(lock["metadata"][name]) or len(raw) != lock["metadata_size"][name]:
            raise ValueError("Locked public model metadata differs")
        total += len(raw)
    if (lock.get("metadata_bytes") != total or lock.get("tree", {}).get("path") != TREE_FILE
            or digest(lock["tree"]["sha256"]) != sha(contents[TREE_FILE])):
        raise ValueError("Locked upstream metadata inventory differs")
    config = loads(contents["model/config.json"])
    if type(config.get("vocab_size")) is not int or config["vocab_size"] <= 0:
        raise ValueError("Invalid native vocabulary size")
    return config["vocab_size"]


def _inputs(contents):
    plan = loads(contents["input/plan.json"])
    cells = plan.get("cells")
    if (plan.get("schema") != "granite-calibration-plan-v1"
            or plan.get("model_id") != MODEL_ID or plan.get("revision") != REVISION
            or not isinstance(cells, list)
            or len(cells) != COUNT):
        raise ValueError("Expected exactly 80 frozen Granite calibration cells")
    _hash_map(plan.get("public_source_sha256"))
    _hash_map(plan.get("prep_artifact_sha256"))
    raw = contents["input/prompts.jsonl"]
    if not raw.endswith(b"\n"):
        raise ValueError("Prompt JSONL must end with a newline")
    lines = raw.splitlines()
    if len(lines) != COUNT:
        raise ValueError("Missing or unexpected materialized prompt rows")
    vocab_size = _model(contents)
    rows, identities, all_ids = [], set(), []
    for cell, line in zip(cells, lines):
        row = loads(line)
        identity = tuple(cell[key] for key in FIELDS)
        if (any(not isinstance(value, str) or not value for value in identity)
                or identity in identities or tuple(row[key] for key in FIELDS) != identity
                or cell.get("evaluator") != "granite"):
            raise ValueError("Prompt identity or evaluator differs")
        identities.add(identity)
        text, ids = row["text"], row["token_ids"]
        if (not isinstance(text, str) or not text or not isinstance(ids, list) or not ids
                or any(type(item) is not int or not 0 <= item < vocab_size for item in ids)
                or type(cell.get("n_tokens")) is not int or cell["n_tokens"] != len(ids)
                or cell.get("prompt_sha256") != sha(text.encode("utf-8"))
                or cell.get("token_ids_sha256") != sha(compact(ids))):
            raise ValueError("Exact prompt text or native token ID commitment differs")
        rows.append(row)
        all_ids.append(ids)
    commitment = {"count": COUNT, "max_prompt_tokens": max(map(len, all_ids)),
                  "token_ids_sha256": sha(compact(all_ids))}
    return plan, rows, commitment


def _validate_contents(contents, expect_stage_sha256):
    pin = digest(expect_stage_sha256)
    if set(contents) != PAYLOAD_FILES | {"freeze.json"}:
        raise ValueError("Missing or unexpected frozen payload files")
    if any(not isinstance(raw, bytes) or len(raw) > MAX_MEMBER for raw in contents.values()):
        raise ValueError("Invalid payload byte bounds")
    if sum(map(len, contents.values())) > MAX_TOTAL or len(contents["freeze.json"]) > MAX_FREEZE:
        raise ValueError("Stage expanded byte bound exceeded")
    raw = contents["freeze.json"]
    if sha(raw) != pin:
        raise ValueError("Independent stage SHA-256 mismatch")
    freeze = loads(raw)
    expected_keys = {"schema", "model_id", "revision", "count", "no_authority", "files",
                     "public_source_sha256", "prep_artifact_sha256", "token_commitment"}
    if (set(freeze) != expected_keys or freeze.get("schema") != FREEZE_SCHEMA
            or freeze.get("model_id") != MODEL_ID or freeze.get("revision") != REVISION
            or type(freeze.get("count")) is not int or freeze["count"] != COUNT
            or freeze.get("no_authority") is not True or json_bytes(freeze) != raw
            or not isinstance(freeze.get("files"), dict) or set(freeze["files"]) != PAYLOAD_FILES):
        raise ValueError("Foreign or noncanonical Granite freeze")
    for name in PAYLOAD_FILES:
        if sha(contents[name]) != digest(freeze["files"][name]):
            raise ValueError("Frozen payload SHA-256 mismatch: " + name)
    if (sha(contents[SUPERVISOR_FILE]) != SUPERVISOR_SHA256
            or sha(contents["parser.py"]) != PARSER_SHA256):
        raise ValueError("Pinned shared source differs")
    plan, _, commitment = _inputs(contents)
    if (freeze["public_source_sha256"] != plan["public_source_sha256"]
            or freeze["prep_artifact_sha256"] != plan["prep_artifact_sha256"]
            or freeze["token_commitment"] != commitment):
        raise ValueError("Public provenance or token commitment differs from the frozen plan")
    return freeze


def _directories(names):
    return {str(parent) for name in names for parent in PurePosixPath(name).parents if str(parent) != "."}


def verify_bundle(stage, expect_stage_sha256):
    """Verify complete portable bytes without imports, network, weights or root data."""
    digest(expect_stage_sha256)
    stage = safe(stage)
    if not stage.is_dir():
        raise ValueError("Expected stage directory")
    expected = PAYLOAD_FILES | {"freeze.json"}
    directories = _directories(expected)
    contents, seen_dirs, total = {}, set(), 0
    for directory, children, files in os.walk(stage, followlinks=False):
        current = Path(directory)
        info = current.lstat()
        if (not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o755
                or info.st_mtime_ns != 0):
            raise ValueError("Noncanonical stage directory")
        for child in children:
            path = current / child
            name = path.relative_to(stage).as_posix()
            if path.is_symlink() or name not in directories:
                raise ValueError("Unexpected or linked stage directory")
            seen_dirs.add(name)
        for child in files:
            path = current / child
            name = path.relative_to(stage).as_posix()
            if name not in expected:
                raise ValueError("Unexpected stage file")
            info = path.lstat()
            if stat.S_IMODE(info.st_mode) != 0o644 or info.st_mtime_ns != 0:
                raise ValueError("Noncanonical stage file mode or timestamp")
            raw = read_bytes(path, MAX_FREEZE if name == "freeze.json" else MAX_MEMBER)
            total += len(raw)
            if total > MAX_TOTAL:
                raise ValueError("Stage expanded byte bound exceeded")
            contents[name] = raw
    if seen_dirs != directories:
        raise ValueError("Missing stage directory")
    return _validate_contents(contents, expect_stage_sha256)


def load_module(stage, name, freeze):
    """Execute only captured source bytes; never import a sibling or bytecode cache."""
    filename = relative(name + ".py")
    if filename not in (*SOURCE_FILES, SUPERVISOR_FILE):
        raise ValueError("Unapproved executable source")
    path = safe(stage) / filename
    raw = read_bytes(path)
    if sha(raw) != digest(freeze["files"][filename]):
        raise ValueError("Source authentication failed before execution")
    module_name = "_granite_calibration_" + name.replace("/", "_") + "_" + sha(raw)
    module = ModuleType(module_name)
    module.__file__, module.__package__ = str(path), ""
    sys.modules[module_name] = module
    try:
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def bootstrap(stage, pin):
    """Authenticate the complete stage before executing its captured package source.

    This helper must itself come from an independently trusted entrypoint.
    """
    freeze = verify_bundle(stage, pin)
    return load_module(stage, "package", freeze)


@contextmanager
def cpu_only():
    """Veto network, processes, torch and checkpoint access during native replay."""
    if any(value is not None and (name == "torch" or name.startswith("torch."))
           for name, value in sys.modules.items()):
        raise ValueError("CPU replay requires a clean process without torch")
    active = [True]
    def audit(event, args):
        if not active[0]:
            return
        if event.startswith("socket.") or event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.exec", "os.fork"):
            raise PermissionError("Offline replay forbids network and child processes")
        if event == "import" and args[0].split(".")[0] == "torch":
            raise PermissionError("CPU replay forbids torch")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.fsdecode(args[0]).lower()
            if name.endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")):
                raise PermissionError("CPU replay forbids model tensors")
    sys.addaudithook(audit)
    try:
        yield
    finally:
        active[0] = False


def rehearse(stage, expect_stage_sha256):
    """Replay every exact native token ID offline; no inference is performed."""
    freeze = verify_bundle(stage, expect_stage_sha256)
    stage = safe(stage)
    with cpu_only():
        native = load_module(stage, "native", freeze)
        tokenizer = native.tokenizer(stage)
        plan = loads(read_bytes(stage / "input/plan.json"))
        rows = read_bytes(stage / "input/prompts.jsonl").splitlines()
        all_ids = []
        for cell, line in zip(plan["cells"], rows):
            row = loads(line)
            ids = tokenizer.encode(row["text"], add_special_tokens=False)
            if (ids != row["token_ids"] or len(ids) != cell["n_tokens"]
                    or sha(compact(ids)) != cell["token_ids_sha256"]):
                raise ValueError("Real native tokenizer differs from the frozen exact IDs")
            all_ids.append(ids)
        commitment = {"count": len(all_ids), "max_prompt_tokens": max(map(len, all_ids)),
                      "token_ids_sha256": sha(compact(all_ids))}
        if commitment != freeze["token_commitment"]:
            raise ValueError("Native replay differs from the freeze")
    verify_bundle(stage, expect_stage_sha256)
    return {"verified": True, "stage_sha256": expect_stage_sha256, "count": COUNT,
            "native_token_ids_replayed": True, "inference_performed": False, "no_authority": True}


def bundle(contents):
    target = io.BytesIO()
    with tarfile.open(fileobj=target, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, raw in sorted(contents.items()):
            relative(name)
            member = tarfile.TarInfo("stage/" + name)
            member.size, member.mode, member.mtime = len(raw), 0o644, 0
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            archive.addfile(member, io.BytesIO(raw))
    raw = target.getvalue()
    if len(raw) > MAX_ARCHIVE:
        raise ValueError("Archive byte bound exceeded")
    return raw


def inspect_archive(archive_path, *, expect_stage_sha256, expect_archive_sha256):
    """Authenticate both independent pins and every member before any writes."""
    digest(expect_stage_sha256)
    raw = read_bytes(archive_path, MAX_ARCHIVE)
    if sha(raw) != digest(expect_archive_sha256):
        raise ValueError("Independent archive SHA-256 mismatch")
    contents, total = {}, 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for member in archive:
            relative(member.name)
            if not member.name.startswith("stage/"):
                raise ValueError("Foreign archive root")
            name = member.name[len("stage/"):]
            if (name not in PAYLOAD_FILES | {"freeze.json"} or name in contents
                    or member.type != tarfile.REGTYPE or member.linkname or member.pax_headers
                    or member.issparse() or not 0 <= member.size <= MAX_MEMBER
                    or member.mode != 0o644 or member.uid or member.gid
                    or member.uname or member.gname or member.mtime):
                raise ValueError("Unapproved archive member")
            total += member.size
            if total > MAX_TOTAL:
                raise ValueError("Archive expanded byte bound exceeded")
            with archive.extractfile(member) as stream:
                contents[name] = stream.read(member.size + 1)
            if len(contents[name]) != member.size:
                raise ValueError("Truncated archive member")
    freeze = _validate_contents(contents, expect_stage_sha256)
    if bundle(contents) != raw:
        raise ValueError("Archive is not the canonical deterministic transport")
    return freeze, contents


def _sync(path):
    fd = os.open(safe(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(target, contents, extras):
    """Create a new tree, rolling back only inodes this invocation created."""
    target = safe(target)
    if not target.parent.is_dir():
        raise ValueError("Output parent must already exist")
    created, directories = [], []
    try:
        target.mkdir(mode=0o755)
        directories.append((target, target.stat().st_ino))
        stage = target / "stage"
        stage.mkdir(mode=0o755)
        directories.append((stage, stage.stat().st_ino))
        entries = [(stage / name, raw) for name, raw in sorted(contents.items()) if name != "freeze.json"]
        entries += [(target / name, raw) for name, raw in sorted(extras.items())]
        entries.append((stage / "freeze.json", contents["freeze.json"]))
        for path, raw in entries:
            missing, directory = [], path.parent
            while directory != target and not directory.exists():
                missing.append(directory)
                directory = directory.parent
            for directory in reversed(missing):
                directory.mkdir(mode=0o755)
                directories.append((directory, directory.stat().st_ino))
            fd = os.open(safe(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
            created.append((path, os.fstat(fd).st_ino))
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fchmod(stream.fileno(), 0o644)
                os.utime(stream.fileno(), ns=(0, 0))
                os.fsync(stream.fileno())
        for directory, _ in reversed(directories):
            os.chmod(directory, 0o755)
            os.utime(directory, ns=(0, 0))
            _sync(directory)
        _sync(target.parent)
    except BaseException:
        for path, inode in reversed(created):
            if not path.is_symlink() and path.exists() and path.stat().st_ino == inode:
                path.unlink()
        for directory, inode in reversed(directories):
            try:
                if not directory.is_symlink() and directory.stat().st_ino == inode:
                    directory.rmdir()
            except OSError:
                pass
        raise


def _authenticate_provenance(root, source_dir, plan):
    # Only controller preparation reads these public/offline artifacts. Their
    # content is deliberately absent from the transport; hashes travel in plan.
    for name, pin in plan["public_source_sha256"].items():
        path = root / name
        if sha(read_bytes(path)) != pin:
            raise ValueError("Public grade/preparation source hash differs: " + name)
    for name, pin in plan["prep_artifact_sha256"].items():
        if sha(read_bytes(source_dir / name)) != pin:
            raise ValueError("Preparation artifact hash differs: " + name)


def prepare(root, *, output_dir=None, source_dir=None):
    """Capture only the explicit source/input whitelist; never recurse over root."""
    root = safe(root)
    source_dir = safe(source_dir if source_dir is not None else root / RUN_ID)
    target = safe(output_dir if output_dir is not None else root / (RUN_ID + "-release"))
    if os.path.lexists(target):
        raise FileExistsError("Create-only publication refuses existing or partial output")
    if source_dir == target or source_dir in target.parents or target == root:
        raise ValueError("Publication must be a new sibling, not inside editable sources")
    contents = {name: read_bytes(source_dir / name) for name in PAYLOAD_FILES if name != SUPERVISOR_FILE}
    contents[SUPERVISOR_FILE] = read_bytes(root / SUPERVISOR_SOURCE)
    if sha(contents[SUPERVISOR_FILE]) != SUPERVISOR_SHA256 or sha(contents["parser.py"]) != PARSER_SHA256:
        raise ValueError("Pinned shared source differs")
    plan, _, commitment = _inputs(contents)
    _authenticate_provenance(root, source_dir, plan)
    freeze = {"schema": FREEZE_SCHEMA, "model_id": MODEL_ID, "revision": REVISION,
              "count": COUNT, "no_authority": True,
              "files": {name: sha(raw) for name, raw in sorted(contents.items())},
              "public_source_sha256": plan["public_source_sha256"],
              "prep_artifact_sha256": plan["prep_artifact_sha256"],
              "token_commitment": commitment}
    contents["freeze.json"] = json_bytes(freeze)
    pin = sha(contents["freeze.json"])
    _validate_contents(contents, pin)
    archive = bundle(contents)
    installer = contents["package.py"]
    publication = {"schema": "granite-calibration-publication-v1", "stage_sha256": pin,
                   "archive_sha256": sha(archive), "installer_sha256": sha(installer),
                   "model_id": MODEL_ID, "revision": REVISION, "count": COUNT,
                   "no_authority": True, "inference_performed": False}
    # Refuse a mixed capture if an editable input/source changed before sealing.
    for name, raw in contents.items():
        if name not in ("freeze.json", SUPERVISOR_FILE) and read_bytes(source_dir / name) != raw:
            raise ValueError("Source or materialized input changed during capture")
    _authenticate_provenance(root, source_dir, plan)
    _publish(target, contents, {"stage.tar": archive, "install.py": installer,
                                "publication.json": json_bytes(publication)})
    return publication


def install(output_dir, archive_path, *, expect_stage_sha256, expect_archive_sha256,
            expect_installer_sha256):
    installer_pin = digest(expect_installer_sha256)
    if sha(read_bytes(__file__)) != installer_pin:
        raise ValueError("Independent installer SHA-256 mismatch")
    _, contents = inspect_archive(archive_path, expect_stage_sha256=expect_stage_sha256,
                                  expect_archive_sha256=expect_archive_sha256)
    if sha(contents["package.py"]) != installer_pin:
        raise ValueError("Installer differs from the captured package source")
    _publish(output_dir, contents, {})
    return {"installed": True, "stage_sha256": expect_stage_sha256,
            "archive_sha256": expect_archive_sha256, "installer_sha256": installer_pin,
            "no_authority": True, "inference_performed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--rehearse", action="store_true")
    actions.add_argument("--install", metavar="ARCHIVE", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parent.parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--expect-stage-sha256")
    parser.add_argument("--expect-archive-sha256")
    parser.add_argument("--expect-installer-sha256")
    args = parser.parse_args(argv)
    pins = (args.expect_stage_sha256, args.expect_archive_sha256, args.expect_installer_sha256)
    if args.prepare:
        if args.stage is not None or any(pins):
            parser.error("--prepare creates pins; it does not accept --stage or pins")
    elif args.install is not None:
        if args.stage is not None or args.output_dir is None or not all(pins):
            parser.error("--install requires a new --output-dir and all three independent pins")
    elif args.stage is None or not args.expect_stage_sha256 or args.output_dir is not None or any(pins[1:]):
        parser.error("--verify/--rehearse require only --stage and --expect-stage-sha256")
    try:
        if args.prepare:
            result = prepare(args.root, output_dir=args.output_dir)
        elif args.install is not None:
            result = install(args.output_dir, args.install, expect_stage_sha256=args.expect_stage_sha256,
                             expect_archive_sha256=args.expect_archive_sha256,
                             expect_installer_sha256=args.expect_installer_sha256)
        elif args.rehearse:
            result = rehearse(args.stage, args.expect_stage_sha256)
        else:
            freeze = verify_bundle(args.stage, args.expect_stage_sha256)
            result = {"verified": True, "stage_sha256": args.expect_stage_sha256, "count": freeze["count"],
                      "portable_bytes_only": True, "no_authority": True, "inference_performed": False}
    except (OSError, ValueError, KeyError, TypeError, ImportError, tarfile.TarError, EOFError):
        parser.exit(2, "Publication/integrity refused; no model execution authorized\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
