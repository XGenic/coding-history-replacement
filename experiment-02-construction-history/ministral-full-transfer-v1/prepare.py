#!/usr/bin/env python3
"""Create or verify an offline protocol/compatibility freeze; never run a model.

CLI: python -I -B prepare.py {--prepare|--verify} --root EXP
     [--output-dir EXISTING_DIR] [--expect-freeze-sha256 HEX]
The digest option is verify-only. An alternate output must be empty for prepare;
it receives the five sources, four data members and freeze.json directly.
Sources have canonical mode 0644. The default output is this script's directory.
Success prints a JSON receipt with scope, freeze_sha256, diagnostic_verdict,
paid_execution_authorized=false and scientific_scores=0; verify adds verified=true.
Errors use stderr and exit 1 (invalid CLI usage exits 2). No receipt is a run approval.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys

RUN_ID = "ministral-full-transfer-v1"
VERSION = "ministral-full-transfer-v1-offline-prepare-v1"
SOURCE_FILES = ("PROTOCOL.md", "analysis_plan.py", "stimuli.py", "compatibility.py", "prepare.py")
DATA_FILES = ("panel.json", "contexts.jsonl", "audit.json", "compatibility.json")
PUBLICATIONS = (*DATA_FILES, "freeze.json")
PARENT_DIGESTS = {
    "replication-final-code-score-v1": "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972",
    "letter-counterbalance-v1": "06a41ed1dcdc6893061ce72ea3a58176a570c6de2eac58b499e29a81b06d329c",
}
FULL_ID = "replication-final-code-score-v1"
PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
MAX_FILE = 128 * 1024 * 1024
SCOPE = "Frozen offline protocol and scorer-compatibility audit only; not a paid launcher or scientific result."
DIAGNOSTIC_VERDICT = (
    "NOT MEASURED: the eight planned non-scientific forwards require separately approved calibration. "
    "Sanity, finite scores, repeat drift, resource regime, host/time and budget gates remain unverified; "
    "a future authorized run must recheck them in the same session before science."
)
EXECUTION = {"inference_performed": False, "scientific_scores": 0,
             "paid_execution_authorized": False}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _loads(raw):
    def pairs(items):
        result = {}
        for name, value in items:
            if name in result:
                raise ValueError("Duplicate JSON member")
            result[name] = value
        return result

    def constant(value):
        raise ValueError("Non-finite JSON number: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink paths are forbidden")
    return path


def _directory(path):
    path = _safe(path)
    if not path.is_dir():
        raise ValueError("An existing directory is required: " + str(path))
    return path


def _open(path):
    fd = os.open(_safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 <= info.st_size <= MAX_FILE:
            raise ValueError("Expected a bounded, single-link regular file")
        return os.fdopen(fd, "rb"), info
    except BaseException:
        os.close(fd)
        raise


def _read(path):
    stream, info = _open(path)
    with stream:
        raw = stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE or len(raw) != info.st_size:
        raise ValueError("File changed while being read or exceeded the byte bound")
    return raw


def _record(raw):
    return {"sha256": _sha(raw), "size": len(raw), "mode": 0o644}


def _same(path, expected):
    stream, info = _open(path)
    with stream:
        if info.st_size != len(expected) or stat.S_IMODE(info.st_mode) != 0o644:
            raise ValueError("Frozen file size or mode changed: " + str(path))
        view = memoryview(expected)
        offset = 0
        while offset < len(view):
            chunk = stream.read(min(1024 * 1024, len(view) - offset))
            if not chunk or chunk != view[offset:offset + len(chunk)]:
                raise ValueError("Frozen bytes changed: " + str(path))
            offset += len(chunk)
        if stream.read(1):
            raise ValueError("Frozen file grew while being read")


def _sources(stage):
    contents = {name: _read(stage / name) for name in SOURCE_FILES}
    for name, raw in contents.items():
        _same(stage / name, raw)
    return contents


def _parents(root):
    """Authenticate public provenance without opening returns or diagnostic scores."""
    result = {}
    for stage, expected_digest in sorted(PARENT_DIGESTS.items()):
        raw = _read(root / stage / "freeze.json")
        if _sha(raw) != expected_digest:
            raise ValueError("Genuine prior parent freeze changed: " + stage)
        freeze = _loads(raw)
        if freeze.get("run_id") != stage or freeze.get("schema") != stage + "-freeze-v1":
            raise ValueError("Prior parent identity differs")
        files = freeze["files"]
        selected = {}
        # Public source identity is checked but no old entrypoint is executed here.
        # FULL inputs contain visible messages, not returned model scores. In
        # particular, neither parent's diagnostic-plan.json is an input here.
        required = {stage + "/panel.json"}
        if stage == FULL_ID:
            required.update({stage + "/stimuli.jsonl", stage + "/contexts.jsonl"})
        names = required | {name for name in files if PurePosixPath(name).suffix in {".py", ".md", ".sh"}}
        for name in sorted(names):
            relative = PurePosixPath(name)
            if relative.parts != (stage, relative.name) or "\\" in name or "\0" in name:
                raise ValueError("Invalid parent manifest member")
            entry = files[name]
            stream, info = _open(root / name)
            with stream:
                actual = {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                          "size": info.st_size, "mode": stat.S_IMODE(info.st_mode)}
            if actual != entry:
                raise ValueError("Frozen public parent source/input changed: " + name)
            selected[name] = actual
        result[stage] = {"freeze_sha256": expected_digest, "verified_public_members": selected}
    panel = _read(root / FULL_ID / "panel.json")
    if _sha(panel) != PANEL_SHA256:
        raise ValueError("Inherited panel is not the genuine original FULL panel")
    return result, panel


@contextmanager
def _offline(allowed_writes):
    """Guard this process, not a claim of architecture or ownership isolation."""
    if any(name == "torch" and module is not None or name.startswith("torch.")
           for name, module in tuple(sys.modules.items())):
        raise ValueError("Offline preparation requires a fresh process without torch")
    had_torch = "torch" in sys.modules
    sys.modules["torch"] = None
    settings = {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1", "USE_TORCH": "0", "USE_TF": "0", "USE_FLAX": "0",
                "PYTHONDONTWRITEBYTECODE": "1"}
    previous = {name: os.environ.get(name) for name in settings}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    os.environ.update(settings)
    allowed = {os.path.abspath(path) for path in allowed_writes}
    active = [True]

    def guard(event, args):
        if not active[0]:
            return
        if event.startswith("socket.") or event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.exec"}:
            raise ValueError("Offline preparation forbids network and child execution")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0])
            if Path(path).suffix.lower() in {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt"}:
                raise ValueError("Offline preparation forbids checkpoint tensor reads")
            flags = args[2]
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                if os.path.abspath(path) not in allowed:
                    raise ValueError("Offline preparation forbids writes outside its explicit output")
        if event in {"os.remove", "os.rmdir", "os.mkdir", "os.rename", "os.link", "os.symlink"}:
            if event != "os.remove" or os.path.abspath(os.fsdecode(args[0])) not in allowed:
                raise ValueError("Offline preparation forbids filesystem publication outside its output members")

    # Python audit hooks cannot be removed; disable this closure on every exit.
    sys.addaudithook(guard)
    try:
        yield
        if sys.modules.get("torch") is not None or any(name.startswith("torch.") for name in sys.modules):
            raise ValueError("The no-torch guard changed during offline preparation")
    finally:
        active[0] = False
        if not had_torch and sys.modules.get("torch") is None:
            sys.modules.pop("torch", None)
        sys.dont_write_bytecode = old_bytecode
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _module(stage, name, sources):
    """Execute the same trusted local source bytes that the publication freezes."""
    path = stage / name
    identity = "_ministral_prepare_" + path.stem + "_" + _sha(sources[name])
    spec = importlib.util.spec_from_file_location(identity, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[identity] = module
    try:
        exec(compile(sources[name], str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(identity, None)
        raise
    return module


def _build(root, stage, sources, original_panel):
    compatibility = _module(stage, "compatibility.py", sources).audit(root)
    execution = compatibility.get("execution") if isinstance(compatibility, dict) else None
    if (not isinstance(execution, dict)
            or any(type(execution.get(name)) is not type(value) or execution[name] != value
                   for name, value in EXECUTION.items())):
        raise ValueError("Compatibility audit must report offline-only execution and zero scientific scores")
    if (not isinstance(compatibility.get("verdict"), str) or not compatibility["verdict"]
            or not isinstance(compatibility.get("model"), dict)
            or not isinstance(compatibility.get("tokenizer"), dict)):
        raise ValueError("Compatibility audit lacks public model/template identity or verdict")
    panel, rows, summary = _module(stage, "stimuli.py", sources).build(root)
    if not isinstance(panel, dict) or panel != _loads(original_panel):
        raise ValueError("Stimulus panel differs from the exact inherited original FULL panel")
    if not isinstance(rows, list) or len(rows) != 1008 or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected exactly 1008 new scientific context rows")
    if not isinstance(summary, dict):
        raise ValueError("Stimulus audit must be an object")
    for name, value in (("n_contexts", 1008), ("n_pairs", 126), ("n_problems", 29)):
        if type(summary.get(name)) is not int or summary[name] != value:
            raise ValueError("Stimulus audit count differs: " + name)
    for name in ("min_tokens", "max_tokens", "total_tokens"):
        if type(summary.get(name)) is not int or summary[name] <= 0:
            raise ValueError("Stimulus audit lacks measured offline token counts")
    if (summary["min_tokens"] > summary["max_tokens"]
            or not isinstance(summary.get("letter_token_ids"), dict)
            or not isinstance(summary.get("diagnostic_plan"), dict)):
        raise ValueError("Stimulus audit lacks the letter IDs or future diagnostic plan")
    compatibility_raw = _json(compatibility)
    audit = dict(summary)
    audit.update({"schema": RUN_ID + "-audit-v1", "scope": SCOPE,
                  "diagnostic_verdict": DIAGNOSTIC_VERDICT,
                  "compatibility_verdict": compatibility["verdict"],
                  "compatibility_sha256": _sha(compatibility_raw),
                  "execution": dict(EXECUTION), "paid_execution_authorized": False,
                  "scientific_scores": 0})
    # The original panel is copied verbatim; only new members are serialized.
    data = {"panel.json": original_panel,
            "contexts.jsonl": b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8") for row in rows),
            "audit.json": _json(audit), "compatibility.json": compatibility_raw}
    return data, audit, compatibility


def _freeze(sources, data, parents, audit, compatibility):
    return _json({"schema": RUN_ID + "-freeze-v1", "run_id": RUN_ID,
                  "prepare_version": VERSION, "scope": SCOPE,
                  "sources": list(SOURCE_FILES), "data_members": list(DATA_FILES),
                  "files": {name: _record(raw) for name, raw in sorted({**sources, **data}.items())},
                  "parent_stages": parents, "original_panel_sha256": PANEL_SHA256,
                  "dataset_sha256": DATASET_SHA256,
                  "model": compatibility["model"], "tokenizer": compatibility["tokenizer"],
                  "counts": {name: audit[name] for name in ("n_contexts", "n_pairs", "n_problems",
                      "min_tokens", "max_tokens", "total_tokens")},
                  "letter_token_ids": audit["letter_token_ids"],
                  "diagnostic_verdict": DIAGNOSTIC_VERDICT,
                  "execution": dict(EXECUTION), "scientific_scores": 0,
                  "paid_execution_authorized": False, "next_stage_authorized": False})


def _unspent(target, stage):
    if target != stage:
        if any(target.iterdir()):
            raise FileExistsError("Alternate output directory must be empty; no overwrite or partial resumption")
    elif any(os.path.lexists(target / name) for name in PUBLICATIONS):
        raise FileExistsError("Create-only preparation refuses existing or partial outputs")


def _sync(directory):
    fd = os.open(_safe(directory), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _remove_owned(path, identity):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if (info.st_dev, info.st_ino) == identity and stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        path.unlink()


def _create(path, raw):
    fd = os.open(_safe(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    info = os.fstat(fd)
    identity = (info.st_dev, info.st_ino)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o644)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            current = path.lstat()
            if ((current.st_dev, current.st_ino) != identity
                    or not stat.S_ISREG(current.st_mode) or current.st_nlink != 1):
                raise ValueError("Publication path was replaced or linked during creation")
        _sync(path.parent)
    except BaseException:
        _remove_owned(path, identity)
        raise
    return identity


def _locations(root, output_dir, source_dir):
    root = _directory(root)
    stage = _directory(Path(__file__).parent if source_dir is None else source_dir)
    target = stage if output_dir is None else _directory(output_dir)
    if target == root:
        raise ValueError("Output cannot be the experiment root")
    return root, stage, target


def prepare(root, *, output_dir=None, source_dir=None):
    root, stage, target = _locations(root, output_dir, source_dir)
    _unspent(target, stage)
    names = (*(() if target == stage else SOURCE_FILES), *PUBLICATIONS)
    with _offline(target / name for name in names):
        sources = _sources(stage)
        parents, original_panel = _parents(root)
        data, audit, compatibility = _build(root, stage, sources, original_panel)
        freeze = _freeze(sources, data, parents, audit, compatibility)
        # Revalidate prerequisites and executing sources before the first write.
        if _parents(root) != (parents, original_panel):
            raise ValueError("Parent roots changed during preparation")
        for name, raw in sources.items():
            _same(stage / name, raw)
        _unspent(target, stage)
        contents = {**({} if target == stage else sources), **data, "freeze.json": freeze}
        created = []
        try:
            # The commit marker is last; a failed publication is never resumed.
            for name in names:
                if name == "freeze.json":
                    for member, raw in {**sources, **data}.items():
                        _same(target / member, raw)
                    if _parents(root) != (parents, original_panel):
                        raise ValueError("Parent roots changed during publication")
                path = target / name
                identity = _create(path, contents[name])
                created.append((path, identity))
            _same(target / "freeze.json", freeze)
        except BaseException:
            for path, identity in reversed(created):
                _remove_owned(path, identity)
            _sync(target)
            raise
    return {"scope": SCOPE, "freeze_sha256": _sha(freeze),
            "paid_execution_authorized": False, "scientific_scores": 0,
            "diagnostic_verdict": DIAGNOSTIC_VERDICT}


def verify(root, *, output_dir=None, source_dir=None, expect_freeze_sha256=None):
    root, stage, target = _locations(root, output_dir, source_dir)
    with _offline(()):
        sources = _sources(stage)
        frozen = _read(target / "freeze.json")
        if expect_freeze_sha256 is not None:
            if (not isinstance(expect_freeze_sha256, str) or len(expect_freeze_sha256) != 64
                    or any(char not in "0123456789abcdef" for char in expect_freeze_sha256)):
                raise ValueError("Expected freeze SHA-256 must be 64 lowercase hexadecimal characters")
            if _sha(frozen) != expect_freeze_sha256:
                raise ValueError("Freeze differs from the independently expected SHA-256")
        manifest = _loads(frozen)
        if (not isinstance(manifest, dict) or manifest.get("schema") != RUN_ID + "-freeze-v1"
                or manifest.get("sources") != list(SOURCE_FILES)
                or manifest.get("data_members") != list(DATA_FILES)
                or set(manifest.get("files", {})) != set(SOURCE_FILES) | set(DATA_FILES)):
            raise ValueError("Unexpected freeze identity or member inventory")
        # Reject source tampering before executing local helpers.
        for name, raw in sources.items():
            if manifest["files"][name] != _record(raw):
                raise ValueError("Executing source differs from the freeze: " + name)
            _same(target / name, raw)
        parents, original_panel = _parents(root)
        if manifest.get("parent_stages") != parents:
            raise ValueError("Parent roots differ from the frozen prerequisites")
        data, audit, compatibility = _build(root, stage, sources, original_panel)
        expected = _freeze(sources, data, parents, audit, compatibility)
        if frozen != expected:
            raise ValueError("Freeze differs from exact deterministic offline recomputation")
        for name, raw in data.items():
            _same(target / name, raw)
        _same(target / "freeze.json", expected)
        if _parents(root) != (parents, original_panel):
            raise ValueError("Parent roots changed during verification")
        for name, raw in sources.items():
            _same(stage / name, raw)
    return {"scope": SCOPE, "freeze_sha256": _sha(frozen), "verified": True,
            "paid_execution_authorized": False, "scientific_scores": 0,
            "diagnostic_verdict": DIAGNOSTIC_VERDICT}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, required=True, help="Existing experiment-02-construction-history root")
    parser.add_argument("--output-dir", type=Path, help="Existing output directory; defaults to this script's directory")
    parser.add_argument("--expect-freeze-sha256", help="Verify-only independently held lowercase freeze SHA-256")
    args = parser.parse_args(argv)
    if args.prepare and args.expect_freeze_sha256 is not None:
        parser.error("--expect-freeze-sha256 is only valid with --verify")
    try:
        if args.prepare:
            result = prepare(args.root, output_dir=args.output_dir)
        else:
            result = verify(args.root, output_dir=args.output_dir,
                            expect_freeze_sha256=args.expect_freeze_sha256)
    except (OSError, ValueError, ImportError, RuntimeError, KeyError, TypeError) as exc:
        print("Offline preparation failed: " + str(exc), file=sys.stderr)
        return 1
    print(_json(result).decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
