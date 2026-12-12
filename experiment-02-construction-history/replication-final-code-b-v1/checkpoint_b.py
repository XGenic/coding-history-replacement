"""Public-only, once-per-source replication B client; no grading or server lifecycle."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from types import ModuleType, SimpleNamespace

sys.dont_write_bytecode = True
_STAGE = Path(os.path.abspath(__file__)).parent
_BASE = _STAGE.parent
RUN_ID = "replication-final-code-b-v1"
DEFAULT_ROOT = _BASE / "runs" / RUN_ID
N_PROBLEMS = 35
MAX_TOKENS = 4096
CTX_PER_SLOT = 16384
SOURCES = ("qwen", "ministral")
SOURCE_INDICES = {"qwen": list(range(15)), "ministral": list(range(15, 30))}
SLOTS = {"qwen": 8, "ministral": 4}
SEED_NAMESPACE = "bpool-replication-final-code-v1"
SERVER_URL = "http://127.0.0.1:8080"
SCHEMA_VERSION = 1
LLAMA_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
GPU = {"name": "NVIDIA A100 80GB PCIe", "driver": "570.195.03", "memory_mib": 81920}
PUBLIC_FILES_BY_SOURCE = {
    model: tuple(f"{prefix}-{model}.{extension}" for prefix, extension in (
        ("source_started", "json"), ("server_props", "json"), ("attempts", "jsonl"),
        ("bpool", "jsonl"), ("receipt", "json"))) for model in SOURCES
}
PUBLIC_FILES = tuple(name for model in SOURCES for name in PUBLIC_FILES_BY_SOURCE[model])
_RUNTIME = None


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


def _loads(content):
    return json.loads(content, object_pairs_hook=_pairs, parse_constant=_reject_constant)


def _safe_path(path):
    path = Path(os.path.abspath(path))
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Symlinks are forbidden in B paths")
    return path


def _read(path):
    descriptor = os.open(_safe_path(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"Expected regular public file: {path}")
        return handle.read()


def _sha(path):
    return hashlib.sha256(_read(path)).hexdigest()


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("A trusted controller --expect-stage-sha256 is mandatory")
    return value


def _authenticate(expected_sha256):
    """Authenticate the release bootstrap before executing any sibling source."""
    _digest(expected_sha256)
    content = _read(_STAGE / "plan.json")
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("B plan differs from independently supplied stage SHA256")
    plan = _loads(content)
    relative = (_STAGE / "release.py").relative_to(_BASE).as_posix()
    source = _read(_BASE / relative)
    if hashlib.sha256(source).hexdigest() != plan["files"][relative]["sha256"]:
        raise ValueError("Release bootstrap differs from authenticated stage")
    module = ModuleType("_replication_b_public_release")
    module.__file__ = str(_BASE / relative)
    exec(compile(source, module.__file__, "exec", dont_inherit=True), module.__dict__)
    return module.load_plan(_BASE, expected_sha256)


class _PinnedLoader(importlib.abc.Loader):
    def __init__(self, root, relative, pins):
        self.root, self.relative, self.pins = root, relative, pins

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        source = _read(self.root / self.relative)
        if hashlib.sha256(source).hexdigest() != self.pins[self.relative]:
            raise ValueError(f"Runtime source changed before import: {self.relative}")
        exec(compile(source, str(self.root / self.relative), "exec", dont_inherit=True), module.__dict__)


class _PinnedFinder(importlib.abc.MetaPathFinder):
    def __init__(self, root, pins):
        self.root, self.pins = root, pins

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "exp02" and not fullname.startswith("exp02."):
            return None
        relative = "src/exp02/__init__.py" if fullname == "exp02" else f"src/{fullname.replace('.', '/')}.py"
        if relative not in self.pins:
            raise ImportError(f"Unpinned runtime module: {fullname}")
        source = self.root / relative
        return importlib.util.spec_from_file_location(
            fullname, source, loader=_PinnedLoader(self.root, relative, self.pins),
            submodule_search_locations=[str(source.parent)] if fullname == "exp02" else None)


def _leaves(root, pins, relative, names, namespace):
    """Compile only pinned functions: no old imports, allocation, seeds or globals."""
    source = _read(root / relative)
    if hashlib.sha256(source).hexdigest() != pins[relative]:
        raise ValueError(f"Native helper source changed before import: {relative}")
    parsed = ast.parse(source, filename=str(root / relative))
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != set(names):
        raise ValueError("Pinned native helper inventory differs")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(root / relative), "exec", dont_inherit=True), namespace)


def _runtime(root, plan):
    global _RUNTIME
    root = _safe_path(root)
    pins = plan["external_dependencies_sha256"]
    # Reauthentication is inexpensive source/static I/O, never weights or hardware.
    for relative, digest in pins.items():
        if _sha(root / relative) != digest:
            raise ValueError(f"Authenticated dependency differs: {relative}")
    if _RUNTIME is not None:
        if _RUNTIME.root != root or _RUNTIME.pins != pins:
            raise ValueError("Cannot mix authenticated runtime roots or dependency sets")
        return _RUNTIME
    for name in sys.modules:
        if name == "exp02" or name.startswith("exp02."):
            raise ImportError("Foreign cached exp02 module; use the isolated checkpoint CLI")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TORCH="0", USE_TF="0", USE_FLAX="0")
    sys.meta_path.insert(0, _PinnedFinder(root, pins))
    from exp02 import bpool, build_loop, chat, hard_rehearsal as hard, llm_server, prompts
    from exp02.common import create_json, hashed_seed, sha256_file, sha256_text
    from exp02.problems import PublicProblem

    native = ModuleType("_replication_b_native_leaves")
    native.__dict__.update(
        root=root, pins=dict(pins), bpool=bpool, build_loop=build_loop, chat=chat, hard=hard,
        llm_server=llm_server, prompts=prompts, PublicProblem=PublicProblem,
        create_json=create_json, hashed_seed=hashed_seed, sha256_file=sha256_file, sha256_text=sha256_text,
        json=json, os=os, Path=Path, re=re, subprocess=subprocess, fcntl=fcntl,
        contextmanager=contextmanager, ThreadPoolExecutor=ThreadPoolExecutor, wait=wait,
        FIRST_COMPLETED=FIRST_COMPLETED, MAX_TOKENS=MAX_TOKENS, CTX_PER_SLOT=CTX_PER_SLOT,
        SOURCES=SOURCES, SOURCE_INDICES=SOURCE_INDICES, SLOTS=SLOTS, SERVER_URL=SERVER_URL,
        SCHEMA_VERSION=SCHEMA_VERSION, _loads=_loads,
    )
    hardware = {"subprocess": subprocess, "GPU": GPU}
    _leaves(root, pins, "feasibility-v4/checkpoint_x.py", {"_hardware"}, hardware)
    native.checkpoint_x = SimpleNamespace(_hardware=hardware["_hardware"], GPU=GPU, LLAMA_COMMIT=LLAMA_COMMIT)
    _leaves(root, pins, "feasibility-v4/checkpoint_b.py", {
        "_json", "_equal", "_read_json", "_iter_rows", "_rows", "_validate_props",
        "_validate_completed", "_completed", "_attach", "_sample", "_writer", "_fsync_directory",
    }, native.__dict__)
    native._key = _key
    native._request = lambda *args: _request(native, *args)
    _RUNTIME = native
    return native


def authenticated_runtime(root, plan):
    """Launcher API after release.load_plan(root, external_pin); no server lifecycle."""
    return _runtime(root, plan).llm_server


def _environment(expected_stage_sha256):
    plan, rows = _authenticate(expected_stage_sha256)
    ids = plan.get("problem_ids")
    if (plan.get("run_id") != RUN_ID or not isinstance(ids, list) or len(ids) != N_PROBLEMS
            or any(not isinstance(pid, str) or not pid for pid in ids) or len(set(ids)) != N_PROBLEMS
            or [row.get("id") for row in rows] != ids):
        raise ValueError("B requires the exact ordered 35-problem public allocation")
    native = _runtime(_BASE, plan)
    if (native.prompts.PROMPT_VERSION != "build-v1" or native.hard.MAX_TOKENS != MAX_TOKENS
            or native.hard.CTX_PER_SLOT != CTX_PER_SLOT or native.llm_server.PINNED_COMMIT != LLAMA_COMMIT
            or native.chat.PINNED_DATE != "2026-10-22" or native.chat.PINNED_YESTERDAY != "2026-10-21"
            or not native._equal(native.llm_server.SAMPLER, native.hard.SAMPLER)):
        raise ValueError("Installed public generation recipe differs")
    binding = {"run_id": RUN_ID, "stage_sha256": expected_stage_sha256,
               **{key: _digest(plan[key]) for key in ("dataset_sha256", "protocol_sha256", "grade_result_sha256")}}
    public = [native.PublicProblem(**{**row, "visible_tests": tuple(row["visible_tests"])}) for row in rows]
    rendered = {}
    for model in SOURCES:
        for problem in public:
            text = native.chat.render(model, [{"role": "user", "content": native.prompts.build_prompt(problem)}],
                                      add_generation_prompt=True)
            tokens = native.chat.encode(model, text)
            if (not tokens or any(type(token) is not int or token < 0 for token in tokens)
                    or len(tokens) + MAX_TOKENS > CTX_PER_SLOT):
                raise ValueError(f"Public B prompt does not fit {model} 16384 context: {problem.id}")
            rendered[model, problem.id] = (native.sha256_text(text), tokens)
    return native, public, binding, rendered


def _key(pid, index):
    return f"{pid}|{index}"


def _request(native, model, pid, index, binding, rendered, snapshot_hash):
    prompt_hash, tokens = rendered[model, pid]
    seed = native.hashed_seed(SEED_NAMESPACE, model, pid, index)
    return {
        "schema_version": SCHEMA_VERSION, "binding": binding, "role": "b",
        "key": _key(pid, index), "problem_id": pid, "sample_index": index,
        "source_model": model, "source_tag": f"{SEED_NAMESPACE}:{model}",
        "gguf_sha256": native.hard.GGUF_SHA256[model], "server_props_sha256": snapshot_hash,
        "prompt_version": "build-v1", "prompt_sha256": prompt_hash,
        "seed": seed, "sampler": native.hard._sampling(seed, tokens),
        "max_tokens": MAX_TOKENS, "ctx_per_slot": CTX_PER_SLOT,
    }


def _output_root(output_root):
    root = _safe_path(DEFAULT_ROOT if output_root is None else output_root)
    if root.exists() and not root.is_dir():
        raise ValueError("B output root must be a regular directory")
    if root.exists():
        for path in root.iterdir():
            if path.name not in (*PUBLIC_FILES, ".generation.lock") or path.is_symlink() or not path.is_file():
                raise ValueError(f"Unexpected non-public B artifact: {path.name}")
    return root


def _witness(binding, model, previous):
    return {"schema_version": SCHEMA_VERSION, "binding": binding, "source_model": model,
            "started_utc": datetime.now(timezone.utc).isoformat(), "previous_receipt_sha256": previous}


def _validate_witness(native, witness, binding, model, previous):
    expected = {"schema_version": SCHEMA_VERSION, "binding": binding, "source_model": model,
                "started_utc": witness.get("started_utc"), "previous_receipt_sha256": previous}
    if not native._equal(witness, expected) or not isinstance(witness["started_utc"], str):
        raise ValueError("Source-start witness differs from bound source/order")
    when = datetime.fromisoformat(witness["started_utc"])
    if when.utcoffset() is None or when.utcoffset().total_seconds() != 0:
        raise ValueError("Source-start witness must have an absolute UTC timestamp")


def _receipt(native, root, binding, model, source):
    return {"schema_version": SCHEMA_VERSION, "binding": binding, "source_model": model,
            "n_starts": len(source["started"]), "n_completed": len(source["completed"]),
            "sha256": {name: native.sha256_file(root / name) for name in PUBLIC_FILES_BY_SOURCE[model][:-1]}}


def _state(native, root, public, binding, rendered):
    _output_root(root)
    state = {}
    public_ids = {p.id for p in public}
    for model in SOURCES:
        names = PUBLIC_FILES_BY_SOURCE[model]
        present = [name for name in names if (root / name).exists()]
        order = [(p.id, i) for p in public for i in SOURCE_INDICES[model]]
        source = {"order": order, "started": {}, "completed": {}, "export_ready": False,
                  "certified": False, "present": present}
        state[model] = source
        if not present:
            continue
        if names[0] not in present:
            raise ValueError("Split/contaminated source artifacts without a durable source-start witness")
        previous = None
        if model == "ministral":
            if not state["qwen"]["certified"]:
                raise ValueError("Certified complete Qwen block required before Ministral")
            previous = native.sha256_file(root / "receipt-qwen.json")
        _validate_witness(native, native._read_json(root / names[0]), binding, model, previous)
        if names[1] not in present or names[2] not in present:
            raise ValueError("Prior source-start witness is incomplete/uncertain; no resumption")
        native._validate_props(native._read_json(root / names[1]), model, binding)
        snapshot_hash = native.sha256_file(root / names[1])
        for event in native._iter_rows(root / names[2]):
            if set(event) != {"event", "record"} or event["event"] not in ("started", "completed"):
                raise ValueError("Malformed B attempt event")
            row = event["record"]
            if not isinstance(row, dict):
                raise ValueError("Malformed B attempt record")
            pid, index = row.get("problem_id"), row.get("sample_index")
            if (not isinstance(pid, str) or pid not in public_ids
                    or type(index) is not int or index not in SOURCE_INDICES[model]):
                raise ValueError("B attempt outside fixed source/problem/index partition")
            key = _key(pid, index)
            if event["event"] == "started":
                request = _request(native, model, pid, index, binding, rendered, snapshot_hash)
                if key in source["started"] or not native._equal(row, request):
                    raise ValueError("Duplicate/mismatched B start seed, sampler, prompt or binding")
                if len(source["started"]) >= len(order) or (pid, index) != order[len(source["started"])]:
                    raise ValueError("B starts do not follow frozen problem/index order")
                if len(source["started"]) - len(source["completed"]) >= SLOTS[model]:
                    raise ValueError("B ledger exceeds fixed simultaneous source slots")
                source["started"][key] = request
            else:
                if key not in source["started"] or key in source["completed"]:
                    raise ValueError("Duplicate B completion or completion without durable start")
                native._validate_completed(row, source["started"][key])
                row["sampler"] = source["started"][key]["sampler"]
                source["completed"][key] = row
        if source["started"].keys() != source["completed"].keys():
            raise ValueError("Ambiguous dispatched B starts; no replacement, retry or resumption")
        if not source["started"]:
            raise ValueError("Prior source-start witness is incomplete/uncertain; no resumption")
        canonical = (_key(pid, index) for pid, index in order if _key(pid, index) in source["completed"])
        for row in native._iter_rows(root / names[3]):
            key = next(canonical, None)
            if key is None or not native._equal(row, source["completed"][key]):
                raise ValueError("B public export has extra, reordered or mismatched data")
        source["export_ready"] = names[3] in present and next(canonical, None) is None
        if names[4] in present:
            _require_complete(source)
            if not native._equal(native._read_json(root / names[4]), _receipt(native, root, binding, model, source)):
                raise ValueError("B source certification receipt differs from public artifacts")
            source["certified"] = True
    return state


def _require_complete(source):
    if len(source["started"]) != N_PROBLEMS * 15 or len(source["completed"]) != N_PROBLEMS * 15:
        raise ValueError("Complete B source coverage requires exactly 525 starts and completions")
    if not source["export_ready"]:
        raise ValueError("Complete B source export has missing data")


def _counts(state):
    return {model: {"expected": N_PROBLEMS * 15, "started": len(source["started"]),
                    "completed": len(source["completed"]), "certified": source["certified"]}
            for model, source in state.items()}


def check(*, expected_stage_sha256, output_root=None):
    """Authenticate/render all 70 public prompts; never inspect generation outputs."""
    native, public, binding, rendered = _environment(expected_stage_sha256)
    return {"action": "check", "binding": binding,
            "sources": {model: {"expected": N_PROBLEMS * 15} for model in SOURCES},
            "n_public_prompts": len(rendered), "public_prompts_fit": True, "paid_preflight_performed": False,
            "prompt_tokens": {model: {p.id: len(rendered[model, p.id][1]) for p in public} for model in SOURCES}}


def _verified(model, native, root, binding, state):
    _require_complete(state[model])
    if not state[model]["certified"]:
        raise ValueError("Complete B source requires its durable certification receipt")
    return {"action": "verify-block", "binding": binding, "source_model": model,
            "n_starts": N_PROBLEMS * 15, "n_completed": N_PROBLEMS * 15,
            "sha256": {name: native.sha256_file(root / name) for name in PUBLIC_FILES_BY_SOURCE[model]}}


def verify_block(model, *, expected_stage_sha256, output_root=None):
    if model not in SOURCES:
        raise ValueError("Unknown B source model")
    native, public, binding, rendered = _environment(expected_stage_sha256)
    root = _output_root(output_root)
    return _verified(model, native, root, binding, _state(native, root, public, binding, rendered))


def verify_complete(*, expected_stage_sha256, output_root=None):
    native, public, binding, rendered = _environment(expected_stage_sha256)
    root = _output_root(output_root)
    state = _state(native, root, public, binding, rendered)
    blocks = [_verified(model, native, root, binding, state) for model in SOURCES]
    return {"action": "verify-complete", "binding": binding, "n_starts": N_PROBLEMS * 30,
            "n_completed": N_PROBLEMS * 30, "sources": _counts(state),
            "sha256": {name: digest for block in blocks for name, digest in block["sha256"].items()}}


def _create(native, path, value):
    # O_EXCL keeps even a torn/uncertain write as an irrevocable witness.
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(native._json(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    native._fsync_directory(path.parent)


def _publish(native, root, model, source):
    with (root / f"bpool-{model}.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for pid, index in source["order"]:
            row = source["completed"].get(_key(pid, index))
            if row is not None:
                handle.write(native._json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    native._fsync_directory(root)
    source["export_ready"] = True


def generate(model, *, expected_stage_sha256, output_root=None):
    if model not in SOURCES:
        raise ValueError("Unknown B source model")
    native, public, binding, rendered = _environment(expected_stage_sha256)
    root = _output_root(output_root)
    if root != _safe_path(DEFAULT_ROOT):
        raise ValueError("Generation is bound to the installed run directory; alternate roots are verification-only")
    # Out-of-order requests must not create even a lock/output directory.
    if model == "ministral" and not root.exists():
        raise ValueError("Certified complete Qwen block required before Ministral")
    with native._writer(root):
        state = _state(native, root, public, binding, rendered)
        if state[model]["present"]:
            raise ValueError("Source already started; no resubmission, resumption or generated retries")
        if model == "ministral":
            _verified("qwen", native, root, binding, state)
        previous = native.sha256_file(root / "receipt-qwen.json") if model == "ministral" else None
        _create(native, root / f"source_started-{model}.json", _witness(binding, model, previous))
        server = None
        try:
            server, snapshot_hash = native._attach(model, binding, root)
            native._sample(model, server, snapshot_hash, state, binding, rendered, root)
        finally:
            try:
                if server is not None:
                    server.close()
            finally:
                if (root / f"attempts-{model}.jsonl").exists():
                    _publish(native, root, model, state[model])
        _require_complete(state[model])
        _create(native, root / f"receipt-{model}.json", _receipt(native, root, binding, model, state[model]))
        state[model]["certified"] = True
        return {"action": "generate", "binding": binding, "source_model": model,
                "n_generated": len(state[model]["completed"]), "sources": _counts(state)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--generate", choices=SOURCES)
    action.add_argument("--verify-block", choices=SOURCES)
    action.add_argument("--verify-complete", action="store_true")
    parser.add_argument("--expect-stage-sha256", required=True)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    kwargs = {"expected_stage_sha256": args.expect_stage_sha256, "output_root": args.output_root}
    try:
        if args.generate:
            result = generate(args.generate, **kwargs)
        elif args.verify_block:
            result = verify_block(args.verify_block, **kwargs)
        else:
            result = (verify_complete if args.verify_complete else check)(**kwargs)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
