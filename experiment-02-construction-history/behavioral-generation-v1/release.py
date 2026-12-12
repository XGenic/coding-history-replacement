#!/usr/bin/env python3
"""Offline, create-only behavioral generation publication and installation.

Controller preparation (no inference):
  python -I -B release.py --prepare --root EXP
  python -I -B release.py --verify --stage EXP/behavioral-generation-v1-release/stage --expect-stage-sha256 STAGE
Retain the printed stage_sha256, installer_sha256 and archive_sha256 independently.
Before executing the copied installer, compare its SHA-256 with that retained pin:
  sha256sum install.py
  python -I -B install.py --install stage.tar --output-dir NEW --expect-stage-sha256 STAGE --expect-installer-sha256 INSTALLER --expect-archive-sha256 ARCHIVE
Optional controller-only native token rehearsal:
  python -I -B release.py --rehearse --stage STAGE_DIR --expect-stage-sha256 STAGE
Neither verification, installation nor rehearsal authorizes live model execution.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
from types import ModuleType

RUN_ID = "behavioral-generation-v1"
PARENT_ID = "behavioral-boundary-v1"
PARENT_SHA256 = "95d20f72dd795bb56ff460d78cc5f371decae9a16c835df9364d71f5fb0310aa"
PARENT_DIGESTS = {
    "replication-final-code-score-v1": "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972",
    "letter-counterbalance-v1": "06a41ed1dcdc6893061ce72ea3a58176a570c6de2eac58b499e29a81b06d329c",
    "ministral-full-transfer-v1": "993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad",
}
SOURCE_FILES = ("runtime.py", "engine.py", "validator.py", "run.py", "release.py")
FROZEN_SOURCES = ("parser.py", "analysis_plan.py")
DATA_FILES = ("plan.json", "parent-freeze.json", "prompts.jsonl", "model-policy.json")
COUNTS = {"cells": 736, "pairs": 46, "problems": 24}
EVALUATORS = ("qwen", "ministral")
LETTER_IDS = {"qwen": {"A": 32, "B": 33}, "ministral": {"A": 1065, "B": 1066}}
CELL_FIELDS = ("evaluator", "problem_id", "b_id", "condition", "order", "label_layout")
METADATA_NAMES = frozenset(("config.json", "model.safetensors.index.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "generation_config.json",
    "chat_template.jinja", "merges.txt", "vocab.json", "tekken.json", "SYSTEM_PROMPT.txt",
    "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json", "official-tree.json"))
MAX_MEMBER = 128 * 1024 * 1024
MAX_TOTAL = 256 * 1024 * 1024
MAX_ARCHIVE = MAX_TOTAL + 1024 * 1024
MAX_SEAL = 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("Independent lowercase SHA-256 pin required")
    return value


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def loads(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate JSON key")
            value[key] = item
        return value
    def constant(value):
        raise ValueError("Nonfinite JSON constant")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink paths are not public payloads")
    return path


def relative(name):
    if (not isinstance(name, str) or not name or "\\" in name or "\0" in name
            or PurePosixPath(name).is_absolute() or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Unsafe relative payload name")
    return name


def open_regular(path, maximum=MAX_MEMBER):
    fd = os.open(safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 <= info.st_size <= maximum:
            raise ValueError("Invalid regular payload file")
        return os.fdopen(fd, "rb"), info
    except BaseException:
        os.close(fd)
        raise


def read_bytes(path, maximum=MAX_MEMBER):
    stream, before = open_regular(path, maximum)
    with stream:
        raw = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    if (len(raw) != before.st_size or (before.st_size, before.st_mtime_ns, before.st_ino)
            != (after.st_size, after.st_mtime_ns, after.st_ino)):
        raise ValueError("File changed while reading")
    return raw


def record(raw):
    return {"sha256": sha(raw), "size": len(raw), "mode": 0o644}


def check_record(raw, entry):
    if record(raw) != entry:
        raise ValueError("Payload hash, size or mode commitment differs")


def _source(path, raw):
    name = "_behavioral_generation_" + Path(path).stem + "_" + sha(raw)
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def bootstrap(stage, pin):
    """Copy this stdlib-only helper into entrypoints; authenticate before executing.

    The caller's entrypoint must itself be independently trusted. An unverified
    sibling verifier is not a bootstrap, even when it promises to verify itself.
    """
    import hashlib
    import json
    import os
    from pathlib import Path
    import re
    import stat
    import sys
    from types import ModuleType
    if not isinstance(pin, str) or re.fullmatch(r"[0-9a-f]{64}", pin) is None:
        raise ValueError("Independent stage SHA-256 required")
    stage = Path(os.path.abspath(stage))
    def get(path, limit):
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError("Symlink bootstrap path")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or not 0 <= info.st_size <= limit or stat.S_IMODE(info.st_mode) != 0o644):
                raise ValueError("Invalid bootstrap file")
            raw = stream.read(limit + 1)
            after = os.fstat(stream.fileno())
            if len(raw) != info.st_size or (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Bootstrap file changed")
            return raw
    seal = get(stage / "freeze.json", 1024 * 1024)
    if hashlib.sha256(seal).hexdigest() != pin:
        raise ValueError("Independent stage SHA-256 mismatch")
    freeze = json.loads(seal)
    if freeze.get("schema") != "behavioral-generation-v1-freeze-v1" or freeze.get("run_id") != "behavioral-generation-v1":
        raise ValueError("Foreign stage bootstrap")
    entry = freeze["files"]["release.py"]
    raw = get(stage / "release.py", 128 * 1024 * 1024)
    if entry != {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw), "mode": 0o644}:
        raise ValueError("Release source authentication failed before execution")
    name = "_behavioral_generation_bootstrap_" + pin
    module = ModuleType(name)
    module.__file__, module.__package__ = str(stage / "release.py"), ""
    sys.modules[name] = module
    try:
        exec(compile(raw, module.__file__, "exec", dont_inherit=True), module.__dict__)
        module.verify_bundle(stage, pin)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_module(stage, name, freeze):
    """Load only captured, hash-verified source bytes; never a sibling pyc/import."""
    if name not in {Path(item).stem for item in (*SOURCE_FILES, *FROZEN_SOURCES)}:
        raise ValueError("Unapproved public module")
    stage = safe(stage)
    path = stage / (name + ".py")
    raw = read_bytes(path)
    check_record(raw, freeze["files"][path.name])
    if stat.S_IMODE(path.stat().st_mode) != 0o644:
        raise ValueError("Public source mode differs")
    return _source(path, raw)


def _verify_runtime_source(path, expected):
    digest(expected)
    path = Path(path).resolve(strict=True)
    # Installed dependency files may be authenticated uv hardlinks or resolved
    # cache symlinks; public payload files may not.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 <= before.st_size <= 4 * 1024 * 1024:
            raise ValueError("Invalid installed runtime source")
        source = stream.read(4 * 1024 * 1024 + 1)
        after = os.fstat(stream.fileno())
    if (len(source) != before.st_size or sha(source) != expected
            or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
        raise ValueError("Installed native runtime source differs")


def verify_runtime(stage, freeze):
    """Once-per-invocation package/source gate; never imports numerical backends."""
    raw = read_bytes(safe(stage) / "model-policy.json")
    check_record(raw, freeze["files"]["model-policy.json"])
    policy = loads(raw)
    runtime = policy.get("runtime")
    if (not isinstance(runtime, dict)
            or set(runtime) != {"python", "versions", "transformers_sources_sha256", "fla_sources_sha256"}
            or runtime["python"] != sys.version.split()[0]
            or not isinstance(runtime["versions"], dict)
            or not isinstance(runtime["transformers_sources_sha256"], dict)
            or not isinstance(runtime["fla_sources_sha256"], dict)):
        raise ValueError("Pinned portable Python/runtime policy required")
    for name, expected in runtime["versions"].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError("Installed package version differs: " + name)
    sources = runtime["transformers_sources_sha256"]
    if sources:
        dist = importlib.metadata.distribution("transformers")
        for name, expected in sources.items():
            relative(name)
            _verify_runtime_source(dist.locate_file("transformers/" + name), expected)
    fla_sources = runtime["fla_sources_sha256"]
    if fla_sources:
        paths = {}
        for distribution in ("flash-linear-attention", "fla-core"):
            package = importlib.metadata.distribution(distribution)
            names = sorted(str(path) for path in package.files or ()
                           if str(path).startswith("fla/") and str(path).endswith(".py"))
            if not names:
                raise ValueError("Missing authenticated installed FLA Python sources")
            for name in names:
                relative(name)
                paths[name] = package.locate_file(name)
        if set(paths) != set(fla_sources):
            raise ValueError("Installed FLA source inventory differs")
        for name, path in paths.items():
            _verify_runtime_source(path, fla_sources[name])
    return policy


def _metadata_name(name):
    relative(name)
    parts = name.split("/")
    return (len(parts) == 3 and parts[0] == "model-metadata" and parts[1] in EVALUATORS
            and parts[2] in METADATA_NAMES)


def _freeze(raw, pin):
    if sha(raw) != digest(pin):
        raise ValueError("Independent stage SHA-256 mismatch")
    freeze = loads(raw)
    keys = {"schema", "run_id", "parent_freeze_sha256", "counts", "files", "native_token_verification",
            "inference_performed", "paid_execution_authorized"}
    if (not isinstance(freeze, dict) or set(freeze) != keys
            or freeze["schema"] != RUN_ID + "-freeze-v1" or freeze["run_id"] != RUN_ID
            or freeze["parent_freeze_sha256"] != PARENT_SHA256 or freeze["counts"] != COUNTS
            or freeze["inference_performed"] is not False or freeze["paid_execution_authorized"] is not False
            or json_bytes(freeze) != raw):
        raise ValueError("Foreign or noncanonical release freeze")
    files = freeze["files"]
    required = set((*SOURCE_FILES, *FROZEN_SOURCES, *DATA_FILES))
    if not isinstance(files, dict) or not required <= set(files):
        raise ValueError("Incomplete release payload")
    total = len(raw)
    for name, entry in files.items():
        relative(name)
        if name not in required and not _metadata_name(name):
            raise ValueError("Unapproved release payload member")
        if (not isinstance(entry, dict) or set(entry) != {"sha256", "size", "mode"}
                or type(entry["size"]) is not int or not 0 <= entry["size"] <= MAX_MEMBER
                or type(entry["mode"]) is not int or entry["mode"] != 0o644):
            raise ValueError("Invalid public file commitment")
        digest(entry["sha256"])
        total += entry["size"]
    verification = freeze["native_token_verification"]
    if (total > MAX_TOTAL or not isinstance(verification, dict)
            or set(verification) != {"schema", "cells", "models"}
            or verification["schema"] != RUN_ID + "-native-token-check-v1"
            or verification["cells"] != COUNTS["cells"] or set(verification["models"]) != set(EVALUATORS)):
        raise ValueError("Missing complete native-token verification")
    for evaluator, entry in verification["models"].items():
        if (not isinstance(entry, dict) or set(entry) != {"cells", "max_prompt_tokens", "letter_token_ids"}
                or type(entry["cells"]) is not int or entry["cells"] <= 0
                or type(entry["max_prompt_tokens"]) is not int or entry["max_prompt_tokens"] <= 0
                or entry["letter_token_ids"] != LETTER_IDS[evaluator]):
            raise ValueError("Invalid native-token verification model")
    if sum(item["cells"] for item in verification["models"].values()) != COUNTS["cells"]:
        raise ValueError("Native-token verification roster differs")
    return freeze


def _plan(parent_raw, plan_raw):
    if sha(parent_raw) != PARENT_SHA256:
        raise ValueError("Behavioral parent independent freeze pin mismatch")
    parent = loads(parent_raw)
    if parent.get("run_id") != PARENT_ID or parent.get("schema") != PARENT_ID + "-freeze-v1":
        raise ValueError("Foreign behavioral parent")
    check_record(plan_raw, parent["files"]["plan.json"])
    plan = loads(plan_raw)
    if (plan.get("schema") != PARENT_ID + "-plan-v1" or plan.get("run_id") != PARENT_ID
            or plan.get("cell_fields") != list(CELL_FIELDS)
            or any(plan.get("counts", {}).get(key) != value for key, value in COUNTS.items())
            or len(plan.get("cells", [])) != COUNTS["cells"]
            or len(plan.get("pairs", [])) != COUNTS["pairs"]
            or len({pair["problem_id"] for pair in plan["pairs"]}) != COUNTS["problems"]
            or plan.get("prompt_policy", {}).get("max_new_tokens") != 128):
        raise ValueError("Frozen behavioral plan roster differs")
    seen = set()
    for cell in plan["cells"]:
        key = tuple(cell[field] for field in CELL_FIELDS)
        if key in seen or cell["evaluator"] not in EVALUATORS or cell["letter_token_ids"] != LETTER_IDS[cell["evaluator"]]:
            raise ValueError("Duplicate or foreign frozen cell")
        seen.add(key)
        ref = cell["prompt_ref"]
        if (ref["stage"] not in PARENT_DIGESTS or ref["freeze_sha256"] != PARENT_DIGESTS[ref["stage"]]
                or ref["contexts_path"] != ref["stage"] + "/contexts.jsonl"
                or type(ref["row_number"]) is not int or ref["row_number"] < 1):
            raise ValueError("Foreign source context reference")
        for field in ("prompt_sha256", "raw_line_sha256", "token_ids_sha256", "contexts_sha256"):
            digest(ref[field])
    return parent, plan


def _prompt(text, ref):
    if not isinstance(text, str):
        raise ValueError("Prompt must be an exact Unicode string")
    raw = text.encode("utf-8")
    if sha(raw) != ref["prompt_sha256"] or len(text) != ref["chars"] or len(raw) != ref["utf8_bytes"]:
        raise ValueError("Prompt differs from authenticated UTF-8 commitment")


def _prompt_rows(raw, plan):
    stream = io.BytesIO(raw)
    for cell in plan["cells"]:
        line = stream.readline()
        if not line.endswith(b"\n"):
            raise ValueError("Missing or unterminated planned prompt")
        row = loads(line)
        if not isinstance(row, dict) or set(row) != {"text"} or compact(row) + b"\n" != line:
            raise ValueError("Prompt rows must contain only exact text")
        _prompt(row["text"], cell["prompt_ref"])
        yield cell, row["text"]
    if stream.read(1):
        raise ValueError("Foreign extra prompt row")


def _validate_contents(contents, pin):
    freeze = _freeze(contents["freeze.json"], pin)
    if set(contents) != set(freeze["files"]) | {"freeze.json"}:
        raise ValueError("Missing or foreign public payload file")
    for name, entry in freeze["files"].items():
        check_record(contents[name], entry)
    parent, plan = _plan(contents["parent-freeze.json"], contents["plan.json"])
    for name in FROZEN_SOURCES:
        check_record(contents[name], parent["files"][name])
    for _ in _prompt_rows(contents["prompts.jsonl"], plan):
        pass
    policy = loads(contents["model-policy.json"])
    if not isinstance(policy, dict) or set(policy.get("models", {})) != set(EVALUATORS):
        raise ValueError("Policy must bind both evaluator models")
    for evaluator in EVALUATORS:
        entry = policy["models"][evaluator]
        stops = entry.get("stop_ids")
        if (not isinstance(stops, list) or not stops or any(type(item) is not int for item in stops)
                or sorted(set(stops)) != stops or type(entry.get("vocab_size")) is not int
                or entry["vocab_size"] <= max(stops) or min(stops) < 0
                or not isinstance(entry.get("hf_id"), str) or not isinstance(entry.get("revision"), str)):
            raise ValueError("Incomplete model stop/vocabulary identity")
        cells = [cell for cell in plan["cells"] if cell["evaluator"] == evaluator]
        expected = {"cells": len(cells), "max_prompt_tokens": max(cell["prompt_ref"]["n_tokens"] for cell in cells),
                    "letter_token_ids": LETTER_IDS[evaluator]}
        if freeze["native_token_verification"]["models"][evaluator] != expected:
            raise ValueError("Native-token check does not cover frozen plan")
    return freeze


def verify_bundle(stage, expect_stage_sha256):
    """CPU-only byte authentication; no runtime imports, tokenization or model I/O."""
    stage = safe(stage)
    if not stage.is_dir():
        raise ValueError("Public stage directory required")
    seal = read_bytes(stage / "freeze.json", MAX_SEAL)
    freeze = _freeze(seal, expect_stage_sha256)
    expected = set(freeze["files"]) | {"freeze.json"}
    found = set()
    directories = {str(PurePosixPath(name).parent) for name in expected if "/" in name}
    directories |= {"model-metadata"} if directories else set()
    for root, dirs, files in os.walk(stage, followlinks=False):
        for name in dirs:
            path = Path(root) / name
            if path.is_symlink() or path.relative_to(stage).as_posix() not in directories:
                raise ValueError("Foreign public payload directory")
        for name in files:
            found.add((Path(root) / name).relative_to(stage).as_posix())
    if found != expected:
        raise ValueError("Missing or foreign public payload file")
    contents = {"freeze.json": seal}
    for name in freeze["files"]:
        path = stage / name
        contents[name] = read_bytes(path)
        if stat.S_IMODE(path.stat().st_mode) != 0o644:
            raise ValueError("Public payload mode differs")
    if stat.S_IMODE((stage / "freeze.json").stat().st_mode) != 0o644:
        raise ValueError("Public freeze mode differs")
    return _validate_contents(contents, expect_stage_sha256)


@contextmanager
def cpu_only():
    """Scoped audit veto for offline preparation/rehearsal, never a live bypass."""
    active = [True]
    def audit(event, args):
        if not active[0]:
            return
        if event.startswith(("socket.", "subprocess.")) or event in ("os.system", "os.exec", "os.posix_spawn"):
            raise PermissionError("Offline CPU operation forbids network/process execution")
        if event == "import" and args[0].split(".")[0] == "torch":
            raise PermissionError("Offline CPU operation forbids torch")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.fsdecode(args[0]).lower()
            if name.endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")):
                raise PermissionError("Offline CPU operation forbids checkpoint tensors")
    if any(module is not None and (name == "torch" or name.startswith("torch.")) for name, module in sys.modules.items()):
        raise ValueError("CPU-only operation requires a clean process without torch")
    sys.addaudithook(audit)
    try:
        yield
    finally:
        active[0] = False


def _native_check(plan, prompts_raw, runtime, policy):
    result = {"schema": RUN_ID + "-native-token-check-v1", "cells": len(plan["cells"]), "models": {}}
    tokenizers = {name: runtime.tokenizer_for(name, policy) for name in EVALUATORS}
    for evaluator in EVALUATORS:
        result["models"][evaluator] = {"cells": 0, "max_prompt_tokens": 0, "letter_token_ids": LETTER_IDS[evaluator]}
    for cell, text in _prompt_rows(prompts_raw, plan):
        evaluator = cell["evaluator"]
        tokenizer = tokenizers[evaluator]
        ids = tokenizer.encode(text, add_special_tokens=False)
        vocab_size = policy["models"][evaluator]["vocab_size"]
        if (not isinstance(ids, list) or any(type(item) is not int or not 0 <= item < vocab_size for item in ids)
                or len(ids) != cell["prompt_ref"]["n_tokens"] or sha(compact(ids)) != cell["prompt_ref"]["token_ids_sha256"]):
            raise ValueError("Native prompt token IDs or length differ")
        for letter, token_id in LETTER_IDS[evaluator].items():
            appended = tokenizer.encode(text + letter, add_special_tokens=False)
            if len(appended) != len(ids) + 1 or appended[-1] != token_id or appended[:-1] != ids:
                raise ValueError("Boundary answer letter is not the frozen native token")
        entry = result["models"][evaluator]
        entry["cells"] += 1
        entry["max_prompt_tokens"] = max(entry["max_prompt_tokens"], len(ids))
    return result


def rehearse(stage, expect_stage_sha256):
    """Explicit native offline retokenization; never model/tensor access."""
    freeze = verify_bundle(stage, expect_stage_sha256)
    stage = safe(stage)
    with cpu_only():
        policy = verify_runtime(stage, freeze)
        runtime = load_module(stage, "runtime", freeze)
        plan = loads(read_bytes(stage / "plan.json"))
        checked = _native_check(plan, read_bytes(stage / "prompts.jsonl"), runtime, policy)
    if checked != freeze["native_token_verification"]:
        raise ValueError("Native rehearsal differs from release verification")
    return {"verified": True, "stage_sha256": expect_stage_sha256, "native_token_verification": checked,
            "inference_performed": False, "paid_execution_authorized": False}


def _parent_inputs(root):
    parent_dir = root / PARENT_ID
    parent_raw = read_bytes(parent_dir / "freeze.json", MAX_SEAL)
    plan_raw = read_bytes(parent_dir / "plan.json")
    parent, plan = _plan(parent_raw, plan_raw)
    frozen = {name: read_bytes(parent_dir / name) for name in FROZEN_SOURCES}
    for name, raw in frozen.items():
        check_record(raw, parent["files"][name])
    references = {}
    for index, cell in enumerate(plan["cells"]):
        ref = cell["prompt_ref"]
        references.setdefault(ref["stage"], {}).setdefault(ref["row_number"], []).append((index, ref))
    prompts = [None] * len(plan["cells"])
    for source_stage, wanted in references.items():
        source_raw = read_bytes(root / source_stage / "freeze.json", MAX_SEAL)
        if sha(source_raw) != PARENT_DIGESTS[source_stage]:
            raise ValueError("Source parent independent freeze pin mismatch")
        source = loads(source_raw)
        if source.get("run_id") != source_stage or source.get("schema") != source_stage + "-freeze-v1":
            raise ValueError("Foreign source parent")
        member = "contexts.jsonl" if source_stage == "ministral-full-transfer-v1" else source_stage + "/contexts.jsonl"
        expected = source["files"][member]
        if expected != parent["parent_stages"][source_stage]["public_members"]["contexts.jsonl"]:
            raise ValueError("Source contexts are not independently parent-authenticated")
        stream, before = open_regular(root / source_stage / "contexts.jsonl")
        checksum, size, found = hashlib.sha256(), 0, set()
        with stream:
            for number, raw in enumerate(stream, 1):
                checksum.update(raw)
                size += len(raw)
                if size > MAX_MEMBER or not raw.endswith(b"\n"):
                    raise ValueError("Invalid source context stream")
                if number not in wanted:
                    continue
                row = loads(raw)
                for index, ref in wanted[number]:
                    if (sha(raw) != ref["raw_line_sha256"] or expected["sha256"] != ref["contexts_sha256"]
                            or any(row.get(key) != value for key, value in ref["source_identity"].items())):
                        raise ValueError("Source context raw row or identity differs")
                    for key in ("prompt_sha256", "token_ids_sha256", "n_tokens", "chars", "utf8_bytes", "source_sha256",
                                "role_content_sha256", "evaluation_sha256", "evaluation_suffix_sha256", "generation_cue_sha256"):
                        if row.get(key) != ref[key]:
                            raise ValueError("Source context commitment differs: " + key)
                    _prompt(row["text"], ref)
                    prompts[index] = row["text"]
                found.add(number)
            after = os.fstat(stream.fileno())
        if ({"sha256": checksum.hexdigest(), "size": size, "mode": stat.S_IMODE(before.st_mode)} != expected
                or found != set(wanted) or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
            raise ValueError("Source context full-file authentication differs")
    if any(text is None for text in prompts):
        raise ValueError("Missing authenticated planned prompt")
    prompts_raw = b"".join(compact({"text": text}) + b"\n" for text in prompts)
    return {**frozen, "parent-freeze.json": parent_raw, "plan.json": plan_raw, "prompts.jsonl": prompts_raw}, plan


def bundle(contents):
    target = io.BytesIO()
    with tarfile.open(fileobj=target, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, raw in sorted(contents.items()):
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
            if (name in contents or member.type != tarfile.REGTYPE or member.linkname or member.pax_headers
                    or member.issparse() or not 0 <= member.size <= MAX_MEMBER or member.mode != 0o644
                    or member.uid or member.gid or member.uname or member.gname or member.mtime):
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
        raise ValueError("Noncanonical deterministic archive")
    return freeze, contents


def _sync(path):
    fd = os.open(safe(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(target, contents, extras):
    """Create an entirely new tree; rollback only files/directories we created."""
    target = safe(target)
    if not target.parent.is_dir():
        raise ValueError("Publication parent must already exist")
    created, directories = [], []
    try:
        target.mkdir(mode=0o755)
        directories.append(target)
        stage = target / "stage"
        stage.mkdir(mode=0o755)
        directories.append(stage)
        entries = [(stage / name, raw) for name, raw in sorted(contents.items()) if name != "freeze.json"]
        entries += [(target / name, raw) for name, raw in sorted(extras.items())]
        entries.append((stage / "freeze.json", contents["freeze.json"]))
        for path, raw in entries:
            missing = []
            directory = path.parent
            while directory != target and not directory.exists():
                missing.append(directory)
                directory = directory.parent
            for directory in reversed(missing):
                directory.mkdir(mode=0o755)
                directories.append(directory)
            fd = os.open(safe(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
            created.append((path, os.fstat(fd).st_ino))
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fchmod(stream.fileno(), 0o644)
                os.fsync(stream.fileno())
        for directory in reversed(directories):
            _sync(directory)
        _sync(target.parent)
    except BaseException:
        for path, inode in reversed(created):
            if path.exists() and not path.is_symlink() and path.stat().st_ino == inode:
                path.unlink()
        for directory in reversed(directories):
            try:
                directory.rmdir()
            except OSError:
                pass
        raise


def prepare(root, *, output_dir=None, source_dir=None):
    """Controller-only native CPU preparation; no existing publication is mutable."""
    root = safe(root)
    source_dir = safe(source_dir if source_dir is not None else root / RUN_ID)
    target = safe(output_dir if output_dir is not None else root / (RUN_ID + "-release"))
    if os.path.lexists(target):
        raise FileExistsError("Create-only publication refuses existing or partial output")
    if target == source_dir or target == root:
        raise ValueError("Publication must be separate from editable sources")
    with cpu_only():
        contents, plan = _parent_inputs(root)
        sources = {name: read_bytes(source_dir / name) for name in SOURCE_FILES}
        runtime = _source(source_dir / "runtime.py", sources["runtime.py"])
        policy = runtime.make_policy()
        policy_raw = json_bytes(policy)
        metadata = runtime.bundle_metadata(policy)
        if not isinstance(metadata, dict) or not metadata or any(not _metadata_name(name) or not isinstance(raw, bytes) for name, raw in metadata.items()):
            raise ValueError("Runtime returned unapproved metadata support")
        checked = _native_check(plan, contents["prompts.jsonl"], runtime, policy)
        contents.update(sources)
        contents.update(metadata)
        contents["model-policy.json"] = policy_raw
        freeze = {"schema": RUN_ID + "-freeze-v1", "run_id": RUN_ID, "parent_freeze_sha256": PARENT_SHA256,
                  "counts": dict(COUNTS), "files": {name: record(raw) for name, raw in sorted(contents.items())},
                  "native_token_verification": checked, "inference_performed": False, "paid_execution_authorized": False}
        contents["freeze.json"] = json_bytes(freeze)
        pin = sha(contents["freeze.json"])
        _validate_contents(contents, pin)
        archive = bundle(contents)
        installer = sources["release.py"]
        for name, raw in sources.items():
            if read_bytes(source_dir / name) != raw:
                raise ValueError("Controller source changed during preparation")
    receipt = {"schema": RUN_ID + "-publication-v1", "stage_sha256": pin,
               "installer_sha256": sha(installer), "archive_sha256": sha(archive),
               "parent_freeze_sha256": PARENT_SHA256, "counts": dict(COUNTS),
               "inference_performed": False, "paid_execution_authorized": False}
    _publish(target, contents, {"stage.tar": archive, "install.py": installer, "publication.json": json_bytes(receipt)})
    return receipt


def install(output_dir, archive_path, *, expect_stage_sha256, expect_installer_sha256, expect_archive_sha256):
    """Trusted independently pinned installer; authenticate all before any writes."""
    installer = read_bytes(__file__)
    if sha(installer) != digest(expect_installer_sha256):
        raise ValueError("Independent installer SHA-256 mismatch")
    _, contents = inspect_archive(archive_path, expect_stage_sha256=expect_stage_sha256,
                                  expect_archive_sha256=expect_archive_sha256)
    if sha(contents["release.py"]) != expect_installer_sha256:
        raise ValueError("Installer and sealed release source differ")
    _publish(output_dir, contents, {})
    return {"installed": True, "stage_sha256": expect_stage_sha256, "installer_sha256": expect_installer_sha256,
            "archive_sha256": expect_archive_sha256, "inference_performed": False, "paid_execution_authorized": False}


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
    parser.add_argument("--expect-installer-sha256")
    parser.add_argument("--expect-archive-sha256")
    args = parser.parse_args(argv)
    if args.prepare:
        if args.stage is not None or any((args.expect_stage_sha256, args.expect_installer_sha256, args.expect_archive_sha256)):
            parser.error("--prepare creates pins; it never accepts replacement pins or --stage")
    elif args.install is not None:
        if args.stage is not None or args.output_dir is None or not all((args.expect_stage_sha256, args.expect_installer_sha256, args.expect_archive_sha256)):
            parser.error("--install requires new --output-dir and all three independent pins")
    elif (args.stage is None or args.expect_stage_sha256 is None or args.output_dir is not None
            or args.expect_installer_sha256 is not None or args.expect_archive_sha256 is not None):
        parser.error("--verify/--rehearse require only --stage and --expect-stage-sha256")
    try:
        if args.prepare:
            result = prepare(args.root, output_dir=args.output_dir)
        elif args.install is not None:
            result = install(args.output_dir, args.install, expect_stage_sha256=args.expect_stage_sha256,
                             expect_installer_sha256=args.expect_installer_sha256, expect_archive_sha256=args.expect_archive_sha256)
        elif args.rehearse:
            result = rehearse(args.stage, args.expect_stage_sha256)
        else:
            freeze = verify_bundle(args.stage, args.expect_stage_sha256)
            result = {"verified": True, "stage_sha256": args.expect_stage_sha256, "counts": freeze["counts"],
                      "portable_bytes_only": True, "inference_performed": False, "paid_execution_authorized": False}
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError, importlib.metadata.PackageNotFoundError):
        parser.exit(2, "Release integrity/publication refused; no model execution authorized\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
