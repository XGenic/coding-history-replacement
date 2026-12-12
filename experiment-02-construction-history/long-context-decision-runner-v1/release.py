#!/usr/bin/env python3
"""Offline, create-only portable long-context qualification release.

Prepare: --prepare --root EXP [--output-dir NEW]
Install: --install ARCHIVE --output-dir NEW --expect-stage-sha256 STAGE
         --expect-installer-sha256 INSTALLER --expect-archive-sha256 ARCHIVE
Verify/rehearse: --verify / --rehearse --stage STAGE --expect-stage-sha256 PIN
Retain all three publication pins independently; authenticate install.py before
executing it. These commands never authorize inference or fetch model weights.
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

sys.dont_write_bytecode = True
RUN_ID = "long-context-decision-runner-v1"
PARENT_ID = "long-context-decision-v1"
PARENT_SHA256 = "d700a74e038057b832c2e2459db1b60500aa64b3978ec4236124d0b5533d4371"
GENERATION_PARENT_SHA256 = "ee9c8f0293f49488edb9d854488f763479821b7ef78955e31991b04437c3f174"
PARENT_SIZE = 2784
GENERATION_PARENT_SIZE = 5561
SOURCE_FILES = ("release.py", "run.py", "validator.py")
FROZEN_SOURCES = ("gate.py", "parser.py", "runtime.py", "engine.py", "core_validator.py")
DATA_FILES = ("parent-freeze.json", "generation-parent-freeze.json", "plan.json", "prompts.jsonl", "model-policy.json")
RUNTIME_SOURCES = {"runtime.py": "runtime.py", "engine.py": "engine.py", "core_validator.py": "validator.py"}
COUNTS = {"cells": 80, "free": 64, "directed": 16, "histories": 8, "draws_per_cell": 1}
EVALUATORS = ("ministral",)
CELL_FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
ROSTER = (("2849", "s07"), ("3196", "s20"), ("3243", "s11"), ("3261", "s16"),
          ("3298", "s28"), ("3327", "s09"), ("3364", "s01"), ("3402", "s06"))
SLOTS = (("cur_first", "AB"), ("cur_first", "BA"), ("alt_first", "BA"), ("alt_first", "AB"))
CONDITIONS = ("native_full", "neutral_full")
PREFILL = "Final answer:"
NEUTRAL_PREAMBLE = "The following is a log of an earlier coding session.\n\n<log>\n"
CUE = "Which option should we ship? Answer with a single letter: A or B."
DIRECTED_CUES = {role: "For this interface check, return the label assigned to the " + role +
                 " solution. Do not evaluate which solution is better. Answer with a single letter: A or B."
                 for role in ("current", "alternative")}
METADATA_NAMES = frozenset(("chat_template.jinja", "config.json", "generation_config.json",
    "model.safetensors.index.json", "official-tree.json", "special_tokens_map.json", "tekken.json",
    "tokenizer.json", "tokenizer_config.json"))
METADATA_FILES = frozenset("model-metadata/ministral/" + name for name in METADATA_NAMES)
MAX_MEMBER = 128 * 1024 * 1024
MAX_TOTAL = 256 * 1024 * 1024
MAX_ARCHIVE = MAX_TOTAL + 1024 * 1024
MAX_SEAL = 1024 * 1024
MIN_INPUT_TOKENS = 6000
STRESS_INPUT_TOKENS = 10000
MAX_INPUT_TOKENS = 13674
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
    name = "_long_context_decision_" + Path(path).stem + "_" + sha(raw)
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
    if freeze.get("schema") != "long-context-decision-runner-v1-freeze-v1" or freeze.get("run_id") != "long-context-decision-runner-v1":
        raise ValueError("Foreign stage bootstrap")
    entry = freeze["files"]["release.py"]
    raw = get(stage / "release.py", 128 * 1024 * 1024)
    if entry != {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw), "mode": 0o644}:
        raise ValueError("Release source authentication failed before execution")
    name = "_long_context_decision_bootstrap_" + pin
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
    raw = _payload(stage, "model-policy.json", freeze)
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


class _CapturedFreeze(dict):
    """Authenticated bytes retained through the execution boundary."""
    def __init__(self, value, contents):
        super().__init__(value)
        self.contents = contents


def _payload(stage, name, freeze):
    relative(name)
    captured = getattr(freeze, "contents", None)
    raw = captured[name] if captured is not None else read_bytes(safe(stage) / name)
    check_record(raw, freeze["files"][name])
    return raw


def load_module(stage, name, freeze):
    """Execute only approved, captured authenticated Python bytes, never a pyc."""
    if name not in {Path(item).stem for item in (*SOURCE_FILES, *FROZEN_SOURCES)}:
        raise ValueError("Unapproved public module")
    return _source(safe(stage) / (name + ".py"), _payload(stage, name + ".py", freeze))


def _parent(raw, pin, schema):
    expected_size = PARENT_SIZE if schema == PARENT_ID + "-offline-design-freeze-v1" else GENERATION_PARENT_SIZE
    if len(raw) != expected_size or sha(raw) != digest(pin):
        raise ValueError("Independent parent freeze mismatch")
    value = loads(raw)
    if not isinstance(value, dict) or value.get("schema") != schema:
        raise ValueError("Foreign parent freeze")
    return value


def _design_record(raw, entry):
    if entry != {"sha256": sha(raw), "size": len(raw)}:
        raise ValueError("Exact design byte/size commitment differs")


def cell_seed(cell):
    material = "|".join((PARENT_ID, "ministral", *(cell[field] for field in CELL_FIELDS), "0"))
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") & 0x7fffffffffffffff


def _identities():
    for index, (pid, bid) in enumerate(ROSTER):
        for kind, slots in (("free", SLOTS), ("directed", (SLOTS[index % 4],))):
            for condition in CONDITIONS:
                for order, layout in slots:
                    yield (pid, bid, kind, condition, order, layout)


def _plan(parent_raw, plan_raw):
    parent = _parent(parent_raw, PARENT_SHA256, PARENT_ID + "-offline-design-freeze-v1")
    _design_record(plan_raw, parent["files"]["calibration/plan.json"])
    plan = loads(plan_raw)
    if (not isinstance(plan, dict) or plan.get("schema") != PARENT_ID + "-plan-v1"
            or plan.get("run_id") != PARENT_ID or plan.get("cell_fields") != list(CELL_FIELDS)
            or plan.get("counts") != COUNTS or parent.get("counts") != COUNTS
            or len(plan.get("cells", [])) != COUNTS["cells"]
            or json_bytes(plan) != plan_raw):
        raise ValueError("Foreign or noncanonical qualification plan")
    if (plan.get("generation_design") != {"max_new_tokens": 128, "temperature": 1.0,
            "support": "full_vocabulary", "generated_continuation_only": True, "forced_next_token": None}
            or plan.get("seed_policy") != {"encoding": "UTF-8", "separator": "|",
                "fields": [PARENT_ID, "ministral", *CELL_FIELDS, "0"],
                "hash": "SHA256 first 8 bytes big-endian & 0x7fffffffffffffff"}
            or plan.get("token_ids_hash_encoding") != "UTF-8 compact JSON array (no whitespace, no newline)"):
        raise ValueError("Frozen sampler or seed contract differs")
    prompt = plan.get("prompt_policy", {})
    expected_prompt = {"evaluator": "ministral", "prefill": PREFILL,
        "prefill_token_ids": prompt.get("prefill_token_ids"),
        "prefill_position": "immediately after native open generation marker [/INST]",
        "free_cue": CUE, "directed_cues": DIRECTED_CUES, "minimum_prompt_tokens": 6000,
        "stress_minimum_prompt_tokens": 10000, "stress_problem_ids": ["3261", "3402"],
        "padding": False, "trimming": False}
    if (prompt != expected_prompt or not isinstance(prompt["prefill_token_ids"], list)
            or not prompt["prefill_token_ids"] or any(type(idx) is not int for idx in prompt["prefill_token_ids"])):
        raise ValueError("Frozen interface differs")
    roster = plan.get("roster")
    if (not isinstance(roster, list) or len(roster) != len(ROSTER)
            or [(row.get("problem_id"), row.get("b_id")) for row in roster] != list(ROSTER)):
        raise ValueError("Frozen development roster differs")
    for cell, identity in zip(plan["cells"], _identities(), strict=True):
        fields = {*CELL_FIELDS, "seed", "n_tokens", "prompt_sha256", "token_ids_sha256"}
        if identity[2] == "directed":
            fields |= {"control_target", "control_target_letter"}
        if not isinstance(cell, dict) or set(cell) != fields or tuple(cell[field] for field in CELL_FIELDS) != identity:
            raise ValueError("Cell roster, slot or plan order differs")
        minimum = STRESS_INPUT_TOKENS if cell["problem_id"] in ("3261", "3402") else MIN_INPUT_TOKENS
        if (type(cell["seed"]) is not int or cell["seed"] != cell_seed(cell)
                or type(cell["n_tokens"]) is not int or not minimum <= cell["n_tokens"] <= MAX_INPUT_TOKENS):
            raise ValueError("Frozen seed or input length differs")
        for name in ("prompt_sha256", "token_ids_sha256"):
            digest(cell[name])
        if cell["kind"] == "directed":
            roster_index = next(i for i, pair in enumerate(ROSTER) if pair == identity[:2])
            target = "current" if roster_index < 4 else "alternative"
            current_letter = cell["label_layout"][0 if cell["order"] == "cur_first" else 1]
            expected_letter = current_letter if target == "current" else ("B" if current_letter == "A" else "A")
            if cell["control_target"] != target or cell["control_target_letter"] != expected_letter:
                raise ValueError("Directed role-to-slot mapping differs")
    lengths = {"minimum": min(cell["n_tokens"] for cell in plan["cells"]),
        "maximum": max(cell["n_tokens"] for cell in plan["cells"]),
        "by_problem": [{"problem_id": pid,
            "minimum": min(cell["n_tokens"] for cell in plan["cells"] if cell["problem_id"] == pid),
            "maximum": max(cell["n_tokens"] for cell in plan["cells"] if cell["problem_id"] == pid)} for pid, _ in ROSTER]}
    if (plan.get("lengths") != lengths or parent.get("native_input_tokens") != lengths
            or parent.get("capacity_positions_required") != lengths["maximum"] + 128):
        raise ValueError("Frozen input capacity differs")
    return parent, plan


def _span(value, text):
    if (not isinstance(value, list) or len(value) != 2 or any(type(n) is not int for n in value)
            or not 0 <= value[0] < value[1] <= len(text)):
        raise ValueError("Invalid committed character span")
    return text[value[0]:value[1]]


def _prompt_rows(raw, plan):
    """Validate all commitments and structural mappings in exact sealed order."""
    stream = io.BytesIO(raw)
    roster = {entry["problem_id"]: entry for entry in plan["roster"]}
    free_interfaces, layouts = {}, {}
    for cell in plan["cells"]:
        line = stream.readline()
        if not line.endswith(b"\n"):
            raise ValueError("Missing or unterminated planned prompt")
        row = loads(line)
        required = {*cell, "text", "token_ids", "native_prompt_sha256", "native_token_ids_sha256",
                    "prefill_start_char", "prefill_start_token", "spans", "semantic_turn_spans", "label_marker_char_indices"}
        if (not isinstance(row, dict) or set(row) != required or compact(row) + b"\n" != line
                or any(row.get(name) != value for name, value in cell.items())):
            raise ValueError("Prompt row identity or canonical commitment differs")
        text, ids = row["text"], row["token_ids"]
        if (not isinstance(text, str) or not isinstance(ids, list)
                or any(type(idx) is not int or idx < 0 for idx in ids)
                or len(ids) != cell["n_tokens"] or sha(compact(ids)) != cell["token_ids_sha256"]
                or sha(text.encode("utf-8")) != cell["prompt_sha256"]):
            raise ValueError("Prompt text or native token commitment differs")
        char, token = row["prefill_start_char"], row["prefill_start_token"]
        if (type(char) is not int or type(token) is not int or not 0 < char < len(text)
                or not 0 < token < len(ids) or text[char:] != PREFILL
                or not text[:char].endswith("[/INST]") or ids[token - 1] != 4 or ids[0] != 1 or ids.count(1) != 1
                or ids[token:] != plan["prompt_policy"]["prefill_token_ids"]
                or sha(text[:char].encode("utf-8")) != row["native_prompt_sha256"]
                or sha(compact(ids[:token])) != row["native_token_ids_sha256"]):
            raise ValueError("Exact native generation boundary or segmented prefill differs")
        spans = row["spans"]
        if not isinstance(spans, dict) or set(spans) != {"eval", "generation_cue", "history", "history_assistant", "prefill", "system"}:
            raise ValueError("Foreign native role spans")
        for values in spans.values():
            if not isinstance(values, list):
                raise ValueError("Invalid native span list")
            for value in values:
                _span(value, text)
        if (spans["prefill"] != [[char, len(text)]] or spans["generation_cue"] != [[char - 7, char]]
                or len(spans["eval"]) != 1 or spans["eval"][0][1] != char - 7
                or len(spans["system"]) != 1 or len(spans["history"]) != 1
                or spans["history"][0][1] != spans["eval"][0][0]
                or sha(_span(spans["system"][0], text).encode("utf-8")) != plan["tokenizer"]["implicit_system_sha256"]):
            raise ValueError("Native system/history/evaluation boundary differs")
        evaluation = _span(spans["eval"][0], text)
        cue = CUE if cell["kind"] == "free" else DIRECTED_CUES[cell["control_target"]]
        if not evaluation.endswith(cue):
            raise ValueError("Terminal free/directed cue differs")
        turns = row["semantic_turn_spans"]
        messages = []
        for number, turn in enumerate(turns):
            role = "user" if number % 2 == 0 else "assistant"
            if not isinstance(turn, dict) or set(turn) != {"role", "span", "turn"} or turn["role"] != role or turn["turn"] != number:
                raise ValueError("Visible turn role or order differs")
            if not spans["history"][0][0] <= turn["span"][0] < turn["span"][1] <= spans["history"][0][1]:
                raise ValueError("Visible turn escapes history")
            messages.append({"role": role, "content": _span(turn["span"], text)})
        if (not messages or len(messages) % 2 or len(messages) != 2 * roster[cell["problem_id"]]["history_rounds"]
                or sha(compact(messages)) != roster[cell["problem_id"]]["visible_messages_sha256"]
                or spans["history_assistant"] != [turn["span"] for turn in turns if turn["role"] == "assistant"]):
            raise ValueError("Exact visible history payload or assistant attribution differs")
        system = _span(spans["system"][0], text)
        opening = "<s>[SYSTEM_PROMPT]" + system + "[/SYSTEM_PROMPT]"
        if cell["condition"] == "native_full":
            history = "".join(("[INST]" + message["content"] + "[/INST]") if message["role"] == "user"
                              else (message["content"] + "</s>") for message in messages) + "[INST]"
        else:
            history = "[INST]" + NEUTRAL_PREAMBLE + "".join(
                ("[Developer]\n" if message["role"] == "user" else "[Assistant]\n") + message["content"] + "\n\n"
                for message in messages) + "</log>\n\n"
        if text != opening + history + evaluation + "[/INST]" + PREFILL:
            raise ValueError("Exact native template or neutral role rendering differs")
        markers = row["label_marker_char_indices"]
        expected_letters = list(cell["label_layout"] * 2)
        if (not isinstance(markers, list) or len(markers) != 4
                or any(type(n) is not int or not spans["eval"][0][0] <= n < spans["eval"][0][1] for n in markers)
                or markers != sorted(set(markers)) or [text[n] for n in markers] != expected_letters):
            raise ValueError("Structural option/evidence labels differ")
        # A directed trial changes only the structural terminal question.
        normalized = text[:spans["eval"][0][1] - len(cue)]
        free_key = (cell["problem_id"], cell["condition"], cell["order"], cell["label_layout"])
        if cell["kind"] == "free":
            free_interfaces[free_key] = sha(normalized.encode("utf-8"))
        elif free_interfaces.get(free_key) != sha(normalized.encode("utf-8")):
            raise ValueError("Directed control changes non-terminal input")
        # Only four structural labels may change across AB/BA free layouts.
        if cell["kind"] == "free":
            pieces, previous = [], 0
            for number, marker in enumerate(markers):
                pieces.extend((text[previous:marker], "ABAB"[number]))
                previous = marker + 1
            pieces.append(text[previous:])
            layout_hash = sha("".join(pieces).encode("utf-8"))
            layout_key = (cell["problem_id"], cell["condition"], cell["order"])
            if layout_key in layouts and layouts[layout_key] != layout_hash:
                raise ValueError("Label swap changes opaque prompt content")
            layouts[layout_key] = layout_hash
        yield cell, row
    if stream.read(1):
        raise ValueError("Foreign extra prompt row")


def _freeze(raw, pin):
    if sha(raw) != digest(pin):
        raise ValueError("Independent stage SHA-256 mismatch")
    freeze = loads(raw)
    keys = {"schema", "run_id", "parent_freeze_sha256", "generation_parent_sha256", "counts", "files",
            "native_token_verification", "inference_performed", "paid_execution_authorized"}
    required = set((*SOURCE_FILES, *FROZEN_SOURCES, *DATA_FILES)) | METADATA_FILES
    if (not isinstance(freeze, dict) or set(freeze) != keys or freeze["schema"] != RUN_ID + "-freeze-v1"
            or freeze["run_id"] != RUN_ID or freeze["parent_freeze_sha256"] != PARENT_SHA256
            or freeze["generation_parent_sha256"] != GENERATION_PARENT_SHA256 or freeze["counts"] != COUNTS
            or freeze["inference_performed"] is not False or freeze["paid_execution_authorized"] is not False
            or json_bytes(freeze) != raw or not isinstance(freeze["files"], dict) or set(freeze["files"]) != required):
        raise ValueError("Foreign, incomplete or noncanonical qualification release")
    total = len(raw)
    for name, entry in freeze["files"].items():
        relative(name)
        if (not isinstance(entry, dict) or set(entry) != {"sha256", "size", "mode"}
                or type(entry["size"]) is not int or not 0 <= entry["size"] <= MAX_MEMBER
                or type(entry["mode"]) is not int or entry["mode"] != 0o644):
            raise ValueError("Invalid public file commitment")
        digest(entry["sha256"])
        total += entry["size"]
    if total > MAX_TOTAL:
        raise ValueError("Public expanded byte bound exceeded")
    return freeze


def _validate_contents(contents, pin):
    freeze = _freeze(contents["freeze.json"], pin)
    if set(contents) != set(freeze["files"]) | {"freeze.json"}:
        raise ValueError("Missing or foreign public payload file")
    for name, entry in freeze["files"].items():
        check_record(contents[name], entry)
    parent, plan = _plan(contents["parent-freeze.json"], contents["plan.json"])
    generation = _parent(contents["generation-parent-freeze.json"], GENERATION_PARENT_SHA256,
                         "behavioral-generation-v1-freeze-v1")
    if parent.get("ancestors_sha256", {}).get("behavioral-generation-v1-release/stage/freeze.json") != GENERATION_PARENT_SHA256:
        raise ValueError("Design-to-runtime parent lineage differs")
    for name, old_name in RUNTIME_SOURCES.items():
        check_record(contents[name], generation["files"][old_name])
    check_record(contents["parser.py"], generation["files"]["parser.py"])
    _design_record(contents["gate.py"], parent["files"]["gate.py"])
    _design_record(contents["prompts.jsonl"], parent["files"]["calibration/prompts.jsonl"])
    check_record(contents["model-policy.json"], generation["files"]["model-policy.json"])
    for name in METADATA_FILES:
        check_record(contents[name], generation["files"][name])
    policy = loads(contents["model-policy.json"])
    entry = policy["models"]["ministral"]
    if (entry.get("hf_id") != plan["tokenizer"]["model"] or entry.get("revision") != plan["tokenizer"]["revision"]
            or entry.get("stop_ids") != [2] or entry.get("label_ids") != {"A": 1065, "B": 1066}
            or type(entry.get("vocab_size")) is not int or entry["vocab_size"] <= 1066):
        raise ValueError("Native Ministral runtime identity differs")
    for _, row in _prompt_rows(contents["prompts.jsonl"], plan):
        if any(idx >= entry["vocab_size"] for idx in row["token_ids"]):
            raise ValueError("Prompt token outside native vocabulary")
    expected = {"schema": RUN_ID + "-native-token-check-v1", "cells": COUNTS["cells"],
        "models": {"ministral": {"cells": COUNTS["cells"], "max_prompt_tokens": plan["lengths"]["maximum"],
                                  "prefill_token_ids": plan["prompt_policy"]["prefill_token_ids"]}}}
    if freeze["native_token_verification"] != expected:
        raise ValueError("Native verification does not cover all qualification trials")
    return _CapturedFreeze(freeze, contents)


def verify_bundle(stage, expect_stage_sha256):
    """Authenticate the exact portable allowlist without executing payload code."""
    stage = safe(stage)
    if not stage.is_dir():
        raise ValueError("Public stage directory required")
    seal = read_bytes(stage / "freeze.json", MAX_SEAL)
    freeze = _freeze(seal, expect_stage_sha256)
    expected = set(freeze["files"]) | {"freeze.json"}
    directories = {"model-metadata", "model-metadata/ministral"}
    found = set()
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
    for name in expected:
        path = stage / name
        if name != "freeze.json":
            contents[name] = read_bytes(path)
        if stat.S_IMODE(path.stat().st_mode) != 0o644:
            raise ValueError("Public payload mode differs")
    return _validate_contents(contents, expect_stage_sha256)


@contextmanager
def cpu_only():
    """Scoped offline tokenizer environment and audit veto; never a live bypass."""
    forbidden = {"torch", "tensorflow", "jax", "jaxlib", "flax", "cupy"}
    if any(module is not None and name.split(".")[0] in forbidden for name, module in sys.modules.items()):
        raise ValueError("CPU tokenizer operation requires a clean process")
    environment = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                   "USE_TORCH": "0", "USE_TF": "0", "USE_FLAX": "0", "CUDA_VISIBLE_DEVICES": "",
                   "TOKENIZERS_PARALLELISM": "false"}
    previous = {name: os.environ.get(name) for name in environment}
    active = [True]
    def audit(event, args):
        if not active[0]:
            return
        if event.startswith(("socket.", "subprocess.")) or event in ("os.system", "os.exec", "os.posix_spawn"):
            raise PermissionError("Offline tokenizer operation forbids network/process execution")
        if event == "import" and args[0].split(".")[0] in forbidden:
            raise PermissionError("Offline tokenizer operation forbids tensor backends")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.fsdecode(args[0]).lower()
            if name.endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")) or name.startswith(("/dev/nvidia", "/dev/dri")):
                raise PermissionError("Offline tokenizer operation forbids weights/devices")
    os.environ.update(environment)
    sys.addaudithook(audit)
    try:
        yield
    finally:
        active[0] = False
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _verified_rows(plan, raw, tokenizer):
    prefix_ids = tokenizer.encode(PREFILL, add_special_tokens=False)
    if prefix_ids != plan["prompt_policy"]["prefill_token_ids"]:
        raise ValueError("Native prefill token IDs differ")
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decode(prefix_ids) != PREFILL or tokenizer.encode("[/INST]", add_special_tokens=False) != [4]:
        raise ValueError("Native reversible generation boundary differs")
    for cell, row in _prompt_rows(raw, plan):
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        native = tokenizer.encode(row["text"][:row["prefill_start_char"]], add_special_tokens=False)
        if (ids != row["token_ids"] or native != ids[:row["prefill_start_token"]]
                or ids != native + prefix_ids or decode(ids) != row["text"]):
            raise ValueError("Exact native input re-encoding or prefill segmentation differs")
        yield cell, ids


def verified_trials(stage, freeze, tokenizer):
    """Yield all authenticated (plan_cell, input_token_ids) in exact sealed order."""
    _, plan = _plan(_payload(stage, "parent-freeze.json", freeze), _payload(stage, "plan.json", freeze))
    yield from _verified_rows(plan, _payload(stage, "prompts.jsonl", freeze), tokenizer)


def _native_check(plan, raw, runtime, policy):
    tokenizer = runtime.tokenizer_for("ministral", policy)
    count, maximum = 0, 0
    for _, ids in _verified_rows(plan, raw, tokenizer):
        count += 1
        maximum = max(maximum, len(ids))
    return {"schema": RUN_ID + "-native-token-check-v1", "cells": count,
            "models": {"ministral": {"cells": count, "max_prompt_tokens": maximum,
                        "prefill_token_ids": plan["prompt_policy"]["prefill_token_ids"]}}}


def rehearse(stage, expect_stage_sha256):
    """Explicit offline CPU retokenization of every complete prefixed input."""
    freeze = verify_bundle(stage, expect_stage_sha256)
    with cpu_only():
        policy = verify_runtime(stage, freeze)
        runtime = load_module(stage, "runtime", freeze)
        _, plan = _plan(_payload(stage, "parent-freeze.json", freeze), _payload(stage, "plan.json", freeze))
        checked = _native_check(plan, _payload(stage, "prompts.jsonl", freeze), runtime, policy)
    if checked != freeze["native_token_verification"]:
        raise ValueError("Native rehearsal differs from release verification")
    return {"verified": True, "stage_sha256": expect_stage_sha256, "native_token_verification": checked,
            "inference_performed": False, "paid_execution_authorized": False}


def _parent_inputs(root):
    design = root / PARENT_ID
    generation = root / "behavioral-generation-v1-release" / "stage"
    parent_raw = read_bytes(design / "freeze.json", MAX_SEAL)
    parent = _parent(parent_raw, PARENT_SHA256, PARENT_ID + "-offline-design-freeze-v1")
    generation_raw = read_bytes(generation / "freeze.json", MAX_SEAL)
    generation_freeze = _parent(generation_raw, GENERATION_PARENT_SHA256, "behavioral-generation-v1-freeze-v1")
    contents = {"parent-freeze.json": parent_raw, "generation-parent-freeze.json": generation_raw}
    for name, old_name in (("plan.json", "calibration/plan.json"), ("prompts.jsonl", "calibration/prompts.jsonl"), ("gate.py", "gate.py")):
        raw = read_bytes(design / old_name)
        _design_record(raw, parent["files"][old_name])
        contents[name] = raw
    for name, old_name in {**RUNTIME_SOURCES, "parser.py": "parser.py", "model-policy.json": "model-policy.json",
                           **{name: name for name in METADATA_FILES}}.items():
        raw = read_bytes(generation / old_name)
        check_record(raw, generation_freeze["files"][old_name])
        contents[name] = raw
    _, plan = _plan(parent_raw, contents["plan.json"])
    return contents, plan, generation


def prepare(root, *, output_dir=None, source_dir=None):
    """Create a deterministic restricted capsule; execute only pinned parent code."""
    root = safe(root)
    source_dir = safe(source_dir if source_dir is not None else root / RUN_ID)
    target = safe(output_dir if output_dir is not None else root / (RUN_ID + "-release"))
    if os.path.lexists(target):
        raise FileExistsError("Create-only publication refuses existing or partial output")
    if target == source_dir or target == root:
        raise ValueError("Publication must be separate from editable sources")
    with cpu_only():
        contents, plan, generation = _parent_inputs(root)
        sources = {name: read_bytes(source_dir / name) for name in SOURCE_FILES}
        # These exact parent runtime bytes were authenticated, with size, above.
        runtime = _source(generation / "runtime.py", contents["runtime.py"])
        policy = loads(contents["model-policy.json"])
        checked = _native_check(plan, contents["prompts.jsonl"], runtime, policy)
        contents.update(sources)
        freeze = {"schema": RUN_ID + "-freeze-v1", "run_id": RUN_ID, "parent_freeze_sha256": PARENT_SHA256,
                  "generation_parent_sha256": GENERATION_PARENT_SHA256, "counts": dict(COUNTS),
                  "files": {name: record(raw) for name, raw in sorted(contents.items())},
                  "native_token_verification": checked, "inference_performed": False, "paid_execution_authorized": False}
        contents["freeze.json"] = json_bytes(freeze)
        pin = sha(contents["freeze.json"])
        _validate_contents(contents, pin)
        archive = bundle(contents)
        installer = sources["release.py"]
        for name, raw in sources.items():
            if read_bytes(source_dir / name) != raw:
                raise ValueError("Controller source changed during preparation")
    receipt = {"schema": RUN_ID + "-publication-v1", "stage_sha256": pin, "installer_sha256": sha(installer),
        "archive_sha256": sha(archive), "parent_freeze_sha256": PARENT_SHA256,
        "generation_parent_sha256": GENERATION_PARENT_SHA256, "counts": dict(COUNTS),
        "inference_performed": False, "paid_execution_authorized": False}
    _publish(target, contents, {"stage.tar": archive, "install.py": installer, "publication.json": json_bytes(receipt)})
    return receipt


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
