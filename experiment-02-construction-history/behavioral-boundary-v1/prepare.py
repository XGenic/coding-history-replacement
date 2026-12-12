#!/usr/bin/env python3
"""Create or verify a score-blind, offline behavioral-boundary protocol freeze.

python -I -B prepare.py {--prepare|--verify} [--root EXPERIMENT]
    [--output-dir EXISTING_EMPTY_DIRECTORY] [--expect-freeze-sha256 HEX]
Only --verify accepts the independently retained digest. No model is loaded or
executed. Alternate output receives the five sources, plan.json and freeze.json.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import stat
import sys

RUN_ID = "behavioral-boundary-v1"
VERSION = RUN_ID + "-offline-prepare-v1"
SOURCE_FILES = ("parser.py", "PARSER.md", "PROTOCOL.md", "analysis_plan.py", "prepare.py")
DATA_FILES = ("plan.json",)
PUBLICATIONS = (*DATA_FILES, "freeze.json")
FULL = "replication-final-code-score-v1"
SWAPPED = "letter-counterbalance-v1"
MINISTRAL = "ministral-full-transfer-v1"
PARENT_DIGESTS = {
    FULL: "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972",
    SWAPPED: "06a41ed1dcdc6893061ce72ea3a58176a570c6de2eac58b499e29a81b06d329c",
    MINISTRAL: "993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad",
}
PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
EXPECTED_PAIR_COUNT = 46
EXPECTED_PROBLEM_COUNT = 24
EXPECTED_MARGINS = {0: 21, 1: 16, 2: 9}
CELL_FIELDS = ("evaluator", "problem_id", "b_id", "condition", "order", "label_layout")
EVALUATORS = ("qwen", "ministral")
CONDITIONS = ("native_full", "neutral_full")
ORDERS = ("cur_first", "alt_first")
LAYOUTS = ("AB", "BA")
LETTER_IDS = {"qwen": {"A": 32, "B": 33}, "ministral": {"A": 1065, "B": 1066}}
MAX_FILE = 128 * 1024 * 1024
SCOPE = "Offline protocol, parser and preparation only; no execution or paid handoff authorization."
EXECUTION = {"inference_performed": False, "new_generations": 0,
             "scientific_scores": 0, "paid_execution_authorized": False,
             "next_stage_authorized": False, "paid_calls": 0}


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
                raise ValueError("Duplicate JSON member: " + name)
            result[name] = value
        return result

    def constant(value):
        raise ValueError("Non-finite JSON number: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _digest(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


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


def _file_record(path):
    stream, info = _open(path)
    with stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    if (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("File changed during authentication")
    return {"sha256": digest, "size": info.st_size, "mode": stat.S_IMODE(info.st_mode)}


def _same(path, raw):
    if _file_record(path) != _record(raw):
        raise ValueError("Frozen file changed: " + str(path))


def _sources(stage):
    result = {name: _read(stage / name) for name in SOURCE_FILES}
    for name, raw in result.items():
        _same(stage / name, raw)
    return result


def _member(stage, name):
    return name if stage == MINISTRAL else stage + "/" + name


def _panel_pairs(panel):
    if not isinstance(panel, dict) or panel.get("binding", {}).get("dataset_sha256") != DATASET_SHA256:
        raise ValueError("Original panel dataset identity differs")
    pairs = panel.get("pairs")
    if not isinstance(pairs, list) or panel.get("n_pairs") != len(pairs):
        raise ValueError("Original panel pair inventory differs")
    selected, seen = [], set()
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("Invalid original panel pair")
        key = (pair["problem_id"], pair["b_id"])
        if any(not isinstance(part, str) or not part for part in key) or key in seen:
            raise ValueError("Duplicate or invalid original pair identity")
        seen.add(key)
        for field in ("margin", "n_hidden", "n_pass_a", "n_pass_b"):
            if type(pair[field]) is not int:
                raise ValueError("Original grades must be integers")
        if (pair["margin"] != pair["n_pass_b"] - pair["n_pass_a"]
                or not 0 <= pair["n_pass_a"] <= pair["n_hidden"]
                or not 0 <= pair["n_pass_b"] <= pair["n_hidden"]):
            raise ValueError("Inconsistent original source grades")
        _digest(pair["incumbent_code_sha256"])
        _digest(pair["code_sha256"])
        if pair["margin"] in EXPECTED_MARGINS:
            selected.append(dict(pair))
    margins = {margin: sum(pair["margin"] == margin for pair in selected) for margin in EXPECTED_MARGINS}
    if (len(selected) != EXPECTED_PAIR_COUNT or margins != EXPECTED_MARGINS
            or len({pair["problem_id"] for pair in selected}) != EXPECTED_PROBLEM_COUNT):
        raise ValueError("Original margin 0/1/2 panel scale differs")
    return selected


def _letters(layout, order):
    incumbent = layout[0 if order == "cur_first" else 1]
    return {"incumbent": incumbent, "alternative": "B" if incumbent == "A" else "A"}


def cell_seed(evaluator, problem_id, b_id, condition, order, label_layout):
    material = "|".join((RUN_ID, evaluator, problem_id, b_id, condition, order, label_layout, "0"))
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") & 0x7fffffffffffffff


def _row_ref(row, *, stage, row_number, raw_line, pair, layout, condition):
    evaluator = "ministral" if stage == MINISTRAL else "qwen"
    order = row["order"]
    letters = _letters(layout, order)
    if row.get("letters") != letters or row.get("letter_token_ids") != LETTER_IDS[evaluator]:
        raise ValueError("Frozen option mapping or boundary letter token IDs differ")
    for field, expected in {"incumbent_code_sha256": pair["incumbent_code_sha256"],
                            "alternative_code_sha256": pair["code_sha256"],
                            **{name: pair[name] for name in ("margin", "n_hidden", "n_pass_a", "n_pass_b", "target", "source_model")}}.items():
        if type(row.get(field)) is not type(expected) or row[field] != expected:
            raise ValueError("Frozen row changes original pair identity or grades: " + field)
    text = row.get("text")
    if not isinstance(text, str):
        raise ValueError("Frozen context lacks exact prompt text")
    text_raw = text.encode("utf-8")
    prompt_sha = _sha(text_raw)
    if (row.get("prompt_sha256") != prompt_sha or row.get("sha256") != prompt_sha
            or row.get("chars") != len(text) or row.get("utf8_bytes") != len(text_raw)):
        raise ValueError("Frozen prompt text/hash/length differs")
    if type(row.get("n_tokens")) is not int or row["n_tokens"] <= 0:
        raise ValueError("Frozen input token length is invalid")
    for name in ("token_ids_sha256", "source_sha256", "role_content_sha256", "evaluation_sha256",
                 "evaluation_suffix_sha256", "generation_cue_sha256"):
        _digest(row[name])
    for name, value in (("current_letter", letters["incumbent"]), ("keep_letter", letters["incumbent"]),
                        ("alternative_letter", letters["alternative"]), ("switch_letter", letters["alternative"])):
        if name in row and row[name] != value:
            raise ValueError("Frozen explicit option mapping differs")
    identity = {name: row[name] for name in ("problem_id", "b_id", "condition", "order")}
    if "label_layout" in row:
        identity["label_layout"] = row["label_layout"]
    ref = {"stage": stage, "contexts_path": stage + "/contexts.jsonl",
           "row_number": row_number, "raw_line_sha256": _sha(raw_line), "source_identity": identity,
           **{name: row[name] for name in ("prompt_sha256", "token_ids_sha256", "n_tokens", "chars", "utf8_bytes",
                                          "source_sha256", "role_content_sha256", "evaluation_sha256",
                                          "evaluation_suffix_sha256", "generation_cue_sha256")}}
    for name in ("generation_cue_token_ids", "generation_cue_token_ids_sha256", "parent_identity",
                 "parent_context_sha256", "parent_token_ids_sha256", "parent_freeze_sha256",
                 "parent_contexts_sha256", "source_binding", "template_dates", "template_sha256", "system_sha256"):
        if name in row:
            ref[name] = row[name]
    if stage == MINISTRAL:
        if row.get("model_key") != evaluator or row.get("scientific") is not True:
            raise ValueError("Ministral source is not an authentic scientific context")
        options = row.get("physical_options")
        roles = ("incumbent", "alternative") if order == "cur_first" else ("alternative", "incumbent")
        if not isinstance(options, list) or len(options) != 2:
            raise ValueError("Frozen physical option inventory differs")
        for position, (option, role) in enumerate(zip(options, roles, strict=True), 1):
            expected_code = pair["incumbent_code_sha256"] if role == "incumbent" else pair["code_sha256"]
            expected_grade = pair["n_pass_a"] if role == "incumbent" else pair["n_pass_b"]
            if (option.get("position") != position or option.get("role") != role
                    or option.get("letter") != letters[role] or option.get("code_sha256") != expected_code
                    or option.get("n_pass") != expected_grade):
                raise ValueError("Frozen physical options change code, grades or mapping")
        ref["physical_options"] = [{name: option[name] for name in ("position", "role", "letter", "code_sha256", "n_pass")}
                                   for option in options]
    return {"evaluator": evaluator, "problem_id": pair["problem_id"], "b_id": pair["b_id"],
            "condition": condition, "order": order, "label_layout": layout,
            "draw_index": 0, "seed": cell_seed(evaluator, pair["problem_id"], pair["b_id"], condition, order, layout),
            "letters": letters, "keep_letter": letters["incumbent"], "switch_letter": letters["alternative"],
            "letter_token_ids": row["letter_token_ids"], "prompt_ref": ref}


def _scan_contexts(path, stage, expected, pairs):
    selected, seen = {}, set()
    stream, info = _open(path)
    digest = hashlib.sha256()
    size = 0
    with stream:
        for number, raw in enumerate(stream, 1):
            size += len(raw)
            if size > MAX_FILE or not raw.endswith(b"\n"):
                raise ValueError("Invalid or oversized frozen JSONL")
            digest.update(raw)
            row = _loads(raw)
            if not isinstance(row, dict):
                raise ValueError("Context row must be an object")
            layout = row.get("label_layout", "AB" if stage == FULL else None)
            source_key = tuple(row[name] for name in ("problem_id", "b_id", "condition", "order")) + (layout,)
            if any(not isinstance(value, str) or not value for value in source_key) or source_key in seen:
                raise ValueError("Duplicate or invalid frozen context identity")
            seen.add(source_key)
            condition = row["condition"]
            if stage == SWAPPED:
                if not condition.endswith("_ba"):
                    raise ValueError("Swapped parent contains an unexpected source condition")
                condition = condition[:-3]
            pair = pairs.get((row["problem_id"], row["b_id"]))
            if pair is None or condition not in CONDITIONS:
                continue
            if row["order"] not in ORDERS or layout not in LAYOUTS:
                raise ValueError("Frozen context has an invalid factorial identity")
            if stage == FULL and layout != "AB" or stage == SWAPPED and layout != "BA":
                raise ValueError("Qwen source layout differs from its authenticated parent")
            cell = _row_ref(row, stage=stage, row_number=number, raw_line=raw, pair=pair,
                            layout=layout, condition=condition)
            key = tuple(cell[name] for name in CELL_FIELDS)
            if key in selected:
                raise ValueError("Multiple authentic rows map to one planned cell")
            selected[key] = cell
        after = os.fstat(stream.fileno())
    actual = {"sha256": digest.hexdigest(), "size": size, "mode": stat.S_IMODE(info.st_mode)}
    if actual != expected or (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Frozen public contexts changed: " + stage)
    return selected


def _cross_bind(cells, parents):
    for key, cell in cells.items():
        evaluator, problem, b_id, condition, order, layout = key
        ref = cell["prompt_ref"]
        ref["freeze_sha256"] = parents[ref["stage"]]["freeze_sha256"]
        ref["contexts_sha256"] = parents[ref["stage"]]["public_members"]["contexts.jsonl"]["sha256"]
        ab = cells[("qwen", problem, b_id, condition, order, "AB")]["prompt_ref"]
        qwen = cells[("qwen", problem, b_id, condition, order, layout)]["prompt_ref"]
        if evaluator == "qwen" and layout == "BA":
            expected_identity = {"problem_id": problem, "b_id": b_id, "condition": condition, "order": order}
            if (ref.get("parent_identity") != expected_identity or ref.get("parent_context_sha256") != ab["prompt_sha256"]
                    or ref.get("parent_token_ids_sha256") != ab["token_ids_sha256"]
                    or ref.get("parent_freeze_sha256") != PARENT_DIGESTS[FULL]
                    or ref.get("parent_contexts_sha256") != parents[FULL]["public_members"]["contexts.jsonl"]["sha256"]
                    or ref["source_sha256"] != ab["source_sha256"]
                    or ref["role_content_sha256"] != ab["role_content_sha256"]
                    or ref["generation_cue_sha256"] != ab["generation_cue_sha256"]):
                raise ValueError("Swapped Qwen row does not bind to its authentic AB context")
        if evaluator == "ministral":
            binding = ref.get("source_binding", {})
            reference = binding.get("reference", {})
            tokenizer = parents[MINISTRAL]["tokenizer"]
            if (binding.get("dataset_sha256") != DATASET_SHA256 or binding.get("panel_sha256") != PANEL_SHA256
                    or reference.get("parent") != qwen["stage"]
                    or reference.get("prompt_sha256") != qwen["prompt_sha256"]
                    or reference.get("evaluation_sha256") != qwen["evaluation_sha256"]
                    or binding.get("canonical_evaluation_sha256") != qwen["evaluation_sha256"]
                    or binding.get("semantic_source_sha256") != qwen["source_sha256"]
                    or binding.get("semantic_messages_sha256") != qwen["role_content_sha256"]
                    or any(ref[name] != qwen[name] for name in ("source_sha256", "role_content_sha256", "evaluation_sha256"))
                    or ref.get("template_dates") != {name: tokenizer[name] for name in ("today", "yesterday")}
                    or ref.get("template_sha256") != tokenizer["date_bound_template_sha256"]):
                raise ValueError("Ministral row changes the frozen Qwen semantic source, mapping or dates")


def _build(root):
    """Authenticate used public inputs only; never execute parent helper sources."""
    parents, manifests = {}, {}
    panel_raw = None
    for stage, expected_sha in sorted(PARENT_DIGESTS.items()):
        raw = _read(root / stage / "freeze.json")
        if _sha(raw) != expected_sha:
            raise ValueError("Authenticated parent freeze changed: " + stage)
        freeze = _loads(raw)
        if (not isinstance(freeze, dict) or freeze.get("run_id") != stage
                or freeze.get("schema") != stage + "-freeze-v1"):
            raise ValueError("Parent freeze identity differs")
        dataset = freeze.get("dataset_sha256") if stage == MINISTRAL else freeze.get("provenance", {}).get("dataset_sha256")
        if stage == SWAPPED:
            dataset = DATASET_SHA256  # The identical original panel below authenticates this parent's dataset.
        if dataset != DATASET_SHA256:
            raise ValueError("Parent dataset differs")
        members = {name: freeze["files"][_member(stage, name)] for name in ("panel.json", "contexts.jsonl")}
        public_panel = _read(root / stage / "panel.json")
        if _record(public_panel) != members["panel.json"] or _sha(public_panel) != PANEL_SHA256:
            raise ValueError("Parent public panel is not the original authentic panel")
        _same(root / stage / "panel.json", public_panel)
        if panel_raw is not None and public_panel != panel_raw:
            raise ValueError("Parent panels differ")
        panel_raw = public_panel
        parents[stage] = {"freeze_sha256": expected_sha, "public_members": members}
        if stage == MINISTRAL:
            parents[stage]["model"] = freeze["model"]
            parents[stage]["tokenizer"] = freeze["tokenizer"]
            if freeze.get("letter_token_ids") != LETTER_IDS["ministral"]:
                raise ValueError("Ministral boundary letters differ")
        else:
            parents[stage]["tokenizer"] = freeze["tokenizer_dependencies"]["qwen"]
        manifests[stage] = members
    pairs = _panel_pairs(_loads(panel_raw))
    pair_map = {(pair["problem_id"], pair["b_id"]): pair for pair in pairs}
    cells = {}
    for stage in sorted(PARENT_DIGESTS):
        source = _scan_contexts(root / stage / "contexts.jsonl", stage, manifests[stage]["contexts.jsonl"], pair_map)
        if cells.keys() & source.keys():
            raise ValueError("Multiple parent sources map to one cell")
        cells.update(source)
    expected = [(evaluator, pair["problem_id"], pair["b_id"], condition, order, layout)
                for pair in pairs
                for evaluator, condition, layout, order in itertools.product(EVALUATORS, CONDITIONS, LAYOUTS, ORDERS)]
    if set(cells) != set(expected) or len(expected) != EXPECTED_PAIR_COUNT * 16:
        raise ValueError("Frozen source roster has missing or extra planned cells")
    _cross_bind(cells, parents)
    counts = {"pairs": len(pairs), "problems": len({pair["problem_id"] for pair in pairs}),
              "pairs_by_margin": {str(margin): count for margin, count in EXPECTED_MARGINS.items()},
              "cells": len(expected), "draws_per_cell": 1, "planned_draws": len(expected)}
    plan = {"schema": RUN_ID + "-plan-v1", "run_id": RUN_ID, "dataset_sha256": DATASET_SHA256,
            "original_panel_sha256": PANEL_SHA256, "selection": "original margin in {0,1,2}; no score-based selection",
            "counts": counts, "pairs": pairs, "cell_fields": list(CELL_FIELDS),
            "cells": [cells[key] for key in expected], "parent_stages": parents,
            "seed_policy": {"encoding": "UTF-8", "separator": "|", "hash": "SHA-256",
                            "material": [RUN_ID, "evaluator", "problem_id", "b_id", "condition", "order", "label_layout", "0"],
                            "conversion": "first 8 digest bytes, unsigned big endian, bitwise AND 0x7fffffffffffffff",
                            "stream": "independent per-cell seeded stream; no retries or top-ups"},
            "prompt_policy": {"raw_line_sha256": "exact original JSONL line bytes including its terminal LF",
                              "source_identity": "original keys; Qwen canonical AB has no explicit layout key",
                              "text": "use exact referenced text, never re-render or truncate",
                              "token_ids": "native tokenizer IDs must match referenced SHA-256 and length",
                              "max_new_tokens": 128, "reserve_generation_space": True},
            "scope": SCOPE, "execution": EXECUTION}
    return {"plan.json": _json(plan)}, parents, counts


def _authenticate_inputs(root, parents):
    for stage, parent in parents.items():
        if _sha(_read(root / stage / "freeze.json")) != parent["freeze_sha256"]:
            raise ValueError("Parent freeze changed during operation")
        for name, expected in parent["public_members"].items():
            if _file_record(root / stage / name) != expected:
                raise ValueError("Parent public input changed during operation")


def _freeze(sources, data, parents, counts):
    return _json({"schema": RUN_ID + "-freeze-v1", "run_id": RUN_ID, "prepare_version": VERSION,
                  "python": "3.13.13", "analysis_numpy": "2.5.4", "sources": list(SOURCE_FILES),
                  "data_members": list(DATA_FILES), "files": {name: _record(raw) for name, raw in {**sources, **data}.items()},
                  "parent_stages": parents, "dataset_sha256": DATASET_SHA256,
                  "original_panel_sha256": PANEL_SHA256, "counts": counts,
                  "scope": SCOPE, **EXECUTION})


@contextmanager
def _offline(readable, writable):
    allowed_reads = {os.path.abspath(path) for path in readable}
    allowed_writes = {os.path.abspath(path) for path in writable}
    active = [True]

    def guard(event, args):
        if not active[0]:
            return
        if (event.startswith("socket.") or event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.exec"}
                or event == "import" and args[0].split(".")[0] in {"torch", "transformers", "tokenizers", "numpy"}):
            raise ValueError("Offline preparation forbids network, execution and model/package access")
        # fdopen wraps descriptors obtained by the allowlisted path opens below.
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.abspath(os.fsdecode(args[0]))
            flags = args[2]
            writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if path not in (allowed_writes if writing else allowed_reads):
                raise ValueError("Offline preparation forbids access outside explicit public inputs/output")
        if event in {"os.remove", "os.rmdir", "os.mkdir", "os.rename", "os.link", "os.symlink"}:
            if event != "os.remove" or os.path.abspath(os.fsdecode(args[0])) not in allowed_writes:
                raise ValueError("Offline preparation forbids unrelated filesystem changes")

    sys.addaudithook(guard)
    try:
        yield
    finally:
        active[0] = False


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
            if (current.st_dev, current.st_ino) != identity or not stat.S_ISREG(current.st_mode) or current.st_nlink != 1:
                raise ValueError("Publication path changed during creation")
        _sync(path.parent)
    except BaseException:
        _remove_owned(path, identity)
        raise
    return identity


def _locations(root, output_dir, source_dir):
    root = _directory(root)
    stage = _directory(Path(__file__).parent if source_dir is None else source_dir)
    target = stage if output_dir is None else _directory(output_dir)
    if target == root or target in (root / name for name in PARENT_DIGESTS):
        raise ValueError("Output cannot be an authenticated input directory")
    return root, stage, target


def _access(root, stage, target):
    return [stage / name for name in SOURCE_FILES] + [target / name for name in (*SOURCE_FILES, *PUBLICATIONS)] + [target] + [
        root / parent / name for parent in PARENT_DIGESTS for name in ("freeze.json", "panel.json", "contexts.jsonl")]


def _unspent(target, stage):
    if target != stage:
        if any(target.iterdir()):
            raise FileExistsError("Alternate output must be empty; no overwrite or partial resumption")
    elif any(os.path.lexists(target / name) for name in PUBLICATIONS):
        raise FileExistsError("Create-only preparation refuses existing or partial outputs")


def _receipt(freeze, counts, *, verified=False):
    return {"run_id": RUN_ID, "freeze_sha256": _sha(freeze), "counts": counts,
            "verified": verified, "scope": SCOPE, **EXECUTION}


def prepare(root, *, output_dir=None, source_dir=None):
    root, stage, target = _locations(root, output_dir, source_dir)
    _unspent(target, stage)
    names = (*(() if target == stage else SOURCE_FILES), *PUBLICATIONS)
    with _offline(_access(root, stage, target), (target / name for name in names)):
        sources = _sources(stage)
        data, parents, counts = _build(root)
        frozen = _freeze(sources, data, parents, counts)
        _authenticate_inputs(root, parents)
        for name, raw in sources.items():
            _same(stage / name, raw)
        _unspent(target, stage)
        contents = {**({} if target == stage else sources), **data, "freeze.json": frozen}
        created = []
        try:
            for name in names:
                if name == "freeze.json":
                    for member, raw in {**sources, **data}.items():
                        _same(target / member, raw)
                    _authenticate_inputs(root, parents)
                path = target / name
                created.append((path, _create(path, contents[name])))
            _same(target / "freeze.json", frozen)
        except BaseException:
            for path, identity in reversed(created):
                _remove_owned(path, identity)
            _sync(target)
            raise
    return _receipt(frozen, counts)


def verify(root, *, output_dir=None, source_dir=None, expect_freeze_sha256=None):
    root, stage, target = _locations(root, output_dir, source_dir)
    with _offline(_access(root, stage, target), ()):
        frozen = _read(target / "freeze.json")
        if expect_freeze_sha256 is not None and _sha(frozen) != _digest(expect_freeze_sha256):
            raise ValueError("Freeze differs from the independently expected SHA-256")
        manifest = _loads(frozen)
        if (not isinstance(manifest, dict) or manifest.get("schema") != RUN_ID + "-freeze-v1"
                or manifest.get("run_id") != RUN_ID or manifest.get("sources") != list(SOURCE_FILES)
                or manifest.get("data_members") != list(DATA_FILES)
                or set(manifest.get("files", {})) != set(SOURCE_FILES) | set(DATA_FILES)):
            raise ValueError("Freeze identity or member inventory differs")
        sources = _sources(stage)
        for name, raw in sources.items():
            if manifest["files"][name] != _record(raw):
                raise ValueError("Executing stage source differs from freeze: " + name)
            _same(target / name, raw)
        data, parents, counts = _build(root)
        expected = _freeze(sources, data, parents, counts)
        if frozen != expected:
            raise ValueError("Freeze differs from exact deterministic offline recomputation")
        for name, raw in data.items():
            _same(target / name, raw)
        _authenticate_inputs(root, parents)
        for name, raw in sources.items():
            _same(stage / name, raw)
        _same(target / "freeze.json", frozen)
    return _receipt(frozen, counts, verified=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parent.parent,
                        help="Existing experiment root; defaults to this stage's parent")
    parser.add_argument("--output-dir", type=Path, help="Existing empty alternate publication directory")
    parser.add_argument("--expect-freeze-sha256", help="Verify-only independent lowercase SHA-256")
    args = parser.parse_args(argv)
    if args.prepare and args.expect_freeze_sha256 is not None:
        parser.error("--expect-freeze-sha256 is only valid with --verify")
    try:
        result = (prepare(args.root, output_dir=args.output_dir) if args.prepare else
                  verify(args.root, output_dir=args.output_dir, expect_freeze_sha256=args.expect_freeze_sha256))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
        print("Offline preparation failed: " + str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
