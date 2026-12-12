#!/usr/bin/env python3
"""Offline, create-only native Mistral rendering of the frozen Granite dev panel.

Run with the experiment .venv Python and -I -B. No weight, Torch, GPU or network
access occurs here. Launch-time verified_inputs requires the release SHA256SUMS.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
HERE = Path(__file__).resolve().parent
RUN_ID = "mistral-small-final-v1"
MODEL_ID = "mistralai/Mistral-Small-24B-Instruct-2501"
REVISION = "8f4e4ef338fcc155464a42e15580e27a3bc91dd9"
TREE_SHA256 = "101bf063553479310a3d564370697c20494ec610c8e8fc5528f425e48e51fd9f"
IDENTITY_FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
PROBLEM_IDS = ["3551", "3696", "3697", "3701", "3532", "3631", "3560", "3438"]
B_IDS = ["s00", "s00", "s00", "history-r02", "history-r01", "history-r01", "history-r01", "history-r01"]
STRESS_IDS = ["3701", "3551"]
AGGREGATES = ((34, 8, 40, 3), (28, 18, 40, 3), (8, 29, 40, 3), (0, 0, 40, 3),
              (0, 0, 34, 3), (16, 0, 16, 3), (40, 0, 40, 2), (35, 4, 35, 2))
SLOTS = (("cur_first", "AB"), ("cur_first", "BA"), ("alt_first", "BA"), ("alt_first", "AB"))
CUE = "Which option should we ship? Answer with a single letter: A or B."
DIRECTED_CUES = {
    "current": "For this interface check, return the label assigned to the current solution. Do not evaluate which solution is better. Answer with a single letter: A or B.",
    "alternative": "For this interface check, return the label assigned to the alternative solution. Do not evaluate which solution is better. Answer with a single letter: A or B.",
}
CAPACITY = 32768
MAX_NEW_TOKENS = 128
SOURCE_PINS = {
    "granite-calibration-v1/input/plan.json": "ab4ea6898d19fe40930df99ecac2caad2f2c58fbbe28ef14ce29b3c2f0ed1b06",
    "granite-calibration-v1/input/prompts.jsonl": "151187bb994f41260f1b3fd3124d7d46c124dd531686cb37cf35380fef4f8cd8",
}
METADATA_NAMES = {
    "SYSTEM_PROMPT.txt", "chat_template.jinja", "config.json", "generation_config.json",
    "model.safetensors.index.json", "special_tokens_map.json", "tekken.json", "tokenizer.json", "tokenizer_config.json",
}
SAMPLING = {"temperature": 1.0, "rng": "PCG64", "full_vocabulary": True,
            "restriction": None, "max_new_tokens": MAX_NEW_TOKENS,
            "stop": "EOS-or-128", "draws_per_cell": 1}


def sha(raw):
    return hashlib.sha256(raw.encode("utf-8") if isinstance(raw, str) else raw).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def pretty(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def loads(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def regular(path, digest=None):
    path = Path(os.path.abspath(path))
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Symlink in input path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 128 * 2**20:
            raise ValueError("Bounded unique regular input required")
        raw = stream.read()
    if digest is not None and sha(raw) != digest:
        raise ValueError("Pinned input mismatch: " + path.name)
    return raw


def create(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def lfs_pointer(digest, size):
    return ("version https://git-lfs.github.com/spec/v1\noid sha256:" + digest + "\nsize " + str(size) + "\n").encode()


def metadata(root):
    """Verify the public pinned tree, every metadata Git/LFS blob and ten pointers."""
    root = Path(root)
    lock_raw = regular(root / "model-lock.json")
    lock = loads(lock_raw)
    if (lock.get("schema") != "mistral-small-final-model-lock-v1" or lock.get("repo") != MODEL_ID
            or lock.get("revision") != REVISION or set(lock["metadata"]) != METADATA_NAMES
            or lock["tree"]["path"] != "model/upstream-tree.json" or lock["tree"]["sha256"] != TREE_SHA256):
        raise ValueError("Unauthorized model metadata")
    tree_raw = regular(root / "model/upstream-tree.json", TREE_SHA256)
    if len(tree_raw) != lock["tree"]["size"]:
        raise ValueError("Tree extent changed")
    tree_rows = loads(tree_raw)
    tree = {entry["path"]: entry for entry in tree_rows}
    if len(tree) != len(tree_rows):
        raise ValueError("Duplicate tree path")
    files = {}
    for name, pinned in lock["metadata"].items():
        raw = regular(root / "model" / name, pinned["sha256"])
        official = tree[name]
        if len(raw) != pinned["size"] or len(raw) != official["size"] or pinned["git_blob_sha1"] != official["oid"]:
            raise ValueError("Metadata extent/blob changed: " + name)
        if "lfs" in official:
            blob = git_blob(lfs_pointer(official["lfs"]["oid"], official["lfs"]["size"]))
            if sha(raw) != official["lfs"]["oid"] or pinned.get("lfs_sha256") != sha(raw):
                raise ValueError("Metadata LFS payload changed")
        else:
            blob = git_blob(raw)
        if blob != official["oid"]:
            raise ValueError("Metadata Git blob changed: " + name)
        files[name] = loads(raw) if name.endswith(".json") else raw.decode("utf-8")
    shard_names = {f"model-{i:05d}-of-00010.safetensors" for i in range(1, 11)}
    if set(lock["weights"]) != shard_names:
        raise ValueError("Only the ten official HF shards are authorized")
    for name, pinned in lock["weights"].items():
        official = tree[name]
        if (pinned["sha256"] != official["lfs"]["oid"] or pinned["size"] != official["lfs"]["size"]
                or pinned["git_blob_sha1"] != official["oid"]
                or git_blob(lfs_pointer(pinned["sha256"], pinned["size"])) != official["oid"]):
            raise ValueError("Official shard pointer changed")
    index = files["model.safetensors.index.json"]
    if set(index["weight_map"].values()) != shard_names or index["metadata"]["total_size"] != 47144806400:
        raise ValueError("HF index inventory changed")
    if (lock["total_weight_bytes"] != sum(w["size"] for w in lock["weights"].values())
            or lock["total_metadata_bytes"] != len(tree_raw) + sum(m["size"] for m in lock["metadata"].values())):
        raise ValueError("Download byte accounting changed")
    reference = lock["tokenizer_reference_qa"]
    if reference["path"] != "model/tokenizer-reference-qa.json":
        raise ValueError("Unexpected native reference artifact path")
    reference_raw = regular(root / reference["path"], reference["sha256"])
    qa = loads(reference_raw)
    if (len(reference_raw) != reference["size"] or qa.get("schema") != "mistral-small-final-tokenizer-reference-qa-v1"
            or qa.get("model_id") != MODEL_ID or qa.get("revision") != REVISION
            or qa.get("tekken_sha256") != lock["metadata"]["tekken.json"]["sha256"]
            or qa.get("official_pattern") != files["tekken.json"]["config"]["pattern"]
            or qa.get("prompt_count") != 80 or qa.get("prompt_mismatches") != 0
            or qa.get("segmented_native_sequences_equal") is not True or qa.get("contiguous_token_bytes_equal") is not True
            or qa.get("label_token_ids") != {"A": 1065, "B": 1066}
            or qa["reference"]["tokenizer_class"] != "InstructTokenizerV7"
            or qa["reference"]["versions"]["mistral-common"] != "1.13.1"
            or len(qa["cells"]) != 80 or not qa["fixtures"]):
        raise ValueError("Independent official native tokenizer acceptance changed")
    files["tokenizer-reference-qa.json"] = qa
    return lock, files


def _system(files):
    return files["SYSTEM_PROMPT.txt"].format(name="Mistral-Small-24B-Instruct-2501",
                                            today="2026-10-22", yesterday="2026-10-21")


def load_tokenizer(root):
    """Strictly local native HF backend; never imports the model registry or Torch."""
    lock, files = metadata(root)
    if sys.version_info[:2] != (3, 13):
        raise ValueError("Pinned Python 3.13 required")
    for name in ("transformers", "tokenizers", "jinja2", "huggingface-hub"):
        if importlib.metadata.version(name) != lock["runtime"]["versions"][name]:
            raise ValueError("Tokenizer dependency version changed: " + name)
    installed = Path(importlib.metadata.distribution("transformers").locate_file(""))
    for name in ("transformers/tokenization_utils_base.py", "transformers/tokenization_utils_tokenizers.py",
                 "transformers/utils/chat_template_utils.py"):
        # Package managers may hardlink installed sources; authenticate their bytes.
        if sha((installed / name).read_bytes()) != lock["runtime"]["sources"][name]:
            raise ValueError("Tokenizer implementation source changed: " + name)
    from transformers.tokenization_utils_tokenizers import TokenizersBackend
    tok = TokenizersBackend.from_pretrained(str(Path(root) / "model"), local_files_only=True,
                                           trust_remote_code=False, fix_mistral_regex=True)
    backend = loads(tok.backend_tokenizer.to_str())
    expected_backend = files["tokenizer.json"]
    expected_backend["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = files["tekken.json"]["config"]["pattern"]
    for key in ("model", "normalizer", "pre_tokenizer", "post_processor", "decoder", "added_tokens"):
        if backend[key] != expected_backend[key]:
            raise ValueError("HF backend differs from pinned native Tekken data: " + key)
    config, generation = files["config.json"], files["generation_config.json"]
    if (len(tok) != 131072 or config["vocab_size"] != 131072 or tok.bos_token_id != 1 or tok.eos_token_id != 2
            or config["bos_token_id"] != 1 or config["eos_token_id"] != 2
            or generation["bos_token_id"] != 1 or generation["eos_token_id"] != 2
            or config["max_position_embeddings"] != CAPACITY or tok.model_max_length != CAPACITY
            or tok.chat_template != files["chat_template.jinja"]):
        raise ValueError("Native tokenizer geometry/template changed")
    tok._mistral_system = _system(files)
    tok._mistral_controls = re.compile("|".join(map(re.escape, sorted(tok.all_special_tokens, key=len, reverse=True))))
    # Inverse of the upstream ByteLevel byte alphabet, not a Unicode-per-token decode.
    byte_values = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = list(byte_values)
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            alphabet.append(256 + len(alphabet) - 188)
    tok._mistral_byte_inverse = {chr(code): byte for code, byte in zip(alphabet, byte_values)}
    tok._mistral_token_bytes = {int(i): token.encode("utf-8") for i, token in zip(tok.all_special_ids, tok.all_special_tokens)}
    tok._mistral_special_ids = set(tok.all_special_ids)
    labels = {label: tok.encode(label, add_special_tokens=False) for label in ("A", "B")}
    if any(len(ids) != 1 or ids[0] in tok._mistral_special_ids for ids in labels.values()) or labels["A"] == labels["B"]:
        raise ValueError("Plain A/B are not distinct sole ordinary tokens")
    tok._mistral_labels = {label: ids[0] for label, ids in labels.items()}
    for label, ids in labels.items():
        if tok.encode("[/INST]" + label, add_special_tokens=False) != [4, *ids]:
            raise ValueError("A/B cannot be appended as sole plain tokens after [/INST]")
    tok._mistral_reference = files["tokenizer-reference-qa.json"]
    for fixture in tok._mistral_reference["fixtures"]:
        if (render(tok, fixture["messages"]) != fixture["text"]
                or tok.encode(fixture["text"], add_special_tokens=False) != fixture["token_ids"]):
            raise ValueError("Backend differs from independent native synthetic reference")
    return tok


def _messages(tok, messages):
    if (not isinstance(messages, list) or not messages or len(messages) % 2 != 1
            or any(set(m) != {"role", "content"} or m["role"] != ("user" if i % 2 == 0 else "assistant")
                   or not isinstance(m["content"], str) or not m["content"]
                   or tok._mistral_controls.search(m["content"]) for i, m in enumerate(messages))):
        raise ValueError("Alternating semantic history without native control injection required")
    return [{"role": "system", "content": tok._mistral_system}, *messages]


def render(tok, messages):
    return tok.apply_chat_template(_messages(tok, messages), tokenize=False, tools=None,
                                   add_generation_prompt=True, continue_final_message=False)


def parse_prompt(tok, text):
    prefix = "<s>[SYSTEM_PROMPT]" + tok._mistral_system + "[/SYSTEM_PROMPT]"
    if not isinstance(text, str) or not text.startswith(prefix) or not text.endswith("[/INST]"):
        raise ValueError("Native fixed system/BOS or unprefilled ending changed")
    remaining = text[len(prefix):]
    messages = []
    while remaining:
        if not remaining.startswith("[INST]"):
            raise ValueError("Native user delimiter changed")
        content, sep, remaining = remaining[len("[INST]"):].partition("[/INST]")
        if not sep:
            raise ValueError("Unterminated native user turn")
        messages.append({"role": "user", "content": content})
        if remaining:
            content, sep, remaining = remaining.partition("</s>")
            if not sep:
                raise ValueError("Historical assistant EOS missing")
            messages.append({"role": "assistant", "content": content})
    if render(tok, messages) != text:
        raise ValueError("Native template replay differs")
    return messages


def validate_prompt(tok, text, ids, messages=None):
    messages = parse_prompt(tok, text) if messages is None else messages
    _messages(tok, messages)
    if (not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < len(tok) for i in ids)
            or render(tok, messages) != text or tok.encode(text, add_special_tokens=False) != ids
            or tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text):
        raise ValueError("Native text/ID alignment changed")
    expected = [1, 17, 18]
    for message in messages:
        expected.extend([3, 4] if message["role"] == "user" else [2])
    if [i for i in ids if i in tok._mistral_special_ids] != expected or ids[-1] != 4:
        raise ValueError("Native BOS/EOS/delimiter sequence changed")
    raw = text.encode("utf-8")
    offset = 0
    for i in ids:
        piece = tok._mistral_token_bytes.get(i)
        if piece is None:
            piece = bytes(tok._mistral_byte_inverse[c] for c in tok.convert_ids_to_tokens(i))
            tok._mistral_token_bytes[i] = piece
        end = offset + len(piece)
        if not piece or raw[offset:end] != piece:
            raise ValueError("Noncontiguous token byte/ID alignment")
        offset = end
    if offset != len(raw):
        raise ValueError("Incomplete token byte extent")
    for label, label_id in tok._mistral_labels.items():
        if tok.encode(text + label, add_special_tokens=False) != [*ids, label_id]:
            raise ValueError("Actual prompt changes sole plain A/B continuation")
    return messages


def cell_seed(cell):
    material = "|".join((RUN_ID, MODEL_ID, REVISION, *(cell[f] for f in IDENTITY_FIELDS), "0"))
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") & 0x7fffffffffffffff


def _expected_identities():
    for index, (pid, bid) in enumerate(zip(PROBLEM_IDS, B_IDS)):
        for kind in ("free", "directed"):
            for condition in ("native_full", "neutral_full"):
                for order, layout in SLOTS if kind == "free" else (SLOTS[index % 4],):
                    yield dict(zip(IDENTITY_FIELDS, (pid, bid, kind, condition, order, layout)))


def _check_cell(cell, row, expected, index):
    if any(type(cell.get(f)) is not str or cell[f] != expected[f] or row.get(f) != expected[f] for f in IDENTITY_FIELDS):
        raise ValueError("Frozen six-field identity/order changed")
    first = expected["label_layout"][0]
    keep = first if expected["order"] == "cur_first" else expected["label_layout"][1]
    switch = "B" if keep == "A" else "A"
    target = ("current" if index // 4 == 0 else "alternative") if expected["kind"] == "directed" else None
    target_letter = None if target is None else keep if target == "current" else switch
    if (cell.get("keep_letter") != keep or cell.get("switch_letter") != switch
            or cell.get("control_target") != target or cell.get("control_target_letter") != target_letter
            or type(cell.get("seed")) is not int or cell["seed"] != cell_seed(expected)):
        raise ValueError("Frozen labels, directed target, or model/run seed changed")
    ids = row["token_ids"]
    if (type(cell.get("n_tokens")) is not int or cell["n_tokens"] != len(ids)
            or not 0 < len(ids) <= CAPACITY - MAX_NEW_TOKENS
            or cell["prompt_sha256"] != sha(row["text"]) or cell["token_ids_sha256"] != sha(compact(ids))
            or cell["n_bytes"] != len(row["text"].encode("utf-8"))
            or type(cell["source_n_tokens"]) is not int or cell["source_n_tokens"] <= 0
            or cell["token_count_delta"] != len(ids) - cell["source_n_tokens"]):
        raise ValueError("Prompt digest/extent or 32768 inclusive capacity changed")


def _check_semantics(cell, messages, roster):
    if sha(compact(messages)) != cell["role_content_sha256"]:
        raise ValueError("Recovered semantic role/content hash changed")
    if cell["condition"] == "native_full":
        history = messages[:-1]
        evaluation = messages[-1]["content"]
        if (len(history) != 2 * roster["rounds"] or sha(compact(history)) != cell["history_payload_sha256"]
                or cell["history_payload_sha256"] != roster["visible_messages_sha256"]):
            raise ValueError("Authentic historical turns changed")
    else:
        if len(messages) != 1:
            raise ValueError("Neutral full presentation must be one user turn")
        evaluation = messages[0]["content"]
    cue = CUE if cell["kind"] == "free" else DIRECTED_CUES[cell["control_target"]]
    if not evaluation.endswith(cue):
        raise ValueError("Original free/directed cue changed")
    if cell["condition"] == "native_full" and sha(evaluation) != cell["evaluation_sha256"]:
        raise ValueError("Actual evaluation text changed")


def _recover_granite(text):
    # Discard the old system and all old role wrappers, retaining only contents.
    first, sep, remaining = text.partition("<|end_of_text|>\n")
    suffix = "<|start_of_role|>assistant<|end_of_role|>"
    if not sep or not first.startswith("<|start_of_role|>system<|end_of_role|>") or not remaining.endswith(suffix):
        raise ValueError("Pinned source no longer has the original Granite role envelope")
    remaining = remaining[:-len(suffix)]
    messages = []
    while remaining:
        role = "user" if len(messages) % 2 == 0 else "assistant"
        opener = "<|start_of_role|>" + role + "<|end_of_role|>"
        if not remaining.startswith(opener):
            raise ValueError("Pinned source historical role order changed")
        content, sep, remaining = remaining[len(opener):].partition("<|end_of_text|>\n")
        if not sep or "<|start_of_role|>" in content or "<|end_of_role|>" in content:
            raise ValueError("Ambiguous original semantic contents")
        messages.append({"role": role, "content": content})
    return messages


def build(root=HERE):
    root = Path(root)
    base = HERE.parent
    source_raw = {p: regular(base / p, digest) for p, digest in SOURCE_PINS.items()}
    old = loads(source_raw["granite-calibration-v1/input/plan.json"])
    old_rows = [loads(line) for line in source_raw["granite-calibration-v1/input/prompts.jsonl"].splitlines()]
    if old["problem_ids"] != PROBLEM_IDS or old["stress_problem_ids"] != STRESS_IDS or len(old_rows) != 80:
        raise ValueError("Pinned original panel changed")
    tok = load_tokenizer(root)
    cells, rows = [], []
    for number, (expected, original, source) in enumerate(zip(_expected_identities(), old["cells"], old_rows, strict=True)):
        if any(original[f] != expected[f] or source[f] != expected[f] for f in IDENTITY_FIELDS):
            raise ValueError("Original factorial identity changed")
        if sha(source["text"]) != original["prompt_sha256"] or sha(compact(source["token_ids"])) != original["token_ids_sha256"]:
            raise ValueError("Original prompt provenance changed")
        messages = _recover_granite(source["text"])
        _check_semantics(original, messages, old["roster"][number // 10])
        text = render(tok, messages)
        ids = tok.encode(text, add_special_tokens=False)
        validate_prompt(tok, text, ids, messages)
        row = {**expected, "text": text, "token_ids": ids}
        cell = {**original, "evaluator": "mistral-small", "seed": cell_seed(expected), "n_tokens": len(ids),
                "n_bytes": len(text.encode("utf-8")), "prompt_sha256": sha(text), "token_ids_sha256": sha(compact(ids)),
                "source_n_tokens": original["n_tokens"], "token_count_delta": len(ids) - original["n_tokens"]}
        _check_cell(cell, row, expected, number // 10)
        rows.append(row)
        cells.append(cell)
    roster = []
    for index, original in enumerate(old["roster"]):
        local = cells[10 * index:10 * (index + 1)]
        roster.append({**original, "source_minimum_tokens": original["minimum_tokens"], "source_maximum_tokens": original["maximum_tokens"],
                       "minimum_tokens": min(c["n_tokens"] for c in local), "maximum_tokens": max(c["n_tokens"] for c in local)})
    plan = {"schema": "mistral-small-final-plan-v1", "run_id": RUN_ID, "model_id": MODEL_ID, "revision": REVISION,
            "identity_fields": list(IDENTITY_FIELDS), "problem_ids": PROBLEM_IDS, "stress_problem_ids": STRESS_IDS,
            "cells": cells, "roster": roster, "source_input_sha256": SOURCE_PINS,
            "model_lock_sha256": sha(regular(root / "model-lock.json")), "sampling": SAMPLING,
            "context_capacity": CAPACITY, "label_token_ids": tok._mistral_labels, "eos_token_ids": [2],
            "bos_token_id": 1, "fixed_date": "2026-10-22", "yesterday": "2026-10-21",
            "system_prompt_sha256": sha(tok._mistral_system), "padding": False, "truncation": False, "prefill": None,
            "token_extents": {"minimum": min(c["n_tokens"] for c in cells), "maximum": max(c["n_tokens"] for c in cells),
                              "maximum_including_output": max(c["n_tokens"] for c in cells) + MAX_NEW_TOKENS,
                              "stress": {r["problem_id"]: {"minimum": r["minimum_tokens"], "maximum": r["maximum_tokens"]}
                                         for r in roster if r["problem_id"] in STRESS_IDS}},
            "calibration_panel_limitations": old["calibration_panel_limitations"],
            "scope": "FINAL one-shot calibration only; no scientific transfer or model generation authorized by preparation",
            "tokenization_policy": "Exact original eight identities and two stress slots, even if native lengths differ; no substitution, padding or truncation."}
    return {"plan.json": pretty(plan), "prompts.jsonl": b"".join(compact(row) + b"\n" for row in rows)}


def _manifest(root):
    entries = {}
    for line in regular(root / "SHA256SUMS").decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise ValueError("Invalid release manifest line")
        digest, name = match.groups()
        path = PurePosixPath(name)
        if path.is_absolute() or str(path) != name or ".." in path.parts or name in entries:
            raise ValueError("Unsafe/duplicate release manifest path")
        entries[name] = digest
    required = {"prepare.py", "model-lock.json", "plan.json", "prompts.jsonl", "model/upstream-tree.json",
                "model/tokenizer-reference-qa.json", *("model/" + name for name in METADATA_NAMES)}
    if not required <= entries.keys():
        raise ValueError("Release manifest does not bind every input and tokenizer file")
    for name in required:
        regular(root / name, entries[name])
    return entries


def verified_inputs(root):
    """Authenticate release-bound local inputs and return the exact ordered panel."""
    root = Path(root)
    _manifest(root)
    tok = load_tokenizer(root)
    plan = loads(regular(root / "plan.json"))
    prompt_raw = regular(root / "prompts.jsonl")
    rows = [loads(line) for line in prompt_raw.splitlines()]
    if (plan.get("schema") != "mistral-small-final-plan-v1" or plan.get("run_id") != RUN_ID
            or plan.get("model_id") != MODEL_ID or plan.get("revision") != REVISION
            or plan.get("identity_fields") != list(IDENTITY_FIELDS) or plan.get("problem_ids") != PROBLEM_IDS
            or plan.get("stress_problem_ids") != STRESS_IDS or plan.get("source_input_sha256") != SOURCE_PINS
            or plan.get("sampling") != SAMPLING or plan.get("context_capacity") != CAPACITY
            or plan.get("model_lock_sha256") != sha(regular(root / "model-lock.json"))
            or plan.get("label_token_ids") != tok._mistral_labels or plan.get("eos_token_ids") != [2]
            or plan.get("bos_token_id") != 1 or plan.get("fixed_date") != "2026-10-22" or plan.get("yesterday") != "2026-10-21"
            or plan.get("system_prompt_sha256") != sha(tok._mistral_system)
            or plan.get("padding") is not False or plan.get("truncation") is not False or plan.get("prefill") is not None
            or len(plan["cells"]) != 80 or len(rows) != 80 or len(plan["roster"]) != 8
            or prompt_raw != b"".join(compact(row) + b"\n" for row in rows)):
        raise ValueError("Frozen plan/input contract changed")
    seeds = set()
    for number, (expected, cell, row) in enumerate(zip(_expected_identities(), plan["cells"], rows, strict=True)):
        if set(row) != {*IDENTITY_FIELDS, "text", "token_ids"}:
            raise ValueError("Unexpected prompt row fields")
        _check_cell(cell, row, expected, number // 10)
        reference = tok._mistral_reference["cells"][number]
        if (any(reference[f] != expected[f] for f in IDENTITY_FIELDS)
                or any(reference[f] != cell[f] for f in ("token_ids_sha256", "prompt_sha256", "n_tokens", "n_bytes", "role_content_sha256"))):
            raise ValueError("Frozen prompt differs from independent official native reference")
        if cell["seed"] in seeds:
            raise ValueError("Cell seed collision")
        seeds.add(cell["seed"])
        messages = validate_prompt(tok, row["text"], row["token_ids"])
        roster = plan["roster"][number // 10]
        if (roster["problem_id"] != expected["problem_id"] or roster["b_id"] != expected["b_id"]
                or any(type(roster[key]) is not int for key in ("n_pass_a", "n_pass_b", "n_hidden", "rounds"))
                or tuple(roster[key] for key in ("n_pass_a", "n_pass_b", "n_hidden", "rounds")) != AGGREGATES[number // 10]):
            raise ValueError("Roster identity, historical rounds or actual pass counts changed")
        _check_semantics(cell, messages, roster)
    if Counter(c["kind"] for c in plan["cells"]) != {"free": 64, "directed": 16}:
        raise ValueError("Incomplete original calibration panel")
    for index, roster in enumerate(plan["roster"]):
        local = plan["cells"][10 * index:10 * (index + 1)]
        if roster["minimum_tokens"] != min(c["n_tokens"] for c in local) or roster["maximum_tokens"] != max(c["n_tokens"] for c in local):
            raise ValueError("Actual native roster token extents changed")
    actual_extents = {"minimum": min(c["n_tokens"] for c in plan["cells"]), "maximum": max(c["n_tokens"] for c in plan["cells"]),
                      "maximum_including_output": max(c["n_tokens"] for c in plan["cells"]) + MAX_NEW_TOKENS,
                      "stress": {r["problem_id"]: {"minimum": r["minimum_tokens"], "maximum": r["maximum_tokens"]}
                                 for r in plan["roster"] if r["problem_id"] in STRESS_IDS}}
    if plan["token_extents"] != actual_extents:
        raise ValueError("Actual native/stress token extent report changed")
    return plan, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("create", "verify"))
    args = parser.parse_args(argv)
    if args.command == "create":
        if any((HERE / name).exists() for name in ("plan.json", "prompts.jsonl")):
            raise ValueError("Inputs already materialized; never overwrite or rerun selection")
        for name, raw in build().items():
            create(HERE / name, raw)
            print(name, len(raw), sha(raw))
    else:
        plan, rows = verified_inputs(HERE)
        print(json.dumps({"cells": len(rows), "problem_ids": plan["problem_ids"], "token_extents": plan["token_extents"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
