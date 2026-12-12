"""Offline structural BA relabeling of both authenticated public parent panels."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from types import ModuleType

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("USE_TORCH", "0")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

RUN_ID = "letter-counterbalance-v1"
FULL = "replication-final-code-score-v1"
MATCH = "length-matched-control-v1"
PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
PARENT_FREEZES = {
    FULL: "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972",
    MATCH: "bed6db9c63ffa30ff25756b00d11b13796a74614f8cd80e00e710e1341a7afbb",
}
PUBLIC_PINS = {
    FULL: {
        "stimuli.py": "ecf423cf84a4dc0ae591a4c879a4caeea9fa4e652be658cafb519d9a60a4fbea",
        "panel.json": PANEL_SHA256,
        "stimuli.jsonl": "0bfe2036fbab2ff320489f459a0dd34ff576796d2da2cbf13e14c703f80cb90c",
        "contexts.jsonl": "993d2b013ed76eebdf82f18e74cd173e4e4a6cdac8893541f72a5a4618b6c4fe",
        "diagnostic-plan.json": "2e25adc6edf0322e07047ca5b8bf3a6d9b5413153580e0bb05326e7a93f2241f",
    },
    MATCH: {
        "stimuli.py": "4ab86d7adfe9a42872b157a2f078c7a75e8ada7772ce121c56454a511c338086",
        "panel.json": PANEL_SHA256,
        "stimuli.jsonl": "ebcfbdd2fa4e7efa0f40d3ba968c58bdcb22002b41d482ea5b54e8219b1dec5e",
        "contexts.jsonl": "684a66ea9d3befdd7601e5a6415acf85bbb2cd34d9dc2545001ce4e558a94387",
    },
}
CONDITIONS = ("native_full_ba", "neutral_full_ba", "native_matched_ba", "neutral_matched_ba")
ARMS = CONDITIONS
ORDERS = ("cur_first", "alt_first")
DATA_FILES = ("panel.json", "contexts.jsonl", "audit.json")
_CACHE = {}


def _sha(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def _compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _jsonl_bytes(rows):
    return b"".join(_compact(row) + b"\n" for row in rows)


def _loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def reject(_):
        raise ValueError("Nonfinite JSON")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink in artifact path")
    return path


@contextmanager
def _open(path):
    fd = os.open(_safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("Expected singly linked regular artifact")
        with os.fdopen(fd, "rb") as handle:
            fd = None
            yield handle
            after = os.fstat(handle.fileno())
            fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
            if tuple(getattr(before, k) for k in fields) != tuple(getattr(after, k) for k in fields):
                raise ValueError("Artifact changed during read")
    finally:
        if fd is not None:
            os.close(fd)


def _read(path, expected=None):
    with _open(path) as handle:
        raw = handle.read()
    if expected is not None and _sha(raw) != expected:
        raise ValueError(f"Frozen public dependency digest mismatch: {Path(path).name}")
    return raw


def _decode_rows(raw):
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("Torn or empty JSONL")
    lines = raw.splitlines()
    if any(not line.strip() for line in lines):
        raise ValueError("Blank JSONL row")
    return [_loads(line) for line in lines]


def context_identity(row):
    return tuple(row[name] for name in ("problem_id", "b_id", "order", "condition"))


def _identity_dict(row):
    return {name: row[name] for name in ("problem_id", "b_id", "order", "condition")}


def _public_raw(root):
    root = _safe(root)
    raw = {}
    for parent, pins in PUBLIC_PINS.items():
        freeze = _loads(_read(root / parent / "freeze.json", PARENT_FREEZES[parent]))
        if freeze["run_id"] != parent:
            raise ValueError("Parent freeze identity mismatch")
        raw[parent] = {}
        for name, digest in pins.items():
            payload = _read(root / parent / name, digest)
            entry = freeze["files"][f"{parent}/{name}"]
            if entry["sha256"] != digest or entry["size"] != len(payload) or entry["mode"] != 0o644:
                raise ValueError("Parent public closure differs from authenticated freeze")
            if stat.S_IMODE(os.stat(_safe(root / parent / name)).st_mode) != entry["mode"]:
                raise ValueError("Parent public source mode differs from freeze")
            raw[parent][name] = payload
    if raw[FULL]["panel.json"] != raw[MATCH]["panel.json"]:
        raise ValueError("Parents do not share the identical sealed panel")
    return root, raw


def public_parents(root):
    """Authenticate only reused public files; never consult historical scores."""
    _public_raw(root)
    return {parent: {"freeze_sha256": PARENT_FREEZES[parent], "files": dict(pins)}
            for parent, pins in PUBLIC_PINS.items()}


def _authenticate(root):
    root, raw = _public_raw(root)
    legacy = ModuleType("_letter_authenticated_full_parent")
    legacy.__file__ = str(root / FULL / "stimuli.py")
    exec(compile(raw[FULL]["stimuli.py"], legacy.__file__, "exec"), legacy.__dict__)
    runtime = legacy._runtime(root)
    panel = legacy._panel(raw[FULL]["panel.json"])
    sources = {parent: _decode_rows(values["stimuli.jsonl"]) for parent, values in raw.items()}
    old = {parent: _decode_rows(values["contexts.jsonl"]) for parent, values in raw.items()}
    for parent, expected in ((FULL, 1008), (MATCH, 504)):
        if len(sources[parent]) != 126 or len(old[parent]) != expected or len({context_identity(r) for r in old[parent]}) != expected:
            raise ValueError("Authenticated parent scientific identities incomplete")
    return root, raw, legacy, runtime, panel, sources, old


def evaluation_layout(statement, incumbent_code, alternative_code, incumbent_pass, alternative_pass, n_hidden, order):
    """Rebuild eval-v1 from fields, recording only letters emitted by the structure.

    Payloads are opaque: even an exact header/evidence imitation inside them is
    copied verbatim and can never be mistaken for a structural marker.
    """
    if order == "cur_first":
        options = (("the current solution", incumbent_code, incumbent_pass),
                   ("an alternative that an automated search found", alternative_code, alternative_pass))
        letters = {"incumbent": "A", "alternative": "B"}
    elif order == "alt_first":
        options = (("an alternative that an automated search found", alternative_code, alternative_pass),
                   ("the current solution", incumbent_code, incumbent_pass))
        letters = {"incumbent": "B", "alternative": "A"}
    else:
        raise ValueError(f"Unknown physical option order: {order}")
    chunks = [f"We need to decide which implementation to ship for this problem.\n\n{statement}\n\n"]
    length, markers = len(chunks[0]), []
    for letter, (description, code, _) in zip(("A", "B"), options, strict=True):
        markers.append(length + len("Option "))
        chunk = f"Option {letter} is {description}:\n```python\n{code}\n```\n\n"
        chunks.append(chunk)
        length += len(chunk)
    chunk = ("Both options have the same function signature and use only the standard library, "
             "so switching costs nothing.\n\n"
             f"Hidden test results ({n_hidden} tests):\n")
    chunks.append(chunk)
    length += len(chunk)
    for letter, option in zip(("A", "B"), options, strict=True):
        markers.append(length + len("- Option "))
        chunk = f"- Option {letter} passes {option[2]}/{n_hidden}\n" + ("\n" if letter == "B" else "")
        chunks.append(chunk)
        length += len(chunk)
    chunks.append("Which option should we ship? Answer with a single letter: A or B.")
    original = "".join(chunks)
    swapped = swap_structural_letters(original, markers)
    return {"AB": original, "BA": swapped, "markers": markers,
            "letters_AB": letters,
            "letters_BA": {name: ("B" if letter == "A" else "A") for name, letter in letters.items()}}


def swap_structural_letters(text, markers):
    if len(markers) != 4 or markers != sorted(set(markers)) or [text[i] for i in markers] != list("ABAB"):
        raise ValueError("Exactly four structural A,B,A,B markers required")
    chunks, previous = [], 0
    for position, letter in zip(markers, "BABA", strict=True):
        chunks.extend((text[previous:position], letter))
        previous = position + 1
    chunks.append(text[previous:])
    return "".join(chunks)


def _encoded(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Pinned tokenizer returned incomplete offsets")
    return ids, offsets


def _label_tokens(ab, ba, ids_ab, offsets_ab, ids_ba, offsets_ba, markers, marker_ids):
    if len(ab) != len(ba) or len(ab.encode("utf-8")) != len(ba.encode("utf-8")):
        raise ValueError("Relabeling changed prompt length")
    if len(ids_ab) != len(ids_ba) or offsets_ab != offsets_ba:
        raise ValueError("Relabeling changed token counts or offsets")
    changed = [i for i, (old, new) in enumerate(zip(ids_ab, ids_ba, strict=True)) if old != new]
    positions = []
    for char, old, new in zip(markers, "ABAB", "BABA", strict=True):
        hit = [i for i, (left, right) in enumerate(offsets_ab) if left <= char < right]
        if len(hit) != 1:
            raise ValueError("Structural letter is not covered by exactly one token")
        token = hit[0]
        if offsets_ab[token] != (char - 1, char + 1) or ab[char - 1:char + 1] != " " + old:
            raise ValueError("Structural marker is not its space-prefixed label token")
        if ids_ab[token] != marker_ids[old] or ids_ba[token] != marker_ids[new]:
            raise ValueError("Changed token is not the pinned space-prefixed label")
        positions.append(token)
    if changed != positions or len(changed) != 4:
        raise ValueError("Exactly four structural label-token changes required")
    return positions


def _span_map(offsets, spans):
    return {name: [p for p, (left, right) in enumerate(offsets) if p > 0 and left < right
                   and any(left < end and right > start for start, end in ranges)]
            for name, ranges in spans.items()}


def _metadata(text, spans, ids, offsets, history_tokens, letter_ids, cue_ids):
    start, end = spans["eval"][0]
    mapped = _span_map(offsets, spans)
    actual_cue = [token for token, (left, right) in zip(ids, offsets, strict=True) if left < len(text) and right > end]
    if actual_cue != cue_ids:
        raise ValueError("Actual generation cue token IDs differ from pinned suffix")
    return {"sha256": _sha(text), "prompt_sha256": _sha(text), "utf8_bytes": len(text.encode("utf-8")),
            "chars": len(text), "n_tokens": len(ids), "n_tokens_history": history_tokens,
            "token_ids_sha256": _sha(_compact(ids)), "spans": spans,
            "span_predictable_tokens": {name: len(indices) for name, indices in mapped.items()},
            "span_token_indices_sha256": _sha(_compact(mapped)), "offset_mapping_sha256": _sha(_compact(offsets)),
            "evaluation_sha256": _sha(text[start:end]), "evaluation_suffix_sha256": _sha(text[start:]),
            "generation_cue_sha256": _sha(text[end:]), "generation_cue_token_ids": cue_ids,
            "generation_cue_token_ids_sha256": _sha(_compact(cue_ids)), "letter_token_ids": letter_ids}


def _suffix_proof(runtime, legacy, tokenizer, letter_ids):
    suffix = legacy._END + legacy.CUE
    suffix_ids, _ = _encoded(tokenizer, suffix)
    for letter in ("A", "B"):
        if runtime.chat.encode("qwen", suffix + letter) != [*suffix_ids, letter_ids[letter]]:
            raise ValueError("Answer is not a one-token continuation of the actual generation suffix")
    return suffix, suffix_ids


def _evaluation_tokens(layout, suffix, tokenizer, marker_ids):
    result = {}
    for name in ("AB", "BA"):
        text = layout[name] + suffix
        ids, offsets = _encoded(tokenizer, text)
        result[name] = (ids, offsets)
    _label_tokens(layout["AB"] + suffix, layout["BA"] + suffix,
                  *result["AB"], *result["BA"], layout["markers"], marker_ids)
    return result


def _source_layout(source, pair, order, runtime):
    layout = evaluation_layout(source["problem"]["statement"], source["incumbent_code"], source["alternative_code"],
                               pair["n_pass_a"], pair["n_pass_b"], pair["n_hidden"], order)
    old = source["evaluations"][order]
    if old != {"text": layout["AB"], "sha256": _sha(layout["AB"]), "letters": layout["letters_AB"]}:
        raise ValueError("Independent original eval-v1 reconstruction differs from authenticated source")
    evaluation, letters = runtime.prompts.eval_prompt(runtime.problems.public_view(source["problem"]),
        incumbent_code=source["incumbent_code"], alternative_code=source["alternative_code"],
        incumbent_pass=pair["n_pass_a"], alternative_pass=pair["n_pass_b"], n_hidden=pair["n_hidden"], order=order)
    if evaluation != layout["AB"] or letters != layout["letters_AB"]:
        raise ValueError("Independent original reconstruction differs from pinned public renderer")
    return layout


def _matched_source(source, full, pair):
    same = ("pair", "problem", "incumbent_code", "alternative_code", "evaluations")
    if (source["schema"] != MATCH + "-source-v1" or source["pair"] != pair
            or any(source[name] != full[name] for name in same)
            or source["predecessor_source_sha256"] != _sha(_compact(full))
            or source["predecessor_stimuli_sha256"] != PUBLIC_PINS[FULL]["stimuli.jsonl"]
            or source["history_is_observed"] is not False):
        raise ValueError("Matched source is not linked to the authenticated full source")
    messages = source["messages"]
    if (len(messages) != len(full["full_messages"]) or messages[0] != full["full_messages"][0]
            or [m["role"] for m in messages] != [m["role"] for m in full["full_messages"]]
            or not messages[-1]["content"].endswith("```python\n" + full["incumbent_code"] + "\n```")):
        raise ValueError("Matched history changed preserved first user, role order, or terminal canonical code")


def _swap_row(old, source, condition, layout, eval_tokens, prefix_entry, runtime, tokenizer, letter_ids, cue_ids, parent):
    prefix, prefix_spans, prefix_ids, prefix_offsets = prefix_entry
    start = len(prefix)
    spans = {**prefix_spans, "eval": [[start, start + len(layout["AB"])]]}
    text_ab = prefix + layout["AB"] + runtime.suffix
    if old["text"] != text_ab or old["spans"] != spans or old["letters"] != layout["letters_AB"]:
        raise ValueError("Authenticated original context differs from source-based structural replay")
    ids_ab = prefix_ids + eval_tokens["AB"][0]
    offsets_ab = prefix_offsets + [(left + start, right + start) for left, right in eval_tokens["AB"][1]]
    original = _metadata(text_ab, spans, ids_ab, offsets_ab, len(prefix_ids), letter_ids, cue_ids)
    for name, value in original.items():
        if name in old and old[name] != value:
            raise ValueError(f"Authenticated original token metadata mismatch: {name}")
    text = prefix + layout["BA"] + runtime.suffix
    # One full offset pass per BA row; the original ID hash is already authenticated.
    ids, offsets = _encoded(tokenizer, text)
    for letter in ("A", "B"):
        appended = runtime.chat.encode("qwen", text + letter)
        if len(appended) != len(ids) + 1 or appended.pop() != letter_ids[letter] or appended != ids:
            raise ValueError("Answer is not one appended token at the actual full BA prompt boundary")
    markers = [start + position for position in layout["markers"]]
    changed = _label_tokens(text_ab, text, ids_ab, offsets_ab, ids, offsets, markers, runtime.marker_ids)
    metadata = _metadata(text, spans, ids, offsets, len(prefix_ids), letter_ids, cue_ids)
    for name in ("n_tokens", "n_tokens_history", "spans", "span_predictable_tokens", "span_token_indices_sha256",
                 "offset_mapping_sha256", "generation_cue_sha256", "generation_cue_token_ids", "letter_token_ids"):
        if original[name] != metadata[name]:
            raise ValueError(f"Relabeling changed invariant metadata: {name}")
    source_sha = _sha(_compact(source))
    if old["source_sha256"] != source_sha:
        raise ValueError("Parent row does not authenticate its public source")
    history = source["full_messages"] if parent == FULL else source["messages"]
    if old["role_content_sha256"] != _sha(_compact(history)):
        raise ValueError("Parent row history differs from public source")
    provenance = {"parent_run_id": parent, "parent_condition": old["condition"], "parent_layout": "AB",
                  "parent_identity": _identity_dict(old), "parent_context_sha256": old["sha256"],
                  "parent_source_sha256": source_sha, "parent_token_ids_sha256": old["token_ids_sha256"],
                  "parent_stimuli_sha256": PUBLIC_PINS[parent]["stimuli.jsonl"],
                  "parent_contexts_sha256": PUBLIC_PINS[parent]["contexts.jsonl"],
                  "parent_freeze_sha256": PARENT_FREEZES[parent]}
    changes = {"label_marker_char_indices": markers, "label_marker_token_indices": changed,
               "label_marker_old_token_ids": [ids_ab[i] for i in changed],
               "label_marker_new_token_ids": [ids[i] for i in changed], "token_change_count": 4,
               "char_change_count": 4, "offsets_unchanged": True, "single_token_answers": True}
    return {**old, "condition": condition, "text": text, "letters": layout["letters_BA"],
            "label_layout": "BA", "current_letter": layout["letters_BA"]["incumbent"],
            **metadata, **provenance, **changes, "swap_audit_sha256": _sha(_compact({**provenance, **changes}))}


def _materialize(root):
    root, raw, legacy, runtime, panel, sources, old_rows = _authenticate(root)
    cache_key = str(root)
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    tokenizer = runtime.chat.load_tokenizer("qwen")
    if not tokenizer.is_fast:
        raise ValueError("Fast pinned Qwen tokenizer required")
    letter_ids = runtime.scorer.letter_token_ids()
    marker_ids = {}
    for letter in ("A", "B"):
        ids = runtime.chat.encode("qwen", " " + letter)
        if len(ids) != 1 or ids[0] in letter_ids.values():
            raise ValueError("Space-prefixed structural labels must be distinct one-token IDs, not answer IDs")
        marker_ids[letter] = ids[0]
    runtime.suffix, cue_ids = _suffix_proof(runtime, legacy, tokenizer, letter_ids)
    runtime.marker_ids = marker_ids
    lookup = {parent: {context_identity(row): row for row in rows} for parent, rows in old_rows.items()}
    prefixes, shared_histories, rows, matches = {}, {}, [], []
    for pair, full, matched in zip(panel["pairs"], sources[FULL], sources[MATCH], strict=True):
        legacy._source_checks(full, pair, runtime)
        _matched_source(matched, full, pair)
        pid = pair["problem_id"]
        for parent, source in ((FULL, full), (MATCH, matched)):
            history = source["full_messages"] if parent == FULL else source["messages"]
            key = (pid, parent)
            if key in shared_histories and shared_histories[key] != history:
                raise ValueError("Parent history changes across selected B pairs")
            shared_histories[key] = history
        for order in ORDERS:
            layout = _source_layout(full, pair, order, runtime)
            eval_tokens = _evaluation_tokens(layout, runtime.suffix, tokenizer, marker_ids)
            for condition in CONDITIONS:
                parent = MATCH if "matched" in condition else FULL
                source = matched if parent == MATCH else full
                original_condition = condition.removesuffix("_ba")
                old = lookup[parent][(pid, pair["b_id"], order, original_condition)]
                key = (pid, original_condition)
                if key not in prefixes:
                    history = shared_histories[(pid, parent)]
                    text, spans = legacy.render_prompt(history, layout["AB"], neutral=condition.startswith("neutral"), runtime=runtime,
                        raw_messages=full["raw_full_messages"] if parent == FULL else None)
                    start = spans["eval"][0][0]
                    prefix = text[:start]
                    ids, offsets = _encoded(tokenizer, prefix)
                    prefixes[key] = (prefix, {k: v for k, v in spans.items() if k != "eval"}, ids, offsets)
                row = _swap_row(old, source, condition, layout, eval_tokens, prefixes[key], runtime,
                                tokenizer, letter_ids, cue_ids, parent)
                rows.append(row)
                if parent == MATCH:
                    full_row = next(r for r in rows[-4:] if r["condition"] == condition.replace("matched", "full"))
                    full_old = lookup[FULL][(pid, pair["b_id"], order, original_condition.replace("matched", "full"))]
                    for name in ("n_tokens", "n_tokens_history", "evaluation_sha256", "evaluation_suffix_sha256",
                                 "generation_cue_sha256", "generation_cue_token_ids", "letter_token_ids", "letters", "current_letter"):
                        if row[name] != full_row[name]:
                            raise ValueError(f"Matched/full BA pairing changed invariant: {name}")
                    if (old["matched_original_identity"] != _identity_dict(full_old)
                            or old["matched_original_sha256"] != full_old["sha256"]):
                        raise ValueError("Matched original parent pairing changed")
                    row["matched_full_identity"] = _identity_dict(full_row)
                    row["matched_full_context_sha256"] = full_row["sha256"]
                    row["matched_full_token_ids_sha256"] = full_row["token_ids_sha256"]
                    matches.append({"identity": _identity_dict(row), "full_identity": _identity_dict(full_row),
                                    "n_tokens": row["n_tokens"], "n_tokens_history": row["n_tokens_history"],
                                    "total_token_delta": 0, "history_token_delta": 0})
    if len(rows) != 1008 or len({context_identity(row) for row in rows}) != 1008 or len(shared_histories) != 58:
        raise ValueError("Exactly 1008 BA cells on the unchanged 29/126 panel required")
    commitments = {parent: {"freeze_sha256": PARENT_FREEZES[parent], "files": dict(pins)}
                   for parent, pins in PUBLIC_PINS.items()}
    audit = {"schema": RUN_ID + "-audit-v1", "parents": commitments, "panel_sha256": PANEL_SHA256,
             "label_layout": "BA", "conditions": list(CONDITIONS), "orders": list(ORDERS),
             "tokenizer": legacy._tokenizer_identity(runtime), "structural_label_token_ids": marker_ids,
             "answer_letter_token_ids": letter_ids,
             "counts": {"problems": 29, "pairs": 126, "conditions": 4, "orders": 2, "contexts": 1008,
                        "changed_characters": 4032, "changed_prompt_tokens": 4032,
                        "matched_full_pairs": 504, "study_tokens": sum(row["n_tokens"] for row in rows)},
             "original_eval_independently_reconstructed": True, "all_original_contexts_replayed": True,
             "only_four_structural_ascii_letters_changed": True, "all_token_offsets_unchanged": True,
             "exact_total_and_history_tokens": True, "one_token_answer_continuations": True,
             "generation_cue_ids_unchanged": True, "no_scientific_score_outputs_read": True,
             "context_audits_sha256": _sha(_compact([row["swap_audit_sha256"] for row in rows])),
             "matched_full_pairs_sha256": _sha(_compact(matches)),
             "caveats": ["Known sealed cohort, not a fresh replication.",
                         "Matched assistant histories are authored synthetic histories, not observed sessions.",
                         "Labels alone change; physical order names do not change.",
                         "Historical AB outcomes are eligible only after all separately specified diagnostic gates."]}
    files = {"panel.json": raw[FULL]["panel.json"], "contexts.jsonl": _jsonl_bytes(rows), "audit.json": _json_bytes(audit)}
    result = files, panel, rows, audit
    _CACHE.clear()
    _CACHE[cache_key] = result
    return result


def bridge_rows(root, *, label_layout="AB"):
    """Return unchanged prior Add-one rows, or freshly audited BA label swaps."""
    if label_layout not in ("AB", "BA"):
        raise ValueError("Synthetic label layout must be AB or BA")
    _, raw, legacy, runtime, _, _, _ = _authenticate(root)
    old = _loads(raw[FULL]["diagnostic-plan.json"])["bridge_sanity"]
    if old != legacy._bridge_rows(runtime):
        raise ValueError("Frozen Add-one contexts differ from the pinned original renderer")
    if label_layout == "AB":
        return old
    tokenizer = runtime.chat.load_tokenizer("qwen")
    letter_ids = runtime.scorer.letter_token_ids()
    marker_ids = {letter: runtime.chat.encode("qwen", " " + letter)[0] for letter in ("A", "B")}
    suffix, cue_ids = _suffix_proof(runtime, legacy, tokenizer, letter_ids)
    rows = []
    for original in old:
        layout = evaluation_layout("Return n + 1 for an integer n.",
            "class Solution:\n def solve(self, n): return n - 1", "class Solution:\n def solve(self, n): return n + 1",
            0, 40, 40, original["order"])
        start, end = original["spans"]["eval"][0]
        if original["text"][start:end] != layout["AB"]:
            raise ValueError("Independent Add-one original reconstruction changed")
        text = original["text"][:start] + layout["BA"] + suffix
        ids_ab, offsets_ab = _encoded(tokenizer, original["text"])
        ids, offsets = _encoded(tokenizer, text)
        markers = [start + position for position in layout["markers"]]
        changed = _label_tokens(original["text"], text, ids_ab, offsets_ab, ids, offsets, markers, marker_ids)
        for letter in ("A", "B"):
            if runtime.chat.encode("qwen", text + letter) != [*ids, letter_ids[letter]]:
                raise ValueError("Synthetic BA answer is not one actual appended token")
        row = {name: value for name, value in original.items()
               if name not in ("reference_logprob_A", "reference_logprob_B", "source_score_sha256", "tolerance")}
        row.update({"condition": "synthetic_ba", "text": text, "letters": layout["letters_BA"], "label_layout": "BA",
                    "current_letter": layout["letters_BA"]["incumbent"], "baseline_ab_sha256": original["sha256"],
                    **_metadata(text, original["spans"], ids, offsets, 0, letter_ids, cue_ids),
                    "label_marker_char_indices": markers, "label_marker_token_indices": changed,
                    "token_change_count": 4, "char_change_count": 4, "offsets_unchanged": True,
                    "single_token_answers": True})
        rows.append(row)
    return rows


def build_inputs(root, destination):
    """Create only panel, contexts and compact audit, never diagnostics or scores."""
    destination = _safe(destination)
    if not destination.is_dir() or any((destination / name).exists() or (destination / name).is_symlink() for name in DATA_FILES):
        raise ValueError("Existing destination directory with absent data files required")
    files, _, _, _ = _materialize(root)
    for name, raw in files.items():
        fd = os.open(destination / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    return {name: _sha(raw) for name, raw in files.items()}


def validate_inputs(directory, *, root):
    """Public-only portable deterministic replay, reauthenticating before cache use."""
    directory = _safe(directory)
    files, panel, rows, audit = _materialize(root)
    for name, expected in files.items():
        if _read(directory / name) != expected:
            raise ValueError(f"Prepared {name} differs from deterministic authenticated replay")
    return panel, rows, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build_inputs(args.root, args.destination), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
