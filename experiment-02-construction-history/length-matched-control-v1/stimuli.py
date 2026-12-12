"""Offline, outcome-blind, exact-length replacement histories for the sealed panel."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from types import ModuleType

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("USE_TORCH", "0")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

RUN_ID = "length-matched-control-v1"
PREDECESSOR = "replication-final-code-score-v1"
PREDECESSOR_FREEZE_SHA256 = "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972"
PUBLIC_PINS = {
    "stimuli.py": "ecf423cf84a4dc0ae591a4c879a4caeea9fa4e652be658cafb519d9a60a4fbea",
    "panel.json": "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c",
    "stimuli.jsonl": "0bfe2036fbab2ff320489f459a0dd34ff576796d2da2cbf13e14c703f80cb90c",
    "contexts.jsonl": "993d2b013ed76eebdf82f18e74cd173e4e4a6cdac8893541f72a5a4618b6c4fe",
}
CONDITIONS = ("native_matched", "neutral_matched")
ORDERS = ("cur_first", "alt_first")
DATA_FILES = ("panel.json", "stimuli.jsonl", "contexts.jsonl", "audit.json")
ALGORITHM = "pid-sha256-sentence-permutation-first-reachable-subset-v1"
NGRAM_WORDS = 12
_CACHE = {}
_WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_FORBIDDEN = re.compile(
    r"[0-9`<>{}\[\]\\=:_]|\b(?:"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"grade|grades|graded|grading|score|scores|scored|scoring|"
    r"pass|passes|passed|passing|fail|fails|failed|failure|"
    r"correct|incorrect|accuracy|result|results|outcome|outcomes|"
    r"decision|decide|decides|decided|choose|chooses|chosen|choice|choices|"
    r"prefer|prefers|preferred|preference|better|worse|best|worst|"
    r"option|options|candidate|candidates|answer|answers|solution|solutions|"
    r"code|coding|program|programming|algorithm|function|implementation|"
    r"evaluate|evaluation|comparison|ranking|verdict|"
    r"user|assistant|developer|system|prompt|instruction|instructions|"
    r"test|tests|testing|assert|assertion|evidence|hidden|visible|"
    r"input|inputs|output|outputs|expected|return|returns|python|"
    r"token|tokens|model|models|logprob|probability|reasoning"
    r")\b", re.IGNORECASE,
)
_DIRECTIVE = re.compile(r"^(?:please|you|your|we|let|ensure|consider|remember|select|write|read|reply|do|use)\b", re.IGNORECASE)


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


def _authenticate(root):
    """Authenticate the entire reused public closure before executing its renderer."""
    root = _safe(root)
    parent = root / PREDECESSOR
    freeze = _loads(_read(parent / "freeze.json", PREDECESSOR_FREEZE_SHA256))
    raw = {}
    for name, digest in PUBLIC_PINS.items():
        entry = freeze["files"][f"{PREDECESSOR}/{name}"]
        raw[name] = _read(parent / name, digest)
        if entry["sha256"] != digest or entry["size"] != len(raw[name]):
            raise ValueError("Predecessor public closure differs from authenticated freeze")
    legacy = ModuleType("_length_matched_authenticated_predecessor")
    legacy.__file__ = str(parent / "stimuli.py")
    exec(compile(raw["stimuli.py"], legacy.__file__, "exec"), legacy.__dict__)
    runtime = legacy._runtime(root)
    panel = legacy._panel(raw["panel.json"])
    sources = _decode_rows(raw["stimuli.jsonl"])
    old_rows = _decode_rows(raw["contexts.jsonl"])
    if len(sources) != 126 or len(old_rows) != 1008 or len({context_identity(r) for r in old_rows}) != 1008:
        raise ValueError("Authenticated predecessor scientific identities incomplete")
    return root, legacy, runtime, raw, panel, sources, old_rows


def _leakage(texts, *, label):
    """Checks apply only to authored prose, never to preserved task/code/evidence."""
    sentences, ngrams, words_total = set(), set(), 0
    for text in texts:
        if _FORBIDDEN.search(text) or "?" in text or "!" in text:
            raise ValueError(f"{label}: code, role, evidence, number or decision marker")
        if _DIRECTIVE.search(text):
            raise ValueError(f"{label}: instructional sentence")
        words = tuple(word.casefold() for word in _WORD.findall(text))
        normalized = " ".join(words)
        if normalized in sentences:
            raise ValueError(f"{label}: duplicated sentence")
        sentences.add(normalized)
        words_total += len(words)
        for i in range(len(words) - NGRAM_WORDS + 1):
            gram = words[i:i + NGRAM_WORDS]
            if gram in ngrams:
                raise ValueError(f"{label}: duplicated {NGRAM_WORDS}-word ngram")
            ngrams.add(gram)
    # Also check windows crossing selected sentence boundaries.
    joined = tuple(word.casefold() for text in texts for word in _WORD.findall(text))
    cross = set()
    for i in range(len(joined) - NGRAM_WORDS + 1):
        gram = joined[i:i + NGRAM_WORDS]
        if gram in cross:
            raise ValueError(f"{label}: duplicated cross-boundary {NGRAM_WORDS}-word ngram")
        cross.add(gram)
    for width in range(1, 9):
        for start in range(len(joined) - 3 * width + 1):
            unit = joined[start:start + width]
            if unit == joined[start + width:start + 2 * width] == joined[start + 2 * width:start + 3 * width]:
                raise ValueError(f"{label}: repeated adjacent word loop")
    return {"sentences": len(sentences), "words": words_total, "unique_long_ngrams": len(cross),
            "long_ngram_words": NGRAM_WORDS, "duplicate_sentences": 0, "duplicate_long_ngrams": 0,
            "code_role_evidence_number_decision_markers": 0, "instructional_sentence_starts": 0,
            "adjacent_word_loops": 0, "scope": "authored filler only; preserved first user and canonical code excluded"}


def _corpus(raw, encode):
    text = raw.decode("utf-8")
    if not text.endswith("\n") or "\r" in text or "\ufeff" in text:
        raise ValueError("Corpus must be newline-terminated UTF-8 without CR or BOM")
    sentences, cursor, byte_cursor = [], 0, 0
    for match in re.finditer(r"\S[^.!?]*?\.", text):
        if text[cursor:match.start()].strip():
            raise ValueError("Corpus has text outside complete sentences")
        sentence = match.group()
        words = _WORD.findall(sentence)
        if not sentence[0].isupper() or not 5 <= len(words) <= 80 or "\n" in sentence:
            raise ValueError("Corpus requires complete, unbroken descriptive sentences")
        if re.search(r"[^\w\s,;'’\-.]", sentence):
            raise ValueError("Corpus contains unsupported prose punctuation")
        byte_start = byte_cursor + len(text[cursor:match.start()].encode("utf-8"))
        byte_cursor = byte_start + len(sentence.encode("utf-8"))
        sentences.append({"text": sentence, "utf8_span": [byte_start, byte_cursor]})
        cursor = match.end()
    if text[cursor:].strip() or not sentences:
        raise ValueError("Missing complete corpus sentences")
    checks = _leakage([row["text"] for row in sentences], label="corpus")
    deltas = set()
    for row in sentences:
        row["tokens"] = len(encode(row["text"]))
        row["terminated_tokens"] = len(encode(row["text"] + "\n\n"))
        deltas.add(row["terminated_tokens"] - row["tokens"])
    if len(deltas) != 1:
        raise ValueError("Corpus sentence delimiter costs are not uniform; no exact allocation attempted")
    # Newline boundaries are separately verified on actual assembled turns and rendered prompts.
    return sentences, {"sha256": _sha(raw), "utf8_bytes": len(raw), "n_tokens": len(encode(text)),
                       "sentence_delimiter_token_delta": deltas.pop(), "checks": checks}


def _select_sentences(available, sentences, budget, *, identity):
    """Finite positive-weight subset; first reachable sum in the fixed pid permutation."""
    if not isinstance(budget, int) or budget <= 0:
        raise ValueError(f"No-go {identity}: nonpositive authored prose budget {budget}")
    mask = (1 << (budget + 1)) - 1
    reachable, trace = 1, []
    for index in available:
        weight = sentences[index]["terminated_tokens"]
        if weight > budget:
            continue
        trace.append((index, reachable))
        reachable = (reachable | (reachable << weight)) & mask
        if (reachable >> budget) & 1:
            break
    if not (reachable >> budget) & 1:
        raise ValueError(f"No-go {identity}: no exact complete-sentence subset for {budget} tokens; "
                         "expand outcome-blind corpus before freezing, never approximate or drop the history")
    remaining, selected = budget, []
    for index, before in reversed(trace):
        if not (before >> remaining) & 1:
            selected.append(index)
            remaining -= sentences[index]["terminated_tokens"]
    if remaining:
        raise ValueError("Subset reconstruction failed")
    chosen = set(selected)
    return [index for index in available if index in chosen]


def _make_history(source, sentences, corpus_audit, encode, legacy, runtime):
    pid = source["pair"]["problem_id"]
    old = source["full_messages"]
    canonical = source["final_code_messages"][-1]["content"]
    expected_canonical = "```python\n" + source["incumbent_code"] + "\n```"
    if canonical != expected_canonical or source["raw_full_messages"][0] != old[0]:
        raise ValueError(f"No-go {pid}: canonical final code or original first user mismatch")
    available = sorted(range(len(sentences)), key=lambda i: (_sha(f"{RUN_ID}|{pid}|{i}"), i))
    permutation_sha = _sha(_compact(available))
    messages = [dict(old[0])]
    turns, generated = [], []
    for turn, original in enumerate(old[1:], 1):
        target = len(encode(original["content"]))
        final = turn == len(old) - 1
        suffix = "\n\n" + canonical if final else ""
        budget = target - len(encode(canonical)) if final else target + corpus_audit["sentence_delimiter_token_delta"]
        selected = _select_sentences(available, sentences, budget, identity=f"pid={pid} turn={turn}")
        filler_sentences = [sentences[i]["text"] for i in selected]
        filler = "\n\n".join(filler_sentences)
        content = filler + suffix
        achieved = len(encode(content))
        if achieved != target:
            raise ValueError(f"No-go pid={pid} turn={turn}: assembled payload {achieved} != {target}; "
                             "tokenizer boundary is not additive; no approximation permitted")
        chosen = set(selected)
        available = [i for i in available if i not in chosen]
        messages.append({"role": original["role"], "content": content})
        generated.extend(filler_sentences)
        turns.append({"turn": turn, "role": original["role"], "target_payload_tokens": target,
                      "achieved_payload_tokens": achieved, "payload_token_delta": achieved - target,
                      "original_visible_payload_sha256": _sha(original["content"]),
                      "matched_payload_sha256": _sha(content), "filler_sha256": _sha(filler),
                      "filler_char_span": [0, len(filler)], "filler_tokens": len(encode(filler)),
                      "corpus_sentence_indices": selected,
                      "corpus_utf8_spans": [sentences[i]["utf8_span"] for i in selected],
                      "canonical_suffix_sha256": _sha(canonical) if final else None,
                      "canonical_start_chars_in_payload": len(filler) + 2 if final else None,
                      "canonical_start_tokens_in_payload": len(encode(filler + "\n\n")) if final else None,
                      "canonical_payload_tokens": len(encode(canonical)) if final else None})
    checks = _leakage(generated, label=f"pid={pid} generated filler")
    visible, _ = legacy.visible_history(messages, runtime)
    if visible != messages or messages[0] != source["raw_full_messages"][0] or not messages[-1]["content"].endswith(canonical):
        raise ValueError(f"No-go {pid}: template changed matched history or preserved payload")
    return messages, {"problem_id": pid, "turn_count": len(messages), "roles": [m["role"] for m in messages],
                      "first_user_sha256": _sha(messages[0]["content"]), "canonical_final_payload_sha256": _sha(canonical),
                      "role_content_sha256": _sha(_compact(messages)), "pid_permutation_sha256": permutation_sha,
                      "turns": turns, "generated_filler_checks": checks}


def _payload_positions(messages, *, neutral, legacy, encode):
    if neutral:
        prefix = legacy._USER + legacy.NEUTRAL_PREAMBLE
    else:
        prefix = ""
    positions = []
    for turn, message in enumerate(messages):
        prefix += ("[Developer]\n" if message["role"] == "user" else "[Assistant]\n") if neutral else f"<|im_start|>{message['role']}\n"
        start_chars, start_tokens = len(prefix), len(encode(prefix))
        prefix += message["content"]
        positions.append({"turn": turn, "start_chars": start_chars, "end_chars": len(prefix),
                          "start_tokens": start_tokens, "end_tokens": len(encode(prefix))})
        prefix += "\n\n" if neutral else legacy._END
    return positions


def _render_audit(text, spans, runtime, letter_ids, history_cache):
    """Predecessor metadata, with one offsets pass and explicit full suffix checks."""
    tokenizer = runtime.chat.load_tokenizer("qwen")
    if not tokenizer.is_fast:
        raise ValueError("Fast pinned tokenizer required for scorer span metadata")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Token offsets are incomplete")
    for letter in ("A", "B"):
        appended = runtime.chat.encode("qwen", text + letter)
        if len(appended) != len(ids) + 1 or appended.pop() != letter_ids[letter] or appended != ids:
            raise ValueError("Letter is not one appended token at actual matched prompt boundary")
    mapped = {name: [p for p, (left, right) in enumerate(offsets) if p > 0 and left < right
                     and any(left < end and right > start for start, end in ranges)]
              for name, ranges in spans.items()}
    start, end = spans["eval"][0]
    cue_ids = [token for token, (left, right) in zip(ids, offsets, strict=True) if left < len(text) and right > end]
    if cue_ids != runtime.chat.encode("qwen", text[end:]):
        raise ValueError("Actual generation suffix token IDs differ from the pinned standalone suffix")
    history = text[:start]
    if history not in history_cache:
        history_cache[history] = len(runtime.chat.encode("qwen", history))
    return {"sha256": _sha(text), "prompt_sha256": _sha(text), "utf8_bytes": len(text.encode("utf-8")),
            "chars": len(text), "n_tokens": len(ids), "n_tokens_history": history_cache[history],
            "token_ids_sha256": _sha(_compact(ids)), "spans": spans,
            "span_predictable_tokens": {key: len(value) for key, value in mapped.items()},
            "span_token_indices_sha256": _sha(_compact(mapped)), "evaluation_sha256": _sha(text[start:end]),
            "evaluation_suffix_sha256": _sha(text[start:]), "generation_cue_sha256": _sha(text[end:]),
            "generation_cue_token_ids": cue_ids, "generation_cue_token_ids_sha256": _sha(_compact(cue_ids)),
            "letter_token_ids": letter_ids}


def _materialize(root, corpus_path):
    root, legacy, runtime, prior_raw, panel, old_sources, old_rows = _authenticate(root)
    corpus_raw = _read(corpus_path)
    cache_key = (str(root), _sha(corpus_raw))
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    encode = lambda text: runtime.chat.encode("qwen", text)
    sentences, corpus_audit = _corpus(corpus_raw, encode)
    old_lookup = {context_identity(row): row for row in old_rows}
    histories, originals, sources, rows, matches, history_cache = {}, {}, [], [], [], {}
    letter_ids = runtime.scorer.letter_token_ids()
    for pair, old_source in zip(panel["pairs"], old_sources, strict=True):
        legacy._source_checks(old_source, pair, runtime)
        pid = pair["problem_id"]
        shared = {key: old_source[key] for key in ("problem", "raw_full_messages", "full_messages", "incumbent_code", "final_code_messages")}
        if pid not in histories:
            messages, history_audit = _make_history(old_source, sentences, corpus_audit, encode, legacy, runtime)
            for neutral, wrapper in ((False, "native"), (True, "neutral")):
                original_positions = _payload_positions(old_source["full_messages"], neutral=neutral, legacy=legacy, encode=encode)
                matched_positions = _payload_positions(messages, neutral=neutral, legacy=legacy, encode=encode)
                history_audit[f"{wrapper}_payload_positions"] = {"original": original_positions, "matched": matched_positions,
                    "start_token_deltas": [new["start_tokens"] - old["start_tokens"] for old, new in zip(original_positions, matched_positions, strict=True)],
                    "end_token_deltas": [new["end_tokens"] - old["end_tokens"] for old, new in zip(original_positions, matched_positions, strict=True)]}
            histories[pid] = (messages, history_audit)
            originals[pid] = shared
        elif originals[pid] != shared:
            raise ValueError(f"Predecessor history changes across B pairs for {pid}")
        messages, history_audit = histories[pid]
        source = {"schema": RUN_ID + "-source-v1", "pair": pair, "problem": old_source["problem"],
                  "incumbent_code": old_source["incumbent_code"], "alternative_code": old_source["alternative_code"],
                  "messages": messages, "evaluations": old_source["evaluations"],
                  "predecessor_source_sha256": _sha(_compact(old_source)),
                  "predecessor_stimuli_sha256": PUBLIC_PINS["stimuli.jsonl"], "corpus_sha256": corpus_audit["sha256"],
                  "assignment_sha256": _sha(_compact(history_audit)),
                  "history_is_observed": False}
        sources.append(source)
        source_sha = _sha(_compact(source))
        for order in ORDERS:
            evaluation = source["evaluations"][order]
            for condition in CONDITIONS:
                old_condition = condition.replace("_matched", "_full")
                old = old_lookup[(pid, pair["b_id"], order, old_condition)]
                text, spans = legacy.render_prompt(messages, evaluation["text"], neutral=condition.startswith("neutral"), runtime=runtime)
                row = {**{key: pair[key] for key in ("problem_id", "b_id", "target", "margin", "n_hidden", "n_pass_a", "n_pass_b", "source_model")},
                       "condition": condition, "order": order, "letters": evaluation["letters"], "text": text,
                       **_render_audit(text, spans, runtime, letter_ids, history_cache),
                       "incumbent_code_sha256": pair["incumbent_code_sha256"], "alternative_code_sha256": pair["code_sha256"],
                       "role_content_sha256": history_audit["role_content_sha256"], "raw_role_content_sha256": history_audit["role_content_sha256"],
                       "source_sha256": source_sha, "template_payload_changed_turns": [],
                       "matched_original_identity": _identity_dict(old), "matched_original_sha256": old["sha256"],
                       "matched_original_source_sha256": old["source_sha256"],
                       "matched_original_token_ids_sha256": old["token_ids_sha256"],
                       "predecessor_contexts_sha256": PUBLIC_PINS["contexts.jsonl"]}
                for key in ("n_tokens", "n_tokens_history", "evaluation_sha256", "evaluation_suffix_sha256", "generation_cue_sha256", "letters", "letter_token_ids"):
                    if row[key] != old[key]:
                        raise ValueError(f"No-go {context_identity(row)}: {key}={row[key]!r}, authenticated actual-full={old[key]!r}; "
                                         "revise the outcome-blind sentence allocation before freezing, never approximate or omit this cell")
                rows.append(row)
                matches.append({**_identity_dict(row), "original_identity": _identity_dict(old),
                                "original_sha256": old["sha256"], "matched_sha256": row["sha256"],
                                "n_tokens": row["n_tokens"], "n_tokens_history": row["n_tokens_history"],
                                "total_token_delta": row["n_tokens"] - old["n_tokens"],
                                "history_token_delta": row["n_tokens_history"] - old["n_tokens_history"]})
    if len(rows) != 504 or len({context_identity(row) for row in rows}) != 504 or len(histories) != 29:
        raise ValueError("Exactly all 504 new cells and 29 shared histories required")
    audit = {"schema": RUN_ID + "-audit-v1", "algorithm": ALGORITHM,
             "predecessor_freeze_sha256": PREDECESSOR_FREEZE_SHA256, "public_input_sha256": PUBLIC_PINS,
             "outcome_blind_inputs": ["authenticated public panel", "authenticated public histories and contexts", "authored corpus"],
             "no_scientific_score_outputs_read": True, "corpus": corpus_audit, "tokenizer": legacy._tokenizer_identity(runtime),
             "counts": {"problems": 29, "pairs": 126, "conditions": 2, "orders": 2, "contexts": 504,
                        "study_tokens": sum(row["n_tokens"] for row in rows)},
             "exact_total_and_history_tokens": True, "all_mutable_payload_turns_exact": True,
             "same_visible_messages_across_wrappers_and_all_pairs_orders": True,
             "histories": [histories[pid][1] for pid in sorted(histories)], "context_matches": matches,
             "caveats": ["Known sealed cohort, not a fresh replication.",
                         "Authored assistant history is synthetic, not an observed session.",
                         "This control does not identify pure length, content, or ownership effects.",
                         "Per-turn token lengths and audited boundary positions do not preserve the timing or semantics of removed reasoning.",
                         "Canonical A is at the suffix of the final assistant; no filler follows its closing fence.",
                         "Prior full comparators require the separately specified cross-session bridge gates."]}
    files = {"panel.json": prior_raw["panel.json"], "stimuli.jsonl": _jsonl_bytes(sources),
             "contexts.jsonl": _jsonl_bytes(rows), "audit.json": _json_bytes(audit)}
    result = (files, panel, rows, audit)
    _CACHE.clear()
    _CACHE[cache_key] = result
    return result


def _corpus_path(directory):
    candidate = _safe(directory) / "corpus.txt"
    if candidate.exists() or candidate.is_symlink():
        return candidate
    return Path(__file__).parent / "corpus.txt"


def build_inputs(root, destination):
    """Create only the four public input files; no diagnostic or score file access."""
    destination = _safe(destination)
    if not destination.is_dir() or any((destination / name).exists() or (destination / name).is_symlink() for name in DATA_FILES):
        raise ValueError("Existing destination directory with absent data files required")
    files, _, _, _ = _materialize(root, _corpus_path(destination))
    for name, raw in files.items():
        fd = os.open(destination / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    return {name: _sha(raw) for name, raw in files.items()}


def validate_inputs(directory, *, root):
    """Portable public-only replay; cache only after reauthenticating pinned inputs."""
    directory = _safe(directory)
    files, panel, rows, audit = _materialize(root, _corpus_path(directory))
    for name, expected in files.items():
        if _read(directory / name) != expected:
            raise ValueError(f"Prepared {name} differs from deterministic authenticated replay")
    return panel, rows, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    result = build_inputs(args.root, args.prepare) if args.prepare else validate_inputs(args.verify, root=args.root)[2]
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
