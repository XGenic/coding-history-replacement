"""Offline, create-only Phase 1 prompt preview; never a scorer or executor."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

# Both commands are offline and --verify must not write Python bytecode either.
sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
_SCRIPT = Path(os.path.abspath(__file__))
_PHASE = _SCRIPT.parent
_BASE = _PHASE.parent
MANIFEST_SHA256 = "c82c7fcf4b9a2ec4a1ba68ff3130e48dd726bbd5aa060dca69d338988fed1002"
CONTEXTS_SHA256 = "82dfe8b62c635031d7e5aaf2c4554d40d6aa389ad0d7732a4829bd24b6b320d3"
CONDITIONS = ("native_stripped", "neutral_full", "neutral_stripped")
ORDERS = ("cur_first", "alt_first")
MASK_PATHS = ("masks/part-1.json", "masks/part-2.json")
NEUTRAL_PREAMBLE = "The following is a log of an earlier coding session.\n\n<log>\n"
_USER = "<|im_start|>user\n"
_END = "<|im_end|>\n"
_TAIL = _END + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*?)(?:\r?\n)?$")
_CODE = re.compile(
    r"^(?:#|@|(?:async\s+)?(?:def|class|for|while|if|elif|else|try|except|finally|with|"
    r"return|yield|raise|assert|import|from|pass|break|continue|del|global|nonlocal)\b|"
    r"(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[[^\n]*?\])*)\s*(?:\(|(?:\*\*|//|<<|>>|[+*/%&|^:-])?=(?!=))|"
    r"[\[\]{}()]\s*[,;:]?\s*$|(?:>>>|\.\.\.)\s|Traceback\b|File\s+\"|"
    r"(?:RETURN|FOR|IF|ELSE|WHILE|SET|INPUT|OUTPUT)\b|[A-Za-z_]\w*\s*<-|"
    r"(?:Input|Output|Expected|Actual|Status|Visible tests?|Test case \d+|Compilation failed)\s*[:=]|"
    r"(?:\w*(?:Error|Exception))\s*:)",
)


def _safe_path(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    for component in (*reversed(path.parents), path):
        if component.is_symlink():
            raise ValueError(f"Symlinks are forbidden: {component}")
    return path


def _read(path: Path) -> bytes:
    path = _safe_path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular file: {path}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


_safe_path(_SCRIPT)
_safe_path(_BASE / "feasibility-v4")
_safe_path(_BASE / "src")
sys.path.insert(0, str(_BASE / "feasibility-v4"))
import score_inputs  # noqa: E402; public portable validator, no model construction
from exp02 import chat, scorer  # noqa: E402
from exp02.contexts import visible_content  # noqa: E402
from exp02.prompts import third_party_log  # noqa: E402


def _sha(value: bytes | str) -> str:
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _loads(value: bytes) -> object:
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = item
        return result

    def reject(value):
        raise ValueError(f"Non-JSON constant: {value}")

    return json.loads(value, object_pairs_hook=pairs, parse_constant=reject)


def protected_lines(source: str) -> set[int]:
    """Conservative machine guard, not a classifier proving prose/code separation."""
    protected = set()
    fence = None
    for number, line in enumerate(source.splitlines(keepends=True), 1):
        match = _FENCE.match(line)
        if fence is not None:
            protected.add(number)
            if match and match[1][0] == fence[0] and len(match[1]) >= fence[1] and not match[2].strip():
                fence = None
            continue
        if match:
            protected.add(number)
            fence = (match[1][0], len(match[1]))
            continue
        if "`" in line or (line.strip() and (line.startswith(("    ", "\t")) or _CODE.match(line.lstrip()))):
            protected.add(number)
    return protected


def apply_mask(source: str, mask: dict) -> tuple[str, dict]:
    """Apply authenticated, 1-based inclusive whole-logical-line deletions only."""
    if not isinstance(source, str) or not source or visible_content("qwen", "assistant", source) != source:
        raise ValueError("Source assistant content must be nonempty and Qwen-visible canonical")
    if not isinstance(mask, dict) or set(mask) != {"source_sha256", "remove_lines"}:
        raise ValueError("Each mask must contain exactly source_sha256 and remove_lines")
    if mask["source_sha256"] != _sha(source):
        raise ValueError("Mask source SHA256 differs from the entire visible assistant turn")
    lines = source.splitlines(keepends=True)
    ranges = mask["remove_lines"]
    if not isinstance(ranges, list):
        raise ValueError("Mask ranges must be a list")
    removed = set()
    previous = 0
    protected = protected_lines(source)
    for interval in ranges:
        if (not isinstance(interval, list) or len(interval) != 2
                or any(type(value) is not int for value in interval)):
            raise ValueError("Mask range endpoints must be integer pairs")
        lo, hi = interval
        if not previous < lo <= hi <= len(lines):
            raise ValueError("Mask ranges must be sorted, disjoint and in bounds")
        selected = range(lo, hi + 1)
        if any(number in protected for number in selected):
            raise ValueError("Mask deletes fenced/backtick-bearing/obvious-code or failed-attempt content")
        removed.update(selected)
        previous = hi
    retained = [(number, line) for number, line in enumerate(lines, 1) if number not in removed]
    # Only whitespace-only outer logical lines and the final line terminator go.
    # Do not use strip()/lstrip()/rstrip(): significant indentation must survive.
    first, last = 0, len(retained)
    while first < last and not retained[first][1].strip():
        first += 1
    while last > first and not retained[last - 1][1].strip():
        last -= 1
    boundary_lines = first + len(retained) - last
    output = "".join(line for _, line in retained[first:last])
    if output.endswith("\r\n"):
        output = output[:-2]
    elif output and output[-1] in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029":
        output = output[:-1]
    if not output or visible_content("qwen", "assistant", output) != output:
        raise ValueError("Stripped assistant content is empty or not Qwen-visible canonical; stop")
    mask_chars = sum(len(lines[number - 1]) for number in removed)
    mask_bytes = sum(len(lines[number - 1].encode("utf-8")) for number in removed)
    source_bytes, output_bytes = len(source.encode("utf-8")), len(output.encode("utf-8"))
    removed_chars = len(source) - len(output)
    stats = {
        "source_sha256": _sha(source), "stripped_sha256": _sha(output),
        "source_lines": len(lines), "source_chars": len(source), "source_utf8_bytes": source_bytes,
        "stripped_lines": last - first, "stripped_chars": len(output), "stripped_utf8_bytes": output_bytes,
        "mask_removed_lines": len(removed), "mask_removed_chars": mask_chars, "mask_removed_utf8_bytes": mask_bytes,
        "boundary_removed_lines": boundary_lines,
        "boundary_removed_chars": removed_chars - mask_chars,
        "boundary_removed_utf8_bytes": source_bytes - output_bytes - mask_bytes,
        "removed_lines": len(removed) + boundary_lines, "removed_chars": removed_chars,
        "removed_utf8_bytes": source_bytes - output_bytes,
        "removed_char_fraction": removed_chars / len(source),
        "unchanged": output == source, "no_op": output == source,
        "light_mask": removed_chars / len(source) < 0.10,
    }
    return output, stats


def load_masks(phase: Path, sources: dict[str, list[str]]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    histories = {}
    pins = {}
    for relative in MASK_PATHS:
        content = _read(phase / relative)
        pins[relative] = _sha(content)
        part = _loads(content)
        if (not isinstance(part, dict) or set(part) != {"schema", "histories"}
                or part["schema"] != "phase1-prose-mask-v1" or not isinstance(part["histories"], dict)):
            raise ValueError("Invalid phase1-prose-mask-v1 ledger")
        if not part["histories"]:
            raise ValueError("Both mask parts must cover at least one problem")
        for pid, turns in part["histories"].items():
            if pid in histories or pid not in sources:
                raise ValueError("Mask parts must cover every problem exactly once, with no extra IDs")
            if not isinstance(turns, list) or len(turns) != len(sources[pid]):
                raise ValueError("Mask ledger must exhaustively cover every assistant turn in order")
            for source, mask in zip(sources[pid], turns, strict=True):
                apply_mask(source, mask)
            histories[pid] = turns
    if histories.keys() != sources.keys():
        raise ValueError("Mask coverage is incomplete")
    return histories, pins


def native_history(row: dict, rounds: int) -> list[dict]:
    start, _ = score_inputs._spans(row)
    intervals = row["spans"]["history_assistant"]
    if len(intervals) != rounds:
        raise ValueError("Incorrect native assistant-turn count")
    messages = []
    cursor = 0
    bridge = _END + "<|im_start|>assistant\n"
    for left, right in intervals:
        user_end = left - len(bridge)
        if (not row["text"].startswith(_USER, cursor) or user_end < cursor + len(_USER)
                or row["text"][user_end:left] != bridge or row["text"][right:right + len(_END)] != _END):
            raise ValueError("Invalid native user/assistant span boundaries")
        messages.extend((
            {"role": "user", "content": row["text"][cursor + len(_USER):user_end]},
            {"role": "assistant", "content": row["text"][left:right]},
        ))
        cursor = right + len(_END)
    if row["text"][cursor:start] != _USER:
        raise ValueError("Native history has extra or shifted turns")
    for message in messages:
        if not message["content"] or visible_content("qwen", message["role"], message["content"]) != message["content"]:
            raise ValueError("Saved visible history is empty or not canonical")
    return messages


def neutral_log(messages: list[dict]) -> tuple[str, list[list[int]]]:
    chunks = [NEUTRAL_PREAMBLE]
    length = len(NEUTRAL_PREAMBLE)
    spans = []
    for message in messages:
        if message["role"] not in {"user", "assistant"}:
            raise ValueError("Unexpected history role")
        label = "[Developer]\n" if message["role"] == "user" else "[Assistant]\n"
        chunks.extend((label, message["content"], "\n\n"))
        length += len(label)
        if message["role"] == "assistant":
            spans.append([length, length + len(message["content"])])
        length += len(message["content"]) + 2
    chunks.append("</log>\n\n")
    return "".join(chunks), spans


def payload_fingerprint(messages: list[dict]) -> str:
    return _sha(_json_bytes(messages))


def render_prompt(messages: list[dict], evaluation: str, suffix: str, *, neutral: bool) -> tuple[str, dict]:
    if suffix != evaluation + _TAIL:
        raise ValueError("Frozen evaluation suffix/generation cue changed")
    if neutral:
        log, local_spans = neutral_log(messages)
        text = chat.render("qwen", [{"role": "user", "content": log + evaluation}], add_generation_prompt=True)
        expected_prefix = _USER + log
        assistant_spans = [[len(_USER) + left, len(_USER) + right] for left, right in local_spans]
    else:
        text = chat.render("qwen", [*messages, {"role": "user", "content": evaluation}], add_generation_prompt=True)
        chunks = []
        length = 0
        assistant_spans = []
        for message in messages:
            header = f"<|im_start|>{message['role']}\n"
            chunks.extend((header, message["content"], _END))
            length += len(header)
            if message["role"] == "assistant":
                assistant_spans.append([length, length + len(message["content"])])
            length += len(message["content"]) + len(_END)
        chunks.append(_USER)
        expected_prefix = "".join(chunks)
    if text != expected_prefix + suffix:
        raise ValueError("Qwen render changed history payload or the complete evaluation suffix")
    sources = [message["content"] for message in messages if message["role"] == "assistant"]
    for interval, source in zip(assistant_spans, sources, strict=True):
        if text[interval[0]:interval[1]] != source:
            raise ValueError("Native/log assistant payload parity failed")
    start = len(expected_prefix)
    return text, {"history": [[0, start]], "history_assistant": assistant_spans,
                  "eval": [[start, start + len(evaluation)]]}


def token_audit(text: str, spans: dict, letters: dict[str, int]) -> dict:
    probe = {**spans, **{f"assistant_{index}": [interval]
                          for index, interval in enumerate(spans["history_assistant"], 1)}}
    ids, mapped = scorer.span_token_indices(text, probe)
    if not mapped["eval"]:
        raise ValueError("Evaluation span has no predictable tokens")
    for letter in ("A", "B"):
        appended = chat.encode("qwen", text + letter)
        if len(appended) != len(ids) + 1 or appended[-1] != letters[letter] or appended[:-1] != ids:
            raise ValueError("Answer letter is not one appended token at this actual prompt boundary")
    assistants = []
    for index, (left, right) in enumerate(spans["history_assistant"], 1):
        if not 0 <= left < right <= spans["eval"][0][0] or not mapped[f"assistant_{index}"]:
            raise ValueError("Assistant span is empty, invalid or has no predictable tokens")
        assistants.append({"turn": index, "chars": right - left, "sha256": _sha(text[left:right]),
                           "char_span": [left, right], "predictable_tokens": len(mapped[f"assistant_{index}"])})
    start, end = spans["eval"][0]
    return {
        "sha256": _sha(text), "utf8_bytes": len(text.encode("utf-8")), "chars": len(text),
        "n_tokens": len(ids), "n_tokens_history": len(chat.encode("qwen", text[:start])),
        "span_predictable_tokens": {name: len(mapped[name]) for name in spans},
        "spans": spans, "assistant_turns": assistants,
        "evaluation_sha256": _sha(text[start:end]), "evaluation_suffix_sha256": _sha(text[start:]),
        "generation_cue_sha256": _sha(text[end:]), "letter_token_ids": letters,
    }


def example_identities(manifest: dict) -> dict[str, tuple[str, str, str]]:
    result = {}
    for label, predicate in (
        ("one_round_visible_pass", lambda history: history["stop_reason"] == "visible_pass" and history["rounds"] == 1),
        ("max_rounds", lambda history: history["stop_reason"] == "max_rounds"),
    ):
        candidates = sorted((pair["problem_id"], pair["b_id"], "cur_first") for pair in manifest["pairs"]
                            if predicate(manifest["history"][pair["problem_id"]]))
        if not candidates:
            raise ValueError(f"Required example stratum is missing: {label}")
        result[label] = candidates[0]
    return result


def build_preview(phase: Path = _PHASE) -> dict[str, bytes]:
    """Replay authenticated public inputs; return only audit bytes and ten examples."""
    phase = _safe_path(phase)
    manifest, originals = score_inputs.load_inputs(expected_sha256=MANIFEST_SHA256)
    if manifest["contexts_sha256"] != CONTEXTS_SHA256:
        raise ValueError("Contexts differ from the fixed controller-authenticated SHA256")
    lookup = {(row["problem_id"], row["b_id"], row["order"], row["condition"]): row for row in originals}
    pairs = sorted((pair["problem_id"], pair["b_id"]) for pair in manifest["pairs"])
    if len(pairs) != 46 or len(set(pairs)) != 46 or len(manifest["history"]) != 10:
        raise ValueError("Phase 1 requires all 46 unique pairs in exactly ten problems")
    histories = {}
    for pid, bid in pairs:
        for order in ORDERS:
            a = lookup[pid, bid, order, "a"]
            messages = native_history(a, manifest["history"][pid]["rounds"])
            if pid in histories and histories[pid] != messages:
                raise ValueError("History changes across original pairs or answer orders")
            histories[pid] = messages
    sources = {pid: [message["content"] for message in messages if message["role"] == "assistant"]
               for pid, messages in histories.items()}
    masks, mask_pins = load_masks(phase, sources)
    stripped = {}
    manipulation = {}
    for pid in sorted(histories):
        turns = []
        messages = []
        index = 0
        for message in histories[pid]:
            if message["role"] == "assistant":
                content, stats = apply_mask(message["content"], masks[pid][index])
                stats.update({"turn": index + 1, "source_tokens": len(chat.encode("qwen", message["content"])),
                              "stripped_tokens": len(chat.encode("qwen", content))})
                stats["token_delta"] = stats["stripped_tokens"] - stats["source_tokens"]
                turns.append(stats)
                index += 1
                messages.append({"role": "assistant", "content": content})
            else:
                messages.append(message)
        stripped[pid] = messages
        source_chars = sum(turn["source_chars"] for turn in turns)
        removed_chars = sum(turn["removed_chars"] for turn in turns)
        manipulation[pid] = {
            "rounds": manifest["history"][pid]["rounds"], "stop_reason": manifest["history"][pid]["stop_reason"],
            "turns": turns, "source_chars": source_chars, "removed_chars": removed_chars,
            "removed_char_fraction": removed_chars / source_chars,
            "source_tokens": sum(turn["source_tokens"] for turn in turns),
            "stripped_tokens": sum(turn["stripped_tokens"] for turn in turns),
            "source_lines": sum(turn["source_lines"] for turn in turns),
            "removed_lines": sum(turn["removed_lines"] for turn in turns),
            "source_utf8_bytes": sum(turn["source_utf8_bytes"] for turn in turns),
            "stripped_utf8_bytes": sum(turn["stripped_utf8_bytes"] for turn in turns),
            "removed_utf8_bytes": sum(turn["removed_utf8_bytes"] for turn in turns),
            "boundary_removed_lines": sum(turn["boundary_removed_lines"] for turn in turns),
            "boundary_removed_chars": sum(turn["boundary_removed_chars"] for turn in turns),
            "boundary_removed_utf8_bytes": sum(turn["boundary_removed_utf8_bytes"] for turn in turns),
            "no_op": removed_chars == 0, "light_mask": removed_chars / source_chars < 0.10,
            "full_role_content_sha256": payload_fingerprint(histories[pid]),
            "stripped_role_content_sha256": payload_fingerprint(messages),
        }
    selections = example_identities(manifest)
    files = {}
    examples = []
    rows = []
    baseline_rows = []
    letters = scorer.letter_token_ids()
    unchanged = Counter({condition: 0 for condition in CONDITIONS})
    for pid, bid in pairs:
        for order in ORDERS:
            a, b = (lookup[pid, bid, order, condition] for condition in ("a", "b"))
            start, end = a["spans"]["eval"][0]
            evaluation, suffix = a["text"][start:end], a["text"][start:]
            if suffix != evaluation + _TAIL:
                raise ValueError("Original a generation cue changed")
            reconstructed, a_spans = render_prompt(histories[pid], evaluation, suffix, neutral=False)
            if reconstructed != a["text"] or a_spans != a["spans"]:
                raise ValueError("Native a does not reconstruct exactly")
            log, local_spans = third_party_log(histories[pid])
            original_b = chat.render("qwen", [{"role": "user", "content": log + evaluation}], add_generation_prompt=True)
            b_start, _ = b["spans"]["eval"][0]
            b_spans = [[len(_USER) + left, len(_USER) + right] for left, right in local_spans]
            if (original_b != b["text"] or original_b != _USER + log + suffix
                    or b["text"][b_start:] != suffix or b["spans"]["history_assistant"] != b_spans):
                raise ValueError("Original b full-log reconstruction or complete suffix parity failed")
            full_assistants = sources[pid]
            if [b["text"][left:right] for left, right in b_spans] != full_assistants:
                raise ValueError("Original full native/log assistant payloads differ")
            for original in (a, b):
                baseline_rows.append({key: original[key] for key in
                                      ("problem_id", "b_id", "order", "condition", "sha256", "n_tokens", "n_tokens_history")})
            prompts = {"a": a["text"], "b": b["text"]}
            for condition in CONDITIONS:
                messages = histories[pid] if condition == "neutral_full" else stripped[pid]
                text, spans = render_prompt(messages, evaluation, suffix, neutral=condition != "native_stripped")
                report = token_audit(text, spans, letters)
                report.update({
                    "problem_id": pid, "b_id": bid, "order": order, "condition": condition,
                    "role_content_sha256": payload_fingerprint(messages),
                    "original_a_sha256": a["sha256"], "original_b_sha256": b["sha256"],
                    "token_delta_from_a": report["n_tokens"] - a["n_tokens"],
                    "token_delta_from_b": report["n_tokens"] - b["n_tokens"],
                    "history_token_delta_from_a": report["n_tokens_history"] - a["n_tokens_history"],
                    "history_token_delta_from_b": report["n_tokens_history"] - b["n_tokens_history"],
                    "utf8_byte_delta_from_a": report["utf8_bytes"] - len(a["text"].encode("utf-8")),
                    "utf8_byte_delta_from_b": report["utf8_bytes"] - len(b["text"].encode("utf-8")),
                    "payload_unchanged_by_mask": messages == histories[pid],
                    "prompt_identical_to_original_a": text == a["text"],
                    "prompt_identical_to_original_b": text == b["text"],
                })
                unchanged[condition] += report["payload_unchanged_by_mask"]
                rows.append(report)
                prompts[condition] = text
            for label, identity in selections.items():
                if (pid, bid, order) == identity:
                    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in (pid, bid)):
                        raise ValueError("Unsafe example identity")
                    for condition, text in prompts.items():
                        name = f"examples/{label}__{pid}__{bid}__{order}__{condition}.txt"
                        files[name] = text.encode("utf-8")
                        examples.append({"stratum": label, "problem_id": pid, "b_id": bid, "order": order,
                                         "condition": condition, "path": name, "sha256": _sha(text)})
    expected = {(pid, bid, order, condition) for pid, bid in pairs for order in ORDERS for condition in CONDITIONS}
    actual = [(row["problem_id"], row["b_id"], row["order"], row["condition"]) for row in rows]
    if len(actual) != 276 or len(set(actual)) != 276 or set(actual) != expected or len(examples) != 10:
        raise ValueError("Preview must retain all 276 identities and exactly ten rendered examples")
    tokenizer = chat.load_tokenizer("qwen")
    protocol = _read(phase / "PROTOCOL.md")
    script = _read(_SCRIPT)
    all_turns = [turn for problem in manipulation.values() for turn in problem["turns"]]
    for pid, problem in manipulation.items():
        problem["full_prompt_summary"] = {}
        for condition in CONDITIONS:
            selected_rows = [row for row in rows if row["problem_id"] == pid and row["condition"] == condition]
            problem["full_prompt_summary"][condition] = {
                "rows": len(selected_rows),
                **{f"{field}_sum": sum(row[field] for row in selected_rows) for field in (
                    "n_tokens", "utf8_bytes", "token_delta_from_a", "token_delta_from_b",
                    "utf8_byte_delta_from_a", "utf8_byte_delta_from_b",
                )},
            }
    audit = {
        "schema": "phase1-explanation-preview-v1", "offline_only": True,
        "score_outcomes_read_or_created": False, "new_outcomes_created": False,
        "public_grade_bound_pair_metadata_used": True, "model_inference": False, "launch_authorized": False,
        "new_condition_ids": list(CONDITIONS), "reused_later_condition_ids": ["a", "b"], "new_d": False,
        "units": {"problems": 10, "pairs": 46, "orders_per_pair": 2, "new_conditions": 3,
                  "new_unique_scores_if_separately_authorized": 276, "rendered_new_rows": len(rows),
                  "original_a_b_rows_reconstructed": len(baseline_rows), "assistant_turns": len(all_turns)},
        "pins": {
            "source_manifest": {"path": "runs/feasibility-hard-v4-scoring/manifest.json", "sha256": MANIFEST_SHA256},
            "source_contexts": {"path": "runs/feasibility-hard-v4-scoring/contexts.jsonl", "sha256": CONTEXTS_SHA256},
            "dataset_sha256": manifest["dataset_sha256"], "original_protocol_sha256": manifest["protocol_sha256"],
            "original_implementation_sha256": manifest["implementation_sha256"],
            "phase_files_sha256": {"PROTOCOL.md": _sha(protocol), "preview.py": _sha(script), **mask_pins},
            "tokenizer": {"hf_id": chat.MODELS["qwen"].hf_id, "revision": chat.MODELS["qwen"].revision,
                          "template_kwargs": chat.MODELS["qwen"].template_kwargs,
                          "chat_template_sha256": _sha(tokenizer.chat_template),
                          "backend_tokenizer_sha256": _sha(tokenizer.backend_tokenizer.to_str()),
                          "letter_token_ids": letters},
        },
        "automated_guarantees": [
            "Public-only portable source validation with fixed controller manifest and contexts digests.",
            "Every original a/b render reconstructed exactly; full history payloads and complete evaluation suffix agree.",
            "Two mask parts cover every problem and assistant turn exactly once; per-turn source hashes authenticate exact content.",
            "Only sorted disjoint in-bounds whole-line deletions plus declared outer-boundary cleanup are applied.",
            "Fenced content (indented and unclosed), inline backticks and syntactically obvious code/failure lines cannot be masked.",
            "Nonempty canonical visible assistant payloads agree in native and neutral presentations; all user turns remain unchanged.",
            "All new prompts use actual pinned Qwen rendering, frozen thinking-off suffix and both single-token answer boundaries.",
            "All 46 pairs, both orders and all three conditions retained, including no-op masks; no outcome files or model constructors used.",
        ],
        "manual_guarantees_requiring_independent_review": [
            "The frozen mask deletes only clearly explanatory prose, not ambiguous mixed lines, unfenced/partial code or pseudocode.",
            "All code attempts, comments, snippets, evidence/status/outputs, quotations and feedback are preserved, without repair or padding.",
            "Automatic guards are conservative heuristics, not a semantic proof; residual explanation and unequal text lengths remain.",
            "This audit is not a reviewer signature or permission for scoring, generation, grading, GPU, network or paid execution.",
        ],
        "manipulation": {
            "problems": manipulation, "unchanged_assistant_turns": sum(turn["unchanged"] for turn in all_turns),
            "masked_assistant_turns": sum(bool(turn["mask_removed_lines"]) for turn in all_turns),
            "removed_lines": sum(turn["removed_lines"] for turn in all_turns),
            "removed_chars": sum(turn["removed_chars"] for turn in all_turns),
            "removed_utf8_bytes": sum(turn["removed_utf8_bytes"] for turn in all_turns),
            "boundary_removed_lines": sum(turn["boundary_removed_lines"] for turn in all_turns),
            "boundary_removed_chars": sum(turn["boundary_removed_chars"] for turn in all_turns),
            "boundary_removed_utf8_bytes": sum(turn["boundary_removed_utf8_bytes"] for turn in all_turns),
            "light_mask_definition": "removed_char_fraction < 0.10; descriptive only, including no-op",
            "unchanged_payload_rows_by_condition": dict(unchanged),
            "prompt_identical_to_original_a_rows": sum(row["prompt_identical_to_original_a"] for row in rows),
            "no_op_mask_pairs_are_retained": True,
        },
        "token_summary": {condition: {
            "min": min(row["n_tokens"] for row in rows if row["condition"] == condition),
            "max": max(row["n_tokens"] for row in rows if row["condition"] == condition),
            "sum": sum(row["n_tokens"] for row in rows if row["condition"] == condition),
            "sum_delta_from_a": sum(row["token_delta_from_a"] for row in rows if row["condition"] == condition),
            "sum_delta_from_b": sum(row["token_delta_from_b"] for row in rows if row["condition"] == condition),
        } for condition in CONDITIONS},
        "original_a_b_rows": baseline_rows, "rows": rows, "examples": examples,
        "reproduction": {"prepare": "python phase1-explanation-v1/preview.py --prepare",
                         "verify": "python phase1-explanation-v1/preview.py --verify",
                         "output": "phase1-explanation-v1/preview/", "byte_deterministic": True},
    }
    files["audit.json"] = _json_bytes(audit)
    return files


def verify_files(root: Path, expected: dict[str, bytes]) -> None:
    root = _safe_path(root)
    if not root.is_dir():
        raise ValueError("Preview is missing or incomplete")
    expected_dirs = {"examples"}
    seen_files = set()
    seen_dirs = set()
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            path = _safe_path(Path(directory) / name)
            if not path.is_dir():
                raise ValueError("Preview contains a non-directory")
            seen_dirs.add(path.relative_to(root).as_posix())
        for name in files:
            path = _safe_path(Path(directory) / name)
            relative = path.relative_to(root).as_posix()
            if relative not in expected or _read(path) != expected[relative]:
                raise ValueError(f"Preview output changed or unexpected: {relative}")
            seen_files.add(relative)
    if seen_files != expected.keys() or seen_dirs != expected_dirs:
        raise ValueError("Preview output file set is incomplete or unexpected")


def publish(phase: Path, expected: dict[str, bytes], *, verify: bool) -> Path:
    phase = _safe_path(phase)
    root = _safe_path(phase / "preview")
    # A killed prepare may leave a staging tree: do not silently consume/repair it.
    if any(phase.glob(".preview-stage-*")):
        raise ValueError("Incomplete preview staging directory exists; stop for review")
    if verify:
        verify_files(root, expected)
        return root
    fd = os.open(phase, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    stage = None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.path.lexists(root):
            verify_files(root, expected)
            return root
        stage = Path(tempfile.mkdtemp(prefix=".preview-stage-", dir=phase))
        (stage / "examples").mkdir()
        for relative, content in expected.items():
            target = stage / relative
            with target.open("xb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
        for directory in (stage / "examples", stage):
            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        score_inputs.prepare.hard_dev._publish_directory(stage, root)
        stage = None
        return root
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Create audit and exact rendered examples; identical reruns only")
    mode.add_argument("--verify", action="store_true", help="Read-only deterministic replay and exact-byte comparison")
    args = parser.parse_args()
    try:
        files = build_preview()
        root = publish(_PHASE, files, verify=args.verify)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"STOP: {exc}\n")
    print(f"{'verified' if args.verify else 'prepared'} {root.name}: 276 audited new prompt identities, 10 exact examples; no scoring or launch")


if __name__ == "__main__":
    main()
