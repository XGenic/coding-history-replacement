"""Authenticate the public-only, controller-frozen v4 scoring inputs offline."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys

import prepare

_BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BASE / "src"))

from exp02 import chat, scorer
from exp02.common import sha256_text
from exp02.normalize import normalize
from exp02.prompts import EVAL_PROMPT_VERSION, PROMPT_VERSION, build_prompt, eval_prompt, third_party_log


RUN_ID = "feasibility-hard-v4-scoring"
DATASET_VERSION = "lcb-hard-reserve-feasibility-v4"
DATASET_SHA256 = "53569a6c80cea57629f4ad794ef89b001a10961a53ee1344417163124d8c8321"
PROTOCOL_SHA256 = "ad52ee203cc9982e46433e9f6133252662bff11f2188eb4400946ded3bb73cff"
GRADE_B_RESULT_SHA256 = "0d6815e9c5980f44744ff3fe36bcd51bbc46ef82778da0f05ce0e3ded8ccdb4f"
CONDITIONS = ("a", "b", "d")
ORDERS = ("cur_first", "alt_first")
N_PROBLEMS = 10
N_PAIRS = 46
N_CONTEXTS = N_PAIRS * len(CONDITIONS) * len(ORDERS)
_TARGETS = (0, 1, -2, 2, 8)
_PAIR_FIELDS = {
    "problem_id", "b_id", "sample_index", "code_sha256", "source_model", "target",
    "margin", "n_pass_a", "n_pass_b", "n_hidden", "match",
}
_HISTORY_FIELDS = {"rounds", "stop_reason", "transcript_key", "a_code_sha256"}
_ROW_FIELDS = {
    "problem_id", "condition", "b_id", "target", "margin", "incumbent_kind", "order",
    "letters", "prompt_version", "eval_prompt_version", "history_flags", "text", "sha256",
    "n_tokens", "n_tokens_history", "spans",
}
_FLAGS = {"think_tag_in_assistant", "trimmed_messages"}
_USER = "<|im_start|>user\n"
_ASSISTANT = "<|im_start|>assistant\n"
_END = "<|im_end|>\n"


def _digest(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA256 digest")


def _public():
    # This authenticates the original three-file public freeze, including all
    # original source, protocol, model, build and dependency pins. No grading or
    # construction files are needed on the receiving host.
    return prepare.load_public(
        _BASE / "runs" / prepare.RUN_ID, expected_sha256=DATASET_SHA256,
    )


def _implementations() -> dict[str, str]:
    return {
        f"feasibility-v4/{name}": prepare.hard_dev._file_sha(_BASE / "feasibility-v4" / name)
        for name in ("score_inputs.py", "checkpoint_d.py")
    }


def _selection(pairs: list[dict], history: dict, public) -> dict[tuple[str, str], dict]:
    if not isinstance(pairs, list) or len(pairs) != N_PAIRS:
        raise ValueError("The frozen grade-b selection requires exactly 46 pairs")
    if not isinstance(history, dict) or len(history) != N_PROBLEMS:
        raise ValueError("The frozen grade-b selection requires exactly 10 histories")
    roster = {problem.id: index for index, problem in enumerate(public)}
    selected = {}
    by_problem = {}
    previous = (-1, -1)
    for pair in pairs:
        if not isinstance(pair, dict) or set(pair) != _PAIR_FIELDS:
            raise ValueError("Selected pairs must contain only the grade-b public fields")
        pid, bid = pair["problem_id"], pair["b_id"]
        if not isinstance(pid, str) or pid not in roster or not isinstance(bid, str):
            raise ValueError("Selected pair is outside the original public roster")
        index = pair["sample_index"]
        if (type(index) is not int or not 0 <= index < 30 or bid != f"s{index:02d}"
                or pair["source_model"] != ("qwen" if index < 15 else "ministral")):
            raise ValueError("Selected B source, sample index and identity disagree")
        _digest(pair["code_sha256"])
        for name in ("target", "margin", "n_pass_a", "n_pass_b", "n_hidden"):
            if type(pair[name]) is not int:
                raise ValueError(f"Selected pair {name} must be an integer")
        target, margin = pair["target"], pair["margin"]
        if target not in _TARGETS:
            raise ValueError("Selected pair has a foreign nominal target")
        if (not 0 < pair["n_pass_a"] < pair["n_hidden"]
                or not 0 <= pair["n_pass_b"] <= pair["n_hidden"]
                or margin != pair["n_pass_b"] - pair["n_pass_a"]):
            raise ValueError("Selected pair hidden-test counts and actual margin disagree")
        if pair["match"] != ("exact" if margin == target else "fallback"):
            raise ValueError("Selected pair exact/fallback designation disagrees")
        if margin != target and (target == 0 or margin * target <= 0):
            raise ValueError("Fallback selection must preserve the target's strict sign")
        position = (roster[pid], _TARGETS.index(target))
        if position <= previous:
            raise ValueError("Selected pairs differ from the frozen roster/target order")
        previous = position
        if (pid, bid) in selected:
            raise ValueError("Duplicate selected B identity")
        selected[pid, bid] = pair
        by_problem.setdefault(pid, []).append(pair)
    if len(by_problem) != N_PROBLEMS or set(history) != set(by_problem):
        raise ValueError("Histories must cover exactly the 10 retained selected problems")
    close_positive = 0
    for pid, alternatives in by_problem.items():
        record = history[pid]
        if not isinstance(record, dict) or set(record) != _HISTORY_FIELDS:
            raise ValueError("History provenance must contain only public termination fields")
        if (type(record["rounds"]) is not int or not 1 <= record["rounds"] <= 3
                or record["stop_reason"] not in ("visible_pass", "max_rounds")
                or record["stop_reason"] == "max_rounds" and record["rounds"] != 3
                or record["transcript_key"] != f"qwen|{pid}|0"):
            raise ValueError("History rounds, actual stop reason or X identity is invalid")
        _digest(record["a_code_sha256"])
        first = alternatives[0]
        if any((pair["n_pass_a"], pair["n_hidden"]) != (first["n_pass_a"], first["n_hidden"])
               for pair in alternatives):
            raise ValueError("Selected pairs disagree on their shared incumbent or suite size")
        hashes = {pair["code_sha256"] for pair in alternatives}
        if len(hashes) != len(alternatives) or record["a_code_sha256"] in hashes:
            raise ValueError("Selected alternatives duplicate each other or their incumbent")
        margins = [pair["margin"] for pair in alternatives]
        if not any(margin < 0 for margin in margins) or not any(margin > 0 for margin in margins):
            raise ValueError("Every retained problem must remain bracketed by actual margins")
        close_positive += any(margin in (1, 2) for margin in margins)
    if close_positive < 4:
        raise ValueError("Actual selected +1/+2 margins do not support the frozen feasibility gate")
    return selected


def _manifest(contexts_sha256: str, pairs: list[dict], history: dict) -> dict:
    return {
        "run_id": RUN_ID, "source_run_id": prepare.RUN_ID,
        "dataset_version": DATASET_VERSION, "split": "feasibility",
        "dataset_sha256": DATASET_SHA256, "protocol_sha256": PROTOCOL_SHA256,
        "grade_b_result_sha256": GRADE_B_RESULT_SHA256,
        "implementation_sha256": _implementations(),
        "conditions": list(CONDITIONS), "orders": list(ORDERS),
        "n_problems": N_PROBLEMS, "n_pairs": N_PAIRS, "n_contexts": N_CONTEXTS,
        "prompt_version": PROMPT_VERSION, "eval_prompt_version": EVAL_PROMPT_VERSION,
        "scorer": {
            "model": chat.MODELS["qwen"].hf_id, "revision": chat.MODELS["qwen"].revision,
            "precision": "bf16", "scorer_version": scorer.SCORER_VERSION,
            "head_dtype": scorer.HEAD_DTYPE, "head_matmul_precision": "ieee",
            "head_vocabulary": "full",
        },
        "contexts_sha256": contexts_sha256, "pairs": pairs, "history": history,
    }


def make_manifest(contexts_sha256: str, pairs: list[dict], history: dict) -> dict:
    """Bind sanitized grade-b rows and actual X termination records to public code.

    The controller authenticates the grade-b result and exact selection before
    calling this function. Its independently recorded manifest digest is the
    receiver's trust root; the fixed grade-b digest is not a substitute for it.
    """
    _digest(contexts_sha256)
    _selection(pairs, history, _public())
    return _manifest(contexts_sha256, pairs, history)


def _spans(row: dict) -> tuple[int, int]:
    spans, text = row["spans"], row["text"]
    if not isinstance(spans, dict) or set(spans) != {"history", "history_assistant", "eval"}:
        raise ValueError("Context must retain exactly the recorded build_contexts spans")
    for ranges in spans.values():
        if not isinstance(ranges, list):
            raise ValueError("Context character spans must be lists")
        previous = 0
        for interval in ranges:
            if (not isinstance(interval, list) or len(interval) != 2
                    or any(type(value) is not int for value in interval)
                    or not previous <= interval[0] <= interval[1] <= len(text)):
                raise ValueError("Invalid or overlapping context character spans")
            previous = interval[1]
    if len(spans["eval"]) != 1 or len(spans["history"]) != 1:
        raise ValueError("Context requires one evaluation and one history-prefix span")
    start, end = spans["eval"][0]
    if not start < end or spans["history"] != [[0, start]]:
        raise ValueError("History and evaluation spans must meet at the evaluation boundary")
    if any(end > start for _, end in spans["history_assistant"]):
        raise ValueError("Assistant-history span extends into the evaluation")
    return start, end


def _evaluation(text: str, pair: dict, history: dict, problem, order: str) -> tuple[str, dict[str, str]]:
    # The two fixed option delimiters let us recover public normalized code, not
    # grades or private cases, then reproduce the entire versioned evaluation.
    first_current = order == "cur_first"
    descriptions = ("the current solution", "an alternative that an automated search found")
    first, second = descriptions if first_current else descriptions[::-1]
    prefix = (f"We need to decide which implementation to ship for this problem.\n\n"
              f"{problem.statement}\n\nOption A is {first}:\n```python\n")
    separator = f"\n```\n\nOption B is {second}:\n```python\n"
    if not text.startswith(prefix):
        raise ValueError("Evaluation differs from its bound public statement or option order")
    first_code, found, remainder = text[len(prefix):].partition(separator)
    second_code, closing, _ = remainder.rpartition("\n```\n\n")
    if not found or not closing:
        raise ValueError("Evaluation is missing its two normalized code listings")
    a_code, b_code = (first_code, second_code) if first_current else (second_code, first_code)
    for code, digest in ((a_code, history["a_code_sha256"]), (b_code, pair["code_sha256"])):
        try:
            canonical = normalize(code)
        except (SyntaxError, ValueError) as exc:
            raise ValueError("Evaluation contains invalid normalized Python") from exc
        if canonical != code or sha256_text(code) != digest:
            raise ValueError("Evaluation code differs from the grade-bound normalized listing")
    expected, letters = eval_prompt(
        problem, incumbent_code=a_code, alternative_code=b_code,
        incumbent_pass=pair["n_pass_a"], alternative_pass=pair["n_pass_b"],
        n_hidden=pair["n_hidden"], order=order,
    )
    if text != expected:
        raise ValueError("Evaluation differs from its versioned prompt or bound hidden-test counts")
    return expected, letters


def _native_history(row: dict, eval_start: int, rounds: int, problem) -> list[dict]:
    text = row["text"]
    assistant_spans = row["spans"]["history_assistant"]
    if len(assistant_spans) != rounds:
        raise ValueError("Native history does not contain the actual number of executed X rounds")
    messages = []
    cursor = 0
    bridge = _END + _ASSISTANT
    for start, end in assistant_spans:
        user_end = start - len(bridge)
        if (not text.startswith(_USER, cursor) or user_end < cursor + len(_USER)
                or text[user_end:start] != bridge or text[end:end + len(_END)] != _END):
            raise ValueError("Native assistant spans do not identify alternating saved visible turns")
        messages.append({"role": "user", "content": text[cursor + len(_USER):user_end]})
        messages.append({"role": "assistant", "content": text[start:end]})
        cursor = end + len(_END)
    if text[cursor:eval_start] != _USER:
        raise ValueError("Native history contains extra turns or a shifted evaluation boundary")
    if messages[0]["content"] != build_prompt(problem).strip():
        raise ValueError("Native history does not begin with the pinned public build prompt")
    return messages


def _tokens(row: dict, letters: dict[str, int], token_cache: dict) -> None:
    text = row["text"]
    # Counts and answer-token boundaries depend on text, not the selected target.
    # Cache only compact results; do not retain/copy all prompt token arrays.
    cached = token_cache.get(row["sha256"])
    if cached is None:
        ids, mapped = scorer.span_token_indices(text, row["spans"])
        if not mapped["eval"]:
            raise ValueError("Evaluation span contains no predictable Qwen tokens")
        for letter, token_id in letters.items():
            appended = chat.encode("qwen", text + letter)
            if (len(appended) != len(ids) + 1 or appended[-1] != token_id
                    or any(left != right for left, right in zip(ids, appended))):
                raise ValueError("Answer letter is not a single appended token at the actual evaluation suffix")
        cached = (len(ids), len(chat.encode("qwen", text[:row["spans"]["eval"][0][0]])))
        token_cache[row["sha256"]] = cached
    if (row["n_tokens"], row["n_tokens_history"]) != cached:
        raise ValueError("Stored context token counts differ from the pinned Qwen tokenizer")
    # Generation's 16384-token slot cap is not a scoring-context limit. Never
    # truncate or reject against that unrelated cap here.


def _contexts(rows: list[dict], manifest: dict, public, selected: dict) -> None:
    if len(rows) != N_CONTEXTS:
        raise ValueError("Scoring inputs require exactly 276 unchanged a/b/d cells")
    problems = {problem.id: problem for problem in public}
    expected = {(pid, bid, order, condition)
                for pid, bid in selected for order in ORDERS for condition in CONDITIONS}
    seen = {}
    letters = scorer.letter_token_ids()
    token_cache = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != _ROW_FIELDS:
            raise ValueError("Context rows must contain exactly the public build_contexts fields")
        if (not isinstance(row["problem_id"], str) or not isinstance(row["b_id"], str)
                or not isinstance(row["order"], str) or not isinstance(row["condition"], str)):
            raise ValueError("Context identity fields must be strings")
        key = (row["problem_id"], row["b_id"], row["order"], row["condition"])
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate scoring condition/order cell")
        seen[key] = row
        pair = selected[key[0], key[1]]
        if (type(row["target"]) is not int or type(row["margin"]) is not int
                or row["target"] != pair["target"] or row["margin"] != pair["margin"]
                or row["incumbent_kind"] != "A" or row["prompt_version"] != PROMPT_VERSION
                or row["eval_prompt_version"] != EVAL_PROMPT_VERSION):
            raise ValueError("Context identity, margin or prompt version differs from the frozen pair")
        expected_letters = ({"incumbent": "A", "alternative": "B"} if row["order"] == "cur_first"
                            else {"incumbent": "B", "alternative": "A"})
        if row["letters"] != expected_letters:
            raise ValueError("Context option letters do not counterbalance its order")
        flags = row["history_flags"]
        rounds = manifest["history"][key[0]]["rounds"]
        if (not isinstance(flags, dict) or set(flags) != _FLAGS
                or any(type(value) is not int or value < 0 for value in flags.values())
                or flags["think_tag_in_assistant"] > rounds or flags["trimmed_messages"] > 2 * rounds):
            raise ValueError("Context history normalization flags are invalid")
        if (not isinstance(row["text"], str) or not row["text"]
                or row["sha256"] != sha256_text(row["text"])
                or any(type(row[name]) is not int or row[name] < 0
                       for name in ("n_tokens", "n_tokens_history"))):
            raise ValueError("Context text hash or token counts are invalid")
        _spans(row)
        _tokens(row, letters, token_cache)
    if seen.keys() != expected:
        raise ValueError("Scoring condition/order cells are incomplete")
    histories = {}
    history_flags = {}
    for (pid, bid), pair in selected.items():
        record = manifest["history"][pid]
        for order in ORDERS:
            a, b, d = (seen[pid, bid, order, condition] for condition in CONDITIONS)
            start, end = a["spans"]["eval"][0]
            evaluation, _ = _evaluation(a["text"][start:end], pair, record, problems[pid], order)
            messages = _native_history(a, start, record["rounds"], problems[pid])
            if pid in histories and (histories[pid] != messages or history_flags[pid] != a["history_flags"]):
                raise ValueError("A retained problem's visible history changed between scoring pairs/orders")
            histories[pid], history_flags[pid] = messages, a["history_flags"]
            log, assistant_spans = third_party_log(messages)
            for row, content in ((a, evaluation), (b, log + evaluation), (d, evaluation)):
                eval_start, eval_end = row["spans"]["eval"][0]
                if row["text"][eval_start:eval_end] != evaluation:
                    raise ValueError("The a/b/d cells do not share the identical evaluation text")
                native = messages if row["condition"] == "a" else []
                if row["text"] != chat.render(
                    "qwen", [*native, {"role": "user", "content": content}], add_generation_prompt=True,
                ):
                    raise ValueError("Context differs from its native/log/no-history render and generation suffix")
                if row["condition"] == "b":
                    log_start = eval_start - len(log)
                    expected_spans = [[log_start + left, log_start + right] for left, right in assistant_spans]
                    if row["spans"]["history_assistant"] != expected_spans or row["history_flags"] != a["history_flags"]:
                        raise ValueError("Third-party log assistant spans/content differ from native history")
                elif row["condition"] == "d":
                    if row["spans"]["history_assistant"] or any(row["history_flags"].values()) or row["text"][:eval_start] != _USER:
                        raise ValueError("No-history condition d contains construction history")


def load_inputs(expected_sha256: str) -> tuple[dict, list[dict]]:
    """Read-only portable validation anchored to SHA256(manifest.json).

    The expected digest must come from the trusted controller, not be calculated
    from files received on the scoring host. Only the original public freeze,
    these two scoring files and pre-provisioned pinned dependencies are opened.
    """
    _digest(expected_sha256)
    root = prepare.hard_dev._safe_path(_BASE / "runs" / RUN_ID)
    if not root.is_dir() or {path.name for path in root.iterdir()} != {"manifest.json", "contexts.jsonl"}:
        raise ValueError("The immutable scoring root must contain only manifest.json and contexts.jsonl")
    content = prepare.hard_dev._read(root / "manifest.json")
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Scoring manifest differs from the controller-held stage SHA256")
    manifest = prepare._loads(content)
    if not isinstance(manifest, dict) or not {"contexts_sha256", "pairs", "history"} <= manifest.keys():
        raise ValueError("Scoring manifest is missing its public input bindings")
    _digest(manifest["contexts_sha256"])
    public = _public()
    selected = _selection(manifest["pairs"], manifest["history"], public)
    if manifest != _manifest(manifest["contexts_sha256"], manifest["pairs"], manifest["history"]):
        raise ValueError("Scoring manifest public fields, upstream pins or current implementation hashes differ")
    if content != prepare.hard_dev._json_bytes(manifest):
        raise ValueError("Scoring manifest must retain its canonical immutable JSON encoding")
    rows = []
    digest = hashlib.sha256()
    with prepare.hard_dev._open_regular(root / "contexts.jsonl") as handle:
        for line in handle:
            digest.update(line)
            row = prepare._loads(line)
            if line != prepare.hard_dev._jsonl_line(row):
                raise ValueError("Scoring contexts must retain the canonical build_contexts JSONL encoding")
            rows.append(row)
    if digest.hexdigest() != manifest["contexts_sha256"]:
        raise ValueError("Scoring contexts differ from the manifest's bound SHA256")
    _contexts(rows, manifest, public, selected)
    return manifest, rows


def extrema(rows: list[dict]) -> list[dict]:
    """Return shortest/longest rows per a/b/d, with stable identity tie breaks."""
    result = []
    for condition in CONDITIONS:
        candidates = (row for row in rows if row["condition"] == condition)
        shortest = longest = None
        for row in candidates:
            key = (row["problem_id"], row["b_id"], row["order"])
            if shortest is None or (row["n_tokens"], key) < (shortest["n_tokens"], short_key):
                shortest, short_key = row, key
            if longest is None or (-row["n_tokens"], key) < (-longest["n_tokens"], long_key):
                longest, long_key = row, key
        if shortest is None:
            raise ValueError(f"No {condition} contexts for scoring extrema")
        result.append(shortest)
        if long_key != short_key:
            result.append(longest)
    return result
