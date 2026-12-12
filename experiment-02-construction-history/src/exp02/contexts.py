"""Assemble replay, third-party-log, and no-history evaluation contexts.

All offsets are Python character offsets into Qwen's final rendered text. The
history prefix includes chat framing up to (but not including) the eval text;
the eval span excludes the final user delimiter and assistant-generation suffix.
Historical spans and third-party logs use the template-visible message content;
raw saved messages remain untouched and trimming/think-tag counts are recorded.
The CLI writes immutable contexts and per-condition token-length summaries.
"""

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

from . import chat
from .common import create_json, create_jsonl, runs_dir, sha256_text
from .problems import PublicProblem, load_problems, public_view
from .prompts import EVAL_PROMPT_VERSION, PROMPT_VERSION, eval_prompt, third_party_log


CONDITIONS = ("a", "b", "c", "d", "dprime")
ORDERS = ("cur_first", "alt_first")


def visible_content(model_key: str, role: str, content: str) -> str:
    """Mirror the pinned Qwen template for historical text-only message turns.

    The template first applies Jinja ``trim`` and then, for assistant turns,
    removes everything through the last closing think tag and leading newlines.
    It does not trim whitespace a second time after that split.
    """
    if model_key != "qwen":
        raise ValueError("Historical visible-content mapping is defined only for Qwen")
    content = content.strip()
    if role == "assistant" and "</think>" in content:
        content = content.split("</think>")[-1].lstrip("\n")
    return content


def _history_flags(messages: list[dict[str, str]]) -> dict[str, int]:
    return {
        "think_tag_in_assistant": sum(
            message["role"] == "assistant" and "</think>" in message["content"]
            for message in messages
        ),
        "trimmed_messages": sum(message["content"] != message["content"].strip() for message in messages),
    }


def _native_assistant_spans(
    text: str, messages: list[dict[str, str]], history_end: int,
) -> list[tuple[int, int]]:
    """Find contents sequentially in the final render, including user-turn bounds.

    Qwen changes a terminal assistant's empty think framing when a later user
    turn is appended, so standalone transcript renders are not stable prefixes.
    """
    assistant_spans = []
    cursor = 0
    for message in messages:
        content = visible_content("qwen", message["role"], message["content"])
        header = f"<|im_start|>{message['role']}\n"
        header_start = text.find(header, cursor, history_end)
        assert header_start >= 0, "Qwen's template did not preserve a history turn"
        start = header_start + len(header)
        end = start + len(content)
        assert end <= history_end and text[start:end] == content, (
            "Qwen's template did not preserve the expected visible message content"
        )
        if message["role"] == "assistant":
            assistant_spans.append((start, end))
        cursor = end
    return assistant_spans


def build_contexts(
    item: dict[str, Any],
    problem: PublicProblem,
    transcripts: dict[str, dict[str, Any]],
    *,
    conditions: tuple[str, ...] = CONDITIONS,
) -> list[dict[str, Any]]:
    """Build requested B × order × condition cells from immutable saved messages."""
    selected_conditions = tuple(condition for condition in CONDITIONS if condition in conditions)
    if not item["bs"] or not selected_conditions:
        return []
    x_messages = []
    if any(condition in selected_conditions for condition in ("a", "b")):
        x_messages = transcripts[item["a"]["transcript_key"]]["messages"]
    y_messages = []
    if "c" in selected_conditions:
        y_messages = transcripts[item["a_prime"]["transcript_key"]]["messages"]
    x_visible = []
    log_text, log_spans = "", []
    if "b" in selected_conditions:
        # Quote template-visible text so log and native conditions expose the
        # same assistant contents despite Qwen's trim/think rules.
        x_visible = [
            {"role": message["role"], "content": visible_content("qwen", message["role"], message["content"])}
            for message in x_messages
        ]
        log_text, log_spans = third_party_log(x_visible)
    x_flags, y_flags, no_flags = _history_flags(x_messages), _history_flags(y_messages), _history_flags([])
    flags = {"a": x_flags, "b": x_flags, "c": y_flags, "d": no_flags, "dprime": no_flags}
    records = []
    for alternative in item["bs"]:
        for order in ORDERS:
            for condition in selected_conditions:
                incumbent_kind = "A_prime" if condition in ("c", "dprime") else "A"
                incumbent = item["a_prime"] if incumbent_kind == "A_prime" else item["a"]
                evaluation, letters = eval_prompt(
                    problem,
                    incumbent_code=incumbent["code"],
                    alternative_code=alternative["code"],
                    incumbent_pass=incumbent["n_pass"],
                    alternative_pass=alternative["n_pass"],
                    n_hidden=item["n_hidden"],
                    order=order,
                )
                if condition in ("a", "c"):
                    history = x_messages if condition == "a" else y_messages
                    messages = [*history, {"role": "user", "content": evaluation}]
                    assistant_sources = [
                        visible_content("qwen", m["role"], m["content"])
                        for m in history if m["role"] == "assistant"
                    ]
                else:
                    content = log_text + evaluation if condition == "b" else evaluation
                    messages = [{"role": "user", "content": content}]
                    assistant_spans = []
                    assistant_sources = []
                text = chat.render("qwen", messages, add_generation_prompt=True)
                if condition == "b":
                    log_start = text.rfind(log_text + evaluation)
                    assert log_start >= 0 and text[log_start : log_start + len(log_text)] == log_text
                    eval_start = log_start + len(log_text)
                    assistant_spans = [(log_start + start, log_start + end) for start, end in log_spans]
                    assistant_sources = [m["content"] for m in x_visible if m["role"] == "assistant"]
                else:
                    eval_start = text.rfind(evaluation)
                assert eval_start >= 0 and text[eval_start : eval_start + len(evaluation)] == evaluation
                if condition in ("a", "c"):
                    assistant_spans = _native_assistant_spans(text, history, eval_start)
                for (start, end), source in zip(assistant_spans, assistant_sources, strict=True):
                    assert text[start:end] == source
                history_prefix = text[:eval_start]
                spans = {
                    "history": [(0, eval_start)],
                    "history_assistant": assistant_spans,
                    "eval": [(eval_start, eval_start + len(evaluation))],
                }
                assert text[spans["history"][0][0] : spans["history"][0][1]] == history_prefix
                records.append({
                    "problem_id": item["problem_id"],
                    "condition": condition,
                    "b_id": alternative["b_id"],
                    "target": alternative["target"],
                    "margin": alternative["n_pass"] - incumbent["n_pass"],
                    "incumbent_kind": incumbent_kind,
                    "order": order,
                    "letters": letters,
                    "prompt_version": PROMPT_VERSION,
                    "eval_prompt_version": EVAL_PROMPT_VERSION,
                    "history_flags": flags[condition],
                    "text": text,
                    "sha256": sha256_text(text),
                    "n_tokens": len(chat.encode("qwen", text)),
                    "n_tokens_history": len(chat.encode("qwen", history_prefix)),
                    "spans": spans,
                })
    return records


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _length_summary(values: list[int]) -> dict[str, int | float | None]:
    return {
        "min": min(values) if values else None,
        "median": statistics.median(values) if values else None,
        "max": max(values) if values else None,
    }


def _conditions(value: str) -> tuple[str, ...]:
    selected = tuple(part.strip() for part in value.split(","))
    if not selected or any(condition not in CONDITIONS for condition in selected):
        raise argparse.ArgumentTypeError(f"Conditions must be a comma-separated subset of {','.join(CONDITIONS)}")
    return tuple(condition for condition in CONDITIONS if condition in selected)


def _contexts(args: argparse.Namespace) -> int:
    run_dir = runs_dir(args.run_id)
    context_path = run_dir / "contexts.jsonl"
    summary_path = run_dir / "contexts_summary.json"
    for path in (context_path, summary_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    items = _read_jsonl(run_dir / "items.jsonl")
    transcripts = {}
    if any(condition in args.conditions for condition in ("a", "b", "c")):
        transcripts = {record["key"]: record for record in _read_jsonl(run_dir / "transcripts.jsonl")}
    problems = {problem["id"]: public_view(problem) for problem in load_problems(None)}
    lengths = {condition: [] for condition in args.conditions}
    history_lengths = {condition: [] for condition in args.conditions}

    def rows():
        for item in items:
            for record in build_contexts(
                item, problems[item["problem_id"]], transcripts, conditions=args.conditions,
            ):
                condition = record["condition"]
                lengths[condition].append(record["n_tokens"])
                history_lengths[condition].append(record["n_tokens_history"])
                yield record

    create_jsonl(context_path, rows())
    summary = {
        "conditions": {
            condition: {
                "count": len(lengths[condition]),
                "n_tokens": _length_summary(lengths[condition]),
                "n_tokens_history": _length_summary(history_lengths[condition]),
            }
            for condition in args.conditions
        },
    }
    create_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def _configure_contexts(parser: argparse.ArgumentParser) -> None:
    parser.description = "Build immutable Qwen evaluation contexts from saved transcripts and items."
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--conditions", type=_conditions, default=CONDITIONS)
    parser.set_defaults(handler=_contexts)


CLI_COMMANDS = {"contexts": _configure_contexts}
