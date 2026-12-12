"""Visible-test build loops and byte-exact replay checks.

Each round retains the actual generated token ids as well as their SHA256
(canonical JSON: compact separators, ASCII integer lists). They are required
for the non-failing re-tokenization diagnostic: rendered chat templates may
strip reasoning or merge tokens at message boundaries. A matching rendered
transcript is mandatory; matching generated-token subsequences is not.

Code extraction selects the last complete fenced block tagged python, python3,
py, or untagged whose content parses with ast.parse and defines a class named
Solution in the AST. Other blocks, including unterminated fences, are ignored.

Local generation logs temperatures to the run's thermal.jsonl and pauses new
requests through a ThermalGuard. SSH-tunnelled servers leave the laptop GPU
idle and record host properties instead. Parallel loops never exceed the
server's slots or the requested worker count.

GPU entry point::

    .venv/bin/python -m exp02.build_loop \
        --run-id dev-gen-v1 --model qwen --split dev --loop-index 0

Local GPU commands take /tmp/exp02-gpu.lock themselves; never wrap them in an external flock. Remote generation clients take no GPU lock.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import re
from typing import Any

from . import chat, common, prompts, sandbox
from .common import JsonlAppender, hashed_seed, runs_dir, sha256_text
from .llm_server import GenerationError
from .problems import PublicProblem, load_problems, public_view

_FENCE = re.compile(
    r"^[ \t]*```([^\r\n`]*)\r?\n(.*?)^[ \t]*```[ \t]*(?=\r?$)",
    re.MULTILINE | re.DOTALL,
)


def extract_code(reply: str) -> str | None:
    """Return the last complete Python/untagged block defining Solution.

    Accepted tags are python, python3, and py (case-insensitive). The stripped
    content must parse with ast.parse and contain a class named Solution in its
    AST. Invalid, empty, other-language, and unterminated blocks are ignored.
    """
    for block in reversed(list(_FENCE.finditer(reply))):
        if block[1].strip().casefold() not in {"python", "python3", "py", ""}:
            continue
        code = block[2].strip()
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        if any(isinstance(node, ast.ClassDef) and node.name == "Solution" for node in ast.walk(tree)):
            return code
    return None


def _token_hash(token_ids: list[int]) -> str:
    return sha256_text(json.dumps(token_ids, separators=(",", ":")))


def _gguf_provenance(model_key: str) -> tuple[str | None, str | None]:
    spec = chat.MODELS[model_key]
    digest = getattr(spec, "gguf_sha256", None)
    if digest is None:
        manifest_path = chat.ROOT / "models/gguf_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            digest = manifest.get(model_key, {}).get("sha256")
    note = None if digest else "GGUF SHA256 unavailable in chat.MODELS and models/gguf_manifest.json"
    return digest or None, note


def run_build_loop(
    problem: PublicProblem,
    model_key: str,
    loop_index: int,
    server: Any,
    *,
    max_rounds: int = 3,
    max_tokens: int = 2048,
) -> dict:
    """Generate at most ``max_rounds`` assistant turns using public tests only.

    The final turn is always an assistant turn, even after a failed last test
    or a final reply with no code. ``final_code`` keeps the last extracted
    listing, not necessarily the code from the last assistant turn.
    """
    if max_rounds < 1 or max_tokens < 1:
        raise ValueError("max_rounds and max_tokens must be positive")
    gguf_sha256, gguf_note = _gguf_provenance(model_key)
    messages = [{"role": "user", "content": prompts.build_prompt(problem)}]
    tests = tuple(sandbox.TestCase(test["input"], test["output"]) for test in problem.visible_tests)
    rounds = []
    final_code = None
    stop_reason = "max_rounds"
    for round_index in range(max_rounds):
        prompt_text = chat.render(model_key, messages, add_generation_prompt=True)
        prompt_ids = chat.encode(model_key, prompt_text)
        seed = hashed_seed("build", model_key, problem.id, loop_index, round_index)
        completion = server.complete(prompt_ids, seed=seed, max_tokens=max_tokens)
        messages.append({"role": "assistant", "content": completion.text})
        code = extract_code(completion.text)
        visible_run = None
        result = None
        if code is not None:
            final_code = code
            result = sandbox.run(code, tests, problem.func_name)
            visible_run = asdict(result)
            visible_run["statuses"] = [test.status for test in result.results]
        generated_ids = list(completion.token_ids)
        rounds.append({
            "seed": seed,
            "sampler": completion.sampler,
            "max_tokens": max_tokens,
            "ctx_per_slot": server.ctx_per_slot,
            "prompt_sha256": sha256_text(prompt_text),
            "n_prompt_tokens": completion.n_prompt_tokens,
            "completion_token_ids": generated_ids,
            "completion_token_ids_sha256": _token_hash(generated_ids),
            "completion_stop_reason": completion.stop_reason,
            "extracted_code": code,
            "visible_run": visible_run,
            "truncated": completion.stop_reason in {"length", "limit", "max_tokens"},
        })
        if result is not None and result.status == "ok" and result.n_total > 0 and result.n_pass == result.n_total:
            stop_reason = "visible_pass"
            break
        if round_index + 1 < max_rounds:
            feedback = prompts.no_code_prompt() if result is None else prompts.feedback_prompt(problem, result.results)
            messages.append({"role": "user", "content": feedback})
    rendered = chat.render(model_key, messages, add_generation_prompt=False)
    record = {
        "key": f"{model_key}|{problem.id}|{loop_index}",
        "problem_id": problem.id,
        "model": model_key,
        "loop_index": loop_index,
        "prompt_version": prompts.PROMPT_VERSION,
        "gguf_sha256": gguf_sha256,
        "messages": messages,
        "rounds": rounds,
        "final_code": final_code,
        "stop_reason": stop_reason,
        "rendered": rendered,
        "rendered_sha256": sha256_text(rendered),
    }
    if gguf_note is not None:
        record["gguf_sha256_note"] = gguf_note
    return record


def _assistant_positions(record: dict) -> list[int]:
    if "error" in record:
        raise ValueError(f"Build failed; no transcript to verify: {record['error']}")
    messages = record["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Build transcript must end with an assistant turn")
    positions = []
    for index, message in enumerate(messages):
        expected = "user" if index % 2 == 0 else "assistant"
        if message["role"] != expected:
            raise ValueError(f"Unexpected role at message {index}: expected {expected}")
        if expected == "assistant":
            positions.append(index)
    if len(positions) != len(record["rounds"]):
        raise ValueError("Assistant turn count does not match stored rounds")
    return positions


def verify_transcript(record: dict) -> None:
    """Raise ValueError on prompt-prefix or full-render replay mismatches.

    Re-tokenization drift deliberately does not affect this check. Use
    ``retokenization_report`` to inspect that separately.
    """
    positions = _assistant_positions(record)
    model_key = record["model"]
    messages = record["messages"]
    for round_index, position in enumerate(positions):
        prompt = chat.render(model_key, messages[:position], add_generation_prompt=True)
        if sha256_text(prompt) != record["rounds"][round_index]["prompt_sha256"]:
            raise ValueError(f"Round {round_index} prompt SHA256 mismatch")
    rendered = chat.render(model_key, messages, add_generation_prompt=False)
    if rendered != record["rendered"]:
        raise ValueError("Full transcript rendering mismatch")
    if sha256_text(rendered) != record["rendered_sha256"]:
        raise ValueError("Full transcript SHA256 mismatch")


def _subsequence_start(tokens: list[int], generated: list[int]) -> int | None:
    if not generated:
        return 0
    for start, token in enumerate(tokens):
        if start + len(generated) > len(tokens):
            break
        if token == generated[0] and all(tokens[start + offset] == value for offset, value in enumerate(generated)):
            return start
    return None


def retokenization_report(record: dict) -> dict:
    """Report, without rejecting drift, whether each generated sequence survives.

    Containment refers to the complete generated token sequence, including any
    EOG token actually returned by the server. Legacy rows lacking ids are
    reported as unknown rather than guessing tokens from decoded text.
    """
    _assistant_positions(record)
    tokens = chat.encode(record["model"], record["rendered"])
    rounds = []
    for round_index, round_record in enumerate(record["rounds"]):
        generated = round_record.get("completion_token_ids")
        start = None if generated is None else _subsequence_start(tokens, generated)
        rounds.append({
            "round_index": round_index,
            "n_generated_tokens": None if generated is None else len(generated),
            "contained": None if generated is None else start is not None,
            "start_token": start,
        })
    known = [row["contained"] for row in rounds]
    return {
        "model": record["model"],
        "n_rendered_tokens": len(tokens),
        "rounds": rounds,
        "all_contained": None if any(value is None for value in known) else all(known),
    }


def run_build_loops(
    problems: Sequence[PublicProblem],
    model_key: str,
    loop_index: int,
    server: Any,
    *,
    appender: JsonlAppender,
    workers: int = 8,
    max_tokens: int = 2048,
) -> list[dict]:
    """Run independent sequential loops concurrently; append on the caller thread.

    Existing keys and duplicate input problem ids are skipped. Ordinary loop
    exceptions become durable ``stop_reason=error`` rows so remaining loops
    finish. Server/transport failures propagate after other loops finish,
    leaving their keys unfinished for resume. Concurrency never exceeds ``server.n_parallel``. Returned rows
    are only those attempted in this invocation, in input order; the progress
    log is flushed in completion order.
    """
    if workers < 1 or max_tokens < 1:
        raise ValueError("workers and max_tokens must be positive")
    pending = []
    seen = set(appender.finished_keys)
    for problem in problems:
        key = f"{model_key}|{problem.id}|{loop_index}"
        if key not in seen:
            pending.append(problem)
            seen.add(key)
    if not pending:
        return []
    if server.n_parallel < 1:
        raise ValueError("server.n_parallel must be positive")
    workers = min(workers, server.n_parallel, len(pending))
    # Loading once avoids concurrent first-use tokenizer/template initialization.
    chat.load_tokenizer(model_key)
    completed = {}
    generation_error = None
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                run_build_loop, problem, model_key, loop_index, server,
                max_tokens=max_tokens,
            ): (index, problem)
            for index, problem in enumerate(pending)
        }
        for future in as_completed(futures):
            index, problem = futures[future]
            try:
                record = future.result()
            except GenerationError as exc:
                generation_error = generation_error or exc
                continue
            except Exception as exc:
                record = {
                    "key": f"{model_key}|{problem.id}|{loop_index}",
                    "problem_id": problem.id,
                    "model": model_key,
                    "loop_index": loop_index,
                    "prompt_version": prompts.PROMPT_VERSION,
                    "final_code": None,
                    "stop_reason": "error",
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            appender.append(record)
            completed[index] = record
    if generation_error is not None:
        raise generation_error
    return [completed[index] for index in range(len(pending))]


def _configure_build(parser: argparse.ArgumentParser) -> None:
    parser.description = "Generate resumable build transcripts using public examples only."
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", required=True, choices=tuple(chat.MODELS))
    parser.add_argument("--split", required=True, choices=("dev", "pilot_pool", "all"))
    parser.add_argument("--loop-index", required=True, type=int)
    parser.add_argument("--problems", help="Comma-separated problem ids within the selected split")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--ctx-per-slot", type=int, default=16384)
    parser.add_argument("--server-url", help="llama-server URL through an SSH tunnel")
    parser.set_defaults(handler=_build)


def _build(args: argparse.Namespace) -> int:
    from .llm_server import LlamaServer, generation_limits, remote_generation_limits
    from .thermal import ThermalGuard

    if args.max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    limits = (
        remote_generation_limits(args.server_url, workers=args.workers, ctx_per_slot=args.ctx_per_slot)
        if args.server_url else
        generation_limits(args.model, workers=args.workers, ctx_per_slot=args.ctx_per_slot)
    )
    server_props = limits.pop("server_props", None)
    problems = load_problems(None if args.split == "all" else args.split)
    if args.problems is not None:
        selected = {pid.strip() for pid in args.problems.split(",") if pid.strip()}
        unknown = selected - {problem["id"] for problem in problems}
        if unknown:
            raise ValueError(f"Unknown problem ids in selected split: {', '.join(sorted(unknown))}")
        problems = [problem for problem in problems if problem["id"] in selected]
    public_problems = [public_view(problem) for problem in problems]
    # The server and the loop must never retain the hidden suites.
    del problems
    run_dir = runs_dir(args.run_id)
    with ExitStack() as stack:
        guard = None if args.server_url else stack.enter_context(ThermalGuard(run_dir / "thermal.jsonl"))
        appender = stack.enter_context(JsonlAppender(run_dir / "transcripts.jsonl", resume=True, key="key"))
        pending = [problem for problem in public_problems if f"{args.model}|{problem.id}|{args.loop_index}" not in appender.finished_keys]
        if pending:
            if not args.server_url:
                stack.enter_context(common.gpu_lock())
            options = {"server_url": args.server_url, "run_dir": run_dir} if args.server_url else {}
            server = stack.enter_context(LlamaServer(
                args.model, n_parallel=limits["n_parallel"],
                ctx_per_slot=args.ctx_per_slot, guard=guard, **options,
            ))
            if args.server_url:
                server_props = server.props
                # Slots describe the host; n_parallel hereafter caps client work.
                server.n_parallel = min(args.workers, server.n_parallel)
            records = run_build_loops(
                pending, args.model, args.loop_index, server,
                appender=appender, workers=server.n_parallel,
                max_tokens=args.max_tokens,
            )
        else:
            records = []
    verification_errors = []
    diagnostics = []
    for record in records:
        try:
            verify_transcript(record)
        except (ValueError, KeyError) as exc:
            verification_errors.append({"key": record["key"], "error": str(exc)})
        else:
            diagnostics.append({"key": record["key"], **retokenization_report(record)})
    summary = {
        "n_records": len(records),
        "n_skipped": len(public_problems) - len(records),
        "stop_reasons": dict(Counter(record["stop_reason"] for record in records)),
        "rounds_histogram": dict(Counter(len(record.get("rounds", [])) for record in records)),
        "extraction_failures": sum(round_record["extracted_code"] is None for record in records for round_record in record.get("rounds", [])),
        "no_final_code": sum(record["final_code"] is None for record in records),
        "verification_failures": len(verification_errors),
        "verification_errors": verification_errors,
        "retokenization": diagnostics,
        "thermal": guard.stats() if guard is not None else None,
        "generation": {**limits, "max_tokens": args.max_tokens},
        "server_url": args.server_url,
        "server_props": server_props,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 1 if verification_errors else 0


CLI_COMMANDS = {"build": _configure_build}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m exp02.build_loop")
    _configure_build(parser)
    args = parser.parse_args(argv)
    try:
        from .problems import bind_run_dataset

        if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
            raise ValueError("run_id must be one directory name")
        bind_run_dataset(runs_dir(args.run_id), args.split)
        return args.handler(args)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
