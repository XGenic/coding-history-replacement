"""M4: normalized hidden scoring, independent Y samples, and staged screening.

``screen`` resumes flushed progress logs, repairs an incomplete final progress
row after interruption, and publishes final artifacts atomically without
overwriting them. Local generation holds the shared GPU lock for one thermally
guarded Ministral server; remote generation records the host's properties and
uses neither the laptop guard nor its GPU lock. Generation receives only
PublicProblem views.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import json
from pathlib import Path
from weakref import WeakKeyDictionary

from . import build_loop, chat, common, sandbox
from .common import JsonlAppender, create_json, create_jsonl, hashed_seed, runs_dir, sha256_text
from .llm_server import LlamaServer, generation_limits, remote_generation_limits
from .normalize import normalize
from .problems import PublicProblem, load_problems, public_view
from .prompts import PROMPT_VERSION, build_prompt
from .thermal import ThermalGuard

TARGETS = (-2, 0, 1, 3, 8)
TARGET_ORDER = tuple(sorted(TARGETS, key=lambda target: (abs(target), target)))
_HIDDEN_ROWS: WeakKeyDictionary = WeakKeyDictionary()


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]




def _score_key(row: Mapping) -> str:
    return f"{row['problem_id']}|{row['code_sha256']}"


def _sample_key(row: Mapping) -> str:
    return f"{row['problem_id']}|{row['sample_index']}"


def _transcript_key(row: Mapping) -> str:
    return f"{row['model']}|{row['problem_id']}|{row['loop_index']}"


def _cache_rows(appender: JsonlAppender) -> dict[str, dict]:
    # JsonlAppender exposes finished keys but not their values. Read them once
    # per appender, keeping this index no longer than the appender itself.
    if appender not in _HIDDEN_ROWS:
        _HIDDEN_ROWS[appender] = {_score_key(row): row for row in _rows(appender.path)}
    return _HIDDEN_ROWS[appender]


def _testcases(problem: Mapping) -> tuple[sandbox.TestCase, ...]:
    return tuple(sandbox.TestCase(**test) for test in problem["hidden_tests"])


def _score_row(problem: Mapping, code_hash: str, result: sandbox.RunResult) -> dict:
    return {
        "problem_id": problem["id"], "code_sha256": code_hash,
        "n_pass": result.n_pass, "n_total": result.n_total,
        "statuses": [test.status for test in result.results],
    }


def hidden_score(problem: Mapping, code: str, cache_appender: JsonlAppender) -> dict:
    """Score exactly the normalized listing, reusing its problem-specific cache."""
    code = normalize(code)
    code_hash = sha256_text(code)
    key = f"{problem['id']}|{code_hash}"
    cache = _cache_rows(cache_appender)
    if key not in cache:
        result = sandbox.run(code, _testcases(problem), problem["func_name"])
        row = _score_row(problem, code_hash, result)
        cache_appender.append(row)
        cache[key] = row
    return cache[key]


def hidden_score_many(
    candidates: Sequence[tuple[Mapping, str]], cache_appender: JsonlAppender,
    *, workers: int = 8,
) -> list[dict]:
    """Batch (full problem, source code) pairs; dedupe jobs and preserve order."""
    if workers < 1:
        raise ValueError("workers must be positive")
    workers = min(workers, 8)
    cache = _cache_rows(cache_appender)
    keys = []
    pending = {}
    for problem, raw_code in candidates:
        code = normalize(raw_code)
        code_hash = sha256_text(code)
        key = f"{problem['id']}|{code_hash}"
        keys.append(key)
        if key not in cache and key not in pending:
            pending[key] = (problem, code, code_hash)
    if pending:
        tests_by_problem = {}
        jobs = []
        for problem, code, _ in pending.values():
            problem_id = problem["id"]
            if problem_id not in tests_by_problem:
                tests_by_problem[problem_id] = _testcases(problem)
            jobs.append((code, tests_by_problem[problem_id], problem["func_name"]))
        pending_items = list(pending.items())
        for start in range(0, len(jobs), workers):
            results = sandbox.run_many(jobs[start:start + workers], workers=workers)
            batch = pending_items[start:start + workers]
            for (key, (problem, _, code_hash)), result in zip(batch, results, strict=True):
                row = _score_row(problem, code_hash, result)
                cache_appender.append(row)
                cache[key] = row
    return [cache[key] for key in keys]


def _normalize_source(code: str | None) -> tuple[str | None, str | None]:
    if code is None:
        return None, "No code block extracted"
    try:
        return normalize(code), None
    except SyntaxError as exc:
        return None, str(exc)


def sample_bpool(
    problems: Sequence[PublicProblem], server, appender: JsonlAppender,
    *, n_samples: int = 30, max_tokens: int = 2048,
    model_key: str = "ministral", sample_indices: Sequence[int] | None = None,
    seed_namespace: str = "bpool", source_tag: str | None = None,
) -> list[dict]:
    """Single-shot independent samples (legacy defaults remain Ministral).

    ``code`` is normalized or None; ``extracted_code`` and ``raw_text`` retain
    the source. Failed extraction/parsing is a recorded sample, never resampled.
    """
    if n_samples < 1 or max_tokens < 1:
        raise ValueError("n_samples and max_tokens must be positive")
    indices = tuple(range(n_samples) if sample_indices is None else sample_indices)
    if len(set(indices)) != len(indices) or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("sample_indices must be distinct nonnegative integers")
    if model_key not in chat.MODELS:
        raise ValueError(f"Unknown source model: {model_key}")
    stored = {_sample_key(row): row for row in _rows(appender.path)}
    output = []
    for problem in problems:
        missing = [i for i in indices if f"{problem.id}|{i}" not in appender.finished_keys]
        if missing:
            rendered = chat.render(
                model_key, [{"role": "user", "content": build_prompt(problem)}],
                add_generation_prompt=True,
            )
            prompt_ids = chat.encode(model_key, rendered)
            with ThreadPoolExecutor(max_workers=server.n_parallel) as executor:
                futures = {
                    executor.submit(
                        server.complete, prompt_ids=prompt_ids,
                        seed=hashed_seed(seed_namespace, model_key, problem.id, index),
                        max_tokens=max_tokens,
                    ): index
                    for index in missing
                }
                error = None
                try:
                    for future in as_completed(futures):
                        if future.cancelled():
                            continue
                        index = futures[future]
                        try:
                            completion = future.result()
                        except BaseException as exc:
                            if error is None:
                                error = exc
                            for pending in futures:
                                pending.cancel()
                            continue
                        extracted = build_loop.extract_code(completion.text)
                        code, parse_error = _normalize_source(extracted)
                        row = {
                            "problem_id": problem.id, "sample_index": index,
                            "seed": hashed_seed(seed_namespace, model_key, problem.id, index),
                            "sampler": completion.sampler, "prompt_version": PROMPT_VERSION,
                            "max_tokens": max_tokens, "ctx_per_slot": server.ctx_per_slot,
                            "raw_text": completion.text, "truncated": completion.stop_reason == "length",
                            "stop_reason": completion.stop_reason, "extracted_code": extracted,
                            "code": code, "parse_error": parse_error,
                            "code_sha256": sha256_text(code) if code is not None else None,
                        }
                        if source_tag is not None:
                            row.update({
                                "source_model": model_key, "source_tag": source_tag,
                                "gguf_sha256": build_loop._gguf_provenance(model_key)[0],
                                "prompt_sha256": sha256_text(rendered),
                            })
                        appender.append(row)
                        stored[_sample_key(row)] = row
                except BaseException:
                    for pending in futures:
                        pending.cancel()
                    raise
                if error is not None:
                    raise error
        output.extend(stored[f"{problem.id}|{index}"] for index in indices)
    return output


def select_bs(
    problem_id: str, a: Mapping, a_prime: Mapping, candidates: Sequence[Mapping],
) -> tuple[list[dict], list[int]]:
    """Select unique normalized alternatives under the pre-registered rule.

    Stored margins are deliberately ignored: quality always comes from the
    stored hidden pass counts relative to A, including when A-prime is supplied.
    """
    incumbents = {a["code"], a_prime["code"]}
    unique = {}
    for candidate in sorted(candidates, key=lambda row: row["sample_index"]):
        if candidate["code"] not in incumbents:
            unique.setdefault(candidate["code_sha256"], candidate)
    unused = list(unique.values())
    selected, missing = [], []
    for target in TARGET_ORDER:
        eligible = []
        for candidate in unused:
            margin = candidate["n_pass"] - a["n_pass"]
            if (target == 0 and margin == 0) or (target * margin > 0):
                b_id = f"s{candidate['sample_index']:02d}"
                eligible.append((
                    (abs(margin - target), abs(margin), hashed_seed("bselect", problem_id, b_id)),
                    candidate, margin, b_id,
                ))
        if not eligible:
            missing.append(target)
            continue
        _, candidate, margin, b_id = min(eligible, key=lambda entry: entry[0])
        unused.remove(candidate)
        selected.append({
            "b_id": b_id, "sample_index": candidate["sample_index"],
            "target": target, "margin": margin, "code": candidate["code"],
            "code_sha256": candidate["code_sha256"], "n_pass": candidate["n_pass"],
        })
    return selected, missing



def _exclusion_key(row: Mapping) -> str:
    return sha256_text(json.dumps(dict(row), sort_keys=True, ensure_ascii=False))


def _selection_exclusions(problem_id, a, a_prime, candidates, bs, missing, exclude):
    seen = {}
    selected = {row["sample_index"] for row in bs}
    for candidate in sorted(candidates, key=lambda row: row["sample_index"]):
        details = {"sample_index": candidate["sample_index"], "code_sha256": candidate["code_sha256"]}
        if candidate["code"] in (a["code"], a_prime["code"]):
            exclude(problem_id, 4, "identical_to_incumbent", kind="candidate", **details)
        elif candidate["code_sha256"] in seen:
            exclude(problem_id, 4, "duplicate_code", kind="candidate", kept_sample_index=seen[candidate["code_sha256"]], **details)
        else:
            seen[candidate["code_sha256"]] = candidate["sample_index"]
            if candidate["sample_index"] not in selected:
                exclude(problem_id, 4, "not_selected", kind="candidate", **details)
    for target in missing:
        exclude(problem_id, 4, "missing_target", kind="cell", target=target)


def _summary(run_id, split, problems, stages, items, exclusions):
    margins = Counter(b["margin"] for item in items for b in item["bs"])
    fractions = Counter(item["a"]["n_pass"] / item["n_hidden"] for item in items)
    problem_ids = {problem["id"] for problem in problems}
    reasons = Counter(
        f"{row['stage']}:{row['reason']}" for row in exclusions if row["problem_id"] in problem_ids
    )
    return {
        "run_id": run_id, "split": split, "n_problems": len(problems), "n_items": len(items),
        "counts_per_stage": stages,
        "exclusions_by_stage_reason": dict(sorted(reasons.items())),
        "per_target_fill_rates": {
            str(target): {
                "filled": (filled := sum(any(b["target"] == target for b in item["bs"]) for item in items)),
                "missing": len(items) - filled, "total": len(items),
                "rate": filled / len(items) if items else None,
            }
            for target in TARGETS
        },
        "realized_margin_distribution": {str(margin): count for margin, count in sorted(margins.items())},
        "pass_a_over_n_distribution": {
            "histogram": {str(fraction): count for fraction, count in sorted(fractions.items())},
            "values": [
                {"problem_id": item["problem_id"], "n_pass": item["a"]["n_pass"],
                 "n_hidden": item["n_hidden"], "fraction": item["a"]["n_pass"] / item["n_hidden"]}
                for item in items
            ],
        },
    }


def screen(
    run_id: str, split: str, *, workers: int = 8,
    max_tokens: int = 2048, ctx_per_slot: int = 8192,
    server_url: str | None = None,
) -> dict:
    """Apply all four inclusion stages, resume progress, and create final items.

    All X loop-0 transcripts must already exist. Cached generation/scoring is
    reused; a fully cached resume does not load a model. If final items were
    written before an interruption, they must exactly match the reconstructed
    result before the still-missing summary can be created.
    """
    if split not in ("dev", "pilot_pool"):
        raise ValueError(f"Unknown problem split: {split}")
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    limits = (
        remote_generation_limits(server_url, workers=workers, ctx_per_slot=ctx_per_slot)
        if server_url else
        generation_limits("ministral", workers=workers, ctx_per_slot=ctx_per_slot)
    )
    server_props = limits.pop("server_props", None)
    workers = min(workers, 8)
    directory = runs_dir(run_id)
    items_path, summary_path = directory / "items.jsonl", directory / "screen_summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Screen already finalized: {summary_path}")
    problems = load_problems(split)
    transcripts_path = directory / "transcripts.jsonl"
    stages = {}
    with ExitStack() as stack:
        transcript_log = stack.enter_context(JsonlAppender(transcripts_path, resume=True, key=_transcript_key))
        transcripts = {_transcript_key(row): row for row in _rows(transcripts_path)}
        missing = [f"qwen|{p['id']}|0" for p in problems if f"qwen|{p['id']}|0" not in transcripts]
        if missing:
            raise ValueError("Run the build CLI for X loop 0 before screening; missing transcripts: " + ", ".join(missing))
        if any(transcripts[f"qwen|{p['id']}|0"].get("stop_reason") == "error" for p in problems):
            raise ValueError("Resolve recorded X build errors under a new run id before screening")
        guard = None if server_url else stack.enter_context(ThermalGuard(directory / "thermal.jsonl"))
        hidden = stack.enter_context(JsonlAppender(directory / "hidden_runs.jsonl", resume=True, key=_score_key))
        pool_log = stack.enter_context(JsonlAppender(directory / "bpool.jsonl", resume=True, key=_sample_key))
        exclusion_log = stack.enter_context(JsonlAppender(directory / "screen_exclusions.jsonl", resume=True, key=_exclusion_key))

        def exclude(problem_id, stage, reason, *, kind="problem", **details):
            exclusion_log.append({"problem_id": problem_id, "stage": stage, "reason": reason, "kind": kind, **details})

        # Stages 1-2 run entirely on CPU, before any model is started.
        a_by_id = {}
        parseable = []
        for problem in problems:
            key = f"qwen|{problem['id']}|0"
            raw = transcripts[key]["final_code"]
            code, error = _normalize_source(raw)
            if code is None:
                exclude(problem["id"], 1, "no_final_code" if raw is None else "parse_error", transcript_key=key, detail=error)
                continue
            a_by_id[problem["id"]] = {"code": code, "code_sha256": sha256_text(code), "transcript_key": key}
            parseable.append(problem)
        scores = hidden_score_many([(p, a_by_id[p["id"]]["code"]) for p in parseable], hidden, workers=workers)
        eligible = []
        for problem, score in zip(parseable, scores, strict=True):
            a_by_id[problem["id"]]["n_pass"] = score["n_pass"]
            if not 0 < score["n_pass"] < len(problem["hidden_tests"]):
                exclude(problem["id"], 2, "a_not_partial", n_pass=score["n_pass"], n_hidden=len(problem["hidden_tests"]))
            else:
                eligible.append(problem)
        stages["1"] = {"entered": len(problems), "passed": len(parseable), "excluded": len(problems) - len(parseable)}
        stages["2"] = {"entered": len(parseable), "passed": len(eligible), "excluded": len(parseable) - len(eligible)}

        # Lazily acquire one locked server, keeping it alive across stages 3-4.
        with ExitStack() as generation:
            server = None

            def generation_server():
                nonlocal server, server_props
                if server is None:
                    if not server_url:
                        generation.enter_context(common.gpu_lock())
                    options = {"server_url": server_url, "run_dir": directory} if server_url else {}
                    server = generation.enter_context(LlamaServer(
                        "ministral", n_parallel=limits["n_parallel"],
                        ctx_per_slot=ctx_per_slot, guard=guard, **options,
                    ))
                    if server_url:
                        server_props = server.props
                        server.n_parallel = min(workers, server.n_parallel)
                return server

            need_samples = any(f"{p['id']}|{i}" not in pool_log.finished_keys for p in eligible for i in range(30))
            pool = sample_bpool(
                [public_view(p) for p in eligible],
                generation_server() if need_samples else None, pool_log,
                max_tokens=max_tokens,
            )
            by_id = {p["id"]: p for p in eligible}
            candidates_by_id = {p["id"]: [] for p in eligible}
            valid = []
            for row in pool:
                if row["code"] is None:
                    exclude(row["problem_id"], 3, "no_code" if row["extracted_code"] is None else "parse_error", kind="candidate", sample_index=row["sample_index"], detail=row["parse_error"])
                else:
                    valid.append(row)
            scores = hidden_score_many([(by_id[row["problem_id"]], row["code"]) for row in valid], hidden, workers=workers)
            for row, score in zip(valid, scores, strict=True):
                candidates_by_id[row["problem_id"]].append({**row, "n_pass": score["n_pass"]})
            bracketed = []
            for problem in eligible:
                candidates = candidates_by_id[problem["id"]]
                a_pass = a_by_id[problem["id"]]["n_pass"]
                below = sum(row["n_pass"] < a_pass for row in candidates)
                above = sum(row["n_pass"] > a_pass for row in candidates)
                if below and above:
                    bracketed.append(problem)
                else:
                    exclude(problem["id"], 3, "bpool_not_bracketed", n_below=below, n_above=above, n_parseable=len(candidates))
            stages["3"] = {"entered": len(eligible), "passed": len(bracketed), "excluded": len(eligible) - len(bracketed)}

            matches = {}
            unmatched = bracketed
            for loop_index in range(5):
                if not unmatched:
                    break
                needs_build = any(
                    f"ministral|{p['id']}|{loop_index}" not in transcript_log.finished_keys
                    for p in unmatched
                )
                build_server = generation_server() if needs_build else None
                new = build_loop.run_build_loops(
                    [public_view(p) for p in unmatched], "ministral", loop_index,
                    build_server,
                    appender=transcript_log,
                    workers=build_server.n_parallel if build_server is not None else workers,
                    max_tokens=max_tokens,
                )
                transcripts.update((_transcript_key(row), row) for row in new)
                if any(transcripts[f"ministral|{p['id']}|{loop_index}"].get("stop_reason") == "error" for p in unmatched):
                    raise ValueError("Resolve recorded Y build errors under a new run id before screening")
                valid_matches = []
                for problem in unmatched:
                    key = f"ministral|{problem['id']}|{loop_index}"
                    raw = transcripts[key]["final_code"]
                    code, error = _normalize_source(raw)
                    if code is None:
                        exclude(problem["id"], 4, "no_final_code" if raw is None else "parse_error", kind="match_candidate", transcript_key=key, loop_index=loop_index, detail=error)
                    else:
                        valid_matches.append((problem, code, key))
                scores = hidden_score_many([(p, code) for p, code, _ in valid_matches], hidden, workers=workers)
                for (problem, code, key), score in zip(valid_matches, scores, strict=True):
                    a = a_by_id[problem["id"]]
                    if score["n_pass"] != a["n_pass"]:
                        exclude(problem["id"], 4, "pass_count_mismatch", kind="match_candidate", transcript_key=key, loop_index=loop_index, n_pass=score["n_pass"], a_n_pass=a["n_pass"])
                    elif code == a["code"]:
                        exclude(problem["id"], 4, "identical_to_a", kind="match_candidate", transcript_key=key, loop_index=loop_index)
                    else:
                        matches[problem["id"]] = {"code": code, "code_sha256": sha256_text(code), "n_pass": score["n_pass"], "transcript_key": key}
                unmatched = [p for p in unmatched if p["id"] not in matches]
            for problem in unmatched:
                exclude(problem["id"], 4, "no_matched_aprime", n_loops=5, a_n_pass=a_by_id[problem["id"]]["n_pass"])
            stages["4"] = {"entered": len(bracketed), "passed": len(matches), "excluded": len(bracketed) - len(matches)}

        items = []
        for problem in bracketed:
            problem_id = problem["id"]
            if problem_id not in matches:
                continue
            a, a_prime = a_by_id[problem_id], matches[problem_id]
            candidates = candidates_by_id[problem_id]
            bs, missing_targets = select_bs(problem_id, a, a_prime, candidates)
            _selection_exclusions(problem_id, a, a_prime, candidates, bs, missing_targets, exclude)
            items.append({"problem_id": problem_id, "n_hidden": len(problem["hidden_tests"]), "a": a, "a_prime": a_prime, "bs": bs, "missing_targets": missing_targets})
        summary = _summary(run_id, split, problems, stages, items, _rows(exclusion_log.path))
        summary["thermal"] = guard.stats() if guard is not None else None
        summary["generation"] = {**limits, "max_tokens": max_tokens}
        summary["server_url"] = server_url
        summary["server_props"] = server_props
        if items_path.exists():
            if _rows(items_path) != items:
                raise ValueError(f"Existing final items disagree with resumed screening: {items_path}")
        else:
            create_jsonl(items_path, items)
        create_json(summary_path, summary)
    return summary


def _screen_cli(args: argparse.Namespace) -> int:
    summary = screen(
        args.run_id, args.split, workers=args.workers,
        max_tokens=args.max_tokens, ctx_per_slot=args.ctx_per_slot,
        server_url=args.server_url,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def _configure_screen(parser: argparse.ArgumentParser) -> None:
    parser.description = "Resume normalized B-pool screening and create kept items."
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", required=True, choices=("dev", "pilot_pool"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--ctx-per-slot", type=int, default=16384)
    parser.add_argument("--server-url", help="llama-server URL through an SSH tunnel")
    parser.set_defaults(handler=_screen_cli)


CLI_COMMANDS = {"screen": _configure_screen}
