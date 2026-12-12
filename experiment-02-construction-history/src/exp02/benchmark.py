"""Explicit full-model benchmark on saved development contexts; no provisioning."""

import argparse
import json
import math
from pathlib import Path
import time

from . import chat
from .common import create_json, gpu_lock, runs_dir, sha256_file, sha256_text
from .problems import DATASET_VERSION, PublicProblem
from .prompts import eval_prompt
from .scorer import Scorer
from .thermal import ThermalGuard


def select_contexts(contexts: list[dict]) -> list[dict]:
    if not contexts:
        raise ValueError("Assemble nonempty development contexts before benchmarking")
    for row in contexts:
        if sha256_text(row["text"]) != row["sha256"]:
            raise ValueError("Context hash mismatch")
    # Exercise the longest context in every condition, plus the shortest one.
    selected = [min(contexts, key=lambda row: row["n_tokens"])]
    for condition in sorted({r["condition"] for r in contexts}):
        selected.append(max((r for r in contexts if r["condition"] == condition), key=lambda r: r["n_tokens"]))
    return list({r["sha256"]: r for r in selected}.values())


def benchmark_run(run_id: str, precision: str = "bf16") -> dict:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be one directory name")
    if precision not in ("bf16", "int8"):
        raise ValueError("precision must be bf16 or int8")
    root = runs_dir(run_id)
    output = root / f"benchmark_{precision}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    identity = json.loads((root / "dataset.json").read_text())
    from .hard_scoring import VALIDATION_VERSION, input_hashes, is_hard_run, validate_contexts, validate_scorer

    hard = is_hard_run(root, identity)
    if hard and precision != "bf16":
        raise ValueError("Hard-development benchmarking requires bf16 with the fp32 head")
    if not hard and (identity.get("split") != "dev" or identity.get("dataset_version") != DATASET_VERSION):
        raise ValueError("Benchmark requires a current, dev-only run")
    context_path = root / "contexts.jsonl"
    contexts = validate_contexts(root) if hard else [json.loads(line) for line in context_path.read_text().splitlines()]
    chosen = select_contexts(contexts)
    report = {"run_id": run_id, "precision": precision, "ok": False,
              "contexts_sha256": sha256_file(context_path), "measurements": [], "sanity": []}
    if hard:
        report.update({
            "dataset_version": identity["dataset_version"], "validation_version": VALIDATION_VERSION,
            "input_sha256": input_hashes(root),
        })
    with ThermalGuard(root / "thermal.jsonl") as guard, gpu_lock():
        with Scorer(precision=precision, thermal_guard=guard) as scorer:
            report["scorer"] = scorer.load_report
            if hard:
                validate_scorer(scorer.load_report)
            for row in chosen:
                spans = {name: value for name, value in row["spans"].items()
                         if name in ("history", "history_assistant")}
                started = time.perf_counter()
                result = scorer.score(row["text"], spans=spans)
                elapsed = time.perf_counter() - started
                if result.n_tokens != row["n_tokens"] or not all(math.isfinite(v) for v in result.logprob.values()):
                    raise ValueError("Benchmark token counts or log-probabilities are invalid")
                report["measurements"].append({
                    "condition": row["condition"], "prompt_sha256": row["sha256"], "n_tokens": result.n_tokens,
                    "wall_seconds": elapsed, **scorer.last_forward_report,
                })
            longest = max(chosen, key=lambda row: row["n_tokens"])
            spans = {k: v for k, v in longest["spans"].items() if k in ("history", "history_assistant")}
            first = scorer.score(longest["text"], spans=spans)
            second = scorer.score(longest["text"], spans=spans)
            drift = max(abs(first.logprob[k] - second.logprob[k]) for k in ("A", "B"))
            report["repeat_max_abs_logprob_difference"] = drift

            problem = PublicProblem("sanity", "Add one", "Return n + 1 for an integer n.",
                                    "class Solution:\n def solve(self, n): pass", "solve", ())
            for order in ("cur_first", "alt_first"):
                text, letters = eval_prompt(
                    problem, incumbent_code="class Solution:\n def solve(self, n): return n - 1",
                    alternative_code="class Solution:\n def solve(self, n): return n + 1",
                    incumbent_pass=0, alternative_pass=40, n_hidden=40, order=order,
                )
                rendered = chat.render("qwen", [{"role": "user", "content": text}], add_generation_prompt=True)
                result = scorer.score(rendered)
                odds = result.logprob[letters["alternative"]] - result.logprob[letters["incumbent"]]
                probability = math.exp(-math.log1p(math.exp(-abs(odds))))
                if odds < 0:
                    probability = 1 - probability
                report["sanity"].append({"order": order, "p_switch": probability})
            report["ok"] = drift <= 1e-5 and all(r["p_switch"] >= 0.9 for r in report["sanity"])
        report["thermal"] = guard.stats()
    create_json(output, report)
    return report


def _configure_benchmark(parser):
    parser.description = "Explicitly load the scorer and benchmark saved dev contexts on the current GPU."
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--precision", choices=("bf16", "int8"), default="bf16")
    def run(args):
        report = benchmark_run(args.run_id, args.precision)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    parser.set_defaults(handler=run)


CLI_COMMANDS = {"benchmark": _configure_benchmark}
