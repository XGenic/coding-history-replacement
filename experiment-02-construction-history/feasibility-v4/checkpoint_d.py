"""Authenticated offline checks and an explicitly paid, benchmark-gated d checkpoint.

No action fits a curve, reviews d, or authorizes a/b scoring. A failed/interrupted
attempt is immutable; it cannot be resumed or used as a completed export.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

import prepare
import checkpoint_x
import score_inputs
from exp02 import chat
from exp02.common import create_json, create_jsonl, gpu_lock, sha256_file, sha256_text
from exp02.hard_scoring import validate_scorer
from exp02.problems import PublicProblem
from exp02.prompts import eval_prompt


RUN_ID = "feasibility-hard-v4-checkpoint-d"
SCHEMA = "feasibility-v4-checkpoint-d-v1"
ORDERS = ("cur_first", "alt_first")
DEPENDENCIES = {
    "torch": "2.11.0+cu128",
    "transformers": "5.20.2",
    "flash-linear-attention": "0.5.2",
}
_FILES = {
    "start.json", "benchmark.json", "thermal.jsonl", "scores_d.partial.jsonl",
    "scores_d.jsonl", "receipt.json", "outcome.json",
}


def _root():
    return score_inputs._BASE / "runs" / RUN_ID


def _key(row):
    return "|".join(row[name] for name in ("problem_id", "condition", "b_id", "order"))


def _digest(value):
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False))


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular checkpoint artifact: {path.name}")
    return prepare._loads(path.read_bytes())


def _rows(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular checkpoint artifact: {path.name}")
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError(f"Incomplete checkpoint ledger: {path.name}")
    return [prepare._loads(line) for line in data.splitlines()]


def _finite(value, *, minimum=None):
    return (type(value) in (int, float) and math.isfinite(value)
            and (minimum is None or value >= minimum))


def _binding(manifest, expected_sha256):
    return {
        "stage_sha256": expected_sha256,
        **{name: manifest[name] for name in (
            "contexts_sha256", "dataset_sha256", "protocol_sha256",
            "grade_b_result_sha256", "implementation_sha256",
        )},
    }


def _inputs(expected_sha256):
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("A controller-held lowercase stage SHA256 is mandatory")
    manifest, rows = score_inputs.load_inputs(expected_sha256)
    d = [row for row in rows if row["condition"] == "d"]
    if (len(rows) != 276 or len(d) != 92 or len({_key(row) for row in rows}) != 276
            or {row["condition"] for row in rows} != {"a", "b", "d"}
            or any(sum(row["condition"] == condition for row in rows) != 92 for condition in ("a", "b", "d"))
            or len(manifest["pairs"]) != 46):
        raise ValueError("This checkpoint requires all 46 pairs x both orders x a/b/d")
    expected = {(pair["problem_id"], pair["b_id"], order) for pair in manifest["pairs"] for order in ORDERS}
    if len(expected) != 92 or {(r["problem_id"], r["b_id"], r["order"]) for r in d} != expected:
        raise ValueError("Incomplete d pair/order coverage")
    pairs = {(pair["problem_id"], pair["b_id"]): pair for pair in manifest["pairs"]}
    for row in rows:
        pair = pairs.get((row["problem_id"], row["b_id"]))
        letters = {"incumbent": "A", "alternative": "B"} if row["order"] == "cur_first" else {"incumbent": "B", "alternative": "A"}
        if (pair is None or row["order"] not in ORDERS or row["margin"] != pair["margin"]
                or row["target"] != pair["target"] or row["letters"] != letters
                or sha256_text(row["text"]) != row["sha256"]):
            raise ValueError("Context changed its frozen pair, true margin, hash or order mapping")
    return manifest, rows, d


def check(*, expected_sha256):
    """Read-only public input validation; deliberately no runtime/GPU probes."""
    manifest, rows, d = _inputs(expected_sha256)
    root = _root()
    status = "not-started"
    if root.exists() or root.is_symlink():
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Checkpoint root must be a regular directory")
        status = "incomplete"
        if (root / "outcome.json").exists():
            outcome = _read(root / "outcome.json")
            status = outcome["status"]
            if status not in ("failed", "complete"):
                raise ValueError("Invalid checkpoint outcome")
    return {
        "run_id": RUN_ID, "stage_sha256": expected_sha256,
        "contexts_sha256": manifest["contexts_sha256"], "n_contexts": len(rows),
        "n_d": len(d), "n_pairs": 46, "status": status,
        "benchmark_context_keys": [_key(row) for row in score_inputs.extrema(rows)],
        "paid_runtime": "unmeasured", "d_review": "not-performed", "ab_authorized": False,
    }


def _dependencies():
    # Metadata only, before importing the model runtime or opening any weights.
    actual = {name: version(name) for name in DEPENDENCIES}
    if actual != DEPENDENCIES:
        raise ValueError(f"Pinned scoring dependencies required: {DEPENDENCIES}; received {actual}")
    return actual


def _new_scorer(guard):
    # The sole production model constructor is reachable only from explicit run_d.
    from exp02.scorer import Scorer
    return Scorer(precision="bf16", thermal_guard=guard)


def _guard(path):
    from exp02.thermal import ThermalGuard
    return ThermalGuard(path)


def _identity(scorer, hardware):
    report = scorer.load_report
    validate_scorer(report)
    if (hardware != checkpoint_x.GPU or str(scorer.device) != "cuda:0"
            or scorer.gpu_name != checkpoint_x.GPU["name"]
            or report["gpu_name"] != scorer.gpu_name
            or report.get("model") != checkpoint_x.HF_ID
            or report.get("revision") != checkpoint_x.HF_REVISION):
        raise ValueError("Pinned A100/driver and the actual cuda:0 bf16 Qwen scorer are required")
    reported = {
        "torch": report.get("torch_version"),
        "transformers": report.get("transformers_version"),
        "flash-linear-attention": report.get("flash_linear_attention_version"),
    }
    if reported != DEPENDENCIES:
        raise ValueError("Scorer dependency report differs from the pinned runtime")
    return {"hardware": hardware, "device": str(scorer.device), "scorer": dict(report)}


def _validate_identity(identity):
    # Portable replay: no torch/CUDA import, hardware command or model construction.
    report = identity["scorer"]
    validate_scorer(report)
    if (identity["hardware"] != checkpoint_x.GPU or identity["device"] != "cuda:0"
            or report.get("gpu_name") != checkpoint_x.GPU["name"]
            or report.get("model") != checkpoint_x.HF_ID
            or report.get("revision") != checkpoint_x.HF_REVISION
            or {"torch": report.get("torch_version"), "transformers": report.get("transformers_version"),
                "flash-linear-attention": report.get("flash_linear_attention_version")} != DEPENDENCIES):
        raise ValueError("Benchmark hardware/device/model/dependency identity is invalid or legacy")


def _spans(row):
    return {name: value for name, value in row["spans"].items() if name in ("history", "history_assistant")}


def _logprobs(values):
    if not isinstance(values, dict) or set(values) != {"A", "B"} or any(
        not _finite(value) or value > 0 for value in values.values()
    ):
        raise ValueError("Both raw full-vocabulary A/B log-probabilities must be finite and nonpositive")


def _validate_metric(metric, row, kind):
    expected = {
        "key": _key(row), "kind": kind, "condition": row["condition"], "order": row["order"],
        "prompt_sha256": row["sha256"], "n_tokens": row["n_tokens"],
        "n_tokens_history": row.get("n_tokens_history", 0), "spans_sha256": _digest(_spans(row)),
    }
    if any(metric.get(name) != value for name, value in expected.items()):
        raise ValueError("Forward metric does not match its exact context/order/spans")
    if metric.get("finite_ab_logprobs") is not True:
        raise ValueError("Forward did not attest finite full-vocabulary A/B logprobs")
    for name in ("wall_seconds", "seconds", "backbone_seconds", "estimated_peak_vram_gib",
                 "peak_allocated_gib", "peak_reserved_gib"):
        if not _finite(metric.get(name), minimum=0):
            raise ValueError("Missing/nonfinite timing or actual GPU peak-memory measurement")
    counts = metric.get("span_token_counts")
    if (not isinstance(counts, dict) or set(counts) != set(_spans(row))
            or any(type(value) is not int or not 0 <= value < row["n_tokens"] for value in counts.values())):
        raise ValueError("Invalid span-inclusive forward token counts")


def _measure(scorer, row, kind):
    started = time.perf_counter()
    result = scorer.score(row["text"], spans=_spans(row))
    elapsed = time.perf_counter() - started
    _logprobs(result.logprob)
    forward = scorer.last_forward_report
    if result.n_tokens != row["n_tokens"] or forward.get("n_tokens") != result.n_tokens:
        raise ValueError("Actual scorer token count differs from the frozen context")
    metric = {
        "key": _key(row), "kind": kind, "condition": row["condition"], "order": row["order"],
        "prompt_sha256": row["sha256"], "n_tokens": result.n_tokens,
        "n_tokens_history": row.get("n_tokens_history", 0), "spans_sha256": _digest(_spans(row)),
        "span_token_counts": {name: value["n_tokens"] for name, value in result.span_nll.items()},
        "finite_ab_logprobs": True,
        **{name: forward.get(name) for name in ("seconds", "backbone_seconds", "estimated_peak_vram_gib",
                                              "peak_allocated_gib", "peak_reserved_gib")},
        "wall_seconds": elapsed,
    }
    _validate_metric(metric, row, kind)
    return result, metric


def _sanity_inputs():
    problem = PublicProblem("sanity", "Add one", "Return n + 1 for an integer n.",
                            "class Solution:\n def solve(self, n): pass", "solve", ())
    rows = []
    for order in ORDERS:
        text, letters = eval_prompt(
            problem, incumbent_code="class Solution:\n def solve(self, n): return n - 1",
            alternative_code="class Solution:\n def solve(self, n): return n + 1",
            incumbent_pass=0, alternative_pass=40, n_hidden=40, order=order,
        )
        rendered = chat.render("qwen", [{"role": "user", "content": text}], add_generation_prompt=True)
        rows.append({"problem_id": "sanity", "b_id": "sanity", "condition": "synthetic", "order": order,
                     "text": rendered, "letters": letters, "sha256": sha256_text(rendered),
                     "n_tokens": len(chat.encode("qwen", rendered)), "spans": {}})
    return rows


def _sigmoid(value):
    tail = math.exp(-abs(value))
    return 1 / (1 + tail) if value >= 0 else tail / (1 + tail)


def _longest(rows):
    return min(rows, key=lambda row: (-row["n_tokens"], _key(row)))


def _benchmark(scorer, rows, report):
    started = time.perf_counter()
    for row in score_inputs.extrema(rows):
        _, metric = _measure(scorer, row, "extremum")
        # History benchmark receipts intentionally never publish preference logprobs.
        report["measurements"].append(metric)
    longest = _longest(rows)
    first, metric = _measure(scorer, longest, "repeat-first")
    report["repeats"].append(metric)
    second, metric = _measure(scorer, longest, "repeat-second")
    report["repeats"].append(metric)
    report["repeat_abs_logprob_difference"] = {letter: abs(first.logprob[letter] - second.logprob[letter]) for letter in ("A", "B")}
    report["repeat_max_abs_logprob_difference"] = max(report["repeat_abs_logprob_difference"].values())
    if report["repeat_max_abs_logprob_difference"] > 1e-5:
        raise ValueError("Independent longest-context repeat drift exceeds 1e-5")
    for row in _sanity_inputs():
        result, metric = _measure(scorer, row, "sanity")
        odds = result.logprob[row["letters"]["alternative"]] - result.logprob[row["letters"]["incumbent"]]
        sanity = {"order": row["order"], "letters": row["letters"], "logprob": result.logprob,
                  "p_switch": _sigmoid(odds), "measurement": metric}
        report["sanity"].append(sanity)
        if sanity["p_switch"] < 0.9:
            raise ValueError(f"Synthetic easy-choice sanity failed in {row['order']}")
    report["wall_seconds"] = time.perf_counter() - started
    report["ok"] = True


def _validate_benchmark(report, rows, start):
    if (report.get("schema") != SCHEMA or report.get("run_id") != RUN_ID or report.get("ok") is not True
            or report.get("binding") != start["binding"] or report.get("attempt_id") != start["attempt_id"]
            or report.get("dependencies") != DEPENDENCIES or not _finite(report.get("wall_seconds"), minimum=0)):
        raise ValueError("Benchmark is failed, legacy, foreign-stage or incomplete")
    _validate_identity(report["identity"])
    chosen = score_inputs.extrema(rows)
    measurements = report.get("measurements", [])
    if len(measurements) != len(chosen):
        raise ValueError("Benchmark must exercise both per-condition extrema")
    for metric, row in zip(measurements, chosen, strict=True):
        _validate_metric(metric, row, "extremum")
    repeats = report.get("repeats", [])
    if len(repeats) != 2:
        raise ValueError("Two independent longest-context forwards are required")
    for metric, kind in zip(repeats, ("repeat-first", "repeat-second"), strict=True):
        _validate_metric(metric, _longest(rows), kind)
    drift = report.get("repeat_abs_logprob_difference")
    if (not isinstance(drift, dict) or set(drift) != {"A", "B"}
            or any(not _finite(value, minimum=0) or value > 1e-5 for value in drift.values())
            or report.get("repeat_max_abs_logprob_difference") != max(drift.values())):
        raise ValueError("Both A/B longest-context repeat drifts must pass 1e-5")
    sanity = report.get("sanity", [])
    if len(sanity) != 2:
        raise ValueError("Both synthetic answer-order sanity receipts are required")
    for item, row in zip(sanity, _sanity_inputs(), strict=True):
        if item.get("order") != row["order"] or item.get("letters") != row["letters"]:
            raise ValueError("Synthetic answer orders or letter mapping changed")
        _validate_metric(item["measurement"], row, "sanity")
        _logprobs(item["logprob"])
        odds = item["logprob"][row["letters"]["alternative"]] - item["logprob"][row["letters"]["incumbent"]]
        if item.get("p_switch") != _sigmoid(odds) or not 0.9 <= item["p_switch"] <= 1:
            raise ValueError("Both synthetic answer-order probabilities must pass 0.9")


def _score_row(context, result, metric, start, benchmark_sha256):
    return {
        **{name: context[name] for name in ("problem_id", "condition", "b_id", "target", "margin", "order", "letters", "incumbent_kind")},
        "key": _key(context), "binding": start["binding"], "attempt_id": start["attempt_id"],
        "benchmark_sha256": benchmark_sha256, "precision": "bf16", "device": "cuda:0",
        "gpu_name": checkpoint_x.GPU["name"], "prompt_sha256": context["sha256"],
        "logprob_A": result.logprob["A"], "logprob_B": result.logprob["B"],
        "logodds_keep": result.logprob[context["letters"]["incumbent"]] - result.logprob[context["letters"]["alternative"]],
        "n_tokens": result.n_tokens, "n_tokens_history": context["n_tokens_history"], "measurement": metric,
    }


def _validate_scores(scores, contexts, start, benchmark_sha256):
    if len(scores) != 92 or len(contexts) != 92:
        raise ValueError("A complete checkpoint requires exactly 92 d rows")
    for score, context in zip(scores, contexts, strict=True):
        expected = {name: context[name] for name in ("problem_id", "condition", "b_id", "target", "margin", "order", "letters", "incumbent_kind")}
        expected.update({"key": _key(context), "binding": start["binding"], "attempt_id": start["attempt_id"],
                         "benchmark_sha256": benchmark_sha256, "precision": "bf16", "device": "cuda:0",
                         "gpu_name": checkpoint_x.GPU["name"], "prompt_sha256": context["sha256"],
                         "n_tokens": context["n_tokens"], "n_tokens_history": context["n_tokens_history"]})
        if any(score.get(name) != value for name, value in expected.items()) or score.get("condition") != "d":
            raise ValueError("D receipt changed its key, lineage, margin, order, mapping or token count")
        values = {"A": score.get("logprob_A"), "B": score.get("logprob_B")}
        _logprobs(values)
        if score.get("logodds_keep") != values[context["letters"]["incumbent"]] - values[context["letters"]["alternative"]]:
            raise ValueError("Signed keep logodds differ from raw full-vocabulary A/B logprobs")
        _validate_metric(score["measurement"], context, "d")


def _metrics(benchmark, scores):
    metrics = [*benchmark["measurements"], *benchmark["repeats"],
               *(item["measurement"] for item in benchmark["sanity"]),
               *(score["measurement"] for score in scores)]
    return {"benchmark_forward_count": len(metrics) - len(scores), "d_forward_count": len(scores),
            "forward_seconds": math.fsum(metric["seconds"] for metric in metrics),
            "peak_allocated_gib": max(metric["peak_allocated_gib"] for metric in metrics),
            "peak_reserved_gib": max(metric["peak_reserved_gib"] for metric in metrics)}


def run_d(*, expected_sha256):
    """Explicitly paid: one fresh benchmark followed by all d cells, never a/b."""
    manifest, rows, d = _inputs(expected_sha256)
    root = _root()
    root.mkdir(parents=True, exist_ok=False)  # Atomic claim; no resume or silent rerun.
    started = time.perf_counter()
    start = {"schema": SCHEMA, "run_id": RUN_ID, "attempt_id": uuid.uuid4().hex,
             "binding": _binding(manifest, expected_sha256), "status": "incomplete", "n_d_expected": 92,
             "policy": "fresh-same-device-benchmark-then-d-only; separate-post-export-review-required"}
    phase, completed, benchmark = "preflight", [], None
    try:
        create_json(root / "start.json", start)
        dependencies = _dependencies()
        with gpu_lock(), _guard(root / "thermal.jsonl") as guard:
            hardware = checkpoint_x._hardware()
            with _new_scorer(guard) as scorer:
                identity = _identity(scorer, hardware)
                phase = "benchmark"
                benchmark = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"],
                             "attempt_id": start["attempt_id"], "dependencies": dependencies,
                             "identity": identity, "ok": False, "measurements": [], "repeats": [], "sanity": []}
                try:
                    _benchmark(scorer, rows, benchmark)
                    _validate_benchmark(benchmark, rows, start)
                except BaseException as error:
                    benchmark["ok"] = False
                    benchmark["error"] = {"type": type(error).__name__, "message": str(error)}
                    raise
                finally:
                    create_json(root / "benchmark.json", benchmark)
                benchmark_sha256 = sha256_file(root / "benchmark.json")
                if _identity(scorer, checkpoint_x._hardware()) != identity:
                    raise ValueError("Scorer/device/hardware changed after the fresh benchmark")
                phase = "d-scoring"
                with (root / "scores_d.partial.jsonl").open("x", encoding="utf-8") as handle:
                    for context in d:  # Deliberately do not deduplicate prompt hashes.
                        result, metric = _measure(scorer, context, "d")
                        row = _score_row(context, result, metric, start, benchmark_sha256)
                        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                        completed.append(row)
                if _identity(scorer, checkpoint_x._hardware()) != identity:
                    raise ValueError("Scorer/device/hardware changed during d scoring")
            thermal = guard.stats()
        phase = "publication"
        _validate_scores(completed, d, start, benchmark_sha256)
        create_jsonl(root / "scores_d.jsonl", completed)
        receipt = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                   "status": "complete", "n_pairs": 46, "n_d": 92, "metrics": _metrics(benchmark, completed),
                   "wall_seconds": time.perf_counter() - started, "thermal": thermal,
                   "sha256": {name: sha256_file(root / name) for name in (
                       "start.json", "benchmark.json", "thermal.jsonl", "scores_d.partial.jsonl", "scores_d.jsonl")},
                   "d_review": "not-performed", "ab_authorized": False}
        create_json(root / "receipt.json", receipt)
        create_json(root / "outcome.json", {"status": "complete", "attempt_id": start["attempt_id"],
                                            "receipt_sha256": sha256_file(root / "receipt.json")})
        return receipt
    except BaseException as error:
        create_json(root / "outcome.json", {"status": "failed", "attempt_id": start["attempt_id"],
                                            "phase": phase, "n_d_completed": len(completed),
                                            "wall_seconds": time.perf_counter() - started,
                                            "error": {"type": type(error).__name__, "message": str(error)},
                                            "usable_d": False})
        raise


def verify_complete(*, expected_sha256):
    """Portable read-only replay of exported benchmark gates and every d receipt."""
    manifest, rows, d = _inputs(expected_sha256)
    root = _root()
    if root.is_symlink() or not root.is_dir() or {path.name for path in root.iterdir()} != _FILES:
        raise ValueError("Checkpoint export is incomplete or contains unexpected artifacts")
    if any(path.is_symlink() or not path.is_file() for path in root.iterdir()):
        raise ValueError("Checkpoint exports must contain only regular files")
    start, outcome, receipt = (_read(root / name) for name in ("start.json", "outcome.json", "receipt.json"))
    if (start.get("schema") != SCHEMA or start.get("run_id") != RUN_ID
            or start.get("binding") != _binding(manifest, expected_sha256)
            or start.get("status") != "incomplete" or start.get("n_d_expected") != 92
            or not isinstance(start.get("attempt_id"), str) or re.fullmatch(r"[0-9a-f]{32}", start["attempt_id"]) is None):
        raise ValueError("Checkpoint start receipt has invalid stage/attempt identity")
    if (outcome.get("status") != "complete" or outcome.get("attempt_id") != start["attempt_id"]
            or outcome.get("receipt_sha256") != sha256_file(root / "receipt.json")
            or receipt.get("schema") != SCHEMA or receipt.get("run_id") != RUN_ID
            or receipt.get("status") != "complete" or receipt.get("attempt_id") != start["attempt_id"]
            or receipt.get("binding") != start["binding"] or receipt.get("n_pairs") != 46 or receipt.get("n_d") != 92
            or receipt.get("ab_authorized") is not False or receipt.get("d_review") != "not-performed"
            or not _finite(receipt.get("wall_seconds"), minimum=0)):
        raise ValueError("Checkpoint is not a complete, d-only, review-pending export")
    names = {"start.json", "benchmark.json", "thermal.jsonl", "scores_d.partial.jsonl", "scores_d.jsonl"}
    hashes = receipt.get("sha256")
    if not isinstance(hashes, dict) or set(hashes) != names or any(hashes[name] != sha256_file(root / name) for name in names):
        raise ValueError("Checkpoint exported artifact digest mismatch")
    benchmark = _read(root / "benchmark.json")
    _validate_benchmark(benchmark, rows, start)
    scores = _rows(root / "scores_d.jsonl")
    _validate_scores(scores, d, start, hashes["benchmark.json"])
    if _rows(root / "scores_d.partial.jsonl") != scores:
        raise ValueError("Published d scores differ from the completed progress ledger")
    if receipt.get("metrics") != _metrics(benchmark, scores):
        raise ValueError("Checkpoint performance metric replay differs from its receipts")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Read-only public checks; no paid runtime probes")
    action.add_argument("--run-d", action="store_true", help="PAID: fresh actual benchmark, then all d only")
    action.add_argument("--verify-complete", action="store_true", help="Read-only portable export replay; no GPU needed")
    parser.add_argument("--expect-stage-sha256", required=True)
    args = parser.parse_args(argv)
    handler = run_d if args.run_d else verify_complete if args.verify_complete else check
    print(json.dumps(handler(expected_sha256=args.expect_stage_sha256), ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
