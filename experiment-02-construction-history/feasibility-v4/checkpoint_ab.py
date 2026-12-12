"""Offline authenticated a/b checks and an explicit fresh-benchmark paid checkpoint.

An existing attempt is immutable, including failed or interrupted progress. Nothing
resumes, rescores d, selects pairs, analyzes outcomes, or launches further work.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid

import ab_plan
import checkpoint_d as d
import score_inputs
from exp02.common import create_json, create_jsonl, gpu_lock, sha256_file, sha256_text


RUN_ID = "feasibility-hard-v4-checkpoint-ab"
SCHEMA = "feasibility-v4-checkpoint-ab-v1"
ORDERS = d.ORDERS
DEPENDENCIES = d.DEPENDENCIES
_FILES = {
    "start.json", "benchmark.json", "thermal.jsonl", "scores_ab.partial.jsonl",
    "scores_ab.jsonl", "receipt.json", "outcome.json",
}
_HASHED_FILES = _FILES - {"receipt.json", "outcome.json"}
_LINEAGE = (
    "manifest_sha256", "checkpoint_d_receipt_sha256", "review_d_result_sha256",
    "benchmark_d_sha256", "scores_d_sha256",
)
_POLICY = "fresh-same-scorer-ab-benchmark-then-all-ab; no-resume-no-analysis-no-continuation"
# Local seams allow synthetic tests without changing the frozen production helpers.
_dependencies = d._dependencies
_new_scorer = d._new_scorer
_guard = d._guard
_hardware = d.checkpoint_x._hardware
_sanity_inputs = d._sanity_inputs


def _root():
    return score_inputs._BASE / "runs" / RUN_ID


def _binding(plan, manifest, expected_sha256):
    return {
        **d._binding(manifest, plan["manifest_sha256"]),
        "stage_sha256": expected_sha256,
        **{name: plan[name] for name in _LINEAGE},
    }


def _stable_identity(identity):
    # Allocator occupancy and incidental load warnings are not scorer identity.
    return {
        "hardware": identity["hardware"], "device": identity["device"],
        "scorer": {name: value for name, value in identity["scorer"].items()
                   if name not in {"allocated_gib", "reserved_gib", "device_used_gib", "warnings"}},
    }


def _baseline(plan, manifest):
    path = d._root() / "benchmark.json"
    report = d._read(path)
    if (sha256_file(path) != plan["benchmark_d_sha256"]
            or report.get("schema") != d.SCHEMA or report.get("run_id") != d.RUN_ID
            or report.get("ok") is not True
            or report.get("binding") != d._binding(manifest, plan["manifest_sha256"])
            or report.get("dependencies") != DEPENDENCIES):
        raise ValueError("Checked d benchmark changed its authenticated lineage")
    d._validate_identity(report["identity"])
    return report["identity"]


def _inputs(expected_sha256):
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("A controller-held lowercase stage SHA256 is mandatory")
    plan, manifest, contexts = ab_plan.load_plan(expected_sha256)
    for name in _LINEAGE:
        score_inputs._digest(plan[name])
    pairs = {(pair["problem_id"], pair["b_id"]): pair for pair in manifest["pairs"]}
    expected = {(problem, condition, b_id, order) for problem, b_id in pairs
                for condition in ("a", "b") for order in ORDERS}
    actual = {(row["problem_id"], row["condition"], row["b_id"], row["order"]) for row in contexts}
    if (len(manifest["pairs"]) != 46 or len(pairs) != 46 or len(contexts) != 184
            or len(actual) != 184 or actual != expected):
        raise ValueError("Exactly all 46 frozen pairs x a/b x both orders are required")
    for row in contexts:
        pair = pairs[(row["problem_id"], row["b_id"])]
        letters = ({"incumbent": "A", "alternative": "B"} if row["order"] == "cur_first"
                   else {"incumbent": "B", "alternative": "A"})
        if (row["margin"] != pair["margin"] or row["target"] != pair["target"]
                or row["letters"] != letters or sha256_text(row["text"]) != row["sha256"]
                or type(row["n_tokens_history"]) is not int
                or not 0 < row["n_tokens_history"] < row["n_tokens"]
                or not d._spans(row).get("history")):
            raise ValueError("A/b context changed its frozen pair, mapping, prompt or nonempty history")
    return plan, manifest, contexts, _baseline(plan, manifest)


def _extrema(contexts):
    chosen = []
    for condition in ("a", "b"):
        rows = [row for row in contexts if row["condition"] == condition]
        chosen.append(min(rows, key=lambda row: (row["n_tokens"], d._key(row))))
        chosen.append(d._longest(rows))
    return chosen


def _longest_history(contexts):
    return min(contexts, key=lambda row: (-row["n_tokens_history"], -row["n_tokens"], d._key(row)))


def _validate_history_metric(metric, row, kind):
    d._validate_metric(metric, row, kind)
    if row["condition"] in ("a", "b") and metric["span_token_counts"].get("history", 0) <= 0:
        raise ValueError("History-inclusive forward measured no history tokens")


def _benchmark(scorer, contexts, report):
    started = time.perf_counter()
    for row in _extrema(contexts):
        _, metric = d._measure(scorer, row, "extremum")
        _validate_history_metric(metric, row, "extremum")
        report["measurements"].append(metric)
    longest = _longest_history(contexts)
    first, metric = d._measure(scorer, longest, "repeat-first")
    report["repeats"].append(metric)
    second, metric = d._measure(scorer, longest, "repeat-second")
    report["repeats"].append(metric)
    report["repeat_abs_logprob_difference"] = {
        letter: abs(first.logprob[letter] - second.logprob[letter]) for letter in ("A", "B")
    }
    report["repeat_max_abs_logprob_difference"] = max(report["repeat_abs_logprob_difference"].values())
    if report["repeat_max_abs_logprob_difference"] > 1e-5:
        raise ValueError("Independent longest-history repeat drift exceeds 1e-5")
    for row in _sanity_inputs():
        result, metric = d._measure(scorer, row, "sanity")
        odds = result.logprob[row["letters"]["alternative"]] - result.logprob[row["letters"]["incumbent"]]
        item = {"order": row["order"], "letters": row["letters"], "logprob": result.logprob,
                "p_switch": d._sigmoid(odds), "measurement": metric}
        report["sanity"].append(item)
        if item["p_switch"] < 0.9:
            raise ValueError(f"Synthetic easy-choice sanity failed in {row['order']}")
    report["wall_seconds"] = time.perf_counter() - started
    report["ok"] = True


def _validate_benchmark(report, contexts, start, baseline):
    if (report.get("schema") != SCHEMA or report.get("run_id") != RUN_ID or report.get("ok") is not True
            or report.get("binding") != start["binding"] or report.get("attempt_id") != start["attempt_id"]
            or report.get("dependencies") != DEPENDENCIES
            or not d._finite(report.get("wall_seconds"), minimum=0)):
        raise ValueError("Fresh a/b benchmark is failed, foreign or incomplete")
    d._validate_identity(report["identity"])
    if _stable_identity(report["identity"]) != _stable_identity(baseline):
        raise ValueError("Actual a/b scorer identity differs from the checked d scorer")
    for name, chosen, kinds in (
        ("measurements", _extrema(contexts), ("extremum",) * 4),
        ("repeats", [_longest_history(contexts)] * 2, ("repeat-first", "repeat-second")),
    ):
        metrics = report.get(name, [])
        if len(metrics) != len(chosen):
            raise ValueError("Four a/b extrema and two longest-history repeats are mandatory")
        for metric, row, kind in zip(metrics, chosen, kinds, strict=True):
            _validate_history_metric(metric, row, kind)
    drift = report.get("repeat_abs_logprob_difference")
    if (not isinstance(drift, dict) or set(drift) != {"A", "B"}
            or any(not d._finite(value, minimum=0) or value > 1e-5 for value in drift.values())
            or report.get("repeat_max_abs_logprob_difference") != max(drift.values())):
        raise ValueError("Both longest-history raw logprob drifts must pass 1e-5")
    sanity = report.get("sanity", [])
    if len(sanity) != 2:
        raise ValueError("Both synthetic answer-order sanity receipts are required")
    for item, row in zip(sanity, _sanity_inputs(), strict=True):
        if item.get("order") != row["order"] or item.get("letters") != row["letters"]:
            raise ValueError("Synthetic answer orders or letter mapping changed")
        d._validate_metric(item["measurement"], row, "sanity")
        d._logprobs(item["logprob"])
        odds = item["logprob"][row["letters"]["alternative"]] - item["logprob"][row["letters"]["incumbent"]]
        if item.get("p_switch") != d._sigmoid(odds) or not 0.9 <= item["p_switch"] <= 1:
            raise ValueError("Both synthetic answer-order probabilities must pass 0.9")


def _validate_span_diagnostics(diagnostics, metric, context):
    if not isinstance(diagnostics, dict) or set(diagnostics) != set(d._spans(context)):
        raise ValueError("Missing measured history span diagnostics")
    for name, span in diagnostics.items():
        count = metric["span_token_counts"][name]
        if (not isinstance(span, dict) or type(span.get("n_tokens")) is not int
                or span["n_tokens"] != count
                or (count > 0 and not d._finite(span.get("mean_nll"), minimum=0))
                or (count == 0 and span.get("mean_nll") is not None)):
            raise ValueError("History span NLL/count diagnostics are invalid")


def _validate_scores(scores, contexts, start, benchmark_sha256):
    if len(scores) != 184 or len(contexts) != 184:
        raise ValueError("A complete checkpoint requires exactly 184 a/b rows")
    for score, context in zip(scores, contexts, strict=True):
        expected = {name: context[name] for name in (
            "problem_id", "condition", "b_id", "target", "margin", "order", "letters", "incumbent_kind",
        )}
        expected.update({"key": d._key(context), "binding": start["binding"], "attempt_id": start["attempt_id"],
                         "benchmark_sha256": benchmark_sha256, "precision": "bf16", "device": "cuda:0",
                         "gpu_name": d.checkpoint_x.GPU["name"], "prompt_sha256": context["sha256"],
                         "n_tokens": context["n_tokens"], "n_tokens_history": context["n_tokens_history"],
                         "spans": d._spans(context)})
        if any(score.get(name) != value for name, value in expected.items()) or score.get("condition") not in ("a", "b"):
            raise ValueError("A/b receipt changed its key, lineage, margin, mapping, history or order")
        values = {"A": score.get("logprob_A"), "B": score.get("logprob_B")}
        d._logprobs(values)
        if (not d._finite(score.get("logodds_keep"))
                or score["logodds_keep"] != values[context["letters"]["incumbent"]] - values[context["letters"]["alternative"]]):
            raise ValueError("Signed keep logodds differ from raw full-vocabulary A/B logprobs")
        metric = score["measurement"]
        _validate_history_metric(metric, context, "ab")
        _validate_span_diagnostics(score.get("span_nll"), metric, context)


def _metrics(benchmark, scores):
    metrics = d._metrics(benchmark, scores)
    metrics["ab_forward_count"] = metrics.pop("d_forward_count")
    return {**metrics, "a_forward_count": sum(row["condition"] == "a" for row in scores),
            "b_forward_count": sum(row["condition"] == "b" for row in scores)}


def _validate_start(start, binding):
    if (start.get("schema") != SCHEMA or start.get("run_id") != RUN_ID or start.get("binding") != binding
            or start.get("status") != "incomplete" or start.get("n_ab_expected") != 184
            or start.get("policy") != _POLICY or not isinstance(start.get("attempt_id"), str)
            or re.fullmatch(r"[0-9a-f]{32}", start["attempt_id"]) is None):
        raise ValueError("Checkpoint start has invalid stage/attempt identity")


def _verify(plan, manifest, contexts, baseline, expected_sha256):
    root = _root()
    if root.is_symlink() or not root.is_dir() or {path.name for path in root.iterdir()} != _FILES:
        raise ValueError("Checkpoint export is incomplete or contains unexpected artifacts")
    if any(path.is_symlink() or not path.is_file() for path in root.iterdir()):
        raise ValueError("Checkpoint exports must contain only regular files")
    start, outcome, receipt = (d._read(root / name) for name in ("start.json", "outcome.json", "receipt.json"))
    _validate_start(start, _binding(plan, manifest, expected_sha256))
    if (outcome.get("status") != "complete" or outcome.get("attempt_id") != start["attempt_id"]
            or outcome.get("receipt_sha256") != sha256_file(root / "receipt.json")
            or receipt.get("schema") != SCHEMA or receipt.get("run_id") != RUN_ID
            or receipt.get("status") != "complete" or receipt.get("attempt_id") != start["attempt_id"]
            or receipt.get("binding") != start["binding"] or receipt.get("n_pairs") != 46
            or receipt.get("n_ab") != 184 or receipt.get("n_a") != 92 or receipt.get("n_b") != 92
            or receipt.get("analysis") != "not-performed" or receipt.get("paid_continuation") is not False
            or not isinstance(receipt.get("thermal"), dict)
            or not d._finite(receipt.get("wall_seconds"), minimum=0)):
        raise ValueError("Checkpoint is not a complete a/b-only, analysis-pending export")
    hashes = receipt.get("sha256")
    if (not isinstance(hashes, dict) or set(hashes) != _HASHED_FILES
            or any(hashes[name] != sha256_file(root / name) for name in _HASHED_FILES)):
        raise ValueError("Checkpoint exported artifact digest mismatch")
    benchmark = d._read(root / "benchmark.json")
    _validate_benchmark(benchmark, contexts, start, baseline)
    scores = d._rows(root / "scores_ab.jsonl")
    _validate_scores(scores, contexts, start, hashes["benchmark.json"])
    if d._rows(root / "scores_ab.partial.jsonl") != scores:
        raise ValueError("Published a/b scores differ from the completed progress ledger")
    if receipt.get("metrics") != _metrics(benchmark, scores):
        raise ValueError("Checkpoint performance metric replay differs from its receipts")
    return receipt


def check(*, expected_sha256):
    """Strict read-only public/lineage checks; no runtime or hardware probes."""
    plan, manifest, contexts, baseline = _inputs(expected_sha256)
    root = _root()
    status = "not-started"
    if root.exists() or root.is_symlink():
        _verify(plan, manifest, contexts, baseline, expected_sha256)
        status = "complete"
    return {"run_id": RUN_ID, "stage_sha256": expected_sha256, "binding": _binding(plan, manifest, expected_sha256),
            "n_pairs": 46, "n_ab": 184, "n_a": 92, "n_b": 92, "status": status,
            "benchmark_context_keys": [d._key(row) for row in _extrema(contexts)],
            "paid_runtime": "unmeasured", "analysis": "not-performed", "paid_continuation": False}


def run_ab(*, expected_sha256):
    """PAID: one fresh a/b benchmark, then every frozen a/b cell, once only."""
    plan, manifest, contexts, baseline = _inputs(expected_sha256)
    root = _root()
    root.mkdir(parents=True, exist_ok=False)  # Atomic attempt claim, never a resume.
    started = time.perf_counter()
    start = {"schema": SCHEMA, "run_id": RUN_ID, "attempt_id": uuid.uuid4().hex,
             "binding": _binding(plan, manifest, expected_sha256), "status": "incomplete",
             "n_ab_expected": 184, "policy": _POLICY}
    phase, completed = "preflight", []
    try:
        create_json(root / "start.json", start)
        dependencies = _dependencies()
        with gpu_lock(), _guard(root / "thermal.jsonl") as guard:
            hardware = _hardware()
            with _new_scorer(guard) as scorer:
                identity = d._identity(scorer, hardware)
                if _stable_identity(identity) != _stable_identity(baseline):
                    raise ValueError("Actual a/b scorer identity differs from the checked d scorer")
                phase = "benchmark"
                benchmark = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"],
                             "attempt_id": start["attempt_id"], "dependencies": dependencies,
                             "identity": identity, "ok": False, "measurements": [], "repeats": [], "sanity": []}
                try:
                    _benchmark(scorer, contexts, benchmark)
                    _validate_benchmark(benchmark, contexts, start, baseline)
                except BaseException as error:
                    benchmark["ok"] = False
                    benchmark["error"] = {"type": type(error).__name__, "message": str(error)}
                    raise
                finally:
                    create_json(root / "benchmark.json", benchmark)
                benchmark_sha256 = sha256_file(root / "benchmark.json")
                if _stable_identity(d._identity(scorer, _hardware())) != _stable_identity(identity):
                    raise ValueError("Scorer/device/hardware changed after the fresh benchmark")
                phase = "ab-scoring"
                with (root / "scores_ab.partial.jsonl").open("x", encoding="utf-8") as handle:
                    for context in contexts:  # Key identity/order, never prompt-hash deduplication.
                        result, metric = d._measure(scorer, context, "ab")
                        row = {**d._score_row(context, result, metric, start, benchmark_sha256),
                               "spans": d._spans(context), "span_nll": result.span_nll}
                        # Validate each row before making it durable, including history diagnostics.
                        _validate_history_metric(metric, context, "ab")
                        _validate_span_diagnostics(row["span_nll"], metric, context)
                        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                        completed.append(row)
                if _stable_identity(d._identity(scorer, _hardware())) != _stable_identity(identity):
                    raise ValueError("Scorer/device/hardware changed during a/b scoring")
        thermal = guard.stats()
        phase = "publication"
        _validate_scores(completed, contexts, start, benchmark_sha256)
        create_jsonl(root / "scores_ab.jsonl", completed)
        receipt = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                   "status": "complete", "n_pairs": 46, "n_ab": 184, "n_a": 92, "n_b": 92,
                   "metrics": _metrics(benchmark, completed), "wall_seconds": time.perf_counter() - started,
                   "thermal": thermal, "sha256": {name: sha256_file(root / name) for name in sorted(_HASHED_FILES)},
                   "analysis": "not-performed", "paid_continuation": False}
        create_json(root / "receipt.json", receipt)
        create_json(root / "outcome.json", {"status": "complete", "attempt_id": start["attempt_id"],
                                            "receipt_sha256": sha256_file(root / "receipt.json")})
        return receipt
    except BaseException as error:
        create_json(root / "outcome.json", {"status": "failed", "attempt_id": start["attempt_id"],
                                            "phase": phase, "n_ab_completed": len(completed), "usable_ab": False,
                                            "wall_seconds": time.perf_counter() - started,
                                            "error": {"type": type(error).__name__, "message": str(error)}})
        raise


def verify_complete(*, expected_sha256):
    """Portable read-only replay of every a/b cell, fresh gate and d lineage."""
    plan, manifest, contexts, baseline = _inputs(expected_sha256)
    return _verify(plan, manifest, contexts, baseline, expected_sha256)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Strict read-only checks; no paid runtime probes")
    action.add_argument("--run-ab", action="store_true", help="PAID: fresh a/b benchmark, then all a/b cells once")
    action.add_argument("--verify-complete", action="store_true", help="Read-only portable export replay; no GPU needed")
    parser.add_argument("--expect-stage-sha256", required=True)
    args = parser.parse_args(argv)
    handler = run_ab if args.run_ab else verify_complete if args.verify_complete else check
    print(json.dumps(handler(expected_sha256=args.expect_stage_sha256), ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
