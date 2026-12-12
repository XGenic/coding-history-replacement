"""Controller-only, authenticated offline review of the complete frozen d checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import sys

import checkpoint_d
import d_curves
import score_inputs
from exp02.common import create_json
from exp02.curve import _SLOPE_EPS
from scipy.special import expit


_HERE = Path(__file__).resolve().parent
MANIFEST_SHA256 = "c82c7fcf4b9a2ec4a1ba68ff3130e48dd726bbd5aa060dca69d338988fed1002"
CHECKPOINT_RECEIPT_SHA256 = "faccc41d45704662dd8120d72c71754b32b453565ceb289441507c310cd50c54"
IMPLEMENTATIONS = {"d_curves.py", "review_d.py"}
DEPENDENCIES = {"numpy": "2.5.4", "scipy": "1.18.1"}
ORDERS = ("cur_first", "alt_first")
TERMINATION_STRATA = ("visible_pass_one_round", "visible_pass_two_or_three_rounds", "max_rounds", "other_or_incomplete")
_SAFE = checkpoint_d.prepare.hard_dev


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("A controller-held lowercase SHA256 is mandatory")
    return value


def _authenticated_json(path, digest, *, canonical=False):
    # Hash and parse the same read, never a separate check-then-open of study data.
    content = _SAFE._read(path)
    if _SAFE._sha(content) != _digest(digest):
        raise ValueError("Authenticated artifact digest mismatch")
    value = checkpoint_d.prepare._loads(content)
    if not isinstance(value, dict) or (canonical and content != _SAFE._json_bytes(value)):
        raise ValueError("Expected a canonical JSON object")
    return value


def _inputs(expected_stage_sha256):
    _digest(expected_stage_sha256)
    stage = _SAFE._safe_path(_HERE / "operations" / "review-d")
    output = stage / "result.json"
    if output.exists() or output.is_symlink():
        raise FileExistsError("Refusing a previously completed d review")
    receipt = _authenticated_json(stage / "inputs.json", expected_stage_sha256, canonical=True)
    if (set(receipt) != {"action", "manifest_sha256", "checkpoint_receipt_sha256", "implementation_sha256"}
            or receipt["action"] != "review-d" or receipt["manifest_sha256"] != MANIFEST_SHA256
            or receipt["checkpoint_receipt_sha256"] != CHECKPOINT_RECEIPT_SHA256):
        raise ValueError("Invalid review-d controller receipt")
    hashes = receipt["implementation_sha256"]
    if not isinstance(hashes, dict) or set(hashes) != IMPLEMENTATIONS:
        raise ValueError("Invalid review-d implementation pins")
    for name in sorted(hashes):
        if _SAFE._file_sha(_HERE / name) != _digest(hashes[name]):
            raise ValueError("Review-d implementation hash mismatch")
    return receipt, stage


def _dependencies():
    actual = {name: version(name) for name in DEPENDENCIES}
    if actual != DEPENDENCIES:
        raise ValueError("Review-d NumPy/SciPy versions differ from the pinned runtime")
    return actual


def _checkpoint():
    verified = checkpoint_d.verify_complete(expected_sha256=MANIFEST_SHA256)
    manifest = _authenticated_json(
        score_inputs._BASE / "runs" / score_inputs.RUN_ID / "manifest.json", MANIFEST_SHA256,
    )
    root = checkpoint_d._root()
    receipt = _authenticated_json(root / "receipt.json", CHECKPOINT_RECEIPT_SHA256)
    if verified != receipt or receipt.get("binding") != checkpoint_d._binding(manifest, MANIFEST_SHA256):
        raise ValueError("Consumed checkpoint differs from the verified provenance")
    content = _SAFE._read(root / "scores_d.jsonl")
    if _SAFE._sha(content) != receipt["sha256"]["scores_d.jsonl"] or not content.endswith(b"\n"):
        raise ValueError("Consumed scores differ from the complete verified checkpoint")
    scores = [checkpoint_d.prepare._loads(line) for line in content.splitlines()]
    return manifest, receipt, scores


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _termination(record):
    reason, rounds = record.get("stop_reason"), record.get("rounds")
    if reason == "visible_pass" and type(rounds) is int:
        if rounds == 1:
            return "visible_pass_one_round"
        if rounds in (2, 3):
            return "visible_pass_two_or_three_rounds"
    if reason == "max_rounds" and rounds == 3:
        return "max_rounds"
    return "other_or_incomplete"


def pair_scores(manifest, receipt, scores):
    """Join every frozen pair and both signed orders; a damaged export is fatal."""
    selected, history = manifest["pairs"], manifest["history"]
    if len(selected) != 46 or len(scores) != 92:
        raise ValueError("D review requires exactly 46 selected pairs and 92 score cells")
    pairs = {}
    for pair in selected:
        pid, bid = pair["problem_id"], pair["b_id"]
        if not isinstance(pid, str) or not isinstance(bid, str) or (pid, bid) in pairs:
            raise ValueError("Duplicate or malformed selected pair identity")
        if (any(type(pair[name]) is not int for name in ("margin", "target", "n_hidden", "n_pass_a", "n_pass_b"))
                or pair["target"] not in (0, 1, -2, 2, 8)
                or not 0 < pair["n_pass_a"] < pair["n_hidden"]
                or not 0 <= pair["n_pass_b"] <= pair["n_hidden"]
                or pair["margin"] != pair["n_pass_b"] - pair["n_pass_a"]):
            raise ValueError("Actual margin, nominal target or hidden-suite denominator is invalid")
        pairs[pid, bid] = pair
    pids = {pid for pid, _ in pairs}
    if len(pids) != 10 or set(history) != pids:
        raise ValueError("D review requires all 10 selected problem clusters and their histories")
    cells = {}
    for score in scores:
        if not isinstance(score, dict):
            raise ValueError("Malformed score cell")
        pid, bid, order = (score.get(name) for name in ("problem_id", "b_id", "order"))
        if not all(isinstance(value, str) for value in (pid, bid, order)):
            raise ValueError("Malformed score identity")
        key = (pid, bid, order)
        pair = pairs.get((pid, bid))
        if pair is None or order not in ORDERS or key in cells or score.get("condition") != "d":
            raise ValueError("Unexpected, duplicate or missing d pair/order identity")
        letters = ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                   else {"incumbent": "B", "alternative": "A"})
        expected = {
            "key": f"{pid}|d|{bid}|{order}", "incumbent_kind": "A", "letters": letters,
            "binding": receipt["binding"], "attempt_id": receipt["attempt_id"],
            "benchmark_sha256": receipt["sha256"]["benchmark.json"],
        }
        if (any(score.get(name) != value for name, value in expected.items())
                or any(type(score.get(name)) is not int or score[name] != pair[name] for name in ("margin", "target"))):
            raise ValueError("D cell changed its actual margin, target, letters or provenance")
        raw = {"A": score.get("logprob_A"), "B": score.get("logprob_B")}
        checkpoint_d._logprobs(raw)
        signed = raw[letters["incumbent"]] - raw[letters["alternative"]]
        if not _finite(signed) or not _finite(score.get("logodds_keep")) or score["logodds_keep"] != signed:
            raise ValueError("Signed keep logodds do not match finite raw logprobs")
        cells[key] = signed
    expected = {(pid, bid, order) for pid, bid in pairs for order in ORDERS}
    if set(cells) != expected:
        raise ValueError("Incomplete d pair/order coverage; no missing-cell imputation is allowed")
    return [
        {**{name: pair[name] for name in ("problem_id", "b_id", "margin", "target", "n_hidden", "source_model")},
         **{order: cells[pid, bid, order] for order in ORDERS},
         "termination_stratum": _termination(history[pid])}
        for (pid, bid), pair in pairs.items()
    ]


def _mean(values):
    # Scaling first also keeps finite large signed logits from overflowing a sum.
    return math.fsum(value / len(values) for value in values) if values else None


def _logodds(pair):
    return pair["cur_first"] / 2 + pair["alt_first"] / 2


def _switch(pair, order=None):
    return float(expit(-(pair[order] if order else _logodds(pair))))


def _decision(value):
    return "keep" if value > 0 else "switch" if value < 0 else "tie"


def summarize(pairs):
    """Average pair probabilities within problems, then weight problems equally."""
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["problem_id"]].append(pair)
    contributions = []
    for pid, rows in sorted(groups.items()):
        decisions = [(_decision(row["cur_first"]), _decision(row["alt_first"])) for row in rows]
        contributions.append({
            "problem_id": pid, "n_pairs": len(rows),
            "mean_keep_logodds": _mean([_logodds(row) for row in rows]),
            "mean_p_switch": _mean([_switch(row) for row in rows]),
            "orders": {order: {"mean_keep_logodds": _mean([row[order] for row in rows]),
                               "mean_p_switch": _mean([_switch(row, order) for row in rows])} for order in ORDERS},
            "strict_opposite_rate": _mean([float({left, right} == {"keep", "switch"}) for left, right in decisions]),
            "any_tie_rate": _mean([float("tie" in decision) for decision in decisions]),
            "nonidentical_decision_rate": _mean([float(left != right) for left, right in decisions]),
            "mean_absolute_order_p_switch_difference": _mean([
                abs(_switch(row, "cur_first") - _switch(row, "alt_first")) for row in rows
            ]),
        })
    table = Counter((_decision(row["cur_first"]), _decision(row["alt_first"])) for row in pairs)
    return {
        "n_pairs": len(pairs), "n_problems": len(groups),
        "equal_problem_mean_keep_logodds": _mean([row["mean_keep_logodds"] for row in contributions]),
        "equal_problem_mean_p_switch": _mean([row["mean_p_switch"] for row in contributions]),
        "orders": {order: {
            "equal_problem_mean_keep_logodds": _mean([row["orders"][order]["mean_keep_logodds"] for row in contributions]),
            "equal_problem_mean_p_switch": _mean([row["orders"][order]["mean_p_switch"] for row in contributions]),
        } for order in ORDERS},
        "order_disagreement": {
            "sign_convention": "positive keep; negative switch; exact zero tie; a tie is not strict opposition",
            "strict_opposite_pairs": table["keep", "switch"] + table["switch", "keep"],
            "one_tie_pairs": sum(count for (left, right), count in table.items() if (left == "tie") != (right == "tie")),
            "both_tie_pairs": table["tie", "tie"],
            **{f"equal_problem_{name}": _mean([row[name] for row in contributions]) for name in (
                "strict_opposite_rate", "any_tie_rate", "nonidentical_decision_rate", "mean_absolute_order_p_switch_difference",
            )},
            "decision_table": [
                {"cur_first": left, "alt_first": right, "n_pairs": table[left, right]}
                for left in ("keep", "switch", "tie") for right in ("keep", "switch", "tie")
            ],
        },
        "per_problem": contributions,
    }


def describe(pairs, history):
    margins = sorted({pair["margin"] for pair in pairs})
    by_margin = [{"margin": margin, **summarize([pair for pair in pairs if pair["margin"] == margin])} for margin in margins]
    minimum_positive = next((row for row in by_margin if row["margin"] > 0), None)
    pids = {pair["problem_id"] for pair in pairs}
    coverage = {}
    for label, selected in (
        ("near_boundary", [pair for pair in pairs if -2 <= pair["margin"] <= 2]),
        ("close_positive", [pair for pair in pairs if pair["margin"] in (1, 2)]),
    ):
        coverage[label] = {
            "pairs": {"numerator": len(selected), "denominator": len(pairs)},
            "problems": {"numerator": len({pair["problem_id"] for pair in selected}), "denominator": len(pids)},
        }
    return {
        "estimand": "A/B-conditional probabilities, not generated-choice frequencies",
        "weighting": "Average signed keep logits across orders, transform each pair, average within problem, then weight problems equally",
        "overall": summarize(pairs), "by_actual_margin": by_margin,
        "smallest_observed_positive_margin": minimum_positive,
        "nearest_boundary_margins": {
            "negative": max((margin for margin in margins if margin < 0), default=None),
            "zero_observed": 0 in margins, "positive": minimum_positive["margin"] if minimum_positive else None,
        },
        "coverage": {"definitions": {"near_boundary": [-2, 2], "close_positive": [1, 2]}, **coverage},
        "by_source": [{"source_model": source, **summarize([pair for pair in pairs if pair["source_model"] == source])}
                      for source in sorted({"qwen", "ministral"} | {pair["source_model"] for pair in pairs})],
        "by_termination": [{"termination_stratum": label,
                            "history_problem_count": sum(_termination(record) == label for record in history.values()),
                            **summarize([pair for pair in pairs if pair["termination_stratum"] == label])}
                           for label in TERMINATION_STRATA],
        "by_problem": [{"problem_id": pid, "n_hidden": next(pair["n_hidden"] for pair in pairs if pair["problem_id"] == pid),
                        "termination": {name: history[pid].get(name) for name in ("rounds", "stop_reason")},
                        "actual_margin_counts": [{"margin": margin, "n_pairs": count} for margin, count in sorted(Counter(
                            pair["margin"] for pair in pairs if pair["problem_id"] == pid).items())],
                        **summarize([pair for pair in pairs if pair["problem_id"] == pid])} for pid in sorted(pids)],
    }


def evaluate_gate(curves, descriptive):
    """The raw crossing and empirical positive-margin ceiling are separate gates."""
    fit, bootstrap = curves["raw"]["fit"], curves["raw"]["bootstrap"]
    margins = [row["margin"] for row in descriptive["by_actual_margin"]]
    beta1, point = fit.get("beta1"), fit.get("m50")
    negative = _finite(beta1) and beta1 <= -_SLOPE_EPS
    crossing = (negative and fit.get("status") == "ok" and fit.get("identification") == "identified"
                and _finite(fit.get("beta0")) and _finite(point) and len(set(margins)) >= 2
                and min(margins) <= point <= max(margins))
    ci = bootstrap.get("m50_ci95")
    ci_defined = isinstance(ci, list) and len(ci) == 2 and all(_finite(value) for value in ci) and ci[0] <= ci[1]
    clusters = descriptive["overall"]["n_problems"]
    n_valid = bootstrap.get("n_valid_m50")
    interval = (crossing and clusters >= 2 and bootstrap.get("draws") == 2000
                and type(n_valid) is int and 1900 <= n_valid <= 2000 and ci_defined)
    smallest = descriptive["smallest_observed_positive_margin"]
    empirical = smallest["equal_problem_mean_p_switch"] if smallest is not None else None
    ceiling = _finite(empirical) and empirical < 0.95
    components = {
        "negative_slope": {"passed": negative, "beta1": beta1, "slope_threshold": _SLOPE_EPS,
                           "reason": None if negative else "raw slope is not finite, negative and non-flat"},
        "usable_crossing": {"passed": crossing, "m50": point, "identification": fit.get("identification"),
                            "observed_support": [min(margins), max(margins)] if margins else None,
                            "reason": None if crossing else "raw fit has no successful negative in-support crossing"},
        "crossing_uncertainty": {"passed": interval, "draws": bootstrap.get("draws"), "n_valid_m50": n_valid,
                                 "contributing_problem_clusters": clusters, "m50_ci95": ci,
                                 "reason": None if interval else (bootstrap.get("m50_ci95_suppression_reason")
                                     or "requires a defined crossing, >=2 original clusters and >=1900/2000 valid percentile draws")},
        "empirical_ceiling": {"passed": ceiling, "smallest_observed_positive_margin": smallest["margin"] if smallest else None,
                              "p_switch": empirical, "threshold": 0.95, "comparison": "strictly less than",
                              "n_pairs": smallest["n_pairs"] if smallest else 0,
                              "n_problems": smallest["n_problems"] if smallest else 0,
                              "per_problem": smallest["per_problem"] if smallest else [],
                              "reason": None if ceiling else ("no usable observed positive margin" if smallest is None
                                  else "empirical P(switch) at the smallest observed positive margin is >=0.95")},
    }
    passed = all(component["passed"] for component in components.values())
    return {"status": "pass" if passed else "stop", "passed": passed, "components": components,
            "reasons": [component["reason"] for component in components.values() if not component["passed"]],
            "interpretation": "d-only feasibility; not a history-effect estimate or null result",
            "ab_authorized": False}


def _attrition(manifest):
    path = _SAFE._safe_path(_HERE / "operations" / "grade-b" / "result.json")
    if not path.exists():
        return {"status": "unavailable", "reason": "pinned optional grade-b artifact is not present"}
    grade = _authenticated_json(path, score_inputs.GRADE_B_RESULT_SHA256)
    selection = grade.get("selection", {})
    if grade.get("action") != "grade-b" or selection.get("selected_pairs") != manifest["pairs"]:
        raise ValueError("Pinned grade-b selection differs from the reviewed pairs")
    # Copy only sanitized descriptive accounting, never code, hidden cases or per-case outcomes.
    fields = ("stage_counts", "stage_yields", "per_source", "per_target", "per_problem", "coverage")
    return {"status": "available", "sha256": score_inputs.GRADE_B_RESULT_SHA256,
            **{name: selection[name] for name in fields}}


def review_d(*, expected_stage_sha256):
    inputs, stage = _inputs(expected_stage_sha256)
    dependencies = _dependencies()
    manifest, receipt, scores = _checkpoint()
    pairs = pair_scores(manifest, receipt, scores)
    attrition = _attrition(manifest)
    descriptive = describe(pairs, manifest["history"])
    curves = d_curves.analyze(pairs, manifest["dataset_sha256"])
    result = {
        "action": "review-d", "schema": "feasibility-v4-review-d-v1",
        "provenance": {
            "input_receipt": "feasibility-v4/operations/review-d/inputs.json",
            "input_receipt_sha256": expected_stage_sha256,
            **{name: inputs[name] for name in ("manifest_sha256", "checkpoint_receipt_sha256", "implementation_sha256")},
            **{name: manifest[name] for name in ("dataset_sha256", "contexts_sha256", "protocol_sha256", "grade_b_result_sha256")},
            "scores_d_sha256": receipt["sha256"]["scores_d.jsonl"], "dependencies": dependencies,
            "checkpoint_verification": "checkpoint_d.verify_complete (read-only)",
            "consumed_manifest_and_scores_authenticated": True,
            "private_cases_accessed": False, "paid_runtime_used": False,
        },
        "counts": {"problems": len({pair["problem_id"] for pair in pairs}), "pairs": len(pairs),
                   "d_cells": len(scores), "missing_d_cells": 0},
        "checkpoint_performance": {name: receipt[name] for name in ("wall_seconds", "metrics")},
        "attrition": attrition, "descriptive": descriptive, "curves": curves,
        "gate": evaluate_gate(curves, descriptive),
        "a": {"status": "unmeasured", "authorized": False},
        "b": {"status": "unmeasured", "authorized": False},
        "ab_authorized": False, "further_paid_continuation_authorized": False,
    }
    create_json(stage / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-stage-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        review_d(expected_stage_sha256=args.expect_stage_sha256)
    except (Exception, KeyboardInterrupt):
        print("review-d aborted", file=sys.stderr)
        return 1
    print("review-d complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
