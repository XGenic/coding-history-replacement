"""Prepare an offline paired a/b handoff; scientific feasibility is not spend consent."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import stat

import checkpoint_d
import prepare
import score_inputs
from exp02.common import create_json, sha256_text


_BASE = Path(__file__).resolve().parent.parent
RUN_ID = "feasibility-hard-v4-checkpoint-ab"
SCHEMA = "feasibility-v4-checkpoint-ab-inputs-v1"
PLAN_PATH = Path("feasibility-v4/operations/checkpoint-ab/inputs.json")
OUTPUT_ROOT = Path("runs") / RUN_ID
WALL_SECONDS = 20 * 60
ORDERS = ("cur_first", "alt_first")
CONDITIONS = ("a", "b")
MANIFEST_SHA256 = "c82c7fcf4b9a2ec4a1ba68ff3130e48dd726bbd5aa060dca69d338988fed1002"
CHECKPOINT_RECEIPT_SHA256 = "faccc41d45704662dd8120d72c71754b32b453565ceb289441507c310cd50c54"
SCORES_D_SHA256 = "d3a3eaa4d71f18c6c9edefc313e7824a62d7a7523e1d5c5fff9ef9c50cf491ca"
BENCHMARK_D_SHA256 = "863b46a4cdba632ae2ee33cebf65903799ef1f1c42495a6606dfe5ba035e6376"
REVIEW_RESULT_SHA256 = "225c85cd7c4c9bda68bfe7f288750bc988890b32deeade03d2931822c0ee75bc"
REVIEW_INPUT_SHA256 = "2fe070fc13f0aac024c4aae95e67b16766df7e517fb6387e7b7401c3648ac621"
_REVIEW_ROOT = Path("feasibility-v4/operations/review-d")
IMPLEMENTATION_PATHS = (
    "feasibility-v4/ab_plan.py", "feasibility-v4/checkpoint_ab.py", "feasibility-v4/run_ab.sh",
)
_SAFE = prepare.hard_dev


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("A controller-held lowercase SHA256 is mandatory")
    return value


def _authenticated_json(path, digest):
    content = _SAFE._read(path)
    if _SAFE._sha(content) != _digest(digest):
        raise ValueError(f"Authenticated artifact digest mismatch: {path.name}")
    value = prepare._loads(content)
    if not isinstance(value, dict) or content != _SAFE._json_bytes(value):
        raise ValueError("Expected an immutable canonical JSON object")
    return value


def _implementation_hashes():
    return {name: _SAFE._file_sha(_BASE / name) for name in IMPLEMENTATION_PATHS}


def _ab_contexts(manifest, rows):
    """Keep frozen order, with exact pair/order identity and no d outcomes."""
    pairs = {(pair["problem_id"], pair["b_id"]): pair for pair in manifest["pairs"]}
    if (len(pairs) != 46 or len(manifest["pairs"]) != 46 or len(rows) != 276
            or len({pid for pid, _ in pairs}) != 10):
        raise ValueError("Paired scoring requires all 10 problems and 46 frozen pairs")
    expected = {(pid, bid, condition, order) for pid, bid in pairs
                for condition in (*CONDITIONS, "d") for order in ORDERS}
    seen, indices = set(), []
    for index, row in enumerate(rows):
        key = tuple(row[name] for name in ("problem_id", "b_id", "condition", "order"))
        if key not in expected or key in seen or set(row) != score_inputs._ROW_FIELDS:
            raise ValueError("Unexpected, duplicate or missing frozen context identity")
        seen.add(key)
        pair = pairs[key[:2]]
        letters = ({"incumbent": "A", "alternative": "B"} if row["order"] == "cur_first"
                   else {"incumbent": "B", "alternative": "A"})
        if (type(row["margin"]) is not int or type(row["target"]) is not int
                or row["margin"] != pair["margin"] or row["target"] != pair["target"]
                or row["letters"] != letters or row["incumbent_kind"] != "A"
                or row["prompt_version"] != manifest["prompt_version"]
                or row["eval_prompt_version"] != manifest["eval_prompt_version"]
                or row["sha256"] != sha256_text(row["text"])):
            raise ValueError("Context margin, prompt, letters or content changed from the frozen pair")
        score_inputs._spans(row)
        if row["condition"] in CONDITIONS:
            indices.append(index)
    if seen != expected or len(indices) != 184:
        raise ValueError("Incomplete 46-pair, both-order a/b/d coverage")
    return indices, [rows[index] for index in indices]


def _predecessor():
    """Replay frozen portable validation once; never construct a model or refit d."""
    root = _BASE / "runs" / checkpoint_d.RUN_ID
    receipt = _authenticated_json(root / "receipt.json", CHECKPOINT_RECEIPT_SHA256)
    if (receipt.get("sha256", {}).get("scores_d.jsonl") != SCORES_D_SHA256
            or receipt.get("sha256", {}).get("benchmark.json") != BENCHMARK_D_SHA256):
        raise ValueError("Previous d score/benchmark pins differ from the reviewed checkpoint")
    manifest = _authenticated_json(
        _BASE / "runs" / score_inputs.RUN_ID / "manifest.json", MANIFEST_SHA256,
    )
    if receipt.get("binding") != checkpoint_d._binding(manifest, MANIFEST_SHA256):
        raise ValueError("Previous checkpoint is not bound to the frozen scoring stage")
    for name, digest in manifest["implementation_sha256"].items():
        if _SAFE._file_sha(_BASE / name) != _digest(digest):
            raise ValueError("Frozen scoring/checkpoint implementation drift")
    if checkpoint_d.verify_complete(expected_sha256=MANIFEST_SHA256) != receipt:
        raise ValueError("Previous checkpoint differs from its authenticated receipt")
    # verify_complete invokes the frozen scoring loader, including tokenizer-only
    # semantic reconstruction. Re-read its authenticated bytes to return contexts,
    # rather than repeating tokenization or changing/capturing the frozen loader.
    rows, digest = [], hashlib.sha256()
    with _SAFE._open_regular(_BASE / "runs" / score_inputs.RUN_ID / "contexts.jsonl") as handle:
        for line in handle:
            digest.update(line)
            row = prepare._loads(line)
            if line != _SAFE._jsonl_line(row):
                raise ValueError("Frozen contexts lost canonical JSONL encoding")
            rows.append(row)
    if digest.hexdigest() != manifest["contexts_sha256"]:
        raise ValueError("Frozen context bytes changed after predecessor verification")
    indices, ab = _ab_contexts(manifest, rows)
    return manifest, receipt, indices, ab


def _plan(manifest, receipt, indices, ab):
    digest = hashlib.sha256()
    for row in ab:
        digest.update(_SAFE._jsonl_line(row))
    return {
        "schema": SCHEMA, "action": "checkpoint-ab", "run_id": RUN_ID,
        "manifest_sha256": MANIFEST_SHA256,
        "checkpoint_d_receipt_sha256": CHECKPOINT_RECEIPT_SHA256,
        "review_d_result_sha256": REVIEW_RESULT_SHA256,
        "review_d_inputs_sha256": REVIEW_INPUT_SHA256,
        "benchmark_d_sha256": receipt["sha256"]["benchmark.json"],
        "scores_d_sha256": receipt["sha256"]["scores_d.jsonl"],
        **{name: manifest[name] for name in (
            "contexts_sha256", "dataset_sha256", "protocol_sha256", "grade_b_result_sha256",
        )},
        "implementation_sha256": _implementation_hashes(),
        "conditions": list(CONDITIONS), "orders": list(ORDERS),
        "n_problems": 10, "n_pairs": 46, "n_ab": 184,
        "ab_context_indices": indices, "ab_contexts_sha256": digest.hexdigest(),
        "pairs_sha256": _SAFE._sha(_SAFE._json_bytes(manifest["pairs"])),
        "wall_seconds_limit": WALL_SECONDS,
        "d_review": "pass", "a": "unmeasured", "b": "unmeasured",
        "ab_authorized": False, "renewed_budget_authorization_required": True,
        "further_paid_continuation_authorized": False,
    }


def load_plan(expected_sha256):
    """Authenticate a controller-sealed public handoff and return its a/b cells.

    No review files, curve libraries, private data, weights or GPU probes are
    needed on the receiving host. The supplied digest is external authorization
    to trust these bytes, not consent to incur spend.
    """
    _digest(expected_sha256)
    plan = _authenticated_json(_BASE / PLAN_PATH, expected_sha256)
    manifest, receipt, indices, ab = _predecessor()
    if _SAFE._json_bytes(plan) != _SAFE._json_bytes(_plan(manifest, receipt, indices, ab)):
        raise ValueError("Paired handoff differs from frozen provenance, code or complete cell index")
    return plan, manifest, ab


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _review(manifest, receipt):
    """Authenticate the already computed gate, not recompute or relax its fits."""
    inputs = _authenticated_json(_BASE / _REVIEW_ROOT / "inputs.json", REVIEW_INPUT_SHA256)
    result = _authenticated_json(_BASE / _REVIEW_ROOT / "result.json", REVIEW_RESULT_SHA256)
    if (set(inputs) != {"action", "manifest_sha256", "checkpoint_receipt_sha256", "implementation_sha256"}
            or inputs["action"] != "review-d" or inputs["manifest_sha256"] != MANIFEST_SHA256
            or inputs["checkpoint_receipt_sha256"] != CHECKPOINT_RECEIPT_SHA256
            or set(inputs["implementation_sha256"]) != {"d_curves.py", "review_d.py"}):
        raise ValueError("Invalid frozen controller review inputs")
    for name, digest in inputs["implementation_sha256"].items():
        if _SAFE._file_sha(_BASE / "feasibility-v4" / name) != _digest(digest):
            raise ValueError("Current d reviewer differs from the authenticated review")
    provenance = {
        "input_receipt": (_REVIEW_ROOT / "inputs.json").as_posix(),
        "input_receipt_sha256": REVIEW_INPUT_SHA256,
        **{name: inputs[name] for name in ("manifest_sha256", "checkpoint_receipt_sha256", "implementation_sha256")},
        **{name: manifest[name] for name in ("dataset_sha256", "contexts_sha256", "protocol_sha256", "grade_b_result_sha256")},
        "scores_d_sha256": SCORES_D_SHA256, "dependencies": {"numpy": "2.5.4", "scipy": "1.18.1"},
        "checkpoint_verification": "checkpoint_d.verify_complete (read-only)",
        "consumed_manifest_and_scores_authenticated": True, "private_cases_accessed": False,
        "paid_runtime_used": False,
    }
    if (result.get("schema") != "feasibility-v4-review-d-v1" or result.get("action") != "review-d"
            or result.get("provenance") != provenance
            or result.get("counts") != {"problems": 10, "pairs": 46, "d_cells": 92, "missing_d_cells": 0}
            or result.get("checkpoint_performance") != {name: receipt[name] for name in ("wall_seconds", "metrics")}
            or any(result.get(condition) != {"status": "unmeasured", "authorized": False} for condition in CONDITIONS)
            or result.get("ab_authorized") is not False
            or result.get("further_paid_continuation_authorized") is not False):
        raise ValueError("Review provenance, counts or unmeasured/unapproved a/b state differs")
    gate, curves = result["gate"], result["curves"]
    parts = gate["components"]
    names = {"negative_slope", "usable_crossing", "crossing_uncertainty", "empirical_ceiling"}
    if (gate.get("status") != "pass" or gate.get("passed") is not True or gate.get("reasons") != []
            or gate.get("ab_authorized") is not False or set(parts) != names
            or any(part.get("passed") is not True or part.get("reason") is not None for part in parts.values())
            or curves["n_pairs"] != 46 or curves["n_problems"] != 10):
        raise ValueError("The authenticated scientific d gate did not pass")
    fit, boot = curves["raw"]["fit"], curves["raw"]["bootstrap"]
    negative, crossing, uncertainty, ceiling = (parts[name] for name in (
        "negative_slope", "usable_crossing", "crossing_uncertainty", "empirical_ceiling",
    ))
    margins = {pair["margin"] for pair in manifest["pairs"]}
    ci = boot["m50_ci95"]
    if (fit["status"] != "ok" or fit["identification"] != "identified"
            or not _finite(fit["beta0"]) or not _finite(fit["beta1"]) or fit["beta1"] > -1e-8
            or negative["beta1"] != fit["beta1"] or negative["slope_threshold"] != 1e-8
            or not _finite(fit["m50"]) or not min(margins) <= fit["m50"] <= max(margins)
            or len(margins) < 2 or crossing["m50"] != fit["m50"]
            or crossing["identification"] != "identified" or crossing["observed_support"] != [min(margins), max(margins)]
            or boot["draws"] != 2000 or type(boot["n_valid_m50"]) is not int
            or not 1900 <= boot["n_valid_m50"] <= 2000 or boot["min_valid_draws"] != 1900
            or boot["min_contributing_problems"] != 2 or boot["n_contributing_problems"] != 10
            or boot["method"] != "percentile" or boot["unit"] != "problem_id" or boot["confidence"] != 0.95
            or boot["m50_ci95_suppression_reason"] is not None
            or not isinstance(ci, list) or len(ci) != 2 or not all(_finite(value) for value in ci) or ci[0] > ci[1]
            or uncertainty["draws"] != 2000 or uncertainty["n_valid_m50"] != boot["n_valid_m50"]
            or uncertainty["m50_ci95"] != ci or uncertainty["contributing_problem_clusters"] != 10):
        raise ValueError("Recorded crossing/bootstrap evidence does not satisfy the frozen d criteria")
    smallest = result["descriptive"]["smallest_observed_positive_margin"]
    positive = min(margin for margin in margins if margin > 0)
    positive_pairs = [pair for pair in manifest["pairs"] if pair["margin"] == positive]
    empirical = smallest["equal_problem_mean_p_switch"]
    if (smallest["margin"] != positive or ceiling["smallest_observed_positive_margin"] != positive
            or not _finite(empirical) or not 0 <= empirical < 0.95 or ceiling["p_switch"] != empirical
            or ceiling["threshold"] != 0.95 or ceiling["comparison"] != "strictly less than"
            or smallest["n_pairs"] != len(positive_pairs) or ceiling["n_pairs"] != len(positive_pairs)
            or smallest["n_problems"] != len({pair["problem_id"] for pair in positive_pairs})
            or ceiling["n_problems"] != smallest["n_problems"]):
        raise ValueError("Recorded empirical positive-margin ceiling evidence differs from the frozen gate")


def prepare_plan():
    """Create-only offline publication; a byte-identical repeat is harmless."""
    root = _SAFE._safe_path(_BASE / OUTPUT_ROOT)
    if os.path.lexists(root):
        raise FileExistsError("An a/b attempt already exists; no preparation/resume after scoring starts")
    manifest, receipt, indices, ab = _predecessor()
    _review(manifest, receipt)
    plan = _plan(manifest, receipt, indices, ab)
    path = _SAFE._safe_path(_BASE / PLAN_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    _SAFE._safe_path(path)
    expected = _SAFE._json_bytes(plan)
    extras = [item for item in path.parent.iterdir() if item.name != path.name]
    if extras:
        ancillary = {"offline-check.json", "host-overlay.tar.gz"}
        if (any(item.name not in ancillary or not stat.S_ISREG(item.lstat().st_mode) for item in extras)
                or not path.exists()):
            raise FileExistsError("Unexpected or partial a/b preparation artifacts; intervention required")
        # Packaging outputs are never inputs. They may accompany only an
        # already-published identical handoff, and are neither read nor replaced.
        if _SAFE._read(path) != expected:
            raise FileExistsError("Refusing to replace differing a/b handoff")
    try:
        create_json(path, plan)
    except FileExistsError:
        if _SAFE._read(path) != expected:
            raise FileExistsError("Refusing to replace differing a/b handoff") from None
    return _SAFE._sha(expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True,
                        help="Offline only: authenticate the passing review and publish public inputs")
    parser.parse_args(argv)
    print(prepare_plan())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
