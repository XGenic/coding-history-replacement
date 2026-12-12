"""Controller-only, create-only offline analysis of the complete paired a/b/d export."""

from __future__ import annotations

import argparse
from collections import Counter
import sys
from pathlib import Path

import checkpoint_ab
import paired_curves
import paired_effects
import review_d
import score_inputs
from exp02.common import create_json


_HERE = Path(__file__).resolve().parent
AB_STAGE_SHA256 = "20ed0518841a73bf4d475e0dbaf259b47e5048a160265538dea50655750cc81a"
AB_RECEIPT_SHA256 = "41cc78e3865501afa550dcf893d84afd9d6993040294d8a03f61fdda8dbf3027"
D_RECEIPT_SHA256 = "faccc41d45704662dd8120d72c71754b32b453565ceb289441507c310cd50c54"
D_REVIEW_SHA256 = "225c85cd7c4c9bda68bfe7f288750bc988890b32deeade03d2931822c0ee75bc"
MANIFEST_SHA256 = review_d.MANIFEST_SHA256
IMPLEMENTATIONS = {"review_ab.py", "paired_effects.py", "paired_curves.py", "d_curves.py", "review_d.py"}
CONDITIONS = ("a", "b", "d")
ORDERS = review_d.ORDERS
TERMINATION_STRATA = review_d.TERMINATION_STRATA
_SAFE = review_d._SAFE
_SELECTION_FIELDS = ("stage_counts", "stage_yields", "per_source", "per_target", "per_problem", "coverage")


def _authenticated_value(path, digest):
    content = _SAFE._read(path)
    if _SAFE._sha(content) != review_d._digest(digest):
        raise ValueError("Authenticated artifact digest mismatch")
    return checkpoint_ab.d.prepare._loads(content)


def _authenticated_rows(path, digest):
    # Authenticate the bytes from the same regular-file descriptor that is parsed.
    content = _SAFE._read(path)
    if _SAFE._sha(content) != review_d._digest(digest) or not content.endswith(b"\n"):
        raise ValueError("Consumed ledger differs from the authenticated complete export")
    rows = [checkpoint_ab.d.prepare._loads(line) for line in content.splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected JSON objects in the authenticated ledger")
    return rows


def _inputs(expected_stage_sha256):
    review_d._digest(expected_stage_sha256)
    stage = _SAFE._safe_path(_HERE / "operations" / "review-ab")
    output = stage / "result.json"
    if output.exists() or output.is_symlink():
        raise FileExistsError("Refusing a previously completed paired review")
    inputs = review_d._authenticated_json(stage / "inputs.json", expected_stage_sha256, canonical=True)
    if (set(inputs) != {"action", "ab_stage_sha256", "ab_receipt_sha256", "implementation_sha256"}
            or inputs["action"] != "review-ab" or inputs["ab_stage_sha256"] != AB_STAGE_SHA256
            or inputs["ab_receipt_sha256"] != AB_RECEIPT_SHA256):
        raise ValueError("Invalid review-ab controller receipt")
    hashes = inputs["implementation_sha256"]
    if not isinstance(hashes, dict) or set(hashes) != IMPLEMENTATIONS:
        raise ValueError("Invalid review-ab implementation pins")
    for name in sorted(hashes):
        if _SAFE._file_sha(_HERE / name) != review_d._digest(hashes[name]):
            raise ValueError("Review-ab implementation hash mismatch")
    return inputs, stage


def _checkpoint():
    # This also replays d completeness and all immutable scoring/input lineage.
    verified = checkpoint_ab.verify_complete(expected_sha256=AB_STAGE_SHA256)
    plan = review_d._authenticated_json(
        checkpoint_ab.ab_plan._BASE / checkpoint_ab.ab_plan.PLAN_PATH, AB_STAGE_SHA256,
    )
    manifest = review_d._authenticated_json(
        score_inputs._BASE / "runs" / score_inputs.RUN_ID / "manifest.json", MANIFEST_SHA256,
    )
    ab_root, d_root = checkpoint_ab._root(), checkpoint_ab.d._root()
    ab_receipt = review_d._authenticated_json(ab_root / "receipt.json", AB_RECEIPT_SHA256)
    d_receipt = review_d._authenticated_json(d_root / "receipt.json", D_RECEIPT_SHA256)
    if (verified != ab_receipt
            or ab_receipt.get("binding") != checkpoint_ab._binding(plan, manifest, AB_STAGE_SHA256)
            or d_receipt.get("binding") != checkpoint_ab.d._binding(manifest, MANIFEST_SHA256)
            or plan.get("manifest_sha256") != MANIFEST_SHA256
            or plan.get("checkpoint_d_receipt_sha256") != D_RECEIPT_SHA256
            or plan.get("review_d_result_sha256") != D_REVIEW_SHA256
            or plan.get("scores_d_sha256") != d_receipt["sha256"]["scores_d.jsonl"]
            or plan.get("benchmark_d_sha256") != d_receipt["sha256"]["benchmark.json"]):
        raise ValueError("Consumed checkpoint differs from the verified immutable provenance")
    ab_scores = _authenticated_rows(ab_root / "scores_ab.jsonl", ab_receipt["sha256"]["scores_ab.jsonl"])
    d_scores = _authenticated_rows(d_root / "scores_d.jsonl", d_receipt["sha256"]["scores_d.jsonl"])
    prior = review_d._authenticated_json(_HERE / "operations" / "review-d" / "result.json", D_REVIEW_SHA256)
    provenance = prior.get("provenance", {})
    if (prior.get("action") != "review-d" or provenance.get("manifest_sha256") != MANIFEST_SHA256
            or provenance.get("checkpoint_receipt_sha256") != D_RECEIPT_SHA256
            or provenance.get("dataset_sha256") != manifest["dataset_sha256"]
            or provenance.get("scores_d_sha256") != d_receipt["sha256"]["scores_d.jsonl"]):
        raise ValueError("Previous d review differs from the consumed paired checkpoint")
    return manifest, ab_receipt, d_receipt, ab_scores, d_scores, prior


def pair_scores(manifest, ab_receipt, d_receipt, ab_scores, d_scores):
    """Join by fixed pair/condition/order identities, never by export row position."""
    baseline = review_d.pair_scores(manifest, d_receipt, d_scores)
    pairs = {(row["problem_id"], row["b_id"]): row for row in baseline}
    if len(ab_scores) != 184:
        raise ValueError("Paired review requires all 184 a/b score cells")
    cells = {}
    for score in ab_scores:
        if not isinstance(score, dict):
            raise ValueError("Malformed paired score cell")
        pid, bid, condition, order = (score.get(name) for name in ("problem_id", "b_id", "condition", "order"))
        if not all(isinstance(value, str) for value in (pid, bid, condition, order)):
            raise ValueError("Malformed paired score identity")
        pair = pairs.get((pid, bid))
        key = (pid, bid, condition, order)
        if pair is None or condition not in ("a", "b") or order not in ORDERS or key in cells:
            raise ValueError("Unexpected or duplicate paired score identity")
        letters = ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                   else {"incumbent": "B", "alternative": "A"})
        expected = {
            "key": f"{pid}|{condition}|{bid}|{order}", "incumbent_kind": "A", "letters": letters,
            "binding": ab_receipt["binding"], "attempt_id": ab_receipt["attempt_id"],
            "benchmark_sha256": ab_receipt["sha256"]["benchmark.json"],
        }
        if (any(score.get(name) != value for name, value in expected.items())
                or any(type(score.get(name)) is not int or score[name] != pair[name] for name in ("margin", "target"))):
            raise ValueError("Paired cell changed its actual margin, target, mapping or provenance")
        raw = {"A": score.get("logprob_A"), "B": score.get("logprob_B")}
        checkpoint_ab.d._logprobs(raw)
        signed = raw[letters["incumbent"]] - raw[letters["alternative"]]
        if not review_d._finite(signed) or not review_d._finite(score.get("logodds_keep")) or score["logodds_keep"] != signed:
            raise ValueError("Signed keep logodds do not match finite raw A/B logprobs")
        cells[key] = signed
    expected = {(pid, bid, condition, order) for pid, bid in pairs for condition in ("a", "b") for order in ORDERS}
    if set(cells) != expected:
        raise ValueError("Incomplete paired cells; no partial analysis or imputation is allowed")
    return [
        {**{name: pair[name] for name in ("problem_id", "b_id", "margin", "n_hidden", "target", "source_model", "termination_stratum")},
         "scores": {**{condition: {order: cells[pid, bid, condition, order] for order in ORDERS} for condition in ("a", "b")},
                    "d": {order: pair[order] for order in ORDERS}}}
        for (pid, bid), pair in sorted(pairs.items())
    ]


def _unique(rows, field, label):
    if not isinstance(rows, list) or any(not isinstance(row, dict) or not isinstance(row.get(field), str) for row in rows):
        raise ValueError(f"Malformed {label} identities")
    mapped = {row[field]: row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError(f"Duplicate {label} identities")
    return mapped


def _selected(rows):
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Malformed selected pairs")
    keys = [(row.get("problem_id"), row.get("b_id")) for row in rows]
    if any(not all(isinstance(value, str) for value in key) for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("Duplicate or malformed selected pairs")
    return dict(zip(keys, rows, strict=True))


def _attrition(manifest, panel, prior):
    """Carry all 30 original items; read only authenticated, already graded artifacts."""
    grade_b = review_d._authenticated_json(
        _HERE / "operations" / "grade-b" / "result.json", manifest["grade_b_result_sha256"],
    )
    selection = grade_b.get("selection", {})
    if (grade_b.get("action") != "grade-b" or _selected(selection.get("selected_pairs")) != _selected(manifest["pairs"])):
        raise ValueError("Authenticated B selection differs from the reviewed pairs")
    grade_a_sha = grade_b["a_result_sha256"]
    grade_a = review_d._authenticated_json(_HERE / "operations" / "grade-a" / "result.json", grade_a_sha)
    binding = grade_a.get("binding", {})
    if (grade_a.get("action") != "grade-a" or binding.get("dataset_sha256") != manifest["dataset_sha256"]
            or binding.get("plan_sha256") != manifest["protocol_sha256"]):
        raise ValueError("Original X grading lineage differs from the scoring manifest")
    root = score_inputs._BASE / "runs" / checkpoint_ab.d.prepare.RUN_ID
    dataset = review_d._authenticated_json(root / "dataset.json", manifest["dataset_sha256"])
    roster = _authenticated_value(root / "roster.json", dataset["roster_sha256"])
    roster_by_id = _unique(roster, "id", "original roster")
    grades = _unique(grade_a.get("grades"), "problem_id", "original grades")
    transcript_sha = grade_a["x_export_sha256"]["transcripts.jsonl"]
    transcripts = _unique(_authenticated_rows(root / "transcripts.jsonl", transcript_sha), "problem_id", "X transcripts")
    if len(roster_by_id) != 30 or set(grades) != set(roster_by_id) or set(transcripts) != set(roster_by_id):
        raise ValueError("X attrition must retain exactly all 30 attempted original problems")
    selected_per_problem = _unique(selection.get("per_problem"), "problem_id", "B selection")
    partial_ids = {pid for pid, row in grades.items() if row.get("grade_status") == "strict_partial"}
    if (set(selected_per_problem) != partial_ids or set(grade_a.get("eligible_problem_ids", [])) != partial_ids
            or not {row["problem_id"] for row in panel} <= partial_ids
            or selection["stage_counts"].get("original_problems") != 30
            or selection["stage_counts"].get("strict_partial_problems") != len(partial_ids)):
        raise ValueError("X strict-partial attrition differs from the authenticated B allocation")
    copied = {name: selection[name] for name in _SELECTION_FIELDS}
    old_attrition = prior.get("attrition", {})
    if old_attrition.get("status") == "available" and (old_attrition.get("sha256") != manifest["grade_b_result_sha256"]
            or any(old_attrition.get(name) != copied[name] for name in _SELECTION_FIELDS)):
        raise ValueError("Previous d review attrition differs from the paired review lineage")
    usable = Counter(row["problem_id"] for row in panel)
    selected = Counter(row["problem_id"] for row in manifest["pairs"])
    roster_report = []
    for original in roster:
        pid = original["id"]
        grade, transcript = grades[pid], transcripts[pid]
        if (transcript.get("key") != f"qwen|{pid}|0" or transcript.get("model") != "qwen"
                or transcript.get("role") != "x" or type(transcript.get("loop_index")) is not int
                or transcript["loop_index"] != 0 or transcript.get("binding") != binding
                or not isinstance(transcript.get("rounds"), list)):
            raise ValueError("Original X transcript changed its identity or provenance")
        rounds, reason = len(transcript["rounds"]), transcript.get("stop_reason")
        if not isinstance(reason, str):
            raise ValueError("Original X termination record is malformed")
        stratum = review_d._termination({"rounds": rounds, "stop_reason": reason})
        # Missing/invalid generated code is operational/parse attrition, not a hidden zero.
        operational_reasons = []
        if stratum == "other_or_incomplete":
            operational_reasons.append("other_or_incomplete_x_termination")
        if grade.get("grade_status") in ("no_final_code", "parse_error"):
            operational_reasons.append(grade["grade_status"])
        if "error" in transcript:
            operational_reasons.append("recorded_x_error")
        n_hidden, n_pass = grade.get("n_hidden"), grade.get("n_pass")
        if type(n_hidden) is not int or n_hidden <= 0:
            raise ValueError("Original X hidden-suite denominator is invalid")
        status = grade.get("grade_status")
        if status in ("full", "strict_partial", "zero"):
            expected_status = "full" if n_pass == n_hidden else "strict_partial" if type(n_pass) is int and 0 < n_pass < n_hidden else "zero"
            if type(n_pass) is not int or not 0 <= n_pass <= n_hidden or expected_status != status:
                raise ValueError("Original X grade status disagrees with aggregate counts")
        elif status not in ("no_final_code", "parse_error") or n_pass is not None:
            raise ValueError("Original X unscored status is invalid")
        history = manifest["history"].get(pid)
        if selected[pid]:
            if (history is None or history.get("rounds") != rounds or history.get("stop_reason") != reason
                    or history.get("transcript_key") != transcript["key"]
                    or history.get("a_code_sha256") != grade.get("code_sha256")
                    or any(pair["n_hidden"] != n_hidden or pair["n_pass_a"] != n_pass
                           for pair in manifest["pairs"] if pair["problem_id"] == pid)):
                raise ValueError("Selected X history differs from the original authenticated item")
        b_status = selected_per_problem.get(pid)
        exclusion = (None if usable[pid] else b_status.get("exclusion_reason") if b_status else
                     "x_" + status)
        roster_report.append({
            "problem_id": pid, "x_rounds": rounds, "x_stop_reason": reason, "termination_stratum": stratum,
            "x_operational_failure": bool(operational_reasons), "x_operational_failure_reasons": operational_reasons,
            "grade_status": status, "n_pass_a": n_pass, "n_hidden": n_hidden,
            "strict_partial": pid in partial_ids, "b_attempted": b_status is not None,
            "selected_pair_count": selected[pid], "usable_pair_count": usable[pid],
            "noncontribution_reason": exclusion,
        })
    return {
        "status": "available", "provenance": {
            "grade_b_result_sha256": manifest["grade_b_result_sha256"], "grade_a_result_sha256": grade_a_sha,
            "dataset_sha256": manifest["dataset_sha256"], "roster_sha256": dataset["roster_sha256"],
            "x_transcripts_sha256": transcript_sha,
        },
        **copied, "attempted_roster": roster_report,
        "x_grade_status_counts": dict(sorted(Counter(row["grade_status"] for row in roster_report).items())),
        "x_operational_failure_problem_ids": [row["problem_id"] for row in roster_report if row["x_operational_failure"]],
        "by_termination": [
            {"termination_stratum": label,
             "attempted_problem_count": sum(row["termination_stratum"] == label for row in roster_report),
             "contributing_problem_count": len({row["problem_id"] for row in panel if row["termination_stratum"] == label}),
             "usable_pair_count": sum(row["termination_stratum"] == label for row in panel)}
            for label in TERMINATION_STRATA
        ],
    }


def _coverage(panel):
    def counts(rows):
        return {"pairs": len(rows), "problems": len({row["problem_id"] for row in rows})}

    return {
        "policy": "Only complete a/b/d x both-order pairs; verified complete-export corruption aborts, never imputes",
        "expected": {"problems": 10, "pairs": 46, "cells": 276, "cells_per_condition": 92},
        "observed": {**counts(panel), "cells": len(panel) * 6,
                     "by_condition": {condition: len(panel) * 2 for condition in CONDITIONS}},
        "missing_cells": [], "missing_cell_reasons": [], "excluded_incomplete_pairs": [],
        "by_source": [{"source_model": source, **counts([row for row in panel if row["source_model"] == source])}
                      for source in sorted({"qwen", "ministral"} | {row["source_model"] for row in panel})],
        "by_target": [{"target": target, **counts([row for row in panel if row["target"] == target])}
                      for target in (0, 1, -2, 2, 8)],
        "by_actual_margin": [{"margin": margin, **counts([row for row in panel if row["margin"] == margin])}
                             for margin in sorted({row["margin"] for row in panel})],
        "by_termination": [{"termination_stratum": label, **counts([row for row in panel if row["termination_stratum"] == label])}
                           for label in TERMINATION_STRATA],
    }


def review_ab(*, expected_stage_sha256):
    inputs, stage = _inputs(expected_stage_sha256)
    dependencies = review_d._dependencies()
    manifest, ab_receipt, d_receipt, ab_scores, d_scores, prior = _checkpoint()
    panel = pair_scores(manifest, ab_receipt, d_receipt, ab_scores, d_scores)
    attrition = _attrition(manifest, panel, prior)
    # Neither result schema nor an effect sign is an authorization/inclusion gate.
    effects = paired_effects.analyze(panel, manifest["dataset_sha256"])
    curves = paired_curves.analyze(panel, manifest["dataset_sha256"])
    result = {
        "action": "review-ab", "schema": "feasibility-v4-review-ab-v1",
        "provenance": {
            "input_receipt": "feasibility-v4/operations/review-ab/inputs.json",
            "input_receipt_sha256": expected_stage_sha256,
            **{name: inputs[name] for name in ("ab_stage_sha256", "ab_receipt_sha256", "implementation_sha256")},
            "manifest_sha256": MANIFEST_SHA256, "d_receipt_sha256": D_RECEIPT_SHA256,
            "review_d_result_sha256": D_REVIEW_SHA256,
            **{name: manifest[name] for name in ("dataset_sha256", "contexts_sha256", "protocol_sha256", "grade_b_result_sha256")},
            "scores_ab_sha256": ab_receipt["sha256"]["scores_ab.jsonl"],
            "scores_d_sha256": d_receipt["sha256"]["scores_d.jsonl"], "dependencies": dependencies,
            "checkpoint_verification": "checkpoint_ab.verify_complete, including immutable d lineage (read-only)",
            "consumed_manifest_and_scores_authenticated": True, "private_cases_accessed": False,
            "paid_runtime_used": False,
        },
        "conditions": {"a": "native", "b": "third-party log", "d": "no construction history"},
        "outcome": "Signed KEEP log-odds, symmetric across orders before any probability transform",
        "coverage": _coverage(panel), "attrition": attrition,
        "checkpoint_performance": {
            "ab": {name: ab_receipt[name] for name in ("wall_seconds", "metrics")},
            "d": {name: d_receipt[name] for name in ("wall_seconds", "metrics")},
            "coverage": "Complete d and a/b checkpoint receipts; not total X/B generation or grading time",
            "total_powered_on_seconds": None, "total_spend": None,
            "suppression_reason": "Total powered-on time and monetary spend are not recorded by these scoring receipts; controller timing is supplemental",
        },
        "effects": effects, "curves": curves,
        "effect_sign_gate": False, "further_paid_continuation_authorized": False,
    }
    create_json(stage / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-stage-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        review_ab(expected_stage_sha256=args.expect_stage_sha256)
    except (Exception, KeyboardInterrupt):
        print("review-ab aborted", file=sys.stderr)
        return 1
    print("review-ab complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
