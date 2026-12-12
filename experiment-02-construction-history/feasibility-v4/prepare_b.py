"""Controller-only, offline, create-only projection of the frozen B eligibility IDs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import b_plan
import checkpoint_x
import prepare
from exp02.normalize import normalize
from exp02.common import sha256_text


_BASE = Path(__file__).resolve().parent.parent
_RECEIPT = Path("feasibility-v4/operations/grade-a/inputs.json")
_RESULT = Path("feasibility-v4/operations/grade-a/result.json")
_EXPORTS = {"transcripts.jsonl", "server_props-qwen.json", "generation_identity-qwen.json"}
_GRADERS = {"grade_a.py", "private_suites.py"}
_CASE_STATUSES = ("pass", "fail", "timeout", "error")
_GRADE_STATUSES = ("full", "strict_partial", "zero", "no_final_code", "parse_error")
_GATE_MIN_PARTIAL = 6


def _authenticated_json(relative: Path, digest: str) -> dict:
    content = prepare.hard_dev._read(_BASE / relative)
    if prepare._sha(content) != b_plan._digest(digest):
        raise ValueError(f"Controller-held SHA256 differs: {relative}")
    value = prepare._loads(content)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {relative}")
    return value


def _pins(receipt: dict, field: str, names: set[str], root: Path) -> None:
    hashes = receipt[field]
    if not isinstance(hashes, dict) or set(hashes) != names:
        raise ValueError(f"Invalid grade receipt file pins: {field}")
    for name in sorted(names):
        if prepare.hard_dev._file_sha(root / name) != b_plan._digest(hashes[name]):
            raise ValueError(f"Current grade/export pin differs: {name}")


def _inputs() -> tuple[dict, dict, list, dict]:
    receipt = _authenticated_json(_RECEIPT, b_plan.GRADE_RECEIPT_SHA256)
    result = _authenticated_json(_RESULT, b_plan.GRADE_RESULT_SHA256)
    fields = {"run_id", "dataset_sha256", "protocol_sha256", "x_export_sha256",
              "grader_sha256", "gate_min_partial"}
    if (set(receipt) != fields or receipt["run_id"] != prepare.RUN_ID
            or type(receipt["gate_min_partial"]) is not int
            or receipt["gate_min_partial"] != _GATE_MIN_PARTIAL):
        raise ValueError("Invalid authenticated grade receipt")
    b_plan._digest(receipt["dataset_sha256"])
    b_plan._digest(receipt["protocol_sha256"])
    root = _BASE / b_plan.PUBLIC_ROOT
    for path, digest in ((root / "dataset.json", receipt["dataset_sha256"]),
                         (_BASE / "feasibility-v4/PROTOCOL.md", receipt["protocol_sha256"])):
        if prepare.hard_dev._file_sha(path) != digest:
            raise ValueError("Current public dataset/protocol differs from the grade receipt")
    _pins(receipt, "x_export_sha256", _EXPORTS, root)
    _pins(receipt, "grader_sha256", _GRADERS, _BASE / "feasibility-v4")
    public, binding = checkpoint_x._environment(root, receipt["dataset_sha256"])
    expected_binding = {
        "run_id": prepare.RUN_ID, "dataset_version": prepare.DATASET_VERSION,
        "dataset_sha256": receipt["dataset_sha256"], "plan_sha256": receipt["protocol_sha256"],
    }
    if (binding != expected_binding or len(public) != checkpoint_x.N_PROBLEMS
            or len({problem.id for problem in public}) != checkpoint_x.N_PROBLEMS):
        raise ValueError("Grade inputs differ from the complete fixed public cohort")
    controller = prepare._loads(prepare.hard_dev._read(_BASE / "feasibility-v4/controller-receipt.json"))
    dataset = prepare._loads(prepare.hard_dev._read(root / "dataset.json"))
    provenance = {
        "run_id": prepare.RUN_ID, "dataset_version": prepare.DATASET_VERSION,
        "n_problems": checkpoint_x.N_PROBLEMS,
        "trusted_controller_dataset_sha256": receipt["dataset_sha256"],
        "protocol_sha256": receipt["protocol_sha256"],
        "roster_sha256": dataset["roster_sha256"],
        "public_problems_sha256": dataset["public_problems_sha256"],
    }
    if (not isinstance(controller, dict)
            or prepare.hard_dev._json_bytes({key: controller.get(key) for key in provenance})
            != prepare.hard_dev._json_bytes(provenance)):
        raise ValueError("Grade receipt disagrees with the public controller provenance")
    # Reuse the frozen public transcript validator; it performs no inference or
    # sandbox execution. No raw/private suites or old runs are needed here.
    transcripts = checkpoint_x._transcripts(root, public, binding, complete=True)
    if (len(transcripts) != checkpoint_x.N_PROBLEMS
            or set(transcripts) != {f"qwen|{problem.id}|0" for problem in public}):
        raise ValueError("B eligibility requires all 30 completed X attempts")
    return receipt, result, public, transcripts


def _eligible(receipt: dict, result: dict, public: list, transcripts: dict) -> list[str]:
    fields = {
        "action", "binding", "input_receipt", "input_receipt_sha256", "grader_sha256",
        "x_export_sha256", "grades", "summary", "eligible_problem_ids", "strict_partial_gate",
        "stages", "downstream_authorized",
    }
    binding = {
        "run_id": prepare.RUN_ID, "dataset_version": prepare.DATASET_VERSION,
        "dataset_sha256": receipt["dataset_sha256"], "plan_sha256": receipt["protocol_sha256"],
    }
    if (set(result) != fields or result["action"] != "grade-a" or result["binding"] != binding
            or result["input_receipt"] != _RECEIPT.as_posix()
            or result["input_receipt_sha256"] != b_plan.GRADE_RECEIPT_SHA256
            or result["grader_sha256"] != receipt["grader_sha256"]
            or result["x_export_sha256"] != receipt["x_export_sha256"]):
        raise ValueError("Grade result bindings disagree with the authenticated receipt")
    grades = result["grades"]
    if (not isinstance(grades, list) or len(grades) != checkpoint_x.N_PROBLEMS
            or any(not isinstance(row, dict) for row in grades)
            or [row.get("problem_id") for row in grades] != [problem.id for problem in public]):
        raise ValueError("Grade result must cover all 30 problems once in public roster order")
    grade_counts, case_counts = Counter(), Counter()
    eligible = []
    n_scored = 0
    row_fields = {"problem_id", "transcript_key", "code_sha256", "n_pass", "n_hidden",
                  "status_counts", "grade_status"}
    for row in grades:
        pid = row["problem_id"]
        counts = row.get("status_counts")
        if (set(row) != row_fields or row["transcript_key"] != f"qwen|{pid}|0"
                or type(row["n_hidden"]) is not int or row["n_hidden"] <= 0
                or not isinstance(counts, dict) or set(counts) != set(_CASE_STATUSES)
                or any(type(count) is not int or count < 0 for count in counts.values())):
            raise ValueError("Invalid grade row identity or hidden-case accounting")
        code = transcripts[row["transcript_key"]]["final_code"]
        normalized = None
        expected_status = "no_final_code"
        if code is not None:
            try:
                normalized = normalize(code)
            except SyntaxError:
                expected_status = "parse_error"
        if normalized is None:
            if row["n_pass"] is not None or row["code_sha256"] is not None or any(counts.values()):
                raise ValueError("Unscored incumbent must not have hidden scores or a normalized code hash")
        else:
            passed, total = row["n_pass"], row["n_hidden"]
            if (type(passed) is not int or not 0 <= passed <= total
                    or counts["pass"] != passed or sum(counts.values()) != total
                    or row["code_sha256"] != sha256_text(normalized)):
                raise ValueError("Scored incumbent hash or hidden-case totals disagree")
            expected_status = "full" if passed == total else "strict_partial" if 0 < passed < total else "zero"
            n_scored += 1
        if row["grade_status"] != expected_status:
            raise ValueError("Grade label disagrees with the strict partial inequalities")
        if expected_status == "strict_partial":
            eligible.append(pid)
        grade_counts[expected_status] += 1
        case_counts.update(counts)
    summary = {
        "n_problems": checkpoint_x.N_PROBLEMS, "n_scored": n_scored,
        "grade_status_counts": {status: grade_counts[status] for status in _GRADE_STATUSES},
        "status_counts": {status: case_counts[status] for status in _CASE_STATUSES},
    }
    gate = {"minimum": _GATE_MIN_PARTIAL, "observed": len(eligible),
            "passed": len(eligible) >= _GATE_MIN_PARTIAL,
            "outcome": "pass" if len(eligible) >= _GATE_MIN_PARTIAL else "stop"}
    stages = {"grade_a": "complete", "b_generation": "unmeasured",
              "b_grading_selection": "unmeasured", "scoring_d": "unmeasured", "scoring_a_b": "unmeasured"}
    if (prepare.hard_dev._json_bytes(result["summary"]) != prepare.hard_dev._json_bytes(summary)
            or prepare.hard_dev._json_bytes(result["strict_partial_gate"]) != prepare.hard_dev._json_bytes(gate)
            or result["eligible_problem_ids"] != eligible or result["stages"] != stages
            or result["downstream_authorized"] is not False
            or not gate["passed"] or len(eligible) != b_plan.N_ELIGIBLE):
        raise ValueError("Grade summary, full eligibility projection or passed eleven-ID gate disagrees")
    return eligible


def prepare_b() -> Path:
    """Publish only IDs and public recipe pins; an identical repeat is harmless."""
    receipt, result, public, transcripts = _inputs()
    eligible = _eligible(receipt, result, public, transcripts)
    plan = b_plan._manifest(eligible, receipt["dataset_sha256"], receipt["protocol_sha256"])
    path = prepare.hard_dev._safe_path(_BASE / b_plan.PLAN_PATH)
    prepare.hard_dev._write_json(path, plan)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    path = prepare_b()
    print(path.relative_to(_BASE))
    print(f"stage_sha256={prepare.hard_dev._file_sha(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
