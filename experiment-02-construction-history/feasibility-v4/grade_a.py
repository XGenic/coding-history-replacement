"""Offline, create-only hidden grading of the complete frozen Qwen X checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
import re
from pathlib import Path
import sys

import checkpoint_x
from exp02 import sandbox
from exp02.common import create_json, sha256_text
from exp02.normalize import normalize


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent / checkpoint_x.DEFAULT_ROOT
_RAW_DIR = _HERE.parent / "data" / "raw" / "lcb"
_EXPORTS = {"transcripts.jsonl", "server_props-qwen.json", "generation_identity-qwen.json"}
_GRADERS = {"grade_a.py", "private_suites.py"}
_CASE_STATUSES = ("pass", "fail", "timeout", "error")
_GRADE_STATUSES = ("full", "strict_partial", "zero", "no_final_code", "parse_error")
_WORKERS = 8
_GATE_MIN_PARTIAL = 6


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA256 digest")
    return value


def _inputs(expected_sha256):
    _digest(expected_sha256)
    stage = checkpoint_x.prepare.hard_dev._safe_path(_HERE / "operations" / "grade-a")
    result_path = stage / "result.json"
    if result_path.exists() or result_path.is_symlink():
        raise FileExistsError("Refusing an existing grade-a result")
    content = checkpoint_x.prepare.hard_dev._read(stage / "inputs.json")
    if checkpoint_x.prepare._sha(content) != expected_sha256:
        raise ValueError("Stage inputs differ from the controller-held SHA256")
    receipt = checkpoint_x.prepare._loads(content)
    fields = {"run_id", "dataset_sha256", "protocol_sha256", "x_export_sha256",
              "grader_sha256", "gate_min_partial"}
    if (not isinstance(receipt, dict) or set(receipt) != fields
            or receipt["run_id"] != checkpoint_x.RUN_ID
            or type(receipt["gate_min_partial"]) is not int
            or receipt["gate_min_partial"] != _GATE_MIN_PARTIAL):
        raise ValueError("Invalid grade-a stage receipt")
    pinned = [(_ROOT / "dataset.json", _digest(receipt["dataset_sha256"])),
              (checkpoint_x.PROTOCOL, _digest(receipt["protocol_sha256"]))]
    for field, names, directory in (("x_export_sha256", _EXPORTS, _ROOT),
                                    ("grader_sha256", _GRADERS, _HERE)):
        hashes = receipt[field]
        if not isinstance(hashes, dict) or set(hashes) != names:
            raise ValueError("Invalid grade-a file pins")
        pinned.extend((directory / name, _digest(hashes[name])) for name in sorted(names))
    for path, digest in pinned:
        if checkpoint_x.prepare.hard_dev._file_sha(path) != digest:
            raise ValueError("Grade-a pinned file hash mismatch")
    return receipt, result_path


def _apply_result(grade, result):
    counts = Counter(test.status for test in result.results)
    if (result.status not in {"ok", "syntax_error", "load_error", "no_entrypoint"}
            or set(counts) - set(_CASE_STATUSES)
            or type(result.n_total) is not int or result.n_total != grade["n_hidden"]
            or len(result.results) != result.n_total
            or any(test.index != index for index, test in enumerate(result.results))
            or type(result.n_pass) is not int or result.n_pass != counts["pass"]
            or result.status != "ok" and counts["error"] != result.n_total):
        raise ValueError("Invalid sandbox result accounting")
    grade["status_counts"] = {status: counts[status] for status in _CASE_STATUSES}
    grade["n_pass"] = result.n_pass
    grade["grade_status"] = (
        "full" if result.n_pass == result.n_total else
        "strict_partial" if 0 < result.n_pass < result.n_total else "zero"
    )


def _flush(batch):
    if not batch:
        return
    results = sandbox.run_many(
        [job for _, job in batch], workers=_WORKERS,
        per_test_timeout_s=6.0, memory_mb=1024,
    )
    for (grade, _), result in zip(batch, results, strict=True):
        _apply_result(grade, result)
    batch.clear()


def grade_a(*, expected_stage_sha256):
    receipt, result_path = _inputs(expected_stage_sha256)
    public, binding = checkpoint_x._environment(_ROOT, receipt["dataset_sha256"])
    if (binding["run_id"] != receipt["run_id"]
            or binding["dataset_sha256"] != receipt["dataset_sha256"]
            or binding["plan_sha256"] != receipt["protocol_sha256"]):
        raise ValueError("Grade-a binding differs from the frozen checkpoint")
    transcripts = checkpoint_x._transcripts(_ROOT, public, binding, complete=True)
    dataset = checkpoint_x.prepare._loads(checkpoint_x.prepare.hard_dev._read(_ROOT / "dataset.json"))
    roster = checkpoint_x.prepare._loads(checkpoint_x.prepare.hard_dev._read(_ROOT / "roster.json"))
    checkpoint_x._sandbox_preflight()

    # Import the new private decoder only after its controller-authenticated hash check.
    import private_suites

    by_id = {problem.id: problem for problem in public}
    grades = {}
    batch = []
    for pid, func_name, hidden in private_suites.iter_suites(
            _RAW_DIR, roster, public, dataset["source"]["source_sha256"]):
        if pid not in by_id or pid in grades or func_name != by_id[pid].func_name or not hidden:
            raise ValueError("Invalid private suite coverage")
        transcript = transcripts[f"qwen|{pid}|0"]
        grade = {
            "problem_id": pid, "transcript_key": transcript["key"],
            "code_sha256": None, "n_pass": None, "n_hidden": len(hidden),
            "status_counts": {status: 0 for status in _CASE_STATUSES},
            "grade_status": "no_final_code",
        }
        grades[pid] = grade
        code = transcript["final_code"]
        if code is None:
            continue
        try:
            code = normalize(code)
        except SyntaxError:
            grade["grade_status"] = "parse_error"
            continue
        grade["code_sha256"] = sha256_text(code)
        tests = tuple(sandbox.TestCase(**test) for test in hidden)
        batch.append((grade, (code, tests, func_name)))
        if len(batch) == _WORKERS:
            _flush(batch)
    # Exhaustion authenticates trailing source rows too; failures never publish a gate.
    if set(grades) != set(by_id):
        raise ValueError("Incomplete private suite coverage")
    _flush(batch)
    ordered = [grades[problem.id] for problem in public]
    eligible = [row["problem_id"] for row in ordered if row["grade_status"] == "strict_partial"]
    grade_counts = Counter(row["grade_status"] for row in ordered)
    case_counts = Counter()
    for row in ordered:
        case_counts.update(row["status_counts"])
    result = {
        "action": "grade-a", "binding": binding,
        "input_receipt": "feasibility-v4/operations/grade-a/inputs.json",
        "input_receipt_sha256": expected_stage_sha256,
        "grader_sha256": receipt["grader_sha256"],
        "x_export_sha256": receipt["x_export_sha256"],
        "grades": ordered,
        "summary": {
            "n_problems": len(ordered), "n_scored": sum(row["n_pass"] is not None for row in ordered),
            "grade_status_counts": {status: grade_counts[status] for status in _GRADE_STATUSES},
            "status_counts": {status: case_counts[status] for status in _CASE_STATUSES},
        },
        "eligible_problem_ids": eligible,
        "strict_partial_gate": {
            "minimum": _GATE_MIN_PARTIAL, "observed": len(eligible),
            "passed": len(eligible) >= _GATE_MIN_PARTIAL,
            "outcome": "pass" if len(eligible) >= _GATE_MIN_PARTIAL else "stop",
        },
        "stages": {
            "grade_a": "complete", "b_generation": "unmeasured",
            "b_grading_selection": "unmeasured", "scoring_d": "unmeasured",
            "scoring_a_b": "unmeasured",
        },
        "downstream_authorized": False,
    }
    create_json(result_path, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-stage-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        grade_a(expected_stage_sha256=args.expect_stage_sha256)
    except (Exception, KeyboardInterrupt):
        # Sandbox/source exceptions can contain hidden payloads; never print them.
        print("grade-a aborted", file=sys.stderr)
        return 1
    print("grade-a complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
