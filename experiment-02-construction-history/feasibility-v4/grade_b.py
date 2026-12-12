"""Controller-only, offline, create-only grading and selection of the complete B pool."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys

import b_plan
import checkpoint_b
import checkpoint_x
import grade_a
from exp02 import sandbox
from exp02.common import create_json, sha256_text


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent / checkpoint_x.DEFAULT_ROOT
_B_ROOT = _HERE.parent / checkpoint_b.DEFAULT_ROOT
_RAW_DIR = _HERE.parent / "data" / "raw" / "lcb"
_B_PLAN_SHA256 = "8500c62170d533a86e0f80209abbb3799d63ea9251bc8de7d6dc093539c17ec0"
_B_VERIFY_SHA256 = "01ec026851ec12c68f7d2e468ff2682ab1f2587e86ab2f0cbfeffac919b3cf74"
_B_VERIFY_PATH = Path("operations/checkpoint-b/live/controller-verify.json")
_IMPLEMENTATIONS = {"grade_b.py", "select_b.py", "private_suites.py", "grade_a.py"}
_CASE_STATUSES = ("pass", "fail", "timeout", "error")
_WORKERS = 8


def _authenticated_json(path, digest):
    content = checkpoint_x.prepare.hard_dev._read(path)
    if checkpoint_x.prepare._sha(content) != grade_a._digest(digest):
        raise ValueError("Controller-authenticated artifact hash mismatch")
    value = checkpoint_x.prepare._loads(content)
    if not isinstance(value, dict):
        raise ValueError("Expected an authenticated JSON object")
    return value


def _inputs(expected_sha256):
    grade_a._digest(expected_sha256)
    stage = checkpoint_x.prepare.hard_dev._safe_path(_HERE / "operations" / "grade-b")
    for name in ("result.json", "reservation.json"):
        path = stage / name
        if path.exists() or path.is_symlink():
            raise FileExistsError("Refusing a completed or previously reserved B grade")
    receipt = _authenticated_json(stage / "inputs.json", expected_sha256)
    fields = {"action", "b_plan_sha256", "b_verify_sha256", "a_result_sha256", "implementation_sha256"}
    if (set(receipt) != fields or receipt["action"] != "grade-b"
            or receipt["b_plan_sha256"] != _B_PLAN_SHA256
            or receipt["b_verify_sha256"] != _B_VERIFY_SHA256):
        raise ValueError("Invalid grade-b stage receipt")
    grade_a._digest(receipt["a_result_sha256"])
    hashes = receipt["implementation_sha256"]
    if not isinstance(hashes, dict) or set(hashes) != _IMPLEMENTATIONS:
        raise ValueError("Invalid grade-b implementation pins")
    for name in sorted(hashes):
        if checkpoint_x.prepare.hard_dev._file_sha(_HERE / name) != grade_a._digest(hashes[name]):
            raise ValueError("Grade-b implementation hash mismatch")
    return receipt, stage


def _checkpoint(receipt):
    plan, public = b_plan.load_plan(receipt["b_plan_sha256"])
    if (receipt["a_result_sha256"] != plan["grade_result_sha256"]
            or len(public) != 11 or [problem.id for problem in public] != plan["eligible_problem_ids"]):
        raise ValueError("B plan and prior grade pins disagree")
    trusted = _authenticated_json(_HERE / _B_VERIFY_PATH, receipt["b_verify_sha256"])
    binding = {
        "run_id": checkpoint_b.RUN_ID, "dataset_sha256": plan["dataset_sha256"],
        "protocol_sha256": plan["protocol_sha256"], "stage_sha256": receipt["b_plan_sha256"],
    }
    sources = {model: {"expected": 165, "completed": 165, "pending": 0, "export_ready": True}
               for model in checkpoint_b.SOURCES}
    if (set(trusted) != {"action", "binding", "sources", "sha256"}
            or trusted["action"] != "verify-complete"
            or not checkpoint_b._equal(trusted["binding"], binding)
            or not checkpoint_b._equal(trusted["sources"], sources)
            or not isinstance(trusted["sha256"], dict)
            or set(trusted["sha256"]) != set(checkpoint_b.PUBLIC_FILES)):
        raise ValueError("Invalid complete six-file B export receipt")
    for digest in trusted["sha256"].values():
        grade_a._digest(digest)
    actual = checkpoint_b.verify_complete(expected_stage_sha256=receipt["b_plan_sha256"])
    if not checkpoint_b._equal(actual, trusted):
        raise ValueError("Fresh B verification differs from the authenticated full receipt")
    return plan, public, trusted


def _incumbents(receipt, plan, public):
    prior_receipt = _authenticated_json(
        _HERE / "operations" / "grade-a" / "inputs.json", plan["grade_receipt_sha256"])
    prior = _authenticated_json(
        _HERE / "operations" / "grade-a" / "result.json", receipt["a_result_sha256"])
    fields = {"run_id", "dataset_sha256", "protocol_sha256", "x_export_sha256",
              "grader_sha256", "gate_min_partial"}
    if (set(prior_receipt) != fields or prior_receipt["run_id"] != checkpoint_x.RUN_ID
            or prior_receipt["dataset_sha256"] != plan["dataset_sha256"]
            or prior_receipt["protocol_sha256"] != plan["protocol_sha256"]
            or type(prior_receipt["gate_min_partial"]) is not int or prior_receipt["gate_min_partial"] != 6
            or prior_receipt["grader_sha256"] != {
                name: receipt["implementation_sha256"][name] for name in grade_a._GRADERS}
            or not isinstance(prior_receipt["x_export_sha256"], dict)
            or set(prior_receipt["x_export_sha256"]) != grade_a._EXPORTS):
        raise ValueError("Prior grade receipt differs from the frozen B plan")
    for digest in prior_receipt["x_export_sha256"].values():
        grade_a._digest(digest)
    binding = {"run_id": checkpoint_x.RUN_ID, "dataset_version": plan["dataset_version"],
               "dataset_sha256": plan["dataset_sha256"], "plan_sha256": plan["protocol_sha256"]}
    if (prior.get("action") != "grade-a" or not checkpoint_b._equal(prior.get("binding"), binding)
            or prior.get("input_receipt") != "feasibility-v4/operations/grade-a/inputs.json"
            or prior.get("input_receipt_sha256") != plan["grade_receipt_sha256"]
            or prior.get("grader_sha256") != prior_receipt["grader_sha256"]
            or prior.get("x_export_sha256") != prior_receipt["x_export_sha256"]
            or prior.get("downstream_authorized") is not False):
        raise ValueError("Prior grade result differs from its authenticated receipt")

    # The authenticated A result already binds the completed X stage. Do not
    # reload/revalidate its construction transcripts or execute incumbents again.
    dataset = _authenticated_json(_ROOT / "dataset.json", plan["dataset_sha256"])
    roster_bytes = checkpoint_x.prepare.hard_dev._read(_ROOT / "roster.json")
    if checkpoint_x.prepare._sha(roster_bytes) != grade_a._digest(dataset["roster_sha256"]):
        raise ValueError("Frozen roster hash mismatch")
    roster = checkpoint_x.prepare._loads(roster_bytes)
    if (not isinstance(roster, list) or len(roster) != checkpoint_x.N_PROBLEMS
            or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in roster)
            or len({row["id"] for row in roster}) != len(roster)):
        raise ValueError("Invalid full frozen roster")
    grades = prior.get("grades")
    if (not isinstance(grades, list) or len(grades) != len(roster)
            or any(not isinstance(row, dict) for row in grades)
            or [row.get("problem_id") for row in grades] != [row["id"] for row in roster]):
        raise ValueError("Prior grade must cover the full roster in order")
    a_by_id = {}
    row_fields = {"problem_id", "transcript_key", "code_sha256", "n_pass", "n_hidden",
                  "status_counts", "grade_status"}
    for row in grades:
        pid, counts = row["problem_id"], row.get("status_counts")
        passed, total = row.get("n_pass"), row.get("n_hidden")
        if (set(row) != row_fields or row["transcript_key"] != f"qwen|{pid}|0"
                or type(total) is not int or total <= 0
                or not isinstance(counts, dict) or set(counts) != set(_CASE_STATUSES)
                or any(type(n) is not int or n < 0 for n in counts.values())):
            raise ValueError("Invalid prior grade denominator or identity")
        if passed is None:
            if (row["code_sha256"] is not None or any(counts.values())
                    or row["grade_status"] not in {"no_final_code", "parse_error"}):
                raise ValueError("Invalid unscored prior grade")
            continue
        grade_a._digest(row["code_sha256"])
        if (type(passed) is not int or not 0 <= passed <= total
                or counts["pass"] != passed or sum(counts.values()) != total):
            raise ValueError("Invalid prior hidden score accounting")
        status = "full" if passed == total else "strict_partial" if passed else "zero"
        if row["grade_status"] != status:
            raise ValueError("Prior grade label disagrees with its score")
        if status == "strict_partial":
            a_by_id[pid] = {"n_pass": passed, "n_hidden": total, "code_sha256": row["code_sha256"]}
    eligible = list(a_by_id)
    gate = {"minimum": 6, "observed": 11, "passed": True, "outcome": "pass"}
    if (len(a_by_id) != 11 or eligible != plan["eligible_problem_ids"]
            or eligible != [problem.id for problem in public]
            or prior.get("eligible_problem_ids") != eligible
            or not checkpoint_b._equal(prior.get("strict_partial_gate"), gate)):
        raise ValueError("Prior strict partials differ from the complete eleven-ID B allocation")
    return a_by_id, [row for row in roster if row["id"] in a_by_id], dataset


def _export_rows(path, digest):
    # Authenticate and consume the same descriptor, before any private execution.
    with checkpoint_x.prepare.hard_dev._open_regular(path) as handle:
        before = os.fstat(handle.fileno())
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError("B pool export hash mismatch")
        handle.seek(0)
        for line in handle:
            if not line.endswith(b"\n") or not line.strip():
                raise ValueError("Invalid B pool export record")
            row = checkpoint_x.prepare._loads(line)
            if not isinstance(row, dict):
                raise ValueError("Invalid B pool export record")
            yield row
        after = os.fstat(handle.fileno())
        if ((before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("B pool export changed during authentication")


def _pool(public, a_by_id, verified):
    by_problem = {pid: [] for pid in a_by_id}
    unique = {pid: {} for pid in a_by_id}
    jobs = {pid: [] for pid in a_by_id}
    for model in checkpoint_b.SOURCES:
        expected = iter((problem.id, index) for problem in public for index in checkpoint_b.SOURCE_INDICES[model])
        name = f"bpool-{model}.jsonl"
        for raw in _export_rows(_B_ROOT / name, verified["sha256"][name]):
            pid, index = raw.get("problem_id"), raw.get("sample_index")
            if (type(index) is not int or (pid, index) != next(expected, None)
                    or raw.get("source_model") != model):
                raise ValueError("B pool differs from the complete fixed source order")
            code, digest = raw["code"], raw["code_sha256"]
            row = {"problem_id": pid, "sample_index": index, "b_id": f"s{index:02d}",
                   "source_model": model, "code_sha256": digest, "status": "unparseable",
                   "canonical_sample_index": None, "n_pass": None,
                   "n_hidden": a_by_id[pid]["n_hidden"], "status_counts": None}
            by_problem[pid].append(row)
            if code is None:
                if digest is not None:
                    raise ValueError("Unparseable B has a code hash")
                continue
            # verify_complete already authenticated extraction and normalization.
            if not isinstance(code, str) or sha256_text(code) != grade_a._digest(digest):
                raise ValueError("B normalized code hash mismatch")
            if digest == a_by_id[pid]["code_sha256"]:
                row.update(status="incumbent_copy", n_pass=a_by_id[pid]["n_pass"])
            elif digest in unique[pid]:
                row.update(status="duplicate", canonical_sample_index=unique[pid][digest]["sample_index"])
            else:
                row.update(status="graded", canonical_sample_index=index)
                unique[pid][digest] = row
                jobs[pid].append((row, code))
        if next(expected, None) is not None:
            raise ValueError("Incomplete B source coverage")
    if any(len(rows) != 30 for rows in by_problem.values()):
        raise ValueError("Incomplete B pool")
    return by_problem, jobs


def _flush(batch):
    if not batch:
        return
    results = sandbox.run_many([job for _, job in batch], workers=_WORKERS,
                               per_test_timeout_s=6.0, memory_mb=1024)
    for (row, _), result in zip(batch, results, strict=True):
        grade_a._apply_result(row, result)
        del row["grade_status"]
    batch.clear()


def grade_b(*, expected_stage_sha256):
    receipt, stage = _inputs(expected_stage_sha256)
    plan, public, verified = _checkpoint(receipt)
    a_by_id, roster, dataset = _incumbents(receipt, plan, public)
    by_problem, jobs = _pool(public, a_by_id, verified)

    # A durable, create-only reservation survives all failures and interruptions.
    # No automatic retry is safe once private execution might have started.
    create_json(stage / "reservation.json", {
        "action": "grade-b-reservation", "binding": verified["binding"],
        "input_receipt_sha256": expected_stage_sha256,
    })
    checkpoint_x._sandbox_preflight()
    import private_suites
    import select_b

    by_id = {problem.id: problem for problem in public}
    seen, batch = set(), []
    for pid, func_name, hidden in private_suites.iter_suites(
            _RAW_DIR, roster, public, dataset["source"]["source_sha256"]):
        if (pid not in by_id or pid in seen or func_name != by_id[pid].func_name
                or len(hidden) != a_by_id[pid]["n_hidden"]):
            raise ValueError("Private B suite identity or prior denominator mismatch")
        seen.add(pid)
        tests = tuple(sandbox.TestCase(**test) for test in hidden)
        for row, code in jobs.pop(pid):
            batch.append((row, (code, tests, func_name)))
            if len(batch) == _WORKERS:
                _flush(batch)
    # Exhaustion authenticates trailing source rows; never publish a partial gate.
    if seen != set(by_id) or jobs:
        raise ValueError("Incomplete private B suite coverage")
    _flush(batch)
    rows = []
    for problem_rows in by_problem.values():
        for row in problem_rows:
            if row["status"] == "duplicate":
                row["n_pass"] = problem_rows[row["canonical_sample_index"]]["n_pass"]
            if row["status"] != "unparseable" and type(row["n_pass"]) is not int:
                raise ValueError("Incomplete B grade accounting")
            rows.append(row)
    selection = select_b.summarize(a_by_id, rows)
    result = {
        "action": "grade-b", "binding": verified["binding"],
        "input_receipt": "feasibility-v4/operations/grade-b/inputs.json",
        "input_receipt_sha256": expected_stage_sha256,
        "b_plan_sha256": receipt["b_plan_sha256"], "b_verify_sha256": receipt["b_verify_sha256"],
        "a_result_sha256": receipt["a_result_sha256"],
        "implementation_sha256": receipt["implementation_sha256"],
        "grades": rows, "selection": selection, "downstream_authorized": False,
    }
    create_json(stage / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-stage-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        grade_b(expected_stage_sha256=args.expect_stage_sha256)
    except (Exception, KeyboardInterrupt):
        # Operational errors can contain private payloads; expose no diagnostics.
        print("grade-b aborted", file=sys.stderr)
        return 1
    print("grade-b complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
