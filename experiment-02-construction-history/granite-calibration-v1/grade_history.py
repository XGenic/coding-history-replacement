#!/usr/bin/env python3
"""One create-only CPU sandbox grade of the five preselected authentic drafts.

Reuse the original pinned supervisor/private-suite reader. No submitted program
runs in this controller or the project environment. Only aggregate counts leave
memory; private cases, candidate outputs and exceptions are never published.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import importlib.util

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_granite_prepare_for_grade", HERE / "prepare.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
BASE = HERE.parent
PRIVATE_SHA256 = "10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20"
CHILD_PATH = "src/exp02/_sandbox_child.py"
CHILD_SHA256 = "84f53b505824e939b4e81cc8c49cc5b14df938757625f6ce4db637cb9b9ec097"
POLICY = {"sandbox": "exp02-bwrap-lcb-v1", "per_test_timeout_s": 6.0, "memory_mb": 1024,
          "workers": 5, "retry": False, "replacement_after_grading": False,
          "private_suite": "same authenticated prederived unique hidden suite and denominator as original A",
          "scope": "calibration-only authentic historical draft aggregate grading; no model inference"}


def main():
    if any((HERE / "input" / name).exists() for name in ("grade-history-attempt.json", "grade-history.json")):
        raise FileExistsError("Unique draft grading attempt already spent; no retry/resume")
    selection_raw = prep.read(HERE / "input/selection.json")
    selection = prep.loads(selection_raw)
    if selection["policy"] != prep.SELECTION_POLICY or selection["public_source_sha256"] != prep.PINS:
        raise ValueError("Frozen selection changed")
    candidates, _, _ = prep.public_inputs()
    chosen = {c["problem_id"]: c for c in candidates if c["problem_id"] in selection["fallback_problem_ids"]}
    if set(chosen) != set(selection["fallback_problem_ids"]):
        raise ValueError("Selected historical draft coverage differs")
    for frozen in selection["selected"]:
        if frozen["problem_id"] in chosen:
            candidate = chosen[frozen["problem_id"]]
            if (candidate["b_id"] != frozen["b_id"] or prep.sha(candidate["alternative_code"]) != frozen["alternative_code_sha256"]
                    or candidate["b_provenance"]["kind"] != "historical_draft_calibration_only"):
                raise ValueError("Frozen draft identity differs")
    prep.read(BASE / CHILD_PATH, CHILD_SHA256)
    grader_path = "replication-final-code-grade-a-v1/grade_a.py"
    raw = prep.read(BASE / grader_path, prep.PINS[grader_path])
    spec = importlib.util.spec_from_file_location("_granite_pinned_grade_a", BASE / grader_path)
    grader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = grader
    exec(compile(raw, str(BASE / grader_path), "exec"), grader.__dict__)
    roster = prep.loads(prep.read(BASE / (prep.X + "roster.json"), prep.PINS[prep.X + "roster.json"]))
    public = [prep.loads(line) for line in prep.read(BASE / (prep.X + "public_problems.jsonl"), prep.PINS[prep.X + "public_problems.jsonl"]).splitlines()]
    public_pins = {**{path: prep.PINS[path] for path in (grader_path, "replication-final-code-grade-a-v1/private_suites.py", "src/exp02/sandbox.py")}, CHILD_PATH: CHILD_SHA256}
    with grader._isolated():
        sandbox = grader._load_source("sandbox", BASE / "src/exp02/sandbox.py", prep.PINS["src/exp02/sandbox.py"])
        private = grader._load_source("private", BASE / "replication-final-code-grade-a-v1/private_suites.py", prep.PINS["replication-final-code-grade-a-v1/private_suites.py"])
        preflight = grader._preflight(sandbox)
        attempt = {"schema": "granite-calibration-history-grade-attempt-v1", "selection_sha256": prep.sha(selection_raw),
                   "prepare_sha256": prep.sha(prep.read(HERE / "prepare.py")), "grader_sha256": prep.sha(prep.read(HERE / "grade_history.py")),
                   "public_source_sha256": public_pins, "private_source_sha256": PRIVATE_SHA256,
                   "policy": POLICY, "preflight": preflight,
                   "candidates": [{"problem_id": pid, "b_id": c["b_id"], "code_sha256": prep.sha(c["alternative_code"])} for pid, c in chosen.items()]}
        prep.create(HERE / "input/grade-history-attempt.json", prep.pretty(attempt))
        jobs = []
        with ThreadPoolExecutor(max_workers=POLICY["workers"]) as executor:
            # Exhaust the original full-roster iterator to authenticate its source.
            # Only the five selected draft programs are submitted to the sandbox.
            for pid, func_name, hidden in private.iter_suites(BASE / "data/problems-v2/problems.jsonl", roster, public, expected_sha256=PRIVATE_SHA256):
                if pid not in chosen:
                    continue
                c = chosen[pid]
                if func_name != c["problem"]["func_name"] or len(hidden) != c["n_hidden"]:
                    raise ValueError("Private aggregate denominator differs")
                tests = tuple(sandbox.TestCase(**case) for case in hidden)
                jobs.append((pid, executor.submit(sandbox.run, c["alternative_code"], tests, func_name,
                                                 per_test_timeout_s=6.0, memory_mb=1024)))
            rows = {}
            for pid, future in jobs:
                row = {"problem_id": pid, "b_id": chosen[pid]["b_id"], "code_sha256": prep.sha(chosen[pid]["alternative_code"]),
                       "n_hidden": chosen[pid]["n_hidden"]}
                grader._apply_result(row, future.result())
                rows[pid] = row
    if set(rows) != set(chosen):
        raise ValueError("Incomplete historical draft grade coverage")
    for path, digest in public_pins.items():
        prep.read(BASE / path, digest)
    result = {"schema": "granite-calibration-history-grade-v1", "status": "complete", "selection_sha256": prep.sha(selection_raw),
              "attempt_sha256": prep.sha(prep.read(HERE / "input/grade-history-attempt.json")), "private_source_sha256": PRIVATE_SHA256,
              "public_source_sha256": public_pins, "policy": POLICY, "grades": rows}
    prep.create(HERE / "input/grade-history.json", prep.pretty(result))
    print(json.dumps({"status": "complete", "n_programs": len(rows), "n_hidden": sum(r["n_hidden"] for r in rows.values()),
                      "result_sha256": prep.sha(prep.pretty(result)), "sandbox": POLICY["sandbox"], "model_inference": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        # Do not print exception contexts from code or the private-suite reader.
        print("Historical draft grading refused; inspect only public pins and retained attempt.", file=sys.stderr)
        raise SystemExit(1) from None
