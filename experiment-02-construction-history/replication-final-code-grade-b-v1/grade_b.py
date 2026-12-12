"""Offline, create-only private B grading and deterministic panel certification."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import uuid

sys.dont_write_bytecode = True
_HERE = Path(__file__).resolve().parent
_BASE = _HERE.parent
_A_DIR = _BASE / "replication-final-code-grade-a-v1"
_PRIVATE = _BASE / "data/problems-v2/problems.jsonl"
_A_SHA = "3138ee1704d475551820eff83f5d9d38eb3dd0f5c9f8555b0e92b5f0efe08719"
_SUITES_SHA = "40b58442c4961119068684443896ecd31c8942603581b11c0cd70e0f32eaae80"
_PRIVATE_SHA = "10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20"
_IMPLEMENTATIONS = ("grade_b.py", "intake.py", "selection.py")
_OUTPUTS = ("attempt.json", "ledger.jsonl", "failure.json", "panel.json", "result.json", "result-receipt.json")
_CASE_STATUSES = ("pass", "fail", "timeout", "error")
_ROW_FIELDS = {"problem_id", "sample_index", "b_id", "source_model", "code_sha256", "status",
               "canonical_sample_index", "n_pass", "n_hidden", "status_counts"}
_N_ROSTER, _N_ELIGIBLE = 59, 35
_POLICY = {"per_test_timeout_s": 6.0, "memory_mb": 1024, "workers": 8,
           "sandbox": "exp02-bwrap-lcb-v1", "fallback": False, "retry": False,
           "source_allocation": {"qwen": [0, 14], "ministral": [15, 29]},
           "private_suite": "original authenticated unique v2 suites; same denominator as A",
           "deduplication": "canonical A copies removed; earliest B sample index owns duplicates",
           "scoring_authorized": False, "later_actions_authorized": False}
_A_HELPERS = None


class Refusal(ValueError):
    """A deliberately payload-free integrity or operational refusal."""


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise Refusal("Symlink paths are forbidden")
    return path


def _open(path):
    fd = os.open(_safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Refusal("A regular file is required")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _read(path):
    with _open(path) as handle:
        return handle.read()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with _open(path) as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise Refusal("A controller-held lowercase SHA256 digest is required")
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Refusal("Duplicate JSON keys are forbidden")
        result[key] = value
    return result


def _loads(raw):
    return json.loads(raw, object_pairs_hook=_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(Refusal("Nonfinite JSON is forbidden")))


def _json(path):
    return _loads(_read(path))


def _bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _create(path, value):
    path = _safe(path)
    raw = _bytes(value)
    fd, name = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(name, path, follow_symlinks=False)
        _sync(path.parent)
    finally:
        os.unlink(name)
    return _sha(raw)


_SELF_SHA = _file_sha(__file__)


def _load_source(label, path, expected):
    source = _read(path)
    if _sha(source) != _digest(expected):
        raise Refusal("Pinned source changed before import")
    name = "_replication_grade_b_v1_" + label + "_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def _helpers():
    global _A_HELPERS
    if _file_sha(_A_DIR / "grade_a.py") != _A_SHA:
        raise Refusal("Pinned A grader changed")
    if _A_HELPERS is None:
        _A_HELPERS = _load_source("grade_a", _A_DIR / "grade_a.py", _A_SHA)
    return _A_HELPERS


def _sources():
    hashes = {name: _file_sha(_HERE / name) for name in _IMPLEMENTATIONS}
    if hashes["grade_b.py"] != _SELF_SHA:
        raise Refusal("The executing B grader source changed")
    return hashes


def _unspent(*, preparing=False):
    names = ("inputs.json", *_OUTPUTS) if preparing else _OUTPUTS
    if any(os.path.lexists(_HERE / name) for name in names):
        raise Refusal("Create-only stage or unique attempt already spent; never resume or retry")


def _validate_data(data):
    if not isinstance(data, dict) or set(data) != {"provenance", "roster", "public", "incumbents", "rows", "codes"}:
        raise Refusal("Intake contract disagrees")
    roster, public, incumbents, rows, codes = (data[key] for key in ("roster", "public", "incumbents", "rows", "codes"))
    if (not isinstance(roster, list) or not isinstance(public, list) or len(roster) != _N_ROSTER
            or len(public) != _N_ROSTER or not isinstance(incumbents, dict) or len(incumbents) != _N_ELIGIBLE
            or not isinstance(rows, list) or len(rows) != 30 * _N_ELIGIBLE or not isinstance(codes, dict)):
        raise Refusal("Frozen population or complete B allocation disagrees")
    ids = [member["id"] for member in roster]
    if (any(not isinstance(pid, str) or not pid for pid in ids) or ids != sorted(set(ids))
            or [problem["id"] for problem in public] != ids
            or any(not isinstance(problem["func_name"], str) or not problem["func_name"] for problem in public)
            or list(incumbents) != [pid for pid in ids if pid in incumbents]):
        raise Refusal("Original roster, metadata or eligible order disagrees")
    expected_codes = set()
    offset = 0
    for pid, incumbent in incumbents.items():
        if (not isinstance(incumbent, dict) or set(incumbent) != {"code_sha256", "n_pass", "n_hidden"}
                or type(incumbent["n_pass"]) is not int or type(incumbent["n_hidden"]) is not int
                or not 0 < incumbent["n_pass"] < incumbent["n_hidden"]):
            raise Refusal("B eligibility must match every original strict partial")
        _digest(incumbent["code_sha256"])
        seen = {}
        for index in range(30):
            row = rows[offset]
            offset += 1
            if (not isinstance(row, dict) or set(row) != _ROW_FIELDS or row["problem_id"] != pid
                    or type(row["sample_index"]) is not int or row["sample_index"] != index
                    or row["b_id"] != f"s{index:02d}" or row["source_model"] != ("qwen" if index < 15 else "ministral")
                    or type(row["n_hidden"]) is not int or row["n_hidden"] != incumbent["n_hidden"]
                    or row["status_counts"] is not None):
                raise Refusal("Per-start B manifest identity or order disagrees")
            digest = row["code_sha256"]
            canonical, n_pass = None, None
            if digest is None:
                status = "unparseable"
            else:
                _digest(digest)
                if digest == incumbent["code_sha256"]:
                    status, n_pass = "incumbent_copy", incumbent["n_pass"]
                elif digest in seen:
                    status, canonical = "duplicate", seen[digest]
                else:
                    status, canonical = "graded", index
                    seen[digest] = index
                    key = (pid, index)
                    code = codes.get(key)
                    if not isinstance(code, str) or not code or _sha(code.encode("utf-8")) != digest:
                        raise Refusal("Canonical B code hash disagrees")
                    expected_codes.add(key)
            if (row["status"] != status or row["canonical_sample_index"] != canonical
                    or canonical is not None and type(row["canonical_sample_index"]) is not int
                    or row["n_pass"] != n_pass or n_pass is not None and type(row["n_pass"]) is not int):
                raise Refusal("Canonical B deduplication or inherited A counts disagree")
    if set(codes) != expected_codes:
        raise Refusal("Usable distinct B code coverage disagrees")


def _freeze(data, sources):
    return {"schema": "replication-final-code-grade-b-inputs-v1", "action": "prepare-grade-b",
            "sources_sha256": sources, "pinned_helpers_sha256": {"grade_a.py": _A_SHA, "private_suites.py": _SUITES_SHA},
            "private_source_sha256": _PRIVATE_SHA, "policy": _POLICY, "provenance": data["provenance"],
            "roster_sha256": _sha(_bytes(data["roster"])), "public_sha256": _sha(_bytes(data["public"])),
            "eligible_problem_ids": list(data["incumbents"]), "incumbents": data["incumbents"], "candidates": data["rows"]}


def _intake(sources, *, verify_upstream):
    data = _load_source("intake", _HERE / "intake.py", sources["intake.py"]).load_inputs(verify_upstream=verify_upstream)
    _validate_data(data)
    if _file_sha(_A_DIR / "private_suites.py") != _SUITES_SHA or _file_sha(_PRIVATE) != _PRIVATE_SHA:
        raise Refusal("Original private suite source or iterator changed")
    return data


def prepare():
    _unspent(preparing=True)
    sources = _sources()
    _helpers()
    data = _intake(sources, verify_upstream=True)
    inputs = _freeze(data, sources)
    if (sources != _sources() or inputs != _freeze(_intake(sources, verify_upstream=False), sources)
            or sources != _sources()):
        raise Refusal("Authenticated inputs changed during upstream verification")
    digest = _create(_HERE / "inputs.json", inputs)
    return {"action": "prepare", "status": "prepared", "stage_sha256": digest,
            "n_roster": _N_ROSTER, "n_eligible": _N_ELIGIBLE, "n_starts": len(data["rows"]),
            "n_unique_jobs": len(data["codes"]), "real_grading_performed": False}


def _inputs(expected):
    raw = _read(_HERE / "inputs.json")
    if _sha(raw) != _digest(expected):
        raise Refusal("Inputs differ from the controller-held stage digest")
    inputs = _loads(raw)
    sources = _sources()
    if inputs.get("sources_sha256") != sources:
        raise Refusal("Frozen B implementation changed")
    _helpers()
    data = _intake(sources, verify_upstream=False)
    if inputs != _freeze(data, sources) or sources != _sources():
        raise Refusal("Frozen B input closure, provenance or manifest changed")
    return inputs, data


def _progress(stats, total):
    print(json.dumps({"action": "grade-b-progress", "n_unique_jobs": total, **stats}, sort_keys=True),
          file=sys.stderr, flush=True)


def _jobs(data, private, sandbox):
    public = {problem["id"]: problem for problem in data["public"]}
    by_pid = {pid: [] for pid in data["incumbents"]}
    for row in data["rows"]:
        if row["status"] == "graded":
            by_pid[row["problem_id"]].append(row)
    seen = set()
    # The pinned iterator requires the COMPLETE original 59, not the 35 B targets.
    for pid, func_name, hidden in private.iter_suites(
            _PRIVATE, data["roster"], data["public"], expected_sha256=_PRIVATE_SHA):
        if (pid not in public or pid in seen or func_name != public[pid]["func_name"]
                or not isinstance(hidden, list) or not hidden):
            raise Refusal("Original private suite identity or coverage disagrees")
        seen.add(pid)
        if pid not in data["incumbents"]:
            continue
        if len(hidden) != data["incumbents"][pid]["n_hidden"]:
            raise Refusal("B private suite denominator differs from A")
        tests = tuple(sandbox.TestCase(**case) for case in hidden) if by_pid[pid] else ()
        for row in by_pid[pid]:
            yield row, data["codes"][(pid, row["sample_index"])], tests, func_name
    # Exhaustion also authenticates all trailing source rows and source bytes.
    if seen != set(public):
        raise Refusal("Incomplete original private suite coverage")


def _execute(data, private, sandbox, helpers, handle, ledger, stats):
    pending = {}
    total = len(data["codes"])

    def drain():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        failed = False
        for future in done:
            row = dict(pending.pop(future))
            try:
                helpers._apply_result(row, future.result())
                del row["grade_status"]
                row["execution_status"] = "complete"
                stats["n_completed"] += 1
                for status, count in row["status_counts"].items():
                    stats["status_counts"][status] += count
            except BaseException:
                row["n_pass"], row["status_counts"] = None, None
                row.pop("grade_status", None)
                row["execution_status"] = "operational_failure"
                stats["n_failed"] += 1
                failed = True
            helpers._append(handle, row)
            ledger.append(row)
        _progress(stats, total)
        if failed:
            raise Refusal("Operational sandbox failure; attempt consumed without certification")

    # A sliding window, not eight-job barriers: a slow candidate does not idle seven workers.
    with ThreadPoolExecutor(max_workers=_POLICY["workers"], thread_name_prefix="grade-b") as executor:
        try:
            for row, code, tests, func_name in _jobs(data, private, sandbox):
                while len(pending) >= _POLICY["workers"]:
                    drain()
                future = executor.submit(sandbox.run, code, tests, func_name,
                                         per_test_timeout_s=6.0, memory_mb=1024)
                pending[future] = row
                stats["n_started"] += 1
            while pending:
                drain()
        except BaseException:
            # Every already-submitted unique identity is settled once, never retried.
            # A private exception is never serialized, formatted or treated as a zero.
            while pending:
                try:
                    drain()
                except Refusal:
                    pass
            raise Refusal("Operational grading failure; permanent attempt preserved") from None


def _validate_ledger(row, candidate):
    if (not isinstance(row, dict) or set(row) != _ROW_FIELDS | {"execution_status"}
            or row["execution_status"] != "complete"
            or any(row[name] != candidate[name] for name in _ROW_FIELDS - {"n_pass", "status_counts"})
            or type(row["sample_index"]) is not int or type(row["canonical_sample_index"]) is not int
            or type(row["n_hidden"]) is not int or type(row["n_pass"]) is not int
            or not 0 <= row["n_pass"] <= row["n_hidden"]
            or not isinstance(row["status_counts"], dict) or set(row["status_counts"]) != set(_CASE_STATUSES)
            or any(type(count) is not int or count < 0 for count in row["status_counts"].values())
            or row["n_pass"] != row["status_counts"]["pass"]
            or sum(row["status_counts"].values()) != row["n_hidden"]):
        raise Refusal("Ledger identity, execution status or aggregate accounting disagrees")


def _rehydrate(data, ledger):
    expected = {(row["problem_id"], row["sample_index"]): row for row in data["rows"] if row["status"] == "graded"}
    completed = {}
    for entry in ledger:
        if (not isinstance(entry, dict) or not isinstance(entry.get("problem_id"), str)
                or type(entry.get("sample_index")) is not int):
            raise Refusal("Malformed aggregate ledger identity")
        key = (entry.get("problem_id"), entry.get("sample_index"))
        if key not in expected or key in completed:
            raise Refusal("Foreign or duplicate unique-job ledger identity")
        _validate_ledger(entry, expected[key])
        completed[key] = entry
    if set(completed) != set(expected):
        raise Refusal("Complete certification requires every unique B execution")
    rows = []
    for candidate in data["rows"]:
        row = dict(candidate)
        key = (row["problem_id"], row["canonical_sample_index"])
        if row["status"] == "graded":
            row.update(n_pass=completed[key]["n_pass"], status_counts=completed[key]["status_counts"])
        elif row["status"] == "duplicate":
            row["n_pass"] = completed[key]["n_pass"]
        rows.append(row)
    return rows


def _result(inputs, expected, data, rows):
    selection = _load_source("selection", _HERE / "selection.py", inputs["sources_sha256"]["selection.py"]).summarize(
        data["incumbents"], rows)
    return {"schema": "replication-final-code-grade-b-result-v1", "action": "grade-b", "status": "complete",
            "stage_sha256": expected, "binding": inputs["provenance"]["binding"],
            "attempt_sha256": _file_sha(_HERE / "attempt.json"), "ledger_sha256": _file_sha(_HERE / "ledger.jsonl"),
            "provenance": inputs["provenance"], "sources_sha256": inputs["sources_sha256"],
            "n_roster": _N_ROSTER, "eligible_problem_ids": inputs["eligible_problem_ids"],
            "grades": rows, "selection": selection, "downstream_authorized": False}


def _panel(result):
    selection = result["selection"]
    pairs = sorted(selection["selected_pairs"], key=lambda row: (row["problem_id"], row["b_id"]))
    return {"schema": "replication-final-code-grade-b-panel-v1", "status": "complete",
            "stage_sha256": result["stage_sha256"], "binding": result["binding"],
            "Q": len(selection["bracketed_problem_ids"]), "n_pairs": len(pairs),
            "bracketed_problem_ids": selection["bracketed_problem_ids"], "pairs": pairs,
            "scoring": selection["scoring"], "downstream_authorized": False}


def _receipt(expected, result_sha, panel_sha):
    return {"schema": "replication-final-code-grade-b-receipt-v1", "status": "complete",
            "stage_sha256": expected, "result_sha256": result_sha, "panel_sha256": panel_sha,
            "attempt_sha256": _file_sha(_HERE / "attempt.json"), "ledger_sha256": _file_sha(_HERE / "ledger.jsonl")}


def grade(*, expected_stage_sha256):
    _unspent()
    inputs, data = _inputs(expected_stage_sha256)
    _unspent()
    helpers = _helpers()
    stats = {"n_started": 0, "n_completed": 0, "n_failed": 0,
             "status_counts": {status: 0 for status in _CASE_STATUSES}}
    ledger = []
    hashes = inputs["provenance"]["a_snapshot"]["upstream_implementation_sha256"]
    with helpers._isolated():
        sandbox = _load_source("sandbox", _BASE / "src/exp02/sandbox.py", hashes["src/exp02/sandbox.py"])
        private = _load_source("private", _A_DIR / "private_suites.py", _SUITES_SHA)
        preflight = helpers._preflight(sandbox)
        # This atomic, fsynced reservation is AFTER synthetic acceptance and BEFORE real jobs.
        _create(_HERE / "attempt.json", {"schema": "replication-final-code-grade-b-attempt-v1", "status": "started",
                "stage_sha256": expected_stage_sha256, "sources_sha256": inputs["sources_sha256"],
                "binding": inputs["provenance"]["binding"], "started_at": datetime.now(timezone.utc).isoformat(),
                "preflight": preflight})
        try:
            fd = os.open(_safe(_HERE / "ledger.jsonl"),
                         os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as handle:
                _sync(_HERE)
                _execute(data, private, sandbox, helpers, handle, ledger, stats)
            rows = _rehydrate(data, ledger)
            # No late source, export, implementation or frozen-input change can be certified.
            _inputs(expected_stage_sha256)
            result = _result(inputs, expected_stage_sha256, data, rows)
            panel_sha = _create(_HERE / "panel.json", _panel(result))
            result_sha = _create(_HERE / "result.json", result)
            _create(_HERE / "result-receipt.json", _receipt(expected_stage_sha256, result_sha, panel_sha))
        except BaseException:
            _create(_HERE / "failure.json", {"schema": "replication-final-code-grade-b-failure-v1",
                    "status": "operational_failure", "stage_sha256": expected_stage_sha256,
                    "attempt_consumed": True, "certified": False, "n_unique_jobs": len(data["codes"]),
                    **stats, "n_unfinished": len(data["codes"]) - stats["n_completed"],
                    "selection": "unmeasured", "later_actions_authorized": False})
            raise Refusal("Operational grading failure; attempt preserved without certification") from None
    return {"action": "grade", "status": "complete", "stage_sha256": expected_stage_sha256,
            "result_sha256": result_sha, "panel_sha256": panel_sha,
            "Q": len(result["selection"]["bracketed_problem_ids"]),
            "n_pairs": len(result["selection"]["selected_pairs"]), "scoring": result["selection"]["scoring"]}


def _validate_attempt(attempt, inputs, expected):
    if (not isinstance(attempt, dict)
            or set(attempt) != {"schema", "status", "stage_sha256", "sources_sha256", "binding", "started_at", "preflight"}
            or attempt["schema"] != "replication-final-code-grade-b-attempt-v1" or attempt["status"] != "started"
            or attempt["stage_sha256"] != expected or attempt["sources_sha256"] != inputs["sources_sha256"]
            or attempt["binding"] != inputs["provenance"]["binding"]
            or not isinstance(attempt["preflight"], dict)
            or any(type(attempt["preflight"].get(key)) is not int or attempt["preflight"][key] != 1
                   for key in ("pass", "fail", "timeout"))
            or attempt["preflight"].get("sandbox", {}).get("version") != _POLICY["sandbox"]
            or attempt["preflight"]["sandbox"].get("namespaces") != "--unshare-all"
            or attempt["preflight"]["sandbox"].get("python_flags") != ["-I", "-S"]
            or datetime.fromisoformat(attempt["started_at"]).tzinfo is None):
        raise Refusal("Permanent attempt or synthetic isolation preflight disagrees")


def verify(*, expected_stage_sha256, expected_result_sha256=None):
    inputs, data = _inputs(expected_stage_sha256)
    if os.path.lexists(_HERE / "failure.json"):
        raise Refusal("An incomplete or failed attempt cannot be certified")
    if any(not os.path.lexists(_HERE / name) for name in
           ("attempt.json", "ledger.jsonl", "result.json", "panel.json", "result-receipt.json")):
        raise Refusal("Complete verification requires the original attempt, ledger, result, panel and receipt")
    _validate_attempt(_json(_HERE / "attempt.json"), inputs, expected_stage_sha256)
    ledger = []
    with _open(_HERE / "ledger.jsonl") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                raise Refusal("Torn aggregate ledger")
            ledger.append(_loads(line))
    result = _result(inputs, expected_stage_sha256, data, _rehydrate(data, ledger))
    raw_result, raw_panel = _read(_HERE / "result.json"), _read(_HERE / "panel.json")
    if raw_result != _bytes(result) or raw_panel != _bytes(_panel(result)):
        raise Refusal("Canonical result, selection, panel or aggregate counts disagree")
    result_sha, panel_sha = _sha(raw_result), _sha(raw_panel)
    if expected_result_sha256 is not None and result_sha != _digest(expected_result_sha256):
        raise Refusal("Result differs from the controller-held digest")
    if _read(_HERE / "result-receipt.json") != _bytes(_receipt(expected_stage_sha256, result_sha, panel_sha)):
        raise Refusal("Stable result receipt or original ledger/attempt checksum changed")
    return {"action": "verify", "status": "complete", "stage_sha256": expected_stage_sha256,
            "result_sha256": result_sha, "panel_sha256": panel_sha,
            "Q": len(result["selection"]["bracketed_problem_ids"]),
            "n_pairs": len(result["selection"]["selected_pairs"]), "scoring": result["selection"]["scoring"],
            "candidate_execution_performed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--grade", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--expect-stage-sha256")
    parser.add_argument("--expect-result-sha256")
    args = parser.parse_args(argv)
    if not args.prepare and args.expect_stage_sha256 is None:
        parser.error("--grade and --verify require --expect-stage-sha256")
    if args.prepare and args.expect_stage_sha256 is not None:
        parser.error("--prepare does not accept --expect-stage-sha256")
    if args.expect_result_sha256 is not None and not args.verify:
        parser.error("--expect-result-sha256 is only valid with --verify")
    try:
        if args.prepare:
            answer = prepare()
        elif args.grade:
            answer = grade(expected_stage_sha256=args.expect_stage_sha256)
        else:
            answer = verify(expected_stage_sha256=args.expect_stage_sha256,
                            expected_result_sha256=args.expect_result_sha256)
    except (Exception, KeyboardInterrupt):
        # Exception strings/tracebacks may carry private cases, outputs or code.
        answer = {"status": "refused", "reason": "integrity_or_operational_failure", "certified": False}
        print(json.dumps(answer, sort_keys=True))
        return 2
    print(json.dumps(answer, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
