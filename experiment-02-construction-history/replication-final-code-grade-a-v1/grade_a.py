"""Create-only, offline A grading of the independently verified 59-hard X export.

Prepare authenticates the unmodified upstream CPU-only verifiers. Grade consumes
one permanent attempt after a synthetic sandbox preflight. Verify reads only
public identities and sanitized aggregate ledgers; it never executes a candidate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pwd
import re
import stat
import subprocess
import sys
import tempfile
import uuid

sys.dont_write_bytecode = True
_HERE = Path(__file__).resolve().parent
_BASE = _HERE.parent
_UPSTREAM = _BASE / "replication-final-code-v1"
_EXPORT = _BASE / "replication-final-code-v1-x-export-20261205T045548Z"
_RUN_ID = "replication-final-code-v1"
_RUN = _EXPORT / "runs" / _RUN_ID
_PRIVATE = _BASE / "data" / "problems-v2" / "problems.jsonl"
_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)
_PINS = {
    "dataset_sha256": "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb",
    "release_sha256": "daea8238da1ac083430af919943915fe2068932d298433fc291510e7fb41e3e9",
    "protocol_sha256": "1643a92a9ec096fcf2790ab9c501cfc5e0ad9a20f18f4e5dfe56a92c1636d528",
    "x_receipt_sha256": "b9e8e12479f55663e323520c20217b25abf4846da165b9d55d8dd9c4c17b7156",
    "private_source_sha256": "10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20",
    "release_implementation_sha256": "3cbf9482dfca915327aebf695565f3d99b2d4e0925b5e6ac4ad355bfc5884587",
}
_CASE_STATUSES = ("pass", "fail", "timeout", "error")
_GRADE_STATUSES = ("full", "strict_partial", "zero", "no_final_code", "parse_error", "operational_failure")
_POLICY = {
    "candidate": "exp02.normalize.normalize(verified_qwen_loop_0.final_code)",
    "private_suite": "pinned already-derived first unique parsed hidden cases excluding public/visible overlap, source order",
    "per_test_timeout_s": 6.0, "memory_mb": 1024, "workers": 8,
    "sandbox": "exp02-bwrap-lcb-v1", "fallback": False,
    "eligibility": "all and only strict_partial: 0 < n_pass < n_hidden",
    "minimum_partial_gate": None, "legacy_minimum_6_applies": False,
    "retry": False, "later_actions_authorized": False,
    "downstream_nominal": {"qwen": "15P", "ministral": "15P", "total": "30P", "Q": "unknown"},
    "prior_grading": "no prior grade determines eligibility; this sole attempt grades the complete frozen 59 in roster order",
}


class Refusal(ValueError):
    """An intentionally data-free checkpoint refusal."""


def _safe(path):
    path = Path(os.path.abspath(path))
    for part in (path, *path.parents):
        if part.is_symlink():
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


def _sha(content):
    return hashlib.sha256(content).hexdigest()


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
    """Publish complete bytes atomically without replacing any existing object."""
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


_LOADED_SOURCE_SHA256 = _file_sha(Path(__file__))


def _binding():
    return {"run_id": _RUN_ID, "dataset_version": "lcb-v2-hard-replication-v1", "split": "replication",
            "dataset_sha256": _PINS["dataset_sha256"], "protocol_sha256": _PINS["protocol_sha256"]}


def _source_hashes():
    hashes = {name: _file_sha(_HERE / name) for name in ("grade_a.py", "private_suites.py")}
    if hashes["grade_a.py"] != _LOADED_SOURCE_SHA256:
        raise Refusal("The executing grader source changed")
    return hashes


def _snapshot():
    """Authenticate all implementation bytes before importing even sandbox helpers."""
    if _file_sha(_UPSTREAM / "freeze.json") != _PINS["release_sha256"]:
        raise Refusal("Upstream release freeze changed")
    freeze = _json(_UPSTREAM / "freeze.json")
    if _file_sha(_RUN / "dataset.json") != _PINS["dataset_sha256"]:
        raise Refusal("Replication dataset changed")
    dataset = _json(_RUN / "dataset.json")
    if (dataset["implementation_sha256"] != freeze["implementation_sha256"]
            or dataset["protocol_sha256"] != _PINS["protocol_sha256"]
            or dataset["source"]["v2_problems_sha256"] != _PINS["private_source_sha256"]):
        raise Refusal("Frozen dataset lineage disagrees")
    implementations = dataset["implementation_sha256"]
    actual = {p.relative_to(_BASE).as_posix() for p in (_BASE / "src" / "exp02").rglob("*.py")}
    if actual != {name for name in implementations if name.startswith("src/exp02/")}:
        raise Refusal("Frozen implementation inventory changed")
    for name, digest in implementations.items():
        if _file_sha(_BASE / name) != _digest(digest):
            raise Refusal("Frozen upstream implementation changed")
    sealed = {}
    for name, entry in freeze["files"].items():
        path = _RUN / Path(name).name if name.startswith("runs/") else _BASE / name
        if _file_sha(path) != entry["sha256"]:
            raise Refusal("Sealed upstream payload changed")
        sealed[name] = entry["sha256"]
    if sealed.get("replication-final-code-v1/release.py") != _PINS["release_implementation_sha256"]:
        raise Refusal("Upstream verifier differs from its independent pin")
    receipt = _json(_RUN / "receipt.json")
    if (_file_sha(_RUN / "receipt.json") != _PINS["x_receipt_sha256"]
            or receipt["binding"] != _binding() or receipt["status"] != "complete"
            or receipt["n_complete"] != 59 or receipt["n_problems"] != 59
            or receipt["problem_ids"] != dataset["problem_ids"]):
        raise Refusal("Frozen X completion receipt disagrees")
    if {p.name for p in _RUN.iterdir()} != set(receipt["artifacts_sha256"]) | {"receipt.json"}:
        raise Refusal("Portable X artifact inventory changed")
    exports = {**receipt["artifacts_sha256"], "receipt.json": _PINS["x_receipt_sha256"]}
    for name, digest in exports.items():
        if _file_sha(_RUN / name) != _digest(digest):
            raise Refusal("Authenticated portable X artifact changed")
    operation = _EXPORT / "ops" / _RUN_ID
    controls = {p.name: _file_sha(p) for p in operation.iterdir()}
    return {"pins": dict(_PINS), "binding": _binding(), "upstream_implementation_sha256": implementations,
            "sealed_upstream_sha256": sealed, "x_export_sha256": exports, "export_controls_sha256": controls}


def _load_source(label, path, expected):
    source = _read(path)
    if _sha(source) != expected:
        raise Refusal("Pinned source changed before import")
    name = "_replication_grade_a_v1_" + label + "_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def _normalizer(snapshot):
    name = "src/exp02/normalize.py"
    return _load_source("normalize", _BASE / name, snapshot["upstream_implementation_sha256"][name]).normalize


def _public_inputs():
    roster = _json(_RUN / "roster.json")
    with _open(_RUN / "public_problems.jsonl") as handle:
        public = [_loads(line) for line in handle]
    ids = [row["id"] for row in roster]
    if (len(ids) != 59 or len(set(ids)) != 59 or [row["id"] for row in public] != ids
            or any(row["difficulty"] != "hard" or row["split"] != "pilot_pool" for row in roster)):
        raise Refusal("The complete frozen hard pilot roster is required")
    transcripts = {}
    with _open(_RUN / "transcripts.jsonl") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                raise Refusal("Torn frozen transcript")
            row = _loads(line)
            pid = row["problem_id"]
            if (pid not in ids or pid in transcripts or row["model"] != "qwen"
                    or type(row["loop_index"]) is not int or row["loop_index"] != 0
                    or row["role"] != "x" or row["key"] != f"qwen|{pid}|0"
                    or row["final_code"] is not None and not isinstance(row["final_code"], str)):
                raise Refusal("Frozen loop-0 transcript identity disagrees")
            transcripts[pid] = row
    if set(transcripts) != set(ids):
        raise Refusal("All 59 frozen transcripts are required")
    return roster, public, transcripts


def _candidates(roster, transcripts, normalize):
    manifest, codes = [], {}
    for item in roster:
        pid = item["id"]
        row = transcripts[pid]
        code, status, digest = row["final_code"], "ready", None
        if code is None:
            status = "no_final_code"
        else:
            try:
                code = normalize(code)
            except SyntaxError:
                status = "parse_error"
            else:
                digest = _sha(code.encode("utf-8"))
                codes[pid] = code
        manifest.append({"problem_id": pid, "transcript_key": row["key"], "code_sha256": digest,
                         "candidate_status": status})
    return manifest, codes


def _environment(directory):
    return {"PATH": "/usr/bin:/bin", "HOME": str(_HOME), "LANG": "C.UTF-8",
            "TMPDIR": str(directory), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}


@contextmanager
def _isolated():
    old_cwd, old_env = Path.cwd(), dict(os.environ)
    # The pinned supervisor writes job material only into this ephemeral root.
    with tempfile.TemporaryDirectory(prefix="exp02-grade-a-", dir="/tmp") as directory:
        old_tempdir = tempfile.tempdir
        try:
            os.chdir(directory)
            os.environ.clear()
            os.environ.update(_environment(directory))
            tempfile.tempdir = directory
            yield Path(directory)
        finally:
            tempfile.tempdir = old_tempdir
            os.environ.clear()
            os.environ.update(old_env)
            os.chdir(old_cwd)


def _upstream_verification():
    commands = [
        [str(_UPSTREAM / "release.py"), "--verify-export", "--root", str(_BASE),
         "--export-root", str(_EXPORT), "--expect-release-sha256", _PINS["release_sha256"],
         "--expect-sha256", _PINS["dataset_sha256"]],
        [str(_UPSTREAM / "checkpoint_x.py"), "--verify-complete", "--root", str(_RUN),
         "--expect-sha256", _PINS["dataset_sha256"]],
    ]
    results = []
    with _isolated() as directory:
        for arguments in commands:
            child = subprocess.run([sys.executable, "-I", *arguments], cwd=directory,
                                   env=_environment(directory), capture_output=True, timeout=120, check=False)
            if child.returncode != 0:
                raise Refusal("Pinned upstream verification refused; no private grading occurred")
            results.append(_loads(child.stdout))
    portable, scientific = results
    if (portable != {"export_verified": True, "receipt_sha256": _PINS["x_receipt_sha256"],
                     "scientific_verification_required": "checkpoint_x.py --verify-complete on this exported run",
                     "paid_execution": False}
            or scientific != {"action": "verify-complete", "status": "complete", "binding": _binding(),
                              "n_problems": 59, "n_complete": 59, "receipt_sha256": _PINS["x_receipt_sha256"],
                              "paid_preflight_performed": False}):
        raise Refusal("Pinned upstream verifier identities disagree")
    return {"portable": portable, "scientific": scientific}


def prepare():
    if any((_HERE / name).exists() or (_HERE / name).is_symlink() for name in
           ("inputs.json", "attempt.json", "ledger.jsonl", "result.json", "result-receipt.json", "failure.json")):
        raise Refusal("Preparation is create-only; existing or partial stages cannot be resumed")
    sources = _source_hashes()
    snapshot = _snapshot()
    verification = _upstream_verification()
    if snapshot != _snapshot() or sources != _source_hashes():
        raise Refusal("Inputs changed during upstream verification")
    roster, _, transcripts = _public_inputs()
    candidates, _ = _candidates(roster, transcripts, _normalizer(snapshot))
    inputs = {"schema": "replication-final-code-grade-a-inputs-v1", "action": "prepare-grade-a",
              "snapshot": snapshot, "grader_sha256": sources, "policy": _POLICY,
              "upstream_verification": verification, "candidates": candidates}
    digest = _create(_HERE / "inputs.json", inputs)
    return {"action": "prepare", "status": "prepared", "stage_sha256": digest,
            "n_problems": 59, "grader_sha256": sources, "real_grading_performed": False}


def _inputs(expected):
    if _file_sha(_HERE / "inputs.json") != _digest(expected):
        raise Refusal("Inputs differ from the controller-held stage digest")
    inputs = _json(_HERE / "inputs.json")
    if (set(inputs) != {"schema", "action", "snapshot", "grader_sha256", "policy", "upstream_verification", "candidates"}
            or inputs["schema"] != "replication-final-code-grade-a-inputs-v1"
            or inputs["action"] != "prepare-grade-a" or inputs["policy"] != _POLICY
            or inputs["snapshot"] != _snapshot() or inputs["grader_sha256"] != _source_hashes()):
        raise Refusal("Frozen grade inputs or implementation changed")
    roster, public, transcripts = _public_inputs()
    candidates, codes = _candidates(roster, transcripts, _normalizer(inputs["snapshot"]))
    if candidates != inputs["candidates"]:
        raise Refusal("Normalized retained candidates differ from the frozen input manifest")
    return inputs, roster, public, codes


def _apply_result(row, result):
    counts = Counter(test.status for test in result.results)
    if (result.status not in {"ok", "syntax_error", "load_error", "no_entrypoint"}
            or set(counts) - set(_CASE_STATUSES) or type(result.n_total) is not int
            or result.n_total != row["n_hidden"] or len(result.results) != result.n_total
            or any(type(test.index) is not int or test.index != index for index, test in enumerate(result.results))
            or type(result.n_pass) is not int or result.n_pass != counts["pass"]
            or result.status != "ok" and counts["error"] != result.n_total):
        raise Refusal("Invalid aggregate sandbox accounting")
    row["status_counts"] = {status: counts[status] for status in _CASE_STATUSES}
    row["n_pass"] = result.n_pass
    row["grade_status"] = _classification(result.n_pass, row["n_hidden"])


def _classification(n_pass, n_hidden):
    return "full" if n_pass == n_hidden else "strict_partial" if 0 < n_pass < n_hidden else "zero"


def _preflight(sandbox):
    result = sandbox.run(
        "class Solution:\n    def solve(self, value):\n        if value == 2:\n            while True:\n                pass\n        return value\n",
        tuple(sandbox.TestCase(input=str(index), output="0") for index in range(3)), "solve",
        per_test_timeout_s=0.5, memory_mb=1024,
    )
    if (result.status != "ok" or result.n_total != 3 or result.n_pass != 1
            or [test.status for test in result.results] != ["pass", "fail", "timeout"]):
        raise Refusal("Synthetic sandbox pass/fail/timeout preflight refused")
    description = sandbox.describe_sandbox()
    if (description["version"] != _POLICY["sandbox"] or description["namespaces"] != "--unshare-all"
            or description["python_flags"] != ["-I", "-S"]):
        raise Refusal("Sandbox isolation identity disagrees")
    return {"pass": 1, "fail": 1, "timeout": 1, "sandbox": description}


def _append(handle, row):
    handle.write(json.dumps(row, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n")
    handle.flush()
    os.fsync(handle.fileno())


def _flush(batch, sandbox, handle, completed):
    if not batch:
        return
    failed = False
    with ThreadPoolExecutor(max_workers=_POLICY["workers"], thread_name_prefix="grade-a") as executor:
        futures = [(row, executor.submit(sandbox.run, code, tests, func_name,
                                        per_test_timeout_s=6.0, memory_mb=1024))
                   for row, code, tests, func_name in batch]
        for row, future in futures:
            try:
                _apply_result(row, future.result())
            except BaseException:
                # Never carry a private exception, candidate output, or test detail into a receipt.
                row["grade_status"] = "operational_failure"
                row["n_pass"] = None
                row["status_counts"] = {status: 0 for status in _CASE_STATUSES}
                failed = True
            _append(handle, row)
            completed.append(row)
    batch.clear()
    if failed:
        raise Refusal("Operational sandbox failure; permanent attempt consumed without certification")


def _summary(rows):
    statuses = Counter(row["grade_status"] for row in rows)
    cases = Counter()
    for row in rows:
        cases.update(row["status_counts"])
    return {"n_problems": len(rows), "n_scored": sum(row["n_pass"] is not None for row in rows),
            "n_hidden": sum(row["n_hidden"] for row in rows), "n_cases_evaluated": sum(cases.values()),
            "grade_status_counts": {status: statuses[status] for status in _GRADE_STATUSES},
            "status_counts": {status: cases[status] for status in _CASE_STATUSES}}


def _result(inputs, expected, rows):
    eligible = [row["problem_id"] for row in rows if row["grade_status"] == "strict_partial"]
    return {"schema": "replication-final-code-grade-a-result-v1", "action": "grade-a", "status": "complete",
            "binding": inputs["snapshot"]["binding"], "input_receipt_sha256": expected,
            "grader_sha256": inputs["grader_sha256"], "upstream_snapshot": inputs["snapshot"],
            "grades": rows, "summary": _summary(rows), "eligible_problem_ids": eligible,
            "downstream": {"P": len(eligible), "Q": None, "qwen_nominal_starts": 15 * len(eligible),
                           "ministral_nominal_starts": 15 * len(eligible), "total_nominal_starts": 30 * len(eligible),
                           "minimum_partial_gate": None, "later_actions_authorized": False}}


def grade(*, expected_stage_sha256):
    inputs, roster, public, codes = _inputs(expected_stage_sha256)
    if any((_HERE / name).exists() or (_HERE / name).is_symlink() for name in
           ("attempt.json", "ledger.jsonl", "result.json", "result-receipt.json", "failure.json")):
        raise Refusal("The unique grading attempt is already spent; never resume or retry")
    hashes = inputs["snapshot"]["upstream_implementation_sha256"]
    completed, batch, seen = [], [], set()
    by_id = {row["problem_id"]: row for row in inputs["candidates"]}
    public_by_id = {row["id"]: row for row in public}
    with _isolated():
        sandbox = _load_source("sandbox", _BASE / "src/exp02/sandbox.py", hashes["src/exp02/sandbox.py"])
        private = _load_source("private", _HERE / "private_suites.py", inputs["grader_sha256"]["private_suites.py"])
        preflight = _preflight(sandbox)
        # Only the winner of this atomic, fsynced gate can reach any real test.
        _create(_HERE / "attempt.json", {"schema": "replication-final-code-grade-a-attempt-v1",
                "status": "started", "stage_sha256": expected_stage_sha256,
                "grader_sha256": inputs["grader_sha256"], "binding": inputs["snapshot"]["binding"],
                "started_at": datetime.now(timezone.utc).isoformat(), "preflight": preflight})
        try:
            fd = os.open(_safe(_HERE / "ledger.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as handle:
                for pid, func_name, hidden in private.iter_suites(
                        _PRIVATE, roster, public, expected_sha256=_PINS["private_source_sha256"]):
                    if (pid not in by_id or pid in seen or func_name != public_by_id[pid]["func_name"]
                            or not isinstance(hidden, list) or not hidden):
                        raise Refusal("Invalid private suite coverage")
                    seen.add(pid)
                    candidate = by_id[pid]
                    row = {name: candidate[name] for name in ("problem_id", "transcript_key", "code_sha256")}
                    row.update(n_hidden=len(hidden), n_pass=None,
                               status_counts={status: 0 for status in _CASE_STATUSES},
                               grade_status=candidate["candidate_status"], binding=inputs["snapshot"]["binding"])
                    if candidate["candidate_status"] != "ready":
                        _append(handle, row)
                        completed.append(row)
                        continue
                    tests = tuple(sandbox.TestCase(**case) for case in hidden)
                    batch.append((row, codes[pid], tests, func_name))
                    if len(batch) == _POLICY["workers"]:
                        _flush(batch, sandbox, handle, completed)
                # Exhaustion authenticates the source, including its trailing rows.
                if seen != set(by_id):
                    raise Refusal("Incomplete private suite coverage")
                _flush(batch, sandbox, handle, completed)
            ordered_by_id = {row["problem_id"]: row for row in completed}
            rows = [ordered_by_id[row["id"]] for row in roster]
            # Recheck public identities and implementations before certifying.
            _inputs(expected_stage_sha256)
            result = _result(inputs, expected_stage_sha256, rows)
            result_sha = _create(_HERE / "result.json", result)
            _create(_HERE / "result-receipt.json", _receipt(expected_stage_sha256, result_sha))
        except BaseException:
            _create(_HERE / "failure.json", {"schema": "replication-final-code-grade-a-failure-v1",
                    "status": "operational_failure", "stage_sha256": expected_stage_sha256,
                    "attempt_consumed": True, "certified": False, "eligible_problem_ids": [],
                    "summary": _summary(completed), "n_unfinished": 59 - len(completed),
                    "later_actions_authorized": False})
            raise Refusal("Operational grading failure; attempt preserved, no certification") from None
    return {"action": "grade", "status": "complete", "stage_sha256": expected_stage_sha256,
            "result_sha256": result_sha, "summary": result["summary"],
            "eligible_problem_ids": result["eligible_problem_ids"], "downstream": result["downstream"]}


def _receipt(expected, result_sha):
    return {"schema": "replication-final-code-grade-a-receipt-v1", "status": "complete",
            "stage_sha256": expected, "result_sha256": result_sha,
            "ledger_sha256": _file_sha(_HERE / "ledger.jsonl"),
            "attempt_sha256": _file_sha(_HERE / "attempt.json")}


def _validate_row(row, candidate, binding):
    fields = {"problem_id", "transcript_key", "code_sha256", "n_hidden", "n_pass", "status_counts", "grade_status", "binding"}
    if (not isinstance(row, dict) or set(row) != fields
            or any(row[name] != candidate[name] for name in ("problem_id", "transcript_key", "code_sha256"))
            or row["binding"] != binding or type(row["n_hidden"]) is not int or row["n_hidden"] <= 0
            or not isinstance(row["status_counts"], dict) or set(row["status_counts"]) != set(_CASE_STATUSES)
            or any(type(count) is not int or count < 0 for count in row["status_counts"].values())):
        raise Refusal("Invalid sanitized aggregate ledger identity")
    counts = row["status_counts"]
    if candidate["candidate_status"] != "ready":
        valid = (row["grade_status"] == candidate["candidate_status"] and row["n_pass"] is None
                 and sum(counts.values()) == 0)
    else:
        valid = (type(row["n_pass"]) is int and 0 <= row["n_pass"] <= row["n_hidden"]
                 and row["n_pass"] == counts["pass"] and sum(counts.values()) == row["n_hidden"]
                 and row["grade_status"] == _classification(row["n_pass"], row["n_hidden"]))
    if not valid:
        raise Refusal("Ledger grade classification disagrees with aggregate counts")


def verify(*, expected_stage_sha256, expected_result_sha256=None):
    inputs, roster, _, _ = _inputs(expected_stage_sha256)
    if (_HERE / "failure.json").exists() or (_HERE / "failure.json").is_symlink():
        raise Refusal("An operationally failed attempt cannot be certified")
    attempt = _json(_HERE / "attempt.json")
    if (set(attempt) != {"schema", "status", "stage_sha256", "grader_sha256", "binding", "started_at", "preflight"}
            or attempt["schema"] != "replication-final-code-grade-a-attempt-v1" or attempt["status"] != "started"
            or attempt["stage_sha256"] != expected_stage_sha256 or attempt["grader_sha256"] != inputs["grader_sha256"]
            or attempt["binding"] != inputs["snapshot"]["binding"]
            or {key: attempt["preflight"].get(key) for key in ("pass", "fail", "timeout")} != {"pass": 1, "fail": 1, "timeout": 1}
            or any(type(attempt["preflight"].get(key)) is not int for key in ("pass", "fail", "timeout"))
            or attempt["preflight"]["sandbox"].get("version") != _POLICY["sandbox"]
            or attempt["preflight"]["sandbox"].get("namespaces") != "--unshare-all"
            or attempt["preflight"]["sandbox"].get("python_flags") != ["-I", "-S"]
            or datetime.fromisoformat(attempt["started_at"]).tzinfo is None):
        raise Refusal("Permanent attempt binding or synthetic preflight disagrees")
    rows = {}
    candidates = {row["problem_id"]: row for row in inputs["candidates"]}
    with _open(_HERE / "ledger.jsonl") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                raise Refusal("Torn aggregate grading ledger")
            row = _loads(line)
            pid = row["problem_id"]
            if pid not in candidates or pid in rows:
                raise Refusal("Foreign or duplicate aggregate grading ledger row")
            _validate_row(row, candidates[pid], inputs["snapshot"]["binding"])
            rows[pid] = row
    if set(rows) != set(candidates):
        raise Refusal("Complete grade verification requires all 59 ledger rows")
    ordered = [rows[item["id"]] for item in roster]
    result = _json(_HERE / "result.json")
    if result != _result(inputs, expected_stage_sha256, ordered):
        raise Refusal("Result order, integrity, classification or eligibility disagrees")
    digest = _file_sha(_HERE / "result.json")
    if expected_result_sha256 is not None and digest != _digest(expected_result_sha256):
        raise Refusal("Result differs from its controller-held digest")
    if _json(_HERE / "result-receipt.json") != _receipt(expected_stage_sha256, digest):
        raise Refusal("Stable result receipt or grading ledger changed")
    return {"action": "verify", "status": "complete", "stage_sha256": expected_stage_sha256,
            "result_sha256": digest, "n_problems": 59, "summary": result["summary"],
            "eligible_problem_ids": result["eligible_problem_ids"], "downstream": result["downstream"],
            "candidate_execution_performed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--grade", action="store_true")
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--expect-stage-sha256")
    parser.add_argument("--expect-result-sha256")
    args = parser.parse_args(argv)
    if not args.prepare and args.expect_stage_sha256 is None:
        parser.error("--grade and --verify require --expect-stage-sha256")
    if ((args.prepare and args.expect_stage_sha256 is not None)
            or (not args.verify and args.expect_result_sha256 is not None)):
        parser.error("Stage/result digest flags do not apply to the selected action")
    try:
        result = (prepare() if args.prepare else grade(expected_stage_sha256=args.expect_stage_sha256) if args.grade
                  else verify(expected_stage_sha256=args.expect_stage_sha256, expected_result_sha256=args.expect_result_sha256))
    except BaseException:
        # No exception formatting: suite/source/submission failures may contain private material.
        print(json.dumps({"status": "refused", "reason": "integrity_or_operational_failure", "certified": False}))
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
