"""Small synthetic checks for private-source authentication and suite isolation."""

import base64
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
import zlib

import pytest

from exp02 import problems


_SCRIPT = Path(__file__).resolve().parents[1] / "private_suites.py"
_SPEC = importlib.util.spec_from_file_location("feasibility_v4_private_suites", _SCRIPT)
private_suites = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(private_suites)
_ERROR = "Private suite validation failed"


def _test(value, output=None):
    return {"input": value, "output": value if output is None else output, "testtype": "functional"}


def _encoded(tests):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode("ascii")


def _row(problem_id):
    return {
        "question_id": problem_id, "question_title": f"Problem {problem_id}",
        "question_content": "Return the list.", "platform": "leetcode", "difficulty": "Hard",
        "contest_date": "2024-01-02T00:00:00", "metadata": json.dumps({"func_name": "solve"}),
        "starter_code": "class Solution:\n    def solve(self, value: list[int]) -> list[int]:\n        pass\n",
        "public_test_cases": json.dumps([_test("[1, 2]")]),
        "private_test_cases": _encoded([
            _test("[1,2]"), _test("[3,4]", "[3, 4]"),
            _test("[3, 4]", "[3,4]"), _test("[5,6]"),
        ]),
    }


def _write(case):
    for name, rows in case.rows.items():
        content = b"".join((json.dumps(row) + "\n").encode() for row in rows)
        (case.raw_dir / name).write_bytes(content)
        case.hashes[name] = hashlib.sha256(content).hexdigest()


def _iterate(case):
    return private_suites.iter_suites(case.raw_dir, case.roster, case.public, case.hashes)


@pytest.fixture
def case(tmp_path):
    rows = {
        "test.jsonl": [_row("b"), {"question_id": "unrelated", "private_test_cases": "not a payload"}],
        "test2.jsonl": [_row("a")],
    }
    by_id = {row["question_id"]: (name, row) for name, group in rows.items() for row in group}
    roster, public = [], []
    for rank, problem_id in enumerate(("a", "b"), 11):
        name, row = by_id[problem_id]
        roster.append({
            "id": problem_id, "title": row["question_title"], "lcb_file": name,
            "release_date": "2024-01-02", "difficulty": "hard", "platform": "leetcode",
            "rank": rank, "selection_seed": rank * 13,
        })
        public.append(problems.public_view({
            "id": problem_id, "title": row["question_title"], "statement": row["question_content"],
            "starter_code": row["starter_code"], "func_name": "solve",
            "visible_tests": json.loads(row["public_test_cases"]),
        }))
    result = SimpleNamespace(raw_dir=tmp_path, rows=rows, roster=roster, public=public, hashes={})
    _write(result)
    # Pins for unneeded release files do not require those files to exist.
    result.hashes["test3.jsonl"] = "0" * 64
    return result


def _record_decodes(monkeypatch):
    decoded = []
    original = problems.decode_private_tests

    def decode(encoded):
        decoded.append(encoded)
        return original(encoded)

    monkeypatch.setattr(problems, "decode_private_tests", decode)
    return decoded


def test_streams_once_with_real_dedupe_and_no_persistence(case, monkeypatch):
    before = {path.name: path.read_bytes() for path in case.raw_dir.iterdir()}
    decoded = _record_decodes(monkeypatch)
    suites = list(_iterate(case))
    assert [problem_id for problem_id, _, _ in suites] == ["b", "a"]
    assert all(func_name == "solve" and tests == [
        {"input": "[3,4]", "output": "[3, 4]"}, {"input": "[5,6]", "output": "[5,6]"},
    ] for _, func_name, tests in suites)
    assert len(decoded) == 2
    assert {path.name: path.read_bytes() for path in case.raw_dir.iterdir()} == before


def test_authenticates_every_needed_file_before_any_private_decode(case, monkeypatch):
    decoded = _record_decodes(monkeypatch)
    case.hashes["test2.jsonl"] = "0" * 64
    with pytest.raises(ValueError, match=f"^{_ERROR}$"):
        list(_iterate(case))
    assert decoded == []


@pytest.mark.parametrize("field", ["statement", "starter_code", "func_name", "visible_tests"])
def test_public_mismatch_fails_before_private_decode(case, monkeypatch, field):
    decoded = _record_decodes(monkeypatch)
    index = next(i for i, problem in enumerate(case.public) if problem.id == "b")
    replacement = ({"input": "[99]", "output": "[99]"},) if field == "visible_tests" else "wrong"
    case.public[index] = replace(case.public[index], **{field: replacement})
    with pytest.raises(ValueError, match=f"^{_ERROR}$"):
        list(_iterate(case))
    assert decoded == []


@pytest.mark.parametrize("failure", ["missing", "duplicate", "foreign", "metadata", "identity"])
def test_rejects_incomplete_or_wrong_selected_source(case, failure):
    if failure == "missing":
        case.rows["test2.jsonl"] = []
    elif failure == "duplicate":
        case.rows["test.jsonl"].append(case.rows["test.jsonl"][0].copy())
    elif failure == "foreign":
        case.rows["test.jsonl"].insert(0, case.rows["test2.jsonl"].pop())
    elif failure == "metadata":
        case.rows["test.jsonl"][0]["metadata"] = json.dumps({"func_name": "another"})
    else:
        case.rows["test.jsonl"][0]["contest_date"] = "2024-01-03T00:00:00"
    _write(case)
    with pytest.raises(ValueError, match=f"^{_ERROR}$"):
        list(_iterate(case))


@pytest.mark.parametrize("failure", ["malformed", "empty", "overlap_only", "nonfunctional", "invalid_json"])
def test_invalid_selected_suites_fail_without_private_diagnostics(case, failure):
    sentinel = "synthetic-private-detail-must-not-escape"
    tests = {
        "empty": [], "overlap_only": [_test("[1,2]")],
        "nonfunctional": [{"input": "[3]", "output": "[3]", "testtype": sentinel}],
        "invalid_json": [_test(sentinel)],
    }
    row = case.rows["test.jsonl"][0]
    row["private_test_cases"] = sentinel if failure == "malformed" else _encoded(tests[failure])
    _write(case)
    with pytest.raises(ValueError) as error:
        list(_iterate(case))
    assert str(error.value) == _ERROR
    assert error.value.__suppress_context__
    assert sentinel not in str(error.value)


@pytest.mark.parametrize("failure", ["duplicate_roster", "missing_public", "foreign_public", "unknown_file"])
def test_rejects_invalid_frozen_identity_inputs(case, failure):
    if failure == "duplicate_roster":
        case.roster.append(case.roster[0].copy())
    elif failure == "missing_public":
        case.public.pop()
    elif failure == "foreign_public":
        case.public[0] = replace(case.public[0], id="foreign")
    else:
        case.roster[0]["lcb_file"] = "../test3.jsonl"
    with pytest.raises(ValueError, match=f"^{_ERROR}$"):
        list(_iterate(case))


def test_rejects_duplicate_selected_json_keys(case):
    path = case.raw_dir / "test.jsonl"
    line = json.dumps(case.rows["test.jsonl"][0])
    content = (line[:-1] + ', "question_id": "b"}\n').encode()
    path.write_bytes(content)
    case.hashes[path.name] = hashlib.sha256(content).hexdigest()
    with pytest.raises(ValueError, match=f"^{_ERROR}$"):
        list(_iterate(case))


@pytest.mark.parametrize("kind", ["symlink", "fifo"])
def test_requires_regular_nonsymlink_sources(case, kind):
    path = case.raw_dir / "test.jsonl"
    path.unlink()
    if kind == "symlink":
        path.symlink_to(case.raw_dir / "test2.jsonl")
    else:
        os.mkfifo(path)
    with pytest.raises(ValueError, match=f"^{_ERROR}$"):
        list(_iterate(case))


def test_detects_source_mutation_before_decoding_next_suite(case, monkeypatch):
    decoded = _record_decodes(monkeypatch)
    iterator = _iterate(case)
    assert next(iterator)[0] == "b"
    with (case.raw_dir / "test2.jsonl").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match=f"^{_ERROR}$"):
        next(iterator)
    assert len(decoded) == 1


def test_ignores_invalid_unrelated_rows_without_private_decode(case, monkeypatch):
    decoded = _record_decodes(monkeypatch)
    path = case.raw_dir / "test.jsonl"
    content = path.read_bytes() + (
        b'{"question_id":"unrelated","unused":NaN,"unused":2,"private_test_cases":"invalid"}\n'
    )
    path.write_bytes(content)
    case.hashes[path.name] = hashlib.sha256(content).hexdigest()
    assert {problem_id for problem_id, _, _ in _iterate(case)} == {"a", "b"}
    assert len(decoded) == 2
