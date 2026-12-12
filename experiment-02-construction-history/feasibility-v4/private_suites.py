"""Authenticate raw sources and stream only the frozen cohort's private suites."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import sys
import zlib

_BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BASE / "src"))

from exp02 import hard_dev
from exp02.problems import PublicProblem, prepare_problem, public_view


_ERROR = "Private suite validation failed"
_SOURCE_FILES = {"test.jsonl", "test2.jsonl"}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(_ERROR)
        result[key] = value
    return result


def _loads(value):
    return json.loads(value, object_pairs_hook=_pairs, parse_constant=hard_dev._reject_constant)


def _raw_row(value):
    invalid = False
    question_ids = ()

    def pairs(items):
        nonlocal invalid, question_ids
        result = {}
        # The root hook runs last; retain every ID to detect masked duplicates.
        question_ids = tuple(value for key, value in items if key == "question_id")
        for key, value in items:
            if key in result:
                invalid = True
            result[key] = value
        return result

    def constant(_):
        nonlocal invalid
        invalid = True

    row = json.loads(value, object_pairs_hook=pairs, parse_constant=constant)
    return row, question_ids, invalid


def _stamp(handle):
    info = os.fstat(handle.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _unchanged(sources):
    if any(_stamp(handle) != stamp for handle, stamp in sources.values()):
        raise ValueError(_ERROR)


def iter_suites(
    raw_dir: Path,
    roster: list[dict],
    public: list[PublicProblem],
    source_hashes: dict[str, str],
):
    """Yield each selected suite once; callers must exhaust before publishing scores.

    Both authentication and traversal use the same regular-file descriptors. No
    private payload is decoded until every required source has passed its pin.
    Suites are not cached or written, and traversal order need not be roster order.
    """
    try:
        selected = {row["id"]: row for row in roster}
        public_by_id = {problem.id: problem for problem in public}
        if (
            not selected or len(selected) != len(roster)
            or len(public_by_id) != len(public) or set(selected) != set(public_by_id)
            or any(not isinstance(problem_id, str) or not problem_id for problem_id in selected)
        ):
            raise ValueError(_ERROR)
        names = sorted({row["lcb_file"] for row in roster})
        if not set(names) <= _SOURCE_FILES or any(
            not isinstance(source_hashes.get(name), str)
            or re.fullmatch(r"[0-9a-f]{64}", source_hashes[name]) is None
            for name in names
        ):
            raise ValueError(_ERROR)

        with ExitStack() as stack:
            sources = {}
            for name in names:
                handle = stack.enter_context(hard_dev._open_regular(raw_dir / name))
                stamp = _stamp(handle)
                if hashlib.file_digest(handle, "sha256").hexdigest() != source_hashes[name]:
                    raise ValueError(_ERROR)
                sources[name] = handle, stamp
                handle.seek(0)
            _unchanged(sources)

            seen = set()
            for name, (handle, _) in sources.items():
                digest = hashlib.sha256()
                for line in handle:
                    digest.update(line)
                    row, question_ids, invalid = _raw_row(line)
                    if not isinstance(row, dict) or not any(
                        isinstance(value, str) and value in selected for value in question_ids
                    ):
                        continue
                    if invalid or len(question_ids) != 1:
                        raise ValueError(_ERROR)
                    problem_id = question_ids[0]
                    expected = selected[problem_id]
                    if problem_id in seen or expected["lcb_file"] != name:
                        raise ValueError(_ERROR)
                    actual = {
                        "id": problem_id, "title": row["question_title"], "lcb_file": name,
                        "release_date": datetime.fromisoformat(row["contest_date"]).date().isoformat(),
                        "difficulty": row["difficulty"].lower(), "platform": row["platform"],
                        "rank": expected["rank"], "selection_seed": expected["selection_seed"],
                    }
                    if actual != expected:
                        raise ValueError(_ERROR)
                    metadata = _loads(row["metadata"])
                    projected = public_view({
                        "id": problem_id, "title": row["question_title"],
                        "statement": row["question_content"], "starter_code": row["starter_code"],
                        "func_name": metadata["func_name"],
                        "visible_tests": _loads(row["public_test_cases"]),
                    })
                    if projected != public_by_id[problem_id]:
                        raise ValueError(_ERROR)
                    _unchanged(sources)
                    prepared, exclusions = prepare_problem(row, name)
                    if prepared is None or exclusions or not prepared["hidden_tests"]:
                        raise ValueError(_ERROR)
                    seen.add(problem_id)
                    func_name = prepared["func_name"]
                    hidden_tests = prepared.pop("hidden_tests")
                    del prepared, exclusions, row, line, projected, metadata
                    _unchanged(sources)
                    yield problem_id, func_name, hidden_tests
                    del hidden_tests
                if digest.hexdigest() != source_hashes[name]:
                    raise ValueError(_ERROR)
            _unchanged(sources)
            if seen != set(selected):
                raise ValueError(_ERROR)
    except (
        OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError,
        RecursionError, pickle.UnpicklingError, EOFError, zlib.error,
    ):
        # Parser/eligibility errors can contain inputs or test diagnostics.
        raise ValueError(_ERROR) from None
