"""Synthetic-only source authentication, projection, alignment, and privacy tests."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import traceback

import pytest


_SPEC = importlib.util.spec_from_file_location(
    "grade_a_private_suites_under_test", Path(__file__).with_name("private_suites.py"),
)
suites = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(suites)


def _row(pid="p1", *, selected=True):
    return {
        "dataset_version": "lcb-unique-v2", "id": pid,
        "title": f"Synthetic {pid}", "release_date": "2025-01-01",
        "difficulty": "hard" if selected else "medium",
        "statement": f"Public statement {pid}",
        "starter_code": "class Solution:\n    def solve(self, value):\n        pass\n",
        "func_name": "solve",
        "visible_tests": [{"input": "1", "output": "2"}],
        "hidden_tests": [{"input": "8", "output": "9"}, {"input": "3", "output": "4"}],
        "test_deduplication": [{"private_index": 4, "reason": "duplicate_hidden_pair", "first_private_index": 1}],
        "lcb_file": "test.jsonl", "split": "pilot_pool",
    }


def _public(rows):
    roster = [{key: row[key] for key in suites._ROSTER_FIELDS} for row in rows]
    public = [{key: row[key] for key in suites._PUBLIC_FIELDS} for row in rows]
    return copy.deepcopy(roster), copy.deepcopy(public)


def _bytes(rows):
    return b"".join(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n" for row in rows)


def _put(tmp_path, content):
    path = tmp_path / "problems.jsonl"
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def _read(path, digest, roster, public):
    return list(suites.iter_suites(path, roster, public, expected_sha256=digest))


def test_selection_never_decodes_other_rows_or_private_derivation_metadata(tmp_path, monkeypatch):
    first, second = _row("p1"), _row("p2")
    ignored = _row("not-selected", selected=False)
    ignored["hidden_tests"] = {
        "id": "p1", "nested": ["PRIVATE_UNSELECTED", {"id": "p2", "input": 'nested \\"id\\": \\"p1\\"'}],
    }
    first["test_deduplication"] = {"private": "PRIVATE_DERIVATION_METADATA"}
    # Put the actual ID last so a nested key/string cannot select this row.
    ignored["id"] = ignored.pop("id")
    path, digest = _put(tmp_path, _bytes([second, ignored, first]))
    roster, public = _public([first, second])
    decode = suites._decode
    decoded = []

    def selected_only(value):
        assert b"PRIVATE_UNSELECTED" not in value
        assert b"PRIVATE_DERIVATION_METADATA" not in value
        decoded.append(value)
        return decode(value)

    monkeypatch.setattr(suites, "_decode", selected_only)
    result = _read(path, digest, roster, public)
    assert [pid for pid, _, _ in result] == ["p2", "p1"]
    assert result[0] == ("p2", "solve", second["hidden_tests"])
    assert result[1] == ("p1", "solve", first["hidden_tests"])
    assert any(value.startswith(b"[") for value in decoded)


def test_file_authentication_precedes_all_value_decoding(tmp_path, monkeypatch):
    row = _row()
    roster, public = _public([row])
    path, _ = _put(tmp_path, _bytes([row]))
    decoded = []

    def forbidden(value):
        decoded.append(value)
        raise AssertionError("No value decoding before authentication")

    monkeypatch.setattr(suites, "_decode", forbidden)
    with pytest.raises(suites.SuiteSourceError):
        _read(path, "0" * 64, roster, public)
    assert decoded == []


def test_source_uses_one_regular_file_descriptor(tmp_path, monkeypatch):
    row = _row()
    roster, public = _public([row])
    path, digest = _put(tmp_path, _bytes([row]))
    original = os.open
    regular = []

    def tracked(*args, **kwargs):
        fd = original(*args, **kwargs)
        if stat.S_ISREG(os.fstat(fd).st_mode):
            regular.append(fd)
        return fd

    monkeypatch.setattr(suites.os, "open", tracked)
    assert _read(path, digest, roster, public) == [("p1", "solve", row["hidden_tests"])]
    assert len(regular) == 1


@pytest.mark.parametrize("change", ["reordered_public", "duplicate", "missing_public", "extra_public", "wrong_title", "extra_roster_field", "wrong_membership"])
def test_roster_public_inputs_must_align_exactly(tmp_path, change):
    rows = [_row("p1"), _row("p2")]
    roster, public = _public(rows)
    path, digest = _put(tmp_path, _bytes(rows))
    if change == "reordered_public":
        public.reverse()
    elif change == "duplicate":
        roster[1] = copy.deepcopy(roster[0])
        public[1] = copy.deepcopy(public[0])
    elif change == "missing_public":
        public.pop()
    elif change == "extra_public":
        public[0]["hidden_tests"] = []
    elif change == "wrong_title":
        roster[0]["title"] = "Wrong public identity"
    elif change == "extra_roster_field":
        roster[0]["grade"] = "not authorized"
    else:
        roster[0]["split"] = "dev"
    with pytest.raises(suites.SuiteSourceError):
        _read(path, digest, roster, public)


@pytest.mark.parametrize("field,value", [
    ("dataset_version", "other-v2"), ("split", "dev"), ("difficulty", "medium"),
    ("lcb_file", "test2.jsonl"), ("title", "Wrong identity"),
    ("statement", "Different statement"), ("starter_code", "Different signature"),
    ("func_name", "another_method"), ("visible_tests", [{"input": "1.0", "output": "2"}]),
])
def test_authenticated_selected_metadata_and_public_projection_must_match(tmp_path, field, value):
    row = _row()
    roster, public = _public([row])
    row[field] = value
    path, digest = _put(tmp_path, _bytes([row]))
    with pytest.raises(suites.SuiteSourceError):
        _read(path, digest, roster, public)


@pytest.mark.parametrize("change", ["missing_selected", "unexpected_hard", "missing_field", "extra_field", "empty_suite", "not_list", "extra_pair_field", "nonstr_pair"])
def test_missing_unexpected_and_malformed_selected_suites_fail_closed(tmp_path, change):
    row = _row()
    roster, public = _public([row])
    rows = [row]
    if change == "missing_selected":
        rows = [_row("other", selected=False)]
    elif change == "unexpected_hard":
        rows.append(_row("extra"))
    elif change == "missing_field":
        del row["hidden_tests"]
    elif change == "extra_field":
        row["unexpected_selected_metadata"] = "not allowed"
    elif change == "empty_suite":
        row["hidden_tests"] = []
    elif change == "not_list":
        row["hidden_tests"] = {"input": "3", "output": "4"}
    elif change == "extra_pair_field":
        row["hidden_tests"][0]["testtype"] = "functional"
    else:
        row["hidden_tests"][0]["output"] = 9
    path, digest = _put(tmp_path, _bytes(rows))
    with pytest.raises(suites.SuiteSourceError):
        _read(path, digest, roster, public)


@pytest.mark.parametrize("selected", [True, False])
def test_duplicate_source_ids_invalidate_exhaustion_even_after_yield(tmp_path, selected):
    row = _row()
    extra = row if selected else _row("ignored", selected=False)
    rows = [row, extra] if selected else [row, extra, extra]
    roster, public = _public([row])
    path, digest = _put(tmp_path, _bytes(rows))
    iterator = suites.iter_suites(path, roster, public, expected_sha256=digest)
    assert next(iterator)[0] == "p1"
    with pytest.raises(suites.SuiteSourceError):
        list(iterator)


@pytest.mark.parametrize("change", ["top_level_duplicate", "selected_pair_duplicate", "unterminated", "missing_newline"])
def test_duplicate_fields_and_torn_json_are_rejected(tmp_path, change):
    row = _row()
    roster, public = _public([row])
    content = _bytes([row])
    if change == "top_level_duplicate":
        content = content.replace(b'{"dataset_version"', b'{"id":"p1","dataset_version"', 1)
    elif change == "selected_pair_duplicate":
        content = content.replace(b'"input": "8"', b'"input":"8","input":"7"', 1)
    elif change == "unterminated":
        content = content[:-3] + b"\n"
    else:
        content = content[:-1]
    path, digest = _put(tmp_path, content)
    with pytest.raises(suites.SuiteSourceError):
        _read(path, digest, roster, public)


@pytest.mark.parametrize("change", ["rewrite", "truncate", "replace", "symlink", "parent_symlink"])
def test_source_change_is_detected_through_exhaustion(tmp_path, change):
    folder = tmp_path / "source"
    folder.mkdir()
    row = _row()
    roster, public = _public([row])
    path, digest = _put(folder, _bytes([row]))
    iterator = suites.iter_suites(path, roster, public, expected_sha256=digest)
    assert next(iterator)[0] == "p1"
    if change == "rewrite":
        path.write_bytes(path.read_bytes().replace(b'"input": "8"', b'"input": "7"'))
    elif change == "truncate":
        with path.open("r+b") as handle:
            handle.truncate(1)
    elif change == "replace":
        replacement = folder / "replacement"
        replacement.write_bytes(_bytes([row]))
        replacement.replace(path)
    elif change == "symlink":
        target = folder / "moved"
        path.rename(target)
        path.symlink_to(target)
    else:
        target = tmp_path / "moved-source"
        folder.rename(target)
        folder.symlink_to(target, target_is_directory=True)
    with pytest.raises(suites.SuiteSourceError):
        list(iterator)


def test_second_pass_digest_also_detects_changed_skipped_bytes(tmp_path, monkeypatch):
    row, ignored = _row(), _row("ignored", selected=False)
    ignored["hidden_tests"] = ["PRIVATE_" + "a" * 30000]
    content = _bytes([row, ignored])
    path, digest = _put(tmp_path, content)
    roster, public = _public([row])
    # Simulate metadata checks being insufficient; the consumed-byte digest
    # must independently cover even non-selected private data.
    monkeypatch.setattr(suites, "_check_source", lambda *args: None)
    iterator = suites.iter_suites(path, roster, public, expected_sha256=digest)
    assert next(iterator)[0] == "p1"
    offset = content.rindex(b"a" * 100) + 50
    with path.open("r+b") as handle:
        handle.seek(offset)
        handle.write(b"b")
    with pytest.raises(suites.SuiteSourceError):
        list(iterator)


@pytest.mark.parametrize("kind", ["missing", "symlink", "parent_symlink", "fifo", "directory"])
def test_nonregular_and_symlink_sources_are_rejected_without_blocking(tmp_path, kind):
    row = _row()
    roster, public = _public([row])
    actual = tmp_path / "actual"
    actual.mkdir()
    path, digest = _put(actual, _bytes([row]))
    if kind == "missing":
        path = tmp_path / "missing"
    elif kind == "symlink":
        link = tmp_path / "link"
        link.symlink_to(path)
        path = link
    elif kind == "parent_symlink":
        link = tmp_path / "link"
        link.symlink_to(actual, target_is_directory=True)
        path = link / path.name
    elif kind == "fifo":
        path = tmp_path / "pipe"
        os.mkfifo(path)
    else:
        path = actual
    with pytest.raises(suites.SuiteSourceError):
        _read(path, digest, roster, public)


def test_private_decode_failure_has_no_payload_or_exception_context(tmp_path):
    row = _row()
    roster, public = _public([row])
    content = _bytes([row]).replace(
        b'"hidden_tests": [{"input": "8", "output": "9"}, {"input": "3", "output": "4"}]',
        b'"hidden_tests": [{"input":"PRIVATE_DECODER_PAYLOAD","output":}]',
    )
    path, digest = _put(tmp_path, content)
    with pytest.raises(suites.SuiteSourceError) as caught:
        _read(path, digest, roster, public)
    error = caught.value
    assert error.__context__ is None
    assert error.__cause__ is None
    assert "PRIVATE_DECODER_PAYLOAD" not in str(error)
    assert "PRIVATE_DECODER_PAYLOAD" not in "".join(traceback.format_exception(error))
