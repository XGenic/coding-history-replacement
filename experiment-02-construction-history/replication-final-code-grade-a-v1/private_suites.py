"""Read authenticated, prederived v2 hidden suites without decoding other rows.

The caller authenticates this module and supplies the controller's trusted v2
file digest, plus the authenticated, ordered public roster and PublicProblem
rows.  It MUST exhaust the iterator successfully before publishing any result.
Only the pinned prederived artifact is supported; no raw private-pickle loader
or independent publication/CLI is provided.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat


_ROSTER_FIELDS = frozenset({"id", "title", "split", "difficulty", "lcb_file"})
_PUBLIC_FIELDS = frozenset({"id", "title", "statement", "starter_code", "func_name", "visible_tests"})
_SOURCE_FIELDS = _ROSTER_FIELDS | _PUBLIC_FIELDS | {
    "dataset_version", "release_date", "hidden_tests", "test_deduplication",
}
_LCB_FILES = frozenset({"test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"})
_SPACE = re.compile(rb"[ \t\r\n]*")
_STRING_SPECIAL = re.compile(rb'["\\\x00-\x1f]')
_STRUCTURAL = re.compile(rb'["{}\[\]]')
_SCALAR = re.compile(rb'(?:-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|true|false|null)')


class SuiteSourceError(ValueError):
    """An operational source failure, never a submission grade."""


def _fail():
    raise SuiteSourceError("Private suite source validation failed")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail()
        result[key] = value
    return result


def _reject_constant(value):
    _fail()


def _decode(value):
    return json.loads(value, object_pairs_hook=_pairs, parse_constant=_reject_constant)


def _string_end(line, start):
    """Scan JSON strings lexically; never decode skipped private strings."""
    position = start + 1
    while match := _STRING_SPECIAL.search(line, position):
        position = match.end()
        byte = line[match.start()]
        if byte == 34:
            return position
        if byte != 92 or position >= len(line):
            _fail()
        escape = line[position]
        position += 1
        if escape == 117:
            digits = line[position:position + 4]
            if len(digits) != 4 or any(byte not in b"0123456789abcdefABCDEF" for byte in digits):
                _fail()
            position += 4
        elif escape not in b'"\\/bfnrt':
            _fail()
    _fail()


def _value_end(line, start):
    byte = line[start]
    if byte == 34:
        return _string_end(line, start)
    if byte not in (91, 123):
        match = _SCALAR.match(line, start)
        if match is None:
            _fail()
        return match.end()
    stack = [93 if byte == 91 else 125]
    position = start + 1
    while match := _STRUCTURAL.search(line, position):
        position = match.end()
        byte = line[match.start()]
        if byte == 34:
            position = _string_end(line, match.start())
        elif byte in (91, 123):
            stack.append(93 if byte == 91 else 125)
        elif not stack or stack.pop() != byte:
            _fail()
        elif not stack:
            return position
    _fail()


def _fields(line):
    """Return top-level value spans, not a regex search for an embedded ID.

    Like the legacy authenticated projection helper, skipped container values
    are lexically balanced, not deserialized.  Their complete JSON validity and
    derivation semantics are committed by the caller's authenticated file hash.
    Memory is bounded by one source line and one selected suite, not the file.
    """
    position = _SPACE.match(line).end()
    if position >= len(line) or line[position] != 123:
        _fail()
    position = _SPACE.match(line, position + 1).end()
    fields = {}
    if position < len(line) and line[position] != 125:
        while True:
            if position >= len(line) or line[position] != 34:
                _fail()
            end = _string_end(line, position)
            key = _decode(line[position:end])
            if key in fields:
                _fail()
            position = _SPACE.match(line, end).end()
            if position >= len(line) or line[position] != 58:
                _fail()
            start = _SPACE.match(line, position + 1).end()
            if start >= len(line):
                _fail()
            end = _value_end(line, start)
            fields[key] = (start, end)
            position = _SPACE.match(line, end).end()
            if position >= len(line):
                _fail()
            if line[position] != 44:
                break
            position = _SPACE.match(line, position + 1).end()
    if position >= len(line) or line[position] != 125:
        _fail()
    if _SPACE.match(line, position + 1).end() != len(line) or not line.endswith(b"\n"):
        _fail()
    return fields


def _component(line, fields, key):
    start, end = fields[key]
    return _decode(line[start:end])


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open_source(path):
    # Walk with directory descriptors: O_NOFOLLOW on only the final component
    # would still follow a symlinked parent (or race a preliminary is_symlink).
    raw = Path(path)
    if ".." in raw.parts:
        _fail()
    absolute = raw if raw.is_absolute() else Path.cwd() / raw
    parts = absolute.parts
    directory = os.open(parts[0], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    chain = [(Path(parts[0]), os.fstat(directory))]
    current = Path(parts[0])
    fd = None
    try:
        for part in parts[1:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
            current /= part
            chain.append((current, os.fstat(directory)))
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
        initial = os.fstat(fd)
        if not stat.S_ISREG(initial.st_mode):
            _fail()
        handle = os.fdopen(fd, "rb")
        fd = None
        with handle:
            yield handle, absolute, initial, chain
    finally:
        if fd is not None:
            os.close(fd)
        os.close(directory)


def _check_source(handle, path, initial, chain):
    if _stamp(os.fstat(handle.fileno())) != _stamp(initial):
        _fail()
    for directory, expected in chain:
        actual = directory.lstat()
        if (actual.st_dev, actual.st_ino, actual.st_mode) != (expected.st_dev, expected.st_ino, expected.st_mode):
            _fail()
    if _stamp(path.lstat()) != _stamp(initial):
        _fail()


def _test_pairs(value, *, positive=False):
    if not isinstance(value, list) or (positive and not value):
        _fail()
    for pair in value:
        if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
            _fail()
        if not all(isinstance(text, str) for text in pair.values()):
            _fail()


def _inputs(roster, public_rows):
    if not isinstance(roster, list) or not roster or not isinstance(public_rows, list) or len(roster) != len(public_rows):
        _fail()
    selected = {}
    for member, public in zip(roster, public_rows):
        if not isinstance(member, dict) or set(member) != _ROSTER_FIELDS:
            _fail()
        if not isinstance(public, dict) or set(public) != _PUBLIC_FIELDS:
            _fail()
        if any(not isinstance(value, str) or not value.strip() for value in member.values()):
            _fail()
        if member["split"] != "pilot_pool" or member["difficulty"] != "hard" or member["lcb_file"] not in _LCB_FILES:
            _fail()
        if any(not isinstance(public[key], str) or not public[key].strip() for key in _PUBLIC_FIELDS - {"visible_tests"}):
            _fail()
        if public["id"] != member["id"] or public["title"] != member["title"] or member["id"] in selected:
            _fail()
        _test_pairs(public["visible_tests"])
        selected[member["id"]] = (member, public)
    return selected


def _iter_suites(path, roster, public_rows, expected_sha256):
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        _fail()
    selected = _inputs(roster, public_rows)
    seen = set()
    found = set()
    with _open_source(path) as (handle, absolute, initial, chain):
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        _check_source(handle, absolute, initial, chain)
        if digest.hexdigest() != expected_sha256:
            _fail()
        # Authentication is complete before even the first ID/value decode.
        handle.seek(0)
        consumed = hashlib.sha256()
        for line in handle:
            consumed.update(line)
            fields = _fields(line)
            pid = _component(line, fields, "id")
            if not isinstance(pid, str) or not pid or pid in seen:
                _fail()
            seen.add(pid)
            split = _component(line, fields, "split")
            difficulty = _component(line, fields, "difficulty")
            if split not in {"dev", "pilot_pool"} or difficulty not in {"medium", "hard"}:
                _fail()
            if pid not in selected:
                if (split, difficulty) == ("pilot_pool", "hard"):
                    _fail()
                continue
            if set(fields) != _SOURCE_FIELDS:
                _fail()
            member, public = selected[pid]
            metadata = {key: _component(line, fields, key) for key in _ROSTER_FIELDS}
            if metadata != member or _component(line, fields, "dataset_version") != "lcb-unique-v2":
                _fail()
            projection = {key: _component(line, fields, key) for key in _PUBLIC_FIELDS}
            if projection != public:
                _fail()
            hidden = _component(line, fields, "hidden_tests")
            _test_pairs(hidden, positive=True)
            # exp02.problems.prepare_problem committed first unique parsed
            # (inputs, expected result) pairs, excluding visible overlap, in
            # source order.  The authenticated prederived bytes and identical
            # public projection bind that guarantee without decoding each case
            # a second time or silently deduplicating/reordering the suite.
            found.add(pid)
            yield pid, public["func_name"], hidden
        _check_source(handle, absolute, initial, chain)
        if consumed.hexdigest() != expected_sha256 or found != set(selected):
            _fail()


def iter_suites(path, roster, public_rows, *, expected_sha256):
    """Yield ``(id, func_name, hidden_pairs)`` in source order, once per ID.

    Public inputs are ordinary JSON lists in the same roster order.  Case order
    is unchanged.  The expected digest must be the trusted controller pin, not
    a digest discovered from the input.  Successful exhaustion is mandatory:
    late duplicate/missing rows, replacement, and torn reads invalidate results
    already yielded.  All ordinary failures are operational and sanitized.
    """
    failed = False
    try:
        yield from _iter_suites(path, roster, public_rows, expected_sha256)
    except Exception:
        failed = True
    # Raise outside the handler, so even exception contexts retain no private
    # decoder exception or source payload for a caller's error pipeline.
    if failed:
        raise SuiteSourceError("Private suite source validation failed") from None
