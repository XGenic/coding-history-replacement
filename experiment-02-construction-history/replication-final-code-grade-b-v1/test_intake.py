"""Synthetic intake failures and canonical deduplication; no study artifacts opened."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def intake():
    path = Path(__file__).with_name("intake.py")
    spec = importlib.util.spec_from_file_location("synthetic_b_intake", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def normalization(intake):
    # Only source code is read: neither public nor private study inputs are used.
    source = intake._BASE / "src/exp02/normalize.py"
    normalize = intake._module(source, "118f87f1048cef5b215d06090f711a61f6c5113c8f4a6e0991765656944744be").normalize
    path = intake._BASE / "src/exp02/build_loop.py"
    namespace = {"ast": ast, "re": intake.re}
    intake._leaves(intake._read(path, "0617faf6f356885c79b060bb4375ef1d7fae084eddb565ca1c9720afe82ac0a7"),
                   path, {"extract_code"}, {"_FENCE"}, namespace)
    return normalize, namespace["extract_code"]


def code(value):
    return f"class Solution:\n    def solve(self, n):\n        return n + {value}"


def candidate(pid, index, listing, normalize, binding=None):
    canonical = normalize(listing) if listing is not None else None
    return {"problem_id": pid, "sample_index": index, "source_model": "qwen" if index < 15 else "ministral",
            "role": "b", "binding": {} if binding is None else binding, "key": f"{pid}|{index}",
            "raw_text": f"```python\n{listing}\n```" if listing is not None else "No solution available.",
            "extracted_code": listing, "code": canonical, "parse_error": None if listing is not None else "No code block extracted",
            "code_sha256": hashlib.sha256(canonical.encode()).hexdigest() if canonical is not None else None}


def sources_for(ids, normalize):
    return {model: [candidate(pid, index, code(index + 1), normalize)
                    for pid in ids for index in indices]
            for model, indices in (("qwen", range(15)), ("ministral", range(15, 30)))}


def ordered(intake, sources, ids, normalization):
    normalize, extract = normalization
    return {model: intake._ordered_source(rows, ids, model, {}, normalize, extract)
            for model, rows in sources.items()}


def test_cross_source_earliest_and_normalized_incumbents_are_not_jobs(intake, normalization):
    normalize, _ = normalization
    ids = ["synthetic-10", "synthetic-2"]
    sources = sources_for(ids, normalize)
    # A later source cannot gain attribution by changing comments or a docstring.
    sources["ministral"][0] = candidate(ids[0], 15,
        'class Solution:\n    """Different presentation."""\n    def solve(self, n):\n        # Same program\n        return n + 3', normalize)
    a_code = normalize(code(100))
    sources["qwen"][0] = candidate(ids[0], 0, code(100), normalize)
    sources["ministral"][1] = candidate(ids[0], 16, "# Also an incumbent\n" + code(100), normalize)
    sources["qwen"][1] = candidate(ids[0], 1, None, normalize)
    incumbents = {pid: {"code_sha256": hashlib.sha256(a_code.encode()).hexdigest(), "n_pass": 2, "n_hidden": 4} for pid in ids}
    rows, jobs = intake._skeletons(incumbents, dict.fromkeys(ids, a_code), ordered(intake, sources, ids, normalization))
    assert rows[0]["status"] == rows[16]["status"] == "incumbent_copy"
    assert rows[0]["n_pass"] == rows[16]["n_pass"] == 2
    assert rows[0]["canonical_sample_index"] is rows[16]["canonical_sample_index"] is None
    assert rows[1]["status"] == "unparseable" and rows[1]["n_pass"] is None
    assert rows[15]["status"] == "duplicate" and rows[15]["canonical_sample_index"] == 2
    assert rows[2]["source_model"] == "qwen" and rows[2]["status"] == "graded"
    assert jobs[ids[0], 2] == normalize(code(3))
    assert all((ids[0], index) not in jobs for index in (0, 1, 15, 16))
    # Deduplication is per problem, not global code equality across problems.
    assert (ids[1], 2) in jobs
    assert [(row["problem_id"], row["sample_index"]) for row in rows] == [(pid, i) for pid in ids for i in range(30)]
    assert all(row["status_counts"] is None for row in rows)
    assert all(set(row) == {"problem_id", "sample_index", "b_id", "source_model", "code_sha256", "status",
                            "canonical_sample_index", "n_pass", "n_hidden", "status_counts"} for row in rows)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "reordered", "wrong_source", "extra", "wrong_binding", "boolean_index"])
def test_incomplete_or_reidentified_source_is_refused(intake, normalization, damage):
    normalize, extract = normalization
    rows = sources_for(["synthetic"], normalize)["ministral"]
    if damage == "missing":
        rows.pop()
    elif damage == "duplicate":
        rows[1] = dict(rows[0])
    elif damage == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    elif damage == "wrong_source":
        rows[0]["source_model"] = "qwen"
    elif damage == "wrong_binding":
        rows[0]["binding"] = {"stage_sha256": "foreign"}
    elif damage == "boolean_index":
        rows[0]["sample_index"] = True
    else:
        rows.append(dict(rows[-1]))
    with pytest.raises(intake.Refusal):
        list(intake._ordered_source(iter(rows), ["synthetic"], "ministral", {}, normalize, extract))


@pytest.mark.parametrize("field,value", [("code_sha256", "0" * 64), ("code", "pass"),
                                         ("raw_text", "```python\nclass Solution: pass\n```"),
                                         ("extracted_code", "class Solution: pass"), ("parse_error", "invented")])
def test_code_hash_extraction_or_canonical_tamper_is_refused(intake, normalization, field, value):
    normalize, extract = normalization
    rows = sources_for(["synthetic"], normalize)["qwen"]
    rows[0][field] = value
    with pytest.raises(intake.Refusal):
        list(intake._ordered_source(rows, ["synthetic"], "qwen", {}, normalize, extract))


def test_parse_failure_consumes_index_without_fake_zero_or_execution(intake, normalization, tmp_path):
    normalize, extract = normalization
    rows = sources_for(["synthetic"], normalize)["qwen"]
    rows[0] = candidate("synthetic", 0, None, normalize)
    rows[0]["raw_text"] = "```python\nclass Solution:\n broken syntax !!!\n```"
    marker = tmp_path / "must-not-exist"
    malicious = f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n" + code(2)
    rows[1] = candidate("synthetic", 1, malicious, normalize)
    parsed = list(intake._ordered_source(rows, ["synthetic"], "qwen", {}, normalize, extract))
    assert parsed[0]["code"] is None and parsed[1]["code"] == normalize(malicious)
    assert not marker.exists()


@pytest.mark.parametrize("damage", ["bytes", "torn", "extra_key", "symlink", "hardlink", "oversized"])
def test_authenticated_stream_refuses_tamper_and_ambiguous_files(intake, tmp_path, monkeypatch, damage):
    path = tmp_path / "source.jsonl"
    raw = b'{"problem_id":"synthetic","sample_index":0}\n'
    expected = hashlib.sha256(raw).hexdigest()
    path.write_bytes(raw)
    if damage == "bytes":
        path.write_bytes(raw.replace(b"synthetic", b"different"))
    elif damage == "torn":
        path.write_bytes(raw.rstrip())
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
    elif damage == "extra_key":
        path.write_bytes(b'{"problem_id":"a","problem_id":"b"}\n')
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
    elif damage == "symlink":
        link = tmp_path / "link.jsonl"
        link.symlink_to(path)
        path = link
    elif damage == "hardlink":
        intake.os.link(path, tmp_path / "alias.jsonl")
    else:
        monkeypatch.setattr(intake, "_MAX_LINE", 4)
    with pytest.raises(intake.Refusal):
        list(intake._rows(path, expected))


def test_authenticated_stream_detects_change_during_consumption(intake, tmp_path):
    path = tmp_path / "source.jsonl"
    raw = b'{"id":"one"}\n{"id":"two"}\n'
    path.write_bytes(raw)
    rows = intake._rows(path, hashlib.sha256(raw).hexdigest())
    assert next(rows) == {"id": "one"}
    path.write_bytes(raw.replace(b"two", b"bad"))
    with pytest.raises(intake.Refusal):
        list(rows)


def test_false_pin_never_imports_an_untrusted_source(intake, tmp_path):
    marker = tmp_path / "executed"
    path = tmp_path / "untrusted.py"
    path.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    with pytest.raises(intake.Refusal):
        intake._module(path, "0" * 64)
    assert not marker.exists()


def test_membership_must_include_every_original_hard_id_without_decoding_private(intake, tmp_path, monkeypatch):
    # The pinned scanner is exercised on a synthetic public/private mixed source.
    private_path = intake._BASE / intake._A / "private_suites.py"
    private = intake._module(private_path, intake._A_PINS["private_suites.py"])
    roster = [{"id": f"synthetic-{i:02d}", "title": f"Synthetic {i}", "split": "pilot_pool",
               "difficulty": "hard", "lcb_file": "test.jsonl"} for i in range(59)]
    public = [{"id": r["id"], "title": r["title"], "statement": "Public statement", "starter_code": code(1),
               "func_name": "solve", "visible_tests": []} for r in roster]
    records = [{**r, **p, "dataset_version": "lcb-unique-v2", "release_date": "2026-01-01",
                "test_deduplication": {}, "hidden_tests": "OPAQUE-DO-NOT-DECODE"}
               for r, p in zip(roster, public)]
    raw = b"".join(json.dumps(row).encode() + b"\n" for row in records)
    source = tmp_path / "source.jsonl"
    source.write_bytes(raw)
    monkeypatch.setattr(intake, "_BASE", tmp_path)
    monkeypatch.setattr(intake, "_PRIVATE", "source.jsonl")
    monkeypatch.setattr(intake, "_PRIVATE_SHA256", hashlib.sha256(raw).hexdigest())
    original_component = private._component

    def public_component(line, fields, key):
        assert key not in {"hidden_tests", "test_deduplication"}
        return original_component(line, fields, key)

    monkeypatch.setattr(private, "_component", public_component)
    intake._membership(private, roster, public)
    # A 59-row roster cannot hide a replacement or an omitted hard problem.
    foreign = dict(records[-1], id="unrostered-hard")
    altered = raw + json.dumps(foreign).encode() + b"\n"
    source.write_bytes(altered)
    monkeypatch.setattr(intake, "_PRIVATE_SHA256", hashlib.sha256(altered).hexdigest())
    with pytest.raises(intake.Refusal):
        intake._membership(private, roster, public)
