"""Small synthetic privacy, membership, portability and create-only boundaries."""
from __future__ import annotations

import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import stat

import pytest


HERE = Path(__file__).absolute().parent
_spec = importlib.util.spec_from_file_location("replication_prepare_under_test", HERE / "prepare.py")
p = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p)


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return p._sha(content)


def _v2_row(pid, split, difficulty):
    return {
        "id": pid, "split": split, "difficulty": difficulty,
        "title": f"Problem {pid}", "lcb_file": "test.jsonl",
        "hidden_tests": [{"input": "DO_NOT_DECODE" * 100, "output": "private"}],
        "n_hidden": 999999, "grade": {"DO_NOT_DECODE": [1, 2, 3]},
    }


def _raw_row(pid, difficulty="hard"):
    return {
        "question_id": pid, "question_title": f"Problem {pid}",
        "question_content": f"Public statement {pid}", "platform": "leetcode",
        "contest_date": "2025-01-01T00:00:00", "difficulty": difficulty,
        "starter_code": "class Solution:\n    def f(self, x: int) -> int:\n        pass\n",
        "metadata": json.dumps({"func_name": "f"}),
        "public_test_cases": json.dumps([{"input": "1", "output": "2", "testtype": "functional"}]),
        "private_test_cases": "DO_NOT_DECODE: deliberately invalid encoded private suite",
        "outcome": {"DO_NOT_DECODE": [1, 2]},
    }


@pytest.fixture
def controller(tmp_path, monkeypatch):
    base = tmp_path / "experiment"
    stage = base / p.RUN_ID
    stage.mkdir(parents=True)
    (stage / "PROTOCOL.md").write_text("Synthetic public-only protocol\n")
    monkeypatch.setattr(p, "_BASE", base)
    monkeypatch.setattr(p, "_STAGE", stage)
    monkeypatch.setattr(p, "N_PROBLEMS", 2)
    monkeypatch.setattr(p, "_V2_COUNTS", {("pilot_pool", "hard"): 2, ("pilot_pool", "medium"): 1, ("dev", "medium"): 1})
    monkeypatch.setattr(p, "_ATTEMPT_EVENTS", 4)
    monkeypatch.setattr(p, "_N_EXPOSED", 1)
    monkeypatch.setattr(p, "_implementation_hashes", lambda: dict(p.IMPLEMENTATION_SHA256))
    rows = [_v2_row("20", "pilot_pool", "hard"), _v2_row("90", "dev", "medium"),
            _v2_row("100", "pilot_pool", "hard"), _v2_row("30", "pilot_pool", "medium")]
    bulk = b"".join(p._jsonl_line(row) for row in rows)
    summary = b'{"public_source":"synthetic","n_hidden":"DO_NOT_DECODE"}\n'
    monkeypatch.setattr(p, "V2_SHA256", _write(base / "data/problems-v2/problems.jsonl", bulk))
    monkeypatch.setattr(p, "SUMMARY_SHA256", _write(base / "data/problems-v2/summary.json", summary))
    raw = b"".join(p._jsonl_line(_raw_row(pid)) for pid in ("20", "100", "30", "90"))
    raw_sha = _write(base / "data/raw/lcb/test.jsonl", raw)
    monkeypatch.setattr(p, "RAW_SHA256", {"test.jsonl": raw_sha})
    _write(base / "tools/llama_cpp_build.json", p._json_bytes({**p.BUILD_PIN, "binary": "/host-specific/server", "flags": ["host-specific"]}))
    _write(base / "models/gguf_manifest.json", p._json_bytes(p.MODEL_PINS))
    transcript = p._jsonl_line({"problem_id": "90", "code": "DO_NOT_DECODE", "n_hidden": 400, "score": [1, 2]})
    attempts = b"".join(p._jsonl_line({"event": event, "record": {"problem_id": "90", "sample_index": index, "outcome": "DO_NOT_DECODE"}})
                        for index in (0, 1) for event in ("started", "completed"))
    sources = {
        "runs/history/transcripts.jsonl": _write(base / "runs/history/transcripts.jsonl", transcript),
        "runs/history/attempts-qwen.jsonl": _write(base / "runs/history/attempts-qwen.jsonl", attempts),
    }
    monkeypatch.setattr(p, "EXPOSURE_SHA256", sources)
    monkeypatch.setattr(p, "METADATA_SHA256", {})
    inventory = p._sha(p._json_bytes(p._inventory(base, "runs")))
    monkeypatch.setattr(p, "EXPOSURE_INVENTORY_SHA256", {"runs": inventory})
    return base, rows


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 31])
def test_projection_skips_private_values_at_every_chunk_boundary(monkeypatch, chunk_size):
    original = p._legacy._loads
    decoded = []

    def public_only(content):
        text = content.decode() if isinstance(content, bytes) else content
        assert "DO_NOT_DECODE" not in text
        decoded.append(text)
        return original(content)

    monkeypatch.setattr(p._legacy, "_loads", public_only)
    payload = p._jsonl_line({"id": "100", "hidden_tests": {"nested": ["DO_NOT_DECODE\\\"\n" * 200]}, "split": "pilot_pool", "difficulty": "hard"})
    stream = p._PublicProjectionStream(io.BytesIO(payload), chunk_size=chunk_size)
    assert list(stream.rows({"id", "split", "difficulty"})) == [{"id": "100", "split": "pilot_pool", "difficulty": "hard"}]
    assert stream.digest.hexdigest() == p._sha(payload)
    assert '"100"' in decoded


def test_all_pilot_hards_are_selected_lexicographically_without_n(controller, monkeypatch):
    base, _ = controller
    original = p._legacy._loads

    def no_private_decode(content):
        text = content.decode() if isinstance(content, bytes) else content
        assert "DO_NOT_DECODE" not in text
        return original(content)

    monkeypatch.setattr(p._legacy, "_loads", no_private_decode)
    roster = p._select_roster(base / "data/problems-v2")
    assert [row["id"] for row in roster] == ["100", "20"]
    public = p._public_rows(base / "data/raw/lcb", roster)
    assert [row["id"] for row in public] == ["100", "20"]
    assert public[0]["visible_tests"] == [{"input": "1", "output": "2"}]
    assert all(set(row) == p._PUBLIC_FIELDS for row in public)


@pytest.mark.parametrize("change", ["duplicate", "missing_hard", "wrong_split", "source_tamper"])
def test_original_membership_cannot_be_replaced(controller, monkeypatch, change):
    base, rows = controller
    rows = copy.deepcopy(rows)
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing_hard":
        rows.pop(0)
    elif change == "wrong_split":
        rows[0]["split"] = "dev"
    else:
        rows[0]["title"] = "Changed source bytes"
    content = b"".join(p._jsonl_line(row) for row in rows)
    _write(base / "data/problems-v2/problems.jsonl", content)
    if change != "source_tamper":
        monkeypatch.setattr(p, "V2_SHA256", p._sha(content))
    with pytest.raises(ValueError):
        p._select_roster(base / "data/problems-v2")


def test_nested_b_attempts_are_exposure_not_zero(controller):
    base, _ = controller
    audit = p._audit_exposure(base, ["100", "20"])
    nested = next(row for row in audit["sources"] if "attempts-" in row["path"])
    assert nested["records"] == 4
    assert nested["problem_ids"] == ["90"]
    assert audit["problem_ids"] == ["90"]
    p._validate_audit(audit, ["100", "20"])
    with pytest.raises(ValueError, match="overlap"):
        p._audit_exposure(base, ["90"])


@pytest.mark.parametrize("payload", [
    b'{"event":"started","record":{"sample_index":0}}\n',
    b'{"event":"started","problem_id":"90","record":{}}\n',
    b'{"record":{"problem_id":"not-an-id"}}\n',
    b'{"record":{"problem_id":"90","problem_id":"100"}}\n',
    b'{"record":{"problem_id":"90"}}{"record":{"problem_id":"90"}}',
])
def test_missing_malformed_or_ambiguous_nested_identity_fails(payload):
    stream = p._IdentifierMetadataStream(io.BytesIO(payload), chunk_size=3)
    with pytest.raises(ValueError):
        stream.identifiers(containers={"record"})


def test_public_metadata_projection_ignores_outcomes_and_handles_reused_ids():
    payload = p._json_bytes({
        "analysis": {"design": {"problem_ids": ["100", "20"]}, "effects": {"problem_id": "DO_NOT_DECODE"}},
        "histories": {"qwen|100|0": {"grade": "DO_NOT_DECODE"}},
        "examples": [{"problem_id": "20", "score": "DO_NOT_DECODE"}],
    })
    ids, records = p._IdentifierMetadataStream(io.BytesIO(payload), chunk_size=2).identifiers()
    assert ids == ["100", "20"]
    assert records == 1


@pytest.mark.parametrize("mutation", ["unknown_run", "new_file", "missing_source", "changed_source", "malformed_identity"])
def test_exposure_audit_fails_closed_on_unknown_or_changed_data(controller, monkeypatch, mutation):
    base, _ = controller
    if mutation == "unknown_run":
        _write(base / "runs/unrecognized/generated.txt", b"prior generation")
    elif mutation == "new_file":
        _write(base / "runs/history/additional-generation.txt", b"prior generation")
    elif mutation == "missing_source":
        (base / "runs/history/transcripts.jsonl").unlink()
    elif mutation == "changed_source":
        _write(base / "runs/history/transcripts.jsonl", p._jsonl_line({"problem_id": "100"}))
    else:
        content = p._jsonl_line({"problem_id": "malformed"})
        digest = _write(base / "runs/history/transcripts.jsonl", content)
        monkeypatch.setattr(p, "EXPOSURE_SHA256", {**p.EXPOSURE_SHA256, "runs/history/transcripts.jsonl": digest})
    with pytest.raises((ValueError, OSError)):
        p._audit_exposure(base, ["100", "20"])


def test_freeze_is_create_only_public_and_portably_authenticated(controller):
    base, _ = controller
    root = p.prepare()
    assert {path.name for path in root.iterdir()} == {"roster.json", "public_problems.jsonl", "dataset.json"}
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o444 for path in root.iterdir())
    digest = p._file_sha(root / "dataset.json")
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    with pytest.raises(FileExistsError):
        p.prepare()
    assert before == {path.name: path.read_bytes() for path in root.iterdir()}
    # Relocated verification has no historical run, raw source, or private data.
    shutil.rmtree(base / "data")
    shutil.rmtree(base / "runs/history")
    _write(root / "attempt.json", b"{}\n")
    public = p.load_public(root, expected_sha256=digest)
    assert [row.id for row in public] == ["100", "20"]
    assert public[0].visible_tests == ({"input": "1", "output": "2"},)
    with pytest.raises(ValueError, match="controller-held"):
        p.load_public(root, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="controller-held"):
        p.load_public(root, expected_sha256="")


@pytest.mark.parametrize("mutation", ["private_public_field", "public_reorder", "roster_medium", "public_tamper"])
def test_host_rejects_private_fields_membership_order_and_hash_tampering(controller, mutation):
    root = p.prepare()
    digest = p._file_sha(root / "dataset.json")
    path = root / ("roster.json" if mutation == "roster_medium" else "public_problems.jsonl")
    path.chmod(0o644)
    if mutation == "roster_medium":
        rows = json.loads(path.read_bytes())
        rows[0]["difficulty"] = "medium"
        content = p._json_bytes(rows)
    else:
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if mutation == "private_public_field":
            rows[0]["hidden_tests"] = []
        elif mutation == "public_reorder":
            rows.reverse()
        else:
            rows[0]["statement"] = "Changed public bytes"
        content = b"".join(p._jsonl_line(row) for row in rows)
    path.write_bytes(content)
    with pytest.raises(ValueError):
        p.load_public(root, expected_sha256=digest)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "wrong_file", "metadata", "hash"])
def test_raw_public_join_rejects_missing_ambiguous_or_unpinned_sources(controller, monkeypatch, mutation):
    base, _ = controller
    roster = p._select_roster(base / "data/problems-v2")
    rows = [_raw_row("100"), _raw_row("20")]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows.append(_raw_row("100"))
    elif mutation == "metadata":
        rows[0]["question_title"] = "Wrong title"
    elif mutation == "wrong_file":
        roster[0]["lcb_file"] = "test2.jsonl"
    else:
        rows[0]["question_content"] = "Changed bytes"
    content = b"".join(p._jsonl_line(row) for row in rows)
    digest = _write(base / "data/raw/lcb/test.jsonl", content)
    if mutation != "hash":
        monkeypatch.setattr(p, "RAW_SHA256", {"test.jsonl": digest})
    with pytest.raises(ValueError):
        p._public_rows(base / "data/raw/lcb", roster)


def test_failed_overlap_never_publishes_a_run(controller, monkeypatch):
    base, _ = controller
    content = p._jsonl_line({"problem_id": "100", "score": "DO_NOT_DECODE"})
    digest = _write(base / "runs/history/transcripts.jsonl", content)
    monkeypatch.setattr(p, "EXPOSURE_SHA256", {**p.EXPOSURE_SHA256, "runs/history/transcripts.jsonl": digest})
    with pytest.raises(ValueError, match="overlap"):
        p.prepare()
    assert not (base / "runs" / p.RUN_ID).exists()
    assert not list((base / "runs").glob(f".{p.RUN_ID}.preparing-*"))


def test_host_build_identity_allows_paths_and_flags_but_not_another_commit(controller):
    base, _ = controller
    dependency, _ = p._runtime_pins()
    assert dependency["llama_cpp"] == p.BUILD_PIN
    _write(base / "tools/llama_cpp_build.json", p._json_bytes({**p.BUILD_PIN, "commit": "0" * 40}))
    with pytest.raises(ValueError, match="tag/commit"):
        p._runtime_pins()


def test_symlink_inputs_are_never_followed(controller):
    base, _ = controller
    target = base / "data/problems-v2/summary.json"
    real = target.with_suffix(".original")
    target.rename(real)
    target.symlink_to(real)
    with pytest.raises(ValueError, match="Symlinks"):
        p._select_roster(base / "data/problems-v2")
