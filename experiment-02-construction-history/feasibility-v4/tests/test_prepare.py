"""Bounded public-handoff integrity and long-private-field edge cases."""

from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil

import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "prepare.py"
_SPEC = importlib.util.spec_from_file_location("feasibility_v4_prepare", _SCRIPT)
prepare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prepare)


def test_projection_skips_long_private_strings_and_nested_suites(monkeypatch):
    secret = 'never decode this private payload: "\\' * 1000
    source = (
        json.dumps({"id": "3184", "hidden_tests": [{"input": secret, "output": [1, {"private": secret}]}], "split": "dev"})
        + "\n"
        + json.dumps({"private_test_cases": secret, "id": "2879", "split": "pilot_pool"})
        + "\n"
    ).encode()
    decoded = []
    original_loads = prepare._loads

    def public_loads(value):
        decoded.append(value)
        return original_loads(value)

    monkeypatch.setattr(prepare, "_loads", public_loads)
    stream = prepare._PublicProjectionStream(io.BytesIO(source), chunk_size=7)
    assert list(stream.rows({"id", "split"})) == [
        {"id": "3184", "split": "dev"}, {"id": "2879", "split": "pilot_pool"},
    ]
    assert stream.digest.hexdigest() == hashlib.sha256(source).hexdigest()
    assert all(b"never decode" not in value for value in decoded)


def test_public_projection_preserves_visible_json_text():
    raw = {
        "question_id": "3184", "question_title": "public title", "question_content": "public statement",
        "starter_code": "class Solution:\n    def solve(self, x):", "metadata": '{"func_name": "solve"}',
        "public_test_cases": json.dumps([{"input": '"001"\n[1, 2]', "output": '"false"', "testtype": "functional"}]),
    }
    row = prepare._project_public(raw)
    assert row["visible_tests"] == [{"input": '"001"\n[1, 2]', "output": '"false"'}]
    assert set(row) == prepare._PUBLIC_FIELDS


@pytest.fixture
def public_handoff(tmp_path, monkeypatch):
    original = prepare._BASE
    # Only pre-existing public metadata is used to make a synthetic public freeze.
    provenance = json.loads((original / "runs" / "dev-hard-v3" / "cohort_provenance.json").read_bytes())
    roster = provenance["candidates"][10:]
    handoff = tmp_path / "handoff"
    files = [
        *[path.relative_to(original) for path in (original / "src" / "exp02").rglob("*.py")],
        *map(Path, prepare._PINNED_FILES),
        Path("models/gguf_manifest.json"),
        Path("tools/llama_cpp_build.json"),
        *[Path("feasibility-v4") / name for name in ("PROTOCOL.md", "prepare.py", "checkpoint_x.py")],
    ]
    for relative in files:
        target = handoff / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / relative, target)
    monkeypatch.setattr(prepare, "_BASE", handoff)
    root = handoff / "runs" / prepare.RUN_ID
    root.mkdir(parents=True)
    rows = [{
        "id": metadata["id"], "title": metadata["title"], "statement": "Synthetic public fixture.",
        "starter_code": "class Solution:\n    def solve(self, x):", "func_name": "solve",
        "visible_tests": [{"input": '"001"', "output": '"false"'}],
    } for metadata in roster]
    public_bytes = b"".join(prepare.hard_dev._jsonl_line(row) for row in rows)
    dataset = prepare._dataset(roster, hashlib.sha256(public_bytes).hexdigest())
    (root / "roster.json").write_bytes(prepare.hard_dev._json_bytes(roster))
    (root / "public_problems.jsonl").write_bytes(public_bytes)
    (root / "dataset.json").write_bytes(prepare.hard_dev._json_bytes(dataset))
    return root, rows, roster, prepare.sha256_file(root / "dataset.json")


def _rewrite_public(root, rows):
    content = b"".join(prepare.hard_dev._jsonl_line(row) for row in rows)
    (root / "public_problems.jsonl").write_bytes(content)
    dataset = json.loads((root / "dataset.json").read_bytes())
    dataset["public_problems_sha256"] = hashlib.sha256(content).hexdigest()
    (root / "dataset.json").write_bytes(prepare.hard_dev._json_bytes(dataset))


def test_public_only_handoff_needs_no_old_or_private_data(public_handoff):
    root, rows, _, trusted_sha = public_handoff
    actual = prepare.load_public(root, expected_sha256=trusted_sha)
    assert [asdict(problem) for problem in actual] == [
        {**row, "visible_tests": tuple(row["visible_tests"])} for row in rows
    ]
    assert not (prepare._BASE / "data").exists()
    assert not (root.parent / "dev-hard-v3").exists()


@pytest.mark.parametrize("tamper", ["id_alias", "order", "top_level_private", "nested_private", "nested_value"])
def test_public_structure_rejects_rehashed_tampering(public_handoff, tamper):
    root, rows, _, _ = public_handoff
    if tamper == "id_alias":
        rows[0]["id"] = "0" + rows[0]["id"]
    elif tamper == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif tamper == "top_level_private":
        rows[0]["hidden_tests"] = []
    elif tamper == "nested_private":
        rows[0]["visible_tests"][0]["hidden_tests"] = []
    else:
        rows[0]["visible_tests"][0]["output"] = {"hidden_tests": []}
    _rewrite_public(root, rows)
    with pytest.raises(ValueError):
        prepare.load_public(root)


def test_roster_order_cannot_be_rebound(public_handoff):
    root, _, roster, _ = public_handoff
    roster[0], roster[1] = roster[1], roster[0]
    (root / "roster.json").write_bytes(prepare.hard_dev._json_bytes(roster))
    dataset = json.loads((root / "dataset.json").read_bytes())
    dataset["roster_sha256"] = prepare.sha256_file(root / "roster.json")
    dataset["problem_ids"] = [row["id"] for row in roster]
    (root / "dataset.json").write_bytes(prepare.hard_dev._json_bytes(dataset))
    with pytest.raises(ValueError, match="Roster differs"):
        prepare.load_public(root)


def test_external_digest_rejects_rehashed_public_text(public_handoff):
    root, rows, _, trusted_sha = public_handoff
    rows[0]["statement"] = "Changed after the controller freeze."
    _rewrite_public(root, rows)
    with pytest.raises(ValueError, match="controller-held"):
        prepare.load_public(root, expected_sha256=trusted_sha)


def test_current_source_drift_is_rejected(public_handoff):
    root, _, _, trusted_sha = public_handoff
    source = prepare._BASE / "src" / "exp02" / "problems.py"
    source.write_bytes(source.read_bytes() + b"\n# Changed host implementation.\n")
    with pytest.raises(ValueError, match="current protocol/implementation"):
        prepare.load_public(root, expected_sha256=trusted_sha)


def test_existing_run_publication_refused_without_inputs(public_handoff):
    root, _, _, _ = public_handoff
    before = {path.name: path.read_bytes() for path in root.iterdir()}
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        prepare.prepare()
    assert {path.name: path.read_bytes() for path in root.iterdir()} == before


def test_host_build_and_conversion_metadata_remain_portable(public_handoff):
    root, rows, _, trusted_sha = public_handoff
    build_path = prepare._BASE / "tools" / "llama_cpp_build.json"
    build = json.loads(build_path.read_bytes())
    build.update({
        "binary": "/mnt/host/tools/llama.cpp/build/bin/llama-server",
        "nvcc": "Cuda compilation tools, release 12.8, V12.8.93",
        "flags": ["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=native"],
    })
    build_path.write_text(json.dumps(build), encoding="utf-8")
    model_path = prepare._BASE / "models" / "gguf_manifest.json"
    models = json.loads(model_path.read_bytes())
    for model in models.values():
        model["path"] = "/mnt/host/" + model["path"]
        model["converter_packages"] = {"torch": "2.11.0+cu128", "transformers": "5.20.2"}
    model_path.write_text(json.dumps(models), encoding="utf-8")
    assert [problem.id for problem in prepare.load_public(root, expected_sha256=trusted_sha)] == [
        row["id"] for row in rows
    ]


@pytest.mark.parametrize("field,value", [("commit", "0" * 40), ("tag", "wrong-tag")])
def test_wrong_build_source_is_rejected(public_handoff, field, value):
    root, _, _, trusted_sha = public_handoff
    path = prepare._BASE / "tools" / "llama_cpp_build.json"
    build = json.loads(path.read_bytes())
    build[field] = value
    path.write_text(json.dumps(build), encoding="utf-8")
    with pytest.raises(ValueError, match="llama.cpp source tag/commit"):
        prepare.load_public(root, expected_sha256=trusted_sha)


@pytest.mark.parametrize("field,value", [("sha256", "0" * 64), ("revision", "0" * 40)])
def test_wrong_model_identity_is_rejected(public_handoff, field, value):
    root, _, _, trusted_sha = public_handoff
    path = prepare._BASE / "models" / "gguf_manifest.json"
    models = json.loads(path.read_bytes())
    models["qwen"][field] = value
    path.write_text(json.dumps(models), encoding="utf-8")
    with pytest.raises(ValueError, match="model identity or GGUF bytes"):
        prepare.load_public(root, expected_sha256=trusted_sha)
