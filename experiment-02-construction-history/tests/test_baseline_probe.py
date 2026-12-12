import importlib.util
import json
from pathlib import Path

import pytest

from exp02.common import create_json, create_jsonl, sha256_file, sha256_text
from exp02.normalize import normalize
from exp02.problems import DATASET_VERSION, PROBLEM_DIRECTORY


_spec = importlib.util.spec_from_file_location(
    "prepare_baseline_probe", Path(__file__).resolve().parents[1] / "scripts" / "prepare_baseline_probe.py",
)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _replace_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def _replace_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def source(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    root = runs / probe.DEFAULT_SOURCE_RUN_ID
    root.mkdir(parents=True)
    data = tmp_path / "data"
    problems = data / PROBLEM_DIRECTORY
    problems.mkdir(parents=True)
    monkeypatch.setattr(probe, "runs_dir", lambda *parts: runs.joinpath(*parts))
    monkeypatch.setattr(probe, "data_dir", lambda *parts: data.joinpath(*parts))
    problem_rows = [
        {"id": problem_id, "dataset_version": DATASET_VERSION, "split": "dev",
         "hidden_tests": [{"input": str(i), "output": str(i)} for i in range(n_hidden)]}
        for problem_id, n_hidden in (("3733", 32), ("3638", 40))
    ]
    create_jsonl(problems / "problems.jsonl", problem_rows)
    identity = {
        "dataset_version": DATASET_VERSION,
        "problems_sha256": sha256_file(problems / "problems.jsonl"),
        "split": "dev",
    }
    create_json(root / "dataset.json", identity)
    create_json(problems / "summary.json", identity)
    create_json(root / "manifest-controller.json", {"source_sha256": {"src/exp02/bpool.py": "recorded-source-hash"}})
    samples, scores = [], {}
    # Shared incumbent code across problems deliberately requires a problem-specific join.
    plan = {
        "3733": [(20, 3, "low"), (4, 5, "shared"), (5, 5, "shared"),
                 (8, 5, "tie"), (11, 5, "later-tie"), (12, 6, "six"),
                 (13, 8, "eight"), (14, 13, "thirteen"), (21, 3, "later-low")],
        "3638": [(0, 17, "shared"), (3, 18, "eighteen"), (9, 18, "later-eighteen")],
    }
    for problem_id, entries in plan.items():
        n_total = 32 if problem_id == "3733" else 40
        for index, n_pass, tag in entries:
            code = normalize(f"def solve():\n    return {tag!r}\n")
            code_hash = sha256_text(code)
            samples.append({
                "problem_id": problem_id, "sample_index": index, "code": code,
                "code_sha256": code_hash, "parse_error": None,
                # B-pool metadata must not override the hidden-score join.
                "n_pass": 999,
            })
            scores[(problem_id, code_hash)] = {
                "problem_id": problem_id, "code_sha256": code_hash,
                "n_pass": n_pass, "n_total": n_total,
                "statuses": ["pass"] * n_pass + ["fail"] * (n_total - n_pass),
            }
    samples.append({"problem_id": "3638", "sample_index": 15, "code": None, "code_sha256": None})
    create_jsonl(root / "bpool.jsonl", reversed(samples))
    create_jsonl(root / "hidden_runs.jsonl", reversed(list(scores.values())))
    return root


def test_fixed_selection_joins_scores_and_keeps_distinct_lowest_tie(source):
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    provenance = probe.prepare()
    destination = source.parent / probe.DEFAULT_RUN_ID
    items = _rows(destination / "items.jsonl")
    assert [(item["problem_id"], item["n_hidden"]) for item in items] == [("3733", 32), ("3638", 40)]
    assert [(item["a"]["sample_index"], item["a"]["n_pass"]) for item in items] == [(4, 5), (0, 17)]
    assert [(b["sample_index"], b["n_pass"], b["target"], b["margin"]) for b in items[0]["bs"]] == [
        (20, 3, -2, -2), (8, 5, 0, 0), (12, 6, 1, 1), (13, 8, 3, 3), (14, 13, 8, 8),
    ]
    assert [(b["sample_index"], b["n_pass"], b["target"]) for b in items[1]["bs"]] == [(3, 18, 1)]
    for item in items:
        assert set(item) == {"problem_id", "n_hidden", "a", "bs"}
        assert set(item["a"]) == {"code", "code_sha256", "n_pass", "sample_index"}
        assert len({row["code_sha256"] for row in [item["a"], *item["bs"]]}) == 1 + len(item["bs"])
        for b in item["bs"]:
            assert b["b_id"] == f"s{b['sample_index']:02d}"
            assert set(b) == {"code", "code_sha256", "n_pass", "sample_index", "b_id", "target", "margin"}
    assert {path.name for path in destination.iterdir()} == {"dataset.json", "items.jsonl", "diagnostic_provenance.json"}
    assert json.loads((destination / "dataset.json").read_text()) == json.loads((source / "dataset.json").read_text())
    assert provenance == json.loads((destination / "diagnostic_provenance.json").read_text())
    assert provenance["n_pairs"] == 6
    assert provenance["conditions"] == ["d"]
    assert "not historical Qwen" in provenance["incumbent_origin"]
    assert provenance["selection"][0]["a"]["sample_index"] == 4
    assert provenance["source_files_sha256"] == {name: sha256_text(raw.decode()) for name, raw in original.items()}
    assert provenance["source_manifests"]["manifest-controller.json"]["source_sha256"] == {"src/exp02/bpool.py": "recorded-source-hash"}
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original

    # File order is not selection order, and a different new destination has identical items.
    _replace_jsonl(source / "bpool.jsonl", reversed(_rows(source / "bpool.jsonl")))
    _replace_jsonl(source / "hidden_runs.jsonl", reversed(_rows(source / "hidden_runs.jsonl")))
    probe.prepare(run_id="dev-probe-repeat")
    assert (source.parent / "dev-probe-repeat" / "items.jsonl").read_bytes() == (destination / "items.jsonl").read_bytes()


@pytest.mark.parametrize("change", ["code_hash", "noncanonical", "source_identity", "problem_hash", "hidden_count", "pass_count", "dev_membership"])
def test_invalid_source_is_rejected_before_output(source, change):
    if change in {"code_hash", "noncanonical"}:
        rows = _rows(source / "bpool.jsonl")
        row = next(row for row in rows if row["code"] is not None)
        if change == "code_hash":
            row["code_sha256"] = "0" * 64
        else:
            row["code"] += "\n# not canonical"
        _replace_jsonl(source / "bpool.jsonl", rows)
    elif change == "source_identity":
        identity = json.loads((source / "dataset.json").read_text())
        identity["split"] = "pilot_pool"
        _replace_json(source / "dataset.json", identity)
    elif change in {"hidden_count", "pass_count"}:
        rows = _rows(source / "hidden_runs.jsonl")
        rows[0]["n_total" if change == "hidden_count" else "n_pass"] += 1
        _replace_jsonl(source / "hidden_runs.jsonl", rows)
    else:
        problems = probe.data_dir(PROBLEM_DIRECTORY, "problems.jsonl")
        rows = _rows(problems)
        if change == "dev_membership":
            rows[0]["split"] = "pilot_pool"
        else:
            rows[0]["statement"] = "changed after the dataset was bound"
        _replace_jsonl(problems, rows)
        if change == "dev_membership":
            for path in (source / "dataset.json", problems.with_name("summary.json")):
                identity = json.loads(path.read_text())
                identity["problems_sha256"] = sha256_file(problems)
                _replace_json(path, identity)
    with pytest.raises(ValueError):
        probe.prepare()
    assert not (source.parent / probe.DEFAULT_RUN_ID).exists()
    assert not list(source.parent.glob(f".{probe.DEFAULT_RUN_ID}.*"))


@pytest.mark.parametrize("kind", ["directory", "source", "dangling_symlink"])
def test_existing_destination_is_never_modified(source, kind):
    run_id = probe.DEFAULT_SOURCE_RUN_ID if kind == "source" else probe.DEFAULT_RUN_ID
    destination = source.parent / run_id
    if kind == "directory":
        destination.mkdir()
        (destination / "keep").write_text("existing artifact")
    elif kind == "dangling_symlink":
        destination.symlink_to(source.parent / "missing")
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    with pytest.raises(FileExistsError):
        probe.prepare(run_id=run_id)
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original
    if kind == "directory":
        assert (destination / "keep").read_text() == "existing artifact"
    elif kind == "dangling_symlink":
        assert destination.is_symlink()


def test_missing_distinct_tied_listing_cannot_fall_back(source):
    rows = _rows(source / "bpool.jsonl")
    rows = [row for row in rows if not (row["problem_id"] == "3733" and row["sample_index"] in {8, 11})]
    _replace_jsonl(source / "bpool.jsonl", rows)
    with pytest.raises(ValueError, match="another distinct listing at 5/32"):
        probe.prepare()
    assert not (source.parent / probe.DEFAULT_RUN_ID).exists()


def test_write_failure_leaves_no_partial_run(source, monkeypatch):
    original = {path.name: path.read_bytes() for path in source.iterdir()}

    def fail_write(*args):
        raise OSError("storage unavailable")

    monkeypatch.setattr(probe, "create_jsonl", fail_write)
    with pytest.raises(OSError, match="storage unavailable"):
        probe.prepare()
    assert list(source.parent.iterdir()) == [source]
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original
