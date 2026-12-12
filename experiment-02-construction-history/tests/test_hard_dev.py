import base64
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
import pickle
import shutil
from types import SimpleNamespace
import zlib

import pytest

from exp02 import hard_dev
from exp02.common import hashed_seed
from exp02.hard_plan import generation_plan
from exp02.problems import PublicProblem


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def jsonl_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def case(values, answer):
    return {"input": values, "output": answer, "testtype": "functional"}


def encoded(tests):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()


def raw_row(problem_id, index=0, **changes):
    hidden = [case("[1,2]", "3")]
    for offset in range(1 + index % 3):
        hidden.append(case(f"[{900001 + index}, {offset}]", str(900001 + index + offset)))
    hidden.append(hidden[-1])
    row = {
        "question_id": problem_id,
        "question_title": f"title-{problem_id}",
        "question_content": f"Sum the array for {problem_id}. Example: [1, 2] gives 3.",
        "contest_date": f"2023-08-{1 + index % 28:02d}T19:30:00",
        "platform": "leetcode",
        "difficulty": "hard",
        "starter_code": "class Solution:\n    def solve(self, nums: List[int]) -> int:\n        ",
        "metadata": json.dumps({"func_name": "solve"}),
        "public_test_cases": json.dumps([case("[1, 2]", "3")]),
        "private_test_cases": encoded(hidden),
    }
    row.update(changes)
    return row


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    base = tmp_path / "experiment"
    raw = base / "data" / "raw" / "lcb"
    raw.mkdir(parents=True)
    v2 = base / "data" / "problems-v2"
    v2.mkdir()
    v2_bytes = jsonl_bytes([
        {"id": f"v2-{index:03d}", "split": "dev" if index < 10 else "pilot_pool", "dataset_version": "lcb-unique-v2"}
        for index in range(160)
    ])
    (v2 / "problems.jsonl").write_bytes(v2_bytes)
    ids = [f"reserve-{index:03d}" for index in range(40)]
    ordered = sorted(ids, key=lambda problem_id: (hashed_seed(hard_dev.RUN_ID, problem_id), problem_id))
    selected = tuple(ordered[:10])
    rows = {"test.jsonl": [], "test2.jsonl": []}
    candidates = []
    exclusions = []
    for index, problem_id in reversed(list(enumerate(ids))):
        source = "test.jsonl" if index % 2 == 0 else "test2.jsonl"
        row = raw_row(problem_id, index)
        if problem_id not in selected:
            # These payloads must never be decoded, even to choose replacements.
            row["private_test_cases"] = "unselected-private-payload"
        rows[source].append(row)
        candidates.append({
            "id": problem_id,
            "title": row["question_title"],
            "release_date": row["contest_date"][:10],
            "lcb_file": source,
            "difficulty": "hard",
            "platform": "leetcode",
        })
        exclusions.append({"problem_id": problem_id, "lcb_file": source, "reason": "outside_recent_pool", "stage": "m1_selection"})
    rows["test.jsonl"].extend([
        raw_row("v2-000"),
        raw_row("not-reserve"),
        raw_row("reserve-medium", difficulty="medium"),
        # A duplicate from the wrong source must not displace its recorded row.
        raw_row("reserve-001", question_title="wrong-source", private_test_cases="invalid"),
    ])
    exclusions.append({"problem_id": "reserve-medium", "lcb_file": "test.jsonl", "reason": "outside_recent_pool", "stage": "m1_selection"})
    exclusion_bytes = jsonl_bytes(exclusions)
    (v2 / "exclusions.jsonl").write_bytes(exclusion_bytes)
    candidates.sort(key=lambda row: (hashed_seed(hard_dev.RUN_ID, row["id"]), row["id"]))
    candidates = [{**row, "rank": index + 1, "selection_seed": hashed_seed(hard_dev.RUN_ID, row["id"])} for index, row in enumerate(candidates)]
    monkeypatch.setattr(hard_dev, "EXP_DIR", base)
    monkeypatch.setattr(hard_dev, "_PINNED_V2_SHA256", sha(v2_bytes))
    monkeypatch.setattr(hard_dev, "_PINNED_EXCLUSIONS_SHA256", sha(exclusion_bytes))
    monkeypatch.setattr(hard_dev, "_PINNED_CANDIDATES_SHA256", sha(json_bytes(candidates)))
    monkeypatch.setattr(hard_dev, "_PINNED_IDS", selected)

    def pin_sources():
        source_hashes = {}
        for name, source_rows in rows.items():
            contents = jsonl_bytes(source_rows)
            (raw / name).write_bytes(contents)
            source_hashes[name] = sha(contents)
        summary = {
            "dataset_version": "lcb-unique-v2",
            "source_files": sorted(source_hashes),
            "source_sha256": source_hashes,
            "problems_sha256": sha(v2_bytes),
        }
        summary_bytes = json_bytes(summary)
        (v2 / "summary.json").write_bytes(summary_bytes)
        monkeypatch.setattr(hard_dev, "_PINNED_SOURCE_SHA256", source_hashes)
        monkeypatch.setattr(hard_dev, "_PINNED_SUMMARY_SHA256", sha(summary_bytes))

    pin_sources()
    return SimpleNamespace(base=base, raw=raw, v2=v2, rows=rows, candidates=candidates, selected=selected, pin_sources=pin_sources)


def snapshots(root):
    public = {path.name: path.read_bytes() for path in root.iterdir()}
    private = (root.parents[1] / "data" / "hard-dev-v3" / "problems.jsonl").read_bytes()
    return public, private


def rehash_dataset(root):
    path = root / "dataset.json"
    dataset = json.loads(path.read_bytes())
    for filename, field in (
        ("public_problems.jsonl", "public_problems_sha256"),
        ("cohort_provenance.json", "cohort_provenance_sha256"),
        ("generation_plan.json", "generation_plan_sha256"),
    ):
        dataset[field] = sha((root / filename).read_bytes())
    path.write_bytes(json_bytes(dataset))


def test_prepare_is_ranked_public_only_and_reuses_hidden_pair_deduplication(cohort, monkeypatch):
    prepared_ids = []
    original_prepare = hard_dev.prepare_problem

    def record_prepare(row, source):
        prepared_ids.append(row["question_id"])
        return original_prepare(row, source)

    monkeypatch.setattr(hard_dev, "prepare_problem", record_prepare)
    root = hard_dev.prepare()
    assert prepared_ids == list(cohort.selected)
    public = hard_dev.verify_frozen(root)
    private = hard_dev.load_private(root)
    assert tuple(problem.id for problem in public) == cohort.selected
    for projection, problem in zip(public, private):
        assert problem["dataset_version"] == hard_dev.DATASET_VERSION
        assert problem["split"] == "dev" and problem["difficulty"] == "hard"
        index = int(problem["id"].split("-")[-1])
        assert len(problem["hidden_tests"]) == 1 + index % 3
        assert {item["reason"] for item in problem["test_deduplication"]} == {"public_overlap", "duplicate_hidden_pair"}
        assert asdict(projection) == {key: tuple(value) if key == "visible_tests" else value for key, value in problem.items() if key in {field.name for field in fields(PublicProblem)}}
    assert {path.name for path in root.iterdir()} == {"dataset.json", "public_problems.jsonl", "cohort_provenance.json", "generation_plan.json"}
    public_rows = [json.loads(line) for line in (root / "public_problems.jsonl").read_bytes().splitlines()]
    assert all(set(row) == {field.name for field in fields(PublicProblem)} for row in public_rows)
    public_artifacts = b"".join(path.read_bytes() for path in root.iterdir())
    assert all(test["input"].encode() not in public_artifacts for problem in private for test in problem["hidden_tests"])
    assert json.loads((root / "generation_plan.json").read_bytes()) == generation_plan()
    provenance = json.loads((root / "cohort_provenance.json").read_bytes())
    assert provenance["candidates"] == cohort.candidates
    assert provenance["selected_problem_ids"] == list(cohort.selected)
    assert provenance["public_statistics"]["difficulty_counts"] == {"hard": 10}


def test_preparation_is_byte_stable_and_refuses_completed_run(cohort, monkeypatch, tmp_path):
    first = hard_dev.prepare()
    expected = snapshots(first)
    with pytest.raises(FileExistsError, match="existing run"):
        hard_dev.prepare()
    assert snapshots(first) == expected
    second_base = tmp_path / "second"
    shutil.copytree(cohort.base / "data" / "raw", second_base / "data" / "raw")
    shutil.copytree(cohort.v2, second_base / "data" / "problems-v2")
    monkeypatch.setattr(hard_dev, "EXP_DIR", second_base)
    second = hard_dev.prepare()
    assert snapshots(second) == expected


def test_host_validation_never_opens_private_raw_or_v2_inputs(cohort, monkeypatch):
    root = hard_dev.prepare()
    shutil.rmtree(cohort.base / "data")
    original_open = hard_dev._open_regular

    def public_only(path):
        if Path(path).is_relative_to(cohort.base):
            assert "data" not in Path(path).relative_to(cohort.base).parts
        return original_open(path)

    monkeypatch.setattr(hard_dev, "_open_regular", public_only)
    assert tuple(problem.id for problem in hard_dev.verify_frozen(root)) == cohort.selected
    with pytest.raises(AssertionError):
        hard_dev.load_private(root)


@pytest.mark.parametrize("filename", ["dataset.json", "public_problems.jsonl", "cohort_provenance.json", "generation_plan.json"])
def test_public_file_tampering_is_rejected(cohort, filename):
    root = hard_dev.prepare()
    path = root / filename
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        hard_dev.verify_frozen(root)


def test_coherent_foreign_roster_cannot_be_relabeled_as_hard_dev(cohort):
    root = hard_dev.prepare()
    rows = [json.loads(line) for line in (root / "public_problems.jsonl").read_bytes().splitlines()]
    rows[0]["id"] = "v2-000"
    (root / "public_problems.jsonl").write_bytes(jsonl_bytes(rows))
    dataset = json.loads((root / "dataset.json").read_bytes())
    dataset["problem_ids"][0] = "v2-000"
    (root / "dataset.json").write_bytes(json_bytes(dataset))
    rehash_dataset(root)
    with pytest.raises(ValueError, match="trusted hard development membership"):
        hard_dev.verify_frozen(root)


def test_coherent_metadata_tampering_cannot_replace_the_trusted_receipt(cohort):
    root = hard_dev.prepare()
    path = root / "cohort_provenance.json"
    provenance = json.loads(path.read_bytes())
    provenance["candidates"][0]["title"] = "substituted-title"
    provenance["candidate_metadata_sha256"] = sha(json_bytes(provenance["candidates"]))
    path.write_bytes(json_bytes(provenance))
    rehash_dataset(root)
    with pytest.raises(ValueError, match="trusted 40-question receipt"):
        hard_dev.verify_frozen(root)


def test_generation_plan_and_recipe_are_not_overridable_by_rehashing(cohort, monkeypatch):
    root = hard_dev.prepare()
    path = root / "generation_plan.json"
    plan = json.loads(path.read_bytes())
    plan["foreign_recipe"] = True
    path.write_bytes(json_bytes(plan))
    rehash_dataset(root)
    with pytest.raises(ValueError, match="canonical hard development plan"):
        hard_dev.verify_frozen(root)
    path.write_bytes(json_bytes(generation_plan()))
    rehash_dataset(root)
    hashes = hard_dev._recipe_hashes()
    monkeypatch.setattr(hard_dev, "_recipe_hashes", lambda: {**hashes, "src/exp02/scorer.py": "0" * 64})
    with pytest.raises(ValueError, match="source recipe differs"):
        hard_dev.verify_frozen(root)


def test_extra_public_fields_are_rejected_even_after_rehashing(cohort):
    root = hard_dev.prepare()
    path = root / "public_problems.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    rows[0]["hidden_tests"] = []
    path.write_bytes(jsonl_bytes(rows))
    rehash_dataset(root)
    with pytest.raises(ValueError, match="exactly PublicProblem fields"):
        hard_dev.verify_frozen(root)


def test_private_hash_and_projection_order_are_enforced(cohort):
    root = hard_dev.prepare()
    path = cohort.base / "data" / "hard-dev-v3" / "problems.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    rows.reverse()
    path.write_bytes(jsonl_bytes(rows))
    with pytest.raises(ValueError, match="frozen hash"):
        hard_dev.load_private(root)
    dataset_path = root / "dataset.json"
    dataset = json.loads(dataset_path.read_bytes())
    dataset["problems_sha256"] = sha(path.read_bytes())
    dataset_path.write_bytes(json_bytes(dataset))
    with pytest.raises(ValueError, match="projections differ"):
        hard_dev.load_private(root)


@pytest.mark.parametrize("target", ["summary.json", "exclusions.jsonl", "problems.jsonl"])
def test_v2_input_hashes_are_authenticated(cohort, target):
    path = cohort.v2 / target
    path.write_bytes(path.read_bytes().replace(b"\n", b" \n", 1))
    with pytest.raises(ValueError):
        hard_dev.prepare()
    assert not (cohort.base / "runs" / hard_dev.RUN_ID).exists()
    assert not (cohort.base / "data" / "hard-dev-v3").exists()


@pytest.mark.parametrize("change", ["content", "extra", "missing", "symlink"])
def test_raw_source_set_and_hashes_are_authenticated_before_private_decode(cohort, monkeypatch, change):
    source = cohort.raw / "test.jsonl"
    if change == "content":
        source.write_bytes(source.read_bytes().replace(b"\n", b" \n", 1))
    elif change == "extra":
        (cohort.raw / "test3.jsonl").write_bytes(b"")
    elif change == "missing":
        source.unlink()
    else:
        original = source.with_suffix(".original")
        source.rename(original)
        source.symlink_to(original)
    monkeypatch.setattr(hard_dev, "prepare_problem", lambda *args: pytest.fail("decoded before source authentication"))
    with pytest.raises(ValueError):
        hard_dev.prepare()


def test_selected_eligibility_failure_aborts_without_replacement(cohort):
    target = cohort.selected[0]
    for source_rows in cohort.rows.values():
        for row in source_rows:
            if row["question_id"] == target:
                row["private_test_cases"] = "invalid-selected-private-payload"
    cohort.pin_sources()
    with pytest.raises(ValueError, match="no replacements"):
        hard_dev.prepare()
    assert not (cohort.base / "runs" / hard_dev.RUN_ID).exists()
    assert not (cohort.base / "data" / "hard-dev-v3").exists()


@pytest.mark.parametrize("kind", ["directory", "dangling_symlink"])
def test_existing_run_paths_are_never_replaced(cohort, kind):
    root = cohort.base / "runs" / hard_dev.RUN_ID
    root.parent.mkdir()
    if kind == "directory":
        root.mkdir()
        (root / "keep").write_bytes(b"user-artifact")
    else:
        root.symlink_to(cohort.base / "absent", target_is_directory=True)
    with pytest.raises((FileExistsError, ValueError)):
        hard_dev.prepare()
    if kind == "directory":
        assert (root / "keep").read_bytes() == b"user-artifact"
    else:
        assert root.is_symlink()


def test_wrong_run_id_and_symlinked_frozen_files_are_rejected(cohort):
    root = hard_dev.prepare()
    renamed = root.with_name("pilot-hard-v3")
    root.rename(renamed)
    with pytest.raises(ValueError, match="require runs/dev-hard-v3"):
        hard_dev.verify_frozen(renamed)
    root.symlink_to(renamed, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlinks"):
        hard_dev.verify_frozen(root)
    root.unlink()
    renamed.rename(root)
    path = root / "public_problems.jsonl"
    real = path.with_suffix(".original")
    path.rename(real)
    path.symlink_to(real)
    with pytest.raises(ValueError, match="Symlinks"):
        hard_dev.verify_frozen(root)


def test_interrupted_publication_recovers_without_raw_or_v2_data(cohort, monkeypatch):
    publish = hard_dev._publish_directory

    def interrupt(source, destination):
        if destination.name == hard_dev.RUN_ID:
            raise OSError("simulated interruption after private publication")
        publish(source, destination)

    monkeypatch.setattr(hard_dev, "_publish_directory", interrupt)
    with pytest.raises(OSError, match="simulated interruption"):
        hard_dev.prepare()
    assert (cohort.base / "data" / "hard-dev-v3" / "problems.jsonl").exists()
    shutil.rmtree(cohort.raw)
    shutil.rmtree(cohort.v2)
    monkeypatch.setattr(hard_dev, "_publish_directory", publish)
    root = hard_dev.prepare()
    assert tuple(problem.id for problem in hard_dev.verify_frozen(root)) == cohort.selected
    assert tuple(problem["id"] for problem in hard_dev.load_private(root)) == cohort.selected


def test_partial_staging_resumes_only_matching_create_only_files(cohort, monkeypatch):
    write = hard_dev._write_json

    def interrupt(path, value):
        if path.name == "generation_plan.json":
            raise OSError("simulated staging interruption")
        return write(path, value)

    monkeypatch.setattr(hard_dev, "_write_json", interrupt)
    with pytest.raises(OSError, match="simulated staging interruption"):
        hard_dev.prepare()
    stage = cohort.base / "runs" / ".dev-hard-v3.preparing"
    original = (stage / "public_problems.jsonl").read_bytes()
    # An atomic writer interrupted before publication may leave its own scratch.
    (stage / ".generation_plan.json.abc123_4.tmp").write_bytes(b"partial-json")
    monkeypatch.setattr(hard_dev, "_write_json", write)
    root = hard_dev.prepare()
    assert (root / "public_problems.jsonl").read_bytes() == original
    assert not any(path.name.endswith(".tmp") for path in root.iterdir())


def test_differing_staged_outputs_are_preserved_not_overwritten(cohort):
    stage = cohort.base / "runs" / ".dev-hard-v3.preparing"
    stage.mkdir(parents=True)
    path = stage / "public_problems.jsonl"
    path.write_bytes(b"foreign-staged-artifact\n")
    with pytest.raises(FileExistsError, match="differing preparation output"):
        hard_dev.prepare()
    assert path.read_bytes() == b"foreign-staged-artifact\n"
    assert not (cohort.base / "runs" / hard_dev.RUN_ID).exists()
    assert not (cohort.base / "data" / "hard-dev-v3").exists()


def test_directory_publication_cannot_replace_an_existing_empty_directory(tmp_path):
    source = tmp_path / "stage"
    source.mkdir()
    (source / "keep").write_bytes(b"prepared")
    destination = tmp_path / "published"
    destination.mkdir()
    with pytest.raises(FileExistsError):
        hard_dev._publish_directory(source, destination)
    assert (source / "keep").read_bytes() == b"prepared"
    assert list(destination.iterdir()) == []
