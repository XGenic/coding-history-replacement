"""Synthetic-only B eligibility, public handoff and controller projection boundaries."""

from collections import Counter
from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exp02.common import sha256_text
from exp02.normalize import normalize
from exp02.problems import PublicProblem


V4 = Path(__file__).resolve().parents[1]


def _write(module, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = module.prepare.hard_dev._json_bytes(value)
    path.write_bytes(content)
    return module.prepare._sha(content)


@pytest.fixture
def public_plan(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    module = importlib.import_module("b_plan")
    monkeypatch.setattr(module, "_BASE", tmp_path)
    here = tmp_path / "feasibility-v4"
    here.mkdir()
    for relative in module.IMPLEMENTATION_PATHS:
        (tmp_path / relative).write_text(f"synthetic executable: {relative}\n")
    protocol = here / "PROTOCOL.md"
    protocol.write_text("synthetic fixed protocol\n")
    public = [PublicProblem(
        id=f"problem-{i}", title=f"Synthetic {i}", statement="Public statement only.",
        starter_code="class Solution:\n    def solve(self, x):", func_name="solve", visible_tests=(),
    ) for i in range(30)]
    dataset_digest = "a" * 64
    seen = []

    def load_public(root, *, expected_sha256):
        assert root == tmp_path / module.PUBLIC_ROOT
        assert expected_sha256 == dataset_digest
        seen.append(root)
        return public

    monkeypatch.setattr(module.prepare, "load_public", load_public)
    eligible = [problem.id for problem in public[3:14]]
    plan = module._manifest(eligible, dataset_digest, module.prepare.hard_dev._file_sha(protocol))
    path = tmp_path / module.PLAN_PATH
    digest = _write(module, path, plan)
    state = SimpleNamespace(module=module, root=tmp_path, here=here, public=public, eligible=eligible,
                            plan=plan, path=path, digest=digest, seen=seen)

    def seal():
        state.digest = _write(module, path, state.plan)
        return state.digest

    state.seal = seal
    return state


def test_public_plan_projects_in_order_without_grades_exports_or_output_creation(public_plan):
    p = public_plan
    plan, selected = p.module.load_plan(p.digest)
    assert selected == p.public[3:14]
    assert plan["source_indices"] == {"qwen": list(range(15)), "ministral": list(range(15, 30))}
    assert plan["n_starts"] == 330
    assert not (p.root / p.module.OUTPUT_ROOT).exists()
    assert not (p.here / "operations/grade-a").exists()
    assert not (p.root / p.module.PUBLIC_ROOT / "transcripts.jsonl").exists()


@pytest.mark.parametrize("digest", [None, "", "A" * 64, "a" * 63, "g" * 64, 12])
def test_stage_digest_is_required_before_any_file_access(public_plan, monkeypatch, digest):
    def forbidden_read(path):
        pytest.fail("Malformed authorization must fail before file access")

    monkeypatch.setattr(public_plan.module.prepare.hard_dev, "_read", forbidden_read)
    with pytest.raises(ValueError, match="SHA256"):
        public_plan.module.load_plan(digest)


def test_external_stage_digest_rejects_resealed_eligibility(public_plan):
    p = public_plan
    original_digest = p.digest
    p.plan["eligible_problem_ids"] = [problem.id for problem in p.public[4:15]]
    p.seal()
    with pytest.raises(ValueError, match="controller-held stage"):
        p.module.load_plan(original_digest)
    assert p.seen == []


@pytest.mark.parametrize("change", [
    "extra_private_field", "nested_private_field", "duplicate_id", "wrong_order", "unknown_id",
    "short_subset", "source_swap", "boolean_index", "wrong_model", "wrong_tokens", "wrong_seed",
    "wrong_receipt", "extra_executable", "wrong_run",
])
def test_authenticated_but_invalid_plan_cannot_change_recipe_or_expand_public_surface(public_plan, change):
    p = public_plan
    if change == "extra_private_field":
        p.plan["grades"] = [{"n_pass": 1, "n_hidden": 2}]
    elif change == "nested_private_field":
        p.plan["recipe"]["incumbent"] = "PRIVATE_CODE"
    elif change == "duplicate_id":
        p.plan["eligible_problem_ids"][1] = p.plan["eligible_problem_ids"][0]
    elif change == "wrong_order":
        p.plan["eligible_problem_ids"].reverse()
    elif change == "unknown_id":
        p.plan["eligible_problem_ids"][-1] = "not-in-public-roster"
    elif change == "short_subset":
        p.plan["eligible_problem_ids"].pop()
    elif change == "source_swap":
        p.plan["source_indices"]["qwen"][-1] = 15
    elif change == "boolean_index":
        p.plan["source_indices"]["qwen"][0] = False
    elif change == "wrong_model":
        p.plan["recipe"]["models"]["ministral"]["revision"] = "different"
    elif change == "wrong_tokens":
        p.plan["recipe"]["max_tokens"] = 8192
    elif change == "wrong_seed":
        p.plan["recipe"]["seed_namespace"] = "older-run"
    elif change == "wrong_receipt":
        p.plan["grade_receipt_sha256"] = "b" * 64
    elif change == "extra_executable":
        p.plan["implementation_sha256"]["feasibility-v4/prepare_b.py"] = "b" * 64
    else:
        p.plan["output_root"] = "runs/feasibility-hard-v4"
    with pytest.raises(ValueError):
        p.module.load_plan(p.seal())


def test_current_public_executable_drift_is_rejected(public_plan):
    p = public_plan
    (p.here / "checkpoint_b.py").write_text("changed executable\n")
    with pytest.raises(ValueError, match="implementation"):
        p.module.load_plan(p.digest)
    assert p.seen == []


def test_plan_protocol_must_equal_public_freeze(public_plan):
    p = public_plan
    p.plan["protocol_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="protocol"):
        p.module.load_plan(p.seal())


@pytest.fixture
def controller(public_plan, monkeypatch):
    p = public_plan
    module = importlib.import_module("prepare_b")
    monkeypatch.setattr(module, "_BASE", p.root)
    root = p.root / p.module.PUBLIC_ROOT
    root.mkdir(parents=True)
    dataset = {"roster_sha256": "b" * 64, "public_problems_sha256": "c" * 64}
    dataset_digest = _write(module, root / "dataset.json", dataset)
    protocol_digest = module.prepare.hard_dev._file_sha(p.here / "PROTOCOL.md")
    for name in module._EXPORTS:
        (root / name).write_text(f"synthetic X export {name}\n")
    for name in module._GRADERS:
        (p.here / name).write_text(f"synthetic grader {name}\n")
    receipt = {
        "run_id": module.prepare.RUN_ID, "dataset_sha256": dataset_digest,
        "protocol_sha256": protocol_digest, "gate_min_partial": 6,
        "x_export_sha256": {name: module.prepare.hard_dev._file_sha(root / name) for name in module._EXPORTS},
        "grader_sha256": {name: module.prepare.hard_dev._file_sha(p.here / name) for name in module._GRADERS},
    }
    binding = {
        "run_id": module.prepare.RUN_ID, "dataset_version": module.prepare.DATASET_VERSION,
        "dataset_sha256": dataset_digest, "plan_sha256": protocol_digest,
    }
    transcripts = {}
    grades = []
    for i, problem in enumerate(p.public):
        code = f'class Solution:\n    def solve(self, x):\n        return "INCUMBENT_SECRET_{i}"\n'
        status, passed = ("strict_partial", 2) if i < 11 else ("full", 4)
        if i == 27:
            status, passed = "zero", 0
        elif i == 28:
            code, status, passed = "def invalid(:", "parse_error", None
        elif i == 29:
            code, status, passed = None, "no_final_code", None
        key = f"qwen|{problem.id}|0"
        transcripts[key] = {"final_code": code}
        grades.append({
            "problem_id": problem.id, "transcript_key": key,
            "code_sha256": sha256_text(normalize(code)) if passed is not None else None,
            "n_hidden": 4, "n_pass": passed, "grade_status": status,
            "status_counts": {"pass": passed or 0, "fail": 4 - passed if passed is not None else 0,
                              "timeout": 0, "error": 0},
        })
    grade_counts = Counter(row["grade_status"] for row in grades)
    result = {
        "action": "grade-a", "binding": binding, "input_receipt": module._RECEIPT.as_posix(),
        "input_receipt_sha256": "", "grader_sha256": receipt["grader_sha256"],
        "x_export_sha256": receipt["x_export_sha256"], "grades": grades,
        "summary": {
            "n_problems": 30, "n_scored": 28,
            "grade_status_counts": {status: grade_counts[status] for status in module._GRADE_STATUSES},
            "status_counts": {status: sum(row["status_counts"][status] for row in grades)
                              for status in module._CASE_STATUSES},
        },
        "eligible_problem_ids": [problem.id for problem in p.public[:11]],
        "strict_partial_gate": {"minimum": 6, "observed": 11, "passed": True, "outcome": "pass"},
        "stages": {"grade_a": "complete", "b_generation": "unmeasured", "b_grading_selection": "unmeasured",
                   "scoring_d": "unmeasured", "scoring_a_b": "unmeasured"},
        "downstream_authorized": False,
    }
    provenance = {
        "run_id": module.prepare.RUN_ID, "dataset_version": module.prepare.DATASET_VERSION, "n_problems": 30,
        "trusted_controller_dataset_sha256": dataset_digest, "protocol_sha256": protocol_digest, **dataset,
    }
    _write(module, p.here / "controller-receipt.json", provenance)

    def environment(directory, digest):
        assert directory == root and digest == dataset_digest
        return p.public, binding

    def completed(directory, problems, actual_binding, *, complete):
        assert directory == root and problems is p.public and actual_binding == binding and complete is True
        return transcripts

    monkeypatch.setattr(module.checkpoint_x, "_environment", environment)
    monkeypatch.setattr(module.checkpoint_x, "_transcripts", completed)
    state = SimpleNamespace(module=module, root=root, public_plan=p, receipt=receipt, result=result,
                            transcripts=transcripts, provenance=provenance)

    def seal():
        receipt_digest = _write(module, p.root / module._RECEIPT, receipt)
        monkeypatch.setattr(p.module, "GRADE_RECEIPT_SHA256", receipt_digest)
        result["input_receipt_sha256"] = receipt_digest
        result_digest = _write(module, p.root / module._RESULT, result)
        monkeypatch.setattr(p.module, "GRADE_RESULT_SHA256", result_digest)

    state.seal = seal
    seal()
    # The public-plan fixture is irrelevant to controller creation; start absent.
    p.path.unlink()
    return state


def test_controller_creates_only_complete_id_projection_and_identical_repeat(controller):
    p = controller
    path = p.module.prepare_b()
    first = path.read_bytes()
    plan = json.loads(first)
    assert plan["eligible_problem_ids"] == [problem.id for problem in p.public_plan.public[:11]]
    assert set(plan["implementation_sha256"]) == set(p.module.b_plan.IMPLEMENTATION_PATHS)
    for forbidden in (b"INCUMBENT_SECRET", b'"grades"', b'"n_pass"', b'"n_hidden"', b'"status_counts"'):
        assert forbidden not in first
    assert p.module.prepare_b() == path and path.read_bytes() == first
    assert not (p.public_plan.root / p.module.b_plan.OUTPUT_ROOT).exists()


@pytest.mark.parametrize("change", [
    "missing_x", "duplicate_grade", "grade_order", "zero_as_partial", "full_as_partial", "pass_accounting",
    "unscored_accounting", "boolean_count", "code_hash", "eligibility_subset", "summary", "gate", "binding",
])
def test_controller_reconciles_all_attempts_strict_scores_and_gate_before_publishing(controller, change):
    p = controller
    if change == "missing_x":
        p.transcripts.pop(next(iter(p.transcripts)))
    elif change == "duplicate_grade":
        p.result["grades"][-1] = deepcopy(p.result["grades"][0])
    elif change == "grade_order":
        p.result["grades"].reverse()
    elif change == "zero_as_partial":
        p.result["grades"][27]["grade_status"] = "strict_partial"
    elif change == "full_as_partial":
        p.result["grades"][11]["grade_status"] = "strict_partial"
    elif change == "pass_accounting":
        p.result["grades"][0]["status_counts"]["fail"] = 0
    elif change == "unscored_accounting":
        p.result["grades"][29]["n_pass"] = 0
    elif change == "boolean_count":
        p.result["grades"][0]["status_counts"]["error"] = False
    elif change == "code_hash":
        p.result["grades"][0]["code_sha256"] = "0" * 64
    elif change == "eligibility_subset":
        p.result["eligible_problem_ids"].pop()
    elif change == "summary":
        p.result["summary"]["n_scored"] -= 1
    elif change == "gate":
        p.result["strict_partial_gate"]["observed"] = 10
    else:
        p.result["binding"]["dataset_sha256"] = "d" * 64
    p.seal()
    with pytest.raises(ValueError):
        p.module.prepare_b()
    assert not p.public_plan.path.exists()


@pytest.mark.parametrize("change", ["receipt_sha", "result_sha", "export_pin", "grader_pin", "controller_provenance"])
def test_controller_rejects_untrusted_or_stale_provenance_before_publishing(controller, change):
    p = controller
    if change == "receipt_sha":
        (p.public_plan.root / p.module._RECEIPT).write_text("{}\n")
    elif change == "result_sha":
        (p.public_plan.root / p.module._RESULT).write_text("{}\n")
    elif change == "export_pin":
        (p.root / "transcripts.jsonl").write_text("changed X export\n")
    elif change == "grader_pin":
        (p.public_plan.here / "grade_a.py").write_text("changed grader\n")
    else:
        p.provenance["trusted_controller_dataset_sha256"] = "d" * 64
        _write(p.module, p.public_plan.here / "controller-receipt.json", p.provenance)
    with pytest.raises(ValueError):
        p.module.prepare_b()
    assert not p.public_plan.path.exists()


def test_controller_refuses_to_replace_different_existing_manifest(controller):
    p = controller
    p.public_plan.path.write_text("previous different stage manifest\n")
    before = p.public_plan.path.read_bytes()
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        p.module.prepare_b()
    assert p.public_plan.path.read_bytes() == before
