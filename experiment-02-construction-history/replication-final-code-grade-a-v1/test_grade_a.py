"""Synthetic-only consumer-visible boundaries; never open or grade study data."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def grader(tmp_path, monkeypatch):
    path = Path(__file__).with_name("grade_a.py")
    spec = importlib.util.spec_from_file_location("synthetic_grade_a_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_HERE", tmp_path)
    return module


@pytest.fixture
def stage(grader, monkeypatch):
    roster = [{"id": f"synthetic-{index:02}", "difficulty": "hard", "split": "pilot_pool"} for index in range(59)]
    public = [{"id": row["id"], "func_name": "solve"} for row in roster]
    candidates = [{"problem_id": row["id"], "transcript_key": f"qwen|{row['id']}|0",
                   "code_sha256": "c" * 64, "candidate_status": "ready"} for row in roster]
    inputs = {"snapshot": {"binding": grader._binding(), "upstream_implementation_sha256": {
        "src/exp02/sandbox.py": "b" * 64}}, "grader_sha256": {"grade_a.py": "a" * 64, "private_suites.py": "d" * 64},
        "candidates": candidates}
    codes = {row["id"]: row["id"] for row in roster}
    monkeypatch.setattr(grader, "_inputs", lambda expected: (inputs, roster, public, codes))
    calls = []
    modes = {row["id"]: ["pass", "pass"] for row in roster}
    modes[roster[0]["id"]] = ["pass", "fail"]

    def run(code, tests, func_name, **kwargs):
        calls.append((code, kwargs))
        mode = modes[code]
        if isinstance(mode, BaseException):
            raise mode
        results = tuple(SimpleNamespace(index=index, status=status, detail="PRIVATE-DETAIL")
                        for index, status in enumerate(mode))
        return SimpleNamespace(status="ok", results=results, n_total=len(tests), n_pass=mode.count("pass"))

    sandbox = SimpleNamespace(run=run, TestCase=lambda **kwargs: SimpleNamespace(**kwargs))

    def iter_suites(path, supplied_roster, supplied_public, *, expected_sha256):
        for row in reversed(roster):
            yield row["id"], "solve", [{"input": "0", "output": "0"}, {"input": "1", "output": "1"}]

    private = SimpleNamespace(iter_suites=iter_suites)
    monkeypatch.setattr(grader, "_load_source", lambda label, *args: sandbox if label == "sandbox" else private)
    preflight = {"pass": 1, "fail": 1, "timeout": 1,
                 "sandbox": {"version": "exp02-bwrap-lcb-v1", "namespaces": "--unshare-all", "python_flags": ["-I", "-S"]}}
    monkeypatch.setattr(grader, "_preflight", lambda runtime: preflight)
    return SimpleNamespace(inputs=inputs, roster=roster, public=public, candidates=candidates,
                           codes=codes, calls=calls, modes=modes, sandbox=sandbox, private=private, digest="e" * 64)


def test_complete_result_preserves_roster_and_all_strict_partials_without_minimum(grader, stage):
    answer = grader.grade(expected_stage_sha256=stage.digest)
    result = grader._json(grader._HERE / "result.json")
    assert [row["problem_id"] for row in result["grades"]] == [row["id"] for row in stage.roster]
    assert answer["eligible_problem_ids"] == [stage.roster[0]["id"]]
    assert answer["downstream"] == {"P": 1, "Q": None, "qwen_nominal_starts": 15,
                                    "ministral_nominal_starts": 15, "total_nominal_starts": 30,
                                    "minimum_partial_gate": None, "later_actions_authorized": False}
    assert result["summary"]["n_hidden"] == 118
    assert result["summary"]["n_cases_evaluated"] == 118
    assert result["summary"]["grade_status_counts"]["full"] == 58
    assert result["summary"]["grade_status_counts"]["strict_partial"] == 1
    assert result["summary"]["status_counts"] == {"pass": 117, "fail": 1, "timeout": 0, "error": 0}
    assert all(kwargs == {"per_test_timeout_s": 6.0, "memory_mb": 1024} for _, kwargs in stage.calls)
    for path in grader._HERE.iterdir():
        assert "PRIVATE-DETAIL" not in path.read_text()
        assert '"input"' not in path.read_text()
        assert '"output"' not in path.read_text()


def test_missing_and_parse_error_have_no_bogus_zero_grade(grader, stage):
    for candidate, status in zip(stage.candidates[:2], ("no_final_code", "parse_error"), strict=True):
        candidate.update(candidate_status=status, code_sha256=None)
        del stage.codes[candidate["problem_id"]]
    grader.grade(expected_stage_sha256=stage.digest)
    result = grader._json(grader._HERE / "result.json")
    assert result["summary"]["n_scored"] == 57
    assert result["summary"]["grade_status_counts"]["no_final_code"] == 1
    assert result["summary"]["grade_status_counts"]["parse_error"] == 1
    assert result["summary"]["grade_status_counts"]["zero"] == 0
    for row in result["grades"][:2]:
        assert row["n_pass"] is None and row["code_sha256"] is None
        assert row["n_hidden"] == 2 and sum(row["status_counts"].values()) == 0


def test_unique_gate_blocks_second_execution(grader, stage):
    grader.grade(expected_stage_sha256=stage.digest)
    old_calls = len(stage.calls)
    with pytest.raises(grader.Refusal, match="already spent"):
        grader.grade(expected_stage_sha256=stage.digest)
    assert len(stage.calls) == old_calls


def test_preflight_failure_does_not_consume_attempt_or_touch_private_suites(grader, stage, monkeypatch):
    def refused(runtime):
        raise RuntimeError("synthetic preflight failure")

    def private_access(*args, **kwargs):
        pytest.fail("private source was read before synthetic sandbox acceptance")

    monkeypatch.setattr(grader, "_preflight", refused)
    stage.private.iter_suites = private_access
    with pytest.raises(RuntimeError):
        grader.grade(expected_stage_sha256=stage.digest)
    assert not (grader._HERE / "attempt.json").exists()
    assert stage.calls == []


def test_infrastructure_failure_retains_other_completed_jobs_without_zero_or_certificate(grader, stage):
    stage.modes[stage.roster[-1]["id"]] = RuntimeError("PRIVATE-EXCEPTION expected=secret")
    with pytest.raises(grader.Refusal) as failure:
        grader.grade(expected_stage_sha256=stage.digest)
    assert "PRIVATE" not in str(failure.value)
    assert not (grader._HERE / "result.json").exists()
    receipt = grader._json(grader._HERE / "failure.json")
    assert receipt["status"] == "operational_failure" and receipt["certified"] is False
    assert receipt["eligible_problem_ids"] == []
    assert receipt["summary"]["grade_status_counts"]["operational_failure"] == 1
    assert receipt["summary"]["grade_status_counts"]["zero"] == 0
    assert receipt["summary"]["n_scored"] == 7
    assert receipt["n_unfinished"] == 51
    assert "PRIVATE" not in (grader._HERE / "ledger.jsonl").read_text()
    with pytest.raises(grader.Refusal, match="already spent"):
        grader.grade(expected_stage_sha256=stage.digest)


def test_trailing_private_source_failure_never_publishes_eligibility(grader, stage):
    original = stage.private.iter_suites

    def corrupted(*args, **kwargs):
        yield from original(*args, **kwargs)
        raise ValueError("PRIVATE trailing source authentication failure")

    stage.private.iter_suites = corrupted
    with pytest.raises(grader.Refusal):
        grader.grade(expected_stage_sha256=stage.digest)
    assert (grader._HERE / "attempt.json").exists()
    assert not (grader._HERE / "result.json").exists()
    assert not (grader._HERE / "result-receipt.json").exists()
    failure = grader._json(grader._HERE / "failure.json")
    assert failure["eligible_problem_ids"] == [] and failure["certified"] is False
    assert failure["summary"]["n_problems"] == 56


def test_read_only_verify_recomputes_counts_and_eligibility_without_execution(grader, stage, monkeypatch):
    answer = grader.grade(expected_stage_sha256=stage.digest)

    def no_execution(*args, **kwargs):
        pytest.fail("read-only verify imported or executed a sandbox/private suite")

    monkeypatch.setattr(grader, "_load_source", no_execution)
    verified = grader.verify(expected_stage_sha256=stage.digest, expected_result_sha256=answer["result_sha256"])
    assert verified["candidate_execution_performed"] is False
    assert verified["eligible_problem_ids"] == [stage.roster[0]["id"]]
    assert len(stage.calls) == 59
    result = grader._json(grader._HERE / "result.json")
    result["eligible_problem_ids"] = []
    (grader._HERE / "result.json").write_bytes(grader._bytes(result))
    with pytest.raises(grader.Refusal, match="classification or eligibility"):
        grader.verify(expected_stage_sha256=stage.digest)


@pytest.mark.parametrize("mutation", ["counts", "order", "duplicate", "receipt"])
def test_verify_rejects_mutated_aggregate_artifacts(grader, stage, mutation):
    grader.grade(expected_stage_sha256=stage.digest)
    if mutation == "order":
        result = grader._json(grader._HERE / "result.json")
        result["grades"].reverse()
        (grader._HERE / "result.json").write_bytes(grader._bytes(result))
    elif mutation == "receipt":
        receipt = grader._json(grader._HERE / "result-receipt.json")
        receipt["result_sha256"] = "f" * 64
        (grader._HERE / "result-receipt.json").write_bytes(grader._bytes(receipt))
    else:
        ledger = grader._HERE / "ledger.jsonl"
        lines = ledger.read_text().splitlines()
        if mutation == "duplicate":
            lines[-1] = lines[0]
        else:
            row = json.loads(lines[0])
            row["status_counts"]["pass"] = True
            lines[0] = json.dumps(row)
        ledger.write_text("\n".join(lines) + "\n")
    with pytest.raises(grader.Refusal):
        grader.verify(expected_stage_sha256=stage.digest)


def test_atomic_create_does_not_overwrite_or_follow_links(grader, tmp_path):
    target = tmp_path / "immutable.json"
    grader._create(target, {"original": True})
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        grader._create(target, {"replacement": True})
    assert target.read_bytes() == before
    alias = tmp_path / "alias.json"
    alias.symlink_to(target)
    with pytest.raises(grader.Refusal):
        grader._create(alias, {"replacement": True})
    assert target.read_bytes() == before


def test_normalized_retained_code_is_hashed_without_executing_it(grader):
    import ast

    roster = [{"id": "synthetic"}, {"id": "broken"}, {"id": "missing"}]
    code = "raise RuntimeError('must not execute')\n# removed by normalization\n"
    transcripts = {
        "synthetic": {"key": "qwen|synthetic|0", "final_code": code},
        "broken": {"key": "qwen|broken|0", "final_code": "class :"},
        "missing": {"key": "qwen|missing|0", "final_code": None},
    }
    canonical = ast.unparse(ast.parse(code))
    manifest, codes = grader._candidates(roster, transcripts, lambda text: ast.unparse(ast.parse(text)))
    assert manifest[0]["code_sha256"] == grader._sha(canonical.encode("utf-8"))
    assert codes == {"synthetic": canonical}
    assert [row["candidate_status"] for row in manifest] == ["ready", "parse_error", "no_final_code"]
    assert manifest[1]["code_sha256"] is None


def test_private_exception_is_not_formatted_by_cli(grader, monkeypatch, capsys):
    def private_failure(**kwargs):
        raise ValueError("PRIVATE candidate or expected data")

    monkeypatch.setattr(grader, "grade", private_failure)
    assert grader.main(["--grade", "--expect-stage-sha256", "a" * 64]) == 2
    output = capsys.readouterr()
    assert "PRIVATE" not in output.out + output.err
    assert json.loads(output.out) == {"status": "refused", "reason": "integrity_or_operational_failure", "certified": False}


def test_frozen_source_loader_ignores_bare_module_collisions(grader, tmp_path, monkeypatch):
    source = tmp_path / "synthetic_helper.py"
    source.write_text("answer = 42\n")
    foreign = SimpleNamespace(answer="foreign")
    monkeypatch.setitem(sys.modules, "private_suites", foreign)
    loaded = grader._load_source("private", source, grader._file_sha(source))
    assert loaded.answer == 42
    assert sys.modules["private_suites"] is foreign
    source.write_text("answer = 'changed'\n")
    with pytest.raises(grader.Refusal, match="Pinned source changed"):
        grader._load_source("private", source, grader._sha(b"answer = 42\n"))


def test_prepare_never_publishes_a_freeze_if_sources_change_during_verification(grader, monkeypatch):
    state = {"changed": False}
    monkeypatch.setattr(grader, "_source_hashes", lambda: {"grade_a.py": "a" * 64, "private_suites.py": "b" * 64})
    monkeypatch.setattr(grader, "_snapshot", lambda: {"implementation": "changed" if state["changed"] else "original"})

    def verify_upstream():
        state["changed"] = True
        return {"verified": True}

    monkeypatch.setattr(grader, "_upstream_verification", verify_upstream)
    with pytest.raises(grader.Refusal, match="changed during upstream verification"):
        grader.prepare()
    assert not (grader._HERE / "inputs.json").exists()
    assert not (grader._HERE / "attempt.json").exists()


def test_stage_digest_mismatch_refuses_before_loading_any_helper(grader, monkeypatch):
    monkeypatch.setattr(grader, "_file_sha", lambda path: "b" * 64)

    def no_helper(*args, **kwargs):
        pytest.fail("an untrusted stage imported a helper")

    monkeypatch.setattr(grader, "_load_source", no_helper)
    with pytest.raises(grader.Refusal, match="controller-held stage digest"):
        grader._inputs("a" * 64)
