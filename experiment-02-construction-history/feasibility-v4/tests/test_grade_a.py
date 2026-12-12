"""Synthetic-only consumer boundaries for the separately authorized private A grade."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from exp02 import sandbox
from exp02.common import sha256_file, sha256_text
from exp02.normalize import normalize


V4 = Path(__file__).resolve().parents[1]


@pytest.fixture
def grader(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_grade_a", V4 / "grade_a.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    here = tmp_path / "feasibility-v4"
    stage = here / "operations" / "grade-a"
    stage.mkdir(parents=True)
    root = tmp_path / "runs" / module.checkpoint_x.RUN_ID
    root.mkdir(parents=True)
    public = [SimpleNamespace(id=f"problem-{i}", func_name="solve") for i in range(30)]
    roster = [{"id": problem.id} for problem in public]
    (root / "roster.json").write_text(json.dumps(roster))
    (root / "dataset.json").write_text(json.dumps({"source": {"source_sha256": {"synthetic.jsonl": "a" * 64}}}))
    for name in module._EXPORTS:
        (root / name).write_text("synthetic export\n")
    for name in module._GRADERS:
        (here / name).write_text("synthetic grader pin\n")
    protocol = here / "PROTOCOL.md"
    protocol.write_text("synthetic protocol\n")
    monkeypatch.setattr(module, "_HERE", here)
    monkeypatch.setattr(module, "_ROOT", root)
    monkeypatch.setattr(module.checkpoint_x, "PROTOCOL", protocol)
    events, batches, responses = [], [], {}
    rows = {f"qwen|{p.id}|0": {"key": f"qwen|{p.id}|0", "final_code": None} for p in public}
    binding = {"run_id": module.checkpoint_x.RUN_ID, "dataset_version": "synthetic-v4",
               "dataset_sha256": sha256_file(root / "dataset.json"), "plan_sha256": sha256_file(protocol)}
    monkeypatch.setattr(module, "_RAW_DIR", tmp_path / "raw")

    def environment(directory, digest):
        assert directory == root and digest == binding["dataset_sha256"]
        events.append("environment")
        return public, binding

    def transcripts(directory, problems, actual_binding, *, complete):
        assert directory == root and problems is public and actual_binding == binding and complete is True
        events.append("transcripts")
        return rows

    def suites(raw, actual_roster, problems, hashes):
        assert actual_roster == roster and problems is public and hashes == {"synthetic.jsonl": "a" * 64}
        assert events[:3] == ["environment", "transcripts", "smoke"]
        events.append("suites")
        for problem in reversed(public):
            yield problem.id, "solve", [{"input": "PRIVATE_INPUT", "output": "PRIVATE_OUTPUT"}] * 4
        events.append("exhausted")

    def run_many(jobs, *, workers, per_test_timeout_s, memory_mb):
        assert workers == 8 and per_test_timeout_s == 6.0 and memory_mb == 1024
        assert "smoke" in events
        batches.append(len(jobs))
        return [responses[code] for code, _, _ in jobs]

    monkeypatch.setattr(module.checkpoint_x, "_environment", environment)
    monkeypatch.setattr(module.checkpoint_x, "_transcripts", transcripts)
    monkeypatch.setattr(module.checkpoint_x, "_sandbox_preflight", lambda: events.append("smoke"))
    private = SimpleNamespace(iter_suites=suites)
    monkeypatch.setitem(sys.modules, "private_suites", private)
    monkeypatch.setattr(module.sandbox, "run_many", run_many)
    receipt = {
        "run_id": module.checkpoint_x.RUN_ID, "dataset_sha256": binding["dataset_sha256"],
        "protocol_sha256": binding["plan_sha256"], "gate_min_partial": 6,
        "x_export_sha256": {name: sha256_file(root / name) for name in module._EXPORTS},
        "grader_sha256": {name: sha256_file(here / name) for name in module._GRADERS},
    }
    state = SimpleNamespace(module=module, root=root, here=here, stage=stage, rows=rows, public=public,
                            receipt=receipt, events=events, batches=batches, private=private)

    def seal():
        (stage / "inputs.json").write_text(json.dumps(receipt))
        state.digest = sha256_file(stage / "inputs.json")

    def scored(index, statuses, status="ok", code=None):
        code = code or f"class Solution:\n    def solve(self, value):\n        return {index}  # MODEL_SOURCE\n"
        rows[f"qwen|problem-{index}|0"]["final_code"] = code
        responses[normalize(code)] = sandbox.RunResult(
            status, tuple(sandbox.TestResult(i, value, "PRIVATE_DIAGNOSTIC") for i, value in enumerate(statuses)),
            statuses.count("pass"), len(statuses),
        )

    state.seal, state.scored = seal, scored
    seal()
    return state


def test_scientific_boundaries_and_sanitized_output(grader):
    p = grader
    p.scored(0, ["pass"] * 4)
    p.scored(1, ["pass", "fail", "timeout", "error"])
    p.scored(2, ["fail", "timeout", "error", "fail"])
    p.rows["qwen|problem-3|0"]["final_code"] = "def broken(:"
    p.scored(5, ["error"] * 4, "syntax_error", "return 1")
    p.scored(6, ["error"] * 4, "load_error")
    p.scored(7, ["error"] * 4, "no_entrypoint")
    result = p.module.grade_a(expected_stage_sha256=p.digest)
    grades = result["grades"]
    assert [row["grade_status"] for row in grades[:8]] == [
        "full", "strict_partial", "zero", "parse_error", "no_final_code", "zero", "zero", "zero",
    ]
    assert [row["n_pass"] for row in grades[:8]] == [4, 1, 0, None, None, 0, 0, 0]
    assert grades[1]["status_counts"] == {"pass": 1, "fail": 1, "timeout": 1, "error": 1}
    assert grades[5]["status_counts"] == {"pass": 0, "fail": 0, "timeout": 0, "error": 4}
    assert grades[5]["code_sha256"] == sha256_text(normalize("return 1"))
    assert grades[3]["code_sha256"] is None and grades[4]["code_sha256"] is None
    assert grades[0]["code_sha256"] == sha256_text(normalize(p.rows["qwen|problem-0|0"]["final_code"]))
    assert grades[0]["transcript_key"] == "qwen|problem-0|0" and grades[0]["n_hidden"] == 4
    assert result["summary"]["n_scored"] == 6 and result["input_receipt_sha256"] == p.digest
    persisted = (p.stage / "result.json").read_text()
    assert json.loads(persisted) == result
    for forbidden in ("PRIVATE_INPUT", "PRIVATE_OUTPUT", "PRIVATE_DIAGNOSTIC", "MODEL_SOURCE", "class Solution", "def broken"):
        assert forbidden not in persisted


@pytest.mark.parametrize("n_partial,passed", [(5, False), (6, True)])
def test_six_partial_gate_not_five_and_no_downstream_authorization(grader, n_partial, passed):
    p = grader
    for index in range(n_partial):
        p.scored(index, ["pass", "fail", "fail", "fail"])
    result = p.module.grade_a(expected_stage_sha256=p.digest)
    assert result["eligible_problem_ids"] == [f"problem-{i}" for i in range(n_partial)]
    assert result["strict_partial_gate"] == {
        "minimum": 6, "observed": n_partial, "passed": passed, "outcome": "pass" if passed else "stop",
    }
    assert result["downstream_authorized"] is False
    assert all(value == "unmeasured" for key, value in result["stages"].items() if key != "grade_a")


def test_bounded_batches_and_source_order_do_not_change_roster_order(grader):
    p = grader
    for index in range(30):
        p.scored(index, ["pass", "fail", "timeout", "error"])
    result = p.module.grade_a(expected_stage_sha256=p.digest)
    assert p.batches == [8, 8, 8, 6] and p.events[-1] == "exhausted"
    assert [row["problem_id"] for row in result["grades"]] == [problem.id for problem in p.public]


@pytest.mark.parametrize("failure", ["transcripts", "smoke", "sandbox", "exhaustion"])
def test_operational_failures_publish_no_gate_and_cli_hides_diagnostics(grader, monkeypatch, capsys, failure):
    p = grader

    def abort(*args, **kwargs):
        raise RuntimeError("PRIVATE_OPERATIONAL_DIAGNOSTIC")

    if failure == "transcripts":
        monkeypatch.setattr(p.module.checkpoint_x, "_transcripts", abort)
    elif failure == "smoke":
        monkeypatch.setattr(p.module.checkpoint_x, "_sandbox_preflight", abort)
    else:
        for index in range(30):
            p.scored(index, ["pass", "fail", "fail", "fail"])
        if failure == "sandbox":
            monkeypatch.setattr(p.module.sandbox, "run_many", abort)
        else:
            original = p.private.iter_suites

            def bad_tail(*args):
                yield from original(*args)
                abort()

            monkeypatch.setattr(p.private, "iter_suites", bad_tail)
    assert p.module.main(["--expect-stage-sha256", p.digest]) == 1
    assert not (p.stage / "result.json").exists()
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "grade-a aborted\n"
    if failure in {"transcripts", "smoke"}:
        assert "suites" not in p.events and p.batches == []
    if failure == "exhaustion":
        assert p.batches == [8, 8, 8]


@pytest.mark.parametrize("tamper", ["expected_hash", "receipt_bytes", "grader", "export", "gate", "duplicate_field"])
def test_input_authentication_rejects_before_any_grading(grader, tamper):
    p = grader
    digest = p.digest
    if tamper == "expected_hash":
        digest = "0" * 64
    elif tamper == "receipt_bytes":
        with (p.stage / "inputs.json").open("a") as handle:
            handle.write("\n")
    elif tamper == "grader":
        (p.here / "grade_a.py").write_text("changed grader")
    elif tamper == "export":
        (p.root / "transcripts.jsonl").write_text("changed export")
    elif tamper == "gate":
        p.receipt["gate_min_partial"] = 5
        p.seal()
        digest = p.digest
    else:
        path = p.stage / "inputs.json"
        path.write_text(path.read_text()[:-1] + ', "gate_min_partial": 6}')
        digest = sha256_file(path)
    with pytest.raises(ValueError):
        p.module.grade_a(expected_stage_sha256=digest)
    assert p.events == [] and not (p.stage / "result.json").exists()


def test_existing_result_is_never_regraded_or_replaced(grader):
    p = grader
    path = p.stage / "result.json"
    path.write_bytes(b"existing result\n")
    with pytest.raises(FileExistsError):
        p.module.grade_a(expected_stage_sha256=p.digest)
    assert path.read_bytes() == b"existing result\n" and p.events == []
