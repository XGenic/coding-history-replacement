"""Synthetic-only authentication, once-only execution and publication boundaries."""

from concurrent.futures import ThreadPoolExecutor
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from threading import Barrier
from types import SimpleNamespace

import pytest

from exp02 import sandbox
from exp02.common import sha256_file, sha256_text
from exp02.normalize import normalize


V4 = Path(__file__).resolve().parents[1]


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def grader(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_grade_b", V4 / "grade_b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    here = tmp_path / "feasibility-v4"
    stage = here / "operations" / "grade-b"
    stage.mkdir(parents=True)
    root = tmp_path / "runs" / module.checkpoint_x.RUN_ID
    b_root = tmp_path / "runs" / module.checkpoint_b.RUN_ID
    root.mkdir(parents=True)
    b_root.mkdir(parents=True)
    public = [SimpleNamespace(id=f"problem-{i}", func_name="solve") for i in range(11)]
    roster = [{"id": f"problem-{i}"} for i in range(30)]
    _write_json(root / "roster.json", roster)
    dataset = {"roster_sha256": sha256_file(root / "roster.json"),
               "source": {"source_sha256": {"synthetic.jsonl": "a" * 64}}}
    _write_json(root / "dataset.json", dataset)
    for name in module._IMPLEMENTATIONS:
        (here / name).write_text(f"synthetic implementation {name}\n")
    for name in module.checkpoint_b.PUBLIC_FILES:
        (b_root / name).write_text("synthetic public export\n")
    monkeypatch.setattr(module, "_HERE", here)
    monkeypatch.setattr(module, "_ROOT", root)
    monkeypatch.setattr(module, "_B_ROOT", b_root)
    monkeypatch.setattr(module, "_RAW_DIR", tmp_path / "raw")
    a_codes = {row["id"]: normalize(f"class Solution:\n    def solve(self, value):\n        return {-1000-i}\n")
               for i, row in enumerate(roster)}
    a_grades = [{
        "problem_id": row["id"], "transcript_key": f"qwen|{row['id']}|0",
        "code_sha256": sha256_text(a_codes[row["id"]]), "n_pass": 2 if i < 11 else 4,
        "n_hidden": 4, "status_counts": {"pass": 2 if i < 11 else 4, "fail": 2 if i < 11 else 0,
                                           "timeout": 0, "error": 0},
        "grade_status": "strict_partial" if i < 11 else "full",
    } for i, row in enumerate(roster)]
    pool = {(problem.id, index): {
        "problem_id": problem.id, "sample_index": index,
        "source_model": "qwen" if index < 15 else "ministral", "code": None, "code_sha256": None,
    } for problem in public for index in range(30)}
    state = SimpleNamespace(module=module, here=here, stage=stage, root=root, b_root=b_root,
                            public=public, roster=roster, dataset=dataset, a_codes=a_codes,
                            a_grades=a_grades, pool=pool, events=[], batches=[], responses={},
                            suite_sizes={}, selection_calls=[])

    def seal_receipt():
        _write_json(stage / "inputs.json", state.receipt)
        state.digest = sha256_file(stage / "inputs.json")

    def seal_verifier():
        _write_json(here / module._B_VERIFY_PATH, state.verified)
        digest = sha256_file(here / module._B_VERIFY_PATH)
        monkeypatch.setattr(module, "_B_VERIFY_SHA256", digest)
        state.receipt["b_verify_sha256"] = digest
        seal_receipt()

    def seal():
        for model in module.checkpoint_b.SOURCES:
            rows = [pool[problem.id, index] for problem in public
                    for index in module.checkpoint_b.SOURCE_INDICES[model]]
            (b_root / f"bpool-{model}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        implementations = {name: sha256_file(here / name) for name in module._IMPLEMENTATIONS}
        prior_receipt = {
            "run_id": module.checkpoint_x.RUN_ID, "dataset_sha256": sha256_file(root / "dataset.json"),
            "protocol_sha256": "d" * 64, "gate_min_partial": 6,
            "x_export_sha256": {name: "e" * 64 for name in module.grade_a._EXPORTS},
            "grader_sha256": {name: implementations[name] for name in module.grade_a._GRADERS},
        }
        a_stage = here / "operations" / "grade-a"
        _write_json(a_stage / "inputs.json", prior_receipt)
        state.prior_receipt = prior_receipt
        prior = {
            "action": "grade-a", "binding": {
                "run_id": module.checkpoint_x.RUN_ID, "dataset_version": "synthetic-v4",
                "dataset_sha256": prior_receipt["dataset_sha256"], "plan_sha256": "d" * 64,
            }, "input_receipt": "feasibility-v4/operations/grade-a/inputs.json",
            "input_receipt_sha256": sha256_file(a_stage / "inputs.json"),
            "grader_sha256": prior_receipt["grader_sha256"],
            "x_export_sha256": prior_receipt["x_export_sha256"], "grades": a_grades,
            "eligible_problem_ids": [problem.id for problem in public],
            "strict_partial_gate": {"minimum": 6, "observed": 11, "passed": True, "outcome": "pass"},
            "downstream_authorized": False,
        }
        _write_json(a_stage / "result.json", prior)
        state.prior = prior
        state.plan = {
            "run_id": module.checkpoint_b.RUN_ID, "dataset_version": "synthetic-v4",
            "dataset_sha256": prior_receipt["dataset_sha256"], "protocol_sha256": "d" * 64,
            "grade_result_sha256": sha256_file(a_stage / "result.json"),
            "grade_receipt_sha256": sha256_file(a_stage / "inputs.json"),
            "eligible_problem_ids": [problem.id for problem in public],
        }
        plan_path = here / "operations" / "checkpoint-b" / "plan.json"
        _write_json(plan_path, state.plan)
        plan_digest = sha256_file(plan_path)
        monkeypatch.setattr(module, "_B_PLAN_SHA256", plan_digest)
        state.verified = {
            "action": "verify-complete", "binding": {
                "run_id": module.checkpoint_b.RUN_ID, "dataset_sha256": state.plan["dataset_sha256"],
                "protocol_sha256": "d" * 64, "stage_sha256": plan_digest,
            }, "sources": {model: {"expected": 165, "completed": 165, "pending": 0, "export_ready": True}
                           for model in module.checkpoint_b.SOURCES},
            "sha256": {name: sha256_file(b_root / name) for name in module.checkpoint_b.PUBLIC_FILES},
        }
        state.fresh = json.loads(json.dumps(state.verified))
        state.receipt = {
            "action": "grade-b", "b_plan_sha256": plan_digest, "b_verify_sha256": None,
            "a_result_sha256": state.plan["grade_result_sha256"], "implementation_sha256": implementations,
        }
        seal_verifier()

    def add(problem_index, sample_index, n_pass, *, code=None, status="ok", statuses=None):
        pid = public[problem_index].id
        code = normalize(code or f"class Solution:\n    def solve(self, value):\n        return {problem_index * 30 + sample_index}\n")
        pool[pid, sample_index].update(code=code, code_sha256=sha256_text(code))
        statuses = statuses if statuses is not None else ["pass"] * n_pass + ["fail"] * (4 - n_pass)
        state.responses[code] = sandbox.RunResult(
            status, tuple(sandbox.TestResult(i, value, "PRIVATE_DIAGNOSTIC") for i, value in enumerate(statuses)),
            n_pass, 4,
        )
        return code

    def load_plan(digest):
        state.events.append("plan")
        actual = module._authenticated_json(here / "operations" / "checkpoint-b" / "plan.json", digest)
        assert actual == state.plan
        return actual, public

    def verify_complete(*, expected_stage_sha256):
        assert expected_stage_sha256 == module._B_PLAN_SHA256
        state.events.append("verify")
        return json.loads(json.dumps(state.fresh))

    def preflight():
        assert (stage / "reservation.json").is_file() and not (stage / "result.json").exists()
        state.events.append("smoke")

    def suites(raw, actual_roster, problems, hashes):
        assert raw == module._RAW_DIR and actual_roster == roster[:11] and problems is public
        assert hashes == dataset["source"]["source_sha256"] and "smoke" in state.events
        state.events.append("suites")
        for problem in reversed(public):
            yield problem.id, "solve", [{"input": "PRIVATE_INPUT", "output": "PRIVATE_OUTPUT"}] * state.suite_sizes.get(problem.id, 4)
        state.events.append("exhausted")

    def run_many(jobs, *, workers, per_test_timeout_s, memory_mb):
        assert workers == 8 and per_test_timeout_s == 6.0 and memory_mb == 1024
        assert "smoke" in state.events and not (stage / "result.json").exists()
        assert all(len(tests) == 4 and func_name == "solve" for _, tests, func_name in jobs)
        state.batches.append([code for code, _, _ in jobs])
        return [state.responses[code] for code, _, _ in jobs]

    def forbidden_transcripts(*args, **kwargs):
        pytest.fail("An authenticated prior grade must not rerun X transcript validation")

    selector = importlib.import_module("select_b")
    original_summarize = selector.summarize

    def summarize(a_by_id, rows):
        assert state.events[-1] == "exhausted"
        state.events.append("select")
        state.selection_calls.append((a_by_id, rows))
        return original_summarize(a_by_id, rows)

    private = SimpleNamespace(iter_suites=suites)
    monkeypatch.setattr(module.b_plan, "load_plan", load_plan)
    monkeypatch.setattr(module.checkpoint_b, "verify_complete", verify_complete)
    monkeypatch.setattr(module.checkpoint_x, "_sandbox_preflight", preflight)
    monkeypatch.setattr(module.checkpoint_x, "_transcripts", forbidden_transcripts)
    monkeypatch.setattr(module.sandbox, "run_many", run_many)
    monkeypatch.setattr(selector, "summarize", summarize)
    monkeypatch.setitem(sys.modules, "private_suites", private)
    state.seal, state.seal_receipt, state.seal_verifier, state.add = seal, seal_receipt, seal_verifier, add
    state.private, state.selector = private, selector
    seal()
    return state


def test_grade_once_per_problem_collapse_cross_source_duplicates_and_never_rerun_a(grader):
    p = grader
    for i, problem in enumerate(p.public):
        p.add(i, 0, 2, code=p.a_codes[problem.id])
        negative = p.add(i, 1, 0, code="class Solution:\n    def solve(self, value):\n        return 100\n")
        p.add(i, 2, 0, code=negative + "\n# same normalized code\n")
        positive = p.add(i, 4, 3, code="class Solution:\n    def solve(self, value):\n        return 200\n",
                         statuses=["pass", "pass", "pass", "timeout"])
        p.add(i, 5, 2, code=p.a_codes[problem.id])
        p.add(i, 15, 0, code=negative)
        p.add(i, 16, 0, status="no_entrypoint", statuses=["error"] * 4)
        p.add(i, 29, 3, code=positive, statuses=["pass", "pass", "pass", "timeout"])
    p.seal()
    result = p.module.grade_b(expected_stage_sha256=p.digest)
    rows = result["grades"]
    assert [(row["problem_id"], row["sample_index"]) for row in rows] == [
        (problem.id, index) for problem in p.public for index in range(30)]
    assert [len(batch) for batch in p.batches] == [8, 8, 8, 8, 1]
    executed = [code for batch in p.batches for code in batch]
    assert executed.count(negative) == 11 and executed.count(positive) == 11
    assert not set(p.a_codes.values()).intersection(executed)
    fields = {"problem_id", "sample_index", "b_id", "source_model", "code_sha256", "status",
              "canonical_sample_index", "n_pass", "n_hidden", "status_counts"}
    for offset in range(0, 330, 30):
        block = rows[offset:offset + 30]
        assert all(set(row) == fields and row["b_id"] == f"s{i:02d}" and row["n_hidden"] == 4
                   for i, row in enumerate(block))
        assert block[0]["status"] == block[5]["status"] == "incumbent_copy"
        assert block[0]["n_pass"] == block[5]["n_pass"] == 2
        assert block[0]["canonical_sample_index"] is None
        assert block[1]["status"] == block[4]["status"] == block[16]["status"] == "graded"
        assert block[1]["canonical_sample_index"] == 1 and block[1]["n_pass"] == 0
        assert block[2]["status"] == block[15]["status"] == "duplicate"
        assert block[2]["canonical_sample_index"] == block[15]["canonical_sample_index"] == 1
        assert block[2]["n_pass"] == block[15]["n_pass"] == 0
        assert block[29]["canonical_sample_index"] == 4 and block[29]["n_pass"] == 3
        assert block[4]["status_counts"] == {"pass": 3, "fail": 0, "timeout": 1, "error": 0}
        assert block[16]["status_counts"] == {"pass": 0, "fail": 0, "timeout": 0, "error": 4}
        assert block[3]["status"] == "unparseable" and block[3]["n_pass"] is None
        assert block[3]["code_sha256"] is None and block[3]["canonical_sample_index"] is None
        assert all(row["status_counts"] is None for row in block if row["status"] != "graded")
    assert result["selection"]["gate"]["passed"] is True
    assert result["downstream_authorized"] is False and result["input_receipt_sha256"] == p.digest
    assert p.events == ["plan", "verify", "smoke", "suites", "exhausted", "select"]
    assert len(p.selection_calls) == 1
    assert list(p.selection_calls[0][0]) == [problem.id for problem in p.public]
    assert {path.name for path in p.stage.iterdir()} == {"inputs.json", "reservation.json", "result.json"}
    persisted = (p.stage / "result.json").read_text()
    assert json.loads(persisted) == result
    for forbidden in ("PRIVATE_INPUT", "PRIVATE_OUTPUT", "PRIVATE_DIAGNOSTIC", "class Solution", "def solve"):
        assert forbidden not in persisted and forbidden not in (p.stage / "reservation.json").read_text()


@pytest.mark.parametrize("tamper", ["expected", "receipt_bytes", "duplicate_key", "action", "plan_pin",
                                     "verify_pin", "a_pin", "implementation", "missing_implementation"])
def test_stage_authentication_rejects_before_observing_any_checkpoint(grader, tamper):
    p = grader
    digest = p.digest
    if tamper == "expected":
        digest = "0" * 64
    elif tamper == "receipt_bytes":
        with (p.stage / "inputs.json").open("a") as handle:
            handle.write("\n")
    elif tamper == "duplicate_key":
        path = p.stage / "inputs.json"
        path.write_text(path.read_text()[:-1] + ', "action": "grade-b"}')
        digest = sha256_file(path)
    elif tamper == "implementation":
        (p.here / "grade_b.py").write_text("changed implementation")
    else:
        if tamper == "action":
            p.receipt["action"] = "grade-a"
        elif tamper == "plan_pin":
            p.receipt["b_plan_sha256"] = "0" * 64
        elif tamper == "verify_pin":
            p.receipt["b_verify_sha256"] = "0" * 64
        elif tamper == "a_pin":
            p.receipt["a_result_sha256"] = True
        else:
            del p.receipt["implementation_sha256"]["select_b.py"]
        p.seal_receipt()
        digest = p.digest
    with pytest.raises(ValueError):
        p.module.grade_b(expected_stage_sha256=digest)
    assert p.events == [] and p.batches == [] and not (p.stage / "reservation.json").exists()
    assert not (p.stage / "result.json").exists()


@pytest.mark.parametrize("name", ["attempts-qwen.jsonl", "attempts-ministral.jsonl", "bpool-qwen.jsonl",
                                  "bpool-ministral.jsonl", "server_props-qwen.json", "server_props-ministral.json"])
def test_fresh_verification_must_match_every_file_in_full_authenticated_receipt(grader, name):
    p = grader
    p.fresh["sha256"][name] = "0" * 64
    with pytest.raises(ValueError):
        p.module.grade_b(expected_stage_sha256=p.digest)
    assert p.events == ["plan", "verify"] and p.batches == []
    assert not (p.stage / "reservation.json").exists() and not (p.stage / "result.json").exists()


@pytest.mark.parametrize("tamper", ["plan_bytes", "verify_bytes", "missing_verify_file", "prior_result",
                                     "prior_receipt", "a_result_plan_pin", "roster", "pool", "n_hidden",
                                     "full_not_partial", "eleven_ids"])
def test_authenticated_plan_prior_grade_and_roster_fail_closed_before_reservation(grader, tamper):
    p = grader
    if tamper == "plan_bytes":
        path = p.here / "operations" / "checkpoint-b" / "plan.json"
    elif tamper == "verify_bytes":
        path = p.here / p.module._B_VERIFY_PATH
    elif tamper == "prior_result":
        path = p.here / "operations" / "grade-a" / "result.json"
    elif tamper == "prior_receipt":
        path = p.here / "operations" / "grade-a" / "inputs.json"
    elif tamper == "roster":
        path = p.root / "roster.json"
    elif tamper == "pool":
        path = p.b_root / "bpool-qwen.jsonl"
    else:
        path = None
    if path is not None:
        with path.open("a") as handle:
            handle.write("\n")
    elif tamper == "missing_verify_file":
        del p.verified["sha256"]["attempts-ministral.jsonl"]
        p.seal_verifier()
    elif tamper == "a_result_plan_pin":
        p.receipt["a_result_sha256"] = "0" * 64
        p.seal_receipt()
    elif tamper == "n_hidden":
        p.a_grades[0]["n_hidden"] = True
        p.seal()
    elif tamper == "full_not_partial":
        p.a_grades[0].update(n_pass=4, status_counts={"pass": 4, "fail": 0, "timeout": 0, "error": 0})
        p.seal()
    else:
        p.a_grades[0].update(n_pass=4, grade_status="full",
                             status_counts={"pass": 4, "fail": 0, "timeout": 0, "error": 0})
        p.seal()
    with pytest.raises(ValueError):
        p.module.grade_b(expected_stage_sha256=p.digest)
    assert "smoke" not in p.events and p.batches == []
    assert not (p.stage / "reservation.json").exists() and not (p.stage / "result.json").exists()


@pytest.mark.parametrize("name", ["result.json", "reservation.json"])
def test_existing_result_or_reservation_never_regrades_or_overwrites(grader, name):
    p = grader
    path = p.stage / name
    path.write_bytes(b"existing durable artifact\n")
    with pytest.raises(FileExistsError):
        p.module.grade_b(expected_stage_sha256=p.digest)
    assert path.read_bytes() == b"existing durable artifact\n" and p.events == [] and p.batches == []


def test_concurrent_calls_reserve_once_before_any_hidden_work(grader, monkeypatch):
    p = grader
    for i in range(11):
        p.add(i, 0, 1)
    p.seal()
    barrier = Barrier(2)
    original = p.module._pool

    def simultaneous_pool(*args):
        result = original(*args)
        barrier.wait(timeout=5)
        return result

    monkeypatch.setattr(p.module, "_pool", simultaneous_pool)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(p.module.grade_b, expected_stage_sha256=p.digest) for _ in range(2)]
        results, errors = [], []
        for future in futures:
            try:
                results.append(future.result(timeout=10))
            except FileExistsError as error:
                errors.append(error)
    assert len(results) == len(errors) == 1
    assert sum(map(len, p.batches)) == 11 and len(p.selection_calls) == 1
    assert p.events.count("smoke") == p.events.count("suites") == 1
    assert json.loads((p.stage / "result.json").read_text()) == results[0]


def test_private_denominator_must_equal_the_prior_grade_before_execution(grader):
    p = grader
    p.add(10, 0, 1)
    p.suite_sizes[p.public[-1].id] = 3
    p.seal()
    with pytest.raises(ValueError):
        p.module.grade_b(expected_stage_sha256=p.digest)
    assert p.batches == [] and p.selection_calls == []
    assert (p.stage / "reservation.json").exists() and not (p.stage / "result.json").exists()


@pytest.mark.parametrize("failure", ["smoke", "suite", "sandbox", "tail", "accounting", "selection", "interrupt"])
def test_operational_failure_never_publishes_gate_or_automatically_regrades_and_hides_diagnostics(
        grader, monkeypatch, capsys, failure):
    p = grader
    for i in range(11):
        p.add(i, 0, 1)
    p.seal()

    def abort(*args, **kwargs):
        raise RuntimeError("PRIVATE_OPERATIONAL_DIAGNOSTIC")

    if failure == "smoke":
        monkeypatch.setattr(p.module.checkpoint_x, "_sandbox_preflight", abort)
    elif failure == "suite":
        monkeypatch.setattr(p.private, "iter_suites", abort)
    elif failure == "sandbox":
        monkeypatch.setattr(p.module.sandbox, "run_many", abort)
    elif failure == "tail":
        original = p.private.iter_suites

        def bad_tail(*args):
            yield from original(*args)
            abort()

        monkeypatch.setattr(p.private, "iter_suites", bad_tail)
    elif failure == "accounting":
        p.responses[next(iter(p.responses))] = sandbox.RunResult("ok", (), 0, 4)
    elif failure == "selection":
        monkeypatch.setattr(p.selector, "summarize", abort)
    else:
        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt("PRIVATE_OPERATIONAL_DIAGNOSTIC")

        monkeypatch.setattr(p.module.sandbox, "run_many", interrupted)
    assert p.module.main(["--expect-stage-sha256", p.digest]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "grade-b aborted\n"
    assert not (p.stage / "result.json").exists() and p.selection_calls == []
    reservation = (p.stage / "reservation.json").read_bytes()
    assert b"PRIVATE_" not in reservation and b"n_pass" not in reservation and b"selection" not in reservation
    events, batches = list(p.events), list(p.batches)
    assert p.module.main(["--expect-stage-sha256", p.digest]) == 1
    assert capsys.readouterr().err == "grade-b aborted\n"
    assert p.events == events and p.batches == batches
    assert (p.stage / "reservation.json").read_bytes() == reservation
    if failure == "tail":
        assert sum(map(len, p.batches)) == 8


@pytest.mark.parametrize("name", ["grade_b.py", "select_b.py", "private_suites.py", "grade_a.py"])
def test_every_executable_implementation_is_authenticated_before_checkpoint_reads(grader, name):
    p = grader
    (p.here / name).write_text("changed executable implementation\n")
    with pytest.raises(ValueError):
        p.module.grade_b(expected_stage_sha256=p.digest)
    assert p.events == [] and p.batches == []
    assert not (p.stage / "reservation.json").exists() and not (p.stage / "result.json").exists()
