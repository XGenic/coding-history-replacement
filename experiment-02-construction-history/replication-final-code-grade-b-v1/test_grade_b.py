"""Isolated synthetic grading boundaries; never read or execute study candidates."""
import copy
import importlib.util
import json
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace

import pytest


@pytest.fixture
def grader(tmp_path, monkeypatch):
    path = Path(__file__).with_name("grade_b.py")
    spec = importlib.util.spec_from_file_location("synthetic_grade_b_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_HERE", tmp_path)
    monkeypatch.setattr(module, "_N_ROSTER", 3)
    monkeypatch.setattr(module, "_N_ELIGIBLE", 2)
    return module


@pytest.fixture
def stage(grader, monkeypatch):
    real_loader, real_helpers = grader._load_source, grader._helpers()
    selection_path = Path(__file__).with_name("selection.py")
    sources = {"grade_b.py": "b" * 64, "intake.py": "c" * 64,
               "selection.py": grader._file_sha(selection_path)}
    roster = [{"id": f"synthetic-{index:02d}", "title": f"Synthetic {index}", "split": "pilot_pool",
               "difficulty": "hard", "lcb_file": "test.jsonl"} for index in range(3)]
    public = [{"id": row["id"], "title": row["title"], "statement": "Synthetic only", "starter_code": "synthetic",
               "func_name": "solve", "visible_tests": []} for row in roster]
    incumbents = {row["id"]: {"code_sha256": grader._sha((row["id"] + "-incumbent").encode()),
                                "n_pass": 2, "n_hidden": 4} for row in roster[:2]}
    rows, codes, modes, calls = [], {}, {}, []
    for pid, incumbent in incumbents.items():
        digests = {}
        for index in range(30):
            row = {"problem_id": pid, "sample_index": index, "b_id": f"s{index:02d}",
                   "source_model": "qwen" if index < 15 else "ministral", "code_sha256": None,
                   "status": "unparseable", "canonical_sample_index": None, "n_pass": None,
                   "n_hidden": 4, "status_counts": None}
            if index in (0, 1):
                code = f"PRIVATE-CODE-{pid}-{index}"
                codes[(pid, index)] = code
                digests[index] = grader._sha(code.encode())
                row.update(code_sha256=digests[index], status="graded", canonical_sample_index=index)
                modes[code] = ["pass"] * (1 if index == 0 else 3) + ["fail"] * (3 if index == 0 else 1)
            elif index in (2, 15):
                canonical = 0 if index == 2 else 1
                row.update(code_sha256=digests[canonical], status="duplicate", canonical_sample_index=canonical)
            elif index == 3:
                row.update(code_sha256=incumbent["code_sha256"], status="incumbent_copy", n_pass=2)
            rows.append(row)
    provenance = {"binding": {"run_id": "synthetic-only"},
                  "a_snapshot": {"upstream_implementation_sha256": {"src/exp02/sandbox.py": "d" * 64}},
                  "synthetic_original_input": "e" * 64}
    data = {"provenance": provenance, "roster": roster, "public": public,
            "incumbents": incumbents, "rows": rows, "codes": codes}
    inputs = grader._freeze(data, sources)
    lock, active = Lock(), {"now": 0, "max": 0}

    def run(code, tests, func_name, **kwargs):
        with lock:
            calls.append((code, kwargs))
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        try:
            assert func_name == "solve" and len(tests) == 4
            mode = modes[code]
            if callable(mode):
                mode = mode()
            if isinstance(mode, BaseException):
                raise mode
            results = tuple(SimpleNamespace(index=index, status=status, detail="PRIVATE-DETAIL")
                            for index, status in enumerate(mode))
            return SimpleNamespace(status="ok", results=results, n_total=len(tests), n_pass=mode.count("pass"))
        finally:
            with lock:
                active["now"] -= 1

    sandbox = SimpleNamespace(run=run, TestCase=lambda **kwargs: SimpleNamespace(**kwargs))
    suite_calls = []

    def iter_suites(path, supplied_roster, supplied_public, *, expected_sha256):
        suite_calls.append((supplied_roster, supplied_public, expected_sha256))
        for row in reversed(roster):
            yield row["id"], "solve", [{"input": f"PRIVATE-INPUT-{index}", "output": "PRIVATE-EXPECTED"}
                                     for index in range(4)]

    private = SimpleNamespace(iter_suites=iter_suites)
    preflight = {"pass": 1, "fail": 1, "timeout": 1,
                 "sandbox": {"version": "exp02-bwrap-lcb-v1", "namespaces": "--unshare-all", "python_flags": ["-I", "-S"]}}
    helpers = SimpleNamespace(_isolated=real_helpers._isolated, _apply_result=real_helpers._apply_result,
                              _append=real_helpers._append, _preflight=lambda runtime: preflight)

    def load(label, path, expected):
        if label == "sandbox":
            return sandbox
        if label == "private":
            return private
        assert label == "selection"
        return real_loader(label, selection_path, expected)

    monkeypatch.setattr(grader, "_helpers", lambda: helpers)
    monkeypatch.setattr(grader, "_load_source", load)
    monkeypatch.setattr(grader, "_inputs", lambda expected: (inputs, data))
    return SimpleNamespace(data=data, inputs=inputs, sources=sources, calls=calls, modes=modes, sandbox=sandbox,
                           private=private, helpers=helpers, suite_calls=suite_calls, active=active,
                           digest="a" * 64, loader=load)


def _ledger(grader):
    return [json.loads(line) for line in (grader._HERE / "ledger.jsonl").read_text().splitlines()]


def _replace_json(grader, name, value):
    (grader._HERE / name).write_bytes(grader._bytes(value))


def test_complete_distinct_execution_rehydrates_duplicates_and_incumbent_copies(grader, stage):
    grader._validate_data(stage.data)
    answer = grader.grade(expected_stage_sha256=stage.digest)
    result, panel = grader._json(grader._HERE / "result.json"), grader._json(grader._HERE / "panel.json")
    assert answer["Q"] == 2 and answer["n_pairs"] == 4
    assert len(stage.calls) == 4 and len(_ledger(grader)) == 4
    assert all(kwargs == {"per_test_timeout_s": 6.0, "memory_mb": 1024} for _, kwargs in stage.calls)
    assert stage.suite_calls == [(stage.data["roster"], stage.data["public"], grader._PRIVATE_SHA)]
    assert len(result["grades"]) == 60 and len(result["eligible_problem_ids"]) == 2
    for offset in (0, 30):
        rows = result["grades"][offset:offset + 30]
        assert rows[0]["n_pass"] == rows[2]["n_pass"] == 1
        assert rows[1]["n_pass"] == rows[15]["n_pass"] == 3
        assert rows[15]["canonical_sample_index"] == 1 and rows[15]["source_model"] == "ministral"
        assert rows[3]["n_pass"] == 2 and rows[3]["status_counts"] is None
        assert rows[2]["status_counts"] is None and rows[4]["n_pass"] is None
    assert panel["pairs"] == sorted(panel["pairs"], key=lambda row: (row["problem_id"], row["b_id"]))
    assert panel["Q"] == 2 and panel["n_pairs"] == 4
    assert panel["scoring"]["scientific_cells"] == 32 and panel["scoring"]["diagnostic_forwards"] == 12
    assert panel["scoring"]["authorized"] is False and panel["scoring"]["status"] == "unmeasured"
    for path in grader._HERE.iterdir():
        assert "PRIVATE-" not in path.read_text()


def test_zero_bracketing_is_zero_yield_with_no_scoring_allocation(grader, stage):
    for code in stage.modes:
        stage.modes[code] = ["pass", "fail", "fail", "fail"]
    answer = grader.grade(expected_stage_sha256=stage.digest)
    panel = grader._json(grader._HERE / "panel.json")
    assert answer["Q"] == 0 and panel["pairs"] == [] and panel["n_pairs"] == 0
    assert panel["scoring"]["scientific_cells"] == panel["scoring"]["diagnostic_forwards"] == 0
    assert panel["scoring"]["status"] == "unmeasured" and panel["scoring"]["authorized"] is False
    assert len(stage.calls) == 4


def test_no_distinct_nonincumbent_jobs_still_authenticates_complete_source(grader, stage):
    stage.data["codes"].clear()
    for row in stage.data["rows"]:
        incumbent = stage.data["incumbents"][row["problem_id"]]
        row.update(status="incumbent_copy", code_sha256=incumbent["code_sha256"],
                   canonical_sample_index=None, n_pass=incumbent["n_pass"])
    grader._validate_data(stage.data)
    answer = grader.grade(expected_stage_sha256=stage.digest)
    assert answer["Q"] == 0 and answer["n_pairs"] == 0
    assert not stage.calls and len(stage.suite_calls) == 1
    assert (grader._HERE / "ledger.jsonl").read_bytes() == b""
    verified = grader.verify(expected_stage_sha256=stage.digest, expected_result_sha256=answer["result_sha256"])
    assert verified["Q"] == 0 and verified["candidate_execution_performed"] is False


def test_read_only_verification_rederives_panel_without_suites_or_sandbox(grader, stage, monkeypatch):
    answer = grader.grade(expected_stage_sha256=stage.digest)
    old_calls = len(stage.calls)

    def no_hidden_loading(label, *args):
        assert label == "selection", "verify must not import hidden suite or sandbox execution helpers"
        return stage.loader(label, *args)

    monkeypatch.setattr(grader, "_load_source", no_hidden_loading)
    verified = grader.verify(expected_stage_sha256=stage.digest, expected_result_sha256=answer["result_sha256"])
    assert verified["candidate_execution_performed"] is False
    assert len(stage.calls) == old_calls and verified["panel_sha256"] == answer["panel_sha256"]
    with pytest.raises(grader.Refusal, match="controller-held digest"):
        grader.verify(expected_stage_sha256=stage.digest, expected_result_sha256="f" * 64)


@pytest.mark.parametrize("name", ["attempt.json", "ledger.jsonl", "failure.json", "panel.json", "result.json", "result-receipt.json"])
def test_partial_or_spent_attempt_never_executes_again(grader, stage, name):
    (grader._HERE / name).write_bytes(b"incomplete synthetic stage")
    with pytest.raises(grader.Refusal, match="already spent"):
        grader.grade(expected_stage_sha256=stage.digest)
    with pytest.raises(grader.Refusal, match="already spent"):
        grader.prepare()
    assert not stage.calls and not stage.suite_calls


def test_repeat_and_verification_without_attempt_refuse(grader, stage):
    with pytest.raises(grader.Refusal, match="original attempt"):
        grader.verify(expected_stage_sha256=stage.digest)
    grader.grade(expected_stage_sha256=stage.digest)
    with pytest.raises(grader.Refusal, match="already spent"):
        grader.grade(expected_stage_sha256=stage.digest)
    assert len(stage.calls) == 4


def test_preflight_failure_never_consumes_attempt_or_reads_suites(grader, stage):
    def fail(runtime):
        raise RuntimeError("Synthetic isolation unavailable")

    stage.helpers._preflight = fail
    with pytest.raises(RuntimeError):
        grader.grade(expected_stage_sha256=stage.digest)
    assert not stage.calls and not stage.suite_calls
    assert not (grader._HERE / "attempt.json").exists()


def test_operational_failure_is_not_zero_and_settles_inflight_jobs_without_certificate(grader, stage):
    first_code = stage.data["codes"][(stage.data["roster"][1]["id"], 0)]
    stage.modes[first_code] = RuntimeError("PRIVATE-EXCEPTION candidate output and expected case")
    with pytest.raises(grader.Refusal) as failure:
        grader.grade(expected_stage_sha256=stage.digest)
    assert "PRIVATE-" not in str(failure.value)
    entries = _ledger(grader)
    failed = [row for row in entries if row["execution_status"] == "operational_failure"]
    assert len(failed) == 1 and failed[0]["n_pass"] is None and failed[0]["status_counts"] is None
    assert len(entries) == len(stage.calls) and len({(row["problem_id"], row["sample_index"]) for row in entries}) == len(entries)
    receipt = grader._json(grader._HERE / "failure.json")
    assert receipt["n_failed"] == 1 and receipt["certified"] is False
    assert receipt["n_unfinished"] == len(stage.data["codes"]) - receipt["n_completed"]
    assert not (grader._HERE / "result-receipt.json").exists() and not (grader._HERE / "panel.json").exists()
    assert all("PRIVATE-" not in path.read_text() for path in grader._HERE.iterdir())
    with pytest.raises(grader.Refusal):
        grader.verify(expected_stage_sha256=stage.digest)


@pytest.mark.parametrize("defect", ["denominator", "function", "missing", "trailing"])
def test_private_source_mismatch_or_incomplete_exhaustion_prevents_certification(grader, stage, defect):
    original = stage.private.iter_suites

    def damaged(*args, **kwargs):
        for pid, func_name, hidden in original(*args, **kwargs):
            if pid == stage.data["roster"][0]["id"]:
                if defect == "missing":
                    continue
                if defect == "denominator":
                    hidden = hidden[:-1]
                if defect == "function":
                    func_name = "wrong"
            yield pid, func_name, hidden
        if defect == "trailing":
            raise ValueError("PRIVATE-EXCEPTION trailing source")

    stage.private.iter_suites = damaged
    with pytest.raises(grader.Refusal):
        grader.grade(expected_stage_sha256=stage.digest)
    assert (grader._HERE / "attempt.json").exists()
    assert not (grader._HERE / "result.json").exists()
    assert not (grader._HERE / "result-receipt.json").exists()


def test_sliding_window_replaces_fast_jobs_while_slow_job_remains_bounded(grader, stage):
    pid = stage.data["roster"][1]["id"]
    release, observed = Event(), []
    for index in range(4, 15):
        row = stage.data["rows"][30 + index]
        code = f"PRIVATE-CODE-{pid}-{index}"
        row.update(status="graded", canonical_sample_index=index, code_sha256=grader._sha(code.encode()))
        stage.data["codes"][(pid, index)] = code
        stage.modes[code] = ["pass", "fail", "fail", "fail"]
    slow = stage.data["codes"][(pid, 0)]
    ninth = stage.data["codes"][(pid, 10)]

    def slow_result():
        observed.append(release.wait(timeout=1.0))
        return ["pass", "fail", "fail", "fail"]

    def fast_result():
        release.set()
        return ["pass", "fail", "fail", "fail"]

    stage.modes[slow], stage.modes[ninth] = slow_result, fast_result
    grader.grade(expected_stage_sha256=stage.digest)
    assert observed == [True], "the ninth job must start before the first slow job finishes"
    assert stage.active["max"] <= 8 and stage.active["now"] == 0
    assert len(stage.calls) == len(stage.data["codes"])


@pytest.mark.parametrize("mutation", ["count", "omission", "duplicate", "foreign", "raw_field", "torn", "ledger_order",
                                     "panel_omission", "result_order", "result_format", "attempt", "receipt"])
def test_verify_rejects_tamper_omission_or_noncanonical_bytes(grader, stage, mutation):
    answer = grader.grade(expected_stage_sha256=stage.digest)
    if mutation in {"count", "omission", "duplicate", "foreign", "raw_field", "torn", "ledger_order"}:
        rows = _ledger(grader)
        if mutation == "count":
            rows[0]["status_counts"]["pass"] = True
        elif mutation == "omission":
            rows.pop()
        elif mutation == "duplicate":
            rows[-1] = rows[0]
        elif mutation == "foreign":
            rows[0]["sample_index"] = 29
        elif mutation == "raw_field":
            rows[0]["output"] = "PRIVATE-OUTPUT"
        elif mutation == "ledger_order":
            rows.reverse()
        raw = b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in rows)
        (grader._HERE / "ledger.jsonl").write_bytes(raw[:-1] if mutation == "torn" else raw)
    elif mutation == "panel_omission":
        panel = grader._json(grader._HERE / "panel.json")
        panel["pairs"].pop()
        _replace_json(grader, "panel.json", panel)
    elif mutation in {"result_order", "result_format"}:
        result = grader._json(grader._HERE / "result.json")
        if mutation == "result_order":
            result["grades"].reverse()
            _replace_json(grader, "result.json", result)
        else:
            (grader._HERE / "result.json").write_text(json.dumps(result))
    elif mutation == "attempt":
        attempt = grader._json(grader._HERE / "attempt.json")
        attempt["stage_sha256"] = "f" * 64
        _replace_json(grader, "attempt.json", attempt)
    else:
        receipt = grader._json(grader._HERE / "result-receipt.json")
        receipt["panel_sha256"] = "f" * 64
        _replace_json(grader, "result-receipt.json", receipt)
    with pytest.raises(grader.Refusal):
        grader.verify(expected_stage_sha256=stage.digest, expected_result_sha256=answer["result_sha256"])


def test_prepare_authenticates_upstream_and_freezes_every_start_without_code(grader, stage, monkeypatch):
    calls = []

    def intake(sources, *, verify_upstream):
        calls.append(verify_upstream)
        return stage.data

    monkeypatch.setattr(grader, "_sources", lambda: stage.sources)
    monkeypatch.setattr(grader, "_intake", intake)
    answer = grader.prepare()
    inputs = grader._json(grader._HERE / "inputs.json")
    assert calls == [True, False] and answer["real_grading_performed"] is False
    assert inputs["sources_sha256"] == stage.sources and len(inputs["candidates"]) == 60
    assert inputs["eligible_problem_ids"] == list(stage.data["incumbents"])
    assert "PRIVATE-" not in (grader._HERE / "inputs.json").read_text()
    assert not (grader._HERE / "attempt.json").exists() and not stage.calls


def test_prepare_refuses_input_mutation_during_verification(grader, stage, monkeypatch):
    monkeypatch.setattr(grader, "_sources", lambda: stage.sources)

    def changed(sources, *, verify_upstream):
        result = copy.deepcopy(stage.data)
        if not verify_upstream:
            result["provenance"]["synthetic_original_input"] = "f" * 64
        return result

    monkeypatch.setattr(grader, "_intake", changed)
    with pytest.raises(grader.Refusal, match="changed during"):
        grader.prepare()
    assert not (grader._HERE / "inputs.json").exists()


@pytest.mark.parametrize("mutation", ["dedup", "source", "denominator", "code", "missing", "order", "copy"])
def test_manifest_validation_rejects_wrong_start_binding_or_derived_status(grader, stage, mutation):
    data = copy.deepcopy(stage.data)
    if mutation == "dedup":
        data["rows"][15]["canonical_sample_index"] = 0
    elif mutation == "source":
        data["rows"][15]["source_model"] = "qwen"
    elif mutation == "denominator":
        data["rows"][0]["n_hidden"] = 5
    elif mutation == "code":
        data["codes"][(data["rows"][0]["problem_id"], 0)] += "changed"
    elif mutation == "missing":
        data["rows"].pop()
    elif mutation == "order":
        data["rows"].reverse()
    else:
        data["rows"][3]["n_pass"] = 1
    with pytest.raises(grader.Refusal):
        grader._validate_data(data)


def test_stage_checksum_refuses_before_importing_any_helper(grader, monkeypatch):
    (grader._HERE / "inputs.json").write_text("{}\n")
    original_inputs = grader._inputs

    def forbidden(*args, **kwargs):
        pytest.fail("an unauthenticated stage loaded implementation helpers")

    monkeypatch.setattr(grader, "_helpers", forbidden)
    monkeypatch.setattr(grader, "_load_source", forbidden)
    with pytest.raises(grader.Refusal, match="controller-held stage"):
        original_inputs("f" * 64)


def test_atomic_publication_does_not_replace_partial_file_or_follow_link(grader):
    target = grader._HERE / "immutable.json"
    original = grader._create(target, {"complete": True})
    with pytest.raises(FileExistsError):
        grader._create(target, {"complete": False})
    link = grader._HERE / "link.json"
    link.symlink_to(target)
    with pytest.raises(grader.Refusal):
        grader._create(link, {"complete": False})
    assert grader._file_sha(target) == original


def test_cli_never_formats_private_exception(grader, monkeypatch, capsys):
    def hidden_failure(**kwargs):
        raise RuntimeError("PRIVATE-EXCEPTION input output code")

    monkeypatch.setattr(grader, "grade", hidden_failure)
    assert grader.main(["--grade", "--expect-stage-sha256", "a" * 64]) == 2
    captured = capsys.readouterr()
    assert "PRIVATE-" not in captured.out + captured.err
    assert json.loads(captured.out) == {"status": "refused", "reason": "integrity_or_operational_failure", "certified": False}
