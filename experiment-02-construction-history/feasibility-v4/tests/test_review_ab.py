"""Synthetic-only paired controller review: no study outcomes, private suites or GPU."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


V4 = Path(__file__).resolve().parents[1]


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_review_ab", V4 / "review_ab.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    here = tmp_path / "feasibility-v4"
    here.mkdir()
    monkeypatch.setattr(runner, "_HERE", here)
    monkeypatch.setattr(runner.score_inputs, "_BASE", tmp_path)
    monkeypatch.setattr(runner.checkpoint_ab.ab_plan, "_BASE", tmp_path)
    for name in runner.IMPLEMENTATIONS:
        (here / name).write_text("synthetic implementation: " + name)

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(runner._SAFE._json_bytes(value))
        return runner._SAFE._file_sha(path)

    def ledger(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(runner._SAFE._jsonl_line(row) for row in rows))
        return runner._SAFE._file_sha(path)

    root = tmp_path / "runs" / runner.checkpoint_ab.d.prepare.RUN_ID
    roster = [{"id": f"p{i}", "unapproved_payload": "private-roster-payload"} for i in range(30)]
    roster_sha = save(root / "roster.json", roster)
    dataset = {"roster_sha256": roster_sha}
    dataset_sha = save(root / "dataset.json", dataset)
    protocol_sha = "f" * 64
    binding = {"run_id": runner.checkpoint_ab.d.prepare.RUN_ID,
               "dataset_version": "synthetic", "dataset_sha256": dataset_sha, "plan_sha256": protocol_sha}
    grades, transcripts = [], []
    for i in range(30):
        status = "strict_partial" if i < 11 else "full" if i < 19 else "zero"
        status = "no_final_code" if i == 27 else "parse_error" if i == 28 else status
        n_pass = 10 if status == "strict_partial" else 30 if status == "full" else 0 if status == "zero" else None
        grades.append({"problem_id": f"p{i}", "grade_status": status, "n_pass": n_pass, "n_hidden": 30,
                       "code_sha256": "a" * 64 if n_pass is not None else None})
        rounds = 1 if i < 3 else 2 if i < 6 else 3
        reason = "visible_pass" if i < 6 else "max_rounds"
        transcripts.append({"problem_id": f"p{i}", "key": f"qwen|p{i}|0", "model": "qwen", "role": "x",
                            "loop_index": 0, "binding": binding, "rounds": [{} for _ in range(rounds)],
                            "stop_reason": reason, "messages": [{"content": "private-transcript-payload"}]})
    transcripts[-1].update({"stop_reason": "error", "error": "private-error-payload"})
    transcript_sha = ledger(root / "transcripts.jsonl", transcripts)
    grade_a = {"action": "grade-a", "binding": binding, "grades": grades,
               "eligible_problem_ids": [f"p{i}" for i in range(11)],
               "x_export_sha256": {"transcripts.jsonl": transcript_sha}}
    grade_a_sha = save(here / "operations" / "grade-a" / "result.json", grade_a)
    pairs = []
    for i in range(46):
        target = (0, 1, -2, 2, 8)[i // 10]
        margin = 3 if i == 0 else target
        pairs.append({"problem_id": f"p{i % 10}", "b_id": f"b{i}", "margin": margin, "target": target,
                      "n_hidden": 30, "n_pass_a": 10, "n_pass_b": 10 + margin,
                      "source_model": "qwen" if i % 2 == 0 else "ministral"})
    selection = {
        "selected_pairs": deepcopy(pairs),
        "stage_counts": {"original_problems": 30, "strict_partial_problems": 11, "selected_problems": 10},
        "stage_yields": {"strict_partial": {"numerator": 11, "denominator": 30},
                         "bracketed_of_strict_partial": {"numerator": 10, "denominator": 11},
                         "bracketed_of_original": {"numerator": 10, "denominator": 30}},
        "per_source": {"qwen": {"attempted": 165, "selected": 23},
                       "ministral": {"attempted": 165, "selected": 23}},
        "per_target": [{"target": 0, "exact": 9, "fallback": 1, "missing": 0, "denominator": 10}],
        "per_problem": [{"problem_id": f"p{i}", "selected": sum(row["problem_id"] == f"p{i}" for row in pairs),
                         "exclusion_reason": "missing_above" if i == 10 else None} for i in range(11)],
        "coverage": {"usable_pool": {"candidates": {"near_boundary": {"numerator": 5, "denominator": 200}}}},
    }
    grade_b = {"action": "grade-b", "a_result_sha256": grade_a_sha, "selection": selection,
               "grades": [{"unapproved_payload": "private-grade-payload"}]}
    grade_b_sha = save(here / "operations" / "grade-b" / "result.json", grade_b)
    history = {row["problem_id"]: {"rounds": len(transcripts[i]["rounds"]),
                                 "stop_reason": transcripts[i]["stop_reason"],
                                 "transcript_key": transcripts[i]["key"], "a_code_sha256": "a" * 64}
               for i, row in enumerate(grades[:10])}
    manifest = {"pairs": pairs, "history": history, "dataset_sha256": dataset_sha,
                "contexts_sha256": "c" * 64, "protocol_sha256": protocol_sha,
                "grade_b_result_sha256": grade_b_sha, "implementation_sha256": {}}
    manifest_path = tmp_path / "runs" / runner.score_inputs.RUN_ID / "manifest.json"
    manifest_sha = save(manifest_path, manifest)
    monkeypatch.setattr(runner, "MANIFEST_SHA256", manifest_sha)

    def scores(conditions, receipt_binding, attempt, benchmark):
        rows = []
        for pair in pairs:
            for condition in conditions:
                for order in runner.ORDERS:
                    signed = -pair["margin"] + {"a": 2.0, "b": -0.5, "d": 0.0}[condition]
                    signed += 0.25 if order == "cur_first" else -0.25
                    letters = ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                               else {"incumbent": "B", "alternative": "A"})
                    raw = {letters["incumbent"]: -20 + signed / 2,
                           letters["alternative"]: -20 - signed / 2}
                    rows.append({**{name: pair[name] for name in ("problem_id", "b_id", "margin", "target")},
                                 "condition": condition, "order": order, "letters": letters, "incumbent_kind": "A",
                                 "key": f"{pair['problem_id']}|{condition}|{pair['b_id']}|{order}",
                                 "binding": deepcopy(receipt_binding), "attempt_id": attempt,
                                 "benchmark_sha256": benchmark, "logprob_A": raw["A"], "logprob_B": raw["B"],
                                 "logodds_keep": signed, "text": "private-score-payload"})
        return rows

    d_binding = runner.checkpoint_ab.d._binding(manifest, manifest_sha)
    d_scores = scores(("d",), d_binding, "d" * 32, "b" * 64)
    d_root = runner.checkpoint_ab.d._root()
    d_scores_path = d_root / "scores_d.jsonl"
    d_scores_sha = ledger(d_scores_path, d_scores)
    d_receipt = {"binding": d_binding, "attempt_id": "d" * 32,
                 "sha256": {"scores_d.jsonl": d_scores_sha, "benchmark.json": "b" * 64},
                 "wall_seconds": 12.0, "metrics": {"n_forwards": 92}}
    d_receipt_path = d_root / "receipt.json"
    d_receipt_sha = save(d_receipt_path, d_receipt)
    monkeypatch.setattr(runner, "D_RECEIPT_SHA256", d_receipt_sha)
    prior = {"action": "review-d", "provenance": {"manifest_sha256": manifest_sha,
             "checkpoint_receipt_sha256": d_receipt_sha, "dataset_sha256": dataset_sha,
             "scores_d_sha256": d_scores_sha},
             "attrition": {"status": "available", "sha256": grade_b_sha,
                           **{name: selection[name] for name in runner._SELECTION_FIELDS}}}
    prior_path = here / "operations" / "review-d" / "result.json"
    prior_sha = save(prior_path, prior)
    monkeypatch.setattr(runner, "D_REVIEW_SHA256", prior_sha)
    plan = {"manifest_sha256": manifest_sha, "checkpoint_d_receipt_sha256": d_receipt_sha,
            "review_d_result_sha256": prior_sha, "scores_d_sha256": d_scores_sha,
            "benchmark_d_sha256": "b" * 64}
    plan_path = tmp_path / runner.checkpoint_ab.ab_plan.PLAN_PATH
    plan_sha = save(plan_path, plan)
    monkeypatch.setattr(runner, "AB_STAGE_SHA256", plan_sha)
    ab_binding = runner.checkpoint_ab._binding(plan, manifest, plan_sha)
    ab_scores = scores(("a", "b"), ab_binding, "a" * 32, "e" * 64)
    ab_root = runner.checkpoint_ab._root()
    ab_scores_path = ab_root / "scores_ab.jsonl"
    ab_scores_sha = ledger(ab_scores_path, ab_scores)
    ab_receipt = {"binding": ab_binding, "attempt_id": "a" * 32,
                  "sha256": {"scores_ab.jsonl": ab_scores_sha, "benchmark.json": "e" * 64},
                  "wall_seconds": 34.0, "metrics": {"n_forwards": 184}}
    ab_receipt_path = ab_root / "receipt.json"
    ab_receipt_sha = save(ab_receipt_path, ab_receipt)
    monkeypatch.setattr(runner, "AB_RECEIPT_SHA256", ab_receipt_sha)
    stage = here / "operations" / "review-ab"
    inputs = {"action": "review-ab", "ab_stage_sha256": plan_sha, "ab_receipt_sha256": ab_receipt_sha,
              "implementation_sha256": {name: runner._SAFE._file_sha(here / name) for name in runner.IMPLEMENTATIONS}}
    inputs_path = stage / "inputs.json"
    stage_sha = save(inputs_path, inputs)
    p = SimpleNamespace(runner=runner, here=here, stage=stage, inputs=inputs, inputs_path=inputs_path,
                        stage_sha=stage_sha, manifest=manifest, manifest_path=manifest_path,
                        ab_scores=ab_scores, d_scores=d_scores, ab_receipt=ab_receipt, d_receipt=d_receipt,
                        ab_scores_path=ab_scores_path, d_scores_path=d_scores_path,
                        ab_receipt_path=ab_receipt_path, d_receipt_path=d_receipt_path,
                        prior=prior, prior_path=prior_path, plan_path=plan_path, grade_b=grade_b,
                        grade_a=grade_a, root=root, roster=roster, transcripts=transcripts,
                        save=save, ledger=ledger, verifications=[], analyses=[])

    def verify(*, expected_sha256):
        p.verifications.append(expected_sha256)
        return deepcopy(ab_receipt)

    def analyze(label):
        def invoke(panel, digest):
            p.analyses.append((label, deepcopy(panel), digest))
            return {"arbitrary_schema": label, "negative_effect_is_reportable": -3.0}
        return invoke

    def forbidden(*args, **kwargs):
        pytest.fail("Offline analysis crossed the paid/private execution boundary")

    monkeypatch.setattr(runner.checkpoint_ab, "verify_complete", verify)
    monkeypatch.setattr(runner.checkpoint_ab, "_new_scorer", forbidden)
    monkeypatch.setattr(runner.checkpoint_ab, "_hardware", forbidden)
    monkeypatch.setattr(runner.checkpoint_ab.d.checkpoint_x, "_sandbox_preflight", forbidden)
    monkeypatch.setattr(runner.review_d, "_dependencies", lambda: {"numpy": "synthetic", "scipy": "synthetic"})
    monkeypatch.setattr(runner.paired_effects, "analyze", analyze("effects"))
    monkeypatch.setattr(runner.paired_curves, "analyze", analyze("curves"))
    return p


def test_complete_review_authenticates_all_inputs_preserves_roster_and_wires_opaque_results(review):
    p, r = review, review.runner
    protected = [p.inputs_path, p.manifest_path, p.ab_scores_path, p.d_scores_path,
                 p.ab_receipt_path, p.d_receipt_path, p.prior_path, p.plan_path]
    before = {path: path.read_bytes() for path in protected}
    result = r.review_ab(expected_stage_sha256=p.stage_sha)
    assert json.loads((p.stage / "result.json").read_text()) == result
    assert {path: path.read_bytes() for path in protected} == before
    assert p.verifications == [r.AB_STAGE_SHA256]
    assert [entry[0] for entry in p.analyses] == ["effects", "curves"]
    panel = p.analyses[0][1]
    assert p.analyses[1][1] == panel and all(entry[2] == p.manifest["dataset_sha256"] for entry in p.analyses)
    assert [(row["problem_id"], row["b_id"]) for row in panel] == sorted((row["problem_id"], row["b_id"]) for row in panel)
    first = next(row for row in panel if row["b_id"] == "b0")
    assert first["target"] == 0 and first["margin"] == 3
    assert first["scores"] == {"a": {"cur_first": -0.75, "alt_first": -1.25},
                               "b": {"cur_first": -3.25, "alt_first": -3.75},
                               "d": {"cur_first": -2.75, "alt_first": -3.25}}
    assert result["effects"] == {"arbitrary_schema": "effects", "negative_effect_is_reportable": -3.0}
    assert result["curves"] == {"arbitrary_schema": "curves", "negative_effect_is_reportable": -3.0}
    assert result["coverage"]["missing_cells"] == result["coverage"]["missing_cell_reasons"] == []
    assert result["coverage"]["observed"] == {"pairs": 46, "problems": 10, "cells": 276,
                                                "by_condition": {"a": 92, "b": 92, "d": 92}}
    assert len(result["attrition"]["attempted_roster"]) == 30
    roster = {row["problem_id"]: row for row in result["attrition"]["attempted_roster"]}
    assert roster["p10"]["noncontribution_reason"] == "missing_above" and roster["p10"]["strict_partial"]
    assert roster["p11"]["noncontribution_reason"] == "x_full" and not roster["p11"]["b_attempted"]
    assert roster["p27"]["n_pass_a"] is None and roster["p27"]["x_operational_failure"]
    assert not roster["p19"]["x_operational_failure"] and roster["p19"]["n_pass_a"] == 0
    assert roster["p29"]["x_operational_failure_reasons"] == ["other_or_incomplete_x_termination", "recorded_x_error"]
    assert result["attrition"]["coverage"] == p.grade_b["selection"]["coverage"]
    assert result["checkpoint_performance"]["total_spend"] is None
    assert result["effect_sign_gate"] is False and result["further_paid_continuation_authorized"] is False
    serialized = json.dumps(result)
    assert "private-" not in serialized and "logprob_A" not in serialized and "logodds_keep" not in serialized


@pytest.mark.parametrize("damage", ["digest", "action", "extra", "stage-pin", "receipt-pin", "code-keys", "code-pin", "changed-code", "noncanonical"])
def test_controller_authentication_precedes_checkpoint_or_analysis(review, damage):
    p, r = review, review.runner
    value = deepcopy(p.inputs)
    digest = p.stage_sha
    if damage == "digest":
        digest = "0" * 64
    elif damage == "changed-code":
        (p.here / "paired_effects.py").write_text("unsealed change")
    else:
        if damage == "action":
            value["action"] = "run-ab"
        elif damage == "extra":
            value["authorize"] = True
        elif damage == "stage-pin":
            value["ab_stage_sha256"] = "0" * 64
        elif damage == "receipt-pin":
            value["ab_receipt_sha256"] = "0" * 64
        elif damage == "code-keys":
            value["implementation_sha256"].pop("review_d.py")
        elif damage == "code-pin":
            value["implementation_sha256"]["d_curves.py"] = "0" * 64
        if damage == "noncanonical":
            p.inputs_path.write_text(json.dumps(value))
            digest = r._SAFE._file_sha(p.inputs_path)
        else:
            digest = p.save(p.inputs_path, value)
    with pytest.raises(ValueError):
        r.review_ab(expected_stage_sha256=digest)
    assert not p.verifications and not p.analyses and not (p.stage / "result.json").exists()


@pytest.mark.parametrize("artifact", ["manifest_path", "ab_scores_path", "d_scores_path", "ab_receipt_path", "d_receipt_path", "prior_path", "plan_path"])
def test_consumed_artifacts_cannot_drift_after_complete_verification(review, artifact):
    p = review
    with getattr(p, artifact).open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError):
        p.runner.review_ab(expected_stage_sha256=p.stage_sha)
    assert not p.analyses and not (p.stage / "result.json").exists()


@pytest.mark.parametrize("condition", ["a", "b", "d"])
@pytest.mark.parametrize("damage", ["missing", "duplicate", "foreign", "order", "mapping", "binding", "attempt", "benchmark", "margin", "target", "signed", "raw-nan", "raw-positive"])
def test_corrupt_complete_exports_never_become_partial_analyses(review, condition, damage):
    p, r = review, review.runner
    ab, d = deepcopy(p.ab_scores), deepcopy(p.d_scores)
    rows = d if condition == "d" else ab
    index = next(i for i, row in enumerate(rows) if row["condition"] == condition)
    row = rows[index]
    if damage == "missing":
        rows.pop(index)
    elif damage == "duplicate":
        rows[-1] = deepcopy(row)
    elif damage == "foreign":
        row["b_id"] = "unselected"
    elif damage == "order":
        row["order"] = "unknown"
    elif damage == "mapping":
        row["letters"] = {"incumbent": "B", "alternative": "A"}
    elif damage == "binding":
        row["binding"]["stage_sha256"] = "0" * 64
    elif damage == "attempt":
        row["attempt_id"] = "f" * 32
    elif damage == "benchmark":
        row["benchmark_sha256"] = "0" * 64
    elif damage in ("margin", "target"):
        row[damage] += 1
    elif damage == "signed":
        row["logodds_keep"] += 1
    elif damage == "raw-nan":
        row["logprob_A"] = float("nan")
    else:
        row["logprob_A"] = 0.1
    with pytest.raises(ValueError):
        r.pair_scores(p.manifest, p.ab_receipt, p.d_receipt, ab, d)
    assert not p.analyses


def test_pair_joins_are_independent_of_all_artifact_row_orders(review):
    p, r = review, review.runner
    expected = r.pair_scores(p.manifest, p.ab_receipt, p.d_receipt, p.ab_scores, p.d_scores)
    manifest = deepcopy(p.manifest)
    manifest["pairs"].reverse()
    assert r.pair_scores(manifest, p.ab_receipt, p.d_receipt, list(reversed(p.ab_scores)),
                         p.d_scores[1::2] + p.d_scores[::2]) == expected
    grade_b = deepcopy(p.grade_b)
    grade_b["selection"]["selected_pairs"].reverse()
    p.save(p.here / "operations" / "grade-b" / "result.json", grade_b)
    manifest["grade_b_result_sha256"] = r._SAFE._file_sha(p.here / "operations" / "grade-b" / "result.json")
    prior = deepcopy(p.prior)
    prior["attrition"]["sha256"] = manifest["grade_b_result_sha256"]
    result = r._attrition(manifest, expected, prior)
    assert len(result["attempted_roster"]) == 30


def test_subgroups_use_actual_termination_and_selected_source_not_target_or_attempt_balance(review):
    p, r = review, review.runner
    panel = r.pair_scores(p.manifest, p.ab_receipt, p.d_receipt, p.ab_scores, p.d_scores)
    strata = {row["problem_id"]: row["termination_stratum"] for row in panel}
    assert strata["p0"] == "visible_pass_one_round"
    assert strata["p3"] == "visible_pass_two_or_three_rounds"
    assert strata["p6"] == "max_rounds"
    coverage = r._coverage(panel)
    by_source = {row["source_model"]: row for row in coverage["by_source"]}
    assert by_source["qwen"]["problems"] == by_source["ministral"]["problems"] == 5
    assert by_source["qwen"]["pairs"] == by_source["ministral"]["pairs"] == 23
    attrition = r._attrition(p.manifest, panel, p.prior)
    attempted = {row["termination_stratum"]: row for row in attrition["by_termination"]}
    assert attempted["other_or_incomplete"]["attempted_problem_count"] == 1
    assert attempted["other_or_incomplete"]["contributing_problem_count"] == 0
    assert attempted["max_rounds"]["attempted_problem_count"] == 23
    assert attempted["max_rounds"]["contributing_problem_count"] == 4


@pytest.mark.parametrize("damage", ["missing-roster", "duplicate-grade", "missing-transcript", "foreign-transcript", "grade-lineage", "selected-history", "partial-allocation", "prior-attrition"])
def test_full_roster_attrition_cannot_be_pruned_or_reassigned(review, damage):
    p, r = review, review.runner
    manifest, prior = deepcopy(p.manifest), deepcopy(p.prior)
    grade_b, grade_a = deepcopy(p.grade_b), deepcopy(p.grade_a)
    if damage == "missing-roster":
        dataset = json.loads((p.root / "dataset.json").read_text())
        dataset["roster_sha256"] = p.save(p.root / "roster.json", p.roster[:-1])
        manifest["dataset_sha256"] = p.save(p.root / "dataset.json", dataset)
        grade_a["binding"]["dataset_sha256"] = manifest["dataset_sha256"]
    elif damage == "duplicate-grade":
        grade_a["grades"][-1] = deepcopy(grade_a["grades"][0])
    elif damage in ("missing-transcript", "foreign-transcript"):
        transcripts = deepcopy(p.transcripts)
        if damage == "missing-transcript":
            transcripts.pop()
        else:
            transcripts[-1]["binding"]["run_id"] = "foreign"
        grade_a["x_export_sha256"]["transcripts.jsonl"] = p.ledger(p.root / "transcripts.jsonl", transcripts)
    elif damage == "grade-lineage":
        grade_a["binding"]["plan_sha256"] = "0" * 64
    elif damage == "selected-history":
        manifest["history"]["p0"]["rounds"] = 2
    elif damage == "partial-allocation":
        grade_a["eligible_problem_ids"].pop()
    else:
        prior["attrition"]["coverage"] = {"invented": True}
    grade_b["a_result_sha256"] = p.save(p.here / "operations" / "grade-a" / "result.json", grade_a)
    manifest["grade_b_result_sha256"] = p.save(p.here / "operations" / "grade-b" / "result.json", grade_b)
    prior["attrition"]["sha256"] = manifest["grade_b_result_sha256"]
    panel = r.pair_scores(manifest, p.ab_receipt, p.d_receipt, p.ab_scores, p.d_scores)
    with pytest.raises(ValueError):
        r._attrition(manifest, panel, prior)


def test_missing_complete_artifact_aborts_without_a_result(review):
    p = review
    p.d_scores_path.unlink()
    with pytest.raises(FileNotFoundError):
        p.runner.review_ab(expected_stage_sha256=p.stage_sha)
    assert not p.analyses and not (p.stage / "result.json").exists()


def test_create_only_checks_existing_and_racing_outputs_without_overwriting(review, monkeypatch):
    p, r = review, review.runner
    output = p.stage / "result.json"
    output.write_text("controller-owned output")
    with pytest.raises(FileExistsError):
        r.review_ab(expected_stage_sha256=p.stage_sha)
    assert output.read_text() == "controller-owned output" and not p.verifications
    output.unlink()

    def racing_analysis(*args):
        output.write_text("racing controller-owned output")
        return {"point": -1.0}

    monkeypatch.setattr(r.paired_curves, "analyze", racing_analysis)
    with pytest.raises(FileExistsError):
        r.review_ab(expected_stage_sha256=p.stage_sha)
    assert output.read_text() == "racing controller-owned output"


def test_cli_is_controller_only_and_sanitizes_failures(review, capsys):
    p, r = review, review.runner
    with pytest.raises(SystemExit):
        r.main([])
    capsys.readouterr()
    assert r.main(["--expect-stage-sha256", "0" * 64]) == 1
    assert capsys.readouterr().err == "review-ab aborted\n"
    assert not p.verifications
    assert r.main(["--expect-stage-sha256", p.stage_sha]) == 0
    assert capsys.readouterr().out == "review-ab complete\n"


def test_nonfinite_analysis_cannot_publish_nonstandard_or_partial_json(review, monkeypatch):
    p, r = review, review.runner
    monkeypatch.setattr(r.paired_effects, "analyze", lambda *args: {"point": float("nan")})
    with pytest.raises(ValueError):
        r.review_ab(expected_stage_sha256=p.stage_sha)
    assert not (p.stage / "result.json").exists()
