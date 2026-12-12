"""Synthetic-only controller review checks; no study scores, private cases or GPU."""

from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from scipy.special import expit


V4 = Path(__file__).resolve().parents[1]


def valid_curves():
    return {
        "raw": {
            "fit": {"status": "ok", "beta0": 0.0, "beta1": -1.0, "m50": 0.0, "identification": "identified"},
            "bootstrap": {"draws": 2000, "n_valid_m50": 2000, "m50_ci95": [-0.2, 0.2],
                          "m50_ci95_suppression_reason": None},
            "leave_one_out": [],
        },
        "fractional": {"fit": {"identification": "unidentified"}},
        "bootstrap_seed": 123,
    }


def observation(pid, bid, margin, cur, alt, *, target=1, source="qwen", stratum="visible_pass_one_round"):
    return {"problem_id": pid, "b_id": bid, "margin": margin, "target": target, "n_hidden": 30,
            "source_model": source, "cur_first": cur, "alt_first": alt, "termination_stratum": stratum}


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_review_d", V4 / "review_d.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    here = tmp_path / "feasibility-v4"
    here.mkdir()
    monkeypatch.setattr(runner, "_HERE", here)
    monkeypatch.setattr(runner.score_inputs, "_BASE", tmp_path)
    for name in runner.IMPLEMENTATIONS:
        (here / name).write_text("synthetic pinned implementation: " + name)
    stage = here / "operations" / "review-d"
    stage.mkdir(parents=True)
    pairs = []
    for i in range(46):
        target = (0, 1, -2, 2, 8)[i // 10]
        pairs.append({"problem_id": f"p{i % 10}", "b_id": f"b{i}", "margin": target, "target": target,
                      "n_hidden": 30, "n_pass_a": 10, "n_pass_b": 10 + target,
                      "source_model": "qwen" if i % 2 == 0 else "ministral"})
    history = {f"p{i}": {"rounds": 1 if i < 3 else 2 if i < 6 else 3,
                         "stop_reason": "visible_pass" if i < 6 else "max_rounds"} for i in range(10)}
    manifest = {"pairs": pairs, "history": history, "dataset_sha256": "a" * 64,
                "contexts_sha256": "c" * 64, "protocol_sha256": "f" * 64,
                "grade_b_result_sha256": runner.score_inputs.GRADE_B_RESULT_SHA256, "implementation_sha256": {}}
    manifest_root = tmp_path / "runs" / runner.score_inputs.RUN_ID
    manifest_root.mkdir(parents=True)

    def save(path, value):
        path.write_bytes(runner._SAFE._json_bytes(value))
        return runner._SAFE._file_sha(path)

    manifest_path = manifest_root / "manifest.json"
    manifest_sha = save(manifest_path, manifest)
    monkeypatch.setattr(runner, "MANIFEST_SHA256", manifest_sha)
    binding = runner.checkpoint_d._binding(manifest, manifest_sha)
    root = runner.checkpoint_d._root()
    root.mkdir(parents=True)
    scores = []
    for pair in pairs:
        for order in runner.ORDERS:
            signed = -pair["margin"] + (0.5 if order == "cur_first" else -0.5)
            letters = ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                       else {"incumbent": "B", "alternative": "A"})
            raw = {letters["incumbent"]: -20 + signed / 2, letters["alternative"]: -20 - signed / 2}
            scores.append({**{name: pair[name] for name in ("problem_id", "b_id", "margin", "target")},
                           "condition": "d", "order": order, "letters": letters, "incumbent_kind": "A",
                           "key": f"{pair['problem_id']}|d|{pair['b_id']}|{order}", "binding": binding,
                           "attempt_id": "a" * 32, "benchmark_sha256": "b" * 64,
                           "logprob_A": raw["A"], "logprob_B": raw["B"], "logodds_keep": signed})
    scores_path = root / "scores_d.jsonl"
    scores_path.write_bytes(b"".join(runner._SAFE._jsonl_line(row) for row in scores))
    receipt = {"binding": binding, "attempt_id": "a" * 32,
               "sha256": {"scores_d.jsonl": runner._SAFE._file_sha(scores_path), "benchmark.json": "b" * 64},
               "wall_seconds": 12.0, "metrics": {"n_forwards": 92, "forward_seconds": 10.0}}
    receipt_path = root / "receipt.json"
    receipt_sha = save(receipt_path, receipt)
    monkeypatch.setattr(runner, "CHECKPOINT_RECEIPT_SHA256", receipt_sha)
    inputs = {"action": "review-d", "manifest_sha256": manifest_sha, "checkpoint_receipt_sha256": receipt_sha,
              "implementation_sha256": {name: runner._SAFE._file_sha(here / name) for name in runner.IMPLEMENTATIONS}}
    inputs_path = stage / "inputs.json"
    stage_sha = save(inputs_path, inputs)
    p = SimpleNamespace(runner=runner, here=here, stage=stage, manifest=manifest, manifest_path=manifest_path,
                        receipt=receipt, receipt_path=receipt_path, scores=scores, scores_path=scores_path,
                        inputs=inputs, inputs_path=inputs_path, stage_sha=stage_sha, save=save,
                        verifications=[], analyses=[])

    def verify(*, expected_sha256):
        p.verifications.append(expected_sha256)
        return deepcopy(receipt)

    def analyze(rows, digest):
        p.analyses.append((deepcopy(rows), digest))
        return valid_curves()

    def forbidden(*args, **kwargs):
        pytest.fail("Offline review crossed the paid runtime boundary")

    monkeypatch.setattr(runner.checkpoint_d, "verify_complete", verify)
    monkeypatch.setattr(runner.checkpoint_d, "_new_scorer", forbidden)
    monkeypatch.setattr(runner.checkpoint_d.checkpoint_x, "_hardware", forbidden)
    monkeypatch.setattr(runner.d_curves, "analyze", analyze)
    monkeypatch.setattr(runner, "version", lambda name: runner.DEPENDENCIES[name])
    return p


def test_complete_review_authenticates_consumed_bytes_and_publishes_only_sanitized_result(review):
    p, r = review, review.runner
    paths = [p.manifest_path, p.receipt_path, p.scores_path, p.inputs_path]
    before = {path: path.read_bytes() for path in paths}
    result = r.review_d(expected_stage_sha256=p.stage_sha)
    assert json.loads((p.stage / "result.json").read_text()) == result
    assert {path.name for path in p.stage.iterdir()} == {"inputs.json", "result.json"}
    assert {path: path.read_bytes() for path in paths} == before
    assert p.verifications == [r.MANIFEST_SHA256]
    rows, digest = p.analyses[0]
    assert digest == p.manifest["dataset_sha256"] and len(rows) == 46
    assert {row["problem_id"] for row in rows} == {f"p{i}" for i in range(10)}
    assert all((row["cur_first"] + row["alt_first"]) / 2 == -row["margin"] for row in rows)
    assert result["counts"] == {"problems": 10, "pairs": 46, "d_cells": 92, "missing_d_cells": 0}
    assert result["provenance"]["dependencies"] == {"numpy": "2.5.4", "scipy": "1.18.1"}
    assert result["provenance"]["scores_d_sha256"] == p.receipt["sha256"]["scores_d.jsonl"]
    assert result["gate"]["status"] == "pass"
    assert result["a"] == result["b"] == {"status": "unmeasured", "authorized": False}
    assert not result["ab_authorized"] and not result["further_paid_continuation_authorized"]
    assert result["attrition"]["status"] == "unavailable"
    assert "logprob_A" not in json.dumps(result) and "text" not in result
    with pytest.raises(FileExistsError):
        r.review_d(expected_stage_sha256=p.stage_sha)
    assert len(p.analyses) == len(p.verifications) == 1


@pytest.mark.parametrize("damage", ["wrong-digest", "action", "extra-field", "manifest-pin", "receipt-pin", "code-pin", "code-keys", "noncanonical", "changed-code"])
def test_controller_stage_and_code_authentication_precede_data_reads(review, damage):
    p, r = review, review.runner
    if damage == "wrong-digest":
        digest = "0" * 64
    else:
        inputs = deepcopy(p.inputs)
        if damage == "action":
            inputs["action"] = "run-ab"
        elif damage == "extra-field":
            inputs["allow_ab"] = True
        elif damage == "manifest-pin":
            inputs["manifest_sha256"] = "0" * 64
        elif damage == "receipt-pin":
            inputs["checkpoint_receipt_sha256"] = "0" * 64
        elif damage == "code-pin":
            inputs["implementation_sha256"]["review_d.py"] = "0" * 64
        elif damage == "code-keys":
            inputs["implementation_sha256"].pop("d_curves.py")
        elif damage == "changed-code":
            (p.here / "d_curves.py").write_text("unsealed source")
        if damage == "noncanonical":
            p.inputs_path.write_text(json.dumps(inputs))
            digest = r._SAFE._file_sha(p.inputs_path)
        else:
            digest = p.save(p.inputs_path, inputs)
    with pytest.raises(ValueError):
        r.review_d(expected_stage_sha256=digest)
    assert not p.verifications and not p.analyses and not (p.stage / "result.json").exists()


@pytest.mark.parametrize("package", ["numpy", "scipy"])
def test_unpinned_runtime_stops_before_checkpoint_consumption(review, monkeypatch, package):
    p = review
    monkeypatch.setattr(p.runner, "version", lambda name: "wrong-version" if name == package else p.runner.DEPENDENCIES[name])
    with pytest.raises(ValueError, match="pinned runtime"):
        p.runner.review_d(expected_stage_sha256=p.stage_sha)
    assert not p.verifications and not (p.stage / "result.json").exists()


@pytest.mark.parametrize("damage", ["scores", "manifest", "receipt", "verified-receipt", "symlink"])
def test_corruption_after_portable_verification_cannot_be_consumed(review, monkeypatch, damage):
    p, r = review, review.runner
    if damage == "verified-receipt":
        monkeypatch.setattr(r.checkpoint_d, "verify_complete", lambda **kwargs: {**p.receipt, "attempt_id": "f" * 32})
    elif damage == "symlink":
        original = p.scores_path.with_name("other.jsonl")
        p.scores_path.rename(original)
        p.scores_path.symlink_to(original)
    else:
        path = {"scores": p.scores_path, "manifest": p.manifest_path, "receipt": p.receipt_path}[damage]
        with path.open("ab") as handle:
            handle.write(b" ")
    with pytest.raises(ValueError):
        r.review_d(expected_stage_sha256=p.stage_sha)
    assert not p.analyses and not (p.stage / "result.json").exists()


@pytest.mark.parametrize("damage", ["missing", "duplicate", "foreign", "condition", "order", "letters", "margin", "target", "raw-positive", "raw-nan", "raw-missing", "signed", "binding", "attempt", "benchmark"])
def test_pair_join_rejects_incomplete_mismatched_or_untrusted_cells(review, damage):
    p = review
    scores = deepcopy(p.scores)
    row = scores[0]
    if damage == "missing":
        scores.pop()
    elif damage == "duplicate":
        scores[-1] = deepcopy(row)
    elif damage == "foreign":
        row["problem_id"] = "not-selected"
    elif damage == "condition":
        row["condition"] = "a"
    elif damage == "order":
        row["order"] = "alt_first"
    elif damage == "letters":
        row["letters"] = {"incumbent": "B", "alternative": "A"}
    elif damage in ("margin", "target"):
        row[damage] += 1
    elif damage == "raw-positive":
        row["logprob_A"] = 0.1
    elif damage == "raw-nan":
        row["logprob_B"] = float("nan")
    elif damage == "raw-missing":
        row.pop("logprob_A")
    elif damage == "signed":
        row["logodds_keep"] *= -1
    elif damage == "binding":
        row["binding"]["stage_sha256"] = "0" * 64
    elif damage == "attempt":
        row["attempt_id"] = "f" * 32
    else:
        row["benchmark_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        p.runner.pair_scores(p.manifest, p.receipt, scores)


@pytest.mark.parametrize("damage", ["pair-count", "cluster-count", "duplicate-pair", "realized-margin", "denominator", "noninteger-target"])
def test_pair_join_requires_exact_selected_cohort_and_realized_counts(review, damage):
    p = review
    manifest = deepcopy(p.manifest)
    pair = manifest["pairs"][0]
    if damage == "pair-count":
        manifest["pairs"].pop()
    elif damage == "cluster-count":
        manifest["history"].pop("p9")
    elif damage == "duplicate-pair":
        manifest["pairs"][-1] = deepcopy(pair)
    elif damage == "realized-margin":
        pair["n_pass_b"] += 1
    elif damage == "denominator":
        pair["n_hidden"] = 0
    else:
        pair["target"] = False
    with pytest.raises(ValueError):
        p.runner.pair_scores(manifest, p.receipt, p.scores)


def test_probability_aggregation_is_order_symmetric_pairwise_and_equal_problem(review):
    r = review.runner
    rows = [observation("p", "a", 3, 8, -2), observation("p", "b", 3, 0, 0),
            observation("q", "c", 3, -4, -4)]
    summary = r.summarize(rows)
    expected = ((float(expit(-3)) + 0.5) / 2 + float(expit(4))) / 2
    assert summary["equal_problem_mean_p_switch"] == pytest.approx(expected)
    assert summary["equal_problem_mean_keep_logodds"] == pytest.approx(-1.25)
    assert summary["equal_problem_mean_p_switch"] != pytest.approx(float(expit(1.25)))
    assert summary["equal_problem_mean_p_switch"] != pytest.approx((float(expit(-3)) + 0.5 + float(expit(4))) / 3)
    assert summary["per_problem"][0]["mean_p_switch"] != pytest.approx(((float(expit(-8)) + float(expit(2))) / 2 + 0.5) / 2)
    assert summary["n_problems"] == 2 and [row["n_pairs"] for row in summary["per_problem"]] == [2, 1]
    assert summary["orders"]["cur_first"]["equal_problem_mean_p_switch"] == pytest.approx(
        ((float(expit(-8)) + 0.5) / 2 + float(expit(4))) / 2)


def test_actual_minimum_positive_and_near_coverage_ignore_nominal_targets(review):
    r = review.runner
    rows = [observation("p", "a", -2, 2, 2, target=-2), observation("p", "b", 3, -1, -1, target=1),
            observation("q", "c", 5, -8, -8, target=2), observation("q", "d", 0, 0, 0, target=0)]
    history = {"p": {"stop_reason": "visible_pass", "rounds": 1}, "q": {"stop_reason": "visible_pass", "rounds": 1}}
    descriptive = r.describe(rows, history)
    smallest = descriptive["smallest_observed_positive_margin"]
    assert smallest["margin"] == 3 and smallest["n_pairs"] == smallest["n_problems"] == 1
    assert smallest["per_problem"][0]["problem_id"] == "p"
    assert descriptive["coverage"]["near_boundary"] == {
        "pairs": {"numerator": 2, "denominator": 4}, "problems": {"numerator": 2, "denominator": 2}}
    assert descriptive["coverage"]["close_positive"]["pairs"] == {"numerator": 0, "denominator": 4}
    assert r.evaluate_gate(valid_curves(), descriptive)["components"]["empirical_ceiling"]["p_switch"] == pytest.approx(float(expit(1)))


def gate_description(r, *, probability=0.8, clusters=2):
    return {"by_actual_margin": [{"margin": -2}, {"margin": 3}], "overall": {"n_problems": clusters},
            "smallest_observed_positive_margin": {"margin": 3, "equal_problem_mean_p_switch": probability,
                                                  "n_pairs": 3, "n_problems": 2, "per_problem": []}}


@pytest.mark.parametrize("probability,passed", [(math.nextafter(0.95, 0.0), True), (0.95, False), (math.nextafter(0.95, 1.0), False)])
def test_empirical_ceiling_is_strict_including_exact_threshold(review, probability, passed):
    gate = review.runner.evaluate_gate(valid_curves(), gate_description(review.runner, probability=probability))
    assert gate["components"]["empirical_ceiling"]["passed"] is passed
    assert gate["status"] == ("pass" if passed else "stop") and gate["ab_authorized"] is False
    assert gate["components"]["usable_crossing"]["passed"]
    assert gate["components"]["crossing_uncertainty"]["passed"]


@pytest.mark.parametrize("slope,empirical,passed", [(-10.0, 0.8, True), (-0.01, 0.96, False)])
def test_empirical_not_fitted_ceiling_is_an_independent_gate(review, slope, empirical, passed):
    curves = valid_curves()
    curves["raw"]["fit"]["beta1"] = slope
    fitted = float(expit(-slope * 3))
    assert (fitted < 0.95) is not passed
    gate = review.runner.evaluate_gate(curves, gate_description(review.runner, probability=empirical))
    assert gate["passed"] is passed
    assert all(gate["components"][name]["passed"] for name in ("negative_slope", "usable_crossing", "crossing_uncertainty"))


@pytest.mark.parametrize("damage,component", [
    ("positive-slope", "negative_slope"), ("flat-slope", "negative_slope"), ("unidentified", "usable_crossing"),
    ("remote-crossing", "usable_crossing"), ("failed-fit", "usable_crossing"), ("undefined-point", "usable_crossing"),
    ("missing-ci", "crossing_uncertainty"), ("too-few-draws", "crossing_uncertainty"),
    ("wrong-denominator", "crossing_uncertainty"), ("one-original-cluster", "crossing_uncertainty"),
])
def test_crossing_and_uncertainty_failures_stop_without_becoming_null_effects(review, damage, component):
    curves = valid_curves()
    fit, bootstrap = curves["raw"]["fit"], curves["raw"]["bootstrap"]
    description = gate_description(review.runner, probability=0.4)
    if damage == "positive-slope":
        fit["beta1"] = 1.0
    elif damage == "flat-slope":
        fit["beta1"] = -1e-10
    elif damage == "unidentified":
        fit["identification"] = "nonnegative_slope"
    elif damage == "remote-crossing":
        fit["m50"] = 4.0
    elif damage == "failed-fit":
        fit["status"] = "optimization_failed"
    elif damage == "undefined-point":
        fit["m50"] = None
    elif damage == "missing-ci":
        bootstrap["m50_ci95"] = None
    elif damage == "too-few-draws":
        bootstrap["n_valid_m50"] = 1899
    elif damage == "wrong-denominator":
        bootstrap["draws"] = 1999
    else:
        description["overall"]["n_problems"] = 1
    gate = review.runner.evaluate_gate(curves, description)
    assert gate["status"] == "stop" and not gate["components"][component]["passed"]
    assert gate["components"]["empirical_ceiling"]["passed"] and gate["reasons"]
    assert gate["ab_authorized"] is False and "not a history-effect estimate or null result" in gate["interpretation"]


def test_no_observed_positive_margin_is_an_explicit_stop(review):
    description = gate_description(review.runner)
    description["smallest_observed_positive_margin"] = None
    gate = review.runner.evaluate_gate(valid_curves(), description)
    assert gate["status"] == "stop"
    assert gate["components"]["empirical_ceiling"]["reason"] == "no usable observed positive margin"


def test_signed_ties_are_not_silently_classified_as_keep_or_strict_disagreement(review):
    rows = [observation("p", "a", 0, 0, 0), observation("p", "b", 1, 0, 2),
            observation("p", "c", 2, -2, 2), observation("q", "d", 3, 2, 2)]
    disagreement = review.runner.summarize(rows)["order_disagreement"]
    assert (disagreement["strict_opposite_pairs"], disagreement["one_tie_pairs"], disagreement["both_tie_pairs"]) == (1, 1, 1)
    assert disagreement["equal_problem_strict_opposite_rate"] == pytest.approx(1 / 6)
    assert disagreement["equal_problem_any_tie_rate"] == pytest.approx(1 / 3)
    assert disagreement["equal_problem_nonidentical_decision_rate"] == pytest.approx(1 / 3)
    assert next(row for row in disagreement["decision_table"] if row["cur_first"] == row["alt_first"] == "tie")["n_pairs"] == 1


def test_termination_and_source_summaries_use_actual_contributors_not_attempted_balance(review):
    r = review.runner
    rows = [observation("p", "a", -2, 1, 1, source="qwen"),
            observation("p", "b", 1, -1, -1, source="qwen"),
            observation("q", "c", 2, -2, -2, source="ministral", stratum="max_rounds"),
            observation("z", "d", 4, -3, -3, source="qwen", stratum="other_or_incomplete")]
    history = {"p": {"stop_reason": "visible_pass", "rounds": 1}, "q": {"stop_reason": "max_rounds", "rounds": 3},
               "z": {"stop_reason": "interrupted", "rounds": 2}}
    descriptive = r.describe(rows, history)
    strata = {row["termination_stratum"]: row for row in descriptive["by_termination"]}
    assert strata["max_rounds"]["n_problems"] == 1 and strata["max_rounds"]["n_pairs"] == 1
    assert strata["visible_pass_two_or_three_rounds"]["n_problems"] == 0
    assert strata["visible_pass_two_or_three_rounds"]["equal_problem_mean_p_switch"] is None
    assert strata["other_or_incomplete"]["history_problem_count"] == strata["other_or_incomplete"]["n_problems"] == 1
    sources = {row["source_model"]: row for row in descriptive["by_source"]}
    assert sources["qwen"]["n_pairs"] == 3 and sources["qwen"]["n_problems"] == 2
    assert sources["qwen"]["equal_problem_mean_p_switch"] == pytest.approx((0.5 + float(expit(3))) / 2)
    assert len(descriptive["by_problem"]) == 3


def test_optional_grade_b_attrition_is_pinned_and_does_not_copy_private_or_raw_rows(review, monkeypatch):
    p, r = review, review.runner
    path = p.here / "operations" / "grade-b" / "result.json"
    path.parent.mkdir()
    fields = {"stage_counts": {"original_problems": 30, "strict_partial_problems": 11},
              "stage_yields": {"strict_partial": {"numerator": 11, "denominator": 30}},
              "per_source": {"qwen": {"attempted": 165}}, "per_target": [], "per_problem": [], "coverage": {}}
    grade = {"action": "grade-b", "selection": {"selected_pairs": p.manifest["pairs"], **fields},
             "grades": [{"unapproved_payload": "must not be copied"}]}
    digest = p.save(path, grade)
    monkeypatch.setattr(r.score_inputs, "GRADE_B_RESULT_SHA256", digest)
    attrition = r._attrition(p.manifest)
    assert attrition == {"status": "available", "sha256": digest, **fields}
    with path.open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError):
        r._attrition(p.manifest)


def test_optional_attrition_rejects_a_different_selected_roster_even_with_authenticated_bytes(review, monkeypatch):
    p, r = review, review.runner
    path = p.here / "operations" / "grade-b" / "result.json"
    path.parent.mkdir()
    digest = p.save(path, {"action": "grade-b", "selection": {"selected_pairs": []}})
    monkeypatch.setattr(r.score_inputs, "GRADE_B_RESULT_SHA256", digest)
    with pytest.raises(ValueError, match="selection differs"):
        r._attrition(p.manifest)


def test_cli_is_controller_only_sanitizes_failures_and_leaves_no_failed_result(review, capsys):
    p, r = review, review.runner
    with pytest.raises(SystemExit):
        r.main([])
    assert not p.verifications
    capsys.readouterr()
    assert r.main(["--expect-stage-sha256", "0" * 64]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "review-d aborted\n"
    assert not (p.stage / "result.json").exists()
    assert r.main(["--expect-stage-sha256", p.stage_sha]) == 0
    assert capsys.readouterr().out == "review-d complete\n"
    assert json.loads((p.stage / "result.json").read_text())["gate"]["status"] == "pass"


def test_failed_gate_is_persisted_as_stop_and_never_authorizes_ab(review, monkeypatch):
    p, r = review, review.runner
    curves = valid_curves()
    curves["raw"]["fit"].update({"m50": None, "identification": "outside_observed_support"})
    monkeypatch.setattr(r.d_curves, "analyze", lambda *args: curves)
    result = r.review_d(expected_stage_sha256=p.stage_sha)
    persisted = json.loads((p.stage / "result.json").read_text())
    assert persisted["gate"]["status"] == "stop" and persisted["gate"]["reasons"]
    assert persisted == result and persisted["curves"]["raw"]["fit"]["m50"] is None
    assert persisted["a"] == persisted["b"] == {"status": "unmeasured", "authorized": False}
    assert not persisted["ab_authorized"] and not persisted["gate"]["ab_authorized"]


def test_exact_minimum_bootstrap_validity_is_reportable_without_a_subgroup_gate(review):
    curves = valid_curves()
    curves["raw"]["bootstrap"]["n_valid_m50"] = 1900
    gate = review.runner.evaluate_gate(curves, gate_description(review.runner))
    assert gate["passed"] and gate["components"]["crossing_uncertainty"]["n_valid_m50"] == 1900
    assert curves["fractional"]["fit"]["identification"] == "unidentified"


def test_nonfinite_analysis_cannot_publish_a_partial_or_nonstandard_json_report(review, monkeypatch, capsys):
    p, r = review, review.runner
    curves = valid_curves()
    curves["raw"]["bootstrap"]["m50_ci95"][0] = float("nan")
    monkeypatch.setattr(r.d_curves, "analyze", lambda *args: curves)
    assert r.main(["--expect-stage-sha256", p.stage_sha]) == 1
    assert capsys.readouterr().err == "review-d aborted\n"
    assert {path.name for path in p.stage.iterdir()} == {"inputs.json"}
