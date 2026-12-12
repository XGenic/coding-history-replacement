"""Synthetic only: exercise paired weighting, uncertainty, support, and leverage."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from exp02.common import hashed_seed


V4 = Path(__file__).resolve().parents[1]


@pytest.fixture
def effects(monkeypatch):
    spec = importlib.util.spec_from_file_location("feasibility_paired_effects", V4 / "paired_effects.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Most assertions concern point estimates. Uncertainty tests restore the
    # protocol's actual 2,000 draws; no study inputs or expensive fits are used.
    monkeypatch.setattr(module, "BOOTSTRAP_DRAWS", 0)
    return module


def _pair(pid, bid="b0", *, a=0.0, b=0.0, d=0.0, margin=0, target=999,
          source="qwen", stratum="visible_pass_one_round", n_hidden=10):
    def orders(value):
        cur, alt = value if isinstance(value, tuple) else (value, value)
        return {"cur_first": cur, "alt_first": alt}
    return {
        "problem_id": pid, "b_id": bid, "margin": margin, "n_hidden": n_hidden,
        "target": target, "source_model": source, "termination_stratum": stratum,
        "scores": {"a": orders(a), "b": orders(b), "d": orders(d)},
    }


def _effect(summary, contrast="a_minus_b", outcome="keep_logodds"):
    return summary["contrasts"][contrast][outcome]


def test_problem_means_not_pair_counts_define_all_paired_effects(effects):
    panel = [_pair("many", f"b{i}", a=4, b=0, d=1) for i in range(4)]
    panel += [_pair("sparse", a=-2, b=0, d=1)]
    original = deepcopy(panel)
    report = effects.analyze(panel, "synthetic-weights")
    full = report["overall"]
    assert full["n_pairs"] == 5
    assert full["n_problems"] == 2
    assert _effect(full)["estimate"] == pytest.approx(1)
    assert _effect(full, "a_minus_d")["estimate"] == pytest.approx(0)
    assert _effect(full, "b_minus_d")["estimate"] == pytest.approx(-1)
    assert _effect(full)["estimate"] != pytest.approx((4 * 4 - 2) / 5)
    assert full["conditions"]["a"]["mean_p_keep"]["estimate"] == pytest.approx(
        (expit(4) + expit(-2)) / 2)
    assert _effect(full, outcome="p_keep_difference")["estimate"] == pytest.approx(
        (expit(4) + expit(-2)) / 2 - 0.5)
    assert [row["n_pairs"] for row in report["per_problem"]] == [4, 1]
    assert [row["contrasts"]["a_minus_b"]["keep_logodds"] for row in report["per_problem"]] == [4, -2]
    assert report["primary_geometric_mean_odds_ratio"]["estimate"] == pytest.approx(np.e)
    assert "geometric" in report["primary_geometric_mean_odds_ratio"]["label"]
    assert panel == original


def test_orders_cancel_in_logit_space_before_conditional_probability(effects):
    report = effects.analyze([_pair("p", a=(6, -2), b=(2, -2), d=(-1, -1))], "synthetic-orders")
    full = report["overall"]
    assert full["conditions"]["a"]["mean_keep_logodds"]["estimate"] == 2
    assert full["conditions"]["a"]["mean_p_keep"]["estimate"] == pytest.approx(expit(2))
    assert full["conditions"]["a"]["mean_p_keep"]["estimate"] != pytest.approx((expit(6) + expit(-2)) / 2)
    assert _effect(full)["estimate"] == 2
    assert _effect(full["order_specific"]["cur_first"])["estimate"] == 4
    assert _effect(full["order_specific"]["alt_first"])["estimate"] == 0
    assert full["conditions"]["b"]["mean_p_keep"]["estimate"] == 0.5
    swapped = effects.analyze([_pair("p", a=(-2, 6), b=(-2, 2), d=(-1, -1))], "synthetic-orders")
    assert swapped["overall"]["conditions"] == full["conditions"]
    assert swapped["overall"]["contrasts"] == full["contrasts"]
    assert swapped["overall"]["order_specific"]["cur_first"] == full["order_specific"]["alt_first"]


def test_order_disagreement_separates_opposition_one_tie_and_both_ties(effects):
    panel = [_pair("p0", "b0", a=(3, -3), b=(0, 0)),
             _pair("p0", "b1", a=(0, 1), b=(0, 0)),
             _pair("p1", a=(0, 0), b=(1, 1))]
    disagreement = effects.analyze(panel, "synthetic-ties")["overall"]["order_disagreement"]
    a = disagreement["a"]
    assert a["n_pairs"] == 3 and a["n_problems"] == 2
    assert a["strict_opposite_pairs"] == 1
    assert a["one_tie_pairs"] == 1
    assert a["both_tie_pairs"] == 1
    assert a["nonidentical_decision_pairs"] == 2
    assert a["equal_problem_strict_opposite_rate"] == pytest.approx(0.25)
    assert a["equal_problem_any_tie_rate"] == pytest.approx(0.75)
    assert a["equal_problem_nonidentical_decision_rate"] == pytest.approx(0.5)
    assert sum(row["n_pairs"] for row in a["decision_table"]) == 3
    assert disagreement["b"]["strict_opposite_pairs"] == 0
    assert disagreement["b"]["both_tie_pairs"] == 2
    assert disagreement["d"]["both_tie_pairs"] == 3


def test_bootstrap_resamples_whole_problems_jointly_not_pairs_or_arms(effects, monkeypatch):
    monkeypatch.setattr(effects, "BOOTSTRAP_DRAWS", 2000)
    panel = ([_pair("p0", f"b{i}", a=1, b=0, d=-2) for i in range(4)]
             + [_pair("p1", a=15, b=10, d=8)]
             + [_pair("p2", f"b{i}", a=29, b=20, d=18) for i in range(2)])
    report = effects.analyze(panel, "synthetic-joint")
    full = report["overall"]
    seed = hashed_seed("bootstrap-feasibility-v4", "synthetic-joint")
    schedule = np.random.default_rng(seed).integers(3, size=(2000, 3))
    problem_effects = np.array([1.0, 5.0, 9.0])
    expected = np.percentile(problem_effects[schedule].mean(axis=1), [2.5, 97.5])
    assert _effect(full)["estimate"] == 5
    assert _effect(full)["ci95"] == pytest.approx(expected)
    assert full["bootstrap"]["seed"] == seed
    assert full["bootstrap"]["joint_across_conditions_orders_and_contrasts"] is True
    for name in ("a_minus_b", "a_minus_d", "b_minus_d"):
        metric = _effect(full, name)
        assert metric["n_valid_draws"] == 2000
        assert metric["n_invalid_draws"] == 0
        assert metric["invalid_draw_reasons"] == {}
    # b-d is identically two for every pair/problem. Joint draws preserve this
    # exactly; independently bootstrapped conditions would invent uncertainty.
    assert _effect(full, "b_minus_d")["ci95"] == [2, 2]
    independent_rng = np.random.default_rng(seed)
    b_draws = independent_rng.integers(3, size=(2000, 3))
    d_draws = independent_rng.integers(3, size=(2000, 3))
    independent = (np.array([0.0, 10.0, 20.0])[b_draws].mean(axis=1)
                   - np.array([-2.0, 8.0, 18.0])[d_draws].mean(axis=1))
    assert np.ptp(np.percentile(independent, [2.5, 97.5])) > 1
    pooled = np.array([1.0] * 4 + [5.0] + [9.0] * 2)
    pair_schedule = np.random.default_rng(seed).integers(len(pooled), size=(2000, len(pooled)))
    pooled_interval = np.percentile(pooled[pair_schedule].mean(axis=1), [2.5, 97.5])
    assert not np.allclose(expected, pooled_interval)
    for condition in effects.CONDITIONS:
        low, high = full["conditions"][condition]["mean_p_keep"]["ci95"]
        assert 0 <= low <= high <= 1
    for name, _, _ in effects.CONTRASTS:
        low, high = _effect(full, name, "p_keep_difference")["ci95"]
        assert -1 <= low <= high <= 1


def test_empty_and_one_original_cluster_never_receive_intervals(effects, monkeypatch):
    monkeypatch.setattr(effects, "BOOTSTRAP_DRAWS", 2000)
    empty = effects.analyze([], "synthetic-empty")
    metric = _effect(empty["overall"])
    assert metric["estimate"] is None and metric["ci95"] is None
    assert metric["ci95_suppression_reason"] == "undefined_point_estimate"
    assert metric["n_valid_draws"] == 0 and metric["n_invalid_draws"] == 2000
    assert metric["invalid_draw_reasons"] == {"no_contributing_problems": 2000}
    assert empty["per_problem"] == [] and empty["leave_one_problem_out"] == []
    assert empty["descriptive"]["coverage"]["near_boundary"]["pairs"]["fraction"] is None
    one = effects.analyze([_pair("only", "b0", a=2), _pair("only", "b1", a=4)], "synthetic-one")
    metric = _effect(one["overall"])
    assert metric["estimate"] == 3
    assert metric["ci95"] is None
    assert metric["ci95_suppression_reason"] == "insufficient_contributing_problems"
    assert metric["n_valid_draws"] == 2000
    loo = one["leave_one_problem_out"][0]
    assert loo["n_pairs"] == 0 and loo["n_problems"] == 0
    assert loo["contrasts"]["a_minus_b"]["keep_logodds"] is None
    assert loo["change_from_full_keep_logodds"]["a_minus_b"] is None
    json.dumps(empty, allow_nan=False)
    json.dumps(one, allow_nan=False)


def test_interval_requires_1900_finite_draws_and_defined_point(effects):
    samples = np.full(2000, np.nan)
    samples[:1899] = np.linspace(-1, 1, 1899)
    metric = effects._estimate(0.0, samples, 2)
    assert metric["n_valid_draws"] == 1899 and metric["n_invalid_draws"] == 101
    assert metric["invalid_draw_reasons"] == {"non_finite_bootstrap_estimate": 101}
    assert metric["ci95_suppression_reason"] == "insufficient_valid_draws"
    samples[1899] = 0
    metric = effects._estimate(0.0, samples, 2)
    assert metric["ci95"] is not None and metric["ci95_suppression_reason"] is None
    undefined = effects._estimate(float("nan"), samples, 2)
    assert undefined["ci95"] is None
    assert undefined["ci95_suppression_reason"] == "undefined_point_estimate"


def test_actual_history_and_source_subsets_use_usable_counts_and_fixed_seeds(effects, monkeypatch):
    monkeypatch.setattr(effects, "BOOTSTRAP_DRAWS", 2000)
    panel = [_pair("p0", "b0", a=1, source="qwen"),
             _pair("p0", "b1", a=3, source="ministral"),
             _pair("p1", a=5, source="qwen"),
             _pair("p2", a=-8, source="other", stratum="max_rounds")]
    report = effects.analyze(panel, "synthetic-strata")
    by_history = report["descriptive"]["by_termination"]
    assert [row["termination_stratum"] for row in by_history] == list(effects.TERMINATION_STRATA)
    assert [row["n_pairs"] for row in by_history] == [3, 0, 1, 0]
    assert [row["n_problems"] for row in by_history] == [2, 0, 1, 0]
    assert _effect(by_history[0])["estimate"] == 3.5
    assert _effect(by_history[0])["ci95"] is not None
    assert _effect(by_history[2])["estimate"] == -8  # negative effects are retained
    assert _effect(by_history[2])["ci95_suppression_reason"] == "insufficient_contributing_problems"
    for index in (1, 3):
        assert by_history[index]["status"] == "no_usable_complete_pairs"
        assert _effect(by_history[index])["estimate"] is None
    label = "termination_stratum:visible_pass_one_round"
    assert by_history[0]["bootstrap"]["seed"] == hashed_seed("bootstrap-feasibility-v4", "synthetic-strata", label)
    assert by_history[0]["bootstrap"]["subset_label"] == label
    assert all("history_problem_count" not in row for row in by_history)
    sources = {row["source_model"]: row for row in report["descriptive"]["by_source"]}
    assert list(sources) == ["ministral", "other", "qwen"]
    assert sources["qwen"]["n_pairs"] == 2 and sources["qwen"]["n_problems"] == 2
    assert _effect(sources["qwen"])["estimate"] == 3
    assert sources["ministral"]["n_pairs"] == 1 and sources["ministral"]["n_problems"] == 1
    assert sources["qwen"]["bootstrap"]["seed"] == hashed_seed(
        "bootstrap-feasibility-v4", "synthetic-strata", "source_model:qwen")
    empty_sources = effects.analyze([], "synthetic-empty-sources")["descriptive"]["by_source"]
    assert [row["source_model"] for row in empty_sources] == ["ministral", "qwen"]
    assert all(row["status"] == "no_usable_complete_pairs" for row in empty_sources)


def test_actual_margins_not_nominal_targets_determine_support_and_boundary_coverage(effects, monkeypatch):
    monkeypatch.setattr(effects, "BOOTSTRAP_DRAWS", 2000)
    panel = [_pair("p0", "b0", a=-1, margin=-4, target=1),
             _pair("p0", "b1", a=0, margin=0, target=8),
             _pair("p1", "b0", a=2, margin=1, target=-8),
             _pair("p1", "b1", a=4, margin=3, target=0),
             _pair("p2", a=6, margin=1, target=0)]
    report = effects.analyze(panel, "synthetic-margins")
    rows = report["descriptive"]["by_actual_margin"]
    assert [row["margin"] for row in rows] == [-4, 0, 1, 3]
    at_one = rows[2]
    assert at_one["n_pairs"] == 2 and at_one["n_problems"] == 2
    assert _effect(at_one)["estimate"] == 4
    assert at_one["conditions"]["a"]["mean_p_keep"]["estimate"] == pytest.approx((expit(2) + expit(6)) / 2)
    assert at_one["bootstrap"]["seed"] == hashed_seed(
        "bootstrap-feasibility-v4", "synthetic-margins", "actual_margin:1")
    assert _effect(at_one)["ci95"] is not None
    assert _effect(rows[0])["ci95"] is None
    coverage = report["descriptive"]["coverage"]
    assert coverage["near_boundary"]["pairs"] == {"numerator": 3, "denominator": 5, "fraction": 0.6}
    assert coverage["near_boundary"]["problems"] == {"numerator": 3, "denominator": 3, "fraction": 1}
    assert coverage["close_positive"]["pairs"]["numerator"] == 2
    assert coverage["close_positive"]["problems"]["numerator"] == 2
    assert coverage["nearest_boundary_margins"] == {"negative": -4, "zero_observed": True, "positive": 1}
    assert report["overall"]["n_pairs"] == 5  # no near-boundary restriction
    assert report["overall"]["support"]["actual_margin_range"] == [-4, 3]
    changed_targets = deepcopy(panel)
    for row in changed_targets:
        row["target"] = -row["target"] + 37
    assert effects.analyze(changed_targets, "synthetic-margins") == report


def test_leave_one_problem_out_exposes_leverage_without_pair_reweighting(effects):
    panel = ([_pair("p0", f"b{i}", a=0) for i in range(3)]
             + [_pair("p1", a=3), _pair("p2", a=12)])
    report = effects.analyze(panel, "synthetic-influence")
    assert _effect(report["overall"])["estimate"] == 5
    loo = report["leave_one_problem_out"]
    assert [row["omitted_problem_id"] for row in loo] == ["p0", "p1", "p2"]
    assert [row["n_pairs"] for row in loo] == [2, 4, 4]
    assert [row["n_problems"] for row in loo] == [2, 2, 2]
    assert [row["contrasts"]["a_minus_b"]["keep_logodds"] for row in loo] == [7.5, 6, 1.5]
    assert [row["change_from_full_keep_logodds"]["a_minus_b"] for row in loo] == [2.5, 1, -3.5]
    assert "ci95" not in loo[-1]["contrasts"]["a_minus_b"]


@pytest.mark.parametrize("mutation", [
    lambda row: row["scores"].pop("a"),
    lambda row: row["scores"]["b"].pop("alt_first"),
    lambda row: row["scores"]["d"].update(cur_first=float("nan")),
    lambda row: row["scores"]["a"].update(alt_first=float("inf")),
    lambda row: row["scores"]["a"].update(alt_first=True),
    lambda row: row.pop("source_model"),
    lambda row: row.update(termination_stratum="visible_pass"),
    lambda row: row.update(margin=True),
    lambda row: row.update(margin=11),
    lambda row: row.update(n_hidden=0),
])
def test_incomplete_or_corrupt_verified_panel_aborts_instead_of_dropping_pairs(effects, mutation):
    bad = _pair("bad")
    mutation(bad)
    with pytest.raises(ValueError):
        effects.analyze([_pair("good", a=7), bad], "synthetic-invalid")


def test_duplicate_or_inconsistent_problem_metadata_aborts(effects):
    with pytest.raises(ValueError, match="Duplicate"):
        effects.analyze([_pair("p"), _pair("p")], "synthetic-duplicate")
    with pytest.raises(ValueError, match="Inconsistent"):
        effects.analyze([_pair("p", "b0"), _pair("p", "b1", n_hidden=12)], "synthetic-suite")
    with pytest.raises(ValueError, match="Inconsistent"):
        effects.analyze([_pair("p", "b0"), _pair("p", "b1", stratum="max_rounds")], "synthetic-history")


def test_results_are_sorted_deterministic_strict_json_without_mutating_inputs(effects, monkeypatch):
    monkeypatch.setattr(effects, "BOOTSTRAP_DRAWS", 2000)
    panel = [_pair("z", "b2", a=(3, -1), source="ministral", margin=2),
             _pair("a", "b1", a=-4, margin=-1), _pair("a", "b0", a=8, margin=1)]
    original = deepcopy(panel)
    forward = effects.analyze(panel, "synthetic-deterministic")
    backward = effects.analyze(list(reversed(panel)), "synthetic-deterministic")
    assert forward == backward
    assert forward["overall"]["problem_ids"] == ["a", "z"]
    assert panel == original
    json.dumps(forward, allow_nan=False)


def test_geometric_or_numeric_limits_do_not_corrupt_json(effects, monkeypatch):
    monkeypatch.setattr(effects, "BOOTSTRAP_DRAWS", 2000)
    report = effects.analyze([_pair("p0", a=750), _pair("p1", a=750)], "synthetic-large-or")
    assert _effect(report["overall"])["estimate"] == 750
    odds = report["primary_geometric_mean_odds_ratio"]
    assert odds["estimate"] is None and odds["suppression_reason"] == "numerical_overflow"
    assert odds["ci95"] is None and odds["ci95_suppression_reason"] == "numerical_overflow"
    json.dumps(report, allow_nan=False)


def test_nonrepresentable_derived_contrast_aborts_without_partial_results(effects):
    maximum = np.finfo(float).max
    with pytest.raises(ValueError, match="finite numeric range"):
        effects.analyze([_pair("p", a=maximum, b=-maximum)], "synthetic-overflow")
