"""Synthetic, CPU-only coverage of saved-score curves; no study inputs are read."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from exp02.common import hashed_seed
from exp02.curve import _fit_logistic


V4 = Path(__file__).resolve().parents[1]


@pytest.fixture
def curves(monkeypatch):
    spec = importlib.util.spec_from_file_location("feasibility_d_curves", V4 / "d_curves.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Point-estimate tests need no bootstrap. Bootstrap tests explicitly restore
    # 2,000 draws and substitute a deterministic optimizer, not study scores.
    monkeypatch.setattr(module, "BOOTSTRAP_DRAWS", 0)
    return module


def _pairs(problem_id, margins, *, n_hidden=10, beta0=0.6, beta1=-0.5):
    return [
        {"problem_id": problem_id, "b_id": f"b{index}", "margin": margin,
         "n_hidden": n_hidden, "target": 100 + index,
         "cur_first": beta0 + beta1 * margin,
         "alt_first": beta0 + beta1 * margin}
        for index, margin in enumerate(margins)
    ]


def _constant_optimizer(beta0=0.0, beta1=-1.0, status="ok"):
    def fit(_margins, _p_keep, _weights):
        return {"status": status, "beta0": beta0, "beta1": beta1}
    return fit


def test_unequal_pair_counts_give_equal_problem_weight_and_unweighted_coverage(curves):
    pairs = (_pairs("a", [-2, -1, 0, 1, 2, 2], beta0=1.0, beta1=-0.4)
             + _pairs("b", [-2, 2], beta0=-1.0, beta1=-0.8))
    original = deepcopy(pairs)
    report = curves.analyze(pairs, "synthetic")
    margins = np.array([pair["margin"] for pair in pairs], dtype=float)
    probabilities = expit([pair["cur_first"] for pair in pairs])
    weights = np.array([1 / 6] * 6 + [1 / 2] * 2)
    expected = _fit_logistic(margins, probabilities, weights)
    pair_weighted = _fit_logistic(margins, probabilities)
    actual = report["raw"]["fit"]
    assert actual["beta0"] == pytest.approx(expected["beta0"], abs=1e-10)
    assert actual["beta1"] == pytest.approx(expected["beta1"], abs=1e-10)
    assert abs(actual["beta0"] - pair_weighted["beta0"]) > 0.1
    assert pairs == original
    assert report["n_pairs"] == 8
    assert report["n_problems"] == 2
    support = report["raw"]["support"]
    assert support["range"] == [-2, 2]
    at_two = next(row for row in support["by_margin"] if row["margin"] == 2)
    assert at_two == {"margin": 2.0, "n_pairs": 3, "n_problems": 2, "problem_ids": ["a", "b"]}
    assert support["by_problem"][0] == {
        "problem_id": "a", "n_pairs": 6, "range": [-2.0, 2.0],
        "distinct_margins": [-2.0, -1.0, 0.0, 1.0, 2.0],
    }
    for branch in ("raw", "fractional"):
        loo = report[branch]["leave_one_out"]
        assert [row["omitted_problem_id"] for row in loo] == ["a", "b"]
        assert [row["n_pairs"] for row in loo] == [2, 6]
        assert [row["n_problems"] for row in loo] == [1, 1]
        scale = 1 if branch == "raw" else 10
        assert loo[0]["fit"]["beta0"] == pytest.approx(-1, abs=1e-5)
        assert loo[0]["fit"]["beta1"] == pytest.approx(-0.8 * scale, abs=1e-5)
        assert loo[1]["fit"]["beta0"] == pytest.approx(1, abs=1e-5)
        assert loo[1]["fit"]["beta1"] == pytest.approx(-0.4 * scale, abs=1e-5)


def test_orders_are_averaged_in_logit_space_and_order_fits_are_non_gating(curves):
    pairs = _pairs("a", [-3, -1, 0, 2, 4], beta0=1, beta1=-0.6)
    for pair in pairs:
        pair["cur_first"] += 2
        pair["alt_first"] -= 2
    report = curves.analyze(pairs, "synthetic")
    fit = report["raw"]["fit"]
    assert fit["beta0"] == pytest.approx(1, abs=1e-5)
    assert fit["beta1"] == pytest.approx(-0.6, abs=1e-5)
    assert fit["m50"] == pytest.approx(1 / 0.6, abs=1e-5)
    wrong_probabilities = (
        expit([pair["cur_first"] for pair in pairs])
        + expit([pair["alt_first"] for pair in pairs])
    ) / 2
    wrong = _fit_logistic(np.array([pair["margin"] for pair in pairs]), wrong_probabilities)
    assert abs(fit["beta0"] - wrong["beta0"]) > 0.1
    orders = report["order_specific_raw"]
    assert orders["gating"] is False
    assert "bootstrap" not in orders["cur_first"]
    assert orders["cur_first"]["fit"]["beta0"] == pytest.approx(3, abs=1e-5)
    assert orders["alt_first"]["fit"]["beta0"] == pytest.approx(-1, abs=1e-5)
    assert orders["cur_first"]["fit"]["m50"] is None
    assert orders["cur_first"]["fit"]["identification"] == "crossing_outside_support"
    assert orders["alt_first"]["fit"]["m50"] == pytest.approx(-1 / 0.6, abs=1e-5)
    swapped = deepcopy(pairs)
    for pair in swapped:
        pair["cur_first"], pair["alt_first"] = pair["alt_first"], pair["cur_first"]
    swapped_report = curves.analyze(swapped, "synthetic")
    assert swapped_report["raw"] == report["raw"]
    assert swapped_report["fractional"] == report["fractional"]
    assert swapped_report["order_specific_raw"]["cur_first"] == orders["alt_first"]


def test_fractional_predictor_uses_each_pairs_own_suite_size_on_identical_pairs(curves):
    pairs = (_pairs("a", [-2, 0, 2], n_hidden=10)
             + _pairs("b", [-8, 0, 8], n_hidden=40))
    for pair in pairs:
        pair["cur_first"] = pair["alt_first"] = 0.2 - 4 * pair["margin"] / pair["n_hidden"]
    report = curves.analyze(pairs, "synthetic")
    fractional = report["fractional"]
    assert fractional["fit"]["beta0"] == pytest.approx(0.2, abs=1e-5)
    assert fractional["fit"]["beta1"] == pytest.approx(-4, abs=1e-5)
    assert fractional["fit"]["m50"] == pytest.approx(0.05, abs=1e-5)
    assert report["raw"]["support"]["range"] == [-8, 8]
    assert fractional["support"]["range"] == [-0.2, 0.2]
    assert report["raw"]["support"]["n_pairs"] == fractional["support"]["n_pairs"] == 6
    assert abs(report["raw"]["fit"]["beta1"] - fractional["fit"]["beta1"]) > 1
    assert report["raw"]["fit"]["m50"] > fractional["fit"]["m50"]


@pytest.mark.parametrize("slope,identification", [
    (-1e-8, "identified"), (-0.5e-8, "flat_slope"), (0.0, "flat_slope"),
    (0.5e-8, "flat_slope"), (1e-8, "positive_slope"), (1.0, "positive_slope"),
])
def test_negative_nonflat_threshold_includes_negative_epsilon(curves, monkeypatch, slope, identification):
    monkeypatch.setattr(curves, "_fit_logistic", _constant_optimizer(beta1=slope))
    fit = curves._fit(np.array([-1.0, 1.0]), np.array([0.6, 0.4]), np.ones(2))
    assert fit["slope_threshold"] == 1e-8
    assert fit["identification"] == identification
    assert fit["beta1"] == slope
    assert fit["m50"] == (0.0 if identification == "identified" else None)


@pytest.mark.parametrize("beta0,beta1,status,identification", [
    (0.0, -1.0, "optimization_failed", "optimization_failed"),
    (float("nan"), -1.0, "ok", "nonfinite_fit"),
    (0.0, float("inf"), "ok", "nonfinite_fit"),
    (1e308, -1e-8, "ok", "nonfinite_crossing"),
    (3.0, -1.0, "ok", "crossing_outside_support"),
])
def test_invalid_fits_never_supply_a_crossing_or_nonfinite_json(
    curves, monkeypatch, beta0, beta1, status, identification,
):
    monkeypatch.setattr(curves, "_fit_logistic", _constant_optimizer(beta0, beta1, status))
    fit = curves._fit(np.array([-2.0, 2.0]), np.array([0.6, 0.4]), np.ones(2))
    assert fit["m50"] is None
    assert fit["identification"] == identification
    json.dumps(fit, allow_nan=False)


@pytest.mark.parametrize("beta0", [-2.0, 2.0])
def test_crossings_on_observed_boundaries_are_not_extrapolated(curves, monkeypatch, beta0):
    monkeypatch.setattr(curves, "_fit_logistic", _constant_optimizer(beta0=beta0))
    fit = curves._fit(np.array([-2.0, 2.0]), np.array([0.6, 0.4]), np.ones(2))
    assert fit["identification"] == "identified"
    assert fit["m50"] == beta0


def test_draw_support_ignores_zero_weight_clusters_and_requires_distinct_margins(curves):
    margins = np.array([-1.0, 1.0, 3.0, 5.0])
    probabilities = expit(2 - margins)
    full = curves._fit(margins, probabilities, np.ones(4))
    active = curves._fit(margins, probabilities, np.array([2.0, 2.0, 0.0, 0.0]))
    assert full["m50"] == pytest.approx(2, abs=1e-5)
    assert active["beta0"] == pytest.approx(2, abs=1e-5)
    assert active["support"] == [-1, 1]
    assert active["m50"] is None
    assert active["identification"] == "crossing_outside_support"
    single = curves._fit(margins, probabilities, np.array([0.0, 0.0, 0.0, 2.0]))
    assert single["support"] == [5, 5]
    assert single["n_distinct_margins"] == 1
    assert single["beta1"] is None
    assert single["m50"] is None
    assert single["identification"] == "insufficient_distinct_margins"


def test_all_2000_joint_draws_preserve_problem_multiplicity_and_pair_weights(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 2000)
    pairs = (_pairs("a", [-2, 2], n_hidden=10)
             + _pairs("b", [-2, 0, 2], n_hidden=20)
             + _pairs("c", [-2, -1, 1, 2], n_hidden=40))
    calls = []

    def record_fit(margins, probabilities, weights):
        calls.append((margins.copy(), probabilities.copy(), weights.copy()))
        return {"status": "ok", "beta0": 0.0, "beta1": -1.0}

    monkeypatch.setattr(curves, "_fit_logistic", record_fit)
    report = curves.analyze(list(reversed(pairs)), "synthetic-joint")
    # Two point fits, 2,000 pairs of bootstrap refits, three paired leave-outs,
    # and two separate-order descriptive fits. No unique-draw shortcut.
    assert len(calls) == 2 + 2 * 2000 + 2 * 3 + 2
    assert report["problem_ids"] == ["a", "b", "c"]
    seed = hashed_seed("bootstrap-feasibility-v4", "synthetic-joint")
    assert report["bootstrap_seed"] == seed
    rng = np.random.default_rng(seed)
    membership = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
    base = np.array([1 / 2] * 2 + [1 / 3] * 3 + [1 / 4] * 4)
    raw_margins = np.array([pair["margin"] for pair in pairs])
    fractional_margins = raw_margins / np.array([pair["n_hidden"] for pair in pairs])
    for draw_index in range(2000):
        counts = np.bincount(rng.integers(3, size=3), minlength=3)
        expected = base * counts[membership]
        raw, fractional = calls[2 + 2 * draw_index:4 + 2 * draw_index]
        np.testing.assert_array_equal(raw[0], raw_margins)
        np.testing.assert_array_equal(fractional[0], fractional_margins)
        np.testing.assert_array_equal(raw[1], fractional[1])
        np.testing.assert_array_equal(raw[2], expected)
        np.testing.assert_array_equal(fractional[2], expected)
        for index in range(3):
            assert raw[2][membership == index].sum() == pytest.approx(counts[index])
    for name in ("raw", "fractional"):
        bootstrap = report[name]["bootstrap"]
        assert bootstrap["draws"] == bootstrap["n_valid_beta1"] == bootstrap["n_valid_m50"] == 2000
        assert bootstrap["m50_ci95"] == [0.0, 0.0]
        assert bootstrap["m50_ci95_suppression_reason"] is None
    repeated = curves.analyze(pairs, "synthetic-joint")
    assert repeated == report
    json.dumps(report, allow_nan=False)


def test_slope_and_crossing_have_separate_valid_draw_denominators(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 2000)
    monkeypatch.setattr(curves, "_fit_logistic", _constant_optimizer(beta0=2.0))
    pairs = _pairs("a", [-1, 1]) + _pairs("b", [3, 5])
    report = curves.analyze(pairs, "synthetic-support")
    raw = report["raw"]
    assert raw["fit"]["m50"] == 2
    rng = np.random.default_rng(report["bootstrap_seed"])
    expected_valid = sum(len(set(rng.integers(2, size=2))) == 2 for _ in range(2000))
    assert raw["bootstrap"]["n_valid_beta1"] == 2000
    assert raw["bootstrap"]["beta1_ci95"] == [-1, -1]
    assert raw["bootstrap"]["n_valid_m50"] == expected_valid
    assert expected_valid < 1900
    assert raw["bootstrap"]["m50_ci95"] is None
    assert raw["bootstrap"]["m50_ci95_suppression_reason"] == "insufficient_valid_draws"
    assert [row["fit"]["support"] for row in raw["leave_one_out"]] == [[3, 5], [-1, 1]]
    assert all(row["fit"]["m50"] is None for row in raw["leave_one_out"])
    fractional = report["fractional"]
    assert fractional["fit"]["m50"] is None
    assert fractional["bootstrap"]["m50_ci95_suppression_reason"] == "undefined_point_estimate"


@pytest.mark.parametrize("n_valid,point,n_problems,reason", [
    (1900, 0.5, 2, None),
    (1899, 0.5, 2, "insufficient_valid_draws"),
    (2000, None, 2, "undefined_point_estimate"),
    (2000, 0.5, 1, "insufficient_contributing_problems"),
])
def test_percentile_intervals_require_defined_point_cluster_coverage_and_1900_draws(
    curves, n_valid, point, n_problems, reason,
):
    values = np.linspace(-1, 2, n_valid).tolist()
    interval, actual_reason = curves._interval(values, point, n_problems)
    assert actual_reason == reason
    if reason is None:
        assert interval == pytest.approx(np.percentile(values, [2.5, 97.5]))
    else:
        assert interval is None


def test_one_original_cluster_suppresses_intervals_even_with_all_valid_draws(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 2000)
    monkeypatch.setattr(curves, "_fit_logistic", _constant_optimizer())
    report = curves.analyze(_pairs("only", [-1, 1]), "one-cluster")
    for name in ("raw", "fractional"):
        bootstrap = report[name]["bootstrap"]
        assert bootstrap["n_valid_beta1"] == bootstrap["n_valid_m50"] == 2000
        for estimand in ("beta1", "m50"):
            assert bootstrap[f"{estimand}_ci95"] is None
            assert bootstrap[f"{estimand}_ci95_suppression_reason"] == "insufficient_contributing_problems"
        assert report[name]["leave_one_out"][0]["fit"]["support"] is None


def test_empty_pairs_and_nonfinite_optimizer_outputs_are_strict_json(curves, monkeypatch):
    empty = curves.analyze([], "empty")
    assert empty["n_pairs"] == empty["n_problems"] == 0
    for name in ("raw", "fractional"):
        assert empty[name]["support"]["range"] is None
        assert empty[name]["fit"]["identification"] == "insufficient_distinct_margins"
        assert empty[name]["bootstrap"]["n_valid_m50"] == 0
        assert empty[name]["bootstrap"]["m50_ci95_suppression_reason"] == "undefined_point_estimate"
        assert empty[name]["leave_one_out"] == []
    monkeypatch.setattr(curves, "_fit_logistic", _constant_optimizer(beta0=float("nan")))
    invalid = curves.analyze(_pairs("a", [-1, 1]), "invalid-fit")
    assert invalid["raw"]["fit"]["beta0"] is None
    assert invalid["raw"]["fit"]["beta1"] is None
    json.dumps(empty, allow_nan=False)
    json.dumps(invalid, allow_nan=False)


@pytest.mark.parametrize("field,value", [
    ("margin", 1.5), ("margin", True), ("n_hidden", 0), ("n_hidden", -1),
    ("n_hidden", 1.5), ("cur_first", float("nan")), ("alt_first", float("inf")),
])
def test_invalid_pair_values_are_rejected_not_filtered(curves, field, value):
    pairs = _pairs("a", [-1, 1])
    pairs[0][field] = value
    with pytest.raises(ValueError):
        curves.analyze(pairs, "invalid")


def test_duplicate_pairs_are_not_silently_double_counted(curves):
    pairs = _pairs("a", [-1, 1])
    with pytest.raises(ValueError, match="Duplicate"):
        curves.analyze(pairs + [dict(pairs[0])], "duplicate")
