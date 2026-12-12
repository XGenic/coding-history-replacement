"""Synthetic, CPU-only paired curve tests; never read any study score export."""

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
PARAMS = {"a": (0.6, -0.3), "b": (0.2, -0.8), "d": (-0.2, -0.5)}


@pytest.fixture
def curves(monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_paired_curves", V4 / "paired_curves.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Real-optimizer point tests do not need bootstrap refits. Bootstrap tests
    # explicitly choose synthetic draws and cheap controlled optimizer results.
    monkeypatch.setattr(module, "BOOTSTRAP_DRAWS", 0)
    return module


def _panel(problem_id, margins, *, n_hidden=10, params=None, order_offset=0.0):
    params = PARAMS if params is None else params
    return [
        {
            "problem_id": problem_id,
            "b_id": f"b{index}",
            "margin": margin,
            "n_hidden": n_hidden,
            "target": 100 + index,  # Deliberately unrelated to actual margins.
            "source_model": "synthetic",
            "termination_stratum": "visible_pass_one_round",
            "scores": {
                condition: {
                    "cur_first": beta0 + beta1 * margin + order_offset,
                    "alt_first": beta0 + beta1 * margin - order_offset,
                }
                for condition, (beta0, beta1) in params.items()
            },
        }
        for index, margin in enumerate(margins)
    ]


def _constant_optimizer(beta0=0.0, beta1=-1.0, status="ok"):
    def fit(_margins, _probabilities, _weights):
        return {"status": status, "beta0": beta0, "beta1": beta1}
    return fit


def _set_probability(pair, condition, probability):
    logit = float(np.log(probability / (1 - probability)))
    pair["scores"][condition] = {"cur_first": logit, "alt_first": logit}


def test_separate_slopes_order_logit_average_targets_and_units(curves):
    panel = (_panel("p0", [-3, -1, 0, 1, 3], order_offset=2)
             + _panel("p1", [-3, 3], order_offset=2))
    original = deepcopy(panel)
    report = curves.analyze(list(reversed(panel)), "synthetic-slopes")
    assert panel == original
    assert report["n_pairs"] == 7
    assert report["n_problems"] == 2
    assert report["crossing_gates_paired_logodds"] is False
    assert report["raw"]["predictor_unit"] == "hidden_test_count"
    assert report["fractional"]["m50_and_difference_unit"] == "fraction_of_hidden_suite"
    for branch, scale in (("raw", 1), ("fractional", 10)):
        fits = report[branch]["conditions"]
        for condition, (beta0, beta1) in PARAMS.items():
            fit = fits[condition]["fit"]
            assert fit["beta0"] == pytest.approx(beta0, abs=1e-5)
            assert fit["beta1"] == pytest.approx(beta1 * scale, abs=1e-5)
            assert fit["m50"] == pytest.approx(-beta0 / beta1 / scale, abs=1e-5)
            assert fit["identification"] == "identified"
        for name, (left, right) in curves.CONTRASTS.items():
            expected = (-PARAMS[left][0] / PARAMS[left][1]
                        + PARAMS[right][0] / PARAMS[right][1]) / scale
            assert report[branch]["contrasts"][name]["m50"] == pytest.approx(expected, abs=1e-5)
    changed_targets = deepcopy(panel)
    for pair in changed_targets:
        pair["target"] = -999
    assert curves.analyze(changed_targets, "synthetic-slopes") == report
    json.dumps(report, allow_nan=False)


def test_selected_pair_weights_equalize_problems_not_pairs(curves):
    panel = _panel("p0", [-3, -2, -1, 0, 1, 3]) + _panel("p1", [-3, 3])
    for pair in panel[:6]:
        for orders in pair["scores"].values():
            for order in orders:
                orders[order] += 1.0
    report = curves.analyze(panel, "synthetic-weights")
    margins = np.array([pair["margin"] for pair in panel], dtype=float)
    weights = np.array([1 / 6] * 6 + [1 / 2] * 2)
    for condition in curves.CONDITIONS:
        probabilities = expit([pair["scores"][condition]["cur_first"] for pair in panel])
        expected = _fit_logistic(margins, probabilities, weights)
        pooled = _fit_logistic(margins, probabilities)
        actual = report["raw"]["conditions"][condition]["fit"]
        assert actual["beta0"] == pytest.approx(expected["beta0"], abs=1e-10)
        assert actual["beta1"] == pytest.approx(expected["beta1"], abs=1e-10)
        assert abs(actual["beta0"] - pooled["beta0"]) > 0.1
    support = report["raw"]["support"]
    assert support["by_problem"][0]["n_pairs"] == 6
    at_three = next(row for row in support["by_margin"] if row["margin"] == 3)
    assert at_three == {"margin": 3.0, "n_pairs": 2, "n_problems": 2, "problem_ids": ["p0", "p1"]}


def test_fractional_sensitivity_uses_each_suite_size_and_same_rows(curves):
    panel = _panel("p0", [-2, 0, 2], n_hidden=10) + _panel("p1", [-8, 0, 8], n_hidden=40)
    fractional_params = {"a": (0.2, -4), "b": (0.1, -2), "d": (-0.2, -3)}
    for pair in panel:
        for condition, (beta0, beta1) in fractional_params.items():
            logit = beta0 + beta1 * pair["margin"] / pair["n_hidden"]
            pair["scores"][condition] = {"cur_first": logit, "alt_first": logit}
    report = curves.analyze(panel, "synthetic-suite-sizes")
    assert report["raw"]["support"]["range"] == [-8, 8]
    assert report["fractional"]["support"]["range"] == [-0.2, 0.2]
    assert report["raw"]["support"]["n_pairs"] == report["fractional"]["support"]["n_pairs"] == 6
    for condition, (beta0, beta1) in fractional_params.items():
        fit = report["fractional"]["conditions"][condition]["fit"]
        assert fit["beta0"] == pytest.approx(beta0, abs=1e-5)
        assert fit["beta1"] == pytest.approx(beta1, abs=1e-5)
        assert fit["m50"] == pytest.approx(-beta0 / beta1, abs=1e-5)
        assert abs(report["raw"]["conditions"][condition]["fit"]["beta1"] - beta1) > 1
    assert report["fractional"]["contrasts"]["a_minus_b"]["m50"] == pytest.approx(0, abs=1e-5)


def test_2000_draw_schedule_multiplicities_and_frozen_d_alignment(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 2000)
    panel = (_panel("p0", [-2, 2], n_hidden=10)
             + _panel("p1", [-2, 0, 2], n_hidden=20)
             + _panel("p2", [-2, -1, 1, 2], n_hidden=40))
    calls = []

    def record_fit(margins, probabilities, weights):
        calls.append((margins.copy(), probabilities.copy(), weights.copy()))
        intercept = 0.1 * (float(np.average(probabilities, weights=weights)) - 0.5)
        return {"status": "ok", "beta0": intercept, "beta1": -1.0}

    monkeypatch.setattr(curves.d_curves, "_fit_logistic", record_fit)
    report = curves.analyze(list(reversed(panel)), "synthetic-draw-schedule")
    assert len(calls) == 6 + 6 * 2000 + 6 * 3
    seed = hashed_seed("bootstrap-feasibility-v4", "synthetic-draw-schedule")
    assert report["bootstrap_seed"] == seed
    draws = np.random.default_rng(seed).integers(3, size=(2000, 3))
    membership = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
    base = np.array([1 / 2] * 2 + [1 / 3] * 3 + [1 / 4] * 4)
    raw = np.array([pair["margin"] for pair in panel], dtype=float)
    fractional = raw / np.array([pair["n_hidden"] for pair in panel])
    probabilities = {
        condition: expit(np.array([pair["scores"][condition]["cur_first"] for pair in panel]))
        for condition in curves.CONDITIONS
    }
    for index, draw in enumerate(draws):
        counts = np.bincount(draw, minlength=3)
        expected = base * counts[membership]
        for offset, margins in enumerate((raw, fractional)):
            for arm_index, condition in enumerate(curves.CONDITIONS):
                actual = calls[6 + 6 * index + 3 * offset + arm_index]
                np.testing.assert_array_equal(actual[0], margins)
                np.testing.assert_array_equal(actual[1], probabilities[condition])
                np.testing.assert_array_equal(actual[2], expected)
    for branch in ("raw", "fractional"):
        for condition in curves.CONDITIONS:
            bootstrap = report[branch]["conditions"][condition]["bootstrap"]
            for estimand in ("beta1", "m50"):
                assert bootstrap[f"n_valid_{estimand}"] == 2000
                assert bootstrap[f"n_invalid_{estimand}"] == 0
                assert bootstrap[f"{estimand}_invalid_reasons"] == {}
                assert bootstrap[f"{estimand}_ci95_suppression_reason"] is None
    calls.clear()
    baseline = curves.d_curves.analyze([
        {**{key: pair[key] for key in ("problem_id", "b_id", "margin", "n_hidden")}, **pair["scores"]["d"]}
        for pair in panel
    ], "synthetic-draw-schedule")
    for branch in ("raw", "fractional"):
        arm = report[branch]["conditions"]["d"]
        assert arm["fit"] == baseline[branch]["fit"]
        assert report[branch]["support"] == baseline[branch]["support"]
        for estimand in ("beta1", "m50"):
            for key in (f"n_valid_{estimand}", f"{estimand}_ci95", f"{estimand}_ci95_suppression_reason"):
                assert arm["bootstrap"][key] == baseline[branch]["bootstrap"][key]
        assert [row["conditions"]["d"]["fit"] for row in report[branch]["leave_one_out"]] == [
            row["fit"] for row in baseline[branch]["leave_one_out"]
        ]


def test_crossing_difference_ci_is_joint_not_subtracted_marginal_intervals(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 2000)
    panel = _panel("p0", [-10, 10]) + _panel("p1", [-10, 10])
    for pair in panel:
        base = 0.3 if pair["problem_id"] == "p0" else 0.7
        for condition, shift in (("a", 0.1), ("b", 0.0), ("d", -0.1)):
            _set_probability(pair, condition, base + shift)

    def correlated_estimator(_margins, probabilities, weights):
        return {"status": "ok", "beta0": float(np.average(probabilities, weights=weights)), "beta1": -1.0}

    monkeypatch.setattr(curves.d_curves, "_fit_logistic", correlated_estimator)
    report = curves.analyze(panel, "synthetic-correlated-crossings")
    for branch in ("raw", "fractional"):
        arms = report[branch]["conditions"]
        a_ci = arms["a"]["bootstrap"]["m50_ci95"]
        b_ci = arms["b"]["bootstrap"]["m50_ci95"]
        assert a_ci == pytest.approx([0.4, 0.8])
        assert b_ci == pytest.approx([0.3, 0.7])
        joint = report[branch]["contrasts"]["a_minus_b"]
        assert joint["m50"] == pytest.approx(0.1)
        assert joint["bootstrap"]["n_valid_m50"] == 2000
        assert joint["bootstrap"]["m50_ci95"] == pytest.approx([0.1, 0.1])
        marginal_subtraction = [a_ci[0] - b_ci[1], a_ci[1] - b_ci[0]]
        assert marginal_subtraction == pytest.approx([-0.3, 0.5])
        assert joint["bootstrap"]["m50_ci95"] != pytest.approx(marginal_subtraction)


def test_crossing_difference_requires_both_arms_valid_in_same_draw(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 2000)
    panel = _panel("p0", [-1, 1], n_hidden=1) + _panel("p1", [-1, 1], n_hidden=1)
    for pair in panel:
        for condition, probability in (("a", 0.2), ("b", 0.5), ("d", 0.8)):
            _set_probability(pair, condition, probability)

    def disjoint_failures(_margins, probabilities, weights):
        only_p0 = weights[2:].sum() == 0
        only_p1 = weights[:2].sum() == 0
        invalid = ((probabilities[0] < 0.3 and only_p0)
                   or (0.4 < probabilities[0] < 0.6 and only_p1))
        return {"status": "ok", "beta0": 2.0 if invalid else 0.0, "beta1": -1.0}

    monkeypatch.setattr(curves.d_curves, "_fit_logistic", disjoint_failures)
    report = curves.analyze(panel, "synthetic-disjoint-validity")
    draws = np.random.default_rng(report["bootstrap_seed"]).integers(2, size=(2000, 2))
    only_p0 = int(np.all(draws == 0, axis=1).sum())
    only_p1 = int(np.all(draws == 1, axis=1).sum())
    joint_valid = 2000 - only_p0 - only_p1
    for branch in ("raw", "fractional"):
        arms = report[branch]["conditions"]
        assert arms["a"]["bootstrap"]["n_valid_m50"] == 2000 - only_p0
        assert arms["b"]["bootstrap"]["n_valid_m50"] == 2000 - only_p1
        assert arms["d"]["bootstrap"]["n_valid_m50"] == 2000
        for condition in curves.CONDITIONS:
            assert arms[condition]["bootstrap"]["n_valid_beta1"] == 2000
        joint = report[branch]["contrasts"]["a_minus_b"]
        assert joint["m50"] == 0
        assert joint["bootstrap"]["n_valid_m50"] == joint_valid
        assert joint["bootstrap"]["n_invalid_m50"] == only_p0 + only_p1
        assert joint["bootstrap"]["m50_ci95"] is None
        assert joint["bootstrap"]["m50_ci95_suppression_reason"] == "insufficient_valid_draws"
        reasons = {tuple(row["unidentified_arms"].items()): row["n_draws"]
                   for row in joint["bootstrap"]["m50_invalid_reasons"]}
        assert reasons == {
            (("a", "crossing_outside_support"),): only_p0,
            (("b", "crossing_outside_support"),): only_p1,
        }


def test_active_draw_support_and_reduced_leave_one_out_are_not_full_support(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 2000)
    panel = _panel("p0", [-1, 1]) + _panel("p1", [3, 5])

    def fixed_crossing(margins, _probabilities, _weights):
        return {"status": "ok", "beta0": 2.0, "beta1": -1.0 if margins.max() > 1 else -10.0}

    monkeypatch.setattr(curves.d_curves, "_fit_logistic", fixed_crossing)
    report = curves.analyze(panel, "synthetic-active-support")
    draws = np.random.default_rng(report["bootstrap_seed"]).integers(2, size=(2000, 2))
    n_valid = int(np.any(draws != draws[:, :1], axis=1).sum())
    for branch, scale in (("raw", 1), ("fractional", 10)):
        assert report[branch]["conditions"]["a"]["fit"]["m50"] == 2 / scale
        for condition in curves.CONDITIONS:
            bootstrap = report[branch]["conditions"][condition]["bootstrap"]
            assert bootstrap["n_valid_beta1"] == 2000
            assert bootstrap["beta1_ci95"] is not None
            assert bootstrap["n_valid_m50"] == n_valid < 1900
            assert bootstrap["m50_invalid_reasons"] == {"crossing_outside_support": 2000 - n_valid}
            assert bootstrap["m50_ci95_suppression_reason"] == "insufficient_valid_draws"
        leave_out = report[branch]["leave_one_out"]
        assert [row["omitted_problem_id"] for row in leave_out] == ["p0", "p1"]
        assert [row["n_pairs"] for row in leave_out] == [2, 2]
        assert [row["n_problems"] for row in leave_out] == [1, 1]
        assert [row["conditions"]["a"]["fit"]["support"] for row in leave_out] == [
            [3 / scale, 5 / scale], [-1 / scale, 1 / scale],
        ]
        for row in leave_out:
            for arm in row["conditions"].values():
                assert arm["fit"]["m50"] is None
                assert arm["fit"]["identification"] == "crossing_outside_support"
            for contrast in row["contrasts"].values():
                assert contrast["m50"] is None
                assert len(contrast["unidentified_arms"]) == 2


def test_leave_one_out_can_lose_distinct_margins(curves, monkeypatch):
    monkeypatch.setattr(curves.d_curves, "_fit_logistic", _constant_optimizer())
    report = curves.analyze(_panel("p0", [-1]) + _panel("p1", [1]), "synthetic-lost-variation")
    for branch in ("raw", "fractional"):
        assert report[branch]["contrasts"]["a_minus_b"]["m50"] == 0
        for row in report[branch]["leave_one_out"]:
            assert row["n_pairs"] == row["n_problems"] == 1
            for arm in row["conditions"].values():
                assert arm["fit"]["n_distinct_margins"] == 1
                assert arm["fit"]["identification"] == "insufficient_distinct_margins"
                assert arm["fit"]["beta1"] is None
            assert row["contrasts"]["a_minus_b"]["m50"] is None


def test_flat_condition_does_not_remove_other_conditions_or_rows(curves):
    params = {"a": (0.1, -0.5), "b": (0.4, 0.0), "d": (-0.1, -0.3)}
    panel = _panel("p0", [-2, 0, 2], params=params) + _panel("p1", [-2, 2], params=params)
    report = curves.analyze(panel, "synthetic-flat-arm")
    assert report["n_pairs"] == 5
    assert report["n_problems"] == 2
    for branch in ("raw", "fractional"):
        assert report[branch]["conditions"]["b"]["fit"]["identification"] == "flat_slope"
        assert report[branch]["conditions"]["a"]["fit"]["m50"] is not None
        assert report[branch]["conditions"]["d"]["fit"]["m50"] is not None
        assert report[branch]["contrasts"]["a_minus_b"]["unidentified_arms"] == {"b": "flat_slope"}
        assert report[branch]["contrasts"]["a_minus_d"]["m50"] is not None
        assert report[branch]["support"]["n_pairs"] == 5


@pytest.mark.parametrize("beta0,beta1,status,identification,valid_slope", [
    (0.4, 0.0, "ok", "flat_slope", True),
    (0.4, 0.2, "ok", "positive_slope", True),
    (2.0, -1.0, "ok", "crossing_outside_support", True),
    (float("nan"), -1.0, "ok", "nonfinite_fit", False),
    (0.0, -1.0, "failed", "optimization_failed", False),
])
def test_slope_and_crossing_invalid_counts_and_suppression_are_separate(
    curves, monkeypatch, beta0, beta1, status, identification, valid_slope,
):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 5)
    monkeypatch.setattr(curves.d_curves, "_fit_logistic", _constant_optimizer(beta0, beta1, status))
    report = curves.analyze(_panel("p0", [-1, 1]) + _panel("p1", [-1, 1]), "synthetic-invalid")
    for branch in ("raw", "fractional"):
        for arm in report[branch]["conditions"].values():
            assert arm["fit"]["identification"] == identification
            bootstrap = arm["bootstrap"]
            assert bootstrap["n_valid_beta1"] == (5 if valid_slope else 0)
            assert bootstrap["n_invalid_beta1"] == (0 if valid_slope else 5)
            assert bootstrap["beta1_invalid_reasons"] == ({} if valid_slope else {identification: 5})
            assert bootstrap["n_valid_m50"] == 0
            assert bootstrap["n_invalid_m50"] == 5
            assert bootstrap["m50_invalid_reasons"] == {identification: 5}
            assert bootstrap["beta1_ci95"] is None
            assert bootstrap["beta1_ci95_suppression_reason"] == (
                "insufficient_valid_draws" if valid_slope else "undefined_point_estimate"
            )
            assert bootstrap["m50_ci95_suppression_reason"] == "undefined_point_estimate"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("n_valid,point,n_problems,reason", [
    (1900, 0.0, 2, None),
    (1899, 0.0, 2, "insufficient_valid_draws"),
    (2000, 0.0, 1, "insufficient_contributing_problems"),
    (2000, None, 2, "undefined_point_estimate"),
])
def test_nominal_interval_thresholds(curves, n_valid, point, n_problems, reason):
    values = np.linspace(-1, 2, n_valid).tolist()
    interval, actual_reason = curves._interval(values, point, n_problems)
    assert actual_reason == reason
    if reason is None:
        assert interval == pytest.approx(np.percentile(values, [2.5, 97.5]))
    else:
        assert interval is None


def test_one_original_problem_suppresses_all_intervals_even_with_2000_valid_draws(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 2000)
    monkeypatch.setattr(curves.d_curves, "_fit_logistic", _constant_optimizer())
    report = curves.analyze(_panel("only", [-1, 1]), "synthetic-single-problem")
    for branch in ("raw", "fractional"):
        for arm in report[branch]["conditions"].values():
            bootstrap = arm["bootstrap"]
            for estimand in ("beta1", "m50"):
                assert bootstrap[f"n_valid_{estimand}"] == 2000
                assert bootstrap[f"{estimand}_ci95"] is None
                assert bootstrap[f"{estimand}_ci95_suppression_reason"] == "insufficient_contributing_problems"
        for contrast in report[branch]["contrasts"].values():
            assert contrast["bootstrap"]["n_valid_m50"] == 2000
            assert contrast["bootstrap"]["m50_ci95"] is None
            assert contrast["bootstrap"]["m50_ci95_suppression_reason"] == "insufficient_contributing_problems"
        omitted = report[branch]["leave_one_out"][0]
        assert omitted["n_pairs"] == omitted["n_problems"] == 0
        assert omitted["conditions"]["a"]["fit"]["support"] is None
    json.dumps(report, allow_nan=False)


def test_empty_panel_is_strict_json_with_explicit_undefined_estimates(curves, monkeypatch):
    monkeypatch.setattr(curves, "BOOTSTRAP_DRAWS", 3)
    report = curves.analyze([], "synthetic-empty")
    assert report["n_pairs"] == report["n_problems"] == 0
    for branch in ("raw", "fractional"):
        assert report[branch]["support"]["range"] is None
        assert report[branch]["leave_one_out"] == []
        for arm in report[branch]["conditions"].values():
            assert arm["fit"]["identification"] == "insufficient_distinct_margins"
            assert arm["bootstrap"]["n_invalid_beta1"] == 3
            assert arm["bootstrap"]["beta1_invalid_reasons"] == {"insufficient_distinct_margins": 3}
        for contrast in report[branch]["contrasts"].values():
            assert contrast["m50"] is None
            assert contrast["bootstrap"]["n_invalid_m50"] == 3
            assert contrast["bootstrap"]["m50_ci95_suppression_reason"] == "undefined_point_estimate"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("damage", ["missing_condition", "missing_order", "nonfinite", "bool_margin", "zero_suite", "duplicate"])
def test_corrupt_complete_panel_aborts_instead_of_selecting_or_imputing(curves, damage):
    panel = _panel("p0", [-1, 1])
    if damage == "missing_condition":
        del panel[0]["scores"]["a"]
    elif damage == "missing_order":
        del panel[0]["scores"]["b"]["alt_first"]
    elif damage == "nonfinite":
        panel[0]["scores"]["d"]["cur_first"] = float("inf")
    elif damage == "bool_margin":
        panel[0]["margin"] = True
    elif damage == "zero_suite":
        panel[0]["n_hidden"] = 0
    else:
        panel.append(deepcopy(panel[0]))
    with pytest.raises(ValueError):
        curves.analyze(panel, "synthetic-corruption")
