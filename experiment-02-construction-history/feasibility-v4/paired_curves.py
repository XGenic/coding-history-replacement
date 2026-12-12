"""Pure, complete-panel a/b/d curves on saved signed keep log-odds only.

Fits and active-weight crossing support use the frozen condition-d implementation.
Crossing differences are calculated within joint problem draws, never by
subtracting arm intervals. Undefined curves never remove rows or conditions.
"""

from __future__ import annotations

from collections import Counter
import math
from numbers import Integral, Real

import numpy as np
from scipy.special import expit

import d_curves
from exp02.common import hashed_seed


CONDITIONS = ("a", "b", "d")
CONTRASTS = {"a_minus_b": ("a", "b"), "a_minus_d": ("a", "d"), "b_minus_d": ("b", "d")}
ORDERS = ("cur_first", "alt_first")
BOOTSTRAP_DRAWS = 2000
MIN_VALID_DRAWS = 1900
MIN_CONTRIBUTING_PROBLEMS = 2
_fit = d_curves._fit


def _validated_panel(panel: list[dict]) -> list[dict]:
    if not isinstance(panel, list):
        raise ValueError("Expected a list of complete paired score records")
    seen = set()
    for pair in panel:
        if not isinstance(pair, dict):
            raise ValueError("Each paired score record must be an object")
        for name in ("problem_id", "b_id"):
            if not isinstance(pair.get(name), str) or not pair[name]:
                raise ValueError(f"{name} must be a nonempty string")
        key = (pair["problem_id"], pair["b_id"])
        if key in seen:
            raise ValueError("Duplicate problem/B pair")
        seen.add(key)
        for name in ("margin", "n_hidden"):
            value = pair.get(name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
        if pair["n_hidden"] <= 0:
            raise ValueError("n_hidden must be positive")
        scores = pair.get("scores")
        if not isinstance(scores, dict) or set(scores) != set(CONDITIONS):
            raise ValueError("Every pair requires exactly the a/b/d conditions")
        for condition in CONDITIONS:
            orders = scores[condition]
            if not isinstance(orders, dict) or set(orders) != set(ORDERS):
                raise ValueError("Every condition requires both answer orders")
            for value in orders.values():
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    raise ValueError("Scores must be finite signed keep log-odds")
    return sorted(panel, key=lambda pair: (pair["problem_id"], pair["b_id"]))


def _interval(values: list[float], point: float | None, n_problems: int) -> tuple:
    if point is None:
        return None, "undefined_point_estimate"
    if n_problems < MIN_CONTRIBUTING_PROBLEMS:
        return None, "insufficient_contributing_problems"
    if len(values) < MIN_VALID_DRAWS:
        return None, "insufficient_valid_draws"
    return np.percentile(values, [2.5, 97.5]).tolist(), None


def _bootstrap_metadata(n_problems: int) -> dict:
    return {
        "unit": "problem_id",
        "method": "percentile",
        "confidence": 0.95,
        "draws": BOOTSTRAP_DRAWS,
        "n_contributing_problems": n_problems,
        "min_valid_draws": MIN_VALID_DRAWS,
        "min_contributing_problems": MIN_CONTRIBUTING_PROBLEMS,
    }


def _estimand_report(values: list[float], point: float | None, n_problems: int,
                     estimand: str, invalid_reasons: dict | list) -> dict:
    interval, reason = _interval(values, point, n_problems)
    return {
        f"n_valid_{estimand}": len(values),
        f"n_invalid_{estimand}": BOOTSTRAP_DRAWS - len(values),
        f"{estimand}_invalid_reasons": invalid_reasons,
        f"{estimand}_ci95": interval,
        f"{estimand}_ci95_suppression_reason": reason,
    }


def _contrast(fits: dict, left: str, right: str) -> dict:
    missing = {condition: fits[condition]["identification"]
               for condition in (left, right) if fits[condition]["m50"] is None}
    if missing:
        return {"m50": None, "identification": "undefined_arm_crossing", "unidentified_arms": missing}
    difference = fits[left]["m50"] - fits[right]["m50"]
    if not math.isfinite(difference):
        return {"m50": None, "identification": "nonfinite_crossing_difference", "unidentified_arms": {}}
    return {"m50": difference, "identification": "identified", "unidentified_arms": {}}


def _arm_bootstrap(samples: dict, invalid: dict, fit: dict, n_problems: int) -> dict:
    result = _bootstrap_metadata(n_problems)
    result.update({
        "beta1_validity": "successful_finite_fit",
        "m50_validity": "identified_negative_nonflat_in_active_support_crossing",
    })
    for estimand in ("beta1", "m50"):
        result.update(_estimand_report(samples[estimand], fit[estimand], n_problems,
                                       estimand, dict(sorted(invalid[estimand].items()))))
    return result


def _contrast_bootstrap(samples: list[float], invalid: Counter, point: dict, n_problems: int) -> dict:
    result = _bootstrap_metadata(n_problems)
    result["m50_validity"] = "both_arm_crossings_identified_in_same_draw_and_finite_difference"
    reasons = [
        {"identification": identification, "unidentified_arms": dict(arms), "n_draws": count}
        for (identification, arms), count in sorted(invalid.items())
    ]
    result.update(_estimand_report(samples, point["m50"], n_problems, "m50", reasons))
    return result


def analyze(panel: list[dict], dataset_sha256: str) -> dict:
    """Return strict-JSON-compatible raw/fractional fits, joint CIs and leave-outs.

    All supplied rows must have all six finite condition/order cells. Actual
    margin, not target, is used. Each selected pair has weight 1/n_pairs in its
    problem, multiplied by that problem's sampled multiplicity in a draw. All
    original rows, including zero-weight rows, are passed to the frozen fitter
    in their sorted order, matching its optimizer's array operations exactly.
    """
    panel = _validated_panel(panel)
    problem_ids = sorted({pair["problem_id"] for pair in panel})
    n_problems = len(problem_ids)
    problem_index = {problem_id: index for index, problem_id in enumerate(problem_ids)}
    pair_problem = np.array([problem_index[pair["problem_id"]] for pair in panel], dtype=int)
    pair_counts = Counter(pair["problem_id"] for pair in panel)
    base_weights = np.array([1.0 / pair_counts[pair["problem_id"]] for pair in panel])
    raw_margins = np.array([pair["margin"] for pair in panel], dtype=float)
    n_hidden = np.array([pair["n_hidden"] for pair in panel], dtype=float)
    if not np.all(np.isfinite(raw_margins)) or not np.all(np.isfinite(n_hidden)):
        raise ValueError("Margins and suite sizes must have finite numeric representations")
    predictors = {"raw": raw_margins, "fractional": raw_margins / n_hidden}
    probabilities = {}
    for condition in CONDITIONS:
        cur_first = np.array([pair["scores"][condition]["cur_first"] for pair in panel], dtype=float)
        alt_first = np.array([pair["scores"][condition]["alt_first"] for pair in panel], dtype=float)
        probabilities[condition] = expit(0.5 * cur_first + 0.5 * alt_first)
    result = {
        "schema": "feasibility-v4-paired-curves-v1",
        "bootstrap_seed": hashed_seed("bootstrap-feasibility-v4", dataset_sha256),
        "n_pairs": len(panel),
        "n_problems": n_problems,
        "problem_ids": problem_ids,
        "weighting": "equal_problems_equal_pairs_within_problem",
        "order_aggregation": "expit_of_mean_keep_log_odds",
        "fit_definition": "separate_condition_unregularized_soft_label_logistic",
        "conditions": list(CONDITIONS),
        "contrast_definitions": {name: {"minuend": left, "subtrahend": right}
                                 for name, (left, right) in CONTRASTS.items()},
        "crossing_gates_paired_logodds": False,
        "support_definition": "inclusive_range_of_distinct_observed_predictors_with_positive_fit_weight",
        "coverage_definition": "unweighted_complete_pairs_and_distinct_problems_before_resampling",
        "bootstrap_definition": "joint_whole_problem_multiplicities_same_draw_for_all_conditions_and_predictors",
        "interval_definition": "nominal_95_percent_percentile_no_multiplicity_adjustment",
    }
    samples = {}
    invalid = {}
    for name, margins in predictors.items():
        fits = {condition: _fit(margins, probabilities[condition], base_weights) for condition in CONDITIONS}
        result[name] = {
            "predictor": "margin" if name == "raw" else "margin/n_hidden",
            "predictor_unit": "hidden_test_count" if name == "raw" else "fraction_of_hidden_suite",
            "beta1_unit": "keep_log_odds_per_hidden_test" if name == "raw" else "keep_log_odds_per_unit_fraction",
            "m50_and_difference_unit": "hidden_test_count" if name == "raw" else "fraction_of_hidden_suite",
            "support": d_curves._support(margins, problem_ids, pair_problem),
            "conditions": {condition: {"fit": fits[condition]} for condition in CONDITIONS},
            "contrasts": {contrast: _contrast(fits, *arms) for contrast, arms in CONTRASTS.items()},
            "leave_one_out": [],
        }
        samples[name] = {
            "conditions": {condition: {"beta1": [], "m50": []} for condition in CONDITIONS},
            "contrasts": {contrast: [] for contrast in CONTRASTS},
        }
        invalid[name] = {
            "conditions": {condition: {"beta1": Counter(), "m50": Counter()} for condition in CONDITIONS},
            "contrasts": {contrast: Counter() for contrast in CONTRASTS},
        }

    rng = np.random.default_rng(result["bootstrap_seed"])
    draws = (rng.integers(n_problems, size=(BOOTSTRAP_DRAWS, n_problems))
             if n_problems else np.empty((BOOTSTRAP_DRAWS, 0), dtype=int))
    for draw in draws:
        counts = np.bincount(draw, minlength=n_problems)
        weights = base_weights * counts[pair_problem]
        for name, margins in predictors.items():
            fits = {condition: _fit(margins, probabilities[condition], weights) for condition in CONDITIONS}
            for condition, fitted in fits.items():
                for estimand in ("beta1", "m50"):
                    value = fitted[estimand]
                    if value is None:
                        invalid[name]["conditions"][condition][estimand][fitted["identification"]] += 1
                    else:
                        samples[name]["conditions"][condition][estimand].append(value)
            for contrast, arms in CONTRASTS.items():
                joint = _contrast(fits, *arms)
                if joint["m50"] is None:
                    reason = (joint["identification"], tuple(joint["unidentified_arms"].items()))
                    invalid[name]["contrasts"][contrast][reason] += 1
                else:
                    samples[name]["contrasts"][contrast].append(joint["m50"])
    for name in predictors:
        branch = result[name]
        for condition in CONDITIONS:
            arm = branch["conditions"][condition]
            arm["bootstrap"] = _arm_bootstrap(samples[name]["conditions"][condition],
                                               invalid[name]["conditions"][condition], arm["fit"], n_problems)
        for contrast in CONTRASTS:
            point = branch["contrasts"][contrast]
            point["bootstrap"] = _contrast_bootstrap(samples[name]["contrasts"][contrast],
                                                      invalid[name]["contrasts"][contrast], point, n_problems)

    for index, problem_id in enumerate(problem_ids):
        weights = base_weights * (pair_problem != index)
        for name, margins in predictors.items():
            fits = {condition: _fit(margins, probabilities[condition], weights) for condition in CONDITIONS}
            result[name]["leave_one_out"].append({
                "omitted_problem_id": problem_id,
                "n_pairs": int(np.count_nonzero(weights)),
                "n_problems": n_problems - 1,
                "conditions": {condition: {"fit": fits[condition]} for condition in CONDITIONS},
                "contrasts": {contrast: _contrast(fits, *arms) for contrast, arms in CONTRASTS.items()},
            })
    return result
