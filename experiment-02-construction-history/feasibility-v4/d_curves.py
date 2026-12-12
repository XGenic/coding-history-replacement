"""Pure, saved-score-only condition-d curves; no study data or model is opened.

Raw realized margin is primary. Fractional margin and separate answer orders
are descriptive sensitivities, never alternate gates. Every bootstrap refits
both predictors with the same whole-problem multiplicities.
"""

from __future__ import annotations

from collections import Counter
import math
from numbers import Integral, Real

import numpy as np
from scipy.special import expit

from exp02.common import hashed_seed
from exp02.curve import _fit_logistic, _SLOPE_EPS


BOOTSTRAP_DRAWS = 2000
MIN_VALID_DRAWS = 1900
MIN_CONTRIBUTING_PROBLEMS = 2


def _fit(margins: np.ndarray, p_keep: np.ndarray, weights: np.ndarray) -> dict:
    """Identify a crossing only inside this fit's positive-weight support."""
    active_margins = margins[weights > 0]
    distinct = np.unique(active_margins)
    support = [float(distinct[0]), float(distinct[-1])] if len(distinct) else None
    report = {
        "status": "insufficient_margin_variation",
        "beta0": None,
        "beta1": None,
        "m50": None,
        "identification": "insufficient_distinct_margins",
        "support": support,
        "n_distinct_margins": len(distinct),
        "slope_threshold": _SLOPE_EPS,
    }
    if len(distinct) < 2:
        return report

    fitted = _fit_logistic(margins, p_keep, weights)
    report["status"] = fitted["status"]
    if fitted["status"] != "ok":
        report["identification"] = "optimization_failed"
        return report
    beta0, beta1 = fitted["beta0"], fitted["beta1"]
    if (beta0 is None or beta1 is None
            or not math.isfinite(beta0) or not math.isfinite(beta1)):
        report["status"] = "nonfinite_fit"
        report["identification"] = "nonfinite_fit"
        return report
    report["beta0"], report["beta1"] = float(beta0), float(beta1)
    loss = fitted.get("mean_binary_cross_entropy")
    if loss is not None and math.isfinite(loss):
        report["mean_binary_cross_entropy"] = float(loss)
    if abs(beta1) < _SLOPE_EPS:
        report["identification"] = "flat_slope"
    elif beta1 > 0:
        report["identification"] = "positive_slope"
    else:
        crossing = float(-beta0 / beta1)
        if not math.isfinite(crossing):
            report["identification"] = "nonfinite_crossing"
        elif not support[0] <= crossing <= support[1]:
            report["identification"] = "crossing_outside_support"
        else:
            report["m50"] = crossing
            report["identification"] = "identified"
    return report


def _support(margins: np.ndarray, problem_ids: list[str], pair_problem: np.ndarray) -> dict:
    """Unweighted observed coverage: a problem counts once at each margin."""
    distinct = np.unique(margins)
    by_margin = []
    for margin in distinct:
        mask = margins == margin
        indices = np.unique(pair_problem[mask])
        by_margin.append({
            "margin": float(margin),
            "n_pairs": int(mask.sum()),
            "n_problems": len(indices),
            "problem_ids": [problem_ids[index] for index in indices],
        })
    by_problem = []
    for index, problem_id in enumerate(problem_ids):
        values = margins[pair_problem == index]
        by_problem.append({
            "problem_id": problem_id,
            "n_pairs": len(values),
            "range": [float(values.min()), float(values.max())],
            "distinct_margins": np.unique(values).tolist(),
        })
    return {
        "range": [float(distinct[0]), float(distinct[-1])] if len(distinct) else None,
        "distinct_margins": distinct.tolist(),
        "n_pairs": len(margins),
        "n_problems": len(problem_ids),
        "by_margin": by_margin,
        "by_problem": by_problem,
    }


def _interval(values: list[float], point: float | None, n_problems: int) -> tuple:
    if point is None:
        return None, "undefined_point_estimate"
    if n_problems < MIN_CONTRIBUTING_PROBLEMS:
        return None, "insufficient_contributing_problems"
    if len(values) < MIN_VALID_DRAWS:
        return None, "insufficient_valid_draws"
    return np.percentile(values, [2.5, 97.5]).tolist(), None


def _bootstrap_report(samples: dict, point: dict, n_problems: int) -> dict:
    result = {
        "unit": "problem_id",
        "method": "percentile",
        "confidence": 0.95,
        "draws": BOOTSTRAP_DRAWS,
        "n_contributing_problems": n_problems,
        "min_valid_draws": MIN_VALID_DRAWS,
        "min_contributing_problems": MIN_CONTRIBUTING_PROBLEMS,
        "beta1_validity": "successful_finite_fit",
        "m50_validity": "identified_negative_nonflat_in_support_crossing",
    }
    for estimand in ("beta1", "m50"):
        values = samples[estimand]
        interval, reason = _interval(values, point[estimand], n_problems)
        result[f"n_valid_{estimand}"] = len(values)
        result[f"{estimand}_ci95"] = interval
        result[f"{estimand}_ci95_suppression_reason"] = reason
    return result


def _validated_pairs(pairs: list[dict]) -> list[dict]:
    seen = set()
    for pair in pairs:
        for key in ("problem_id", "b_id"):
            if not isinstance(pair[key], str) or not pair[key]:
                raise ValueError(f"{key} must be a nonempty string")
        key = (pair["problem_id"], pair["b_id"])
        if key in seen:
            raise ValueError("Duplicate problem/B pair")
        seen.add(key)
        for name in ("margin", "n_hidden"):
            if isinstance(pair[name], bool) or not isinstance(pair[name], Integral):
                raise ValueError(f"{name} must be an integer")
        if pair["n_hidden"] <= 0:
            raise ValueError("n_hidden must be positive")
        for order in ("cur_first", "alt_first"):
            value = pair[order]
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{order} must be finite signed keep log-odds")
    return sorted(pairs, key=lambda pair: (pair["problem_id"], pair["b_id"]))


def analyze(pairs: list[dict], dataset_sha256: str) -> dict:
    """Analyze all supplied complete d pairs without file I/O or pair filtering.

    Pair weight is 1/(pairs in its problem); a sampled cluster multiplies this
    weight by its bootstrap count. The optimizer normalizes those weights, so
    each original or resampled problem occurrence has equal total influence.
    Valid slopes need only a successful finite fit; valid m50 draws additionally
    require a negative non-flat slope and a crossing within the draw's support.
    """
    pairs = _validated_pairs(pairs)
    problem_ids = sorted({pair["problem_id"] for pair in pairs})
    problem_index = {problem_id: index for index, problem_id in enumerate(problem_ids)}
    pair_problem = np.array([problem_index[pair["problem_id"]] for pair in pairs], dtype=int)
    pair_counts = Counter(pair["problem_id"] for pair in pairs)
    base_weights = np.array([1.0 / pair_counts[pair["problem_id"]] for pair in pairs])
    raw_margins = np.array([pair["margin"] for pair in pairs], dtype=float)
    n_hidden = np.array([pair["n_hidden"] for pair in pairs], dtype=float)
    predictors = {"raw": raw_margins, "fractional": raw_margins / n_hidden}
    cur_first = np.array([pair["cur_first"] for pair in pairs], dtype=float)
    alt_first = np.array([pair["alt_first"] for pair in pairs], dtype=float)
    # Halving first also avoids overflow for finite, same-sign extreme logits.
    p_keep = expit(0.5 * cur_first + 0.5 * alt_first)
    result = {
        "schema": "feasibility-v4-d-curves-v1",
        "bootstrap_seed": hashed_seed("bootstrap-feasibility-v4", dataset_sha256),
        "n_pairs": len(pairs),
        "n_problems": len(problem_ids),
        "problem_ids": problem_ids,
        "weighting": "equal_problems_equal_pairs_within_problem",
        "order_aggregation": "expit_of_mean_keep_log_odds",
    }
    for name, margins in predictors.items():
        result[name] = {
            "predictor": "margin" if name == "raw" else "margin/n_hidden",
            "fit": _fit(margins, p_keep, base_weights),
            "support": _support(margins, problem_ids, pair_problem),
            "leave_one_out": [],
        }

    samples = {name: {"beta1": [], "m50": []} for name in predictors}
    rng = np.random.default_rng(result["bootstrap_seed"])
    for _ in range(BOOTSTRAP_DRAWS):
        if problem_ids:
            counts = np.bincount(
                rng.integers(len(problem_ids), size=len(problem_ids)), minlength=len(problem_ids),
            )
            weights = base_weights * counts[pair_problem]
        else:
            weights = base_weights
        for name, margins in predictors.items():
            fitted = _fit(margins, p_keep, weights)
            for estimand in ("beta1", "m50"):
                if fitted[estimand] is not None:
                    samples[name][estimand].append(fitted[estimand])
    for name in predictors:
        result[name]["bootstrap"] = _bootstrap_report(
            samples[name], result[name]["fit"], len(problem_ids),
        )

    for index, problem_id in enumerate(problem_ids):
        weights = base_weights * (pair_problem != index)
        for name, margins in predictors.items():
            result[name]["leave_one_out"].append({
                "omitted_problem_id": problem_id,
                "n_pairs": int(np.count_nonzero(weights)),
                "n_problems": len(problem_ids) - 1,
                "fit": _fit(margins, p_keep, weights),
            })
    result["order_specific_raw"] = {"gating": False}
    for order, logits in (("cur_first", cur_first), ("alt_first", alt_first)):
        result["order_specific_raw"][order] = {
            "fit": _fit(raw_margins, expit(logits), base_weights),
            "support": result["raw"]["support"],
        }
    return result
