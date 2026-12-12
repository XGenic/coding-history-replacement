"""Offline paired final-code estimands; all secondary breakdowns are descriptive."""

from collections import Counter, defaultdict
import math
from numbers import Real

import numpy as np

from exp02.common import hashed_seed


ARMS = ("native_full", "neutral_full", "native_final_code", "neutral_final_code")
ORDERS = ("cur_first", "alt_first")
EFFECTS = ("interaction", "native_simple", "neutral_simple", "code_gap", "full_gap")
REQUIRED_ARMS = {
    "interaction": ARMS,
    "native_simple": ("native_full", "native_final_code"),
    "neutral_simple": ("neutral_full", "neutral_final_code"),
    "code_gap": ("native_final_code", "neutral_final_code"),
    "full_gap": ("native_full", "neutral_full"),
}
DEFINITIONS = {
    "interaction": "(native_full - native_final_code) - (neutral_full - neutral_final_code)",
    "native_simple": "native_full - native_final_code",
    "neutral_simple": "neutral_full - neutral_final_code",
    "code_gap": "native_final_code - neutral_final_code",
    "full_gap": "native_full - neutral_full",
}
NUMPY_VERSION = "2.5.4"
N_DRAWS = 2000
MIN_VALID_DRAWS = 1900
EQUIVALENCE_BOUND = 0.20
SEED_NAMESPACE = "bootstrap-phase1-final-code-v1"


def _number(value):
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        value = float(value)
        if math.isfinite(value):
            return value
    return None


def _cell_number(row, arm, order, field):
    return _number(row.get("cells", {}).get(arm, {}).get(order, {}).get(field))


def _pair_values(row, orders=ORDERS):
    arms = {}
    for arm in ARMS:
        cells = [_cell_number(row, arm, order, "L") for order in orders]
        arms[arm] = sum(cells) / len(orders) if all(x is not None for x in cells) else math.nan
    native = arms["native_full"] - arms["native_final_code"]
    neutral = arms["neutral_full"] - arms["neutral_final_code"]
    return (
        native - neutral,
        native,
        neutral,
        arms["native_final_code"] - arms["neutral_final_code"],
        arms["native_full"] - arms["neutral_full"],
    )


def _interval_labels(ci95):
    if ci95 is None:
        return {"direction": "undefined", "magnitude": "undefined"}
    lo, hi = ci95
    direction = "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"
    if lo > -EQUIVALENCE_BOUND and hi < EQUIVALENCE_BOUND:
        magnitude = "practically equivalent for this intervention"
    elif lo > EQUIVALENCE_BOUND:
        magnitude = "meaningfully positive"
    elif hi < -EQUIVALENCE_BOUND:
        magnitude = "meaningfully negative"
    else:
        magnitude = "magnitude inconclusive"
    return {"direction": direction, "magnitude": magnitude}


def _point_sign(value):
    return "undefined" if value is None else "positive" if value > 0 else "negative" if value < 0 else "zero"


def _joint_bootstrap(problem_values, seed):
    """One shared resampling schedule; missing clusters invalidate only their contrasts."""
    n_problems = len(problem_values)
    draws = np.full((N_DRAWS, len(EFFECTS)), np.nan)
    if n_problems < 2:
        return draws
    rng = np.random.default_rng(seed)
    sampled = np.sort(rng.integers(n_problems, size=(N_DRAWS, n_problems)), axis=1)
    distinct = np.any(sampled[:, 1:] != sampled[:, :-1], axis=1)
    selected = problem_values[sampled]
    means = selected.mean(axis=1)
    valid = distinct[:, None] & np.isfinite(selected).all(axis=1) & np.isfinite(means)
    draws[valid] = means[valid]
    return draws


def _groups(rows, indices):
    grouped = defaultdict(list)
    for i in indices:
        grouped[rows[i]["problem_id"]].append(i)
    return grouped


def _summary(rows, values, indices):
    """Available-pair descriptive means, equally weighting contributing problems."""
    groups = _groups(rows, indices)
    result = {"n_pairs": len(indices), "n_problems": len(groups), "effects": {}}
    for column, effect in enumerate(EFFECTS):
        means = []
        n_complete = 0
        for group in groups.values():
            valid = values[group, column]
            valid = valid[np.isfinite(valid)]
            n_complete += len(valid)
            if len(valid):
                means.append(float(valid.mean()))
        point = float(np.mean(means)) if means else None
        result["effects"][effect] = {
            "point": point,
            "point_sign": _point_sign(point),
            "n_complete_pairs": n_complete,
            "n_contributing_problems": len(means),
        }
    return result


def _breakdown(rows, values, field):
    subsets = defaultdict(list)
    for i, row in enumerate(rows):
        subsets[row[field]].append(i)
    return [
        {field: key, **_summary(rows, values, subsets[key])}
        for key in sorted(subsets)
    ]


def _category_summary(rows, categories, labels):
    groups = _groups(rows, [i for i, category in enumerate(categories) if category is not None])
    counts = Counter(category for category in categories if category is not None)
    shares = {label: 0.0 for label in labels}
    for group in groups.values():
        local = Counter(categories[i] for i in group)
        for label in labels:
            shares[label] += local[label] / len(group) / len(groups)
    return {
        "n_pairs": len(rows),
        "n_complete_pairs": sum(counts.values()),
        "n_problems": len({row["problem_id"] for row in rows}),
        "n_contributing_problems": len(groups),
        "pair_counts": {label: counts[label] for label in labels},
        "equal_problem_shares": shares if groups else {label: None for label in labels},
    }


def _agreement_categories(first, second):
    categories = []
    for x, y in zip(first, second):
        if not (math.isfinite(x) and math.isfinite(y)):
            categories.append(None)
        elif x == 0 and y == 0:
            categories.append("both_zero")
        elif x == 0 or y == 0:
            categories.append("one_zero")
        elif (x > 0) == (y > 0):
            categories.append("same_nonzero_direction")
        else:
            categories.append("opposite_directions")
    return categories


def _relationship(rows, values, covariate):
    result = {}
    for column, effect in enumerate(EFFECTS):
        indices = [
            i for i, x in enumerate(covariate)
            if x is not None and math.isfinite(values[i, column])
        ]
        groups = _groups(rows, indices)
        item = {
            "n_pairs": len(rows),
            "n_complete_pairs": len(indices),
            "n_problems": len({row["problem_id"] for row in rows}),
            "n_contributing_problems": len(groups),
            "slope_logodds_per_unit": None,
            "pearson_r": None,
            "slope_reason": None,
            "correlation_reason": None,
        }
        if not indices:
            item["slope_reason"] = item["correlation_reason"] = "no_complete_pairs"
        else:
            x = np.array([covariate[i] for i in indices])
            y = values[indices, column]
            weights = np.array([1 / (len(groups) * len(groups[rows[i]["problem_id"]])) for i in indices])
            dx, dy = x - np.dot(weights, x), y - np.dot(weights, y)
            var_x, var_y = float(np.dot(weights, dx * dx)), float(np.dot(weights, dy * dy))
            covariance = float(np.dot(weights, dx * dy))
            if var_x == 0:
                item["slope_reason"] = item["correlation_reason"] = "constant_covariate"
            else:
                item["slope_logodds_per_unit"] = covariance / var_x
                if var_y == 0:
                    item["correlation_reason"] = "constant_effect"
                else:
                    item["pearson_r"] = float(np.clip(covariance / math.sqrt(var_x * var_y), -1, 1))
        result[effect] = item
    return result


def _descriptive(rows, values):
    indices = list(range(len(rows)))
    problem_ids = sorted({row["problem_id"] for row in rows})
    order_values = {
        order: np.array([_pair_values(row, (order,)) for row in rows], dtype=float).reshape((-1, len(EFFECTS)))
        for order in ORDERS
    }
    agreement_labels = ("both_zero", "one_zero", "same_nonzero_direction", "opposite_directions")
    by_order = {order: _summary(rows, order_values[order], indices) for order in ORDERS}
    order_disagreement = {
        effect: _category_summary(
            rows,
            _agreement_categories(order_values[ORDERS[0]][:, column], order_values[ORDERS[1]][:, column]),
            agreement_labels,
        )
        for column, effect in enumerate(EFFECTS)
    }
    pair_direction = {
        effect: _category_summary(
            rows,
            [_point_sign(float(x)) if math.isfinite(x) else None for x in values[:, column]],
            ("negative", "zero", "positive"),
        )
        for column, effect in enumerate(EFFECTS)
    }
    token_relationships = {}
    for arm in ARMS:
        covariate = []
        for row in rows:
            tokens = [_cell_number(row, arm, order, "history_tokens") for order in ORDERS]
            covariate.append(sum(tokens) / 2 if all(x is not None and x >= 0 for x in tokens) else None)
        token_relationships[arm] = _relationship(rows, values, covariate)
    margin_fraction = []
    for row in rows:
        margin, n_hidden = _number(row["margin"]), _number(row["n_hidden"])
        margin_fraction.append(margin / n_hidden if margin is not None and n_hidden is not None and n_hidden > 0 else None)
    return {
        "status": "Descriptive only; no eligibility gates, replacement primaries, or multiplicity-adjusted inference.",
        "weighting": "Available complete pairs within each subset/problem, then equal contributing-problem weight; all denominators reported.",
        "overall_available_pairs": _summary(rows, values, indices),
        "per_problem": {
            problem: _summary(rows, values, [i for i in indices if rows[i]["problem_id"] == problem])
            for problem in problem_ids
        },
        "leave_one_problem_out": {
            problem: _summary(rows, values, [i for i in indices if rows[i]["problem_id"] != problem])
            for problem in problem_ids
        },
        "by_order": by_order,
        "pair_point_directions": pair_direction,
        "order_disagreement": order_disagreement,
        "native_vs_neutral_simple_disagreement": _category_summary(
            rows, _agreement_categories(values[:, 1], values[:, 2]), agreement_labels
        ),
        "history_strata": {
            "stop_reason": _breakdown(rows, values, "stop_reason"),
            "rounds": _breakdown(rows, values, "rounds"),
        },
        "b_source": _breakdown(rows, values, "source_model"),
        "margins": {
            "by_margin": _breakdown(rows, values, "margin"),
            "raw_margin_relationship": _relationship(rows, values, [_number(row["margin"]) for row in rows]),
            "margin_fraction_relationship": _relationship(rows, values, margin_fraction),
        },
        "history_token_relationships": {
            "covariate": "Arm-specific history_tokens, averaged across both orders; association, not mediation or an isolated history component.",
            "by_arm": token_relationships,
        },
    }


def analyze(panel, dataset_sha256):
    """Return JSON-ready frozen contrasts from one row per planned manifest pair.

    The loader owns manifest coverage, score validity and source identities. Missing
    required cells make a planned contrast undefined; available-pair breakdowns are
    explicitly separate descriptive summaries and never replace that estimand.
    """
    if np.__version__ != NUMPY_VERSION:
        raise RuntimeError(f"Frozen bootstrap requires NumPy {NUMPY_VERSION}; found {np.__version__}")
    rows = sorted(panel, key=lambda row: (row["problem_id"], row["b_id"]))
    keys = [(row["problem_id"], row["b_id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Panel must contain exactly one row per manifest pair")
    problem_ids = sorted({row["problem_id"] for row in rows})
    values = np.array([_pair_values(row) for row in rows], dtype=float).reshape((-1, len(EFFECTS)))
    groups = _groups(rows, range(len(rows)))
    problem_values = np.full((len(problem_ids), len(EFFECTS)), np.nan)
    for i, problem in enumerate(problem_ids):
        group_values = values[groups[problem]]
        complete = np.isfinite(group_values).all(axis=0)
        problem_values[i, complete] = group_values[:, complete].mean(axis=0)
    seed = hashed_seed(SEED_NAMESPACE, dataset_sha256)
    draws = _joint_bootstrap(problem_values, seed)
    effects = {}
    for column, effect in enumerate(EFFECTS):
        complete_problems = np.isfinite(problem_values[:, column])
        point_defined = bool(len(rows) and complete_problems.all())
        point = float(problem_values[:, column].mean()) if point_defined else None
        if point is not None and not math.isfinite(point):
            point = None
        valid_draws = draws[np.isfinite(draws[:, column]), column]
        missing_pairs = []
        for row in rows:
            missing_cells = [
                f"{arm}/{order}"
                for arm in REQUIRED_ARMS[effect] for order in ORDERS
                if _cell_number(row, arm, order, "L") is None
            ]
            if missing_cells:
                missing_pairs.append({"problem_id": row["problem_id"], "b_id": row["b_id"], "missing_cells": missing_cells})
        point_reason = None
        if point is None:
            point_reason = "no_planned_pairs" if not rows else "missing_or_invalid_required_cells" if missing_pairs else "nonfinite_contrast_or_mean"
        if point is None:
            ci_reason = "planned_point_undefined"
        elif int(complete_problems.sum()) < 2:
            ci_reason = "fewer_than_two_distinct_original_problem_clusters"
        elif len(valid_draws) < MIN_VALID_DRAWS:
            ci_reason = "fewer_than_1900_valid_draws"
        else:
            ci_reason = None
        ci95 = np.percentile(valid_draws, [2.5, 97.5], method="linear").tolist() if ci_reason is None else None
        labels = _interval_labels(ci95)
        result = {
            "definition": DEFINITIONS[effect],
            "role": "primary" if effect == "interaction" else "descriptive" if effect == "full_gap" else "mandatory_companion",
            "point": point,
            "point_reason": point_reason,
            "ci95": ci95,
            "ci_reason": ci_reason,
            "n_valid": len(valid_draws),
            "n_draws": N_DRAWS,
            "n_planned_pairs": len(rows),
            "n_complete_pairs": int(np.isfinite(values[:, column]).sum()),
            "n_planned_problems": len(problem_ids),
            "n_complete_problems": int(complete_problems.sum()),
            "missing_pairs": missing_pairs,
            "direction": labels["direction"],
        }
        if effect == "interaction":
            result["magnitude"] = labels["magnitude"]
        if effect in ("native_simple", "neutral_simple"):
            result["interpretation"] = {
                "full_history_vs_final_code_point": "undefined" if point is None else "higher_KEEP_logodds" if point > 0 else "lower_KEEP_logodds" if point < 0 else "equal_KEEP_logodds",
                "interval_direction": labels["direction"],
                "scope": "Full-history minus canonical-final-code bundle effect in this presentation, not isolated reasoning, ownership, effort, or generated-choice frequency.",
            }
        effects[effect] = result
    return {
        "schema": "phase1-final-code-paired-review-v1",
        "design": {
            "dataset_sha256": dataset_sha256,
            "arms": list(ARMS),
            "orders": list(ORDERS),
            "problem_ids": problem_ids,
            "n_planned_pairs": len(rows),
            "n_planned_problems": len(problem_ids),
            "weighting": "Signed KEEP log-odds averaged over both orders, then pairs within problem, then problems equally.",
            "equivalence_bounds_logodds": [-EQUIVALENCE_BOUND, EQUIVALENCE_BOUND],
            "equivalence_applies_to": "interaction only",
            "bootstrap": {
                "unit": "whole problem jointly across all pairs/orders/arms/contrasts",
                "seed_namespace": SEED_NAMESPACE,
                "seed": seed,
                "numpy_version": np.__version__,
                "n_draws": N_DRAWS,
                "minimum_valid_draws": MIN_VALID_DRAWS,
                "minimum_distinct_original_clusters": 2,
                "sample_size": len(problem_ids),
                "sample_sort": "lexicographic problem_id, retaining multiplicity",
                "percentiles": [2.5, 97.5],
                "percentile_method": "linear",
                "invalid_draws": "Counted, never replaced; validity is contrast-specific.",
            },
            "inference": "Nominal exploratory paired percentile intervals; not multiplicity-adjusted confirmation.",
        },
        "effects": effects,
        "interpretation": {
            "simple_effects": "Interaction equivalence constrains only the differential effect, not either common full-history effect; both simple effects must be read alongside it.",
            "scope": "The intervention removes a history bundle and substitutes canonically normalized code on the reused selected panel; it does not isolate reasoning, ownership, experienced effort, or behavioral generation.",
        },
        "descriptive": _descriptive(rows, values),
    }
