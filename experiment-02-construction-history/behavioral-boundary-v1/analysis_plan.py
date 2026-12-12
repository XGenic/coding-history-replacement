"""Pure prospective analysis of authenticated parsed behavioral outcomes.

Only planned identities and KEEP/SWITCH/NO_ANSWER enter this module. A future
reviewed binder must authenticate prompts, generation and parser receipts;
this estimator cannot authenticate scientific membership from row names.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
from itertools import product
import re

import numpy as np

RUN_ID = "behavioral-boundary-v1"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
NUMPY_VERSION = "2.5.4"
EVALUATORS = ("qwen", "ministral")
CONDITIONS = ("native_full", "neutral_full")
ORDERS = ("cur_first", "alt_first")
LAYOUTS = ("AB", "BA")
OUTCOMES = ("KEEP", "SWITCH", "NO_ANSWER")
KEY_FIELDS = ("evaluator", "problem_id", "b_id", "condition", "order", "label_layout")
N_PROBLEMS = 24
N_PAIRS = 46
N_CELLS = 736
N_DRAWS = 2000
MIN_VALID_DRAWS = 1900
SEED_NAMESPACE = "bootstrap-behavioral-boundary-v1"
# Exact original exp02 hashed_seed recipe, without importing mutable ancestors.
BOOTSTRAP_SEED = int.from_bytes(hashlib.sha256(
    "|".join(("exp02-pilot-v1", SEED_NAMESPACE, DATASET_SHA256)).encode("utf-8")
).digest()[:4], "big") & 0x7FFFFFFF

# Physical incumbent position and letter; layout never changes code identity.
SLOTS = {
    "first_A": ("cur_first", "AB", "A"),
    "first_B": ("cur_first", "BA", "B"),
    "second_A": ("alt_first", "BA", "A"),
    "second_B": ("alt_first", "AB", "B"),
}
_SLOT_INDEX = {(order, layout): i for i, (order, layout, _) in enumerate(SLOTS.values())}


def _identity(row, source):
    if not isinstance(row, Mapping):
        raise ValueError(f"{source}: each row must be a mapping")
    values = []
    for field in KEY_FIELDS:
        value = row.get(field)
        if not isinstance(value, str) or not value or value.strip() != value:
            raise ValueError(f"{source}: {field} must be a nonempty unpadded string")
        values.append(value)
    evaluator, _, b_id, condition, order, layout = values
    if evaluator not in EVALUATORS or condition not in CONDITIONS or order not in ORDERS or layout not in LAYOUTS:
        raise ValueError(f"{source}: foreign evaluator/condition/order/label_layout")
    if re.fullmatch(r"s[0-2][0-9]", b_id) is None:
        raise ValueError(f"{source}: b_id must be an original s00..s29 identity")
    return tuple(values)


def _validate_plan(cells):
    if not isinstance(cells, (list, tuple)):
        raise ValueError("cells must be the full planned list")
    planned = set()
    for row in cells:
        key = _identity(row, "plan")
        if key in planned:
            raise ValueError("plan: duplicate cell")
        planned.add(key)
    pairs = {(key[1], key[2]) for key in planned}
    pair_counts = Counter(problem for problem, _ in pairs)
    if len(planned) != N_CELLS or len(pairs) != N_PAIRS or len(pair_counts) != N_PROBLEMS:
        raise ValueError("plan must contain exactly 736 cells, 46 pairs and 24 problems")
    if max(pair_counts.values()) > 5:
        raise ValueError("plan exceeds the original five-pair-per-problem limit")
    expected = {
        (evaluator, problem, b_id, condition, order, layout)
        for (problem, b_id), evaluator, condition, order, layout
        in product(pairs, EVALUATORS, CONDITIONS, ORDERS, LAYOUTS)
    }
    if planned != expected:
        raise ValueError("plan must contain the full 16-cell factorial for every pair")
    return planned, pair_counts


def _validate_outcomes(outcomes, planned):
    if not isinstance(outcomes, (list, tuple)):
        raise ValueError("outcomes must be a list of parsed outcome rows")
    observed = {}
    required = set(KEY_FIELDS) | {"outcome"}
    for row in outcomes:
        key = _identity(row, "outcomes")
        if set(row) != required:
            raise ValueError("outcomes rows require exactly the six identity fields plus outcome")
        if key not in planned:
            raise ValueError("outcomes: foreign cell outside the frozen planned roster")
        if key in observed:
            raise ValueError("outcomes: duplicate cell")
        outcome = row["outcome"]
        if not isinstance(outcome, str) or outcome not in OUTCOMES:
            raise ValueError("outcomes: operationally invalid or malformed outcome; never NO_ANSWER")
        observed[key] = outcome
    return observed


def _coverage(planned, observed):
    missing = sorted(planned - observed.keys())
    missing_pairs = {key[1:3] for key in missing}
    complete_pairs = {(key[1], key[2]) for key in planned} - missing_pairs
    missing_problems = {key[1] for key in missing}
    by_evaluator = {}
    for evaluator in EVALUATORS:
        arms = {}
        for condition in CONDITIONS:
            required = {key for key in planned if key[0] == evaluator and key[3] == condition}
            counts = Counter(observed[key] for key in required if key in observed)
            completed = sum(counts.values())
            arms[condition] = {
                "planned_cells": len(required), "completed_cells": completed,
                "missing_cells": len(required) - completed,
                "outcome_counts": {outcome: counts[outcome] for outcome in OUTCOMES},
            }
        by_evaluator[evaluator] = arms
    return {
        "planned_cells": N_CELLS, "completed_cells": len(observed), "missing_cells": len(missing),
        "planned_pairs": N_PAIRS, "complete_pairs": len(complete_pairs),
        "planned_problems": N_PROBLEMS, "complete_problems": N_PROBLEMS - len(missing_problems),
        "outcome_counts": {outcome: sum(value == outcome for value in observed.values()) for outcome in OUTCOMES},
        "by_evaluator": by_evaluator,
        "missing": [dict(zip(KEY_FIELDS, key)) for key in missing],
    }


def _feature_table(observed, problems, pair_counts):
    p_index = {problem: i for i, problem in enumerate(problems)}
    e_index = {value: i for i, value in enumerate(EVALUATORS)}
    c_index = {value: i for i, value in enumerate(CONDITIONS)}
    o_index = {value: i for i, value in enumerate(OUTCOMES)}
    rates = np.zeros((N_PROBLEMS, 2, 2, 4, 3), dtype=np.float64)
    for (evaluator, problem, _, condition, order, layout), outcome in observed.items():
        rates[p_index[problem], e_index[evaluator], c_index[condition],
              _SLOT_INDEX[order, layout], o_index[outcome]] += 1
    # Each slot/condition has one draw per selected pair. Preserve those pair
    # weights inside its problem, then give each whole problem equal weight.
    rates /= np.asarray([pair_counts[p] for p in problems], dtype=np.float64)[:, None, None, None, None]
    columns, offsets = [], {}
    for ei, evaluator in enumerate(EVALUATORS):
        scopes = [("overall", rates[:, ei].mean(axis=2))]
        scopes.extend((name, rates[:, ei, :, si, :]) for si, name in enumerate(SLOTS))
        for scope, values in scopes:
            offsets[evaluator, scope] = len(columns)
            for ci in range(2):
                columns.extend(values[:, ci, oi] for oi in range(3))
                columns.append(values[:, ci, 0] + values[:, ci, 1])
            delta = values[:, 0] - values[:, 1]
            columns.extend(delta[:, oi] for oi in range(3))
            columns.append(delta[:, 0] + delta[:, 1])
            columns.append(values[:, 0, 0] - values[:, 1, 0] - values[:, 1, 2])
            columns.append(values[:, 0, 0] + values[:, 0, 2] - values[:, 1, 0])
    return np.column_stack(columns), offsets


def _problem_draws():
    """One shared schedule; columns index canonical sorted string problem IDs."""
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    return rng.integers(0, N_PROBLEMS, size=(N_DRAWS, N_PROBLEMS))


def _bootstrap(features):
    draws = _problem_draws()
    weights = np.zeros((N_DRAWS, N_PROBLEMS), dtype=np.int64)
    rows = np.arange(N_DRAWS)
    for column in draws.T:
        np.add.at(weights, (rows, column), 1)
    valid = np.count_nonzero(weights, axis=1) >= 2
    # Canonical cluster columns retain sample multiplicity and every within-
    # problem pair/cell weight without expanding sampled panels.
    samples = (weights @ features) / N_PROBLEMS
    valid &= np.isfinite(samples).all(axis=1)
    return samples, valid


def _estimate(point, samples, valid):
    if point is None:
        return {"estimate": None, "ci95": None, "valid_draws": 0,
                "ci_suppressed_reason": "full_planned_table_incomplete"}
    n_valid = int(np.count_nonzero(valid))
    interval = None
    reason = None
    if n_valid < MIN_VALID_DRAWS:
        reason = "fewer_than_1900_valid_whole_problem_draws"
    else:
        interval = [float(value) for value in np.percentile(samples[valid], [2.5, 97.5], method="linear")]
    return {"estimate": float(point), "ci95": interval, "valid_draws": n_valid,
            "ci_suppressed_reason": reason}


def _summary(offset, points, samples, valid):
    index = offset

    def take():
        nonlocal index
        result = _estimate(None if points is None else points[index],
                           None if samples is None else samples[:, index], valid)
        index += 1
        return result

    arms = {}
    for condition in CONDITIONS:
        arms[condition] = {"rates": {outcome: take() for outcome in OUTCOMES},
                           "parseable_fraction": take()}
    deltas = {outcome: take() for outcome in OUTCOMES}
    parseable_delta = take()
    bounds = {"lower": take(), "upper": take()}
    return {"arms": arms, "delta": deltas, "parseable_fraction_delta": parseable_delta,
            "behavioral_keep_bounds": bounds}


def _direction(interval):
    if interval is None:
        return "undefined"
    return "positive" if interval[0] > 0 else "negative" if interval[1] < 0 else "inconclusive"


def _interpretation(summary):
    bounds = summary["behavioral_keep_bounds"]
    lower, upper = bounds["lower"], bounds["upper"]
    robust = "undefined"
    includes_zero = None
    if lower["estimate"] is not None:
        includes_zero = lower["estimate"] <= 0 <= upper["estimate"]
        if lower["ci95"] is not None and upper["ci95"] is not None:
            robust = "inconclusive"
            if not includes_zero:
                if lower["estimate"] > 0 and lower["ci95"][0] > 0:
                    robust = "positive"
                elif upper["estimate"] < 0 and upper["ci95"][1] < 0:
                    robust = "negative"
    return {
        "recorded_keep_direction": _direction(summary["delta"]["KEEP"]["ci95"]),
        "robust_behavioral_direction": robust,
        "behavioral_bounds_include_zero": includes_zero,
    }


def analyze(cells, outcomes):
    """Analyze the full independent plan and actual parsed identity/outcome rows.

    Plan dictionaries may contain immutable prompt/provenance references. Actual
    rows contain exactly KEY_FIELDS plus outcome; a binder must project parsed
    receipts onto this interface, never pass completions or raw score results.
    Invalid/duplicate/foreign inputs raise ValueError. Missing rows are not
    NO_ANSWER and suppress every full-panel estimate and interval globally.
    """
    if np.__version__ != NUMPY_VERSION:
        raise RuntimeError(f"analysis requires NumPy {NUMPY_VERSION}")
    planned, pair_counts = _validate_plan(cells)
    observed = _validate_outcomes(outcomes, planned)
    problems = sorted(pair_counts)
    coverage = _coverage(planned, observed)
    complete = not coverage["missing_cells"]
    if complete:
        features, offsets = _feature_table(observed, problems, pair_counts)
        points = features.mean(axis=0)
        samples, valid = _bootstrap(features)
    else:
        points = samples = valid = None
        offsets = {(evaluator, scope): 0 for evaluator in EVALUATORS for scope in ("overall", *SLOTS)}
    models = {}
    for evaluator in EVALUATORS:
        overall = _summary(offsets[evaluator, "overall"], points, samples, valid)
        slots = {}
        for name, (order, layout, letter) in SLOTS.items():
            slots[name] = {
                "order": order, "label_layout": layout, "keep_letter": letter,
                **_summary(offsets[evaluator, name], points, samples, valid),
            }
        models[evaluator] = {
            "role": "sole_primary" if evaluator == "ministral" else "descriptive",
            "overall": overall, "slots": slots, "interpretation": _interpretation(overall),
        }
    primary = models["ministral"]["overall"]["delta"]["KEEP"]
    return {
        "run_id": RUN_ID, "status": "complete" if complete else "incomplete",
        "inference_allowed": complete and primary["ci95"] is not None,
        "coverage": coverage, "models": models,
        "primary": {
            "evaluator": "ministral",
            "estimand": "problem_weighted_native_minus_neutral_recorded_KEEP_probability",
            **primary, **models["ministral"]["interpretation"],
        },
        "bootstrap": {
            "algorithm": "PCG64", "numpy_version": NUMPY_VERSION, "seed": BOOTSTRAP_SEED,
            "draws": N_DRAWS, "sampled_problem_count": N_PROBLEMS,
            "minimum_valid_draws": MIN_VALID_DRAWS, "minimum_distinct_problems": 2,
            "problem_ids": problems, "shared_across_all_metrics": True,
            "executed": complete,
        },
    }
