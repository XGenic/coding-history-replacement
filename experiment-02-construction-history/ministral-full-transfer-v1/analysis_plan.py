"""Prospective, pure analysis of new Ministral FULL presentation scores.

No file/backend/network access. A separate authenticated binder must enforce
model, source, template, context, diagnostic and future-approval identities;
this estimator authenticates none of those from self-reported row metadata.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import math
from numbers import Real
import re

import numpy as np

RUN_ID = "ministral-full-transfer-v1"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
CONDITIONS = ("native_full", "neutral_full")
ORDERS = ("cur_first", "alt_first")
LAYOUTS = ("AB", "BA")
N_PROBLEMS = 29
N_PAIRS = 126
NUMPY_VERSION = "2.5.4"
N_DRAWS = 2000
MIN_VALID_DRAWS = 1900
EQUIVALENCE_BOUND = 0.20
SEED_NAMESPACE = "bootstrap-ministral-full-transfer-v1"

# Each cell is F = raw signed KEEP(native_full) - KEEP(neutral_full).
# Coordinates are physical KEEP position and KEEP letter, never letter order.
_CELLS = (("AB", "cur_first"), ("BA", "cur_first"),
          ("BA", "alt_first"), ("AB", "alt_first"))
_CELL_WEIGHTS = {
    "grand_F": (0.25, 0.25, 0.25, 0.25),
    "F_first_A": (1, 0, 0, 0),
    "F_first_B": (0, 1, 0, 0),
    "F_second_A": (0, 0, 1, 0),
    "F_second_B": (0, 0, 0, 1),
    "position_main_effect": (-0.5, -0.5, 0.5, 0.5),
    "letter_main_effect": (-0.5, 0.5, -0.5, 0.5),
    "position_letter_interaction": (1, -1, -1, 1),
}
_REQUIRED_CELLS = {
    effect: tuple((condition, order, layout)
                  for (layout, order), cell_weight in zip(_CELLS, weights) if cell_weight
                  for condition in CONDITIONS)
    for effect, weights in _CELL_WEIGHTS.items()
}
EFFECTS = tuple(_CELL_WEIGHTS)
DEFINITIONS = {
    "grand_F": "(F_first_A+F_first_B+F_second_A+F_second_B)/4; sole primary",
    "F_first_A": "AB cur_first: signed KEEP(native_full)-KEEP(neutral_full)",
    "F_first_B": "BA cur_first: signed KEEP(native_full)-KEEP(neutral_full)",
    "F_second_A": "BA alt_first: signed KEEP(native_full)-KEEP(neutral_full)",
    "F_second_B": "AB alt_first: signed KEEP(native_full)-KEEP(neutral_full)",
    "position_main_effect": "(F_second_A+F_second_B-F_first_A-F_first_B)/2; second minus first",
    "letter_main_effect": "(F_first_B+F_second_B-F_first_A-F_second_A)/2; KEEP B minus A",
    "position_letter_interaction": "(F_second_B-F_first_B)-(F_second_A-F_first_A)",
}


def _identifier(value, field):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} must be a nonempty, unpadded string")
    return value


def _finite(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _signed_keep(row, order, layout):
    keep = layout[0 if order == "cur_first" else 1]
    switch = layout[1 if order == "cur_first" else 0]
    if row.get("letters") != {"incumbent": keep, "alternative": switch}:
        return None, "letters_do_not_match_layout_and_physical_order"
    a, b = row.get("logprob_A"), row.get("logprob_B")
    if any(not _finite(value) or value > 0 for value in (a, b)):
        return None, "invalid_raw_logprob"
    if math.fsum((math.exp(a), math.exp(b))) > 1 + 1e-6:
        return None, "raw_label_probability_sum_exceeds_one"
    value = float(a) - float(b) if keep == "A" else float(b) - float(a)
    if not math.isfinite(value):
        return None, "nonfinite_signed_keep_logodds"
    if "logodds_keep" in row and (not _finite(row["logodds_keep"]) or row["logodds_keep"] != value):
        return None, "stored_signed_keep_logodds_mismatch"
    return value, None


def _sum(values):
    try:
        value = math.fsum(values)
    except OverflowError:
        return math.nan
    return value if math.isfinite(value) else math.nan


def _direction(ci):
    return "undefined" if ci is None else "positive" if ci[0] > 0 else "negative" if ci[1] < 0 else "inconclusive"


def _magnitude(ci):
    if ci is None:
        return "undefined"
    lo, hi = ci
    if lo > EQUIVALENCE_BOUND:
        return "meaningfully_positive"
    if hi < -EQUIVALENCE_BOUND:
        return "meaningfully_negative"
    if lo > -EQUIVALENCE_BOUND and hi < EQUIVALENCE_BOUND:
        return "practically_equivalent_grand_F_only"
    return "magnitude_inconclusive"


def _identity(key):
    return dict(zip(("problem_id", "b_id", "condition", "order", "label_layout"), key))


def analyze(planned_pairs, scored_rows):
    """Analyze an independently authenticated 29-problem/126-pair roster.

    Planned rows require problem_id and original b_id (s00..s29), at most five
    distinct selected starts per problem. Scored rows require that identity,
    condition, physical order, explicit label_layout, exact incumbent/alternative
    letters map, and finite raw logprob_A/B. Optional logodds_keep must equal the
    recomputed raw signed KEEP difference exactly. Extra metadata is allowed but
    NOT authenticated. The external binder must enforce the target evaluator:
    mistralai/Ministral-3-8B-Instruct-2512-BF16 at revision
    f6fae9795746f63c9be8344932f01275f3c63734, never historical Qwen scores.

    Malformed/duplicate/out-of-roster identities raise ValueError. Present bad
    maps/raw/redundant values are flagged invalid separately from missing cells.
    Both retain all planned denominators and suppress affected complete-panel
    points/CIs; finite draws avoiding incomplete clusters cannot repair them.
    """
    if np.__version__ != NUMPY_VERSION:
        raise RuntimeError(f"Frozen bootstrap requires NumPy {NUMPY_VERSION}; found {np.__version__}")
    pairs = []
    for row in planned_pairs:
        if not isinstance(row, Mapping):
            raise ValueError("Planned pairs must be mappings")
        pid = _identifier(row.get("problem_id"), "problem_id")
        bid = _identifier(row.get("b_id"), "b_id")
        if re.fullmatch(r"s(?:[01][0-9]|2[0-9])", bid) is None:
            raise ValueError("b_id must identify an original start: s00..s29")
        pairs.append((pid, bid))
    pairs.sort()
    pair_set = set(pairs)
    if len(pair_set) != len(pairs):
        raise ValueError("Duplicate planned selected pair")
    counts = Counter(pid for pid, _ in pairs)
    if len(pairs) != N_PAIRS or len(counts) != N_PROBLEMS or any(count > 5 for count in counts.values()):
        raise ValueError("Require 29 problems/126 pairs, with at most five original starts per problem")
    problem_ids = sorted(counts)
    expected = tuple((pid, bid, condition, order, layout)
                     for pid, bid in pairs for condition in CONDITIONS
                     for order in ORDERS for layout in LAYOUTS)
    values, invalid, seen = {}, {}, set()
    for row in scored_rows:
        if not isinstance(row, Mapping):
            raise ValueError("Scored rows must be mappings")
        pid = _identifier(row.get("problem_id"), "problem_id")
        bid = _identifier(row.get("b_id"), "b_id")
        condition, order, layout = row.get("condition"), row.get("order"), row.get("label_layout")
        if ((pid, bid) not in pair_set or condition not in CONDITIONS
                or order not in ORDERS or layout not in LAYOUTS):
            raise ValueError("Unplanned pair/condition/physical order or missing/invalid explicit layout")
        key = (pid, bid, condition, order, layout)
        if key in seen:
            raise ValueError("Duplicate score cell")
        seen.add(key)
        value, reason = _signed_keep(row, order, layout)
        if reason is None:
            values[key] = value
        else:
            invalid[key] = reason

    issues = [{**_identity(key), "status": "invalid" if key in invalid else "missing",
               "reason": invalid.get(key, "missing_planned_cell")}
              for key in expected if key not in values]
    pair_values = np.full((len(pairs), len(EFFECTS)), np.nan)
    affected = {effect: [] for effect in EFFECTS}
    for i, (pid, bid) in enumerate(pairs):
        cell_values = {}
        for layout, order in _CELLS:
            native = (pid, bid, "native_full", order, layout)
            neutral = (pid, bid, "neutral_full", order, layout)
            if native in values and neutral in values:
                cell_values[layout, order] = _sum((values[native], -values[neutral]))
        for j, (effect, required) in enumerate(_REQUIRED_CELLS.items()):
            absent = [(pid, bid, condition, order, layout)
                      for condition, order, layout in required
                      if (pid, bid, condition, order, layout) not in values]
            if absent:
                affected[effect].append({"problem_id": pid, "b_id": bid, "cells": [
                    {**_identity(key), "status": "invalid" if key in invalid else "missing",
                     "reason": invalid.get(key, "missing_planned_cell")} for key in absent]})
            else:
                pair_values[i, j] = _sum(weight * cell_values[cell]
                                         for cell, weight in zip(_CELLS, _CELL_WEIGHTS[effect]) if weight)

    problem_values = np.full((len(problem_ids), len(EFFECTS)), np.nan)
    offset = 0
    for i, pid in enumerate(problem_ids):
        group = pair_values[offset:offset + counts[pid]]
        for j in range(len(EFFECTS)):
            if np.isfinite(group[:, j]).all():
                problem_values[i, j] = _sum(value / len(group) for value in group[:, j])
        offset += counts[pid]
    # Original exp02.common.hashed_seed recipe, without importing I/O helpers.
    seed_bytes = f"exp02-pilot-v1|{SEED_NAMESPACE}|{DATASET_SHA256}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:4], "big") & 0x7fffffff
    sampled = np.sort(np.random.default_rng(seed).integers(
        len(problem_ids), size=(N_DRAWS, len(problem_ids))), axis=1)
    draws = np.full((N_DRAWS, len(EFFECTS)), np.nan)
    for i in np.flatnonzero(sampled[:, 0] != sampled[:, -1]):
        selection = problem_values[sampled[i]]
        for j in range(len(EFFECTS)):
            if np.isfinite(selection[:, j]).all():
                draws[i, j] = _sum(value / len(problem_ids) for value in selection[:, j])

    effects = {}
    for j, effect in enumerate(EFFECTS):
        complete = np.isfinite(problem_values[:, j])
        point = _sum(value / len(problem_ids) for value in problem_values[:, j]) if complete.all() else math.nan
        point = float(point) if math.isfinite(point) else None
        valid = draws[np.isfinite(draws[:, j]), j]
        point_reason = None if point is not None else (
            "missing_or_invalid_required_cells" if affected[effect] else "nonfinite_contrast_or_mean")
        ci_reason = "planned_point_undefined" if point is None else (
            "fewer_than_1900_valid_draws" if len(valid) < MIN_VALID_DRAWS else None)
        ci = np.percentile(valid, [2.5, 97.5], method="linear").tolist() if ci_reason is None else None
        effects[effect] = {
            "definition": DEFINITIONS[effect],
            "role": "sole_primary" if effect == "grand_F" else "descriptive_companion",
            "point": point, "point_reason": point_reason, "ci95": ci, "ci_reason": ci_reason,
            "direction": _direction(ci), "n_valid": len(valid), "n_draws": N_DRAWS,
            "n_planned_pairs": len(pairs), "n_complete_pairs": int(np.isfinite(pair_values[:, j]).sum()),
            "n_planned_problems": len(problem_ids), "n_complete_problems": int(complete.sum()),
            "affected_pairs": affected[effect],
        }
    primary = effects["grand_F"]
    primary["magnitude"] = _magnitude(primary["ci95"])
    missing_keys = [key for key in expected if key not in seen]
    coverage = []
    for condition in CONDITIONS:
        for order in ORDERS:
            for layout in LAYOUTS:
                keys = [(pid, bid, condition, order, layout) for pid, bid in pairs]
                coverage.append({"condition": condition, "order": order, "label_layout": layout,
                                 "expected": len(keys), "present": sum(key in seen for key in keys),
                                 "valid": sum(key in values for key in keys),
                                 "invalid": sum(key in invalid for key in keys),
                                 "missing": sum(key not in seen for key in keys)})
    return {
        "schema": "ministral-full-transfer-analysis-v1",
        "design": {"run_id": RUN_ID, "dataset_sha256": DATASET_SHA256,
                   "problem_ids": problem_ids, "conditions": list(CONDITIONS),
                   "orders": list(ORDERS), "label_layouts": list(LAYOUTS),
                   "population": "known selected panel; new evaluator transfer, not independent replication",
                   "weighting": "Mean four position/layout F strata per pair; mean all selected pairs within problem; mean 29 problems equally.",
                   "provenance": "Target evaluator/template/numerics and all context/return/diagnostic identities require a separate authenticated binder.",
                   "bootstrap": {"seed_namespace": SEED_NAMESPACE, "seed": seed, "numpy_version": np.__version__,
                                 "n_draws": N_DRAWS, "minimum_valid_draws": MIN_VALID_DRAWS,
                                 "minimum_distinct_original_clusters": 2, "sample_size": len(problem_ids),
                                 "unit": "whole problem jointly across every pair/layout/order/condition/contrast",
                                 "sample_sort": "lexicographic string problem_id, retaining multiplicity",
                                 "percentiles": [2.5, 97.5], "percentile_method": "linear"}},
        "effects": effects,
        "primary_assessment": {"effect": "grand_F", "two_sided": True,
                               "interval_available": primary["ci95"] is not None,
                               "direction": primary["direction"], "magnitude": primary["magnitude"],
                               "strict_practical_bounds": [-EQUIVALENCE_BOUND, EQUIVALENCE_BOUND],
                               "signed_interpretation": "Positive means more signed KEEP preference under native than neutral FULL presentation; negative means less.",
                               "equivalence_scope": "grand_F only; cancellation can hide nonzero cells, main effects or interaction.",
                               "secondary_formal_test": "none; all companion intervals descriptive"},
        "input_counts": {"expected": len(expected), "present": len(seen), "valid": len(values),
                         "invalid": len(invalid), "missing": len(missing_keys),
                         "n_planned_pairs": len(pairs), "n_planned_problems": len(problem_ids),
                         "n_complete_pairs": primary["n_complete_pairs"],
                         "n_complete_problems": primary["n_complete_problems"],
                         "n_pairs_with_missing": len({key[:2] for key in missing_keys}),
                         "n_pairs_with_invalid": len({key[:2] for key in invalid}),
                         "n_problems_with_missing": len({key[0] for key in missing_keys}),
                         "n_problems_with_invalid": len({key[0] for key in invalid})},
        "coverage": coverage,
        "cell_issues": issues,
    }
