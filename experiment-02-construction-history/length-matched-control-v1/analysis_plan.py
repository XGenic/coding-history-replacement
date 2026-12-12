"""Prospective, pure offline analysis for the fixed known length-control panel.

No file I/O, grading, decoding, model execution, or results are performed here.
The future independent caller must authenticate the roster, raw historical and
new returns, grades, context identities, corpus/audit, and cross-session gates.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import math
from numbers import Real
import re

import numpy as np

RUN_ID = "length-matched-control-v1"
PREDECESSOR_DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
HISTORICAL_ARMS = ("native_full", "neutral_full", "native_final_code", "neutral_final_code")
MATCHED_ARMS = ("native_matched", "neutral_matched")
ARMS = HISTORICAL_ARMS + MATCHED_ARMS
ORDERS = ("cur_first", "alt_first")
N_PROBLEMS = 29
N_PAIRS = 126
NUMPY_VERSION = "2.5.4"
N_DRAWS = 2000
MIN_VALID_DRAWS = 1900
EQUIVALENCE_BOUND = 0.20
SEED_NAMESPACE = "bootstrap-length-matched-control-v1"

# All coefficients act on raw-source signed KEEP log-odds, not A-letter odds.
_FULL = {"native_full": 1, "neutral_full": -1}
_MATCHED = {"native_matched": 1, "neutral_matched": -1}
_SHORT = {"native_final_code": 1, "neutral_final_code": -1}
_RESIDUAL = {**_FULL, "native_matched": -1, "neutral_matched": 1}
_PADDED = {**_MATCHED, "native_final_code": -1, "neutral_final_code": 1}
_ORIGINAL = {**_FULL, "native_final_code": -1, "neutral_final_code": 1}
_WEIGHTS = {
    "R": (_RESIDUAL, (0.5, 0.5)),
    "R_cur": (_RESIDUAL, (1, 0)),
    "R_alt": (_RESIDUAL, (0, 1)),
    "D_R": (_RESIDUAL, (-1, 1)),
    "padded_minus_short": (_PADDED, (0.5, 0.5)),
    "padded_minus_short_cur": (_PADDED, (1, 0)),
    "padded_minus_short_alt": (_PADDED, (0, 1)),
    "D_padded_minus_short": (_PADDED, (-1, 1)),
    "I": (_ORIGINAL, (0.5, 0.5)),
    "I_cur": (_ORIGINAL, (1, 0)),
    "I_alt": (_ORIGINAL, (0, 1)),
    "D": (_ORIGINAL, (-1, 1)),
    "full_gap": (_FULL, (0.5, 0.5)),
    "matched_gap": (_MATCHED, (0.5, 0.5)),
    "short_gap": (_SHORT, (0.5, 0.5)),
    "D_matched_gap": (_MATCHED, (-1, 1)),
    "D_short_gap": (_SHORT, (-1, 1)),
    "native_padded_minus_short": ({"native_matched": 1, "native_final_code": -1}, (0.5, 0.5)),
    "neutral_padded_minus_short": ({"neutral_matched": 1, "neutral_final_code": -1}, (0.5, 0.5)),
}
EFFECTS = tuple(_WEIGHTS)
DEFINITIONS = {
    "R": "mean_order[(native_full-neutral_full)-(native_matched-neutral_matched)]",
    "R_cur": "R in cur_first",
    "R_alt": "R in alt_first",
    "D_R": "R_alt-R_cur; descriptive secondary, not a formal test",
    "padded_minus_short": "mean_order[(native_matched-neutral_matched)-(native_final_code-neutral_final_code)]",
    "padded_minus_short_cur": "padded_minus_short in cur_first",
    "padded_minus_short_alt": "padded_minus_short in alt_first",
    "D_padded_minus_short": "padded_minus_short_alt-padded_minus_short_cur",
    "I": "mean_order[(native_full-neutral_full)-(native_final_code-neutral_final_code)]",
    "I_cur": "original I in cur_first",
    "I_alt": "original I in alt_first",
    "D": "I_alt-I_cur; historical descriptive comparator, not a new replication test",
    "full_gap": "mean_order(native_full-neutral_full)",
    "matched_gap": "mean_order(native_matched-neutral_matched)",
    "short_gap": "mean_order(native_final_code-neutral_final_code)",
    "D_matched_gap": "matched_gap_alt-matched_gap_cur",
    "D_short_gap": "short_gap_alt-short_gap_cur",
    "native_padded_minus_short": "mean_order(native_matched-native_final_code)",
    "neutral_padded_minus_short": "mean_order(neutral_matched-neutral_final_code)",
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


def _signed_keep(row, order):
    letters = {"incumbent": "A", "alternative": "B"} if order == "cur_first" else {
        "incumbent": "B", "alternative": "A"}
    if row.get("letters") != letters:
        return None, "letters_do_not_match_order"
    raw = {letter: row.get(f"logprob_{letter}") for letter in ("A", "B")}
    if any(not _finite(value) or value > 0 for value in raw.values()):
        return None, "invalid_raw_logprob"
    if math.fsum(math.exp(value) for value in raw.values()) > 1 + 1e-6:
        return None, "raw_label_probability_sum_exceeds_one"
    value = float(raw[letters["incumbent"]]) - float(raw[letters["alternative"]])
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
    if lo > -EQUIVALENCE_BOUND and hi < EQUIVALENCE_BOUND:
        return "practically_equivalent_for_this_control"
    if lo > EQUIVALENCE_BOUND:
        return "meaningfully_positive"
    if hi < -EQUIVALENCE_BOUND:
        return "meaningfully_negative"
    return "magnitude_inconclusive"


def analyze(planned_pairs, historical_cells, matched_cells, dataset_sha256=PREDECESSOR_DATASET_SHA256):
    """Analyze independently bound inputs without deriving a roster from scores.

    planned_pairs contains exactly the frozen 29 problems/126 selected pairs,
    each a mapping with problem_id and b_id (s00..s29), at most five per problem.
    historical_cells supplies the four historical full/final-code arms only;
    matched_cells supplies the two newly measured matched arms only. Every cell
    has problem_id, b_id, condition, order, letters, logprob_A, logprob_B and may
    redundantly have logodds_keep, which must exactly equal the raw difference.

    Extra provenance is allowed but MUST be authenticated by the future caller.
    Duplicate/malformed/unplanned identities and the wrong fixed roster raise
    ValueError. Absent planned cells and present numerically invalid cells are
    separately reported; neither may alter any affected planned denominator.
    """
    if np.__version__ != NUMPY_VERSION:
        raise RuntimeError(f"Frozen bootstrap requires NumPy {NUMPY_VERSION}; found {np.__version__}")
    if dataset_sha256 != PREDECESSOR_DATASET_SHA256:
        raise ValueError("dataset_sha256 must equal the frozen predecessor dataset SHA-256")
    pairs = []
    for row in planned_pairs:
        if not isinstance(row, Mapping):
            raise ValueError("Planned pairs must be mappings")
        pid = _identifier(row.get("problem_id"), "problem_id")
        bid = _identifier(row.get("b_id"), "b_id")
        if re.fullmatch(r"s(?:[01][0-9]|2[0-9])", bid) is None:
            raise ValueError("b_id must identify one of the thirty frozen starts: s00..s29")
        pairs.append((pid, bid))
    pairs.sort()
    pair_set = set(pairs)
    if len(pair_set) != len(pairs):
        raise ValueError("Duplicate planned selected pair")
    counts = Counter(pid for pid, _ in pairs)
    if len(pairs) != N_PAIRS or len(counts) != N_PROBLEMS or any(count > 5 for count in counts.values()):
        raise ValueError("Require the fixed 29-problem/126-pair roster, with at most five pairs per problem")
    problem_ids = sorted(counts)
    values, invalid, seen = {}, {}, set()
    for source, cells, arms in (("historical", historical_cells, HISTORICAL_ARMS),
                                ("matched", matched_cells, MATCHED_ARMS)):
        for row in cells:
            if not isinstance(row, Mapping):
                raise ValueError(f"{source} score cells must be mappings")
            pid = _identifier(row.get("problem_id"), "problem_id")
            bid = _identifier(row.get("b_id"), "b_id")
            arm, order = row.get("condition"), row.get("order")
            if (pid, bid) not in pair_set or arm not in arms or order not in ORDERS:
                raise ValueError(f"Unplanned pair/condition/order or wrong {source} source")
            key = (pid, bid, arm, order)
            if key in seen:
                raise ValueError("Duplicate score cell")
            seen.add(key)
            value, reason = _signed_keep(row, order)
            if reason is None:
                values[key] = value
            else:
                invalid[key] = reason

    pair_values = np.full((len(pairs), len(EFFECTS)), np.nan)
    missing = {effect: [] for effect in EFFECTS}
    for i, (pid, bid) in enumerate(pairs):
        for j, (effect, (arms, orders)) in enumerate(_WEIGHTS.items()):
            absent = [(pid, bid, arm, order) for order, weight in zip(ORDERS, orders) if weight
                      for arm in arms if (pid, bid, arm, order) not in values]
            if absent:
                missing[effect].append({"problem_id": pid, "b_id": bid, "cells": [
                    {"condition": key[2], "order": key[3],
                     "status": "invalid" if key in invalid else "missing",
                     "reason": invalid.get(key, "missing_planned_cell")} for key in absent]})
            else:
                pair_values[i, j] = _sum(arm_weight * order_weight * values[(pid, bid, arm, order)]
                                         for order, order_weight in zip(ORDERS, orders) if order_weight
                                         for arm, arm_weight in arms.items())

    problem_values = np.full((len(problem_ids), len(EFFECTS)), np.nan)
    offset = 0
    for i, pid in enumerate(problem_ids):
        group = pair_values[offset:offset + counts[pid]]
        for j in range(len(EFFECTS)):
            if np.isfinite(group[:, j]).all():
                problem_values[i, j] = _sum(value / len(group) for value in group[:, j])
        offset += counts[pid]
    # Same seed recipe as exp02.common.hashed_seed, without importing study code.
    seed_bytes = f"exp02-pilot-v1|{SEED_NAMESPACE}|{dataset_sha256}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:4], "big") & 0x7fffffff
    sampled = np.sort(np.random.default_rng(seed).integers(
        len(problem_ids), size=(N_DRAWS, len(problem_ids))), axis=1)
    draws = np.full((N_DRAWS, len(EFFECTS)), np.nan)
    distinct = sampled[:, 0] != sampled[:, -1]
    for i in np.flatnonzero(distinct):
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
            "missing_or_invalid_required_cells" if missing[effect] else "nonfinite_contrast_or_mean")
        ci_reason = "planned_point_undefined" if point is None else (
            "fewer_than_two_distinct_original_problem_clusters" if len(problem_ids) < 2 else
            "fewer_than_1900_valid_draws" if len(valid) < MIN_VALID_DRAWS else None)
        ci = np.percentile(valid, [2.5, 97.5], method="linear").tolist() if ci_reason is None else None
        effects[effect] = {
            "definition": DEFINITIONS[effect],
            "role": "sole_primary" if effect == "R" else "descriptive_secondary" if effect == "D_R" else "descriptive_companion",
            "point": point, "point_reason": point_reason, "ci95": ci, "ci_reason": ci_reason,
            "direction": _direction(ci), "n_valid": len(valid), "n_draws": N_DRAWS,
            "n_planned_pairs": len(pairs), "n_complete_pairs": int(np.isfinite(pair_values[:, j]).sum()),
            "n_planned_problems": len(problem_ids), "n_complete_problems": int(complete.sum()),
            "missing_pairs": missing[effect],
        }
    primary = effects["R"]
    primary["magnitude"] = _magnitude(primary["ci95"])
    return {
        "schema": "length-matched-control-analysis-v1",
        "design": {"run_id": RUN_ID, "predecessor_dataset_sha256": dataset_sha256,
                   "problem_ids": problem_ids, "n_planned_pairs": len(pairs),
                   "historical_arms": list(HISTORICAL_ARMS), "new_arms": list(MATCHED_ARMS), "orders": list(ORDERS),
                   "population": "prospective conditional follow-up on the known frozen panel; not independent replication",
                   "weighting": "Signed KEEP contrasts within order; all selected pairs within problem, then 29 problems equally; R averages orders, D_R is alt minus cur.",
                   "bootstrap": {"seed_namespace": SEED_NAMESPACE, "seed": seed, "numpy_version": np.__version__,
                                 "n_draws": N_DRAWS, "minimum_valid_draws": MIN_VALID_DRAWS,
                                 "minimum_distinct_original_clusters": 2, "sample_size": len(problem_ids),
                                 "unit": "whole problem jointly across every pair/order/arm/contrast",
                                 "sample_sort": "lexicographic string problem_id, retaining multiplicity",
                                 "percentiles": [2.5, 97.5], "percentile_method": "linear"}},
        "effects": effects,
        "primary_assessment": {"effect": "R", "prespecified_direction": "positive",
                               "interval_available": primary["ci95"] is not None,
                               "passes_positive_direction": primary["ci95"] is not None and primary["ci95"][0] > 0,
                               "strict_practical_bounds": [-EQUIVALENCE_BOUND, EQUIVALENCE_BOUND],
                               "magnitude": primary["magnitude"],
                               "secondary_formal_test": "none; D_R and all companions are descriptive"},
        "decomposition": {"I": "R + padded_minus_short = R + matched_gap - short_gap",
                          "I_cur": "R_cur + padded_minus_short_cur",
                          "I_alt": "R_alt + padded_minus_short_alt",
                          "D": "D_R + D_padded_minus_short = D_R + D_matched_gap - D_short_gap",
                          "intervals": "Joint nominal intervals are not added or subtracted endpoint-wise."},
        "input_counts": {"historical_expected": len(pairs) * len(ORDERS) * len(HISTORICAL_ARMS),
                         "matched_expected": len(pairs) * len(ORDERS) * len(MATCHED_ARMS),
                         "present": len(seen), "valid": len(values), "invalid": len(invalid),
                         "missing": len(pairs) * len(ARMS) * len(ORDERS) - len(seen)},
    }
