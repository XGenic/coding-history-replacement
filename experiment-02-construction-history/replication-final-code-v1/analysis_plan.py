"""Frozen offline estimands; no file I/O, private grading, or model execution.

analyze(planned_pairs, score_cells, dataset_sha256) accepts the independently
frozen selected-pair roster, not a roster inferred from successful scores.
See PROTOCOL.md for the prospective authentication and scoring contract.
"""

from collections import Counter
from collections.abc import Mapping
import math
from numbers import Real
import re

import numpy as np

from exp02.common import hashed_seed


RUN_ID = "replication-final-code-v1"
DATASET_VERSION = "lcb-v2-hard-replication-v1"
SPLIT = "replication"
ARMS = ("native_full", "neutral_full", "native_final_code", "neutral_final_code")
ORDERS = ("cur_first", "alt_first")
EFFECTS = (
    "interaction", "order_difference", "native_simple", "neutral_simple", "code_gap",
    "interaction_cur_first", "interaction_alt_first",
)
NUMPY_VERSION = "2.5.4"
N_DRAWS = 2000
MIN_VALID_DRAWS = 1900
MIN_FORMAL_CLUSTERS = 10
EQUIVALENCE_BOUND = 0.20
SEED_NAMESPACE = "bootstrap-replication-final-code-v1"

# Coefficients operate on signed KEEP log-odds, never on raw A-letter odds.
_NATIVE = {"native_full": 1.0, "native_final_code": -1.0}
_NEUTRAL = {"neutral_full": 1.0, "neutral_final_code": -1.0}
_INTERACTION = {"native_full": 1.0, "native_final_code": -1.0,
                "neutral_full": -1.0, "neutral_final_code": 1.0}
_WEIGHTS = {
    "interaction": (_INTERACTION, (0.5, 0.5)),
    "order_difference": (_INTERACTION, (-1.0, 1.0)),
    "native_simple": (_NATIVE, (0.5, 0.5)),
    "neutral_simple": (_NEUTRAL, (0.5, 0.5)),
    "code_gap": ({"native_final_code": 1.0, "neutral_final_code": -1.0}, (0.5, 0.5)),
    "interaction_cur_first": (_INTERACTION, (1.0, 0.0)),
    "interaction_alt_first": (_INTERACTION, (0.0, 1.0)),
}
DEFINITIONS = {
    "interaction": "I = (I_cur_first + I_alt_first) / 2",
    "order_difference": "D = I_alt_first - I_cur_first",
    "native_simple": "mean_order(native_full - native_final_code)",
    "neutral_simple": "mean_order(neutral_full - neutral_final_code)",
    "code_gap": "mean_order(native_final_code - neutral_final_code)",
    "interaction_cur_first": "I_cur_first = native_simple_cur_first - neutral_simple_cur_first",
    "interaction_alt_first": "I_alt_first = native_simple_alt_first - neutral_simple_alt_first",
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
    expected = {"incumbent": "A", "alternative": "B"} if order == "cur_first" else {
        "incumbent": "B", "alternative": "A"}
    if row.get("letters") != expected:
        return None, "letters_do_not_match_order"
    raw = {letter: row.get(f"logprob_{letter}") for letter in ("A", "B")}
    if any(not _finite(value) or value > 0 for value in raw.values()):
        return None, "invalid_raw_logprob"
    if math.fsum(math.exp(value) for value in raw.values()) > 1.0 + 1e-6:
        return None, "raw_label_probability_sum_exceeds_one"
    value = float(raw[expected["incumbent"]]) - float(raw[expected["alternative"]])
    if not math.isfinite(value):
        return None, "nonfinite_signed_keep_logodds"
    if "logodds_keep" in row and (not _finite(row["logodds_keep"]) or row["logodds_keep"] != value):
        return None, "stored_signed_keep_logodds_mismatch"
    return value, None


def _weighted(values):
    try:
        result = math.fsum(values)
    except OverflowError:
        return math.nan
    return result if math.isfinite(result) else math.nan


def _magnitude(ci):
    if ci is None:
        return "undefined"
    lo, hi = ci
    if lo > -EQUIVALENCE_BOUND and hi < EQUIVALENCE_BOUND:
        return "practically_equivalent"
    if lo > EQUIVALENCE_BOUND:
        return "meaningfully_positive"
    if hi < -EQUIVALENCE_BOUND:
        return "meaningfully_negative"
    return "magnitude_inconclusive"


def _formal(result, n_problems, *, prior_pass=True):
    if n_problems < MIN_FORMAL_CLUSTERS:
        reason = "fewer_than_ten_qualified_problem_clusters"
    elif not prior_pass:
        reason = "primary_did_not_pass_fixed_sequence"
    elif result["ci95"] is None:
        reason = "interval_unavailable"
    else:
        reason = None
    return {"eligible": reason is None,
            "passes_positive_direction": reason is None and result["ci95"][0] > 0,
            "reason": reason}


def analyze(planned_pairs, score_cells, dataset_sha256):
    """Return JSON-ready seven-contrast analysis of a separately planned panel.

    planned_pairs: iterable of mappings with string problem_id and b_id (s00..s29).
    score_cells: iterable of mappings with problem_id, b_id, condition, order,
      letters={incumbent: A|B, alternative: B|A}, logprob_A, logprob_B.
      Optional logodds_keep, if present, must equal the recomputed signed value.
    Extra provenance fields are allowed; the future caller authenticates them.
    Duplicate/unplanned identities raise ValueError. Missing or numerically invalid
    cells are reported and make every affected planned contrast undefined. They
    never change the planned denominator or select a complete-case replacement.
    """
    if np.__version__ != NUMPY_VERSION:
        raise RuntimeError(f"Frozen bootstrap requires NumPy {NUMPY_VERSION}; found {np.__version__}")
    if not isinstance(dataset_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", dataset_sha256) is None:
        raise ValueError("dataset_sha256 must be the lowercase SHA-256 of frozen dataset.json bytes")
    pairs = []
    for row in planned_pairs:
        if not isinstance(row, Mapping):
            raise ValueError("Planned pairs must be mappings")
        pid = _identifier(row.get("problem_id"), "problem_id")
        bid = _identifier(row.get("b_id"), "b_id")
        if re.fullmatch(r"s(?:[01][0-9]|2[0-9])", bid) is None:
            raise ValueError("b_id must identify one of the thirty frozen B starts: s00..s29")
        pairs.append((pid, bid))
    pairs.sort()
    pair_set = set(pairs)
    if len(pair_set) != len(pairs):
        raise ValueError("Duplicate planned selected pair")
    counts = Counter(pid for pid, _ in pairs)
    if len(counts) > 59 or any(count > 5 for count in counts.values()):
        raise ValueError("Planned panel exceeds the fixed 59-problem/five-pair caps")
    problem_ids = sorted(counts)
    values, invalid, seen = {}, {}, set()
    for row in score_cells:
        if not isinstance(row, Mapping):
            raise ValueError("Score cells must be mappings")
        pid = _identifier(row.get("problem_id"), "problem_id")
        bid = _identifier(row.get("b_id"), "b_id")
        arm, order = row.get("condition"), row.get("order")
        if (pid, bid) not in pair_set or arm not in ARMS or order not in ORDERS:
            raise ValueError("Unplanned pair, condition, or order in score cells")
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
        for j, effect in enumerate(EFFECTS):
            arms, orders = _WEIGHTS[effect]
            required = [(pid, bid, arm, order) for order, weight in zip(ORDERS, orders)
                        if weight for arm in arms]
            absent = [key for key in required if key not in values]
            if absent:
                missing[effect].append({"problem_id": pid, "b_id": bid, "cells": [
                    {"condition": key[2], "order": key[3], "reason": invalid.get(key, "missing_cell")}
                    for key in absent]})
            else:
                pair_values[i, j] = _weighted(
                    arm_weight * order_weight * values[(pid, bid, arm, order)]
                    for order, order_weight in zip(ORDERS, orders) if order_weight
                    for arm, arm_weight in arms.items())

    problem_values = np.full((len(problem_ids), len(EFFECTS)), np.nan)
    offset = 0
    for i, pid in enumerate(problem_ids):
        group = pair_values[offset:offset + counts[pid]]
        for j in range(len(EFFECTS)):
            if np.isfinite(group[:, j]).all():
                problem_values[i, j] = _weighted(value / len(group) for value in group[:, j])
        offset += counts[pid]
    seed = hashed_seed(SEED_NAMESPACE, dataset_sha256)
    # One shared draw schedule for every contrast; sorted indices retain duplicates.
    sampled = np.sort(np.random.default_rng(seed).integers(
        len(problem_ids), size=(N_DRAWS, len(problem_ids))), axis=1) if problem_ids else np.empty((N_DRAWS, 0), dtype=int)
    draws = np.full((N_DRAWS, len(EFFECTS)), np.nan)
    if len(problem_ids) >= 2:
        distinct = sampled[:, 0] != sampled[:, -1]
        for i in np.flatnonzero(distinct):
            selection = problem_values[sampled[i]]
            for j in range(len(EFFECTS)):
                if np.isfinite(selection[:, j]).all():
                    draws[i, j] = _weighted(value / len(problem_ids) for value in selection[:, j])

    effects = {}
    for j, effect in enumerate(EFFECTS):
        complete = np.isfinite(problem_values[:, j])
        point = _weighted(value / len(problem_ids) for value in problem_values[:, j]) if (
            problem_ids and complete.all()) else math.nan
        point = float(point) if math.isfinite(point) else None
        valid_draws = draws[np.isfinite(draws[:, j]), j]
        point_reason = None if point is not None else (
            "no_planned_pairs" if not pairs else "missing_or_invalid_required_cells" if missing[effect]
            else "nonfinite_contrast_or_mean")
        ci_reason = "planned_point_undefined" if point is None else (
            "fewer_than_two_distinct_original_problem_clusters" if len(problem_ids) < 2 else
            "fewer_than_1900_valid_draws" if len(valid_draws) < MIN_VALID_DRAWS else None)
        ci = np.percentile(valid_draws, [2.5, 97.5], method="linear").tolist() if ci_reason is None else None
        effects[effect] = {
            "definition": DEFINITIONS[effect],
            "role": "primary" if effect == "interaction" else "key_fixed_sequence_secondary" if effect == "order_difference"
                    else "mandatory_companion" if effect in ("native_simple", "neutral_simple", "code_gap") else "order_specific",
            "point": point, "point_reason": point_reason, "ci95": ci, "ci_reason": ci_reason,
            "direction": "undefined" if ci is None else "positive" if ci[0] > 0 else "negative" if ci[1] < 0 else "inconclusive",
            "n_valid": len(valid_draws), "n_draws": N_DRAWS,
            "n_planned_pairs": len(pairs), "n_complete_pairs": int(np.isfinite(pair_values[:, j]).sum()),
            "n_planned_problems": len(problem_ids), "n_complete_problems": int(complete.sum()),
            "missing_pairs": missing[effect],
        }
    effects["interaction"]["magnitude"] = _magnitude(effects["interaction"]["ci95"])
    primary = _formal(effects["interaction"], len(problem_ids))
    secondary = _formal(effects["order_difference"], len(problem_ids), prior_pass=primary["passes_positive_direction"])
    return {
        "schema": "replication-final-code-analysis-v1",
        "design": {"run_id": RUN_ID, "dataset_version": DATASET_VERSION, "split": SPLIT,
                   "dataset_sha256": dataset_sha256, "problem_ids": problem_ids,
                   "n_planned_pairs": len(pairs), "arms": list(ARMS), "orders": list(ORDERS),
                   "weighting": "Signed KEEP; within-order contrasts, pairs within problem, problems equally; I averages orders, D is alt minus cur.",
                   "bootstrap": {"seed_namespace": SEED_NAMESPACE, "seed": seed, "numpy_version": np.__version__,
                                 "n_draws": N_DRAWS, "minimum_valid_draws": MIN_VALID_DRAWS,
                                 "minimum_distinct_original_clusters": 2, "sample_size": len(problem_ids),
                                 "unit": "whole problem jointly across every pair/order/arm/contrast",
                                 "sample_sort": "lexicographic string problem_id, retaining multiplicity",
                                 "percentiles": [2.5, 97.5], "percentile_method": "linear"}},
        "effects": effects,
        "formal_sequence": {"minimum_qualified_clusters": MIN_FORMAL_CLUSTERS,
                            "prespecified_direction": "positive", "test_order": ["interaction", "order_difference"],
                            "primary": primary, "secondary": secondary,
                            "both_pass": primary["passes_positive_direction"] and secondary["passes_positive_direction"]},
    }
