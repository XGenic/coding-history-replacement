"""Pure, prospective analysis of the known panel's AB/BA residual factorial.

No files, score discovery, grading, model execution, or publication. The caller
must independently authenticate the roster, both parent returns, four-marker
context bijections, new return, numerical identities, and all diagnostic gates.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import math
from numbers import Real
import re

import numpy as np

RUN_ID = "letter-counterbalance-v1"
PREDECESSOR_DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
HISTORICAL_ARMS = ("native_full", "neutral_full", "native_matched", "neutral_matched")
SWAPPED_ARMS = tuple(f"{arm}_ba" for arm in HISTORICAL_ARMS)
ARMS = HISTORICAL_ARMS + SWAPPED_ARMS
ORDERS = ("cur_first", "alt_first")
LAYOUTS = ("AB", "BA")
N_PROBLEMS = 29
N_PAIRS = 126
NUMPY_VERSION = "2.5.4"
N_DRAWS = 2000
MIN_VALID_DRAWS = 1900
EQUIVALENCE_BOUND = 0.20
SEED_NAMESPACE = "bootstrap-letter-counterbalance-v1"

# R cells are keyed by physical KEEP position and KEEP letter, never sorted by
# letter. Each coefficient ultimately acts on recomputed raw signed KEEP odds.
_R_CELLS = (("AB", "cur_first"), ("AB", "alt_first"),
            ("BA", "cur_first"), ("BA", "alt_first"))
_RESIDUAL = (1, -1, -1, 1)
_R_WEIGHTS = {
    "R_first_A": (1, 0, 0, 0),
    "R_second_B": (0, 1, 0, 0),
    "R_first_B": (0, 0, 1, 0),
    "R_second_A": (0, 0, 0, 1),
    "grand_mean_R": (0.25, 0.25, 0.25, 0.25),
    "H_AB": (-1, 1, 0, 0),
    "H_BA": (0, 0, -1, 1),
    "position_main_effect": (-0.5, 0.5, -0.5, 0.5),
    "label_main_effect": (-0.5, 0.5, 0.5, -0.5),
    "position_letter_interaction": (1, 1, -1, -1),
    "position_at_A": (-1, 0, 0, 1),
    "position_at_B": (0, 1, -1, 0),
    "letter_at_first": (-1, 0, 1, 0),
    "letter_at_second": (0, 1, 0, -1),
}
_WEIGHTS = {
    effect: tuple((layout, arm, order, cell_weight * arm_weight)
                  for (layout, order), cell_weight in zip(_R_CELLS, cell_weights) if cell_weight
                  for arm, arm_weight in zip(HISTORICAL_ARMS if layout == "AB" else SWAPPED_ARMS, _RESIDUAL))
    for effect, cell_weights in _R_WEIGHTS.items()
}
EFFECTS = tuple(_WEIGHTS)
DEFINITIONS = {
    "R_first_A": "AB cur_first: (native_full-neutral_full)-(native_matched-neutral_matched)",
    "R_second_B": "AB alt_first: (native_full-neutral_full)-(native_matched-neutral_matched)",
    "R_first_B": "BA cur_first: (native_full_ba-neutral_full_ba)-(native_matched_ba-neutral_matched_ba)",
    "R_second_A": "BA alt_first: (native_full_ba-neutral_full_ba)-(native_matched_ba-neutral_matched_ba)",
    "grand_mean_R": "(R_first_A+R_second_B+R_first_B+R_second_A)/4",
    "H_AB": "R_second_B-R_first_A; historical descriptive diagonal",
    "H_BA": "R_second_A-R_first_B; sole new primary diagonal",
    "position_main_effect": "(H_AB+H_BA)/2; second minus first averaged over KEEP letters",
    "label_main_effect": "(H_AB-H_BA)/2; KEEP=B minus KEEP=A averaged over positions",
    "position_letter_interaction": "(R_second_B-R_first_B)-(R_second_A-R_first_A)",
    "position_at_A": "R_second_A-R_first_A",
    "position_at_B": "R_second_B-R_first_B",
    "letter_at_first": "R_first_B-R_first_A",
    "letter_at_second": "R_second_B-R_second_A",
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
    if row.get("label_layout") != layout:
        return None, "label_layout_does_not_match_source"
    keep = layout[0 if order == "cur_first" else 1]
    switch = layout[1 if order == "cur_first" else 0]
    letters = {"incumbent": keep, "alternative": switch}
    if row.get("letters") != letters:
        return None, "letters_do_not_match_layout_and_physical_order"
    raw = {letter: row.get(f"logprob_{letter}") for letter in ("A", "B")}
    if any(not _finite(value) or value > 0 for value in raw.values()):
        return None, "invalid_raw_logprob"
    if math.fsum(math.exp(value) for value in raw.values()) > 1 + 1e-6:
        return None, "raw_label_probability_sum_exceeds_one"
    value = float(raw[keep]) - float(raw[switch])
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
        return "practically_equivalent_difference_only"
    if lo > EQUIVALENCE_BOUND:
        return "meaningfully_positive"
    if hi < -EQUIVALENCE_BOUND:
        return "meaningfully_negative"
    return "magnitude_inconclusive"


def analyze(planned_pairs, historical_cells, swapped_cells, dataset_sha256=PREDECESSOR_DATASET_SHA256):
    """Estimate the fixed factorial without deriving its roster from outcomes.

    Require 29 problems/126 distinct planned pairs, b_id s00..s29, at most five
    pairs per problem. Historical cells supply only the four unsuffixed AB arms;
    swapped cells supply only the four _ba arms, explicitly label_layout='BA'.
    All cells require explicit layout, physical order, letters, logprob_A/B;
    optional logodds_keep must equal the recomputed raw difference exactly.

    An external binder may add AB to old rows only after authenticating their
    canonical contexts. This estimator never infers layouts, repairs mappings,
    joins by letters, or fabricates crossovers. Extra provenance is allowed but
    not authenticated here. Malformed/duplicate/unplanned identities raise;
    missing and numerically invalid cells are reported without dropping pairs.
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
    for source, cells, arms, layout in (("historical", historical_cells, HISTORICAL_ARMS, "AB"),
                                       ("swapped", swapped_cells, SWAPPED_ARMS, "BA")):
        for row in cells:
            if not isinstance(row, Mapping):
                raise ValueError(f"{source} score cells must be mappings")
            pid = _identifier(row.get("problem_id"), "problem_id")
            bid = _identifier(row.get("b_id"), "b_id")
            arm, order = row.get("condition"), row.get("order")
            if (pid, bid) not in pair_set or arm not in arms or order not in ORDERS:
                raise ValueError(f"Unplanned pair/condition/physical order or wrong {source} source")
            if row.get("label_layout") != layout:
                raise ValueError(f"{source} cells require explicit label_layout={layout}")
            key = (pid, bid, layout, arm, order)
            if key in seen:
                raise ValueError("Duplicate score cell")
            seen.add(key)
            value, reason = _signed_keep(row, order, layout)
            if reason is None:
                values[key] = value
            else:
                invalid[key] = reason

    pair_values = np.full((len(pairs), len(EFFECTS)), np.nan)
    missing = {effect: [] for effect in EFFECTS}
    for i, (pid, bid) in enumerate(pairs):
        for j, (effect, weights) in enumerate(_WEIGHTS.items()):
            absent = [(pid, bid, layout, arm, order) for layout, arm, order, _ in weights
                      if (pid, bid, layout, arm, order) not in values]
            if absent:
                missing[effect].append({"problem_id": pid, "b_id": bid, "cells": [
                    {"label_layout": key[2], "condition": key[3], "order": key[4],
                     "status": "invalid" if key in invalid else "missing",
                     "reason": invalid.get(key, "missing_planned_cell")} for key in absent]})
            else:
                pair_values[i, j] = _sum(weight * values[(pid, bid, layout, arm, order)]
                                         for layout, arm, order, weight in weights)

    problem_values = np.full((len(problem_ids), len(EFFECTS)), np.nan)
    offset = 0
    for i, pid in enumerate(problem_ids):
        group = pair_values[offset:offset + counts[pid]]
        for j in range(len(EFFECTS)):
            if np.isfinite(group[:, j]).all():
                problem_values[i, j] = _sum(value / len(group) for value in group[:, j])
        offset += counts[pid]
    # Original exp02.common.hashed_seed recipe; no study-code import or I/O.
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
            "fewer_than_1900_valid_draws" if len(valid) < MIN_VALID_DRAWS else None)
        ci = np.percentile(valid, [2.5, 97.5], method="linear").tolist() if ci_reason is None else None
        effects[effect] = {
            "definition": DEFINITIONS[effect],
            "role": "sole_primary" if effect == "H_BA" else (
                "historical_descriptive" if effect == "H_AB" else "descriptive_companion"),
            "point": point, "point_reason": point_reason, "ci95": ci, "ci_reason": ci_reason,
            "direction": _direction(ci), "n_valid": len(valid), "n_draws": N_DRAWS,
            "n_planned_pairs": len(pairs), "n_complete_pairs": int(np.isfinite(pair_values[:, j]).sum()),
            "n_planned_problems": len(problem_ids), "n_complete_problems": int(complete.sum()),
            "missing_pairs": missing[effect],
        }
    primary = effects["H_BA"]
    primary["magnitude"] = _magnitude(primary["ci95"])
    grand = effects["grand_mean_R"]
    expected_per_layout = len(pairs) * len(ORDERS) * len(HISTORICAL_ARMS)
    return {
        "schema": "letter-counterbalance-analysis-v1",
        "design": {"run_id": RUN_ID, "predecessor_dataset_sha256": dataset_sha256,
                   "problem_ids": problem_ids, "n_planned_pairs": len(pairs),
                   "historical_arms": list(HISTORICAL_ARMS), "new_arms": list(SWAPPED_ARMS),
                   "label_layouts": list(LAYOUTS), "orders": list(ORDERS),
                   "population": "known-panel conditional follow-up; not independent replication or behavior",
                   "weighting": "Signed KEEP within physical order/layout; all planned pairs within each problem, then 29 equally weighted problems.",
                   "bootstrap": {"seed_namespace": SEED_NAMESPACE, "seed": seed, "numpy_version": np.__version__,
                                 "n_draws": N_DRAWS, "minimum_valid_draws": MIN_VALID_DRAWS,
                                 "minimum_distinct_original_clusters": 2, "sample_size": len(problem_ids),
                                 "unit": "whole problem jointly across every pair/layout/order/arm/contrast",
                                 "sample_sort": "lexicographic string problem_id, retaining multiplicity",
                                 "percentiles": [2.5, 97.5], "percentile_method": "linear"}},
        "effects": effects,
        "primary_assessment": {"effect": "H_BA", "two_sided": True,
                               "interval_available": primary["ci95"] is not None,
                               "direction": primary["direction"],
                               "strict_practical_bounds": [-EQUIVALENCE_BOUND, EQUIVALENCE_BOUND],
                               "magnitude": primary["magnitude"],
                               "signed_interpretation": "Positive is net position-dominant; negative is net letter-B-dominant under the signed definitions, not an exclusive or causal explanation.",
                               "equivalence_scope": "The diagonal difference only; not absence of component effects or interaction.",
                               "secondary_formal_test": "none; all other intervals are descriptive"},
        "decomposition": {"H_AB": "position_main_effect + label_main_effect",
                          "H_BA": "position_main_effect - label_main_effect",
                          "position_main_effect": "(position_at_A+position_at_B)/2",
                          "label_main_effect": "(letter_at_first+letter_at_second)/2",
                          "position_letter_interaction": "position_at_B-position_at_A = letter_at_second-letter_at_first",
                          "intervals": "Shared-draw nominal intervals are not combined endpoint-wise.",
                          "comparability": "AB/BA layout is confounded with historical/new session and noncanonical B-before-A presentation; bridges bound hardware drift, not other generalization."},
        "input_counts": {"historical_expected": expected_per_layout, "swapped_expected": expected_per_layout,
                         "expected": 2 * expected_per_layout, "present": len(seen), "valid": len(values),
                         "invalid": len(invalid), "missing": 2 * expected_per_layout - len(seen),
                         "n_planned_pairs": len(pairs), "n_planned_problems": len(problem_ids),
                         "n_complete_pairs": grand["n_complete_pairs"],
                         "n_complete_problems": grand["n_complete_problems"]},
    }
