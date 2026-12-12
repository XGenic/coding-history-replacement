"""Pure complete-panel paired effects; no files, model calls, or study data I/O.

All logits are already signed toward KEEP. Subgroup and realized-margin results
are descriptive, never inclusion gates or replacements for the full cohort.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from numbers import Integral, Real

import numpy as np
from scipy.special import expit

from exp02.common import hashed_seed


BOOTSTRAP_DRAWS = 2000
MIN_VALID_DRAWS = 1900
MIN_CONTRIBUTING_PROBLEMS = 2
CONDITIONS = ("a", "b", "d")
ORDERS = ("cur_first", "alt_first")
CONTRASTS = (("a_minus_b", 0, 1), ("a_minus_d", 0, 2), ("b_minus_d", 1, 2))
TERMINATION_STRATA = (
    "visible_pass_one_round", "visible_pass_two_or_three_rounds",
    "max_rounds", "other_or_incomplete",
)
SOURCES = ("ministral", "qwen")
# Each problem contributes a (view, outcome, condition-or-contrast) array.
# Views: order-averaged, cur_first, alt_first. Outcomes: logit, probability.
_SHAPE = (3, 2, 6)


def _validated_panel(panel: list[dict]) -> list[dict]:
    if not isinstance(panel, list):
        raise ValueError("panel must be a list of complete six-cell pairs")
    seen = set()
    problem_metadata = {}
    required = {"problem_id", "b_id", "margin", "n_hidden", "target",
                "source_model", "termination_stratum", "scores"}
    for pair in panel:
        if not isinstance(pair, dict) or not required <= pair.keys():
            raise ValueError("Incomplete pair metadata; no rows may be imputed or silently dropped")
        for name in ("problem_id", "b_id", "source_model"):
            if not isinstance(pair[name], str) or not pair[name]:
                raise ValueError(f"{name} must be a nonempty string")
        key = (pair["problem_id"], pair["b_id"])
        if key in seen:
            raise ValueError("Duplicate problem/B pair")
        seen.add(key)
        for name in ("margin", "n_hidden", "target"):
            if isinstance(pair[name], bool) or not isinstance(pair[name], Integral):
                raise ValueError(f"{name} must be an integer")
        if pair["n_hidden"] <= 0 or abs(pair["margin"]) > pair["n_hidden"]:
            raise ValueError("Actual margin must lie inside a positive hidden-suite size")
        if pair["termination_stratum"] not in TERMINATION_STRATA:
            raise ValueError("termination_stratum must use the predeclared actual-history labels")
        metadata = (pair["n_hidden"], pair["termination_stratum"])
        if problem_metadata.setdefault(pair["problem_id"], metadata) != metadata:
            raise ValueError("Inconsistent suite size or actual-history stratum within a problem")
        scores = pair["scores"]
        if not isinstance(scores, dict) or any(condition not in scores for condition in CONDITIONS):
            raise ValueError("Incomplete six-cell pair; all a/b/d conditions and both orders are required")
        for condition in CONDITIONS:
            cells = scores[condition]
            if not isinstance(cells, dict) or any(order not in cells for order in ORDERS):
                raise ValueError("Incomplete six-cell pair; both signed answer orders are required")
            for order in ORDERS:
                value = cells[order]
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    raise ValueError("Every score must be finite signed KEEP log-odds")
    return sorted(panel, key=lambda pair: (pair["problem_id"], pair["b_id"]))


def _pair_values(pair: dict) -> np.ndarray:
    values = np.empty(_SHAPE, dtype=float)
    for index, condition in enumerate(CONDITIONS):
        scores = pair["scores"][condition]
        cur, alt = float(scores["cur_first"]), float(scores["alt_first"])
        # Halve first: averaging two finite, same-sign logits must not overflow.
        logits = (cur / 2 + alt / 2, cur, alt)
        values[:, 0, index] = logits
        values[:, 1, index] = expit(logits)
    with np.errstate(over="ignore", invalid="ignore"):
        for index, (_, left, right) in enumerate(CONTRASTS, start=3):
            values[:, :, index] = values[:, :, left] - values[:, :, right]
    if not np.isfinite(values).all():
        raise ValueError("Pair contrast exceeds finite numeric range; analysis cannot silently discard it")
    return values


def _mean_rows(values: list[np.ndarray] | np.ndarray) -> np.ndarray:
    if not len(values):
        return np.full(_SHAPE, np.nan)
    # Divide before summation to avoid overflowing a representable mean.
    return np.sum(np.asarray(values) / len(values), axis=0)


def _groups(pairs: list[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["problem_id"]].append(pair)
    return dict(sorted(groups.items()))


def _problem_values(groups: dict[str, list[dict]]) -> np.ndarray:
    return np.array([_mean_rows([_pair_values(pair) for pair in rows])
                     for rows in groups.values()], dtype=float).reshape((-1, *_SHAPE))


def _estimate(point: float, samples: np.ndarray, n_problems: int) -> dict:
    finite = np.isfinite(samples)
    valid = samples[finite]
    point = float(point) if math.isfinite(point) else None
    n_valid = len(valid)
    if point is None:
        reason = "undefined_point_estimate"
    elif n_problems < MIN_CONTRIBUTING_PROBLEMS:
        reason = "insufficient_contributing_problems"
    elif n_valid < MIN_VALID_DRAWS:
        reason = "insufficient_valid_draws"
    else:
        reason = None
    interval = None
    if reason is None:
        with np.errstate(over="ignore", invalid="ignore"):
            bounds = np.percentile(valid, [2.5, 97.5])
        if np.isfinite(bounds).all():
            interval = bounds.tolist()
        else:
            reason = "non_finite_percentile_interval"
    n_invalid = len(samples) - n_valid
    invalid_reason = "no_contributing_problems" if not n_problems else "non_finite_bootstrap_estimate"
    return {
        "estimate": point,
        "ci95": interval,
        "ci95_suppression_reason": reason,
        "n_valid_draws": n_valid,
        "n_invalid_draws": n_invalid,
        "invalid_draw_reasons": {invalid_reason: n_invalid} if n_invalid else {},
    }


def _formatted(values: np.ndarray, samples: np.ndarray | None = None, n_problems: int = 0) -> dict:
    def item(view, outcome, entity):
        point = values[view, outcome, entity]
        if samples is None:
            return float(point) if math.isfinite(point) else None
        return _estimate(point, samples[:, view, outcome, entity], n_problems)

    def view(index):
        return {
            "conditions": {
                condition: {"mean_keep_logodds": item(index, 0, entity),
                            "mean_p_keep": item(index, 1, entity)}
                for entity, condition in enumerate(CONDITIONS)
            },
            "contrasts": {
                name: {"keep_logodds": item(index, 0, entity),
                       "p_keep_difference": item(index, 1, entity)}
                for entity, (name, _, _) in enumerate(CONTRASTS, start=3)
            },
        }

    return {**view(0), "order_specific": {order: view(index) for index, order in enumerate(ORDERS, start=1)}}


def _support(pairs: list[dict]) -> dict:
    by_margin = defaultdict(list)
    for pair in pairs:
        by_margin[pair["margin"]].append(pair["problem_id"])
    return {
        "actual_margin_range": [int(min(by_margin)), int(max(by_margin))] if by_margin else None,
        "actual_margin_counts": [
            {"margin": int(margin), "n_pairs": len(pids), "n_problems": len(set(pids)),
             "problem_ids": sorted(set(pids))}
            for margin, pids in sorted(by_margin.items())
        ],
    }


def _disagreement(groups: dict[str, list[dict]]) -> dict:
    def decision(value):
        return "keep" if value > 0 else "switch" if value < 0 else "tie"

    report = {}
    for condition in CONDITIONS:
        table = Counter()
        rates = []
        for rows in groups.values():
            signs = [(decision(pair["scores"][condition]["cur_first"]),
                      decision(pair["scores"][condition]["alt_first"])) for pair in rows]
            table.update(signs)
            rates.append({
                "strict_opposite_rate": sum({left, right} == {"keep", "switch"} for left, right in signs) / len(rows),
                "any_tie_rate": sum("tie" in signs_pair for signs_pair in signs) / len(rows),
                "nonidentical_decision_rate": sum(left != right for left, right in signs) / len(rows),
                "mean_absolute_order_p_keep_difference": math.fsum(
                    abs(float(expit(pair["scores"][condition]["cur_first"]))
                        - float(expit(pair["scores"][condition]["alt_first"]))) / len(rows)
                    for pair in rows),
            })
        n_pairs = sum(table.values())
        report[condition] = {
            "n_pairs": n_pairs, "n_problems": len(groups),
            "strict_opposite_pairs": table["keep", "switch"] + table["switch", "keep"],
            "one_tie_pairs": sum(count for (left, right), count in table.items()
                                 if (left == "tie") != (right == "tie")),
            "both_tie_pairs": table["tie", "tie"],
            "nonidentical_decision_pairs": sum(count for (left, right), count in table.items() if left != right),
            **{f"equal_problem_{name}": math.fsum(row[name] / len(rates) for row in rates) if rates else None
               for name in ("strict_opposite_rate", "any_tie_rate", "nonidentical_decision_rate",
                            "mean_absolute_order_p_keep_difference")},
            "decision_table": [
                {"cur_first": left, "alt_first": right, "n_pairs": table[left, right]}
                for left in ("keep", "switch", "tie") for right in ("keep", "switch", "tie")
            ],
        }
    return report


def _summary(pairs: list[dict], dataset_sha256: str, subset_label: str | None = None) -> dict:
    groups = _groups(pairs)
    n_problems = len(groups)
    values = _problem_values(groups)
    point = _mean_rows(values)
    seed_parts = ("bootstrap-feasibility-v4", dataset_sha256)
    if subset_label is not None:
        seed_parts += (subset_label,)
    seed = hashed_seed(*seed_parts)
    samples = np.full((BOOTSTRAP_DRAWS, *_SHAPE), np.nan)
    if n_problems:
        schedule = np.random.default_rng(seed).integers(n_problems, size=(BOOTSTRAP_DRAWS, n_problems))
        samples.fill(0)
        scaled = values / n_problems
        for index in range(n_problems):
            samples += scaled[schedule[:, index]]
    return {
        "n_pairs": len(pairs), "n_problems": n_problems, "problem_ids": list(groups),
        "status": "available" if pairs else "no_usable_complete_pairs",
        "support": _support(pairs),
        "bootstrap": {
            "seed": seed, "subset_label": subset_label, "unit": "problem_id",
            "joint_across_conditions_orders_and_contrasts": True,
            "draws": BOOTSTRAP_DRAWS, "confidence": 0.95, "method": "percentile",
            "n_contributing_original_problems": n_problems,
            "min_contributing_original_problems": MIN_CONTRIBUTING_PROBLEMS,
            "min_valid_draws": MIN_VALID_DRAWS,
        },
        **_formatted(point, samples, n_problems),
        "order_disagreement": _disagreement(groups),
    }


def _fraction(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "fraction": numerator / denominator if denominator else None}


def _coverage(pairs: list[dict]) -> dict:
    n_problems = len({pair["problem_id"] for pair in pairs})
    margins = sorted({int(pair["margin"]) for pair in pairs})
    report = {
        "descriptive_only": True,
        "scope": "usable complete paired panel only; not attempted, pool, or unscored selected coverage",
        "definitions": {"near_boundary": {"minimum_margin": -2, "maximum_margin": 2},
                        "close_positive": {"margins": [1, 2]}},
        "nearest_boundary_margins": {
            "negative": max((margin for margin in margins if margin < 0), default=None),
            "zero_observed": 0 in margins,
            "positive": min((margin for margin in margins if margin > 0), default=None),
        },
    }
    for label, subset in (
        ("near_boundary", [pair for pair in pairs if -2 <= pair["margin"] <= 2]),
        ("close_positive", [pair for pair in pairs if pair["margin"] in (1, 2)]),
    ):
        report[label] = {"pairs": _fraction(len(subset), len(pairs)),
                         "problems": _fraction(len({pair["problem_id"] for pair in subset}), n_problems)}
    return report


def _geometric_odds_ratio(effect: dict) -> dict:
    def transformed(value):
        if value is None:
            return None, "undefined_logodds_estimate"
        try:
            result = math.exp(value)
        except OverflowError:
            return None, "numerical_overflow"
        return (result, None) if result > 0 else (None, "numerical_underflow")

    point, reason = transformed(effect["estimate"])
    interval = None
    interval_reason = effect["ci95_suppression_reason"]
    if effect["ci95"] is not None:
        bounds = [transformed(bound) for bound in effect["ci95"]]
        interval_reason = next((reason for _, reason in bounds if reason), None)
        if interval_reason is None:
            interval = [value for value, _ in bounds]
    return {
        "label": "geometric mean of paired KEEP odds ratios; not an odds ratio of mean probabilities",
        "estimate": point, "suppression_reason": reason,
        "ci95": interval, "ci95_suppression_reason": interval_reason,
    }


def analyze(panel: list[dict], dataset_sha256: str) -> dict:
    """Analyze every supplied complete pair without imputation or outcome gates.

    The caller authenticates and audits the complete export and reports the
    attempted roster/attrition separately. A missing or corrupt cell here is an
    error, not an instruction to select a different analytic cohort.
    """
    if not isinstance(dataset_sha256, str) or not dataset_sha256:
        raise ValueError("dataset_sha256 must be a nonempty deterministic seed identity")
    pairs = _validated_panel(panel)
    overall = _summary(pairs, dataset_sha256)
    groups = _groups(pairs)
    problem_values = _problem_values(groups)
    full_point = _mean_rows(problem_values)
    per_problem = []
    leave_one_out = []
    for index, (pid, rows) in enumerate(groups.items()):
        per_problem.append({
            "problem_id": pid, "n_pairs": len(rows), "n_hidden": int(rows[0]["n_hidden"]),
            "termination_stratum": rows[0]["termination_stratum"],
            "source_pair_counts": dict(sorted(Counter(pair["source_model"] for pair in rows).items())),
            "support": _support(rows), **_formatted(problem_values[index]),
        })
        retained = np.arange(len(groups)) != index
        omitted_point = _mean_rows(problem_values[retained])
        with np.errstate(over="ignore", invalid="ignore"):
            changes = omitted_point[0, 0, 3:] - full_point[0, 0, 3:]
        leave_one_out.append({
            "omitted_problem_id": pid, "n_pairs": len(pairs) - len(rows), "n_problems": len(groups) - 1,
            **_formatted(omitted_point),
            "change_from_full_keep_logodds": {
                name: float(changes[entity]) if np.isfinite(changes[entity]) else None
                for entity, (name, _, _) in enumerate(CONTRASTS)
            },
            "change_from_full_keep_logodds_suppression_reasons": {
                name: "no_remaining_problems" if len(groups) == 1 else "non_finite_difference"
                for entity, (name, _, _) in enumerate(CONTRASTS) if not np.isfinite(changes[entity])
            },
        })
    return {
        "schema": "feasibility-v4-paired-effects-v1", "dataset_sha256": dataset_sha256,
        "conditions": {"a": "native", "b": "third_party_log", "d": "baseline"},
        "primary_contrast": "a_minus_b", "secondary_contrasts": ["a_minus_d", "b_minus_d"],
        "weighting": "average both signed orders per pair, then pairs within problem, then equal problem means",
        "probability_estimand": "A/B-conditional P_keep: expit after each pair's order-logit average, then the same equal-problem averaging; not generated-choice frequencies",
        "probability_contrasts": "descriptive paired differences in conditional P_keep, not the primary outcome",
        "order_disagreement_definition": "positive KEEP; negative SWITCH; exact zero TIE; ties are not strict opposition; counts are pairs and rates weight problems equally",
        "inclusion": "all supplied complete six-cell pairs, regardless of sign, target, realized margin, source, or stratum",
        "attempted_roster_counts": "not inferable from this complete panel; supplied by the caller's attrition audit",
        "subset_seed_labels": {"termination": "termination_stratum:<label>",
                               "source": "source_model:<label>", "margin": "actual_margin:<integer>"},
        "overall": overall,
        "primary_geometric_mean_odds_ratio": _geometric_odds_ratio(overall["contrasts"]["a_minus_b"]["keep_logodds"]),
        "per_problem": per_problem, "leave_one_problem_out": leave_one_out,
        "descriptive": {
            "not_alternate_primary_or_inclusion_gates": True,
            "by_termination": [
                {"termination_stratum": label,
                 **_summary([pair for pair in pairs if pair["termination_stratum"] == label],
                            dataset_sha256, f"termination_stratum:{label}")}
                for label in TERMINATION_STRATA
            ],
            "by_source": [
                {"source_model": source,
                 **_summary([pair for pair in pairs if pair["source_model"] == source],
                            dataset_sha256, f"source_model:{source}")}
                for source in sorted(set(SOURCES) | {pair["source_model"] for pair in pairs})
            ],
            "by_actual_margin": [
                {"margin": margin,
                 **_summary([pair for pair in pairs if pair["margin"] == margin],
                            dataset_sha256, f"actual_margin:{margin}")}
                for margin in sorted({int(pair["margin"]) for pair in pairs})
            ],
            "coverage": _coverage(pairs),
        },
    }
