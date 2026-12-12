"""Pure complete-pool selection of sanitized B grades; no code or case ingestion."""

from collections import Counter
from collections.abc import Mapping
import hashlib
import re


N_ORIGINAL = 59
N_STARTS = 30
TARGET_PRIORITY = (0, 1, -2, 2, 8)
SOURCES = ("qwen", "ministral")
_ROW_FIELDS = {
    "problem_id", "sample_index", "b_id", "source_model", "code_sha256", "status",
    "canonical_sample_index", "n_pass", "n_hidden", "status_counts",
}
_A_FIELDS = {"n_pass", "n_hidden", "code_sha256"}
_GRADE_FIELDS = {"pass", "fail", "timeout", "error"}
_COUNT_FIELDS = (
    "attempted", "parseable", "unparseable", "graded_unique", "duplicates",
    "duplicates_same_source", "duplicates_cross_source", "incumbent_copies",
    "n_below", "n_equal", "n_above", "bracketed_unique", "unbracketed_unique",
    "selected", "unselected_unique",
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def hashed_seed(*parts):
    """Exact protocol/pinned exp02.common seed without ambient-package imports."""
    payload = "|".join(map(str, ("exp02-pilot-v1", *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def _integer(value, label, maximum=None):
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {label}")


def _digest(value):
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("Invalid canonical code SHA256")


def _empty_counts():
    return dict.fromkeys(_COUNT_FIELDS, 0)


def _validate(incumbents, rows):
    if not isinstance(incumbents, Mapping) or len(incumbents) > N_ORIGINAL:
        raise ValueError("Expected the ordered strict-partial incumbent mapping")
    for pid, incumbent in incumbents.items():
        if not isinstance(pid, str) or not pid:
            raise ValueError("Invalid problem ID")
        if not isinstance(incumbent, Mapping) or incumbent.keys() != _A_FIELDS:
            raise ValueError("Invalid incumbent schema")
        _digest(incumbent["code_sha256"])
        _integer(incumbent["n_hidden"], "incumbent hidden count")
        _integer(incumbent["n_pass"], "incumbent pass count", incumbent["n_hidden"])
        if not 0 < incumbent["n_pass"] < incumbent["n_hidden"]:
            raise ValueError("Incumbent is not a strict partial")
    if not isinstance(rows, list) or len(rows) != len(incumbents) * N_STARTS:
        raise ValueError("Expected all 30 ordered B starts per strict partial")

    pools = {pid: [] for pid in incumbents}
    per_problem = {pid: _empty_counts() for pid in incumbents}
    per_source = {source: _empty_counts() for source in SOURCES}
    for problem_index, (pid, incumbent) in enumerate(incumbents.items()):
        seen = {}
        for index in range(N_STARTS):
            row = rows[problem_index * N_STARTS + index]
            if not isinstance(row, Mapping) or row.keys() != _ROW_FIELDS:
                raise ValueError("Invalid sanitized B row schema")
            _integer(row["sample_index"], "sample index", N_STARTS - 1)
            source = SOURCES[index // 15]
            if (row["problem_id"] != pid or row["sample_index"] != index
                    or row["b_id"] != f"s{index:02d}" or row["source_model"] != source):
                raise ValueError("B rows must retain eligible order and fixed source/index blocks")
            _integer(row["n_hidden"], "B hidden count")
            if row["n_hidden"] != incumbent["n_hidden"]:
                raise ValueError("B hidden count differs from its incumbent")
            counters = (per_problem[pid], per_source[source])
            for counts in counters:
                counts["attempted"] += 1
            status = row["status"]
            if status == "unparseable":
                if any(row[field] is not None for field in (
                    "code_sha256", "canonical_sample_index", "n_pass", "status_counts",
                )):
                    raise ValueError("Unparseable starts cannot carry code identity or grades")
                for counts in counters:
                    counts["unparseable"] += 1
                continue

            _digest(row["code_sha256"])
            _integer(row["n_pass"], "B pass count", row["n_hidden"])
            for counts in counters:
                counts["parseable"] += 1
            if row["code_sha256"] == incumbent["code_sha256"]:
                if (status != "incumbent_copy" or row["canonical_sample_index"] is not None
                        or row["n_pass"] != incumbent["n_pass"] or row["status_counts"] is not None):
                    raise ValueError("Canonical A copies must inherit A's grade and remain excluded")
                for counts in counters:
                    counts["incumbent_copies"] += 1
                continue

            first = seen.get(row["code_sha256"])
            _integer(row["canonical_sample_index"], "canonical sample index", N_STARTS - 1)
            if first is not None:
                if (status != "duplicate" or row["canonical_sample_index"] != first["sample_index"]
                        or row["n_pass"] != first["n_pass"] or row["status_counts"] is not None):
                    raise ValueError("Duplicates must inherit the earliest non-A start's grade")
                duplicate_kind = ("duplicates_same_source" if source == first["source_model"]
                                  else "duplicates_cross_source")
                for counts in counters:
                    counts["duplicates"] += 1
                    counts[duplicate_kind] += 1
                continue

            if status != "graded" or row["canonical_sample_index"] != index:
                raise ValueError("The first non-A identity must be graded at its own index")
            grade_counts = row["status_counts"]
            if not isinstance(grade_counts, Mapping) or grade_counts.keys() != _GRADE_FIELDS:
                raise ValueError("Only unique graded starts carry pass/fail/timeout/error counts")
            for value in grade_counts.values():
                _integer(value, "grade status count", row["n_hidden"])
            if (sum(grade_counts.values()) != row["n_hidden"]
                    or grade_counts["pass"] != row["n_pass"]):
                raise ValueError("Grade status counts disagree with pass/hidden counts")
            seen[row["code_sha256"]] = row
            pools[pid].append(row)
            sign = ("n_below" if row["n_pass"] < incumbent["n_pass"] else
                    "n_above" if row["n_pass"] > incumbent["n_pass"] else "n_equal")
            for counts in counters:
                counts["graded_unique"] += 1
                counts[sign] += 1
    return pools, per_problem, per_source


def _choose(pid, incumbent_passes, pool):
    chosen = {}
    used = set()
    for exact in (True, False):
        for target in TARGET_PRIORITY:
            if target in chosen or (not exact and target == 0):
                continue

            def eligible(row):
                if row["sample_index"] in used:
                    return False
                margin = row["n_pass"] - incumbent_passes
                return margin == target if exact else margin * target > 0

            def tie(row):
                margin = row["n_pass"] - incumbent_passes
                return (abs(margin - target), abs(margin),
                        hashed_seed("bselect", pid, row["b_id"]), row["sample_index"])

            row = min((row for row in pool if eligible(row)), key=tie, default=None)
            if row is not None:
                chosen[target] = (row, "exact" if exact else "fallback")
                used.add(row["sample_index"])
    return chosen


def _fraction(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator}


def _margin_counts(margins):
    return [{"margin": margin, "count": count} for margin, count in sorted(Counter(margins).items())]


def _target_counts(pairs):
    counts = Counter(pair["target"] for pair in pairs)
    return [{"target": target, "count": counts[target]} for target in TARGET_PRIORITY]


def _coverage(groups, unit):
    n_units = n_problems = near_units = close_units = near_problems = close_problems = 0
    for margins in groups:
        n_problems += 1
        has_near = has_close = False
        for margin in margins:
            n_units += 1
            near = -2 <= margin <= 2
            close = margin in (1, 2)
            near_units += near
            close_units += close
            has_near |= near
            has_close |= close
        near_problems += has_near
        close_problems += has_close
    return {
        unit: {"near_boundary": _fraction(near_units, n_units),
               "close_positive": _fraction(close_units, n_units)},
        "problems": {"near_boundary": _fraction(near_problems, n_problems),
                     "close_positive": _fraction(close_problems, n_problems)},
    }


def summarize(incumbents, rows) -> dict:
    """Validate the complete sanitized pool, then freeze the protocol's selection.

    The incumbent mapping's insertion order is the frozen eligible order. P may
    vary for synthetic callers; the production runner authenticates all 35 of the
    original 59. Hashes identify canonical code, never code bytes. No input is
    modified and no scoring, execution, I/O or inferential effect is performed.
    """
    pools, counts_by_problem, per_source = _validate(incumbents, rows)
    bracketed_ids = []
    selected_pairs = []
    selected_by_problem = {}
    per_problem = []
    per_target = {
        target: {"target": target, "exact": 0, "fallback": 0, "missing": 0}
        for target in TARGET_PRIORITY
    }
    margins_by_target = {target: [] for target in TARGET_PRIORITY}
    for pid, incumbent in incumbents.items():
        pool = pools[pid]
        counts = counts_by_problem[pid]
        incumbent_passes = incumbent["n_pass"]
        margins = [row["n_pass"] - incumbent_passes for row in pool]
        bracketed = counts["n_below"] > 0 and counts["n_above"] > 0
        if bracketed:
            bracketed_ids.append(pid)
        bracket_kind = "bracketed_unique" if bracketed else "unbracketed_unique"
        counts[bracket_kind] = len(pool)
        for row in pool:
            per_source[row["source_model"]][bracket_kind] += 1
        chosen = _choose(pid, incumbent_passes, pool) if bracketed else {}
        pairs = []
        target_fills = []
        for target in TARGET_PRIORITY:
            entry = chosen.get(target)
            if entry is None:
                target_fills.append({"target": target, "status": "missing", "b_id": None,
                                     "realized_margin": None})
                if bracketed:
                    per_target[target]["missing"] += 1
                continue
            row, match = entry
            margin = row["n_pass"] - incumbent_passes
            pair = {
                "problem_id": pid, "b_id": row["b_id"], "sample_index": row["sample_index"],
                "canonical_sample_index": row["canonical_sample_index"],
                "incumbent_code_sha256": incumbent["code_sha256"],
                "code_sha256": row["code_sha256"], "source_model": row["source_model"],
                "target": target, "margin": margin, "n_pass_a": incumbent_passes,
                "n_pass_b": row["n_pass"], "n_hidden": incumbent["n_hidden"], "match": match,
            }
            pairs.append(pair)
            per_source[row["source_model"]]["selected"] += 1
            per_target[target][match] += 1
            margins_by_target[target].append(margin)
            target_fills.append({"target": target, "status": match, "b_id": row["b_id"],
                                 "realized_margin": margin})
        selected_pairs.extend(pairs)
        selected_by_problem[pid] = pairs
        counts["selected"] = len(pairs)
        counts["unselected_unique"] = len(pool) - len(pairs)
        exclusion_reason = None
        if not bracketed:
            exclusion_reason = ("missing_both_signs" if not counts["n_below"] and not counts["n_above"]
                                else "missing_above" if not counts["n_above"] else "missing_below")
        per_problem.append({
            "problem_id": pid, "incumbent_code_sha256": incumbent["code_sha256"],
            "n_pass_a": incumbent_passes, "n_hidden": incumbent["n_hidden"], **counts,
            "bracketed": bracketed, "exclusion_reason": exclusion_reason,
            "pool_margin_counts": _margin_counts(margins),
            "pool_margins": [
                {"b_id": row["b_id"], "sample_index": row["sample_index"],
                 "source_model": row["source_model"], "code_sha256": row["code_sha256"],
                 "n_pass_b": row["n_pass"], "margin": row["n_pass"] - incumbent_passes}
                for row in pool
            ],
            "targets": target_fills,
            "missing_targets": [target for target in TARGET_PRIORITY if target not in chosen],
            "realized_margins": [pair["margin"] for pair in pairs],
        })

    for target, report in per_target.items():
        report["denominator"] = len(bracketed_ids)
        report["realized_margin_counts"] = _margin_counts(margins_by_target[target])
    for source, counts in per_source.items():
        source_pairs = [pair for pair in selected_pairs if pair["source_model"] == source]
        counts["unselected_unique"] = counts["graded_unique"] - counts["selected"]
        counts["selected_problems"] = len({pair["problem_id"] for pair in source_pairs})
        counts["selected_target_counts"] = _target_counts(source_pairs)
        counts["selected_margin_counts"] = _margin_counts(pair["margin"] for pair in source_pairs)
    coverage = {
        "definitions": {"near_boundary": {"minimum_margin": -2, "maximum_margin": 2},
                        "close_positive": {"margins": [1, 2]}},
        "usable_pool": _coverage(
            ((row["n_pass"] - incumbents[pid]["n_pass"] for row in pools[pid]) for pid in incumbents),
            "candidates",
        ),
        "bracketed_pool": _coverage(
            ((row["n_pass"] - incumbents[pid]["n_pass"] for row in pools[pid]) for pid in bracketed_ids),
            "candidates",
        ),
        "selected": _coverage(
            ((pair["margin"] for pair in selected_by_problem[pid]) for pid in bracketed_ids), "pairs",
        ),
    }
    p = len(incumbents)
    q = len(bracketed_ids)
    scientific_cells = 8 * len(selected_pairs)
    diagnostics = 12 if selected_pairs else 0
    return {
        "stage_counts": {
            "original_problems": N_ORIGINAL, "strict_partial_problems": p,
            "expected_b_attempts": p * N_STARTS,
            **{field: sum(counts[field] for counts in per_source.values()) for field in _COUNT_FIELDS},
            "bracketed_problems": q,
            "selected_problems": sum(bool(pairs) for pairs in selected_by_problem.values()),
        },
        "stage_yields": {
            "strict_partial": _fraction(p, N_ORIGINAL),
            "bracketed_of_strict_partial": _fraction(q, p),
            "bracketed_of_original": _fraction(q, N_ORIGINAL),
        },
        "selected_pairs": selected_pairs,
        "bracketed_problem_ids": bracketed_ids,
        "formal_replication_count_prerequisite": {
            "minimum_qualified_problems": 10, "qualified_problems": q, "met": q >= 10,
            "sufficient_for_formal_claim": False,
            "interpretation": "count_prerequisite_only" if q >= 10 else "descriptive_only",
        },
        "per_problem": per_problem,
        "per_source": per_source,
        "per_target": list(per_target.values()),
        "selected_distribution": {
            "nominal_target_counts": _target_counts(selected_pairs),
            "realized_margin_counts": _margin_counts(pair["margin"] for pair in selected_pairs),
        },
        "coverage": coverage,
        "scoring": {
            "status": "unmeasured", "authorized": False, "cells_per_pair": 8,
            "scientific_cells": scientific_cells, "diagnostic_forwards": diagnostics,
            "total_forwards": scientific_cells + diagnostics,
        },
        "downstream_scores": "unmeasured",
        "downstream_authorized": False,
    }
