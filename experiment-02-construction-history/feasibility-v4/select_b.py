"""Pure, sanitized full-pool feasibility selection; never reads code or hidden cases."""

from collections import Counter
from collections.abc import Iterable
import re

from exp02.common import hashed_seed


N_ORIGINAL = 30
N_ELIGIBLE = 11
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
    "attempted", "parseable", "unparseable", "graded_unique", "duplicates", "incumbent_copies",
    "selected",
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _integer(value, label, maximum=None):
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {label}")


def _digest(value):
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("Invalid normalized code SHA256")


def _empty_counts():
    return dict.fromkeys(_COUNT_FIELDS, 0)


def _validate(a_by_id, rows):
    if not isinstance(a_by_id, dict) or len(a_by_id) != N_ELIGIBLE:
        raise ValueError("Expected all 11 strict-partial incumbents in eligible order")
    for pid, incumbent in a_by_id.items():
        if not isinstance(pid, str) or not pid:
            raise ValueError("Invalid problem ID")
        if not isinstance(incumbent, dict) or incumbent.keys() != _A_FIELDS:
            raise ValueError("Invalid incumbent schema")
        _integer(incumbent["n_hidden"], "incumbent hidden count")
        _integer(incumbent["n_pass"], "incumbent pass count", incumbent["n_hidden"])
        if not 0 < incumbent["n_pass"] < incumbent["n_hidden"]:
            raise ValueError("Incumbent is not a strict partial")
        _digest(incumbent["code_sha256"])
    if not isinstance(rows, list) or len(rows) != N_ELIGIBLE * N_STARTS:
        raise ValueError("Expected the complete ordered 330-row B pool")

    pools = {pid: [] for pid in a_by_id}
    per_problem = {pid: _empty_counts() for pid in a_by_id}
    per_source = {source: _empty_counts() for source in SOURCES}
    for problem_index, (pid, incumbent) in enumerate(a_by_id.items()):
        seen = {}
        for index in range(N_STARTS):
            row = rows[problem_index * N_STARTS + index]
            if not isinstance(row, dict) or row.keys() != _ROW_FIELDS:
                raise ValueError("Invalid sanitized B row schema")
            _integer(row["sample_index"], "sample index", N_STARTS - 1)
            source = SOURCES[index // 15]
            if (row["problem_id"] != pid or row["sample_index"] != index
                    or row["b_id"] != f"s{index:02d}" or row["source_model"] != source):
                raise ValueError("B rows must have exact eligible/sample order, IDs and source blocks")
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
                    raise ValueError("Unparseable attempts cannot have identity or grade values")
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
                    raise ValueError("Incumbent copies must inherit A's grade and remain excluded")
                for counts in counters:
                    counts["incumbent_copies"] += 1
                continue

            first = seen.get(row["code_sha256"])
            _integer(row["canonical_sample_index"], "canonical sample index", N_STARTS - 1)
            if first is not None:
                if (status != "duplicate" or row["canonical_sample_index"] != first["sample_index"]
                        or row["n_pass"] != first["n_pass"] or row["status_counts"] is not None):
                    raise ValueError("Duplicates must inherit the earliest non-A sample's grade")
                for counts in counters:
                    counts["duplicates"] += 1
                continue

            if status != "graded" or row["canonical_sample_index"] != index:
                raise ValueError("The earliest non-A identity must be graded at its own sample index")
            grade_counts = row["status_counts"]
            if not isinstance(grade_counts, dict) or grade_counts.keys() != _GRADE_FIELDS:
                raise ValueError("Only graded unique samples carry pass/fail/timeout/error counts")
            for value in grade_counts.values():
                _integer(value, "grade status count", row["n_hidden"])
            if (sum(grade_counts.values()) != row["n_hidden"]
                    or grade_counts["pass"] != row["n_pass"]):
                raise ValueError("Grade status counts disagree with the true pass/hidden counts")
            seen[row["code_sha256"]] = row
            pools[pid].append(row)
            for counts in counters:
                counts["graded_unique"] += 1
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


def _coverage(groups: Iterable[Iterable[int]], unit: str):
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
        unit: {
            "near_boundary": _fraction(near_units, n_units),
            "close_positive": _fraction(close_units, n_units),
        },
        "problems": {
            "near_boundary": _fraction(near_problems, n_problems),
            "close_positive": _fraction(close_problems, n_problems),
        },
    }


def summarize(a_by_id, rows) -> dict:
    """Validate all 330 sanitized records and report the frozen two-pass selection.

    Hashes must identify normalized code. The first non-incumbent occurrence of each
    hash is its only usable candidate, with that occurrence's source retained. All
    output contains aggregate grades/identities only; no code or per-case outcomes.
    """
    pools, counts_by_problem, per_source = _validate(a_by_id, rows)
    bracketed_ids = []
    selected_pairs = []
    selected_by_problem = {}
    per_problem = []
    per_target = {
        target: {"target": target, "exact": 0, "fallback": 0, "missing": 0}
        for target in TARGET_PRIORITY
    }
    margins_by_target = {target: [] for target in TARGET_PRIORITY}
    for pid, incumbent in a_by_id.items():
        pool = pools[pid]
        incumbent_passes = incumbent["n_pass"]
        margins = [row["n_pass"] - incumbent_passes for row in pool]
        n_below = sum(margin < 0 for margin in margins)
        n_above = sum(margin > 0 for margin in margins)
        bracketed = n_below > 0 and n_above > 0
        if bracketed:
            bracketed_ids.append(pid)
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
        counts_by_problem[pid]["selected"] = len(pairs)
        exclusion_reason = None
        if not bracketed:
            exclusion_reason = ("missing_both_signs" if not n_below and not n_above
                                else "missing_above" if not n_above else "missing_below")
        per_problem.append({
            "problem_id": pid, "n_pass_a": incumbent_passes, "n_hidden": incumbent["n_hidden"],
            **counts_by_problem[pid], "n_below": n_below, "n_equal": len(pool) - n_below - n_above,
            "n_above": n_above, "bracketed": bracketed, "exclusion_reason": exclusion_reason,
            "pool_margin_counts": _margin_counts(margins), "targets": target_fills,
            "missing_targets": [target for target in TARGET_PRIORITY if target not in chosen],
            "realized_margins": [pair["margin"] for pair in pairs],
        })

    for target, report in per_target.items():
        report["denominator"] = len(bracketed_ids)
        report["realized_margin_counts"] = _margin_counts(margins_by_target[target])
    coverage = {
        "definitions": {"near_boundary": {"minimum_margin": -2, "maximum_margin": 2},
                        "close_positive": {"margins": [1, 2]}},
        "usable_pool": _coverage(
            ((row["n_pass"] - a_by_id[pid]["n_pass"] for row in pools[pid]) for pid in a_by_id),
            "candidates",
        ),
        "bracketed_pool": _coverage(
            ((row["n_pass"] - a_by_id[pid]["n_pass"] for row in pools[pid]) for pid in bracketed_ids),
            "candidates",
        ),
        "selected": _coverage(
            ((pair["margin"] for pair in selected_by_problem[pid]) for pid in bracketed_ids), "pairs",
        ),
    }
    n_close = coverage["selected"]["problems"]["close_positive"]["numerator"]
    return {
        "stage_counts": {
            "original_problems": N_ORIGINAL, "strict_partial_problems": N_ELIGIBLE,
            "expected_b_attempts": N_ELIGIBLE * N_STARTS,
            **{field: sum(counts[field] for counts in per_source.values()) for field in _COUNT_FIELDS},
            "bracketed_problems": len(bracketed_ids),
            "selected_problems": sum(bool(pairs) for pairs in selected_by_problem.values()),
        },
        "stage_yields": {
            "strict_partial": _fraction(N_ELIGIBLE, N_ORIGINAL),
            "bracketed_of_strict_partial": _fraction(len(bracketed_ids), N_ELIGIBLE),
            "bracketed_of_original": _fraction(len(bracketed_ids), N_ORIGINAL),
        },
        "selected_pairs": selected_pairs,
        "bracketed_problem_ids": bracketed_ids,
        "gate": {"passed": len(bracketed_ids) >= 6 and n_close >= 4,
                 "n_bracketed": len(bracketed_ids), "n_close_positive_problems": n_close},
        "per_problem": per_problem,
        "per_source": per_source,
        "per_target": list(per_target.values()),
        "coverage": coverage,
        "downstream_scores": "unmeasured",
        "downstream_authorized": False,
    }
