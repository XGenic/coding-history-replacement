"""Pure prospective calibration gates for a direction-blind projection.

Trust boundary: the caller must first authenticate future returned records against
an independently frozen plan, establish one independent draw per cell (no retry or
selection), and apply the frozen parser to generated completion text only. This
module cannot authenticate raw returns, verify parser decisions, or discover
retries omitted upstream. It accepts only identities and direction-blind status;
raw completions, free-choice labels/preferences, provenance, and attempt fields
are deliberately not accepted. Visible duplicates and retry fields are rejected.

Missing records make the projection incomplete, not scientifically unanswered.
Only a complete projection is tested against the simultaneous calibration gates.
A pass describes these checks alone: it is neither scientific inference nor
permission or automatic authorization to run anything. No I/O or runner lives here.
"""
from __future__ import annotations


IDENTITY_FIELDS = (
    "problem_id", "b_id", "kind", "condition", "order", "label_layout",
)
CONDITIONS = ("native_full", "neutral_full")
HISTORIES = (
    ("2849", "s07"),
    ("3196", "s20"),
    ("3243", "s11"),
    ("3261", "s16"),
    ("3298", "s28"),
    ("3327", "s09"),
    ("3364", "s01"),
    ("3402", "s06"),
)
SLOTS = (
    ("cur_first", "AB"),
    ("cur_first", "BA"),
    ("alt_first", "BA"),
    ("alt_first", "AB"),
)
STRESS_PROBLEM_IDS = ("3261", "3402")
_RECORD_FIELDS = frozenset((*IDENTITY_FIELDS, "answered", "cap_hit", "instruction_correct"))
_EXPECTED_IDS = tuple(
    (problem_id, b_id, "free", condition, order, layout)
    for problem_id, b_id in HISTORIES
    for condition in CONDITIONS
    for order, layout in SLOTS
) + tuple(
    (problem_id, b_id, "directed", condition, *SLOTS[index % 4])
    for index, (problem_id, b_id) in enumerate(HISTORIES)
    for condition in CONDITIONS
)
_EXPECTED_SET = frozenset(_EXPECTED_IDS)


def expected_cells():
    """Return fresh six-field identities for all 64 free and 16 directed cells."""
    return [dict(zip(IDENTITY_FIELDS, identity)) for identity in _EXPECTED_IDS]


def directed_target(problem_id, b_id):
    """Return the planned control target, not a sampled or free-choice label."""
    if type(problem_id) is not str or type(b_id) is not str:
        raise ValueError("directed target requires string history identifiers")
    try:
        index = HISTORIES.index((problem_id, b_id))
    except ValueError:
        raise ValueError("foreign directed history") from None
    return "current" if index < 4 else "alternative"


def _validate(records):
    if not isinstance(records, (list, tuple)):
        raise ValueError("records must be a list or tuple of projection dictionaries")
    observed = {}
    for index, record in enumerate(records):
        prefix = f"record {index}"
        if type(record) is not dict or record.keys() != _RECORD_FIELDS:
            raise ValueError(f"{prefix} must contain exactly the projection fields")
        if any(type(record[field]) is not str for field in IDENTITY_FIELDS):
            raise ValueError(f"{prefix} identity fields must be strings")
        identity = tuple(record[field] for field in IDENTITY_FIELDS)
        if identity not in _EXPECTED_SET:
            raise ValueError(f"{prefix} has a foreign identity")
        if identity in observed:
            raise ValueError(f"{prefix} duplicates an identity; retries are forbidden")
        answered = record["answered"]
        cap_hit = record["cap_hit"]
        correct = record["instruction_correct"]
        if type(answered) is not bool or type(cap_hit) is not bool:
            raise ValueError(f"{prefix} answered and cap_hit must be booleans")
        if answered and cap_hit:
            raise ValueError(f"{prefix} cannot be answered and cap-hit simultaneously")
        if record["kind"] == "free" or not answered:
            if correct is not None:
                raise ValueError(f"{prefix} instruction_correct must be None")
        elif type(correct) is not bool:
            raise ValueError(f"{prefix} answered directed correctness must be boolean")
        observed[identity] = record
    return observed


def _free_counts(expected):
    return {"expected": expected, "recorded": 0, "answered": 0, "cap_hit": 0}


def _counts(observed):
    arms = {
        condition: {
            "free": _free_counts(32),
            "free_by_problem": {
                problem_id: _free_counts(4) for problem_id, _ in HISTORIES
            },
            "stress_free": _free_counts(8),
            "directed": {
                "expected": 8, "recorded": 0, "answered": 0, "cap_hit": 0,
                "correct": 0, "wrong_parseable": 0, "unanswered": 0,
            },
        }
        for condition in CONDITIONS
    }
    for identity, record in observed.items():
        problem_id, _, kind, condition, _, _ = identity
        arm = arms[condition]
        if kind == "free":
            groups = [arm["free"], arm["free_by_problem"][problem_id]]
            if problem_id in STRESS_PROBLEM_IDS:
                groups.append(arm["stress_free"])
            for group in groups:
                group["recorded"] += 1
                group["answered"] += record["answered"]
                group["cap_hit"] += record["cap_hit"]
        else:
            directed = arm["directed"]
            directed["recorded"] += 1
            directed["answered"] += record["answered"]
            directed["cap_hit"] += record["cap_hit"]
            if record["instruction_correct"] is True:
                directed["correct"] += 1
            elif record["instruction_correct"] is False:
                directed["wrong_parseable"] += 1
            else:
                directed["unanswered"] += 1
    return {
        "arms": arms,
        "free_answered_gap": abs(
            arms["native_full"]["free"]["answered"]
            - arms["neutral_full"]["free"]["answered"]
        ),
    }


def _failures(counts):
    reasons = []
    for condition in CONDITIONS:
        arm = counts["arms"][condition]
        if arm["free"]["answered"] < 30:
            reasons.append(f"{condition}:free_answered_below_30_of_32")
        if arm["free"]["cap_hit"] > 1:
            reasons.append(f"{condition}:free_cap_hit_above_1_of_32")
        for problem_id, _ in HISTORIES:
            if arm["free_by_problem"][problem_id]["answered"] < 3:
                reasons.append(f"{condition}:{problem_id}:free_answered_below_3_of_4")
        if arm["stress_free"]["answered"] < 7:
            reasons.append(f"{condition}:stress_free_answered_below_7_of_8")
        if arm["directed"]["correct"] < 7:
            reasons.append(f"{condition}:directed_correct_below_7_of_8")
        if arm["directed"]["wrong_parseable"]:
            reasons.append(f"{condition}:directed_wrong_parseable_nonzero")
    if counts["free_answered_gap"] > 1:
        reasons.append("free_answered_gap_above_1")
    return reasons


def evaluate(records):
    """Score an already-authenticated, direction-blind future projection.

    Each list/tuple member must be an exact dict with the six identity fields and
    answered (bool), cap_hit (bool), instruction_correct (None for every free row;
    bool for an answered directed row; None for an unanswered directed row).
    An answered row cannot also hit the token cap. Extra fields, foreign cells,
    duplicate cells/retries, and malformed values raise ValueError.

    Counts refer only to recorded rows. On incomplete input, failure_reasons is
    solely incomplete_projection and no threshold gates are evaluated. The result
    contains no free-choice direction, inference, or execution authorization.
    """
    observed = _validate(records)
    missing = [
        dict(zip(IDENTITY_FIELDS, identity))
        for identity in _EXPECTED_IDS if identity not in observed
    ]
    counts = _counts(observed)
    reasons = ["incomplete_projection"] if missing else _failures(counts)
    status = "incomplete" if missing else "fail" if reasons else "pass"
    return {
        "status": status,
        "passed": status == "pass",
        "expected_records": len(_EXPECTED_IDS),
        "recorded_records": len(observed),
        "missing_count": len(missing),
        "missing": missing,
        "counts": counts,
        "failure_reasons": reasons,
    }
