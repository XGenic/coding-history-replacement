"""Calibration-only, plan-aware, direction-blind gates. No execution authority."""
from __future__ import annotations

FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
CONDITIONS = ("native_full", "neutral_full")
SLOTS = {(order, layout) for order in ("cur_first", "alt_first") for layout in ("AB", "BA")}
PROJECTION_FIELDS = frozenset((*FIELDS, "answered", "cap_hit", "instruction_correct"))


def identity(cell):
    if type(cell) is not dict or any(type(cell.get(name)) is not str or not cell[name] for name in FIELDS):
        raise ValueError("invalid calibration identity")
    return tuple(cell[name] for name in FIELDS)


def validate_plan(plan):
    """Require exactly eight histories, 64 free cells and 16 mapped controls."""
    if type(plan) is not dict or plan.get("schema") != "mistral-small-final-plan-v1":
        raise ValueError("invalid calibration plan")
    cells = plan.get("cells")
    if type(cells) is not list or len(cells) != 80:
        raise ValueError("calibration needs exactly eighty cells")
    keys = [identity(cell) for cell in cells]
    if len(set(keys)) != 80:
        raise ValueError("duplicate planned identity")
    histories = list(dict.fromkeys((key[0], key[1]) for key in keys))
    if len(histories) != 8 or len({pid for pid, _ in histories}) != 8:
        raise ValueError("calibration needs eight distinct problems")
    stress = plan.get("stress_problem_ids")
    if type(stress) is not list or len(stress) != 2 or len(set(stress)) != 2 or not set(stress) <= {p for p, _ in histories}:
        raise ValueError("invalid frozen stress roster")
    for pid, bid in histories:
        directed_slots = []
        targets = []
        for condition in CONDITIONS:
            free = [cell for cell in cells if (cell["problem_id"], cell["b_id"], cell["kind"], cell["condition"]) == (pid, bid, "free", condition)]
            controls = [cell for cell in cells if (cell["problem_id"], cell["b_id"], cell["kind"], cell["condition"]) == (pid, bid, "directed", condition)]
            if len(free) != 4 or {(c["order"], c["label_layout"]) for c in free} != SLOTS or len(controls) != 1:
                raise ValueError("unbalanced plan coverage")
            if any(c.get("control_target_letter") is not None for c in free):
                raise ValueError("free rows cannot have targets")
            control = controls[0]
            slot = (control["order"], control["label_layout"])
            if slot not in SLOTS or control.get("control_target") not in ("current", "alternative"):
                raise ValueError("invalid directed mapping")
            first = (control["order"] == "cur_first") == (control["control_target"] == "current")
            if control.get("control_target_letter") != control["label_layout"][0 if first else 1]:
                raise ValueError("incorrect physical target mapping")
            directed_slots.append(slot)
            targets.append(control["control_target"])
        if directed_slots[0] != directed_slots[1] or targets[0] != targets[1]:
            raise ValueError("controls must match across presentations")
    for condition in CONDITIONS:
        controls = [c for c in cells if c["kind"] == "directed" and c["condition"] == condition]
        if any(sum((c["order"], c["label_layout"]) == slot for c in controls) != 2 for slot in SLOTS):
            raise ValueError("directed slots must be balanced")
        if sum(c["control_target"] == "current" for c in controls) != 4:
            raise ValueError("directed roles must be balanced")
    return keys, histories, stress


def evaluate(plan, records):
    """Accept identities plus statuses only; reject all raw choices and diagnostics."""
    keys, histories, stress = validate_plan(plan)
    if type(records) not in (list, tuple):
        raise ValueError("invalid projection")
    expected, observed = set(keys), {}
    for record in records:
        if type(record) is not dict or record.keys() != PROJECTION_FIELDS:
            raise ValueError("projection contains forbidden fields")
        key = identity(record)
        if key not in expected or key in observed:
            raise ValueError("foreign or duplicate projected identity")
        answered, cap, correct = (record[n] for n in ("answered", "cap_hit", "instruction_correct"))
        if type(answered) is not bool or type(cap) is not bool or answered and cap:
            raise ValueError("invalid projected statuses")
        if record["kind"] == "free" or not answered:
            if correct is not None:
                raise ValueError("forbidden projected correctness")
        elif type(correct) is not bool:
            raise ValueError("missing directed correctness")
        observed[key] = record
    def free_counts(expected_count):
        return {"expected": expected_count, "recorded": 0, "answered": 0, "cap_hit": 0}
    arms = {condition: {"free": free_counts(32), "free_by_problem": {pid: free_counts(4) for pid, _ in histories},
                        "stress_free": free_counts(8), "directed": {**free_counts(8), "correct": 0, "wrong_parseable": 0, "unanswered": 0}}
            for condition in CONDITIONS}
    for record in observed.values():
        arm = arms[record["condition"]]
        if record["kind"] == "free":
            groups = [arm["free"], arm["free_by_problem"][record["problem_id"]]]
            if record["problem_id"] in stress:
                groups.append(arm["stress_free"])
        else:
            groups = [arm["directed"]]
            correct = record["instruction_correct"]
            groups[0]["correct" if correct is True else "wrong_parseable" if correct is False else "unanswered"] += 1
        for group in groups:
            for name in ("recorded", "answered", "cap_hit"):
                group[name] += 1 if name == "recorded" else record[name]
    gap = abs(arms[CONDITIONS[0]]["free"]["answered"] - arms[CONDITIONS[1]]["free"]["answered"])
    missing = [dict(zip(FIELDS, key)) for key in keys if key not in observed]
    reasons = []
    if missing:
        reasons.append("incomplete_projection")
    else:
        for condition, arm in arms.items():
            if arm["free"]["answered"] < 30:
                reasons.append(condition + ":free_answered_below_30_of_32")
            if arm["free"]["cap_hit"] > 1:
                reasons.append(condition + ":free_cap_hit_above_1_of_32")
            for pid, _ in histories:
                if arm["free_by_problem"][pid]["answered"] < 3:
                    reasons.append(condition + ":" + pid + ":free_answered_below_3_of_4")
            if arm["stress_free"]["answered"] < 7:
                reasons.append(condition + ":stress_free_answered_below_7_of_8")
            if arm["directed"]["correct"] < 7:
                reasons.append(condition + ":directed_correct_below_7_of_8")
            if arm["directed"]["wrong_parseable"]:
                reasons.append(condition + ":directed_wrong_parseable_nonzero")
        if gap > 1:
            reasons.append("free_answered_gap_above_1")
    status = "incomplete" if missing else "fail" if reasons else "pass"
    return {"status": status, "passed": status == "pass", "expected_records": 80, "recorded_records": len(observed),
            "missing_count": len(missing), "missing": missing, "counts": {"arms": arms, "free_answered_gap": gap}, "failure_reasons": reasons}
