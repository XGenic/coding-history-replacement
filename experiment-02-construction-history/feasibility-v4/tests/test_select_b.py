"""Synthetic-only selection, identity, attrition and feasibility boundary tests."""

from copy import deepcopy
import importlib
from pathlib import Path

import pytest

from exp02.common import hashed_seed, sha256_text


V4 = Path(__file__).resolve().parents[1]


@pytest.fixture
def selector(monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    return importlib.import_module("select_b")


def _inputs():
    incumbents = {
        f"p{i:02d}": {"n_pass": 20, "n_hidden": 60, "code_sha256": sha256_text(f"A:{i}")}
        for i in range(11)
    }
    rows = [
        {"problem_id": pid, "sample_index": index, "b_id": f"s{index:02d}",
         "source_model": "qwen" if index < 15 else "ministral", "code_sha256": None,
         "status": "unparseable", "canonical_sample_index": None, "n_pass": None,
         "n_hidden": incumbent["n_hidden"], "status_counts": None}
        for pid, incumbent in incumbents.items() for index in range(30)
    ]
    return incumbents, rows


def _graded(incumbents, rows, problem, index, margin):
    row = rows[problem * 30 + index]
    incumbent = incumbents[row["problem_id"]]
    n_pass = incumbent["n_pass"] + margin
    row.update(code_sha256=sha256_text(f"B:{problem}:{index}"), status="graded",
               canonical_sample_index=index, n_pass=n_pass,
               status_counts={"pass": n_pass, "fail": incumbent["n_hidden"] - n_pass,
                              "timeout": 0, "error": 0})
    return row


def _duplicate(rows, problem, index, canonical):
    row = rows[problem * 30 + index]
    first = rows[problem * 30 + canonical]
    row.update(code_sha256=first["code_sha256"], status="duplicate",
               canonical_sample_index=canonical, n_pass=first["n_pass"])
    return row


def _copy(incumbents, rows, problem, index):
    row = rows[problem * 30 + index]
    incumbent = incumbents[row["problem_id"]]
    row.update(code_sha256=incumbent["code_sha256"], status="incumbent_copy",
               n_pass=incumbent["n_pass"])
    return row


def _brackets(n_bracketed, n_close):
    incumbents, rows = _inputs()
    for problem in range(n_bracketed):
        _graded(incumbents, rows, problem, 0, -2)
        _graded(incumbents, rows, problem, 1, 1 if problem < n_close else 8)
    return incumbents, rows


def _pairs_for(result, pid):
    return {pair["target"]: pair for pair in result["selected_pairs"] if pair["problem_id"] == pid}


def _fraction(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator}


def test_all_exact_slots_are_reserved_before_any_fallback(selector):
    incumbents, rows = _inputs()
    for index, margin in enumerate((-2, 0, 2, 8)):
        _graded(incumbents, rows, 0, index, margin)
    result = selector.summarize(incumbents, rows)
    pairs = _pairs_for(result, "p00")
    assert list(pairs) == [0, -2, 2, 8]
    assert 1 not in pairs
    assert {target: pair["margin"] for target, pair in pairs.items()} == {0: 0, -2: -2, 2: 2, 8: 8}
    assert all(pair["match"] == "exact" for pair in pairs.values())
    assert result["per_problem"][0]["missing_targets"] == [1]
    assert len({pair["code_sha256"] for pair in pairs.values()}) == len(pairs)
    assert result["gate"]["passed"] is False
    assert result["bracketed_problem_ids"] == ["p00"]
    assert result["downstream_scores"] == "unmeasured"


def test_fixed_ties_choose_smaller_magnitude_then_hash_and_retain_sample_source(selector):
    incumbents, rows = _inputs()
    for index, margin in ((0, -3), (1, -1), (2, 3), (16, 3), (17, 8)):
        _graded(incumbents, rows, 0, index, margin)
    original = deepcopy((incumbents, rows))
    result = selector.summarize(incumbents, rows)
    pairs = _pairs_for(result, "p00")
    first = min((2, 16), key=lambda index: (hashed_seed("bselect", "p00", f"s{index:02d}"), index))
    assert pairs[-2]["margin"] == -1
    assert pairs[1]["sample_index"] == first
    assert pairs[2]["sample_index"] == ({2, 16} - {first}).pop()
    assert pairs[1]["source_model"] == ("qwen" if first < 15 else "ministral")
    assert result == selector.summarize(incumbents, rows)
    assert (incumbents, rows) == original


def test_hash_collision_uses_final_sample_index_tie(selector, monkeypatch):
    incumbents, rows = _inputs()
    for index, margin in ((0, -2), (3, 3), (18, 3)):
        _graded(incumbents, rows, 0, index, margin)
    monkeypatch.setattr(selector, "hashed_seed", lambda *parts: 7)
    pairs = _pairs_for(selector.summarize(incumbents, rows), "p00")
    assert pairs[1]["sample_index"] == 3
    assert pairs[2]["sample_index"] == 18


def test_duplicates_and_incumbent_copies_do_not_inflate_candidates_or_change_source(selector):
    incumbents, rows = _inputs()
    _graded(incumbents, rows, 0, 0, -2)
    first = _graded(incumbents, rows, 0, 2, 1)
    _duplicate(rows, 0, 15, 2)
    _copy(incumbents, rows, 0, 16)
    _copy(incumbents, rows, 0, 17)
    result = selector.summarize(incumbents, rows)
    pair = _pairs_for(result, "p00")[1]
    assert pair == {"problem_id": "p00", "b_id": "s02", "sample_index": 2,
                    "code_sha256": first["code_sha256"], "source_model": "qwen", "target": 1,
                    "margin": 1, "n_pass_a": 20, "n_pass_b": 21, "n_hidden": 60, "match": "exact"}
    assert result["per_source"]["qwen"] == {
        "attempted": 165, "parseable": 2, "unparseable": 163, "graded_unique": 2,
        "duplicates": 0, "incumbent_copies": 0, "selected": 2,
    }
    assert result["per_source"]["ministral"] == {
        "attempted": 165, "parseable": 3, "unparseable": 162, "graded_unique": 0,
        "duplicates": 1, "incumbent_copies": 2, "selected": 0,
    }
    assert result["per_problem"][0]["graded_unique"] == 2
    assert result["coverage"]["usable_pool"]["candidates"]["near_boundary"] == _fraction(2, 2)


def test_absent_grades_and_zero_target_are_not_fabricated_zero_scores(selector):
    incumbents, rows = _inputs()
    _graded(incumbents, rows, 0, 0, -20)
    _graded(incumbents, rows, 0, 1, 7)
    result = selector.summarize(incumbents, rows)
    pairs = _pairs_for(result, "p00")
    assert 0 not in pairs
    assert pairs[-2]["n_pass_b"] == 0
    assert pairs[-2]["margin"] == -20
    zero_fill = next(target for target in result["per_problem"][0]["targets"] if target["target"] == 0)
    assert zero_fill == {"target": 0, "status": "missing", "b_id": None, "realized_margin": None}
    assert all(row["n_pass"] is None for row in rows[30:])
    empty = selector.summarize(*_inputs())
    assert empty["selected_pairs"] == []
    assert empty["coverage"]["usable_pool"]["candidates"]["near_boundary"] == _fraction(0, 0)
    assert empty["coverage"]["selected"]["problems"]["close_positive"] == _fraction(0, 0)
    assert empty["per_problem"][0]["exclusion_reason"] == "missing_both_signs"


def test_only_both_strict_signs_bracket_and_remote_survivors_are_retained(selector):
    incumbents, rows = _inputs()
    for problem, margins in enumerate(((-1, 0), (0, 3), (-15, 30))):
        for index, margin in enumerate(margins):
            _graded(incumbents, rows, problem, index, margin)
    result = selector.summarize(incumbents, rows)
    assert result["bracketed_problem_ids"] == ["p02"]
    assert result["per_problem"][0]["exclusion_reason"] == "missing_above"
    assert result["per_problem"][1]["exclusion_reason"] == "missing_below"
    assert _pairs_for(result, "p00") == _pairs_for(result, "p01") == {}
    assert {target: pair["margin"] for target, pair in _pairs_for(result, "p02").items()} == {1: 30, -2: -15}
    assert result["coverage"]["selected"]["pairs"]["near_boundary"] == _fraction(0, 2)
    assert result["coverage"]["selected"]["problems"]["close_positive"] == _fraction(0, 1)


def test_explicit_denominators_distinguish_usable_pool_bracketed_pool_and_selection(selector):
    incumbents, rows = _inputs()
    for problem, margins in enumerate(((-2, 0, 1, 2, 8), (-9, 9), (1,))):
        for index, margin in enumerate(margins):
            _graded(incumbents, rows, problem, index, margin)
    _duplicate(rows, 2, 15, 0)
    _copy(incumbents, rows, 0, 15)
    result = selector.summarize(incumbents, rows)
    coverage = result["coverage"]
    assert coverage["usable_pool"] == {
        "candidates": {"near_boundary": _fraction(5, 8), "close_positive": _fraction(3, 8)},
        "problems": {"near_boundary": _fraction(2, 11), "close_positive": _fraction(2, 11)},
    }
    assert coverage["bracketed_pool"] == {
        "candidates": {"near_boundary": _fraction(4, 7), "close_positive": _fraction(2, 7)},
        "problems": {"near_boundary": _fraction(1, 2), "close_positive": _fraction(1, 2)},
    }
    assert coverage["selected"] == {
        "pairs": {"near_boundary": _fraction(4, 7), "close_positive": _fraction(2, 7)},
        "problems": {"near_boundary": _fraction(1, 2), "close_positive": _fraction(1, 2)},
    }
    assert result["stage_yields"] == {
        "strict_partial": _fraction(11, 30), "bracketed_of_strict_partial": _fraction(2, 11),
        "bracketed_of_original": _fraction(2, 30),
    }
    counts = result["stage_counts"]
    assert counts["original_problems"] == 30
    assert counts["strict_partial_problems"] == 11
    assert counts["expected_b_attempts"] == counts["attempted"] == 330
    assert counts["graded_unique"] == 8
    assert counts["selected"] == 7
    assert counts["bracketed_problems"] == counts["selected_problems"] == 2
    targets = {target["target"]: target for target in result["per_target"]}
    assert targets[1] == {"target": 1, "exact": 1, "fallback": 1, "missing": 0, "denominator": 2,
                          "realized_margin_counts": [{"margin": 1, "count": 1}, {"margin": 9, "count": 1}]}
    assert (targets[8]["exact"], targets[8]["fallback"], targets[8]["missing"]) == (1, 0, 1)
    assert all(target["exact"] + target["fallback"] + target["missing"] == 2 for target in targets.values())
    assert result["per_problem"][2]["selected"] == 0
    assert result["per_problem"][2]["missing_targets"] == [0, 1, -2, 2, 8]


@pytest.mark.parametrize("n_bracketed,n_close,passed", [(5, 4, False), (6, 3, False), (6, 4, True), (11, 4, True)])
def test_global_gate_uses_both_distinct_problem_thresholds_without_pruning(selector, n_bracketed, n_close, passed):
    result = selector.summarize(*_brackets(n_bracketed, n_close))
    assert result["gate"] == {"passed": passed, "n_bracketed": n_bracketed,
                              "n_close_positive_problems": n_close}
    assert result["bracketed_problem_ids"] == [f"p{i:02d}" for i in range(n_bracketed)]
    assert {pair["problem_id"] for pair in result["selected_pairs"]} == set(result["bracketed_problem_ids"])
    assert result["downstream_scores"] == "unmeasured"
    assert result["downstream_authorized"] is False


def test_nominal_positive_slots_and_near_negative_margins_do_not_count_as_close_positive(selector):
    incumbents, rows = _brackets(6, 3)
    for problem in range(3, 6):
        _graded(incumbents, rows, problem, 2, 8)
    result = selector.summarize(incumbents, rows)
    for problem in range(3, 6):
        pairs = _pairs_for(result, f"p{problem:02d}")
        assert pairs[1]["margin"] == 8
        assert pairs[1]["match"] == "fallback"
        assert pairs[8]["margin"] == 8
        assert pairs[1]["b_id"] != pairs[8]["b_id"]
    assert result["coverage"]["selected"]["problems"]["near_boundary"] == _fraction(6, 6)
    assert result["coverage"]["selected"]["problems"]["close_positive"] == _fraction(3, 6)
    assert result["gate"] == {"passed": False, "n_bracketed": 6, "n_close_positive_problems": 3}


@pytest.mark.parametrize("change", [
    "missing_a", "a_not_partial", "a_boolean_count", "a_extra_field", "a_bad_digest", "missing_row",
    "extra_row", "row_order", "problem_order", "boolean_index", "wrong_source", "wrong_b_id",
    "extra_private_field", "unparseable_zero", "unparseable_identity", "wrong_hidden_count",
    "boolean_hidden_count", "graded_no_pass", "graded_bad_digest", "graded_bad_counts",
    "graded_pass_mismatch", "graded_boolean_count", "graded_extra_status", "graded_wrong_canonical",
    "graded_boolean_canonical", "graded_negative_pass", "graded_too_many_passes",
])
def test_incomplete_or_inconsistent_sanitized_records_are_rejected(selector, change):
    incumbents, rows = _inputs()
    grade = _graded(incumbents, rows, 0, 0, -2)
    if change == "missing_a":
        incumbents.pop("p10")
    elif change == "a_not_partial":
        incumbents["p00"]["n_pass"] = 0
    elif change == "a_boolean_count":
        incumbents["p00"]["n_pass"] = True
    elif change == "a_extra_field":
        incumbents["p00"]["code"] = "forbidden"
    elif change == "a_bad_digest":
        incumbents["p00"]["code_sha256"] = "not-a-digest"
    elif change == "missing_row":
        rows.pop()
    elif change == "extra_row":
        rows.append(dict(rows[-1]))
    elif change == "row_order":
        rows[0], rows[1] = rows[1], rows[0]
    elif change == "problem_order":
        incumbents = dict(reversed(list(incumbents.items())))
    elif change == "boolean_index":
        grade["sample_index"] = False
    elif change == "wrong_source":
        grade["source_model"] = "ministral"
    elif change == "wrong_b_id":
        grade["b_id"] = "s01"
    elif change == "extra_private_field":
        grade["case_results"] = []
    elif change == "unparseable_zero":
        rows[1]["n_pass"] = 0
    elif change == "unparseable_identity":
        rows[1]["code_sha256"] = grade["code_sha256"]
    elif change == "wrong_hidden_count":
        grade["n_hidden"] = 61
    elif change == "boolean_hidden_count":
        grade["n_hidden"] = True
    elif change == "graded_no_pass":
        grade["n_pass"] = None
    elif change == "graded_bad_digest":
        grade["code_sha256"] = "G" * 64
    elif change == "graded_bad_counts":
        grade["status_counts"]["fail"] += 1
    elif change == "graded_pass_mismatch":
        grade["status_counts"]["pass"] += 1
        grade["status_counts"]["fail"] -= 1
    elif change == "graded_boolean_count":
        grade["status_counts"]["timeout"] = False
    elif change == "graded_extra_status":
        grade["status_counts"]["cases"] = []
    elif change == "graded_wrong_canonical":
        grade["canonical_sample_index"] = 1
    elif change == "graded_boolean_canonical":
        grade["canonical_sample_index"] = False
    elif change == "graded_negative_pass":
        grade["n_pass"] = -1
    elif change == "graded_too_many_passes":
        grade["n_pass"] = 61
    with pytest.raises(ValueError):
        selector.summarize(incumbents, rows)


@pytest.mark.parametrize("change", [
    "first_claims_duplicate", "later_regraded", "wrong_earliest", "duplicate_pass_mismatch",
    "duplicate_status_counts", "copy_graded", "copy_pass_mismatch", "copy_canonical",
    "copy_status_counts", "non_a_claims_copy",
])
def test_identity_collapse_cannot_regrade_relabel_or_replace_earliest_non_a(selector, change):
    incumbents, rows = _inputs()
    first = _graded(incumbents, rows, 0, 2, 1)
    duplicate = _duplicate(rows, 0, 15, 2)
    copy = _copy(incumbents, rows, 0, 16)
    if change == "first_claims_duplicate":
        first["status"] = "duplicate"
        first["status_counts"] = None
    elif change == "later_regraded":
        duplicate.update(status="graded", canonical_sample_index=15,
                         status_counts=dict(first["status_counts"]))
    elif change == "wrong_earliest":
        duplicate["canonical_sample_index"] = 1
    elif change == "duplicate_pass_mismatch":
        duplicate["n_pass"] += 1
    elif change == "duplicate_status_counts":
        duplicate["status_counts"] = dict(first["status_counts"])
    elif change == "copy_graded":
        copy.update(status="graded", canonical_sample_index=16,
                    status_counts={"pass": 20, "fail": 40, "timeout": 0, "error": 0})
    elif change == "copy_pass_mismatch":
        copy["n_pass"] += 1
    elif change == "copy_canonical":
        copy["canonical_sample_index"] = 16
    elif change == "copy_status_counts":
        copy["status_counts"] = {"pass": 20, "fail": 40, "timeout": 0, "error": 0}
    elif change == "non_a_claims_copy":
        first["status"] = "incumbent_copy"
        first["canonical_sample_index"] = None
        first["status_counts"] = None
    with pytest.raises(ValueError):
        selector.summarize(incumbents, rows)
