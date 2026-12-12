"""Isolated synthetic counts/identities only; no study files or candidate execution."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def selector():
    spec = importlib.util.spec_from_file_location(
        "synthetic_replication_b_selection", Path(__file__).with_name("selection.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _inputs(pids=("p00",)):
    incumbents = {
        pid: {"n_pass": 20, "n_hidden": 60, "code_sha256": _sha(f"A:{pid}")}
        for pid in pids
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
    row.update(code_sha256=_sha(f"B:{row['problem_id']}:{index}"), status="graded",
               canonical_sample_index=index, n_pass=n_pass,
               status_counts={"pass": n_pass, "fail": incumbent["n_hidden"] - n_pass,
                              "timeout": 0, "error": 0})
    return row


def _duplicate(rows, problem, index, canonical):
    row = rows[problem * 30 + index]
    first = rows[problem * 30 + canonical]
    row.update(code_sha256=first["code_sha256"], status="duplicate",
               canonical_sample_index=canonical, n_pass=first["n_pass"], status_counts=None)
    return row


def _copy(incumbents, rows, problem, index):
    row = rows[problem * 30 + index]
    incumbent = incumbents[row["problem_id"]]
    row.update(code_sha256=incumbent["code_sha256"], status="incumbent_copy",
               n_pass=incumbent["n_pass"], canonical_sample_index=None, status_counts=None)
    return row


def _pairs(result, pid="p00"):
    return {pair["target"]: pair for pair in result["selected_pairs"] if pair["problem_id"] == pid}


def _fraction(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator}


def _protocol_seed(pid, b_id):
    payload = f"exp02-pilot-v1|bselect|{pid}|{b_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


@pytest.mark.parametrize("extra_fallback", [False, True])
def test_global_exact_pass_reserves_later_targets_before_fallback(selector, extra_fallback):
    incumbents, rows = _inputs()
    for index, margin in enumerate((-2, 0, 2, 8)):
        _graded(incumbents, rows, 0, index, margin)
    if extra_fallback:
        _graded(incumbents, rows, 0, 4, 7)
    result = selector.summarize(incumbents, rows)
    pairs = _pairs(result)
    assert {target: pair["margin"] for target, pair in pairs.items() if target != 1} == {
        0: 0, -2: -2, 2: 2, 8: 8,
    }
    assert all(pair["match"] == "exact" for target, pair in pairs.items() if target != 1)
    if extra_fallback:
        assert list(pairs) == [0, 1, -2, 2, 8]
        assert (pairs[1]["margin"], pairs[1]["match"]) == (7, "fallback")
    else:
        assert list(pairs) == [0, -2, 2, 8]
        assert result["per_problem"][0]["missing_targets"] == [1]
    assert len({pair["sample_index"] for pair in pairs.values()}) == len(pairs)
    assert len({pair["code_sha256"] for pair in pairs.values()}) == len(pairs)


def test_ties_follow_magnitude_protocol_hash_then_retain_source_and_inputs(selector):
    incumbents, rows = _inputs()
    for index, margin in ((0, -3), (1, -1), (2, 3), (16, 3), (17, 8)):
        _graded(incumbents, rows, 0, index, margin)
    original = deepcopy((incumbents, rows))
    result = selector.summarize(incumbents, rows)
    pairs = _pairs(result)
    first = min((2, 16), key=lambda index: (_protocol_seed("p00", f"s{index:02d}"), index))
    assert pairs[-2]["margin"] == -1
    assert pairs[1]["sample_index"] == first
    assert pairs[2]["sample_index"] == ({2, 16} - {first}).pop()
    assert pairs[1]["source_model"] == ("qwen" if first < 15 else "ministral")
    assert pairs[8]["sample_index"] == 17
    assert result == selector.summarize(incumbents, rows)
    assert (incumbents, rows) == original
    assert json.loads(json.dumps(result)) == result


def test_hash_collision_uses_final_sample_index_for_exact_and_fallback(selector, monkeypatch):
    incumbents, rows = _inputs()
    for index, margin in ((0, -2), (3, 3), (18, 3), (20, 0), (21, 0)):
        _graded(incumbents, rows, 0, index, margin)
    monkeypatch.setattr(selector, "hashed_seed", lambda *parts: 7)
    pairs = _pairs(selector.summarize(incumbents, rows))
    assert pairs[0]["sample_index"] == 20
    assert pairs[1]["sample_index"] == 3
    assert pairs[2]["sample_index"] == 18


def test_sparse_remote_pool_survives_while_zero_and_one_sign_do_not_bracket(selector):
    incumbents, rows = _inputs(("remote", "equal", "above", "below", "empty"))
    for problem, samples in enumerate(((-20, 39), (0,), (0, 1), (0, -1), ())):
        for index, margin in enumerate(samples):
            _graded(incumbents, rows, problem, index, margin)
    result = selector.summarize(incumbents, rows)
    assert result["bracketed_problem_ids"] == ["remote"]
    pairs = _pairs(result, "remote")
    assert {target: pair["margin"] for target, pair in pairs.items()} == {1: 39, -2: -20}
    assert pairs[-2]["n_pass_b"] == 0
    assert all(pair["match"] == "fallback" for pair in pairs.values())
    assert 0 not in pairs
    assert result["per_problem"][0]["missing_targets"] == [0, 2, 8]
    assert [problem["exclusion_reason"] for problem in result["per_problem"]] == [
        None, "missing_both_signs", "missing_below", "missing_above", "missing_both_signs",
    ]
    assert result["coverage"]["selected"]["pairs"]["near_boundary"] == _fraction(0, 2)
    assert result["coverage"]["selected"]["problems"]["close_positive"] == _fraction(0, 1)
    assert result["stage_yields"]["bracketed_of_strict_partial"] == _fraction(1, 5)
    assert result["stage_yields"]["bracketed_of_original"] == _fraction(1, 59)
    assert result["per_problem"][0]["pool_margin_counts"] == [
        {"margin": -20, "count": 1}, {"margin": 39, "count": 1},
    ]
    assert [row["margin"] for row in result["per_problem"][0]["pool_margins"]] == [-20, 39]


def test_same_and_cross_source_duplicates_preserve_earliest_binding_and_attrition(selector):
    incumbents, rows = _inputs(("p00", "p01"))
    _graded(incumbents, rows, 0, 0, -2)
    first = _graded(incumbents, rows, 0, 2, 1)
    _duplicate(rows, 0, 3, 2)
    _duplicate(rows, 0, 15, 2)
    _copy(incumbents, rows, 0, 16)
    _copy(incumbents, rows, 0, 17)
    _graded(incumbents, rows, 0, 18, 3)
    _duplicate(rows, 0, 19, 18)
    other_problem = _graded(incumbents, rows, 1, 0, -2)
    other_problem["code_sha256"] = first["code_sha256"]
    result = selector.summarize(incumbents, rows)
    pair = _pairs(result)[1]
    assert pair == {
        "problem_id": "p00", "b_id": "s02", "sample_index": 2, "canonical_sample_index": 2,
        "incumbent_code_sha256": incumbents["p00"]["code_sha256"],
        "code_sha256": first["code_sha256"], "source_model": "qwen", "target": 1,
        "margin": 1, "n_pass_a": 20, "n_pass_b": 21, "n_hidden": 60, "match": "exact",
    }
    assert _pairs(result)[2]["source_model"] == "ministral"
    qwen, ministral = (result["per_source"][source] for source in ("qwen", "ministral"))
    assert (qwen["attempted"], qwen["parseable"], qwen["unparseable"]) == (30, 4, 26)
    assert (qwen["graded_unique"], qwen["duplicates_same_source"], qwen["duplicates_cross_source"]) == (3, 1, 0)
    assert (ministral["attempted"], ministral["parseable"], ministral["unparseable"]) == (30, 5, 25)
    assert (ministral["graded_unique"], ministral["duplicates_same_source"], ministral["duplicates_cross_source"]) == (1, 1, 1)
    assert ministral["incumbent_copies"] == 2
    assert (qwen["selected"], ministral["selected"]) == (2, 1)
    assert (qwen["bracketed_unique"], qwen["unbracketed_unique"], qwen["unselected_unique"]) == (2, 1, 1)
    assert result["stage_counts"]["graded_unique"] == 4
    assert result["stage_counts"]["duplicates"] == 3
    assert result["per_problem"][1]["pool_margins"][0]["code_sha256"] == first["code_sha256"]


def test_actual_close_positive_and_near_coverage_are_not_nominal_slots(selector):
    incumbents, rows = _inputs(("remote_positive", "real_close", "unbracketed"))
    for problem, margins in enumerate(((-2, 7), (-3, 2), (0,))):
        for index, margin in enumerate(margins):
            _graded(incumbents, rows, problem, index, margin)
    result = selector.summarize(incumbents, rows)
    assert _pairs(result, "remote_positive")[1]["margin"] == 7
    assert _pairs(result, "real_close")[2]["margin"] == 2
    assert result["coverage"]["selected"]["pairs"] == {
        "near_boundary": _fraction(2, 4), "close_positive": _fraction(1, 4),
    }
    assert result["coverage"]["selected"]["problems"] == {
        "near_boundary": _fraction(2, 2), "close_positive": _fraction(1, 2),
    }
    assert result["coverage"]["usable_pool"]["candidates"]["near_boundary"] == _fraction(3, 5)
    assert result["coverage"]["usable_pool"]["problems"]["near_boundary"] == _fraction(3, 3)
    assert result["coverage"]["bracketed_pool"]["candidates"]["near_boundary"] == _fraction(2, 4)
    by_target = {report["target"]: report for report in result["per_target"]}
    assert by_target[1] == {
        "target": 1, "exact": 0, "fallback": 1, "missing": 1, "denominator": 2,
        "realized_margin_counts": [{"margin": 7, "count": 1}],
    }
    assert result["selected_distribution"]["realized_margin_counts"] == [
        {"margin": -3, "count": 1}, {"margin": -2, "count": 1},
        {"margin": 2, "count": 1}, {"margin": 7, "count": 1},
    ]
    assert result["selected_distribution"]["nominal_target_counts"] == [
        {"target": 0, "count": 0}, {"target": 1, "count": 1}, {"target": -2, "count": 2},
        {"target": 2, "count": 1}, {"target": 8, "count": 0},
    ]


def test_eligible_mapping_order_controls_all_30_start_blocks(selector):
    incumbents, rows = _inputs(("zeta", "alpha"))
    for problem in range(2):
        _graded(incumbents, rows, problem, 14, -2)
        _graded(incumbents, rows, problem, 15, 1)
    result = selector.summarize(incumbents, rows)
    assert result["bracketed_problem_ids"] == ["zeta", "alpha"]
    assert [row["problem_id"] for row in result["per_problem"]] == ["zeta", "alpha"]
    assert [(pair["problem_id"], pair["sample_index"], pair["source_model"])
            for pair in result["selected_pairs"]] == [
        ("zeta", 15, "ministral"), ("zeta", 14, "qwen"),
        ("alpha", 15, "ministral"), ("alpha", 14, "qwen"),
    ]
    reversed_incumbents = dict(reversed(list(incumbents.items())))
    with pytest.raises(ValueError):
        selector.summarize(reversed_incumbents, rows)


@pytest.mark.parametrize("q", [0, 1, 9, 10])
def test_count_prerequisite_never_prunes_or_authorizes_scoring(selector, q):
    incumbents, rows = _inputs(tuple(f"p{index:02d}" for index in range(q)))
    for problem in range(q):
        _graded(incumbents, rows, problem, 0, -2)
        _graded(incumbents, rows, problem, 1, 7)
    result = selector.summarize(incumbents, rows)
    assert len(result["selected_pairs"]) == 2 * q
    assert result["formal_replication_count_prerequisite"] == {
        "minimum_qualified_problems": 10, "qualified_problems": q, "met": q >= 10,
        "sufficient_for_formal_claim": False,
        "interpretation": "count_prerequisite_only" if q >= 10 else "descriptive_only",
    }
    assert result["coverage"]["selected"]["problems"]["close_positive"] == _fraction(0, q)
    diagnostics = 12 if q else 0
    assert result["scoring"] == {
        "status": "unmeasured", "authorized": False, "cells_per_pair": 8,
        "scientific_cells": 16 * q, "diagnostic_forwards": diagnostics,
        "total_forwards": 16 * q + diagnostics,
    }
    assert result["downstream_scores"] == "unmeasured"
    assert result["downstream_authorized"] is False


def test_all_unparseable_zero_yield_has_true_denominators_not_fake_zero_grades(selector):
    incumbents, rows = _inputs(("p00", "p01"))
    result = selector.summarize(incumbents, rows)
    assert result["selected_pairs"] == result["bracketed_problem_ids"] == []
    assert result["stage_counts"]["attempted"] == 60
    assert result["stage_counts"]["graded_unique"] == result["stage_counts"]["parseable"] == 0
    assert result["stage_counts"]["unparseable"] == 60
    assert result["stage_yields"]["bracketed_of_strict_partial"] == _fraction(0, 2)
    assert result["stage_yields"]["bracketed_of_original"] == _fraction(0, 59)
    assert result["coverage"]["usable_pool"]["candidates"]["near_boundary"] == _fraction(0, 0)
    assert result["coverage"]["usable_pool"]["problems"]["near_boundary"] == _fraction(0, 2)
    assert result["coverage"]["selected"]["problems"]["close_positive"] == _fraction(0, 0)
    assert all(target["denominator"] == 0 for target in result["per_target"])
    assert all(row["n_pass"] is None for row in rows)
    assert result["scoring"]["total_forwards"] == 0


@pytest.mark.parametrize("path,value", [
    (("incumbents", "p00", "n_pass"), 0),
    (("incumbents", "p00", "n_pass"), 60),
    (("incumbents", "p00", "n_pass"), True),
    (("incumbents", "p00", "n_hidden"), False),
    (("incumbents", "p00", "code_sha256"), "invalid"),
    (("incumbents", "p00", "code"), "FORBIDDEN-SYNTHETIC-PAYLOAD"),
    (("rows", 0, "sample_index"), False),
    (("rows", 0, "sample_index"), 30),
    (("rows", 0, "b_id"), "s01"),
    (("rows", 0, "problem_id"), "unknown"),
    (("rows", 0, "source_model"), "ministral"),
    (("rows", 15, "source_model"), "qwen"),
    (("rows", 0, "n_hidden"), 61),
    (("rows", 1, "n_hidden"), 61),
    (("rows", 0, "n_hidden"), True),
    (("rows", 0, "code_sha256"), "G" * 64),
    (("rows", 0, "n_pass"), None),
    (("rows", 0, "n_pass"), True),
    (("rows", 0, "n_pass"), -1),
    (("rows", 0, "n_pass"), 61),
    (("rows", 0, "status"), "pending"),
    (("rows", 0, "canonical_sample_index"), True),
    (("rows", 0, "canonical_sample_index"), 1),
    (("rows", 0, "status_counts"), None),
    (("rows", 0, "status_counts", "pass"), 17),
    (("rows", 0, "status_counts", "fail"), 43),
    (("rows", 0, "status_counts", "timeout"), False),
    (("rows", 0, "status_counts", "error"), -1),
    (("rows", 0, "status_counts", "private_case"), "FORBIDDEN-SYNTHETIC-PAYLOAD"),
    (("rows", 0, "code"), "FORBIDDEN-SYNTHETIC-PAYLOAD"),
    (("rows", 1, "n_pass"), 0),
    (("rows", 1, "code_sha256"), "a" * 64),
    (("rows", 1, "canonical_sample_index"), 0),
    (("rows", 1, "status_counts"), {}),
])
def test_malformed_counts_identities_and_private_fields_are_rejected(selector, path, value):
    incumbents, rows = _inputs()
    _graded(incumbents, rows, 0, 0, -2)
    root = {"incumbents": incumbents, "rows": rows}
    target = root
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError) as error:
        selector.summarize(incumbents, rows)
    assert "FORBIDDEN-SYNTHETIC-PAYLOAD" not in str(error.value)


@pytest.mark.parametrize("change", [
    "missing_row", "extra_row", "row_order", "missing_incumbent", "invalid_incumbent_id",
    "too_many_incumbents", "rows_not_list", "row_not_mapping", "incumbents_not_mapping",
    "incumbent_not_mapping", "missing_row_field", "missing_count_field", "missing_a_field",
])
def test_incomplete_or_wrong_container_inputs_are_rejected(selector, change):
    incumbents, rows = _inputs()
    _graded(incumbents, rows, 0, 0, -2)
    if change == "missing_row":
        rows.pop()
    elif change == "extra_row":
        rows.append(dict(rows[-1]))
    elif change == "row_order":
        rows[0], rows[1] = rows[1], rows[0]
    elif change == "missing_incumbent":
        incumbents.clear()
    elif change == "invalid_incumbent_id":
        incumbents = {None: incumbents["p00"]}
    elif change == "too_many_incumbents":
        incumbents, rows = _inputs(tuple(f"p{index:02d}" for index in range(60)))
    elif change == "rows_not_list":
        rows = tuple(rows)
    elif change == "row_not_mapping":
        rows[0] = None
    elif change == "incumbents_not_mapping":
        incumbents = list(incumbents.items())
    elif change == "incumbent_not_mapping":
        incumbents["p00"] = None
    elif change == "missing_row_field":
        del rows[0]["status"]
    elif change == "missing_count_field":
        del rows[0]["status_counts"]["error"]
    elif change == "missing_a_field":
        del incumbents["p00"]["code_sha256"]
    with pytest.raises(ValueError):
        selector.summarize(incumbents, rows)


@pytest.mark.parametrize("change", [
    "first_claims_duplicate", "later_regraded", "duplicate_chain", "forward_reference",
    "duplicate_pass_mismatch", "duplicate_status_counts", "duplicate_boolean_canonical",
    "copy_graded", "copy_pass_mismatch", "copy_canonical", "copy_status_counts", "non_a_claims_copy",
])
def test_canonical_identity_cannot_be_regraded_relabelled_or_replaced(selector, change):
    incumbents, rows = _inputs()
    first = _graded(incumbents, rows, 0, 2, 1)
    _duplicate(rows, 0, 3, 2)
    duplicate = _duplicate(rows, 0, 15, 2)
    copy = _copy(incumbents, rows, 0, 16)
    if change == "first_claims_duplicate":
        first.update(status="duplicate", status_counts=None)
    elif change == "later_regraded":
        duplicate.update(status="graded", canonical_sample_index=15,
                         status_counts=dict(first["status_counts"]))
    elif change == "duplicate_chain":
        duplicate["canonical_sample_index"] = 3
    elif change == "forward_reference":
        duplicate["canonical_sample_index"] = 18
    elif change == "duplicate_pass_mismatch":
        duplicate["n_pass"] += 1
    elif change == "duplicate_status_counts":
        duplicate["status_counts"] = dict(first["status_counts"])
    elif change == "duplicate_boolean_canonical":
        duplicate["canonical_sample_index"] = True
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
        first.update(status="incumbent_copy", canonical_sample_index=None, status_counts=None)
    with pytest.raises(ValueError):
        selector.summarize(incumbents, rows)
