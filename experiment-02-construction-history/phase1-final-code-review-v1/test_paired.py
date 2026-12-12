"""Consumer-visible edge cases for the frozen paired estimator (offline CPU)."""

import copy
import json

import numpy as np
import pytest

from exp02.common import hashed_seed
import paired


DATASET_SHA256 = "53569a6c80cea57629f4ad794ef89b001a10961a53ee1344417163124d8c8321"


def _row(problem, b_id="b0", *, native_full=0, neutral_full=0,
         native_final_code=0, neutral_final_code=0, history_tokens=100):
    cells = {}
    for arm, value in (
        ("native_full", native_full),
        ("neutral_full", neutral_full),
        ("native_final_code", native_final_code),
        ("neutral_final_code", neutral_final_code),
    ):
        ordered = value if isinstance(value, tuple) else (value, value)
        cells[arm] = {
            order: {"L": float(score), "history_tokens": history_tokens}
            for order, score in zip(paired.ORDERS, ordered)
        }
    return {
        "problem_id": problem,
        "b_id": b_id,
        "source_model": "source-B",
        "stop_reason": "complete",
        "rounds": 2,
        "margin": 1,
        "n_hidden": 10,
        "cells": cells,
    }


def test_order_averaging_and_equal_problem_weighting_are_not_pair_pooling():
    panel = [
        _row("p0", "b0", native_full=(2, 10), native_final_code=1,
             neutral_full=2, neutral_final_code=1),
        _row("p0", "b1", native_full=8, native_final_code=1,
             neutral_full=2, neutral_final_code=1),
        _row("p1", "b0", native_full=(21, 1), native_final_code=1,
             neutral_full=2, neutral_final_code=1),
    ]
    before = copy.deepcopy(panel)
    result = paired.analyze(list(reversed(panel)), DATASET_SHA256)
    assert result["effects"]["native_simple"]["point"] == 8
    assert result["effects"]["neutral_simple"]["point"] == 1
    assert result["effects"]["interaction"]["point"] == 7
    assert result["effects"]["code_gap"]["point"] == 0
    assert result["descriptive"]["by_order"]["cur_first"]["effects"]["native_simple"]["point"] == 12
    assert result["descriptive"]["by_order"]["alt_first"]["effects"]["native_simple"]["point"] == 4
    source = result["descriptive"]["b_source"][0]
    assert source["n_pairs"] == 3
    assert source["n_problems"] == 2
    assert source["effects"]["native_simple"]["point"] == 8
    assert result["descriptive"]["leave_one_problem_out"]["p0"]["effects"]["native_simple"]["point"] == 10
    assert panel == before


def test_missing_one_order_invalidates_only_its_planned_contrasts():
    panel = [
        _row(f"p{i:02}", native_full=5, native_final_code=2,
             neutral_full=3, neutral_final_code=1)
        for i in range(10)
    ]
    del panel[0]["cells"]["native_full"]["cur_first"]
    result = paired.analyze(panel, DATASET_SHA256)
    for name in ("interaction", "native_simple", "full_gap"):
        effect = result["effects"][name]
        assert effect["point"] is None
        assert effect["point_reason"] == "missing_or_invalid_required_cells"
        assert effect["ci95"] is None
        assert effect["ci_reason"] == "planned_point_undefined"
        assert effect["direction"] == "undefined"
        assert effect["n_complete_pairs"] == 9
        assert effect["n_complete_problems"] == 9
        assert effect["missing_pairs"] == [{
            "problem_id": "p00", "b_id": "b0",
            "missing_cells": ["native_full/cur_first"],
        }]
    assert result["effects"]["interaction"]["magnitude"] == "undefined"
    for name, point in (("neutral_simple", 2), ("code_gap", 1)):
        effect = result["effects"][name]
        assert effect["point"] == point
        assert effect["ci95"] == [point, point]
        assert effect["direction"] == "positive"
        assert effect["n_complete_pairs"] == 10
        assert effect["n_valid"] >= 1900
    rng = np.random.default_rng(hashed_seed(paired.SEED_NAMESPACE, DATASET_SHA256))
    schedule = rng.integers(10, size=(2000, 10))
    expected_valid = sum(0 not in draw and len(set(draw)) >= 2 for draw in schedule)
    assert result["effects"]["interaction"]["n_valid"] == expected_valid
    assert result["effects"]["interaction"]["n_draws"] == 2000
    assert result["descriptive"]["by_order"]["alt_first"]["effects"]["interaction"]["n_complete_pairs"] == 10
    assert result["descriptive"]["overall_available_pairs"]["effects"]["interaction"]["n_complete_pairs"] == 9


@pytest.mark.parametrize(("interval", "magnitude", "direction"), [
    (None, "undefined", "undefined"),
    ([-0.19, 0.19], "practically equivalent for this intervention", "inconclusive"),
    ([0.01, 0.10], "practically equivalent for this intervention", "positive"),
    ([-0.10, -0.01], "practically equivalent for this intervention", "negative"),
    ([-0.20, 0.19], "magnitude inconclusive", "inconclusive"),
    ([-0.19, 0.20], "magnitude inconclusive", "inconclusive"),
    ([0.20, 0.30], "magnitude inconclusive", "positive"),
    ([-0.30, -0.20], "magnitude inconclusive", "negative"),
    ([0.200001, 0.30], "meaningfully positive", "positive"),
    ([-0.30, -0.200001], "meaningfully negative", "negative"),
    ([0, 0.10], "practically equivalent for this intervention", "inconclusive"),
    ([-0.10, 0], "practically equivalent for this intervention", "inconclusive"),
])
def test_equivalence_and_direction_have_strict_separate_boundaries(interval, magnitude, direction):
    labels = paired._interval_labels(interval)
    assert labels == {"magnitude": magnitude, "direction": direction}


def test_joint_bootstrap_preserves_pairing_and_matches_pinned_sorted_schedule():
    problem_ids = [f"p{i:02}" for i in range(10)]
    x = np.arange(10, dtype=float) - 4.5
    panel = [
        _row(problem, native_full=101 * value + 3 + value / 4,
             native_final_code=value / 4, neutral_full=100 * value + 3)
        for problem, value in zip(problem_ids, x)
    ]
    result = paired.analyze(panel, DATASET_SHA256)
    per_problem = {
        "interaction": x,
        "native_simple": 101 * x + 3,
        "neutral_simple": 100 * x + 3,
        "code_gap": x / 4,
        "full_gap": x * 1.25,
    }
    rng = np.random.default_rng(hashed_seed("bootstrap-phase1-final-code-v1", DATASET_SHA256))
    expected = {name: [] for name in paired.EFFECTS}
    for _ in range(2000):
        sampled_ids = sorted(rng.choice(problem_ids, size=10, replace=True).tolist())
        if len(set(sampled_ids)) < 2:
            continue
        indices = [problem_ids.index(problem) for problem in sampled_ids]
        for name in paired.EFFECTS:
            expected[name].append(float(per_problem[name][indices].mean()))
    for name in paired.EFFECTS:
        effect = result["effects"][name]
        assert effect["n_valid"] == len(expected[name])
        assert effect["point"] == pytest.approx(float(per_problem[name].mean()))
        assert effect["ci95"] == pytest.approx(np.percentile(expected[name], [2.5, 97.5], method="linear"))
    interaction_ci = result["effects"]["interaction"]["ci95"]
    native_ci = result["effects"]["native_simple"]["ci95"]
    assert interaction_ci[1] - interaction_ci[0] < (native_ci[1] - native_ci[0]) / 50
    assert result["design"]["bootstrap"]["sample_sort"] == "lexicographic problem_id, retaining multiplicity"
    assert paired.analyze(list(reversed(panel)), DATASET_SHA256) == result


def test_repeated_copies_of_one_cluster_never_supply_a_confidence_interval():
    panel = [_row("only", "b0", native_full=5), _row("only", "b1", native_full=7)]
    effect = paired.analyze(panel, DATASET_SHA256)["effects"]["native_simple"]
    assert effect["point"] == 6
    assert effect["n_valid"] == 0
    assert effect["n_draws"] == 2000
    assert effect["ci95"] is None
    assert effect["ci_reason"] == "fewer_than_two_distinct_original_problem_clusters"
    assert effect["direction"] == "undefined"


def test_insufficient_valid_draws_are_not_replaced_or_promoted_to_a_ci():
    panel = [_row("p0", native_full=1), _row("p1", native_full=3)]
    effect = paired.analyze(panel, DATASET_SHA256)["effects"]["interaction"]
    assert effect["point"] == 2
    assert 0 < effect["n_valid"] < 1900
    assert effect["n_draws"] == 2000
    assert effect["ci95"] is None
    assert effect["ci_reason"] == "fewer_than_1900_valid_draws"
    assert effect["magnitude"] == "undefined"


def test_history_relationships_and_direction_shares_use_equal_problem_weights():
    panel = [
        _row("p0", "b0", native_full=0, history_tokens=0),
        _row("p0", "b1", native_full=2, history_tokens=2),
        _row("p1", "b0", native_full=0, history_tokens=10),
    ]
    result = paired.analyze(panel, DATASET_SHA256)
    relationship = result["descriptive"]["history_token_relationships"]["by_arm"]["native_full"]["native_simple"]
    assert relationship["n_complete_pairs"] == 3
    assert relationship["n_contributing_problems"] == 2
    assert relationship["slope_logodds_per_unit"] == pytest.approx(-7 / 83)
    directions = result["descriptive"]["pair_point_directions"]["native_simple"]
    assert directions["pair_counts"] == {"negative": 0, "zero": 2, "positive": 1}
    assert directions["equal_problem_shares"] == {"negative": 0, "zero": 0.75, "positive": 0.25}
    del panel[0]["cells"]["native_full"]["cur_first"]["history_tokens"]
    without_length = paired.analyze(panel, DATASET_SHA256)
    assert without_length["effects"] == result["effects"]
    assert without_length["descriptive"]["history_token_relationships"]["by_arm"]["native_full"]["native_simple"]["n_complete_pairs"] == 2


def test_nonfinite_cell_remains_missing_and_result_is_strict_json():
    panel = [_row(f"p{i:02}", native_full=1) for i in range(10)]
    panel[0]["cells"]["native_full"]["alt_first"]["L"] = float("nan")
    result = paired.analyze(panel, DATASET_SHA256)
    assert result["effects"]["interaction"]["point"] is None
    assert result["effects"]["neutral_simple"]["point"] == 0
    json.dumps(result, allow_nan=False)
