"""Synthetic, CPU-only estimator checks; no study inputs or outcome access."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from exp02.common import hashed_seed


_SPEC = importlib.util.spec_from_file_location("replication_analysis_plan", Path(__file__).with_name("analysis_plan.py"))
plan = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(plan)
DIGEST = "a" * 64


def _cell(pid, bid, arm, order, keep):
    letters = {"incumbent": "A", "alternative": "B"} if order == "cur_first" else {
        "incumbent": "B", "alternative": "A"}
    signed_a = keep if order == "cur_first" else -keep
    return {"problem_id": pid, "b_id": bid, "condition": arm, "order": order,
            "letters": letters, "logprob_A": -20 + signed_a / 2,
            "logprob_B": -20 - signed_a / 2}


def _pair(problem_id, b_id="s00", *, cur=1.0, alt=3.0, values=None):
    values = values or {"native_full": (cur, alt), "neutral_full": (0.0, 0.0),
                        "native_final_code": (0.0, 0.0), "neutral_final_code": (0.0, 0.0)}
    return [_cell(problem_id, b_id, arm, order, values[arm][i])
            for arm in plan.ARMS for i, order in enumerate(plan.ORDERS)]


def _panel(n, *, cur=1.0, alt=3.0):
    roster = [{"problem_id": f"p{i:02d}", "b_id": "s00"} for i in range(n)]
    cells = [row for pair in roster for row in _pair(**pair, cur=cur, alt=alt)]
    return roster, cells


def test_signed_keep_orders_companions_and_direct_order_difference():
    roster, _ = _panel(10)
    values = {"native_full": (4.0, 8.0), "neutral_full": (2.0, 4.0),
              "native_final_code": (1.0, 2.0), "neutral_final_code": (0.0, 1.0)}
    cells = [row for pair in roster for row in _pair(**pair, values=values)]
    result = plan.analyze(roster, cells, DIGEST)
    expected = {"interaction": 2.0, "order_difference": 2.0, "native_simple": 4.5,
                "neutral_simple": 2.5, "code_gap": 1.0,
                "interaction_cur_first": 1.0, "interaction_alt_first": 3.0}
    for effect, value in expected.items():
        assert result["effects"][effect]["point"] == pytest.approx(value)
        assert result["effects"][effect]["ci95"] == pytest.approx([value, value])
    assert result["formal_sequence"]["both_pass"]
    assert "magnitude" not in result["effects"]["order_difference"]


def test_pairs_then_equal_problem_weighting_not_equal_pair_weighting():
    roster, cells = _panel(10, cur=1.0, alt=1.0)
    roster.append({"problem_id": "p00", "b_id": "s01"})
    cells.extend(_pair("p00", "s01", cur=9.0, alt=9.0))
    result = plan.analyze(roster, cells, DIGEST)
    assert result["effects"]["interaction"]["point"] == pytest.approx(1.4)
    assert result["effects"]["interaction"]["point"] != pytest.approx(19 / 11)


def test_missing_entire_planned_pair_cannot_disappear_from_denominator():
    roster, cells = _panel(10)
    roster.append({"problem_id": "p00", "b_id": "s01"})
    result = plan.analyze(roster, cells, DIGEST)
    effect = result["effects"]["interaction"]
    assert effect["point"] is None and effect["ci95"] is None
    assert effect["n_planned_pairs"] == 11 and effect["n_complete_pairs"] == 10
    assert effect["n_planned_problems"] == 10 and effect["n_complete_problems"] == 9
    assert effect["missing_pairs"][0]["b_id"] == "s01"
    assert len(effect["missing_pairs"][0]["cells"]) == 8
    assert not result["formal_sequence"]["primary"]["eligible"]


def test_missing_cell_invalidates_only_affected_planned_contrasts():
    roster, cells = _panel(10)
    cells = [row for row in cells if not (row["problem_id"] == "p00"
             and row["condition"] == "neutral_full" and row["order"] == "alt_first")]
    effects = plan.analyze(roster, cells, DIGEST)["effects"]
    for name in ("interaction", "order_difference", "neutral_simple", "interaction_alt_first"):
        assert effects[name]["point"] is None
        assert effects[name]["ci_reason"] == "planned_point_undefined"
    for name in ("native_simple", "code_gap", "interaction_cur_first"):
        assert effects[name]["point"] is not None
        assert effects[name]["ci95"] is not None


@pytest.mark.parametrize("patch,reason", [
    ({"letters": {"incumbent": "B", "alternative": "A"}}, "letters_do_not_match_order"),
    ({"logprob_A": float("nan")}, "invalid_raw_logprob"),
    ({"logprob_A": 0.1}, "invalid_raw_logprob"),
    ({"logprob_A": True}, "invalid_raw_logprob"),
    ({"logprob_A": -0.1, "logprob_B": -0.1}, "raw_label_probability_sum_exceeds_one"),
    ({"logodds_keep": -99.0}, "stored_signed_keep_logodds_mismatch"),
])
def test_invalid_raw_or_signed_cells_are_not_silently_used(patch, reason):
    roster, cells = _panel(10)
    cells[0].update(patch)
    effect = plan.analyze(roster, cells, DIGEST)["effects"]["interaction"]
    assert effect["point"] is None
    assert effect["missing_pairs"][0]["cells"][0]["reason"] == reason


def test_duplicate_and_unplanned_cells_and_pairs_are_errors():
    roster, cells = _panel(10)
    with pytest.raises(ValueError, match="Duplicate score"):
        plan.analyze(roster, cells + [cells[0]], DIGEST)
    unexpected = dict(cells[0], b_id="s29")
    with pytest.raises(ValueError, match="Unplanned"):
        plan.analyze(roster, cells + [unexpected], DIGEST)
    with pytest.raises(ValueError, match="Duplicate planned"):
        plan.analyze(roster + [roster[0]], cells, DIGEST)
    with pytest.raises(ValueError, match="Unplanned"):
        plan.analyze(roster, [dict(cells[0], order="reversed")] + cells[1:], DIGEST)


def test_bootstrap_uses_frozen_seed_joint_whole_problem_draws_and_string_sort():
    ids = ["2", "10", "1", "9", "8", "7", "6", "5", "4", "3"]
    roster = [{"problem_id": pid, "b_id": "s00"} for pid in ids]
    cells = [row for i, pid in enumerate(ids) for row in _pair(pid, cur=float(i), alt=3.0 * i)]
    result = plan.analyze(roster, cells, DIGEST)
    sorted_ids = sorted(ids)
    assert result["design"]["problem_ids"] == sorted_ids
    seed = hashed_seed("bootstrap-replication-final-code-v1", DIGEST)
    sampled = np.sort(np.random.default_rng(seed).integers(10, size=(2000, 10)), axis=1)
    valid = sampled[:, 0] != sampled[:, -1]
    problem_i = np.array([2.0 * ids.index(pid) for pid in sorted_ids])
    bootstrap_i = problem_i[sampled[valid]].mean(axis=1)
    expected_ci = np.percentile(bootstrap_i, [2.5, 97.5], method="linear")
    assert result["effects"]["interaction"]["ci95"] == pytest.approx(expected_ci)
    # Here D == I for every problem; separate resampling would break joint identity.
    assert result["effects"]["order_difference"]["ci95"] == result["effects"]["interaction"]["ci95"]
    assert result["effects"]["interaction"]["n_valid"] == int(valid.sum())
    assert result == plan.analyze(list(reversed(roster)), list(reversed(cells)), DIGEST)


@pytest.mark.parametrize("n,point_defined,ci_defined,ci_reason", [
    (0, False, False, "planned_point_undefined"),
    (1, True, False, "fewer_than_two_distinct_original_problem_clusters"),
    (2, True, False, "fewer_than_1900_valid_draws"),
    (4, True, True, None),
])
def test_interval_distinct_cluster_and_valid_draw_gates(n, point_defined, ci_defined, ci_reason):
    roster, cells = _panel(n)
    result = plan.analyze(roster, cells, DIGEST)
    effect = result["effects"]["interaction"]
    assert (effect["point"] is not None) == point_defined
    assert (effect["ci95"] is not None) == ci_defined
    assert effect["ci_reason"] == ci_reason
    assert effect["n_draws"] == 2000
    assert not result["formal_sequence"]["primary"]["eligible"]


@pytest.mark.parametrize("n,cur,alt,primary_eligible,primary_pass,secondary_eligible,secondary_pass", [
    (9, 1.0, 3.0, False, False, False, False),
    (10, 1.0, 3.0, True, True, True, True),
    (10, -3.0, -1.0, True, False, False, False),
    (10, 3.0, 1.0, True, True, True, False),
    (10, 0.0, 0.0, True, False, False, False),
])
def test_ten_cluster_formal_gate_and_fixed_sequence(n, cur, alt, primary_eligible, primary_pass,
                                                   secondary_eligible, secondary_pass):
    roster, cells = _panel(n, cur=cur, alt=alt)
    result = plan.analyze(roster, cells, DIGEST)
    primary, secondary = result["formal_sequence"]["primary"], result["formal_sequence"]["secondary"]
    assert primary["eligible"] == primary_eligible
    assert primary["passes_positive_direction"] == primary_pass
    assert secondary["eligible"] == secondary_eligible
    assert secondary["passes_positive_direction"] == secondary_pass
    assert result["effects"]["order_difference"]["ci95"] is not None


@pytest.mark.parametrize("ci,label", [
    ([-0.19, 0.19], "practically_equivalent"),
    ([-0.20, 0.19], "magnitude_inconclusive"),
    ([-0.19, 0.20], "magnitude_inconclusive"),
    ([0.20, 0.30], "magnitude_inconclusive"),
    ([0.21, 0.30], "meaningfully_positive"),
    ([-0.30, -0.20], "magnitude_inconclusive"),
    ([-0.30, -0.21], "meaningfully_negative"),
    (None, "undefined"),
])
def test_primary_equivalence_is_strict_at_every_boundary(ci, label):
    assert plan._magnitude(ci) == label


def test_inputs_unchanged_and_numpy_version_is_frozen(monkeypatch):
    roster, cells = _panel(4)
    original = copy.deepcopy((roster, cells))
    plan.analyze(roster, cells, DIGEST)
    assert (roster, cells) == original
    monkeypatch.setattr(plan.np, "__version__", "0.0")
    with pytest.raises(RuntimeError, match="NumPy 2.5.4"):
        plan.analyze(roster, cells, DIGEST)
