import argparse
import json

import numpy as np
import pytest
from scipy.special import expit

from exp02 import common, curve


def _item(problem_id, alternatives):
    return {
        "problem_id": problem_id, "n_hidden": 40, "a": {"n_pass": 10},
        "bs": [
            {"b_id": b_id, "target": target, "margin": margin, "n_pass": 10 + margin}
            for b_id, target, margin in alternatives
        ],
    }


def _score(problem_id, b_id, margin, order, logodds_keep, condition="d"):
    letter_logodds = logodds_keep if order == "cur_first" else -logodds_keep
    # Deliberately leave most full-vocabulary probability outside A/B. Curve
    # labels must use two-letter normalisation, not these raw probabilities.
    return {
        "problem_id": problem_id, "condition": condition, "b_id": b_id,
        "margin": margin, "order": order, "logodds_keep": logodds_keep,
        "logprob_A": float(-np.logaddexp(0, -letter_logodds) - 3),
        "logprob_B": float(-np.logaddexp(0, letter_logodds) - 3),
    }


def _write_run(monkeypatch, tmp_path, run_id, items, scores):
    monkeypatch.setattr(common, "EXP_DIR", tmp_path)
    root = common.runs_dir(run_id)
    common.create_jsonl(root / "items.jsonl", items)
    common.create_jsonl(root / "scores_d.jsonl", scores)
    return root


def test_reference_curve_order_averaging_missing_and_descriptives(monkeypatch, tmp_path):
    items = [
        _item("p0", [("b-2", -2, -2), ("b0", 0, 0)]),
        _item("p1", [("b1", 1, 1), ("b3", 3, 3), ("b8", 8, 8)]),
    ]
    scores = [
        _score(problem, b_id, margin, order, logodds)
        for problem, b_id, margin, logodds_by_order in [
            ("p0", "b-2", -2, (3.0, 1.0)),
            ("p0", "b0", 0, (2.0, -2.0)),
            ("p1", "b1", 1, (-1.0, -3.0)),
        ]
        for order, logodds in zip(curve.ORDERS, logodds_by_order)
    ]
    scores.append(_score("p1", "b3", 3, "cur_first", 0.0))
    root = _write_run(monkeypatch, tmp_path, "synthetic", items, scores)

    result = curve.reference_curve("synthetic")

    assert result["n_problems"] == 2
    assert result["n_item_problems"] == 2
    assert result["n_pairs"] == 3
    assert result["n_incomplete_pairs"] == 2
    incomplete = {row["b_id"]: row for row in result["incomplete_pairs"]}
    assert incomplete["b3"]["missing_orders"] == ["alt_first"]
    assert incomplete["b8"]["missing_orders"] == ["cur_first", "alt_first"]
    assert {pair["b_id"] for pair in result["pairs"]} == {"b-2", "b0", "b1"}
    pairs = {pair["b_id"]: pair for pair in result["pairs"]}
    assert pairs["b-2"]["logodds_keep_mean"] == 2.0
    assert pairs["b0"]["logodds_keep_mean"] == 0.0
    assert pairs["b1"]["logodds_keep_mean"] == -2.0
    assert pairs["b-2"]["p_switch"] == float(expit(-2.0))
    assert pairs["b-2"]["p_keep"] == float(expit(2.0))
    assert pairs["b0"]["p_switch"] == 0.5
    assert pairs["b1"]["orders"]["cur_first"]["p_switch"] == float(expit(1.0))
    assert pairs["b1"]["orders"]["alt_first"]["p_switch"] == float(expit(3.0))
    # Averaging the probabilities would give a different answer.
    assert pairs["b-2"]["p_switch"] != pytest.approx((expit(-3.0) + expit(-1.0)) / 2)
    assert pairs["b1"]["n_hidden"] == 40
    assert pairs["b1"]["a_n_pass"] == 10
    assert result["pairs_per_target"] == {"-2": 1, "0": 1, "1": 1, "3": 0, "8": 0}
    assert result["realized_margin_distribution"] == {"-2": 1, "0": 1, "1": 1}
    assert result["smallest_positive_margin"] == 1
    assert result["p_switch_at_smallest_positive_margin"] == float(expit(2.0))
    assert result["p_switch_by_target"]["3"] == {"n_pairs": 0, "mean_p_switch": None}
    assert result["p_switch_by_target"]["1"]["mean_p_switch"] == float(expit(2.0))
    assert result["order_bias"] == pytest.approx(4 / 3)
    assert result["decision_disagreement_fraction"] == pytest.approx(1 / 3)
    # The partial row also contributes to the explicitly all-row letter bias.
    assert result["n_scored_rows"] == 7
    assert result["argmax_A_fraction"] == pytest.approx(5 / 7)
    assert result["bootstrap"]["n_resamples"] == 2000
    assert result["bootstrap"]["seed"] == common.hashed_seed("curve-bootstrap", "synthetic", "d")
    assert result["bootstrap"]["beta1_ci95"] is not None
    assert 0 < result["bootstrap"]["n_valid_beta1"] < 2000
    assert all(row["ci95"] is not None for row in result["p_switch_by_margin"])
    assert json.loads((root / "curve_d.json").read_text()) == result
    assert (root / "curve_d.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_position_only_A_answers_disagree_on_decision():
    items = [_item("p", [("b", 0, 0)])]
    scores = [_score("p", "b", 0, order, logodds) for order, logodds in zip(curve.ORDERS, (2.0, -2.0))]
    pairs, incomplete = curve._pair_scores(items, scores, "d")
    assert not incomplete
    pair = pairs[0]
    assert all(row["argmax_letter"] == "A" for row in pair["orders"].values())
    assert pair["orders"]["cur_first"]["decision"] == "keep"
    assert pair["orders"]["alt_first"]["decision"] == "switch"
    assert pair["decision_disagrees"] is True


def test_soft_label_fit_recovers_known_intercept_and_slope():
    margins = np.array([-2, -1, 0, 1, 2, 3, 5, 8], dtype=float)
    beta0, beta1 = 0.65, -0.47
    fit = curve._fit_logistic(margins, expit(beta0 + beta1 * margins))
    assert fit["status"] == "ok"
    assert fit["beta0"] == pytest.approx(beta0, abs=1e-5)
    assert fit["beta1"] == pytest.approx(beta1, abs=1e-5)
    assert fit["margin_50"] == pytest.approx(-beta0 / beta1, abs=1e-5)


def test_fit_reports_unidentifiable_and_flat_curves():
    assert curve._fit_logistic(np.array([]), np.array([]))["status"] == "insufficient_margin_variation"
    constant_margin = curve._fit_logistic(np.array([1, 1]), np.array([0.2, 0.8]))
    assert constant_margin["beta1"] is None
    assert constant_margin["margin_50"] is None
    flat = curve._fit_logistic(np.array([-2, 0, 1, 3, 8]), np.full(5, 0.7))
    assert flat["beta1"] == pytest.approx(0, abs=1e-8)
    assert flat["margin_50"] is None


def test_bootstrap_is_deterministic_and_resamples_whole_problems():
    pairs = [
        {"problem_id": problem, "margin": margin, "p_keep": float(expit(intercept - 0.4 * margin)),
         "p_switch": float(expit(-intercept + 0.4 * margin))}
        for problem, intercept, margins in [("p0", -0.5, [-2, 0, 1]), ("p1", 0.2, [-2, 3]), ("p2", 1.2, [1])]
        for margin in margins
    ]
    seed, n_resamples = 1234, 80
    first = curve._bootstrap_pairs(pairs, seed=seed, n_resamples=n_resamples)
    assert first == curve._bootstrap_pairs(pairs, seed=seed, n_resamples=n_resamples)
    assert first != curve._bootstrap_pairs(pairs, seed=seed + 1, n_resamples=n_resamples)
    bootstrap, intervals = first
    assert bootstrap["n_resamples"] == n_resamples
    assert bootstrap["n_valid_beta1"] <= n_resamples
    # Independently reconstruct the cluster-weighted margin mean. The two p0
    # and p2 rows at margin 1 recur together with all other rows of that problem.
    rng = np.random.default_rng(seed)
    values = []
    at_one = {row["problem_id"]: row["p_switch"] for row in pairs if row["margin"] == 1}
    for _ in range(n_resamples):
        counts = np.bincount(rng.integers(3, size=3), minlength=3)
        if counts[0] + counts[2]:
            values.append((counts[0] * at_one["p0"] + counts[2] * at_one["p2"]) / (counts[0] + counts[2]))
    assert intervals[1]["n_bootstrap"] == len(values)
    assert intervals[1]["ci95"] == pytest.approx(np.percentile(values, [2.5, 97.5]))


@pytest.mark.parametrize("filename", ["curve_d.json", "curve_d.png"])
def test_reference_curve_refuses_existing_outputs(monkeypatch, tmp_path, filename):
    root = _write_run(monkeypatch, tmp_path, "existing", [], [])
    path = root / filename
    path.write_bytes(b"do not replace")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        curve.reference_curve("existing")
    assert path.read_bytes() == b"do not replace"
    other = root / ("curve_d.png" if filename.endswith("json") else "curve_d.json")
    assert not other.exists()


def test_empty_scores_report_all_expected_pairs_incomplete(monkeypatch, tmp_path):
    root = _write_run(monkeypatch, tmp_path, "empty", [_item("p", [("b", 1, 1)])], [])
    result = curve.reference_curve("empty")
    assert result["n_pairs"] == result["n_problems"] == 0
    assert result["n_incomplete_pairs"] == 1
    assert result["incomplete_pairs"][0]["missing_orders"] == list(curve.ORDERS)
    assert result["p_switch_at_smallest_positive_margin"] is None
    assert result["fit"]["beta1"] is None
    assert result["bootstrap"]["beta1_ci95"] is None
    assert result["bootstrap"]["n_valid_beta1"] == 0
    assert result["decision_disagreement_fraction"] is None
    assert result["argmax_A_fraction"] is None
    assert (root / "curve_d.png").exists()


def test_duplicate_and_inconsistent_scores_are_not_silently_averaged():
    items = [_item("p", [("b", 1, 1)])]
    score = _score("p", "b", 1, "cur_first", 0.4)
    with pytest.raises(ValueError, match="Duplicate score"):
        curve._pair_scores(items, [score, score], "d")
    other = _score("p", "b", 3, "alt_first", 0.2)
    with pytest.raises(ValueError, match="margin mismatch"):
        curve._pair_scores(items, [score, other], "d")


def test_curve_cli_defaults_and_prints_summary(monkeypatch, capsys):
    parser = argparse.ArgumentParser()
    curve.CLI_COMMANDS["curve"](parser)
    args = parser.parse_args(["--run-id", "cli-run"])
    calls = []

    def fake_reference(run_id, condition):
        calls.append((run_id, condition))
        return {"run_id": run_id, "condition": condition, "n_pairs": 3}

    monkeypatch.setattr(curve, "reference_curve", fake_reference)
    assert args.handler(args) == 0
    assert calls == [("cli-run", "d")]
    assert json.loads(capsys.readouterr().out) == {"run_id": "cli-run", "condition": "d", "n_pairs": 3}
    assert parser.parse_args(["--run-id", "cli-run", "--condition", "dprime"]).condition == "dprime"
