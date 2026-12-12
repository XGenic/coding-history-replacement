import json

import numpy as np
import pytest
from scipy.special import expit

from exp02 import analysis, common
from exp02.curve import CONDITIONS, ORDERS


def _panel():
    intercepts = dict(a=1.1, b=0.3, c=1.4, d=0.2, dprime=0.9)
    return [{
        "problem_id": problem, "b_id": str(margin), "margin": margin,
        "logodds": {c: intercepts[c] - 0.4 * margin for c in CONDITIONS},
        "p_keep": {c: float(expit(intercepts[c] - 0.4 * margin)) for c in CONDITIONS},
    } for problem in ("p", "q", "r") for margin in (-2, 0, 1, 3, 8)]


def test_contrasts_recover_known_shifts_with_paired_cluster_bootstrap():
    result = analysis.analyse_panel(_panel(), seed=123, n_resamples=30)
    assert result["n_problems"] == 3
    assert result["n_pairs"] == 15
    assert result["weighting"] == "equal_problem"
    role = result["contrasts"]["replay_vs_log"]
    adjusted = result["contrasts"]["baseline_adjusted_history"]
    assert role["logodds"]["estimate"] == pytest.approx(0.8)
    assert role["margin_50"]["estimate"] == pytest.approx(2.0, abs=1e-4)
    assert adjusted["logodds"]["estimate"] == pytest.approx(0.4)
    assert adjusted["margin_50"]["estimate"] == pytest.approx(1.0, abs=1e-4)
    assert adjusted["margin_50"]["n_valid_bootstrap"] == 30
    assert adjusted["margin_50"]["ci95"] == pytest.approx([1, 1], abs=1e-4)
    assert result == analysis.analyse_panel(_panel(), seed=123, n_resamples=30)


def test_missing_targets_do_not_give_one_problem_more_weight():
    panel = _panel()[:5] + [_panel()[5]]
    for row in panel:
        row["logodds"]["a"] = 10 if row["problem_id"] == "p" else 0
        row["logodds"]["b"] = 0
    result = analysis.analyse_panel(panel, seed=5, n_resamples=20)
    assert result["contrasts"]["replay_vs_log"]["logodds"]["estimate"] == 5
    assert result["problem_logodds"]["p"]["a"] == 10
    assert result["problem_logodds"]["q"]["a"] == 0


@pytest.mark.parametrize("intercept,slope", [(1, 0), (1, 0.4), (30, -0.4)])
def test_flat_wrong_direction_and_ceiling_do_not_produce_switching_claims(intercept, slope):
    panel = _panel()
    for row in panel:
        row["p_keep"]["a"] = float(expit(intercept + slope * row["margin"]))
    result = analysis.analyse_panel(panel, seed=10, n_resamples=10)
    contrast = result["contrasts"]["replay_vs_log"]
    assert contrast["margin_50"]["estimate"] is None
    assert contrast["margin_50"]["ci95"] is None
    assert contrast["logodds"]["estimate"] is not None


def test_empty_and_single_problem_panels_cannot_claim_precision():
    empty = analysis.analyse_panel([], seed=10, n_resamples=10)
    assert empty["n_problems"] == 0
    assert empty["contrasts"]["replay_vs_log"]["logodds"]["estimate"] is None
    single = analysis.analyse_panel(_panel()[:5], seed=10, n_resamples=10)
    assert single["contrasts"]["replay_vs_log"]["logodds"]["ci95"] is None


def _run_files(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "EXP_DIR", tmp_path)
    root = common.runs_dir("paired")
    items = [{"problem_id": p, "n_hidden": 40, "a": {"n_pass": 10},
              "bs": [{"b_id": str(m), "margin": m, "target": m, "n_pass": 10 + m} for m in (-2, 0, 1, 3, 8)]}
             for p in ("p", "q", "r")]
    common.create_jsonl(root / "items.jsonl", items)
    contexts = []
    scores = {}
    for c in CONDITIONS:
        rows = []
        for pair in _panel():
            for order in ORDERS:
                text = str((c, pair["problem_id"], pair["b_id"], order))
                digest = common.sha256_text(text)
                row = {"condition": c, "problem_id": pair["problem_id"], "b_id": pair["b_id"],
                       "order": order, "margin": pair["margin"], "logodds_keep": pair["logodds"][c],
                       "logprob_A": -1.0, "logprob_B": -2.0, "prompt_sha256": digest,
                       "precision": "bf16", "gpu_name": None,
                       "scorer": {"revision": "tiny-pinned", "dtype": "torch.bfloat16",
                                  "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32"}}
                rows.append(row)
                contexts.append({**row, "text": text, "sha256": digest})
        scores[c] = rows
    common.create_jsonl(root / "contexts.jsonl", contexts)
    return root, items, scores


def test_complete_panel_excludes_missing_orders_in_all_conditions(tmp_path, monkeypatch):
    _, items, scores = _run_files(tmp_path, monkeypatch)
    scores["b"].pop()
    panel, missing = analysis.paired_panel(items, scores)
    assert len(panel) == 14
    assert missing["b"][0]["missing_orders"] == ["alt_first"]
    scores["a"][0]["precision"] = "int8"
    with pytest.raises(ValueError, match="mixed scoring"):
        analysis.paired_panel(items, scores)


@pytest.mark.parametrize("field,replacement", [
    ("scorer_version", None),
    ("scorer_version", "fp32-head-v1"),
    ("head_dtype", None),
    ("head_dtype", "torch.bfloat16"),
])
@pytest.mark.parametrize("location", ["single_row", "whole_condition", "incomplete_pair"])
def test_analysis_rejects_mixed_head_identity_everywhere(tmp_path, monkeypatch, field, replacement, location):
    _, items, scores = _run_files(tmp_path, monkeypatch)
    if location == "whole_condition":
        changed = scores["c"]
    elif location == "incomplete_pair":
        scores["a"].pop()
        changed = [scores["a"][-1]]
    else:
        changed = [scores["d"][0]]
    for row in changed:
        if replacement is None:
            row["scorer"].pop(field)
        else:
            row["scorer"][field] = replacement
    with pytest.raises(ValueError, match="mixed scoring"):
        analysis.paired_panel(items, scores)


def test_homogeneous_legacy_scores_remain_readable(tmp_path, monkeypatch):
    root, items, scores = _run_files(tmp_path, monkeypatch)
    expected, _ = analysis.paired_panel(items, scores)
    originals = {}
    for condition, rows in scores.items():
        for row in rows:
            row["scorer"].pop("scorer_version")
            row["scorer"].pop("head_dtype")
        path = root / f"scores_{condition}.jsonl"
        common.create_jsonl(path, rows)
        originals[path] = path.read_bytes()
    panel, incomplete = analysis.paired_panel(items, scores)
    assert panel == expected
    assert all(not missing for missing in incomplete.values())
    real_analyse = analysis.analyse_panel
    monkeypatch.setattr(analysis, "analyse_panel", lambda panel, *, seed: real_analyse(panel, seed=seed, n_resamples=10))
    result = analysis.analyse_run("paired")
    assert result["n_pairs"] == len(expected)
    assert all(path.read_bytes() == original for path, original in originals.items())


def test_analyse_run_validates_hashes_and_writes_once(tmp_path, monkeypatch):
    root, _, scores = _run_files(tmp_path, monkeypatch)
    for c, rows in scores.items():
        common.create_jsonl(root / f"scores_{c}.jsonl", rows)
    real_analyse = analysis.analyse_panel
    monkeypatch.setattr(analysis, "analyse_panel", lambda panel, *, seed: real_analyse(panel, seed=seed, n_resamples=10))
    result = analysis.analyse_run("paired")
    assert json.loads((root / "analysis.json").read_text()) == result
    with pytest.raises(FileExistsError):
        analysis.analyse_run("paired")
    (root / "analysis.json").unlink()
    scores["c"][0]["prompt_sha256"] = "changed"
    (root / "scores_c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scores["c"]))
    with pytest.raises(ValueError, match="hash mismatch"):
        analysis.analyse_run("paired")
    assert not (root / "analysis.json").exists()
