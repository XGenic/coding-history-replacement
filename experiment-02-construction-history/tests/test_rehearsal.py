from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from exp02 import benchmark, cli, common, protocol, rehearsal, scorer
from exp02.problems import DATASET_VERSION


def _contexts():
    return [{"problem_id": "p0", "condition": c, "text": f"{c} {n}",
             "sha256": common.sha256_text(f"{c} {n}"), "n_tokens": n,
             "spans": {"history": [[0, 1]], "eval": [[1, 3]]}}
            for c in ("a", "d") for n in (10, 30)]


def _run(tmp_path, monkeypatch, split="dev"):
    monkeypatch.setattr(common, "EXP_DIR", tmp_path)
    root = common.runs_dir("rehearsal")
    common.create_json(root / "dataset.json", {"split": split, "dataset_version": DATASET_VERSION})
    common.create_jsonl(root / "contexts.jsonl", _contexts())
    return root


def test_benchmark_selects_longest_each_condition_and_shortest():
    chosen = benchmark.select_contexts(_contexts())
    assert [(r["condition"], r["n_tokens"]) for r in chosen] == [("a", 10), ("a", 30), ("d", 30)]
    rows = _contexts()
    rows[0]["text"] += "tampered"
    with pytest.raises(ValueError, match="hash mismatch"):
        benchmark.select_contexts(rows)
    with pytest.raises(ValueError, match="nonempty"):
        benchmark.select_contexts([])


@pytest.mark.parametrize("drift,expected_ok", [(0.0, True), (0.1, False)])
def test_benchmark_records_full_timings_sanity_and_repeatability_without_scores(tmp_path, monkeypatch, drift, expected_ok):
    root = _run(tmp_path, monkeypatch)
    calls = []

    class FakeScorer:
        def __init__(self, **kwargs):
            assert kwargs["precision"] == "bf16"
            self.load_report = {"gpu_name": "Test GPU", "fast_linear_attention": True}
            self.last_forward_report = {"seconds": 3, "backbone_seconds": 1, "peak_allocated_gib": 20}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def score(self, text, spans=None):
            calls.append((text, spans))
            if text in ("cur_first", "alt_first"):
                probability = {"A": -10, "B": -0.001} if text == "cur_first" else {"A": -0.001, "B": -10}
                n = 3
            else:
                assert "eval" not in spans
                probability = {"A": -1, "B": -2}
                n = int(text.split()[1])
                if len(calls) == 5:
                    probability["A"] += drift
            return SimpleNamespace(logprob=probability, n_tokens=n)

    class Guard:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stats(self):
            return {}

    monkeypatch.setattr(benchmark, "Scorer", FakeScorer)
    monkeypatch.setattr(benchmark, "ThermalGuard", Guard)
    monkeypatch.setattr(benchmark, "gpu_lock", nullcontext)
    monkeypatch.setattr(benchmark.chat, "render", lambda _key, messages, **kw: messages[0]["content"])
    monkeypatch.setattr(benchmark, "eval_prompt", lambda _p, *, order, **kw: (
        order, {"incumbent": "A" if order == "cur_first" else "B", "alternative": "B" if order == "cur_first" else "A"},
    ))
    result = benchmark.benchmark_run("rehearsal")
    assert result["ok"] is expected_ok
    assert result["repeat_max_abs_logprob_difference"] == pytest.approx(drift)
    assert len(result["measurements"]) == 3
    assert all(r["seconds"] == 3 and r["backbone_seconds"] == 1 for r in result["measurements"])
    assert all(r["p_switch"] > 0.99 for r in result["sanity"])
    assert len(calls) == 7
    assert not list(root.glob("scores*.jsonl"))
    assert json.loads((root / "benchmark_bf16.json").read_text()) == result
    with pytest.raises(FileExistsError):
        benchmark.benchmark_run("rehearsal")


def test_benchmark_rejects_pilot_before_loading_a_model(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "pilot_pool")
    monkeypatch.setattr(benchmark, "Scorer", lambda **kw: pytest.fail("Must not load a model"))
    with pytest.raises(ValueError, match="dev-only"):
        benchmark.benchmark_run("rehearsal")


def test_rehearsal_reports_attrition_coverage_and_stale_benchmark(tmp_path, monkeypatch):
    root = _run(tmp_path, monkeypatch)
    monkeypatch.setattr(rehearsal.problems, "load_problems", lambda _split: [{"id": f"p{i}"} for i in range(10)])
    common.create_jsonl(root / "transcripts.jsonl", [
        {"problem_id": f"p{i}", "model": "qwen", "loop_index": 0,
         "rounds": [{"truncated": i == 0}]} for i in range(10)
    ])
    common.create_jsonl(root / "items.jsonl", [
        {"problem_id": f"p{i}", "bs": [{"target": 1, "margin": 8}]} for i in range(2)
    ])
    common.create_json(root / "screen_summary.json", {"counts_per_stage": {"4": {"passed": 2}}})
    report = rehearsal.rehearsal_report("rehearsal")
    assert report["pilot_items_at_observed_dev_yield"] == 30
    assert report["per_target_fill_rates"]["1"] == 1
    assert report["realized_margin_distribution"] == {"8": 2}
    assert report["truncation"]["build_rounds"] == 1
    assert any("near the positive" in flag for flag in report["review_flags"])
    assert any("benchmark is pending" in flag for flag in report["review_flags"])
    common.create_json(root / "benchmark_bf16.json", {"ok": True, "contexts_sha256": "wrong"})
    report = rehearsal.rehearsal_report("rehearsal")
    assert any("different contexts" in flag for flag in report["review_flags"])
    (root / "items.jsonl").write_text(json.dumps({"problem_id": "pilot-item", "bs": []}) + "\n")
    with pytest.raises(ValueError, match="Non-development"):
        rehearsal.rehearsal_report("rehearsal")


def test_scoring_cli_requires_freeze_for_pilot_but_allows_dev(tmp_path, monkeypatch):
    root = _run(tmp_path, monkeypatch, "pilot_pool")
    calls = []
    monkeypatch.setattr(scorer, "score_contexts", lambda *args, **kwargs: calls.append(args) or {})
    args = ["score", "--run-id", "rehearsal", "--conditions", "a,b,c,d,dprime"]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    assert not calls
    for name in ("items.jsonl", "transcripts.jsonl"):
        common.create_jsonl(root / name, [])
    protocol.freeze_protocol("rehearsal")
    assert cli.main(args) == 0
    assert calls == [("rehearsal", ["a", "b", "c", "d", "dprime"])]
    (root / "contexts.jsonl").write_text("changed")
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    assert len(calls) == 1
    (root / "dataset.json").write_text(json.dumps({"split": "dev", "dataset_version": DATASET_VERSION}))
    assert cli.main(args) == 0
    assert len(calls) == 2
