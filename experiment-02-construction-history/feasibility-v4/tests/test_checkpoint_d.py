"""Offline consumer-visible d checkpoint gates; never instantiate an actual scorer."""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exp02.common import sha256_file, sha256_text


V4 = Path(__file__).resolve().parents[1]
DIGEST = "d" * 64


def forbidden(*args, **kwargs):
    pytest.fail("Offline action crossed a paid runtime boundary")


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_checkpoint_d", V4 / "checkpoint_d.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner.score_inputs, "_BASE", tmp_path)
    pairs, rows = [], []
    for i in range(46):
        pair = {"problem_id": f"problem-{i % 10}", "b_id": f"b-{i}", "margin": (i % 7) - 3, "target": "near"}
        pairs.append(pair)
        for order in runner.ORDERS:
            for condition in ("a", "b", "d"):
                # Deliberately identical prompt hashes across orders and many pairs.
                text = condition + "x" * ({"a": 100, "b": 120, "d": 30}[condition] + i % 3)
                history = 1 if condition == "d" else 50
                rows.append({**pair, "condition": condition, "order": order, "incumbent_kind": "A",
                             "letters": {"incumbent": "A", "alternative": "B"} if order == "cur_first" else {"incumbent": "B", "alternative": "A"},
                             "text": text, "sha256": sha256_text(text), "n_tokens": len(text), "n_tokens_history": history,
                             "spans": {"history": [[0, history]], "history_assistant": [] if condition == "d" else [[2, 20]],
                                       "eval": [[history, len(text)]]}})
    manifest = {"pairs": pairs, "contexts_sha256": "c" * 64, "dataset_sha256": "a" * 64,
                "protocol_sha256": "b" * 64, "grade_b_result_sha256": "e" * 64,
                "implementation_sha256": {"feasibility-v4/checkpoint_d.py": "f" * 64}}

    def load(digest):
        if digest != DIGEST:
            raise ValueError("Stage authentication failed")
        return manifest, rows

    monkeypatch.setattr(runner.score_inputs, "load_inputs", load)
    # Exercise the production deterministic extrema selector over synthetic rows.
    chosen = runner.score_inputs.extrema(rows)
    real_sanity = runner._sanity_inputs
    sanity = []
    for order in runner.ORDERS:
        text = "synthetic:" + order
        sanity.append({"problem_id": "sanity", "b_id": "sanity", "condition": "synthetic", "order": order,
                       "text": text, "sha256": sha256_text(text), "n_tokens": len(text), "spans": {},
                       "letters": {"incumbent": "A", "alternative": "B"} if order == "cur_first" else {"incumbent": "B", "alternative": "A"}})
    monkeypatch.setattr(runner, "_sanity_inputs", lambda: deepcopy(sanity))
    report = {"model": runner.checkpoint_x.HF_ID, "revision": runner.checkpoint_x.HF_REVISION,
              "text_only": True, "precision": "bf16", "quantization": None, "dtype": "torch.bfloat16",
              "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32", "head_matmul_precision": "ieee",
              "gpu_name": runner.checkpoint_x.GPU["name"], "torch_version": "2.11.0+cu128",
              "transformers_version": "5.20.2", "flash_linear_attention_version": "0.5.2"}
    p = SimpleNamespace(runner=runner, root=runner._root(), rows=rows, manifest=manifest, calls=[],
                        loads=[], hardware=[], report=report, device="cuda:0", hook=None, chosen=chosen,
                        real_sanity=real_sanity, sanity=sanity)

    class FakeScorer:
        def __init__(self):
            p.loads.append(True)
            self.load_report = deepcopy(p.report)
            self.device = p.device
            self.gpu_name = self.load_report["gpu_name"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def score(self, text, *, spans):
            p.calls.append((text, deepcopy(spans)))
            values = {"A": -1.0, "B": -2.0}
            if text == "synthetic:cur_first":
                values = {"A": -8.0, "B": -0.01}
            elif text == "synthetic:alt_first":
                values = {"A": -0.01, "B": -8.0}
            result = SimpleNamespace(logprob=values, n_tokens=len(text), span_nll={
                name: {"n_tokens": sum(right - left for left, right in intervals), "mean_nll": 1.0}
                for name, intervals in spans.items()
            })
            self.last_forward_report = {"n_tokens": len(text), "seconds": 0.01, "backbone_seconds": 0.005,
                                        "estimated_peak_vram_gib": 30.0, "peak_allocated_gib": 28.0,
                                        "peak_reserved_gib": 31.0}
            if p.hook:
                p.hook(self, result, text, spans, len(p.calls))
            return result

    class Guard:
        def __enter__(self):
            (p.root / "thermal.jsonl").write_text('{"gpu_c": 40}\n')
            return self

        def __exit__(self, *args):
            pass

        def stats(self):
            return {"max_gpu_c": 40}

    @contextmanager
    def lock():
        yield

    def hardware():
        p.hardware.append(True)
        return dict(runner.checkpoint_x.GPU)

    p.real_dependencies = runner._dependencies
    monkeypatch.setattr(runner, "_dependencies", lambda: dict(runner.DEPENDENCIES))
    monkeypatch.setattr(runner, "_new_scorer", lambda guard: FakeScorer())
    monkeypatch.setattr(runner, "_guard", lambda path: Guard())
    monkeypatch.setattr(runner, "gpu_lock", lock)
    monkeypatch.setattr(runner.checkpoint_x, "_hardware", hardware)
    return p


def run(p):
    return p.runner.run_d(expected_sha256=DIGEST)


def verify(p):
    return p.runner.verify_complete(expected_sha256=DIGEST)


def read(p, name):
    return json.loads((p.root / name).read_text())


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def rebind_export(p):
    """Rebind checksums after intentional damage to exercise semantic replay gates."""
    receipt = read(p, "receipt.json")
    receipt["sha256"] = {name: sha256_file(p.root / name) for name in receipt["sha256"]}
    save(p.root / "receipt.json", receipt)
    outcome = read(p, "outcome.json")
    outcome["receipt_sha256"] = sha256_file(p.root / "receipt.json")
    save(p.root / "outcome.json", outcome)


def test_check_is_read_only_without_hardware_dependencies_or_model(checkpoint, monkeypatch):
    p = checkpoint
    for name in ("_dependencies", "_new_scorer", "_guard", "gpu_lock"):
        monkeypatch.setattr(p.runner, name, forbidden)
    monkeypatch.setattr(p.runner.checkpoint_x, "_hardware", forbidden)
    result = p.runner.check(expected_sha256=DIGEST)
    assert result["n_contexts"] == 276 and result["n_d"] == 92
    assert result["status"] == "not-started" and result["ab_authorized"] is False
    assert not p.root.exists()


@pytest.mark.parametrize("digest", [None, "", "A" * 64, "0" * 64])
def test_authentication_precedes_runtime_and_output_creation(checkpoint, monkeypatch, digest):
    monkeypatch.setattr(checkpoint.runner, "_new_scorer", forbidden)
    with pytest.raises(ValueError):
        checkpoint.runner.run_d(expected_sha256=digest)
    assert not checkpoint.root.exists()


@pytest.mark.parametrize("damage", ["missing-row", "a-only", "wrong-margin", "wrong-order", "wrong-letters", "wrong-hash", "duplicate"])
def test_whole_stage_and_true_pair_order_contract_precedes_paid_work(checkpoint, damage):
    p = checkpoint
    if damage == "missing-row":
        p.rows.pop()
    elif damage == "a-only":
        p.rows[-1]["condition"] = "a"
    elif damage == "wrong-margin":
        p.rows[-1]["margin"] += 1
    elif damage == "wrong-order":
        p.rows[-1]["order"] = "other"
    elif damage == "wrong-letters":
        p.rows[-1]["letters"] = {"incumbent": "A", "alternative": "B"}
    elif damage == "wrong-hash":
        p.rows[-1]["sha256"] = "0" * 64
    else:
        p.rows[-1] = deepcopy(p.rows[-2])
    with pytest.raises(ValueError):
        run(p)
    assert not p.root.exists() and not p.loads


def test_complete_fresh_benchmark_then_all_92_d_rows_with_identical_hashes(checkpoint, monkeypatch):
    p = checkpoint
    receipt = run(p)
    n_bench = len(p.chosen) + 4
    assert len(p.loads) == 1 and len(p.calls) == n_bench + 92
    assert [text for text, _ in p.calls[:len(p.chosen)]] == [r["text"] for r in p.chosen]
    assert [spans for _, spans in p.calls[:len(p.chosen)]] == [p.runner._spans(r) for r in p.chosen]
    d = [r for r in p.rows if r["condition"] == "d"]
    assert [text for text, _ in p.calls[n_bench:]] == [r["text"] for r in d]
    scores = p.runner._rows(p.root / "scores_d.jsonl")
    assert len({r["prompt_sha256"] for r in scores}) < 92
    assert len({r["key"] for r in scores}) == 92
    assert {r["condition"] for r in scores} == {"d"}
    for score, context in zip(scores, d, strict=True):
        assert score["margin"] == context["margin"] and score["letters"] == context["letters"]
        expected = 1 if context["order"] == "cur_first" else -1
        assert score["logodds_keep"] == expected
        assert score["logprob_A"] == -1 and score["logprob_B"] == -2
    benchmark = read(p, "benchmark.json")
    assert {m["condition"] for m in benchmark["measurements"]} == {"a", "b", "d"}
    assert all("logprob" not in m and "logodds_keep" not in m for m in benchmark["measurements"] + benchmark["repeats"])
    assert receipt["metrics"]["d_forward_count"] == 92 and receipt["ab_authorized"] is False
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    for name in ("_dependencies", "_new_scorer", "_guard", "gpu_lock"):
        monkeypatch.setattr(p.runner, name, forbidden)
    monkeypatch.setattr(p.runner.checkpoint_x, "_hardware", forbidden)
    assert verify(p) == receipt
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before
    with pytest.raises(FileExistsError):
        run(p)


@pytest.mark.parametrize("failure", ["oom", "nan", "inf", "tokens", "missing-memory", "drift-a", "drift-b", "sanity-cur", "sanity-alt"])
def test_benchmark_failure_never_produces_usable_d_or_runs_d(checkpoint, failure):
    p = checkpoint
    repeats_end = len(p.chosen) + 2

    def hook(scorer, result, text, spans, index):
        if failure == "oom" and index == 1:
            raise RuntimeError("CUDA out of memory")
        if failure in ("nan", "inf") and index == 1:
            result.logprob["A"] = float(failure)
        if failure == "tokens" and index == 1:
            result.n_tokens += 1
        if failure == "missing-memory" and index == 1:
            scorer.last_forward_report["peak_allocated_gib"] = None
        if failure.startswith("drift-") and index == repeats_end:
            result.logprob[failure[-1].upper()] -= 0.001
        if failure == "sanity-cur" and text == "synthetic:cur_first":
            result.logprob = {"A": -0.01, "B": -8.0}
        if failure == "sanity-alt" and text == "synthetic:alt_first":
            result.logprob = {"A": -8.0, "B": -0.01}

    p.hook = hook
    with pytest.raises((ValueError, RuntimeError)):
        run(p)
    assert read(p, "outcome.json")["status"] == "failed"
    assert read(p, "benchmark.json")["ok"] is False
    assert not (p.root / "scores_d.jsonl").exists() and not (p.root / "scores_d.partial.jsonl").exists()
    assert len(p.calls) <= len(p.chosen) + 4
    with pytest.raises(ValueError):
        verify(p)
    with pytest.raises(FileExistsError):
        run(p)


@pytest.mark.parametrize("damage", ["cpu", "cuda:1", "precision", "legacy", "head", "tf32", "model", "revision", "report-gpu", "dependency"])
def test_wrong_device_precision_legacy_or_model_report_stops_before_forward(checkpoint, damage):
    p = checkpoint
    if damage in ("cpu", "cuda:1"):
        p.device = damage
    else:
        key, value = {
            "precision": ("precision", "int8"), "legacy": ("scorer_version", "legacy"),
            "head": ("head_dtype", "torch.bfloat16"), "tf32": ("head_matmul_precision", "tf32"),
            "model": ("model", "other"), "revision": ("revision", "other"),
            "report-gpu": ("gpu_name", "NVIDIA A100-SXM4-80GB"), "dependency": ("transformers_version", "old"),
        }[damage]
        p.report[key] = value
    with pytest.raises(ValueError):
        run(p)
    assert not p.calls and read(p, "outcome.json")["usable_d"] is False
    assert not (p.root / "scores_d.jsonl").exists()


def test_hardware_gate_precedes_weights_and_dependency_gate_precedes_runtime(checkpoint, monkeypatch):
    p = checkpoint

    def bad_hardware():
        raise ValueError("Pinned exact A100 driver required")

    monkeypatch.setattr(p.runner.checkpoint_x, "_hardware", bad_hardware)
    monkeypatch.setattr(p.runner, "_new_scorer", forbidden)
    with pytest.raises(ValueError, match="driver"):
        run(p)
    assert read(p, "outcome.json")["phase"] == "preflight"


def test_dependency_versions_fail_closed_before_weights(checkpoint, monkeypatch):
    p = checkpoint
    monkeypatch.setattr(p.runner, "version", lambda name: "wrong")
    monkeypatch.setattr(p.runner, "_dependencies", p.real_dependencies)
    monkeypatch.setattr(p.runner, "_new_scorer", forbidden)
    monkeypatch.setattr(p.runner.checkpoint_x, "_hardware", forbidden)
    with pytest.raises(ValueError, match="dependencies"):
        run(p)
    assert read(p, "outcome.json")["phase"] == "preflight" and not p.calls


def test_hardware_or_scorer_change_after_benchmark_is_a_stop(checkpoint, monkeypatch):
    p = checkpoint
    calls = []

    def hardware():
        calls.append(True)
        if len(calls) == 2:
            raise ValueError("GPU changed after benchmark")
        return dict(p.runner.checkpoint_x.GPU)

    monkeypatch.setattr(p.runner.checkpoint_x, "_hardware", hardware)
    with pytest.raises(ValueError, match="changed"):
        run(p)
    assert read(p, "benchmark.json")["ok"] is True
    assert not (p.root / "scores_d.partial.jsonl").exists()
    assert read(p, "outcome.json")["usable_d"] is False


def test_partial_d_is_explicitly_failed_unusable_and_cannot_resume(checkpoint):
    p = checkpoint
    n_bench = len(p.chosen) + 4

    def hook(scorer, result, text, spans, index):
        if index == n_bench + 4:
            raise RuntimeError("CUDA out of memory")

    p.hook = hook
    with pytest.raises(RuntimeError, match="memory"):
        run(p)
    outcome = read(p, "outcome.json")
    assert outcome["status"] == "failed" and outcome["n_d_completed"] == 3 and outcome["usable_d"] is False
    assert len(p.runner._rows(p.root / "scores_d.partial.jsonl")) == 3
    assert not (p.root / "scores_d.jsonl").exists() and not (p.root / "receipt.json").exists()
    assert p.runner.check(expected_sha256=DIGEST)["status"] == "failed"
    with pytest.raises(ValueError):
        verify(p)
    previous = list(p.calls)
    with pytest.raises(FileExistsError):
        run(p)
    assert p.calls == previous


def test_interrupted_attempt_is_incomplete_and_read_only(checkpoint):
    p = checkpoint
    p.root.mkdir(parents=True)
    (p.root / "start.json").write_text('{"status":"incomplete"}\n')
    before = (p.root / "start.json").read_bytes()
    assert p.runner.check(expected_sha256=DIGEST)["status"] == "incomplete"
    with pytest.raises(ValueError):
        verify(p)
    with pytest.raises(FileExistsError):
        run(p)
    assert (p.root / "start.json").read_bytes() == before and not p.calls


@pytest.mark.parametrize("damage", ["legacy", "driver", "gpu", "device", "precision", "extremum", "repeat", "drift", "missing-order", "same-order", "sanity"])
def test_portable_replay_semantically_rejects_unqualified_benchmark(checkpoint, damage):
    p = checkpoint
    run(p)
    benchmark = read(p, "benchmark.json")
    if damage == "legacy":
        benchmark["schema"] = "legacy"
    elif damage == "driver":
        benchmark["identity"]["hardware"]["driver"] = "other"
    elif damage == "gpu":
        benchmark["identity"]["hardware"]["name"] = "NVIDIA A100-SXM4-80GB"
    elif damage == "device":
        benchmark["identity"]["device"] = "cpu"
    elif damage == "precision":
        benchmark["identity"]["scorer"]["precision"] = "int8"
    elif damage == "extremum":
        benchmark["measurements"].pop()
    elif damage == "repeat":
        benchmark["repeats"] = benchmark["repeats"][:1]
    elif damage == "drift":
        benchmark["repeat_abs_logprob_difference"]["B"] = 0.1
        benchmark["repeat_max_abs_logprob_difference"] = 0.1
    elif damage == "missing-order":
        benchmark["sanity"].pop()
    elif damage == "same-order":
        benchmark["sanity"][1] = deepcopy(benchmark["sanity"][0])
    else:
        benchmark["sanity"][1]["p_switch"] = 0.89
    save(p.root / "benchmark.json", benchmark)
    rebind_export(p)
    with pytest.raises(ValueError):
        verify(p)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "a", "margin", "letters", "logodds", "raw", "token-count", "stage", "foreign-benchmark", "metrics", "a-file", "symlink", "torn"])
def test_portable_replay_rejects_incomplete_mixed_or_corrupt_d_exports(checkpoint, damage):
    p = checkpoint
    run(p)
    if damage == "metrics":
        receipt = read(p, "receipt.json")
        receipt["metrics"]["forward_seconds"] += 1
        save(p.root / "receipt.json", receipt)
    elif damage == "a-file":
        (p.root / "scores_a.jsonl").write_text("{}\n")
    elif damage == "symlink":
        (p.root / "scores_d.jsonl").unlink()
        (p.root / "scores_d.jsonl").symlink_to(p.root / "scores_d.partial.jsonl")
    elif damage == "torn":
        with (p.root / "scores_d.jsonl").open("ab") as handle:
            handle.write(b'{"broken":')
    else:
        scores = p.runner._rows(p.root / "scores_d.jsonl")
        if damage == "missing":
            scores.pop()
        elif damage == "duplicate":
            scores[-1] = deepcopy(scores[-2])
        elif damage == "a":
            scores[0]["condition"] = "a"
        elif damage == "margin":
            scores[0]["margin"] += 1
        elif damage == "letters":
            scores[0]["letters"] = {"incumbent": "B", "alternative": "A"}
        elif damage == "logodds":
            scores[0]["logodds_keep"] *= -1
        elif damage == "raw":
            scores[0]["logprob_A"] = 0.5
        elif damage == "token-count":
            scores[0]["n_tokens"] += 1
        elif damage == "stage":
            scores[0]["binding"]["stage_sha256"] = "0" * 64
        else:
            scores[0]["benchmark_sha256"] = "0" * 64
        text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in scores)
        (p.root / "scores_d.jsonl").write_text(text)
        (p.root / "scores_d.partial.jsonl").write_text(text)
    rebind_export(p)
    with pytest.raises(ValueError):
        verify(p)


def test_published_strong_synthetic_choice_is_rendered_in_both_orders(checkpoint, monkeypatch):
    p = checkpoint
    rendered = []

    def render(model, messages, *, add_generation_prompt):
        assert model == "qwen" and add_generation_prompt
        rendered.append(messages)
        return messages[0]["content"]

    monkeypatch.setattr(p.runner.chat, "render", render)
    monkeypatch.setattr(p.runner.chat, "encode", lambda model, text: list(text))
    rows = p.real_sanity()
    assert [r["order"] for r in rows] == list(p.runner.ORDERS)
    assert rows[0]["letters"] != rows[1]["letters"]
    for messages in rendered:
        text = messages[0]["content"]
        assert "return n - 1" in text and "return n + 1" in text
        assert "40" in text and "0" in text


def test_cli_requires_authenticated_explicit_exclusive_action(checkpoint, capsys):
    p = checkpoint
    for args in ([], ["--check"], ["--run-d", "--check", "--expect-stage-sha256", DIGEST],
                 ["--run-d", "--condition", "a", "--expect-stage-sha256", DIGEST]):
        with pytest.raises(SystemExit):
            p.runner.main(args)
    assert p.runner.main(["--check", "--expect-stage-sha256", DIGEST]) == 0
    assert json.loads(capsys.readouterr().out)["n_d"] == 92 and not p.root.exists()
