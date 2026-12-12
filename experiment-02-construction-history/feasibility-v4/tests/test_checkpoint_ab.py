"""Fast synthetic a/b checkpoint consumers; no hardware or model is loaded."""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exp02.common import sha256_file, sha256_text


V4 = Path(__file__).resolve().parents[1]
DIGEST = "e" * 64


def forbidden(*args, **kwargs):
    pytest.fail("Read-only action crossed a paid runtime boundary")


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_checkpoint_ab", V4 / "checkpoint_ab.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner.score_inputs, "_BASE", tmp_path)
    pairs, rows = [], []
    for index in range(46):
        pair = {"problem_id": f"problem-{index % 10}", "b_id": f"b-{index}",
                "margin": index % 7 - 3, "target": "near"}
        pairs.append(pair)
        for order in runner.ORDERS:
            for condition in ("a", "b"):
                # Many frozen identities share text, including opposite letter orders.
                text = condition + "x" * ({"a": 100, "b": 120}[condition] + index % 3)
                rows.append({**pair, "condition": condition, "order": order, "incumbent_kind": "A",
                             "letters": ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                                         else {"incumbent": "B", "alternative": "A"}),
                             "text": text, "sha256": sha256_text(text), "n_tokens": len(text),
                             "n_tokens_history": 50,
                             "spans": {"history": [[0, 50]], "history_assistant": [[2, 20]],
                                       "eval": [[50, len(text)]]}})
    manifest = {"pairs": pairs, "contexts_sha256": "c" * 64, "dataset_sha256": "a" * 64,
                "protocol_sha256": "b" * 64, "grade_b_result_sha256": "f" * 64,
                "implementation_sha256": {"feasibility-v4/checkpoint_d.py": "9" * 64}}
    plan = {"manifest_sha256": "1" * 64, "checkpoint_d_receipt_sha256": "2" * 64,
            "review_d_result_sha256": "3" * 64, "scores_d_sha256": "4" * 64,
            "ab_authorized": False}
    report = {"model": runner.d.checkpoint_x.HF_ID, "revision": runner.d.checkpoint_x.HF_REVISION,
              "text_only": True, "precision": "bf16", "quantization": None, "dtype": "torch.bfloat16",
              "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32", "head_matmul_precision": "ieee",
              "gpu_name": runner.d.checkpoint_x.GPU["name"], "torch_version": "2.11.0+cu128",
              "transformers_version": "5.20.2", "flash_linear_attention_version": "0.5.2",
              "linear_attention": "fla.synthetic", "fast_linear_attention": True,
              "causal_convolution": "torch.synthetic", "causal_conv1d": False,
              "allocated_gib": 20.0, "reserved_gib": 21.0, "device_used_gib": 22.0,
              "warnings": ["synthetic load warning"]}
    baseline = {"schema": runner.d.SCHEMA, "run_id": runner.d.RUN_ID, "attempt_id": "d" * 32,
                "ok": True, "binding": runner.d._binding(manifest, plan["manifest_sha256"]),
                "dependencies": dict(runner.DEPENDENCIES),
                "identity": {"hardware": dict(runner.d.checkpoint_x.GPU), "device": "cuda:0", "scorer": deepcopy(report)}}
    baseline_root = runner.d._root()
    baseline_root.mkdir(parents=True)
    save(baseline_root / "benchmark.json", baseline)
    plan["benchmark_d_sha256"] = sha256_file(baseline_root / "benchmark.json")
    sanity = []
    for order in runner.ORDERS:
        text = "synthetic:" + order
        sanity.append({"problem_id": "sanity", "b_id": "sanity", "condition": "synthetic", "order": order,
                       "text": text, "sha256": sha256_text(text), "n_tokens": len(text), "spans": {},
                       "letters": ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                                   else {"incumbent": "B", "alternative": "A"})})
    p = SimpleNamespace(runner=runner, root=runner._root(), rows=rows, manifest=manifest, plan=plan,
                        report=report, device="cuda:0", events=[], calls=[], hook=None, loads=[],
                        baseline_root=baseline_root, sanity=sanity)

    def load(digest):
        if digest != DIGEST:
            raise ValueError("Stage authentication failed")
        return plan, manifest, rows

    class FakeScorer:
        def __init__(self):
            p.events.append("load")
            p.loads.append(True)
            self.load_report = deepcopy(p.report)
            self.device = p.device
            self.gpu_name = self.load_report["gpu_name"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            p.events.append("unload")

        def score(self, text, *, spans):
            p.calls.append((text, deepcopy(spans)))
            values = {"A": -1.0, "B": -2.0}
            if text == "synthetic:cur_first":
                values = {"A": -8.0, "B": -0.01}
            elif text == "synthetic:alt_first":
                values = {"A": -0.01, "B": -8.0}
            result = SimpleNamespace(logprob=values, n_tokens=len(text), span_nll={
                name: {"n_tokens": sum(right - left for left, right in intervals),
                       "mean_nll": 1.0 if intervals else None}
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
            p.events.append("guard")
            (p.root / "thermal.jsonl").write_text('{"gpu_c":40}\n')
            return self

        def __exit__(self, *args):
            p.events.append("guard-exit")

        def stats(self):
            return {"max_gpu_c": 40}

    @contextmanager
    def lock():
        p.events.append("lock")
        yield
        p.events.append("unlock")

    def hardware():
        p.events.append("hardware")
        return dict(runner.d.checkpoint_x.GPU)

    def dependencies():
        p.events.append("dependencies")
        return dict(runner.DEPENDENCIES)

    monkeypatch.setattr(runner.ab_plan, "load_plan", load)
    monkeypatch.setattr(runner, "_sanity_inputs", lambda: deepcopy(sanity))
    monkeypatch.setattr(runner, "_dependencies", dependencies)
    monkeypatch.setattr(runner, "_new_scorer", lambda guard: FakeScorer())
    monkeypatch.setattr(runner, "_guard", lambda path: Guard())
    monkeypatch.setattr(runner, "gpu_lock", lock)
    monkeypatch.setattr(runner, "_hardware", hardware)
    return p


def run(p):
    return p.runner.run_ab(expected_sha256=DIGEST)


def verify(p):
    return p.runner.verify_complete(expected_sha256=DIGEST)


def read(p, name):
    return json.loads((p.root / name).read_text())


def rebind_export(p):
    """Recompute outer hashes to exercise semantic, rather than checksum, rejection."""
    receipt = read(p, "receipt.json")
    receipt["sha256"] = {name: sha256_file(p.root / name) for name in receipt["sha256"]}
    save(p.root / "receipt.json", receipt)
    outcome = read(p, "outcome.json")
    outcome["receipt_sha256"] = sha256_file(p.root / "receipt.json")
    save(p.root / "outcome.json", outcome)


def make_runtime_forbidden(p, monkeypatch):
    for name in ("_dependencies", "_new_scorer", "_guard", "gpu_lock", "_hardware"):
        monkeypatch.setattr(p.runner, name, forbidden)


def test_check_before_run_is_portable_read_only(checkpoint, monkeypatch):
    p = checkpoint
    make_runtime_forbidden(p, monkeypatch)
    before = {path: path.read_bytes() for path in p.baseline_root.iterdir()}
    result = p.runner.check(expected_sha256=DIGEST)
    assert result["n_ab"] == 184 and result["n_a"] == result["n_b"] == 92
    assert result["status"] == "not-started" and result["paid_continuation"] is False
    assert len(result["benchmark_context_keys"]) == 4
    assert not p.root.exists() and not p.events
    assert {path: path.read_bytes() for path in p.baseline_root.iterdir()} == before


@pytest.mark.parametrize("digest", [None, "", "A" * 64, "0" * 64])
def test_authentication_precedes_paid_work_or_attempt(checkpoint, digest):
    p = checkpoint
    with pytest.raises(ValueError):
        p.runner.run_ab(expected_sha256=digest)
    assert not p.root.exists() and not p.events


@pytest.mark.parametrize("damage", ["missing-a", "missing-b", "d", "a-only", "duplicate", "order", "margin", "letters", "prompt", "history", "history-spans"])
def test_all_frozen_ab_cells_and_histories_required_before_spend(checkpoint, damage):
    p = checkpoint
    if damage == "missing-a":
        del p.rows[0]
    elif damage == "missing-b":
        del p.rows[1]
    elif damage == "d":
        p.rows[0]["condition"] = "d"
    elif damage == "a-only":
        for row in p.rows:
            row["condition"] = "a"
    elif damage == "duplicate":
        p.rows[-1] = deepcopy(p.rows[-2])
    elif damage == "order":
        p.rows[0]["order"] = "other"
    elif damage == "margin":
        p.rows[0]["margin"] += 1
    elif damage == "letters":
        p.rows[0]["letters"] = {"incumbent": "B", "alternative": "A"}
    elif damage == "prompt":
        p.rows[0]["sha256"] = "0" * 64
    elif damage == "history":
        p.rows[0]["n_tokens_history"] = 0
    else:
        p.rows[0]["spans"]["history"] = []
    with pytest.raises(ValueError):
        run(p)
    assert not p.root.exists() and not p.events


@pytest.mark.parametrize("grouped", [False, True])
def test_fresh_paid_sequence_all_184_keys_and_both_orders_without_d(checkpoint, monkeypatch, grouped):
    p = checkpoint
    if grouped:
        p.rows.sort(key=lambda row: row["condition"])
    # Loading the same model in another process need not reproduce allocator occupancy.
    p.report.update({"allocated_gib": 19.1, "reserved_gib": 23.0, "device_used_gib": 24.2,
                     "warnings": ["another incidental warning"]})
    baseline_before = {path.name: path.read_bytes() for path in p.baseline_root.iterdir()}
    chosen = p.runner._extrema(p.rows)
    receipt = run(p)
    assert len(p.loads) == 1 and len(p.calls) == 8 + 184
    assert p.events[:5] == ["dependencies", "lock", "guard", "hardware", "load"]
    assert p.events[-3:] == ["unload", "guard-exit", "unlock"]
    assert [text for text, _ in p.calls[:4]] == [row["text"] for row in chosen]
    assert [spans for _, spans in p.calls[:4]] == [p.runner.d._spans(row) for row in chosen]
    longest = p.runner._longest_history(p.rows)
    assert [text for text, _ in p.calls[4:6]] == [longest["text"]] * 2
    assert [text for text, _ in p.calls[6:8]] == [row["text"] for row in p.sanity]
    assert [text for text, _ in p.calls[8:]] == [row["text"] for row in p.rows]
    scores = p.runner.d._rows(p.root / "scores_ab.jsonl")
    assert len(scores) == len({row["key"] for row in scores}) == 184
    assert len({row["prompt_sha256"] for row in scores}) < 184
    assert {row["condition"] for row in scores} == {"a", "b"}
    assert {path.name for path in p.root.iterdir()} == p.runner._FILES
    assert receipt["metrics"]["benchmark_forward_count"] == 8
    assert receipt["metrics"]["ab_forward_count"] == 184
    assert receipt["metrics"]["a_forward_count"] == receipt["metrics"]["b_forward_count"] == 92
    assert receipt["analysis"] == "not-performed" and receipt["paid_continuation"] is False
    for score, context in zip(scores, p.rows, strict=True):
        assert score["logodds_keep"] == (1 if context["order"] == "cur_first" else -1)
        assert (score["logprob_A"], score["logprob_B"]) == (-1.0, -2.0)
        assert score["spans"] == p.runner.d._spans(context)
        assert score["span_nll"]["history"] == {"n_tokens": 50, "mean_nll": 1.0}
        assert score["binding"]["scores_d_sha256"] == p.plan["scores_d_sha256"]
    benchmark = read(p, "benchmark.json")
    assert {metric["condition"] for metric in benchmark["measurements"]} == {"a", "b"}
    assert all("logprob" not in metric and "logodds_keep" not in metric
               for metric in benchmark["measurements"] + benchmark["repeats"])
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    make_runtime_forbidden(p, monkeypatch)
    assert verify(p) == receipt
    assert p.runner.check(expected_sha256=DIGEST)["status"] == "complete"
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before
    assert {path.name: path.read_bytes() for path in p.baseline_root.iterdir()} == baseline_before
    with pytest.raises(FileExistsError):
        run(p)
    assert len(p.calls) == 192


@pytest.mark.parametrize("failure", ["oom", "nan", "inf", "tokens", "memory", "empty-history", "drift-a", "drift-b", "sanity-cur", "sanity-alt"])
def test_benchmark_failures_never_score_or_publish_ab(checkpoint, failure):
    p = checkpoint

    def hook(scorer, result, text, spans, index):
        if failure == "oom" and index == 1:
            raise RuntimeError("CUDA out of memory")
        if failure in ("nan", "inf") and index == 1:
            result.logprob["A"] = float(failure)
        if failure == "tokens" and index == 1:
            result.n_tokens += 1
        if failure == "memory" and index == 1:
            scorer.last_forward_report["peak_allocated_gib"] = None
        if failure == "empty-history" and index == 1:
            result.span_nll["history"]["n_tokens"] = 0
        if failure.startswith("drift-") and index == 6:
            result.logprob[failure[-1].upper()] -= 0.001
        if failure == "sanity-cur" and text == "synthetic:cur_first":
            result.logprob = {"A": -0.01, "B": -8.0}
        if failure == "sanity-alt" and text == "synthetic:alt_first":
            result.logprob = {"A": -8.0, "B": -0.01}

    p.hook = hook
    with pytest.raises((ValueError, RuntimeError)):
        run(p)
    assert read(p, "benchmark.json")["ok"] is False
    assert read(p, "outcome.json")["usable_ab"] is False
    assert not (p.root / "scores_ab.partial.jsonl").exists()
    assert not (p.root / "scores_ab.jsonl").exists()
    previous = list(p.calls)
    with pytest.raises(ValueError):
        verify(p)
    with pytest.raises(ValueError):
        p.runner.check(expected_sha256=DIGEST)
    with pytest.raises(FileExistsError):
        run(p)
    assert len(p.calls) <= 8 and p.calls == previous


@pytest.mark.parametrize("damage", ["cpu", "cuda:1", "precision", "legacy", "head", "tf32", "model", "revision", "gpu", "dependency", "backend"])
def test_wrong_actual_device_or_scorer_identity_never_forwards(checkpoint, damage):
    p = checkpoint
    if damage in ("cpu", "cuda:1"):
        p.device = damage
    else:
        key, value = {
            "precision": ("precision", "int8"), "legacy": ("scorer_version", "legacy"),
            "head": ("head_dtype", "torch.bfloat16"), "tf32": ("head_matmul_precision", "tf32"),
            "model": ("model", "other"), "revision": ("revision", "other"),
            "gpu": ("gpu_name", "other GPU"), "dependency": ("transformers_version", "other"),
            "backend": ("linear_attention", "other.backend"),
        }[damage]
        p.report[key] = value
    with pytest.raises(ValueError):
        run(p)
    assert not p.calls and read(p, "outcome.json")["usable_ab"] is False


def test_dependencies_fail_before_hardware_or_weights(checkpoint, monkeypatch):
    p = checkpoint

    def unpinned():
        raise ValueError("Pinned scoring dependencies required")

    monkeypatch.setattr(p.runner, "_dependencies", unpinned)
    monkeypatch.setattr(p.runner, "_new_scorer", forbidden)
    monkeypatch.setattr(p.runner, "_hardware", forbidden)
    with pytest.raises(ValueError, match="dependencies"):
        run(p)
    assert read(p, "outcome.json")["phase"] == "preflight" and not p.calls


def test_wrong_driver_rejected_before_weights(checkpoint, monkeypatch):
    p = checkpoint

    def wrong_driver():
        raise ValueError("Pinned A100 driver required")

    monkeypatch.setattr(p.runner, "_hardware", wrong_driver)
    monkeypatch.setattr(p.runner, "_new_scorer", forbidden)
    with pytest.raises(ValueError, match="driver"):
        run(p)
    assert not p.calls and read(p, "outcome.json")["phase"] == "preflight"


@pytest.mark.parametrize("after_benchmark", [True, False])
def test_identity_change_after_gate_or_scoring_is_a_stop(checkpoint, monkeypatch, after_benchmark):
    p = checkpoint
    calls = []

    def hardware():
        calls.append(True)
        if len(calls) == (2 if after_benchmark else 3):
            raise ValueError("Scorer hardware changed")
        return dict(p.runner.d.checkpoint_x.GPU)

    monkeypatch.setattr(p.runner, "_hardware", hardware)
    with pytest.raises(ValueError, match="changed"):
        run(p)
    assert read(p, "benchmark.json")["ok"] is True
    assert len(p.calls) == (8 if after_benchmark else 192)
    assert not (p.root / "scores_ab.jsonl").exists() and not (p.root / "receipt.json").exists()


@pytest.mark.parametrize("interrupt", [RuntimeError, KeyboardInterrupt])
def test_partial_attempt_remains_durable_unusable_and_never_resumes(checkpoint, interrupt):
    p = checkpoint

    def hook(scorer, result, text, spans, index):
        if index == 12:
            raise interrupt("interrupted fourth cell")

    p.hook = hook
    with pytest.raises(interrupt):
        run(p)
    outcome = read(p, "outcome.json")
    assert outcome["status"] == "failed" and outcome["n_ab_completed"] == 3
    assert outcome["usable_ab"] is False
    assert len(p.runner.d._rows(p.root / "scores_ab.partial.jsonl")) == 3
    assert not (p.root / "scores_ab.jsonl").exists() and not (p.root / "receipt.json").exists()
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    previous = list(p.calls)
    with pytest.raises(ValueError):
        verify(p)
    with pytest.raises(ValueError):
        p.runner.check(expected_sha256=DIGEST)
    with pytest.raises(FileExistsError):
        run(p)
    assert p.calls == previous
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


def test_crashed_attempt_and_torn_ledger_are_never_consumed_or_restarted(checkpoint):
    p = checkpoint
    p.root.mkdir(parents=True)
    save(p.root / "start.json", {"status": "incomplete"})
    (p.root / "scores_ab.partial.jsonl").write_bytes(b'{"torn":')
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    with pytest.raises(ValueError):
        verify(p)
    with pytest.raises(ValueError):
        p.runner.check(expected_sha256=DIGEST)
    with pytest.raises(FileExistsError):
        run(p)
    assert not p.events
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


@pytest.mark.parametrize("damage", ["hash", "d-stage", "d-schema", "d-failed"])
def test_read_only_check_rejects_changed_prior_d_benchmark_before_attempt(checkpoint, damage):
    p = checkpoint
    path = p.baseline_root / "benchmark.json"
    baseline = json.loads(path.read_text())
    if damage == "hash":
        baseline["identity"]["scorer"]["allocated_gib"] += 1
    elif damage == "d-stage":
        baseline["binding"]["stage_sha256"] = "0" * 64
    elif damage == "d-schema":
        baseline["schema"] = "other"
    else:
        baseline["ok"] = False
    save(path, baseline)
    if damage != "hash":
        p.plan["benchmark_d_sha256"] = sha256_file(path)
    with pytest.raises(ValueError):
        p.runner.check(expected_sha256=DIGEST)
    assert not p.root.exists() and not p.events


@pytest.mark.parametrize("damage", ["schema", "attempt", "binding", "driver", "backend", "device", "head", "extremum", "d-extremum", "repeat", "drift", "sanity-order", "sanity-probability", "history-count"])
def test_portable_semantic_replay_rejects_unqualified_benchmark(checkpoint, damage):
    p = checkpoint
    run(p)
    benchmark = read(p, "benchmark.json")
    if damage == "schema":
        benchmark["schema"] = "legacy"
    elif damage == "attempt":
        benchmark["attempt_id"] = "0" * 32
    elif damage == "binding":
        benchmark["binding"]["review_d_result_sha256"] = "0" * 64
    elif damage == "driver":
        benchmark["identity"]["hardware"]["driver"] = "other"
    elif damage == "backend":
        benchmark["identity"]["scorer"]["linear_attention"] = "other"
    elif damage == "device":
        benchmark["identity"]["device"] = "cpu"
    elif damage == "head":
        benchmark["identity"]["scorer"]["head_matmul_precision"] = "tf32"
    elif damage == "extremum":
        benchmark["measurements"].pop()
    elif damage == "d-extremum":
        benchmark["measurements"][0]["condition"] = "d"
    elif damage == "repeat":
        benchmark["repeats"] = benchmark["repeats"][:1]
    elif damage == "drift":
        benchmark["repeat_abs_logprob_difference"]["B"] = 0.1
        benchmark["repeat_max_abs_logprob_difference"] = 0.1
    elif damage == "sanity-order":
        benchmark["sanity"][1] = deepcopy(benchmark["sanity"][0])
    elif damage == "sanity-probability":
        benchmark["sanity"][1]["p_switch"] = 0.89
    else:
        benchmark["measurements"][0]["span_token_counts"]["history"] = 0
    save(p.root / "benchmark.json", benchmark)
    # Scores must reference the modified benchmark to reach its semantic replay gates.
    scores = p.runner.d._rows(p.root / "scores_ab.jsonl")
    for score in scores:
        score["benchmark_sha256"] = sha256_file(p.root / "benchmark.json")
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in scores)
    (p.root / "scores_ab.jsonl").write_text(text)
    (p.root / "scores_ab.partial.jsonl").write_text(text)
    rebind_export(p)
    with pytest.raises(ValueError):
        verify(p)


@pytest.mark.parametrize("damage", ["missing-a", "missing-b", "duplicate", "d", "margin", "letters", "signed-odds", "raw", "history", "history-count", "span-nll", "spans", "stage", "foreign-attempt", "foreign-benchmark", "metrics", "partial", "torn", "extra", "symlink", "outcome", "receipt-hash"])
def test_portable_replay_rejects_incomplete_foreign_or_tampered_export(checkpoint, damage):
    p = checkpoint
    run(p)
    if damage == "metrics":
        receipt = read(p, "receipt.json")
        receipt["metrics"]["forward_seconds"] += 1
        save(p.root / "receipt.json", receipt)
    elif damage == "extra":
        (p.root / "scores_d.jsonl").write_text("{}\n")
    elif damage == "symlink":
        (p.root / "scores_ab.jsonl").unlink()
        (p.root / "scores_ab.jsonl").symlink_to(p.root / "scores_ab.partial.jsonl")
    elif damage == "partial":
        with (p.root / "scores_ab.partial.jsonl").open("a") as handle:
            handle.write("{}\n")
    elif damage == "torn":
        with (p.root / "scores_ab.jsonl").open("ab") as handle:
            handle.write(b'{"broken":')
    elif damage in ("outcome", "receipt-hash"):
        outcome = read(p, "outcome.json")
        outcome["status" if damage == "outcome" else "receipt_sha256"] = "failed" if damage == "outcome" else "0" * 64
        save(p.root / "outcome.json", outcome)
    else:
        scores = p.runner.d._rows(p.root / "scores_ab.jsonl")
        if damage == "missing-a":
            del scores[0]
        elif damage == "missing-b":
            del scores[1]
        elif damage == "duplicate":
            scores[-1] = deepcopy(scores[-2])
        elif damage == "d":
            scores[0]["condition"] = "d"
        elif damage == "margin":
            scores[0]["margin"] += 1
        elif damage == "letters":
            scores[0]["letters"] = {"incumbent": "B", "alternative": "A"}
        elif damage == "signed-odds":
            scores[0]["logodds_keep"] *= -1
        elif damage == "raw":
            scores[0]["logprob_A"] = 0.5
        elif damage == "history":
            scores[0]["n_tokens_history"] = 0
        elif damage == "history-count":
            scores[0]["measurement"]["span_token_counts"]["history"] = 0
        elif damage == "span-nll":
            scores[0]["span_nll"]["history"]["mean_nll"] = -1
        elif damage == "spans":
            scores[0]["spans"]["history"] = [[0, 49]]
        elif damage == "stage":
            scores[0]["binding"]["stage_sha256"] = "0" * 64
        elif damage == "foreign-attempt":
            scores[0]["attempt_id"] = "0" * 32
        else:
            scores[0]["benchmark_sha256"] = "0" * 64
        text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in scores)
        (p.root / "scores_ab.jsonl").write_text(text)
        (p.root / "scores_ab.partial.jsonl").write_text(text)
    if damage not in ("outcome", "receipt-hash"):
        rebind_export(p)
    with pytest.raises(ValueError):
        verify(p)
    with pytest.raises(ValueError):
        p.runner.check(expected_sha256=DIGEST)


@pytest.mark.parametrize("lineage", ["manifest_sha256", "checkpoint_d_receipt_sha256", "review_d_result_sha256", "benchmark_d_sha256", "scores_d_sha256"])
def test_complete_export_cannot_be_rebound_to_other_d_lineage(checkpoint, lineage):
    p = checkpoint
    run(p)
    p.plan[lineage] = "0" * 64
    with pytest.raises(ValueError):
        verify(p)


def test_cli_requires_explicit_exclusive_action_and_trusted_digest(checkpoint, capsys):
    p = checkpoint
    for args in ([], ["--check"], ["--run-ab", "--check", "--expect-stage-sha256", DIGEST],
                 ["--run-d", "--expect-stage-sha256", DIGEST],
                 ["--run-ab", "--condition", "a", "--expect-stage-sha256", DIGEST]):
        with pytest.raises(SystemExit):
            p.runner.main(args)
    assert p.runner.main(["--check", "--expect-stage-sha256", DIGEST]) == 0
    assert json.loads(capsys.readouterr().out)["n_ab"] == 184
    assert not p.root.exists() and not p.events


def test_invalid_history_diagnostics_stop_at_first_cell_not_after_paid_roster(checkpoint):
    p = checkpoint

    def hook(scorer, result, text, spans, index):
        if index == 9:
            result.span_nll["history"]["mean_nll"] = -1

    p.hook = hook
    with pytest.raises(ValueError, match="diagnostics"):
        run(p)
    assert len(p.calls) == 9
    assert read(p, "outcome.json")["n_ab_completed"] == 0
    assert (p.root / "scores_ab.partial.jsonl").read_bytes() == b""
    assert not (p.root / "scores_ab.jsonl").exists()


def test_explicit_paid_cli_and_portable_verify_cli_use_the_same_export(checkpoint, monkeypatch, capsys):
    p = checkpoint
    assert p.runner.main(["--run-ab", "--expect-stage-sha256", DIGEST]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["n_ab"] == 184
    make_runtime_forbidden(p, monkeypatch)
    assert p.runner.main(["--verify-complete", "--expect-stage-sha256", DIGEST]) == 0
    assert json.loads(capsys.readouterr().out) == receipt


def test_repeats_exercise_longest_history_not_just_longest_total_prompt(checkpoint):
    p = checkpoint
    history_row = p.rows[0]
    history_row["n_tokens_history"] = 80
    history_row["spans"]["history"] = [[0, 80]]
    history_row["spans"]["eval"] = [[80, history_row["n_tokens"]]]
    assert history_row["n_tokens"] < max(row["n_tokens"] for row in p.rows)
    run(p)
    repeats = read(p, "benchmark.json")["repeats"]
    assert [metric["key"] for metric in repeats] == [p.runner.d._key(history_row)] * 2
    assert all(metric["n_tokens_history"] == 80 for metric in repeats)
