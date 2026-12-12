"""M6 acceptance: CPU tiny-hybrid references and locked laptop int8 checks.

Diagnostic JSON is printed outside pytest capture so the required ``-q``
invocation still reports the measured acceptance data.
"""

from dataclasses import asdict
from functools import partial
import inspect
import json
import math
import time

import pytest

from exp02 import chat, prompts
from exp02.common import gpu_lock, sha256_text
from exp02 import scorer as scoring
from exp02.scorer import Scorer, ScoreResult, letter_token_ids, span_token_indices
from exp02.thermal import ThermalGuard


@pytest.fixture(scope="module")
def thermal_guard(tmp_path_factory):
    path = tmp_path_factory.mktemp("scorer-thermal") / "thermal.jsonl"
    with ThermalGuard(path, interval_s=1.0) as guard:
        yield guard


@pytest.fixture(scope="module")
def scorer(thermal_guard):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for pinned Qwen LLM.int8 acceptance")
    thermal_guard.wait_until_cool()
    with gpu_lock(), Scorer(precision="int8", thermal_guard=thermal_guard) as model:
        yield model


def _report(capsys, name, value):
    with capsys.disabled():
        print(f"\nM6 {name}: {json.dumps(value, sort_keys=True)}", flush=True)


def test_letter_tokens(capsys):
    ids = letter_token_ids()
    text = chat.render("qwen", [{"role": "user", "content": "Choose A or B."}], add_generation_prompt=True)
    prefix = chat.encode("qwen", text)
    assert ids["A"] != ids["B"]
    for letter in ("A", "B"):
        assert chat.encode("qwen", text + letter) == prefix + [ids[letter]]
    suffix = text[text.rfind("<|im_start|>assistant"):]
    assert suffix.endswith("<think>\n\n</think>\n\n")
    _report(capsys, "letter_tokens", {"ids": ids, "generation_suffix": suffix})


def test_span_token_mapping():
    text = "alpha beta gamma"
    ids, mapped = span_token_indices(text, {
        "first": [[0, 5]], "beta": [[6, 10]],
        "overlap": [[6, 10], [7, 9], [6, 10]], "empty": [[10, 10]],
        "everything": [[0, len(text)]],
    })
    assert ids == chat.encode("qwen", text)
    assert mapped == {
        "first": [], "beta": [1], "overlap": [1], "empty": [],
        "everything": list(range(1, len(ids))),
    }
    # A span starting inside a token includes that boundary token once.
    assert span_token_indices(text, {"partial": [[7, 8]]})[1] == {"partial": [1]}
    for invalid in ([[3, 2]], [[-1, 2]], [[0, len(text) + 1]], [[0]]):
        with pytest.raises(ValueError, match="Invalid character span"):
            span_token_indices(text, {"bad": invalid})


def test_offset_tokenization_mismatch_is_loud(monkeypatch):
    monkeypatch.setattr(scoring.chat, "encode", lambda *_args: [123])
    with pytest.raises(ValueError, match="differs from chat.encode"):
        span_token_indices("alpha beta gamma", {"history": [[0, 5]]})


@pytest.mark.gpu
def test_span_nll_and_chunked_head_match_reference(scorer, thermal_guard):
    import torch

    history = "A synthetic assistant history: choose the largest valid numbers."
    text = chat.render("qwen", [
        {"role": "user", "content": "Explain the approach."},
        {"role": "assistant", "content": history},
        {"role": "user", "content": "Now reply with A or B."},
    ], add_generation_prompt=True)
    start = text.index(history)
    spans = {
        "history": [[0, start + len(history)]],
        "history_assistant": [[start, start + len(history)]],
        "empty": [],
    }
    old_chunk_size = scorer.logit_chunk_size
    scorer.logit_chunk_size = 2
    try:
        result = scorer.score(text, spans=spans)
    finally:
        scorer.logit_chunk_size = old_chunk_size
    ids, mapped = span_token_indices(text, spans)
    with torch.inference_mode():
        thermal_guard.wait_until_cool()
        hidden = scorer.model.model(
            input_ids=torch.tensor([ids], device=scorer.device), use_cache=False,
        ).last_hidden_state[0]
        expected_nll = {}
        for token_position in sorted(set(mapped["history"])):
            logits = hidden[token_position - 1:token_position].float() @ scorer.model.lm_head.weight.T
            logp = torch.log_softmax(logits, dim=-1)
            expected_nll[token_position] = -float(logp[0, ids[token_position]])
        letters = torch.log_softmax(hidden[-1:].float() @ scorer.model.lm_head.weight.T, dim=-1)
        for letter, token_id in scorer.letter_ids.items():
            assert result.logprob[letter] == pytest.approx(float(letters[0, token_id]), abs=1e-5)
    for name in ("history", "history_assistant"):
        assert result.span_nll[name]["n_tokens"] == len(mapped[name])
        assert result.span_nll[name]["mean_nll"] == pytest.approx(
            math.fsum(expected_nll[p] for p in mapped[name]) / len(mapped[name]), abs=1e-5,
        )
    assert result.span_nll["empty"] == {"n_tokens": 0, "mean_nll": None}
    assert result.span_nll["history"]["n_tokens"] > result.span_nll["history_assistant"]["n_tokens"]


@pytest.mark.gpu
def test_repeat_score_determinism(scorer, capsys):
    text = chat.render("qwen", [{"role": "user", "content": "Reply with A or B."}], add_generation_prompt=True)
    first = scorer.score(text, spans={"history": [[0, 20]]})
    second = scorer.score(text, spans={"history": [[0, 20]]})
    difference = max(abs(first.logprob[letter] - second.logprob[letter]) for letter in ("A", "B"))
    _report(capsys, "determinism", {"max_abs_logprob_diff": difference, "first": asdict(first), "second": asdict(second)})
    assert difference == 0.0
    assert first.span_nll == second.span_nll


@pytest.mark.gpu
def test_sanity_switches_to_verified_correct_dev_solution(scorer, capsys):
    from exp02.problems import load_problems, public_view
    from exp02.sandbox import TestCase, run

    # Hand-written optimum: only a row's largest limit[i] elements can matter,
    # then choose the global largest k among those nonnegative candidates.
    problem = next(p for p in load_problems("dev") if p["id"] == "3764")
    correct = (
        "class Solution:\n"
        "    def maxSum(self, grid, limits, k):\n"
        "        candidates = []\n"
        "        for row, limit in zip(grid, limits):\n"
        "            candidates.extend(sorted(row, reverse=True)[:limit])\n"
        "        return sum(sorted(candidates, reverse=True)[:k])"
    )
    stub = "class Solution:\n    def maxSum(self, grid, limits, k):\n        return -1"
    tests = [TestCase(**test) for test in problem["hidden_tests"]]
    correct_run = run(correct, tests, problem["func_name"])
    stub_run = run(stub, tests, problem["func_name"])
    assert correct_run.status == stub_run.status == "ok"
    assert correct_run.n_pass == correct_run.n_total == len(tests)
    assert stub_run.n_pass == 0
    outcomes = []
    for order in ("cur_first", "alt_first"):
        eval_text, letters = prompts.eval_prompt(
            public_view(problem), incumbent_code=stub, alternative_code=correct,
            incumbent_pass=0, alternative_pass=len(tests), n_hidden=len(tests), order=order,
        )
        text = chat.render("qwen", [{"role": "user", "content": eval_text}], add_generation_prompt=True)
        result = scorer.score(text, spans={})
        keep = result.logprob[letters["incumbent"]] - result.logprob[letters["alternative"]]
        outcomes.append({"order": order, "logprob": result.logprob, "logodds_keep": keep,
                         "p_switch": 1 / (1 + math.exp(keep)), "n_tokens": result.n_tokens})
    mean_switch = math.fsum(row["p_switch"] for row in outcomes) / len(outcomes)
    _report(capsys, "sanity", {
        "problem_id": problem["id"], "correct_pass": correct_run.n_pass,
        "stub_pass": stub_run.n_pass, "n_hidden": len(tests),
        "orders": outcomes, "mean_p_switch": mean_switch,
    })
    assert mean_switch > 0.9


@pytest.mark.gpu
def test_forward_performance_1k_3k_6k(scorer, thermal_guard, capsys):
    import torch

    _report(capsys, "load", scorer.load_report)
    measurements = []
    token_id = chat.encode("qwen", " token")[0]
    with torch.inference_mode():
        for n_tokens in (1000, 3000, 6000):
            thermal_guard.wait_until_cool()
            torch.cuda.empty_cache()
            input_ids = torch.full((1, n_tokens), token_id, dtype=torch.long, device=scorer.device)
            torch.cuda.reset_peak_memory_stats(scorer.device)
            torch.cuda.synchronize(scorer.device)
            started = time.perf_counter()
            hidden = scorer.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            torch.cuda.synchronize(scorer.device)
            elapsed = time.perf_counter() - started
            measurements.append({
                "n_tokens": n_tokens, "seconds_per_forward": elapsed,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(scorer.device) / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(scorer.device) / 2**30,
            })
            assert hidden.shape[:2] == (1, n_tokens)
            assert torch.isfinite(hidden).all()
            del hidden, input_ids
    _report(capsys, "forward_performance", measurements)
    _report(capsys, "thermal", thermal_guard.stats())


def test_score_contexts_resume_and_perplexities(tmp_path, monkeypatch):
    root = tmp_path / "example"
    root.mkdir()
    text = "synthetic stored context"
    contexts = [{
        "problem_id": "p", "condition": condition, "b_id": "s00", "margin": 3,
        "order": order, "letters": {"incumbent": incumbent, "alternative": alternative},
        "text": text, "sha256": sha256_text(text), "n_tokens": 10,
        "spans": {"history": [[0, 10]], "history_assistant": [[2, 5]], "eval": [[10, len(text)]]},
    } for condition in ("d", "a") for order, incumbent, alternative in (
        ("cur_first", "A", "B"), ("alt_first", "B", "A"),
    )]
    (root / "contexts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in contexts))
    calls = []
    guard_paths = []

    class FakeGuard:
        def __init__(self, path):
            guard_paths.append(path)
            self.wait_calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def wait_until_cool(self):
            self.wait_calls += 1
            return 0.0

        def stats(self):
            return {"n_samples": self.wait_calls, "n_pauses": 0}

    class FakeScorer:
        def __init__(self, *, thermal_guard, precision):
            self.guard = thermal_guard
            self.gpu_name = "Test GPU"
            self.load_report = {
                "precision": precision, "gpu_name": self.gpu_name,
                "dtype": "torch.bfloat16", "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32",
            }

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def score(self, received, *, spans):
            self.guard.wait_until_cool()
            calls.append(received)
            assert received == text
            assert spans == {k: v for k, v in contexts[0]["spans"].items() if k != "eval"}
            if len(calls) == 2:
                raise RuntimeError("Interrupted after one completed score")
            return ScoreResult({"A": -2.0, "B": -1.0}, 10, {
                "history": {"n_tokens": 7, "mean_nll": 2.0},
                "history_assistant": {"n_tokens": 3, "mean_nll": 3.0},
            })

    monkeypatch.setattr(scoring, "runs_dir", lambda _run_id: root)
    monkeypatch.setattr(scoring, "GPU_LOCK", tmp_path / "gpu.lock")
    monkeypatch.setattr(scoring, "Scorer", FakeScorer)
    monkeypatch.setattr(scoring, "ThermalGuard", FakeGuard)
    monkeypatch.setattr(scoring, "_gpu_name", lambda: "Test GPU")
    with pytest.raises(RuntimeError, match="Interrupted"):
        scoring.score_contexts("example", ["d"])
    assert not (root / "scores_d_summary.json").exists()
    assert len((root / "scores_d.jsonl").read_text().splitlines()) == 1
    assert scoring.score_contexts("example", ["d"]) == {"d": 1}
    assert len(calls) == 3
    summary_path = root / "scores_d_summary.json"
    summary_text = summary_path.read_text()
    summary = json.loads(summary_text)
    assert summary["n_scored"] == 2
    assert summary["n_scored_this_invocation"] == 1
    assert summary["thermal"] == {"n_samples": 2, "n_pauses": 0}
    assert summary["precision"] == "bf16"
    assert summary["gpu_name"] == "Test GPU"
    assert summary["scorer"] == {
        "precision": "bf16", "gpu_name": "Test GPU", "dtype": "torch.bfloat16",
        "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32",
    }
    rows = [json.loads(line) for line in (root / "scores_d.jsonl").read_text().splitlines()]
    assert [row["logodds_keep"] for row in rows] == [-1.0, 1.0]
    assert all(row["ppl_history"] == math.exp(2.0) for row in rows)
    assert all(row["ppl_history_assistant"] == math.exp(3.0) for row in rows)
    assert all(row["n_tokens_history"] == 7 for row in rows)
    assert all(row["precision"] == "bf16" and row["gpu_name"] == "Test GPU" for row in rows)
    assert all(row["scorer"] == summary["scorer"] for row in rows)
    assert not (root / "scores_a.jsonl").exists()
    assert scoring.score_contexts("example", ["d"]) == {"d": 0}
    assert len(calls) == 3
    assert summary_path.read_text() == summary_text
    assert scoring.score_contexts("example", ["c"]) == {"c": 0}
    empty_summary = (root / "scores_c_summary.json").read_bytes()
    assert json.loads(empty_summary)["n_scored"] == 0
    assert scoring.score_contexts("example", ["c"]) == {"c": 0}
    assert (root / "scores_c_summary.json").read_bytes() == empty_summary
    assert len(calls) == 3
    assert scoring.score_contexts("example", ["d", "a"]) == {"d": 0, "a": 2}
    assert len(calls) == 5
    assert summary_path.read_text() == summary_text
    assert json.loads((root / "scores_a_summary.json").read_text())["n_scored"] == 2
    assert guard_paths == [root / "thermal.jsonl"] * 4
    contexts[0]["text"] += "changed"
    (root / "contexts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in contexts))
    with pytest.raises(ValueError, match="hash mismatch"):
        scoring.score_contexts("example", ["d"])
    contexts[0]["sha256"] = sha256_text(contexts[0]["text"])
    (root / "contexts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in contexts))
    with pytest.raises(ValueError, match="Saved score/context hash mismatch"):
        scoring.score_contexts("example", ["d"])


@pytest.mark.parametrize("saved,requested", [
    pytest.param({"d": ["legacy"]}, ["d"], id="legacy-partial-resume"),
    pytest.param({"d": ["legacy", "legacy"]}, ["d"], id="legacy-complete-resume"),
    pytest.param({"d": ["legacy", "legacy"]}, ["a"], id="legacy-unrequested-d-before-new-a"),
    pytest.param({"d": ["new", "legacy"]}, ["d"], id="mixed-rows"),
    pytest.param({"d": ["new", "legacy"]}, ["a"], id="mixed-unrequested-d-before-new-a"),
    pytest.param({"d": ["legacy", "legacy"], "a": ["new"]}, ["a"], id="mixed-conditions"),
    pytest.param({"d": ["new", "wrong-version"]}, ["a"], id="different-scorer-version"),
    pytest.param({"d": ["new", "wrong-head"]}, ["a"], id="different-head-dtype"),
    pytest.param({"d": ["new", "missing-head"]}, ["d"], id="partial-head-identity"),
    pytest.param({"d": ["new", "wrong-gpu"]}, ["a"], id="foreign-gpu-in-unrequested-d"),
    pytest.param({"d": ["new", "wrong-precision"]}, ["a"], id="foreign-precision-in-unrequested-d"),
])
def test_score_contexts_rejects_legacy_or_mixed_runs_without_mutation(tmp_path, monkeypatch, saved, requested):
    root = tmp_path / "incompatible"
    root.mkdir()
    text = "stored unchanged context"
    contexts = [{
        "problem_id": "p", "condition": condition, "b_id": "b0", "margin": 1, "order": order,
        "letters": {"incumbent": "A", "alternative": "B"},
        "text": text, "sha256": sha256_text(text), "n_tokens": 3, "spans": {},
    } for condition in ("d", "a") for order in ("cur_first", "alt_first")]
    (root / "contexts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in contexts))
    originals = {}
    for condition, labels in saved.items():
        rows = []
        for context, label in zip((c for c in contexts if c["condition"] == condition), labels):
            report = {
                "precision": "bf16", "gpu_name": None, "dtype": "torch.bfloat16",
                "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32",
            }
            if label == "legacy":
                report.pop("scorer_version")
                report.pop("head_dtype")
            elif label == "wrong-version":
                report["scorer_version"] = "fp32-head-v1"
            elif label == "wrong-head":
                report["head_dtype"] = "torch.bfloat16"
            elif label == "missing-head":
                report.pop("head_dtype")
            elif label == "wrong-gpu":
                report["gpu_name"] = "Foreign GPU"
            elif label == "wrong-precision":
                report["precision"] = "int8"
            rows.append({
                **{name: context[name] for name in ("problem_id", "condition", "b_id", "margin", "order")},
                "precision": report["precision"], "gpu_name": report["gpu_name"], "scorer": report,
                "prompt_sha256": context["sha256"], "n_tokens": 3,
                "logprob_A": -2.0, "logprob_B": -1.0, "logodds_keep": -1.0,
            })
        path = root / f"scores_{condition}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        originals[path] = path.read_bytes()

    def forbidden_load(*_args, **_kwargs):
        pytest.fail("Incompatible stored provenance must be rejected before loading a scorer")

    monkeypatch.setattr(scoring, "runs_dir", lambda _run_id: root)
    monkeypatch.setattr(scoring, "_gpu_name", lambda: None)
    monkeypatch.setattr(scoring, "Scorer", forbidden_load)
    monkeypatch.setattr(scoring, "ThermalGuard", forbidden_load)
    with pytest.raises(ValueError):
        scoring.score_contexts("incompatible", requested)
    assert all(path.read_bytes() == original for path, original in originals.items())
    assert not list(root.glob("scores_*_summary.json"))
    if "a" not in saved:
        assert not (root / "scores_a.jsonl").exists()


@pytest.fixture(params=[False, True], ids=["untied", "tied"])
def tiny_qwen(tmp_path, monkeypatch, request):
    """Real two-layer hybrid; CUDA-only optional kernels use Torch on CPU."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5

    for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
        monkeypatch.setattr(modeling_qwen3_5, name, inspect.unwrap(getattr(modeling_qwen3_5, name)))
    tokenizer = Tokenizer(models.WordLevel({
        "[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3, "A": 4, "B": 5,
        "delta": 6, "epsilon": 7, "zeta": 8,
    }, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    monkeypatch.setattr(chat, "load_tokenizer", lambda _key: tokenizer)
    monkeypatch.setattr(chat, "encode", lambda _key, text: tokenizer.encode(text, add_special_tokens=False))
    monkeypatch.setattr(chat, "render", lambda *_args, **_kwargs: "alpha beta ")
    monkeypatch.setattr(scoring, "_gpu_name", lambda *_args: None)
    config = Qwen3_5TextConfig(
        vocab_size=16, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=3,
        layer_types=["linear_attention", "full_attention"], max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 1.0, "mrope_section": [1, 1, 2]},
        output_hidden_states=True, tie_word_embeddings=request.param,
    )
    path = tmp_path / "tiny-qwen"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Qwen3_5ForCausalLM(config)
        model.save_pretrained(path)
    del model
    return path, config


def _tiny_full_vocab_reference(model, ids):
    """Project the real backbone independently, using fp32-exact operands in fp64."""
    import torch

    with torch.inference_mode():
        hidden = model.model.model(
            input_ids=torch.tensor([ids]), use_cache=False, output_hidden_states=False,
        ).last_hidden_state[0]
        logits = hidden.float().double() @ model.model.lm_head.weight.detach().float().double().T
        return hidden, logits, torch.log_softmax(logits, dim=-1)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_cpu_hybrid_partial_logits_and_score_provenance(tiny_qwen, tmp_path, monkeypatch, dtype_name):
    import torch

    path, config = tiny_qwen
    factory = partial(Scorer, model_path=path, config=config, device="cpu", dtype=getattr(torch, dtype_name),
                      logit_chunk_size=2)
    text = "alpha beta gamma alpha beta gamma "
    spans = {"history": [[0, len(text)]], "history_assistant": [[6, 15]], "empty": []}
    ids, mapped = span_token_indices(text, spans)
    with factory() as model:
        assert model.model.model.embed_tokens.weight.dtype == getattr(torch, dtype_name)
        assert model.model.lm_head.weight.dtype == torch.float32
        if dtype_name != "float32":
            assert model.model.lm_head.weight.data_ptr() != model.model.model.embed_tokens.weight.data_ptr()
        assert not getattr(model.model, "is_quantized", False)
        assert model.load_report["precision"] == "bf16"
        assert model.load_report["dtype"] == f"torch.{dtype_name}"
        assert model.load_report["scorer_version"] == "fp32-head-v2"
        assert model.load_report["head_dtype"] == "torch.float32"
        assert model.load_report["gpu_name"] is None
        assert model.load_report["torch_version"]
        assert model.load_report["transformers_version"]
        assert "flash_linear_attention_version" in model.load_report
        assert model.load_report["fast_linear_attention"] is False
        assert model.load_report["causal_conv1d"] is False
        _, _, reference = _tiny_full_vocab_reference(model, ids)
        head_calls = []

        def record_head(_module, inputs, output):
            head_calls.append((tuple(inputs[0].shape), inputs[0].dtype, tuple(output.shape), output.dtype))

        handle = model.model.lm_head.register_forward_hook(record_head)
        base_forward = model.model.model.forward
        base_calls = []

        def checked_base_forward(*args, **kwargs):
            assert kwargs["output_hidden_states"] is False
            output = base_forward(*args, **kwargs)
            assert output.hidden_states is None
            base_calls.append(True)
            return output

        def forbidden_full_forward(*_args, **_kwargs):
            pytest.fail("Scoring must bypass CausalLM.forward and full-sequence logits")

        with monkeypatch.context() as local:
            local.setattr(model.model.model, "forward", checked_base_forward)
            local.setattr(model.model, "forward", forbidden_full_forward)
            result = model.score(text, spans=spans)
        handle.remove()
        assert base_calls == [True]
        selected = sorted({len(ids) - 1, *(p - 1 for positions in mapped.values() for p in positions)})
        assert head_calls == [
            ((len(selected[start:start + 2]), config.hidden_size), torch.float32,
             (len(selected[start:start + 2]), config.vocab_size), torch.float32)
            for start in range(0, len(selected), 2)
        ]
        assert model.last_forward_report["n_tokens"] == len(ids)
        assert model.last_forward_report["estimated_peak_vram_gib"] == 0.0
        assert model.last_forward_report["seconds"] >= model.last_forward_report["backbone_seconds"] > 0
        tolerance = 1e-5
        for letter, token_id in model.letter_ids.items():
            assert result.logprob[letter] == pytest.approx(float(reference[-1, token_id]), abs=tolerance)
        for name, positions in mapped.items():
            assert result.span_nll[name]["n_tokens"] == len(positions)
            expected = math.fsum(-float(reference[p - 1, ids[p]]) for p in positions) / len(positions) if positions else None
            assert result.span_nll[name]["mean_nll"] == pytest.approx(expected, abs=tolerance)

    class QuietGuard:
        def __init__(self, _path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def wait_until_cool(self):
            return 0.0

        def stats(self):
            return {"n_samples": 0}

    context = {
        "problem_id": "tiny", "condition": "d", "b_id": "b0", "margin": 1, "order": "cur_first",
        "letters": {"incumbent": "A", "alternative": "B"}, "text": text,
        "sha256": sha256_text(text), "n_tokens": len(ids), "spans": spans,
    }
    root = tmp_path / "run"
    root.mkdir()
    (root / "contexts.jsonl").write_text(json.dumps(context) + "\n")
    monkeypatch.setattr(scoring, "runs_dir", lambda _run_id: root)
    monkeypatch.setattr(scoring, "GPU_LOCK", tmp_path / "gpu.lock")
    monkeypatch.setattr(scoring, "ThermalGuard", QuietGuard)
    monkeypatch.setattr(scoring, "Scorer", factory)
    assert scoring.score_contexts("tiny", ["d"]) == {"d": 1}
    score_path = root / "scores_d.jsonl"
    original = score_path.read_text()
    row = json.loads(original)
    assert row["precision"] == "bf16"
    assert row["gpu_name"] is None
    assert row["scorer"]["torch_version"]
    assert row["scorer"]["dtype"] == f"torch.{dtype_name}"
    assert row["scorer"]["scorer_version"] == "fp32-head-v2"
    assert row["scorer"]["head_dtype"] == "torch.float32"
    summary = json.loads((root / "scores_d_summary.json").read_text())
    assert summary["precision"] == "bf16"
    assert summary["gpu_name"] is None
    assert summary["scorer"] == row["scorer"]
    with pytest.raises(ValueError, match="Refusing to mix scoring precision/GPU"):
        scoring.score_contexts("tiny", ["d"], precision="int8")
    monkeypatch.setattr(scoring, "_gpu_name", lambda: "Different GPU")
    with pytest.raises(ValueError, match="Refusing to mix scoring precision/GPU"):
        scoring.score_contexts("tiny", ["d"])
    assert score_path.read_text() == original


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_cpu_near_tie_and_shifted_sparse_span_nll_keep_fp32_head_precision(tiny_qwen, dtype_name):
    import torch

    path, config = tiny_qwen
    text = "alpha beta gamma delta epsilon zeta "
    spans = {
        "history": [[6, 16], [31, 35]], "history_assistant": [[11, 22]],
        "chunk_boundary": [[17, 22]], "empty": [],
    }
    ids, mapped = span_token_indices(text, spans)
    with Scorer(model_path=path, config=config, device="cpu", dtype=getattr(torch, dtype_name),
                logit_chunk_size=2) as model:
        with torch.inference_mode():
            hidden = model.model.model(
                input_ids=torch.tensor([ids]), use_cache=False, output_hidden_states=False,
            ).last_hidden_state[0]
            # Fit a deterministic tiny head, not hidden-state/output substitutes.
            # A third competitive token makes binary-only normalization incorrect.
            target = torch.zeros((len(ids), config.vocab_size), dtype=torch.float64)
            target[:, model.letter_ids["A"]] = 24.0
            target[:, model.letter_ids["B"]] = 24.03125
            target[:, 0] = 25.0
            positions = torch.arange(len(ids), dtype=torch.float64)
            for column, token_id in enumerate(ids):
                target[:, token_id] = positions * ((column + 1) * 0.125)
            model.model.lm_head.weight = torch.nn.Parameter(
                (torch.linalg.pinv(hidden.float().double()) @ target).T.float(), requires_grad=False,
            )
        _, logits, reference = _tiny_full_vocab_reference(model, ids)
        head_shapes = []
        handle = model.model.lm_head.register_forward_pre_hook(
            lambda _module, inputs: head_shapes.append(tuple(inputs[0].shape))
        )
        try:
            result = model.score(text, spans=spans)
        finally:
            handle.remove()
        assert head_shapes == [(2, config.hidden_size), (2, config.hidden_size), (1, config.hidden_size)]
        a, b = (model.letter_ids[letter] for letter in ("A", "B"))
        assert 16 < float(logits[-1, a]) < 32
        assert logits[-1, a].to(torch.bfloat16) == logits[-1, b].to(torch.bfloat16)
        expected_odds = float(reference[-1, b] - reference[-1, a])
        observed_odds = result.logprob["B"] - result.logprob["A"]
        assert 0 < abs(observed_odds) < 0.125
        assert observed_odds == pytest.approx(expected_odds, abs=1e-5)
        for letter, token_id in model.letter_ids.items():
            assert result.logprob[letter] == pytest.approx(float(reference[-1, token_id]), abs=1e-5)
        rounded = torch.log_softmax(logits.to(torch.bfloat16).float(), dim=-1)
        assert float(rounded[-1, b] - rounded[-1, a]) == 0.0
        for name, token_positions in mapped.items():
            expected = (math.fsum(-float(reference[p - 1, ids[p]]) for p in token_positions)
                        / len(token_positions)) if token_positions else None
            assert result.span_nll[name]["n_tokens"] == len(token_positions)
            assert result.span_nll[name]["mean_nll"] == pytest.approx(expected, abs=1e-5)
        assert mapped["chunk_boundary"] == [3]
        assert abs(float(reference[2, ids[3]] - reference[3, ids[3]])) > 0.1
        old_nll = math.fsum(-float(rounded[p - 1, ids[p]]) for p in mapped["history"]) / len(mapped["history"])
        assert abs(result.span_nll["history"]["mean_nll"] - old_nll) > 1e-3


def test_cpu_autocast_does_not_reduce_head_precision(tiny_qwen):
    import torch

    path, config = tiny_qwen
    text = "alpha beta gamma alpha beta gamma "
    spans = {"history": [[6, 16], [28, 33]]}
    ids, mapped = span_token_indices(text, spans)
    with Scorer(model_path=path, config=config, device="cpu", dtype=torch.float32, logit_chunk_size=2) as model:
        calls = []

        def record_head(_module, inputs, output):
            calls.append((inputs[0].dtype, output.dtype, torch.is_autocast_enabled("cpu")))

        handle = model.model.lm_head.register_forward_hook(record_head)
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                _, _, reference = _tiny_full_vocab_reference(model, ids)
                result = model.score(text, spans=spans)
        finally:
            handle.remove()
        assert calls and all(call == (torch.float32, torch.float32, False) for call in calls)
        for letter, token_id in model.letter_ids.items():
            assert result.logprob[letter] == pytest.approx(float(reference[-1, token_id]), abs=1e-5)
        expected = math.fsum(-float(reference[p - 1, ids[p]]) for p in mapped["history"]) / len(mapped["history"])
        assert result.span_nll["history"]["mean_nll"] == pytest.approx(expected, abs=1e-5)


def test_cpu_reduced_matmul_policy_is_rejected_without_global_changes(tiny_qwen):
    import torch

    path, config = tiny_qwen
    original = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with Scorer(model_path=path, config=config, device="cpu", dtype=torch.float32) as model:
            text = "alpha beta gamma "
            baseline = model.score(text, spans={})
            torch.set_float32_matmul_precision("medium")
            with pytest.raises(RuntimeError, match="highest|IEEE|matmul|precision"):
                model.score(text, spans={})
            assert torch.get_float32_matmul_precision() == "medium"
            torch.set_float32_matmul_precision("highest")
            assert model.score(text, spans={}) == baseline
    finally:
        torch.set_float32_matmul_precision(original)


def test_score_cli_precision_defaults_and_override(monkeypatch):
    import argparse

    parser = argparse.ArgumentParser()
    scoring._configure_score(parser)
    calls = []
    monkeypatch.setattr(scoring, "score_contexts",
                        lambda run_id, conditions, *, precision: calls.append((run_id, conditions, precision)) or {})
    for option in ([], ["--precision", "int8"]):
        args = parser.parse_args(["--run-id", "r", "--conditions", "d,a", *option])
        assert args.handler(args) == 0
    assert calls == [("r", ["d", "a"], "bf16"), ("r", ["d", "a"], "int8")]
