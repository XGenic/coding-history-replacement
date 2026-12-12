"""Tiny real randomly initialized CPU Mistral only; no official weights or CUDA."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mistral_final_runtime_test", HERE / "runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def tiny_model():
    import torch
    from transformers.models.mistral.modeling_mistral import MistralConfig, MistralForCausalLM
    config = MistralConfig(vocab_size=29, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                           num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                           max_position_embeddings=256, sliding_window=None, tie_word_embeddings=False,
                           bos_token_id=1, eos_token_id=2, pad_token_id=None, attention_dropout=0.0)
    config._attn_implementation = "sdpa"
    config.use_kernels = False
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(917)
        model = MistralForCausalLM(config)
    for name, parameter in model.named_parameters():
        parameter.data = parameter.data.to(dtype=torch.float32 if name == "lm_head.weight" else torch.bfloat16)
    model.lm_head.register_forward_pre_hook(runtime._head_input)
    return model.eval().requires_grad_(False)


class TinyCPUBackend:
    """Exercise the real native body/projection/cache through the production draw loop."""
    def __init__(self, model):
        self.model = model
        self.qualified_max = 40
        self.identity = {"labels": {"A": 3, "B": 4}, "sampling": {"eos_token_ids": []}}
        self.calls = []
        self.shift_upstream = False

    def guard(self, check):
        check()

    @contextmanager
    def operations(self, check):
        import torch
        check()
        with torch.inference_mode():
            yield
        check()

    def forward(self, ids, cache, check, *, upstream=False, use_cache=True):
        import torch
        self.calls.append((tuple(ids), cache is None, upstream, use_cache))
        with self.operations(check):
            data = torch.tensor([ids], dtype=torch.long)
            if upstream:
                result = self.model(input_ids=data, use_cache=False, logits_to_keep=1)
                return result.logits[0, -1] + (1.0 if self.shift_upstream else 0.0), None
            result = self.model.model(input_ids=data, past_key_values=cache, use_cache=use_cache)
            if use_cache:
                runtime._cache_shape(result.past_key_values, self.model.config, torch.device("cpu"))
            return runtime._project_last(self.model, result.last_hidden_state), result.past_key_values


class TinyTokenizer:
    def decode(self, ids, **kwargs):
        return " ".join(str(i) for i in ids)

    def encode(self, text, **kwargs):
        return [1, 5, 7, 9] if text == "native rendered fixture" else [6, 8, 10]


class NativeCPUChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.previous_threads)

    def test_real_native_shapes_fp32_head_and_forced_cache_path(self):
        import torch
        model = tiny_model()
        backend = TinyCPUBackend(model)
        ids = [1, 5, 7, 9]
        manual, cache = backend.forward(ids, None, lambda: None)
        official, _ = backend.forward(ids, None, lambda: None, upstream=True, use_cache=False)
        self.assertEqual(tuple(manual.shape), (29,))
        self.assertEqual(manual.dtype, torch.float32)
        self.assertTrue(torch.equal(manual, official))
        self.assertEqual(model.model.embed_tokens.weight.dtype, torch.bfloat16)
        self.assertEqual(model.lm_head.weight.dtype, torch.float32)
        self.assertEqual(model.model.rotary_emb.inv_freq.dtype, torch.float32)
        self.assertNotEqual(model.model.embed_tokens.weight.data_ptr(), model.lm_head.weight.data_ptr())
        for token in [6, 8, 10, 6]:
            cached, cache = backend.forward([token], cache, lambda: None)
            ids.append(token)
        self.assertEqual(cache.get_seq_length(), 8)
        full, _ = backend.forward(ids, None, lambda: None, use_cache=False)
        upstream, _ = backend.forward(ids, None, lambda: None, upstream=True, use_cache=False)
        self.assertTrue(torch.equal(full, upstream))
        record = runtime._comparison(cached, full, 0.25, endpoint="tiny", phase="endpoint", kind="cached_vs_full",
                                     prompt_tokens=4, generated_tokens=4)
        self.assertTrue(record["passed"])
        # A new independent input must get a new native cache, not the previous draw's prefix.
        _, independent = backend.forward([1, 11], None, lambda: None)
        self.assertIsNot(cache, independent)
        self.assertEqual(independent.get_seq_length(), 2)

    def test_only_last_hidden_row_reaches_the_full_vocabulary_head(self):
        import torch
        model = tiny_model()
        data = torch.tensor([[1, 5, 7, 9]])
        seen = []
        hook = model.lm_head.register_forward_pre_hook(lambda _module, args: seen.append(tuple(args[0].shape)))
        try:
            with torch.inference_mode():
                body = model.model(input_ids=data, use_cache=False)
                expected = runtime._project_last(model, body.last_hidden_state)
                native = model(input_ids=data, use_cache=False, logits_to_keep=1).logits
                self.assertEqual(tuple(native.shape), (1, 1, 29))
                self.assertEqual(seen, [(1, 1, 16)])
                self.assertTrue(torch.equal(expected, native[0, -1]))
                changed = body.last_hidden_state.clone()
                changed[:, :-1] = float("nan")
                self.assertTrue(torch.equal(expected, runtime._project_last(model, changed)))
                with self.assertRaisesRegex(ValueError, "only one last hidden row"):
                    model(input_ids=data, use_cache=False, logits_to_keep=0)
        finally:
            hook.remove()

    def test_fp32_subtraction_exact_gate_and_threshold_equality(self):
        import torch
        reference = torch.zeros(29, dtype=torch.float32)
        actual = reference.clone()
        actual[17] = 0.25
        kwargs = {"endpoint": "short_32_plus_4", "phase": "endpoint", "kind": "cached_vs_full",
                  "prompt_tokens": 32, "generated_tokens": 4}
        self.assertTrue(runtime._comparison(actual, reference, 0.25, **kwargs)["passed"])
        actual[17] = torch.nextafter(torch.tensor(0.25), torch.tensor(float("inf")))
        with self.assertRaises(runtime.NumericalFailure) as caught:
            runtime._comparison(actual, reference, 0.25, **kwargs)
        self.assertGreater(caught.exception.record["max_abs_diff"], 0.25)
        self.assertEqual(caught.exception.record["n_values"], 29)
        self.assertTrue(runtime._comparison(reference, reference, 0.0, **kwargs)["passed"])
        actual[17] = torch.finfo(torch.float32).eps
        with self.assertRaises(runtime.NumericalFailure):
            runtime._comparison(actual, reference, 0.0, **kwargs)
        actual[17] = float("nan")
        with self.assertRaises(runtime.NumericalFailure) as caught:
            runtime._comparison(actual, reference, 0.25, **kwargs)
        self.assertFalse(caught.exception.record["finite"])
        self.assertIsNone(caught.exception.record["max_abs_diff"])

    def test_first_failed_native_comparison_does_not_run_any_later_model(self):
        backend = TinyCPUBackend(tiny_model())
        backend.shift_upstream = True
        qa, fixtures = [], []
        with self.assertRaises(runtime.NumericalFailure):
            runtime._qualify(backend, TinyTokenizer(), 40, lambda: None, qa, fixtures,
                             lambda _tok, _messages: "native rendered fixture")
        self.assertEqual(len(backend.calls), 2)
        self.assertFalse(backend.calls[0][2])
        self.assertTrue(backend.calls[1][2])
        self.assertEqual(qa, [])
        self.assertEqual(fixtures[0]["input_token_ids"], [1, 5, 7, 9] * 8)
        self.assertEqual(fixtures[0]["continuation_token_ids"], [6, 8, 10, 6])
        self.assertEqual(fixtures[0]["input_token_ids_sha256"],
                         hashlib.sha256(runtime._encoded([1, 5, 7, 9] * 8)).hexdigest())

    def test_pcg64_unrestricted_inverse_cdf_and_independent_seeds(self):
        import numpy as np
        logs = np.full(131072, -math.log(131072), dtype=np.float32)
        expected = np.random.Generator(np.random.PCG64(581))
        rng = np.random.Generator(np.random.PCG64(581))
        actual = [runtime._inverse_cdf(logs, rng) for _ in range(16)]
        self.assertEqual(actual, [int(expected.random() * len(logs)) for _ in range(16)])
        repeated = np.random.Generator(np.random.PCG64(581))
        self.assertEqual(actual, [runtime._inverse_cdf(logs, repeated) for _ in range(16)])
        self.assertTrue(any(i not in (2, 1065, 1066) for i in actual))
        other = np.random.Generator(np.random.PCG64(582))
        self.assertNotEqual(actual, [runtime._inverse_cdf(logs, other) for _ in range(16)])

    def test_real_draw_eos_first_full_vocab_mass_cap128_and_fresh_seed(self):
        import numpy as np
        import torch
        model = tiny_model()
        backend = TinyCPUBackend(model)
        prompt = [1, 5, 7]
        logits, _ = backend.forward(prompt, None, lambda: None)
        logs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
        first_id = runtime._inverse_cdf(logs.numpy(), np.random.Generator(np.random.PCG64(123)))
        backend.identity["sampling"]["eos_token_ids"] = [first_id]
        backend.calls.clear()
        with patch.object(torch.cuda, "synchronize"):
            result = runtime._draw(backend, TinyTokenizer(), prompt, 123, lambda: None)
        self.assertEqual(result["generated_token_ids"], [first_id])
        self.assertEqual(result["stop_reason"], "eos")
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(result["first_token_ln_p"], {"A": logs[3].item(), "B": logs[4].item()})
        self.assertAlmostEqual(result["first_token_mass_ab"], math.exp(logs[3].item()) + math.exp(logs[4].item()))
        self.assertLess(result["first_token_mass_ab"], 1.0)
        backend.identity["sampling"]["eos_token_ids"] = []
        backend.calls.clear()
        with patch.object(torch.cuda, "synchronize"):
            capped = runtime._draw(backend, TinyTokenizer(), prompt, 731, lambda: None)
            repeated = runtime._draw(backend, TinyTokenizer(), prompt, 731, lambda: None)
        self.assertEqual(capped["generated_tokens"], 128)
        self.assertEqual(capped["stop_reason"], "length")
        self.assertEqual(capped["generated_token_ids"], repeated["generated_token_ids"])
        self.assertEqual(capped["generated_text"], " ".join(map(str, capped["generated_token_ids"])))
        self.assertEqual(backend.calls[0][0], tuple(prompt))
        self.assertTrue(backend.calls[0][1])
        self.assertTrue(backend.calls[128][1])
        self.assertTrue(all(len(call[0]) == 1 and not call[1] for call in backend.calls[1:128]))
        self.assertEqual(prompt, [1, 5, 7])
        self.assertGreaterEqual(capped["timing"]["prefill_seconds"], 0)
        self.assertGreaterEqual(capped["timing"]["generation_seconds"], 0)
        self.assertAlmostEqual(capped["timing"]["total_seconds"],
                               capped["timing"]["prefill_seconds"] + capped["timing"]["generation_seconds"])

    def test_unqualified_or_over_capacity_draw_stops_before_forward(self):
        backend = TinyCPUBackend(tiny_model())
        backend.qualified_max = 32768
        with self.assertRaises(ValueError):
            runtime._draw(backend, TinyTokenizer(), [1] * 32641, 7, lambda: None)
        for seed in (-1, 2**63):
            with self.assertRaises(ValueError):
                runtime._draw(backend, TinyTokenizer(), [1], seed, lambda: None)
        backend.qualified_max = None
        with self.assertRaises(ValueError):
            runtime._draw(backend, TinyTokenizer(), [1], 7, lambda: None)
        self.assertEqual(backend.calls, [])

    def test_eos_at_cap_takes_precedence_and_callback_stops_before_next_forward(self):
        import torch
        backend = TinyCPUBackend(tiny_model())
        backend.identity["sampling"]["eos_token_ids"] = [2]
        draws = iter([5] * 127 + [2])
        with patch.object(torch.cuda, "synchronize"), patch.object(runtime, "_inverse_cdf", side_effect=lambda *_: next(draws)):
            result = runtime._draw(backend, TinyTokenizer(), [1, 7], 17, lambda: None)
        self.assertEqual(result["stop_reason"], "eos")
        self.assertEqual(result["generated_tokens"], 128)
        self.assertEqual(result["generated_token_ids"][-1], 2)
        backend.calls.clear()
        def stop():
            if backend.calls:
                raise TimeoutError("terminal shutdown")
        with patch.object(torch.cuda, "synchronize"):
            with self.assertRaisesRegex(TimeoutError, "terminal shutdown"):
                runtime._draw(backend, TinyTokenizer(), [1, 7], 17, stop)
        self.assertEqual(len(backend.calls), 1)


class DurableAndResourceChecks(unittest.TestCase):
    def test_create_only_terminal_preflight_before_any_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(runtime, "_prepare", side_effect=ValueError("frozen input rejected")):
                with self.assertRaisesRegex(ValueError, "frozen input rejected"):
                    runtime.run_calibration(out, out / "absent-weights", out, lambda: None)
            record = json.loads((out / "preflight.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["failure"]["kind"], "ValueError")
            self.assertEqual(record["qa"], [])
            self.assertFalse((out / "rows.jsonl").exists())
            self.assertEqual((out / "preflight.json").stat().st_mode & 0o777, 0o600)
            original = (out / "preflight.json").read_bytes()
            with self.assertRaises(FileExistsError):
                runtime.run_calibration(out, out / "absent-weights", out, lambda: None)
            self.assertEqual((out / "preflight.json").read_bytes(), original)

    def test_durable_append_retains_completed_independent_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                runtime._write_all(fd, b'{"seed":1}\n')
                self.assertEqual(path.read_bytes(), b'{"seed":1}\n')
                runtime._write_all(fd, b'{"seed":2}\n')
                self.assertEqual(path.read_bytes(), b'{"seed":1}\n{"seed":2}\n')
            finally:
                os.close(fd)

    def test_projection_and_kv_use_official_head_dim_not_hidden_div_heads(self):
        config = dict(runtime.SPEC)
        result = runtime.resource_estimate(config, 47144806400, 15014)
        self.assertEqual(result["projection_bytes"], 131072 * 5120 * 4)
        self.assertEqual(result["last_row_logits_bytes"], 131072 * 4)
        self.assertEqual(result["kv_bytes"], 2 * 40 * 8 * 128 * 2 * 15014)
        self.assertEqual(result["parameter_bytes"], 47144806400 + 131072 * 5120 * 2)
        with self.assertRaises(ValueError):
            runtime.resource_estimate(config, 47144806400, 32769)

    def test_physical_uuid_requires_exact_approved_single_gpu(self):
        uuid = "12345678-1234-1234-1234-123456789abc"
        self.assertEqual(runtime._approved_uuid(uuid, "GPU-" + uuid), uuid)
        self.assertEqual(runtime._approved_uuid("GPU-" + uuid.upper(), "GPU-" + uuid), uuid)
        for visible in ("0", uuid, "GPU-12345678", "GPU-" + uuid + ",GPU-" + uuid,
                        "GPU-22345678-1234-1234-1234-123456789abc"):
            with self.subTest(visible=visible), self.assertRaises(ValueError):
                runtime._approved_uuid(uuid, visible)

    def test_direct_cli_cannot_load_or_run(self):
        result = subprocess.run([sys.executable, "-I", "-B", str(HERE / "runtime.py")],
                                capture_output=True, text=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Direct runtime execution is forbidden", result.stderr)


if __name__ == "__main__":
    unittest.main()
