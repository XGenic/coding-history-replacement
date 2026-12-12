"""Seconds-scale CPU QA only: public metadata and tiny synthetic HF weights.

Official-shaped artifact fixtures below exist only inside TemporaryDirectory;
none is evidence of an official-weight execution.  No network, GPU, RNG, model
qualification, behavioral prompt, or native.preflight/draw is used.
"""
from contextlib import contextmanager
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / "granite-calibration-v1-release" / "stage"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


engine = _load("decode_diagnostic_test_engine", HERE / "engine.py")
native = _load("decode_diagnostic_frozen_native", STAGE / "native.py")


def _official_shaped_fixture_identity():
    """Sealed metadata plus a conspicuously fictitious device, for artifact QA."""
    lock, files = native.metadata(STAGE)
    config = files["config.json"]
    return {"schema": "granite-native-session-v1", "repo": native.REPO, "revision": native.REVISION,
            "metadata": lock["metadata"],
            "weights": {name: {"sha256": entry["sha256"], "size": entry["size"]}
                        for name, entry in lock["weights"].items()},
            "runtime": lock["runtime"], "precision": dict(native.PRECISION),
            "device": {"type": "cuda", "index": 0, "name": "SYNTHETIC ARTIFACT FIXTURE ONLY",
                       "uuid": "00000000-0000-0000-0000-000000000001", "capability": [8, 0]},
            "model": {"class": "GraniteModel", **{key: config[key] for key in
                      ("vocab_size", "hidden_size", "embedding_multiplier", "attention_multiplier",
                       "residual_multiplier", "logits_scaling")}, "tied_checkpoint": True},
            "sampling": {"temperature": 1.0, "top_k": None, "top_p": None,
                         "repetition_penalty": None, "rng": "numpy.random.PCG64",
                         "method": "full-vocab-inverse-cdf", "max_new_tokens": 128, "stop_ids": [0]},
            "labels": {"A": {"plain": [51], "space": [399]}, "B": {"plain": [52], "space": [551]}}}


class FrozenCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = native.tokenizer(STAGE)

    def test_public_tokenizer_replays_exact_short_case_and_plain_labels(self):
        frozen = engine.case(native, self.tokenizer)
        self.assertEqual(frozen["prefix_ids"], list(engine.PREFIX_IDS))
        self.assertEqual(frozen["continuation_ids"], [22290, 376, 5783, 6109])
        self.assertEqual(frozen["label_ids"], {"A": 51, "B": 52})
        self.assertEqual(len(frozen["prefix_ids"]), 32)
        self.assertEqual(engine._sha(engine._canonical(frozen)), engine.CASE_SHA256)

    def test_changed_rendering_and_label_encoding_are_rejected(self):
        with patch.object(native, "render", return_value="changed synthetic template"):
            with self.assertRaisesRegex(ValueError, "Frozen rendered"):
                engine.case(native, self.tokenizer)
        original = self.tokenizer.encode

        def wrong_label(text, **kwargs):
            return [399] if text == "A" else original(text, **kwargs)

        with patch.object(self.tokenizer, "encode", side_effect=wrong_label):
            with self.assertRaisesRegex(ValueError, "plain labels"):
                engine.case(native, self.tokenizer)


class MetricsTests(unittest.TestCase):
    @staticmethod
    def compare(left, right):
        left = np.asarray(left, dtype="<f4")
        right = np.asarray(right, dtype="<f4")
        return engine._pair_metrics(left, right, engine._probabilities(left),
                                    engine._probabilities(right), {"A": 0, "B": 1})

    def test_constant_shift_changes_logits_but_not_probabilities_or_label_margin(self):
        result = self.compare([0, 1, -1], [2, 3, 1])
        self.assertEqual(result["max_abs_logit_difference"], 2.0)
        self.assertEqual(result["signed_logit_difference_at_worst"], -2.0)
        self.assertEqual(result["max_signed_logit_difference"], -2.0)
        self.assertEqual(result["min_signed_logit_difference"], -2.0)
        self.assertEqual(result["worst_token_id"], 0)
        self.assertEqual(result["total_variation"], 0.0)
        self.assertEqual(result["signed_delta_label_logit_A_minus_B"], 0.0)
        self.assertAlmostEqual(result["worst_token_left_probability"], 1 / (1 + math.e + 1 / math.e))

    def test_label_swap_has_known_signed_delta_and_full_softmax_total_variation(self):
        result = self.compare([2, 0, 0], [0, 2, 0])
        expected_tv = (math.exp(2) - 1) / (math.exp(2) + 2)
        self.assertAlmostEqual(result["total_variation"], expected_tv, places=14)
        self.assertEqual(result["worst_token_id"], 0)
        self.assertEqual(result["signed_logit_difference_at_worst"], 2.0)
        self.assertEqual(result["signed_delta_label_logit_A_minus_B"], 4.0)
        self.assertAlmostEqual(result["worst_token_left_probability"], math.exp(2) / (math.exp(2) + 2))
        self.assertAlmostEqual(result["worst_token_right_probability"], 1 / (math.exp(2) + 2))

    def test_strict_threshold_keeps_equality_and_original_step_four_separate(self):
        values = np.zeros(engine.SHAPE, dtype="<f4")
        values[1, 0, 0] = 0.25
        values[2, 0, 0] = np.nextafter(np.float32(0.25), np.float32(1))
        summary = engine._summarize(values)
        pair = "adapter_cached__adapter_full"
        self.assertEqual(summary["pair_crossings"][pair],
                         {"first_nonzero_step": 1, "first_strict_over_tolerance_step": 2})
        self.assertFalse(summary["steps"][1]["pairs"][pair]["strict_over_tolerance"])
        self.assertTrue(summary["steps"][2]["pairs"][pair]["strict_over_tolerance"])
        self.assertTrue(summary["original_v1_short_endpoint"]["passed"])
        self.assertEqual(summary["original_v1_short_endpoint"]["step"], 4)
        self.assertEqual(summary["original_v1_short_endpoint"]["max_abs_logit_difference"], 0.0)

    def test_gate_subtraction_is_native_float32_not_upcast(self):
        # Exact-upcast difference is > .25, but native FP32 subtraction rounds to .25.
        left = np.float32(0.25)
        right = np.float32(-2 ** -27)
        self.assertGreater(float(left) - float(right), 0.25)
        result = self.compare([left, 0], [right, 0])
        self.assertEqual(result["max_abs_logit_difference"], 0.25)
        self.assertFalse(result["strict_over_tolerance"])

    def test_softmax_is_stable_for_extreme_finite_logits(self):
        p = engine._probabilities(np.asarray([10000, 9999, -10000], dtype="<f4"))
        np.testing.assert_allclose(p, [1 / (1 + math.exp(-1)), 1 / (1 + math.e), 0], rtol=1e-14)


class TinyGraniteBackend:
    """The actual HF Granite body/high-level head, with no initialized RNG weights."""
    def __init__(self):
        import torch
        from transformers.initialization import no_init_weights
        from transformers.models.granite.modeling_granite import (
            GraniteConfig, GraniteForCausalLM, GraniteModel, GraniteRotaryEmbedding)
        config = GraniteConfig(vocab_size=engine.VOCAB_SIZE, hidden_size=8, intermediate_size=16,
                               num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                               max_position_embeddings=64, embedding_multiplier=12.0,
                               attention_multiplier=0.0078125, residual_multiplier=0.22,
                               logits_scaling=16.0, tie_word_embeddings=True, attention_dropout=0.0)
        config._attn_implementation = "eager"
        config.use_kernels = False
        with no_init_weights(), torch.device("meta"):
            body = GraniteModel(config)
            upstream = GraniteForCausalLM(config)
        body.to_empty(device="cpu")
        body.to(dtype=torch.bfloat16)
        with torch.no_grad():
            for name, value in body.named_parameters():
                if "norm" in name:
                    value.fill_(1)
                else:
                    index = torch.arange(value.numel(), dtype=torch.float32).reshape(value.shape)
                    value.copy_(((index % 29) - 14) / 64)
        body.rotary_emb = GraniteRotaryEmbedding(config)

        class FP32Head(torch.nn.Module):
            def __init__(self, embedding):
                super().__init__()
                self.weight = torch.nn.Parameter(embedding.detach().float().clone(), requires_grad=False)

            def forward(self, hidden):
                return torch.nn.functional.linear(hidden.float(), self.weight)

        upstream.model = body
        upstream.lm_head = FP32Head(body.embed_tokens.weight)
        self.upstream = upstream.eval().requires_grad_(False)
        self.identity = {"schema": "synthetic-cpu-tiny-granite-test-only", "official_weights": False}
        self.depth = 0
        self.adapter_calls = []
        self.high_level_calls = []
        self.guard_calls = 0

        def record(module, args, kwargs):
            if not self.depth:
                raise AssertionError("High-level forward escaped backend.operations")
            self.high_level_calls.append({"ids": kwargs["input_ids"].tolist()[0],
                                          "cache": kwargs.get("past_key_values"),
                                          "use_cache": kwargs["use_cache"],
                                          "logits_to_keep": kwargs["logits_to_keep"]})

        self.hook = upstream.register_forward_pre_hook(record, with_kwargs=True)

    def guard(self, check):
        check()
        self.guard_calls += 1

    @contextmanager
    def operations(self, check):
        import torch
        self.guard(check)
        self.depth += 1
        try:
            with torch.inference_mode():
                yield
        finally:
            self.depth -= 1
        self.guard(check)

    def forward(self, ids, cache, check):
        import torch
        self.adapter_calls.append({"ids": list(ids), "input_cache": cache})
        with self.operations(check):
            data = torch.tensor([ids], dtype=torch.long, device=self.upstream.model.embed_tokens.weight.device)
            result = self.upstream.model(input_ids=data, past_key_values=cache, use_cache=True)
            logits = torch.nn.functional.linear(result.last_hidden_state[:, -1].float(),
                                                self.upstream.lm_head.weight)[0]
            logits /= self.upstream.config.logits_scaling
            return logits, result.past_key_values

    def upstream_logits(self, ids, check):
        import torch
        with self.operations(check):
            data = torch.tensor([ids], dtype=torch.long, device=self.upstream.model.embed_tokens.weight.device)
            return self.upstream(input_ids=data, use_cache=False, logits_to_keep=1).logits[0, -1]

    def validate_cache(self, cache, check):
        import torch
        check()
        if len(cache.layers) != 1:
            raise ValueError("Wrong tiny cache depth")
        for layer in cache.layers:
            for tensor in (layer.keys, layer.values):
                if (tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16
                        or tuple(tensor.shape) != (1, 1, cache.get_seq_length(), 4)):
                    raise ValueError("Wrong tiny cache storage")


class TinyGraniteComputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.old_threads)

    def test_five_real_hf_steps_independent_caches_and_full_recomputation(self):
        import torch
        before = torch.get_rng_state().clone()
        backend = TinyGraniteBackend()
        rows = []
        records = engine._collect(backend, lambda: None, lambda step, row: rows.append(row.copy()))
        self.assertTrue(torch.equal(before, torch.get_rng_state()), "Synthetic construction/compute must not consume RNG")
        self.assertEqual(records, [engine._cache_record(i) for i in range(5)])
        self.assertEqual(len(backend.adapter_calls), 10)
        self.assertEqual(len(backend.high_level_calls), 10)
        adapter_cache = backend.adapter_calls[2]["input_cache"]
        upstream_cache = backend.high_level_calls[2]["cache"]
        self.assertIsNot(adapter_cache, upstream_cache)
        self.assertEqual(adapter_cache.get_seq_length(), 36)
        self.assertEqual(upstream_cache.get_seq_length(), 36)
        for step in range(5):
            ids = list(engine.PREFIX_IDS) + list(engine.CONTINUATION_IDS[:step])
            incremental = list(engine.PREFIX_IDS) if step == 0 else [engine.CONTINUATION_IDS[step - 1]]
            adapter_incremental, adapter_full = backend.adapter_calls[2 * step:2 * step + 2]
            high_incremental, high_full = backend.high_level_calls[2 * step:2 * step + 2]
            self.assertEqual(adapter_incremental["ids"], incremental)
            self.assertEqual(adapter_full["ids"], ids)
            self.assertIsNone(adapter_full["input_cache"])
            self.assertEqual(high_incremental["ids"], incremental)
            self.assertTrue(high_incremental["use_cache"])
            self.assertEqual(high_incremental["logits_to_keep"], 1)
            self.assertEqual(high_full["ids"], ids)
            self.assertFalse(high_full["use_cache"])
            np.testing.assert_array_equal(rows[step][0], rows[step][1])
            np.testing.assert_array_equal(rows[step][2], rows[step][3])
            # Different GEMM row shapes can round differently in BF16, even here.
            np.testing.assert_allclose(rows[step][0], rows[step][2], rtol=0, atol=0.25)
        self.assertEqual(engine._summarize(np.stack(rows))["original_v1_short_endpoint"]["step"], 4)
        with self.assertRaisesRegex(ValueError, "identity"):
            engine._validate_identity(backend.identity)

    def test_real_cache_object_layer_storage_alias_and_wrong_length_are_rejected(self):
        backend = TinyGraniteBackend()
        _, cache = backend.forward(list(engine.PREFIX_IDS), None, lambda: None)
        with self.assertRaisesRegex(ValueError, "objects are shared"):
            engine._cache_facts(backend, {"adapter_cached": cache, "upstream_cached": cache}, 32, lambda: None)
        aliased = copy.copy(cache)
        with self.assertRaisesRegex(ValueError, "layers are shared"):
            engine._cache_facts(backend, {"adapter_cached": cache, "upstream_cached": aliased}, 32, lambda: None)
        aliased.layers = [copy.copy(layer) for layer in cache.layers]
        with self.assertRaisesRegex(ValueError, "backing storage is shared"):
            engine._cache_facts(backend, {"adapter_cached": cache, "upstream_cached": aliased}, 32, lambda: None)
        with self.assertRaisesRegex(ValueError, "cache length differs"):
            engine._cache_facts(backend, {"adapter_cached": cache}, 33, lambda: None)


class ArtifactFixtureTests(unittest.TestCase):
    """Corruption/commit-boundary tests, not official-model numerical evidence."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "fixture"
        self.root.mkdir()
        self.values = np.zeros(engine.SHAPE, dtype="<f4")
        self.values[:, :, 51] = 2
        self.identity = _official_shaped_fixture_identity()
        self.evidence = engine._evidence(self.identity, self.values, [engine._cache_record(i) for i in range(5)])
        self._save()

    def _save(self):
        (self.root / "logits.f32le").write_bytes(self.values.tobytes())
        (self.root / "evidence.json").write_bytes(engine._canonical(self.evidence))

    def test_fixture_roundtrip_and_explicit_fp64_probability_tolerance(self):
        self.assertEqual(engine.verify(self.root), self.evidence)
        value = self.evidence["numerical"]["steps"][0]["paths"]["adapter_cached"]
        value["label_A_probability"] = np.nextafter(value["label_A_probability"], math.inf).item()
        self._save()
        self.assertEqual(engine.verify(self.root), self.evidence)

    def test_truncation_byte_corruption_nonfinite_and_extra_files_are_rejected(self):
        raw = (self.root / "logits.f32le").read_bytes()
        (self.root / "logits.f32le").write_bytes(raw[:-4])
        with self.assertRaises(ValueError):
            engine.verify(self.root)
        changed = bytearray(raw)
        changed[0] ^= 1
        (self.root / "logits.f32le").write_bytes(changed)
        with self.assertRaises(ValueError):
            engine.verify(self.root)
        self.values[0, 0, 0] = np.nan
        self._save()
        with self.assertRaisesRegex(ValueError, "logit array"):
            engine.verify(self.root)
        self.values[0, 0, 0] = 0
        self._save()
        (self.root / "unexpected").write_text("fixture")
        with self.assertRaises(ValueError):
            engine.verify(self.root)

    def test_wrong_case_schema_hash_identity_and_inconsistent_summaries_are_rejected(self):
        original = copy.deepcopy(self.evidence)
        mutations = (
            lambda e: e.update(complete=False),
            lambda e: e.update(schema_sha256="0" * 64),
            lambda e: e.update(case_sha256="0" * 64),
            lambda e: e["case"]["continuation_ids"].__setitem__(0, 1),
            lambda e: e["logits"]["shape"].__setitem__(0, 4),
            lambda e: e["logits"].update(sha256="0" * 64),
            lambda e: e["identity"]["model"].update(logits_scaling=1.0),
            lambda e: e.update(identity_sha256="0" * 64),
            lambda e: e["cache_checks"][0]["lengths"].update(upstream_cached=31),
            lambda e: e["numerical"]["pair_crossings"]["adapter_cached__adapter_full"].update(first_nonzero_step=0),
            lambda e: e["numerical"]["original_v1_short_endpoint"].update(max_abs_logit_difference=0.125),
            lambda e: e["numerical"]["steps"][0]["pairs"]["adapter_cached__adapter_full"].update(total_variation=0.1),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                self.evidence = copy.deepcopy(original)
                mutate(self.evidence)
                self._save()
                with self.assertRaises(ValueError):
                    engine.verify(self.root)

    def test_duplicate_keys_symlinks_and_missing_completion_evidence_are_rejected(self):
        evidence_path = self.root / "evidence.json"
        evidence_path.write_bytes(b'{"complete":true,"complete":false}')
        with self.assertRaises(ValueError):
            engine.verify(self.root)
        self._save()
        evidence_path.unlink()
        with self.assertRaises(ValueError):
            engine.verify(self.root)
        target = Path(self.temp.name) / "evidence-target"
        target.write_bytes(engine._canonical(self.evidence))
        evidence_path.symlink_to(target)
        with self.assertRaises(ValueError):
            engine.verify(self.root)

    def test_run_is_create_only_and_interruption_retains_uncertified_partial_rows(self):
        # This test substitutes compute only to interrupt at a precise artifact boundary.
        # Numerical execution itself is tested on the real tiny HF model above.
        tokenizer = native.tokenizer(STAGE)
        backend = type("ArtifactOnlyFixture", (), {"identity": self.identity,
                        "stage": str(STAGE.resolve())})()
        with self.assertRaises(FileExistsError):
            engine.run(native, backend, tokenizer, lambda: None, self.root)
        partial = Path(self.temp.name) / "interrupted"

        def interrupted(backend, check, emit):
            emit(0, self.values[0])
            raise InterruptedError("deterministic fixture interruption")

        with patch.object(engine, "_collect", side_effect=interrupted):
            with self.assertRaises(InterruptedError):
                engine.run(native, backend, tokenizer, lambda: None, partial)
        self.assertEqual((partial / "logits.f32le").stat().st_size, 4 * engine.VOCAB_SIZE * 4)
        self.assertFalse((partial / "evidence.json").exists())
        with self.assertRaises(ValueError):
            engine.verify(partial)
        with self.assertRaises(FileExistsError):
            engine.run(native, backend, tokenizer, lambda: None, partial)


if __name__ == "__main__":
    unittest.main()
