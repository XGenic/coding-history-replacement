"""Tiny synthetic disk/official-HF proofs only; never a real checkpoint or CUDA.

Run separately from --check's torch-disabled process, in the pinned venv with
CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1.
"""
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location("calibration_backend_tested", Path(__file__).with_name("backend.py"))
backend = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backend)


def write_json(path, value):
    content = json.dumps(value, sort_keys=True, indent=2).encode() + b"\n"
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


class NativeDiskLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from safetensors.torch import save_file
        from transformers import (Ministral3Config, Ministral3ForCausalLM, Mistral3Config,
                                  Mistral3ForConditionalGeneration, PixtralVisionConfig, PreTrainedModel)
        from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding

        cls.torch = torch
        cls.save_file = staticmethod(save_file)
        cls.TextConfig = Ministral3Config
        cls.TextModel = Ministral3ForCausalLM
        cls.MultiConfig = Mistral3Config
        cls.MultiModel = Mistral3ForConditionalGeneration
        cls.VisionConfig = PixtralVisionConfig
        cls.Rotary = Ministral3RotaryEmbedding
        cls.PreTrainedModel = PreTrainedModel

    def setUp(self):
        torch = self.torch
        torch.manual_seed(714)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for target in (patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")),
                       patch.object(self.PreTrainedModel, "from_pretrained", side_effect=AssertionError("pretrained forbidden")),
                       patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA forbidden")),
                       patch.object(torch.cuda, "init", side_effect=AssertionError("CUDA forbidden"))):
            target.start()
            self.addCleanup(target.stop)
        self.text_config = self.TextConfig(
            vocab_size=37, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=64,
            pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False, sliding_window=None,
            rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0, "factor": 8.0,
                             "original_max_position_embeddings": 8, "beta_fast": 32.0, "beta_slow": 1.0,
                             "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1})
        vision = self.VisionConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                  num_attention_heads=2, patch_size=2, image_size=4, num_channels=3)
        config = self.MultiConfig(text_config=self.text_config, vision_config=vision,
                                  tie_word_embeddings=False, spatial_merge_size=2)
        config._attn_implementation = "sdpa"
        source = self.MultiModel(config).eval().requires_grad_(False)
        self.serialized = {}
        self.native_state = {}
        for name, tensor in source.state_dict().items():
            if name.startswith("model.language_model."):
                native = "model." + name.removeprefix("model.language_model.")
                serialized = "language_model." + native
                self.native_state[native] = tensor.to(torch.bfloat16).clone()
            elif name == "lm_head.weight":
                serialized = "language_model.lm_head.weight"
                self.native_state[name] = tensor.to(torch.bfloat16).clone()
            elif name.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
                serialized = name.removeprefix("model.")
            else:
                self.fail("Uninventoried official multimodal fixture parameter: " + name)
            self.serialized[serialized] = tensor.to(torch.bfloat16).clone()
        values = config.to_dict()
        values.update(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"], dtype="bfloat16",
                      tie_word_embeddings=False)
        # Match the real upstream omission/default and legacy rotary-alias pattern.
        for key in ("tie_word_embeddings", "pad_token_id", "bos_token_id", "eos_token_id", "dtype"):
            values["text_config"].pop(key, None)
        values["text_config"]["rope_parameters"]["type"] = "yarn"
        config_sha = write_json(self.root / "config.json", values)
        self.shard_names = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
        self.shards = {name: {} for name in self.shard_names}
        mapping, text, excluded = {}, [], []
        for i, (name, tensor) in enumerate(sorted(self.serialized.items())):
            shard = self.shard_names[i % 4]
            self.shards[shard][name] = tensor
            mapping[name] = shard
            item = {"serialized": name, "shard": shard, "expected_shape": list(tensor.shape)}
            if name.startswith("language_model."):
                item["native"] = name.removeprefix("language_model.")
                text.append(item)
            else:
                item["installed_multimodal"] = "model." + name
                excluded.append(item)
        count = sum(tensor.numel() for tensor in self.serialized.values())
        index_sha = write_json(self.root / "model.safetensors.index.json",
                              {"metadata": {"total_parameters": count, "total_size": count * 2}, "weight_map": mapping})
        self.policy = {"model": {"hf_id": "synthetic-only", "revision": "synthetic-only",
                                 "config_sha256": config_sha, "index_sha256": index_sha},
                       "checkpoint": {"text_mapping": text, "excluded_mapping": excluded,
                                      "text_tensor_count": len(text), "excluded_vision_projector_tensor_count": len(excluded),
                                      "indexed_tensor_count": len(mapping), "shards": {}},
                       "selected_route": {"model_class": "transformers.Ministral3ForCausalLM",
                                          "backbone_class": "transformers.Ministral3Model"}}
        self.paths = {shard: self.root / shard for shard in self.shard_names}
        self.save_shards()
        backend._set_ieee()

    def save_shards(self):
        for shard, values in self.shards.items():
            self.save_file(values, str(self.paths[shard]))
            self.policy["checkpoint"]["shards"][shard] = {"local_size_bytes": self.paths[shard].stat().st_size}

    def load(self, paths=None, policy=None):
        return backend._load_native(self.root, self.paths if paths is None else paths,
                                    self.policy if policy is None else policy, device=self.torch.device("cpu"))

    def ids(self):
        # Cross the tiny original-position boundary to exercise native YARN/query scaling.
        return self.torch.tensor([[1, 5, 9, 7, 3, 6, 11, 4, 8, 12, 2]], dtype=self.torch.long)

    def reference(self):
        torch = self.torch
        config = self.TextConfig(**{key: value for key, value in self.text_config.to_dict().items() if key != "model_type"})
        config._attn_implementation = "sdpa"
        model = self.TextModel(config).to(dtype=torch.bfloat16).eval().requires_grad_(False)
        model.load_state_dict(self.native_state, strict=True)
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.float(), requires_grad=False)
        model.model.rotary_emb = self.Rotary(config)
        return model

    def test_four_disk_shards_convert_every_text_key_and_exclude_all_vision(self):
        torch = self.torch
        from safetensors import safe_open

        requested = []

        class ObservedOpen:
            def __init__(inner, *args, **kwargs):
                inner.context = safe_open(*args, **kwargs)
            def __enter__(inner):
                inner.handle = inner.context.__enter__()
                return inner
            def __exit__(inner, *args):
                return inner.context.__exit__(*args)
            def keys(inner):
                return inner.handle.keys()
            def get_tensor(inner, name):
                requested.append(name)
                self.assertTrue(name.startswith("language_model."), "excluded weights must never be deserialized")
                return inner.handle.get_tensor(name)

        with patch("safetensors.safe_open", ObservedOpen):
            model = self.load()
        self.assertIs(type(model), self.TextModel)
        self.assertEqual(set(requested), {"language_model." + name for name in self.native_state})
        for name, tensor in model.state_dict().items():
            expected = self.native_state[name].float() if name == "lm_head.weight" else self.native_state[name]
            torch.testing.assert_close(tensor, expected, atol=0, rtol=0)
            self.assertEqual(tensor.dtype, expected.dtype)
        self.assertFalse(any(tensor.is_meta for tensor in list(model.parameters()) + list(model.buffers())))
        original = self.Rotary(model.config)
        for name, value in model.model.rotary_emb.named_buffers():
            self.assertEqual(value.dtype, torch.float32)
            torch.testing.assert_close(value, dict(original.named_buffers())[name], atol=0, rtol=0)
        self.assertFalse(any("vision" in name or "projector" in name for name, _ in model.named_modules()))

    def test_same_forward_oracle_matches_official_full_last_row_and_full_vocab_mass(self):
        torch = self.torch
        model, reference = self.load(), self.reference()
        letters = {"A": 5, "B": 9}
        calls, projected = [], []
        hook = model.model.register_forward_pre_hook(lambda _m, _args: calls.append(True))
        head_hook = model.lm_head.register_forward_pre_hook(lambda _m, args: projected.append(tuple(args[0].shape)))
        # This separate full-sequence projection is tiny TEST ONLY, not production.
        cast = reference.lm_head.register_forward_pre_hook(lambda _m, args: (args[0].float(),))
        try:
            with torch.inference_mode():
                full = reference(input_ids=self.ids(), use_cache=False, logits_to_keep=0).logits
                expected = torch.log_softmax(full[:, -1, :], dim=-1)
            actual, oracle = backend._forward(model, self.ids(), letters, oracle=True)
        finally:
            hook.remove()
            head_hook.remove()
            cast.remove()
        self.assertEqual(calls, [True])
        self.assertEqual(projected, [(1, 1, model.config.hidden_size)])
        self.assertEqual(actual.shape, (1, model.config.vocab_size))
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
        self.assertLessEqual(oracle["max_abs_logit_error"], backend.ORACLE_ATOL)
        self.assertLessEqual(oracle["max_abs_logprob_error"], backend.ORACLE_ATOL)
        for letter, token in letters.items():
            self.assertAlmostEqual(oracle["raw_logprob"][letter], float(actual[0, token]), places=5)
        self.assertAlmostEqual(float(actual.exp().sum()), 1, places=6)
        self.assertLess(sum(math.exp(float(actual[0, token])) for token in letters.values()), 0.5)
        again, no_oracle = backend._forward(model, self.ids(), letters, oracle=False)
        self.assertIsNone(no_oracle)
        torch.testing.assert_close(again, actual, atol=0, rtol=0)

    def test_held_descriptor_paths_work_after_original_shard_rename(self):
        handles, paths = [], {}
        try:
            for shard, path in self.paths.items():
                handle = path.open("rb")
                handles.append(handle)
                paths[shard] = Path(f"/proc/self/fd/{handle.fileno()}")
                path.rename(path.with_suffix(".not-the-snapshot-name"))
            model = self.load(paths=paths)
            self.torch.testing.assert_close(model.model.embed_tokens.weight,
                                            self.native_state["model.embed_tokens.weight"], atol=0, rtol=0)
        finally:
            for handle in handles:
                handle.close()

    def test_every_shard_header_is_rejected_before_any_deserialization(self):
        # Put a wrong dtype in the LAST shard: earlier shards must not be loaded.
        name = next(iter(self.shards[self.shard_names[-1]]))
        self.shards[self.shard_names[-1]][name] = self.shards[self.shard_names[-1]][name].float()
        self.save_shards()
        with patch("safetensors.safe_open", side_effect=AssertionError("no tensor may be opened")):
            with self.assertRaisesRegex(ValueError, "header"):
                self.load()

    def test_wrong_shape_excluded_dtype_and_cross_shard_key_mapping_are_rejected(self):
        cases = ("shape", "excluded_dtype", "shard_mapping", "missing_shard", "config_hash")
        for case in cases:
            with self.subTest(case=case):
                if case == "shape":
                    name = next(iter(self.shards[self.shard_names[0]]))
                    original = self.shards[self.shard_names[0]][name]
                    self.shards[self.shard_names[0]][name] = original.reshape(-1)[:1].clone()
                    self.save_shards()
                    with self.assertRaisesRegex(ValueError, "header"):
                        self.load()
                    self.shards[self.shard_names[0]][name] = original
                    self.save_shards()
                elif case == "excluded_dtype":
                    item = self.policy["checkpoint"]["excluded_mapping"][0]
                    original = self.shards[item["shard"]][item["serialized"]]
                    self.shards[item["shard"]][item["serialized"]] = original.float()
                    self.save_shards()
                    with self.assertRaisesRegex(ValueError, "header"):
                        self.load()
                    self.shards[item["shard"]][item["serialized"]] = original
                    self.save_shards()
                elif case == "shard_mapping":
                    wrong = deepcopy(self.policy)
                    wrong["checkpoint"]["text_mapping"][0]["shard"] = self.shard_names[1]
                    with self.assertRaisesRegex(ValueError, "index"):
                        self.load(policy=wrong)
                elif case == "missing_shard":
                    with self.assertRaisesRegex(ValueError, "shard paths"):
                        self.load(paths={key: value for key, value in self.paths.items() if key != self.shard_names[-1]})
                else:
                    wrong = deepcopy(self.policy)
                    wrong["model"]["config_sha256"] = "0" * 64
                    with self.assertRaisesRegex(ValueError, "metadata changed"):
                        self.load(policy=wrong)

    def test_parent_untied_declaration_supplies_absent_native_flag_and_rejects_conflicts(self):
        config_path = self.root / "config.json"
        values = json.loads(config_path.read_text())
        self.assertNotIn("tie_word_embeddings", values["text_config"])
        model = self.load()
        self.assertIs(model.config.tie_word_embeddings, False)
        self.assertIs(model.config.use_cache, False)
        self.assertEqual((model.config.pad_token_id, model.config.bos_token_id, model.config.eos_token_id), (11, 1, 2))
        for invalid in (True, None, 0, "false"):
            with self.subTest(nested_tie=invalid):
                values["text_config"]["tie_word_embeddings"] = invalid
                policy = deepcopy(self.policy)
                policy["model"]["config_sha256"] = write_json(config_path, values)
                with self.assertRaisesRegex(ValueError, "native text configuration"):
                    self.load(policy=policy)

    def test_duplicate_header_names_and_overlapping_offsets_fail_before_loading(self):
        shard = self.shard_names[0]
        path = self.paths[shard]
        original = path.read_bytes()
        length = struct.unpack("<Q", original[:8])[0]
        header = json.loads(original[8:8 + length])
        name = next(name for name in header if name != "__metadata__")
        entry = json.dumps(header[name], separators=(",", ":"))
        duplicate = ("{" + json.dumps(name) + ":" + entry + "," + json.dumps(name) + ":" + entry + "}").encode()
        path.write_bytes(struct.pack("<Q", len(duplicate)) + duplicate + original[8 + length:])
        self.policy["checkpoint"]["shards"][shard]["local_size_bytes"] = path.stat().st_size
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            self.load()
        path.write_bytes(original)
        names = [key for key in header if key != "__metadata__"]
        header[names[1]]["data_offsets"] = header[names[0]]["data_offsets"]
        raw = json.dumps(header, separators=(",", ":")).encode()
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + original[8 + length:])
        self.policy["checkpoint"]["shards"][shard]["local_size_bytes"] = path.stat().st_size
        with self.assertRaises(ValueError):
            self.load()

    def test_cpu_geometry_cannot_load_real_sized_model_and_production_rejects_fixture_paths(self):
        wrong = deepcopy(self.policy)
        item = wrong["checkpoint"]["text_mapping"][0]
        item["expected_shape"] = [backend.TINY_PARAMETER_LIMIT + 1]
        # Update only the synthetic index metadata so the CPU size bound is reached.
        index_path = self.root / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        count = sum(math.prod(entry["expected_shape"])
                    for entry in wrong["checkpoint"]["text_mapping"] + wrong["checkpoint"]["excluded_mapping"])
        index["metadata"] = {"total_size": count * 2, "total_parameters": count}
        wrong["model"]["index_sha256"] = write_json(index_path, index)
        with self.assertRaisesRegex(ValueError, "tiny synthetic"):
            self.load(policy=wrong)
        with patch.object(backend, "check_runtime", return_value={}):
            with self.assertRaisesRegex(ValueError, "held verified descriptor"):
                backend.load_backend(self.root, self.paths, self.policy)


class PortableValidationTests(unittest.TestCase):
    def metrics(self):
        total = 80 * 2**30
        return {"schema": backend.METRICS_SCHEMA, "n_tokens": 11, "model_evaluations": 1,
                "wall_seconds": 0.1, "peak_allocated_bytes": 2**30, "peak_reserved_bytes": 2 * 2**30,
                "memory_total_bytes": total,
                "telemetry": {"free_bytes": total - 2 * 2**30, "total_bytes": total,
                              "allocated_bytes": 2**30, "reserved_bytes": 2 * 2**30},
                "oracle": {"passed": True, "same_backbone": True, "max_abs_logit_error": 0.,
                           "max_abs_logprob_error": 1e-6, "atol": backend.ORACLE_ATOL,
                           "raw_logprob": {"A": -3., "B": -4.}}}

    def test_metrics_gate_memory_nonfinite_oracle_and_forward_accounting_without_torch(self):
        metrics = self.metrics()
        with patch.dict(sys.modules, {"torch": None}):
            backend.validate_metrics(metrics, n_tokens=11, oracle=True)
            for mutate in (lambda v: v.update(model_evaluations=2),
                           lambda v: v.update(model_evaluations=True),
                           lambda v: v.update(wall_seconds=float("nan")),
                           lambda v: v.update(peak_reserved_bytes=79 * 2**30),
                           lambda v: v["telemetry"].update(free_bytes=0),
                           lambda v: v["oracle"].update(max_abs_logprob_error=2e-5),
                           lambda v: v["oracle"].update(same_backbone=False),
                           lambda v: v["oracle"]["raw_logprob"].update(A=1),
                           lambda v: v["oracle"]["raw_logprob"].update(B=float("nan"))):
                bad = deepcopy(metrics)
                mutate(bad)
                with self.assertRaises(ValueError):
                    backend.validate_metrics(bad, n_tokens=11, oracle=True)
            with self.assertRaises(ValueError):
                backend.validate_metrics(metrics, n_tokens=11, oracle=False)
            metrics["oracle"] = None
            backend.validate_metrics(metrics, n_tokens=11, oracle=False)

    def test_identity_is_exact_pinned_runtime_precision_device_and_load_integrity(self):
        policy = {"model": {"hf_id": "pinned", "revision": "r"},
                  "runtime": {"python": "3.13.13", "versions": {"torch": "2.11.0+cu128"},
                              "sources_sha256": {"model.py": "a" * 64}},
                  "selected_route": {"model_class": "transformers.Ministral3ForCausalLM",
                                     "backbone_class": "transformers.Ministral3Model"},
                  "checkpoint": {"text_tensor_count": 309, "excluded_vision_projector_tensor_count": 222,
                                 "shards": {f"shard{i}": {} for i in range(4)}}}
        identity = {"schema": backend.IDENTITY_SCHEMA, "model_id": "pinned", "revision": "r",
                    "runtime": dict(deepcopy(policy["runtime"]), cuda_runtime="12.8"),
                    "device": {"name": "NVIDIA A100 80GB PCIe", "uuid": "synthetic-fixture-not-a-run",
                               "total_memory_bytes": 80 * 2**30, "capability": [8, 0], "visible_devices": 1},
                    "precision": dict(backend.PRECISION), "attention": dict(backend.ATTENTION),
                    "loading": {"route": backend.LOAD_ROUTE, "conversion": backend.CONVERSION,
                                "model_class": policy["selected_route"]["model_class"],
                                "backbone_class": policy["selected_route"]["backbone_class"],
                                "text_tensors": 309, "excluded_tensors": 222, "shards": sorted(policy["checkpoint"]["shards"]),
                                "header_verified": True, "all_parameters_loaded": True, "no_meta_tensors": True,
                                "rotary_native_fp32": True, "wall_seconds": 0.1,
                                "peak_allocated_bytes": 2**30, "peak_reserved_bytes": 2 * 2**30}}
        with patch.dict(sys.modules, {"torch": None}):
            backend.validate_identity(identity, policy)
            for section, key, value in (("precision", "tf32", True), ("precision", "rotary", "bfloat16"),
                                        ("attention", "math_fallback", True), ("device", "visible_devices", 2),
                                        ("device", "name", "NVIDIA A100-SXM4-80GB"),
                                        ("loading", "all_parameters_loaded", False), ("loading", "text_tensors", 308),
                                        ("loading", "no_meta_tensors", False)):
                bad = deepcopy(identity)
                bad[section][key] = value
                with self.assertRaises(ValueError):
                    backend.validate_identity(bad, policy)
        scorer = backend._CudaScorer(None, identity)
        snapshot = scorer.identity
        snapshot["attention"]["math_fallback"] = True
        self.assertFalse(scorer.identity["attention"]["math_fallback"])


if __name__ == "__main__":
    unittest.main()
