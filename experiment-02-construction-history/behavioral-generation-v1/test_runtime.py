"""CPU-only synthetic engineering tests; no study prompts or real tensor reads."""
from copy import deepcopy
import builtins
import hashlib
import importlib.util
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location("behavioral_native_runtime_tested", Path(__file__).with_name("runtime.py"))
runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runtime)


class MetadataTests(unittest.TestCase):
    def test_policy_authenticates_native_stops_geometry_and_complete_official_lfs(self):
        original_import = builtins.__import__
        original_open = Path.open
        def safe_import(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("metadata imported torch")
            return original_import(name, *args, **kwargs)
        def safe_open(path, *args, **kwargs):
            if path.suffix in {".safetensors", ".pt", ".bin", ".gguf", ".pth"}:
                raise AssertionError("metadata opened tensor bytes")
            return original_open(path, *args, **kwargs)
        with patch("builtins.__import__", safe_import), patch.object(Path, "open", safe_open), patch.object(socket.socket, "connect", side_effect=AssertionError("network")):
            policy = runtime.make_policy()
            payload = runtime.bundle_metadata(policy)
            self.assertEqual(runtime._canonical(policy), runtime._canonical(runtime.make_policy()))
            for evaluator, stops in (("qwen", [248044, 248046]), ("ministral", [2])):
                entry = policy["models"][evaluator]
                self.assertEqual(entry["stop_ids"], stops)
                self.assertEqual(entry["max_position_embeddings"], 262144)
                self.assertEqual(len(entry["shards"]), 4)
                self.assertNotIn("consolidated.safetensors", entry["shards"])
                tokenizer = runtime.tokenizer_for(evaluator, policy)
                self.assertEqual(tokenizer.encode(runtime.CALIBRATION_TEXT, add_special_tokens=False), entry["calibration_token_ids"])
                self.assertFalse(set(entry["calibration_token_ids"]) & set(tokenizer.all_special_ids))
                for name, shard in entry["shards"].items():
                    runtime._check_entry(name, shard)
                    self.assertEqual(len(shard["lfs_sha256"]), 64)
                for stop in stops:
                    self.assertIsInstance(tokenizer.convert_ids_to_tokens(stop), str)
                    self.assertEqual(tokenizer.convert_tokens_to_ids(tokenizer.convert_ids_to_tokens(stop)), stop)
                self.assertEqual(set(entry["native_shapes"]), set(entry["text_mapping"].values()))
            self.assertEqual(policy["models"]["qwen"]["vocab_size"], 248320)
            self.assertEqual(policy["models"]["qwen"]["tokenizer_vocab_size"], 248070)
            self.assertIsNone(runtime.tokenizer_for("qwen", policy).convert_ids_to_tokens(248319))
            self.assertNotIn("model-metadata/qwen/generation_config.json", payload)
            self.assertIn("model-metadata/ministral/generation_config.json", payload)
            self.assertEqual(policy["runtime"]["versions"], runtime.VERSIONS)

    def test_sealed_tokenizers_need_no_original_cache(self):
        policy = runtime.make_policy()
        payload = runtime.bundle_metadata(policy)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, raw in payload.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            with patch.object(runtime, "__file__", str(root / "runtime.py")), patch.object(runtime, "_cache", side_effect=AssertionError("sealed tokenizer used cache")):
                for evaluator in runtime.PINS:
                    tokenizer = runtime.tokenizer_for(evaluator, policy)
                    self.assertEqual(tokenizer.encode("A", add_special_tokens=False), [policy["models"][evaluator]["label_ids"]["A"]])
                path = root / "model-metadata/qwen/tokenizer_config.json"
                path.write_bytes(path.read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "Metadata"):
                    runtime.tokenizer_for("qwen", policy)

    def test_policy_stop_and_lfs_mutations_fail_before_runtime(self):
        for evaluator in runtime.PINS:
            _, tree = runtime._tree(evaluator)
            name = next(name for name in tree if name.endswith(".safetensors") and name != "consolidated.safetensors")
            entry = deepcopy(tree[name])
            entry["lfs_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "pointer"):
                runtime._check_entry(name, entry)
        policy = runtime.make_policy()
        policy["models"]["qwen"]["stop_ids"] = [248044]
        with self.assertRaisesRegex(ValueError, "policy"):
            runtime.tokenizer_for("qwen", policy)

    def test_gpu_uuid_normalization_preserves_exact_hardware_identity(self):
        bare = "01234567-89ab-cdef-0123-456789abcdef"
        self.assertEqual(runtime.normalize_gpu_uuid(bare), bare)
        self.assertEqual(runtime.normalize_gpu_uuid("GPU-" + bare.upper()), bare)
        for invalid in ("", "GPU-unknown", "0", bare + " ", bare.replace("-", ""), None):
            with self.assertRaises(ValueError):
                runtime.normalize_gpu_uuid(invalid)


    def test_portable_identity_gate_rejects_runtime_weight_and_geometry_substitution(self):
        policy = runtime.make_policy()
        for evaluator, entry in policy["models"].items():
            head_elements = entry["vocab_size"] * entry["text_config"]["hidden_size"]
            dtype_elements = {"float32": head_elements, "bfloat16": entry["parameter_elements"] - head_elements}
            identity = {
                "schema": runtime.SCHEMA + "-identity", "evaluator": evaluator,
                "policy_sha256": runtime._sha(runtime._canonical(policy)), "runtime": deepcopy(policy["runtime"]),
                "hf_id": entry["hf_id"], "revision": entry["revision"], "tree_sha256": entry["tree_sha256"],
                "config_sha256": entry["metadata"]["config.json"]["sha256"],
                "tokenizer_sha256": entry["metadata"]["tokenizer.json"]["sha256"],
                "stop_ids": entry["stop_ids"], "vocab_size": entry["vocab_size"],
                "max_position_embeddings": entry["max_position_embeddings"],
                "precision": runtime.PRECISION, "execution": runtime.EXECUTION,
                "qwen_kernels": ({**runtime._kernel_policy(policy["runtime"]),
                                   "observed_calls": {key: 1 for key in runtime.QWEN_FUNCTIONS}}
                                  if evaluator == "qwen" else None),
                "device": {"name": "synthetic identity fixture, not a measured device",
                           "uuid": "GPU-01234567-89ab-cdef-0123-456789abcdef",
                           "capability": [8, 0], "total_memory_bytes": 80 * 2**30, "visible_devices": 1},
                "loading": {
                    "model_class": entry["model_class"], "backbone_class": entry["backbone_class"],
                    "parameter_tensors": len(entry["text_mapping"]), "parameter_elements": entry["parameter_elements"],
                    "parameter_bytes": 4 * head_elements + 2 * dtype_elements["bfloat16"],
                    "parameter_elements_by_dtype": dtype_elements, "device": "cuda:0",
                    "head_shape": [entry["vocab_size"], entry["text_config"]["hidden_size"]],
                    "head_dtype": "float32", "head_tied": False,
                    "rotary_class": "Qwen3_5TextRotaryEmbedding" if evaluator == "qwen" else "Ministral3RotaryEmbedding",
                    "rotary_dtype": "float32", "all_parameters_loaded": True, "no_meta_tensors": True,
                    "text_mapping_sha256": runtime._sha(runtime._canonical(entry["text_mapping"])),
                    "excluded_tensor_count": len(entry["excluded_tensors"])},
                "shards": {name: {"sha256": source["lfs_sha256"], "bytes_verified": source["size"],
                                  "descriptor_stat": [1, index + 1, 0o100644, 1, source["size"], 1, 1],
                                  "held_descriptor": True}
                           for index, (name, source) in enumerate(entry["shards"].items())},
                "evidence": "loader-observed; externally authenticated receipt required; JSON is not independent attestation"}
            # Portable validation checks structure/binding; it cannot independently
            # prove execution. The native backend has no supplied-identity argument.
            runtime.validate_identity(evaluator, policy, identity)
            if evaluator == "qwen":
                initial = deepcopy(identity)
                initial["qwen_kernels"]["observed_calls"] = {key: 0 for key in runtime.QWEN_FUNCTIONS}
                runtime.validate_identity(evaluator, policy, initial)
            mutations = [
                lambda value: value["runtime"]["versions"].__setitem__("numpy", "other"),
                lambda value: value.__setitem__("vocab_size", entry["vocab_size"] - 1),
                lambda value: value.__setitem__("stop_ids", []),
                lambda value: value["loading"].__setitem__("head_tied", True),
                lambda value: value["loading"].__setitem__("parameter_elements", entry["parameter_elements"] - 1),
                lambda value: next(iter(value["shards"].values())).__setitem__("sha256", "0" * 64),
                lambda value: value["device"].__setitem__("uuid", "not-a-gpu-uuid"),
            ]
            for mutate in mutations:
                changed = deepcopy(identity)
                mutate(changed)
                with self.assertRaises(ValueError):
                    runtime.validate_identity(evaluator, policy, changed)
            if evaluator == "qwen":
                for field, replacement in (("strategy", "silent-reference-fallback"),
                                            ("used_packages", {"flash-linear-attention": "other"})):
                    changed = deepcopy(identity)
                    changed["qwen_kernels"][field] = replacement
                    with self.assertRaises(ValueError):
                        runtime.validate_identity(evaluator, policy, changed)


class NativeGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from safetensors.torch import save_file
        # Import the exact pinned native classes before forbidding CUDA queries.
        runtime._classes("qwen")
        runtime._classes("ministral")
        cls.torch = torch
        cls.save_file = staticmethod(save_file)
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        runtime._set_ieee()

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def setUp(self):
        self.torch.manual_seed(9281)
        for target in (patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")),
                       patch.object(self.torch.cuda, "init", side_effect=AssertionError("CUDA forbidden")),
                       patch.object(self.torch.cuda, "is_available", side_effect=AssertionError("CUDA forbidden"))):
            target.start()
            self.addCleanup(target.stop)
        # CPU-only fixtures explicitly use authenticated native Torch bodies.
        # Production never patches these globals and requires installed FLA.
        from transformers.models.qwen3_5 import modeling_qwen3_5 as native
        for attribute, _ in runtime.QWEN_FUNCTIONS.values():
            original = getattr(native, attribute)
            target = patch.object(native, attribute, runtime.inspect.unwrap(original))
            target.start()
            self.addCleanup(target.stop)

    def test_native_kernel_observation_and_in_session_substitution_gate(self):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as native
        model, entry = self.tiny("qwen")
        backend = runtime._NativeBackend("qwen", model, entry, synthetic=True)
        self.addCleanup(backend.close)
        previous = runtime.sys.getprofile()
        state = backend.begin([1, 5, 9])
        state.advance(13)
        self.assertIs(runtime.sys.getprofile(), previous)
        self.assertEqual(backend.kernel_calls, {key: 1 for key in runtime.QWEN_FUNCTIONS})
        with patch.object(native, "torch_recurrent_gated_delta_rule", lambda *args, **kwargs: None):
            with self.assertRaisesRegex(ValueError, "implementation changed"):
                state.advance(17)
        state.close()

    def test_native_hybrid_cache_checks_values_initialization_and_geometry(self):
        model, entry = self.tiny("qwen", bf16=True)
        backend = runtime._NativeBackend("qwen", model, entry, synthetic=True)
        self.addCleanup(backend.close)
        state = backend.begin([1, 5, 9])
        layer = state.cache.layers[0]
        def validate():
            runtime._validate_qwen_cache_layer(layer, model.config, device=backend.device,
                                              dtype=model.model.embed_tokens.weight.dtype)
        validate()
        for attribute, initialized in (("conv_states", "is_conv_states_initialized"),
                                       ("recurrent_states", "is_recurrent_states_initialized")):
            values = getattr(layer, attribute)
            original = values[0]
            try:
                # The key remains 0: validation must inspect the tensor value.
                values[0] = None
                with self.assertRaisesRegex(ValueError, "state"):
                    validate()
                values[0] = original[..., :-1]
                with self.assertRaisesRegex(ValueError, "shape"):
                    validate()
            finally:
                values[0] = original
            flags = getattr(layer, initialized)
            flags[0] = False
            try:
                with self.assertRaisesRegex(ValueError, "uninitialized"):
                    validate()
            finally:
                flags[0] = True
        state.advance(13)
        state.advance(17)
        validate()
        state.close()

    def tiny(self, evaluator, *, bf16=False):
        torch = self.torch
        config_class, model_class, _, rotary_class = runtime._classes(evaluator)
        values = dict(vocab_size=37, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                      max_position_embeddings=256, pad_token_id=0, bos_token_id=1,
                      eos_token_id=2, use_cache=True, tie_word_embeddings=False)
        if evaluator == "qwen":
            values.update(layer_types=["linear_attention", "full_attention"], linear_conv_kernel_dim=4,
                          linear_key_head_dim=4, linear_value_head_dim=4,
                          linear_num_key_heads=1, linear_num_value_heads=2,
                          rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                           "partial_rotary_factor": 1.0, "mrope_section": [2, 1, 1]})
        else:
            values.update(sliding_window=None, rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0,
                          "factor": 8.0, "original_max_position_embeddings": 8,
                          "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0,
                          "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1})
        config = config_class(**values)
        config._attn_implementation = "sdpa"
        model = model_class(config)
        if bf16:
            model.to(dtype=torch.bfloat16)
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.float(), requires_grad=False)
        model.model.rotary_emb = rotary_class(config)
        model.eval().requires_grad_(False)
        names = dict(model.named_parameters())
        entry = {**runtime.PINS[evaluator], "text_config": config.to_dict(), "vocab_size": 37,
                 "max_position_embeddings": 256, "text_mapping": {name: name for name in names},
                 "excluded_tensors": [], "native_shapes": runtime._native_shapes(evaluator, config.to_dict()),
                 "parameter_elements": sum(t.numel() for t in names.values())}
        self.assertEqual({name: list(t.shape) for name, t in names.items()}, entry["native_shapes"])
        return model, entry

    def reference(self, model, ids):
        torch = self.torch
        def fp32_row(module, args):
            return (args[0].float(),)
        hook = model.lm_head.register_forward_pre_hook(fp32_row)
        try:
            with torch.inference_mode():
                output = model(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1)
                return torch.log_softmax(output.logits[0, 0], dim=-1).numpy()
        finally:
            hook.remove()

    def test_real_native_prefill_and_two_cached_steps_match_full_prefix(self):
        import numpy as np
        for evaluator in ("qwen", "ministral"):
            for bf16 in (False, True):
                with self.subTest(evaluator=evaluator, original_bf16=bf16):
                    model, entry = self.tiny(evaluator, bf16=bf16)
                    backend = runtime._NativeBackend(evaluator, model, entry, synthetic=True)
                    self.addCleanup(backend.close)
                    # Cross native Ministral YARN's original-position boundary.
                    ids = [1, 5, 9, 7, 3, 6, 11, 4, 8, 12, 2]
                    state = backend.begin(ids)
                    first = state.logprobs().copy()
                    for continuation in (None, 13, 17):
                        if continuation is not None:
                            state.advance(continuation)
                            ids.append(continuation)
                        actual = state.logprobs()
                        self.assertEqual(actual.dtype, np.dtype("float32"))
                        self.assertEqual(actual.shape, (37,))
                        self.assertFalse(actual.flags.writeable)
                        np.testing.assert_allclose(actual, self.reference(model, ids), atol=2e-3 if bf16 else 2e-6, rtol=0)
                        self.assertAlmostEqual(float(np.exp(actual.astype(np.float64)).sum()), 1.0, places=6)
                        self.assertEqual(state.cache.get_seq_length(), len(ids))
                    self.assertEqual(state.metrics["forwards"], 3)
                    self.assertEqual(state.metrics["cached_tokens"], 2)
                    self.assertLessEqual(state.metrics["max_abs_head_oracle_error"], 1e-5)
                    if evaluator == "qwen":
                        layer = state.cache.layers[0]
                        self.assertTrue(layer.conv_states)
                        self.assertTrue(layer.recurrent_states)
                        self.assertEqual(layer.recurrent_states[0].dtype, self.torch.float32)
                    state.close()
                    with self.assertRaisesRegex(ValueError, "Closed"):
                        state.logprobs()
                    again = backend.begin(ids[:-2])
                    np.testing.assert_array_equal(again.logprobs(), first)
                    again.close()

    def disk_fixture(self, evaluator, root):
        model, entry = self.tiny(evaluator, bf16=True)
        serialized = {}
        mapping = {}
        for native, tensor in model.state_dict().items():
            source = ("model.language_model." + native.removeprefix("model.") if native.startswith("model.") else native) if evaluator == "qwen" else "language_model." + native
            mapping[source] = native
            serialized[source] = tensor.to(self.torch.bfloat16).clone()
        excluded = "model.visual.synthetic.weight" if evaluator == "qwen" else "vision_tower.synthetic.weight"
        serialized[excluded] = self.torch.zeros((2, 3), dtype=self.torch.bfloat16)
        names = [f"synthetic-{index}.safetensors" for index in range(4)]
        shards = {name: {} for name in names}
        weight_map = {}
        for index, (name, tensor) in enumerate(sorted(serialized.items())):
            shard = names[index % 4]
            shards[shard][name] = tensor
            weight_map[name] = shard
        entry["text_mapping"] = mapping
        entry["excluded_tensors"] = [excluded]
        entry["index"] = {"metadata": {"total_size": sum(t.numel() * t.element_size() for t in serialized.values())}, "weight_map": weight_map}
        entry["shards"] = {}
        for shard, tensors in shards.items():
            path = root / shard
            self.save_file(tensors, str(path))
            entry["shards"][shard] = {"size": path.stat().st_size, "lfs_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        return entry

    def test_genuine_tiny_native_shards_preserve_precision_and_subset_loading(self):
        import numpy as np
        for evaluator in ("qwen", "ministral"):
            with self.subTest(evaluator=evaluator), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                entry = self.disk_fixture(evaluator, root)
                held = []
                try:
                    for name in sorted(entry["shards"]):
                        held.append(runtime._HeldShard(root / name, root, entry["shards"][name]))
                    paths = {name: Path(f"/proc/self/fd/{item.fd}") for name, item in zip(sorted(entry["shards"]), held)}
                    model, inventory = runtime._load_native(evaluator, entry, paths, device=self.torch.device("cpu"))
                    self.assertEqual(model.lm_head.weight.dtype, self.torch.float32)
                    self.assertEqual(model.model.embed_tokens.weight.dtype, self.torch.bfloat16)
                    self.assertNotEqual(model.lm_head.weight.untyped_storage().data_ptr(), model.model.embed_tokens.weight.untyped_storage().data_ptr())
                    self.assertIn(entry["excluded_tensors"][0], inventory)
                    self.assertEqual(set(dict(model.named_parameters())), set(entry["text_mapping"].values()))
                    backend = runtime._NativeBackend(evaluator, model, entry, synthetic=True)
                    state = backend.begin([1, 5, 8, 9, 10, 4, 6, 7, 11])
                    for token in (13, 17):
                        state.advance(token)
                    self.assertTrue(np.isfinite(state.logprobs()).all())
                    backend.close()
                finally:
                    for item in held:
                        os.close(item.fd)

    def test_corrupt_shards_and_mutated_held_inode_fail_before_consumption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "synthetic.safetensors"
            path.write_bytes(b"synthetic raw bytes only")
            expected = {"size": path.stat().st_size, "lfs_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            held = runtime._HeldShard(path, root, expected)
            try:
                path.write_bytes(b"x" * expected["size"])
                with self.assertRaisesRegex(ValueError, "changed"):
                    held.assert_unchanged()
            finally:
                os.close(held.fd)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                runtime._HeldShard(path, root, expected)

    def test_json_identity_cannot_self_attest_or_override_actual_native_head(self):
        for evaluator in ("qwen", "ministral"):
            model, entry = self.tiny(evaluator)
            backend = runtime._NativeBackend(evaluator, model, entry, synthetic=True)
            with self.assertRaisesRegex(ValueError, "cannot attest"):
                _ = backend.identity
            with self.assertRaisesRegex(ValueError, "internally verified"):
                runtime._NativeBackend(evaluator, model, entry, held=(), runtime={"claimed_verified": True})
            model.identity = {"head_dtype": "float32", "all_parameters_loaded": True}
            model.lm_head.weight = self.torch.nn.Parameter(model.lm_head.weight.bfloat16(), requires_grad=False)
            with self.assertRaisesRegex(ValueError, "FP32 head"):
                runtime._inspect_model(evaluator, model, entry)
            backend.close()

    def test_full_128_position_reservation_and_cache_lifetime_are_enforced(self):
        model, entry = self.tiny("ministral")
        entry["max_position_embeddings"] = 130
        backend = runtime._NativeBackend("ministral", model, entry, synthetic=True)
        with self.assertRaisesRegex(ValueError, "128"):
            backend.begin([1, 3, 4])
        state = backend.begin([1, 3])
        with self.assertRaisesRegex(ValueError, "one generation"):
            backend.begin([1])
        backend.close()
        with self.assertRaisesRegex(ValueError, "Closed"):
            state.advance(5)


if __name__ == "__main__":
    unittest.main()
