"""Offline synthetic-only compatibility proofs; no pretrained loads or CUDA.

Run in a fresh process with USE_TORCH=1, CUDA_VISIBLE_DEVICES='',
HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. Publication's torch=None sentinel
must not be applied to this CPU-only test process.
"""
import builtins
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location("ministral_compatibility_under_test", Path(__file__).with_name("compatibility.py"))
compatibility = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compatibility)


def tiny_config_dict():
    return {
        "model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"],
        "dtype": "bfloat16", "tie_word_embeddings": False, "transformers_version": "synthetic",
        "spatial_merge_size": 2, "multimodal_projector_bias": False, "vision_feature_layer": -1,
        "text_config": {
            "model_type": "ministral3", "vocab_size": 37, "hidden_size": 16,
            "intermediate_size": 24, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 8, "tie_word_embeddings": False,
            "max_position_embeddings": 64, "sliding_window": None,
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 8.0,
                                "original_max_position_embeddings": 8, "beta_fast": 32.0,
                                "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                                "llama_4_scaling_beta": 0.1},
        },
        "vision_config": {
            "model_type": "pixtral", "hidden_size": 8, "intermediate_size": 16,
            "num_hidden_layers": 1, "num_attention_heads": 2, "patch_size": 2,
            "image_size": 4, "num_channels": 3,
        },
    }


def synthetic_index(config):
    shapes = {"language_model." + name: shape for name, shape in compatibility.text_shapes(config["text_config"]).items()}
    shapes.update(compatibility._vision_shapes(config))
    count = sum(__import__("math").prod(shape) for shape in shapes.values())
    return {"metadata": {"total_parameters": count, "total_size": count * 2},
            "weight_map": {name: "model-00001-of-00001.safetensors" for name in shapes}}


class MetadataCompatibilityTests(unittest.TestCase):
    def test_inventory_rejects_missing_foreign_or_inconsistent_checkpoint(self):
        config = tiny_config_dict()
        index = synthetic_index(config)
        cases = []
        missing = deepcopy(index)
        del missing["weight_map"]["language_model.lm_head.weight"]
        cases.append((config, missing))
        foreign = deepcopy(index)
        foreign["weight_map"]["model.layers.0.linear_attn.in_proj_qkv.weight"] = "model-00001-of-00001.safetensors"
        cases.append((config, foreign))
        bad_size = deepcopy(index)
        bad_size["metadata"]["total_size"] -= 2
        cases.append((config, bad_size))
        traversal = deepcopy(index)
        traversal["weight_map"]["language_model.lm_head.weight"] = "../model-00001-of-00001.safetensors"
        cases.append((config, traversal))
        for mutation in ({"tie_word_embeddings": True}, {"quantization_config": {"bits": 8}},
                         {"model_type": "qwen3_5"}, {"dtype": "float16"}):
            changed = deepcopy(config)
            changed.update(mutation)
            cases.append((changed, index))
        changed = deepcopy(config)
        changed["text_config"]["tie_word_embeddings"] = True
        cases.append((changed, index))
        for bad_config, bad_index in cases:
            with self.subTest(config=bad_config, index=bad_index), self.assertRaises(ValueError):
                compatibility.checkpoint_inventory(bad_config, bad_index)

    def test_tensor_file_hashing_is_forbidden_before_open(self):
        for suffix in ("safetensors", "bin", "pt", "pth", "gguf"):
            with self.subTest(suffix=suffix), patch.object(Path, "read_bytes", side_effect=AssertionError("opened weights")):
                with self.assertRaisesRegex(ValueError, "tensor reads are forbidden"):
                    compatibility._metadata_bytes(Path("synthetic." + suffix))

    def test_audit_distinguishes_missing_weights_from_authenticated_metadata(self):
        config = tiny_config_dict()
        index = synthetic_index(config)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "cache" / compatibility.REVISION
            snapshot.mkdir(parents=True)
            source = b"# synthetic legacy scorer fixture\n"
            source_sha = hashlib.sha256(source).hexdigest()
            scorer = root / "src" / "exp02" / "scorer.py"
            scorer.parent.mkdir(parents=True)
            scorer.write_bytes(source)
            parent = json.dumps({"external_dependencies_sha256": {"src/exp02/scorer.py": source_sha}}).encode()
            freeze = root / "replication-final-code-score-v1" / "freeze.json"
            freeze.parent.mkdir()
            freeze.write_bytes(parent)
            contents = {
                "config.json": json.dumps(config).encode(),
                "model.safetensors.index.json": json.dumps(index).encode(),
                "chat_template.jinja": b"SYNTHETIC {today} {yesterday}",
                "tokenizer.json": b"{}", "tokenizer_config.json": b"{}",
                "special_tokens_map.json": b"{}", "tekken.json": b"{}",
            }
            for name, content in contents.items():
                (snapshot / name).write_bytes(content)
            pins = {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()}
            versions = {name: "synthetic-test-only" for name in ("transformers", "tokenizers", "huggingface-hub")}
            real_import = builtins.__import__
            real_read = Path.read_bytes

            def no_model_import(name, *args, **kwargs):
                if name.split(".")[0] in {"torch", "transformers"}:
                    raise AssertionError("metadata audit imported a model runtime")
                return real_import(name, *args, **kwargs)

            def metadata_only(path):
                if path.suffix == ".safetensors":
                    raise AssertionError("metadata audit read a checkpoint shard")
                return real_read(path)

            with (patch.multiple(compatibility, METADATA_PINS=pins, SCORER_SHA256=source_sha,
                                 PARENT_FREEZE_SHA256=hashlib.sha256(parent).hexdigest()),
                  patch.object(compatibility, "_snapshot", return_value=snapshot),
                  patch.object(compatibility, "_installed_runtime", return_value={"versions": versions}),
                  patch.object(builtins, "__import__", side_effect=no_model_import),
                  patch.object(Path, "read_bytes", metadata_only),
                  patch.object(socket.socket, "connect", side_effect=AssertionError("network used"))):
                result = compatibility.audit(root)
                repeated = compatibility.audit(root)
            self.assertEqual(result, repeated)
            self.assertFalse(result["checkpoint"]["all_indexed_shards_locally_present"])
            self.assertFalse(result["checkpoint"]["weight_content_hashes_verified"])
            self.assertEqual(result["checkpoint"]["remote_weight_availability"], "unknown; not queried")
            self.assertFalse(result["checkpoint"]["actual_tensor_shapes_dtypes_verified"])
            self.assertEqual(result["execution"]["scientific_scores"], 0)
            self.assertFalse(result["execution"]["inference_performed"])
            self.assertEqual(result["tokenizer"]["template_sha256"], pins["chat_template.jinja"])
            self.assertNotEqual(result["tokenizer"]["date_bound_template_sha256"], pins["chat_template.jinja"])
            # No output artifacts or placeholder scientific results are published by audit.
            self.assertEqual(sorted(path.name for path in snapshot.iterdir()), sorted(contents))


class NativeProjectionProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Ministral3Config, Ministral3ForCausalLM, Mistral3Config, Mistral3ForConditionalGeneration, PixtralVisionConfig

        cls.torch = torch
        cls.TextConfig = Ministral3Config
        cls.TextModel = Ministral3ForCausalLM
        cls.MultimodalConfig = Mistral3Config
        cls.MultimodalModel = Mistral3ForConditionalGeneration
        cls.VisionConfig = PixtralVisionConfig

    def setUp(self):
        self.torch.manual_seed(714)
        # Prohibit both pretrained discovery and CUDA use even though torch is enabled.
        from transformers import PreTrainedModel
        self.pretrained = patch.object(PreTrainedModel, "from_pretrained", side_effect=AssertionError("pretrained load forbidden"))
        self.pretrained.start()
        self.addCleanup(self.pretrained.stop)
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden"))
        self.network.start()
        self.addCleanup(self.network.stop)

    def native(self, dtype=None):
        values = tiny_config_dict()["text_config"]
        config = self.TextConfig(**{key: value for key, value in values.items() if key != "model_type"},
                                 pad_token_id=0, bos_token_id=1, eos_token_id=2)
        config._attn_implementation = "sdpa"
        model = self.TextModel(config).eval().requires_grad_(False)
        return model if dtype is None else model.to(dtype=dtype)

    def ids(self):
        # Crossing the tiny original-position limit also exercises native query scaling/YARN.
        return self.torch.tensor([[1, 5, 9, 7, 3, 6, 11, 4, 8, 12, 2]], dtype=self.torch.long)

    def test_last_row_matches_official_full_forward_and_last_position_oracles(self):
        torch = self.torch
        model = self.native()
        ids = self.ids()
        with torch.inference_mode():
            full = model(input_ids=ids, use_cache=False, logits_to_keep=0).logits
            last = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        self.assertEqual(full.shape, (1, ids.shape[1], model.config.vocab_size))
        torch.testing.assert_close(full[:, -1:, :], last, atol=1e-6, rtol=1e-6)
        expected = torch.log_softmax(full[:, -1, :].float(), dim=-1)
        proof = compatibility.TinyNativeLastToken(model)
        projected_shapes = []
        hook = model.lm_head.register_forward_pre_hook(lambda _head, args: projected_shapes.append(tuple(args[0].shape)))
        try:
            actual = proof.logprobs(ids)
            scores = proof.score(ids, {"A": 5, "B": 9})
        finally:
            hook.remove()
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        self.assertEqual(projected_shapes, [(1, model.config.hidden_size)] * 2)
        self.assertAlmostEqual(float(actual.exp().sum()), 1.0, places=6)
        self.assertAlmostEqual(scores["A"], float(expected[0, 5]), places=6)
        self.assertAlmostEqual(scores["B"], float(expected[0, 9]), places=6)
        # Full-vocabulary mass must not be renormalized over only the two answers.
        self.assertLess(sum(__import__("math").exp(value) for value in scores.values()), 0.5)

    def test_nested_upstream_inventory_and_conversion_match_multimodal_hf_oracle(self):
        torch = self.torch
        text = self.native().config
        vision_values = tiny_config_dict()["vision_config"]
        vision = self.VisionConfig(**{key: value for key, value in vision_values.items() if key != "model_type"})
        config = self.MultimodalConfig(text_config=text, vision_config=vision,
                                      tie_word_embeddings=False, spatial_merge_size=2)
        config._attn_implementation = "sdpa"
        multimodal = self.MultimodalModel(config).eval().requires_grad_(False)
        serialized = {}
        for name, tensor in multimodal.state_dict().items():
            if name.startswith("model.language_model."):
                upstream = "language_model.model." + name.removeprefix("model.language_model.")
            elif name == "lm_head.weight":
                upstream = "language_model.lm_head.weight"
            elif name.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
                upstream = name.removeprefix("model.")
            else:
                self.fail("Uninventoried official HF parameter: " + name)
            serialized[upstream] = tensor
        values = config.to_dict()
        values.update(architectures=["Mistral3ForConditionalGeneration"], dtype="bfloat16")
        parameters = sum(tensor.numel() for tensor in serialized.values())
        index = {"metadata": {"total_parameters": parameters, "total_size": parameters * 2},
                 "weight_map": {name: "model-00001-of-00001.safetensors" for name in serialized}}
        inventory = compatibility.checkpoint_inventory(values, index)
        for item in inventory["text_mapping"] + inventory["excluded_mapping"]:
            self.assertEqual(item["expected_shape"], list(serialized[item["serialized"]].shape))
        text_state = {name: tensor for name, tensor in serialized.items() if name.startswith("language_model.")}
        native = self.native()
        compatibility.load_tiny_upstream_text(native, text_state)
        ids = self.ids()
        with torch.inference_mode():
            expected = torch.log_softmax(multimodal(input_ids=ids, use_cache=False).logits[:, -1, :], dim=-1)
        actual = compatibility.TinyNativeLastToken(native).logprobs(ids)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_strict_conversion_rejects_partial_or_wrong_tensors_before_mutation(self):
        torch = self.torch
        source, target = self.native(), self.native()
        state = {"language_model." + name: tensor for name, tensor in source.state_dict().items()}
        before = target.model.embed_tokens.weight.detach().clone()
        cases = []
        missing = dict(state)
        del missing["language_model.lm_head.weight"]
        cases.append(missing)
        extra = dict(state, **{"language_model.unknown.weight": torch.zeros(1)})
        cases.append(extra)
        wrong_shape = dict(state)
        wrong_shape["language_model.lm_head.weight"] = torch.zeros(1)
        cases.append(wrong_shape)
        wrong_dtype = dict(state)
        wrong_dtype["language_model.lm_head.weight"] = state["language_model.lm_head.weight"].to(torch.bfloat16)
        cases.append(wrong_dtype)
        for invalid in cases:
            with self.subTest(keys=tuple(invalid)), self.assertRaises(ValueError):
                compatibility.load_tiny_upstream_text(target, invalid)
            torch.testing.assert_close(target.model.embed_tokens.weight, before, atol=0, rtol=0)

    def test_bf16_head_promotion_preserves_backbone_and_full_vocab_fp32_math(self):
        torch = self.torch
        model = self.native(torch.bfloat16)
        embedding = model.model.embed_tokens.weight
        embedding_before = embedding.detach().clone()
        proof = compatibility.TinyNativeLastToken(model)
        self.assertEqual(embedding.dtype, torch.bfloat16)
        self.assertEqual(model.lm_head.weight.dtype, torch.float32)
        torch.testing.assert_close(embedding, embedding_before, atol=0, rtol=0)
        with torch.inference_mode():
            hidden = model.model(input_ids=self.ids(), use_cache=False).last_hidden_state[:, -1, :]
            expected = torch.log_softmax(hidden.float() @ model.lm_head.weight.T, dim=-1)
        actual = proof.logprobs(self.ids())
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_rejects_silent_ties_non_sdpa_and_reduced_head_math(self):
        model = self.native()
        model.lm_head.weight = model.model.embed_tokens.weight
        with self.assertRaisesRegex(ValueError, "untied"):
            compatibility.TinyNativeLastToken(model)
        model = self.native()
        model.config._attn_implementation = "eager"
        with self.assertRaisesRegex(ValueError, "SDPA"):
            compatibility.TinyNativeLastToken(model)
        proof = compatibility.TinyNativeLastToken(self.native())
        with patch.object(self.torch, "get_float32_matmul_precision", return_value="high"):
            with self.assertRaisesRegex(RuntimeError, "IEEE"):
                proof.logprobs(self.ids())
        for letters in ({"A": 2, "B": 2}, {"A": -1, "B": 3}, {"A": 1, "B": 999}, {"A": 1}):
            with self.subTest(letters=letters), self.assertRaises(ValueError):
                proof.score(self.ids(), letters)


if __name__ == "__main__":
    unittest.main()
