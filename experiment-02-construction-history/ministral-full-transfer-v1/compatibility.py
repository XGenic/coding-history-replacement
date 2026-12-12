"""Metadata-only checkpoint audit and deliberately tiny, CPU-only projection proof.

``audit`` uses the standard library only. It never opens a checkpoint shard,
imports a model runtime, contacts the Hub, or measures a scientific outcome.
The proof helpers import torch lazily and cannot accept a production-size model.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Mapping

HF_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "f6fae9795746f63c9be8344932f01275f3c63734"
PARENT_FREEZE_SHA256 = "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972"
SCORER_SHA256 = "1a92cd9e06a801ee32bc472eff43bb8b7e8c615b7e2c2e0fea899e901fe6c4f8"
METADATA_PINS = {
    "config.json": "3953b565385881fe1e80980fa8f797ffef5dbcc170851b5f90d60ddcb1905f58",
    "model.safetensors.index.json": "639a9c27a864b0be21e9e0fd1313f120d24c45563723797ebf611c6fce75b822",
    "chat_template.jinja": "74eeb55fd3341286ec3fd44e902b7120721acc81cd394e96b431f85e93a1ea56",
    "tokenizer.json": "d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135",
    "tokenizer_config.json": "f59f7294e4f26383d0ea93840fe21cf197784be0842a8301a0343e8c34ed0d6d",
    "special_tokens_map.json": "0a5c981e8c5c6f8886ee007a6d4543a0be6b221cb9ca32a8709384a4c6fc8cbb",
    "tekken.json": "600bb27946565481ecf51ba8aee252e49b9a68507866080ac9c30185bb312843",
}
# These are the installed implementations inspected for this frozen offline route,
# not a promise that a different release has equivalent loading/scaling semantics.
TRANSFORMERS_SOURCE_PINS = {
    "models/ministral3/configuration_ministral3.py": "92438408b796088aba2696d62ddaeeb6d2a4c036e3bbacdcab7bcee2fb08a097",
    "models/ministral3/modeling_ministral3.py": "e82aaa934a3a615ce94c879bb174d0c9507fec4439a950f5a41b8b50c9245b95",
    "models/mistral3/configuration_mistral3.py": "47829676aefeee85a3ff2bc8d926e34aba07620ae83a6ab7fe0a39119c57bb0a",
    "models/mistral3/modeling_mistral3.py": "8e88b0703c78505b11f69eb40d0388917340d0e8f145c2fa1d6c47d36316e5c3",
    "models/pixtral/modeling_pixtral.py": "503e23525215ae1e59e32e1132159502b431003218874d185da9ee6842775099",
    "conversion_mapping.py": "3b3a0cdccbce42fae59d91631effe74624c2c4073ba10810a1574c2ba0ab67dc",
    "integrations/sdpa_attention.py": "cda763dfaffee2f2a147401face626b973b1becef33da9afa71da10dcd274acf",
    "modeling_rope_utils.py": "6a0727073e080e163d0287e15fc1acb90035e9a9df9cb19a13b632a40abfac24",
    "masking_utils.py": "03912b9f8910358966351495075895ef0e8f5048f15226271d700ea268fef08c",
}
TINY_PARAMETER_LIMIT = 1_000_000


def _metadata_bytes(path: Path, expected: str | None = None) -> bytes:
    if path.suffix in {".safetensors", ".bin", ".pt", ".pth", ".gguf"}:
        raise ValueError("Checkpoint tensor reads are forbidden in the metadata audit")
    content = path.read_bytes()
    if expected is not None and hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Metadata/source hash mismatch: {path.name}")
    return content


def _snapshot() -> Path:
    xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.environ.get("HF_HOME", xdg / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))
    return cache / ("models--" + HF_ID.replace("/", "--")) / "snapshots" / REVISION


def text_shapes(config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Expected native text parameter geometry, inferred from config, not tensors."""
    if config.get("model_type") != "ministral3":
        raise ValueError("Expected the native ministral3 text configuration")
    if config.get("tie_word_embeddings", False) is not False:
        raise ValueError("This checkpoint route requires explicitly untied input/output weights")
    if config.get("quantization_config") is not None:
        raise ValueError("Quantized checkpoints are not compatible with this route")
    dimensions = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                  "num_attention_heads", "num_key_value_heads", "head_dim")
    if any(type(config.get(key)) is not int or config[key] <= 0 for key in dimensions):
        raise ValueError("Invalid native text dimensions")
    vocab, hidden, intermediate, layers, heads, kv_heads, head_dim = (config[key] for key in dimensions)
    if heads % kv_heads:
        raise ValueError("Attention heads must be divisible by key/value heads")
    shapes = {"model.embed_tokens.weight": (vocab, hidden), "model.norm.weight": (hidden,),
              "lm_head.weight": (vocab, hidden)}
    for i in range(layers):
        prefix = f"model.layers.{i}."
        shapes.update({
            prefix + "input_layernorm.weight": (hidden,),
            prefix + "post_attention_layernorm.weight": (hidden,),
            prefix + "self_attn.q_proj.weight": (heads * head_dim, hidden),
            prefix + "self_attn.k_proj.weight": (kv_heads * head_dim, hidden),
            prefix + "self_attn.v_proj.weight": (kv_heads * head_dim, hidden),
            prefix + "self_attn.o_proj.weight": (hidden, heads * head_dim),
            prefix + "mlp.gate_proj.weight": (intermediate, hidden),
            prefix + "mlp.up_proj.weight": (intermediate, hidden),
            prefix + "mlp.down_proj.weight": (hidden, intermediate),
        })
    return shapes


def _vision_shapes(config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    vision = config["vision_config"]
    if vision.get("model_type") != "pixtral" or config.get("multimodal_projector_bias", False):
        raise ValueError("Unexpected vision/projector checkpoint architecture")
    h, mid, layers, patch, channels = (vision[key] for key in
                                     ("hidden_size", "intermediate_size", "num_hidden_layers", "patch_size", "num_channels"))
    if any(type(value) is not int or value <= 0 for value in (h, mid, layers, patch, channels)):
        raise ValueError("Invalid vision dimensions")
    text_hidden = config["text_config"]["hidden_size"]
    merge = config["spatial_merge_size"]
    if type(merge) is not int or merge <= 0:
        raise ValueError("Invalid spatial merge size")
    feature_layer = config.get("vision_feature_layer", -1)
    features = 1 if isinstance(feature_layer, int) else len(feature_layer)
    shapes = {
        "vision_tower.patch_conv.weight": (h, channels, patch, patch),
        "vision_tower.ln_pre.weight": (h,),
        "multi_modal_projector.norm.weight": (h,),
        "multi_modal_projector.patch_merger.merging_layer.weight": (h, h * merge**2),
        "multi_modal_projector.linear_1.weight": (text_hidden, h * features),
        "multi_modal_projector.linear_2.weight": (text_hidden, text_hidden),
    }
    for i in range(layers):
        prefix = f"vision_tower.transformer.layers.{i}."
        shapes.update({prefix + "attention_norm.weight": (h,), prefix + "ffn_norm.weight": (h,)})
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[prefix + f"attention.{projection}.weight"] = (h, h)
        for projection in ("gate_proj", "up_proj"):
            shapes[prefix + f"feed_forward.{projection}.weight"] = (mid, h)
        shapes[prefix + "feed_forward.down_proj.weight"] = (h, mid)
    return shapes


def _upstream_name(native: str) -> str:
    return "language_model." + native


def checkpoint_inventory(config: Mapping[str, Any], index: Mapping[str, Any]) -> dict[str, Any]:
    """Reject a partial/foreign indexed checkpoint, without opening any shard.

    Shape and BF16 payload sizes below are predictions of the native architecture.
    The JSON index contains names/shard assignments, NOT actual shapes or dtypes.
    """
    if (config.get("model_type") != "mistral3"
            or config.get("architectures") != ["Mistral3ForConditionalGeneration"]
            or config.get("dtype") != "bfloat16"
            or config.get("tie_word_embeddings") is not False
            or config.get("quantization_config") is not None):
        raise ValueError("Incompatible Ministral checkpoint declaration")
    native = text_shapes(config["text_config"])
    excluded = _vision_shapes(config)
    expected = {_upstream_name(name): shape for name, shape in native.items()} | excluded
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or set(weight_map) != set(expected):
        observed = set(weight_map) if isinstance(weight_map, dict) else set()
        raise ValueError(f"Incomplete/foreign checkpoint inventory: missing={sorted(set(expected) - observed)}, "
                         f"unexpected={sorted(observed - set(expected))}")
    shards: dict[str, dict[str, int]] = {}
    for name, shard in weight_map.items():
        if (not isinstance(shard, str) or Path(shard).name != shard
                or not shard.startswith("model-") or not shard.endswith(".safetensors")):
            raise ValueError("Invalid indexed checkpoint shard name")
        record = shards.setdefault(shard, {"tensor_count": 0, "expected_bf16_payload_bytes": 0})
        record["tensor_count"] += 1
        record["expected_bf16_payload_bytes"] += math.prod(expected[name]) * 2
    parameters = sum(math.prod(shape) for shape in expected.values())
    metadata = index.get("metadata", {})
    if metadata.get("total_parameters") != parameters or metadata.get("total_size") != parameters * 2:
        raise ValueError("Index totals do not match the declared native BF16 architecture")
    return {
        "indexed_tensor_count": len(expected), "text_tensor_count": len(native),
        "excluded_vision_projector_tensor_count": len(excluded),
        "expected_total_parameters": parameters,
        "expected_text_parameters": sum(math.prod(shape) for shape in native.values()),
        "expected_bf16_payload_bytes": parameters * 2,
        "tensor_geometry_status": "inferred from config and audited code; shard headers/tensors not read",
        "actual_tensor_shapes_dtypes_verified": False,
        "shards": dict(sorted(shards.items())),
        "text_mapping": [{"serialized": _upstream_name(name), "native": name,
                          "expected_shape": list(shape), "shard": weight_map[_upstream_name(name)]}
                         for name, shape in sorted(native.items())],
        "excluded_mapping": [{"serialized": name, "installed_multimodal": "model." + name,
                              "expected_shape": list(shape), "shard": weight_map[name]}
                             for name, shape in sorted(excluded.items())],
        "installed_multimodal_text_mapping": {
            "language_model.model.*": "model.language_model.*",
            "language_model.lm_head.weight": "lm_head.weight",
        },
        "automatic_from_pretrained_conversion_verified": False,
    }


def _installed_runtime() -> dict[str, Any]:
    packages = ("transformers", "torch", "tokenizers", "safetensors", "huggingface-hub", "numpy")
    versions = {name: importlib.metadata.version(name) for name in packages}
    if versions["transformers"] != "5.20.2":
        raise ValueError("This offline native-code audit requires the inspected Transformers 5.20.2")
    distribution = importlib.metadata.distribution("transformers")
    base = Path(distribution.locate_file("transformers"))
    sources, classes = {}, {}
    for relative, expected in TRANSFORMERS_SOURCE_PINS.items():
        content = _metadata_bytes(base / relative, expected)
        sources[relative] = hashlib.sha256(content).hexdigest()
        if relative.startswith("models/"):
            tree = ast.parse(content)
            classes[relative] = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    required = {"models/ministral3/modeling_ministral3.py": {"Ministral3Model", "Ministral3ForCausalLM"},
                "models/mistral3/modeling_mistral3.py": {"Mistral3Model", "Mistral3ForConditionalGeneration"}}
    if any(not names.issubset(classes[path]) for path, names in required.items()):
        raise ValueError("Installed native classes are not the audited implementations")
    return {"python": sys.version.split()[0], "versions": versions, "sources_sha256": sources,
            "declared_classes_from_source": classes, "inspection": "AST/source metadata only; classes not imported"}


def audit(root: Path) -> dict[str, Any]:
    """Reproducible offline facts; no timestamps, tensor reads, torch, or CUDA."""
    root = Path(root)
    parent = _metadata_bytes(root / "replication-final-code-score-v1" / "freeze.json", PARENT_FREEZE_SHA256)
    parent_record = json.loads(parent)
    if parent_record["external_dependencies_sha256"].get("src/exp02/scorer.py") != SCORER_SHA256:
        raise ValueError("Genuine parent freeze does not pin the inspected legacy scorer")
    _metadata_bytes(root / "src" / "exp02" / "scorer.py", SCORER_SHA256)
    snapshot = _snapshot()
    metadata = {name: _metadata_bytes(snapshot / name, digest) for name, digest in METADATA_PINS.items()}
    config = json.loads(metadata["config.json"])
    index = json.loads(metadata["model.safetensors.index.json"])
    inventory = checkpoint_inventory(config, index)
    for name, record in inventory["shards"].items():
        path = snapshot / name
        try:
            info = path.stat()
        except FileNotFoundError:
            record.update(local_present=False, local_size_bytes=None)
        else:
            present = stat.S_ISREG(info.st_mode)
            if present and info.st_size < record["expected_bf16_payload_bytes"]:
                raise ValueError(f"Locally present checkpoint shard is truncated by size: {name}")
            record.update(local_present=present, local_size_bytes=info.st_size if present else None)
        record.update(content_hash_verified=False, verified_sha256=None, remote_availability="unknown; no network query")
    runtime = _installed_runtime()
    tokenizer_names = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
                       "special_tokens_map.json", "tekken.json")
    tokenizer_files = {name: hashlib.sha256(metadata[name]).hexdigest() for name in tokenizer_names}
    for name in ("generation_config.json", "processor_config.json", "SYSTEM_PROMPT.txt"):
        if (snapshot / name).is_file():
            tokenizer_files[name] = hashlib.sha256(_metadata_bytes(snapshot / name)).hexdigest()
    bound_template = metadata["chat_template.jinja"].decode().replace("{today}", "2026-10-22").replace("{yesterday}", "2026-10-21")
    text = config["text_config"]
    all_local = all(row["local_present"] for row in inventory["shards"].values())
    return {
        "schema": "ministral-full-transfer-v1-compatibility-v1",
        "model": {"hf_id": HF_ID, "revision": REVISION, "snapshot_revision_cached": snapshot.is_dir(),
                  "declared_model_type": config["model_type"], "declared_text_model_type": text["model_type"],
                  "declared_architectures": config["architectures"], "config_transformers_version": config["transformers_version"],
                  "config_sha256": METADATA_PINS["config.json"],
                  "index_sha256": METADATA_PINS["model.safetensors.index.json"],
                  "declared_dtype": config["dtype"], "tie_word_embeddings": config["tie_word_embeddings"],
                  "text_tie_word_embeddings": text.get("tie_word_embeddings", False),
                  "max_position_embeddings": text["max_position_embeddings"], "sliding_window": text["sliding_window"],
                  "rope_parameters": text["rope_parameters"],
                  "position_limit_is_not_a_measured_resource_guarantee": True},
        "checkpoint": inventory | {"all_indexed_shards_locally_present": all_local,
                                     "weight_content_hashes_verified": False,
                                     "remote_weight_availability": "unknown; not queried",
                                     "metadata_hashes_are_not_weight_hashes": True},
        "runtime": runtime,
        "tokenizer": {"files": tokenizer_files,
                      "versions": {key: runtime["versions"][key] for key in ("transformers", "tokenizers", "huggingface-hub")},
                      "template_sha256": tokenizer_files["chat_template.jinja"],
                      "date_bound_template_sha256": hashlib.sha256(bound_template.encode()).hexdigest(),
                      "today": "2026-10-22", "yesterday": "2026-10-21", "fix_mistral_regex": True,
                      "boundary_letter_ids": "must be independently checked by stimuli for every actual suffix; not inferred here"},
        "legacy_scorer": {
            "parent_freeze_sha256": PARENT_FREEZE_SHA256, "source": "src/exp02/scorer.py", "sha256": SCORER_SHA256,
            "directly_reusable": False,
            "static_incompatibilities": [
                {"lines": "152-153,172-195", "fact": "Hard-coded Qwen3_5 text config/model, Qwen model revision and tokenizer."},
                {"lines": "60-75,333-339", "fact": "Answer suffix tokenization is Qwen-specific; reuse would score different bytes/ids."},
                {"lines": "209-237", "fact": "Qwen hybrid FLA/gated-delta and causal-convolution reporting do not apply to native Ministral SDPA."},
                {"lines": "307-316", "fact": "VRAM estimate requires Qwen linear-attention-only configuration fields absent in Ministral."},
                {"lines": "190-191", "fact": "Qwen checkpoint prefix conversion is not evidence for Ministral conversion."},
            ],
            "not_reused": ["Qwen control tokens/messages as rendered bytes", "Qwen scores", "Qwen FLA kernels", "Q8 GGUF scoring"],
        },
        "selected_route": {
            "status": "concrete native text route; offline proof only, not a production loader or launcher",
            "config_class": "transformers.Ministral3Config", "model_class": "transformers.Ministral3ForCausalLM",
            "backbone_class": "transformers.Ministral3Model", "backbone_dtype": "bfloat16",
            "attention_implementation": "sdpa", "quantization": None,
            "loading": "Explicit indexed language_model.model.* -> model.* and language_model.lm_head.weight -> lm_head.weight; exclude only exact inventoried vision/projector keys. Do not depend on unproved automatic prefix conversion.",
            "load_gates": ["Verify every shard content digest against an independently approved weight manifest before loading.",
                           "Require every expected text key exactly once; reject unknown/missing/mismatched shapes or dtypes and all load errors; no silent partial load.",
                           "Require BF16 text tensors, untied embeddings/head, expected native config/code and no quantization; promote only head to FP32."],
            "head_dtype": "float32", "head_matmul_precision": "IEEE; highest; no TF32 or reduced precision",
            "head_bias": False, "head_output_scale": 1.0, "head_softcap": None,
            "model_specific_scaling": "Native final RMSNorm, YARN rotary scaling and position-dependent Llama-4 query scaling remain in the official backbone. Official LM forward applies only lm_head to the normalized hidden states, with no additional logit scaling.",
            "projection": "Batch one, use_cache=False, output_hidden_states=False; select last hidden row before unquantized FP32 linear projection; [1,vocab] FP32 log_softmax over the complete vocabulary, then gather raw A/B log probabilities.",
            "sequence_by_vocabulary_allocation": False,
            "raw_vs_conditional": "Raw A/B are full-vocabulary log probabilities. A/B conditional probability is diagnostic only, never a substitute normalization.",
            "proof_helper": "TinyNativeLastToken; CPU-only <=1,000,000 parameters, random/synthetic inputs only; load_tiny_upstream_text validates serialized prefix conversion with strict loading.",
        },
        "verdict": "Offline metadata/code compatibility identified; indexed shard presence is not weight authentication. No real-model readiness, numerical, context, cost, speed or memory result is established.",
        "future_unverified_gates": [
            "Independently authenticate the exact pinned checkpoint shard content hashes; index/cache presence does not do this.",
            "Separately approved live BF16 native-backbone/IEEE-FP32-head oracle comparison, finite full-vocabulary A/B probabilities, native key conversion and complete loading on the eventual runtime.",
            "Measure actual longest-science-context feasibility and extrema on the approved live session: correct SDPA regime, VRAM, finite outputs, time and repeat drift. Config maximum positions is not such evidence.",
            "Perform all eight separately approved non-scientific calibration cases, then recheck regime and gates in the same session before any science; no preference gate on scientific rows.",
            "Budget, host, science execution, calibration and deployment remain unmeasured and unauthorized; no Qwen numerical bridge comparison or architectural/ownership isolation claim.",
        ],
        "execution": {"inference_performed": False, "scientific_scores": 0, "real_weights_read": False,
                      "torch_imported_by_audit": False, "cuda_initialized_by_audit": False,
                      "network_used": False, "paid_execution_authorized": False},
    }


def _tiny_native_model(model: Any) -> None:
    import torch
    from transformers import Ministral3ForCausalLM

    if type(model) is not Ministral3ForCausalLM:
        raise TypeError("Proof requires the official native Ministral3ForCausalLM")
    parameters = list(model.parameters())
    if (any(parameter.device.type != "cpu" for parameter in parameters)
            or sum(parameter.numel() for parameter in parameters) > TINY_PARAMETER_LIMIT):
        raise ValueError("Proof accepts only tiny CPU synthetic models, never a real checkpoint")
    if any(parameter.dtype not in (torch.float32, torch.bfloat16) for parameter in parameters):
        raise ValueError("Proof requires unquantized FP32 or BF16 parameters")
    text_shapes(model.config.to_dict())


def load_tiny_upstream_text(model: Any, state: Mapping[str, Any]) -> None:
    """Strict in-memory serialized-prefix proof; no file loading of any kind."""
    import torch

    _tiny_native_model(model)
    expected = text_shapes(model.config.to_dict())
    if set(state) != {_upstream_name(name) for name in expected}:
        raise ValueError("Missing or unexpected serialized text checkpoint keys")
    target = model.state_dict()
    converted = {}
    for name, shape in expected.items():
        tensor = state[_upstream_name(name)]
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tuple(tensor.shape) != shape or tensor.dtype != target[name].dtype):
            raise ValueError(f"Incompatible serialized text checkpoint tensor: {name}")
        converted[name] = tensor
    # No strict=False, ignored load diagnostics, partial mutation or guessed alias.
    model.load_state_dict(converted, strict=True)


class TinyNativeLastToken:
    """CPU random-model proof of the future native last-row scoring algorithm."""

    def __init__(self, model: Any):
        import torch

        _tiny_native_model(model)
        if model.config._attn_implementation != "sdpa":
            raise ValueError("The native proof requires SDPA")
        head, embedding = model.lm_head, model.model.embed_tokens.weight
        if type(head) is not torch.nn.Linear or head.bias is not None:
            raise ValueError("Expected the native unbiased unquantized output head")
        if (head.weight.untyped_storage().data_ptr() == embedding.untyped_storage().data_ptr()
                or model.config.tie_word_embeddings):
            raise ValueError("The frozen checkpoint policy is an untied output head")
        if tuple(head.weight.shape) != (model.config.vocab_size, model.config.hidden_size):
            raise ValueError("Unexpected native head geometry")
        self.model = model.eval().requires_grad_(False)
        # An untied BF16 source allocates one persistent FP32 head, not n*vocab logits.
        if head.weight.dtype != torch.float32:
            head.weight = torch.nn.Parameter(head.weight.detach().float(), requires_grad=False)

    @staticmethod
    def _ieee() -> None:
        import torch

        backend = torch.backends.mkldnn
        policies = (torch.backends.fp32_precision, backend.fp32_precision, backend.matmul.fp32_precision)
        if (torch.get_float32_matmul_precision() != "highest" or backend.allow_tf32
                or any(policy not in ("none", "ieee") for policy in policies)):
            raise RuntimeError("Proof requires IEEE FP32 matmul; disable reduced precision")

    def logprobs(self, input_ids: Any) -> Any:
        import torch

        self._ieee()
        if (not isinstance(input_ids, torch.Tensor) or input_ids.device.type != "cpu"
                or input_ids.dtype != torch.long or input_ids.ndim != 2
                or input_ids.shape[0] != 1 or not 0 < input_ids.shape[1] <= 64):
            raise ValueError("Proof requires a nonempty batch-one tiny CPU token sequence")
        with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
            hidden = self.model.model(input_ids=input_ids, use_cache=False,
                                      output_hidden_states=False).last_hidden_state
            logits = self.model.lm_head(hidden[:, -1, :].float())
            logprobs = torch.log_softmax(logits, dim=-1)
            if not torch.isfinite(logprobs).all():
                raise ValueError("Nonfinite native full-vocabulary probabilities")
            return logprobs

    def score(self, input_ids: Any, letter_ids: Mapping[str, int]) -> dict[str, float]:
        if (set(letter_ids) != {"A", "B"} or any(type(token) is not int or not 0 <= token < self.model.config.vocab_size
                                               for token in letter_ids.values())
                or letter_ids["A"] == letter_ids["B"]):
            raise ValueError("Distinct in-vocabulary A/B token ids are required")
        logprobs = self.logprobs(input_ids)
        return {letter: float(logprobs[0, token]) for letter, token in letter_ids.items()}
