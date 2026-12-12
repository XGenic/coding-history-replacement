"""Pinned native text-only calibration backend; importing this file never imports torch.

Only load_backend is a production entry point. The private disk loader is shared
with bounded synthetic CPU tests, not a selectable runtime device or model route.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import time
from typing import Any, Mapping

IDENTITY_SCHEMA = "ministral-calibration-v1-backend-v1"
METRICS_SCHEMA = "ministral-calibration-v1-metrics-v1"
ORACLE_ATOL = 1e-5
MAX_MEMORY_FRACTION = 0.90
TINY_PARAMETER_LIMIT = 1_000_000
GPU_NAMES = {"NVIDIA A100 80GB PCIe", "NVIDIA A100-PCIE-80GB"}
PRECISION = {"backbone": "bfloat16", "head": "float32", "rotary": "float32",
             "fp32_matmul": "ieee", "tf32": False, "autocast": False,
             "reduced_precision_reduction": False, "quantization": None}
ATTENTION = {"implementation": "sdpa", "cuda_backend": "FLASH_ATTENTION",
             "math_fallback": False, "use_cache": False, "batch_size": 1,
             "output_hidden_states": False, "logits_to_keep": 1}
LOAD_ROUTE = "native-meta-sequential-verified-safetensors-text-only-v1"
CONVERSION = "language_model.<native> -> <native>; exact inventoried vision/projector excluded"


def _fail(message: str) -> None:
    raise ValueError(message)


def _keys(value: Any, expected: set[str], label: str) -> None:
    if type(value) is not dict or set(value) != expected:
        _fail(f"Invalid {label} fields")


def _same(value: Any, expected: Any) -> bool:
    if type(value) is not type(expected):
        return False
    if type(expected) is dict:
        return set(value) == set(expected) and all(_same(value[key], item) for key, item in expected.items())
    if type(expected) is list:
        return len(value) == len(expected) and all(_same(left, right) for left, right in zip(value, expected))
    return value == expected


def _number(value: Any, label: str, *, minimum: float = 0) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        _fail(f"Invalid {label}")
    return value


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        _fail(f"Invalid {label}")
    return value


def _memory(allocated: Any, reserved: Any, total: Any) -> None:
    _integer(total, "device memory", minimum=79 * 2**30)
    if total > 81 * 2**30:
        _fail("Expected the approved 80GB device")
    _integer(allocated, "peak allocation", minimum=1)
    _integer(reserved, "peak reservation", minimum=allocated)
    if reserved > total * MAX_MEMORY_FRACTION:
        _fail("GPU peak reservation exceeds the 90% safety gate")


def validate_identity(identity: dict, policy: dict) -> None:
    """Strict JSON-only identity gate, also usable by the portable verifier."""
    _keys(identity, {"schema", "model_id", "revision", "runtime", "device", "precision",
                     "loading", "attention"}, "backend identity")
    if (identity["schema"] != IDENTITY_SCHEMA or identity["model_id"] != policy["model"]["hf_id"]
            or identity["revision"] != policy["model"]["revision"]
            or not _same(identity["precision"], PRECISION) or not _same(identity["attention"], ATTENTION)):
        _fail("Backend model, precision or attention identity changed")
    runtime = identity["runtime"]
    _keys(runtime, {"python", "versions", "sources_sha256", "cuda_runtime"}, "runtime identity")
    for field in ("python", "versions", "sources_sha256"):
        if not _same(runtime[field], policy["runtime"][field]):
            _fail(f"Unpinned runtime {field}")
    if runtime["cuda_runtime"] != "12.8":
        _fail("Expected the pinned CUDA 12.8 torch build")
    device = identity["device"]
    _keys(device, {"name", "uuid", "total_memory_bytes", "capability", "visible_devices"}, "device identity")
    if (device["name"] not in GPU_NAMES or type(device["uuid"]) is not str or not device["uuid"]
            or device["capability"] != [8, 0] or type(device["visible_devices"]) is not int
            or device["visible_devices"] != 1):
        _fail("Expected exactly one approved A100 PCIe 80GB")
    loading = identity["loading"]
    _keys(loading, {"route", "conversion", "model_class", "backbone_class", "text_tensors",
                    "excluded_tensors", "shards", "header_verified", "all_parameters_loaded",
                    "no_meta_tensors", "rotary_native_fp32", "wall_seconds", "peak_allocated_bytes",
                    "peak_reserved_bytes"}, "load identity")
    expected = {"route": LOAD_ROUTE, "conversion": CONVERSION,
                "model_class": policy["selected_route"]["model_class"],
                "backbone_class": policy["selected_route"]["backbone_class"],
                "text_tensors": policy["checkpoint"]["text_tensor_count"],
                "excluded_tensors": policy["checkpoint"]["excluded_vision_projector_tensor_count"],
                "shards": sorted(policy["checkpoint"]["shards"]), "header_verified": True,
                "all_parameters_loaded": True, "no_meta_tensors": True, "rotary_native_fp32": True}
    if any(type(loading[key]) is not type(value) or loading[key] != value for key, value in expected.items()):
        _fail("Native loading integrity identity changed")
    _number(loading["wall_seconds"], "load wall time", minimum=1e-9)
    _memory(loading["peak_allocated_bytes"], loading["peak_reserved_bytes"], device["total_memory_bytes"])


def validate_metrics(metrics: dict, *, n_tokens: int, oracle: bool) -> None:
    """No tensors/imports: reject unsafe, nonfinite or unaccounted case metrics."""
    _keys(metrics, {"schema", "n_tokens", "model_evaluations", "wall_seconds", "peak_allocated_bytes",
                    "peak_reserved_bytes", "memory_total_bytes", "telemetry", "oracle"}, "case metrics")
    if (metrics["schema"] != METRICS_SCHEMA or type(metrics["n_tokens"]) is not int
            or metrics["n_tokens"] != n_tokens or type(metrics["model_evaluations"]) is not int
            or metrics["model_evaluations"] != 1):
        _fail("Case must account for exactly one model evaluation")
    _integer(n_tokens, "case token count", minimum=1)
    _number(metrics["wall_seconds"], "case wall time", minimum=1e-9)
    _memory(metrics["peak_allocated_bytes"], metrics["peak_reserved_bytes"], metrics["memory_total_bytes"])
    telemetry = metrics["telemetry"]
    _keys(telemetry, {"free_bytes", "total_bytes", "allocated_bytes", "reserved_bytes"}, "memory telemetry")
    for key in telemetry:
        _integer(telemetry[key], key)
    if (telemetry["total_bytes"] != metrics["memory_total_bytes"]
            or not 0 <= telemetry["allocated_bytes"] <= telemetry["reserved_bytes"] <= metrics["peak_reserved_bytes"]
            or telemetry["allocated_bytes"] > metrics["peak_allocated_bytes"]
            or not metrics["memory_total_bytes"] * (1 - MAX_MEMORY_FRACTION) <= telemetry["free_bytes"] <= telemetry["total_bytes"]):
        _fail("GPU free-memory safety gate failed")
    parity = metrics["oracle"]
    if not oracle:
        if parity is not None:
            _fail("Unexpected numerical oracle outside the first synthetic case")
        return
    _keys(parity, {"passed", "same_backbone", "max_abs_logit_error", "max_abs_logprob_error", "atol", "raw_logprob"}, "native oracle")
    if parity["passed"] is not True or parity["same_backbone"] is not True or parity["atol"] != ORACLE_ATOL:
        _fail("Native same-forward oracle did not pass")
    for key in ("max_abs_logit_error", "max_abs_logprob_error"):
        if _number(parity[key], key) > ORACLE_ATOL:
            _fail("Native same-forward oracle exceeded tolerance")
    _keys(parity["raw_logprob"], {"A", "B"}, "oracle raw log probabilities")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value > 0
           for value in parity["raw_logprob"].values()):
        _fail("Nonfinite/positive oracle raw log probability")
    if sum(math.exp(value) for value in parity["raw_logprob"].values()) > 1 + ORACLE_ATOL:
        _fail("Oracle A/B mass exceeds the full vocabulary")


def check_runtime(policy: dict) -> dict:
    """Authenticate installed package metadata and source bytes without torch."""
    expected = policy["runtime"]
    if sys.version.split()[0] != expected["python"]:
        _fail("Unpinned Python version")
    versions = {name: importlib.metadata.version(name) for name in expected["versions"]}
    if versions != expected["versions"]:
        _fail("Unpinned numerical/tokenizer package versions")
    base = Path(importlib.metadata.distribution("transformers").locate_file("transformers"))
    actual = {}
    for relative, digest in expected["sources_sha256"].items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            _fail("Unsafe pinned source path")
        actual[relative] = hashlib.sha256((base / relative).read_bytes()).hexdigest()
        if actual[relative] != digest:
            _fail(f"Installed native source changed: {relative}")
    return {"python": sys.version.split()[0], "versions": versions, "sources_sha256": actual}


def _unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            _fail(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _metadata(snapshot: Path, name: str, digest: str) -> dict:
    content = (snapshot / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        _fail(f"Pinned model metadata changed: {name}")
    return json.loads(content, object_pairs_hook=_unique_object)


def _inventory(policy: dict) -> tuple[dict, dict]:
    checkpoint = policy["checkpoint"]
    text, all_tensors, native_names = {}, {}, set()
    for kind in ("text_mapping", "excluded_mapping"):
        for item in checkpoint[kind]:
            name, shard, shape = item["serialized"], item["shard"], item["expected_shape"]
            if (type(name) is not str or name in all_tensors or shard not in checkpoint["shards"]
                    or type(shape) is not list or not shape
                    or any(type(dim) is not int or dim <= 0 for dim in shape)):
                _fail("Invalid authenticated tensor inventory")
            all_tensors[name] = item
            if kind == "text_mapping":
                native = item["native"]
                if native in native_names or name != "language_model." + native:
                    _fail("Ambiguous native text key conversion")
                native_names.add(native)
                text[name] = item
            elif not name.startswith(("vision_tower.", "multi_modal_projector.")):
                _fail("Uninventoried nontext exclusion")
    if (len(text) != checkpoint["text_tensor_count"]
            or len(all_tensors) != checkpoint["indexed_tensor_count"]
            or len(all_tensors) - len(text) != checkpoint["excluded_vision_projector_tensor_count"]):
        _fail("Invalid authenticated inventory totals")
    return text, all_tensors


def _headers(paths: Mapping[str, Path], policy: dict, inventory: dict) -> None:
    """Validate ALL shard headers/offsets before the first get_tensor call."""
    if set(paths) != set(policy["checkpoint"]["shards"]):
        _fail("Missing or unexpected verified shard paths")
    for shard in sorted(paths):
        expected = {name: item for name, item in inventory.items() if item["shard"] == shard}
        with open(paths[shard], "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            if size != policy["checkpoint"]["shards"][shard]["local_size_bytes"]:
                _fail(f"Shard size changed: {shard}")
            prefix = handle.read(8)
            if len(prefix) != 8:
                _fail("Truncated safetensors header length")
            length = struct.unpack("<Q", prefix)[0]
            if not 2 <= length <= min(16 * 2**20, size - 8):
                _fail("Invalid safetensors header length")
            raw = handle.read(length)
        header = json.loads(raw, object_pairs_hook=_unique_object)
        metadata = header.pop("__metadata__", None)
        if metadata is not None and (type(metadata) is not dict or any(type(k) is not str or type(v) is not str for k, v in metadata.items())):
            _fail("Invalid safetensors metadata")
        if set(header) != set(expected):
            _fail(f"Unexpected/missing shard tensors: {shard}")
        offsets = []
        for name, entry in header.items():
            _keys(entry, {"dtype", "shape", "data_offsets"}, "safetensors tensor header")
            shape = expected[name]["expected_shape"]
            pair = entry["data_offsets"]
            if (entry["dtype"] != "BF16" or not _same(entry["shape"], shape)
                    or type(pair) is not list or len(pair) != 2
                    or any(type(offset) is not int or offset < 0 for offset in pair)
                    or pair[1] - pair[0] != math.prod(shape) * 2):
                _fail(f"Incompatible checkpoint tensor header: {name}")
            offsets.append(tuple(pair))
        position = 0
        for start, end in sorted(offsets):
            if start != position:
                _fail("Noncontiguous/overlapping safetensors payload")
            position = end
        if position != size - 8 - length:
            _fail("Unaccounted safetensors payload bytes")


def _load_native(snapshot: Path, paths: Mapping[str, Path], policy: dict, *, device: Any) -> Any:
    """Shared real loader mechanics; CPU accepts only bounded synthetic geometry."""
    import torch
    from safetensors import safe_open
    from transformers import Ministral3Config, Ministral3ForCausalLM
    from transformers.initialization import no_init_weights
    from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding

    text, inventory = _inventory(policy)
    config_data = _metadata(snapshot, "config.json", policy["model"]["config_sha256"])
    index = _metadata(snapshot, "model.safetensors.index.json", policy["model"]["index_sha256"])
    if index["weight_map"] != {name: item["shard"] for name, item in inventory.items()}:
        _fail("Pinned index and authenticated mapping disagree")
    count = sum(math.prod(item["expected_shape"]) for item in inventory.values())
    if (index.get("metadata", {}).get("total_size") != count * 2
            or index.get("metadata", {}).get("total_parameters") != count):
        _fail("Pinned index payload total disagrees")
    if device.type == "cpu" and count > TINY_PARAMETER_LIMIT:
        _fail("CPU disk loader is restricted to tiny synthetic fixtures")
    if device.type not in ("cpu", "cuda"):
        _fail("Unsupported native loader device")
    if (config_data.get("model_type") != "mistral3" or config_data.get("dtype") != "bfloat16"
            or config_data.get("tie_word_embeddings") is not False
            or config_data.get("quantization_config") is not None):
        _fail("Expected the pinned nonquantized multimodal source config")
    values = dict(config_data["text_config"])
    if (values.pop("model_type", None) != "ministral3"
            or values.get("tie_word_embeddings", config_data["tie_word_embeddings"]) is not False
            or values.get("quantization_config") is not None or values.get("sliding_window") is not None):
        _fail("Unsupported native text configuration")
    # The authenticated upstream config declares this only at the parent level.
    # Native text construction must inherit it, never guess a tied default.
    values["tie_word_embeddings"] = False
    _headers(paths, policy, inventory)
    config = Ministral3Config(**values)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    # No full CPU model, random initialization, vision tower or GPU BF16 head copy.
    with no_init_weights(), torch.device("meta"):
        model = Ministral3ForCausalLM(config)
    expected_native = {item["native"]: tuple(item["expected_shape"]) for item in text.values()}
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if set(parameters) != set(expected_native) or set(model.state_dict()) != set(expected_native):
        _fail("Native HF parameter inventory differs from the authenticated conversion")
    for name, parameter in parameters.items():
        if tuple(parameter.shape) != expected_native[name] or not parameter.is_meta:
            _fail("Unexpected native parameter allocation/shape")
    del parameters
    loaded = set()
    for shard in sorted(paths):
        # The supplied held-FD paths are the ONLY weight paths ever opened.
        with safe_open(str(paths[shard]), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name not in text:
                    continue
                item = text[name]
                tensor = handle.get_tensor(name)
                if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != tuple(item["expected_shape"]):
                    _fail(f"Tensor disagrees with prevalidated header: {name}")
                native = item["native"]
                parent_name, _, leaf = native.rpartition(".")
                parent = model.get_submodule(parent_name)
                dtype = torch.float32 if native == "lm_head.weight" else torch.bfloat16
                # Copy one mmap-backed source directly to its final dtype/device.
                parent.register_parameter(leaf, torch.nn.Parameter(tensor.to(device=device, dtype=dtype, copy=True), requires_grad=False))
                loaded.add(native)
                del tensor
    if loaded != set(expected_native):
        _fail("A native parameter was left unloaded")
    # Construct native rotary state on CPU in FP32, never .bfloat16() the model.
    # This also avoids trying to move the uninitialized meta rotary buffers.
    with torch.device("cpu"):
        model.model.rotary_emb = Ministral3RotaryEmbedding(config)
    model.model.rotary_emb.to(device=device)
    model.eval().requires_grad_(False)
    _validate_model(model, device=device)
    return model


def _validate_model(model: Any, *, device: Any) -> None:
    import torch
    from transformers import Ministral3ForCausalLM, Ministral3Model

    if type(model) is not Ministral3ForCausalLM or type(model.model) is not Ministral3Model:
        _fail("Only the installed official native text model is allowed")
    if (model.config._attn_implementation != "sdpa" or model.config.tie_word_embeddings is not False
            or model.config.use_cache is not False or any(module.training for module in model.modules())):
        _fail("Native SDPA/untied/inference policy changed")
    if type(model.lm_head) is not torch.nn.Linear or model.lm_head.bias is not None:
        _fail("Expected the official unquantized bias-free native head")
    for name, parameter in model.named_parameters():
        dtype = torch.float32 if name == "lm_head.weight" else torch.bfloat16
        if parameter.is_meta or parameter.device != device or parameter.dtype != dtype or parameter.requires_grad:
            _fail(f"Unloaded/wrong-device/wrong-dtype native parameter: {name}")
    buffers = dict(model.named_buffers())
    if set(buffers) != {"model.rotary_emb.inv_freq", "model.rotary_emb.original_inv_freq"}:
        _fail("Unexpected native text buffers")
    for name, buffer in buffers.items():
        if buffer.is_meta or buffer.device != device or buffer.dtype != torch.float32 or not bool(torch.isfinite(buffer).all()):
            _fail(f"Invalid native FP32 rotary state: {name}")
    if model.lm_head.weight.untyped_storage().data_ptr() == model.model.embed_tokens.weight.untyped_storage().data_ptr():
        _fail("Output head and embeddings unexpectedly share storage")
    if tuple(model.lm_head.weight.shape) != (model.config.vocab_size, model.config.hidden_size):
        _fail("Native vocabulary head geometry changed")


def _set_ieee() -> None:
    import torch

    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.mkldnn.fp32_precision = "ieee"
    torch.backends.mkldnn.matmul.fp32_precision = "ieee"
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    _check_ieee()


def _check_ieee() -> None:
    import torch

    if (torch.get_float32_matmul_precision() != "highest"
            or torch.backends.fp32_precision != "ieee"
            or torch.backends.cuda.matmul.fp32_precision != "ieee"
            or torch.backends.cudnn.fp32_precision != "ieee"
            or torch.backends.mkldnn.matmul.fp32_precision != "ieee"
            or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            or torch.backends.cuda.matmul.allow_fp16_accumulation):
        raise RuntimeError("IEEE FP32 / no reduced-precision policy changed")


def _forward(model: Any, input_ids: Any, letter_ids: dict, *, oracle: bool) -> tuple[Any, dict | None]:
    """One official native forward; independent last-row oracle uses its input."""
    import torch

    _check_ieee()
    count = 0
    captured = []

    def backbone_enter(_module: Any, _args: Any, _kwargs: Any) -> None:
        nonlocal count
        count += 1

    def head_input(_module: Any, args: Any) -> tuple:
        hidden = args[0]
        if tuple(hidden.shape) != (1, 1, model.config.hidden_size):
            _fail("Native head must see exactly one last hidden row")
        row = hidden.float()
        if oracle:
            captured.append(row)
        return (row,)

    backbone_hook = model.model.register_forward_pre_hook(backbone_enter, with_kwargs=True)
    head_hook = model.lm_head.register_forward_pre_hook(head_input)
    try:
        with torch.inference_mode(), torch.autocast(device_type=input_ids.device.type, enabled=False):
            logits = model(input_ids=input_ids, use_cache=False, output_hidden_states=False,
                           output_attentions=False, logits_to_keep=1).logits
            if count != 1 or tuple(logits.shape) != (1, 1, model.config.vocab_size) or logits.dtype != torch.float32:
                _fail("Native forward evaluation/projection accounting failed")
            logits = logits[:, 0, :]
            logprobs = torch.log_softmax(logits, dim=-1)
            if not bool(torch.isfinite(logprobs).all()):
                _fail("Nonfinite native full-vocabulary probabilities")
            parity = None
            if oracle:
                if len(captured) != 1:
                    _fail("Native oracle must reuse exactly one captured hidden row")
                reference_logits = captured[0][:, 0, :] @ model.lm_head.weight.T
                reference_logprobs = reference_logits - torch.logsumexp(reference_logits, dim=-1, keepdim=True)
                logit_error = float((reference_logits - logits).abs().max())
                logprob_error = float((reference_logprobs - logprobs).abs().max())
                if not math.isfinite(logit_error) or not math.isfinite(logprob_error) or max(logit_error, logprob_error) > ORACLE_ATOL:
                    _fail("Same-backbone official HF numerical oracle failed")
                parity = {"passed": True, "same_backbone": True, "max_abs_logit_error": logit_error,
                          "max_abs_logprob_error": logprob_error, "atol": ORACLE_ATOL,
                          "raw_logprob": {letter: float(reference_logprobs[0, token])
                                          for letter, token in letter_ids.items()}}
            return logprobs, parity
    finally:
        head_hook.remove()
        backbone_hook.remove()


class _CudaScorer:
    def __init__(self, model: Any, identity: dict):
        self._model = model
        self._identity_json = json.dumps(identity, sort_keys=True, allow_nan=False)
        self._cases = 0
        self._closed = False
        self._failed = False

    @property
    def identity(self) -> dict:
        return json.loads(self._identity_json)

    def score(self, ids: list[int], letter_ids: dict, *, oracle: bool) -> tuple[dict, dict]:
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if self._closed or self._failed or self._cases >= 1016 or oracle is not (self._cases == 0):
            _fail("Exactly 1016 ordered cases with first-case-only oracle are allowed")
        if (type(ids) is not list or not ids or len(ids) > 14330
                or any(type(token) is not int or not 0 <= token < self._model.config.vocab_size for token in ids)):
            _fail("Invalid batch-one calibration token ids")
        if (type(letter_ids) is not dict or set(letter_ids) != {"A", "B"}
                or any(type(token) is not int or not 0 <= token < self._model.config.vocab_size for token in letter_ids.values())
                or letter_ids["A"] == letter_ids["B"]):
            _fail("Distinct in-vocabulary A/B ids required")
        device = torch.device("cuda", 0)
        _validate_model(self._model, device=device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        # A failed kernel is a failed run, never a math/slow-attention retry.
        # Restricting to one backend means successful SDPA actually used Flash.
        self._cases += 1
        self._failed = True
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            inputs = torch.tensor([ids], device=device, dtype=torch.long)
            logprobs, parity = _forward(self._model, inputs, letter_ids, oracle=oracle)
            raw = {letter: float(logprobs[0, token]) for letter, token in letter_ids.items()}
            del inputs, logprobs
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - start
        free, total = torch.cuda.mem_get_info(device)
        metrics = {"schema": METRICS_SCHEMA, "n_tokens": len(ids), "model_evaluations": 1,
                   "wall_seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "memory_total_bytes": total,
                   "telemetry": {"free_bytes": free, "total_bytes": total,
                                 "allocated_bytes": torch.cuda.memory_allocated(device),
                                 "reserved_bytes": torch.cuda.memory_reserved(device)}, "oracle": parity}
        validate_metrics(metrics, n_tokens=len(ids), oracle=oracle)
        if total != self.identity["device"]["total_memory_bytes"]:
            _fail("Device memory identity changed")
        self._failed = False
        return raw, metrics

    def close(self) -> None:
        if not self._closed:
            import torch

            self._closed = True
            self._model = None
            torch.cuda.synchronize(0)
            torch.cuda.empty_cache()


def load_backend(snapshot: Path, paths: dict, policy: dict) -> _CudaScorer:
    """Production has no CPU, alternate-model, partial-load or network route.

    Caller must hold weights.verified_snapshot for the entire scorer lifetime,
    plus the supervisor GPU lock and its independent live thermal guard.
    """
    runtime = check_runtime(policy)
    if len(paths) != 4:
        _fail("The approved checkpoint has exactly four authenticated shards")
    for path in paths.values():
        if not re.fullmatch(r"/proc/self/fd/[0-9]+", str(path)) or not stat.S_ISREG(os.stat(path).st_mode):
            _fail("Production weights require held verified descriptor paths")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        _fail("Calibration requires exactly one approved CUDA device; no CPU bypass")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    device_identity = {"name": props.name, "uuid": str(props.uuid), "total_memory_bytes": props.total_memory,
                       "capability": list(torch.cuda.get_device_capability(0)), "visible_devices": torch.cuda.device_count()}
    if (props.name not in GPU_NAMES or device_identity["capability"] != [8, 0]
            or not 79 * 2**30 <= props.total_memory <= 81 * 2**30 or not torch.cuda.is_bf16_supported()):
        _fail("Expected the approved A100 PCIe 80GB with native BF16 support")
    runtime["cuda_runtime"] = torch.version.cuda
    _set_ieee()
    device = torch.device("cuda", 0)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    model = _load_native(Path(snapshot), paths, policy, device=device)
    torch.cuda.synchronize(device)
    loading = {"route": LOAD_ROUTE, "conversion": CONVERSION,
               "model_class": "transformers.Ministral3ForCausalLM", "backbone_class": "transformers.Ministral3Model",
               "text_tensors": policy["checkpoint"]["text_tensor_count"],
               "excluded_tensors": policy["checkpoint"]["excluded_vision_projector_tensor_count"],
               "shards": sorted(paths), "header_verified": True, "all_parameters_loaded": True,
               "no_meta_tensors": True, "rotary_native_fp32": True, "wall_seconds": time.monotonic() - start,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    identity = {"schema": IDENTITY_SCHEMA, "model_id": policy["model"]["hf_id"], "revision": policy["model"]["revision"],
                "runtime": runtime, "device": device_identity, "precision": dict(PRECISION),
                "attention": dict(ATTENTION), "loading": loading}
    validate_identity(identity, policy)
    return _CudaScorer(model, identity)
