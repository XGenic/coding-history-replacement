"""One-shot, local-only native Mistral calibration. Importing does not import torch."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import time

REPO = "mistralai/Mistral-Small-24B-Instruct-2501"
REVISION = "8f4e4ef338fcc155464a42e15580e27a3bc91dd9"
MAX_CONTEXT = 32768
MAX_NEW_TOKENS = 128
CACHE_TOLERANCE = 0.25
CALIBRATION_TEXT = "quiet stones rest beside a river.\n"
VERSIONS = {"torch": "2.11.0+cu128", "transformers": "5.20.2", "tokenizers": "0.23.3",
            "safetensors": "0.8.0", "numpy": "2.5.4", "huggingface-hub": "2.2.0", "jinja2": "3.1.6"}
SOURCE_FILES = frozenset({
    "transformers/cache_utils.py", "transformers/integrations/hub_kernels.py",
    "transformers/integrations/sdpa_attention.py", "transformers/masking_utils.py",
    "transformers/modeling_rope_utils.py", "transformers/modeling_utils.py", "transformers/initialization.py",
    "transformers/models/mistral/configuration_mistral.py", "transformers/models/mistral/modeling_mistral.py",
    "transformers/tokenization_utils_base.py", "transformers/tokenization_utils_tokenizers.py",
    "transformers/utils/chat_template_utils.py"})
SPEC = {"architectures": ["MistralForCausalLM"], "model_type": "mistral", "hidden_size": 5120,
        "intermediate_size": 32768, "num_hidden_layers": 40, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 131072,
        "max_position_embeddings": MAX_CONTEXT, "rope_theta": 100000000.0,
        "sliding_window": None, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
        "hidden_act": "silu", "attention_dropout": 0.0, "rms_norm_eps": 1e-5,
        "bos_token_id": 1, "eos_token_id": 2, "use_cache": True}
PRECISION = {"body": "bfloat16", "head": "float32", "rotary": "float32", "log_softmax": "float32",
             "fp32_matmul": "ieee", "tf32": False, "autocast": False,
             "reduced_precision_reduction": False, "quantization": None}


def _json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a unique regular file: " + path.name)
    return path.read_bytes()


def _prepare(root):
    """Authenticate the local module before executing it; no ambient import path."""
    name = "mistral_small_final_prepare"
    path = root / "prepare.py"
    manifest = {}
    for line in _regular(root / "SHA256SUMS").decode("utf-8").splitlines():
        digest, relative = line.split(None, 1)
        relative = relative.removeprefix("*")
        if relative in manifest or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid release manifest")
        manifest[relative] = digest
    raw = _regular(path)
    if manifest.get("prepare.py") != _sha(raw):
        raise ValueError("Unauthenticated local prepare module")
    # The launcher may already have installed this authenticated local module.
    module = sys.modules.get(name)
    if module is not None:
        if (Path(module.__file__).resolve() != path.resolve()
                or getattr(module, "_authenticated_source_sha256", None) != _sha(raw)):
            # Do not trust ambient/preloaded Python objects merely for their __file__.
            module = None
        else:
            return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        # Execute exactly the bytes whose digest was checked, not a second path read.
        exec(compile(raw, str(path), "exec"), module.__dict__)
        module._authenticated_source_sha256 = _sha(raw)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _runtime(lock):
    expected = lock["runtime"]
    if expected["versions"] != VERSIONS or set(expected["sources"]) != SOURCE_FILES:
        raise ValueError("Incomplete or changed frozen runtime pins")
    if sys.version.split()[0] != "3.13.13":
        raise ValueError("Expected pinned Python 3.13.13")
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if versions != VERSIONS:
        raise ValueError("Installed runtime versions differ from the frozen runtime")
    base = Path(importlib.metadata.distribution("transformers").locate_file(""))
    sources = {name: _sha((base / name).read_bytes()) for name in SOURCE_FILES}
    if sources != expected["sources"]:
        raise ValueError("Installed native implementation source identity changed")
    return {"python": sys.version.split()[0], "versions": versions, "sources": sources}


def _metadata(root):
    lock = _json(_regular(root / "model-lock.json"))
    if lock.get("repo") != REPO or lock.get("revision") != REVISION:
        raise ValueError("Only the single pinned Mistral checkpoint is allowed")
    expected_names = {f"model-{i:05d}-of-00010.safetensors" for i in range(1, 11)}
    if set(lock["weights"]) != expected_names:
        raise ValueError("Exactly ten original Hugging Face shards are required")
    for entry in lock["weights"].values():
        if (type(entry.get("size")) is not int or entry["size"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", ""))):
            raise ValueError("Invalid official shard identity")
    files = {}
    for name, entry in lock["metadata"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe metadata basename")
        raw = _regular(root / "model" / name)
        if _sha(raw) != entry["sha256"] or len(raw) != entry["size"]:
            raise ValueError("Official metadata identity changed: " + name)
        if name in {"config.json", "model.safetensors.index.json", "generation_config.json"}:
            files[name] = _json(raw)
    config = files["config.json"]
    if any(type(config.get(key)) is not type(value) or config[key] != value for key, value in SPEC.items()):
        raise ValueError("Official Mistral model specification differs")
    if "auto_map" in config or config.get("quantization_config") is not None:
        raise ValueError("Remote code and quantized models are forbidden")
    index = files["model.safetensors.index.json"]
    if (set(index) != {"metadata", "weight_map"} or not index["weight_map"]
            or set(index["weight_map"].values()) != expected_names):
        raise ValueError("Official native tensor index differs")
    return lock, files


def _fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _HeldShard:
    def __init__(self, path, expected, check):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(self.fd)
            self.initial = _fingerprint(info)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != expected["size"]:
                raise ValueError("Not a unique official-sized local shard: " + path.name)
            digest = hashlib.sha256()
            buffer = bytearray(4 * 2**20)
            view = memoryview(buffer)
            offset = 0
            while True:
                check()
                count = os.preadv(self.fd, (view,), offset)
                if not count:
                    break
                digest.update(view[:count])
                offset += count
            self.assert_unchanged()
            if offset != expected["size"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError("Official full-shard SHA256 mismatch: " + path.name)
        except BaseException:
            os.close(self.fd)
            raise

    def assert_unchanged(self):
        if _fingerprint(os.fstat(self.fd)) != self.initial or _fingerprint(self.path.lstat()) != self.initial:
            raise ValueError("Authenticated shard inode/path changed")

    def close(self):
        os.close(self.fd)


def _inventory(held, index):
    inventory = {}
    total = 0
    for shard, item in held.items():
        prefix = os.pread(item.fd, 8, 0)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors header")
        length, = struct.unpack("<Q", prefix)
        if not 2 <= length <= min(16 * 2**20, item.initial[4] - 8):
            raise ValueError("Unbounded safetensors header")
        header = _json(os.pread(item.fd, length, 8))
        header.pop("__metadata__", None)
        if set(header) != {name for name, source in index["weight_map"].items() if source == shard}:
            raise ValueError("Shard header/index tensor inventory mismatch")
        offsets = []
        for name, info in header.items():
            if (set(info) != {"dtype", "shape", "data_offsets"} or info["dtype"] != "BF16"
                    or type(info["shape"]) is not list or not info["shape"]
                    or any(type(dim) is not int or dim <= 0 for dim in info["shape"])):
                raise ValueError("Only original native BF16 tensors are allowed")
            pair = info["data_offsets"]
            if (type(pair) is not list or len(pair) != 2 or any(type(n) is not int or n < 0 for n in pair)
                    or pair[1] - pair[0] != math.prod(info["shape"]) * 2):
                raise ValueError("Invalid native tensor byte offsets")
            offsets.append(pair)
            if name in inventory:
                raise ValueError("Duplicate native tensor")
            inventory[name] = info
        position = 0
        for start, end in sorted(offsets):
            if start != position:
                raise ValueError("Gapped/overlapping shard tensors")
            position = end
        if position != item.initial[4] - 8 - length:
            raise ValueError("Unaccounted shard bytes")
        total += position
    if total != index["metadata"]["total_size"]:
        raise ValueError("Native BF16 index total size differs")
    return inventory


def resource_estimate(config, checkpoint_bytes, max_sequence_tokens):
    """Geometry estimates, not a throughput or wall-time prediction."""
    if type(max_sequence_tokens) is not int or not 1 <= max_sequence_tokens <= MAX_CONTEXT:
        raise ValueError("Invalid resource sequence bound")
    projection = config["vocab_size"] * config["hidden_size"] * 4
    parameters = checkpoint_bytes + projection // 2
    kv = 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"] * 2 * max_sequence_tokens
    # Account conservatively for live prefill MLP/QKV/hidden buffers, plus allocator/kernel space.
    workspace = 2 * max_sequence_tokens * (3 * config["intermediate_size"] + 6 * config["hidden_size"]
                                          + 3 * config["num_attention_heads"] * config["head_dim"])
    reserve = 4 * 2**30
    return {"projection_bytes": projection, "last_row_logits_bytes": 4 * config["vocab_size"],
            "parameter_bytes": parameters, "kv_bytes": kv, "prefill_workspace_estimate_bytes": workspace,
            "allocator_reserve_bytes": reserve, "required_free_bytes": parameters + kv + workspace + reserve,
            "max_sequence_tokens": max_sequence_tokens}


def _set_ieee():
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


def _check_ieee():
    import torch
    if (torch.get_float32_matmul_precision() != "highest" or torch.backends.fp32_precision != "ieee"
            or torch.backends.cuda.matmul.fp32_precision != "ieee"
            or torch.backends.cudnn.fp32_precision != "ieee" or torch.backends.mkldnn.matmul.fp32_precision != "ieee"
            or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            or torch.backends.cuda.matmul.allow_fp16_accumulation
            or torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu")):
        raise ValueError("IEEE FP32/no-autocast precision state changed")


def _head_input(_module, args):
    hidden, = args
    if hidden.ndim != 3 or hidden.shape[:2] != (1, 1):
        raise ValueError("Native head must project only one last hidden row")
    return (hidden.float(),)


def _load(files, held, inventory, check):
    import torch
    from safetensors import safe_open
    from transformers.initialization import no_init_weights
    from transformers.models.mistral.modeling_mistral import MistralConfig, MistralForCausalLM, MistralRotaryEmbedding
    config = MistralConfig(**files["config.json"])
    config._attn_implementation = "sdpa"
    config.use_kernels = False
    with no_init_weights(), torch.device("meta"):
        model = MistralForCausalLM(config)
    expected = {name: tuple(value.shape) for name, value in model.named_parameters(remove_duplicate=False)}
    if set(inventory) != set(expected) or any(tuple(inventory[name]["shape"]) != shape for name, shape in expected.items()):
        raise ValueError("Official native model/index tensor geometry differs")
    # A single meta body is populated directly into final CUDA storage, one tensor at a time.
    for item in held.values():
        item.assert_unchanged()
        with safe_open("/proc/self/fd/" + str(item.fd), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                check()
                value = handle.get_tensor(name)
                if value.dtype != torch.bfloat16 or tuple(value.shape) != expected[name]:
                    raise ValueError("Authenticated BF16 tensor changed")
                parent, _, leaf = name.rpartition(".")
                dtype = torch.float32 if name == "lm_head.weight" else torch.bfloat16
                model.get_submodule(parent).register_parameter(leaf, torch.nn.Parameter(
                    value.to(device="cuda:0", dtype=dtype, copy=True), requires_grad=False))
                del value
        item.assert_unchanged()
    with torch.device("cpu"):
        model.model.rotary_emb = MistralRotaryEmbedding(config)
    model.model.rotary_emb.to(device="cuda:0")
    model.lm_head.register_forward_pre_hook(_head_input)
    model.eval().requires_grad_(False)
    _validate_model(model)
    return model


def _validate_model(model):
    import torch
    from transformers.models.mistral.modeling_mistral import MistralForCausalLM, MistralModel
    if (type(model) is not MistralForCausalLM or type(model.model) is not MistralModel
            or type(model.lm_head) is not torch.nn.Linear or model.lm_head.bias is not None
            or model.config._attn_implementation != "sdpa" or model.config.tie_word_embeddings
            or model.config.sliding_window is not None or any(module.training for module in model.modules())):
        raise ValueError("Native Mistral CUDA/Flash inference identity changed")
    pointers = set()
    for name, parameter in model.named_parameters(remove_duplicate=False):
        dtype = torch.float32 if name == "lm_head.weight" else torch.bfloat16
        pointer = parameter.untyped_storage().data_ptr()
        if (parameter.is_meta or parameter.device != torch.device("cuda:0") or parameter.dtype != dtype
                or parameter.requires_grad or pointer in pointers):
            raise ValueError("Duplicate/unloaded/wrong-device native parameter: " + name)
        pointers.add(pointer)
    buffers = dict(model.named_buffers())
    if set(buffers) != {"model.rotary_emb.inv_freq", "model.rotary_emb.original_inv_freq"}:
        raise ValueError("Unexpected native nonparameter buffers")
    for value in buffers.values():
        if (value.is_meta or value.device != torch.device("cuda:0") or value.dtype != torch.float32
                or not torch.isfinite(value).all().item()):
            raise ValueError("Native rotary state must be finite CUDA FP32")
    if tuple(model.lm_head.weight.shape) != (model.config.vocab_size, model.config.hidden_size):
        raise ValueError("Full-vocabulary FP32 output head shape differs")


def _project_last(model, hidden):
    import torch
    if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] != model.config.hidden_size:
        raise ValueError("Invalid native hidden-state geometry")
    # Slice BEFORE conversion/projection: never allocate context-by-vocabulary logits.
    return torch.nn.functional.linear(hidden[:, -1, :].float(), model.lm_head.weight)[0]


def _cache_shape(cache, config, device):
    import torch
    if len(cache.layers) != config.num_hidden_layers or cache.get_seq_length() < 1:
        raise ValueError("Native cache depth/length differs")
    length = cache.get_seq_length()
    for layer in cache.layers:
        for value in (layer.keys, layer.values):
            if (value.device != device or value.dtype != torch.bfloat16
                    or tuple(value.shape) != (1, config.num_key_value_heads, length, config.head_dim)):
                raise ValueError("Native KV cache geometry/device/precision differs")


class _Backend:
    def __init__(self, model, held, identity, resources):
        self.model = model
        self.held = held
        self.identity = identity
        self.resources = resources
        self.failed = False
        self.qualified_max = None

    def guard(self, check):
        check()
        if self.model is None or self.failed:
            raise ValueError("Closed or terminally failed native session")
        _check_ieee()
        for item in self.held.values():
            item.assert_unchanged()

    @contextmanager
    def operations(self, check):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        self.guard(check)
        try:
            with torch.inference_mode(), torch.autocast("cuda", enabled=False), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                yield
            self.guard(check)
        except BaseException:
            self.failed = True
            raise

    def forward(self, ids, cache, check, *, upstream=False, use_cache=True):
        import torch
        length = len(ids) + (cache.get_seq_length() if cache is not None else 0)
        if (not ids or length > MAX_CONTEXT
                or any(type(token) is not int or not 0 <= token < self.model.config.vocab_size for token in ids)):
            self.failed = True
            raise ValueError("Invalid native token/context bound")
        with self.operations(check):
            data = torch.tensor([ids], device="cuda:0", dtype=torch.long)
            if upstream:
                if cache is not None or use_cache:
                    raise ValueError("Upstream oracle requires an independent full-prefix forward")
                output = self.model(input_ids=data, use_cache=False, logits_to_keep=1)
                logits, result_cache = output.logits[0, -1], None
            else:
                output = self.model.model(input_ids=data, past_key_values=cache, use_cache=use_cache)
                if output.last_hidden_state.dtype != torch.bfloat16:
                    raise ValueError("Native hidden state left BF16")
                logits, result_cache = _project_last(self.model, output.last_hidden_state), output.past_key_values
                if use_cache:
                    _cache_shape(result_cache, self.model.config, torch.device("cuda:0"))
                    if result_cache.get_seq_length() != length:
                        raise ValueError("Native cache omitted forced-prefix tokens")
            if logits.dtype != torch.float32 or tuple(logits.shape) != (self.model.config.vocab_size,):
                raise ValueError("Incomplete FP32 full-vocabulary output")
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("Nonfinite FP32 full-vocabulary output")
            return logits, result_cache


def _approved_uuid(actual, visible):
    pattern = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    normalized = str(actual).lower().removeprefix("gpu-")
    approved = visible.lower().removeprefix("gpu-")
    if (not visible.lower().startswith("gpu-") or not re.fullmatch(pattern, normalized)
            or not re.fullmatch(pattern, approved) or normalized != approved):
        raise ValueError("Actual GPU UUID differs from the physically approved CUDA_VISIBLE_DEVICES UUID")
    return normalized


def _device_resources(config, checkpoint_bytes, max_tokens):
    import torch
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported() or torch.version.cuda != "12.8"):
        raise ValueError("Exactly one pinned CUDA 12.8 BF16-capable GPU required; no fallback")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    if (props.name not in {"NVIDIA A100 80GB PCIe", "NVIDIA A100-PCIE-80GB"}
            or (props.major, props.minor) != (8, 0) or not 79 * 2**30 <= props.total_memory <= 81 * 2**30):
        raise ValueError("The approved A100 PCIe 80GB / capability 8.0 is required")
    uuid = _approved_uuid(props.uuid, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    free, total = torch.cuda.mem_get_info(0)
    resources = resource_estimate(config, checkpoint_bytes, max_tokens)
    resources.update({"free_before_load_bytes": free, "total_memory_bytes": total,
                      "adequate": resources["required_free_bytes"] <= free * 0.9})
    if not resources["adequate"]:
        raise ValueError("Insufficient GPU memory for native body, FP32 head, full KV and prefill workspace")
    device = {"type": "cuda", "index": 0, "name": props.name, "uuid": uuid,
              "capability": [props.major, props.minor], "total_memory_bytes": total}
    return device, resources


@contextmanager
def _session(root, weights, plan, max_prompt_tokens, check):
    check()
    lock, files = _metadata(root)
    runtime = _runtime(lock)
    if weights.is_symlink() or not weights.is_dir() or set(p.name for p in weights.iterdir()) != set(lock["weights"]):
        raise ValueError("Weight directory must contain exactly the ten unique local official HF shards")
    held = {}
    backend = None
    try:
        inodes = set()
        for name, entry in sorted(lock["weights"].items()):
            check()
            held[name] = _HeldShard(weights / name, entry, check)
            inode = held[name].initial[:2]
            if inode in inodes:
                raise ValueError("Duplicate shard inode")
            inodes.add(inode)
        inventory = _inventory(held, files["model.safetensors.index.json"])
        check()
        device, resources = _device_resources(files["config.json"], files["model.safetensors.index.json"]["metadata"]["total_size"],
                                               max_prompt_tokens + MAX_NEW_TOKENS)
        import torch
        _set_ieee()
        torch.cuda.reset_peak_memory_stats(0)
        model = _load(files, held, inventory, check)
        identity = {"schema": "mistral-small-final-session-v1", "repo": REPO, "revision": REVISION,
                    "metadata": lock["metadata"], "weights": lock["weights"], "runtime": runtime,
                    "device": device, "precision": dict(PRECISION),
                    "model": {"class": "MistralForCausalLM", "backbone_class": "MistralModel", "head_scale": 1.0,
                              **{key: files["config.json"][key] for key in SPEC}},
                    "attention": {"implementation": "sdpa", "cuda_backend": "FLASH_ATTENTION", "math_fallback": False},
                    "sampling": {"temperature": 1.0, "top_k": None, "top_p": None, "repetition_penalty": None,
                                 "rng": "numpy.random.PCG64", "method": "full-vocab-inverse-cdf",
                                 "max_new_tokens": MAX_NEW_TOKENS, "eos_token_ids": plan["eos_token_ids"]},
                    "labels": plan["label_token_ids"],
                    "loading": {"all_parameters_loaded": True, "unique_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                                "native_body_count": 1, "verified_shards": len(held)}}
        backend = _Backend(model, held, identity, resources)
        del model
        backend.guard(check)
        yield backend
    finally:
        if backend is not None:
            backend.qualified_max = None
            backend.model = None
        for item in held.values():
            item.close()


class NumericalFailure(ValueError):
    def __init__(self, record):
        self.record = record
        super().__init__(f"Numerical gate failed: {record['endpoint']} {record['phase']} {record['kind']} max_abs_diff={record['max_abs_diff']}")


def _comparison(actual, reference, tolerance, *, endpoint, phase, kind, prompt_tokens, generated_tokens):
    import torch
    shapes_ok = actual.shape == reference.shape and actual.ndim == 1 and actual.dtype == reference.dtype == torch.float32
    finite = shapes_ok and torch.isfinite(actual).all().item() and torch.isfinite(reference).all().item()
    error = float((actual - reference).abs().max().item()) if finite else None
    if error is not None and not math.isfinite(error):
        finite, error = False, None
    record = {"endpoint": endpoint, "phase": phase, "kind": kind, "max_abs_diff": error,
              "tolerance": tolerance, "passed": finite and error <= tolerance, "finite": bool(finite),
              "n_values": actual.numel(), "vocab_size": actual.numel(),
              "actual_shape": list(actual.shape), "reference_shape": list(reference.shape),
              "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens}
    if not record["passed"]:
        raise NumericalFailure(record)
    return record


def _distributional(actual, reference, labels):
    """Explanatory only; never a numerical gate or a route to another run."""
    import torch
    left = torch.log_softmax(actual, dim=-1, dtype=torch.float32)
    right = torch.log_softmax(reference, dim=-1, dtype=torch.float32)
    return {"tv_distance": float((left.exp() - right.exp()).abs().sum().item() / 2),
            "a_b_logprob_abs_diff": {label: float(abs(left[token].item() - right[token].item())) for label, token in labels.items()},
            "used_for_gate": False}


def _qualify(backend, tok, max_prompt_tokens, check, qa, fixtures, render):
    # Reuse the authenticated native rendering, including its frozen system/date.
    text = render(tok, [{"role": "user", "content": CALIBRATION_TEXT}])
    base = tok.encode(text, add_special_tokens=False)
    continuation = tok.encode(CALIBRATION_TEXT, add_special_tokens=False)
    if not base or not continuation:
        raise ValueError("Empty frozen synthetic calibration path")
    for endpoint, prefix, forced in (("short_32_plus_4", 32, 4),
                                     ("max_calibration_plus_128", max_prompt_tokens, MAX_NEW_TOKENS)):
        check()
        ids = (base * ((prefix + len(base) - 1) // len(base)))[:prefix]
        forced_ids = [continuation[i % len(continuation)] for i in range(forced)]
        fixtures.append({"endpoint": endpoint, "prompt_tokens": prefix, "generated_tokens": forced,
                         "input_token_ids": list(ids),
                         "input_token_ids_sha256": _sha(_encoded(ids)),
                         "continuation_token_ids": forced_ids,
                         "continuation_token_ids_sha256": _sha(_encoded(forced_ids))})
        logits, cache = backend.forward(ids, None, check)
        reference, _ = backend.forward(ids, None, check, upstream=True, use_cache=False)
        qa.append(_comparison(logits, reference, 0.0, endpoint=endpoint, phase="prefix", kind="native_full_vs_last_row",
                              prompt_tokens=prefix, generated_tokens=0))
        del reference, logits
        try:
            for token in forced_ids:
                check()
                ids.append(token)
                cached, cache = backend.forward([token], cache, check)
            del cache
            cache = None
            full, _ = backend.forward(ids, None, check, use_cache=False)
            record = _comparison(cached, full, CACHE_TOLERANCE, endpoint=endpoint, phase="endpoint", kind="cached_vs_full",
                                 prompt_tokens=prefix, generated_tokens=forced)
            record["distributional"] = _distributional(cached, full, backend.identity["labels"])
            qa.append(record)
            del cached
            reference, _ = backend.forward(ids, None, check, upstream=True, use_cache=False)
            qa.append(_comparison(full, reference, 0.0, endpoint=endpoint, phase="endpoint", kind="native_full_vs_last_row",
                                  prompt_tokens=prefix, generated_tokens=forced))
            del full, reference
        finally:
            del cache
    backend.guard(check)
    import torch
    free, total = torch.cuda.mem_get_info(0)
    backend.resources.update({"peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                              "peak_reserved_bytes": torch.cuda.max_memory_reserved(0), "free_after_qa_bytes": free})
    if (backend.resources["peak_reserved_bytes"] > total * 0.9 or free < total * 0.1):
        raise ValueError("Measured GPU memory failed the 10% safety margin")
    backend.qualified_max = max_prompt_tokens


def _inverse_cdf(log_probs, rng):
    import numpy as np
    values = np.asarray(log_probs, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite unrestricted full-vocabulary log probabilities")
    cdf = np.cumsum(np.exp(values), dtype=np.float64)
    if not math.isfinite(float(cdf[-1])) or cdf[-1] <= 0:
        raise ValueError("Invalid full-vocabulary probability mass")
    cdf /= cdf[-1]
    cdf[-1] = 1.0
    return int(np.searchsorted(cdf, rng.random(), side="right"))


def _draw(backend, tok, input_ids, seed, check):
    import numpy as np
    import torch
    if (type(seed) is not int or not 0 <= seed < 2**63 or not input_ids
            or backend.qualified_max is None or len(input_ids) > backend.qualified_max
            or len(input_ids) + MAX_NEW_TOKENS > MAX_CONTEXT):
        raise ValueError("Draw requires an independently frozen seed and qualified native context")
    rng = np.random.Generator(np.random.PCG64(seed))
    output = []
    cache = None
    first = None
    reason = "length"
    torch.cuda.synchronize(0)
    start = time.monotonic()
    boundary = None
    try:
        current = input_ids
        for _ in range(MAX_NEW_TOKENS):
            check()
            logits, cache = backend.forward(current, cache, check)
            if first is None:
                # This synchronization makes prefill timing exclude subsequent decode/sampling.
                torch.cuda.synchronize(0)
                boundary = time.monotonic()
            with backend.operations(check):
                logs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
                if not torch.isfinite(logs).all().item():
                    raise ValueError("Nonfinite full-vocabulary log probabilities")
                if first is None:
                    first = {label: float(logs[token].item()) for label, token in backend.identity["labels"].items()}
                sampled = _inverse_cdf(logs.cpu().numpy(), rng)
            output.append(sampled)
            del logits, logs
            if sampled in backend.identity["sampling"]["eos_token_ids"]:
                reason = "eos"
                break
            current = [sampled]
        backend.guard(check)
        torch.cuda.synchronize(0)
        finish = time.monotonic()
        return {"generated_token_ids": output,
                "generated_text": tok.decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                "stop_reason": reason, "first_token_ln_p": first,
                "first_token_mass_ab": sum(math.exp(value) for value in first.values()),
                "prompt_tokens": len(input_ids), "generated_tokens": len(output),
                "timing": {"prefill_seconds": boundary - start, "generation_seconds": finish - boundary,
                           "total_seconds": finish - start}}
    finally:
        del cache


def _write_all(fd, raw):
    view = memoryview(raw)
    while view:
        count = os.write(fd, view)
        if count <= 0:
            raise OSError("Short durable result write")
        view = view[count:]
    os.fsync(fd)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run_calibration(root: Path, weights: Path, out: Path, check):
    """Authenticated launcher hook only. A miss/error is terminal, never retried."""
    if not callable(check):
        raise TypeError("A zero-argument shutdown/authorization callback is required")
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError("The authenticated launcher must use Python -I -B")
    check()
    root, weights, out = Path(root), Path(weights), Path(out)
    if (out.is_symlink() or not out.is_dir() or (out / "rows.jsonl").exists()
            or out.stat().st_mode & 0o077):
        raise ValueError("A private mode-0700 real output directory with no prior rows is required")
    fd = os.open(out / "preflight.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    preflight = {"schema": "mistral-small-final-preflight-v1", "status": "failed", "model_id": REPO,
                 "revision": REVISION, "head_scale": 1.0, "qa": [], "fixtures": []}
    written = False
    try:
        _sync_directory(out)
        prepare = _prepare(root)
        plan, prompts = prepare.verified_inputs(root)
        tok = prepare.load_tokenizer(root)
        if (plan["model_id"] != REPO or plan["revision"] != REVISION or len(plan["cells"]) != 80
                or len(prompts) != 80 or plan["context_capacity"] != MAX_CONTEXT
                or plan["sampling"]["max_new_tokens"] != MAX_NEW_TOKENS or plan["eos_token_ids"] != [2]
                or set(plan["label_token_ids"]) != {"A", "B"}):
            raise ValueError("Frozen one-shot calibration input contract differs")
        max_prompt_tokens = max(cell["n_tokens"] for cell in plan["cells"])
        if max_prompt_tokens < 32 or max_prompt_tokens + MAX_NEW_TOKENS > MAX_CONTEXT:
            raise ValueError("Original short/maximum calibration context bound differs")
        with _session(root, weights, plan, max_prompt_tokens, check) as backend:
            preflight.update({"identity": backend.identity, "runtime": backend.identity["runtime"],
                              "resources": backend.resources, "max_prompt_tokens": max_prompt_tokens})
            _qualify(backend, tok, max_prompt_tokens, check, preflight["qa"], preflight["fixtures"], prepare.render)
            check()
            preflight["status"] = "passed"
            _write_all(fd, _encoded(preflight) + b"\n")
            written = True
            rows_fd = os.open(out / "rows.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            try:
                _sync_directory(out)
                for cell, prompt in zip(plan["cells"], prompts, strict=True):
                    check()
                    ids = prompt["token_ids"]
                    digest = _sha(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                    if len(ids) != cell["n_tokens"] or digest != cell["token_ids_sha256"]:
                        raise ValueError("Frozen independent input token identity changed")
                    row = {**cell, **{key: value for key, value in prompt.items() if key not in {"text", "token_ids"}},
                           "schema": "mistral-small-final-row-v1", "seed": cell["seed"],
                           "token_ids_sha256": digest,
                           **_draw(backend, tok, ids, cell["seed"], check)}
                    _write_all(rows_fd, _encoded(row) + b"\n")
            finally:
                os.close(rows_fd)
        return preflight
    except BaseException as error:
        if not written:
            preflight["status"] = "failed"
            if isinstance(error, NumericalFailure):
                preflight["qa"].append(error.record)
                preflight["failure"] = {**error.record, "message": str(error)}
            else:
                endpoint = preflight["fixtures"][-1]["endpoint"] if preflight["fixtures"] else "runtime"
                preflight["failure"] = {"endpoint": endpoint, "kind": type(error).__name__,
                                        "max_abs_diff": None, "message": str(error)}
            _write_all(fd, _encoded(preflight) + b"\n")
        raise
    finally:
        os.close(fd)


if __name__ == "__main__":
    raise SystemExit("Direct runtime execution is forbidden; use the authenticated one-shot launcher.")
