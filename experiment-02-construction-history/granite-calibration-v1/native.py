"""Pinned local Granite tokenizer and fail-closed, explicitly authorized GPU sessions.

Importing this module, tokenization, rendering and metadata verification never import
Torch, inspect CUDA, open weights, or use the network. Live preflight is mandatory
on every new session; nothing here downloads a model.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import stat
import struct

REPO = "ibm-granite/granite-3.3-8b-instruct"
REVISION = "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
LOCK_SHA256 = "992bb735f00c4a724e4b68665f29bd6b3d1f17ce74b17ec93ea05c37591a0d9d"
SYSTEM = ("Knowledge Cutoff Date: April 2024.\nToday's Date: October 22, 2026.\n"
          "You are Granite, developed by IBM. You are a helpful AI assistant.")
MAX_NEW_TOKENS = 128
UPSTREAM_TOLERANCE = 0.0
CACHE_TOLERANCE = 0.25
PRECISION = {"body": "bfloat16", "head": "float32", "log_softmax": "float32",
             "fp32_matmul": "ieee", "tf32": False, "autocast": False}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a unique regular file: " + path.name)
    return path.read_bytes()


def metadata(stage_path):
    """Authenticate public metadata only; return the sealed lock and decoded files."""
    stage = Path(stage_path)
    raw = _regular(stage / "model-lock.json")
    if _sha(raw) != LOCK_SHA256:
        raise ValueError("Model lock differs from the pinned adapter")
    lock = _json(raw)
    if lock["repo"] != REPO or lock["revision"] != REVISION:
        raise ValueError("Not the authorized Granite revision")
    tree_raw = _regular(stage / lock["tree"]["path"])
    if _sha(tree_raw) != lock["tree"]["sha256"]:
        raise ValueError("Original public tree changed")
    tree = {e["path"]: e for e in _json(tree_raw)}
    files = {}
    for name, digest in lock["metadata"].items():
        data = _regular(stage / "model" / name)
        oid = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if (_sha(data) != digest or len(data) != lock["metadata_size"][name]
                or oid != lock["metadata_git_blob_sha1"][name] or oid != tree[name]["oid"]):
            raise ValueError("Pinned public Git metadata changed: " + name)
        files[name] = _json(data) if name.endswith(".json") else data
    for name, entry in lock["weights"].items():
        official = tree[name]
        pointer = ("version https://git-lfs.github.com/spec/v1\noid sha256:" + entry["sha256"]
                   + "\nsize " + str(entry["size"]) + "\n").encode()
        oid = hashlib.sha1(b"blob " + str(len(pointer)).encode() + b"\0" + pointer).hexdigest()
        if (entry["sha256"] != official["lfs"]["oid"] or entry["size"] != official["lfs"]["size"]
                or oid != official["oid"] or oid != entry["git_blob_sha1"]):
            raise ValueError("Original LFS pointer changed")
    return lock, files


def tokenizer(stage_path):
    """Native HF fast tokenizer, strictly local, without AutoTokenizer's Torch imports."""
    lock, files = metadata(stage_path)
    for name in ("transformers", "tokenizers", "jinja2"):
        if importlib.metadata.version(name) != lock["runtime"]["versions"][name]:
            raise ValueError("Tokenizer dependency version differs: " + name)
    # The direct upstream backend implements apply_chat_template without importing
    # AutoTokenizer's model registry (which would eagerly import Torch).
    from transformers.tokenization_utils_tokenizers import TokenizersBackend
    tok = TokenizersBackend.from_pretrained(str(Path(stage_path) / "model"),
                                           local_files_only=True, trust_remote_code=False)
    if len(tok) != files["config.json"]["vocab_size"] or tok.eos_token_id != 0:
        raise ValueError("Native tokenizer geometry changed")
    if tok.chat_template != files["tokenizer_config.json"]["chat_template"]:
        raise ValueError("Native chat template changed")
    tok._granite_stage = str(Path(stage_path).resolve())
    return tok


def _messages(value):
    messages = [{"role": "user", "content": value}] if isinstance(value, str) else value
    if (not isinstance(messages, list) or not messages or messages[-1].get("role") != "user"
            or any(set(m) != {"role", "content"} or m["role"] not in {"user", "assistant"}
                   or not isinstance(m["content"], str) for m in messages)):
        raise ValueError("Expected historical user/assistant messages ending in a user turn")
    return [{"role": "system", "content": SYSTEM}, *messages]


def render(tok, messages_or_str):
    """IBM's native nonthinking template, explicit default system and fixed date."""
    return tok.apply_chat_template(_messages(messages_or_str), tokenize=False,
                                   thinking=False, controls=[], tools=None, documents=None,
                                   add_generation_prompt=True, continue_final_message=False)


def encode(tok, messages_or_str):
    return tok.encode(render(tok, messages_or_str), add_special_tokens=False)


def validate_prompt(tok, rendered_text, ids):
    """Replay sealed native roles and reject prefills, changed systems or token IDs."""
    prefix = "<|start_of_role|>system<|end_of_role|>" + SYSTEM + "<|end_of_text|>\n"
    suffix = "<|start_of_role|>assistant<|end_of_role|>"
    if not isinstance(rendered_text, str) or not rendered_text.startswith(prefix) or not rendered_text.endswith(suffix):
        raise ValueError("Prompt does not have the fixed IBM system and empty assistant turn")
    remaining = rendered_text[len(prefix):-len(suffix)]
    messages = []
    while remaining:
        for role in ("user", "assistant"):
            opener = "<|start_of_role|>" + role + "<|end_of_role|>"
            if remaining.startswith(opener):
                break
        else:
            raise ValueError("Unexpected native historical role")
        content, separator, remaining = remaining[len(opener):].partition("<|end_of_text|>\n")
        if not separator or "<|start_of_role|>" in content or "<|end_of_role|>" in content:
            raise ValueError("Ambiguous native control tokens in historical content")
        messages.append({"role": role, "content": content})
    if render(tok, messages) != rendered_text or tok.encode(rendered_text, add_special_tokens=False) != ids:
        raise ValueError("Native prompt replay or exact tokenizer IDs differ")


def _labels(tok):
    result = {label: {"plain": tok.encode(label, add_special_tokens=False),
                      "space": tok.encode(" " + label, add_special_tokens=False)} for label in ("A", "B")}
    if any(len(ids) != 1 for entry in result.values() for ids in entry.values()):
        raise ValueError("Expected singleton plain and space-prefixed A/B tokens")
    return result


def _stops(files, tok):
    ids = files["generation_config.json"]["eos_token_id"]
    ids = ids if isinstance(ids, list) else [ids]
    if ids != [files["config.json"]["eos_token_id"]] or ids != [tok.eos_token_id] or ids != [0]:
        raise ValueError("Native EOS sources disagree")
    if tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != "<|end_of_text|>":
        raise ValueError("Native EOS decoding changed")
    return ids


def _runtime(lock):
    expected = lock["runtime"]
    actual = {name: importlib.metadata.version(name) for name in expected["versions"]}
    if actual != expected["versions"]:
        raise ValueError("Live runtime versions differ from pinned public implementation")
    sources = {}
    base = Path(importlib.metadata.distribution("transformers").locate_file(""))
    for name, digest in expected["sources"].items():
        sources[name] = _sha((base / name).read_bytes())
        if sources[name] != digest:
            raise ValueError("Pinned upstream implementation changed: " + name)
    return {"versions": actual, "sources": sources}


def _fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


class _HeldShard:
    def __init__(self, path, expected, check):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(self.fd)
            self.initial = _fingerprint(info)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != expected["size"]:
                raise ValueError("Not a unique official-sized shard: " + path.name)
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
        if (_fingerprint(os.fstat(self.fd)) != self.initial
                or _fingerprint(self.path.lstat()) != self.initial):
            raise ValueError("Authenticated checkpoint inode/path changed")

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
        expected = {name for name, source in index["weight_map"].items() if source == shard}
        if set(header) != expected:
            raise ValueError("Shard header/index tensor inventory mismatch")
        offsets = []
        for name, info in header.items():
            if (set(info) != {"dtype", "shape", "data_offsets"} or info["dtype"] != "BF16"
                    or not isinstance(info["shape"], list) or not info["shape"]
                    or any(type(dim) is not int or dim <= 0 for dim in info["shape"])):
                raise ValueError("Only original BF16 checkpoint tensors are authorized")
            pair = info["data_offsets"]
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(n) is not int or n < 0 for n in pair)
                    or pair[1] - pair[0] != math.prod(info["shape"]) * 2):
                raise ValueError("Invalid BF16 tensor offsets")
            offsets.append(pair)
            inventory[name] = info
        position = 0
        for start, end in sorted(offsets):
            if start != position:
                raise ValueError("Gapped or overlapping BF16 shard")
            position = end
        if position != item.initial[4] - 8 - length:
            raise ValueError("Unaccounted shard bytes")
        total += position
    if total != index["metadata"]["total_size"]:
        raise ValueError("Checkpoint total size disagrees with native index")
    return inventory


def _set_ieee():
    import torch
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    _check_ieee()


def _check_ieee():
    import torch
    if (torch.get_float32_matmul_precision() != "highest"
            or torch.backends.fp32_precision != "ieee"
            or torch.backends.cuda.matmul.fp32_precision != "ieee"
            or torch.backends.cudnn.fp32_precision != "ieee"
            or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            or torch.backends.cuda.matmul.allow_fp16_accumulation
            or torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu")):
        raise ValueError("IEEE FP32/disabled-autocast policy changed")


def _load(files, held, inventory, check):
    import torch
    from safetensors import safe_open
    from transformers.initialization import no_init_weights
    from transformers.models.granite.modeling_granite import (
        GraniteConfig, GraniteModel, GraniteForCausalLM, GraniteRotaryEmbedding)
    config = GraniteConfig(**files["config.json"])
    config._attn_implementation = "sdpa"
    config.use_cache = True
    config.use_kernels = False
    with no_init_weights(), torch.device("meta"):
        body = GraniteModel(config)
        upstream = GraniteForCausalLM(config)
    parameters = dict(body.named_parameters())
    expected = {"model." + name: tuple(value.shape) for name, value in parameters.items()}
    if set(inventory) != set(expected):
        raise ValueError("Native GraniteModel and tied checkpoint inventory disagree")
    for name, shape in expected.items():
        if tuple(inventory[name]["shape"]) != shape:
            raise ValueError("Native Granite tensor geometry differs")
    del parameters
    for shard, item in held.items():
        item.assert_unchanged()
        with safe_open("/proc/self/fd/" + str(item.fd), framework="pt", device="cpu") as handle:
            for source in handle.keys():
                check()
                value = handle.get_tensor(source)
                if value.dtype != torch.bfloat16 or tuple(value.shape) != expected[source]:
                    raise ValueError("Authenticated native BF16 tensor differs")
                name = source.removeprefix("model.")
                parent, _, leaf = name.rpartition(".")
                body.get_submodule(parent).register_parameter(
                    leaf, torch.nn.Parameter(value.to(device="cuda:0", copy=True), requires_grad=False))
                del value
        item.assert_unchanged()
    # Native nonpersistent rotary buffers must be materialized independently of meta.
    with torch.device("cpu"):
        body.rotary_emb = GraniteRotaryEmbedding(config)
    body.rotary_emb.to(device="cuda:0")

    class FP32Head(torch.nn.Module):
        def __init__(self, embedding):
            super().__init__()
            # A separate FP32 copy is essential: .float() on the tied upstream head
            # would also mutate input embeddings to FP32.
            self.weight = torch.nn.Parameter(embedding.detach().to(dtype=torch.float32, copy=True),
                                             requires_grad=False)

        def forward(self, hidden):
            return torch.nn.functional.linear(hidden.float(), self.weight)

    upstream.model = body
    upstream.lm_head = FP32Head(body.embed_tokens.weight)
    upstream.eval().requires_grad_(False)
    if (type(body) is not GraniteModel or body.embed_tokens.weight.dtype != torch.bfloat16
            or upstream.lm_head.weight.dtype != torch.float32
            or upstream.lm_head.weight.data_ptr() == body.embed_tokens.weight.data_ptr()
            or not torch.equal(upstream.lm_head.weight, body.embed_tokens.weight.float())):
        raise ValueError("Native BF16 embedding / separate exact FP32 head contract failed")
    for value in body.parameters():
        if value.device != torch.device("cuda:0") or value.dtype != torch.bfloat16 or value.requires_grad:
            raise ValueError("Native body is not entirely frozen CUDA BF16")
    if (body.embedding_multiplier != config.embedding_multiplier
            or any(layer.self_attn.scaling != config.attention_multiplier
                   or layer.residual_multiplier != config.residual_multiplier for layer in body.layers)):
        raise ValueError("Actual native Granite embedding/attention/residual scales changed")
    return upstream


class _Backend:
    def __init__(self, upstream, held, identity, stage):
        self.upstream = upstream
        self.held = held
        self.identity = identity
        self.stage = stage
        self.qualified_max = None

    def guard(self, check):
        check()
        if self.upstream is None:
            raise ValueError("Closed model session")
        _check_ieee()
        for item in self.held.values():
            item.assert_unchanged()

    @contextmanager
    def operations(self, check):
        self.guard(check)
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        # No eager/math attention fallback (especially at genuine long context).
        with torch.inference_mode(), torch.autocast("cuda", enabled=False), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            yield
        self.guard(check)

    def forward(self, ids, cache, check):
        import torch
        with self.operations(check):
            data = torch.tensor([ids], device="cuda:0", dtype=torch.long)
            output = self.upstream.model(input_ids=data, past_key_values=cache, use_cache=True)
            if output.last_hidden_state.dtype != torch.bfloat16:
                raise ValueError("Native hidden state left BF16")
            # GraniteForCausalLM's divisor is applied exactly once, after IEEE FP32 head.
            logits = torch.nn.functional.linear(output.last_hidden_state[:, -1, :].float(),
                                                 self.upstream.lm_head.weight)
            logits = logits[0] / self.upstream.config.logits_scaling
            self.validate_cache(output.past_key_values, check)
            return logits, output.past_key_values

    def validate_cache(self, cache, check):
        import torch
        check()
        config = self.upstream.config
        if len(cache.layers) != config.num_hidden_layers or cache.get_seq_length() < 1:
            raise ValueError("Native causal cache depth/length differs")
        for layer in cache.layers:
            for value in (layer.keys, layer.values):
                if (value.device != torch.device("cuda:0") or value.dtype != torch.bfloat16
                        or value.shape != (1, config.num_key_value_heads, cache.get_seq_length(),
                                           config.hidden_size // config.num_attention_heads)):
                    raise ValueError("Native causal cache device/precision/geometry differs")

    def upstream_logits(self, ids, check):
        import torch
        with self.operations(check):
            data = torch.tensor([ids], device="cuda:0", dtype=torch.long)
            result = self.upstream(input_ids=data, use_cache=False, logits_to_keep=1).logits[0, -1]
            if result.dtype != torch.float32:
                raise ValueError("Independent upstream head did not return FP32")
            return result


@contextmanager
def model_session(stage_path, weight_dir, check):
    """GPU-only local session. All four pinned full shards are hashed before loading."""
    if not callable(check):
        raise TypeError("A zero-argument authorization/cancellation check is required")
    check()
    lock, files = metadata(stage_path)
    runtime = _runtime(lock)
    tok = tokenizer(stage_path)
    root = Path(weight_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Weight directory must be a real local directory")
    if set(p.name for p in root.iterdir()) != set(lock["weights"]):
        raise ValueError("Weight directory must contain exactly the four pinned BF16 shards")
    held = {}
    backend = None
    try:
        for name, entry in sorted(lock["weights"].items()):
            check()
            held[name] = _HeldShard(root / name, entry, check)
        inventory = _inventory(held, files["model.safetensors.index.json"])
        check()
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("A live BF16-capable CUDA GPU is required; no CPU fallback")
        torch.cuda.set_device(0)
        _set_ieee()
        upstream = _load(files, held, inventory, check)
        props = torch.cuda.get_device_properties(0)
        uuid = str(props.uuid).lower().removeprefix("gpu-")
        if not uuid or uuid == "none":
            raise ValueError("Cannot authenticate GPU UUID")
        config = files["config.json"]
        identity = {"schema": "granite-native-session-v1", "repo": REPO, "revision": REVISION,
                    "metadata": lock["metadata"],
                    "weights": {name: {"sha256": e["sha256"], "size": e["size"]}
                                for name, e in lock["weights"].items()},
                    "runtime": runtime,
                    "device": {"type": "cuda", "index": 0, "name": props.name, "uuid": uuid,
                               "capability": [props.major, props.minor]},
                    "precision": dict(PRECISION),
                    "model": {"class": "GraniteModel", **{k: config[k] for k in
                              ("vocab_size", "hidden_size", "embedding_multiplier", "attention_multiplier",
                               "residual_multiplier", "logits_scaling")}, "tied_checkpoint": True},
                    "sampling": {"temperature": 1.0, "top_k": None, "top_p": None,
                                 "repetition_penalty": None, "rng": "numpy.random.PCG64",
                                 "method": "full-vocab-inverse-cdf", "max_new_tokens": MAX_NEW_TOKENS,
                                 "stop_ids": _stops(files, tok)}, "labels": _labels(tok)}
        backend = _Backend(upstream, held, identity, str(Path(stage_path).resolve()))
        backend.guard(check)
        yield backend
        backend.guard(check)
    finally:
        if backend is not None:
            backend.qualified_max = None
            backend.upstream = None
        for item in held.values():
            item.close()


def _comparison(actual, expected, tolerance):
    import torch
    if actual.shape != expected.shape or actual.dtype != torch.float32 or expected.dtype != torch.float32:
        raise ValueError("Full-vocabulary FP32 parity geometry changed")
    if not torch.isfinite(actual).all().item() or not torch.isfinite(expected).all().item():
        raise ValueError("Nonfinite live full-vocabulary logits")
    error = float((actual - expected).abs().max().item())
    if error > tolerance:
        raise ValueError("Live Granite parity failed: error=" + str(error) + " tolerance=" + str(tolerance))
    return {"max_abs_error": error, "tolerance": tolerance, "passed": True}


def preflight(backend, tok, max_prompt_tokens, check):
    """Live upstream FP32-head and cached/full-prefix gates, on this exact GPU session."""
    if (type(max_prompt_tokens) is not int or max_prompt_tokens < 1
            or max_prompt_tokens + MAX_NEW_TOKENS > backend.upstream.config.max_position_embeddings
            or getattr(tok, "_granite_stage", None) != backend.stage):
        raise ValueError("Invalid maximum prompt bound or foreign tokenizer")
    backend.qualified_max = None
    base = encode(tok, "quiet stones rest beside a river.\n")
    continuation = tok.encode("quiet stones rest beside a river.\n", add_special_tokens=False)
    tests = []
    for name, prefix_len, total_len in (("short", min(32, max_prompt_tokens), min(32, max_prompt_tokens) + 4),
                                        ("max_plus_128", max_prompt_tokens, max_prompt_tokens + MAX_NEW_TOKENS)):
        ids = (base * ((prefix_len + len(base) - 1) // len(base)))[:prefix_len]
        logits, cache = backend.forward(ids, None, check)
        prefix_logits = logits
        prefix_reference = backend.upstream_logits(ids, check)
        prefix_evidence = _comparison(prefix_logits, prefix_reference, UPSTREAM_TOLERANCE)
        del prefix_reference, prefix_logits
        for i in range(total_len - prefix_len):
            token = continuation[i % len(continuation)]
            ids.append(token)
            logits, cache = backend.forward([token], cache, check)
        backend.validate_cache(cache, check)
        if cache.get_seq_length() != total_len:
            raise ValueError("Native cache did not retain the whole causal prefix")
        del cache
        full, cache = backend.forward(ids, None, check)
        del cache
        cached = _comparison(logits, full, CACHE_TOLERANCE)
        upstream = backend.upstream_logits(ids, check)
        upstream_evidence = _comparison(full, upstream, UPSTREAM_TOLERANCE)
        upstream_evidence["max_abs_error"] = max(prefix_evidence["max_abs_error"],
                                                  upstream_evidence["max_abs_error"])
        tests.append({"name": name, "prefix_tokens": prefix_len, "total_tokens": total_len,
                      "upstream": upstream_evidence, "cache": cached})
        del logits, full, upstream
    backend.guard(check)
    backend.qualified_max = max_prompt_tokens
    return {"schema": "granite-native-preflight-v1", "identity": backend.identity,
            "max_prompt_tokens": max_prompt_tokens, "tests": tests, "passed": True}


def _inverse_cdf(log_probs, rng):
    """Unsorted full-vocabulary inverse CDF; no truncation, filtering or fallback."""
    import numpy as np
    values = np.asarray(log_probs, dtype=np.float64)
    if values.ndim != 1 or values.size != 49159 or not np.isfinite(values).all():
        raise ValueError("Expected finite full-vocabulary native log probabilities")
    probabilities = np.exp(values)
    cdf = np.cumsum(probabilities, dtype=np.float64)
    if not math.isfinite(float(cdf[-1])) or cdf[-1] <= 0:
        raise ValueError("Invalid full-vocabulary probability mass")
    # Normalize only cumulative roundoff. Every vocabulary entry remains eligible.
    cdf /= cdf[-1]
    cdf[-1] = 1.0
    return int(np.searchsorted(cdf, rng.random(), side="right"))


def draw(backend, tok, input_ids, seed, check):
    """One independent PCG64, T=1, unrestricted EOS-or-128 draw; no library generate()."""
    import numpy as np
    import torch
    if (not isinstance(input_ids, list) or not input_ids
            or any(type(token) is not int or not 0 <= token < len(tok) for token in input_ids)
            or type(seed) is not int or not 0 <= seed < 2**63
            or backend.qualified_max is None or len(input_ids) > backend.qualified_max
            or getattr(tok, "_granite_stage", None) != backend.stage):
        raise ValueError("Draw requires a qualified session, native IDs and frozen 63-bit seed")
    rng = np.random.Generator(np.random.PCG64(seed))
    output = []
    cache = None
    first = None
    reason = "length"
    try:
        current = input_ids
        for _ in range(MAX_NEW_TOKENS):
            logits, cache = backend.forward(current, cache, check)
            if logits.shape != (len(tok),) or logits.dtype != torch.float32:
                raise ValueError("Native head is not full-vocabulary FP32")
            with backend.operations(check):
                logs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
                if not torch.isfinite(logs).all().item():
                    raise ValueError("Nonfinite full-vocabulary log_softmax")
                if first is None:
                    first = {label: float(logs[backend.identity["labels"][label]["plain"][0]].item())
                             for label in ("A", "B")}
                sampled = _inverse_cdf(logs.cpu().numpy(), rng)
            output.append(sampled)
            if sampled in backend.identity["sampling"]["stop_ids"]:
                reason = "eos"
                break
            current = [sampled]
        backend.guard(check)
        return {"token_ids": output,
                "text": tok.decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                "finish_reason": reason, "first_logprob": first}
    finally:
        del cache
