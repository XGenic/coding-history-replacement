"""Offline metadata policy and explicit, content-authenticated native model sessions.

Importing this module, making a policy, and validating a returned identity never
import torch or open tensor files. Only model_session consumes real weights.
The receipt is evidence bound by the externally authenticated return, not a
signature: a JSON identity supplied by a caller cannot authorize or create a
verified backend.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys

SCHEMA = "behavioral-generation-runtime-v1"
PINS = {
    "qwen": {"hf_id": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
             "tree_sha256": "d7ad40636720ea7238027ab0d27df4ae4214320d59478ff8e44260c62a21d57d",
             "model_class": "transformers.Qwen3_5ForCausalLM", "backbone_class": "transformers.Qwen3_5TextModel",
             "label_ids": {"A": 32, "B": 33}, "stop_ids": [248044, 248046]},
    "ministral": {"hf_id": "mistralai/Ministral-3-8B-Instruct-2512-BF16", "revision": "f6fae9795746f63c9be8344932f01275f3c63734",
                  "tree_sha256": "18b3acaad7413d747645d83d87238d43847c23f9d85cfb241d705eae492dd27d",
                  "model_class": "transformers.Ministral3ForCausalLM", "backbone_class": "transformers.Ministral3Model",
                  "label_ids": {"A": 1065, "B": 1066}, "stop_ids": [2]},
}
VERSIONS = {"torch": "2.11.0+cu128", "transformers": "5.20.2", "tokenizers": "0.23.3",
            "safetensors": "0.8.0", "numpy": "2.5.4", "huggingface-hub": "2.2.0",
            "flash-linear-attention": "0.5.2", "fla-core": "0.5.2", "triton": "3.6.0"}
SOURCE_FILES = (
    "models/qwen3_5/configuration_qwen3_5.py", "models/qwen3_5/modeling_qwen3_5.py",
    "models/ministral3/configuration_ministral3.py", "models/ministral3/modeling_ministral3.py",
    "cache_utils.py", "masking_utils.py", "modeling_rope_utils.py", "modeling_utils.py",
    "modeling_layers.py", "modeling_outputs.py", "configuration_utils.py", "initialization.py",
    "integrations/sdpa_attention.py", "integrations/hub_kernels.py",
    "tokenization_utils_tokenizers.py", "utils/generic.py", "utils/output_capturing.py",
)
METADATA_NAMES = frozenset({"config.json", "model.safetensors.index.json", "generation_config.json",
                            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                            "chat_template.jinja", "merges.txt", "vocab.json", "tekken.json"})
PRECISION = {"checkpoint": "original BF16 or FP32, never quantized", "head": "float32",
             "rotary": "float32", "log_softmax": "float32", "fp32_matmul": "ieee",
             "tf32": False, "autocast": False, "reduced_precision_reduction": False}
EXECUTION = {"attention": "sdpa", "cuda_sdpa_backend": "FLASH_ATTENTION", "math_fallback": False,
             "native_recurrence": True, "native_position_encoding": True, "batch_size": 1,
             "use_cache": True, "logits_to_keep": 1, "max_new_tokens": 128,
             "qwen_kernel_strategy": "official-fla-native-convolution-v1", "hub_kernels": False}
CALIBRATION_TEXT = "quiet stones rest beside a river.\n"
TINY_PARAMETER_LIMIT = 1_000_000
QWEN_FUNCTIONS = {
    "chunk": ("torch_chunk_gated_delta_rule", "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule"),
    "recurrent": ("torch_recurrent_gated_delta_rule", "fla.ops.gated_delta_rule.fused_recurrent.fused_recurrent_gated_delta_rule"),
    "conv_prefill": ("causal_conv1d_fn", "transformers.models.qwen3_5.modeling_qwen3_5.causal_conv1d_fn"),
    "conv_decode": ("causal_conv1d_update", "transformers.models.qwen3_5.modeling_qwen3_5.causal_conv1d_update"),
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _loads(raw):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _same(actual, expected):
    return _canonical(actual) == _canonical(expected)


def _cache():
    xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.environ.get("HF_HOME", xdg / "huggingface"))
    return Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub"))).expanduser().resolve(strict=True)


def _repo(pin):
    return "models--" + pin["hf_id"].replace("/", "--")


def _snapshot(pin):
    return _cache() / _repo(pin) / "snapshots" / pin["revision"]


def _tree(evaluator):
    pin = PINS[evaluator]
    local = Path(__file__).resolve().parent / "model-metadata" / evaluator / "official-tree.json"
    path = local if local.exists() else _cache() / _repo(pin) / "trees" / (pin["revision"] + ".json")
    raw = path.read_bytes()
    if _sha(raw) != pin["tree_sha256"]:
        raise ValueError("Official cached tree SHA256 mismatch: " + evaluator)
    tree = _loads(raw)
    if set(tree) != {"format_version", "files"} or tree["format_version"] != 1 or type(tree["files"]) is not dict:
        raise ValueError("Unsupported official tree")
    return raw, tree["files"]


def _check_entry(name, entry):
    if (type(entry) is not dict or type(entry.get("size")) is not int or entry["size"] <= 0
            or not re.fullmatch("[0-9a-f]{40}", entry.get("blob_id", ""))):
        raise ValueError("Invalid official tree member: " + name)
    if "lfs_sha256" in entry:
        oid = entry["lfs_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", oid) or entry.get("lfs_size") != entry["size"]:
            raise ValueError("Missing genuine LFS content identity: " + name)
        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {entry['size']}\n".encode("ascii")
        if hashlib.sha1(f"blob {len(pointer)}\0".encode("ascii") + pointer).hexdigest() != entry["blob_id"]:
            raise ValueError("Git-LFS pointer Git blob mismatch: " + name)
    elif name.endswith(".safetensors"):
        raise ValueError("Shard has no genuine LFS SHA256: " + name)


def _metadata(evaluator, name, entry, expected_sha=None):
    if name not in METADATA_NAMES:
        raise ValueError("Not an allowed metadata file")
    _check_entry(name, entry)
    base = Path(__file__).resolve().parent / "model-metadata" / evaluator
    path = base / name if base.is_dir() else _snapshot(PINS[evaluator]) / name
    raw = path.read_bytes()
    if len(raw) != entry["size"]:
        raise ValueError("Metadata size mismatch: " + name)
    if "lfs_sha256" in entry:
        valid = _sha(raw) == entry["lfs_sha256"]
    else:
        valid = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest() == entry["blob_id"]
    if not valid or (expected_sha is not None and _sha(raw) != expected_sha):
        raise ValueError("Metadata content mismatch: " + name)
    return raw


def _runtime_facts():
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if versions != VERSIONS or sys.version.split()[0] != "3.13.13":
        raise ValueError("Pinned Python/package versions are required")
    dist = importlib.metadata.distribution("transformers")
    sources = {name: _sha(Path(dist.locate_file("transformers/" + name)).read_bytes()) for name in SOURCE_FILES}
    fla_sources = {}
    for distribution in ("flash-linear-attention", "fla-core"):
        package = importlib.metadata.distribution(distribution)
        names = sorted(str(path) for path in package.files or () if str(path).startswith("fla/") and str(path).endswith(".py"))
        if not names:
            raise ValueError("Missing authenticated installed FLA Python sources")
        for name in names:
            fla_sources[name] = _sha(Path(package.locate_file(name)).read_bytes())
    return {"python": sys.version.split()[0], "versions": versions, "transformers_sources_sha256": sources,
            "fla_sources_sha256": fla_sources}


class _NativeTokenizer:
    """The authenticated native Rust tokenizer, without a torch/Hub import path."""
    def __init__(self, raw, config, evaluator):
        from tokenizers import Tokenizer
        self._native = Tokenizer.from_str(raw.decode("utf-8"))
        self._native.no_truncation()
        self._native.no_padding()
        self.evaluator = evaluator
        self.fix_mistral_regex = evaluator == "ministral"
        self.all_special_ids = sorted(item["id"] for item in _loads(raw)["added_tokens"] if item.get("special"))
        # This is the exact native Split pattern selected by fix_mistral_regex=True
        # in the pinned Transformers implementation; the official JSON already has it.
        if evaluator == "ministral":
            from tokenizers import Regex, pre_tokenizers
            pattern = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            self._native.pre_tokenizer[0] = pre_tokenizers.Split(Regex(pattern), behavior="isolated")
        eos = config["eos_token"]
        self.eos_token_id = self._native.token_to_id(eos if isinstance(eos, str) else eos["content"])
        self.vocab_size = self._native.get_vocab_size(with_added_tokens=True)

    def encode(self, text, add_special_tokens=False):
        if type(text) is not str or type(add_special_tokens) is not bool:
            raise ValueError("Invalid native tokenizer encode arguments")
        return self._native.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        if clean_up_tokenization_spaces:
            raise ValueError("Tokenizer cleanup is forbidden")
        return self._native.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def convert_ids_to_tokens(self, token_ids):
        if type(token_ids) is int:
            return self._native.id_to_token(token_ids)
        return [self._native.id_to_token(token_id) for token_id in token_ids]

    def convert_tokens_to_ids(self, pieces):
        if type(pieces) is str:
            return self._native.token_to_id(pieces)
        return [self._native.token_to_id(piece) for piece in pieces]


def _stops(evaluator, config, tokenizer_config, tokenizer_json, generation):
    pieces = {item["content"]: item["id"] for item in tokenizer_json["added_tokens"] if item.get("special")}
    eos = tokenizer_config["eos_token"]
    token = eos if type(eos) is str else eos["content"]
    if token not in pieces:
        raise ValueError("Native EOS is not an authenticated special piece")
    ids = {pieces[token]}
    configured = config["text_config"].get("eos_token_id")
    if configured is not None:
        ids.update(configured if type(configured) is list else [configured])
    if generation is not None:
        value = generation.get("eos_token_id")
        if value is None:
            raise ValueError("Official generation config has no EOS")
        ids.update(value if type(value) is list else [value])
    if sorted(ids) != PINS[evaluator]["stop_ids"] or not ids <= set(pieces.values()):
        raise ValueError("Official native stop proof changed")
    return sorted(ids), {"embedded_text_eos": configured, "tokenizer_eos_piece": token,
                         "tokenizer_eos_id": pieces[token], "generation_config_present": generation is not None,
                         "generation_eos": None if generation is None else generation["eos_token_id"],
                         "resolved_special_pieces": {piece: idx for piece, idx in pieces.items() if idx in ids}}


def _text_mapping(evaluator, index):
    mapping, excluded = {}, []
    for name in sorted(index["weight_map"]):
        if evaluator == "qwen":
            native = "model." + name[len("model.language_model."):] if name.startswith("model.language_model.") else name if name == "lm_head.weight" else None
            permitted = name.startswith(("model.visual.", "mtp."))
        else:
            native = name[len("language_model."):] if name.startswith("language_model.") else None
            permitted = name.startswith(("vision_tower.", "multi_modal_projector."))
        if native is not None:
            if native in mapping.values():
                raise ValueError("Duplicate converted native parameter")
            mapping[name] = native
        elif permitted:
            excluded.append(name)
        else:
            raise ValueError("Unaccounted serialized tensor: " + name)
    return mapping, excluded


def _native_shapes(evaluator, config):
    """Native parameter geometry, inferred without instantiating any runtime."""
    h, v, intermediate = (config[key] for key in ("hidden_size", "vocab_size", "intermediate_size"))
    heads, kv, dim = (config[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    shapes = {"model.embed_tokens.weight": [v, h], "lm_head.weight": [v, h], "model.norm.weight": [h]}
    for index in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{index}."
        for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            shapes[prefix + name] = [h]
        for name in ("gate_proj", "up_proj"):
            shapes[prefix + "mlp." + name + ".weight"] = [intermediate, h]
        shapes[prefix + "mlp.down_proj.weight"] = [h, intermediate]
        linear = evaluator == "qwen" and config["layer_types"][index] == "linear_attention"
        if linear:
            key_heads, value_heads = config["linear_num_key_heads"], config["linear_num_value_heads"]
            key_dim, value_dim = config["linear_key_head_dim"], config["linear_value_head_dim"]
            keys, values = key_heads * key_dim, value_heads * value_dim
            p = prefix + "linear_attn."
            shapes.update({p + "A_log": [value_heads], p + "dt_bias": [value_heads],
                           p + "conv1d.weight": [2 * keys + values, 1, config["linear_conv_kernel_dim"]],
                           p + "norm.weight": [value_dim], p + "out_proj.weight": [h, values],
                           p + "in_proj_qkv.weight": [2 * keys + values, h],
                           p + "in_proj_z.weight": [values, h],
                           p + "in_proj_a.weight": [value_heads, h], p + "in_proj_b.weight": [value_heads, h]})
        else:
            p = prefix + "self_attn."
            shapes.update({p + "q_proj.weight": [heads * dim * (2 if evaluator == "qwen" else 1), h],
                           p + "k_proj.weight": [kv * dim, h], p + "v_proj.weight": [kv * dim, h],
                           p + "o_proj.weight": [h, heads * dim]})
            if evaluator == "qwen":
                shapes[p + "q_norm.weight"] = [dim]
                shapes[p + "k_norm.weight"] = [dim]
    return shapes




def make_policy():
    """Deterministic tree/config/tokenizer/source inspection; never opens shards."""
    policy = {"schema": SCHEMA, "runtime": _runtime_facts(), "precision": PRECISION, "execution": EXECUTION, "models": {}}
    for evaluator, pin in PINS.items():
        _, tree = _tree(evaluator)
        names = sorted(METADATA_NAMES & tree.keys())
        files = {name: _metadata(evaluator, name, tree[name]) for name in names}
        config, index = (_loads(files[name]) for name in ("config.json", "model.safetensors.index.json"))
        tokenizer_config, tokenizer_json = (_loads(files[name]) for name in ("tokenizer_config.json", "tokenizer.json"))
        generation = _loads(files["generation_config.json"]) if "generation_config.json" in files else None
        if evaluator == "qwen" and generation is not None:
            raise ValueError("Qwen official pinned tree must have no generation_config")
        text_config = dict(config["text_config"])
        text_config["tie_word_embeddings"] = config["tie_word_embeddings"]
        if text_config["tie_word_embeddings"] is not False or config.get("quantization_config") is not None or text_config.get("quantization_config") is not None:
            raise ValueError("Pinned official unquantized untied model required")
        shards = sorted(set(index["weight_map"].values()))
        if len(shards) != 4 or any("/" in name or not name.endswith(".safetensors") for name in shards):
            raise ValueError("Only the four official indexed shards are permitted")
        for name in shards:
            _check_entry(name, tree[name])
        mapping, excluded = _text_mapping(evaluator, index)
        stops, stop_proof = _stops(evaluator, config, tokenizer_config, tokenizer_json, generation)
        tokenizer = _NativeTokenizer(files["tokenizer.json"], tokenizer_config, evaluator)
        shapes = _native_shapes(evaluator, text_config)
        if set(shapes) != set(mapping.values()):
            raise ValueError("Official index and config-derived native geometry disagree")
        if any(tokenizer.encode(letter, add_special_tokens=False) != [idx] for letter, idx in pin["label_ids"].items()):
            raise ValueError("Authenticated exact native A/B token IDs changed")
        cycle = tokenizer.encode(CALIBRATION_TEXT, add_special_tokens=False)
        if not cycle or any(token in tokenizer.all_special_ids or token in stops for token in cycle):
            raise ValueError("Calibration text must encode only ordinary native tokens")
        entry = {**pin, "vocab_size": text_config["vocab_size"], "max_position_embeddings": text_config["max_position_embeddings"],
                 "text_config": text_config, "config": config, "index": index, "text_mapping": mapping,
                 "excluded_tensors": excluded, "stop_proof": stop_proof,
                 "calibration_token_ids": cycle, "calibration_text": CALIBRATION_TEXT,
                 "tokenizer_vocab_size": tokenizer.vocab_size, "tokenizer_class": tokenizer_config["tokenizer_class"],
                 "tokenizer_backend": "tokenizers.Tokenizer", "fix_mistral_regex": evaluator == "ministral",
                 "metadata": {name: {"sha256": _sha(raw), **tree[name]} for name, raw in files.items()},
                 "native_shapes": shapes, "parameter_elements": sum(math.prod(shape) for shape in shapes.values()),
                 "shards": {name: tree[name] for name in shards}}
        policy["models"][evaluator] = entry
    return policy


def _entry(evaluator, policy):
    if evaluator not in PINS or policy.get("schema") != SCHEMA:
        raise ValueError("Unknown evaluator/runtime policy")
    entry = policy["models"][evaluator]
    if any(not _same(entry.get(key), value) for key, value in PINS[evaluator].items()):
        raise ValueError("Pinned model policy changed")
    if not _same(policy.get("precision"), PRECISION) or not _same(policy.get("execution"), EXECUTION):
        raise ValueError("Native numerical policy changed")
    if policy.get("runtime", {}).get("versions") != VERSIONS or policy.get("runtime", {}).get("python") != "3.13.13":
        raise ValueError("Pinned runtime package identity changed")
    return entry


def bundle_metadata(policy):
    """Return authenticated metadata bytes for a sealed, cache-independent stage."""
    result = {}
    for evaluator in PINS:
        entry = _entry(evaluator, policy)
        raw, tree = _tree(evaluator)
        result[f"model-metadata/{evaluator}/official-tree.json"] = raw
        for name, expected in entry["metadata"].items():
            if not _same({key: value for key, value in expected.items() if key != "sha256"}, tree[name]):
                raise ValueError("Policy official tree member changed")
            result[f"model-metadata/{evaluator}/{name}"] = _metadata(evaluator, name, tree[name], expected["sha256"])
    return result


def tokenizer_for(evaluator, policy):
    """Verified native tokenizer; no weights, torch, GPU, downloads or rendering."""
    entry = _entry(evaluator, policy)
    if importlib.metadata.version("tokenizers") != policy["runtime"]["versions"]["tokenizers"]:
        raise ValueError("Pinned native tokenizer version changed")
    _, tree = _tree(evaluator)
    files = {name: _metadata(evaluator, name, tree[name], info["sha256"]) for name, info in entry["metadata"].items()}
    tokenizer = _NativeTokenizer(files["tokenizer.json"], _loads(files["tokenizer_config.json"]), evaluator)
    if (tokenizer.vocab_size != entry["tokenizer_vocab_size"] or tokenizer.eos_token_id not in entry["stop_ids"]
            or any(tokenizer.encode(letter, add_special_tokens=False) != [idx] for letter, idx in entry["label_ids"].items())
            or tokenizer.encode(CALIBRATION_TEXT, add_special_tokens=False) != entry["calibration_token_ids"]):
        raise ValueError("Native tokenizer identity changed")
    return tokenizer


def _fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _HeldShard:
    def __init__(self, path, root, expected):
        # Only links resolving inside the selected exact HF cache are allowed.
        self.path = path
        self.resolved = path.resolve(strict=True)
        if not self.resolved.is_relative_to(root):
            raise ValueError("Checkpoint link escapes approved cache")
        self.fd = os.open(self.resolved, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            self.initial = _fingerprint(os.fstat(self.fd))
            info = os.fstat(self.fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != expected["size"]:
                raise ValueError("Shard must be a unique regular file of the official size")
            self.assert_unchanged()
            digest = hashlib.sha256()
            buffer = bytearray(4 * 2**20)
            view = memoryview(buffer)
            offset = 0
            while count := os.preadv(self.fd, (view,), offset):
                digest.update(view[:count])
                offset += count
            self.assert_unchanged()
            self.sha256 = digest.hexdigest()
            if offset != expected["size"] or self.sha256 != expected["lfs_sha256"]:
                raise ValueError("Official complete raw shard LFS SHA256 mismatch: " + path.name)
        except BaseException:
            os.close(self.fd)
            raise

    def assert_unchanged(self):
        if (self.path.resolve(strict=True) != self.resolved
                or _fingerprint(os.fstat(self.fd)) != self.initial
                or _fingerprint(self.resolved.stat(follow_symlinks=False)) != self.initial):
            raise ValueError("Verified checkpoint inode/path changed during session")

    def receipt(self):
        return {"sha256": self.sha256, "bytes_verified": self.initial[4],
                "descriptor_stat": list(self.initial), "held_descriptor": True}


def _headers(paths, entry):
    inventory = {}
    widths = {"BF16": 2, "F32": 4}
    for shard, path in paths.items():
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError("Truncated native shard")
            length = struct.unpack("<Q", prefix)[0]
            if not 2 <= length <= min(16 * 2**20, size - 8):
                raise ValueError("Unbounded safetensors header")
            header = _loads(handle.read(length))
        header.pop("__metadata__", None)
        expected = {name for name, source in entry["index"]["weight_map"].items() if source == shard}
        if set(header) != expected:
            raise ValueError("Shard header/index tensor inventory mismatch")
        offsets = []
        for name, info in header.items():
            if (set(info) != {"dtype", "shape", "data_offsets"} or info["dtype"] not in widths
                    or type(info["shape"]) is not list or not info["shape"]
                    or any(type(dim) is not int or dim <= 0 for dim in info["shape"])):
                raise ValueError("Not an original-precision native checkpoint tensor")
            pair = info["data_offsets"]
            if (type(pair) is not list or len(pair) != 2 or any(type(x) is not int or x < 0 for x in pair)
                    or pair[1] - pair[0] != math.prod(info["shape"]) * widths[info["dtype"]]):
                raise ValueError("Invalid native tensor offsets")
            offsets.append(pair)
            inventory[name] = info
        position = 0
        for start, end in sorted(offsets):
            if start != position:
                raise ValueError("Overlapping/gapped native tensor data")
            position = end
        if position != size - 8 - length:
            raise ValueError("Unaccounted native tensor payload")
    if sum(math.prod(info["shape"]) * widths[info["dtype"]] for info in inventory.values()) != entry["index"]["metadata"]["total_size"]:
        raise ValueError("Native index total byte count changed")
    return inventory


def _classes(evaluator):
    if evaluator == "qwen":
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM, Qwen3_5TextModel
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
        return Qwen3_5TextConfig, Qwen3_5ForCausalLM, Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding
    if evaluator == "ministral":
        from transformers import Ministral3Config, Ministral3ForCausalLM, Ministral3Model
        from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding
        return Ministral3Config, Ministral3ForCausalLM, Ministral3Model, Ministral3RotaryEmbedding
    raise ValueError("Unknown native family")


def _load_native(evaluator, entry, paths, *, device):
    """Sequential subset conversion; all source bytes must already be verified."""
    import torch
    from safetensors import safe_open
    from transformers.initialization import no_init_weights
    config_class, model_class, _, rotary_class = _classes(evaluator)
    inventory = _headers(paths, entry)
    mapping = entry["text_mapping"]
    count = sum(math.prod(inventory[name]["shape"]) for name in mapping)
    if device.type == "cpu" and count > TINY_PARAMETER_LIMIT:
        raise ValueError("CPU loader accepts only tiny synthetic geometry")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Unsupported native device")
    config = config_class(**entry["text_config"])
    config._attn_implementation = "sdpa"
    config.use_cache = True
    with no_init_weights(), torch.device("meta"):
        model = model_class(config)
    expected = {native: tuple(inventory[source]["shape"]) for source, native in mapping.items()}
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if set(parameters) != set(expected) or set(model.state_dict()) != set(expected):
        raise ValueError("Official native class and serialized text inventory disagree")
    if any(tuple(parameters[name].shape) != shape or not parameters[name].is_meta for name, shape in expected.items()):
        raise ValueError("Native text shape/meta allocation mismatch")
    del parameters
    loaded = set()
    for shard in sorted(paths):
        with safe_open(str(paths[shard]), framework="pt", device="cpu") as handle:
            for source in handle.keys():
                if source not in mapping:
                    continue
                native = mapping[source]
                tensor = handle.get_tensor(source)
                expected_dtype = torch.bfloat16 if inventory[source]["dtype"] == "BF16" else torch.float32
                if tensor.dtype != expected_dtype or tuple(tensor.shape) != expected[native]:
                    raise ValueError("Tensor differs from authenticated native header")
                dtype = torch.float32 if native == "lm_head.weight" else tensor.dtype
                parent, _, leaf = native.rpartition(".")
                model.get_submodule(parent).register_parameter(leaf, torch.nn.Parameter(tensor.to(device=device, dtype=dtype, copy=True), requires_grad=False))
                loaded.add(native)
                del tensor
    if loaded != set(expected):
        raise ValueError("Native text parameters were not completely loaded")
    with torch.device("cpu"):
        model.model.rotary_emb = rotary_class(config)
    model.model.rotary_emb.to(device=device)
    model.eval().requires_grad_(False)
    _inspect_model(evaluator, model, entry, inventory=inventory)
    return model, inventory


def _inspect_model(evaluator, model, entry, *, inventory=None):
    """Measure actual objects; an independently supplied JSON identity is ignored."""
    import torch
    _, model_class, backbone_class, rotary_class = _classes(evaluator)
    if type(model) is not model_class or type(model.model) is not backbone_class or type(model.model.rotary_emb) is not rotary_class:
        raise ValueError("Only exact official native classes are allowed")
    if (model.config._attn_implementation != "sdpa" or model.config.use_cache is not True
            or model.config.tie_word_embeddings is not entry["text_config"]["tie_word_embeddings"]
            or any(module.training for module in model.modules())
            or getattr(model, "_use_kernels", False)):
        raise ValueError("Native attention/cache/head/inference policy changed")
    if (type(model.lm_head) is not torch.nn.Linear or model.lm_head.bias is not None
            or model.lm_head.weight.dtype != torch.float32
            or tuple(model.lm_head.weight.shape) != (entry["vocab_size"], model.config.hidden_size)):
        raise ValueError("Native full-vocabulary IEEE FP32 head required")
    tied = model.lm_head.weight.untyped_storage().data_ptr() == model.model.embed_tokens.weight.untyped_storage().data_ptr()
    if tied != entry["text_config"]["tie_word_embeddings"]:
        raise ValueError("Actual tied/untied output head disagrees with native checkpoint")
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if set(parameters) != set(entry["text_mapping"].values()):
        raise ValueError("Actual native parameter inventory changed")
    dtypes = {}
    devices = set()
    serialized_by_native = {native: source for source, native in entry["text_mapping"].items()}
    for name, tensor in parameters.items():
        if tensor.is_meta or tensor.requires_grad or tensor.dtype not in {torch.bfloat16, torch.float32}:
            raise ValueError("Unloaded, quantized, wrong-dtype or trainable native tensor")
        if list(tensor.shape) != entry["native_shapes"][name]:
            raise ValueError("Actual native parameter shape differs from authenticated configuration")
        if inventory is not None:
            source = serialized_by_native[name]
            expected_dtype = torch.float32 if name == "lm_head.weight" or inventory[source]["dtype"] == "F32" else torch.bfloat16
            if tensor.dtype != expected_dtype or list(tensor.shape) != inventory[source]["shape"]:
                raise ValueError("Original checkpoint precision/shape was not preserved")
        devices.add(str(tensor.device))
        key = str(tensor.dtype).removeprefix("torch.")
        dtypes[key] = dtypes.get(key, 0) + tensor.numel()
    if len(devices) != 1:
        raise ValueError("Native tensors span unexpected devices")
    buffers = dict(model.named_buffers())
    if set(buffers) != {"model.rotary_emb.inv_freq", "model.rotary_emb.original_inv_freq"}:
        raise ValueError("Unexpected native persistent/recurrent model buffers")
    for tensor in buffers.values():
        if tensor.is_meta or tensor.dtype != torch.float32 or str(tensor.device) not in devices or not bool(torch.isfinite(tensor).all()):
            raise ValueError("Native rotary state must be finite original FP32")
    return {"model_class": entry["model_class"], "backbone_class": entry["backbone_class"],
            "parameter_tensors": len(parameters), "parameter_elements": sum(t.numel() for t in parameters.values()),
            "parameter_bytes": sum(t.numel() * t.element_size() for t in parameters.values()),
            "parameter_elements_by_dtype": dtypes, "device": next(iter(devices)),
            "head_shape": list(model.lm_head.weight.shape), "head_dtype": "float32", "head_tied": tied,
            "rotary_class": type(model.model.rotary_emb).__name__, "rotary_dtype": "float32",
            "all_parameters_loaded": True, "no_meta_tensors": True,
            "text_mapping_sha256": _sha(_canonical(entry["text_mapping"])),
            "excluded_tensor_count": len(entry["excluded_tensors"])}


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
            or torch.backends.cuda.matmul.fp32_precision != "ieee" or torch.backends.cudnn.fp32_precision != "ieee"
            or torch.backends.mkldnn.matmul.fp32_precision != "ieee"
            or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            or torch.backends.cuda.matmul.allow_fp16_accumulation):
        raise ValueError("IEEE FP32/reduced-precision state changed")


def normalize_gpu_uuid(value):
    """Normalize torch/nvidia-smi's optional prefix without accepting other IDs."""
    if type(value) is not str:
        raise ValueError("GPU UUID must be a string")
    normalized = value.lower()
    if normalized.startswith("gpu-"):
        normalized = normalized[4:]
    if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", normalized) is None:
        raise ValueError("Invalid actual GPU UUID")
    return normalized


def _kernel_policy(runtime):
    return {"strategy": "official-fla-native-convolution-v1",
            "functions": {key: names[1] for key, names in QWEN_FUNCTIONS.items()},
            "used_packages": {name: runtime["versions"][name] for name in
                              ("torch", "transformers", "flash-linear-attention", "fla-core", "triton")},
            "hub_kernels": False,
            "source_sha256": runtime["transformers_sources_sha256"]["models/qwen3_5/modeling_qwen3_5.py"]}


def _implementation(function):
    """Inspect the official wrapper's selected original-package callable."""
    seen = set()
    while callable(function) and id(function) not in seen:
        seen.add(id(function))
        if inspect.isfunction(function):
            selected = inspect.getclosurevars(function).nonlocals.get("implementation")
            if selected is not None:
                return selected
        wrapped = getattr(function, "__wrapped__", None)
        if wrapped is None:
            return function
        function = wrapped
    raise ValueError("Invalid native kernel dispatch wrapper")


def _inspect_qwen_kernels(*, synthetic):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    from transformers.integrations import hub_kernels
    if not synthetic and hub_kernels._kernels_enabled:
        raise ValueError("Hub kernel replacement must be explicitly disabled")
    handles = {}
    for key, (attribute, expected) in QWEN_FUNCTIONS.items():
        wrapper = getattr(native, attribute)
        selected = _implementation(wrapper)
        name = f"{selected.__module__}.{selected.__name__}"
        if synthetic:
            expected = f"{native.__name__}.{attribute}"
        if name != expected:
            raise ValueError(f"Native Qwen {key} implementation changed: {name}")
        body = inspect.unwrap(selected)
        if not inspect.isfunction(body) or not inspect.isfunction(wrapper):
            raise ValueError("Uninspectable native Qwen callable")
        handles[key] = (wrapper, selected, body)
    return handles

def _validate_qwen_cache_layer(layer, config, *, device, dtype):
    import torch
    conv = layer.conv_states
    recurrent = layer.recurrent_states
    if (type(conv) is not dict or type(recurrent) is not dict or set(conv) != {0} or set(recurrent) != {0}
            or any(value is None for value in conv.values()) or any(value is None for value in recurrent.values())
            or layer.is_conv_states_initialized.get(0) is not True
            or layer.is_recurrent_states_initialized.get(0) is not True
            or layer.has_previous_state.get(0) is not True or layer.record_past):
        raise ValueError("Native Qwen hybrid recurrent/conv state is missing or uninitialized")
    channels = 2 * config.linear_num_key_heads * config.linear_key_head_dim + config.linear_num_value_heads * config.linear_value_head_dim
    expected = (
        (conv[0], (1, channels, config.linear_conv_kernel_dim), dtype),
        (recurrent[0], (1, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim), torch.float32),
    )
    for value, shape, expected_dtype in expected:
        if (not isinstance(value, torch.Tensor) or value.is_meta or tuple(value.shape) != shape
                or value.device != device or value.dtype != expected_dtype):
            raise ValueError("Native Qwen hybrid cached state shape/device/precision changed")





class _NativeState:
    def __init__(self, backend, prompt_ids):
        self.backend = backend
        self.cache = None
        self.length = 0
        self.closed = False
        self._logprobs = None
        self.metrics = {"forwards": 0, "prefill_tokens": len(prompt_ids), "cached_tokens": 0,
                        "max_abs_head_oracle_error": 0.0, "max_abs_logprob_oracle_error": 0.0}
        try:
            self._step(prompt_ids)
        except BaseException:
            self.close()
            raise

    def _step(self, ids):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from transformers.cache_utils import DynamicCache
        if self.closed or self.backend.closed:
            raise ValueError("Closed native generation state")
        entry = self.backend.entry
        if not ids or any(type(token) is not int or not 0 <= token < entry["vocab_size"] for token in ids):
            raise ValueError("Invalid native input token IDs")
        if self.length + len(ids) > entry["max_position_embeddings"]:
            raise ValueError("Native context capacity exceeded")
        self.backend.assert_verified()
        _check_ieee()
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.backend.device)
        captured = []
        def head_input(module, args):
            hidden = args[0]
            if tuple(hidden.shape) != (1, 1, self.backend.model.config.hidden_size):
                raise ValueError("Only the final hidden row may enter the output head")
            row = hidden.float()
            captured.append(row)
            return (row,)
        hook = self.backend.model.lm_head.register_forward_pre_hook(head_input)
        try:
            attention = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if self.backend.device.type == "cuda" else nullcontext()
            with torch.inference_mode(), torch.autocast(device_type=self.backend.device.type, enabled=False), attention, self.backend.observe_kernels(cached=self.cache is not None):
                output = self.backend.model(input_ids=input_ids, past_key_values=self.cache, use_cache=True,
                                            output_hidden_states=False, output_attentions=False, logits_to_keep=1)
                if (type(output.past_key_values) is not DynamicCache or len(captured) != 1
                        or tuple(output.logits.shape) != (1, 1, entry["vocab_size"])
                        or output.logits.dtype != torch.float32):
                    raise ValueError("Native cached forward/full-vocabulary FP32 accounting failed")
                logits = output.logits[0, 0]
                logprobs = torch.log_softmax(logits, dim=-1)
                # Same actual forward/row, never a second backbone or study rescore.
                reference = (captured[0][:, 0, :] @ self.backend.model.lm_head.weight.T)[0]
                reference_lp = reference - torch.logsumexp(reference, dim=-1)
                error = float((reference - logits).abs().max())
                lp_error = float((reference_lp - logprobs).abs().max())
                if (not bool(torch.isfinite(logprobs).all()) or not math.isfinite(error)
                        or not math.isfinite(lp_error) or max(error, lp_error) > 1e-5):
                    raise ValueError("Native same-forward IEEE full-vocabulary head oracle failed")
                self.metrics["max_abs_head_oracle_error"] = max(self.metrics["max_abs_head_oracle_error"], error)
                self.metrics["max_abs_logprob_oracle_error"] = max(self.metrics["max_abs_logprob_oracle_error"], lp_error)
                self.cache = output.past_key_values
                self.length += len(ids)
                if self.cache.get_seq_length() != self.length:
                    raise ValueError("Native KV/hybrid cache sequence accounting failed")
                if self.backend.evaluator == "qwen":
                    for index, kind in enumerate(self.backend.model.config.layer_types):
                        if kind == "linear_attention":
                            layer = self.cache.layers[index]
                            _validate_qwen_cache_layer(layer, self.backend.model.config, device=self.backend.device,
                                                       dtype=self.backend.model.model.embed_tokens.weight.dtype)
                self._logprobs = logprobs.cpu().numpy()
                self._logprobs.flags.writeable = False
                self.metrics["forwards"] += 1
                if self.metrics["forwards"] > 1:
                    self.metrics["cached_tokens"] += len(ids)
        finally:
            hook.remove()

    def logprobs(self):
        if self.closed:
            raise ValueError("Closed native generation state")
        return self._logprobs

    def advance(self, token_id):
        self._step([token_id])

    def close(self):
        if not self.closed:
            self.closed = True
            self.cache = None
            self._logprobs = None
            if self.backend.active is self:
                self.backend.active = None


class _NativeBackend:
    def __init__(self, evaluator, model, entry, *, held=(), runtime=None, synthetic=False):
        import torch
        self.evaluator, self.model, self.entry = evaluator, model, entry
        self.held = tuple(held)
        self.device = next(model.parameters()).device
        self.closed, self.active = False, None
        self.loading = _inspect_model(evaluator, model, entry)
        if synthetic:
            if self.device.type != "cpu" or self.loading["parameter_elements"] > TINY_PARAMETER_LIMIT:
                raise ValueError("Synthetic backend must have tiny CPU geometry")
        elif self.device.type != "cuda" or len(self.held) != 4 or runtime is None:
            raise ValueError("Live backend requires internally verified held shards and runtime, not supplied JSON identity")
        self.synthetic = synthetic
        self.kernel_calls = {key: 0 for key in QWEN_FUNCTIONS}
        self.kernel_handles = _inspect_qwen_kernels(synthetic=synthetic) if evaluator == "qwen" else None
        self._identity = None
        if not synthetic:
            props = torch.cuda.get_device_properties(self.device)
            self._identity = {"schema": SCHEMA + "-identity", "evaluator": evaluator,
                              "policy_sha256": None, "runtime": runtime, "hf_id": entry["hf_id"], "revision": entry["revision"],
                              "tree_sha256": entry["tree_sha256"], "config_sha256": entry["metadata"]["config.json"]["sha256"],
                              "tokenizer_sha256": entry["metadata"]["tokenizer.json"]["sha256"],
                              "stop_ids": entry["stop_ids"], "vocab_size": entry["vocab_size"],
                              "max_position_embeddings": entry["max_position_embeddings"],
                              "precision": PRECISION, "execution": EXECUTION,
                              "qwen_kernels": ({**_kernel_policy(runtime), "observed_calls": self.kernel_calls}
                                               if evaluator == "qwen" else None),
                              "device": {"name": props.name, "uuid": str(props.uuid), "capability": [props.major, props.minor],
                                         "total_memory_bytes": props.total_memory, "visible_devices": torch.cuda.device_count()},
                              "loading": self.loading, "shards": {name: item.receipt() for name, item in zip(sorted(entry["shards"]), self.held)},
                              "evidence": "loader-observed; externally authenticated receipt required; JSON is not independent attestation"}

    @property
    def identity(self):
        if self.synthetic:
            raise ValueError("Synthetic CPU models cannot attest production identity")
        return _loads(_canonical(self._identity))

    def assert_verified(self):
        if self.closed:
            raise ValueError("Closed native backend")
        for held in self.held:
            held.assert_unchanged()
        if self.kernel_handles is not None:
            actual = _inspect_qwen_kernels(synthetic=self.synthetic)
            if any(any(left is not right for left, right in zip(actual[key], expected))
                   for key, expected in self.kernel_handles.items()):
                raise ValueError("Native Qwen selected kernel callable changed during session")

    @contextmanager
    def observe_kernels(self, *, cached):
        if self.kernel_handles is None:
            yield
            return
        expected_keys = {"recurrent", "conv_decode"} if cached else {"chunk", "conv_prefill"}
        if all(self.kernel_calls[key] for key in expected_keys):
            yield
            return
        # Observe the first actual prefill/decode, not an independently supplied
        # name or an extra model forward. Live callables are never monkeypatched.
        previous = sys.getprofile()
        if previous is not None:
            raise ValueError("Unexpected active profiler prevents native kernel observation")
        codes = {item[2].__code__: key for key, item in self.kernel_handles.items()}
        if len(codes) != len(QWEN_FUNCTIONS):
            raise ValueError("Ambiguous native Qwen kernel observation")
        observed = {key: 0 for key in QWEN_FUNCTIONS}
        def profile(frame, event, arg):
            if event == "call" and frame.f_code in codes:
                observed[codes[frame.f_code]] += 1
        sys.setprofile(profile)
        try:
            yield
        finally:
            sys.setprofile(previous)
        layers = self.model.config.layer_types.count("linear_attention")
        if any(count != (layers if key in expected_keys else 0) for key, count in observed.items()):
            raise ValueError("Actual native Qwen prefill/decode kernel path differs from frozen policy")
        for key, count in observed.items():
            self.kernel_calls[key] += count

    def begin(self, prompt_ids):
        if self.active is not None:
            raise ValueError("Only one generation cache may exist in this native session")
        if len(prompt_ids) + 128 > self.entry["max_position_embeddings"]:
            raise ValueError("Full prompt plus all 128 output positions must fit")
        self.active = _NativeState(self, list(prompt_ids))
        return self.active

    def memory_stats(self):
        import torch
        if self.synthetic:
            raise ValueError("Synthetic CPU backend cannot report CUDA feasibility")
        torch.cuda.synchronize(self.device)
        return {"allocated_bytes": torch.cuda.memory_allocated(self.device),
                "reserved_bytes": torch.cuda.memory_reserved(self.device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)}

    def close(self):
        if self.active is not None:
            self.active.close()
        self.closed = True
        self.model = None


def validate_identity(evaluator, policy, identity):
    """Pure JSON gate, not a claim that a caller-provided object proves execution."""
    entry = _entry(evaluator, policy)
    if type(identity) is not dict:
        raise ValueError("Missing native runtime identity")
    expected = {"schema": SCHEMA + "-identity", "evaluator": evaluator, "policy_sha256": _sha(_canonical(policy)),
                "runtime": policy["runtime"], "hf_id": entry["hf_id"], "revision": entry["revision"],
                "tree_sha256": entry["tree_sha256"], "config_sha256": entry["metadata"]["config.json"]["sha256"],
                "tokenizer_sha256": entry["metadata"]["tokenizer.json"]["sha256"], "stop_ids": entry["stop_ids"],
                "vocab_size": entry["vocab_size"], "max_position_embeddings": entry["max_position_embeddings"],
                "precision": PRECISION, "execution": EXECUTION,
                "evidence": "loader-observed; externally authenticated receipt required; JSON is not independent attestation"}
    if set(identity) != set(expected) | {"device", "loading", "shards", "qwen_kernels"} or any(not _same(identity.get(key), value) for key, value in expected.items()):
        raise ValueError("Returned runtime/weights/tokenizer/stop/numerical identity mismatch")
    kernels = identity["qwen_kernels"]
    if evaluator == "qwen":
        expected_kernels = _kernel_policy(policy["runtime"])
        if (type(kernels) is not dict or set(kernels) != set(expected_kernels) | {"observed_calls"}
                or any(not _same(kernels.get(key), value) for key, value in expected_kernels.items())):
            raise ValueError("Returned native Qwen FLA/convolution regime differs from frozen policy")
        calls = kernels["observed_calls"]
        if type(calls) is not dict or set(calls) != set(QWEN_FUNCTIONS) or any(type(value) is not int or value < 0 for value in calls.values()):
            raise ValueError("Invalid observed native Qwen kernel calls")
    elif kernels is not None:
        raise ValueError("Foreign Qwen kernel evidence on Ministral")
    device = identity["device"]
    if (type(device) is not dict or set(device) != {"name", "uuid", "capability", "total_memory_bytes", "visible_devices"}
            or type(device["name"]) is not str or not device["name"] or device["visible_devices"] != 1
            or type(device["total_memory_bytes"]) is not int or device["total_memory_bytes"] <= 0
            or type(device["capability"]) is not list or len(device["capability"]) != 2
            or any(type(x) is not int or x < 0 for x in device["capability"]) or device["capability"][0] < 8):
        raise ValueError("Invalid actual native CUDA identity")
    normalize_gpu_uuid(device["uuid"])
    loading = identity["loading"]
    required = {"model_class", "backbone_class", "parameter_tensors", "parameter_elements", "parameter_bytes",
                "parameter_elements_by_dtype", "device", "head_shape", "head_dtype", "head_tied", "rotary_class",
                "rotary_dtype", "all_parameters_loaded", "no_meta_tensors", "text_mapping_sha256", "excluded_tensor_count"}
    if type(loading) is not dict or set(loading) != required:
        raise ValueError("Invalid native loading evidence")
    exact = {"model_class": entry["model_class"], "backbone_class": entry["backbone_class"],
             "parameter_tensors": len(entry["text_mapping"]), "device": "cuda:0",
             "head_shape": [entry["vocab_size"], entry["text_config"]["hidden_size"]], "head_dtype": "float32",
             "head_tied": entry["text_config"]["tie_word_embeddings"],
             "rotary_class": "Qwen3_5TextRotaryEmbedding" if evaluator == "qwen" else "Ministral3RotaryEmbedding",
             "rotary_dtype": "float32", "all_parameters_loaded": True, "no_meta_tensors": True,
             "text_mapping_sha256": _sha(_canonical(entry["text_mapping"])), "excluded_tensor_count": len(entry["excluded_tensors"])}
    if any(not _same(loading.get(key), value) for key, value in exact.items()):
        raise ValueError("Native class/head/parameter-loading evidence mismatch")
    if loading["parameter_elements"] != entry["parameter_elements"]:
        raise ValueError("Measured native parameter count differs from authenticated configuration")
    dtypes = loading["parameter_elements_by_dtype"]
    if (type(dtypes) is not dict or not dtypes or set(dtypes) - {"bfloat16", "float32"}
            or any(type(value) is not int or value <= 0 for value in dtypes.values())
            or type(loading["parameter_elements"]) is not int or loading["parameter_elements"] != sum(dtypes.values())
            or type(loading["parameter_bytes"]) is not int
            or loading["parameter_bytes"] != 2 * dtypes.get("bfloat16", 0) + 4 * dtypes.get("float32", 0)
            or dtypes.get("float32", 0) < math.prod(loading["head_shape"])):
        raise ValueError("Native parameter capacity/precision counts disagree")
    if type(identity["shards"]) is not dict or set(identity["shards"]) != set(entry["shards"]):
        raise ValueError("Wrong authenticated official shard inventory")
    inodes = set()
    for name, expected_shard in entry["shards"].items():
        got = identity["shards"][name]
        if (type(got) is not dict or set(got) != {"sha256", "bytes_verified", "descriptor_stat", "held_descriptor"}
                or got["sha256"] != expected_shard["lfs_sha256"] or got["bytes_verified"] != expected_shard["size"]
                or got["held_descriptor"] is not True or type(got["descriptor_stat"]) is not list
                or len(got["descriptor_stat"]) != 7 or any(type(x) is not int or x < 0 for x in got["descriptor_stat"])):
            raise ValueError("Missing actual complete official LFS byte authentication")
        info = got["descriptor_stat"]
        if not stat.S_ISREG(info[2]) or info[3] != 1 or info[4] != expected_shard["size"] or tuple(info[:2]) in inodes:
            raise ValueError("Aliased/nonregular/incorrect-size verified shard")
        inodes.add(tuple(info[:2]))


@contextmanager
def model_session(evaluator, policy):
    """Authorized host only. Never downloads; hashes all shards before consumption."""
    entry = _entry(evaluator, policy)
    actual_runtime = _runtime_facts()
    if not _same(actual_runtime, policy["runtime"]):
        raise ValueError("Installed pinned numerical sources/runtime changed")
    tokenizer_for(evaluator, policy)
    # Set offline flags before the first model-runtime import. No from_pretrained.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability()[0] < 8):
        raise ValueError("One native BF16 CUDA device is required; no CPU/model fallback")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    _set_ieee()
    if evaluator == "qwen":
        _inspect_qwen_kernels(synthetic=False)
    held, backend = [], None
    try:
        root = _cache()
        snapshot = _snapshot(entry)
        for name in sorted(entry["shards"]):
            held.append(_HeldShard(snapshot / name, root, entry["shards"][name]))
        if len({item.initial[:2] for item in held}) != len(held):
            raise ValueError("Aliased official shard inodes")
        paths = {name: Path(f"/proc/self/fd/{item.fd}") for name, item in zip(sorted(entry["shards"]), held)}
        model, inventory = _load_native(evaluator, entry, paths, device=device)
        backend = _NativeBackend(evaluator, model, entry, held=held, runtime=actual_runtime)
        del model, inventory
        backend._identity["policy_sha256"] = _sha(_canonical(policy))
        validate_identity(evaluator, policy, backend.identity)
        yield backend
        backend.assert_verified()
    finally:
        if backend is not None:
            backend.close()
        try:
            for item in held:
                item.assert_unchanged()
        finally:
            for item in held:
                os.close(item.fd)
        torch.cuda.empty_cache()
