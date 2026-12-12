#!/usr/bin/env python3
"""Authenticated offline checks, explicit one-shot measurement, and CPU export replay.

No entrypoint authorizes a host launch or primary analysis. A receipt is published
only after every frozen diagnostic and scientific cell has been measured once.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from types import ModuleType, SimpleNamespace
import uuid

sys.dont_write_bytecode = True
_STAGE = Path(os.path.abspath(__file__)).parent
_BASE = _STAGE.parent
RUN_ID = "letter-counterbalance-v1"
SCHEMA = "letter-counterbalance-v1-checkpoint"
ARMS = ("native_full_ba", "neutral_full_ba", "native_matched_ba", "neutral_matched_ba")
HISTORICAL_ARMS = ("native_full", "neutral_full", "native_matched", "neutral_matched")
LABEL_LAYOUT = "BA"
SUPERVISOR_TOKEN = "EXP02_LETTER_SUPERVISOR_TOKEN"
ORDERS = ("cur_first", "alt_first")
EXPORT_FILES = frozenset({"start.json", "identity.json", "diagnostics.json", "attempts.jsonl",
                          "scores.jsonl", "thermal.jsonl", "result.json", "receipt.json"})
HASHED_FILES = EXPORT_FILES - {"receipt.json"}
FAILURE_EXPORT_FILES = EXPORT_FILES | {"failure.json"}
POLICY = "2-original-synthetic;2-swapped-synthetic;16-historical-raw-letter-bridges;16-ba-extrema;2-ba-order-repeats;1008-fresh-ba-study;no-retry-no-resume-no-analysis"
N_DIAGNOSTICS = 38
DIAGNOSTIC_GROUPS = ("bridge_sanity", "swapped_sanity", "historical_bridges", "extrema", "repeats")
DEPENDENCIES = {"torch": "2.11.0+cu128", "transformers": "5.20.2", "flash-linear-attention": "0.5.2"}
GPU = {"name": "NVIDIA A100 80GB PCIe", "driver": "570.195.03", "memory_mib": 81920}
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
KERNEL = {"linear_attention": "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule",
          "fast_linear_attention": True, "causal_conv1d": False,
          "causal_convolution": "transformers.models.qwen3_5.modeling_qwen3_5.causal_conv1d_fn"}
HEAD = {"head_source_dtype": "torch.bfloat16", "head_was_tied": False,
        "head_weight_gib": 3.7890625, "head_storage_increase_gib": 1.89453125}
TOLERANCE = 1e-5
MODEL_FILES_SHA256 = {
    "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
    "model.safetensors.index.json": "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5",
    "model.safetensors-00001-of-00004.safetensors": "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e",
    "model.safetensors-00002-of-00004.safetensors": "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330",
    "model.safetensors-00003-of-00004.safetensors": "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec",
    "model.safetensors-00004-of-00004.safetensors": "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6",
}


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink paths are not accepted")
    return path


def _bytes(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("Expected a regular artifact")
        return handle.read()


def _sha(path):
    digest = hashlib.sha256()
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("Expected a regular artifact")
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _loads(raw):
    def pairs(items):
        result = {}
        for name, value in items:
            if name in result:
                raise ValueError("Duplicate JSON key")
            result[name] = value
        return result

    def constant(value):
        raise ValueError("Nonfinite JSON value")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _read(path):
    return _loads(_bytes(path))


def _rows(path):
    raw = _bytes(path)
    if not raw or not raw.endswith(b"\n") or any(not line for line in raw.splitlines()):
        raise ValueError("Expected complete nonempty JSONL with a final newline")
    return [_loads(line) for line in raw.splitlines()]


def _pin(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("A controller-held lowercase stage SHA256 is required")
    return value


def _load_module(name, path):
    path = _safe(path)
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(os.path.abspath(existing.__file__)) != path:
            raise ValueError("Trusted import was shadowed")
        return existing
    raw = _bytes(path)
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _authenticate(root, pin, *, cpu=False):
    """The only pre-auth imports above are Python standard-library modules."""
    root = _safe(root)
    stage = root / RUN_ID
    raw = _bytes(stage / "freeze.json")
    if hashlib.sha256(raw).hexdigest() != _pin(pin):
        raise ValueError("Stage freeze differs from the external controller pin")
    freeze = _loads(raw)
    for name in ("checkpoint.py", "release.py"):
        expected = freeze["files"][f"{RUN_ID}/{name}"]["sha256"]
        if _sha(stage / name) != _pin(expected):
            raise ValueError("Executable source differs from authenticated freeze")
    if _safe(__file__) != stage / "checkpoint.py":
        raise ValueError("Use the trusted installed checkpoint executable")
    release = _load_module("_letter_counterbalance_release", stage / "release.py")
    if cpu:
        release.install_cpu_guard()
    return release.load_freeze(root, pin)


def _helpers(root, freeze):
    """Reuse numerical measurement and receipt validators, never old outcomes."""
    source_paths = {"checkpoint_d": "feasibility-v4/checkpoint_d.py",
                    "checkpoint_ab": "feasibility-v4/checkpoint_ab.py",
                    "checkpoint_x": "feasibility-v4/checkpoint_x.py",
                    "score_inputs": "feasibility-v4/score_inputs.py",
                    "ab_plan": "feasibility-v4/ab_plan.py", "prepare": "feasibility-v4/prepare.py"}
    source_paths.update({"exp02" if name == "__init__" else f"exp02.{name}": f"src/exp02/{name}.py"
                         for name in (Path(relative).stem for relative in freeze["external_dependencies_sha256"]
                                      if relative.startswith("src/exp02/") and relative.endswith(".py"))})
    for name, relative in source_paths.items():
        if relative not in freeze["external_dependencies_sha256"]:
            raise ValueError("Required numerical helper is not authenticated")
        module = sys.modules.get(name)
        if module is not None and Path(os.path.abspath(module.__file__)) != root / relative:
            raise ValueError("A cached numerical helper shadows frozen source")
    for relative in ("src", "feasibility-v4"):
        sys.path.insert(0, str(_safe(root / relative)))
    d = importlib.import_module("checkpoint_d")
    ab = importlib.import_module("checkpoint_ab")
    common = importlib.import_module("exp02.common")
    previous_path = "phase1-final-code-v1/checkpoint.py"
    if previous_path not in freeze["external_dependencies_sha256"]:
        raise ValueError("The pinned thermal replay helper is missing")
    previous = _load_module("_letter_counterbalance_thermal_replay", root / previous_path)
    return SimpleNamespace(d=d, ab=ab, common=common, previous=previous)


def _key(row):
    return "|".join(row[name] for name in ("problem_id", "condition", "b_id", "order"))


def _identity_key(row):
    return tuple(row[name] for name in ("problem_id", "b_id", "order", "condition"))


def _projection(row):
    # All bytes are recoverable from the sealed contexts; retain every identity,
    # source, evaluation, tokenization and span field, not merely a prompt hash.
    return {name: value for name, value in row.items() if name not in
            {"text", "reference_logprob_A", "reference_logprob_B", "tolerance", "min_switch_probability",
             "source_score_sha256"}}


def _coverage(panel, rows):
    pairs = panel.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("The independent selected panel is required")
    planned = [(row["problem_id"], row["b_id"]) for row in pairs]
    if (len(planned) != 126 or len(set(planned)) != 126 or planned != sorted(planned)
            or len({pid for pid, _ in planned}) != 29):
        raise ValueError("Requires the frozen 29-problem, 126-pair selected panel")
    expected = [(pid, bid, order, condition) for pid, bid in planned for order in ORDERS for condition in ARMS]
    if len(rows) != 1008 or [_identity_key(row) for row in rows] != expected:
        raise ValueError("Scientific cells differ from the independent complete BA panel and protocol order")
    for row in rows:
        letters = ({"incumbent": "B", "alternative": "A"} if row["order"] == "cur_first"
                   else {"incumbent": "A", "alternative": "B"})
        if (row.get("label_layout") != LABEL_LAYOUT or row.get("letters") != letters
                or row.get("current_letter") != letters["incumbent"]):
            raise ValueError("Frozen BA physical-order answer map changed")


def _selected(rows, plan):
    by_identity = {_identity_key(row): row for row in rows}
    if len(by_identity) != len(rows):
        raise ValueError("Duplicate frozen context identity")
    extrema = []
    for arm in ARMS:
        for order in ORDERS:
            ordered = sorted((row for row in rows if row["condition"] == arm and row["order"] == order),
                             key=lambda row: (row["n_tokens"], row["problem_id"], row["b_id"]))
            if len(ordered) < 2:
                raise ValueError("Each arm/order requires two distinct extrema identities")
            extrema.extend((ordered[0], ordered[-1]))
    repeats = [min((row for row in extrema if row["order"] == order),
                   key=lambda row: (-row["n_tokens"], row["condition"], row["problem_id"], row["b_id"]))
               for order in ORDERS]
    if (len(plan.get("extrema", [])) != 16 or len(plan.get("repeats", [])) != 2
            or [_identity_key(row) for row in plan["extrema"]] != [_identity_key(row) for row in extrema]
            or [_identity_key(row) for row in plan["repeats"]] != [_identity_key(row) for row in repeats]):
        raise ValueError("BA extrema/order-specific repeats are not the frozen deterministic selections")
    sanity_groups = []
    for field, condition, kind in (("bridge_sanity", "synthetic", "bridge-sanity"),
                                   ("swapped_sanity", "synthetic_ba", "swapped-sanity")):
        contexts = plan.get(field)
        if (not isinstance(contexts, list) or len(contexts) != 2
                or [row["order"] for row in contexts] != list(ORDERS)
                or any(row["condition"] != condition for row in contexts)):
            raise ValueError("Exactly two original and two swapped synthetic contexts are required")
        for row in contexts:
            incumbent = "A" if row["order"] == "cur_first" else "B"
            if field == "swapped_sanity":
                incumbent = "B" if incumbent == "A" else "A"
                if (row.get("label_layout") != LABEL_LAYOUT or row.get("current_letter") != incumbent
                        or any(name in row for name in ("reference_logprob_A", "reference_logprob_B"))):
                    raise ValueError("Swapped sanity must use BA labels without cross-layout numerical references")
            if row["letters"] != {"incumbent": incumbent, "alternative": "B" if incumbent == "A" else "A"}:
                raise ValueError("Synthetic actual letter map changed")
        sanity_groups.append((field, contexts, kind))
    historical = plan.get("historical_bridges")
    if (not isinstance(historical, list) or len(historical) != 16
            or len({_identity_key(row) for row in historical}) != 16
            or [(row["condition"], row["order"]) for row in historical] !=
               [(arm, order) for arm in HISTORICAL_ARMS for order in ORDERS for _ in range(2)]):
        raise ValueError("Exactly sixteen historical AB bridges in fixed arm/order/extremum order required")
    return (*sanity_groups, ("historical_bridges", historical, "historical-bridge"),
            ("extrema", extrema, "extremum"), ("repeats", repeats, "repeat"))


def _expected_span_counts(study, plan, helpers):
    contexts = [*study, *plan["bridge_sanity"], *plan["swapped_sanity"], *plan["historical_bridges"]]
    if len({_key(row) for row in contexts}) != len(contexts):
        raise ValueError("Study, synthetic layouts and historical bridge keys must be distinct")
    return {_key(row): {name: row["span_predictable_tokens"][name] for name in helpers.d._spans(row)}
            for row in contexts}


def _inputs(pin, *, cpu):
    if cpu:
        os.environ["USE_TORCH"] = "0"
    elif (os.environ.get("USE_TORCH") != "1"
          or ("torch" in sys.modules and sys.modules["torch"] is None)):
        raise ValueError("Run requires a fresh USE_TORCH=1 process, separate from CPU checks")
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    freeze = _authenticate(_BASE, pin, cpu=cpu)
    stimuli = _load_module("_letter_counterbalance_stimuli", _STAGE / "stimuli.py")
    panel, study, audit = stimuli.validate_inputs(_STAGE, root=_BASE)
    diagnostics = _load_module("_letter_counterbalance_diagnostics", _STAGE / "diagnostics.py")
    plan = _read(_STAGE / "diagnostic-plan.json")
    diagnostics.validate_plan(_BASE, _STAGE, study, plan)
    _coverage(panel, study)
    _selected(study, plan)
    helpers = _helpers(_BASE, freeze)
    helpers.expected_span_counts = _expected_span_counts(study, plan, helpers)
    return SimpleNamespace(root=_BASE, stage=_STAGE, freeze=freeze, panel=panel, study=study,
                           plan=plan, audit=audit, helpers=helpers, pin=pin)


def _binding(inputs):
    return {"stage_sha256": inputs.pin,
            "input_sha256": {name: inputs.freeze["files"][f"{RUN_ID}/{name}"]["sha256"]
                             for name in ("panel.json", "contexts.jsonl", "audit.json", "diagnostic-plan.json")},
            "label_layout": LABEL_LAYOUT, "source_parents": inputs.plan["source_parents"],
            "provenance": inputs.freeze["provenance"]}


def check(*, expected_stage_sha256, output_root=None):
    """Read-only public CPU validation: no result reads, weights, torch, or probes."""
    inputs = _inputs(expected_stage_sha256, cpu=True)
    return {"action": "check", "run_id": RUN_ID, "binding": _binding(inputs),
            "n_problems": 29, "n_pairs": 126, "n_study": 1008, "n_diagnostics": N_DIAGNOSTICS,
            "diagnostic_keys": {field: [_key(row) for row in rows]
                                for field, rows, _ in _selected(inputs.study, inputs.plan)},
            "paid_runtime": "unmeasured", "analysis": "not-performed", "paid_execution_authorized": False}


def _finite(value, *, minimum=None):
    return type(value) in (int, float) and math.isfinite(value) and (minimum is None or value >= minimum)


def _logprobs(values, helpers):
    helpers.d._logprobs(values)
    if math.fsum(math.exp(value) for value in values.values()) > 1 + 1e-6:
        raise ValueError("Raw full-vocabulary A/B probabilities exceed one")


def _validate_identity(identity, helpers):
    helpers.d._validate_identity(identity)
    report = identity["scorer"]
    if (identity["hardware"] != GPU or any(report.get(name) != value for name, value in {**KERNEL, **HEAD}.items())
            or identity.get("dependencies") != DEPENDENCIES
            or identity.get("python") != "3.13.13" or identity.get("model_cache", {}).get("read_only") is not True
            or identity.get("model_cache", {}).get("model") != MODEL
            or identity.get("model_cache", {}).get("revision") != REVISION):
        raise ValueError("Actual pinned hardware/backbone/head/kernel/runtime/cache identity is required")
    settings = identity.get("numerical_settings")
    required = {
        "float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False,
        "attention_implementation": "sdpa", "logit_chunk_size": 64,
        "backbone_dtype": "torch.bfloat16", "backbone_all_bf16": True, "head_dtype": "torch.float32",
        "head_vocabulary": "full", "model_eval": True, "model_requires_grad": False, "cuda_version": "12.8",
    }
    if (not isinstance(settings, dict) or any(settings.get(name) != value for name, value in required.items())
            or settings.get("global_fp32_precision") not in ("none", "ieee")
            or settings.get("cuda_matmul_fp32_precision") not in ("none", "ieee")
            or any(type(settings.get(name)) is not bool for name in
                   ("cudnn_allow_tf32", "cudnn_benchmark", "cudnn_deterministic"))
            or type(settings.get("cudnn_version")) is not int):
        raise ValueError("Live numerical policies differ from the pinned scoring implementation")
    for name in ("allocated_gib", "reserved_gib", "device_used_gib"):
        if not _finite(report.get(name), minimum=0):
            raise ValueError("Actual loaded model memory measurements are missing")
    cache = identity["model_cache"]
    if (not isinstance(cache.get("snapshot"), str) or not Path(cache["snapshot"]).is_absolute()
            or not isinstance(cache.get("files"), dict) or not cache["files"]
            or any(not isinstance(name, str) or "/" in name or name in ("", ".", "..")
                   or not isinstance(value, dict) or type(value.get("size")) is not int or value["size"] <= 0
                   or re.fullmatch(r"[0-9a-f]{64}", value.get("sha256", "")) is None
                   for name, value in cache["files"].items())):
        raise ValueError("Pinned local model inventory/byte receipt is missing")
    if (set(cache["files"]) != set(MODEL_FILES_SHA256)
            or any(cache["files"][name]["sha256"] != expected for name, expected in MODEL_FILES_SHA256.items())):
        raise ValueError("Model config/index/shard bytes differ from the independently pinned Qwen revision")


def _stable_identity(identity, helpers):
    stable = helpers.ab._stable_identity(identity)
    return {**stable, **{name: identity[name] for name in ("dependencies", "python", "numerical_settings", "model_cache")}}


def _cache_file(snapshot, name, roots):
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Unsafe model shard path")
    path = (snapshot / name).resolve(strict=True)
    if not path.is_file() or not any(path.is_relative_to(directory) for directory in roots):
        raise ValueError("Qwen shards/config must resolve within the trusted local cache")
    return _safe(path)


def _model_cache():
    # Read-only access, not a requirement to remount the host cache read-only.
    # Hash once before loading; never download, chmod, rewrite, or repair it.
    from huggingface_hub import snapshot_download
    local = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    if local.name != REVISION:
        raise ValueError("Qwen cache is not the pinned immutable revision")
    snapshot = local.resolve(strict=True)
    home = Path(os.environ.get("HF_HOME") or str(Path(os.environ.get("XDG_CACHE_HOME")
                or str(Path.home() / ".cache")) / "huggingface")).resolve(strict=True)
    hub = Path(os.environ.get("HF_HUB_CACHE") or str(home / "hub")).resolve(strict=True)
    roots = (home, hub)
    names = {path.name for path in snapshot.iterdir() if path.name.endswith(".safetensors")}
    index_path = _cache_file(snapshot, "model.safetensors.index.json", roots)
    if _sha(index_path) != MODEL_FILES_SHA256["model.safetensors.index.json"]:
        raise ValueError("Pinned model index bytes changed")
    index = _read(index_path)
    if (not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict)
            or names != set(index["weight_map"].values())
            or names != {name for name in MODEL_FILES_SHA256 if name.endswith(".safetensors")}):
        raise ValueError("Pinned local model shard inventory is incomplete")
    files = {}
    for name, expected in sorted(MODEL_FILES_SHA256.items()):
        path = _cache_file(snapshot, name, roots)
        actual = _sha(path) if name != "model.safetensors.index.json" else MODEL_FILES_SHA256[name]
        if actual != expected:
            raise ValueError("Pinned local model config or shard bytes changed")
        files[name] = {"size": path.stat().st_size, "sha256": actual}
    return {"model": MODEL, "revision": REVISION, "snapshot": str(snapshot), "read_only": True, "files": files}


def _runtime(inputs):
    # load_freeze already validates the full Python/package freeze without imports.
    dependencies = inputs.helpers.d._dependencies()
    if dependencies != DEPENDENCIES:
        raise ValueError("Wrong scoring dependencies")
    import torch
    from transformers.utils import is_torch_available
    if not is_torch_available():
        raise ValueError("Start run in a fresh USE_TORCH=1 process; CPU HF imports cannot be reused")
    if (sys.version_info[:3] != (3, 13, 13) or torch.version.cuda != "12.8"
            or not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported()):
        raise ValueError("Pinned single-GPU CUDA/bf16 runtime is required")
    return dependencies, _model_cache()


def _live_identity(scorer, inputs, dependencies, cache):
    import torch
    scorer._check_head_precision()
    report = inputs.helpers.d._identity(scorer, inputs.helpers.ab._hardware())
    from exp02.scorer import _implementation_name
    from transformers.models.qwen3_5 import modeling_qwen3_5
    actual_kernel = {
        "linear_attention": _implementation_name(modeling_qwen3_5.torch_chunk_gated_delta_rule),
        "causal_convolution": _implementation_name(modeling_qwen3_5.causal_conv1d_fn),
    }
    if any(actual_kernel[name] != value for name, value in KERNEL.items() if name in actual_kernel):
        raise ValueError("Active runtime kernel differs from the pinned load report")
    model = scorer.model
    settings = {"float32_matmul_precision": torch.get_float32_matmul_precision(),
                "global_fp32_precision": torch.backends.fp32_precision,
                "cuda_matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "attention_implementation": model.config._attn_implementation,
                "logit_chunk_size": scorer.logit_chunk_size,
                "backbone_dtype": str(model.model.embed_tokens.weight.dtype),
                "backbone_all_bf16": all(parameter.dtype == torch.bfloat16
                    for name, parameter in model.named_parameters()
                    if parameter.is_floating_point() and not name.startswith("lm_head.")),
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "head_dtype": str(model.lm_head.weight.dtype),
                "head_vocabulary": "full" if model.lm_head.out_features == model.config.vocab_size else "reduced",
                "model_eval": not model.training,
                "model_requires_grad": any(parameter.requires_grad for parameter in model.parameters())}
    identity = {**report, "dependencies": dependencies, "python": ".".join(map(str, sys.version_info[:3])),
                "numerical_settings": settings, "model_cache": cache}
    _validate_identity(identity, inputs.helpers)
    return identity


def _metric(metric, row, kind, helpers):
    helpers.d._validate_metric(metric, row, kind)
    if (metric.get("token_ids_sha256") != row["token_ids_sha256"]
            or metric.get("full_spans_sha256") != _digest(row["spans"])
            or metric.get("letter_token_ids") != row["letter_token_ids"]):
        raise ValueError("Forward metric changed frozen token/span/letter identity")
    if metric["span_token_counts"] != helpers.expected_span_counts[_key(row)]:
        raise ValueError("Measured span counts differ from independently tokenized frozen spans")
    if row["condition"] not in ("synthetic", "synthetic_ba") and any(
            metric["span_token_counts"].get(name, 0) <= 0 for name in ("history", "history_assistant")):
        raise ValueError("Actual forward omitted required history spans")
    if (metric["seconds"] <= 0 or metric["backbone_seconds"] <= 0
            or metric["wall_seconds"] < metric["seconds"] or metric["backbone_seconds"] > metric["seconds"]
            or metric["peak_allocated_gib"] <= 0 or metric["peak_reserved_gib"] < metric["peak_allocated_gib"]
            or metric["peak_reserved_gib"] > GPU["memory_mib"] / 1024):
        raise ValueError("Invalid actual forward time/memory measurements")


def _measure(scorer, row, kind, inputs, *, on_score=None):
    # Reconstruct immediately before each attempt, not from model output.
    from exp02 import chat
    from exp02.scorer import span_token_indices
    ids, mapped = span_token_indices(row["text"], inputs.helpers.d._spans(row))
    token_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if (len(ids) != row["n_tokens"] or token_hash != row["token_ids_sha256"]
            or hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != row["sha256"]
            or scorer.letter_ids != row["letter_token_ids"]
            or any(chat.encode("qwen", row["text"] + letter) != [*ids, token_id]
                   for letter, token_id in row["letter_token_ids"].items())):
        raise ValueError("Actual pre-forward prompt/token/answer identity differs from frozen bytes")
    if on_score is not None:
        on_score()  # All identity checks have passed; record the impending score() call.
    result, metric = inputs.helpers.d._measure(scorer, row, kind)
    metric.update({"token_ids_sha256": token_hash, "full_spans_sha256": _digest(row["spans"]),
                   "letter_token_ids": dict(scorer.letter_ids)})
    if metric["span_token_counts"] != {name: len(indices) for name, indices in mapped.items()}:
        raise ValueError("Actual measured span tokens differ from independent pre-forward mapping")
    _metric(metric, row, kind, inputs.helpers)
    _logprobs(result.logprob, inputs.helpers)
    return result, metric


def _observation(result, metric, row):
    return {"key": _key(row), "context": _projection(row), "logprob": dict(result.logprob),
            "measurement": metric, "span_nll": result.span_nll}


def _validate_observation(item, row, kind, helpers):
    if item.get("key") != _key(row) or item.get("context") != _projection(row):
        raise ValueError("Observation changed frozen prompt/source/token/span/evaluation identity")
    _logprobs(item.get("logprob"), helpers)
    _metric(item["measurement"], row, kind, helpers)
    helpers.ab._validate_span_diagnostics(item.get("span_nll"), item["measurement"], row)


def _drift(first, second):
    differences = {letter: abs(first[letter] - second[letter]) for letter in ("A", "B")}
    if any(value > TOLERANCE for value in differences.values()):
        raise ValueError("Raw A/B numerical bridge/repeat absolute drift exceeds 1e-5")
    return differences


def _gate_item(item, field, row, report, helpers):
    if field in ("bridge_sanity", "swapped_sanity"):
        probability = helpers.d._sigmoid(item["logprob"][row["letters"]["alternative"]]
                                         - item["logprob"][row["letters"]["incumbent"]])
        if probability < 0.9:
            raise ValueError("Synthetic switch probability must pass 0.9 separately in both layouts and orders")
        expected = {"p_switch": probability}
        if field == "bridge_sanity":
            reference = {letter: row[f"reference_logprob_{letter}"] for letter in ("A", "B")}
            expected["abs_logprob_difference"] = _drift(item["logprob"], reference)
    elif field == "historical_bridges":
        reference = {letter: row[f"reference_logprob_{letter}"] for letter in ("A", "B")}
        expected = {"abs_logprob_difference": _drift(item["logprob"], reference)}
    elif field == "repeats":
        original = next(value for value in report["extrema"] if value["key"] == _key(row))
        expected = {"abs_logprob_difference": _drift(item["logprob"], original["logprob"])}
    elif field == "extrema":
        expected = {}
    else:
        raise ValueError("Unknown diagnostic group")
    return expected


def _validate_gates(report, inputs, start):
    expected_fields = {"schema", "run_id", "binding", "attempt_id", "status", "dependencies",
                       "wall_seconds", "forward_count", "analysis", "identity", "identity_after_gates",
                       *DIAGNOSTIC_GROUPS}
    if set(report) != expected_fields:
        raise ValueError("Diagnostic report changed the exact ordered gate policy")
    if (report.get("schema") != SCHEMA or report.get("run_id") != RUN_ID
            or report.get("binding") != start["binding"] or report.get("attempt_id") != start["attempt_id"]
            or report.get("status") != "gates-passed" or report.get("dependencies") != DEPENDENCIES
            or not _finite(report.get("wall_seconds"), minimum=0) or report.get("forward_count") != N_DIAGNOSTICS
            or report.get("analysis") != "not-performed"):
        raise ValueError("Numerical gate is failed, incomplete, or foreign")
    for name in ("identity", "identity_after_gates"):
        _validate_identity(report[name], inputs.helpers)
    if _stable_identity(report["identity"], inputs.helpers) != _stable_identity(report["identity_after_gates"], inputs.helpers):
        raise ValueError("Numerical identity changed across the diagnostic gate")
    for field, contexts, kind in _selected(inputs.study, inputs.plan):
        items = report.get(field)
        if not isinstance(items, list) or len(items) != len(contexts):
            raise ValueError("Requires exactly 2 original synthetic, 2 swapped synthetic, 16 historical bridges, 16 BA extrema and 2 BA repeat forwards")
        for item, row in zip(items, contexts, strict=True):
            _validate_observation(item, row, kind, inputs.helpers)
            summary = _gate_item(item, field, row, report, inputs.helpers)
            if (set(item) != {"key", "context", "logprob", "measurement", "span_nll", *summary}
                    or any(item.get(name) != value for name, value in summary.items())):
                raise ValueError("Diagnostic summary differs from raw A/B measurements")


def _score(row, observation, start, diagnostic_hash):
    values = observation["logprob"]
    return {**observation, **{name: row[name] for name in (
                "problem_id", "b_id", "condition", "order", "letters", "current_letter", "label_layout",
                "parent_run_id", "parent_condition", "parent_layout", "parent_identity",
                "parent_context_sha256", "parent_freeze_sha256")},
            "binding": start["binding"], "attempt_id": start["attempt_id"], "diagnostics_sha256": diagnostic_hash,
            "logprob_A": values["A"], "logprob_B": values["B"],
            "logodds_keep": values[row["letters"]["incumbent"]] - values[row["letters"]["alternative"]],
            "precision": "bf16", "scorer_version": "fp32-head-v2", "head_vocabulary": "full", "head_dtype": "torch.float32"}


def _validate_scores(scores, inputs, start, diagnostic_hash):
    if len(scores) != len(inputs.study) or len({_key(row) for row in scores}) != len(inputs.study):
        raise ValueError("Scientific export is missing or duplicating independently planned cells")
    for score, row in zip(scores, inputs.study, strict=True):
        _validate_observation(score, row, "study", inputs.helpers)
        expected = _score(row, {name: score[name] for name in ("key", "context", "logprob", "measurement", "span_nll")},
                          start, diagnostic_hash)
        if score != expected:
            raise ValueError("Scientific row changed raw letters, signed KEEP, arm/order/pair or stage identity")


def _start(inputs):
    return {"schema": SCHEMA, "run_id": RUN_ID, "binding": _binding(inputs), "attempt_id": uuid.uuid4().hex,
            "status": "incomplete", "n_study_expected": len(inputs.study), "n_diagnostics_expected": N_DIAGNOSTICS,
            "forward_count_expected": len(inputs.study) + N_DIAGNOSTICS, "policy": POLICY,
            "authorization": getattr(inputs, "authorization", None),
            "analysis": "not-performed", "paid_continuation": False}


def _validate_start(start, inputs):
    _validate_authorization_record(start.get("authorization"), inputs.pin)
    expected = {**_start(inputs), "attempt_id": start.get("attempt_id"), "authorization": start["authorization"]}
    if (start != expected or not isinstance(start.get("attempt_id"), str)
            or re.fullmatch(r"[0-9a-f]{32}", start["attempt_id"]) is None):
        raise ValueError("Invalid one-shot start identity or planned denominator")


@contextmanager
def _stage_lock(root):
    directory = _safe(root / "runs")
    directory.mkdir(parents=True, exist_ok=True)
    path = _safe(directory / f".{RUN_ID}.lock")
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _append(handle, row):
    handle.write(_json(row) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _attempt(handle, scorer, row, kind, inputs, start, state):
    index = state["attempted"] + 1
    begin = {"event": "attempt", "index": index, "kind": kind, "key": _key(row),
             "context": _projection(row), "attempt_id": start["attempt_id"]}
    def claim():
        _append(handle, begin)  # Durable before entering score(); never retry.
        state["attempted"] = index
    result, metric = _measure(scorer, row, kind, inputs, on_score=claim)
    observation = _observation(result, metric, row)
    _validate_observation(observation, row, kind, inputs.helpers)
    _append(handle, {"event": "completed", "index": index, "kind": kind, "key": _key(row),
                     "observation_sha256": _digest(observation), "attempt_id": start["attempt_id"]})
    state["completed"] += 1
    return observation


def _validate_attempts(attempts, inputs, start, report, scores):
    observations = [(kind, row, item) for field, contexts, kind in _selected(inputs.study, inputs.plan)
                    for row, item in zip(contexts, report[field], strict=True)]
    observations.extend(("study", row, score) for row, score in zip(inputs.study, scores, strict=True))
    expected = []
    for index, (kind, row, item) in enumerate(observations, 1):
        observation = {name: item[name] for name in ("key", "context", "logprob", "measurement", "span_nll")}
        expected.extend(({"event": "attempt", "index": index, "kind": kind, "key": _key(row),
                          "context": _projection(row), "attempt_id": start["attempt_id"]},
                         {"event": "completed", "index": index, "kind": kind, "key": _key(row),
                          "observation_sha256": _digest(observation), "attempt_id": start["attempt_id"]}))
    if attempts != expected:
        raise ValueError("Attempt ledger changed actual count, order, identity or measurements")


def _metrics(report, scores):
    metrics = [item["measurement"] for field in DIAGNOSTIC_GROUPS for item in report[field]]
    metrics.extend(score["measurement"] for score in scores)
    return {"diagnostic_attempted": N_DIAGNOSTICS, "diagnostic_completed": N_DIAGNOSTICS, "study_attempted": len(scores),
            "study_completed": len(scores), "forward_count": len(metrics),
            "forward_seconds": math.fsum(metric["seconds"] for metric in metrics),
            "backbone_seconds": math.fsum(metric["backbone_seconds"] for metric in metrics),
            "forward_wall_seconds": math.fsum(metric["wall_seconds"] for metric in metrics),
            "peak_allocated_gib": max(metric["peak_allocated_gib"] for metric in metrics),
            "peak_reserved_gib": max(metric["peak_reserved_gib"] for metric in metrics)}


def _result(inputs, start, report, scores, thermal, elapsed):
    return {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
            "status": "complete", "n_problems": 29, "n_pairs": 126, "n_study": len(scores),
            "condition_counts": {condition: sum(row["condition"] == condition for row in scores) for condition in ARMS},
            "metrics": _metrics(report, scores), "thermal": thermal, "wall_seconds": elapsed,
            "analysis": "not-performed", "paid_continuation": False, "policy": POLICY}


def _validate_authorization_record(value, pin):
    fields = {"run_id", "stage_sha256", "approval_sha256", "operation_token", "supervisor_identity", "watchdog_identity"}
    if (not isinstance(value, dict) or set(value) != fields or value.get("run_id") != RUN_ID
            or value.get("stage_sha256") != pin or re.fullmatch(r"[0-9a-f]{64}", value.get("approval_sha256", "")) is None
            or re.fullmatch(r"[0-9a-f]{32}", value.get("operation_token", "")) is None):
        raise ValueError("Missing bound supervisor/approval authorization")
    for field in ("supervisor_identity", "watchdog_identity"):
        identity = value[field]
        if (not isinstance(identity, dict) or set(identity) != {"pid", "ppid", "pgid", "start_ticks"}
                or any(type(item) is not int or item <= 0 for item in identity.values())):
            raise ValueError("Invalid recorded supervisor/watchdog process identity")


def _process_argv(pid):
    return Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")


def _authorize(inputs, token):
    # launch.sh is already pinned by load_freeze; no host authority is imported
    # until source authentication, and no authority marker is created here.
    launcher = _load_module("_letter_counterbalance_supervisor", inputs.stage / "launch.sh")
    op, reservation, approval = launcher._reserved(inputs.root, inputs.pin, token)
    binding = launcher._binding(inputs.pin, reservation)
    supervisor = launcher._json(op / "supervisor.json")
    watchdog = launcher._json(op / "watchdog.json")
    for record in (supervisor, watchdog):
        if any(record.get(name) != value for name, value in binding.items()):
            raise ValueError("Owned supervisor/watchdog binding differs")
    parent = launcher._identity(os.getppid())
    if parent is None:
        raise ValueError("The owned supervisor is absent")
    grandparent = launcher._identity(parent["ppid"])
    for actual, record, flag in ((parent, supervisor, "--_worker"), (grandparent, watchdog, "--_watch")):
        saved = record.get("identity", {})
        if (actual is None or actual["state"] in ("Z", "X")
                or any(actual.get(name) != saved.get(name) for name in ("pid", "ppid", "pgid", "start_ticks"))):
            raise ValueError("Run is not the owned live supervisor/watchdog child")
        argv = _process_argv(actual["pid"])
        if str(inputs.stage / "launch.sh").encode() not in argv or flag.encode() not in argv:
            raise ValueError("Actual supervisor/watchdog command does not match authenticated launcher")
    if time.monotonic() >= reservation["job_deadline_monotonic"] - launcher.EXPORT_RESERVE_SECONDS:
        raise TimeoutError("No authorized run time remains before cleanup/export")
    launcher._host_preflight(inputs.root, approval)
    value = {"run_id": RUN_ID, "stage_sha256": inputs.pin, "approval_sha256": reservation["approval_sha256"],
             "operation_token": token,
             "supervisor_identity": {name: parent[name] for name in ("pid", "ppid", "pgid", "start_ticks")},
             "watchdog_identity": {name: grandparent[name] for name in ("pid", "ppid", "pgid", "start_ticks")}}
    _validate_authorization_record(value, inputs.pin)
    return value


def run(*, expected_stage_sha256, output_root=None):
    """Explicit paid entrypoint; no retries, resumption, extra probes or analysis."""
    output = _safe(_BASE / "runs" / RUN_ID)
    if output_root is not None and _safe(output_root) != output:
        raise ValueError("Run output must be the canonical one-shot stage directory")
    token = os.environ.get(SUPERVISOR_TOKEN, "")
    if re.fullmatch(r"[0-9a-f]{32}", token) is None:
        raise ValueError("Run requires its owned authorized host supervisor")
    inputs = _inputs(expected_stage_sha256, cpu=False)
    inputs.authorization = _authorize(inputs, token)
    with _stage_lock(inputs.root):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir(exist_ok=False)  # Existing failed, empty and complete attempts all stop.
        return _execute(inputs, output)


def _execute(inputs, output):
    helpers = inputs.helpers
    started, start, scores = time.perf_counter(), _start(inputs), []
    state = {"attempted": 0, "completed": 0}
    phase = "preflight"
    report = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
              "status": "incomplete", **{field: [] for field in DIAGNOSTIC_GROUPS}, "analysis": "not-performed"}
    try:
        helpers.common.create_json(output / "start.json", start)
        dependencies, cache = _runtime(inputs)
        report["dependencies"] = dependencies
        with helpers.common.gpu_lock(), helpers.d._guard(output / "thermal.jsonl") as guard:
            with helpers.d._new_scorer(guard) as scorer:
                initial = _live_identity(scorer, inputs, dependencies, cache)
                report["identity"] = initial
                phase = "diagnostics"
                gate_started = time.perf_counter()
                with (output / "attempts.jsonl").open("x", encoding="utf-8") as attempts:
                    for field, contexts, kind in _selected(inputs.study, inputs.plan):
                        for row in contexts:
                            observation = _attempt(attempts, scorer, row, kind, inputs, start, state)
                            report[field].append(observation)
                            observation.update(_gate_item(observation, field, row, report, helpers))
                    after_gates = _live_identity(scorer, inputs, dependencies, cache)
                    report["identity_after_gates"] = after_gates
                    if _stable_identity(after_gates, helpers) != _stable_identity(initial, helpers):
                        raise ValueError("Numerical identity changed during diagnostics")
                    report.update({"status": "gates-passed", "forward_count": state["attempted"],
                                   "wall_seconds": time.perf_counter() - gate_started})
                    _validate_gates(report, inputs, start)
                    helpers.common.create_json(output / "diagnostics.json", report)
                    diagnostic_hash = _sha(output / "diagnostics.json")
                    phase = "study"
                    with (output / "scores.jsonl").open("x", encoding="utf-8") as handle:
                        for row in inputs.study:  # Diagnostic extrema are intentionally measured again.
                            observation = _attempt(attempts, scorer, row, "study", inputs, start, state)
                            score = _score(row, observation, start, diagnostic_hash)
                            _append(handle, score)
                            scores.append(score)
                    final = _live_identity(scorer, inputs, dependencies, cache)
                    if _stable_identity(final, helpers) != _stable_identity(initial, helpers):
                        raise ValueError("Numerical identity changed during scientific measurement")
            # Sample after close: allocator measurements above remain the actual live ones.
        thermal = guard.stats()
        phase = "publication"
        _validate_scores(scores, inputs, start, diagnostic_hash)
        _validate_attempts(_rows(output / "attempts.jsonl"), inputs, start, report, scores)
        helpers.previous._thermal(_rows(output / "thermal.jsonl"), thermal, helpers)
        helpers.common.create_json(output / "identity.json", {"initial": initial, "after_gates": after_gates, "after_study": final})
        result = _result(inputs, start, report, scores, thermal, time.perf_counter() - started)
        helpers.common.create_json(output / "result.json", result)
        receipt = {**result, "sha256": {name: _sha(output / name) for name in sorted(HASHED_FILES)}}
        helpers.common.create_json(output / "receipt.json", receipt)  # Sole complete marker; published last.
        return receipt
    except BaseException as error:
        if not (output / "diagnostics.json").exists():
            report.update({"status": "failed", "phase": phase,
                           "forward_count": state["completed"] if state["completed"] == state["attempted"] else None,
                           "attempted": state["attempted"], "completed": state["completed"],
                           "wall_seconds": time.perf_counter() - started})
            helpers.common.create_json(output / "diagnostics.json", report)
        failure = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                   "status": "failed", "phase": phase, "attempted": state["attempted"], "completed": state["completed"],
                   "forward_count": state["completed"] if state["completed"] == state["attempted"] else None,
                   "forward_count_lower_bound": state["completed"],
                   "diagnostic_attempted": min(N_DIAGNOSTICS, state["attempted"]),
                   "study_attempted": max(0, state["attempted"] - N_DIAGNOSTICS), "study_rows_written": len(scores),
                   "wall_seconds": time.perf_counter() - started,
                   "error": {"type": type(error).__name__, "message": str(error)},
                   "usable_scientific_rows": False, "paid_continuation": False, "analysis": "not-performed"}
        helpers.common.create_json(output / "failure.json", failure)
        raise


def verify_complete(*, expected_stage_sha256, output_root=None):
    """Independent CPU-only planned-set, diagnostics, numerics and receipt replay."""
    inputs = _inputs(expected_stage_sha256, cpu=True)
    output = _safe(output_root if output_root is not None else inputs.root / "runs" / RUN_ID)
    if not output.is_dir() or {path.name for path in output.iterdir()} != EXPORT_FILES:
        raise ValueError("Scientific export is incomplete or outside the exact flat allowlist")
    if any(path.is_symlink() or not path.is_file() for path in output.iterdir()):
        raise ValueError("Scientific export must contain only regular files")
    start, result, receipt = (_read(output / name) for name in ("start.json", "result.json", "receipt.json"))
    _validate_start(start, inputs)
    hashes = receipt.get("sha256")
    if (not isinstance(hashes, dict) or set(hashes) != HASHED_FILES
            or any(hashes[name] != _sha(output / name) for name in HASHED_FILES)):
        raise ValueError("Exported artifact digest differs from the receipt")
    identities = _read(output / "identity.json")
    if set(identities) != {"initial", "after_gates", "after_study"}:
        raise ValueError("Missing before/after actual numerical identities")
    for identity in identities.values():
        _validate_identity(identity, inputs.helpers)
        if _stable_identity(identity, inputs.helpers) != _stable_identity(identities["initial"], inputs.helpers):
            raise ValueError("Stable numerical identity changed across the one-shot pass")
    report = _read(output / "diagnostics.json")
    if report.get("identity") != identities["initial"] or report.get("identity_after_gates") != identities["after_gates"]:
        raise ValueError("Diagnostic numerical identities differ from the full-run identity receipt")
    _validate_gates(report, inputs, start)
    scores = _rows(output / "scores.jsonl")
    _validate_scores(scores, inputs, start, hashes["diagnostics.json"])
    _validate_attempts(_rows(output / "attempts.jsonl"), inputs, start, report, scores)
    inputs.helpers.previous._thermal(_rows(output / "thermal.jsonl"), receipt.get("thermal"), inputs.helpers)
    if not _finite(receipt.get("wall_seconds"), minimum=0):
        raise ValueError("Missing actual total scoring time")
    expected = _result(inputs, start, report, scores, receipt["thermal"], receipt["wall_seconds"])
    if result != expected or receipt != {**expected, "sha256": hashes}:
        raise ValueError("Completion counts, timings, thermal, analysis boundary or policy do not replay")
    return {"action": "verify-complete", "run_id": RUN_ID, "binding": start["binding"],
            "receipt_sha256": _sha(output / "receipt.json"), "n_study": len(scores),
            "forward_count": len(scores) + N_DIAGNOSTICS, "analysis": "not-performed", "paid_continuation": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--verify-complete", action="store_true")
    parser.add_argument("--expect-stage-sha256", required=True)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    handler = run if args.run else verify_complete if args.verify_complete else check
    result = handler(expected_stage_sha256=args.expect_stage_sha256, output_root=args.output_root)
    print(_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
