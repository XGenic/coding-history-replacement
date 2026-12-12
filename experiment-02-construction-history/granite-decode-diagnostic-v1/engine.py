"""Bounded, teacher-forced engineering diagnostic; no sampling or qualification.

The authenticated caller owns authorization and model lifetime.  Importing this
module (and case()) does not import Torch or read weights.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import stat
import uuid

REPO = "ibm-granite/granite-3.3-8b-instruct"
REVISION = "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
LOCK_SHA256 = "992bb735f00c4a724e4b68665f29bd6b3d1f17ce74b17ec93ea05c37591a0d9d"
STATIC_IDENTITY_SHA256 = "7107475e9d8df2bf3a0e4ea95a4fb48b5d36effc93f49435b8a5db34c42c8f50"
TEXT = "quiet stones rest beside a river.\n"
RENDERED = ("<|start_of_role|>system<|end_of_role|>Knowledge Cutoff Date: April 2024.\n"
            "Today's Date: October 22, 2026.\n"
            "You are Granite, developed by IBM. You are a helpful AI assistant."
            "<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>"
            "quiet stones rest beside a river.\n<|end_of_text|>\n"
            "<|start_of_role|>assistant<|end_of_role|>")
RENDERED_IDS = (49152, 2946, 49153, 39558, 390, 17071, 2821, 44, 30468, 225,
                36, 34, 36, 38, 32, 203, 23669, 1182, 2821, 44, 31457, 225,
                36, 36, 30, 225, 36, 34, 36, 40, 32, 203, 4282, 884, 8080,
                278, 659, 30, 18909, 810, 25697, 32, 2448, 884, 312, 17247,
                19551, 47330, 32, 0, 203, 49152, 496, 49153, 22290, 376,
                5783, 6109, 16456, 805, 312, 46612, 32, 203, 0, 203,
                49152, 17594, 49153)
PREFIX_IDS = RENDERED_IDS[:32]
CONTINUATION_IDS = (22290, 376, 5783, 6109)
CONTINUATION_TEXT_IDS = (22290, 376, 5783, 6109, 16456, 805, 312, 46612, 32, 203)
PATHS = ("adapter_cached", "upstream_cached", "adapter_full", "upstream_full")
PAIRS = tuple(itertools.combinations(range(4), 2))
STEPS = 5
VOCAB_SIZE = 49159
TOLERANCE = 0.25
PROBABILITY_RTOL = 2e-13
PROBABILITY_ATOL = 2e-15
SHAPE = (STEPS, len(PATHS), VOCAB_SIZE)
EVIDENCE_SCHEMA = "granite-decode-diagnostic-evidence-v1"


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _frozen_case():
    return {"schema": "granite-decode-short-case-v1", "repo": REPO, "revision": REVISION,
            "text": TEXT, "rendered": RENDERED, "rendered_ids": list(RENDERED_IDS),
            "prefix_rule": "repeat rendered_ids then truncate to 32",
            "prefix_ids": list(PREFIX_IDS), "continuation_ids": list(CONTINUATION_IDS),
            "label_ids": {"A": 51, "B": 52}, "steps": STEPS,
            "vocab_size": VOCAB_SIZE, "cache_tolerance": TOLERANCE}


CASE_SHA256 = _sha(_canonical(_frozen_case()))
SCHEMA = {"schema": EVIDENCE_SCHEMA, "case_sha256": CASE_SHA256,
          "shape": list(SHAPE), "dtype": "little-endian IEEE-754 float32",
          "layout": "step-major, path-major, token-id-major", "paths": list(PATHS),
          "pairs": [[PATHS[a], PATHS[b]] for a, b in PAIRS],
          "difference": "left-minus-right, IEEE float32 subtraction before extrema",
          "worst_token": "lowest token ID attaining maximum absolute difference",
          "labels": "plain A=51, B=52; margins and left-minus-right delta in float64",
          "probabilities": "full-vocabulary max-shifted softmax and total variation in float64",
          "first_nonzero": "first step with max_abs_logit_difference > 0",
          "first_strict_over_tolerance": "first step with max_abs_logit_difference > 0.25",
          "tolerance": TOLERANCE, "probability_verification_rtol": PROBABILITY_RTOL,
          "probability_verification_atol": PROBABILITY_ATOL,
          "original_endpoint": "step 4 adapter_cached versus adapter_full only",
          "interpretation": "immutable numerical observations; no causal attribution or qualification"}
SCHEMA_SHA256 = _sha(_canonical(SCHEMA))


def case(native, tokenizer):
    """Replay the exact public-tokenizer short case, without importing Torch."""
    if (native.REPO != REPO or native.REVISION != REVISION
            or native.LOCK_SHA256 != LOCK_SHA256 or native.CACHE_TOLERANCE != TOLERANCE):
        raise ValueError("Foreign native adapter or changed frozen gate")
    stage = getattr(tokenizer, "_granite_stage", None)
    if not stage:
        raise ValueError("Tokenizer lacks authenticated stage")
    lock, files = native.metadata(stage)
    if (lock["repo"] != REPO or lock["revision"] != REVISION
            or files["config.json"]["vocab_size"] != VOCAB_SIZE or len(tokenizer) != VOCAB_SIZE):
        raise ValueError("Frozen model metadata differs")
    rendered = native.render(tokenizer, TEXT)
    base = native.encode(tokenizer, TEXT)
    continuation = tokenizer.encode(TEXT, add_special_tokens=False)
    labels = {label: tokenizer.encode(label, add_special_tokens=False) for label in ("A", "B")}
    repeated = (base * ((32 + len(base) - 1) // len(base)))[:32] if base else []
    if (rendered != RENDERED or base != list(RENDERED_IDS) or repeated != list(PREFIX_IDS)
            or continuation != list(CONTINUATION_TEXT_IDS)
            or labels != {"A": [51], "B": [52]}):
        raise ValueError("Frozen rendered prefix, continuation, or plain labels differ")
    return _frozen_case()


def _validate_identity(identity):
    keys = {"schema", "repo", "revision", "metadata", "weights", "runtime", "device",
            "precision", "model", "sampling", "labels"}
    if not isinstance(identity, dict) or set(identity) != keys:
        raise ValueError("Incomplete native session identity")
    static = {key: value for key, value in identity.items() if key != "device"}
    if _sha(_canonical(static)) != STATIC_IDENTITY_SHA256:
        raise ValueError("Native weights, head/scales, metadata, runtime, or labels differ")
    device = identity["device"]
    if (not isinstance(device, dict)
            or set(device) != {"type", "index", "name", "uuid", "capability"}
            or device["type"] != "cuda" or type(device["index"]) is not int or device["index"] != 0
            or not isinstance(device["name"], str) or not device["name"].strip()
            or not isinstance(device["uuid"], str)
            or not isinstance(device["capability"], list) or len(device["capability"]) != 2
            or any(type(v) is not int or v < 0 for v in device["capability"])
            or device["capability"][0] < 1):
        raise ValueError("Invalid native CUDA device identity")
    try:
        if str(uuid.UUID(device["uuid"])) != device["uuid"]:
            raise ValueError("Noncanonical native GPU UUID")
    except (ValueError, AttributeError) as exc:
        raise ValueError("Invalid native GPU UUID") from exc


def _cache_facts(backend, caches, expected, check):
    """Check live objects and backing storage, not merely declared cache lengths."""
    objects = set()
    layers = set()
    storage_owners = {}
    for name, cache in caches.items():
        backend.validate_cache(cache, check)
        if cache.get_seq_length() != expected:
            raise ValueError(name + " cache length differs")
        if id(cache) in objects:
            raise ValueError("Mutable cache objects are shared between paths")
        objects.add(id(cache))
        for layer in cache.layers:
            if id(layer) in layers:
                raise ValueError("Mutable cache layers are shared between paths")
            layers.add(id(layer))
            for value in (layer.keys, layer.values):
                key = (str(value.device), value.untyped_storage().data_ptr())
                owner = storage_owners.setdefault(key, name)
                if owner != name:
                    raise ValueError("Mutable cache backing storage is shared between paths")
    return {"lengths": {name: expected for name in caches},
            "independent_cache_objects": True, "independent_cache_storage": True}


def _collect(backend, check, emit):
    """Real compute kernel; tests may supply a truthful synthetic CPU backend.

    emit(step, row) receives one little-endian FP32 (4, 49159) row only after
    all paths and cache checks for that step succeed.  No artifact is certified here.
    """
    import numpy as np
    import torch

    ids = list(PREFIX_IDS)
    adapter_cache = upstream_cache = None
    records = []
    device = backend.upstream.model.embed_tokens.weight.device
    for step in range(STEPS):
        check()
        incremental = list(PREFIX_IDS) if step == 0 else [CONTINUATION_IDS[step - 1]]
        if step:
            ids.append(incremental[0])
        adapter, adapter_cache = backend.forward(incremental, adapter_cache, check)
        # This is the independent high-level cached path: never the adapter body
        # call, never upstream_logits(use_cache=False), and never a shared cache.
        with backend.operations(check):
            data = torch.tensor([incremental], dtype=torch.long, device=device)
            output = backend.upstream(input_ids=data, past_key_values=upstream_cache,
                                      use_cache=True, logits_to_keep=1)
            if tuple(output.logits.shape) != (1, 1, VOCAB_SIZE):
                raise ValueError("High-level cached logits shape differs")
            upstream = output.logits[0, -1]
            upstream_cache = output.past_key_values
        full_adapter, full_cache = backend.forward(ids, None, check)
        full_upstream = backend.upstream_logits(ids, check)
        cache_facts = _cache_facts(backend, {"adapter_cached": adapter_cache,
                                           "upstream_cached": upstream_cache,
                                           "adapter_full": full_cache}, len(ids), check)
        row = np.empty((len(PATHS), VOCAB_SIZE), dtype="<f4")
        for path, logits in enumerate((adapter, upstream, full_adapter, full_upstream)):
            if (logits.dtype != torch.float32 or logits.device != device
                    or tuple(logits.shape) != (VOCAB_SIZE,)
                    or not bool(torch.isfinite(logits).all())):
                raise ValueError(PATHS[path] + " logits dtype/device/shape/finite check failed")
            row[path] = logits.detach().cpu().numpy()
        emit(step, row)
        records.append({"step": step, "tokens": len(ids), **cache_facts})
        del full_cache, output, data, adapter, upstream, full_adapter, full_upstream, row
    backend.guard(check)
    return records


def _probabilities(logits):
    import numpy as np
    values = np.asarray(logits, dtype=np.float64)
    probabilities = np.exp(values - values.max())
    probabilities /= probabilities.sum(dtype=np.float64)
    return probabilities


def _pair_metrics(left, right, left_p, right_p, label_ids):
    import numpy as np
    # Match native._comparison: its subtraction is FP32, not an upcast comparison.
    difference = np.subtract(left, right, dtype=np.float32)
    if not np.isfinite(difference).all():
        raise ValueError("Nonfinite FP32 logit difference")
    worst = int(np.argmax(np.abs(difference)))
    maximum = float(abs(difference[worst]))
    a, b = label_ids["A"], label_ids["B"]
    left_margin = float(left[a]) - float(left[b])
    right_margin = float(right[a]) - float(right[b])
    return {"max_abs_logit_difference": maximum,
            "max_signed_logit_difference": float(difference.max()),
            "min_signed_logit_difference": float(difference.min()),
            "worst_token_id": worst,
            "signed_logit_difference_at_worst": float(difference[worst]),
            "worst_token_left_probability": float(left_p[worst]),
            "worst_token_right_probability": float(right_p[worst]),
            "left_label_logit_A_minus_B": left_margin,
            "right_label_logit_A_minus_B": right_margin,
            "signed_delta_label_logit_A_minus_B": left_margin - right_margin,
            "total_variation": float(np.abs(left_p - right_p).sum(dtype=np.float64) * 0.5),
            "nonzero": maximum > 0.0, "strict_over_tolerance": maximum > TOLERANCE}


def _cache_record(step):
    return {"step": step, "tokens": 32 + step,
            "lengths": {name: 32 + step for name in PATHS[:3]},
            "independent_cache_objects": True, "independent_cache_storage": True}


def _summarize(logits):
    import numpy as np
    if tuple(logits.shape) != SHAPE or logits.dtype != np.dtype("<f4") or not np.isfinite(logits).all():
        raise ValueError("Invalid complete logit array")
    step_data = []
    crossings = {PATHS[a] + "__" + PATHS[b]: {"first_nonzero_step": None,
                 "first_strict_over_tolerance_step": None} for a, b in PAIRS}
    for step, row in enumerate(logits):
        probabilities = [_probabilities(values) for values in row]
        path_data = {}
        for index, name in enumerate(PATHS):
            values = row[index]
            top = int(np.argmax(values))
            path_data[name] = {"sha256": _sha(memoryview(values).cast("B")),
                               "top1_token_id": top, "top1_probability": float(probabilities[index][top]),
                               "label_A_probability": float(probabilities[index][51]),
                               "label_B_probability": float(probabilities[index][52])}
        pair_data = {}
        for a, b in PAIRS:
            name = PATHS[a] + "__" + PATHS[b]
            metrics = _pair_metrics(row[a], row[b], probabilities[a], probabilities[b], {"A": 51, "B": 52})
            pair_data[name] = metrics
            crossing = crossings[name]
            if metrics["nonzero"] and crossing["first_nonzero_step"] is None:
                crossing["first_nonzero_step"] = step
            if metrics["strict_over_tolerance"] and crossing["first_strict_over_tolerance_step"] is None:
                crossing["first_strict_over_tolerance_step"] = step
        step_data.append({"step": step, "tokens": 32 + step,
                          "input_ids": list(PREFIX_IDS) + list(CONTINUATION_IDS[:step]),
                          "cached_input_ids": list(PREFIX_IDS) if step == 0 else [CONTINUATION_IDS[step - 1]],
                          "paths": path_data, "pairs": pair_data})
    original_pair = "adapter_cached__adapter_full"
    endpoint_error = step_data[4]["pairs"][original_pair]["max_abs_logit_difference"]
    return {"steps": step_data, "pair_crossings": crossings,
            "original_v1_short_endpoint": {"step": 4, "prefix_tokens": 32, "total_tokens": 36,
                "pair": original_pair, "max_abs_logit_difference": endpoint_error,
                "tolerance": TOLERANCE, "passed": endpoint_error <= TOLERANCE,
                "earlier_crossings_are_descriptive_only": True},
            "original_v1_upstream_comparisons": {
                "prefix_step": 0, "endpoint_step": 4, "tolerance": 0.0,
                "prefix_max_abs_logit_difference": step_data[0]["pairs"]["adapter_cached__upstream_full"]["max_abs_logit_difference"],
                "endpoint_max_abs_logit_difference": step_data[4]["pairs"]["adapter_full__upstream_full"]["max_abs_logit_difference"]}}


def _evidence(identity, logits, cache_records):
    """Build evidence; caller must authenticate identity and complete artifact first."""
    return {"schema": EVIDENCE_SCHEMA, "schema_sha256": SCHEMA_SHA256,
            "complete": True, "case": _frozen_case(), "case_sha256": CASE_SHA256,
            "identity": identity, "identity_sha256": _sha(_canonical(identity)),
            "logits": {"path": "logits.f32le", "shape": list(SHAPE), "dtype": SCHEMA["dtype"],
                       "layout": SCHEMA["layout"], "paths": list(PATHS),
                       "bytes": math.prod(SHAPE) * 4, "sha256": _sha(memoryview(logits).cast("B"))},
            "cache_checks": cache_records, "numerical": _summarize(logits)}


def _exclusive(path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    return os.fdopen(fd, "wb")


def run(native, backend, tokenizer, check, output_dir):
    """Execute exactly five steps.  A partial directory is retained, never resumed."""
    import numpy as np
    if not callable(check):
        raise TypeError("A zero-argument authorization/cancellation check is required")
    check()
    case(native, tokenizer)
    _validate_identity(backend.identity)
    if backend.stage != str(Path(tokenizer._granite_stage).resolve()):
        raise ValueError("Backend and tokenizer stages differ")
    # Freeze the full session identity before compute, without retaining a mutable alias.
    identity = _parse(_canonical(backend.identity))
    root = Path(output_dir)
    root.mkdir(mode=0o700)
    path = root / "logits.f32le"
    with _exclusive(path) as stream:
        next_step = 0

        def emit(step, row):
            nonlocal next_step
            if step != next_step:
                raise ValueError("Out-of-order diagnostic step")
            stream.write(memoryview(row).cast("B"))
            stream.flush()
            os.fsync(stream.fileno())
            next_step += 1

        cache_records = _collect(backend, check, emit)
        if next_step != STEPS or stream.tell() != math.prod(SHAPE) * 4:
            raise ValueError("Incomplete diagnostic logit file")
    if backend.identity != identity:
        raise ValueError("Native session identity changed during diagnostic")
    logits = np.frombuffer(_regular(path), dtype="<f4").reshape(SHAPE)
    evidence = _evidence(identity, logits, cache_records)
    check()
    with _exclusive(root / "evidence.json") as stream:
        stream.write(_canonical(evidence) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return evidence


def _regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Artifact must be a single-link regular file: " + path.name)
    return path.read_bytes()


def _parse(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _compare(actual, expected, key=""):
    """Only transcendentals/reductions get a documented cross-CPU FP64 tolerance."""
    if type(actual) is not type(expected):
        raise ValueError("Evidence type differs: " + key)
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Evidence fields differ: " + key)
        for name, value in expected.items():
            _compare(actual[name], value, name)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError("Evidence list length differs: " + key)
        for a, b in zip(actual, expected):
            _compare(a, b, key)
    elif isinstance(expected, float) and ("probability" in key or key == "total_variation"):
        if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=PROBABILITY_RTOL,
                                                       abs_tol=PROBABILITY_ATOL):
            raise ValueError("Evidence probability differs: " + key)
    elif actual != expected:
        raise ValueError("Evidence value differs: " + key)


def verify(output_dir):
    """Offline verification of complete official-case evidence; never load a model."""
    import numpy as np
    root = Path(output_dir)
    try:
        if root.is_symlink() or not root.is_dir() or {p.name for p in root.iterdir()} != {"logits.f32le", "evidence.json"}:
            raise ValueError("Incomplete or unexpected diagnostic artifacts")
        evidence = _parse(_regular(root / "evidence.json"))
        if not isinstance(evidence, dict):
            raise ValueError("Evidence must be a JSON object")
        _validate_identity(evidence["identity"])
        raw = _regular(root / "logits.f32le")
        if len(raw) != math.prod(SHAPE) * 4:
            raise ValueError("Incomplete or wrong-shaped logit bytes")
        logits = np.frombuffer(raw, dtype="<f4").reshape(SHAPE)
        expected = _evidence(evidence["identity"], logits, [_cache_record(i) for i in range(STEPS)])
        _compare(evidence, expected)
        return evidence
    except (OSError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("Invalid or incomplete diagnostic artifacts") from exc
