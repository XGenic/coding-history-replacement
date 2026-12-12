"""Unconstrained frozen sampling and non-study, format-agnostic runtime QA.

This module never loads a model. Only the host runner supplies an authenticated
runtime session. Calibration completions are diagnostics, never scientific rows.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import time

import numpy as np


SAMPLER_NUMPY_VERSION = "2.5.4"
MAX_NEW_TOKENS = 128
CALIBRATION_SCHEMA = "behavioral-generation-calibration-v1"
CALIBRATION_TEXT = "quiet stones rest beside a river.\n"
IDENTITY_FIELDS = ("evaluator", "problem_id", "b_id", "condition", "order", "label_layout")
_NORMALIZATION_ATOL = 3e-5
# Repeating an identical prefill should be stable. Native BF16 hidden states can
# differ between cached and full-prefix execution; compare full distributions,
# with both a log-probability and a probability-space bound, not sampled choices.
_TOLERANCES = {
    "independent_first": {"atol": 1e-5, "rtol": 1e-6, "total_variation": 1e-6},
    "cached_full_prefix": {"atol": 0.125, "rtol": 0.01, "total_variation": 0.02},
}
_PAYLOAD_KEYS = {"token_ids", "finish_reason", "text", "first_token", "first_logprob"}
_MEMORY_KEYS = {"allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes"}


def _json_sha256(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def _require_numpy():
    if np.__version__ != SAMPLER_NUMPY_VERSION:
        raise ValueError(f"Frozen sampling requires NumPy {SAMPLER_NUMPY_VERSION}")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}")
    return value


def _keys(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"Invalid {name} fields")


def _number(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError(f"Invalid {name}")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"Invalid {name}") from exc
    if not finite or value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid {name}")
    return value


def _policy(model_policy):
    if not isinstance(model_policy, dict):
        raise ValueError("Missing model policy")
    vocab = _integer(model_policy.get("vocab_size"), "vocab_size", 2)
    stops = model_policy.get("stop_ids")
    if not isinstance(stops, list) or not stops:
        raise ValueError("Missing native stop IDs")
    for token in stops:
        if _integer(token, "stop ID") >= vocab:
            raise ValueError("Stop ID outside actual output vocabulary")
    if stops != sorted(set(stops)):
        raise ValueError("Stop IDs must be sorted and unique")
    labels = model_policy.get("label_ids")
    _keys(labels, {"A", "B"}, "label IDs")
    for token in labels.values():
        if _integer(token, "label ID") >= vocab or token in stops:
            raise ValueError("Invalid native label ID")
    if labels["A"] == labels["B"]:
        raise ValueError("Label IDs are not distinct")
    return vocab, set(stops), labels


def _prompt_ids(prompt_ids, vocab):
    if not isinstance(prompt_ids, (list, tuple)) or not prompt_ids:
        raise ValueError("An untruncated nonempty prompt is required")
    for token in prompt_ids:
        if _integer(token, "prompt ID") >= vocab:
            raise ValueError("Prompt ID outside actual output vocabulary")


def _logprobs(state, vocab):
    values = state.logprobs()
    if not isinstance(values, np.ndarray) or values.dtype != np.float32 or values.shape != (vocab,):
        raise ValueError("Runtime must expose the complete current FP32 log-probability vector")
    if not np.isfinite(values).all() or np.max(values) > 0:
        raise ValueError("Nonfinite or positive runtime log probability")
    return values


def _weights(logprobs):
    weights = np.exp(logprobs.astype(np.float64))
    total = float(np.sum(weights, dtype=np.float64))
    if not math.isfinite(total) or total <= 0 or abs(total - 1.0) > _NORMALIZATION_ATOL:
        raise ValueError("Invalid full-vocabulary log-softmax normalization")
    return weights


def _inverse_cdf(logprobs, uniform):
    """Ascending-ID FP64 CDF, strict upper bound, including zero-weight tails."""
    if not 0 <= uniform < 1 or not math.isfinite(uniform):
        raise ValueError("Uniform draw is not in [0, 1)")
    weights = _weights(logprobs)
    cumulative = np.cumsum(weights, dtype=np.float64)
    total = float(cumulative[-1])
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid accumulated full-vocabulary weight")
    threshold = uniform * total
    token = int(np.searchsorted(cumulative, threshold, side="right"))
    if token == len(cumulative):
        # This is exclusively an endpoint multiplication-roundoff case. Never
        # choose a zero-weight padded/tail ID, and never clamp any other error.
        if threshold != total:
            raise ValueError("CDF overflow is not endpoint roundoff")
        token = len(weights) - 1 - int(np.argmax(weights[::-1] > 0))
    return token

def _piece(tokenizer, token, *, index=None):
    piece = tokenizer.convert_ids_to_tokens(token)
    if not isinstance(piece, str):
        location = "" if index is None else f" at generated index {index}"
        raise ValueError(f"Generated output ID {token}{location} has no native token piece")
    try:
        encoded = piece.encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("Native token piece is not reversible UTF-8") from exc
    return piece, base64.b64encode(encoded).decode("ascii")


def _decode(tokenizer, ids):
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not isinstance(text, str):
        raise ValueError("Native decoder did not return text")
    return text


def _first_token(tokenizer, token):
    piece, encoded = _piece(tokenizer, token, index=0)
    return {"id": token, "piece": piece, "piece_utf8_b64": encoded,
            "text": _decode(tokenizer, [token])}


def _completion(prompt_ids, tokenizer, backend, model_policy, seed, *, check, first_observer=None):
    vocab, stops, labels = _policy(model_policy)
    _prompt_ids(prompt_ids, vocab)
    rng = np.random.Generator(np.random.PCG64(seed))
    check()
    state = backend.begin(prompt_ids)
    try:
        generated = []
        first_token = first_logprob = None
        for index in range(MAX_NEW_TOKENS):
            check()
            values = _logprobs(state, vocab)
            if index == 0:
                # Save before advancing: backends may reuse their output buffer.
                first_logprob = {letter: float(values[token]) for letter, token in labels.items()}
                if first_observer is not None:
                    first_observer(values)
            token = _inverse_cdf(values, float(rng.random()))
            generated.append(token)
            if index == 0:
                first_token = _first_token(tokenizer, token)
            else:
                _piece(tokenizer, token, index=index)
            # EOS takes precedence even at token 128; never forward after it.
            if token in stops:
                finish_reason = "eos"
                break
            if index + 1 == MAX_NEW_TOKENS:
                finish_reason = "length"
                break
            check()
            state.advance(token)
            check()
        check()
        visible = generated[:-1] if finish_reason == "eos" else generated
        return {"token_ids": generated, "finish_reason": finish_reason,
                "text": _decode(tokenizer, visible), "first_token": first_token,
                "first_logprob": first_logprob}
    finally:
        state.close()


def generate(cell, prompt_ids, tokenizer, backend, model_policy, *, check):
    """One independent cell draw, with no repair, retry or label conditioning."""
    _require_numpy()
    if not isinstance(cell, dict) or any(not isinstance(cell.get(key), str) for key in IDENTITY_FIELDS):
        raise ValueError("Invalid six-field cell identity")
    material = "|".join(("behavioral-boundary-v1", *(cell[key] for key in IDENTITY_FIELDS), "0"))
    expected_seed = int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") & 0x7fffffffffffffff
    if _integer(cell.get("seed"), "cell seed") != expected_seed:
        raise ValueError("Cell seed differs from frozen independent stream")
    _, _, labels = _policy(model_policy)
    _prompt_ids(prompt_ids, model_policy["vocab_size"])
    if cell.get("letter_token_ids") != labels:
        raise ValueError("Frozen cell and authoritative native label IDs differ")
    limit = _integer(model_policy.get("max_position_embeddings"), "native context capacity", 1)
    if len(prompt_ids) + MAX_NEW_TOKENS > limit:
        raise ValueError("Native context cannot reserve the complete prompt plus 128 outputs")
    return _completion(prompt_ids, tokenizer, backend, model_policy, expected_seed, check=check)


def _synthetic(model_policy):
    vocab, stops, labels = _policy(model_policy)
    cycle = model_policy.get("calibration_token_ids")
    if not isinstance(cycle, list) or not cycle:
        raise ValueError("Missing pinned non-study synthetic token IDs")
    for token in cycle:
        if _integer(token, "synthetic token ID") >= vocab or token in stops:
            raise ValueError("Invalid non-study synthetic token ID")
    neutral = next((token for token in cycle if token not in labels.values()), None)
    if neutral is None:
        raise ValueError("No ordinary neutral teacher-forced calibration ID")
    return {"text": CALIBRATION_TEXT, "cycle_token_ids": list(cycle),
            "cycle_token_ids_sha256": _json_sha256(cycle), "teacher_forced_token_id": neutral}


def _synthetic_prompt(cycle, length):
    return (cycle * ((length + len(cycle) - 1) // len(cycle)))[:length]


def _calibration_seed(evaluator, case):
    material = f"{CALIBRATION_SCHEMA}|{evaluator}|{case}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") & 0x7fffffffffffffff


def _memory(value):
    _keys(value, _MEMORY_KEYS, "runtime memory")
    for key, count in value.items():
        _integer(count, key)
    if (value["allocated_bytes"] > value["reserved_bytes"]
            or value["peak_allocated_bytes"] < value["allocated_bytes"]
            or value["peak_reserved_bytes"] < value["reserved_bytes"]
            or value["peak_allocated_bytes"] > value["peak_reserved_bytes"]):
        raise ValueError("Inconsistent measured runtime memory")
    return value


def _undefined_tail_start(model_policy, vocab):
    start = _integer(model_policy.get("tokenizer_vocab_size"), "native tokenizer vocabulary size", 1)
    if start > vocab:
        raise ValueError("Native tokenizer vocabulary exceeds the model output vocabulary")
    return start


def _compare(reference, candidate, tolerance, *, context=None):
    difference = np.abs(candidate.astype(np.float64) - reference.astype(np.float64))
    scale = tolerance["atol"] + tolerance["rtol"] * np.abs(reference.astype(np.float64))
    left, right = _weights(reference), _weights(candidate)
    left /= np.sum(left, dtype=np.float64)
    right /= np.sum(right, dtype=np.float64)
    result = {"max_abs_logprob_delta": float(np.max(difference)),
              "max_scaled_logprob_error": float(np.max(difference / scale)),
              "total_variation": float(0.5 * np.sum(np.abs(left - right), dtype=np.float64))}
    _validate_comparison(result, tolerance, context=context)
    return result


def _validate_comparison(value, tolerance, *, context=None):
    _keys(value, {"max_abs_logprob_delta", "max_scaled_logprob_error", "total_variation"}, "numerical parity")
    for name, number in value.items():
        _number(number, name)
    if value["max_scaled_logprob_error"] > 1 or value["total_variation"] > tolerance["total_variation"]:
        if context is not None:
            evidence = {**context, "observed_metrics": value, "tolerances": tolerance}
            detail = json.dumps(evidence, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False, allow_nan=False)
            raise ValueError("Native runtime numerical parity gate failed: " + detail)
        raise ValueError("Native runtime numerical parity gate failed")


def _capacity(prompt, neutral, backend, vocab, *, check):
    check()
    before = _memory(backend.memory_stats())
    started = time.perf_counter()
    state = backend.begin(prompt)
    try:
        first = _logprobs(state, vocab).copy()
        _weights(first)
        check()
        prefill_seconds = time.perf_counter() - started
        update_started = time.perf_counter()
        for _ in range(MAX_NEW_TOKENS - 1):
            check()
            state.advance(neutral)
            values = _logprobs(state, vocab)
            _weights(values)
            check()
        last = values.copy()
        incremental_seconds = time.perf_counter() - update_started
    finally:
        state.close()
    wall_seconds = time.perf_counter() - started
    after = _memory(backend.memory_stats())
    return {"new_tokens": MAX_NEW_TOKENS, "incremental_updates": MAX_NEW_TOKENS - 1,
            "total_positions": len(prompt) + MAX_NEW_TOKENS,
            "prefill_seconds": prefill_seconds, "incremental_seconds": incremental_seconds,
            "wall_seconds": wall_seconds, "prefill_tokens_per_second": len(prompt) / prefill_seconds,
            "incremental_tokens_per_second": (MAX_NEW_TOKENS - 1) / incremental_seconds,
            "memory_before": before, "memory_after": after}, first, last


def calibrate(evaluator, tokenizer, backend, model_policy, max_prompt_tokens, *, check):
    """Exercise authentic runtime using only pinned ordinary synthetic IDs.

    The forced capacity benchmark is deliberately separate from unconstrained
    diagnostics: an early sampled EOS neither fails QA nor shortens capacity QA.
    """
    _require_numpy()
    vocab, _, _ = _policy(model_policy)
    _integer(max_prompt_tokens, "maximum prompt length", 17)
    limit = _integer(model_policy.get("max_position_embeddings"), "native context capacity", 1)
    if max_prompt_tokens + MAX_NEW_TOKENS > limit:
        raise ValueError("Native context capacity is below the frozen requirement")
    synthetic = _synthetic(model_policy)
    actual = tokenizer.encode(CALIBRATION_TEXT, add_special_tokens=False)
    if actual != synthetic["cycle_token_ids"]:
        raise ValueError("Native synthetic encoding differs from pinned non-study IDs")
    specials = set(getattr(tokenizer, "all_special_ids", ()))
    if any(token in specials for token in actual):
        raise ValueError("Synthetic calibration source contains a special token")
    for token in set(actual):
        _piece(tokenizer, token)
    neutral = synthetic["teacher_forced_token_id"]
    if not any(char.isalnum() for char in _decode(tokenizer, [neutral])):
        raise ValueError("Teacher-forced synthetic ID is not an ordinary neutral token")
    tail_start = _undefined_tail_start(model_policy, vocab)
    if any(tokenizer.convert_ids_to_tokens(token) is not None for token in range(tail_start, vocab)):
        raise ValueError("Native tokenizer does not have the authenticated undefined output tail")
    started = time.perf_counter()
    cases = {}
    for name, length in (("short", 16), ("long", max_prompt_tokens)):
        prompt = _synthetic_prompt(actual, length)
        capacity, first, cached = _capacity(prompt, neutral, backend, vocab, check=check)
        # Observe the original native distribution. Undefined IDs remain in its
        # CDF; this diagnostic never masks them or sets a success threshold.
        tail_mass = float(np.sum(np.exp(first[tail_start:].astype(np.float64)), dtype=np.float64))
        completed_capacity = {key: value["capacity"] for key, value in cases.items()}
        completed_capacity[name] = capacity
        failure_context = {"schema": "behavioral-generation-calibration-failure-v1",
                           "evaluator": evaluator, "case": name, "completed_capacity": completed_capacity,
                           "first_forward_undefined_tail_mass": tail_mass}
        parity = {}
        def observe(values):
            parity["independent_first"] = _compare(
                first, values, _TOLERANCES["independent_first"],
                context={**failure_context, "comparison": "independent_first"})
        seed = _calibration_seed(evaluator, name)
        sampled_started = time.perf_counter()
        payload = _completion(prompt, tokenizer, backend, model_policy, seed, check=check, first_observer=observe)
        sampled_seconds = time.perf_counter() - sampled_started
        unforced = {**payload, "seed": seed, "wall_seconds": sampled_seconds,
                    "tokens_per_second": len(payload["token_ids"]) / sampled_seconds}
        full_prefix = prompt + [neutral] * (MAX_NEW_TOKENS - 1)
        check()
        recompute_started = time.perf_counter()
        state = backend.begin(full_prefix)
        try:
            recomputed = _logprobs(state, vocab)
            parity["cached_full_prefix"] = _compare(
                cached, recomputed, _TOLERANCES["cached_full_prefix"],
                context={**failure_context, "comparison": "cached_full_prefix"})
            check()
        finally:
            state.close()
        recompute_seconds = time.perf_counter() - recompute_started
        cases[name] = {"prompt_tokens": length, "prompt_ids_sha256": _json_sha256(prompt),
                       "first_forward_undefined_tail_mass": tail_mass,
                       "capacity": capacity, "unforced": unforced, "parity": parity,
                       "cached_recompute": {"prompt_tokens": len(full_prefix), "wall_seconds": recompute_seconds,
                                            "prefill_tokens_per_second": len(full_prefix) / recompute_seconds}}
    receipt = {"schema": CALIBRATION_SCHEMA, "evaluator": evaluator, "max_prompt_tokens": max_prompt_tokens,
               "max_new_tokens": MAX_NEW_TOKENS, "vocab_size": vocab,
               "stop_ids": list(model_policy["stop_ids"]), "label_ids": dict(model_policy["label_ids"]),
               "max_position_embeddings": limit, "synthetic_source": synthetic,
               "undefined_tail_start_id": tail_start,
               "tolerances": {key: dict(value) for key, value in _TOLERANCES.items()},
               "cases": cases, "wall_seconds": time.perf_counter() - started}
    validate_calibration(evaluator, model_policy, max_prompt_tokens, receipt)
    return receipt


def _validate_payload(payload, vocab, stops):
    _keys(payload, _PAYLOAD_KEYS, "diagnostic completion")
    ids = payload["token_ids"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_NEW_TOKENS:
        raise ValueError("Invalid diagnostic output count")
    for token in ids:
        if _integer(token, "diagnostic output ID") >= vocab:
            raise ValueError("Diagnostic ID outside output vocabulary")
    if any(token in stops for token in ids[:-1]):
        raise ValueError("Diagnostic continued beyond first native stop ID")
    reason = "eos" if ids[-1] in stops else "length"
    if payload["finish_reason"] != reason or (reason == "length" and len(ids) != MAX_NEW_TOKENS):
        raise ValueError("Diagnostic stop/cap inconsistency")
    first = payload["first_token"]
    _keys(first, {"id", "piece", "piece_utf8_b64", "text"}, "diagnostic first token")
    if type(first["id"]) is not int or first["id"] != ids[0]:
        raise ValueError("Diagnostic first ID differs from raw output")
    if not all(isinstance(first[key], str) for key in ("piece", "piece_utf8_b64", "text")):
        raise ValueError("Missing lossless diagnostic piece")
    if base64.b64encode(first["piece"].encode("utf-8")).decode("ascii") != first["piece_utf8_b64"]:
        raise ValueError("Diagnostic native piece bytes differ")
    if not isinstance(payload["text"], str) or (len(ids) == 1 and reason == "eos" and payload["text"] != ""):
        raise ValueError("Invalid diagnostic completion text")
    probabilities = payload["first_logprob"]
    _keys(probabilities, {"A", "B"}, "diagnostic first log probabilities")
    for value in probabilities.values():
        if type(value) not in (int, float) or not math.isfinite(value) or value > 0:
            raise ValueError("Invalid diagnostic raw first log probability")
    if sum(math.exp(value) for value in probabilities.values()) > 1 + _NORMALIZATION_ATOL:
        raise ValueError("Diagnostic A/B evidence is not full-vocabulary normalized")


def _rate(value, count, seconds, name):
    _number(value, name, positive=True)
    if not math.isclose(value, count / seconds, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"Inconsistent measured {name}")


def validate_calibration(evaluator, model_policy, max_prompt_tokens, receipt):
    """Strict CPU-only receipt gate; never opens a model or interprets choices."""
    vocab, stops, labels = _policy(model_policy)
    _integer(max_prompt_tokens, "maximum prompt length", 17)
    limit = _integer(model_policy.get("max_position_embeddings"), "native context capacity", 1)
    if max_prompt_tokens + MAX_NEW_TOKENS > limit:
        raise ValueError("Insufficient native model capacity")
    _keys(receipt, {"schema", "evaluator", "max_prompt_tokens", "max_new_tokens", "vocab_size", "stop_ids",
                    "label_ids", "max_position_embeddings", "synthetic_source", "tolerances", "cases", "wall_seconds",
                    "undefined_tail_start_id"},
          "calibration receipt")
    expected = {"schema": CALIBRATION_SCHEMA, "evaluator": evaluator, "max_prompt_tokens": max_prompt_tokens,
                "max_new_tokens": MAX_NEW_TOKENS, "vocab_size": vocab, "stop_ids": model_policy["stop_ids"],
                "label_ids": labels, "max_position_embeddings": limit, "synthetic_source": _synthetic(model_policy),
                "undefined_tail_start_id": _undefined_tail_start(model_policy, vocab),
                "tolerances": _TOLERANCES}
    for name, value in expected.items():
        if receipt[name] != value or _json_sha256(receipt[name]) != _json_sha256(value):
            raise ValueError(f"Calibration {name} differs from frozen policy")
    _keys(receipt["cases"], {"short", "long"}, "calibration cases")
    total_seconds = 0.0
    for name, length in (("short", 16), ("long", max_prompt_tokens)):
        case = receipt["cases"][name]
        _keys(case, {"prompt_tokens", "prompt_ids_sha256", "capacity", "unforced", "parity", "cached_recompute",
                     "first_forward_undefined_tail_mass"}, "calibration case")
        prompt = _synthetic_prompt(expected["synthetic_source"]["cycle_token_ids"], length)
        if type(case["prompt_tokens"]) is not int or case["prompt_tokens"] != length or case["prompt_ids_sha256"] != _json_sha256(prompt):
            raise ValueError("Calibration did not use the complete pinned synthetic input")
        tail_mass = _number(case["first_forward_undefined_tail_mass"], "undefined-tail probability mass")
        if tail_mass > 1 + _NORMALIZATION_ATOL or (expected["undefined_tail_start_id"] == vocab and tail_mass != 0):
            raise ValueError("Invalid native undefined-tail probability mass")
        capacity = case["capacity"]
        _keys(capacity, {"new_tokens", "incremental_updates", "total_positions", "prefill_seconds", "incremental_seconds",
                         "wall_seconds", "prefill_tokens_per_second", "incremental_tokens_per_second", "memory_before", "memory_after"}, "capacity benchmark")
        for field, count in (("new_tokens", MAX_NEW_TOKENS), ("incremental_updates", MAX_NEW_TOKENS - 1),
                             ("total_positions", length + MAX_NEW_TOKENS)):
            if type(capacity[field]) is not int or capacity[field] != count:
                raise ValueError("Capacity benchmark did not exercise all 128 output positions")
        for field in ("prefill_seconds", "incremental_seconds", "wall_seconds"):
            _number(capacity[field], field, positive=True)
        if capacity["wall_seconds"] < capacity["prefill_seconds"] + capacity["incremental_seconds"]:
            raise ValueError("Capacity wall time excludes measured work")
        _rate(capacity["prefill_tokens_per_second"], length, capacity["prefill_seconds"], "prefill throughput")
        _rate(capacity["incremental_tokens_per_second"], MAX_NEW_TOKENS - 1, capacity["incremental_seconds"], "incremental throughput")
        before, after = _memory(capacity["memory_before"]), _memory(capacity["memory_after"])
        if any(after[key] < before[key] for key in ("peak_allocated_bytes", "peak_reserved_bytes")):
            raise ValueError("Runtime peak memory counters regressed")
        unforced = case["unforced"]
        _keys(unforced, _PAYLOAD_KEYS | {"seed", "wall_seconds", "tokens_per_second"}, "unforced diagnostic")
        _validate_payload({key: unforced[key] for key in _PAYLOAD_KEYS}, vocab, stops)
        if type(unforced["seed"]) is not int or unforced["seed"] != _calibration_seed(evaluator, name):
            raise ValueError("Diagnostic seed is not independently pinned")
        _number(unforced["wall_seconds"], "sample wall time", positive=True)
        _rate(unforced["tokens_per_second"], len(unforced["token_ids"]), unforced["wall_seconds"], "sample throughput")
        _keys(case["parity"], _TOLERANCES, "parity diagnostics")
        for comparison, tolerance in _TOLERANCES.items():
            _validate_comparison(case["parity"][comparison], tolerance)
        recompute = case["cached_recompute"]
        _keys(recompute, {"prompt_tokens", "wall_seconds", "prefill_tokens_per_second"}, "cached full-prefix recompute")
        if type(recompute["prompt_tokens"]) is not int or recompute["prompt_tokens"] != length + MAX_NEW_TOKENS - 1:
            raise ValueError("Cached parity was not recomputed at the full capacity prefix")
        _number(recompute["wall_seconds"], "recompute wall time", positive=True)
        _rate(recompute["prefill_tokens_per_second"], recompute["prompt_tokens"], recompute["wall_seconds"], "recompute throughput")
        total_seconds += capacity["wall_seconds"] + unforced["wall_seconds"] + recompute["wall_seconds"]
    _number(receipt["wall_seconds"], "calibration wall time", positive=True)
    if receipt["wall_seconds"] < total_seconds:
        raise ValueError("Calibration wall time excludes measured cases")
