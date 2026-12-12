"""CPU-only intake of independently pinned behavioral generation returns.

Canonical invocation (all three pins must come from outside the returned files)::

    python -I -B validator.py --stage STAGE --run-dir RUN \
        --expect-stage-sha256 HEX --expect-approval-sha256 HEX \
        --expect-return-sha256 HEX


After downloading both run directories (approval.json, receipt.json, rows.jsonl),
use ``--calibration-run-dir LOCAL_CALIBRATION`` if the science approval's original
absolute calibration directory is unavailable. This changes only where those
independently pinned bytes are read, never the approved paths or authorization.
``validate_return`` authenticates bytes before loading bundle sources. Its
``outcomes`` are the six identity fields plus the frozen parser's outcome, ready
for ``analysis_plan.analyze(plan['cells'], result['outcomes'])``. It does not run
that analysis. Missing/operationally invalid data are never parsed as NO_ANSWER.

The trust root is the independently obtained pins, not this host's claims. The
verifier checks authenticated IDs, native decodes and metadata; it cannot prove
honest GPU arithmetic on a hostile host, does not rerun a model, and does not
establish provider billing/termination from process cleanup.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys


KEY_FIELDS = ("evaluator", "problem_id", "b_id", "condition", "order", "label_layout")
EVALUATORS = ("qwen", "ministral")
OUTCOMES = ("KEEP", "SWITCH", "NO_ANSWER")
PARENT_SHA256 = "95d20f72dd795bb56ff460d78cc5f371decae9a16c835df9364d71f5fb0310aa"
PLAN_SHA256 = "14935d004f40caf59ee4f42d448eb95c5a2227ec2b51ff37737fbeaef1d94123"
MIN_PROVIDER_SLACK_SECONDS = 60
# A+B can exceed one by a few ulps after FP32 log_softmax, not by an arbitrary
# renormalization. No conditional A/B probabilities are accepted or produced.
MASS_ROUNDOFF = 2e-7
ROW_FIELDS = set(KEY_FIELDS) | {
    "seed", "prompt_sha256", "token_ids_sha256", "session_sha256",
    "token_ids", "finish_reason", "text", "first_token", "first_logprob",
}
RECEIPT_FIELDS = {
    "schema", "stage_sha256", "approval_sha256", "mode", "status", "sessions",
    "rows_sha256", "completed_cells", "attempted_cells", "wall_seconds", "operations",
}


def _exact(value, fields, name):
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError(f"{name}: wrong object fields")
    return value


def _string(value, name):
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{name}: expected nonempty unpadded string")
    return value


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name}: invalid integer")
    return value


def _number(value, name, minimum=0, positive=False):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name}: expected finite non-boolean number")
    if value < minimum or (positive and value <= minimum):
        raise ValueError(f"{name}: number outside bounds")
    return value


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name}: expected boolean")
    return value


def _digest(value, name):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name}: expected lowercase SHA256")
    return value


def _utc(value, name):
    if type(value) is not str or re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", value) is None:
        raise ValueError(f"{name}: expected UTC RFC3339 timestamp")
    try:
        return datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError(f"{name}: invalid UTC timestamp") from error


def _compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def _json(raw, name):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON number")))
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError(f"{name}: malformed JSON: {error}") from error


def _read_file(path):
    path = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError(f"not a regular file: {path.name}")
            return handle.read()
    except OSError as error:
        raise ValueError(f"cannot read regular file: {path.name}") from error


def _pinned_json(path, pin):
    _digest(pin, str(Path(path).name) + " external pin")
    raw = _read_file(path)
    if _sha(raw) != pin:
        raise ValueError(f"{Path(path).name}: external SHA256 mismatch")
    return _json(raw, str(Path(path).name))


def _bootstrap_release(stage, stage_pin):
    """Authenticate release source before executing it, including under -I."""
    stage = Path(stage)
    freeze = _pinned_json(stage / "freeze.json", stage_pin)
    if type(freeze) is not dict or type(freeze.get("files")) is not dict:
        raise ValueError("stage freeze lacks file commitments")
    record = freeze["files"].get("release.py")
    if type(record) is not dict:
        raise ValueError("stage freeze lacks release.py")
    raw = _read_file(stage / "release.py")
    if _sha(raw) != record.get("sha256") or len(raw) != record.get("size"):
        raise ValueError("release.py: frozen bytes mismatch")
    name = "_behavioral_release_" + stage_pin
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    module.__file__ = str(stage / "release.py")
    # Execute the very bytes hashed above; do not reopen through an import hook.
    sys.modules[name] = module
    try:
        exec(compile(raw, module.__file__, "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _load_verified(stage, stage_pin):
    release = _bootstrap_release(stage, stage_pin)
    freeze = release.verify_bundle(stage, stage_pin)
    release.verify_runtime(stage, freeze)
    if freeze.get("parent_freeze_sha256") != PARENT_SHA256:
        raise ValueError("wrong original behavioral boundary freeze")
    if _sha(_read_file(Path(stage) / "plan.json")) != PLAN_SHA256:
        raise ValueError("plan differs from the exact original 736-cell plan")
    modules = {name: release.load_module(stage, name, freeze)
               for name in ("parser", "runtime", "engine")}
    return freeze, modules


def validate_approval(approval, stage_sha256):
    """Validate the public CPU-checkable authorization shape and cost envelope.

    This does not authorize a host or validate the current clock/host identity;
    those are execution-time runner gates. A return also binds the approval's
    independently supplied byte hash and the actual operation timestamps.
    """
    _digest(stage_sha256, "stage pin")
    _exact(approval, {
        "schema", "stage_sha256", "mode", "approval_id", "created_utc", "not_before_utc",
        "expires_utc", "host", "paths", "budget", "limits", "supervision", "calibration",
    }, "approval")
    if approval["schema"] != "behavioral-generation-approval-v1" or approval["stage_sha256"] != stage_sha256:
        raise ValueError("approval: schema/stage mismatch")
    if approval["mode"] not in ("calibration", "science"):
        raise ValueError("approval: invalid mode")
    _string(approval["approval_id"], "approval_id")
    times = {key: _utc(approval[key], key) for key in ("created_utc", "not_before_utc", "expires_utc")}
    if not times["created_utc"] <= times["not_before_utc"] < times["expires_utc"]:
        raise ValueError("approval: unordered authorization window")
    host = _exact(approval["host"], {"hostname", "machine_id_sha256", "gpu_uuid", "gpu_name"}, "host")
    for key in ("hostname", "gpu_uuid", "gpu_name"):
        _string(host[key], "host." + key)
    _digest(host["machine_id_sha256"], "host.machine_id_sha256")
    paths = _exact(approval["paths"], {"stage", "run_dir", "python", "python_realpath"}, "paths")
    for key, value in paths.items():
        if not Path(_string(value, "paths." + key)).is_absolute():
            raise ValueError("approval paths must be absolute")
    budget = _exact(approval["budget"], {"currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc", "cap"}, "budget")
    _string(budget["currency"], "budget.currency")
    rate = _number(budget["all_in_hourly_rate"], "hourly rate", positive=True)
    accrued = _number(budget["accrued_spend"], "accrued spend")
    cap = _number(budget["cap"], "budget cap", positive=True)
    as_of = _utc(budget["as_of_utc"], "budget.as_of_utc")
    if accrued >= cap or as_of > times["created_utc"]:
        raise ValueError("approval: invalid accrued cost basis")
    limits = _exact(approval["limits"], {"wall_seconds", "kill_utc", "provider_deadline_utc", "max_gpu_temperature_c", "min_free_disk_bytes"}, "limits")
    _number(limits["wall_seconds"], "wall limit", positive=True)
    _number(limits["max_gpu_temperature_c"], "thermal limit", positive=True)
    _integer(limits["min_free_disk_bytes"], "disk reserve")
    kill = _utc(limits["kill_utc"], "kill_utc")
    provider = _utc(limits["provider_deadline_utc"], "provider_deadline_utc")
    if not times["expires_utc"] <= kill <= provider:
        raise ValueError("approval: unordered kill/provider deadlines")
    if (provider - kill).total_seconds() < MIN_PROVIDER_SLACK_SECONDS:
        raise ValueError("approval: provider deadline requires at least 60 seconds cleanup/export slack")
    projected = accrued + rate * (provider - as_of).total_seconds() / 3600
    if not math.isfinite(projected) or projected > cap:
        raise ValueError("approval: conservative provider-deadline cost exceeds cap")
    supervision = _exact(approval["supervision"], {"operator", "provider_stop_owner", "accounting_owner", "disconnect_safe"}, "supervision")
    for key in ("operator", "provider_stop_owner", "accounting_owner"):
        _string(supervision[key], "supervision." + key)
    if supervision["disconnect_safe"] is not True:
        raise ValueError("approval requires disconnect-safe supervision")
    calibration = approval["calibration"]
    if approval["mode"] == "calibration":
        if calibration is not None:
            raise ValueError("calibration approval cannot reference science/calibration returns")
    else:
        _exact(calibration, {"run_dir", "approval_sha256", "return_sha256"}, "calibration reference")
        if not Path(_string(calibration["run_dir"], "calibration.run_dir")).is_absolute():
            raise ValueError("calibration run_dir must be absolute")
        for key in ("approval_sha256", "return_sha256"):
            _digest(calibration[key], "calibration." + key)


def _uuid(value):
    return _string(value, "GPU UUID").lower().removeprefix("gpu-")


def validate_device(identity, approval):
    """Bind the measured native CUDA device to the independently approved GPU."""
    device = identity.get("device")
    if type(device) is not dict:
        raise ValueError("session lacks measured CUDA device")
    if (_uuid(device.get("uuid")) != _uuid(approval["host"]["gpu_uuid"])
            or device.get("name") != approval["host"]["gpu_name"]):
        raise ValueError("session CUDA device differs from independently approved UUID/name")


def validate_calibrated_host(prior_host, current_host):
    """Require the approved science deployment to match calibrated hardware."""
    if (any(current_host[field] != prior_host[field] for field in ("hostname", "machine_id_sha256", "gpu_name"))
            or _uuid(current_host["gpu_uuid"]) != _uuid(prior_host["gpu_uuid"])):
        raise ValueError("science requires the same calibrated approved host/GPU regime")


def _close_number(actual, expected, name):
    _number(actual, name)
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError(name + ": accounting mismatch")


def _validate_operations(receipt, approval):
    operations = _exact(receipt["operations"], {
        "attempt_id", "controller_pid", "worker_pid", "watchdog_pid", "started_utc", "ended_utc",
        "reason", "loaded_model", "released", "valid_prefix", "accrued_spend", "estimated_total_spend",
        "cleanup", "supervision", "cost_basis", "measurements",
    }, "operations")
    violations = []
    _string(operations["attempt_id"], "attempt_id")
    pids = [_integer(operations[key], key, 1) for key in ("controller_pid", "worker_pid", "watchdog_pid")]
    if len(set(pids)) != 3:
        raise ValueError("operations requires distinct controller/worker/watchdog processes")
    start = _utc(operations["started_utc"], "started_utc")
    end = _utc(operations["ended_utc"], "ended_utc")
    if end < start:
        raise ValueError("operations: negative elapsed time")
    if not _utc(approval["not_before_utc"], "not_before_utc") <= start < _utc(approval["expires_utc"], "expires_utc"):
        violations.append({"category": "timing", "code": "start_outside_approval_window",
                           "started_utc": operations["started_utc"],
                           "not_before_utc": approval["not_before_utc"], "expires_utc": approval["expires_utc"]})
    elapsed = (end - start).total_seconds()
    wall = _number(receipt["wall_seconds"], "wall_seconds")
    if abs(wall - elapsed) > 1:
        raise ValueError("operations: wall time disagrees with actual timestamps")
    limit = approval["limits"]
    if elapsed > limit["wall_seconds"]:
        violations.append({"category": "timing", "code": "wall_limit_exceeded",
                           "overrun_seconds": elapsed - limit["wall_seconds"]})
    for field, code in (("kill_utc", "kill_deadline_exceeded"), ("provider_deadline_utc", "provider_deadline_exceeded")):
        overrun = (end - _utc(limit[field], field)).total_seconds()
        if overrun > 0:
            violations.append({"category": "timing", "code": code, "overrun_seconds": overrun})
    _string(operations["reason"], "operations.reason")
    if (operations["reason"] == "completed") != (receipt["status"] == "complete"):
        raise ValueError("operations: completion status/reason mismatch")
    if operations["loaded_model"] is not None and operations["loaded_model"] not in EVALUATORS:
        raise ValueError("operations: foreign loaded model")
    released = _boolean(operations["released"], "released")
    if _integer(operations["valid_prefix"], "valid_prefix", 0, 736) != receipt["completed_cells"]:
        raise ValueError("operations: valid prefix/completed count mismatch")
    cleanup = _exact(operations["cleanup"], {"worker_reaped", "gpu_lock_released", "provider_stop_confirmed", "billing_stop_confirmed"}, "cleanup")
    for key, value in cleanup.items():
        _boolean(value, "cleanup." + key)
    if cleanup["worker_reaped"] != released or (cleanup["gpu_lock_released"] and not released):
        raise ValueError("operations: inconsistent process/lock cleanup")
    if cleanup["provider_stop_confirmed"] or cleanup["billing_stop_confirmed"]:
        raise ValueError("return cannot claim provider/billing stop from process cleanup")
    if receipt["status"] == "complete" and not (released and cleanup["gpu_lock_released"]):
        raise ValueError("complete return lacks process/lock cleanup")
    supervision = _exact(operations["supervision"], {"controller", "watchdog", "thermal_monitor", "gpu_uuid"}, "operations supervision")
    expected_supervision = {"controller": "detached-session", "watchdog": "independent-process", "thermal_monitor": "nvidia-smi", "gpu_uuid": approval["host"]["gpu_uuid"]}
    if supervision != expected_supervision:
        raise ValueError("operations supervision differs from approved execution")
    budget = approval["budget"]
    _close_number(operations["accrued_spend"], budget["accrued_spend"], "accrued_spend")
    cost = _exact(operations["cost_basis"], {"currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc", "accounted_until_utc", "projected_provider_deadline_spend"}, "cost basis")
    for key in ("currency", "as_of_utc"):
        if cost[key] != budget[key]:
            raise ValueError("operations: cost basis differs from approval")
    for key in ("all_in_hourly_rate", "accrued_spend"):
        _close_number(cost[key], budget[key], "cost_basis." + key)
    if cost["accounted_until_utc"] != operations["ended_utc"]:
        raise ValueError("operations: accounting does not cover return timestamp")
    as_of = _utc(budget["as_of_utc"], "as_of_utc")
    estimated = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (end - as_of).total_seconds() / 3600
    projected = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (_utc(limit["provider_deadline_utc"], "provider_deadline_utc") - as_of).total_seconds() / 3600
    _close_number(operations["estimated_total_spend"], estimated, "estimated_total_spend")
    _close_number(cost["projected_provider_deadline_spend"], projected, "projected_provider_deadline_spend")
    if estimated > budget["cap"]:
        violations.append({"category": "accounting", "code": "cost_cap_exceeded",
                           "currency": budget["currency"], "overrun": estimated - budget["cap"]})
    measurements = _exact(operations["measurements"], {"peak_gpu_memory_mib", "peak_gpu_temperature_c", "gpu_samples"}, "measurements")
    samples = _integer(measurements["gpu_samples"], "gpu_samples")
    for key in ("peak_gpu_memory_mib", "peak_gpu_temperature_c"):
        if measurements[key] is not None:
            _integer(measurements[key], key)
    if samples == 0 and any(measurements[key] is not None for key in ("peak_gpu_memory_mib", "peak_gpu_temperature_c")):
        raise ValueError("operations: measurements without samples")
    if samples > 0 and any(measurements[key] is None for key in ("peak_gpu_memory_mib", "peak_gpu_temperature_c")):
        raise ValueError("operations: samples lack measurements")
    if receipt["status"] == "complete" and samples == 0:
        raise ValueError("complete return lacks independent GPU monitoring")
    if (measurements["peak_gpu_temperature_c"] is not None
            and measurements["peak_gpu_temperature_c"] > limit["max_gpu_temperature_c"]):
        violations.append({"category": "safety", "code": "thermal_limit_exceeded",
                           "overrun_c": measurements["peak_gpu_temperature_c"] - limit["max_gpu_temperature_c"]})
    if receipt["status"] == "complete" and violations:
        raise ValueError("complete return violates approved operational bounds: " +
                         ", ".join(value["code"] for value in violations))
    return violations


def _key(row):
    values = tuple(row.get(field) for field in KEY_FIELDS)
    if any(type(value) is not str or not value or value.strip() != value for value in values):
        raise ValueError("row: malformed six-field cell identity")
    return values


def _piece(tokenizer, token_id):
    piece = tokenizer.convert_ids_to_tokens(token_id)
    if type(piece) is not str:
        raise ValueError("undefined native token piece (including padded logits IDs)")
    # Some native decoders silently omit padded or unmapped IDs. Require a real
    # reversible native ID/piece mapping instead; decoded U+FFFD itself is valid.
    if tokenizer.convert_tokens_to_ids(piece) != token_id:
        raise ValueError("native token piece does not map back to generated ID")
    try:
        raw = piece.encode("utf-8")
    except UnicodeError as error:
        raise ValueError("native token piece lacks reversible UTF8 representation") from error
    return piece, base64.b64encode(raw).decode("ascii")


def _decode(tokenizer, ids):
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if type(text) is not str:
        raise ValueError("native tokenizer did not decode to text")
    return text


def validate_payload(payload, tokenizer, model_policy):
    """Parser-free preappend validation of the five raw engine payload fields."""
    _exact(payload, {"token_ids", "finish_reason", "text", "first_token", "first_logprob"}, "engine payload")
    _validate_payload(payload, tokenizer, model_policy)


def _validate_payload(row, tokenizer, model):
    ids = row["token_ids"]
    if type(ids) is not list or not 1 <= len(ids) <= 128:
        raise ValueError("row: generated IDs must have length 1..128")
    vocab = _integer(model["vocab_size"], "vocab_size", 1)
    for token_id in ids:
        _integer(token_id, "generated token ID", 0, vocab - 1)
        _piece(tokenizer, token_id)
    stops = model["stop_ids"]
    if type(stops) is not list or not stops or any(type(value) is not int or not 0 <= value < vocab for value in stops) or stops != sorted(set(stops)):
        raise ValueError("policy: invalid authenticated native stop IDs")
    terminal = ids[-1] in stops
    if any(token_id in stops for token_id in ids[:-1]):
        raise ValueError("row: generation continued after native stop ID")
    finish = "eos" if terminal else "length"
    if row["finish_reason"] != finish or (not terminal and len(ids) != 128):
        raise ValueError("row: native stop/cap/finish_reason inconsistency")
    text_ids = ids[:-1] if terminal else ids
    if type(row["text"]) is not str or row["text"] != _decode(tokenizer, text_ids):
        raise ValueError("row: completion differs from exact terminal-only native decode")
    first = _exact(row["first_token"], {"id", "piece", "piece_utf8_b64", "text"}, "first_token")
    _integer(first["id"], "first token ID", 0, vocab - 1)
    piece, encoded = _piece(tokenizer, ids[0])
    if first != {"id": ids[0], "piece": piece, "piece_utf8_b64": encoded, "text": _decode(tokenizer, ids[:1])}:
        raise ValueError("row: first token witness differs from native ID/piece/bytes/decode")
    logs = _exact(row["first_logprob"], {"A", "B"}, "first_logprob")
    probabilities = []
    for label in ("A", "B"):
        value = logs[label]
        _number(value, "first-forward log probability", minimum=-math.inf)
        try:
            fp32 = struct.unpack("!f", struct.pack("!f", value))[0]
        except (OverflowError, struct.error) as error:
            raise ValueError("row: first-forward log probability is not FP32") from error
        if fp32 != value:
            raise ValueError("row: first-forward log probability is not a raw FP32 value")
        if value > 0:
            raise ValueError("row: first-forward log probabilities must be nonpositive")
        probabilities.append(math.exp(value))
    if math.fsum(probabilities) > 1 + MASS_ROUNDOFF:
        raise ValueError("row: first-forward A/B probability mass exceeds full vocabulary")


def _verify_prompts(stage, cells, tokenizers, policy):
    """Independently bind native token IDs, never regenerate a prompt/template."""
    maximum = {evaluator: 0 for evaluator in EVALUATORS}
    with open(Path(stage) / "prompts.jsonl", "rb") as handle:
        for index, cell in enumerate(cells):
            raw = handle.readline()
            if not raw.endswith(b"\n"):
                raise ValueError("prompts: missing or unterminated original prompt row")
            prompt = _exact(_json(raw, "prompt"), {"text"}, "prompt")["text"]
            if type(prompt) is not str:
                raise ValueError("prompt text must be a string")
            ref = cell["prompt_ref"]
            encoded = prompt.encode("utf-8")
            if (_sha(encoded) != ref["prompt_sha256"] or len(prompt) != ref["chars"] or len(encoded) != ref["utf8_bytes"]):
                raise ValueError("prompt differs from original exact text commitment")
            evaluator = cell["evaluator"]
            tokenizer = tokenizers[evaluator]
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if type(ids) is not list or any(type(value) is not int for value in ids):
                raise ValueError("native prompt encoding did not return integer token IDs")
            if len(ids) != ref["n_tokens"] or _sha(_compact(ids)) != ref["token_ids_sha256"]:
                raise ValueError("prompt differs from original native token IDs")
            model = policy["models"][evaluator]
            labels = cell["letter_token_ids"]
            if labels != model["label_ids"] or labels["A"] == labels["B"]:
                raise ValueError("policy differs from frozen boundary A/B IDs")
            for label, token_id in labels.items():
                _integer(token_id, "label ID", 0, model["vocab_size"] - 1)
                if tokenizer.encode(label, add_special_tokens=False) != [token_id] or _decode(tokenizer, [token_id]) != label:
                    raise ValueError("native label ID differs from exact original A/B label")
            maximum[evaluator] = max(maximum[evaluator], len(ids))
        if handle.read(1):
            raise ValueError("prompts: extra rows outside original plan")
    return maximum


def _coverage(cells, outcomes):
    planned = {_key(cell) for cell in cells}
    observed = {_key(row): row["outcome"] for row in outcomes}
    missing = sorted(planned - observed.keys())
    pairs = {key[1:3] for key in planned}
    problems = {key[1] for key in planned}
    missing_pairs = {key[1:3] for key in missing}
    missing_problems = {key[1] for key in missing}
    return {
        "planned_cells": len(planned), "completed_cells": len(observed), "missing_cells": len(missing),
        "planned_pairs": len(pairs), "complete_pairs": len(pairs - missing_pairs),
        "planned_problems": len(problems), "complete_problems": len(problems - missing_problems),
        "outcome_counts": {outcome: sum(value == outcome for value in observed.values()) for outcome in OUTCOMES},
        "missing": [dict(zip(KEY_FIELDS, key)) for key in missing],
    }


def _diagnostics(cells, observations):
    """Descriptive planned-weight point summaries only; never scientific inference."""
    pair_counts = Counter(problem for problem, _ in {(_key(cell)[1], _key(cell)[2]) for cell in cells})
    problem_count = len(pair_counts)
    result = {}
    for evaluator in EVALUATORS:
        arms = {}
        for condition in ("native_full", "neutral_full"):
            scopes = {}
            for scope in ("overall", "cur_first_AB", "cur_first_BA", "alt_first_AB", "alt_first_BA"):
                selected = [(cell, row, parsed) for cell, row, parsed in observations
                            if cell["evaluator"] == evaluator and cell["condition"] == condition
                            and (scope == "overall" or scope == cell["order"] + "_" + cell["label_layout"])]
                slots = 4 if scope == "overall" else 1
                joint = {first: {outcome: 0.0 for outcome in OUTCOMES} for first in ("KEEP", "SWITCH", "nonlabel")}
                reasons = Counter()
                strictness = Counter()
                first_events = Counter()
                finish_joint = {}
                means = {"A": 0.0, "B": 0.0, "other": 0.0}
                masses = []
                for cell, row, parsed in selected:
                    weight = 1 / (problem_count * pair_counts[cell["problem_id"]] * slots)
                    pa, pb = (math.exp(row["first_logprob"][letter]) for letter in ("A", "B"))
                    mass = pa + pb
                    for letter, probability in (("A", pa), ("B", pb), ("other", max(0.0, 1 - mass))):
                        means[letter] += weight * probability
                    masses.append((mass, Fraction(1, problem_count * pair_counts[cell["problem_id"]] * slots)))
                    token_id = row["token_ids"][0]
                    label_ids = cell["letter_token_ids"]
                    letter = next((letter for letter, value in label_ids.items() if value == token_id), None)
                    if letter is None:
                        first = "nonlabel"
                        subtype = "terminal" if len(row["token_ids"]) == 1 and row["finish_reason"] == "eos" else "whitespace" if row["first_token"]["text"] and row["first_token"]["text"].isspace() else "remaining"
                        first_events[subtype] += weight
                    else:
                        first = "KEEP" if letter == cell["keep_letter"] else "SWITCH"
                        first_events[letter] += weight
                    joint[first][parsed["outcome"]] += weight
                    reasons[parsed["reason"]] += weight
                    strictness["strict" if parsed["strict"] else "tolerant_only" if parsed["outcome"] != "NO_ANSWER" else "NO_ANSWER"] += weight
                    name = row["finish_reason"] + ":" + parsed["outcome"] + ":" + parsed["reason"]
                    finish_joint[name] = finish_joint.get(name, 0.0) + weight
                cumulative = Fraction(0)
                median = None
                for mass, weight in sorted(masses):
                    cumulative += weight
                    if cumulative >= Fraction(1, 2):
                        median = mass
                        break
                scopes[scope] = {
                    "planned_cells": len(selected), "probability_mass_mean": means,
                    "A_plus_B_mass_mean": means["A"] + means["B"], "A_plus_B_mass_weighted_median": median,
                    "first_event_rates": {key: first_events[key] for key in ("A", "B", "terminal", "whitespace", "remaining")},
                    "first_A_plus_B_rate": first_events["A"] + first_events["B"],
                    "first_to_final": joint,
                    "nonlabel_to_valid_final": joint["nonlabel"]["KEEP"] + joint["nonlabel"]["SWITCH"],
                    "strictness_rates": {key: strictness[key] for key in ("strict", "tolerant_only", "NO_ANSWER")},
                    "parser_reason_rates": dict(sorted(reasons.items())),
                    "finish_outcome_reason_rates": dict(sorted(finish_joint.items())),
                    "length_rate": math.fsum(value for key, value in finish_joint.items() if key.startswith("length:")),
                }
            arms[condition] = scopes
        result[evaluator] = arms
    return {"role": "descriptive_only", "weighting": "equal_problem_then_pair_then_slot", "models": result}


def validate_return(stage, run_dir, *, expect_stage_sha256, expect_approval_sha256, expect_return_sha256, calibration_run_dir=None):
    """Verify externally pinned bytes; return parsed projections, never inference."""
    return _validate_return(stage, run_dir, expect_stage_sha256=expect_stage_sha256,
                            expect_approval_sha256=expect_approval_sha256,
                            expect_return_sha256=expect_return_sha256, calibration_run_dir=calibration_run_dir)


def _validate_return(stage, run_dir, *, expect_stage_sha256, expect_approval_sha256, expect_return_sha256, calibration_run_dir=None, _context=None, _calibration_reference=False):
    """Authenticate calibration or complete/interrupted science, without a model.

    Raises ValueError for malformed, foreign, duplicated or inconsistent input.
    ``status='incomplete'`` is reserved for an authenticated partial receipt and
    explicitly lists every missing identity. No available-case inference runs.

    Authenticated partial overruns remain evidence, with exact timing/accounting
    violations and operational reason. They are never eligible calibration or
    analysis inputs. A completion claim must satisfy all operational bounds.
    """
    for name, pin in (("stage", expect_stage_sha256), ("approval", expect_approval_sha256), ("return", expect_return_sha256)):
        _digest(pin, name + " external pin")
    stage, run_dir = Path(stage), Path(run_dir)
    approval = _pinned_json(run_dir / "approval.json", expect_approval_sha256)
    validate_approval(approval, expect_stage_sha256)
    if _calibration_reference and approval["mode"] != "calibration":
        raise ValueError("science reference must identify a calibration approval/return")
    if _context is None:
        freeze, modules = _load_verified(stage, expect_stage_sha256)
        plan = _json(_read_file(stage / "plan.json"), "plan")
        cells = plan["cells"]
        if type(cells) is not list or len(cells) != 736 or len({_key(cell) for cell in cells}) != 736:
            raise ValueError("plan must be the exact original 736 unique cells")
        policy = _json(_read_file(stage / "model-policy.json"), "model policy")
        runtime, engine, parser = (modules[name] for name in ("runtime", "engine", "parser"))
        tokenizers = {evaluator: runtime.tokenizer_for(evaluator, policy) for evaluator in EVALUATORS}
        maximum = (_verify_prompts(stage, cells, tokenizers, policy) if approval["mode"] == "science"
                   else {evaluator: max(cell["prompt_ref"]["n_tokens"] for cell in cells if cell["evaluator"] == evaluator)
                         for evaluator in EVALUATORS})
        for evaluator in EVALUATORS:
            capacity = _integer(policy["models"][evaluator]["max_position_embeddings"], "position capacity", 1)
            if maximum[evaluator] + 128 > capacity:
                raise ValueError("policy cannot reserve all original prompt plus 128 output positions")
        wire_cells = [cell for evaluator in EVALUATORS for cell in cells if cell["evaluator"] == evaluator]
        _context = cells, wire_cells, policy, runtime, engine, parser, tokenizers, maximum
    else:
        cells, wire_cells, policy, runtime, engine, parser, tokenizers, maximum = _context
    receipt = _exact(_pinned_json(run_dir / "receipt.json", expect_return_sha256), RECEIPT_FIELDS, "receipt")
    if (receipt["schema"] != "behavioral-generation-return-v1" or receipt["stage_sha256"] != expect_stage_sha256
            or receipt["approval_sha256"] != expect_approval_sha256 or receipt["mode"] != approval["mode"]):
        raise ValueError("receipt: schema/stage/approval/mode binding mismatch")
    if receipt["status"] not in ("complete", "partial"):
        raise ValueError("receipt: invalid operational status")
    _integer(receipt["completed_cells"], "completed_cells", 0, 736)
    _integer(receipt["attempted_cells"], "attempted_cells", 0, 736)
    _digest(receipt["rows_sha256"], "rows_sha256")
    operational_violations = _validate_operations(receipt, approval)
    if receipt["mode"] == "calibration":
        if receipt["completed_cells"] != 0 or receipt["attempted_cells"] != 0:
            raise ValueError("calibration return contains scientific attempts")
    elif receipt["attempted_cells"] not in (receipt["completed_cells"], receipt["completed_cells"] + 1):
        raise ValueError("science: attempted count implies a retry or missing durable prefix")
    sessions = receipt["sessions"]
    if type(sessions) is not dict or set(sessions) - set(EVALUATORS):
        raise ValueError("receipt: foreign/malformed model sessions")
    session_hashes = {}
    for evaluator, session in sessions.items():
        _exact(session, {"identity", "calibration"}, "session")
        if type(session["identity"]) is not dict or type(session["calibration"]) is not dict:
            raise ValueError("session requires actual identity and calibration objects")
        runtime.validate_identity(evaluator, policy, session["identity"])
        validate_device(session["identity"], approval)
        if evaluator == "qwen":
            observed = _exact(session["identity"]["qwen_kernels"]["observed_calls"],
                              {"chunk", "recurrent", "conv_prefill", "conv_decode"},
                              "observed native Qwen kernels")
            for name, count in observed.items():
                _integer(count, "observed Qwen kernel " + name, 1)
        engine.validate_calibration(evaluator, policy["models"][evaluator], maximum[evaluator], session["calibration"])
        for name in ("short", "long"):
            unforced = session["calibration"]["cases"][name]["unforced"]
            validate_payload({field: unforced[field] for field in
                              ("token_ids", "finish_reason", "text", "first_token", "first_logprob")},
                             tokenizers[evaluator], policy["models"][evaluator])
        session_hashes[evaluator] = _sha(_compact(session))
    if receipt["status"] == "complete" and set(sessions) != set(EVALUATORS):
        raise ValueError("complete return requires both validated model sessions")
    if receipt["mode"] == "science":
        reference = approval["calibration"]
        calibration = _validate_return(stage, calibration_run_dir if calibration_run_dir is not None else reference["run_dir"], expect_stage_sha256=expect_stage_sha256,
                                       expect_approval_sha256=reference["approval_sha256"],
                                       expect_return_sha256=reference["return_sha256"], _context=_context,
                                       _calibration_reference=True)
        if calibration["mode"] != "calibration" or calibration["status"] != "complete":
            raise ValueError("science requires separately pinned complete calibration")
        validate_calibrated_host(calibration["approval"]["host"], approval["host"])
        if (expect_approval_sha256 == reference["approval_sha256"] or approval["approval_id"] == calibration["approval"]["approval_id"]
                or _utc(approval["created_utc"], "science.created_utc") < _utc(calibration["receipt"]["operations"]["ended_utc"], "calibration.ended_utc")):
            raise ValueError("science requires a fresh approval issued after completed calibration")
    observations, outcomes = [], []
    seen = set()
    digest = hashlib.sha256()
    path = run_dir / "rows.jsonl"
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("rows.jsonl must be a regular file")
            for index, raw in enumerate(handle):
                digest.update(raw)
                if receipt["mode"] == "calibration":
                    raise ValueError("calibration return must have zero science rows")
                if not raw.endswith(b"\n"):
                    raise ValueError("rows: unterminated/malformed interrupted tail")
                row = _exact(_json(raw, "scientific row"), ROW_FIELDS, "scientific row")
                key = _key(row)
                if key in seen:
                    raise ValueError("rows: duplicate cell")
                if index >= len(wire_cells) or key != _key(wire_cells[index]):
                    raise ValueError("rows: foreign/extra cell or not the original one-attempt plan prefix")
                seen.add(key)
                cell = wire_cells[index]
                _integer(row["seed"], "row.seed", 0, 0x7fffffffffffffff)
                if row["seed"] != cell["seed"]:
                    raise ValueError("row: wrong original independent seed")
                for field in ("prompt_sha256", "token_ids_sha256"):
                    if row[field] != cell["prompt_ref"][field]:
                        raise ValueError("row: wrong original prompt/token commitment")
                evaluator = row["evaluator"]
                if evaluator not in session_hashes or row["session_sha256"] != session_hashes[evaluator]:
                    raise ValueError("row: absent or wrong same-session identity/calibration binding")
                _validate_payload(row, tokenizers[evaluator], policy["models"][evaluator])
                parsed = parser.parse_completion(row["text"], finish_reason=row["finish_reason"], label_layout=row["label_layout"], order=row["order"])
                outcomes.append({**dict(zip(KEY_FIELDS, key)), "outcome": parsed["outcome"]})
                observations.append((cell, row, parsed))
    except OSError as error:
        raise ValueError("cannot read regular rows.jsonl") from error
    if digest.hexdigest() != receipt["rows_sha256"]:
        raise ValueError("rows.jsonl: actual bytes SHA256 mismatch")
    if len(outcomes) != receipt["completed_cells"]:
        raise ValueError("receipt: completed count differs from actual authenticated rows")
    if receipt["mode"] == "science" and receipt["status"] == "complete" and (len(outcomes) != 736 or receipt["attempted_cells"] != 736):
        raise ValueError("complete science requires all 736 original cells exactly once")
    complete = receipt["status"] == "complete"
    coverage = _coverage(cells, outcomes)
    diagnostics = _diagnostics(cells, observations) if complete and receipt["mode"] == "science" else None
    return {
        "schema": "behavioral-generation-validated-return-v1", "stage_sha256": expect_stage_sha256,
        "approval_sha256": expect_approval_sha256, "return_sha256": expect_return_sha256,
        "mode": receipt["mode"], "status": "complete" if complete else "incomplete",
        "inference_allowed": False, "full_panel_summaries_suppressed": not (complete and receipt["mode"] == "science"),
        "analysis_eligible": complete and receipt["mode"] == "science" and not operational_violations,
        "operational_reason": receipt["operations"]["reason"], "operational_violations": operational_violations,
        "coverage": coverage, "outcomes": outcomes, "diagnostics": diagnostics,
        "approval": approval, "receipt": receipt,
    }


def main(argv=None):
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--stage", required=True, type=Path)
    arguments.add_argument("--run-dir", required=True, type=Path)
    arguments.add_argument("--calibration-run-dir", type=Path)
    arguments.add_argument("--expect-stage-sha256", required=True)
    arguments.add_argument("--expect-approval-sha256", required=True)
    arguments.add_argument("--expect-return-sha256", required=True)
    args = arguments.parse_args(argv)
    if not sys.flags.isolated:
        arguments.error("invoke this CPU-only verifier with python -I -B")
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "USE_TORCH": "0", "USE_TF": "0"})
    try:
        result = validate_return(args.stage, args.run_dir, expect_stage_sha256=args.expect_stage_sha256,
                                 expect_approval_sha256=args.expect_approval_sha256, expect_return_sha256=args.expect_return_sha256,
                                 calibration_run_dir=args.calibration_run_dir)
    except (ValueError, OSError, RuntimeError) as error:
        arguments.exit(2, "invalid return: " + str(error) + "\n")
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
