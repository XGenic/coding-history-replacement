"""CPU-only authentication and direction-blind intake of qualification returns.

Expected stage, approval and receipt digests come from independent custody, never
from checksums supplied by the return. Raw data and exception details stay with
the raw custodian; the public result is an explicitly constructed safe projection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import sys


FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
DESIGN_SHA256 = "d700a74e038057b832c2e2459db1b60500aa64b3978ec4236124d0b5533d4371"
GENERATION_SHA256 = "ee9c8f0293f49488edb9d854488f763479821b7ef78955e31991b04437c3f174"
PAYLOAD_FIELDS = {"token_ids", "finish_reason", "text", "first_token", "first_logprob"}
ROW_FIELDS = set(FIELDS) | PAYLOAD_FIELDS | {"seed", "prompt_sha256", "token_ids_sha256", "session_sha256"}
ATTEMPT_FIELDS = set(FIELDS) | {"started_utc"}
RECEIPT_FIELDS = {"schema", "mode", "stage_sha256", "approval_sha256", "status", "sessions",
                  "rows_sha256", "attempts_sha256", "interrupted_sha256", "completed_cells",
                  "attempted_cells", "wall_seconds", "operations"}
APPROVAL_FIELDS = {"schema", "stage_sha256", "mode", "approval_id", "created_utc", "not_before_utc",
                   "expires_utc", "host", "paths", "budget", "limits", "supervision", "calibration", "custody"}
TAIL_FILES = {"interrupted-row.bin", "interrupted-attempt.bin"}


class InvalidReturn(ValueError):
    """A deliberately detail-free assessor-facing validation failure."""


class _SafeArguments(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "invalid return\n")


def _exact(value, fields, name):
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError(name + ": wrong fields")
    return value


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(name + ": invalid integer")
    return value


def _number(value, name, minimum=0, positive=False):
    if type(value) not in (int, float):
        raise ValueError(name + ": invalid number")
    try:
        valid = math.isfinite(value) and value >= minimum and (not positive or value > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(name + ": invalid number")
    return value


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(name + ": expected boolean")
    return value


def _string(value, name):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(name + ": expected nonempty unpadded string")
    return value


def _digest(value, name):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(name + ": expected lowercase SHA256")
    return value


def _utc(value, name):
    if type(value) is not str or re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", value) is None:
        raise ValueError(name + ": invalid UTC timestamp")
    return datetime.fromisoformat(value[:-1] + "+00:00")


def _compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _json(raw, name):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError(name + ": invalid JSON") from error


def _read_file(path):
    path = Path(os.path.abspath(path))
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("symlink in evidence path")
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("evidence is not a regular file")
            return handle.read()
    except OSError as error:
        raise ValueError("cannot read evidence file") from error


def _pinned_json(path, pin):
    _digest(pin, "external pin")
    raw = _read_file(path)
    if _sha(raw) != pin:
        raise ValueError("independent pin mismatch")
    return _json(raw, "pinned object")


def _bootstrap_release(stage, stage_pin):
    """Execute only the release bytes authenticated by the independent stage pin."""
    stage = Path(stage)
    freeze = _pinned_json(stage / "freeze.json", stage_pin)
    if type(freeze) is not dict or type(freeze.get("files")) is not dict:
        raise ValueError("stage lacks source commitments")
    record = freeze["files"].get("release.py")
    if type(record) is not dict:
        raise ValueError("stage lacks release source commitment")
    raw = _read_file(stage / "release.py")
    if _sha(raw) != record.get("sha256") or len(raw) != record.get("size"):
        raise ValueError("release source commitment mismatch")
    name = "_long_context_intake_release_" + stage_pin
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    module.__file__ = str(stage / "release.py")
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
    if (freeze.get("parent_freeze_sha256") != DESIGN_SHA256
            or freeze.get("generation_parent_sha256") != GENERATION_SHA256):
        raise ValueError("wrong design or native runtime ancestry")
    policy = release.verify_runtime(stage, freeze)
    modules = {name: release.load_module(stage, name, freeze)
               for name in ("runtime", "engine", "core_validator", "parser", "gate")}
    return release, freeze, policy, modules


def validate_approval(approval, stage_pin, core):
    """Validate this qualification-only authorization, not a predecessor approval."""
    _digest(stage_pin, "stage pin")
    _exact(approval, APPROVAL_FIELDS, "approval")
    if (approval["schema"] != "long-context-decision-approval-v1"
            or approval["mode"] != "qualification" or approval["stage_sha256"] != stage_pin
            or approval["calibration"] is not None):
        raise ValueError("approval: wrong qualification binding")
    custody = _exact(approval["custody"], {"raw_custodian", "blind_assessor"}, "custody")
    for name, value in custody.items():
        _string(value, "custody." + name)
    if custody["raw_custodian"].casefold() == custody["blind_assessor"].casefold():
        raise ValueError("approval requires distinct raw and blind custodians")
    translated = {key: value for key, value in approval.items() if key != "custody"}
    translated.update(schema="behavioral-generation-approval-v1", mode="calibration")
    core.validate_approval(translated, stage_pin)
    # Binding an absolute but noncanonical path would let an execution alias evade
    # create-only path/ledger custody. Interpreter symlinks are separately pinned.
    for name in ("stage", "run_dir"):
        path = approval["paths"][name]
        if os.path.normpath(path) != path:
            raise ValueError("approval paths must be canonical absolute paths")
    if approval["paths"]["stage"] == approval["paths"]["run_dir"]:
        raise ValueError("stage and raw-return custody paths must differ")


def validate_payload(payload, tokenizer, model_policy, core):
    """Parser-free worker preappend validation using the authenticated parent."""
    core.validate_payload(payload, tokenizer, model_policy)


def validate_device(identity, approval, core):
    core.validate_device(identity, approval)


def _close(actual, expected, name):
    _number(actual, name)
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError(name + ": accounting mismatch")


def _validate_operations(receipt, approval):
    op = _exact(receipt["operations"], {
        "attempt_id", "controller_pid", "worker_pid", "watchdog_pid", "started_utc", "ended_utc",
        "reason", "loaded_model", "released", "valid_prefix", "accrued_spend", "estimated_total_spend",
        "cleanup", "supervision", "cost_basis", "measurements",
    }, "operations")
    _string(op["attempt_id"], "attempt_id")
    pids = [_integer(op["controller_pid"], "controller_pid", 1)]
    for name in ("worker_pid", "watchdog_pid"):
        if op[name] is not None:
            pids.append(_integer(op[name], name, 1))
    if len(pids) != len(set(pids)) or (receipt["status"] == "complete" and len(pids) != 3):
        raise ValueError("operations: invalid process identities")
    start, end = (_utc(op[name], name) for name in ("started_utc", "ended_utc"))
    if end < start:
        raise ValueError("operations: reversed timestamps")
    elapsed = (end - start).total_seconds()
    if abs(_number(receipt["wall_seconds"], "wall_seconds") - elapsed) > 1:
        raise ValueError("operations: wall time mismatch")
    violations = []
    if not _utc(approval["not_before_utc"], "not_before_utc") <= start < _utc(approval["expires_utc"], "expires_utc"):
        violations.append("start_outside_approval_window")
    limits = approval["limits"]
    if elapsed > limits["wall_seconds"]:
        violations.append("wall_limit_exceeded")
    for name in ("kill_utc", "provider_deadline_utc"):
        if end > _utc(limits[name], name):
            violations.append(name.removesuffix("_utc") + "_exceeded")
    _string(op["reason"], "reason")
    if (op["reason"] == "completed") != (receipt["status"] == "complete"):
        raise ValueError("operations: reason/status mismatch")
    if op["loaded_model"] not in (None, "ministral"):
        raise ValueError("operations: foreign loaded model")
    if _integer(op["valid_prefix"], "valid_prefix", 0, 80) != receipt["completed_cells"]:
        raise ValueError("operations: prefix/count mismatch")
    released = _boolean(op["released"], "released")
    cleanup = _exact(op["cleanup"], {"worker_reaped", "gpu_lock_released", "provider_stop_confirmed", "billing_stop_confirmed"}, "cleanup")
    for name, value in cleanup.items():
        _boolean(value, "cleanup." + name)
    if cleanup["worker_reaped"] != released or (cleanup["gpu_lock_released"] and not released):
        raise ValueError("operations: inconsistent process cleanup")
    if cleanup["provider_stop_confirmed"] or cleanup["billing_stop_confirmed"]:
        raise ValueError("process cleanup cannot attest provider/billing stop")
    if receipt["status"] == "complete" and not (released and cleanup["gpu_lock_released"]):
        raise ValueError("complete receipt lacks cleanup")
    expected_supervision = {"controller": "detached-session", "watchdog": "independent-process",
                            "thermal_monitor": "nvidia-smi", "gpu_uuid": approval["host"]["gpu_uuid"]}
    if op["supervision"] != expected_supervision:
        raise ValueError("operations: unauthorized supervision/device")
    budget = approval["budget"]
    _close(op["accrued_spend"], budget["accrued_spend"], "accrued_spend")
    cost = _exact(op["cost_basis"], {"currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc",
                                   "accounted_until_utc", "projected_provider_deadline_spend"}, "cost basis")
    for name in ("currency", "as_of_utc"):
        if cost[name] != budget[name]:
            raise ValueError("cost basis differs from approval")
    for name in ("all_in_hourly_rate", "accrued_spend"):
        _close(cost[name], budget[name], name)
    if cost["accounted_until_utc"] != op["ended_utc"]:
        raise ValueError("accounting does not cover export")
    basis = _utc(budget["as_of_utc"], "as_of_utc")
    estimated = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (end - basis).total_seconds() / 3600
    projected = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (_utc(limits["provider_deadline_utc"], "provider deadline") - basis).total_seconds() / 3600
    _close(op["estimated_total_spend"], estimated, "estimated spend")
    _close(cost["projected_provider_deadline_spend"], projected, "projected spend")
    if estimated > budget["cap"]:
        violations.append("cost_cap_exceeded")
    measured = _exact(op["measurements"], {"peak_gpu_memory_mib", "peak_gpu_temperature_c", "gpu_samples"}, "measurements")
    samples = _integer(measured["gpu_samples"], "gpu_samples")
    peaks = (measured["peak_gpu_memory_mib"], measured["peak_gpu_temperature_c"])
    for value in peaks:
        if value is not None:
            _integer(value, "telemetry peak")
    if (samples == 0 and any(value is not None for value in peaks)) or (samples > 0 and any(value is None for value in peaks)):
        raise ValueError("operations: missing or invented telemetry")
    if receipt["status"] == "complete" and samples == 0:
        raise ValueError("complete receipt lacks independent telemetry")
    if measured["peak_gpu_temperature_c"] is not None and measured["peak_gpu_temperature_c"] >= limits["max_gpu_temperature_c"]:
        violations.append("thermal_limit_exceeded")
    if receipt["status"] == "complete" and violations:
        raise ValueError("complete receipt violates operational bounds")
    return start, end, violations


def _key(row):
    key = tuple(row.get(name) for name in FIELDS)
    if any(type(value) is not str for value in key):
        raise ValueError("journal identity fields must be strings")
    return key


def _journal(run_dir, filename, pin):
    _digest(pin, filename + " digest")
    raw = _read_file(run_dir / filename)
    if _sha(raw) != pin:
        raise ValueError("journal digest mismatch")
    if raw and not raw.endswith(b"\n"):
        raise ValueError("journal contains an interrupted tail")
    return raw.splitlines(keepends=True)


def _attempt(row, cell, start, end, previous):
    _exact(row, ATTEMPT_FIELDS, "attempt")
    if _key(row) != _key(cell):
        raise ValueError("attempt is not the sealed one-attempt prefix")
    timestamp = _utc(row["started_utc"], "attempt timestamp")
    if not start <= timestamp <= end or (previous is not None and timestamp < previous):
        raise ValueError("attempt timestamp is outside monotone execution bounds")
    return timestamp


def _binding(row, cell, session_hash):
    _exact(row, ROW_FIELDS, "row")
    if _key(row) != _key(cell):
        raise ValueError("row is not the sealed one-attempt prefix")
    _integer(row["seed"], "seed", 0, 0x7fffffffffffffff)
    if row["seed"] != cell["seed"]:
        raise ValueError("row seed binding mismatch")
    for name in ("prompt_sha256", "token_ids_sha256"):
        if row[name] != cell[name]:
            raise ValueError("row prompt/native input binding mismatch")
    if session_hash is None or row["session_sha256"] != session_hash:
        raise ValueError("row has absent or foreign session binding")


def _tails(run_dir, receipt, cells, session_hash, tokenizer, model, core, start, end, previous):
    references = receipt["interrupted_sha256"]
    if type(references) is not dict or set(references) - TAIL_FILES:
        raise ValueError("foreign interrupted-tail reference")
    present = {name for name in TAIL_FILES if os.path.lexists(run_dir / name)}
    if present != set(references) or len(references) > 1:
        raise ValueError("interrupted-tail evidence mismatch")
    if references and session_hash is None:
        raise ValueError("interrupted attempt requires its completed native session")
    n, m = receipt["completed_cells"], receipt["attempted_cells"]
    if references and (receipt["status"] == "complete" or n == len(cells)):
        raise ValueError("interrupted tail contradicts complete prefix")
    for name, pin in references.items():
        _digest(pin, "interrupted digest")
        raw = _read_file(run_dir / name)
        if _sha(raw) != pin or not raw or b"\n" in raw or not raw.startswith(b"{"):
            raise ValueError("invalid interrupted raw tail")
        if name == "interrupted-row.bin" and m != n + 1:
            raise ValueError("interrupted row lacks its durable attempt")
        if name == "interrupted-attempt.bin" and m != n:
            raise ValueError("interrupted attempt contradicts durable prefix")
        cell = cells[n]
        if name == "interrupted-attempt.bin":
            heads = (_compact({field: cell[field] for field in FIELDS})[:-1] + b',"started_utc":',)
        else:
            head = _compact({field: cell[field] for field in ("b_id", "condition")})[:-1]
            heads = tuple(head + b',"finish_reason":' + _compact(reason) + b',"first_logprob":'
                          for reason in ("eos", "length"))
        if not any(head.startswith(raw) or raw.startswith(head) for head in heads):
            raise ValueError("interrupted tail is not the next canonical journal prefix")
        # An entire JSON object can be torn immediately before its newline. It
        # remains uncommitted, but its identifiable bindings must still be valid.
        try:
            tail = _json(raw, "interrupted tail")
        except ValueError:
            continue
        if name == "interrupted-attempt.bin":
            _attempt(tail, cells[m], start, end, previous)
        else:
            _binding(tail, cells[n], session_hash)
            core.validate_payload({field: tail[field] for field in PAYLOAD_FIELDS}, tokenizer, model)


def _validate_return(stage, run_dir, *, expect_stage_sha256, expect_approval_sha256, expect_return_sha256):
    for name, pin in (("stage", expect_stage_sha256), ("approval", expect_approval_sha256), ("return", expect_return_sha256)):
        _digest(pin, name + " independent pin")
    stage, run_dir = Path(stage), Path(run_dir)
    release, freeze, policy, modules = _load_verified(stage, expect_stage_sha256)
    core, runtime, engine, parser, gate = (modules[name] for name in ("core_validator", "runtime", "engine", "parser", "gate"))
    approval = _pinned_json(run_dir / "approval.json", expect_approval_sha256)
    validate_approval(approval, expect_stage_sha256, core)
    receipt = _exact(_pinned_json(run_dir / "receipt.json", expect_return_sha256), RECEIPT_FIELDS, "receipt")
    if (receipt["schema"] != "long-context-decision-return-v1" or receipt["mode"] != "qualification"
            or receipt["stage_sha256"] != expect_stage_sha256 or receipt["approval_sha256"] != expect_approval_sha256
            or receipt["status"] not in ("complete", "partial")):
        raise ValueError("receipt binding/status mismatch")
    n = _integer(receipt["completed_cells"], "completed_cells", 0, 80)
    m = _integer(receipt["attempted_cells"], "attempted_cells", 0, 80)
    if m not in (n, n + 1):
        raise ValueError("attempt count implies a retry or lost durable prefix")
    start, end, violations = _validate_operations(receipt, approval)
    tokenizer = runtime.tokenizer_for("ministral", policy)
    model = policy["models"]["ministral"]
    # Exhaust the replay even for an empty/partial receipt. Tokenization is of
    # public frozen inputs only; none of the model or backend import paths run.
    cells, maximum = [], 0
    for cell, ids in release.verified_trials(stage, freeze, tokenizer):
        cells.append(cell)
        maximum = max(maximum, len(ids))
    if len(cells) != 80 or len({_key(cell) for cell in cells}) != 80:
        raise ValueError("not the unique sealed 80-cell plan")
    if {_key(cell) for cell in cells} != {_key(cell) for cell in gate.expected_cells()}:
        raise ValueError("plan/gate identity mismatch")
    if maximum != 13674 or maximum + 128 > _integer(model["max_position_embeddings"], "context capacity", 1):
        raise ValueError("wrong maximum native context or insufficient reserve")
    for cell in cells:
        if cell["kind"] == "directed":
            target = gate.directed_target(cell["problem_id"], cell["b_id"])
            # Layout describes letters in physical first/second order; order
            # identifies which physical implementation is current, not the letter.
            current_first = cell["order"] == "cur_first"
            target_first = current_first if target == "current" else not current_first
            expected_letter = cell["label_layout"][0 if target_first else 1]
            if cell["control_target"] != target or cell["control_target_letter"] != expected_letter:
                raise ValueError("directed target is not the physical implementation mapping")
    sessions = receipt["sessions"]
    if type(sessions) is not dict or set(sessions) not in (set(), {"ministral"}):
        raise ValueError("foreign or malformed native session")
    session_hash = None
    if sessions:
        session = _exact(sessions["ministral"], {"identity", "calibration"}, "session")
        runtime.validate_identity("ministral", policy, session["identity"])
        core.validate_device(session["identity"], approval)
        engine.validate_calibration("ministral", model, maximum, session["calibration"])
        for name in ("short", "long"):
            diagnostic = session["calibration"]["cases"][name]["unforced"]
            core.validate_payload({field: diagnostic[field] for field in PAYLOAD_FIELDS}, tokenizer, model)
        if session["calibration"]["wall_seconds"] > (end - start).total_seconds():
            raise ValueError("operational wall time excludes session diagnostics")
        session_hash = _sha(_compact(session))
    op = receipt["operations"]
    if op["worker_pid"] is None and not op["released"]:
        raise ValueError("an unspawned worker cannot remain unreleased")
    if (op["worker_pid"] is not None or op["loaded_model"] is not None) and op["watchdog_pid"] is None:
        raise ValueError("worker/model evidence requires its independent watchdog")
    if op["loaded_model"] is not None and op["worker_pid"] is None:
        raise ValueError("model evidence requires an actual worker")
    if (m or n or sessions) and (op["worker_pid"] is None or op["watchdog_pid"] is None):
        raise ValueError("execution evidence lacks actual supervision processes")
    if (m or n) and session_hash is None:
        raise ValueError("attempts require a validated same-device session")
    if receipt["status"] == "complete" and op["loaded_model"] is not None:
        raise ValueError("complete return has not completed model unload")
    if receipt["status"] == "complete" and (n != 80 or m != 80 or session_hash is None):
        raise ValueError("complete receipt requires every single-attempt cell and session")
    attempts = _journal(run_dir, "attempts.jsonl", receipt["attempts_sha256"])
    if len(attempts) != m:
        raise ValueError("attempt count differs from durable journal")
    previous = start + timedelta(seconds=sessions["ministral"]["calibration"]["wall_seconds"]) if sessions else None
    for index, raw in enumerate(attempts):
        previous = _attempt(_json(raw, "attempt"), cells[index], start, end, previous)
    rows = _journal(run_dir, "rows.jsonl", receipt["rows_sha256"])
    if len(rows) != n:
        raise ValueError("completed count differs from durable journal")
    projection = []
    for index, raw in enumerate(rows):
        row, cell = _json(raw, "row"), cells[index]
        _binding(row, cell, session_hash)
        core.validate_payload({field: row[field] for field in PAYLOAD_FIELDS}, tokenizer, model)
        parsed = parser.parse_completion(row["text"], finish_reason=row["finish_reason"],
                                         label_layout=cell["label_layout"], order=cell["order"])
        answered = parsed["outcome"] in ("KEEP", "SWITCH")
        correct = None
        if cell["kind"] == "directed" and answered:
            correct = parsed["letter"] == cell["control_target_letter"]
        projection.append({**{field: cell[field] for field in FIELDS}, "answered": answered,
                           "cap_hit": row["finish_reason"] == "length", "instruction_correct": correct})
    _tails(run_dir, receipt, cells, session_hash, tokenizer, model, core, start, end, previous)
    verdict = gate.evaluate(projection)
    complete = receipt["status"] == "complete"
    if not complete:
        # All 80 rows can be durable before a late cleanup/export failure. A
        # complete projection is not authority to promote that partial receipt.
        verdict.update(status="incomplete", passed=False, failure_reasons=["incomplete_return"])
    return {
        "schema": "long-context-decision-assessment-v1", "mode": "qualification",
        "status": "complete" if complete else "incomplete", "qualification_passed": complete and verdict["passed"],
        "inference_allowed": False, "execution_authorized": False,
        "provenance": {"stage_sha256": expect_stage_sha256, "approval_sha256": expect_approval_sha256,
                       "return_sha256": expect_return_sha256, "design_sha256": DESIGN_SHA256,
                       "generation_parent_sha256": GENERATION_SHA256},
        "coverage": {"expected_cells": 80, "completed_cells": n, "attempted_cells": m,
                     "missing_count": 80 - n, "missing": verdict["missing"]},
        "operational_violations": violations, "gate": verdict, "projection": projection,
    }


def validate_return(stage, run_dir, *, expect_stage_sha256, expect_approval_sha256, expect_return_sha256):
    """Return only safe assessor data; invalid input has no raw exception channel."""
    try:
        return _validate_return(stage, run_dir, expect_stage_sha256=expect_stage_sha256,
                                expect_approval_sha256=expect_approval_sha256,
                                expect_return_sha256=expect_return_sha256)
    except Exception:
        # Tokenizer/parser/native validators may include decoded data in errors.
        # Suppress exception chaining as well as the message at this boundary.
        raise InvalidReturn("invalid return") from None


def main(argv=None):
    args = _SafeArguments(description=__doc__)
    args.add_argument("--stage", required=True, type=Path)
    args.add_argument("--run-dir", required=True, type=Path)
    args.add_argument("--expect-stage-sha256", required=True)
    args.add_argument("--expect-approval-sha256", required=True)
    args.add_argument("--expect-return-sha256", required=True)
    options = args.parse_args(argv)
    if not sys.flags.isolated:
        args.exit(2, "invalid return\n")
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "USE_TORCH": "0", "USE_TF": "0"})
    try:
        result = validate_return(options.stage, options.run_dir, expect_stage_sha256=options.expect_stage_sha256,
                                 expect_approval_sha256=options.expect_approval_sha256,
                                 expect_return_sha256=options.expect_return_sha256)
    except Exception:
        args.exit(2, "invalid return\n")
    print(_compact(result).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
