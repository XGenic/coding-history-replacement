#!/usr/bin/env python3
"""Authenticated one-shot FULL scoring and portable raw-record replay; no analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import time
from types import ModuleType, SimpleNamespace
import uuid

sys.dont_write_bytecode = True
RUN_ID = "ministral-full-score-v1"
SCHEMA = RUN_ID + "-checkpoint-v1"
PARENT_SHA256 = "993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad"
CALIBRATION_SHA256 = "fc99bef6dc4cb7b905d24e6c0931200f693048a1dec3b799f349f4e5716f6f2c"
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "f6fae9795746f63c9be8344932f01275f3c63734"
LETTER_IDS = {"A": 1065, "B": 1066}
N_DIAGNOSTICS, N_SCIENCE, N_PAIRS, N_PROBLEMS = 8, 1008, 126, 29
N_FORWARDS = N_DIAGNOSTICS + N_SCIENCE
SUPERVISOR_TOKEN = "EXP02_FULL_SCORE_SUPERVISOR_TOKEN"
MAX_RUN_SECONDS = 2580  # Fifty-minute stage less four verification and three cleanup minutes.
EXPORT_FILES = frozenset({"start.json", "identity.json", "attempts.jsonl", "diagnostics.json", "scores.jsonl", "receipt.json"})
HASHED_FILES = EXPORT_FILES - {"receipt.json"}
DATA_FILES = ("plan.json", "runtime-policy.json", "weight-manifest.json", "panel.json", "contexts.jsonl", "tokens.u32le", "calibration-evidence.json")
ANALYSIS_FIELDS = ("problem_id", "b_id", "condition", "order", "label_layout", "letters")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def constant(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _clone(value):
    return _loads(_json(value))


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _pin(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("An external lowercase stage SHA256 is required")
    return value


def _path(value):
    path = Path(os.path.abspath(value))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlinked checkpoint/output paths are forbidden")
    return path


def _bytes(path):
    fd = os.open(_path(path), os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("A regular file is required")
        return handle.read()


def _read(path):
    return _loads(_bytes(path))


def _sha(path):
    fd = os.open(_path(path), os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("A regular file is required")
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _iter_rows(path):
    fd = os.open(_path(path), os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("A regular JSONL file is required")
        for line in handle:
            if not line.endswith(b"\n") or line == b"\n":
                raise ValueError("Journal rows must be complete nonempty JSON lines")
            yield _loads(line)


def _rows(path):
    return list(_iter_rows(path))


def _sync_dir(path):
    fd = os.open(_path(path), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _create(path, value):
    fd = os.open(_path(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(_json(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    _sync_dir(path.parent)


def _append(handle, value):
    handle.write(_json(value) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _journal(path):
    fd = os.open(_path(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    _sync_dir(path.parent)
    return os.fdopen(fd, "w", encoding="utf-8")


def _bootstrap_payload(root, pin):
    """Pin the seal, then source bytes, before executing even release.py."""
    root, pin = _path(root), _pin(pin)
    stage = root / RUN_ID
    raw = _bytes(stage / "freeze.json")
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Stage freeze differs from the controller-held SHA256")
    freeze = _loads(raw)
    if (not isinstance(freeze, dict) or freeze.get("run_id") != RUN_ID
            or not isinstance(freeze.get("files"), dict)
            or stat.S_IMODE((stage / "freeze.json").stat().st_mode) != 0o644):
        raise ValueError("Invalid authenticated stage seal")
    source = None
    for name in ("release.py", "checkpoint.py"):
        path = stage / name
        record, data = freeze["files"].get(RUN_ID + "/" + name), _bytes(path)
        if (not isinstance(record, dict) or set(record) != {"sha256", "size", "mode"}
                or type(record["size"]) is not int or record["size"] != len(data)
                or record["sha256"] != hashlib.sha256(data).hexdigest()
                or type(record["mode"]) is not int or record["mode"] != 0o644
                or stat.S_IMODE(path.stat().st_mode) != record["mode"]):
            raise ValueError("Executable source differs from authenticated freeze")
        if name == "release.py":
            source = data
    if _path(__file__) != stage / "checkpoint.py":
        raise ValueError("Use the installed authenticated checkpoint executable")
    release = ModuleType("_ministral_full_score_payload_" + pin)
    release.__file__ = str(stage / "release.py")
    exec(compile(source, release.__file__, "exec"), release.__dict__)
    release.verify_payload(root, pin)
    return root, stage, release


def _inputs(root, pin, *, cpu):
    root, stage, release = _bootstrap_payload(root, pin)
    if cpu:
        release.install_cpu_guard()
    freeze = release.load_freeze(root, pin)
    policy, manifest, evidence = (_read(stage / name) for name in
                                  ("runtime-policy.json", "weight-manifest.json", "calibration-evidence.json"))
    modules = {name: release.auth_module(root, pin, name + ".py")
               for name in ("cal_common", "cal_runtime", "weights", "backend", "inputs")}
    data = modules["inputs"].load_inputs(stage, policy, modules["cal_common"], modules["cal_runtime"])
    try:
        modules["cal_common"]._validate_plan(data.plan)
        if len(data.rows) != N_SCIENCE:
            raise ValueError("Exactly 1008 frozen scientific contexts are required")
        binding = {"stage_sha256": pin, "protocol_sha256": PARENT_SHA256,
                   "calibration_stage_sha256": CALIBRATION_SHA256,
                   **{name.replace(".jsonl", "").replace(".json", "").replace(".", "_").replace("-", "_") + "_sha256":
                      freeze["files"][RUN_ID + "/" + name]["sha256"] for name in DATA_FILES}}
        return SimpleNamespace(root=root, stage=stage, pin=pin, release=release, policy=policy,
                               manifest=manifest, evidence=evidence, data=data, binding=binding,
                               common=modules["cal_common"], weights=modules["weights"], backend=modules["backend"])
    except BaseException:
        data.close()
        raise


def _root():
    return _path(Path(__file__).resolve(strict=True).parent.parent)


def _binding(inputs):
    return inputs.binding


def check(root=None, pin=None, *, expected_stage_sha256=None, output_root=None):
    """CPU-only authentication and token checks, never weights, CUDA or outputs."""
    pin = _pin(expected_stage_sha256 if expected_stage_sha256 is not None else pin)
    inputs = _inputs(_root() if root is None else root, pin, cpu=True)
    try:
        return {"action": "check", "run_id": RUN_ID, "stage_sha256": pin, "binding": _binding(inputs),
                "n_diagnostics": N_DIAGNOSTICS, "scientific_forwards": N_SCIENCE, "forward_count": N_FORWARDS,
                "scientific_complete": False, "paid_execution_authorized": False}
    finally:
        inputs.data.close()


def _authorization(value, pin):
    if (not isinstance(value, dict) or set(value) != {"run_id", "stage_sha256", "approval_sha256", "operation_token",
                                                    "watchdog_identity", "supervisor_identity"}
            or value.get("run_id") != RUN_ID or value.get("stage_sha256") != pin
            or not isinstance(value.get("operation_token"), str)
            or re.fullmatch(r"[0-9a-f]{32}", value["operation_token"]) is None):
        raise ValueError("Missing genuine bound supervisor authorization")
    _pin(value["approval_sha256"])
    for name in ("watchdog_identity", "supervisor_identity"):
        record = value[name]
        if (not isinstance(record, dict) or set(record) != {"pid", "ppid", "pgid", "start_ticks"}
                or any(type(item) is not int or item <= 0 for item in record.values())):
            raise ValueError("Invalid supervisor/watchdog process record")
    if value["supervisor_identity"]["ppid"] != value["watchdog_identity"]["pid"]:
        raise ValueError("Recorded supervisor lineage changed")


def _regime(identity):
    regime = _clone(identity)
    del regime["device"]["uuid"]
    for field in ("wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
        del regime["loading"][field]
    return regime


def _identity(inputs, identity):
    inputs.backend.validate_identity(identity, inputs.policy)
    if not inputs.backend._same(_regime(identity), inputs.evidence["regime"]):
        raise ValueError("Live numerical regime differs from verified calibration")


def _context(case):
    return {"kind": case["kind"], "source_index": case["source_index"],
            "row": {key: value for key, value in case["row"].items() if key != "text"},
            "row_sha256": _digest(case["row"])}


def _case(inputs, index):
    if index < N_DIAGNOSTICS:
        return inputs.data.plan["cases"][index]
    source = index - N_DIAGNOSTICS
    return {"kind": "science", "source_index": source, "row": inputs.data.rows[source]}


def _claim(start, identity_sha256, index, case, monotonic_ns):
    return {"event": "begin", "index": index, "attempt_id": start["attempt_id"],
            "session_identity_sha256": identity_sha256, "approval_sha256": start["authorization"]["approval_sha256"],
            "context": _context(case), "monotonic_ns": monotonic_ns}


def _score_fields(row, raw):
    return {**{name: row[name] for name in ANALYSIS_FIELDS}, "logprob_A": raw["A"], "logprob_B": raw["B"]}


def _attempt(inputs, scorer, identity, guard, handle, start, index, case, observations):
    ids = inputs.data.diagnostic_ids(index) if index < N_DIAGNOSTICS else inputs.data.science_ids(index - N_DIAGNOSTICS)
    if len(ids) != case["row"]["n_tokens"]:
        raise ValueError("Forward tokens differ from exact authenticated row")
    before = guard.sample()
    begin = _claim(start, _digest(identity), index, case, time.monotonic_ns())
    _append(handle, begin)  # Durable before the only model call; a claimed attempt is never resumed.
    observation = None
    try:
        raw, metric = scorer.score(ids, dict(LETTER_IDS), oracle=index == 0)
        observation = {"schema": SCHEMA, "run_id": RUN_ID, "index": index, "attempt_id": start["attempt_id"],
                       "session_identity_sha256": begin["session_identity_sha256"],
                       "approval_sha256": begin["approval_sha256"], "context": begin["context"],
                       "started_monotonic_ns": begin["monotonic_ns"], "ended_monotonic_ns": time.monotonic_ns(),
                       "thermal_before": before, "thermal_after": None}
        observation["raw_logprob"] = _clone(raw)
        observation["metrics"] = _clone(metric)
        observation["thermal_after"] = guard.sample()
        observation["ended_monotonic_ns"] = time.monotonic_ns()
        inputs.backend.validate_metrics(metric, n_tokens=case["row"]["n_tokens"], oracle=index == 0)
        inputs.common._logprobs(raw)
        inputs.common._oracle(raw, metric, first=index == 0)
        if metric["memory_total_bytes"] != identity["device"]["total_memory_bytes"]:
            raise ValueError("Forward memory/device identity changed")
        if not inputs.backend._same(scorer.identity, identity):
            raise ValueError("Backend runtime identity changed during the one-shot session")
        if index < N_DIAGNOSTICS:
            observation["gate"] = inputs.common._gate(index, case, observation, observations)
        else:
            observation.update(_score_fields(case["row"], raw))
        _append(handle, {"event": "end", "index": index, "attempt_id": start["attempt_id"], "status": "ok",
                         "monotonic_ns": observation["ended_monotonic_ns"], "observation_sha256": _digest(observation),
                         "observation": observation})
        return observation
    except BaseException as error:
        _append(handle, {"event": "end", "index": index, "attempt_id": start["attempt_id"], "status": "failed",
                         "monotonic_ns": time.monotonic_ns(), "observation": observation,
                         "error": {"type": type(error).__name__, "message": str(error)}})
        raise


def _start(inputs, authorization):
    return {"schema": SCHEMA, "run_id": RUN_ID, "binding": _binding(inputs), "attempt_id": uuid.uuid4().hex,
            "authorization": _clone(authorization), "status": "incomplete", "n_diagnostics_expected": N_DIAGNOSTICS,
            "scientific_forwards_expected": N_SCIENCE, "started_unix_ns": time.time_ns(),
            "started_monotonic_ns": time.monotonic_ns(), "no_retry": True, "analysis_authorized": False}


def _validate_start(start, inputs):
    fields = {"schema", "run_id", "binding", "attempt_id", "authorization", "status", "n_diagnostics_expected",
              "scientific_forwards_expected", "started_unix_ns", "started_monotonic_ns", "no_retry", "analysis_authorized"}
    if (not isinstance(start, dict) or set(start) != fields or start["schema"] != SCHEMA or start["run_id"] != RUN_ID
            or start["binding"] != _binding(inputs) or start["status"] != "incomplete"
            or type(start["n_diagnostics_expected"]) is not int or start["n_diagnostics_expected"] != N_DIAGNOSTICS
            or type(start["scientific_forwards_expected"]) is not int or start["scientific_forwards_expected"] != N_SCIENCE
            or start["no_retry"] is not True or start["analysis_authorized"] is not False
            or not isinstance(start["attempt_id"], str) or re.fullmatch(r"[0-9a-f]{32}", start["attempt_id"]) is None
            or any(type(start[name]) is not int or start[name] <= 0 for name in ("started_unix_ns", "started_monotonic_ns"))):
        raise ValueError("Invalid one-shot start/binding/count/timing record")
    _authorization(start["authorization"], inputs.pin)


def _observation(inputs, start, identity, index, case, observation, diagnostics, previous, ended, sample_digests):
    fields = {"schema", "run_id", "index", "attempt_id", "session_identity_sha256", "approval_sha256", "context", "raw_logprob",
              "metrics", "started_monotonic_ns", "ended_monotonic_ns", "thermal_before", "thermal_after"}
    fields |= {"gate"} if index < N_DIAGNOSTICS else {*ANALYSIS_FIELDS, "logprob_A", "logprob_B"}
    if (not isinstance(observation, dict) or set(observation) != fields or type(observation["index"]) is not int
            or observation["schema"] != SCHEMA or observation["run_id"] != RUN_ID
            or observation["index"] != index or not inputs.backend._same(observation["context"], _context(case))
            or observation["attempt_id"] != start["attempt_id"]
            or observation["session_identity_sha256"] != _digest(identity)
            or observation["approval_sha256"] != start["authorization"]["approval_sha256"]):
        raise ValueError("Raw observation/context/session sequence changed")
    begin, end = observation["started_monotonic_ns"], observation["ended_monotonic_ns"]
    if type(begin) is not int or type(end) is not int or not previous < begin < end <= ended:
        raise ValueError("Forward begin/end ordering changed")
    for name in ("thermal_before", "thermal_after"):
        inputs.common._thermal_record(observation[name])
        if _digest(observation[name]) not in sample_digests:
            raise ValueError("Forward thermal sample absent from continuous guard evidence")
    if not observation["thermal_before"]["monotonic_ns"] <= begin < observation["thermal_after"]["monotonic_ns"] <= end:
        raise ValueError("Forward lacks before/after thermal safety evidence")
    raw, metric = observation["raw_logprob"], observation["metrics"]
    inputs.common._logprobs(raw)
    inputs.backend.validate_metrics(metric, n_tokens=case["row"]["n_tokens"], oracle=index == 0)
    inputs.common._oracle(raw, metric, first=index == 0)
    if (metric["memory_total_bytes"] != identity["device"]["total_memory_bytes"]
            or metric["wall_seconds"] > (end - begin) / 1e9 + 0.01):
        raise ValueError("Recorded forward memory/time differs from actual attempt")
    if index < N_DIAGNOSTICS:
        if not inputs.backend._same(observation["gate"], inputs.common._gate(index, case, observation, diagnostics)):
            raise ValueError("Claimed gate does not replay from fresh independent raw observations")
    elif any(not inputs.backend._same(observation[name], value) for name, value in _score_fields(case["row"], raw).items()):
        raise ValueError("Scientific raw A/B identity/map differs from frozen row")
    return end


def _ledger_pair(start, identity, index, case, observation):
    return [_claim(start, _digest(identity), index, case, observation["started_monotonic_ns"]),
            {"event": "end", "index": index, "attempt_id": start["attempt_id"], "status": "ok",
             "monotonic_ns": observation["ended_monotonic_ns"], "observation_sha256": _digest(observation),
             "observation": observation}]


def _next(iterator, label):
    try:
        return next(iterator)
    except StopIteration:
        raise ValueError("Incomplete " + label) from None


def _exhausted(iterator, label):
    try:
        next(iterator)
    except StopIteration:
        return
    raise ValueError("Appended or duplicate " + label)


def _validate_thermal(inputs, start, identity, thermal, ended):
    if not isinstance(thermal, list) or not thermal:
        raise ValueError("Missing continuous GPU thermal telemetry")
    previous, samples = start["started_monotonic_ns"], set()
    for sample in thermal:
        inputs.common._thermal_record(sample)
        if (not previous < sample["monotonic_ns"] <= ended
                or sample["monotonic_ns"] - previous > 10_000_000_000
                or any(sample[name] != thermal[0][name] for name in ("uuid", "name", "driver", "memory_mib"))):
            raise ValueError("Unsafe thermal sampling gap/order or changed GPU identity")
        previous = sample["monotonic_ns"]
        samples.add(_digest(sample))
    if thermal[0]["temperature_c"] > 70 or ended - previous > 10_000_000_000:
        raise ValueError("GPU start/end thermal safety coverage failed")
    if thermal[0]["uuid"].removeprefix("GPU-").lower() != identity["device"]["uuid"].removeprefix("GPU-").lower():
        raise ValueError("Thermal guard and backend observed different GPUs")
    return samples


def _verify_fresh_gates(inputs, start, identity, diagnostics, guard, attempts):
    """Replay all eight fresh durable gates before allowing the first scientific call."""
    if len(diagnostics) != N_DIAGNOSTICS or len(attempts) != 2 * N_DIAGNOSTICS:
        raise ValueError("Eight complete fresh diagnostic attempts are mandatory before science")
    thermal = list(guard.samples)
    ended = time.monotonic_ns()
    samples = _validate_thermal(inputs, start, identity, thermal, ended)
    previous = start["started_monotonic_ns"]
    for index, observation in enumerate(diagnostics):
        case = _case(inputs, index)
        previous = _observation(inputs, start, identity, index, case, observation, diagnostics, previous, ended, samples)
        if not inputs.backend._same(attempts[2 * index:2 * index + 2], _ledger_pair(start, identity, index, case, observation)):
            raise ValueError("Fresh diagnostic journal differs from actual gate observations")
    load_seconds = identity["loading"]["wall_seconds"]
    if (load_seconds > (diagnostics[0]["started_monotonic_ns"] - start["started_monotonic_ns"]) / 1e9 + 0.01
            or load_seconds + sum(item["metrics"]["wall_seconds"] for item in diagnostics)
            > (ended - start["started_monotonic_ns"]) / 1e9 + 0.01):
        raise ValueError("Loading/diagnostic measurements exceed the actual pre-science runtime")


def _validate_records(inputs, start, identities, report, attempts, scores):
    """Stream the entire roster and ledger; no trusted passed flags or outcome summaries."""
    _validate_start(start, inputs)
    if (not isinstance(identities, dict) or set(identities) != {"schema", "run_id", "binding", "attempt_id", "initial", "final"}
            or any(identities[name] != start[name] for name in ("schema", "run_id", "binding", "attempt_id"))):
        raise ValueError("Invalid numerical identity envelope")
    for name in ("initial", "final"):
        _identity(inputs, identities[name])
    identity = identities["initial"]
    if not inputs.backend._same(identity, identities["final"]):
        raise ValueError("Initial/final same-session backend identity changed")
    fields = {"schema", "run_id", "binding", "attempt_id", "status", "observations", "weights", "thermal",
              "ended_monotonic_ns", "ended_unix_ns", "gates_verified_monotonic_ns", "scientific_forwards"}
    if (not isinstance(report, dict) or set(report) != fields or report["status"] != "complete"
            or any(report[name] != start[name] for name in ("schema", "run_id", "binding", "attempt_id"))
            or type(report["scientific_forwards"]) is not int or report["scientific_forwards"] != N_SCIENCE
            or not isinstance(report["observations"], list) or len(report["observations"]) != N_DIAGNOSTICS
            or type(report["ended_monotonic_ns"]) is not int or type(report["ended_unix_ns"]) is not int):
        raise ValueError("Incomplete or altered diagnostic/science report")
    elapsed_ns = report["ended_monotonic_ns"] - start["started_monotonic_ns"]
    if (not 0 < elapsed_ns <= MAX_RUN_SECONDS * 1_000_000_000 or report["ended_unix_ns"] <= start["started_unix_ns"]
            or abs((report["ended_unix_ns"] - start["started_unix_ns"]) - elapsed_ns) > 5_000_000_000):
        raise ValueError("Invalid wall/monotonic time or authorized runtime budget")
    boundary = report["gates_verified_monotonic_ns"]
    if type(boundary) is not int or not start["started_monotonic_ns"] < boundary < report["ended_monotonic_ns"]:
        raise ValueError("Missing fresh-gate verification boundary before science")
    inputs.weights.validate_receipt(report["weights"], inputs.manifest, inputs.policy)
    thermal = report["thermal"]
    samples = _validate_thermal(inputs, start, identity, thermal, report["ended_monotonic_ns"])
    attempts, scores = iter(attempts), iter(scores)
    previous, forward_seconds = start["started_monotonic_ns"], 0.0
    peak_allocated = identity["loading"]["peak_allocated_bytes"]
    peak_reserved = identity["loading"]["peak_reserved_bytes"]
    first_begin = None
    for index in range(N_FORWARDS):
        case = _case(inputs, index)
        observation = report["observations"][index] if index < N_DIAGNOSTICS else _next(scores, "scientific raw roster")
        previous = _observation(inputs, start, identity, index, case, observation, report["observations"],
                                previous, report["ended_monotonic_ns"], samples)
        if ((index < N_DIAGNOSTICS and previous >= boundary)
                or (index >= N_DIAGNOSTICS and observation["started_monotonic_ns"] <= boundary)):
            raise ValueError("Science began before all eight fresh gates were verified")
        if not inputs.backend._same([_next(attempts, "begin/end attempt ledger"), _next(attempts, "begin/end attempt ledger")],
                                    _ledger_pair(start, identity, index, case, observation)):
            raise ValueError("Durable attempt journal differs from complete raw observations")
        first_begin = observation["started_monotonic_ns"] if first_begin is None else first_begin
        metric = observation["metrics"]
        forward_seconds += metric["wall_seconds"]
        peak_allocated = max(peak_allocated, metric["peak_allocated_bytes"])
        peak_reserved = max(peak_reserved, metric["peak_reserved_bytes"])
    _exhausted(attempts, "begin/end attempt ledger")
    _exhausted(scores, "scientific raw roster")
    load_seconds = identity["loading"]["wall_seconds"]
    if (load_seconds > (first_begin - start["started_monotonic_ns"]) / 1e9 + 0.01
            or load_seconds + forward_seconds > elapsed_ns / 1e9 + 0.01):
        raise ValueError("Loading/forward measurements exceed actual one-shot runtime")
    return {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
            "approval_sha256": start["authorization"]["approval_sha256"], "session_identity_sha256": _digest(identity),
            "status": "complete", "scientific_complete": True, "n_diagnostics": N_DIAGNOSTICS,
            "forward_count": N_FORWARDS, "attempted_forwards": N_FORWARDS, "completed_forwards": N_FORWARDS,
            "scientific_forwards": N_SCIENCE, "n_pairs": N_PAIRS, "n_problems": N_PROBLEMS,
            "wall_seconds": elapsed_ns / 1e9, "load_wall_seconds": load_seconds, "forward_wall_seconds": forward_seconds,
            "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
            "maximum_temperature_c": max(item["temperature_c"] for item in thermal),
            "maximum_repeat_drift": max(value for item in report["observations"][6:] for value in item["gate"]["absolute_drift"].values()),
            "raw_parity": _clone(report["observations"][0]["metrics"]["oracle"]),
            "analysis": "not-performed", "retry_authorized": False, "continuation_authorized": False}


def _execute(inputs, output, authorization):
    _authorization(authorization, inputs.pin)
    if any(output.iterdir()):
        raise FileExistsError("An existing scoring attempt may never be retried or resumed")
    start, diagnostics = _start(inputs, authorization), []
    guard, initial, final, weight_receipt = None, None, None, None
    science_count, gates_verified = 0, None
    _create(output / "start.json", start)
    try:
        with _journal(output / "attempts.jsonl") as attempts, _journal(output / "scores.jsonl") as scores:
            with inputs.common._ThermalGuard() as guard:
                with inputs.weights.verified_snapshot(inputs.manifest, inputs.policy) as (snapshot, paths, weight_receipt):
                    scorer = inputs.backend.load_backend(snapshot, paths, inputs.policy)
                    try:
                        initial = _clone(scorer.identity)
                        _identity(inputs, initial)
                        for index in range(N_FORWARDS):
                            if time.monotonic_ns() - start["started_monotonic_ns"] >= MAX_RUN_SECONDS * 1_000_000_000:
                                raise TimeoutError("One-shot runtime budget exhausted; no extension/retry")
                            if index == N_DIAGNOSTICS:
                                _verify_fresh_gates(inputs, start, initial, diagnostics, guard, _rows(output / "attempts.jsonl"))
                                gates_verified = time.monotonic_ns()
                            case = _case(inputs, index)
                            observation = _attempt(inputs, scorer, initial, guard, attempts, start, index, case, diagnostics)
                            if index < N_DIAGNOSTICS:
                                diagnostics.append(observation)
                            else:
                                _append(scores, observation)
                                science_count += 1
                        final = _clone(scorer.identity)
                        if not inputs.backend._same(final, initial):
                            raise ValueError("Backend identity changed after final scientific row")
                    finally:
                        scorer.close()
        report = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                  "status": "complete", "observations": diagnostics, "weights": _clone(weight_receipt),
                  "thermal": _clone(guard.samples), "ended_monotonic_ns": time.monotonic_ns(), "ended_unix_ns": time.time_ns(),
                  "gates_verified_monotonic_ns": gates_verified, "scientific_forwards": science_count}
        identities = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                      "initial": initial, "final": final}
        receipt = _validate_records(inputs, start, identities, report, _iter_rows(output / "attempts.jsonl"), _iter_rows(output / "scores.jsonl"))
        _create(output / "identity.json", identities)
        _create(output / "diagnostics.json", report)
        if {path.name for path in output.iterdir()} != HASHED_FILES:
            raise ValueError("Unexpected file in one-shot scoring output")
        receipt["sha256"] = {name: _sha(output / name) for name in sorted(HASHED_FILES)}
        _create(output / "receipt.json", receipt)  # The sole complete marker, created last.
        return _clone(receipt)
    except BaseException as error:
        failure = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                   "status": "failed", "scientific_complete": False, "completed_diagnostics": len(diagnostics),
                   "scientific_forwards": science_count, "forward_count": None,
                   "forward_count_lower_bound": len(diagnostics) + science_count,
                   "error": {"type": type(error).__name__, "message": str(error)},
                   "analysis": "not-performed", "retry_authorized": False, "continuation_authorized": False}
        if not (output / "identity.json").exists():
            _create(output / "identity.json", {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"],
                                              "attempt_id": start["attempt_id"], "initial": initial, "final": final})
        if not (output / "diagnostics.json").exists():
            _create(output / "diagnostics.json", {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"],
                                                 "attempt_id": start["attempt_id"], "status": "failed",
                                                 "observations": diagnostics, "weights": _clone(weight_receipt),
                                                 "thermal": _clone(guard.samples) if guard is not None else [],
                                                 "gates_verified_monotonic_ns": gates_verified,
                                                 "ended_monotonic_ns": time.monotonic_ns(), "ended_unix_ns": time.time_ns(),
                                                 "scientific_forwards": science_count, "error": failure["error"]})
        if not (output / "failure.json").exists():
            _create(output / "failure.json", failure)
        raise


def run(*, expected_stage_sha256, output_root=None):
    """Supervisor-only, one backend, one lock, one attempt; never retry or resume."""
    root, pin = _root(), _pin(expected_stage_sha256)
    output = _path(root / "runs" / RUN_ID)
    if output_root is not None and (not Path(output_root).is_absolute() or _path(output_root) != output):
        raise ValueError("Run output must be the canonical absolute one-shot stage directory")
    token = os.environ.get(SUPERVISOR_TOKEN, "")
    if re.fullmatch(r"[0-9a-f]{32}", token) is None:
        raise ValueError("Run requires the genuine owned FULL-score supervisor")
    _, _, release = _bootstrap_payload(root, pin)
    launch = release.auth_module(root, pin, "launch.sh")
    authorization = launch.authorize_checkpoint(root, pin, output)
    _authorization(authorization, pin)
    if authorization["operation_token"] != token:
        raise ValueError("Supervisor token differs from genuine authorization")
    if output.exists():
        raise FileExistsError("An existing scoring attempt may never be retried or resumed")
    inputs = _inputs(root, pin, cpu=False)
    try:
        with inputs.common._gpu_lock():
            output.parent.mkdir(parents=True, exist_ok=True)
            output.mkdir(exist_ok=False)
            _sync_dir(output.parent)
            return _execute(inputs, output, authorization)
    finally:
        inputs.data.close()


def _verify_output(inputs, output):
    output = _path(output)
    if not output.is_dir() or {path.name for path in output.iterdir()} != EXPORT_FILES:
        raise ValueError("Scoring export is incomplete or outside the exact flat file allowlist")
    if any(path.is_symlink() or not path.is_file() for path in output.iterdir()):
        raise ValueError("Scoring export must contain only regular non-symlink files")
    start, identities, report, receipt = (_read(output / name) for name in
                                         ("start.json", "identity.json", "diagnostics.json", "receipt.json"))
    if not isinstance(receipt, dict):
        raise ValueError("Invalid completion receipt")
    hashes = receipt.get("sha256")
    if (not isinstance(hashes, dict) or set(hashes) != HASHED_FILES
            or any(hashes[name] != _sha(output / name) for name in HASHED_FILES)):
        raise ValueError("Scoring output bytes differ from receipt inventory")
    expected = _validate_records(inputs, start, identities, report, _iter_rows(output / "attempts.jsonl"), _iter_rows(output / "scores.jsonl"))
    if (not inputs.backend._same(receipt, {**expected, "sha256": hashes})
            or _bytes(output / "receipt.json") != (_json(receipt) + "\n").encode("utf-8")):
        raise ValueError("Scientific completion/coverage/raw receipt does not replay canonically")
    return {"action": "verify-complete", "run_id": RUN_ID, "stage_sha256": inputs.pin,
            "approval_sha256": start["authorization"]["approval_sha256"], "n_diagnostics": N_DIAGNOSTICS,
            "scientific_forwards": N_SCIENCE, "receipt_sha256": _sha(output / "receipt.json"), "scientific_complete": True}


def verify_complete(*, expected_stage_sha256, output_root=None):
    """Portable CPU replay of complete raw coverage, identity, gates and safety only."""
    inputs = _inputs(_root(), _pin(expected_stage_sha256), cpu=True)
    try:
        return _verify_output(inputs, inputs.root / "runs" / RUN_ID if output_root is None else output_root)
    finally:
        inputs.data.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify-complete", action="store_true")
    parser.add_argument("--expect-stage-sha256", required=True)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    handler = run if args.run else verify_complete if args.verify_complete else check
    result = handler(expected_stage_sha256=args.expect_stage_sha256, output_root=args.output_root)
    sys.stdout.write(_json(result) + "\n")  # Identical canonical UTF-8 JSON/newline to receipt.json for --run.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
