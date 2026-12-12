#!/usr/bin/env python3
"""Authenticated eight-forward calibration only; no science or continuation endpoint."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
import uuid

sys.dont_write_bytecode = True
RUN_ID = "ministral-calibration-v1"
SCHEMA = "ministral-calibration-v1-checkpoint-v1"
PARENT_SHA256 = "993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad"
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "f6fae9795746f63c9be8344932f01275f3c63734"
LETTER_IDS = {"A": 1065, "B": 1066}
EXPORT_FILES = frozenset({"start.json", "identity.json", "attempts.jsonl", "diagnostics.json", "receipt.json"})
HASHED_FILES = EXPORT_FILES - {"receipt.json"}
SUPERVISOR_TOKEN = "EXP02_CALIBRATION_SUPERVISOR_TOKEN"
MAX_RUN_SECONDS = 1680  # 35 minutes less three cleanup and four portable-verification minutes.
MAX_TEMPERATURE_C = 80
MAX_START_TEMPERATURE_C = 70
REQUIREMENTS = {"exact_context_identities": True, "finite_raw_A_B_logprobs": True,
                "maximum_raw_A_B_repeat_drift": 1e-5, "no_numerical_Qwen_comparison": True,
                "recheck_same_session_regime_and_gates_before_science": True,
                "remeasure_science_extrema": True, "study_row_preference_gate": False,
                "synthetic_switch_probability_per_case_at_least": 0.9}
PROMPT_PINS = (
    "3496bb62809ca1e917c650f490e44cf8a03bdfd00e4bb8a49dc9c94e7e00751d",
    "617323aa03a61e57361919d9abb5f854e0f16219d41e7332766de3f480e79fe1",
    "424fdc4a6b44bb93108357aaa062d66889b3613128a164b279abc0230098425f",
    "522bed90826f47ebe3d3c1876e7c2c0b12b37d6b2872749e891d8899460d75fc",
    "f2eab24d771f71a4c274a9139ce09a440c411bac3aa54287f76fe8413a90303a",
    "96e0822de856570d9884e4ce1464ff0666ead59348431c9363165eeb48cd9a2d",
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _clone(value):
    return _loads(_json(value))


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
    path = _path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("A regular file is required")
        return handle.read()


def _read(path):
    return _loads(_bytes(path))


def _sha(path):
    return hashlib.sha256(_bytes(path)).hexdigest()


def _rows(path):
    raw = _bytes(path)
    if not raw or not raw.endswith(b"\n") or any(not line for line in raw.splitlines()):
        raise ValueError("The attempt journal must contain complete nonempty JSON lines")
    return [_loads(line) for line in raw.splitlines()]


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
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


def _bootstrap(root, pin, *, cpu):
    """Authenticate source bytes before executing any sibling, including release."""
    root, stage, release = _bootstrap_payload(root, pin)
    if cpu:
        release.install_cpu_guard()
    release.load_freeze(root, pin)
    return root, stage, release


def _validate_plan(plan):
    if (not isinstance(plan, dict) or set(plan) != {"schema", "parent_sha256", "cases", "requirements", "scientific_forwards"}
            or plan["schema"] != RUN_ID + "-plan-v1" or plan["parent_sha256"] != PARENT_SHA256
            or plan["requirements"] != REQUIREMENTS or type(plan["scientific_forwards"]) is not int
            or plan["scientific_forwards"] != 0 or not isinstance(plan["cases"], list) or len(plan["cases"]) != 8):
        raise ValueError("The authenticated fixed eight-case calibration plan changed")
    for index, case in enumerate(plan["cases"]):
        kind = "synthetic" if index < 4 else "longest" if index < 6 else "repeat"
        source_index = index if index < 4 else (index - 4) % 2
        if (not isinstance(case, dict) or set(case) != {"kind", "source_index", "row"}
                or case["kind"] != kind or type(case["source_index"]) is not int or case["source_index"] != source_index):
            raise ValueError("Calibration sequence/source index changed")
        row = case["row"]
        base = index if index < 6 else index - 2
        order = "cur_first" if index % 2 == 0 else "alt_first"
        layout = "AB" if index < 2 else "BA"
        if (not isinstance(row, dict) or row.get("order") != order or row.get("label_layout") != layout
                or row.get("prompt_sha256") != PROMPT_PINS[base] or row.get("sha256") != PROMPT_PINS[base]
                or row.get("n_tokens") != (685 if index < 4 else 14330)
                or row.get("letter_token_ids") != LETTER_IDS or row.get("model") != MODEL
                or row.get("revision") != REVISION or row.get("status") != "ready_offline"):
            raise ValueError("Frozen diagnostic context identity changed")
        alternative_position = 1 if order == "cur_first" else 0
        switch, keep = layout[alternative_position], layout[1 - alternative_position]
        if (row.get("switch_letter") != switch or row.get("alternative_letter") != switch
                or row.get("keep_letter") != keep or row.get("current_letter") != keep
                or row.get("letters") != {"incumbent": keep, "alternative": switch}):
            raise ValueError("Physical-order/layout A/B answer map changed")
        options = row.get("physical_options")
        if not isinstance(options, list) or len(options) != 2:
            raise ValueError("Exactly two frozen physical options are required")
        for position, option in enumerate(options):
            role = "alternative" if position == alternative_position else "incumbent"
            if (option.get("position") != position + 1 or option.get("role") != role
                    or option.get("letter") != layout[position]):
                raise ValueError("Physical code/evidence identity changed")
        if index < 4:
            if (row.get("problem_id") != "synthetic-add-one" or row.get("b_id") != "synthetic-add-one"
                    or row.get("condition") != "synthetic" or row.get("scientific") is not False
                    or row.get("expected_switch_letter") != switch or row.get("expected_keep_letter") != keep
                    or row.get("minimum_conditional_switch_probability") != 0.9
                    or [option.get("n_pass") for option in options] != ([0, 40] if order == "cur_first" else [40, 0])):
                raise ValueError("Independent Add-one switch key/evidence changed")
        elif (row.get("problem_id"), row.get("b_id"), row.get("condition"), row.get("scientific"),
              row.get("frozen_traversal_index")) != ("3411", "s16", "neutral_full", True, 12 if index % 2 == 0 else 14):
            raise ValueError("Selected actual longest-context identity changed")
        if index >= 6 and row != plan["cases"][index - 2]["row"]:
            raise ValueError("Repeat must duplicate the complete selected original row")


def _encode_row(tokenizer, row):
    """Check frozen text, all token/offset/span bindings, and actual answer suffixes."""
    text = row["text"]
    utf8 = text.encode("utf-8")
    if (hashlib.sha256(utf8).hexdigest() != row["prompt_sha256"] or len(text) != row["chars"]
            or len(utf8) != row["utf8_bytes"]):
        raise ValueError("Frozen prompt bytes changed")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    offsets = [list(pair) for pair in encoded["offset_mapping"]]
    if (len(ids) != row["n_tokens"] or len(offsets) != len(ids)
            or any(type(token) is not int or token < 0 for token in ids)
            or any(len(pair) != 2 or any(type(x) is not int for x in pair)
                   or not 0 <= pair[0] <= pair[1] <= len(text) for pair in offsets)
            or _digest(ids) != row["token_ids_sha256"] or _digest(offsets) != row["offset_mapping_sha256"]):
        raise ValueError("Actual token IDs/offsets differ from frozen per-case observations")
    spans = row["spans"]
    if set(spans) != {"eval", "generation_cue", "history", "history_assistant", "system"}:
        raise ValueError("Unknown frozen semantic span schema")
    for ranges in spans.values():
        if not isinstance(ranges, list) or any(not isinstance(pair, list) or len(pair) != 2
                or any(type(x) is not int for x in pair) or not 0 <= pair[0] <= pair[1] <= len(text) for pair in ranges):
            raise ValueError("Invalid frozen semantic span")
    if len(spans["eval"]) != 1:
        raise ValueError("Exactly one frozen evaluation suffix is required")
    start, end = spans["eval"][0]
    if (text[end:] != "[/INST]" or not ids or ids[-1] != 4 or offsets[-1] != [end, len(text)]
            or row["generation_cue_token_ids"] != [4]):
        raise ValueError("Frozen answer boundary changed")
    for field, value in (("evaluation_sha256", text[start:end]), ("evaluation_suffix_sha256", text[start:]),
                         ("generation_cue_sha256", text[end:])):
        if hashlib.sha256(value.encode("utf-8")).hexdigest() != row[field]:
            raise ValueError("Frozen evaluation/generation suffix changed")
    prefix = tokenizer(text[:start], add_special_tokens=False, return_offsets_mapping=True)
    suffix = tokenizer(text[start:], add_special_tokens=False, return_offsets_mapping=True)
    if (list(prefix["input_ids"]) + list(suffix["input_ids"]) != ids
            or [list(pair) for pair in prefix["offset_mapping"]]
               + [[start + a, start + b] for a, b in suffix["offset_mapping"]] != offsets):
        raise ValueError("Evaluation boundary no longer preserves prefix tokens/offsets")
    for letter, token in LETTER_IDS.items():
        if tokenizer.encode(text + letter, add_special_tokens=False) != ids + [token]:
            raise ValueError("Answer must be exactly one frozen continuation token: " + letter)
    mapped = {name: [i for i, (left, right) in enumerate(offsets) if i > 0 and left < right
                    and any(left < end and right > begin for begin, end in ranges)] for name, ranges in spans.items()}
    if (_digest(mapped) != row["span_token_indices_sha256"]
            or {name: len(indices) for name, indices in mapped.items()} != row["span_predictable_tokens"]
            or row["n_tokens_history"] != (len(prefix["input_ids"]) if spans["history"] else 0)):
        raise ValueError("Actual semantic token span bindings changed")
    for option in row["physical_options"]:
        begin, end = option["code_span"]
        if hashlib.sha256(text[begin:end].encode("utf-8")).hexdigest() != option["code_sha256"]:
            raise ValueError("Frozen physical code payload changed")
    return ids


def _inputs(root, pin, *, cpu):
    root, stage, release = _bootstrap(root, pin, cpu=cpu)
    policy, plan, manifest = (_read(stage / name) for name in ("runtime-policy.json", "plan.json", "weight-manifest.json"))
    _validate_plan(plan)
    weights = release.auth_module(root, pin, "weights.py")
    backend = release.auth_module(root, pin, "backend.py")
    # load_freeze has already authenticated metadata before third-party parsing.
    paths = release.metadata_paths(policy)
    # All tokenizer/config bytes were authenticated above, before third-party parsing.
    # Recheck after loading as well; no trusted-code or download route is enabled.
    snapshot = weights.snapshot_dir()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False,
                                              fix_mistral_regex=True)
    if not tokenizer.is_fast:
        raise ValueError("Pinned fast tokenizer with actual offsets is required")
    for letter, token in LETTER_IDS.items():
        if tokenizer.encode(letter, add_special_tokens=False) != [token]:
            raise ValueError("Frozen standalone A/B token IDs changed")
    template = _bytes(paths["chat_template.jinja"]).decode("utf-8")
    template = template.replace("{today}", policy["tokenizer"]["today"]).replace("{yesterday}", policy["tokenizer"]["yesterday"])
    if hashlib.sha256(template.encode("utf-8")).hexdigest() != policy["tokenizer"]["date_bound_template_sha256"]:
        raise ValueError("Pinned date-bound tokenizer template changed")
    tokenizer.chat_template = template
    expected_dates = {key: policy["tokenizer"][key] for key in ("today", "yesterday")}
    if any(case["row"]["template_sha256"] != policy["tokenizer"]["date_bound_template_sha256"]
           or case["row"]["template_dates"] != expected_dates for case in plan["cases"]):
        raise ValueError("Frozen per-case tokenizer template/date binding changed")
    token_ids = [_encode_row(tokenizer, case["row"]) for case in plan["cases"]]
    weights.check_metadata(manifest, policy)
    release.verify_runtime(policy)
    return SimpleNamespace(root=root, stage=stage, pin=pin, release=release, policy=policy, plan=plan,
                           manifest=manifest, weights=weights, backend=backend, token_ids=token_ids)


def _root():
    return _path(Path(__file__).resolve(strict=True).parent.parent)


def check(root=None, pin=None, *, expected_stage_sha256=None, output_root=None):
    """Read-only actual eight-case CPU check; never access shards, CUDA, or run outputs."""
    pin = _pin(expected_stage_sha256 if expected_stage_sha256 is not None else pin)
    _inputs(_root() if root is None else root, pin, cpu=True)
    return {"action": "check", "run_id": RUN_ID, "stage_sha256": pin, "n_diagnostics": 8,
            "scientific_forwards": 0, "calibration_complete": False, "paid_execution_authorized": False}


def _binding(inputs):
    return {"stage_sha256": inputs.pin, "parent_sha256": PARENT_SHA256,
            **{name.replace(".json", "").replace("-", "_") + "_sha256": _sha(inputs.stage / name)
               for name in ("plan.json", "runtime-policy.json", "weight-manifest.json")}}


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


def _finite(value, *, minimum=None):
    return type(value) in (int, float) and math.isfinite(value) and (minimum is None or value >= minimum)


def _logprobs(value):
    if (not isinstance(value, dict) or set(value) != {"A", "B"}
            or any(not _finite(item) or item > 0 for item in value.values())
            or math.fsum(math.exp(item) for item in value.values()) > 1 + 1e-6):
        raise ValueError("Invalid finite full-vocabulary raw A/B log probabilities")


def _context(case):
    return {"kind": case["kind"], "source_index": case["source_index"],
            "row": {key: value for key, value in case["row"].items() if key != "text"},
            "row_sha256": _digest(case["row"])}


def _gate(index, case, observation, observations):
    raw = observation["raw_logprob"]
    _logprobs(raw)
    if index < 4:
        row = case["row"]
        position = 1 if row["order"] == "cur_first" else 0
        correct = row["label_layout"][position]  # Independent of row's switch/keep map.
        other = "B" if correct == "A" else "A"
        margin = raw[correct] - raw[other]
        probability = 1 / (1 + math.exp(-margin)) if margin >= 0 else math.exp(margin) / (1 + math.exp(margin))
        if probability < 0.9:
            raise ValueError("Synthetic Add-one switch gate failed; no further forwards permitted")
        return {"kind": "synthetic-switch", "correct_switch_letter": correct,
                "conditional_switch_probability": probability, "minimum": 0.9}
    if index >= 6:
        original = observations[index - 2]["raw_logprob"]
        drift = {letter: abs(raw[letter] - original[letter]) for letter in LETTER_IDS}
        if any(value > 1e-5 for value in drift.values()):
            raise ValueError("Raw A/B repeat drift exceeds 1e-5; no further forwards permitted")
        return {"kind": "raw-repeat", "repeat_of": index - 2, "absolute_drift": drift, "maximum": 1e-5}
    return {"kind": "longest-feasibility", "preference_gate": False}


def _oracle(raw, metric, *, first):
    oracle = metric["oracle"]
    if not first:
        if oracle is not None:
            raise ValueError("Only first synthetic may carry same-forward oracle evidence")
        return
    if not isinstance(oracle, dict):
        raise ValueError("First synthetic requires raw same-forward numerical oracle evidence")
    _logprobs(oracle["raw_logprob"])
    if any(abs(raw[letter] - oracle["raw_logprob"][letter]) > 1e-5 for letter in LETTER_IDS):
        raise ValueError("Raw letters differ from same-forward numerical oracle")


def _thermal_record(value):
    if (not isinstance(value, dict) or set(value) != {"monotonic_ns", "uuid", "name", "driver", "memory_mib", "temperature_c", "power_w"}
            or type(value["monotonic_ns"]) is not int or value["monotonic_ns"] <= 0
            or not isinstance(value["uuid"], str) or re.fullmatch(r"GPU-[0-9a-fA-F-]+", value["uuid"]) is None
            or value["name"] != "NVIDIA A100 80GB PCIe" or value["memory_mib"] != 81920
            or not isinstance(value["driver"], str) or not value["driver"]
            or not _finite(value["temperature_c"], minimum=0) or value["temperature_c"] >= MAX_TEMPERATURE_C
            or not _finite(value["power_w"], minimum=0)):
        raise ValueError("GPU thermal/device safety gate failed")


class _ThermalGuard:
    """Sample throughout loading/forwards; fail main thread on unsafe telemetry."""
    def __init__(self):
        self.samples = []
        self.error = None
        self.stop = threading.Event()
        self.lock = threading.Lock()

    def sample(self):
        with self.lock:
            if self.error is not None:
                raise RuntimeError("Background GPU thermal guard failed") from self.error
            result = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total,temperature.gpu,power.draw",
                                     "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=5)
            lines = result.stdout.strip().splitlines()
            if len(lines) != 1:
                raise ValueError("Exactly one dedicated A100 GPU is required")
            fields = [part.strip() for part in lines[0].split(",")]
            if len(fields) != 6:
                raise ValueError("Malformed nvidia-smi telemetry")
            record = {"monotonic_ns": time.monotonic_ns(), "uuid": fields[0], "name": fields[1], "driver": fields[2],
                      "memory_mib": int(fields[3]), "temperature_c": float(fields[4]), "power_w": float(fields[5])}
            _thermal_record(record)
            if self.samples and any(record[name] != self.samples[0][name] for name in ("uuid", "name", "driver", "memory_mib")):
                raise ValueError("GPU identity changed under exclusive deployment lock")
            self.samples.append(record)
            return _clone(record)

    def _watch(self):
        while not self.stop.wait(1):
            try:
                self.sample()
            except BaseException as error:
                self.error = error
                os.kill(os.getpid(), signal.SIGUSR1)
                return

    def __enter__(self):
        first = self.sample()
        if first["temperature_c"] > MAX_START_TEMPERATURE_C:
            raise ValueError("GPU too warm to begin calibration; no cooldown/retry is authorized")
        self.previous_handler = signal.getsignal(signal.SIGUSR1)
        def interrupted(signum, frame):
            raise RuntimeError("Unsafe or unavailable GPU telemetry; abort calibration") from self.error
        signal.signal(signal.SIGUSR1, interrupted)
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, value, traceback):
        self.stop.set()
        self.thread.join(timeout=6)
        signal.signal(signal.SIGUSR1, self.previous_handler)
        if kind is None:
            if self.thread.is_alive():
                raise RuntimeError("Thermal guard did not stop")
            self.sample()


@contextmanager
def _gpu_lock():
    fd = os.open("/tmp/exp02-gpu.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("GPU deployment lock must be a regular persistent file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)  # Never unlink: all deployments must contend on this inode.


def _start(inputs, authorization):
    return {"schema": SCHEMA, "run_id": RUN_ID, "binding": _binding(inputs), "attempt_id": uuid.uuid4().hex,
            "authorization": _clone(authorization), "status": "incomplete", "n_diagnostics_expected": 8,
            "scientific_forwards": 0, "started_unix_ns": time.time_ns(), "started_monotonic_ns": time.monotonic_ns(),
            "no_retry": True, "science_authorized": False}


def _attempt(inputs, scorer, identity, guard, handle, start, index, observations):
    case = inputs.plan["cases"][index]
    before = guard.sample()
    begin = {"event": "begin", "index": index, "attempt_id": start["attempt_id"], "context": _context(case),
             "monotonic_ns": time.monotonic_ns()}
    _append(handle, begin)  # Durable before the only score call; never retry after this claim.
    observation = None
    try:
        raw, metric = scorer.score(inputs.token_ids[index], dict(LETTER_IDS), oracle=index == 0)
        # Preserve returned JSON-safe evidence even if telemetry, identity or a gate fails next.
        observation = {"index": index, "context": _context(case),
                       "started_monotonic_ns": begin["monotonic_ns"], "ended_monotonic_ns": time.monotonic_ns(),
                       "thermal_before": before, "thermal_after": None}
        observation["raw_logprob"] = _clone(raw)  # NaN/Infinity never reach the durable JSON journal.
        observation["metrics"] = _clone(metric)
        observation["thermal_after"] = guard.sample()
        observation["ended_monotonic_ns"] = time.monotonic_ns()
        inputs.backend.validate_metrics(metric, n_tokens=case["row"]["n_tokens"], oracle=index == 0)
        _logprobs(raw)
        _oracle(raw, metric, first=index == 0)
        if metric["memory_total_bytes"] != identity["device"]["total_memory_bytes"]:
            raise ValueError("Forward memory/device identity changed")
        if _clone(scorer.identity) != identity:
            raise ValueError("Backend runtime identity changed during calibration")
        observation["gate"] = _gate(index, case, observation, observations)
        _append(handle, {"event": "end", "index": index, "attempt_id": start["attempt_id"], "status": "ok",
                         "monotonic_ns": observation["ended_monotonic_ns"], "observation_sha256": _digest(observation),
                         "observation": observation})
        return observation
    except BaseException as error:
        _append(handle, {"event": "end", "index": index, "attempt_id": start["attempt_id"], "status": "failed",
                         "monotonic_ns": time.monotonic_ns(), "observation": observation,
                         "error": {"type": type(error).__name__, "message": str(error)}})
        raise


def _validate_start(start, inputs):
    fields = {"schema", "run_id", "binding", "attempt_id", "authorization", "status", "n_diagnostics_expected",
              "scientific_forwards", "started_unix_ns", "started_monotonic_ns", "no_retry", "science_authorized"}
    if (not isinstance(start, dict) or set(start) != fields or start["schema"] != SCHEMA or start["run_id"] != RUN_ID
            or start["binding"] != _binding(inputs) or start["status"] != "incomplete"
            or start["n_diagnostics_expected"] != 8 or type(start["scientific_forwards"]) is not int or start["scientific_forwards"] != 0
            or start["no_retry"] is not True or start["science_authorized"] is not False
            or not isinstance(start["attempt_id"], str) or re.fullmatch(r"[0-9a-f]{32}", start["attempt_id"]) is None
            or any(type(start[name]) is not int or start[name] <= 0 for name in ("started_unix_ns", "started_monotonic_ns"))):
        raise ValueError("Invalid calibration start/binding/count/timing record")
    _authorization(start["authorization"], inputs.pin)


def _validate_records(inputs, start, identities, report, attempts):
    """Replay raw observations, never a recorded passed flag or claimed summary."""
    _validate_start(start, inputs)
    if (not isinstance(identities, dict) or set(identities) != {"schema", "run_id", "binding", "attempt_id", "initial", "final"}
            or any(identities[name] != start[name] for name in ("schema", "run_id", "binding", "attempt_id"))):
        raise ValueError("Invalid numerical identity envelope")
    for name in ("initial", "final"):
        inputs.backend.validate_identity(identities[name], inputs.policy)
    if identities["initial"] != identities["final"]:
        raise ValueError("Initial/final backend identity changed")
    fields = {"schema", "run_id", "binding", "attempt_id", "status", "observations", "weights", "thermal",
              "ended_monotonic_ns", "ended_unix_ns", "scientific_forwards"}
    if (not isinstance(report, dict) or set(report) != fields or report["status"] != "complete"
            or any(report[name] != start[name] for name in ("schema", "run_id", "binding", "attempt_id"))
            or type(report["scientific_forwards"]) is not int or report["scientific_forwards"] != 0
            or not isinstance(report["observations"], list) or len(report["observations"]) != 8):
        raise ValueError("Incomplete or altered diagnostic report")
    elapsed_ns = report["ended_monotonic_ns"] - start["started_monotonic_ns"]
    if (type(report["ended_monotonic_ns"]) is not int or not 0 < elapsed_ns <= MAX_RUN_SECONDS * 1_000_000_000
            or type(report["ended_unix_ns"]) is not int or report["ended_unix_ns"] <= start["started_unix_ns"]
            or abs((report["ended_unix_ns"] - start["started_unix_ns"]) - elapsed_ns) > 5_000_000_000):
        raise ValueError("Invalid calibration wall/monotonic time or authorized runtime budget")
    inputs.weights.validate_receipt(report["weights"], inputs.manifest, inputs.policy)
    thermal = report["thermal"]
    if not isinstance(thermal, list) or not thermal:
        raise ValueError("Missing continuous GPU thermal telemetry")
    previous = start["started_monotonic_ns"]
    sample_digests = set()
    for sample in thermal:
        _thermal_record(sample)
        if not previous < sample["monotonic_ns"] <= report["ended_monotonic_ns"]:
            raise ValueError("Thermal timestamps changed or lie outside the run")
        if (sample["monotonic_ns"] - previous) > 10_000_000_000:
            raise ValueError("GPU thermal telemetry has an unsafe sampling gap")
        if any(sample[name] != thermal[0][name] for name in ("uuid", "name", "driver", "memory_mib")):
            raise ValueError("GPU identity changed in thermal journal")
        sample_digests.add(_digest(sample))
        previous = sample["monotonic_ns"]
    if thermal[0]["temperature_c"] > MAX_START_TEMPERATURE_C or report["ended_monotonic_ns"] - previous > 10_000_000_000:
        raise ValueError("GPU start/end thermal safety coverage failed")
    if (thermal[0]["uuid"].removeprefix("GPU-").lower()
            != identities["initial"]["device"]["uuid"].removeprefix("GPU-").lower()):
        raise ValueError("Thermal guard and numerical backend observed different GPUs")
    if len(attempts) != 16:
        raise ValueError("Exactly eight durable begin/end attempt pairs are required")
    previous = start["started_monotonic_ns"]
    observations = report["observations"]
    for index, (case, observation) in enumerate(zip(inputs.plan["cases"], observations, strict=True)):
        expected_fields = {"index", "context", "raw_logprob", "metrics", "started_monotonic_ns", "ended_monotonic_ns",
                           "thermal_before", "thermal_after", "gate"}
        if (not isinstance(observation, dict) or set(observation) != expected_fields or type(observation["index"]) is not int
                or observation["index"] != index or observation["context"] != _context(case)):
            raise ValueError("Diagnostic observation/context sequence changed")
        begin, end = observation["started_monotonic_ns"], observation["ended_monotonic_ns"]
        if (type(begin) is not int or type(end) is not int or not previous < begin < end <= report["ended_monotonic_ns"]):
            raise ValueError("Diagnostic begin/end ordering changed")
        previous = end
        for name in ("thermal_before", "thermal_after"):
            if _digest(observation[name]) not in sample_digests:
                raise ValueError("Forward thermal sample absent from continuous guard evidence")
        if not observation["thermal_before"]["monotonic_ns"] <= begin < observation["thermal_after"]["monotonic_ns"] <= end:
            raise ValueError("Forward lacks before/after thermal safety evidence")
        raw, metric = observation["raw_logprob"], observation["metrics"]
        _logprobs(raw)
        inputs.backend.validate_metrics(metric, n_tokens=case["row"]["n_tokens"], oracle=index == 0)
        _oracle(raw, metric, first=index == 0)
        if (metric["memory_total_bytes"] != identities["initial"]["device"]["total_memory_bytes"]
                or metric["wall_seconds"] > (end - begin) / 1e9 + 0.01):
            raise ValueError("Recorded forward memory/time does not match actual attempt")
        if observation["gate"] != _gate(index, case, observation, observations):
            raise ValueError("Claimed gate does not replay from independent raw observations")
        expected_begin = {"event": "begin", "index": index, "attempt_id": start["attempt_id"],
                          "context": _context(case), "monotonic_ns": begin}
        expected_end = {"event": "end", "index": index, "attempt_id": start["attempt_id"], "status": "ok",
                        "monotonic_ns": end, "observation_sha256": _digest(observation), "observation": observation}
        if attempts[index * 2:index * 2 + 2] != [expected_begin, expected_end]:
            raise ValueError("Durable attempt journal differs from actual observations")
    load_seconds = identities["initial"]["loading"]["wall_seconds"]
    if (load_seconds > (observations[0]["started_monotonic_ns"] - start["started_monotonic_ns"]) / 1e9 + 0.01
            or load_seconds + math.fsum(item["metrics"]["wall_seconds"] for item in observations) > elapsed_ns / 1e9 + 0.01):
        raise ValueError("Loading/forward measurements exceed the actual one-shot runtime budget")
    return {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
            "approval_sha256": start["authorization"]["approval_sha256"], "status": "complete", "calibration_complete": True,
            "n_diagnostics": 8, "forward_count": 8, "attempted_forwards": 8, "completed_forwards": 8, "scientific_forwards": 0,
            "wall_seconds": elapsed_ns / 1e9, "load_wall_seconds": load_seconds,
            "forward_wall_seconds": math.fsum(item["metrics"]["wall_seconds"] for item in observations),
            "peak_allocated_bytes": max(identities["initial"]["loading"]["peak_allocated_bytes"],
                                        max(item["metrics"]["peak_allocated_bytes"] for item in observations)),
            "peak_reserved_bytes": max(identities["initial"]["loading"]["peak_reserved_bytes"],
                                       max(item["metrics"]["peak_reserved_bytes"] for item in observations)),
            "maximum_temperature_c": max(item["temperature_c"] for item in thermal),
            "maximum_repeat_drift": max(value for item in observations[6:] for value in item["gate"]["absolute_drift"].values()),
            "raw_parity": _clone(observations[0]["metrics"]["oracle"]), "science_authorized": False,
            "analysis": "not-performed", "retry_authorized": False, "continuation_authorized": False}


def _execute(inputs, output, authorization):
    start = _start(inputs, authorization)
    observations = []
    guard = None
    try:
        _create(output / "start.json", start)
        with (output / "attempts.jsonl").open("x", encoding="utf-8") as handle:
            with _ThermalGuard() as guard:
                with inputs.weights.verified_snapshot(inputs.manifest, inputs.policy) as (snapshot, paths, weight_receipt):
                    scorer = inputs.backend.load_backend(snapshot, paths, inputs.policy)
                    try:
                        initial = _clone(scorer.identity)
                        inputs.backend.validate_identity(initial, inputs.policy)
                        for index in range(8):
                            if time.monotonic_ns() - start["started_monotonic_ns"] >= MAX_RUN_SECONDS * 1_000_000_000:
                                raise TimeoutError("Calibration runtime budget exhausted; no extension/retry")
                            observations.append(_attempt(inputs, scorer, initial, guard, handle, start, index, observations))
                        final = _clone(scorer.identity)
                        if final != initial:
                            raise ValueError("Backend identity changed after final diagnostic")
                    finally:
                        scorer.close()
        # Exiting both guards is mandatory before a complete receipt can exist.
        report = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                  "status": "complete", "observations": observations, "weights": _clone(weight_receipt),
                  "thermal": _clone(guard.samples), "ended_monotonic_ns": time.monotonic_ns(), "ended_unix_ns": time.time_ns(),
                  "scientific_forwards": 0}
        identities = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                      "initial": initial, "final": final}
        receipt = _validate_records(inputs, start, identities, report, _rows(output / "attempts.jsonl"))
        _create(output / "identity.json", identities)
        _create(output / "diagnostics.json", report)
        if {path.name for path in output.iterdir()} != HASHED_FILES:
            raise ValueError("Unexpected file in calibration output")
        receipt["sha256"] = {name: _sha(output / name) for name in sorted(HASHED_FILES)}
        _create(output / "receipt.json", receipt)  # Sole complete marker; created last.
        return _clone(receipt)
    except BaseException as error:
        failure = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                   "status": "failed", "calibration_complete": False, "completed_diagnostics": len(observations),
                   "forward_count": None, "forward_count_lower_bound": len(observations), "scientific_forwards": 0,
                   "error": {"type": type(error).__name__, "message": str(error)},
                   "analysis": "not-performed", "retry_authorized": False, "continuation_authorized": False}
        if not (output / "diagnostics.json").exists():
            _create(output / "diagnostics.json", {
                "schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                "status": "failed", "calibration_complete": False, "observations": observations,
                "thermal": _clone(guard.samples) if guard is not None else [],
                "ended_monotonic_ns": time.monotonic_ns(), "ended_unix_ns": time.time_ns(),
                "scientific_forwards": 0, "error": failure["error"]})
        if not (output / "failure.json").exists():
            _create(output / "failure.json", failure)
        raise


def run(*, expected_stage_sha256, output_root=None):
    """Supervisor-only one-shot entrypoint; no direct run, retry, resume, or science."""
    root, pin = _root(), _pin(expected_stage_sha256)
    output = _path(root / "runs" / RUN_ID)
    if output_root is not None and (not Path(output_root).is_absolute() or _path(output_root) != output):
        raise ValueError("Run output must be the canonical absolute one-shot stage directory")
    token = os.environ.get(SUPERVISOR_TOKEN, "")
    if re.fullmatch(r"[0-9a-f]{32}", token) is None:
        raise ValueError("Run requires the genuine owned calibration supervisor")
    # Authenticate/authorize before numerical libraries, cached tokenizer, GPU probes, or weights.
    _, _, release = _bootstrap_payload(root, pin)
    launch = release.auth_module(root, pin, "launch.sh")
    authorization = launch.authorize_checkpoint(root, pin, output)
    _authorization(authorization, pin)
    if authorization["operation_token"] != token:
        raise ValueError("Supervisor token differs from genuine authorization")
    if output.exists():
        raise FileExistsError("An existing calibration attempt may never be retried or resumed")
    inputs = _inputs(root, pin, cpu=False)
    with _gpu_lock():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir(exist_ok=False)
        _sync_dir(output.parent)
        return _execute(inputs, output, authorization)


def _bootstrap_payload(root, pin):
    # Shared bootstrap without runtime metadata: authorization must precede live setup.
    # The release bootstrap below is independently authenticated, not imported first.
    root, pin = _path(root), _pin(pin)
    stage = root / RUN_ID
    raw = _bytes(stage / "freeze.json")
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Stage freeze differs from the controller-held SHA256")
    freeze = _loads(raw)
    for name in ("release.py", "checkpoint.py"):
        path = stage / name
        record, data = freeze["files"][RUN_ID + "/" + name], _bytes(path)
        if (hashlib.sha256(data).hexdigest() != record["sha256"] or len(data) != record["size"]
                or stat.S_IMODE(path.stat().st_mode) != 0o644):
            raise ValueError("Executable source differs from authenticated freeze")
        if name == "release.py":
            source = data
    if _path(__file__) != stage / "checkpoint.py":
        raise ValueError("Use the installed authenticated checkpoint executable")
    release = ModuleType("_ministral_calibration_payload_" + pin)
    release.__file__ = str(stage / "release.py")
    exec(compile(source, release.__file__, "exec"), release.__dict__)
    release.verify_payload(root, pin)
    return root, stage, release


def _verify_output(inputs, output):
    output = _path(output)
    if not output.is_dir() or {path.name for path in output.iterdir()} != EXPORT_FILES:
        raise ValueError("Calibration export is incomplete or outside the exact flat file allowlist")
    if any(path.is_symlink() or not path.is_file() for path in output.iterdir()):
        raise ValueError("Calibration export must contain only regular non-symlink files")
    start, identities, report, receipt = (_read(output / name) for name in
                                         ("start.json", "identity.json", "diagnostics.json", "receipt.json"))
    hashes = receipt.get("sha256")
    if (not isinstance(hashes, dict) or set(hashes) != HASHED_FILES
            or any(hashes[name] != _sha(output / name) for name in HASHED_FILES)):
        raise ValueError("Calibration output bytes differ from receipt inventory")
    expected = _validate_records(inputs, start, identities, report, _rows(output / "attempts.jsonl"))
    if receipt != {**expected, "sha256": hashes}:
        raise ValueError("Calibration completion/metrics/raw-parity receipt does not replay")
    return {"action": "verify-complete", "run_id": RUN_ID, "stage_sha256": inputs.pin,
            "approval_sha256": start["authorization"]["approval_sha256"], "n_diagnostics": 8,
            "scientific_forwards": 0, "receipt_sha256": _sha(output / "receipt.json"), "calibration_complete": True}


def verify_complete(*, expected_stage_sha256, output_root=None):
    """Portable CPU replay from raw records; no CUDA, real weights, or parent files."""
    inputs = _inputs(_root(), _pin(expected_stage_sha256), cpu=True)
    output = inputs.root / "runs" / RUN_ID if output_root is None else output_root
    return _verify_output(inputs, output)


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
    sys.stdout.write(_json(result) + "\n")  # Same encoder/newline as the actual immutable receipt.json.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
