#!/usr/bin/env python3
"""Create-only Granite calibration and CPU-only blinded return assessment.

Only ``calibrate`` can launch the private worker, and only with separately pinned
external approval. There is deliberately no scoring or study command.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import types

FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
MODEL = "ibm-granite/granite-3.3-8b-instruct"
REVISION = "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
PARSER_SHA256 = "c76924167ae01c1401eabd842b70345419d1b05e900925562d02b6dbcd7c71b8"
SUPERVISOR_SHA256 = "9aeecaadfa6a4d147b05339a3aeca0ee46afc63afef9139d3915c27d6d02d963"
DESIGN_SHA256 = hashlib.sha256(("granite-calibration-v1|" + MODEL + "|" + REVISION).encode()).hexdigest()
PAYLOAD = {"token_ids", "text", "finish_reason", "first_logprob"}
ROW_FIELDS = set(FIELDS) | PAYLOAD | {"seed", "prompt_sha256", "token_ids_sha256", "session_sha256"}
APPROVAL_FIELDS = {"schema", "mode", "stage_sha256", "approval_id", "created_utc", "not_before_utc", "expires_utc", "host", "paths", "budget", "limits", "supervision", "custody"}
RECEIPT_FIELDS = {"schema", "mode", "stage_sha256", "approval_sha256", "status", "sessions", "rows_sha256", "attempts_sha256", "interrupted_sha256", "completed_cells", "attempted_cells", "wall_seconds", "operations"}


class InvalidReturn(ValueError):
    """Assessor-safe failure, with no raw exception channel."""


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def exact(value, fields):
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError("wrong fields")
    return value


def number(value, minimum=0, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum or positive and value == minimum:
        raise ValueError("invalid finite number")
    return value


def integer(value, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or maximum is not None and value > maximum:
        raise ValueError("invalid integer")
    return value


def digest(value):
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("invalid digest")
    return value


def string(value):
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError("invalid string")
    return value


def utc(value):
    if type(value) is not str or re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", value) is None:
        raise ValueError("invalid UTC")
    return dt.datetime.fromisoformat(value[:-1] + "+00:00").timestamp()


def safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("symlink evidence")
    return path


def read(path):
    path = safe(path)
    if not path.is_file():
        raise ValueError("missing regular evidence")
    return path.read_bytes()


def pinned(path, pin):
    digest(pin)
    raw = read(path)
    if sha(raw) != pin:
        raise ValueError("pin mismatch")
    return loads(raw)


def load_source(stage, name, freeze):
    relative = name + ".py"
    raw = read(safe(stage) / relative)
    if sha(raw) != freeze["files"].get(relative):
        raise ValueError("source pin mismatch")
    if relative == "parser.py" and sha(raw) != PARSER_SHA256 or relative == "dependencies/supervisor.py" and sha(raw) != SUPERVISOR_SHA256:
        raise ValueError("reviewed source mismatch")
    module = types.ModuleType("_gc_" + name.replace("/", "_") + "_" + sha(raw))
    module.__file__ = str(safe(stage) / relative)
    sys.modules[module.__name__] = module
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    return module


def bootstrap(stage, pin):
    """Authenticate every frozen file before importing any package-local code."""
    stage = safe(stage)
    freeze = pinned(stage / "freeze.json", pin)
    if freeze.get("schema") != "granite-calibration-freeze-v1" or freeze.get("model_id") != MODEL or freeze.get("revision") != REVISION:
        raise ValueError("wrong calibration freeze")
    files = freeze.get("files")
    required = {"job.py", "native.py", "parser.py", "gate.py", "model-lock.json", "input/plan.json", "input/prompts.jsonl", "dependencies/supervisor.py"}
    if type(files) is not dict or not required <= set(files):
        raise ValueError("incomplete freeze")
    for name, pin_value in files.items():
        digest(pin_value)
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or str(path) != name:
            raise ValueError("unsafe frozen path")
        if sha(read(stage / path)) != pin_value:
            raise ValueError("frozen byte mismatch")
    if files["parser.py"] != PARSER_SHA256 or files["dependencies/supervisor.py"] != SUPERVISOR_SHA256:
        raise ValueError("reviewed source not frozen")
    return freeze


def seed(cell):
    material = "|".join(("granite-calibration-v1", "granite", *(cell[n] for n in FIELDS), "0"))
    expected = int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big") & ((1 << 63) - 1)
    if type(cell.get("seed")) is not int or cell["seed"] != expected:
        raise ValueError("seed mismatch")
    return expected


def key(cell):
    return tuple(cell[n] for n in FIELDS)


def verified_inputs(stage, freeze, native, tokenizer, gate):
    plan_raw = read(Path(stage) / "input/plan.json")
    if sha(plan_raw) != freeze["files"]["input/plan.json"]:
        raise ValueError("plan source pin mismatch")
    plan = loads(plan_raw)
    gate.validate_plan(plan)
    if plan.get("model_id") != MODEL or plan.get("revision") != REVISION:
        raise ValueError("plan model mismatch")
    raw = read(Path(stage) / "input/prompts.jsonl")
    if sha(raw) != freeze["files"]["input/prompts.jsonl"]:
        raise ValueError("prompt source pin mismatch")
    lines = raw.splitlines(keepends=True)
    if len(lines) != 80 or any(not line.endswith(b"\n") for line in lines):
        raise ValueError("invalid prompt journal")
    result = []
    for cell, line in zip(plan["cells"], lines):
        prompt = exact(loads(line), {*FIELDS, "text", "token_ids"})
        if key(prompt) != key(cell) or type(prompt["text"]) is not str:
            raise ValueError("prompt identity mismatch")
        ids = prompt["token_ids"]
        for letter in ("A", "B"):
            label_ids = tokenizer.encode(letter, add_special_tokens=False)
            if len(label_ids) != 1 or tokenizer.encode(prompt["text"] + letter, add_special_tokens=False) != ids + label_ids:
                raise ValueError("standalone score token is not an answer-boundary continuation")
        if type(ids) is not list or not ids or any(type(i) is not int or i < 0 or i >= len(tokenizer) for i in ids):
            raise ValueError("invalid native input IDs")
        # text is the complete rendered native prompt, not a user-body alias.
        actual = tokenizer.encode(prompt["text"], add_special_tokens=False)
        if actual != ids or tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != prompt["text"]:
            raise ValueError("native input serialization mismatch")
        if sha(prompt["text"].encode()) != cell.get("prompt_sha256") or sha(compact(ids)) != cell.get("token_ids_sha256") or len(ids) != cell.get("n_tokens"):
            raise ValueError("native input byte/ID binding mismatch")
        # Replay native serialization from the separately sealed source body when
        # present; otherwise native.validate_prompt checks the complete wrapper.
        native.validate_prompt(tokenizer, prompt["text"], ids)
        seed(cell)
        result.append((cell, ids))
    config = loads(read(Path(stage) / "model/config.json"))
    if max(len(ids) for _, ids in result) + 128 > integer(config["max_position_embeddings"], 1):
        raise ValueError("insufficient native context")
    return plan, result


def validate_approval(approval, stage_pin):
    exact(approval, APPROVAL_FIELDS)
    if approval["schema"] != "granite-calibration-approval-v1" or approval["mode"] != "calibration" or approval["stage_sha256"] != stage_pin:
        raise ValueError("calibration-only approval mismatch")
    string(approval["approval_id"])
    created, start, expires = (utc(approval[n]) for n in ("created_utc", "not_before_utc", "expires_utc"))
    if not created <= start < expires:
        raise ValueError("approval time order")
    host = exact(approval["host"], {"hostname", "machine_id_sha256", "gpu_uuid", "gpu_name", "mount"})
    for name in ("hostname", "gpu_uuid", "gpu_name"):
        string(host[name])
    digest(host["machine_id_sha256"])
    mount = exact(host["mount"], {"target", "source", "fstype", "uuid"})
    for value in mount.values():
        string(value)
    paths = exact(approval["paths"], {"stage", "run_dir", "python", "python_realpath", "weight_dir", "ledger"})
    for value in (*paths.values(), mount["target"]):
        if not Path(string(value)).is_absolute() or os.path.normpath(value) != value:
            raise ValueError("noncanonical approval path")
    root = Path(mount["target"])
    for name in ("stage", "run_dir", "weight_dir", "ledger"):
        if not Path(paths[name]).is_relative_to(root) or Path(paths[name]) == root:
            raise ValueError("custody outside approved persistent mount")
    if paths["ledger"] != str(root / "ops/granite-calibration-claims"):
        raise ValueError("one-use ledger must be fixed on the approved volume")
    custody_paths = [Path(paths[name]) for name in ("stage", "run_dir", "weight_dir", "ledger")]
    if any(left.is_relative_to(right) or right.is_relative_to(left) for index, left in enumerate(custody_paths) for right in custody_paths[index + 1:]):
        raise ValueError("overlapping custody paths")
    budget = exact(approval["budget"], {"currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc", "cap"})
    string(budget["currency"])
    rate, accrued, cap = number(budget["all_in_hourly_rate"], positive=True), number(budget["accrued_spend"]), number(budget["cap"], positive=True)
    basis = utc(budget["as_of_utc"])
    if accrued >= cap or basis > created:
        raise ValueError("invalid accounting basis")
    limits = exact(approval["limits"], {"wall_seconds", "kill_utc", "provider_deadline_utc", "max_gpu_temperature_c", "min_free_disk_bytes"})
    number(limits["wall_seconds"], positive=True)
    number(limits["max_gpu_temperature_c"], positive=True)
    integer(limits["min_free_disk_bytes"])
    kill, provider = utc(limits["kill_utc"]), utc(limits["provider_deadline_utc"])
    if not expires <= kill <= provider or provider - kill < 60 or accrued + rate * (provider - basis) / 3600 > cap:
        raise ValueError("unfunded deadlines or missing cleanup reserve")
    supervision = exact(approval["supervision"], {"operator", "provider_stop_owner", "accounting_owner", "disconnect_safe"})
    for name in ("operator", "provider_stop_owner", "accounting_owner"):
        string(supervision[name])
    if supervision["disconnect_safe"] is not True:
        raise ValueError("disconnected supervision required")
    custody = exact(approval["custody"], {"raw_custodian", "blind_assessor"})
    if string(custody["raw_custodian"]).casefold() == string(custody["blind_assessor"]).casefold():
        raise ValueError("distinct raw custodian and blind assessor required")


def label_mass(logs):
    exact(logs, {"A", "B"})
    for value in logs.values():
        if type(value) not in (int, float) or not math.isfinite(value) or value > 0:
            raise ValueError("invalid exact-label log probability")
    maximum = max(logs.values())
    logmass = maximum + math.log(math.exp(logs["A"] - maximum) + math.exp(logs["B"] - maximum))
    # A whole-vocabulary IEEE FP32 log_softmax can round its dominant log
    # probability to zero while retaining a tiny finite competing probability.
    # Permit only a few FP32 ulps of total-mass roundoff, never renormalize.
    if logmass > 3e-7:
        raise ValueError("label probability mass exceeds one")
    return min(1.0, math.exp(logmass))


def validate_payload(payload, tokenizer, stop_ids):
    exact(payload, PAYLOAD)
    ids = payload["token_ids"]
    if type(ids) is not list or not 1 <= len(ids) <= 128 or any(type(i) is not int or not 0 <= i < len(tokenizer) for i in ids):
        raise ValueError("invalid completion IDs")
    stopped = ids[-1] in stop_ids
    if any(i in stop_ids for i in ids[:-1]) or payload["finish_reason"] != ("eos" if stopped else "length") or not stopped and len(ids) != 128:
        raise ValueError("stop/length mismatch")
    decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if type(payload["text"]) is not str or payload["text"] != decoded:
        raise ValueError("full decoded suffix mismatch")
    mass = label_mass(payload["first_logprob"])
    # Preserve full suffix in raw journal; only the actual terminal stop ID is
    # removed for grammar intake. Other special tokens remain visible/rejected.
    parser_text = tokenizer.decode(ids[:-1] if stopped else ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return parser_text, mass


def stop_set(stage, tokenizer):
    generation = loads(read(Path(stage) / "model/generation_config.json"))
    config = loads(read(Path(stage) / "model/config.json"))
    def normalize(value):
        return value if type(value) is list else [value]
    expected = normalize(generation["eos_token_id"])
    if not expected or len(set(expected)) != len(expected) or any(type(i) is not int or not 0 <= i < len(tokenizer) for i in expected):
        raise ValueError("invalid frozen stop IDs")
    if set(normalize(config["eos_token_id"])) != set(expected) or tokenizer.eos_token_id not in expected:
        raise ValueError("stop configuration disagreement")
    return sorted(expected)


def validate_session(stage, session, tokenizer, maximum, approval):
    """Independent CPU checks; never trusts runtime's own validation verdict."""
    exact(session, {"identity", "preflight"})
    identity, evidence = session["identity"], session["preflight"]
    exact(identity, {"schema", "repo", "revision", "metadata", "weights", "runtime", "device", "precision", "model", "sampling", "labels"})
    lock = loads(read(Path(stage) / "model-lock.json"))
    expected_weights = {name: {field: entry[field] for field in ("sha256", "size")} for name, entry in lock["weights"].items()}
    if identity["schema"] != "granite-native-session-v1" or identity["repo"] != MODEL or identity["revision"] != REVISION or identity["metadata"] != lock["metadata"] or identity["weights"] != expected_weights:
        raise ValueError("session checkpoint identity mismatch")
    config = loads(read(Path(stage) / "model/config.json"))
    expected_model = {"class": "GraniteModel", "vocab_size": config["vocab_size"], "hidden_size": config["hidden_size"],
                      **{name: config[name] for name in ("embedding_multiplier", "attention_multiplier", "residual_multiplier", "logits_scaling")},
                      "tied_checkpoint": config["tie_word_embeddings"]}
    if compact(identity["model"]) != compact(expected_model) or len(tokenizer) != config["vocab_size"]:
        raise ValueError("model numerical architecture mismatch")
    if compact(identity["precision"]) != compact({"body": "bfloat16", "head": "float32", "log_softmax": "float32", "fp32_matmul": "ieee", "tf32": False, "autocast": False}):
        raise ValueError("numerical precision mismatch")
    stops = stop_set(stage, tokenizer)
    if compact(identity["sampling"]) != compact({"temperature": 1.0, "top_k": None, "top_p": None, "repetition_penalty": None, "rng": "numpy.random.PCG64", "method": "full-vocab-inverse-cdf", "max_new_tokens": 128, "stop_ids": stops}):
        raise ValueError("unrestricted sampling identity mismatch")
    labels = {letter: {form: tokenizer.encode(prefix + letter, add_special_tokens=False) for form, prefix in (("plain", ""), ("space", " "))} for letter in ("A", "B")}
    if identity["labels"] != labels or any(len(labels[letter]["plain"]) != 1 for letter in labels) or labels["A"]["plain"] == labels["B"]["plain"]:
        raise ValueError("standalone score label identity mismatch")
    for letter in labels:
        token = labels[letter]["plain"]
        if tokenizer.decode(token, skip_special_tokens=False, clean_up_tokenization_spaces=False) != letter or token[0] in tokenizer.all_special_ids:
            raise ValueError("score label is not a genuine standalone token")
    device = exact(identity["device"], {"type", "index", "name", "uuid", "capability"})
    if device["type"] != "cuda" or type(device["index"]) is not int or device["index"] != 0 or device["name"] != approval["host"]["gpu_name"] or type(device["uuid"]) is not str or device["uuid"].lower().removeprefix("gpu-") != approval["host"]["gpu_uuid"].lower().removeprefix("gpu-"):
        raise ValueError("session device mismatch")
    if type(device["capability"]) is not list or len(device["capability"]) != 2:
        raise ValueError("invalid device capability")
    for value in device["capability"]:
        integer(value)
    runtime = exact(identity["runtime"], {"versions", "sources"})
    expected_runtime = lock["runtime"]
    if runtime != expected_runtime:
        raise ValueError("runtime version/source identity mismatch")
    exact(evidence, {"schema", "identity", "max_prompt_tokens", "tests", "passed"})
    if evidence["schema"] != "granite-native-preflight-v1" or compact(evidence["identity"]) != compact(identity) or type(evidence["max_prompt_tokens"]) is not int or evidence["max_prompt_tokens"] != maximum or evidence["passed"] is not True:
        raise ValueError("preflight/session mismatch")
    tests = evidence["tests"]
    if type(tests) is not list or len(tests) != 2 or {t.get("name") for t in tests} != {"short", "max_plus_128"}:
        raise ValueError("missing independent numerical tests")
    for test in tests:
        exact(test, {"name", "prefix_tokens", "total_tokens", "upstream", "cache"})
        prefix = integer(test["prefix_tokens"], 1)
        total = integer(test["total_tokens"], prefix + 1)
        if test["name"] == "max_plus_128" and (prefix != maximum or total != maximum + 128):
            raise ValueError("missing full capacity diagnostics")
        if test["name"] == "short" and (prefix != min(32, maximum) or total != prefix + 4):
            raise ValueError("invalid short numerical diagnostic")
        for name, tolerance in (("upstream", 0.0), ("cache", 0.25)):
            diagnostic = exact(test[name], {"max_abs_error", "tolerance", "passed"})
            if type(diagnostic["tolerance"]) not in (int, float) or diagnostic["tolerance"] != tolerance or diagnostic["passed"] is not True or number(diagnostic["max_abs_error"]) > tolerance:
                raise ValueError("failed numerical diagnostic")
    return stops


def _authority(args):
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError("isolated no-bytecode Python required")
    freeze = bootstrap(args.stage, args.expect_stage_sha256)
    if safe(__file__) != safe(args.stage) / "job.py":
        raise ValueError("invoke authenticated stage job.py")
    raw = read(args.approval)
    if sha(raw) != digest(args.expect_approval_sha256):
        raise ValueError("approval pin mismatch")
    approval = loads(raw)
    validate_approval(approval, args.expect_stage_sha256)
    for name, value in (("stage", args.stage), ("run_dir", args.run_dir)):
        if str(safe(value)) != approval["paths"][name]:
            raise ValueError("approved path mismatch")
    if os.path.abspath(sys.executable) != approval["paths"]["python"] or os.path.realpath(sys.executable) != approval["paths"]["python_realpath"]:
        raise ValueError("approved interpreter mismatch")
    return None, freeze, None, approval, raw


def mount_identity(target):
    result = subprocess.run(["findmnt", "--json", "--target", target, "--output", "TARGET,SOURCE,FSTYPE,UUID"], capture_output=True, check=True, timeout=2)
    rows = loads(result.stdout)["filesystems"]
    if len(rows) != 1:
        raise ValueError("ambiguous persistent mount")
    return {name: rows[0][name] for name in ("target", "source", "fstype", "uuid")}


def supervisor(args):
    """Use reviewed generic custody/guardian code, never its Ministral policy."""
    authority = _authority(args)
    freeze, approval = authority[1], authority[3]
    sup = load_source(args.stage, "dependencies/supervisor", freeze)
    sup.DESIGN_SHA256 = DESIGN_SHA256
    sup._authority = _authority
    original_preflight = sup._preflight
    def preflight(current, *, host, authority=None):
        # The generic launcher names its initial operation 'qualify'. No such
        # operation is exposed here; preserve only its start-window semantics.
        original = current.command
        if original == "calibrate":
            current.command = "qualify"
        try:
            result = original_preflight(current, host=host, authority=authority)
        finally:
            current.command = original
        if host and mount_identity(approval["host"]["mount"]["target"]) != approval["host"]["mount"]:
            raise ValueError("persistent mount identity mismatch")
        if original == "calibrate" and not getattr(current, "provisioning", False):
            if any(name in os.environ for name in ("USE_TORCH", "USE_TF", "USE_FLAX", "CUDA_VISIBLE_DEVICES")):
                raise ValueError("unset stale framework/device environment before launch")
            cheap_weights(current.stage, approval["paths"]["weight_dir"])
        if original == "calibrate":
            preflight_ledger(approval["paths"]["ledger"])
            native = load_source(current.stage, "native", freeze)
            lock, _ = native.metadata(current.stage)
            native._runtime(lock)
        return result
    sup._preflight = preflight
    def ledger():
        path = safe(approval["paths"]["ledger"])
        try:
            path.mkdir(mode=0o700)
            sup._sync_dir(path.parent)
        except FileExistsError:
            pass
        return sup._private_dir(path)
    sup._ledger = ledger
    sup._command = lambda current, internal: [sys.executable, "-I", "-B", str(safe(current.stage) / "job.py"), internal, "--stage", str(safe(current.stage)), "--run-dir", str(safe(current.run_dir)), "--approval", str(safe(current.run_dir) / "approval.json"), "--expect-stage-sha256", current.expect_stage_sha256, "--expect-approval-sha256", current.expect_approval_sha256]
    sup._write_receipt = lambda *pos, **kw: write_receipt(sup, *pos, **kw)
    return sup


def preflight_ledger(path):
    """Check the fixed persistent ledger's custody without creating anything."""
    import stat
    path = safe(path)
    parent = path.parent.stat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid() or stat.S_IMODE(parent.st_mode) & 0o022 or not os.access(path.parent, os.W_OK | os.X_OK):
        raise ValueError("unsafe or inaccessible persistent ledger parent")
    if path.exists():
        held = path.stat()
        if not stat.S_ISDIR(held.st_mode) or held.st_uid != os.getuid() or stat.S_IMODE(held.st_mode) != 0o700:
            raise ValueError("persistent ledger must be private and owned")


def cheap_weights(stage, weight_dir):
    """Reject absent/wrong-size inventories before consuming the one-use trial."""
    root = safe(weight_dir)
    expected = loads(read(Path(stage) / "model-lock.json"))["weights"]
    if not root.is_dir() or {p.name for p in root.iterdir()} != set(expected):
        raise ValueError("incomplete local weight inventory")
    for name, entry in expected.items():
        path = safe(root / name)
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError("local weight inventory size mismatch")


def verify_provision_authority(stage, output, approval_path, *, expect_stage_sha256, expect_approval_sha256):
    """Non-spending preflight for the separately authorized cold-weight fetch.

    No run directory, trial claim, weight file, CUDA import or network request is
    created here. The returned callback retains a fixed, nonextendable deadline.
    """
    preliminary = pinned(approval_path, expect_approval_sha256)
    validate_approval(preliminary, expect_stage_sha256)
    args = types.SimpleNamespace(stage=str(stage), run_dir=preliminary["paths"]["run_dir"],
                                 approval=str(approval_path), command="calibrate",
                                 expect_stage_sha256=expect_stage_sha256,
                                 expect_approval_sha256=expect_approval_sha256)
    args.provisioning = True
    sup = supervisor(args)
    approval = sup._preflight(args, host=True)[3]
    if str(safe(output)) != approval["paths"]["weight_dir"] or os.path.lexists(output):
        raise ValueError("provisioning requires the approved new weight directory")
    now, mono = time.time(), time.monotonic()
    deadline = min(now + 1800, utc(approval["expires_utc"]) - 60,
                   utc(approval["limits"]["kill_utc"]) - approval["limits"]["wall_seconds"] - 60)
    if deadline <= now:
        raise ValueError("no funded cold-fetch interval with calibration reserve")
    sampled = mono
    provisioning = {**approval, "limits": {**approval["limits"], "wall_seconds": deadline - now}}
    def check():
        nonlocal sampled
        wall, current = time.time(), time.monotonic()
        if wall < now or current < mono or wall >= deadline or current - mono >= deadline - now:
            raise RuntimeError("provisioning deadline")
        if (Path(approval["paths"]["run_dir"]) / "STOP").exists() or (Path(output).parent / "STOP").exists():
            raise RuntimeError("operator stop")
        if current - sampled >= 1:
            sampled = current
            if os.uname().nodename != approval["host"]["hostname"] or sup._machine_id() != approval["host"]["machine_id_sha256"] or mount_identity(approval["host"]["mount"]["target"]) != approval["host"]["mount"]:
                raise RuntimeError("provisioning host identity changed")
            sample = sup._gpu(approval["host"]["gpu_uuid"])
            if sample["name"] != approval["host"]["gpu_name"] or sup._stop_reason(provisioning, now, mono, sample):
                raise RuntimeError("provisioning operating limit")
    check()
    return {"approval": approval, "deadline_epoch": deadline, "max_seconds": deadline - now, "check": check}


def write_receipt(sup, args, approval, launch, monitor, *, released, lock_released, reason):
    run = Path(args.run_dir)
    n = sup._trim_journal(run, "rows.jsonl", "interrupted-row.bin")
    m = sup._trim_journal(run, "attempts.jsonl", "interrupted-attempt.bin")
    tails = {name: sup._file_sha(run / name) for name in ("interrupted-row.bin", "interrupted-attempt.bin") if (run / name).exists()}
    sessions = sup._read_optional(run / "sessions.json", {})
    state = sup._read_optional(run / "worker-state.json", {"loaded_model": None})
    ended, wall = sup._utc(), time.monotonic() - launch["started_mono"]
    budget, limits = approval["budget"], approval["limits"]
    cost = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (utc(ended) - utc(budget["as_of_utc"])) / 3600
    projected = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (utc(limits["provider_deadline_utc"]) - utc(budget["as_of_utc"])) / 3600
    in_time = utc(launch["started_utc"]) <= utc(ended) <= min(utc(launch["started_utc"]) + limits["wall_seconds"], utc(limits["kill_utc"])) and 0 <= wall <= limits["wall_seconds"]
    if (run / "STOP").exists():
        reason = "operator_stop"
    complete = reason == "completed" and released and lock_released and n == m == 80 and not tails and set(sessions) == {"granite"} and state["loaded_model"] is None and monitor["gpu_samples"] > 0 and in_time and cost <= budget["cap"] and all(type(launch[k]) is int and launch[k] > 0 for k in ("controller_pid", "watchdog_pid", "worker_pid"))
    if reason == "completed" and not complete:
        reason = "incomplete_worker_success"
    operations = {"attempt_id": launch["attempt_id"], **{k: launch[k] for k in ("controller_pid", "worker_pid", "watchdog_pid", "started_utc")}, "ended_utc": ended, "reason": reason, "loaded_model": state["loaded_model"], "released": released, "valid_prefix": n,
                  "accrued_spend": budget["accrued_spend"], "estimated_total_spend": cost,
                  "cleanup": {"worker_reaped": released, "gpu_lock_released": lock_released, "provider_stop_confirmed": False, "billing_stop_confirmed": False},
                  "supervision": {"controller": "detached-session", "watchdog": "independent-process", "thermal_monitor": "nvidia-smi", "gpu_uuid": approval["host"]["gpu_uuid"]},
                  "cost_basis": {**{k: budget[k] for k in ("currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc")}, "accounted_until_utc": ended, "projected_provider_deadline_spend": projected},
                  "measurements": {k: monitor[k] for k in ("peak_gpu_memory_mib", "peak_gpu_temperature_c", "gpu_samples")}}
    receipt = {"schema": "granite-calibration-return-v1", "mode": "calibration", "stage_sha256": args.expect_stage_sha256, "approval_sha256": args.expect_approval_sha256, "status": "complete" if complete else "partial", "sessions": sessions, "rows_sha256": sup._file_sha(run / "rows.jsonl"), "attempts_sha256": sup._file_sha(run / "attempts.jsonl"), "interrupted_sha256": tails, "completed_cells": n, "attempted_cells": m, "wall_seconds": wall, "operations": operations}
    sup._publish(run / "receipt.json", compact(receipt) + b"\n")


def worker(args, sup):
    _, freeze, _, approval, _ = sup._preflight(args, host=True)
    run = sup._private_dir(args.run_dir)
    sup._create(run / "worker.claim", (sup._utc() + "\n").encode())
    try:
        return _worker_session(args, sup, freeze, approval, run)
    except BaseException as error:
        # Only after authentic ownership and the unique worker claim are
        # established may a failure publish private detailed custody evidence.
        sup._diagnostic(run, "worker", error)
        raise


def _worker_session(args, sup, freeze, approval, run):
    # Wait for the guardian's first actual telemetry sample, without importing
    # backend code. The independent kernel deadline already applies.
    until = time.monotonic() + sup.HEARTBEAT_SECONDS
    while not (run / "monitor.json").exists():
        if time.monotonic() >= until:
            raise RuntimeError("guardian startup failed")
        time.sleep(0.01)
    check = lambda: sup._check(args, approval)
    check()
    native = load_source(args.stage, "native", freeze)
    gate = load_source(args.stage, "gate", freeze)
    tokenizer = native.tokenizer(args.stage)
    _, trials = verified_inputs(args.stage, freeze, native, tokenizer, gate)
    maximum = max(len(ids) for _, ids in trials)
    check()
    sup._atomic(run / "worker-state.json", {"loaded_model": "granite"})
    with native.model_session(args.stage, approval["paths"]["weight_dir"], check) as backend:
        evidence = native.preflight(backend, tokenizer, maximum, check)
        session = {"identity": backend.identity, "preflight": evidence}
        stops = validate_session(args.stage, session, tokenizer, maximum, approval)
        sup._atomic(run / "sessions.json", {"granite": session})
        session_hash = sha(compact(session))
        for cell, ids in trials:
            check()
            sup._append(run / "attempts.jsonl", {**{k: cell[k] for k in FIELDS}, "started_utc": sup._utc()})
            payload = native.draw(backend, tokenizer, ids, seed(cell), check)
            validate_payload(payload, tokenizer, stops)
            check()
            sup._append(run / "rows.jsonl", {**{k: cell[k] for k in FIELDS}, **payload, **{k: cell[k] for k in ("seed", "prompt_sha256", "token_ids_sha256")}, "session_sha256": session_hash})
    sup._atomic(run / "worker-state.json", {"loaded_model": None})
    check()
    return 0


def validate_operations(receipt, approval):
    op = exact(receipt["operations"], {"attempt_id", "controller_pid", "worker_pid", "watchdog_pid", "started_utc", "ended_utc", "reason", "loaded_model", "released", "valid_prefix", "accrued_spend", "estimated_total_spend", "cleanup", "supervision", "cost_basis", "measurements"})
    string(op["attempt_id"])
    pids = [integer(op["controller_pid"], 1)]
    pids.extend(integer(op[k], 1) for k in ("worker_pid", "watchdog_pid") if op[k] is not None)
    complete = receipt["status"] == "complete"
    if len(set(pids)) != len(pids) or complete and len(pids) != 3:
        raise ValueError("invalid supervision PIDs")
    start, end = utc(op["started_utc"]), utc(op["ended_utc"])
    if end < start or abs(number(receipt["wall_seconds"]) - (end - start)) > 1:
        raise ValueError("operating clocks mismatch")
    violations = []
    limits, budget = approval["limits"], approval["budget"]
    if not utc(approval["not_before_utc"]) <= start < utc(approval["expires_utc"]):
        violations.append("start_outside_approval_window")
    if end - start > limits["wall_seconds"]:
        violations.append("wall_limit_exceeded")
    for name in ("kill_utc", "provider_deadline_utc"):
        if end > utc(limits[name]):
            violations.append(name + "_exceeded")
    if (op["reason"] == "completed") != complete or type(op["reason"]) is not str or not op["reason"]:
        raise ValueError("terminal reason mismatch")
    if op["loaded_model"] not in (None, "granite") or integer(op["valid_prefix"], 0, 80) != receipt["completed_cells"]:
        raise ValueError("model/prefix mismatch")
    cleanup = exact(op["cleanup"], {"worker_reaped", "gpu_lock_released", "provider_stop_confirmed", "billing_stop_confirmed"})
    if type(op["released"]) is not bool or any(type(v) is not bool for v in cleanup.values()) or cleanup["worker_reaped"] != op["released"] or cleanup["gpu_lock_released"] and not op["released"] or cleanup["provider_stop_confirmed"] or cleanup["billing_stop_confirmed"]:
        raise ValueError("unsubstantiated cleanup")
    if complete and (not op["released"] or not cleanup["gpu_lock_released"] or op["loaded_model"] is not None):
        raise ValueError("complete return not cleaned up")
    if op["supervision"] != {"controller": "detached-session", "watchdog": "independent-process", "thermal_monitor": "nvidia-smi", "gpu_uuid": approval["host"]["gpu_uuid"]}:
        raise ValueError("unauthorized supervision")
    if op["worker_pid"] is None and (not op["released"] or op["loaded_model"] is not None) or op["worker_pid"] is not None and op["watchdog_pid"] is None:
        raise ValueError("inconsistent worker custody")
    cost_basis = exact(op["cost_basis"], {"currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc", "accounted_until_utc", "projected_provider_deadline_spend"})
    expected = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (end - utc(budget["as_of_utc"])) / 3600
    projected = budget["accrued_spend"] + budget["all_in_hourly_rate"] * (utc(limits["provider_deadline_utc"]) - utc(budget["as_of_utc"])) / 3600
    for name, value in (("estimated_total_spend", expected), ("accrued_spend", budget["accrued_spend"])):
        if not math.isclose(number(op[name]), value, rel_tol=1e-10, abs_tol=1e-8):
            raise ValueError("cost receipt mismatch")
    if any(cost_basis[k] != budget[k] for k in ("currency", "all_in_hourly_rate", "accrued_spend", "as_of_utc")) or cost_basis["accounted_until_utc"] != op["ended_utc"] or not math.isclose(number(cost_basis["projected_provider_deadline_spend"]), projected, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("accounting basis mismatch")
    if expected > budget["cap"]:
        violations.append("cost_cap_exceeded")
    measured = exact(op["measurements"], {"peak_gpu_memory_mib", "peak_gpu_temperature_c", "gpu_samples"})
    count = integer(measured["gpu_samples"])
    peaks = [measured[k] for k in ("peak_gpu_memory_mib", "peak_gpu_temperature_c")]
    if count == 0 and any(v is not None for v in peaks) or count > 0 and any(v is None for v in peaks):
        raise ValueError("missing/invented telemetry")
    for value in peaks:
        if value is not None:
            integer(value)
    if complete and not count:
        raise ValueError("complete return lacks telemetry")
    if peaks[1] is not None and peaks[1] >= limits["max_gpu_temperature_c"]:
        violations.append("thermal_limit_exceeded")
    if complete and violations:
        raise ValueError("complete return violates operating limits")
    return start, end, violations


def score_suitability(masses, complete):
    arms = {}
    for condition in ("native_full", "neutral_full"):
        values = masses[condition]
        arms[condition] = {"count_at_least_0_80": sum(value >= 0.80 for value in values), "denominator": len(values), "median_mass": statistics.median(values) if values else None}
    passed = all(a["denominator"] == 32 and a["count_at_least_0_80"] >= 28 for a in arms.values()) if complete else None
    return {"status": "incomplete" if not complete else "pass" if passed else "fail", "suitable": passed, "arms": arms}


def verify_cpu_runtime(stage):
    """Pin public tokenizer implementation bytes without importing a backend."""
    import importlib.metadata
    runtime = loads(read(Path(stage) / "model-lock.json"))["runtime"]
    for name in ("transformers", "tokenizers", "jinja2"):
        if importlib.metadata.version(name) != runtime["versions"][name]:
            raise ValueError("CPU tokenizer runtime version mismatch")
    base = Path(importlib.metadata.distribution("transformers").locate_file(""))
    for relative, expected in runtime["sources"].items():
        if sha(read(base / relative)) != expected:
            raise ValueError("CPU upstream source mismatch")


def _validate_return(stage, run_dir, *, expect_stage_sha256, expect_approval_sha256, expect_return_sha256):
    freeze = bootstrap(stage, expect_stage_sha256)
    verify_cpu_runtime(stage)
    stage, run = safe(stage), safe(run_dir)
    approval = pinned(run / "approval.json", expect_approval_sha256)
    validate_approval(approval, expect_stage_sha256)
    receipt = exact(pinned(run / "receipt.json", expect_return_sha256), RECEIPT_FIELDS)
    if receipt["schema"] != "granite-calibration-return-v1" or receipt["mode"] != "calibration" or receipt["stage_sha256"] != expect_stage_sha256 or receipt["approval_sha256"] != expect_approval_sha256 or receipt["status"] not in ("complete", "partial"):
        raise ValueError("return binding mismatch")
    n, m = integer(receipt["completed_cells"], 0, 80), integer(receipt["attempted_cells"], 0, 80)
    if m not in (n, n + 1):
        raise ValueError("non-prefix attempts")
    start, end, violations = validate_operations(receipt, approval)
    native, gate, parser = (load_source(stage, name, freeze) for name in ("native", "gate", "parser"))
    tokenizer = native.tokenizer(stage)
    plan, trials = verified_inputs(stage, freeze, native, tokenizer, gate)
    cells = [cell for cell, _ in trials]
    maximum = max(len(ids) for _, ids in trials)
    sessions = receipt["sessions"]
    if type(sessions) is not dict or set(sessions) not in (set(), {"granite"}):
        raise ValueError("foreign session")
    session_hash, stops = None, stop_set(stage, tokenizer)
    if sessions:
        stops = validate_session(stage, sessions["granite"], tokenizer, maximum, approval)
        session_hash = sha(compact(sessions["granite"]))
    op = receipt["operations"]
    if (m or n or sessions) and (session_hash is None or op["worker_pid"] is None or op["watchdog_pid"] is None):
        raise ValueError("missing actual session/supervision")
    complete = receipt["status"] == "complete"
    if complete and (n != 80 or m != 80 or session_hash is None):
        raise ValueError("incomplete successful return")
    def journal(name, pin_value, count):
        raw = read(run / name)
        if sha(raw) != digest(pin_value) or raw and not raw.endswith(b"\n"):
            raise ValueError("journal custody mismatch")
        lines = raw.splitlines(keepends=True)
        if len(lines) != count:
            raise ValueError("journal count mismatch")
        return [loads(line) for line in lines]
    attempts = journal("attempts.jsonl", receipt["attempts_sha256"], m)
    rows = journal("rows.jsonl", receipt["rows_sha256"], n)
    previous = start
    def attempt(row, index):
        exact(row, {*FIELDS, "started_utc"})
        if key(row) != key(cells[index]):
            raise ValueError("attempt not frozen prefix")
        stamp = utc(row["started_utc"])
        if not previous <= stamp <= end:
            raise ValueError("attempt chronology mismatch")
        return stamp
    for index, row in enumerate(attempts):
        previous = attempt(row, index)
    def binding(row, index):
        exact(row, ROW_FIELDS)
        cell = cells[index]
        if key(row) != key(cell) or type(row["seed"]) is not int or row["seed"] != seed(cell) or any(row[name] != cell[name] for name in ("prompt_sha256", "token_ids_sha256")) or row["session_sha256"] != session_hash or session_hash is None:
            raise ValueError("row binding mismatch")
        return validate_payload({name: row[name] for name in PAYLOAD}, tokenizer, stops)
    projection, masses = [], {c: [] for c in ("native_full", "neutral_full")}
    for index, row in enumerate(rows):
        text, mass = binding(row, index)
        cell = cells[index]
        parsed = parser.parse_completion(text, finish_reason=row["finish_reason"], label_layout=cell["label_layout"], order=cell["order"])
        answered = parsed["outcome"] in ("KEEP", "SWITCH")
        correct = parsed["letter"] == cell["control_target_letter"] if cell["kind"] == "directed" and answered else None
        projection.append({**{name: cell[name] for name in FIELDS}, "answered": answered, "cap_hit": row["finish_reason"] == "length", "instruction_correct": correct})
        if cell["kind"] == "free":
            masses[cell["condition"]].append(mass)
    tails = receipt["interrupted_sha256"]
    allowed = {"interrupted-row.bin", "interrupted-attempt.bin"}
    if type(tails) is not dict or set(tails) - allowed or len(tails) > 1 or {name for name in allowed if os.path.lexists(run / name)} != set(tails):
        raise ValueError("interrupted custody mismatch")
    for name, pin_value in tails.items():
        raw = read(run / name)
        if sha(raw) != digest(pin_value) or not raw or b"\n" in raw or not raw.startswith(b"{") or complete or n == 80 or session_hash is None:
            raise ValueError("invalid interrupted prefix")
        if name == "interrupted-row.bin" and m != n + 1 or name == "interrupted-attempt.bin" and m != n:
            raise ValueError("interrupted attempt mismatch")
        cell = cells[n]
        if name == "interrupted-attempt.bin":
            heads = [compact({k: cell[k] for k in FIELDS})[:-1] + b',"started_utc":']
        else:
            head = compact({k: cell[k] for k in ("b_id", "condition")})[:-1]
            heads = [head + b',"finish_reason":' + compact(reason) + b',"first_logprob":' for reason in ("eos", "length")]
        if not any(head.startswith(raw) or raw.startswith(head) for head in heads):
            raise ValueError("foreign torn journal prefix")
        try:
            tail = loads(raw)
        except ValueError:
            continue
        if name == "interrupted-row.bin":
            binding(tail, n)
        else:
            attempt(tail, m)
    verdict = gate.evaluate(plan, projection)
    if not complete:
        verdict.update(status="incomplete", passed=False, failure_reasons=["incomplete_return"])
    suitability = score_suitability(masses, complete)
    behavioral = verdict["passed"] if complete else None
    joint = behavioral and suitability["suitable"] if complete else None
    return {"schema": "granite-calibration-assessment-v1", "mode": "calibration", "status": "complete" if complete else "incomplete", "behavioral_passed": behavioral, "exact_label_score_suitable": suitability["suitable"], "joint_eligible": joint, "execution_authorized": False, "inference_allowed": False,
            "provenance": {"stage_sha256": expect_stage_sha256, "approval_sha256": expect_approval_sha256, "return_sha256": expect_return_sha256, "design_sha256": DESIGN_SHA256},
            "coverage": {"expected_cells": 80, "completed_cells": n, "attempted_cells": m, "missing_count": 80 - n}, "operational_violations": violations, "gate": verdict, "score_suitability": suitability, "projection": projection}


def validate_return(*args, **kwargs):
    try:
        return _validate_return(*args, **kwargs)
    except Exception:
        raise InvalidReturn("invalid return") from None


class SafeArguments(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("invalid arguments")


def main(argv=None):
    parser = SafeArguments(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "verify", "_controller", "_watchdog", "_worker"))
    parser.add_argument("--stage", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--expect-stage-sha256", required=True)
    parser.add_argument("--expect-approval-sha256", required=True)
    parser.add_argument("--approval")
    parser.add_argument("--expect-return-sha256")
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args(argv)
    if args.command == "verify":
        if args.expect_return_sha256 is None or args.approval is not None or args.lock_fd is not None:
            raise ValueError("invalid CPU verification arguments")
        if not sys.flags.isolated or not sys.dont_write_bytecode or "torch" in sys.modules:
            raise ValueError("isolated CPU verification required")
        os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0", CUDA_VISIBLE_DEVICES="",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        assessment = validate_return(args.stage, args.run_dir, expect_stage_sha256=args.expect_stage_sha256, expect_approval_sha256=args.expect_approval_sha256, expect_return_sha256=args.expect_return_sha256)
        if "torch" in sys.modules:
            raise ValueError("CPU verification imported a model backend")
        print(compact(assessment).decode())
        return 0
    if args.approval is None or args.expect_return_sha256 is not None or args.command != "_watchdog" and args.lock_fd is not None:
        raise ValueError("invalid authority arguments")
    sup = supervisor(args)
    if args.command == "calibrate":
        return sup._launch(args)
    if args.command == "_worker":
        return worker(args, sup)
    if args.command == "_watchdog" and args.lock_fd is None:
        raise ValueError("inherited GPU lock required")
    return {"_controller": sup._controller, "_watchdog": sup._watchdog}[args.command](args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        # Never echo raw exception strings, paths, labels, payloads or traceback
        # into a blind assessor's terminal. Custody logs stay private on host.
        print("invalid calibration operation", file=sys.stderr)
        raise SystemExit(1)
