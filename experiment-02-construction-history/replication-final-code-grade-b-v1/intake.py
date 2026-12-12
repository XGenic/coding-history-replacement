"""Authenticate the complete frozen B pool; never execute submitted programs."""
from __future__ import annotations

import ast
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tempfile
from types import ModuleType
import uuid

_BASE = Path(__file__).resolve().parent.parent
_B = "replication-final-code-b-v1"
_A = "replication-final-code-grade-a-v1"
_X = "replication-final-code-v1"
_X_EXPORT = "replication-final-code-v1-x-export-20261205T045548Z"
_OPERATIONS = {
    "qwen": "replication-final-code-b-v1-qwen-operation-20261206T045621Z",
    "ministral": "replication-final-code-b-v1-ministral-operation-20261207T041540Z",
}
_JOINT = _OPERATIONS["ministral"] + "/joint-run"
_JOINT_RECEIPT = _OPERATIONS["ministral"] + "/controller-joint.log"
_PLAN_SHA256 = "a85fad9fe4c45813b38d277409f6dbba2ca92d25ff43c876c05e1860c5c68280"
_JOINT_RECEIPT_SHA256 = "f72bdfc97023554e7a8ee6dc093bcdbc2abed6f2eada1253222fa86e18d5484e"
_EXPORT_SHA256 = {
    "qwen": "000cbf801ddc0fe5ddc5457b30b15fc5614e1d10c73a151d4a8504d9bcde5451",
    "ministral": "f9fd5f591aa716adc33fa1b8926bffed833b4191b75cf67042791ac2cf5f10f0",
}
_A_PINS = {
    "inputs.json": "ca0586c91595377024a95299482ad135b5ecf570fd4ff391c47a8f872c5b4551",
    "result.json": "e12cc1e4df255bd9b3ca588f1e5ec7e61f82291c077950bf0f7ded5609c2d3bc",
    "result-receipt.json": "048d57ab97c56be1f2e764ea4db052436e2e7b036739b64c769b939ec1ef5e8c",
    "grade_a.py": "3138ee1704d475551820eff83f5d9d38eb3dd0f5c9f8555b0e92b5f0efe08719",
    "private_suites.py": "40b58442c4961119068684443896ecd31c8942603581b11c0cd70e0f32eaae80",
}
_PRIVATE = "data/problems-v2/problems.jsonl"
_PRIVATE_SHA256 = "10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20"
_SUMMARY_SHA256 = "5d6d51cf2e82e3f18492aca52d5411dd26592875fc129f577c97b095c4be2e76"
_MAX_JSON = 16 * 1024 * 1024
_MAX_LINE = 64 * 1024 * 1024
_SOURCES = ("qwen", "ministral")


class Refusal(ValueError):
    """A data-free integrity refusal."""


def _fail():
    raise Refusal("Frozen B input integrity refused")


def _relative(name):
    if (not isinstance(name, str) or not name or "\\" in name or "\0" in name
            or PurePosixPath(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))):
        _fail()
    return name


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        _fail()
    return value


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open(path):
    path = Path(os.path.abspath(path))
    for component in (path, *path.parents):
        if component.is_symlink():
            _fail()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        initial = os.fstat(handle.fileno())
        if not stat.S_ISREG(initial.st_mode) or initial.st_nlink != 1:
            _fail()
        yield handle
        if _stamp(initial) != _stamp(os.fstat(handle.fileno())) or _stamp(initial) != _stamp(path.stat()):
            _fail()


def _file_sha(path):
    with _open(path) as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read(path, expected=None):
    with _open(path) as handle:
        raw = handle.read(_MAX_JSON + 1)
    if len(raw) > _MAX_JSON or expected is not None and hashlib.sha256(raw).hexdigest() != _digest(expected):
        _fail()
    return raw


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail()
        result[key] = value
    return result


def _loads(raw):
    return json.loads(raw, object_pairs_hook=_pairs,
                      parse_constant=lambda _: _fail())


def _json(path, expected=None):
    return _loads(_read(path, expected))


def _pins(root, mapping):
    for name, digest in mapping.items():
        if _file_sha(root / _relative(name)) != _digest(digest):
            _fail()


def _inventory(root, names):
    if {p.name for p in root.iterdir()} != set(names):
        _fail()


def _source_inventory(mapping):
    actual = {p.relative_to(_BASE).as_posix() for p in (_BASE / "src/exp02").rglob("*.py")}
    if actual != {name for name in mapping if name.startswith("src/exp02/")}:
        _fail()


def _module(path, digest):
    raw = _read(path, digest)
    name = "_replication_b_intake_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    finally:
        del sys.modules[name]
    return module


def _leaves(raw, path, functions, assignments, namespace):
    tree = ast.parse(raw, filename=str(path))
    body = [node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in functions
            or isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id in assignments]
    found = {node.name if isinstance(node, ast.FunctionDef) else node.targets[0].id for node in body}
    if found != set(functions) | set(assignments):
        _fail()
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec", dont_inherit=True), namespace)


def _launcher(plan):
    path = _BASE / _B / "launch.sh"
    raw = _read(path, plan["files"][_B + "/launch.sh"]["sha256"])
    python = raw.decode("utf-8").split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON\n", 1)[0]
    module = ModuleType("_authenticated_b_export_leaves")
    module.__dict__.update(Path=Path, PurePosixPath=PurePosixPath, os=os, stat=stat,
                           hashlib=hashlib, json=json, re=re, datetime=datetime,
                           timezone=timezone, Decimal=Decimal, math=math)
    _leaves(python, path, {
        "safe", "regular", "sha", "relative", "loads", "read_json", "utc", "dollars",
        "approve", "output_names", "public_source_paths", "verify_export",
    }, {"RUN_ID", "MAX_JOB_SECONDS", "BILLING", "HEX", "PUBLIC_NAMES", "CONTROL_NAMES"}, module.__dict__)
    return module


def _preauthenticate():
    """Pin the entire executable closure before importing any project source."""
    plan = _json(_BASE / _B / "plan.json", _PLAN_SHA256)
    for name, entry in plan["files"].items():
        path = _BASE / _relative(name)
        if path.stat().st_size != entry["size"] or _file_sha(path) != _digest(entry["sha256"]):
            _fail()
    _source_inventory(plan["external_dependencies_sha256"])
    _pins(_BASE, plan["external_dependencies_sha256"])
    _pins(_BASE / _A, _A_PINS)
    inputs = _json(_BASE / _A / "inputs.json", _A_PINS["inputs.json"])
    snapshot = inputs["snapshot"]
    _source_inventory(snapshot["upstream_implementation_sha256"])
    _pins(_BASE, snapshot["upstream_implementation_sha256"])
    x_run = _BASE / _X_EXPORT / "runs" / _X
    for name, digest in snapshot["sealed_upstream_sha256"].items():
        path = x_run / Path(name).name if name.startswith("runs/") else _BASE / _relative(name)
        if _file_sha(path) != _digest(digest):
            _fail()
    _pins(x_run, snapshot["x_export_sha256"])
    _inventory(x_run, snapshot["x_export_sha256"])
    controls = _BASE / _X_EXPORT / "ops" / _X
    _pins(controls, snapshot["export_controls_sha256"])
    _inventory(controls, snapshot["export_controls_sha256"])
    if _file_sha(_BASE / _X / "freeze.json") != snapshot["pins"]["release_sha256"]:
        _fail()
    receipt = _json(_BASE / _A / "result-receipt.json", _A_PINS["result-receipt.json"])
    _pins(_BASE / _A, {"ledger.jsonl": receipt["ledger_sha256"], "attempt.json": receipt["attempt_sha256"]})
    if _file_sha(_BASE / _PRIVATE) != _PRIVATE_SHA256 or _file_sha(_BASE / "data/problems-v2/summary.json") != _SUMMARY_SHA256:
        _fail()
    return plan, inputs


def _exports(plan, binding, launcher):
    result, scientific = {}, {}
    expected_portable = {"status": "verified", "integrity_verified": True,
                         "scientific_completion_requires_checkpoint_verification": True,
                         "cleanup_complete": True, "missing_public_outputs": []}
    for model in _SOURCES:
        relative = _OPERATIONS[model] + "/export"
        root = _BASE / relative
        manifest = _json(root / "export-manifest.json", _EXPORT_SHA256[model])
        if launcher.verify_export(root, model, _PLAN_SHA256, require_complete=True) != {"model": model, **expected_portable}:
            _fail()
        control = root / "launch-control" / model
        approval_sha = manifest["files"][f"launch-control/{model}/approval.json"]["sha256"]
        if _file_sha(_BASE / _OPERATIONS[model] / "approval.json") != approval_sha:
            _fail()
        approval = _json(control / "approval.json")
        if model == "ministral" and approval["predecessor_export_manifest_sha256"] != _EXPORT_SHA256["qwen"]:
            _fail()
        source_hashes = {name: entry["sha256"] for name, entry in manifest["files"].items()
                         if name.startswith(f"runs/{_B}/")}
        source_hashes = {Path(name).name: digest for name, digest in source_hashes.items()}
        verified = _json(control / "verify.json")
        if verified != {"action": "verify-block", "binding": binding, "source_model": model,
                        "n_starts": 525, "n_completed": 525, "sha256": source_hashes}:
            _fail()
        if model == "ministral" and _json(control / "order-check.json") != _json(
                _BASE / _OPERATIONS["qwen"] / "export/launch-control/qwen/verify.json"):
            _fail()
        scientific.update(source_hashes)
        files = {name: entry["sha256"] for name, entry in manifest["files"].items()}
        for name in ("export-manifest.json", "public-output.sha256", "export-complete.json"):
            files[name] = _file_sha(root / name)
        result[model] = {"path": relative, "manifest_sha256": _EXPORT_SHA256[model],
                         "files_sha256": files, "approval_sha256": approval_sha}
    joint = _json(_BASE / _JOINT_RECEIPT, _JOINT_RECEIPT_SHA256)
    counts = {model: {"expected": 525, "started": 525, "completed": 525, "certified": True} for model in _SOURCES}
    if joint != {"action": "verify-complete", "binding": binding, "n_starts": 1050,
                 "n_completed": 1050, "sources": counts, "sha256": scientific}:
        _fail()
    _inventory(_BASE / _JOINT, scientific)
    _pins(_BASE / _JOINT, scientific)
    return result, joint


def _membership(private, roster, public):
    """Project public fields only; never decode a hidden field or test case."""
    selected = private._inputs(roster, public)
    seen, found = set(), {}
    with _open(_BASE / _PRIVATE) as handle:
        digest = hashlib.sha256()
        while line := handle.readline(_MAX_LINE + 1):
            if len(line) > _MAX_LINE or not line.endswith(b"\n"):
                _fail()
            digest.update(line)
            fields = private._fields(line)
            pid = private._component(line, fields, "id")
            if not isinstance(pid, str) or not pid or pid in seen:
                _fail()
            seen.add(pid)
            split = private._component(line, fields, "split")
            difficulty = private._component(line, fields, "difficulty")
            if (split, difficulty) != ("pilot_pool", "hard"):
                if pid in selected:
                    _fail()
                continue
            if pid not in selected or set(fields) != private._SOURCE_FIELDS:
                _fail()
            member, row = selected[pid]
            projection = {key: private._component(line, fields, key) for key in private._ROSTER_FIELDS}
            public_projection = {key: private._component(line, fields, key) for key in private._PUBLIC_FIELDS}
            if (projection != member or public_projection != row
                    or private._component(line, fields, "dataset_version") != "lcb-unique-v2"):
                _fail()
            found[pid] = projection
        if digest.hexdigest() != _PRIVATE_SHA256 or sorted(found) != [row["id"] for row in roster] or len(found) != 59:
            _fail()


def _ports_unused():
    # Inspect kernel tables, without connecting, binding, probing, or using a server.
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        with open(name, encoding="ascii") as handle:
            next(handle)
            if any(line.split()[1].rsplit(":", 1)[1] == "1F90" and line.split()[3] == "0A" for line in handle):
                _fail()


def _environment(directory):
    return {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "LANG": "C.UTF-8",
            "TMPDIR": str(directory), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
            "USE_TORCH": "0", "USE_TF": "0", "USE_FLAX": "0"}


def _run_verifier(arguments, *, shell=False):
    with tempfile.TemporaryDirectory(prefix="exp02-grade-b-verify-", dir="/tmp") as directory:
        environment = _environment(directory)
        python = str(_BASE / ".venv/bin/python")
        if shell:
            command = ["/bin/bash", *map(str, arguments)]
            environment["B_LAUNCH_CHECK_PYTHON"] = python
        else:
            command = [python, "-I", "-B", *map(str, arguments)]
        with tempfile.TemporaryFile() as output:
            child = subprocess.run(command, cwd=directory, env=environment, stdout=output,
                                   stderr=subprocess.DEVNULL, timeout=180, check=False)
            output.seek(0)
            raw = output.read(_MAX_JSON + 1)
        if child.returncode != 0 or len(raw) > _MAX_JSON:
            _fail()
        return _loads(raw)


def _verify_upstream(exports, joint, a_verified):
    _ports_unused()
    for model in _SOURCES:
        verified = _run_verifier([_BASE / _B / "launch.sh", "--verify-export", model,
                                  "--expect-stage-sha256", _PLAN_SHA256,
                                  "--export-root", _BASE / exports[model]["path"]], shell=True)
        if verified != {"model": model, "status": "verified", "integrity_verified": True,
                        "scientific_completion_requires_checkpoint_verification": True,
                        "cleanup_complete": True, "missing_public_outputs": []}:
            _fail()
    if _run_verifier([_BASE / _B / "checkpoint_b.py", "--verify-complete", "--expect-stage-sha256",
                      _PLAN_SHA256, "--output-root", _BASE / _JOINT]) != joint:
        _fail()
    if _run_verifier([_BASE / _A / "grade_a.py", "--verify", "--expect-stage-sha256", _A_PINS["inputs.json"],
                      "--expect-result-sha256", _A_PINS["result.json"]]) != a_verified:
        _fail()
    _ports_unused()


def _rows(path, expected):
    """Hash before decoding and consume the same descriptor with bounded lines."""
    with _open(path) as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != _digest(expected):
            _fail()
        handle.seek(0)
        consumed = hashlib.sha256()
        while line := handle.readline(_MAX_LINE + 1):
            if len(line) > _MAX_LINE or not line.endswith(b"\n"):
                _fail()
            consumed.update(line)
            yield _loads(line)
        if consumed.hexdigest() != expected:
            _fail()


def _ordered_source(rows, ids, model, binding, normalize, extract):
    rows = iter(rows)
    indices = range(15) if model == "qwen" else range(15, 30)
    for pid in ids:
        for index in indices:
            row = next(rows, None)
            if (not isinstance(row, dict) or row.get("problem_id") != pid
                    or type(row.get("sample_index")) is not int or row["sample_index"] != index
                    or row.get("source_model") != model or row.get("key") != f"{pid}|{index}"
                    or row.get("binding") != binding or row.get("role") != "b"):
                _fail()
            raw, extracted, code = row.get("raw_text"), row.get("extracted_code"), row.get("code")
            if not isinstance(raw, str) or extract(raw) != extracted:
                _fail()
            canonical = None
            if extracted is not None:
                if not isinstance(extracted, str):
                    _fail()
                try:
                    canonical = normalize(extracted)
                except SyntaxError:
                    pass
            if code != canonical:
                _fail()
            if code is None:
                if row.get("code_sha256") is not None or not isinstance(row.get("parse_error"), str):
                    _fail()
            elif (not isinstance(code, str) or hashlib.sha256(code.encode("utf-8")).hexdigest() != row.get("code_sha256")
                  or row.get("parse_error") is not None):
                _fail()
            yield row
    if next(rows, None) is not None:
        _fail()


def _skeletons(incumbents, a_codes, sources):
    rows, codes = [], {}
    streams = {model: iter(sources[model]) for model in _SOURCES}
    for pid, incumbent in incumbents.items():
        seen = {}
        for index in range(30):
            model = "qwen" if index < 15 else "ministral"
            candidate = next(streams[model], None)
            if candidate is None or candidate["problem_id"] != pid or candidate["sample_index"] != index:
                _fail()
            code = candidate["code"]
            row = {"problem_id": pid, "sample_index": index, "b_id": f"s{index:02d}",
                   "source_model": model, "code_sha256": candidate["code_sha256"], "status": "unparseable",
                   "canonical_sample_index": None, "n_pass": None,
                   "n_hidden": incumbent["n_hidden"], "status_counts": None}
            if code is not None:
                if code == a_codes[pid]:
                    row.update(status="incumbent_copy", n_pass=incumbent["n_pass"])
                elif code in seen:
                    row.update(status="duplicate", canonical_sample_index=seen[code])
                else:
                    row.update(status="graded", canonical_sample_index=index)
                    seen[code] = index
                    codes[pid, index] = code
            rows.append(row)
    if any(next(streams[model], None) is not None for model in _SOURCES):
        _fail()
    return rows, codes


def load_inputs(*, verify_upstream: bool):
    """Return authenticated public inputs, aggregate A grades and sanitized B jobs.

    True additionally reruns CPU/offline upstream verifiers. False authenticates
    their retained complete receipts and the identical full file closure instead.
    Neither path decodes private cases or executes submitted code.
    """
    if type(verify_upstream) is not bool:
        _fail()
    plan, inputs = _preauthenticate()
    release = _module(_BASE / _B / "release.py", plan["files"][_B + "/release.py"]["sha256"])
    checked_plan, b_public = release.load_plan(_BASE, _PLAN_SHA256)
    if checked_plan != plan:
        _fail()
    grader = _module(_BASE / _A / "grade_a.py", _A_PINS["grade_a.py"])
    a_verified = grader.verify(expected_stage_sha256=_A_PINS["inputs.json"], expected_result_sha256=_A_PINS["result.json"])
    roster, public, transcripts = grader._public_inputs()
    ids = [row["id"] for row in roster]
    if ids != sorted(ids) or len(ids) != 59 or len(set(ids)) != 59:
        _fail()
    normalize = grader._normalizer(inputs["snapshot"])
    candidates, a_codes = grader._candidates(roster, transcripts, normalize)
    if candidates != inputs["candidates"]:
        _fail()
    result = _json(_BASE / _A / "result.json", _A_PINS["result.json"])
    eligible = result["eligible_problem_ids"]
    if (a_verified["eligible_problem_ids"] != eligible or eligible != plan["problem_ids"] or len(eligible) != 35
            or [row["id"] for row in b_public] != eligible
            or b_public != [row for row in public if row["id"] in set(eligible)]):
        _fail()
    incumbents = {row["problem_id"]: {key: row[key] for key in ("code_sha256", "n_pass", "n_hidden")}
                  for row in result["grades"] if row["grade_status"] == "strict_partial"}
    if list(incumbents) != eligible:
        _fail()
    private = _module(_BASE / _A / "private_suites.py", _A_PINS["private_suites.py"])
    _membership(private, roster, public)
    binding = {"run_id": _B, "stage_sha256": _PLAN_SHA256,
               **{key: plan[key] for key in ("dataset_sha256", "protocol_sha256", "grade_result_sha256")}}
    exports, joint = _exports(plan, binding, _launcher(plan))
    if verify_upstream:
        _verify_upstream(exports, joint, a_verified)
    extractor = {"ast": ast, "re": re}
    path = _BASE / "src/exp02/build_loop.py"
    pin = plan["external_dependencies_sha256"]["src/exp02/build_loop.py"]
    _leaves(_read(path, pin), path, {"extract_code"}, {"_FENCE"}, extractor)
    sources = {}
    for model in _SOURCES:
        name = f"bpool-{model}.jsonl"
        sources[model] = _ordered_source(_rows(_BASE / _JOINT / name, joint["sha256"][name]),
                                         eligible, model, binding, normalize, extractor["extract_code"])
    rows, codes = _skeletons(incumbents, a_codes, sources)
    provenance = {
        "binding": inputs["snapshot"]["binding"], "a_snapshot": inputs["snapshot"],
        "a_inputs_sha256": _A_PINS["inputs.json"], "a_result_sha256": _A_PINS["result.json"],
        "a_result_receipt_sha256": _A_PINS["result-receipt.json"],
        "a_retained_sha256": {name: _file_sha(_BASE / _A / name) for name in ("ledger.jsonl", "attempt.json")},
        "b_stage_sha256": _PLAN_SHA256, "b_binding": binding, "b_joint_path": _JOINT,
        "b_joint_sha256": joint["sha256"], "joint_receipt_path": _JOINT_RECEIPT,
        "joint_receipt_sha256": _JOINT_RECEIPT_SHA256, "exports": exports,
        "private_source_sha256": _PRIVATE_SHA256, "source_summary_sha256": _SUMMARY_SHA256,
        "sources_sha256": {**plan["external_dependencies_sha256"],
                           **{name: entry["sha256"] for name, entry in plan["files"].items()},
                           **{f"{_A}/{name}": digest for name, digest in _A_PINS.items() if name.endswith(".py")}},
        "runtime_pins": plan["dependency_pins"], "tokenizer_pins": plan["tokenizer_dependencies"],
    }
    return {"provenance": provenance, "roster": roster, "public": public,
            "incumbents": incumbents, "rows": rows, "codes": codes}
