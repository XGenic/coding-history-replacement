"""Offline preflight, explicit one-shot scoring, and CPU-only receipt replay.

Only --run may construct the frozen bf16 fp32-head-v2 scorer. No resume,
automatic retry, generation, grading, private suite access, or continuation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from types import SimpleNamespace
import uuid

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
_STAGE = Path(os.path.abspath(__file__)).parent
_BASE = _STAGE.parent
RUN_ID = "phase1-final-code-v1"
SCHEMA = "phase1-final-code-v1-checkpoint"
PREDECESSOR_SHA256 = "78277abedd97f6741d9dd1ebf237dc4331443552ff2e8187ac7d377137c04925"
ORDERS = ("cur_first", "alt_first")
ARMS = ("neutral_full", "native_final_code", "neutral_final_code")
FILES = {"start.json", "diagnostics.json", "scores.jsonl", "thermal.jsonl", "receipt.json"}
HASHED_FILES = FILES - {"receipt.json"}
POLICY = "40-historical-bridge;10-fresh-benchmark;276-study-once;no-resume-no-retry-no-continuation"
AB_ROOT = "runs/feasibility-hard-v4-checkpoint-ab"
AB_SCORES = f"{AB_ROOT}/scores_ab.jsonl"
AB_RECEIPT = f"{AB_ROOT}/receipt.json"
AB_BENCHMARK = f"{AB_ROOT}/benchmark.json"
V4_MANIFEST = "runs/feasibility-hard-v4-scoring/manifest.json"
V4_CONTEXTS = "runs/feasibility-hard-v4-scoring/contexts.jsonl"
PREDECESSOR = "phase1-explanation-v1/freeze.json"
REQUIRED_MEMBERS = {
    "PROTOCOL.md", "stimuli.py", "checkpoint.py", "launch.sh", "preview/contexts.jsonl",
    "preview/audit.json", "tests/test_checkpoint.py",
}
REQUIRED_DEPENDENCIES = {
    PREDECESSOR, "phase1-explanation-v1/PROTOCOL.md", "phase1-explanation-v1/preview.py",
    "phase1-explanation-v1/preview/audit.json", V4_MANIFEST, V4_CONTEXTS,
    AB_SCORES, AB_RECEIPT, AB_BENCHMARK,
    *(f"feasibility-v4/{name}.py" for name in
      ("checkpoint_d", "checkpoint_ab", "checkpoint_x", "ab_plan", "prepare", "score_inputs")),
    *(f"runs/feasibility-hard-v4/{name}" for name in
      ("dataset.json", "roster.json", "public_problems.jsonl")),
}


def _safe(path):
    path = Path(os.path.abspath(path))
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"Symlinks are forbidden: {part}")
    return path


def _relative(root, name):
    if (not isinstance(name, str) or not name or "\\" in name or "\x00" in name
            or name.startswith("/") or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Freeze paths must be safe, canonical relative paths")
    return _safe(root / name)


def _open_read(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular file: {path}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _bytes(path):
    with _open_read(path) as handle:
        return handle.read()


def _sha(path):
    digest = hashlib.sha256()
    with _open_read(path) as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("A controller-held lowercase SHA256 is mandatory")
    return value


def _loads(value):
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = item
        return result

    def reject(value):
        raise ValueError(f"Non-JSON constant: {value}")

    return json.loads(value, object_pairs_hook=pairs, parse_constant=reject)


def _read(path):
    return _loads(_bytes(path))


def _rows(path, *, expected_sha256=None):
    content = _bytes(path)
    if expected_sha256 is not None and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Reference score bytes changed after the authenticated preflight")
    if not content or not content.endswith(b"\n") or any(not line for line in content.splitlines()):
        raise ValueError("JSONL must contain complete, nonempty newline-terminated rows")
    return [_loads(line) for line in content.splitlines()]


def _seal(expected_sha256):
    _digest(expected_sha256)
    freeze_content = _bytes(_STAGE / "freeze.json")
    if hashlib.sha256(freeze_content).hexdigest() != expected_sha256:
        raise ValueError("Stage freeze differs from the independent controller SHA256")
    freeze = _loads(freeze_content)
    if (freeze.get("schema") != "phase1-final-code-v1-freeze" or freeze.get("run_id") != RUN_ID
            or freeze.get("predecessor_freeze_sha256") != PREDECESSOR_SHA256):
        raise ValueError("Invalid final-code freeze schema, run, or predecessor")
    for field, root, required in (
        ("members_sha256", _STAGE, REQUIRED_MEMBERS),
        ("dependencies_sha256", _BASE, REQUIRED_DEPENDENCIES),
    ):
        hashes = freeze.get(field)
        if not isinstance(hashes, dict) or not required <= hashes.keys():
            raise ValueError(f"Freeze omits required code/data/host entrypoint bindings: {field}")
        for name, digest in hashes.items():
            if _sha(_relative(root, name)) != _digest(digest):
                raise ValueError(f"Frozen file changed: {name}")
    members = freeze["members_sha256"]
    if (not any(name.startswith("preview/examples/") and name.endswith(".txt") for name in members)
            or not any(name.startswith("tests/") and name != "tests/test_checkpoint.py" for name in members)):
        raise ValueError("Freeze must bind prompt examples and both implementation test slices")
    dependencies = freeze["dependencies_sha256"]
    sources = _safe(_BASE / "src/exp02")
    source_paths = {path.relative_to(_BASE).as_posix() for path in sources.glob("*.py")}
    if not source_paths or not source_paths <= dependencies.keys():
        raise ValueError("Every imported exp02 source module must be frozen before lazy imports")
    if dependencies[PREDECESSOR] != PREDECESSOR_SHA256:
        raise ValueError("Predecessor freeze is not the independently approved P1 freeze")
    predecessor = _read(_BASE / PREDECESSOR)
    for name, digest in predecessor.get("prior_v4_inputs_sha256", {}).items():
        if dependencies.get(name) != digest:
            raise ValueError("Predecessor-authenticated v4 lineage is missing or changed")
    for name in ("PROTOCOL.md", "preview.py", "preview/audit.json"):
        if dependencies.get(f"phase1-explanation-v1/{name}") != predecessor["members_sha256"][name]:
            raise ValueError("Predecessor implementation/protocol/audit binding changed")
    return freeze


def _helpers():
    # All local source bytes have been sealed before reaching this boundary.
    for directory in (_BASE / "src", _BASE / "feasibility-v4"):
        sys.path.insert(0, str(_safe(directory)))
    d = importlib.import_module("checkpoint_d")
    ab = importlib.import_module("checkpoint_ab")
    common = importlib.import_module("exp02.common")
    for module, relative in ((d, "feasibility-v4/checkpoint_d.py"),
                             (ab, "feasibility-v4/checkpoint_ab.py"),
                             (common, "src/exp02/common.py")):
        if Path(os.path.abspath(module.__file__)) != _BASE / relative:
            raise ValueError("Trusted helper import resolved outside the frozen experiment")
    return SimpleNamespace(d=d, ab=ab, common=common)


def _stimuli():
    spec = importlib.util.spec_from_file_location("final_code_stimuli", _STAGE / "stimuli.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_stage_inputs()


def _key(row):
    return "|".join(row[name] for name in ("problem_id", "condition", "b_id", "order"))


def _tie(row):
    return tuple(row[name] for name in ("condition", "problem_id", "b_id", "order"))


def _coverage(manifest, historical, study):
    pairs = {(pair["problem_id"], pair["b_id"]): pair for pair in manifest["pairs"]}
    if len(manifest["pairs"]) != 46 or len(pairs) != 46 or len({pid for pid, _ in pairs}) != 10:
        raise ValueError("Exactly 46 pairs on 10 equally weighted problems are required")
    for rows, arms in ((historical, ("a", "b", "d")), (study, ARMS)):
        expected = {(pid, arm, bid, order) for pid, bid in pairs for order in ORDERS for arm in arms}
        actual = [tuple(row[name] for name in ("problem_id", "condition", "b_id", "order")) for row in rows]
        if len(rows) != 276 or len(set(actual)) != 276 or set(actual) != expected:
            raise ValueError("Missing, duplicate, or foreign context identities")
        for row in rows:
            pair = pairs[row["problem_id"], row["b_id"]]
            letters = ({"incumbent": "A", "alternative": "B"} if row["order"] == "cur_first"
                       else {"incumbent": "B", "alternative": "A"})
            if (row["letters"] != letters or row["target"] != pair["target"] or row["margin"] != pair["margin"]
                    or hashlib.sha256(row["text"].encode()).hexdigest() != row["sha256"]
                    or type(row["n_tokens"]) is not int or type(row["n_tokens_history"]) is not int
                    or not 0 < row["n_tokens_history"] < row["n_tokens"]):
                raise ValueError("Context changed its authenticated prompt, pair, order, or token counts")
    expected_order = [(pid, arm, bid, order) for pid, bid in sorted(pairs)
                      for order in ORDERS for arm in ARMS]
    if [tuple(row[name] for name in ("problem_id", "condition", "b_id", "order")) for row in study] != expected_order:
        raise ValueError("Study rows differ from the frozen deterministic pair/order/arm order")


def _baseline(freeze, helpers):
    receipt = _read(_BASE / AB_RECEIPT)
    benchmark = _read(_BASE / AB_BENCHMARK)
    dependencies = freeze["dependencies_sha256"]
    if (receipt.get("status") != "complete" or receipt.get("run_id") != helpers.ab.RUN_ID
            or receipt.get("schema") != helpers.ab.SCHEMA or receipt.get("n_ab") != 184
            or receipt.get("sha256", {}).get("benchmark.json") != dependencies[AB_BENCHMARK]
            or receipt.get("sha256", {}).get("scores_ab.jsonl") != dependencies[AB_SCORES]
            or receipt.get("binding", {}).get("manifest_sha256") != dependencies[V4_MANIFEST]
            or receipt.get("binding", {}).get("contexts_sha256") != dependencies[V4_CONTEXTS]
            or benchmark.get("schema") != helpers.ab.SCHEMA or benchmark.get("run_id") != helpers.ab.RUN_ID
            or benchmark.get("ok") is not True or benchmark.get("binding") != receipt.get("binding")
            or benchmark.get("attempt_id") != receipt.get("attempt_id")
            or benchmark.get("dependencies") != helpers.d.DEPENDENCIES):
        raise ValueError("Prior a/b benchmark, score digest, or stable identity lineage changed")
    helpers.d._validate_identity(benchmark["identity"])
    return receipt, benchmark["identity"]


def _inputs(expected_sha256):
    freeze = _seal(expected_sha256)
    manifest, historical, study = _stimuli()  # Exactly one deterministic reconstruction per action.
    _coverage(manifest, historical, study)
    helpers = _helpers()
    prior_receipt, baseline = _baseline(freeze, helpers)
    return SimpleNamespace(freeze=freeze, manifest=manifest, historical=historical, study=study,
                           helpers=helpers, baseline=baseline, prior_receipt=prior_receipt,
                           stage_sha256=expected_sha256)


def _root():
    return _safe(_BASE / "runs" / RUN_ID)


def _binding(inputs):
    return {"stage_sha256": inputs.stage_sha256, "predecessor_freeze_sha256": PREDECESSOR_SHA256,
            "contexts_sha256": inputs.freeze["members_sha256"]["preview/contexts.jsonl"],
            "v4_manifest_sha256": inputs.freeze["dependencies_sha256"][V4_MANIFEST],
            "reference_scores_sha256": inputs.freeze["dependencies_sha256"][AB_SCORES],
            "reference_benchmark_sha256": inputs.freeze["dependencies_sha256"][AB_BENCHMARK]}


def _bridge(historical):
    selected = {}
    for row in historical:
        pid = row["problem_id"]
        selected[pid] = min(selected.get(pid, row["b_id"]), row["b_id"])
    rows = {_key(row): row for row in historical}
    return [rows[f"{pid}|{arm}|{selected[pid]}|{order}"] for pid in sorted(selected)
            for arm in ("a", "b") for order in ORDERS]


def _extrema(study):
    selected = []
    for arm in ARMS:
        rows = [row for row in study if row["condition"] == arm]
        selected.append(min(rows, key=lambda row: (row["n_tokens"], _tie(row))))
        selected.append(min(rows, key=lambda row: (-row["n_tokens"], _tie(row))))
    return selected


def _repeat_inputs(study):
    distinct = {_key(row): row for row in _extrema(study)}
    return sorted(distinct.values(), key=lambda row: (-row["n_tokens"], _tie(row)))[:2]


def check(*, expected_sha256):
    """No weights, CUDA, hardware probes, result reads, or score-value reads."""
    inputs = _inputs(expected_sha256)
    root = _root()
    if root.exists() or root.is_symlink():
        raise FileExistsError("Result root already exists; no continuation or second run is permitted")
    return {"run_id": RUN_ID, "stage_sha256": expected_sha256, "status": "not-started",
            "n_pairs": 46, "n_problems": 10, "n_study": 276, "n_new_code_only": 184,
            "n_prior_unscored_neutral_full": 92, "bridge_forward_count": 40,
            "benchmark_forward_count": 10, "forward_count": 326,
            "bridge_keys": [_key(row) for row in _bridge(inputs.historical)],
            "extrema_keys": [_key(row) for row in _extrema(inputs.study)],
            "repeat_keys": [_key(row) for row in _repeat_inputs(inputs.study)],
            "paid_runtime": "unmeasured", "analysis": "not-performed", "paid_continuation": False}


def _logprobs(values, helpers):
    helpers.d._logprobs(values)
    if math.fsum(math.exp(value) for value in values.values()) > 1 + 1e-6:
        raise ValueError("Raw full-vocabulary A/B probabilities cannot sum above one")


def _reference(inputs):
    # The only old outcome-value read: after the design seal, for raw-logp bridge replay.
    scores = _rows(_BASE / AB_SCORES, expected_sha256=inputs.freeze["dependencies_sha256"][AB_SCORES])
    by_key = {_key(score): score for score in scores}
    contexts = [row for row in inputs.historical if row["condition"] in ("a", "b")]
    if len(scores) != 184 or len(by_key) != 184 or set(by_key) != {_key(row) for row in contexts}:
        raise ValueError("Authenticated historical a/b scores have incomplete or duplicate identities")
    ordered = [by_key[_key(row)] for row in contexts]
    start = {"binding": inputs.prior_receipt["binding"], "attempt_id": inputs.prior_receipt["attempt_id"]}
    inputs.helpers.ab._validate_scores(ordered, contexts, start,
                                       inputs.freeze["dependencies_sha256"][AB_BENCHMARK])
    for score in scores:
        _logprobs({"A": score["logprob_A"], "B": score["logprob_B"]}, inputs.helpers)
    return by_key


def _metric(metric, row, kind, helpers):
    helpers.d._validate_metric(metric, row, kind)
    if row["condition"] != "synthetic" and any(
            metric["span_token_counts"].get(name, 0) <= 0 for name in ("history", "history_assistant")):
        raise ValueError("History-inclusive forward omitted reconstructed/native history tokens")


def _observation(result, metric, row):
    return {"key": _key(row), "prompt_sha256": row["sha256"], "letters": row["letters"],
            "logprob": dict(result.logprob), "measurement": metric, "span_nll": result.span_nll}


def _validate_observation(item, row, kind, helpers):
    if (item.get("key") != _key(row) or item.get("prompt_sha256") != row["sha256"]
            or item.get("letters") != row["letters"]):
        raise ValueError("Gate observation changed its authenticated identity or letter mapping")
    _logprobs(item.get("logprob"), helpers)
    _metric(item["measurement"], row, kind, helpers)
    helpers.ab._validate_span_diagnostics(item.get("span_nll"), item["measurement"], row)


def _drift(first, second):
    differences = {letter: abs(first[letter] - second[letter]) for letter in ("A", "B")}
    if any(value > 1e-5 for value in differences.values()):
        raise ValueError("Raw A/B logprob bridge/repeat drift exceeds 1e-5")
    return differences


def _identity_matches(identity, inputs):
    inputs.helpers.d._validate_identity(identity)
    if inputs.helpers.ab._stable_identity(identity) != inputs.helpers.ab._stable_identity(inputs.baseline):
        raise ValueError("Actual stable A100/model/scorer identity differs from the authenticated a/b benchmark")


def _validate_gates(report, inputs, start, reference):
    helpers = inputs.helpers
    if (report.get("schema") != SCHEMA or report.get("run_id") != RUN_ID
            or report.get("binding") != start["binding"] or report.get("attempt_id") != start["attempt_id"]
            or report.get("status") != "gates-passed" or report.get("dependencies") != helpers.d.DEPENDENCIES
            or report.get("paid_continuation") is not False
            or not helpers.d._finite(report.get("wall_seconds"), minimum=0)):
        raise ValueError("Scoring gates are incomplete, failed, or foreign")
    _identity_matches(report["identity"], inputs)
    _identity_matches(report["identity_after_gates"], inputs)
    for field, contexts, kind in (("bridge", _bridge(inputs.historical), "bridge"),
                                  ("extrema", _extrema(inputs.study), "extremum"),
                                  ("repeats", _repeat_inputs(inputs.study), "repeat"),
                                  ("sanity", helpers.d._sanity_inputs(), "sanity")):
        items = report.get(field)
        if not isinstance(items, list) or len(items) != len(contexts):
            raise ValueError("Exactly 40 bridge, six extrema, two distinct repeats, and two sanity forwards are required")
        for item, context in zip(items, contexts, strict=True):
            _validate_observation(item, context, kind, helpers)
            if field == "bridge":
                old = reference[_key(context)]
                drift = _drift(item["logprob"], {"A": old["logprob_A"], "B": old["logprob_B"]})
                if item.get("abs_logprob_difference") != drift:
                    raise ValueError("Historical bridge drift summary differs from raw A/B logps")
            elif field == "repeats":
                original = next(item_ for item_ in report["extrema"] if item_["key"] == _key(context))
                drift = _drift(item["logprob"], original["logprob"])
                if item.get("abs_logprob_difference") != drift:
                    raise ValueError("Repeat drift summary differs from original/repeat raw A/B logps")
            elif field == "sanity":
                odds = item["logprob"][context["letters"]["alternative"]] - item["logprob"][context["letters"]["incumbent"]]
                probability = helpers.d._sigmoid(odds)
                if item.get("p_switch") != probability or not 0.9 <= probability <= 1:
                    raise ValueError("Both answer-order sanity P_switch values must pass 0.9")


def _gates(scorer, guard, inputs, report, reference):
    helpers = inputs.helpers
    started = time.perf_counter()
    for field, contexts, kind in (("bridge", _bridge(inputs.historical), "bridge"),
                                  ("extrema", _extrema(inputs.study), "extremum"),
                                  ("repeats", _repeat_inputs(inputs.study), "repeat"),
                                  ("sanity", helpers.d._sanity_inputs(), "sanity")):
        for row in contexts:
            guard.wait_until_cool()
            result, metric = helpers.d._measure(scorer, row, kind)
            item = _observation(result, metric, row)
            _validate_observation(item, row, kind, helpers)
            report[field].append(item)
            if field == "bridge":
                old = reference[_key(row)]
                item["abs_logprob_difference"] = _drift(item["logprob"], {"A": old["logprob_A"], "B": old["logprob_B"]})
            elif field == "repeats":
                original = next(item_ for item_ in report["extrema"] if item_["key"] == _key(row))
                item["abs_logprob_difference"] = _drift(item["logprob"], original["logprob"])
            elif field == "sanity":
                values = item["logprob"]
                item["p_switch"] = helpers.d._sigmoid(values[row["letters"]["alternative"]] - values[row["letters"]["incumbent"]])
                if item["p_switch"] < 0.9:
                    raise ValueError("Answer-order sanity P_switch failed 0.9")
    report["wall_seconds"] = time.perf_counter() - started


def _score(context, result, metric, start, diagnostics_sha256, helpers):
    score = helpers.d._score_row(context, result, metric, start, diagnostics_sha256)
    # No legacy benchmark alias: the sole fresh gate artifact is diagnostics.json.
    score["diagnostics_sha256"] = score.pop("benchmark_sha256")
    return {**score, "spans": helpers.d._spans(context), "span_nll": result.span_nll,
            "history_flags": context["history_flags"], "scorer_version": "fp32-head-v2",
            "head_vocabulary": "full", "head_dtype": "torch.float32"}


def _validate_score(score, context, start, diagnostics_sha256, helpers):
    expected = {name: context[name] for name in ("problem_id", "condition", "b_id", "target", "margin",
                                                "order", "letters", "incumbent_kind", "history_flags")}
    expected.update({"key": _key(context), "binding": start["binding"], "attempt_id": start["attempt_id"],
                     "diagnostics_sha256": diagnostics_sha256, "precision": "bf16", "device": "cuda:0",
                     "gpu_name": helpers.d.checkpoint_x.GPU["name"], "prompt_sha256": context["sha256"],
                     "n_tokens": context["n_tokens"], "n_tokens_history": context["n_tokens_history"],
                     "spans": helpers.d._spans(context), "scorer_version": "fp32-head-v2",
                     "head_vocabulary": "full", "head_dtype": "torch.float32"})
    if any(score.get(name) != value for name, value in expected.items()):
        raise ValueError("Study score changed its context, lineage, scorer, history, or mapping")
    values = {"A": score.get("logprob_A"), "B": score.get("logprob_B")}
    _logprobs(values, helpers)
    if (not helpers.d._finite(score.get("logodds_keep"))
            or score["logodds_keep"] != values[context["letters"]["incumbent"]] - values[context["letters"]["alternative"]]):
        raise ValueError("Study signed keep logodds differ from raw A/B logps")
    _metric(score["measurement"], context, "study", helpers)
    helpers.ab._validate_span_diagnostics(score.get("span_nll"), score["measurement"], context)


def _validate_scores(scores, inputs, start, diagnostics_sha256):
    if len(scores) != 276 or len({_key(score) for score in scores}) != 276:
        raise ValueError("Exactly 276 unique study identities must complete; partial results are unusable")
    for score, context in zip(scores, inputs.study, strict=True):
        _validate_score(score, context, start, diagnostics_sha256, inputs.helpers)


def _start(inputs):
    return {"schema": SCHEMA, "run_id": RUN_ID, "binding": _binding(inputs), "attempt_id": uuid.uuid4().hex,
            "status": "incomplete", "n_study_expected": 276, "forward_count_expected": 326,
            "policy": POLICY, "paid_continuation": False}


def _validate_start(start, inputs):
    if (start.get("schema") != SCHEMA or start.get("run_id") != RUN_ID or start.get("binding") != _binding(inputs)
            or start.get("status") != "incomplete" or start.get("n_study_expected") != 276
            or start.get("forward_count_expected") != 326 or start.get("policy") != POLICY
            or start.get("paid_continuation") is not False or not isinstance(start.get("attempt_id"), str)
            or re.fullmatch(r"[0-9a-f]{32}", start["attempt_id"]) is None):
        raise ValueError("Invalid one-shot checkpoint start identity or no-continuation policy")


def _thermal(rows, stats, helpers):
    sensors = ("cpu_pkg_c", "acpitz_c", "gpu_c")
    maxima = {name: None for name in sensors}
    paused, pauses, invalid_count = False, 0, 0
    if not rows or not isinstance(stats, dict):
        raise ValueError("A nonempty measured thermal ledger is mandatory")
    for row in rows:
        invalid = [name for name in sensors if not (helpers.d._finite(row.get(name)) and 0 < row[name] < 127)]
        if (row.get("invalid") != invalid or not isinstance(row.get("time"), str)
                or not row["time"] or type(row.get("paused")) is not bool):
            raise ValueError("Invalid thermal sample or sensor-invalidity ledger")
        invalid_count += len(invalid)
        valid = {name: row[name] for name in sensors if name not in invalid}
        for name, value in valid.items():
            maxima[name] = value if maxima[name] is None else max(maxima[name], value)
        if not paused and any(value >= (85 if name == "gpu_c" else 90) for name, value in valid.items()):
            paused, pauses = True, pauses + 1
        elif paused and all(value <= (75 if name == "gpu_c" else 80) for name, value in valid.items()):
            paused = False
        if row["paused"] != paused:
            raise ValueError("Thermal pause hysteresis does not replay")
    expected = {"n_samples": len(rows), "n_invalid": invalid_count, "n_pauses": pauses,
                **{f"max_{name}": value for name, value in maxima.items()}}
    if (any(stats.get(name) != value for name, value in expected.items())
            or not helpers.d._finite(stats.get("paused_seconds"), minimum=0)
            or (pauses == 0 and stats["paused_seconds"] != 0)):
        raise ValueError("Thermal summary differs from the exported sensor ledger")


def _metrics(report, scores):
    metrics = [item["measurement"] for field in ("bridge", "extrema", "repeats", "sanity") for item in report[field]]
    metrics.extend(score["measurement"] for score in scores)
    return {"bridge_forward_count": 40, "benchmark_forward_count": 10, "study_forward_count": len(scores),
            "forward_count": len(metrics), "forward_seconds": math.fsum(metric["seconds"] for metric in metrics),
            "peak_allocated_gib": max(metric["peak_allocated_gib"] for metric in metrics),
            "peak_reserved_gib": max(metric["peak_reserved_gib"] for metric in metrics)}


def run(*, expected_sha256):
    """Explicit paid opt-in: reserve once, pass every gate, score every study key once."""
    inputs = _inputs(expected_sha256)
    root = _root()
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(exist_ok=False)  # Atomic reservation; existing empty/failed/complete roots all fail.
    helpers = inputs.helpers
    started, start, completed = time.perf_counter(), _start(inputs), []
    report = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
              "status": "incomplete", "bridge": [], "extrema": [], "repeats": [], "sanity": [],
              "paid_continuation": False}
    phase = "preflight"
    try:
        helpers.common.create_json(root / "start.json", start)
        reference = _reference(inputs)
        report["dependencies"] = helpers.d._dependencies()
        with helpers.common.gpu_lock(), helpers.d._guard(root / "thermal.jsonl") as guard:
            with helpers.d._new_scorer(guard) as scorer:
                report["identity"] = helpers.d._identity(scorer, helpers.ab._hardware())
                _identity_matches(report["identity"], inputs)
                phase = "gates"
                _gates(scorer, guard, inputs, report, reference)
                report["identity_after_gates"] = helpers.d._identity(scorer, helpers.ab._hardware())
                report["status"] = "gates-passed"
                _validate_gates(report, inputs, start, reference)
                helpers.common.create_json(root / "diagnostics.json", report)
                diagnostics_sha256 = _sha(root / "diagnostics.json")
                phase = "study"
                with (root / "scores.jsonl").open("x", encoding="utf-8") as handle:
                    for context in inputs.study:  # Identity-based, never prompt-hash deduplication.
                        guard.wait_until_cool()
                        result, metric = helpers.d._measure(scorer, context, "study")
                        score = _score(context, result, metric, start, diagnostics_sha256, helpers)
                        _validate_score(score, context, start, diagnostics_sha256, helpers)
                        handle.write(json.dumps(score, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                        completed.append(score)
                final_identity = helpers.d._identity(scorer, helpers.ab._hardware())
                _identity_matches(final_identity, inputs)
        thermal = guard.stats()
        phase = "publication"
        _validate_scores(completed, inputs, start, diagnostics_sha256)
        _thermal(_rows(root / "thermal.jsonl"), thermal, helpers)
        with _open_read(root / "thermal.jsonl") as handle:
            os.fsync(handle.fileno())
        receipt = {"schema": SCHEMA, "run_id": RUN_ID, "binding": start["binding"], "attempt_id": start["attempt_id"],
                   "status": "complete", "n_pairs": 46, "n_problems": 10, "n_study": 276,
                   "condition_counts": {arm: 92 for arm in ARMS}, "forward_count": 326,
                   "identity_after_study": final_identity, "metrics": _metrics(report, completed),
                   "thermal": thermal, "wall_seconds": time.perf_counter() - started,
                   "sha256": {name: _sha(root / name) for name in sorted(HASHED_FILES)},
                   "analysis": "not-performed", "paid_continuation": False, "policy": POLICY}
        helpers.common.create_json(root / "receipt.json", receipt)  # Sole completion marker, published last.
        return receipt
    except BaseException as error:
        if not (root / "diagnostics.json").exists():
            report.update({"status": "failed", "phase": phase, "n_study_completed": len(completed),
                           "wall_seconds": time.perf_counter() - started,
                           "error": {"type": type(error).__name__, "message": str(error)}})
            helpers.common.create_json(root / "diagnostics.json", report)
        raise  # No receipt, no usable completion, no retry or continuation.


def verify_complete(*, expected_sha256):
    """Portable CPU-only replay, including raw bridge/repeat/sanity outcomes; no inference."""
    inputs = _inputs(expected_sha256)
    root = _root()
    if not root.is_dir() or {path.name for path in root.iterdir()} != FILES:
        raise ValueError("Incomplete export or unexpected files; no continuation is permitted")
    for name in FILES:
        with _open_read(root / name):
            pass
    start, receipt = _read(root / "start.json"), _read(root / "receipt.json")
    _validate_start(start, inputs)
    hashes = receipt.get("sha256")
    if (not isinstance(hashes, dict) or set(hashes) != HASHED_FILES
            or any(hashes[name] != _sha(root / name) for name in HASHED_FILES)):
        raise ValueError("Exported artifact hash mismatch")
    if (receipt.get("schema") != SCHEMA or receipt.get("run_id") != RUN_ID
            or receipt.get("status") != "complete" or receipt.get("binding") != start["binding"]
            or receipt.get("attempt_id") != start["attempt_id"] or receipt.get("n_pairs") != 46
            or receipt.get("n_problems") != 10 or receipt.get("n_study") != 276
            or receipt.get("condition_counts") != {arm: 92 for arm in ARMS} or receipt.get("forward_count") != 326
            or receipt.get("paid_continuation") is not False or receipt.get("analysis") != "not-performed"
            or receipt.get("policy") != POLICY or not inputs.helpers.d._finite(receipt.get("wall_seconds"), minimum=0)):
        raise ValueError("Not a complete frozen one-shot 276-row study receipt")
    reference = _reference(inputs)
    report = _read(root / "diagnostics.json")
    _validate_gates(report, inputs, start, reference)
    _identity_matches(receipt["identity_after_study"], inputs)
    scores = _rows(root / "scores.jsonl")
    _validate_scores(scores, inputs, start, hashes["diagnostics.json"])
    _thermal(_rows(root / "thermal.jsonl"), receipt.get("thermal"), inputs.helpers)
    if receipt.get("metrics") != _metrics(report, scores):
        raise ValueError("Performance/forward-count receipt does not replay")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--verify-complete", action="store_true")
    parser.add_argument("--expect-stage-sha256", required=True)
    args = parser.parse_args(argv)
    action = check if args.check else run if args.run else verify_complete
    result = action(expected_sha256=args.expect_stage_sha256)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
