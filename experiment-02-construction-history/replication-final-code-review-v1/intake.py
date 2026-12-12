"""Authenticate the sealed replication lineage before exposing any estimator cells.

Only public projections and aggregate grades are decoded. Existing CPU verifiers
replay receipts and selection; they never execute candidates or load a model.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tarfile
from types import ModuleType
import uuid

X = "replication-final-code-v1"
A = "replication-final-code-grade-a-v1"
B = "replication-final-code-b-v1"
GRADE_B = "replication-final-code-grade-b-v1"
SCORE = "replication-final-code-score-v1"
X_EXPORT = "replication-final-code-v1-x-export-20261205T045548Z"
OPERATION = "replication-final-code-score-v1-operation-20261208T050008Z"
B_OPERATIONS = {
    "qwen": "replication-final-code-b-v1-qwen-operation-20261206T045621Z",
    "ministral": "replication-final-code-b-v1-ministral-operation-20261207T041540Z",
}
X_SHA256 = "daea8238da1ac083430af919943915fe2068932d298433fc291510e7fb41e3e9"
PROTOCOL_SHA256 = "1643a92a9ec096fcf2790ab9c501cfc5e0ad9a20f18f4e5dfe56a92c1636d528"
ANALYSIS_SHA256 = "07298b5105bd17d1d3bedbf0cf656a5b6cad31b426df02a07f5d9ffdef16c286"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
SCORE_SHA256 = "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972"
RETURN_SHA256 = "647ac540f1719568163058337ac4415b13b6ee22b5ac2ed7564ce45e6e843470"
APPROVAL_SHA256 = "170e5216fd02c52aff11451cf9750a9f526247cbc300d7f1dd22424f1282e974"
CONTROLLER_VERIFY_SHA256 = "d6bbf6c551387c509fa0280d753afdb9833b612d55c56af689637c5a8c644a53"
ARMS = ("native_full", "neutral_full", "native_final_code", "neutral_final_code")
ORDERS = ("cur_first", "alt_first")
SCIENCE_FILES = {"start.json", "identity.json", "diagnostics.json", "attempts.jsonl",
                 "scores.jsonl", "thermal.jsonl", "result.json", "receipt.json"}
OPS_FILES = {"approval.json", "reservation.json", "preflight.json", "watchdog.json",
             "supervisor.json", "check.json", "run.json", "verify.json", "worker-result.json",
             "cleanup.json", "exit.json", "status.json", "run.log"}
EXPORT_FILES = ({"science/" + name for name in SCIENCE_FILES}
                | {"ops-" + name for name in OPS_FILES}
                | {"export-manifest.json", "public-output.sha256"})
MAX_BYTES = 128 * 1024 * 1024


class Refusal(ValueError):
    """Data-free refusal of unauthenticated, incomplete or inconsistent inputs."""


def _require(value):
    if not value:
        raise Refusal("Independent replication input authentication refused")


def _safe(path):
    path = Path(os.path.abspath(path))
    _require(not any(part.is_symlink() for part in (path, *path.parents)))
    return path


def _relative(name):
    _require(isinstance(name, str) and bool(name) and "\\" not in name and "\0" not in name
             and not PurePosixPath(name).is_absolute()
             and all(part not in ("", ".", "..") for part in name.split("/")))
    return name


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1)
        yield handle
        _require(_stamp(before) == _stamp(os.fstat(handle.fileno())) == _stamp(path.stat()))


def _sha_file(path):
    with _open(path) as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read(path, expected=None):
    with _open(path) as handle:
        _require(os.fstat(handle.fileno()).st_size <= MAX_BYTES)
        raw = handle.read(MAX_BYTES + 1)
    _require(len(raw) <= MAX_BYTES)
    if expected is not None:
        _require(hashlib.sha256(raw).hexdigest() == expected)
    return raw


def _loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result)
            result[key] = value
        return result

    def real(value):
        number = float(value)
        _require(math.isfinite(number))
        return number

    def constant(_):
        raise Refusal("Nonfinite input refused")

    return json.loads(raw, object_pairs_hook=pairs, parse_float=real, parse_constant=constant)


def _json(path, expected=None):
    return _loads(_read(path, expected))


def _rows(path, expected=None):
    """Authenticate once, then consume that same descriptor with bounded lines."""
    with _open(path) as handle:
        if expected is not None:
            _require(hashlib.file_digest(handle, "sha256").hexdigest() == expected)
            handle.seek(0)
        while line := handle.readline(MAX_BYTES + 1):
            _require(len(line) <= MAX_BYTES and line.endswith(b"\n"))
            yield _loads(line)


def _pins(root, pins):
    for name, digest in pins.items():
        _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None)
        _require(_sha_file(root / _relative(name)) == digest)


def _module(path, expected):
    raw = _read(path, expected)
    name = "_replication_review_" + uuid.uuid4().hex
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    finally:
        sys.modules.pop(name, None)
    return module


def _authenticate_release(root):
    x = _json(root / X / "freeze.json", X_SHA256)
    freeze = _json(root / SCORE / "freeze.json", SCORE_SHA256)
    _pins(root, {X + "/PROTOCOL.md": PROTOCOL_SHA256,
                 X + "/analysis_plan.py": ANALYSIS_SHA256,
                 **x["implementation_sha256"], **freeze["external_dependencies_sha256"]})
    x_run = root / X_EXPORT / "runs" / X
    for name, entry in x["files"].items():
        path = x_run / Path(name).name if name.startswith("runs/") else root / _relative(name)
        _require(_sha_file(path) == entry["sha256"] and path.stat().st_size == entry["size"])
    for name, entry in freeze["files"].items():
        path = root / _relative(name)
        _require(_sha_file(path) == entry["sha256"] and path.stat().st_size == entry["size"])
    release = _module(root / SCORE / "release.py", freeze["files"][SCORE + "/release.py"]["sha256"])
    _require(release.verify_payload(root, SCORE_SHA256) == freeze)
    # This authenticates the grade executables and aggregate commitments before import.
    panel = release._authenticate_controller(root)
    return x, freeze, release, panel


def _exposure(root, x, dataset, ids):
    """Reuse the original audit validator, without reading historical outcome JSON."""
    path = root / X / "prepare.py"
    raw = _read(path, x["files"][X + "/prepare.py"]["sha256"])
    functions = {"_sha", "_identifier", "_ids", "_validate_audit"}
    assignments = {"_ID", "_ATTEMPT_EVENTS", "_N_EXPOSED", "EXPOSURE_INVENTORY_SHA256",
                   "EXPOSURE_SHA256", "METADATA_SHA256", "_VERIFY_TREE"}
    body = [node for node in ast.parse(raw, filename=str(path)).body
            if isinstance(node, ast.FunctionDef) and node.name in functions
            or isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id in assignments]
    found = {node.name if isinstance(node, ast.FunctionDef) else node.targets[0].id for node in body}
    _require(found == functions | assignments)
    namespace = {"hashlib": hashlib, "re": re, "Path": Path}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec", dont_inherit=True), namespace)
    audit = dataset["exposure_audit"]
    namespace["_validate_audit"](audit, ids)
    # Validate the original sealed identifier receipts, not a retroactive scan
    # of later study roots or any historical scientific outcomes.
    return audit


def _archive(operation):
    """Compare the actual independently pinned return with every extracted byte."""
    archive = operation / "public-export.tar"
    directory = _safe(operation / "export")
    actual = set()
    for path in directory.rglob("*"):
        _safe(path)
        name = path.relative_to(directory).as_posix()
        if path.is_dir():
            _require(name == "science")
        else:
            _require(path.is_file())
            actual.add(name)
    _require(actual == EXPORT_FILES)
    digests, seen = {}, set()
    with _open(archive) as handle:
        _require(os.fstat(handle.fileno()).st_size <= MAX_BYTES)
        _require(hashlib.file_digest(handle, "sha256").hexdigest() == RETURN_SHA256)
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r:") as bundle:
            for member in bundle:
                name = _relative(member.name)
                _require(name not in seen)
                seen.add(name)
                if member.isdir():
                    _require(name == "science")
                    continue
                _require(member.isfile() and name in EXPORT_FILES and member.size <= MAX_BYTES)
                stream = bundle.extractfile(member)
                _require(stream is not None)
                with stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                path = directory / name
                _require(path.stat().st_size == member.size and _sha_file(path) == digest)
                digests[name] = digest
    _require(seen == EXPORT_FILES | {"science"})
    record = _json(operation / "archive.json")
    _require(record["sha256"] == RETURN_SHA256 and record["size"] == archive.stat().st_size
             and record["stage_sha256"] == SCORE_SHA256 and record["approval_sha256"] == APPROVAL_SHA256
             and record["archive"] == "public-export.tar" and record["completion_claim"] is True)
    _require(_sha_file(operation / "approval.json") == APPROVAL_SHA256
             and digests["ops-approval.json"] == APPROVAL_SHA256)
    manifest = _json(directory / "export-manifest.json", digests["export-manifest.json"])
    members = {name: digest for name, digest in digests.items()
               if name not in {"export-manifest.json", "public-output.sha256"}}
    _require(manifest["files_sha256"] == members and manifest["completion_claim"] is True
             and manifest["missing_scientific_files"] == [] and manifest["stage_sha256"] == SCORE_SHA256
             and manifest["approval_sha256"] == APPROVAL_SHA256)
    checksums = "".join(f"{digests[name]}  {name}\n" for name in sorted(digests) if name != "public-output.sha256")
    _require(_read(directory / "public-output.sha256", digests["public-output.sha256"]) == checksums.encode("ascii"))
    return digests


def _verify_scoring(operation, freeze, digests):
    """Reuse the complete independent controller replay, bound to identical bytes."""
    controller = _json(operation / "controller-verify.json", CONTROLLER_VERIFY_SHA256)
    binding = {"stage_sha256": SCORE_SHA256,
               "input_sha256": {Path(name).name: entry["sha256"] for name, entry in freeze["files"].items()
                                if Path(name).name in ("panel.json", "stimuli.jsonl", "contexts.jsonl", "diagnostic-plan.json")},
               "provenance": freeze["provenance"]}
    expected = {"action": "verify-complete", "run_id": SCORE, "binding": binding,
                "receipt_sha256": digests["science/receipt.json"], "n_study": 1008,
                "forward_count": 1020, "analysis": "not-performed", "paid_continuation": False}
    _require(controller.get("status") == "verified-complete" and controller.get("scientific_complete") is True
             and controller.get("stage_sha256") == SCORE_SHA256
             and controller.get("approval_sha256") == APPROVAL_SHA256 and controller.get("receipt") == expected)
    directory = operation / "export"
    _require(_json(directory / "ops-verify.json", digests["ops-verify.json"]) == expected)
    receipt = _json(directory / "science/receipt.json", digests["science/receipt.json"])
    _require(receipt["sha256"] == {name: digests["science/" + name] for name in SCIENCE_FILES - {"receipt.json"}}
             and receipt["binding"] == binding and receipt["status"] == "complete"
             and receipt["n_study"] == 1008 and receipt["n_pairs"] == 126 and receipt["n_problems"] == 29
             and receipt["analysis"] == "not-performed" and receipt["paid_continuation"] is False)
    _require(_json(directory / "science/result.json", digests["science/result.json"])
             == {key: value for key, value in receipt.items() if key != "sha256"})
    return controller, binding


def _cells(scores, contexts, pairs, binding):
    planned = [(pair["problem_id"], pair["b_id"], order, arm)
               for pair in pairs for order in ORDERS for arm in ARMS]
    _require(len(planned) == len(set(planned)))
    by_pair = {(pair["problem_id"], pair["b_id"]): pair for pair in pairs}
    result = []
    for score, context, identity in zip(scores, contexts, planned, strict=True):
        _require(tuple(score.get(key) for key in ("problem_id", "b_id", "order", "condition")) == identity
                 and tuple(context.get(key) for key in ("problem_id", "b_id", "order", "condition")) == identity)
        pair = by_pair[identity[:2]]
        _require(score.get("key") == "|".join((identity[0], identity[3], identity[1], identity[2]))
                 and context.get("alternative_code_sha256") == pair["code_sha256"]
                 and all(context.get(key) == pair[key] for key in
                         ("incumbent_code_sha256", "margin", "n_hidden", "n_pass_a", "n_pass_b", "source_model", "target")))
        projection = {key: value for key, value in context.items() if key not in
                      {"text", "reference_logprob_A", "reference_logprob_B", "tolerance", "min_switch_probability"}}
        letters = ({"incumbent": "A", "alternative": "B"} if identity[2] == "cur_first"
                   else {"incumbent": "B", "alternative": "A"})
        _require(score.get("context") == projection and score.get("binding") == binding
                 and score.get("letters") == letters and context.get("letters") == letters)
        values = [score.get("logprob_" + letter) for letter in ("A", "B")]
        _require(all(type(value) in (int, float) and math.isfinite(value) and value <= 0 for value in values))
        _require(math.fsum(math.exp(value) for value in values) <= 1 + 1e-6)
        raw = dict(zip(("A", "B"), values, strict=True))
        signed = raw[letters["incumbent"]] - raw[letters["alternative"]]
        _require(score.get("logprob") == raw and type(score.get("logodds_keep")) in (int, float)
                 and score["logodds_keep"] == signed)
        result.append({**{key: score[key] for key in ("problem_id", "b_id", "order", "condition", "letters",
                                                    "logprob_A", "logprob_B", "logodds_keep")},
                       **{key: context[key] for key in ("n_tokens", "n_tokens_history", "prompt_sha256")}})
    return result


def _histories(rows, ids):
    result, requests, completion_tokens = {}, 0, 0
    for row in rows:
        pid = row["problem_id"]
        rounds = row["rounds"]
        _require(pid not in result and pid in ids and isinstance(rounds, list) and 1 <= len(rounds) <= 3
                 and isinstance(row["stop_reason"], str) and bool(row["stop_reason"]))
        result[pid] = {"rounds": len(rounds), "stop_reason": row["stop_reason"]}
        requests += len(rounds)
        completion_tokens += sum(len(item["completion_token_ids"]) for item in rounds)
    _require(len(result) == len(ids) and set(result) == set(ids))
    return {pid: result[pid] for pid in ids}, {"problems": len(ids), "requests": requests,
                                             "completion_tokens": completion_tokens}


def _diagnostics(report, scientific, verified):
    output = {"status": "verified-complete", "controller_receipt": verified["receipt"],
              "metrics": scientific["metrics"], "thermal": scientific["thermal"],
              "wall_seconds": scientific["wall_seconds"], "gate_wall_seconds": report["wall_seconds"]}
    identity = report["identity"]
    output["numerical_identity"] = {key: identity[key] for key in
                                    ("hardware", "dependencies", "python", "numerical_settings")}
    output["numerical_identity"]["scorer"] = {key: identity["scorer"][key] for key in
        ("scorer_version", "precision", "head_dtype", "head_matmul_precision", "fast_linear_attention", "causal_conv1d")}
    for field in ("bridge_sanity", "extrema", "repeats"):
        output[field] = [{"key": item["key"],
                          "context": {name: item["context"][name] for name in
                                      ("problem_id", "b_id", "condition", "order", "n_tokens", "n_tokens_history", "prompt_sha256")},
                          "measurement": item["measurement"], "logprob": item["logprob"],
                          **{name: item[name] for name in ("abs_logprob_difference", "p_switch") if name in item}}
                         for item in report[field]]
    output["summary"] = {
        "n_bridge_sanity": len(report["bridge_sanity"]), "n_extrema": len(report["extrema"]),
        "n_repeats": len(report["repeats"]), "receipt_state": "verified-complete",
        "bridge_max_abs_raw_drift": max(value for item in report["bridge_sanity"] for value in item["abs_logprob_difference"].values()),
        "bridge_min_conditional_p_switch": min(item["p_switch"] for item in report["bridge_sanity"]),
        "repeat_max_abs_raw_drift": max(value for item in report["repeats"] for value in item["abs_logprob_difference"].values()),
        "raw_drift_tolerance": 1e-5, "min_conditional_p_switch": 0.9,
    }
    return output


def _epoch(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _cost_stage(stage, *, counts, approval=None, reservation=None, status=None, start=None, timing=None):
    approval, reservation, status = approval or {}, reservation or {}, status or {}
    rates = {name: approval[name] for name in
             ("gpu_usd_per_hour", "volume_usd_per_hour", "ip_usd_per_hour", "other_usd_per_hour") if name in approval}
    all_in_rate = sum((Decimal(value) for value in rates.values()), Decimal(0)) if rates else None
    accounting = status.get("accounting")
    finished = status.get("finished_at_unix")
    stop = approval.get("provider_stop_by_unix")
    if stop is None and approval.get("provider_stop_deadline_utc"):
        stop = _epoch(approval["provider_stop_deadline_utc"])
    anchor = approval.get("accounting_as_of_unix")
    if anchor is None and approval.get("billing_anchor_utc"):
        anchor = _epoch(approval["billing_anchor_utc"])
    estimate = None
    if all_in_rate is not None and anchor is not None and stop is not None and "accrued_usd" in approval:
        estimate = str(Decimal(approval["accrued_usd"])
                       + Decimal(str(stop - anchor)) * all_in_rate / Decimal(3600))
    return {
        "stage": stage, "reported_accounting": accounting,
        "budget_cap_usd": approval.get("budget_usd", approval.get("all_in_budget_usd")),
        "approval_rates_usd_per_hour": rates, "all_in_rate_usd_per_hour": str(all_in_rate) if all_in_rate is not None else None,
        "operation_started_at_unix": start, "operation_finished_at_unix": finished,
        "operation_wall_seconds": finished - start if finished is not None and start is not None else None,
        "scientific_counts": counts, "scientific_timing": timing,
        "stop_reason": status.get("status"), "cleanup_complete": status.get("cleanup_complete"),
        "provider_stop_deadline_unix": stop, "provider_stop_status": "not independently evidenced",
        "final_invoice_usd": None, "planned_accounting_window_estimate_usd": estimate,
        "reserved_projection_usd": reservation.get("projected_all_in_usd"),
        "shutdown_reserve_usd": approval.get("shutdown_reserve_usd"),
        "basis": approval.get("rate_evidence", approval.get("billing_anchor_authority",
                  "No retained financial approval/invoice; completion is not a billing receipt")),
        "denominators": counts,
        "estimate_scope": "Approved anchor-to-stop window only, not realized spend; caps/reserves are not actual dollars",
    }


def _costs(root, x_counts, scientific, grade_b):
    x_run = root / X_EXPORT / "runs" / X
    stages = [_cost_stage("X", counts=x_counts,
                         status=_json(root / X_EXPORT / "ops" / X / "status.json"),
                         start=_epoch(_json(x_run / "attempt.json")["started_at"]))]
    for model, name in B_OPERATIONS.items():
        exported = root / name / "export"
        control = exported / "launch-control" / model
        approval = _json(control / "approval.json")
        reservation = _json(control / "reservation.json")
        stages.append(_cost_stage("B_" + model, counts={"strict_partial_problems": 35, "starts": 525},
                                  approval=approval, reservation=reservation, status=_json(control / "exit.json"),
                                  start=reservation["dispatch_utc_epoch"]))
    operation = root / OPERATION / "export"
    scoring_reservation = _json(operation / "ops-reservation.json")
    stages.append(_cost_stage("scoring", counts={"problems": 29, "pairs": 126, "study_cells": 1008,
                                                  "diagnostic_forwards": 12, "total_forwards": 1020},
                              approval=_json(operation / "ops-approval.json"),
                              reservation=scoring_reservation,
                              status=_json(operation / "ops-status.json"),
                              start=scoring_reservation["created_at_unix"],
                              timing={"wall_seconds": scientific["wall_seconds"], **scientific["metrics"]}))
    for label, name, counts in (("grade_A", A, {"problems": 59}),
                                ("grade_B_selection", GRADE_B,
                                 {"starts": 1050, "distinct_grade_jobs": grade_b["selection"]["stage_counts"]["graded_unique"]})):
        stages.append(_cost_stage(label, counts=counts,
                                  status={"status": "complete"},
                                  start=_epoch(_json(root / name / "attempt.json")["started_at"])))
    return {"stages": stages, "final_invoices_known": False,
            "provider_cleanup_is_not_billing_stop": True,
            "total_realized_spend_usd": None,
            "missing_accounting_is_not_zero": True}


def load_inputs(root: Path):
    """Return fully authenticated aggregate inputs; never invoke an estimator here."""
    root = _safe(root)
    x, freeze, release, panel = _authenticate_release(root)
    grader = _module(root / GRADE_B / "grade_b.py", release.GRADER_SHA256["grade_b.py"])
    grade_verified = grader.verify(expected_stage_sha256=release.GRADE_INPUT_SHA256,
                                   expected_result_sha256=release.GRADE_RESULT_SHA256)
    _require(grade_verified["candidate_execution_performed"] is False
             and grade_verified["panel_sha256"] == release.PANEL_SHA256)
    grade_b = _json(root / GRADE_B / "result.json", release.GRADE_RESULT_SHA256)
    a_pins = grade_b["provenance"]
    grade_a = _json(root / A / "result.json", a_pins["a_result_sha256"])
    x_run = root / X_EXPORT / "runs" / X
    dataset = _json(x_run / "dataset.json", DATASET_SHA256)
    roster = _json(x_run / "roster.json", release.ROSTER_SHA256)
    ids = [row["id"] for row in roster]
    _require(ids == dataset["problem_ids"] == sorted(set(ids)) and len(ids) == 59
             and [row["problem_id"] for row in grade_a["grades"]] == ids)
    audit = _exposure(root, x, dataset, ids)
    operation = root / OPERATION
    digests = _archive(operation)
    verified, binding = _verify_scoring(operation, freeze, digests)
    science = operation / "export/science"
    contexts = _rows(root / SCORE / "contexts.jsonl", binding["input_sha256"]["contexts.jsonl"])
    scores = _rows(science / "scores.jsonl", digests["science/scores.jsonl"])
    cells = _cells(scores, contexts, panel["pairs"], binding)
    scientific = _json(science / "result.json", digests["science/result.json"])
    diagnostics = _diagnostics(_json(science / "diagnostics.json", digests["science/diagnostics.json"]), scientific, verified)
    histories, x_counts = _histories(_rows(x_run / "transcripts.jsonl", a_pins["a_snapshot"]["x_export_sha256"]["transcripts.jsonl"]), ids)
    provenance = {
        "dataset_sha256": DATASET_SHA256, "protocol_sha256": PROTOCOL_SHA256,
        "analysis_plan_sha256": ANALYSIS_SHA256, "x_release_sha256": X_SHA256,
        "scoring_release_sha256": SCORE_SHA256, "scoring_return_archive_sha256": RETURN_SHA256,
        "scoring_approval_sha256": APPROVAL_SHA256, "ordered_problem_ids": ids,
        "source": dataset["source"], "roster_sha256": release.ROSTER_SHA256,
        "exposure_audit": audit, "exposure_audit_sha256": release.EXPOSURE_AUDIT_SHA256,
        "sources_sha256": {**x["implementation_sha256"], **freeze["external_dependencies_sha256"]},
        "grade_A_result_sha256": a_pins["a_result_sha256"], "grade_B_result_sha256": release.GRADE_RESULT_SHA256,
        "selected_panel_sha256": release.PANEL_SHA256, "grade_verification": grade_verified,
        "scoring_verification": verified, "returned_files_sha256": digests,
        "external_or_training_exposure": "unknown",
    }
    return {"pairs": panel["pairs"], "cells": cells, "histories": histories,
            "grade_a": grade_a, "grade_b": grade_b, "diagnostics": diagnostics,
            "provenance": provenance, "costs": _costs(root, x_counts, scientific, grade_b)}
