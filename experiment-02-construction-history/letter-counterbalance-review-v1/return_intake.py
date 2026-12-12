"""Authenticate the single BA public return; never load a model or infer scores.

The pinned controller completion receipt is reused only after the archive and
its existing extraction are proven identical. Frozen CPU row validators are
then applied to those same authenticated extracted bytes. Costs are approved-
rate accrual estimates, not invoices; provider lifecycle is owner-reported.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import os
from pathlib import Path
import stat
import sys
import tarfile
from types import ModuleType, SimpleNamespace
import uuid

STAGE = "letter-counterbalance-v1"
OPERATION = "letter-counterbalance-v1-operation-20261209T054541Z"
STAGE_SHA256 = "06a41ed1dcdc6893061ce72ea3a58176a570c6de2eac58b499e29a81b06d329c"
RETURN_SHA256 = "d1dfa137de6026344505be8689c9acf032687ab505db768311245e8c6fdd6df8"
ARCHIVE_RECORD_SHA256 = "b5597d26858a4075f3e5151401f265b4a38eb049fc2461653abc7be9eafcd6f3"
CONTROLLER_SHA256 = "7da91cefb47e32eb05c67f11ad1d0ad72d6ce470425209922bb9de391f7c9f60"
RECEIPT_SHA256 = "921d07dc884c31432208bc434982d96a83a6b9d3314589676ae8da94f02e9e2a"
APPROVAL_SHA256 = "eb84b336dabdb79c3cc8ea8343e3f95690495ac67c3ac560b0498f83cdc355bc"
UNMOUNT_SHA256 = "16d7e7b6e29d15114a3fba8f5c7b3712de6c4aaa1f29ef47a5ccda4a014d23eb"
PRIOR_INTAKE_SHA256 = "e6b351faf801d2ae1ef8779a04736d5baf23c0c055cd683ea5a9861159a5caad"
COUNTS = {"bridge_sanity": 2, "swapped_sanity": 2, "historical_bridges": 16,
          "extrema": 16, "repeats": 2, "scientific": 1008, "diagnostic": 38, "total": 1046}
IDENTITY_PHASES = {"initial", "after_gates", "after_study"}


class Refusal(ValueError):
    """Data-free failure of public-return authentication or binding."""


def _require(value):
    if not value:
        raise Refusal("Letter-counterbalance return authentication refused")


def _support(root):
    """Execute only the independently pinned prior binder, not its analysis."""
    root = Path(os.path.abspath(root))
    path = root / "length-matched-control-review-v1" / "intake.py"
    _require(not any(p.is_symlink() for p in (path, *path.parents)))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size <= 128 * 1024 * 1024)
        raw = stream.read()
        stamp = lambda value: (value.st_dev, value.st_ino, value.st_mode, value.st_nlink,
                               value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        _require(stamp(before) == stamp(os.fstat(stream.fileno())) == stamp(path.stat())
                 and not any(p.is_symlink() for p in (path, *path.parents))
                 and hashlib.sha256(raw).hexdigest() == PRIOR_INTAKE_SHA256)
    name = "_letter_return_support_" + uuid.uuid4().hex
    helper = ModuleType(name)
    helper.__file__, helper.__package__ = str(path), ""
    sys.modules[name] = helper
    try:
        exec(compile(raw, str(path), "exec", dont_inherit=True), helper.__dict__)
    finally:
        sys.modules.pop(name, None)
    return root, helper


def _archive(operation, h):
    """Authenticate transport, strict allowlist, manifest and identical extraction."""
    directory = h._safe(operation / "export")
    actual = set()
    for path in directory.rglob("*"):
        h._safe(path)
        name = path.relative_to(directory).as_posix()
        if path.is_dir():
            _require(name == "science")
        else:
            _require(path.is_file())
            actual.add(name)
    _require(actual == h.EXPORT_FILES)
    digests, seen = {}, set()
    with h._open(operation / "public-export.tar") as stream:
        size = os.fstat(stream.fileno()).st_size
        _require(hashlib.file_digest(stream, "sha256").hexdigest() == RETURN_SHA256)
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as bundle:
            for member in bundle:
                name = h._relative(member.name)
                _require(name not in seen)
                seen.add(name)
                if member.isdir():
                    _require(name == "science")
                    continue
                _require(member.isfile() and name in h.EXPORT_FILES and 0 <= member.size <= h.MAX_BYTES)
                payload = bundle.extractfile(member)
                _require(payload is not None)
                with payload:
                    digest = hashlib.file_digest(payload, "sha256").hexdigest()
                h._file_pin(directory / name, digest, size=member.size, mode=member.mode)
                digests[name] = digest
    _require(seen == h.EXPORT_FILES | {"science"})
    record = h._json(operation / "archive.json", ARCHIVE_RECORD_SHA256)
    _require(record["archive"] == "public-export.tar" and record["size"] == size
             and record["sha256"] == RETURN_SHA256 and record["stage_sha256"] == STAGE_SHA256
             and record["approval_sha256"] == APPROVAL_SHA256 and record["run_id"] == STAGE
             and record["completion_claim"] is True)
    h._file_pin(operation / "approval.json", APPROVAL_SHA256)
    _require(digests["ops-approval.json"] == APPROVAL_SHA256
             and digests["science/receipt.json"] == RECEIPT_SHA256)
    manifest = h._json(directory / "export-manifest.json", digests["export-manifest.json"])
    _require(manifest["schema"] == STAGE + "-public-export-v1"
             and manifest["files_sha256"] == {name: digest for name, digest in digests.items()
                 if name not in {"export-manifest.json", "public-output.sha256"}}
             and manifest["completion_claim"] is True and manifest["missing_scientific_files"] == []
             and all(manifest[k] == record[k] for k in
                     ("run_id", "stage_sha256", "approval_sha256", "boot_id", "token")))
    expected = "".join(f"{digests[name]}  {name}\n" for name in sorted(digests) if name != "public-output.sha256")
    _require(h._read(directory / "public-output.sha256", digests["public-output.sha256"]) == expected.encode("ascii"))
    return digests, record, manifest


def _operations(operation, h, launcher, read, record, manifest, start):
    ops = {name: read("ops-" + name + ".json") for name in
           ("preflight", "reservation", "supervisor", "watchdog", "cleanup", "exit", "status", "worker-result")}
    reservation = ops["reservation"]
    approval = launcher._approval(operation / "approval.json", STAGE_SHA256, at=reservation["created_at_unix"])
    common = {"run_id": STAGE, "stage_sha256": STAGE_SHA256, "approval_sha256": APPROVAL_SHA256,
              "boot_id": approval["host_boot_id"], "token": record["token"]}
    _require(all(all(item.get(k) == v for k, v in common.items()) for item in ops.values())
             and record["boot_id"] == approval["host_boot_id"]
             and record["provider_stop_by_unix"] == approval["provider_stop_by_unix"])
    preflight = ops["preflight"]
    _require(preflight["gpu_forwards"] == 0
             and preflight["machine_id_sha256"] == approval["host_machine_id_sha256"]
             and preflight["hostname"] == approval["hostname"]
             and all(preflight[k] == approval[k] for k in
                     ("deployment_root", "python_executable", "hf_home", "hf_hub_cache"))
             and all(preflight["mount"][k] == approval[a] for k, a in
                     (("fstype", "volume_fstype"), ("mount", "volume_mount"), ("source", "volume_source")))
             and all(reservation[k] == approval[k] for k in
                     ("deployment_root", "python_executable", "job_deadline_unix", "provider_stop_by_unix"))
             and abs((reservation["job_deadline_monotonic"] - reservation["created_monotonic"])
                     - (approval["job_deadline_unix"] - reservation["created_at_unix"])) <= .001)
    status, cleanup, exit_record = ops["status"], ops["cleanup"], ops["exit"]
    _require(cleanup["complete"] is True and cleanup["survivors"] == []
             and exit_record["clean_exit"] is True and exit_record["cleanup_complete"] is True
             and exit_record["worker_returncode"] == 0 and exit_record["watchdog_reason"] is None
             and ops["worker-result"]["complete"] is True and ops["worker-result"]["exit_code"] == 0
             and status["schema"] == STAGE + "-status-v1" and status["status"] == "complete"
             and status["cleanup_complete"] is True and status["error"] is None
             and status["exit_code"] == 0 and status["worker_returncode"] == 0
             and reservation["created_at_unix"] <= cleanup["finished_at_unix"] <= status["finished_at_unix"]
             <= manifest["exported_at_unix"] <= record["archived_at_unix"] <= approval["job_deadline_unix"]
             and exit_record["finished_at_unix"] == status["finished_at_unix"]
             and status["finished_at_unix"] <= status["accounting"]["as_of_unix"] <= approval["job_deadline_unix"]
             and status["accounting"] == launcher._accounting(approval, status["accounting"]["as_of_unix"]))
    authorization = {"run_id": STAGE, "stage_sha256": STAGE_SHA256, "approval_sha256": APPROVAL_SHA256,
                     "operation_token": record["token"],
                     **{name + "_identity": {k: ops[name]["identity"][k] for k in ("pid", "ppid", "pgid", "start_ticks")}
                        for name in ("supervisor", "watchdog")}}
    _require(start["authorization"] == authorization)
    return approval, ops


def _cell(score, context, h):
    """Compact only exact raw full-vocabulary BA cells with physical KEEP maps."""
    _require(h._identity(score) == h._identity(context) and context["order"] in h.ORDERS)
    letters = ({"incumbent": "B", "alternative": "A"} if context["order"] == "cur_first"
               else {"incumbent": "A", "alternative": "B"})
    values = h._raw({letter: score["logprob_" + letter] for letter in ("A", "B")})
    _require(score["condition"] in tuple(arm + "_ba" for arm in ("native_full", "neutral_full", "native_matched", "neutral_matched"))
             and score["label_layout"] == context["label_layout"] == "BA"
             and score["letters"] == context["letters"] == letters
             and score["current_letter"] == context["current_letter"] == letters["incumbent"]
             and score["logprob"] == values
             and type(score["logodds_keep"]) in (int, float)
             and score["logodds_keep"] == values[letters["incumbent"]] - values[letters["alternative"]])
    return {k: score[k] for k in ("problem_id", "b_id", "condition", "order", "label_layout", "letters",
                                  "logprob_A", "logprob_B", "logodds_keep")}


def _diagnostic_summary(report, inputs, checkpoint):
    """Raw drifts only for same-context gates; BA sanity has no AB equality gate."""
    groups = {}
    for field, contexts, _ in checkpoint._selected(inputs.study, inputs.plan):
        details = []
        for item, row in zip(report[field], contexts, strict=True):
            detail = {"key": checkpoint._key(row), "condition": row["condition"], "order": row["order"],
                      "n_tokens": row["n_tokens"], "prompt_sha256": row["sha256"]}
            if field in ("bridge_sanity", "swapped_sanity"):
                detail["p_switch"] = item["p_switch"]
            if field in ("bridge_sanity", "historical_bridges", "repeats"):
                detail["abs_logprob_difference"] = item["abs_logprob_difference"]
            details.append(detail)
        comparable = field in ("bridge_sanity", "historical_bridges", "repeats")
        groups[field] = {"n": len(details), "status": "passed", "rows": details,
                         "max_raw_drift": max((v for row in details for v in row.get("abs_logprob_difference", {}).values()), default=None),
                         "drift_gate": "same-context raw A/B <= 1e-5" if comparable else "not applicable"}
    return {"diagnostic_counts": dict(COUNTS), "diagnostic_groups": groups,
            "bridge_sanity_switch": [row["p_switch"] for row in groups["bridge_sanity"]["rows"]],
            "swapped_sanity_switch": [row["p_switch"] for row in groups["swapped_sanity"]["rows"]],
            "max_sanity_drift": groups["bridge_sanity"]["max_raw_drift"],
            "max_bridge_drift": groups["historical_bridges"]["max_raw_drift"],
            "max_repeat_drift": groups["repeats"]["max_raw_drift"],
            "swapped_sanity_drift_policy": "No cross-layout equality requirement; swapped-letter SWITCH >= 0.9 separately by order"}


def _numerical_regime(identities, parent_identities, report, checkpoint, helpers, h):
    _require(set(identities) == IDENTITY_PHASES and report["identity"] == identities["initial"]
             and report["identity_after_gates"] == identities["after_gates"])
    for session in (identities, *parent_identities.values()):
        _require(set(session) == IDENTITY_PHASES)
        for identity in session.values():
            checkpoint._validate_identity(identity, helpers)
            _require(checkpoint._stable_identity(identity, helpers) == checkpoint._stable_identity(session["initial"], helpers))
    regime = h._regime(identities["initial"])
    _require(all(h._regime(identity) == regime for session in parent_identities.values() for identity in session.values()))
    return {"same_numerical_regime_both_parents": True, "within_session_identity_drift_fields": [],
            "between_session_numerical_drift_fields": [], "identity_phases_per_session": sorted(IDENTITY_PHASES),
            "compared_parent_stages": sorted(parent_identities), "numerical_regime_sha256": h._digest(regime),
            "model": regime["scorer"]["model"], "revision": regime["scorer"]["revision"],
            "precision": regime["scorer"]["precision"], "scorer_version": regime["scorer"]["scorer_version"],
            "head_dtype": regime["scorer"]["head_dtype"], "head_vocabulary": "full",
            "cross_session_comparison_scope": "Hardware/runtime/model/cache bytes/numerical settings; allocator occupancy, warnings and cache location excluded"}


def _cost(operation, approval, ops, h, exported_at, archived_at):
    lines = h._read(operation / "unmount.log", UNMOUNT_SHA256).decode("ascii").splitlines()
    _require(len(lines) == 3 and lines[0] == "VOLUME_UNMOUNTED")
    unmounted = datetime.fromisoformat(lines[1].replace("Z", "+00:00"))
    timestamp = int(lines[2])
    _require(unmounted.tzinfo == timezone.utc and unmounted.timestamp() == timestamp
             and ops["status"]["finished_at_unix"] <= exported_at <= archived_at <= timestamp <= approval["provider_stop_by_unix"]
             and archived_at <= approval["job_deadline_unix"] and timestamp >= approval["accounting_as_of_unix"])
    rates = {k: Decimal(approval[k]) for k in ("gpu_usd_per_hour", "ip_usd_per_hour", "volume_usd_per_hour", "other_usd_per_hour")}
    budget, accrued = Decimal(approval["budget_usd"]), Decimal(approval["accrued_usd"])
    _require(all(v.is_finite() and v >= 0 for v in (*rates.values(), budget, accrued)))
    rate = sum(rates.values(), Decimal(0))
    estimate = lambda at: accrued + rate * Decimal(str(at - approval["accounting_as_of_unix"])) / Decimal(3600)
    estimated, projected = estimate(timestamp), estimate(approval["provider_stop_by_unix"])
    _require(estimated <= projected <= budget)
    started, finished = ops["reservation"]["created_at_unix"], ops["status"]["finished_at_unix"]
    _require(started <= finished and archived_at - started <= 4500)
    return {"estimated_usd_through_unmount": str(estimated), "budget_usd": str(budget),
            "estimated_usd_at_host_finish": str(estimate(finished)), "estimated_usd_through_archive": str(estimate(archived_at)),
            "projected_usd_through_provider_deadline": str(projected),
            "budget_headroom_usd_at_unmount": str(budget - estimated), "approved_accrued_usd": str(accrued),
            "approved_rates_usd_per_hour": {k: str(v) for k, v in rates.items()}, "all_in_usd_per_hour": str(rate),
            "accounting_as_of_unix": approval["accounting_as_of_unix"], "host_status_accounting": ops["status"]["accounting"],
            "host_job_elapsed_seconds": archived_at - started, "host_status_elapsed_seconds": finished - started,
            "whole_job_cap_seconds": 4500, "host_exported_at_unix": exported_at, "host_archived_at_unix": archived_at,
            "elapsed_launch_through_unmount_seconds": timestamp - started,
            "unmounted_utc": lines[1], "unmounted_at_unix": timestamp,
            "job_deadline_unix": approval["job_deadline_unix"], "provider_stop_by_unix": approval["provider_stop_by_unix"],
            "job_deadline_headroom_at_archive_seconds": approval["job_deadline_unix"] - archived_at,
            "provider_deadline_headroom_at_unmount_seconds": approval["provider_stop_by_unix"] - timestamp,
            "provider_state": "owner-reported detached/hibernated; provider stop timestamp and invoice unverified",
            "provider_state_source": "User report, not independently established by export, cleanup or safe unmount",
            "provider_stop_timestamp_verified": False, "provider_invoice_verified": False,
            "storage_and_ip_disposition_verified": False, "unmount_log_sha256": UNMOUNT_SHA256,
            "basis": "Approved GPU/volume/IP/other rates plus approved accrued estimate through authenticated safe-unmount time; not invoiced spend or proof billing stopped",
            "budget_is_not_spend": True, "missing_accounting_is_not_zero": True}


def _load(root, ctx):
    root, h = _support(root)
    _require(not any(name == "torch" or name.startswith("torch.") for name, value in sys.modules.items() if value is not None))
    sys.modules["torch"] = None
    os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0", HF_HUB_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    freeze = h._freeze(root, STAGE, STAGE_SHA256)
    _require(set(freeze["external_dependencies_sha256"]) == set(freeze["external_dependencies_modes"]))
    for name, digest in freeze["external_dependencies_sha256"].items():
        h._file_pin(root / h._relative(name), digest, mode=freeze["external_dependencies_modes"][name])
    source = lambda name: h._module(root / STAGE / name, freeze["files"][STAGE + "/" + name]["sha256"])
    checkpoint, diagnostics, launcher = source("checkpoint.py"), source("diagnostics.py"), source("launch.sh")
    pin = lambda name: freeze["files"][STAGE + "/" + name]["sha256"]
    panel = h._json(root / STAGE / "panel.json", pin("panel.json"))
    rows, pairs = ctx["contexts"], ctx["pairs"]
    _require(pairs == panel["pairs"])
    for row, (_, frozen) in zip(rows, h._raw_rows(root / STAGE / "contexts.jsonl", pin("contexts.jsonl")), strict=True):
        _require(row == frozen)
    checkpoint._coverage(panel, rows)
    plan = h._json(root / STAGE / "diagnostic-plan.json", pin("diagnostic-plan.json"))
    _require(plan["counts"] == COUNTS and plan["thresholds"] == diagnostics.THRESHOLDS)
    helpers = checkpoint._helpers(root, freeze)
    # The complete pinned controller CPU replay independently tokenized these
    # exact frozen contexts. Reuse its receipt rather than load a tokenizer here.
    measured_contexts = [*rows, *plan["bridge_sanity"], *plan["swapped_sanity"], *plan["historical_bridges"]]
    helpers.expected_span_counts = {checkpoint._key(row): {k: row["span_predictable_tokens"][k]
                                   for k in row["spans"] if k in ("history", "history_assistant")}
                                   for row in measured_contexts}
    inputs = SimpleNamespace(root=root, stage=root / STAGE, freeze=freeze, pin=STAGE_SHA256,
                             study=rows, plan=plan, helpers=helpers)
    binding = checkpoint._binding(inputs)
    operation = root / OPERATION
    digests, record, manifest = _archive(operation, h)
    read = lambda name: h._json(operation / "export" / name, digests[name])
    controller = h._json(operation / "controller-verify.json", CONTROLLER_SHA256)
    expected = {"action": "verify-complete", "run_id": STAGE, "binding": binding, "receipt_sha256": RECEIPT_SHA256,
                "n_study": 1008, "forward_count": 1046, "analysis": "not-performed", "paid_continuation": False}
    _require(controller["status"] == "verified-complete" and controller["scientific_complete"] is True
             and controller["stage_sha256"] == STAGE_SHA256 and controller["approval_sha256"] == APPROVAL_SHA256
             and controller["receipt"] == expected and read("ops-verify.json") == expected)
    receipt, start = read("science/receipt.json"), read("science/start.json")
    _require(receipt["sha256"] == {name: digests["science/" + name] for name in checkpoint.HASHED_FILES})
    checkpoint._validate_start(start, inputs)
    approval, ops = _operations(operation, h, launcher, read, record, manifest, start)
    report = read("science/diagnostics.json")
    checkpoint._validate_gates(report, inputs, start)
    identities = read("science/identity.json")
    parents = {}
    parent_identity_pins = {}
    historical = {h._identity(cell): cell for cell in ctx["historical_cells"]}
    _require(len(ctx["historical_cells"]) == len(historical) == 1008)
    for parent in diagnostics.SOURCES:
        parent_freeze = h._json(root / parent.run_id / "freeze.json", parent.stage_sha256)
        references = [row for row in plan["historical_bridges"] if row["condition"] in parent.arms]
        _require(len(references) == 8 and diagnostics.reference_digest(references) == parent.reference_sha256)
        for reference in references:
            previous = historical[h._identity(reference)]
            values = h._raw({letter: previous["logprob_" + letter] for letter in ("A", "B")})
            _require(previous["label_layout"] == "AB" and previous["letters"] == reference["letters"]
                     == h._letters(reference["order"])
                     and all(values[letter] == reference["reference_logprob_" + letter] for letter in ("A", "B")))
        with diagnostics._verified_return(root, parent, parent_freeze) as (bundle, _):
            with bundle.extractfile("science/identity.json") as stream:
                raw = stream.read()
            parents[parent.run_id] = h._loads(raw)
            parent_identity_pins[parent.run_id] = h._sha(raw)
    numerical = _numerical_regime(identities, parents, report, checkpoint, helpers, h)
    science = operation / "export" / "science"
    scores = h._rows(science / "scores.jsonl", digests["science/scores.jsonl"])
    checkpoint._validate_scores(scores, inputs, start, digests["science/diagnostics.json"])
    checkpoint._validate_attempts(h._rows(science / "attempts.jsonl", digests["science/attempts.jsonl"]), inputs, start, report, scores)
    helpers.previous._thermal(h._rows(science / "thermal.jsonl", digests["science/thermal.jsonl"]), receipt["thermal"], helpers)
    _require(checkpoint._finite(receipt["wall_seconds"], minimum=0))
    result = checkpoint._result(inputs, start, report, scores, receipt["thermal"], receipt["wall_seconds"])
    _require(read("science/result.json") == result and receipt == {**result, "sha256": receipt["sha256"]}
             and read("ops-run.json") == receipt)
    check = read("ops-check.json")
    _require(check["binding"] == binding and check["n_study"] == 1008 and check["n_diagnostics"] == 38
             and check["diagnostic_keys"] == {field: [checkpoint._key(row) for row in contexts]
                                              for field, contexts, _ in checkpoint._selected(rows, plan)})
    cells = [_cell(score, row, h) for score, row in zip(scores, rows, strict=True)]
    qa = {**_diagnostic_summary(report, inputs, checkpoint), **numerical,
          "n_swapped_cells": len(cells), "complete_forward_count": 1046, "attempt_ledger_events": 2092,
          "controller_status": "verified-complete", "cleanup_complete": True, "cleanup_survivors": [],
          "transport_archive_matches_independent_pin": True, "extracted_files_match_archive": True,
          "offline_replay": "Authenticated complete frozen controller CPU receipt on identical archive/extraction; frozen raw row/gate/attempt/identity/thermal primitives replayed without tokenizer or model",
          "candidate_execution_performed": False}
    provenance = {"stage_sha256": STAGE_SHA256, "scoring_return_sha256": RETURN_SHA256,
                  "archive_record_sha256": ARCHIVE_RECORD_SHA256, "controller_verify_sha256": CONTROLLER_SHA256,
                  "science_receipt_sha256": RECEIPT_SHA256, "approval_sha256": APPROVAL_SHA256,
                  "prior_intake_sha256": PRIOR_INTAKE_SHA256, "unmount_log_sha256": UNMOUNT_SHA256,
                  "input_sha256": binding["input_sha256"], "source_parents": binding["source_parents"],
                  "returned_files_sha256": digests, "parent_identity_sha256": parent_identity_pins,
                  "frozen_row_verifier_sha256": pin("checkpoint.py"),
                  "attempt_id": start["attempt_id"], "operation_token_sha256": h._sha(record["token"]),
                  "host_binding": {"hostname": approval["hostname"], "boot_id_sha256": h._sha(approval["host_boot_id"]),
                                   "machine_id_sha256": approval["host_machine_id_sha256"], "approval_bound": True,
                                   "mount": {k: approval[k] for k in ("volume_mount", "volume_source", "volume_fstype")}},
                  "scoring_runtime": {k: receipt[k] for k in ("status", "n_study", "metrics", "thermal", "wall_seconds", "policy")},
                  "independent_replication": False}
    return {"swapped_cells": cells, "qa": qa, "provenance": provenance,
            "cost": _cost(operation, approval, ops, h, manifest["exported_at_unix"], record["archived_at_unix"])}


def load(root: Path, ctx: dict) -> dict:
    """Return 1008 authenticated BA cells and compact JSON-safe QA/accounting."""
    try:
        return _load(root, ctx)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, InvalidOperation, tarfile.TarError) as error:
        raise Refusal("Letter-counterbalance return authentication refused") from error
