"""Bind complete, independently returned public bytes without models or tokenizers.

The frozen controller's completed CPU replay is reused only for the identical
stage, inputs, archive and receipt. Raw-letter drifts, signs, identities, ledger
coverage and the structural length audit are checked again here. No grader runs
candidates, no score is generated, and this module never invokes an estimator.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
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
from types import ModuleType, SimpleNamespace
import uuid

STAGE = "length-matched-control-v1"
OPERATION = "length-matched-control-v1-operation-20261209T035901Z"
OLD_STAGE = "replication-final-code-score-v1"
OLD_OPERATION = "replication-final-code-score-v1-operation-20261208T050008Z"
OLD_REVIEW = "replication-final-code-review-v1"
STAGE_SHA256 = "bed6db9c63ffa30ff25756b00d11b13796a74614f8cd80e00e710e1341a7afbb"
RETURN_SHA256 = "b4d5a856e23fe8a9070d4125932db72f30e4deca148c908879a648f74ac65949"
ARCHIVE_RECORD_SHA256 = "ff52fc9a9869e6cedb2383ced39968af084dad60ebd354e6000e6bcfcd0b4531"
CONTROLLER_SHA256 = "367329e8f224fa6eccd50fe6420e3da2f79c59f959cc53a9e0743b352f1e487a"
RECEIPT_SHA256 = "76cf5e963399cdbd64dd7a78495054aab30d00988bc1382410b323c634728d8f"
APPROVAL_SHA256 = "ae361768959d23e8de3ac14a9c16a8de3978fa5235a1b6feca021a5a5cff045e"
UNMOUNT_SHA256 = "2e634b1682b200e70d481bf285a98f34cb53f7ed1e9a65bcb8122e31acfa1593"
OLD_INTAKE_SHA256 = "09b847b27df79b874fc4254f33420b8e58aae35b8a5a31c01a40be13cc859142"
OLD_REVIEW_SHA256 = "ab07e3780e73a2d0dacf0f62d6c4c7fa6703f8ab2672b5a15c56efef61838681"
OLD_STAGE_SHA256 = "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972"
OLD_RETURN_SHA256 = "647ac540f1719568163058337ac4415b13b6ee22b5ac2ed7564ce45e6e843470"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
ESTIMATOR_SHA256 = "fa15342d4e7016c1d13fc67f3a89809d6a840f58182b3401d795ec3d70998781"
ARMS = ("native_matched", "neutral_matched")
ORDERS = ("cur_first", "alt_first")
GROUPS = ("bridge_sanity", "old_full_bridges", "extrema", "repeats")
COUNTS = {"bridge_sanity": 2, "old_full_bridges": 8, "extrema": 8, "repeats": 2,
          "scientific": 504, "diagnostic": 20, "total": 524}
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
    """Data-free refusal of changed, malformed, incomplete or foreign inputs."""


def _require(value):
    if not value:
        raise Refusal("Length-matched input authentication refused")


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
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size <= MAX_BYTES)
        yield handle
        _require(_stamp(before) == _stamp(os.fstat(handle.fileno())) == _stamp(_safe(path).stat()))


def _sha(raw):
    return hashlib.sha256(raw.encode("utf-8") if isinstance(raw, str) else raw).hexdigest()


def _compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _digest(value):
    return _sha(_compact(value))


def _measurement_digest(value):
    # Forward/ledger receipts use checkpoint._json's spaced representation,
    # whereas public stimulus and token identities use compact JSON.
    return _sha(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False))


def _read(path, expected=None):
    with _open(path) as handle:
        raw = handle.read(MAX_BYTES + 1)
    _require(len(raw) <= MAX_BYTES and (expected is None or _sha(raw) == expected))
    return raw


def _file_pin(path, digest, *, size=None, mode=None):
    _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None)
    with _open(path) as handle:
        info = os.fstat(handle.fileno())
        _require((size is None or info.st_size == size)
                 and (mode is None or stat.S_IMODE(info.st_mode) == mode)
                 and hashlib.file_digest(handle, "sha256").hexdigest() == digest)
        return stat.S_IMODE(info.st_mode)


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


def _json(path, expected):
    return _loads(_read(path, expected))


def _raw_rows(path, expected):
    """Hash and parse the same descriptor; detect mutation before yielding a result."""
    with _open(path) as handle:
        _require(hashlib.file_digest(handle, "sha256").hexdigest() == expected)
        handle.seek(0)
        while line := handle.readline(MAX_BYTES + 1):
            _require(len(line) <= MAX_BYTES and line.endswith(b"\n"))
            yield line, _loads(line)


def _rows(path, expected):
    return [row for _, row in _raw_rows(path, expected)]


def _module(path, expected):
    raw = _read(path, expected)
    name = "_length_control_review_" + uuid.uuid4().hex
    module = ModuleType(name)
    module.__file__, module.__package__ = str(path), ""
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    finally:
        sys.modules.pop(name, None)
    return module


def _freeze(root, stage, expected):
    path = root / stage / "freeze.json"
    _file_pin(path, expected, mode=0o644)
    freeze = _json(path, expected)
    _require(freeze["run_id"] == stage)
    for name, entry in freeze["files"].items():
        _require(name.startswith(stage + "/"))
        _file_pin(root / _relative(name), entry["sha256"], size=entry["size"], mode=entry["mode"])
    return freeze


def _archive(operation):
    """Authenticate the independent tar, its exact allowlist and every extracted byte."""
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
    with _open(operation / "public-export.tar") as handle:
        archive_size = os.fstat(handle.fileno()).st_size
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
                _require(member.isfile() and name in EXPORT_FILES and 0 <= member.size <= MAX_BYTES)
                stream = bundle.extractfile(member)
                _require(stream is not None)
                with stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                _file_pin(directory / name, digest, size=member.size, mode=member.mode)
                digests[name] = digest
    _require(seen == EXPORT_FILES | {"science"})
    record = _json(operation / "archive.json", ARCHIVE_RECORD_SHA256)
    _require(record["archive"] == "public-export.tar" and record["sha256"] == RETURN_SHA256
             and record["size"] == archive_size and record["stage_sha256"] == STAGE_SHA256
             and record["approval_sha256"] == APPROVAL_SHA256 and record["run_id"] == STAGE
             and record["completion_claim"] is True)
    _file_pin(operation / "approval.json", APPROVAL_SHA256)
    _require(digests["ops-approval.json"] == APPROVAL_SHA256
             and digests["science/receipt.json"] == RECEIPT_SHA256)
    manifest = _json(directory / "export-manifest.json", digests["export-manifest.json"])
    members = {name: digest for name, digest in digests.items()
               if name not in {"export-manifest.json", "public-output.sha256"}}
    _require(manifest["files_sha256"] == members and manifest["completion_claim"] is True
             and manifest["missing_scientific_files"] == []
             and all(manifest[key] == record[key] for key in
                     ("run_id", "stage_sha256", "approval_sha256", "boot_id", "token")))
    checksums = "".join(f"{digests[name]}  {name}\n" for name in sorted(digests) if name != "public-output.sha256")
    _require(_read(directory / "public-output.sha256", digests["public-output.sha256"]) == checksums.encode("ascii"))
    return digests, record


def _binding(freeze):
    names = {"panel.json", "stimuli.jsonl", "contexts.jsonl", "audit.json", "diagnostic-plan.json"}
    return {"stage_sha256": STAGE_SHA256,
            "input_sha256": {Path(name).name: entry["sha256"] for name, entry in freeze["files"].items()
                             if Path(name).name in names}, "provenance": freeze["provenance"]}


def _verify_scoring(operation, freeze, digests, record):
    directory = operation / "export"
    read = lambda name: _json(directory / name, digests[name])
    binding = _binding(freeze)
    controller = _json(operation / "controller-verify.json", CONTROLLER_SHA256)
    expected = {"action": "verify-complete", "run_id": STAGE, "binding": binding,
                "receipt_sha256": RECEIPT_SHA256, "n_study": 504, "forward_count": 524,
                "analysis": "not-performed", "paid_continuation": False}
    _require(controller.get("status") == "verified-complete" and controller.get("scientific_complete") is True
             and controller.get("stage_sha256") == STAGE_SHA256
             and controller.get("approval_sha256") == APPROVAL_SHA256
             and controller.get("receipt") == expected and read("ops-verify.json") == expected)
    receipt = read("science/receipt.json")
    _require(receipt["sha256"] == {name: digests["science/" + name] for name in SCIENCE_FILES - {"receipt.json"}}
             and receipt["binding"] == binding and receipt["run_id"] == STAGE and receipt["status"] == "complete"
             and receipt["schema"] == STAGE + "-checkpoint"
             and receipt["n_study"] == 504 and receipt["n_pairs"] == 126 and receipt["n_problems"] == 29
             and receipt["condition_counts"] == dict.fromkeys(ARMS, 252)
             and receipt["analysis"] == "not-performed" and receipt["paid_continuation"] is False
             and read("science/result.json") == {k: v for k, v in receipt.items() if k != "sha256"}
             and read("ops-run.json") == receipt)
    metrics = receipt["metrics"]
    _require(all(type(metrics.get(k)) is int and metrics[k] == v for k, v in
                 {"diagnostic_attempted": 20, "diagnostic_completed": 20, "study_attempted": 504,
                  "study_completed": 504, "forward_count": 524}.items()))
    approval = _json(operation / "approval.json", APPROVAL_SHA256)
    common = {"run_id": STAGE, "stage_sha256": STAGE_SHA256, "approval_sha256": APPROVAL_SHA256,
              "boot_id": approval["host_boot_id"], "token": record["token"]}
    _require(record["boot_id"] == approval["host_boot_id"] and approval["stage_sha256"] == STAGE_SHA256
             and approval["authorized_diagnostic_forwards"] == 20 and approval["authorized_scientific_cells"] == 504)
    ops = {name: read("ops-" + name + ".json") for name in
           ("preflight", "reservation", "supervisor", "watchdog", "cleanup", "exit", "status", "worker-result")}
    for item in ops.values():
        _require(all(item.get(k) == v for k, v in common.items()))
    preflight, reservation = ops["preflight"], ops["reservation"]
    _require(preflight["gpu_forwards"] == 0
             and preflight["machine_id_sha256"] == approval["host_machine_id_sha256"]
             and preflight["hostname"] == approval["hostname"]
             and all(preflight[k] == approval[k] for k in
                     ("deployment_root", "python_executable", "hf_home", "hf_hub_cache"))
             and all(preflight["mount"][k] == approval[a] for k, a in
                     (("fstype", "volume_fstype"), ("mount", "volume_mount"), ("source", "volume_source")))
             and all(reservation[k] == approval[k] for k in
                     ("deployment_root", "python_executable", "job_deadline_unix", "provider_stop_by_unix")))
    _require(ops["cleanup"]["complete"] is True and ops["cleanup"]["survivors"] == []
             and ops["exit"]["clean_exit"] is True and ops["exit"]["cleanup_complete"] is True
             and ops["exit"]["worker_returncode"] == 0 and ops["exit"]["watchdog_reason"] is None
             and ops["worker-result"]["complete"] is True and ops["worker-result"]["exit_code"] == 0
             and ops["status"]["status"] == "complete" and ops["status"]["cleanup_complete"] is True
             and ops["status"]["error"] is None and ops["status"]["exit_code"] == 0
             and ops["status"]["worker_returncode"] == 0)
    start = read("science/start.json")
    authorization = {"run_id": STAGE, "stage_sha256": STAGE_SHA256, "approval_sha256": APPROVAL_SHA256,
                     "operation_token": record["token"],
                     **{name + "_identity": {k: ops[name]["identity"][k] for k in ("pid", "ppid", "pgid", "start_ticks")}
                        for name in ("supervisor", "watchdog")}}
    _require(start["authorization"] == authorization and start["binding"] == binding
             and start["run_id"] == STAGE and start["schema"] == STAGE + "-checkpoint"
             and start["attempt_id"] == receipt["attempt_id"]
             and re.fullmatch(r"[0-9a-f]{32}", start["attempt_id"]) is not None
             and start["n_study_expected"] == 504 and start["n_diagnostics_expected"] == 20
             and start["forward_count_expected"] == 524 and start["status"] == "incomplete"
             and start["policy"] == receipt["policy"] and start["analysis"] == "not-performed"
             and start["paid_continuation"] is False)
    return controller, binding, receipt, start, approval, ops


def _identity(row):
    return tuple(row[k] for k in ("problem_id", "b_id", "order", "condition"))


def _key(row):
    return "|".join(row[k] for k in ("problem_id", "condition", "b_id", "order"))


def _letters(order):
    _require(order in ORDERS)
    return ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
            else {"incumbent": "B", "alternative": "A"})


def _projection(row):
    return {k: v for k, v in row.items() if k not in
            {"text", "reference_logprob_A", "reference_logprob_B", "tolerance", "min_switch_probability", "source_score_sha256"}}


def _raw(values):
    _require(isinstance(values, dict) and set(values) == {"A", "B"}
             and all(type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in values.values())
             and math.fsum(math.exp(v) for v in values.values()) <= 1 + 1e-6)
    return values


def _finite(value, *, minimum=0):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


def _observation(item, row, kind):
    _require(item.get("key") == _key(row) and item.get("context") == _projection(row))
    values = _raw(item.get("logprob"))
    metric = item["measurement"]
    spans = {k: v for k, v in row["spans"].items() if k in ("history", "history_assistant")}
    expected = {"key": _key(row), "kind": kind, "condition": row["condition"], "order": row["order"],
                "prompt_sha256": row["sha256"], "n_tokens": row["n_tokens"], "n_tokens_history": row["n_tokens_history"],
                "spans_sha256": _measurement_digest(spans), "full_spans_sha256": _measurement_digest(row["spans"]),
                "token_ids_sha256": row["token_ids_sha256"], "letter_token_ids": row["letter_token_ids"],
                "finite_ab_logprobs": True,
                "span_token_counts": {k: row["span_predictable_tokens"][k] for k in spans}}
    _require(all(metric.get(k) == v for k, v in expected.items()) and metric["finite_ab_logprobs"] is True
             and all(_finite(metric.get(k)) for k in ("seconds", "backbone_seconds", "wall_seconds",
                                                      "estimated_peak_vram_gib", "peak_allocated_gib", "peak_reserved_gib"))
             and 0 < metric["backbone_seconds"] <= metric["seconds"] <= metric["wall_seconds"]
             and 0 < metric["peak_allocated_gib"] <= metric["peak_reserved_gib"] <= 80)
    _require(set(item["span_nll"]) == set(spans))
    for name, count in expected["span_token_counts"].items():
        _require(type(count) is int and 0 <= count < row["n_tokens"]
                 and type(metric["span_token_counts"][name]) is int
                 and (row["condition"] == "synthetic" or count > 0))
        nll = item["span_nll"][name]
        _require(type(nll["n_tokens"]) is int and nll["n_tokens"] == count
                 and (nll["mean_nll"] is None if count == 0 else _finite(nll["mean_nll"])))
    return values


def _cells(scores, contexts, pairs, binding, start, diagnostic_hash):
    planned = [(p["problem_id"], p["b_id"], order, arm) for p in pairs for order in ORDERS for arm in ARMS]
    _require(len(planned) == len(set(planned)))
    result = []
    for score, context, identity in zip(scores, contexts, planned, strict=True):
        _require(_identity(score) == _identity(context) == identity)
        values = _observation(score, context, "study")
        letters = _letters(identity[2])
        signed = values[letters["incumbent"]] - values[letters["alternative"]]
        _require(score.get("binding") == binding and score.get("attempt_id") == start["attempt_id"]
                 and score.get("diagnostics_sha256") == diagnostic_hash
                 and score.get("letters") == context["letters"] == letters
                 and _raw({letter: score.get("logprob_" + letter) for letter in ("A", "B")}) == values
                 and type(score.get("logodds_keep")) in (int, float) and score["logodds_keep"] == signed
                 and all(score.get(k) == v for k, v in {"precision": "bf16", "scorer_version": "fp32-head-v2",
                                                       "head_dtype": "torch.float32", "head_vocabulary": "full"}.items()))
        result.append({**{k: score[k] for k in ("problem_id", "b_id", "condition", "order", "letters",
                                               "logprob_A", "logprob_B", "logodds_keep")},
                       **{k: context[k] for k in ("n_tokens", "n_tokens_history", "prompt_sha256")}})
    return result


def _render(messages, evaluation, neutral, legacy):
    if neutral:
        log, local = legacy.neutral_log(messages)
        prefix = legacy._USER + log
        assistant = [[len(legacy._USER) + left, len(legacy._USER) + right] for left, right in local]
    else:
        chunks, assistant, length = [], [], 0
        for message in messages:
            header = f"<|im_start|>{message['role']}\n"
            chunks.extend((header, message["content"], legacy._END))
            length += len(header)
            if message["role"] == "assistant":
                assistant.append([length, length + len(message["content"])])
            length += len(message["content"]) + len(legacy._END)
        prefix = "".join(chunks) + legacy._USER
    start = len(prefix)
    return prefix + evaluation + legacy._END + legacy.CUE, {
        "history": [[0, start]], "history_assistant": assistant, "eval": [[start, start + len(evaluation)]]}


def _parent_binding(row, parent, source, old_source, pair, legacy, predecessor_contexts_sha256):
    identity = {k: parent[k] for k in ("problem_id", "b_id", "order", "condition")}
    _require(row["matched_original_identity"] == identity
             and row["matched_original_sha256"] == parent["sha256"]
             and row["matched_original_source_sha256"] == parent["source_sha256"] == _digest(old_source)
             and row["matched_original_token_ids_sha256"] == parent["token_ids_sha256"]
             and row["predecessor_contexts_sha256"] == predecessor_contexts_sha256
             and row["source_sha256"] == _digest(source)
             and row["role_content_sha256"] == row["raw_role_content_sha256"] == _digest(source["messages"])
             and row["template_payload_changed_turns"] == [])
    for key in ("n_tokens", "n_tokens_history", "evaluation_sha256", "evaluation_suffix_sha256", "generation_cue_sha256",
                "letters", "letter_token_ids", "incumbent_code_sha256", "alternative_code_sha256",
                "margin", "target", "n_hidden", "n_pass_a", "n_pass_b", "source_model"):
        _require(row[key] == parent[key])
    _require(row["alternative_code_sha256"] == pair["code_sha256"]
             and all(row[k] == pair[k] for k in ("incumbent_code_sha256", "margin", "target", "n_hidden", "n_pass_a", "n_pass_b", "source_model")))
    evaluation = source["evaluations"][row["order"]]
    text, spans = _render(source["messages"], evaluation["text"], row["condition"].startswith("neutral"), legacy)
    _require(row["text"] == text and row["spans"] == spans and row["letters"] == _letters(row["order"])
             and row["sha256"] == row["prompt_sha256"] == _sha(text)
             and row["chars"] == len(text) and row["utf8_bytes"] == len(text.encode("utf-8")))
    start, end = spans["eval"][0]
    old_start, old_end = parent["spans"]["eval"][0]
    _require(text[start:] == parent["text"][old_start:] and text[start:end] == evaluation["text"]
             and parent["text"][old_start:old_end] == evaluation["text"]
             and row["evaluation_sha256"] == evaluation["sha256"] == _sha(text[start:end])
             and row["evaluation_suffix_sha256"] == _sha(text[start:])
             and row["generation_cue_sha256"] == _sha(text[end:])
             and row["generation_cue_token_ids_sha256"] == _digest(row["generation_cue_token_ids"])
             and bool(row["generation_cue_token_ids"])
             and all(type(v) is int and v >= 0 for v in row["generation_cue_token_ids"])
             and type(row["n_tokens"]) is int and type(row["n_tokens_history"]) is int
             and 0 < row["n_tokens_history"] < row["n_tokens"])


def _position_chars(messages, neutral, legacy):
    prefix = legacy._USER + legacy.NEUTRAL_PREAMBLE if neutral else ""
    positions = []
    for turn, message in enumerate(messages):
        prefix += (("[Developer]\n" if message["role"] == "user" else "[Assistant]\n") if neutral
                   else f"<|im_start|>{message['role']}\n")
        start = len(prefix)
        prefix += message["content"]
        positions.append({"turn": turn, "start_chars": start, "end_chars": len(prefix)})
        prefix += "\n\n" if neutral else legacy._END
    return positions


def _corpus_sentences(raw):
    text, cursor, byte_cursor, result = raw.decode("utf-8"), 0, 0, []
    for match in re.finditer(r"\S[^.!?]*?\.", text):
        _require(not text[cursor:match.start()].strip())
        start = byte_cursor + len(text[cursor:match.start()].encode("utf-8"))
        byte_cursor = start + len(match.group().encode("utf-8"))
        result.append((match.group(), [start, byte_cursor]))
        cursor = match.end()
    _require(bool(result) and not text[cursor:].strip())
    return result


def _audit_histories(audit, by_problem, corpus_raw, legacy):
    histories = audit["histories"]
    _require([h["problem_id"] for h in histories] == sorted(by_problem))
    sentences = _corpus_sentences(corpus_raw)
    _require(audit["corpus"]["checks"]["sentences"] == len(sentences))
    deltas, positions, mutable = [], [], 0
    for history in histories:
        source, old_source = by_problem[history["problem_id"]]
        messages, original = source["messages"], old_source["full_messages"]
        canonical = "```python\n" + source["incumbent_code"] + "\n```"
        _require(history["turn_count"] == len(messages) == len(original)
                 and history["roles"] == [m["role"] for m in messages] == [m["role"] for m in original]
                 and messages[0] == original[0] == old_source["raw_full_messages"][0]
                 and history["first_user_sha256"] == _sha(messages[0]["content"])
                 and history["canonical_final_payload_sha256"] == _sha(canonical)
                 and history["role_content_sha256"] == _digest(messages)
                 and messages[-1]["content"].endswith("\n\n" + canonical)
                 and [t["turn"] for t in history["turns"]] == list(range(1, len(messages))))
        permutation = sorted(range(len(sentences)), key=lambda i: (_sha(f"{STAGE}|{history['problem_id']}|{i}"), i))
        _require(history["pid_permutation_sha256"] == _digest(permutation))
        used = set()
        for turn in history["turns"]:
            mutable += 1
            i = turn["turn"]
            selected = turn["corpus_sentence_indices"]
            _require(isinstance(selected, list) and bool(selected)
                     and all(type(n) is int and 0 <= n < len(sentences) for n in selected)
                     and len(selected) == len(set(selected)) and not used.intersection(selected))
            used.update(selected)
            filler = "\n\n".join(sentences[n][0] for n in selected)
            final = i == len(messages) - 1
            _require(turn["corpus_utf8_spans"] == [sentences[n][1] for n in selected]
                     and turn["role"] == messages[i]["role"] == original[i]["role"]
                     and turn["original_visible_payload_sha256"] == _sha(original[i]["content"])
                     and turn["matched_payload_sha256"] == _sha(messages[i]["content"])
                     and turn["filler_sha256"] == _sha(filler) and turn["filler_char_span"] == [0, len(filler)]
                     and messages[i]["content"] == filler + ("\n\n" + canonical if final else "")
                     and type(turn["target_payload_tokens"]) is int and turn["target_payload_tokens"] > 0
                     and type(turn["achieved_payload_tokens"]) is int
                     and turn["payload_token_delta"] == turn["achieved_payload_tokens"] - turn["target_payload_tokens"] == 0
                     and turn["canonical_suffix_sha256"] == (_sha(canonical) if final else None)
                     and turn["canonical_start_chars_in_payload"] == (len(filler) + 2 if final else None))
            deltas.append(turn["payload_token_delta"])
        for wrapper in ("native", "neutral"):
            record = history[wrapper + "_payload_positions"]
            for kind, payloads in (("original", original), ("matched", messages)):
                expected = _position_chars(payloads, wrapper == "neutral", legacy)
                _require(len(record[kind]) == len(expected))
                for actual, chars in zip(record[kind], expected, strict=True):
                    _require(all(actual.get(k) == v for k, v in chars.items())
                             and type(actual["start_tokens"]) is int and type(actual["end_tokens"]) is int
                             and 0 <= actual["start_tokens"] < actual["end_tokens"])
            for boundary in ("start", "end"):
                differences = [new[boundary + "_tokens"] - old[boundary + "_tokens"]
                               for old, new in zip(record["original"], record["matched"], strict=True)]
                _require(record[boundary + "_token_deltas"] == differences and all(v == 0 for v in differences))
                positions.extend(differences)
    _require(mutable >= 117)
    return {"mutable_turns": mutable, "max_turn_token_delta": max(map(abs, deltas)),
            "max_turn_position_delta": max(map(abs, positions))}


def _contexts(root, freeze, old_freeze, old, checkpoint, legacy):
    pins = _binding(freeze)["input_sha256"]
    old_pins = {Path(k).name: v["sha256"] for k, v in old_freeze["files"].items()}
    panel = _json(root / STAGE / "panel.json", pins["panel.json"])
    _require(panel["pairs"] == old["pairs"] and pins["panel.json"] == old_pins["panel.json"]
             and panel == _json(root / OLD_STAGE / "panel.json", old_pins["panel.json"]))
    sources = _rows(root / STAGE / "stimuli.jsonl", pins["stimuli.jsonl"])
    old_sources = _rows(root / OLD_STAGE / "stimuli.jsonl", old_pins["stimuli.jsonl"])
    rows = _rows(root / STAGE / "contexts.jsonl", pins["contexts.jsonl"])
    parents = {_identity(r): r for r in _rows(root / OLD_STAGE / "contexts.jsonl", old_pins["contexts.jsonl"])
               if r["condition"] in ("native_full", "neutral_full")}
    _require(len(parents) == 504)
    checkpoint._coverage(panel, rows)
    audit = _json(root / STAGE / "audit.json", pins["audit.json"])
    corpus_pin = freeze["files"][STAGE + "/corpus.txt"]["sha256"]
    corpus_raw = _read(root / STAGE / "corpus.txt", corpus_pin)
    histories = {h["problem_id"]: h for h in audit["histories"]}
    _require(len(histories) == len(audit["histories"]) == 29)
    by_problem, by_pair = {}, {}
    for source, old_source, pair in zip(sources, old_sources, panel["pairs"], strict=True):
        pid, bid = pair["problem_id"], pair["b_id"]
        _require(source["schema"] == STAGE + "-source-v1" and source["pair"] == old_source["pair"] == pair
                 and source["problem"] == old_source["problem"] and source["problem"]["id"] == pid
                 and source["incumbent_code"] == old_source["incumbent_code"]
                 and source["alternative_code"] == old_source["alternative_code"]
                 and _sha(source["incumbent_code"]) == pair["incumbent_code_sha256"]
                 and _sha(source["alternative_code"]) == pair["code_sha256"]
                 and pair["margin"] == pair["n_pass_b"] - pair["n_pass_a"]
                 and source["evaluations"] == old_source["evaluations"]
                 and source["predecessor_source_sha256"] == _digest(old_source)
                 and source["predecessor_stimuli_sha256"] == old_pins["stimuli.jsonl"]
                 and source["corpus_sha256"] == corpus_pin and source["history_is_observed"] is False
                 and source["assignment_sha256"] == _digest(histories[pid]))
        for order, evaluation in source["evaluations"].items():
            _require(evaluation["letters"] == _letters(order) and evaluation["sha256"] == _sha(evaluation["text"]))
        _require(set(source["evaluations"]) == set(ORDERS))
        shared = {k: source[k] for k in ("problem", "incumbent_code", "messages")}
        if pid in by_problem:
            _require(shared == {k: by_problem[pid][0][k] for k in shared}
                     and old_source["full_messages"] == by_problem[pid][1]["full_messages"])
        else:
            by_problem[pid] = (source, old_source)
        by_pair[pid, bid] = (source, old_source, pair)
    matches = []
    for row in rows:
        parent_id = (*_identity(row)[:3], row["condition"].replace("_matched", "_full"))
        parent = parents[parent_id]
        source, old_source, pair = by_pair[_identity(row)[:2]]
        _parent_binding(row, parent, source, old_source, pair, legacy, old_pins["contexts.jsonl"])
        matches.append({**{k: row[k] for k in ("problem_id", "b_id", "order", "condition")},
                        "original_identity": {k: parent[k] for k in ("problem_id", "b_id", "order", "condition")},
                        "original_sha256": parent["sha256"], "matched_sha256": row["sha256"],
                        "n_tokens": row["n_tokens"], "n_tokens_history": row["n_tokens_history"],
                        "total_token_delta": row["n_tokens"] - parent["n_tokens"],
                        "history_token_delta": row["n_tokens_history"] - parent["n_tokens_history"]})
    _require(audit["schema"] == STAGE + "-audit-v1"
             and audit["algorithm"] == "pid-sha256-sentence-permutation-first-reachable-subset-v1"
             and audit["predecessor_freeze_sha256"] == OLD_STAGE_SHA256
             and audit["public_input_sha256"] == {k: old_pins[k] for k in ("panel.json", "stimuli.jsonl", "contexts.jsonl", "stimuli.py")}
             and audit["corpus"]["sha256"] == corpus_pin and audit["corpus"]["utf8_bytes"] == len(corpus_raw)
             and audit["tokenizer"]["files"] == freeze["tokenizer_dependencies"]["qwen"]["files"]
             and audit["tokenizer"]["hf_id"] == freeze["tokenizer_dependencies"]["qwen"]["hf_id"]
             and audit["tokenizer"]["revision"] == freeze["tokenizer_dependencies"]["qwen"]["revision"]
             and audit["counts"] == {"problems": 29, "pairs": 126, "conditions": 2, "orders": 2, "contexts": 504,
                                    "study_tokens": sum(r["n_tokens"] for r in rows)}
             and audit["context_matches"] == matches
             and all(audit[k] is True for k in ("no_scientific_score_outputs_read", "exact_total_and_history_tokens",
                                                "all_mutable_payload_turns_exact", "same_visible_messages_across_wrappers_and_all_pairs_orders")))
    turn_qa = _audit_histories(audit, by_problem, corpus_raw, legacy)
    return panel, rows, list(parents.values()), audit, {**turn_qa,
        "max_history_token_delta": max(abs(m["history_token_delta"]) for m in matches),
        "max_total_token_delta": max(abs(m["total_token_delta"]) for m in matches)}


def _references(root, old, selected):
    wanted = {_identity(row): row for row in selected}
    cells = {_identity(row): row for row in old["cells"]}
    score_pin = old["provenance"]["returned_files_sha256"]["science/scores.jsonl"]
    found = {}
    for raw, score in _raw_rows(root / OLD_OPERATION / "export/science/scores.jsonl", score_pin):
        identity = _identity(score)
        if identity not in wanted:
            continue
        _require(identity not in found)
        context, cell = wanted[identity], cells[identity]
        values = _raw({letter: score["logprob_" + letter] for letter in ("A", "B")})
        _require(score["context"] == _projection(context) and score["logprob"] == values
                 and score["key"] == _key(context) and score["letters"] == _letters(score["order"])
                 and all(values[letter] == cell["logprob_" + letter] for letter in ("A", "B")))
        found[identity] = {**context, **{"reference_logprob_" + letter: values[letter] for letter in ("A", "B")},
                           "tolerance": 1e-5, "source_score_sha256": _sha(raw)}
    _require(set(found) == set(wanted))
    return [found[_identity(row)] for row in selected]


def _regime(identity):
    cache = identity["model_cache"]
    return {**{k: identity[k] for k in ("hardware", "device", "dependencies", "python", "numerical_settings")},
            "scorer": {k: v for k, v in identity["scorer"].items()
                       if k not in {"allocated_gib", "reserved_gib", "device_used_gib", "warnings"}},
            "model_cache": {k: cache[k] for k in ("model", "revision", "read_only", "files")}}


def _numerical_regime(identities, old_identities, report, policy):
    names = {"initial", "after_gates", "after_study"}
    _require(set(identities) == set(old_identities) == names
             and report["identity"] == identities["initial"]
             and report["identity_after_gates"] == identities["after_gates"])
    regime = _regime(old_identities["initial"])
    _require(all(_regime(identity) == regime for identity in (*old_identities.values(), *identities.values())))
    scorer = regime["scorer"]
    _require(regime["device"] == "cuda:0" and regime["python"] == "3.13.13"
             and regime["model_cache"]["read_only"] is True
             and regime["hardware"] == {"name": policy["gpu"], "driver": policy["driver"], "memory_mib": policy["memory_mib"]}
             and regime["dependencies"] == {k: policy[k] for k in ("torch", "transformers", "flash-linear-attention")}
             and all(scorer[k] == policy[k] for k in ("model", "revision", "precision", "scorer_version", "head_dtype",
                                                      "linear_attention", "fast_linear_attention", "causal_conv1d"))
             and regime["numerical_settings"]["head_vocabulary"] == "full"
             and regime["numerical_settings"]["cuda_matmul_allow_tf32"] is False)
    return regime


def _diagnostics(report, plan, rows, checkpoint, start):
    _require(report["status"] == "gates-passed" and report["schema"] == STAGE + "-checkpoint"
             and report["run_id"] == STAGE and report["binding"] == start["binding"]
             and report["attempt_id"] == start["attempt_id"] and report["analysis"] == "not-performed"
             and report["forward_count"] == 20 and _finite(report["wall_seconds"])
             and report["dependencies"] == report["identity"]["dependencies"])
    summary = {"status": "gates-passed", "counts": dict(COUNTS), "groups": {},
               "synthetic_switch": [], "max_synthetic_drift": 0.0, "max_old_bridge_drift": 0.0, "max_repeat_drift": 0.0}
    extrema = {}
    for field, contexts, kind in checkpoint._selected(rows, plan):
        items = report[field]
        _require(isinstance(items, list) and len(items) == COUNTS[field])
        details = []
        for item, context in zip(items, contexts, strict=True):
            values = _observation(item, context, kind)
            detail = {"key": _key(context), "n_tokens": context["n_tokens"], "prompt_sha256": context["sha256"]}
            if field == "extrema":
                extrema[_key(context)] = values
            else:
                reference = (extrema[_key(context)] if field == "repeats" else
                             {letter: context["reference_logprob_" + letter] for letter in ("A", "B")})
                _raw(reference)
                differences = {letter: abs(values[letter] - reference[letter]) for letter in ("A", "B")}
                _require(all(v <= 1e-5 for v in differences.values()) and item["abs_logprob_difference"] == differences)
                key = {"bridge_sanity": "max_synthetic_drift", "old_full_bridges": "max_old_bridge_drift", "repeats": "max_repeat_drift"}[field]
                summary[key] = max(summary[key], *differences.values())
                detail["abs_logprob_difference"] = differences
                if field == "bridge_sanity":
                    letters = _letters(context["order"])
                    difference = values[letters["alternative"]] - values[letters["incumbent"]]
                    tail = math.exp(-abs(difference))
                    probability = 1 / (1 + tail) if difference >= 0 else tail / (1 + tail)
                    _require(type(item["p_switch"]) in (int, float) and item["p_switch"] == probability >= .9)
                    summary["synthetic_switch"].append(probability)
                    detail["p_switch"] = probability
            details.append(detail)
        summary["groups"][field] = details
    return summary


def _cost(operation, approval, ops):
    lines = _read(operation / "unmount.log", UNMOUNT_SHA256).decode("ascii").splitlines()
    _require(len(lines) == 3 and lines[0] == "VOLUME_UNMOUNTED")
    unmounted = datetime.fromisoformat(lines[1].replace("Z", "+00:00"))
    timestamp = int(lines[2])
    _require(unmounted.tzinfo == timezone.utc and unmounted.timestamp() == timestamp
             and ops["status"]["finished_at_unix"] <= timestamp <= approval["provider_stop_by_unix"])
    rate = sum((Decimal(approval[k]) for k in
                ("gpu_usd_per_hour", "ip_usd_per_hour", "volume_usd_per_hour", "other_usd_per_hour")), Decimal(0))
    budget, accrued = Decimal(approval["budget_usd"]), Decimal(approval["accrued_usd"])
    _require(all(v.is_finite() and v >= 0 for v in (rate, budget, accrued))
             and timestamp >= approval["accounting_as_of_unix"])
    estimated = accrued + rate * Decimal(timestamp - approval["accounting_as_of_unix"]) / Decimal(3600)
    _require(estimated <= budget)
    return {"budget_usd": str(budget), "rate_usd_per_hour": str(rate), "estimated_to_unmount_usd": str(estimated),
            "unmounted_utc": lines[1], "provider_state": "owner-reported detached/hibernated; provider stop timestamp and invoice unverified",
            "provider_stop_timestamp_verified": False, "provider_invoice_verified": False,
            "basis": "Approved rates and accrued estimate through authenticated safe-unmount time, not invoiced spend",
            "status_accounting": ops["status"]["accounting"], "unmount_log_sha256": UNMOUNT_SHA256,
            "budget_is_not_spend": True, "missing_accounting_is_not_zero": True}


def _audit_summary(audit, rows, digest):
    """Retain aggregate audit evidence, not deterministic sentence/position lists."""
    histories = []
    for history in audit["histories"]:
        histories.append({
            "problem_id": history["problem_id"], "turn_count": history["turn_count"],
            "mutable_turns": len(history["turns"]),
            "target_payload_tokens": [turn["target_payload_tokens"] for turn in history["turns"]],
            "achieved_payload_tokens": [turn["achieved_payload_tokens"] for turn in history["turns"]],
            "payload_token_deltas": [turn["payload_token_delta"] for turn in history["turns"]],
            "max_boundary_token_delta": {
                wrapper: max(abs(delta) for boundary in ("start", "end")
                             for delta in history[wrapper + "_payload_positions"][boundary + "_token_deltas"])
                for wrapper in ("native", "neutral")},
        })
    lengths = {}
    for arm in ARMS:
        for order in ORDERS:
            selected = [row for row in rows if row["condition"] == arm and row["order"] == order]
            lengths[arm + "|" + order] = {
                "cells": len(selected),
                "total_tokens": [min(row["n_tokens"] for row in selected), max(row["n_tokens"] for row in selected)],
                "history_tokens": [min(row["n_tokens_history"] for row in selected),
                                   max(row["n_tokens_history"] for row in selected)]}
    return {"schema": audit["schema"], "algorithm": audit["algorithm"], "audit_sha256": digest,
            "counts": audit["counts"], "corpus": audit["corpus"], "tokenizer": audit["tokenizer"],
            "histories": histories, "context_matches": len(audit["context_matches"]), "length_ranges": lengths,
            "exact_total_and_history_tokens": audit["exact_total_and_history_tokens"],
            "all_mutable_payload_turns_exact": audit["all_mutable_payload_turns_exact"],
            "same_visible_messages_across_wrappers_and_all_pairs_orders":
                audit["same_visible_messages_across_wrappers_and_all_pairs_orders"],
            "no_scientific_score_outputs_read": audit["no_scientific_score_outputs_read"],
            "caveats": audit["caveats"]}


def _load_inputs(root):
    root = _safe(root)
    # Authenticate the exact previously reviewed binder before executing any helper.
    historical = _module(root / OLD_REVIEW / "intake.py", OLD_INTAKE_SHA256)
    old = historical.load_inputs(root)
    old_review = _json(root / OLD_REVIEW / "result.json", OLD_REVIEW_SHA256)
    old_freeze = _freeze(root, OLD_STAGE, OLD_STAGE_SHA256)
    freeze = _freeze(root, STAGE, STAGE_SHA256)
    _require(freeze["files"][STAGE + "/analysis_plan.py"]["sha256"] == ESTIMATOR_SHA256
             and freeze["provenance"]["predecessor_stage_sha256"] == OLD_STAGE_SHA256
             and freeze["provenance"]["independent_return_archive_sha256"] == OLD_RETURN_SHA256
             and old["provenance"]["dataset_sha256"] == DATASET_SHA256)
    external_modes = {}
    for name, digest in freeze["external_dependencies_sha256"].items():
        # External pins specify bytes, not POSIX modes. Record the same-descriptor
        # mode and reject special/write-only/other-writable source files.
        mode = _file_pin(root / _relative(name), digest)
        _require(mode in (0o644, 0o664, 0o755, 0o775))
        external_modes[name] = mode
    checkpoint = _module(root / STAGE / "checkpoint.py", freeze["files"][STAGE + "/checkpoint.py"]["sha256"])
    diagnostic = _module(root / STAGE / "diagnostics.py", freeze["files"][STAGE + "/diagnostics.py"]["sha256"])
    legacy = _module(root / OLD_STAGE / "stimuli.py", old_freeze["files"][OLD_STAGE + "/stimuli.py"]["sha256"])
    digests, record = _archive(root / OPERATION)
    controller, binding, receipt, start, approval, ops = _verify_scoring(root / OPERATION, freeze, digests, record)
    _require(receipt["policy"] == checkpoint.POLICY)
    checkpoint._validate_authorization_record(start["authorization"], STAGE_SHA256)
    panel, rows, parents, audit, token_qa = _contexts(root, freeze, old_freeze, old, checkpoint, legacy)
    pins = binding["input_sha256"]
    plan = _json(root / STAGE / "diagnostic-plan.json", pins["diagnostic-plan.json"])
    old_plan = _json(root / OLD_STAGE / "diagnostic-plan.json", old_freeze["files"][OLD_STAGE + "/diagnostic-plan.json"]["sha256"])
    selected = diagnostic.select_extrema(parents, ("native_full", "neutral_full"))
    bridges = _references(root, old, selected)
    _require(diagnostic.reference_digest(bridges) == diagnostic.REFERENCE_SHA256
             and plan == diagnostic._plan(old_plan, selected, bridges, rows) and plan["counts"] == COUNTS
             and audit["tokenizer"] == plan["tokenizer"])
    science = root / OPERATION / "export/science"
    report = _json(science / "diagnostics.json", digests["science/diagnostics.json"])
    gate = _diagnostics(report, plan, rows, checkpoint, start)
    identities = _json(science / "identity.json", digests["science/identity.json"])
    old_identities = _json(root / OLD_OPERATION / "export/science/identity.json",
                           old["provenance"]["returned_files_sha256"]["science/identity.json"])
    regime = _numerical_regime(identities, old_identities, report, freeze["numerical_policy"])
    scores = _rows(science / "scores.jsonl", digests["science/scores.jsonl"])
    cells = _cells(scores, rows, panel["pairs"], binding, start, digests["science/diagnostics.json"])
    checkpoint._validate_attempts(_rows(science / "attempts.jsonl", digests["science/attempts.jsonl"]),
                                  SimpleNamespace(study=rows, plan=plan), start, report, scores)
    _require(receipt["metrics"] == checkpoint._metrics(report, scores))
    check = _json(root / OPERATION / "export/ops-check.json", digests["ops-check.json"])
    _require(check["binding"] == binding and check["n_study"] == 504 and check["n_diagnostics"] == 20
             and check["diagnostic_keys"] == {field: [_key(row) for row in contexts]
                                              for field, contexts, _ in checkpoint._selected(rows, plan)})
    selection = old["grade_b"]["selection"]
    counts = selection["stage_counts"]
    attrition = {"attempted": counts["original_problems"], "partials": counts["strict_partial_problems"],
                 "bracketed": counts["bracketed_problems"], "pairs": counts["selected"]}
    _require(attrition == {"attempted": 59, "partials": 35, "bracketed": 29, "pairs": 126}
             and len(old["cells"]) == 1008 and len(cells) == 504)
    qa = {"n_problems": 29, "n_pairs": 126, "historical_cells": 1008, "matched_cells": 504,
          **token_qa, **{k: gate[k] for k in ("synthetic_switch", "max_synthetic_drift", "max_old_bridge_drift", "max_repeat_drift")},
          "diagnostic_counts": dict(COUNTS), "attrition": attrition, "same_numerical_regime": True,
          "selection": selection, "grade_a_summary": old["grade_a"]["summary"],
          "audit": _audit_summary(audit, rows, pins["audit.json"]),
          "diagnostics": gate, "complete_forward_count": 524,
          "offline_replay": "Reused authenticated completed controller CPU replay on identical bytes; no tokenizer re-render or new forward",
          "candidate_execution_performed": False}
    provenance = {"dataset_sha256": DATASET_SHA256, "stage_sha256": STAGE_SHA256,
                  "scoring_return_sha256": RETURN_SHA256, "old_stage_sha256": OLD_STAGE_SHA256,
                  "old_return_sha256": OLD_RETURN_SHA256, "estimator_sha256": ESTIMATOR_SHA256,
                  "corpus_sha256": freeze["files"][STAGE + "/corpus.txt"]["sha256"],
                  "panel_sha256": pins["panel.json"], "audit_sha256": pins["audit.json"],
                  "protocol_sha256": freeze["files"][STAGE + "/PROTOCOL.md"]["sha256"],
                  "old_intake_sha256": OLD_INTAKE_SHA256, "old_review_result_sha256": OLD_REVIEW_SHA256,
                  "approval_sha256": APPROVAL_SHA256, "archive_record_sha256": ARCHIVE_RECORD_SHA256,
                  "controller_verify_sha256": CONTROLLER_SHA256, "science_receipt_sha256": RECEIPT_SHA256,
                  "unmount_log_sha256": UNMOUNT_SHA256, "input_sha256": pins,
                  "sources_sha256": {name: entry["sha256"] for name, entry in freeze["files"].items()},
                  "source_modes": {name: entry["mode"] for name, entry in freeze["files"].items()},
                  "external_sources_sha256": freeze["external_dependencies_sha256"], "external_modes_observed": external_modes,
                  "external_modes_scope": "Same-descriptor observations; external freeze pins bytes, not modes",
                  "returned_files_sha256": digests, "historical": old["provenance"],
                  "historical_review_effects": old_review["analysis"]["effects"],
                  "scoring_verification": controller, "numerical_regime": regime,
                  "scoring_runtime": {k: receipt[k] for k in ("status", "n_study", "n_pairs", "n_problems", "condition_counts", "metrics", "thermal", "wall_seconds", "analysis", "paid_continuation", "policy")},
                  "host_binding": {"boot_id_sha256": _sha(approval["host_boot_id"]),
                                   "machine_id_sha256": approval["host_machine_id_sha256"],
                                   "approval_bound": True, "cleanup_complete": True, "survivors": []},
                  "independent_replication": False}
    return {"pairs": panel["pairs"], "historical_cells": old["cells"], "matched_cells": cells,
            "qa": qa, "provenance": provenance, "cost": _cost(root / OPERATION, approval, ops)}


def load_inputs(root: Path):
    """Return only complete authenticated estimator inputs and public QA metadata."""
    try:
        return _load_inputs(root)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise Refusal("Length-matched input authentication refused") from error
