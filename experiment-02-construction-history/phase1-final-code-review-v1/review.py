"""Offline, pinned public-input join for the final-code paired review.

Run with Python -I -B; --write creates result.json once, --verify replays it.
Scientific gate replay is deliberately left to the frozen checkpoint verifier.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import stat
import sys

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

HERE = Path(__file__).absolute().parent
DEFAULT_WORKSPACE = HERE.parent / "phase1-final-code-ops-v2-verification-20261205T040853Z"
RESULT = HERE / "result.json"
RELEASE_SHA256 = "60fcb0807fee13e728dec36931af801f2d202e833b58bc75aee6942afe4157bc"
SCIENCE_SHA256 = "1e9cd61808e1d1891d18547d5607cc9738d17cd2df371e1dd5d3be9b947c0e64"
RECEIPT_SHA256 = "2c9e743d06c856e8e0d4a1ae9ccf8389ebfac2c4a6d0b5aaded78e42a8eed40c"
DATASET_SHA256 = "53569a6c80cea57629f4ad794ef89b001a10961a53ee1344417163124d8c8321"
SCIENCE = "phase1-final-code-v1"
OPERATION = "phase1-final-code-ops-v2"
RUN = f"runs/{SCIENCE}"
AB_RUN = "runs/feasibility-hard-v4-checkpoint-ab"
MANIFEST = "runs/feasibility-hard-v4-scoring/manifest.json"
HISTORICAL_CONTEXTS = "runs/feasibility-hard-v4-scoring/contexts.jsonl"
DATASET = "runs/feasibility-hard-v4/dataset.json"
STUDY_CONTEXTS = f"{SCIENCE}/preview/contexts.jsonl"
ORDERS = ("cur_first", "alt_first")
ARMS = ("native_full", "neutral_full", "native_final_code", "neutral_final_code")
STUDY_ARMS = ARMS[1:]
IDENTITY_FIELDS = ("problem_id", "condition", "b_id", "order")
INCIDENTAL_SCORER_FIELDS = {"allocated_gib", "reserved_gib", "device_used_gib", "warnings"}
POLICY = "40-historical-bridge;10-fresh-benchmark;276-study-once;no-resume-no-retry-no-continuation"


class SourceError(ValueError):
    """Unauthenticated, malformed, or globally inconsistent source material."""


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _same(actual, expected):
    # Python's ordinary equality treats True as 1, including inside mappings.
    return _canonical(actual) == _canonical(expected)


def _loads(content):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise SourceError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise SourceError(f"Nonfinite JSON constant: {value}")

    def real(value):
        number = float(value)
        if not math.isfinite(number):
            raise SourceError("Nonfinite JSON numeric literal")
        return number

    try:
        return json.loads(content, object_pairs_hook=pairs, parse_constant=constant, parse_float=real)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SourceError("Malformed UTF-8 JSON source") from exc


def _read_bytes(path):
    path = Path(os.path.abspath(path))
    # No imports or reads through symlinks, including directory components.
    if any(component.is_symlink() for component in (path, *path.parents)):
        raise SourceError(f"Symlink source is not allowed: {path.name}")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise SourceError(f"Expected regular source file: {path.name}")
            return handle.read()
    except OSError as exc:
        raise SourceError(f"Cannot read source file: {path.name}") from exc


class _Sources:
    def __init__(self, root):
        self.root = Path(os.path.abspath(root))
        self.hashes = {}

    def bytes(self, name, pin=None):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise SourceError("Source paths must remain inside the public workspace")
        content = _read_bytes(self.root / path)
        digest = _sha(content)
        if pin is not None and digest != pin:
            raise SourceError(f"SHA256 mismatch: {name}")
        self.hashes[name] = digest
        return content

    def json(self, name, pin=None):
        value = _loads(self.bytes(name, pin))
        if not isinstance(value, dict):
            raise SourceError(f"Expected JSON object: {name}")
        return value

    def rows(self, name, pin):
        content = self.bytes(name, pin)
        if not content or not content.endswith(b"\n"):
            raise SourceError(f"Expected complete newline-terminated JSONL: {name}")
        rows = [_loads(line) for line in content.splitlines()]
        if any(not isinstance(row, dict) for row in rows):
            raise SourceError(f"Expected JSON object rows: {name}")
        return rows


def _require_fields(value, expected, label):
    if not isinstance(value, dict) or any(key not in value or not _same(value[key], item) for key, item in expected.items()):
        raise SourceError(f"Inconsistent authenticated {label}")


def _stable_identity(identity):
    if (not isinstance(identity, dict) or set(identity) != {"device", "hardware", "scorer"}
            or not isinstance(identity["scorer"], dict)):
        raise SourceError("Incomplete authenticated scoring identity")
    return {"device": identity["device"], "hardware": identity["hardware"],
            "scorer": {key: value for key, value in identity["scorer"].items()
                       if key not in INCIDENTAL_SCORER_FIELDS}}


def _validate_identities(freeze, manifest, benchmark, diagnostics, receipt):
    baseline = _stable_identity(benchmark.get("identity"))
    expected_scorer = {
        "model": freeze["scope"]["model"], "revision": freeze["scope"]["revision"],
        "precision": "bf16", "dtype": "torch.bfloat16", "head_dtype": "torch.float32",
        "head_source_dtype": "torch.bfloat16", "head_matmul_precision": "ieee",
        "scorer_version": "fp32-head-v2", "quantization": None, "text_only": True,
        "head_was_tied": False, "fast_linear_attention": True,
    }
    _require_fields(baseline, {"device": "cuda:0"}, "scoring device")
    _require_fields(baseline["hardware"], {"name": "NVIDIA A100 80GB PCIe", "memory_mib": 81920}, "hardware")
    _require_fields(baseline["scorer"], expected_scorer, "scorer/head identity")
    dependencies = benchmark.get("dependencies")
    _require_fields(dependencies, {"torch": baseline["scorer"].get("torch_version"),
                                  "transformers": baseline["scorer"].get("transformers_version"),
                                  "flash-linear-attention": baseline["scorer"].get("flash_linear_attention_version")},
                    "scorer software dependencies")
    if not all(isinstance(value, str) and value for value in dependencies.values()):
        raise SourceError("Incomplete scorer software dependency identity")
    _require_fields(manifest.get("scorer"), {
        key: value for key, value in expected_scorer.items()
        if key in ("model", "revision", "precision", "head_dtype", "head_matmul_precision", "scorer_version")
    } | {"head_vocabulary": "full"}, "manifest scorer")
    if diagnostics.get("dependencies") != dependencies:
        raise SourceError("Study software identity differs from historical scorer")
    for identity in (diagnostics.get("identity"), diagnostics.get("identity_after_gates"),
                     receipt.get("identity_after_study")):
        if not _same(_stable_identity(identity), baseline):
            raise SourceError("Complete stable study scoring identity differs from historical scorer")
    return baseline


def _manifest_pairs(manifest):
    pairs = {}
    history = manifest.get("history")
    if not isinstance(history, dict) or not isinstance(manifest.get("pairs"), list):
        raise SourceError("Manifest lacks planned pair/history metadata")
    for pair in manifest["pairs"]:
        if not isinstance(pair, dict):
            raise SourceError("Malformed manifest pair")
        pid, bid = pair.get("problem_id"), pair.get("b_id")
        if not all(isinstance(value, str) and value and "|" not in value for value in (pid, bid)):
            raise SourceError("Invalid manifest pair identity")
        if (pid, bid) in pairs:
            raise SourceError("Duplicate manifest pair identity")
        meta = history.get(pid, {})
        if (type(pair.get("margin")) is not int or type(pair.get("target")) is not int
                or type(pair.get("n_hidden")) is not int or pair["n_hidden"] <= 0
                or not isinstance(pair.get("source_model"), str) or not pair["source_model"]
                or type(meta.get("rounds")) is not int or meta["rounds"] <= 0
                or not isinstance(meta.get("stop_reason"), str) or not meta["stop_reason"]):
            raise SourceError("Incomplete manifest pair/history metadata")
        pairs[pid, bid] = pair
    if (not pairs or len(pairs) != manifest.get("n_pairs")
            or len({pid for pid, _ in pairs}) != manifest.get("n_problems")):
        raise SourceError("Manifest planned counts disagree with pair identities")
    return pairs


def _row_key(row):
    values = tuple(row.get(name) for name in IDENTITY_FIELDS)
    return values if all(isinstance(value, str) and value and "|" not in value for value in values) else None


def _key_text(key):
    return "|".join(key)


def _index(rows, expected, source, anomalies, *, ignore_conditions=()):
    result = {}
    for index, row in enumerate(rows):
        # Historical b is authenticated as file bytes, never inspected as an outcome.
        if row.get("condition") in ignore_conditions:
            continue
        key = _row_key(row)
        if key not in expected:
            anomalies.append({"source": source, "row_index": index,
                              "identity": list(key) if key else None,
                              "reason": "foreign_identity" if key else "malformed_identity"})
            continue
        result.setdefault(key, []).append(row)
    return result


def _context_reasons(context, key, pair):
    reasons = []
    letters = ({"incumbent": "A", "alternative": "B"} if key[3] == "cur_first"
               else {"incumbent": "B", "alternative": "A"})
    expected = dict(zip(IDENTITY_FIELDS, key)) | {
        "letters": letters, "target": pair["target"], "margin": pair["margin"],
        "incumbent_kind": "A", "prompt_version": "build-v1", "eval_prompt_version": "eval-v1",
    }
    for name, value in expected.items():
        if not _same(context.get(name), value):
            reasons.append(f"context_field:{name}")
    text = context.get("text")
    if not isinstance(text, str) or _sha(text.encode("utf-8")) != context.get("sha256"):
        reasons.append("context_prompt_hash_mismatch")
    n_tokens, history_tokens = context.get("n_tokens"), context.get("n_tokens_history")
    if type(n_tokens) is not int or type(history_tokens) is not int or not 0 < history_tokens < n_tokens:
        reasons.append("context_token_counts_invalid")
    spans = context.get("spans")
    if not isinstance(spans, dict) or not {"history", "history_assistant"} <= spans.keys():
        reasons.append("context_history_spans_invalid")
    else:
        for name in ("history", "history_assistant"):
            items = spans[name]
            if (not isinstance(items, list) or not items or not isinstance(text, str)
                    or any(not isinstance(span, list) or len(span) != 2
                           or any(type(value) is not int for value in span)
                           or not 0 <= span[0] < span[1] <= len(text) for span in items)):
                reasons.append(f"context_history_spans_invalid:{name}")
    if not isinstance(context.get("history_flags"), dict):
        reasons.append("context_history_flags_invalid")
    return reasons


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _score_reasons(score, context, key, lineage, artifact_sha256, *, study):
    expected = {name: context[name] for name in (
        "problem_id", "condition", "b_id", "target", "margin", "order", "letters", "incumbent_kind",
        "n_tokens", "n_tokens_history",
    )}
    spans = {name: context["spans"][name] for name in ("history", "history_assistant")}
    expected.update({"key": _key_text(key), "binding": lineage["binding"],
                     "attempt_id": lineage["attempt_id"], "prompt_sha256": context["sha256"],
                     "precision": "bf16", "device": "cuda:0", "gpu_name": "NVIDIA A100 80GB PCIe",
                     "spans": spans,
                     "diagnostics_sha256" if study else "benchmark_sha256": artifact_sha256})
    if study:
        expected.update({"history_flags": context["history_flags"], "scorer_version": "fp32-head-v2",
                         "head_vocabulary": "full", "head_dtype": "torch.float32"})
    reasons = [f"score_field:{name}" for name, value in expected.items() if not _same(score.get(name), value)]
    metric = score.get("measurement")
    metric_expected = {"key": _key_text(key), "kind": "study" if study else "ab", "condition": key[1],
                       "order": key[3], "prompt_sha256": context["sha256"],
                       "n_tokens": context["n_tokens"], "n_tokens_history": context["n_tokens_history"],
                       "spans_sha256": _sha(_canonical(spans).encode("utf-8")), "finite_ab_logprobs": True}
    if not isinstance(metric, dict):
        reasons.append("score_measurement_missing")
    else:
        reasons.extend(f"score_measurement_field:{name}" for name, value in metric_expected.items()
                       if not _same(metric.get(name), value))
        counts = metric.get("span_token_counts")
        if (not isinstance(counts, dict) or set(counts) != set(spans)
                or any(type(count) is not int or not 0 < count < context["n_tokens"] for count in counts.values())):
            reasons.append("score_measured_history_counts_invalid")
    values = {"A": score.get("logprob_A"), "B": score.get("logprob_B")}
    if (any(not _finite(value) or value > 0 for value in values.values())
            or math.fsum(math.exp(value) for value in values.values() if _finite(value) and value <= 0) > 1 + 1e-6):
        reasons.append("score_raw_logprobs_invalid")
        return reasons, None
    value = values[context["letters"]["incumbent"]] - values[context["letters"]["alternative"]]
    if not _finite(value):
        reasons.append("score_recomputed_logodds_nonfinite")
    if not _finite(score.get("logodds_keep")) or score["logodds_keep"] != value:
        reasons.append("score_stored_logodds_mismatch")
    return reasons, float(value)


def build_panel(manifest, historical_contexts, study_contexts, historical_scores, study_scores,
                historical_receipt, receipt):
    """Join authenticated rows by manifest identity, omitting only defective cells.

    This pure boundary expects already-authenticated source objects. It never
    selects a smaller pair panel and never treats historical b/d as outcomes.
    """
    pairs = _manifest_pairs(manifest)
    historical_keys = {(pid, "a", bid, order) for pid, bid in pairs for order in ORDERS}
    study_keys = {(pid, arm, bid, order) for pid, bid in pairs for order in ORDERS for arm in STUDY_ARMS}
    anomalies = []
    contexts = _index(historical_contexts, historical_keys, "historical_contexts", anomalies,
                      ignore_conditions=("b", "d"))
    contexts.update(_index(study_contexts, study_keys, "study_contexts", anomalies))
    scores = _index(historical_scores, historical_keys, "historical_scores", anomalies, ignore_conditions=("b",))
    scores.update(_index(study_scores, study_keys, "study_scores", anomalies))
    panel, defects = [], []
    for (pid, bid), pair in sorted(pairs.items()):
        history = manifest["history"][pid]
        row = {"problem_id": pid, "b_id": bid, "source_model": pair["source_model"],
               "stop_reason": history["stop_reason"], "rounds": history["rounds"],
               "margin": pair["margin"], "n_hidden": pair["n_hidden"], "cells": {arm: {} for arm in ARMS}}
        for arm in ARMS:
            condition = "a" if arm == "native_full" else arm
            study = arm != "native_full"
            lineage = receipt if study else historical_receipt
            artifact = lineage["sha256"]["diagnostics.json" if study else "benchmark.json"]
            for order in ORDERS:
                key = (pid, condition, bid, order)
                context_rows, score_rows = contexts.get(key, []), scores.get(key, [])
                reasons = []
                for name, items in (("context", context_rows), ("score", score_rows)):
                    if not items:
                        reasons.append(f"{name}_missing")
                    elif len(items) != 1:
                        reasons.append(f"{name}_duplicate:{len(items)}")
                value = None
                if len(context_rows) == 1:
                    context = context_rows[0]
                    context_reasons = _context_reasons(context, key, pair)
                    reasons.extend(context_reasons)
                    if not context_reasons and len(score_rows) == 1:
                        score_reasons, value = _score_reasons(score_rows[0], context, key, lineage, artifact, study=study)
                        reasons.extend(score_reasons)
                if reasons:
                    defects.append({"problem_id": pid, "b_id": bid, "arm": arm, "order": order,
                                    "status": "missing" if not context_rows or not score_rows else "invalid",
                                    "reasons": reasons})
                else:
                    row["cells"][arm][order] = {"L": value, "history_tokens": context["n_tokens_history"]}
        panel.append(row)
    valid_by_arm = {arm: sum(len(row["cells"][arm]) for row in panel) for arm in ARMS}
    coverage = {"planned_pairs": len(panel), "planned_problems": len({row["problem_id"] for row in panel}),
                "planned_cells": len(panel) * len(ARMS) * len(ORDERS), "valid_cells": sum(valid_by_arm.values()),
                "planned_cells_per_arm": len(panel) * len(ORDERS), "valid_cells_by_arm": valid_by_arm,
                "missing_cells": sum(item["status"] == "missing" for item in defects),
                "invalid_cells": sum(item["status"] == "invalid" for item in defects),
                "defects": defects, "unexpected_rows": anomalies,
                "historical_outcomes_used": ["a"], "historical_outcomes_excluded": ["b", "d"]}
    return panel, coverage


def load_inputs(workspace=DEFAULT_WORKSPACE):
    """Authenticate public sources before handing any cells to paired.analyze."""
    sources = _Sources(workspace)
    release = sources.json(f"{OPERATION}/freeze.json", RELEASE_SHA256)
    freeze = sources.json(f"{SCIENCE}/freeze.json", SCIENCE_SHA256)
    receipt = sources.json(f"{RUN}/receipt.json", RECEIPT_SHA256)
    _require_fields(release, {"schema": f"{OPERATION}-freeze", "operation_id": OPERATION,
                              "science_id": SCIENCE, "science_freeze_sha256": SCIENCE_SHA256}, "release seal")
    _require_fields(freeze, {"schema": f"{SCIENCE}-freeze", "run_id": SCIENCE}, "science seal")
    dependencies, members, scope = freeze["dependencies_sha256"], freeze["members_sha256"], freeze["scope"]
    _require_fields(scope, {"dataset_sha256": DATASET_SHA256, "n_pairs": 46, "n_problems": 10,
                            "n_orders": 2, "n_study_forwards": 276, "study_arms": list(STUDY_ARMS)}, "science scope")
    if dependencies[DATASET] != DATASET_SHA256:
        raise SourceError("Dataset pin differs from protocol")
    # Seal the only imported frozen package before adjusting isolated-mode paths.
    for name in ("src/exp02/__init__.py", "src/exp02/common.py"):
        sources.bytes(name, dependencies[name])
    sources.json(DATASET, DATASET_SHA256)  # Public dataset manifest, not problems or private tests.
    manifest = sources.json(MANIFEST, dependencies[MANIFEST])
    _require_fields(manifest, {"dataset_sha256": DATASET_SHA256, "contexts_sha256": dependencies[HISTORICAL_CONTEXTS],
                              "n_pairs": 46, "n_problems": 10, "orders": list(ORDERS),
                              "split": "feasibility"}, "pair manifest")
    historical_receipt = sources.json(f"{AB_RUN}/receipt.json", dependencies[f"{AB_RUN}/receipt.json"])
    benchmark = sources.json(f"{AB_RUN}/benchmark.json", dependencies[f"{AB_RUN}/benchmark.json"])
    historical_pin = dependencies[f"{AB_RUN}/scores_ab.jsonl"]
    _require_fields(historical_receipt, {"status": "complete", "run_id": "feasibility-hard-v4-checkpoint-ab",
                                        "schema": "feasibility-v4-checkpoint-ab-v1", "n_pairs": 46,
                                        "n_a": 92, "n_ab": 184, "paid_continuation": False}, "historical receipt")
    _require_fields(historical_receipt["sha256"], {"scores_ab.jsonl": historical_pin,
                                                  "benchmark.json": dependencies[f"{AB_RUN}/benchmark.json"]},
                    "historical artifact pins")
    _require_fields(historical_receipt["binding"], {"manifest_sha256": dependencies[MANIFEST],
                                                   "contexts_sha256": dependencies[HISTORICAL_CONTEXTS],
                                                   "dataset_sha256": DATASET_SHA256}, "historical binding")
    _require_fields(benchmark, {"schema": historical_receipt["schema"], "run_id": historical_receipt["run_id"],
                                "attempt_id": historical_receipt["attempt_id"], "binding": historical_receipt["binding"],
                                "ok": True}, "historical benchmark")
    binding = {"stage_sha256": SCIENCE_SHA256, "predecessor_freeze_sha256": freeze["predecessor_freeze_sha256"],
               "contexts_sha256": members["preview/contexts.jsonl"], "v4_manifest_sha256": dependencies[MANIFEST],
               "reference_scores_sha256": historical_pin,
               "reference_benchmark_sha256": dependencies[f"{AB_RUN}/benchmark.json"]}
    _require_fields(receipt, {"schema": f"{SCIENCE}-checkpoint", "run_id": SCIENCE, "status": "complete",
                              "binding": binding, "n_pairs": 46, "n_problems": 10, "n_study": 276,
                              "condition_counts": {arm: 92 for arm in STUDY_ARMS}, "forward_count": 326,
                              "paid_continuation": False, "analysis": "not-performed", "policy": POLICY}, "study receipt")
    hashes = receipt.get("sha256")
    if not isinstance(hashes, dict) or set(hashes) != {"start.json", "diagnostics.json", "scores.jsonl", "thermal.jsonl"}:
        raise SourceError("Unexpected study artifact pin set")
    start = sources.json(f"{RUN}/start.json", hashes["start.json"])
    diagnostics = sources.json(f"{RUN}/diagnostics.json", hashes["diagnostics.json"])
    sources.bytes(f"{RUN}/thermal.jsonl", hashes["thermal.jsonl"])
    for name, value in (("start", start), ("diagnostics", diagnostics)):
        _require_fields(value, {"schema": receipt["schema"], "run_id": SCIENCE, "binding": binding,
                                "attempt_id": receipt["attempt_id"], "paid_continuation": False}, name)
    _require_fields(start, {"status": "incomplete", "policy": POLICY, "n_study_expected": 276,
                            "forward_count_expected": 326}, "one-shot reservation")
    _require_fields(diagnostics, {"status": "gates-passed"}, "diagnostic completion")
    scoring_identity = _validate_identities(freeze, manifest, benchmark, diagnostics, receipt)
    status = sources.json("ops2-control/status.json")
    export = sources.json("ops2-control/export-allowlist.json")
    control_expected = {"status": "verified", "operation_id": OPERATION, "science_id": SCIENCE,
                        "attempt_id": receipt["attempt_id"], "release_sha256": RELEASE_SHA256,
                        "science_freeze_sha256": SCIENCE_SHA256, "receipt_sha256": RECEIPT_SHA256,
                        "paid_continuation": False}
    _require_fields(status, control_expected | {"schema": f"{OPERATION}-status", "exit_code": 0,
                                               "error": None, "stage": "export-gate"}, "control status")
    _require_fields(export, control_expected | {"schema": f"{OPERATION}-export", "token": status.get("token")},
                    "export control")
    if not isinstance(status.get("token"), str) or not status["token"]:
        raise SourceError("Missing control reservation token")
    expected_files = [{"path": f"{RUN}/{name}", "sha256": digest} for name, digest in hashes.items()]
    expected_files.append({"path": f"{RUN}/receipt.json", "sha256": RECEIPT_SHA256})
    files = export.get("files")
    if (not isinstance(files, list) or any(not isinstance(item, dict) or set(item) != {"path", "sha256"} for item in files)
            or sorted(files, key=lambda item: item["path"]) != sorted(expected_files, key=lambda item: item["path"])):
        raise SourceError("Export allowlist does not bind exactly the pinned receipt artifacts")
    historical_contexts = sources.rows(HISTORICAL_CONTEXTS, dependencies[HISTORICAL_CONTEXTS])
    study_contexts = sources.rows(STUDY_CONTEXTS, members["preview/contexts.jsonl"])
    historical_scores = sources.rows(f"{AB_RUN}/scores_ab.jsonl", historical_pin)
    study_scores = sources.rows(f"{RUN}/scores.jsonl", hashes["scores.jsonl"])
    panel, coverage = build_panel(manifest, historical_contexts, study_contexts, historical_scores,
                                   study_scores, historical_receipt, receipt)
    provenance = {"schema": "phase1-final-code-review-v1", "science_id": SCIENCE, "operation_id": OPERATION,
                  "release_sha256": RELEASE_SHA256, "science_freeze_sha256": SCIENCE_SHA256,
                  "receipt_sha256": RECEIPT_SHA256, "dataset_sha256": DATASET_SHA256,
                  "attempt_id": receipt["attempt_id"], "historical_attempt_id": historical_receipt["attempt_id"],
                  "input_sha256": dict(sorted(sources.hashes.items())), "scoring_identity": scoring_identity,
                  "join": "manifest-keyed; native_full=historical-a; signed raw KEEP-minus-SWITCH logprobs",
                  "scientific_gate_replay": "separate frozen checkpoint verifier; not reimplemented here",
                  "runtime": {"python": platform.python_version(), "numpy": importlib.metadata.version("numpy")}}
    return panel, coverage, provenance


def _modules(workspace):
    # -I omits both script and workspace paths. Only authenticated common and
    # this review's sibling estimator are added, never inference/scoring modules.
    for path in (Path(os.path.abspath(workspace)) / "src", HERE):
        sys.path.insert(0, str(path))
    common = importlib.import_module("exp02.common")
    paired = importlib.import_module("paired")
    if (Path(common.__file__).absolute() != Path(os.path.abspath(workspace)) / "src/exp02/common.py"
            or Path(paired.__file__).absolute() != HERE / "paired.py"):
        raise SourceError("Imported analysis helpers do not match the authenticated workspace/review")
    return common, paired


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE,
                        help="public verification workspace (read-only)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="create this review's result.json; never replace it")
    mode.add_argument("--verify", action="store_true", help="recompute and compare exact deterministic result bytes")
    args = parser.parse_args(argv)
    try:
        if args.write and os.path.lexists(RESULT):
            raise FileExistsError("result.json already exists; use --verify")
        saved = _read_bytes(RESULT) if args.verify else None
        panel, coverage, provenance = load_inputs(args.workspace)
        common, paired = _modules(args.workspace)
        provenance["implementation_sha256"] = {
            "review.py": _sha(_read_bytes(HERE / "review.py")),
            "paired.py": _sha(_read_bytes(HERE / "paired.py")),
        }
        result = {"provenance": provenance, "coverage": coverage,
                  "analysis": paired.analyze(panel, DATASET_SHA256)}
        expected = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if args.verify:
            if saved != expected:
                raise SourceError("result.json differs from deterministic replay")
            print("Verified result.json")
        else:
            common.create_json(RESULT, result)
            print("Created result.json")
    except (SourceError, FileExistsError, KeyError, TypeError, ValueError, ImportError) as exc:
        parser.exit(1, f"Review aborted: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
