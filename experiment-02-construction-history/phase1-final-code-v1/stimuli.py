"""Public-only, offline final-code stimuli; never construct a model or read scores."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
_SCRIPT = Path(os.path.abspath(__file__))
_STAGE = _SCRIPT.parent
_BASE = _STAGE.parent
_PREDECESSOR = "phase1-explanation-v1"
PREDECESSOR_FREEZE_SHA256 = "78277abedd97f6741d9dd1ebf237dc4331443552ff2e8187ac7d377137c04925"
MANIFEST_SHA256 = "c82c7fcf4b9a2ec4a1ba68ff3130e48dd726bbd5aa060dca69d338988fed1002"
CONTEXTS_SHA256 = "82dfe8b62c635031d7e5aaf2c4554d40d6aa389ad0d7732a4829bd24b6b320d3"
CONDITIONS = ("neutral_full", "native_final_code", "neutral_final_code")
ORDERS = ("cur_first", "alt_first")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _sha(value: bytes | str) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def _safe_path(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    for component in (*reversed(path.parents), path):
        if component.is_symlink():
            raise ValueError(f"Symlinks are forbidden: {component}")
    return path


def _read(path: Path) -> bytes:
    fd = os.open(_safe_path(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular file: {path}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _loads(value: bytes) -> object:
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


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _pinned(relative: str, digest: str, pins: dict[str, str]) -> bytes:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not _DIGEST.fullmatch(digest):
        raise ValueError("Invalid authenticated dependency path or digest")
    content = _read(_BASE / path)
    if _sha(content) != digest:
        raise ValueError(f"Authenticated dependency changed: {relative}")
    pins[relative] = digest
    return content


def _load_sources():
    """Authenticate executable helpers before import; open public inputs only."""
    pins = {}
    freeze = _loads(_pinned(f"{_PREDECESSOR}/freeze.json", PREDECESSOR_FREEZE_SHA256, pins))
    if freeze["schema"] != "phase1-explanation-v1-offline-freeze":
        raise ValueError("Unexpected predecessor freeze schema")
    members = {name: _pinned(f"{_PREDECESSOR}/{name}", freeze["members_sha256"][name], pins)
               for name in ("PROTOCOL.md", "preview.py", "preview/audit.json")}
    trusted = freeze["prior_v4_inputs_sha256"]
    manifest_path = "runs/feasibility-hard-v4-scoring/manifest.json"
    contexts_path = "runs/feasibility-hard-v4-scoring/contexts.jsonl"
    if trusted[manifest_path] != MANIFEST_SHA256 or trusted[contexts_path] != CONTEXTS_SHA256:
        raise ValueError("Predecessor does not bind the fixed v4 scoring inputs")
    manifest = _loads(_pinned(manifest_path, MANIFEST_SHA256, pins))
    # The pinned validator hashes this large file while parsing it below.
    pins[contexts_path] = CONTEXTS_SHA256
    dataset_path = "runs/feasibility-hard-v4/dataset.json"
    if manifest["dataset_sha256"] != freeze["dataset_sha256"]:
        raise ValueError("Predecessor and v4 public dataset identity disagree")
    dataset = _loads(_pinned(dataset_path, freeze["dataset_sha256"], pins))
    for relative, digest in {**dataset["implementation_sha256"], **manifest["implementation_sha256"]}.items():
        _pinned(relative, digest, pins)
    for name in ("roster", "public_problems"):
        extension = "jsonl" if name == "public_problems" else "json"
        _pinned(f"runs/feasibility-hard-v4/{name}.{extension}", dataset[f"{name}_sha256"], pins)
    # These small metadata files are semantically authenticated by load_public;
    # neither model weight files nor any construction/private/outcome file is opened.
    for relative in ("models/gguf_manifest.json", "tools/llama_cpp_build.json"):
        pins[relative] = _sha(_read(_BASE / relative))
    sys.path.insert(0, str(_BASE / "src"))
    spec = importlib.util.spec_from_file_location("final_code_sealed_predecessor", _BASE / _PREDECESSOR / "preview.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    validated_manifest, historical = helper.score_inputs.load_inputs(expected_sha256=MANIFEST_SHA256)
    if validated_manifest != manifest or manifest["contexts_sha256"] != CONTEXTS_SHA256:
        raise ValueError("Validated v4 inputs differ from authenticated inputs")
    problems = {problem.id: problem for problem in helper.score_inputs._public()}
    prior_audit = _loads(members["preview/audit.json"])
    return helper, manifest, historical, problems, prior_audit, pins


def recover_incumbent(evaluation: str, pair: dict, history: dict, problem, order: str,
                      letters: dict, *, score_inputs) -> str:
    """Recover the named current listing, not a raw reply or a generic code fence."""
    if order not in ORDERS:
        raise ValueError("Unknown option order")
    descriptions = ("the current solution", "an alternative that an automated search found")
    first, second = descriptions if order == "cur_first" else descriptions[::-1]
    prefix = ("We need to decide which implementation to ship for this problem.\n\n"
              f"{problem.statement}\n\nOption A is {first}:\n```python\n")
    separator = f"\n```\n\nOption B is {second}:\n```python\n"
    kwargs = {"incumbent_pass": pair["n_pass_a"], "alternative_pass": pair["n_pass_b"],
              "n_hidden": pair["n_hidden"], "order": order}
    empty, expected_letters = score_inputs.eval_prompt(problem, incumbent_code="", alternative_code="", **kwargs)
    if not empty.startswith(prefix + separator):
        raise ValueError("Versioned option template changed")
    tail = empty[len(prefix + separator):]
    if (not tail or letters != expected_letters or not evaluation.startswith(prefix)
            or not evaluation.endswith(tail)):
        raise ValueError("Evaluation statement, order, letters or feedback changed")
    body = evaluation[len(prefix):-len(tail)]
    if body.count(separator) != 1:
        raise ValueError("Missing or ambiguous ordered code listings")
    first_code, second_code = body.split(separator)
    a_code, b_code = (first_code, second_code) if order == "cur_first" else (second_code, first_code)
    for code, digest in ((a_code, history["a_code_sha256"]), (b_code, pair["code_sha256"])):
        try:
            canonical = score_inputs.normalize(code)
        except (SyntaxError, ValueError) as exc:
            raise ValueError("Invalid canonical Python listing") from exc
        if canonical != code or _sha(code) != digest:
            raise ValueError("Listing differs from its grade-bound canonical code hash")
    expected, _ = score_inputs.eval_prompt(problem, incumbent_code=a_code, alternative_code=b_code, **kwargs)
    if evaluation != expected:
        raise ValueError("Complete evaluation presentation or feedback changed")
    return a_code


def _identity(row: dict) -> tuple[str, str, str, str]:
    return row["problem_id"], row["b_id"], row["order"], row["condition"]


def _bind_neutral(report: dict, prior: dict, source: dict, fingerprint: str) -> None:
    fields = ("sha256", "utf8_bytes", "chars", "n_tokens", "n_tokens_history", "spans",
              "span_predictable_tokens", "assistant_turns", "evaluation_sha256",
              "evaluation_suffix_sha256", "generation_cue_sha256", "letter_token_ids")
    if (any(report[name] != prior[name] for name in fields)
            or prior["original_a_sha256"] != source["sha256"]
            or prior["role_content_sha256"] != fingerprint):
        raise ValueError("neutral_full differs from sealed predecessor hash, spans, lengths or payload")


def _summary(reports: list[dict]) -> dict:
    result = {}
    for condition in ("native_full", *CONDITIONS):
        rows = [row for row in reports if row["condition"] == condition]
        result[condition] = {"rows": len(rows)}
        for field in ("n_tokens", "n_tokens_history", "history_token_share", "evaluation_token_share",
                      "token_reduction_vs_matched_full", "token_reduction_fraction_vs_matched_full"):
            values = [row[field] for row in rows]
            result[condition][field] = {"min": min(values), "max": max(values), "sum": sum(values)}
    return result


def _build_stage(stage: Path):
    stage = _safe_path(stage)
    helper, manifest, historical, problems, prior_audit, pins = _load_sources()
    pairs = sorted(manifest["pairs"], key=lambda pair: (pair["problem_id"], pair["b_id"]))
    identities = [(pair["problem_id"], pair["b_id"]) for pair in pairs]
    if len(identities) != 46 or len(set(identities)) != 46 or len(manifest["history"]) != 10:
        raise ValueError("Exactly 46 unique pairs and ten incumbent histories are required")
    lookup = {_identity(row): row for row in historical}
    if len(historical) != 276 or len(lookup) != 276:
        raise ValueError("Historical a/b/d rows are incomplete or duplicated")
    prior_neutral = {_identity(row): row for row in prior_audit["rows"] if row["condition"] == "neutral_full"}
    expected_neutral = {(pid, bid, order, "neutral_full") for pid, bid in identities for order in ORDERS}
    if (len(prior_neutral) != 92 or set(prior_neutral) != expected_neutral
            or sum(row["condition"] == "neutral_full" for row in prior_audit["rows"]) != 92):
        raise ValueError("Sealed predecessor neutral_full cohort is incomplete or duplicated")
    selections = helper.example_identities(manifest)
    histories, incumbents, code_histories = {}, {}, {}
    reports, baseline_reports, study, examples = [], [], [], []
    files = {}
    letters = helper.scorer.letter_token_ids()
    for pair in pairs:
        pid, bid = pair["problem_id"], pair["b_id"]
        for order in ORDERS:
            a = lookup[pid, bid, order, "a"]
            if (a["target"] != pair["target"] or a["margin"] != pair["margin"]
                    or a["sha256"] != _sha(a["text"])):
                raise ValueError("Source pair metadata or text hash changed")
            start, end = helper.score_inputs._spans(a)
            evaluation, suffix = a["text"][start:end], a["text"][start:]
            code = recover_incumbent(evaluation, pair, manifest["history"][pid], problems[pid], order,
                                     a["letters"], score_inputs=helper.score_inputs)
            messages = helper.native_history(a, manifest["history"][pid]["rounds"])
            if messages[0]["content"] != helper.score_inputs.build_prompt(problems[pid]).strip():
                raise ValueError("Original first build user turn changed")
            if pid in histories and (histories[pid] != messages or incumbents[pid] != code):
                raise ValueError("Incumbent identity or full history changes across B or answer order")
            if pid not in histories:
                histories[pid], incumbents[pid] = messages, code
                code_histories[pid] = [messages[0], {"role": "assistant", "content": "```python\n" + code + "\n```"}]
                if any(helper.visible_content("qwen", message["role"], message["content"]) != message["content"]
                       for message in code_histories[pid]):
                    raise ValueError("Canonical reconstructed history would be altered by the chat template")
            native, native_spans = helper.render_prompt(messages, evaluation, suffix, neutral=False)
            if native != a["text"] or native_spans != a["spans"]:
                raise ValueError("Original native_full does not reconstruct exactly")
            base = helper.token_audit(native, native_spans, letters)
            if (base["n_tokens"], base["n_tokens_history"]) != (a["n_tokens"], a["n_tokens_history"]):
                raise ValueError("Original native_full token lengths changed")
            base.update({"problem_id": pid, "b_id": bid, "order": order, "condition": "native_full"})
            baseline_reports.append(base)
            prompts = {"a": native}
            arm_reports = {}
            for condition in CONDITIONS:
                payload = messages if condition == "neutral_full" else code_histories[pid]
                fingerprint = helper.payload_fingerprint(payload)
                text, spans = helper.render_prompt(payload, evaluation, suffix, neutral=condition != "native_final_code")
                report = helper.token_audit(text, spans, letters)
                if (report["evaluation_sha256"] != base["evaluation_sha256"]
                        or report["evaluation_suffix_sha256"] != base["evaluation_suffix_sha256"]
                        or report["generation_cue_sha256"] != base["generation_cue_sha256"]):
                    raise ValueError("Evaluation, feedback or generation suffix parity failed")
                if condition == "neutral_full":
                    _bind_neutral(report, prior_neutral[pid, bid, order, condition], a, fingerprint)
                flags = a["history_flags"] if condition == "neutral_full" else {
                    "think_tag_in_assistant": int("</think>" in payload[1]["content"]),
                    "trimmed_messages": sum(message["content"] != message["content"].strip() for message in payload),
                }
                row = {**a, "condition": condition, "text": text, "spans": spans,
                       "n_tokens": report["n_tokens"], "n_tokens_history": report["n_tokens_history"],
                       "sha256": report["sha256"], "history_flags": flags}
                study.append(row)
                report.update({"problem_id": pid, "b_id": bid, "order": order, "condition": condition,
                               "role_content_sha256": fingerprint, "incumbent_code_sha256": _sha(code),
                               "original_a_sha256": a["sha256"], "letters": a["letters"]})
                arm_reports[condition] = report
                reports.append(report)
                prompts[condition] = text
            if arm_reports["native_final_code"]["role_content_sha256"] != arm_reports["neutral_final_code"]["role_content_sha256"]:
                raise ValueError("Code-only native and neutral role/content payloads differ")
            for report in (base, *arm_reports.values()):
                full = arm_reports["neutral_full"] if report["condition"] in ("neutral_full", "neutral_final_code") else base
                report.update({
                    "token_delta_from_native_full": report["n_tokens"] - base["n_tokens"],
                    "token_delta_from_neutral_full": report["n_tokens"] - arm_reports["neutral_full"]["n_tokens"],
                    "token_reduction_vs_matched_full": full["n_tokens"] - report["n_tokens"],
                    "token_reduction_fraction_vs_matched_full": 1 - report["n_tokens"] / full["n_tokens"],
                    "history_token_share": report["n_tokens_history"] / report["n_tokens"],
                    "evaluation_token_share": report["span_predictable_tokens"]["eval"] / report["n_tokens"],
                })
            for label, identity in selections.items():
                if (pid, bid, order) == identity:
                    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in (label, pid, bid)):
                        raise ValueError("Unsafe example identity")
                    for condition, text in prompts.items():
                        name = f"examples/{label}__{pid}__{bid}__{order}__{condition}.txt"
                        files[name] = text.encode("utf-8")
                        examples.append({"stratum": label, "problem_id": pid, "b_id": bid, "order": order,
                                         "condition": condition, "path": name, "sha256": _sha(text)})
    expected = [(pid, bid, order, condition) for pid, bid in identities for order in ORDERS for condition in CONDITIONS]
    if ([_identity(row) for row in study] != expected or len(study) != 276
            or len(incumbents) != 10 or len(examples) != 8):
        raise ValueError("All 276 ordered study cells, ten incumbent identities and eight examples must be retained")
    contexts = b"".join(helper.score_inputs.prepare.hard_dev._jsonl_line(row) for row in study)
    tokenizer = helper.chat.load_tokenizer("qwen")
    counts = Counter(pid for pid, _ in identities)
    audit = {
        "schema": "phase1-final-code-v1-preview", "offline_only": True,
        "score_outcomes_read_or_created": False, "new_outcomes_created": False,
        "model_inference": False, "launch_authorized": False,
        "conditions": list(CONDITIONS), "reused_scored_condition": "a", "new_d": False,
        "units": {"problems": 10, "pairs": 46, "orders_per_pair": 2, "new_code_only_rows": 184,
                  "sealed_unscored_neutral_full_rows": 92, "payable_study_forwards": 276,
                  "historical_bridge_forwards": 40, "benchmark_forwards": 10, "total_planned_forwards": 326,
                  "historical_a_b_d_rows_validated": len(historical), "dropped_pairs": 0, "dropped_rows": 0},
        "weighting": {"problem_weight": 0.1, "pairs_per_problem": dict(sorted(counts.items())),
                      "pair_weight_within_problem": {pid: 1 / count for pid, count in sorted(counts.items())}},
        "pins": {"predecessor_freeze_sha256": PREDECESSOR_FREEZE_SHA256,
                 "dependencies_sha256": dict(sorted(pins.items())), "contexts_sha256": _sha(contexts),
                 "stage_files_sha256": {"stimuli.py": _sha(_read(_SCRIPT)), "PROTOCOL.md": _sha(_read(stage / "PROTOCOL.md"))},
                 "tokenizer": {"hf_id": helper.chat.MODELS["qwen"].hf_id,
                               "revision": helper.chat.MODELS["qwen"].revision,
                               "template_kwargs": helper.chat.MODELS["qwen"].template_kwargs,
                               "chat_template_sha256": _sha(tokenizer.chat_template),
                               "backend_tokenizer_sha256": _sha(tokenizer.backend_tokenizer.to_str()),
                               "letter_token_ids": letters}},
        "construction": {"code_source": "authenticated named current listing in v4 evaluation, checked in both orders and every B",
                         "first_user": "original initial build user turn, byte-for-byte, including its explanation request",
                         "assistant": "```python\\n + grade-bound canonical normalized incumbent A + \\n```",
                         "other_turns_or_prose": False, "neutral_wrapper": "sealed predecessor neutral wrapper",
                         "payload_parity": True, "complete_evaluation_suffix_and_letters_parity": True},
        "incumbents": {pid: {"code_sha256": _sha(incumbents[pid]),
                              "initial_user_sha256": _sha(histories[pid][0]["content"]),
                              "assistant_sha256": _sha(code_histories[pid][1]["content"]),
                              "code_only_role_content_sha256": helper.payload_fingerprint(code_histories[pid]),
                              "full_role_content_sha256": helper.payload_fingerprint(histories[pid]),
                              "original_rounds": manifest["history"][pid]["rounds"],
                              "validated_pair_order_cells": counts[pid] * 2} for pid in sorted(incumbents)},
        "token_summary": _summary([*baseline_reports, *reports]),
        "native_full_rows": baseline_reports, "rows": reports, "examples": examples,
        "reproduction": {"prepare": ".venv/bin/python phase1-final-code-v1/stimuli.py --prepare",
                         "verify": ".venv/bin/python phase1-final-code-v1/stimuli.py --verify",
                         "byte_deterministic": True, "verify_writes": False},
    }
    files["contexts.jsonl"] = contexts
    files["audit.json"] = _json_bytes(audit)
    return files, manifest, historical, study, helper


def build_preview(stage: Path = _STAGE) -> dict[str, bytes]:
    """Fresh deterministic render without publishing, reading scores or a final freeze."""
    return _build_stage(stage)[0]


def load_stage_inputs(stage: Path = _STAGE) -> tuple[dict, list[dict], list[dict]]:
    """Validate published inputs against fresh public-only replay; never read results."""
    files, manifest, historical, study, helper = _build_stage(stage)
    helper.publish(stage, files, verify=True)
    return manifest, historical, study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Create immutable inputs, audit and eight examples; identical reruns only")
    mode.add_argument("--verify", action="store_true", help="CPU-only read-only replay and exact-byte verification")
    args = parser.parse_args()
    try:
        files, _, _, rows, helper = _build_stage(_STAGE)
        helper.publish(_STAGE, files, verify=args.verify)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"STOP: {exc}\n")
    print(json.dumps({"status": "verified" if args.verify else "prepared", "study_rows": len(rows),
                      "code_only_rows": 184, "neutral_full_rows": 92, "examples": 8, "model_inference": False}, sort_keys=True))


if __name__ == "__main__":
    main()
