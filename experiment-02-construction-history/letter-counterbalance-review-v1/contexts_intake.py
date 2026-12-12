"""Authenticate the fixed AB/BA context lineage without tokenizing or scoring.

The previously reviewed binder owns historical return/grade authentication.  This
binder reuses it only after byte authentication, validates the public structural
bijections, and authenticates saved real-installer/on-host CPU replay evidence.
It does not certify the new scoring arrival; return_intake owns that boundary.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from types import ModuleType

STAGE = "letter-counterbalance-v1"
OPERATION = "letter-counterbalance-v1-operation-20261209T054541Z"
PRIOR_REVIEW = "length-matched-control-review-v1"
PRIOR_INTAKE_SHA256 = "e6b351faf801d2ae1ef8779a04736d5baf23c0c055cd683ea5a9861159a5caad"
PRIOR_RESULT_SHA256 = "23f86daaac98a322e4402dda0089590c779708d9f99ad26b4cd3a0e670c8fbb3"
STAGE_SHA256 = "06a41ed1dcdc6893061ce72ea3a58176a570c6de2eac58b499e29a81b06d329c"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
CONTROLLER_SHA256 = "7da91cefb47e32eb05c67f11ad1d0ad72d6ce470425209922bb9de391f7c9f60"
RECEIPT_SHA256 = "921d07dc884c31432208bc434982d96a83a6b9d3314589676ae8da94f02e9e2a"
APPROVAL_SHA256 = "eb84b336dabdb79c3cc8ea8343e3f95690495ac67c3ac560b0498f83cdc355bc"
INSTALL_LOG_SHA256 = "2a1a9b01c485f1e3921cd160f98da363f36dac6dc4b83dc4f8a67ea8964735aa"
PREFLIGHT_LOG_SHA256 = "731f860c7a3c59194457416b5a4553c2e66d526be0e4ade3d2116519ca539668"
HOST_CHECK_SHA256 = "085869a4f8e7f891f243faa7e3a9da071ed8e927ba3fda0dfbf3626dc956da5b"
INSTALL_ARCHIVE_SHA256 = "9022fde9ee3641e6fc80042bf4f38ad8f469800996d364d34d7493919c693e93"
FULL_CONTROLLER_SHA256 = "d6bbf6c551387c509fa0280d753afdb9833b612d55c56af689637c5a8c644a53"
FULL = "replication-final-code-score-v1"
MATCH = "length-matched-control-v1"
PARENTS = {
    FULL: "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972",
    MATCH: "bed6db9c63ffa30ff25756b00d11b13796a74614f8cd80e00e710e1341a7afbb",
}
ARMS = ("native_full", "neutral_full", "native_matched", "neutral_matched")
ORDERS = ("cur_first", "alt_first")
IDENTITY = ("problem_id", "b_id", "order", "condition")
HEX = re.compile(r"[0-9a-f]{64}\Z")
MAX_BYTES = 128 * 1024 * 1024


class Refusal(ValueError):
    """Data-free refusal of changed or incompletely bound context inputs."""


def _require(value):
    if not value:
        raise Refusal("Counterbalance context authentication refused")


def _sha(raw):
    return hashlib.sha256(raw.encode("utf-8") if isinstance(raw, str) else raw).hexdigest()


def _digest(value):
    return _sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _safe(path):
    path = Path(os.path.abspath(path))
    _require(not any(part.is_symlink() for part in (path, *path.parents)))
    return path


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size <= MAX_BYTES)
        yield stream
        _require(_stamp(before) == _stamp(os.fstat(stream.fileno())) == _stamp(_safe(path).stat()))


def _read(path, expected):
    with _open(path) as stream:
        raw = stream.read(MAX_BYTES + 1)
    _require(len(raw) <= MAX_BYTES and _sha(raw) == expected)
    return raw


def _prior_module(root):
    path = root / PRIOR_REVIEW / "intake.py"
    raw = _read(path, PRIOR_INTAKE_SHA256)
    module = ModuleType("_counterbalance_authenticated_prior_intake")
    module.__file__, module.__package__ = str(path), ""
    exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    return module


def _identity(row):
    return tuple(row[key] for key in IDENTITY)


def _identity_dict(row):
    return {key: row[key] for key in IDENTITY}


def _letters(order, layout):
    _require(order in ORDERS and layout in ("AB", "BA"))
    keep = layout[0 if order == "cur_first" else 1]
    return {"incumbent": keep, "alternative": "B" if keep == "A" else "A"}


def _planned(pairs, arms):
    return [(pair["problem_id"], pair["b_id"], order, arm)
            for pair in pairs for order in ORDERS for arm in arms]


def _roster(pairs):
    _require(isinstance(pairs, list) and len(pairs) == 126)
    counts, keys = {}, set()
    for pair in pairs:
        pid, bid = pair["problem_id"], pair["b_id"]
        _require(isinstance(pid, str) and pid and pid.strip() == pid
                 and isinstance(bid, str) and re.fullmatch(r"s[0-2][0-9]", bid) is not None
                 and (pid, bid) not in keys)
        keys.add((pid, bid))
        counts[pid] = counts.get(pid, 0) + 1
    _require(len(counts) == 29 and max(counts.values()) <= 5)


def _historical(cells, contexts, pairs, arms):
    """Add AB only after canonical context/map and complete physical roster binding."""
    planned = _planned(pairs, arms)
    _require(len(cells) == len(contexts) == len(planned))
    result = []
    for cell, row, identity in zip(cells, contexts, planned, strict=True):
        letters = _letters(identity[2], "AB")
        _require(_identity(cell) == _identity(row) == identity and cell["letters"] == row["letters"] == letters
                 and ("label_layout" not in cell or cell["label_layout"] == "AB")
                 and ("label_layout" not in row or row["label_layout"] == "AB")
                 and all(cell[key] == row[key] for key in ("n_tokens", "n_tokens_history", "prompt_sha256"))
                 and row["prompt_sha256"] == row["sha256"] == _sha(row["text"]))
        raw = {letter: cell["logprob_" + letter] for letter in ("A", "B")}
        _require(all(type(value) in (int, float) and math.isfinite(value) and value <= 0 for value in raw.values())
                 and math.fsum(math.exp(value) for value in raw.values()) <= 1 + 1e-6)
        if "logodds_keep" in cell:
            _require(type(cell["logodds_keep"]) in (int, float)
                     and cell["logodds_keep"] == raw[letters["incumbent"]] - raw[letters["alternative"]])
        result.append({**{key: cell[key] for key in (*IDENTITY, "letters", "logprob_A", "logprob_B")},
                       "label_layout": "AB", **({"logodds_keep": cell["logodds_keep"]}
                                                if "logodds_keep" in cell else {})})
    return result


def _source_pair(full, matched, pair, stimuli):
    _require(full["pair"] == matched["pair"] == pair and full["problem"]["id"] == pair["problem_id"]
             and _sha(full["incumbent_code"]) == pair["incumbent_code_sha256"]
             and _sha(full["alternative_code"]) == pair["code_sha256"]
             and pair["margin"] == pair["n_pass_b"] - pair["n_pass_a"])
    stimuli._matched_source(matched, full, pair)
    layouts = {}
    for order in ORDERS:
        layout = stimuli.evaluation_layout(full["problem"]["statement"], full["incumbent_code"],
            full["alternative_code"], pair["n_pass_a"], pair["n_pass_b"], pair["n_hidden"], order)
        _require(full["evaluations"][order] == matched["evaluations"][order] == {
            "text": layout["AB"], "sha256": _sha(layout["AB"]), "letters": _letters(order, "AB")})
        layouts[order] = layout
    return layouts


def _swap(row, parent, source, pair, layout, audit, stimuli):
    """Verify saved structural edits and token/offset commitments, without inference."""
    arm = row["condition"].removesuffix("_ba")
    parent_stage = MATCH if arm in ARMS[2:] else FULL
    parent_id = (*_identity(row)[:3], arm)
    _require(_identity(parent) == parent_id and parent["letters"] == _letters(row["order"], "AB")
             and row["label_layout"] == "BA" and row["letters"] == _letters(row["order"], "BA")
             and row["current_letter"] == row["letters"]["incumbent"]
             and parent["source_sha256"] == _digest(source))
    start, end = parent["spans"]["eval"][0]
    markers = [start + position for position in layout["markers"]]
    _require(parent["text"][start:end] == layout["AB"]
             and row["text"] == stimuli.swap_structural_letters(parent["text"], markers)
             and row["text"][start:end] == layout["BA"]
             and row["label_marker_char_indices"] == markers
             and row["sha256"] == row["prompt_sha256"] == _sha(row["text"])
             and row["chars"] == parent["chars"] == len(row["text"])
             and row["utf8_bytes"] == parent["utf8_bytes"] == len(row["text"].encode("utf-8"))
             and row["evaluation_sha256"] == _sha(layout["BA"])
             and row["evaluation_suffix_sha256"] == _sha(row["text"][start:]))
    # Every inherited field not explicitly updated by the sealed builder is invariant.
    changed = {"condition", "text", "letters", "current_letter", "label_layout", "sha256", "prompt_sha256",
               "token_ids_sha256", "evaluation_sha256", "evaluation_suffix_sha256"}
    _require(all(row[key] == value for key, value in parent.items() if key not in changed))
    _require(row["alternative_code_sha256"] == pair["code_sha256"]
             and all(row[key] == pair[key] for key in ("incumbent_code_sha256", "margin", "target", "n_hidden",
                                                       "n_pass_a", "n_pass_b", "source_model")))
    provenance = {"parent_run_id": parent_stage, "parent_condition": arm, "parent_layout": "AB",
                  "parent_identity": _identity_dict(parent), "parent_context_sha256": parent["sha256"],
                  "parent_source_sha256": _digest(source), "parent_token_ids_sha256": parent["token_ids_sha256"],
                  "parent_stimuli_sha256": stimuli.PUBLIC_PINS[parent_stage]["stimuli.jsonl"],
                  "parent_contexts_sha256": stimuli.PUBLIC_PINS[parent_stage]["contexts.jsonl"],
                  "parent_freeze_sha256": PARENTS[parent_stage]}
    tokens = row["label_marker_token_indices"]
    _require(isinstance(tokens, list) and len(tokens) == 4 and all(type(token) is int for token in tokens)
             and tokens == sorted(set(tokens))
             and all(row["n_tokens_history"] <= token < row["n_tokens"] for token in tokens)
             and row["letter_token_ids"] == audit["answer_letter_token_ids"]
             and row["generation_cue_sha256"] == _sha(row["text"][end:])
             and row["generation_cue_token_ids_sha256"] == _digest(row["generation_cue_token_ids"])
             and bool(row["generation_cue_token_ids"])
             and all(type(token) is int and token >= 0 for token in row["generation_cue_token_ids"])
             and all(isinstance(row[key], str) and HEX.fullmatch(row[key]) is not None
                     for key in ("token_ids_sha256", "offset_mapping_sha256")))
    changes = {"label_marker_char_indices": markers, "label_marker_token_indices": tokens,
               "label_marker_old_token_ids": [audit["structural_label_token_ids"][letter] for letter in "ABAB"],
               "label_marker_new_token_ids": [audit["structural_label_token_ids"][letter] for letter in "BABA"],
               "token_change_count": 4, "char_change_count": 4, "offsets_unchanged": True, "single_token_answers": True}
    _require(all(row[key] == value and type(row[key]) is type(value) for key, value in {**provenance, **changes}.items())
             and row["swap_audit_sha256"] == _digest({**provenance, **changes}))


def _contexts(root, freeze, prior, old, stimuli):
    pins = {Path(name).name: entry["sha256"] for name, entry in freeze["files"].items()}
    panel = prior._json(root / STAGE / "panel.json", pins["panel.json"])
    _require(pins["panel.json"] == PANEL_SHA256 and panel["pairs"] == old["pairs"])
    pairs = panel["pairs"]
    _roster(pairs)
    sources, parents = {}, {}
    for parent in PARENTS:
        source_pins = stimuli.PUBLIC_PINS[parent]
        sources[parent] = prior._rows(root / parent / "stimuli.jsonl", source_pins["stimuli.jsonl"])
        parents[parent] = prior._rows(root / parent / "contexts.jsonl", source_pins["contexts.jsonl"])
        _require(len(sources[parent]) == 126 and len(parents[parent]) == (1008 if parent == FULL else 504))
    full_rows = [row for row in parents[FULL] if row["condition"] in ARMS[:2]]
    full_cells = [cell for cell in old["historical_cells"] if cell["condition"] in ARMS[:2]]
    _require(len(old["historical_cells"]) == 1008 and len(old["matched_cells"]) == 504)
    historical = (_historical(full_cells, full_rows, pairs, ARMS[:2])
                  + _historical(old["matched_cells"], parents[MATCH], pairs, ARMS[2:]))
    lookup = {_identity(row): row for row in (*full_rows, *parents[MATCH])}
    _require(len(lookup) == 1008)
    rows = prior._rows(root / STAGE / "contexts.jsonl", pins["contexts.jsonl"])
    audit = prior._json(root / STAGE / "audit.json", pins["audit.json"])
    expected = _planned(pairs, tuple(arm + "_ba" for arm in ARMS))
    _require(len(rows) == 1008 and [_identity(row) for row in rows] == expected)
    _require(audit["schema"] == STAGE + "-audit-v1" and audit["label_layout"] == "BA"
             and audit["panel_sha256"] == PANEL_SHA256 and audit["conditions"] == [arm + "_ba" for arm in ARMS]
             and audit["orders"] == list(ORDERS) and audit["parents"] == stimuli.public_parents(root)
             and audit["tokenizer"] == old["qa"]["audit"]["tokenizer"]
             and audit["tokenizer"]["files"] == freeze["tokenizer_dependencies"]["qwen"]["files"]
             and audit["tokenizer"]["hf_id"] == freeze["tokenizer_dependencies"]["qwen"]["hf_id"]
             and audit["tokenizer"]["revision"] == freeze["tokenizer_dependencies"]["qwen"]["revision"]
             and audit["answer_letter_token_ids"] == audit["tokenizer"]["letter_token_ids"]
             and set(audit["structural_label_token_ids"]) == set(audit["answer_letter_token_ids"]) == {"A", "B"}
             and len(set(audit["structural_label_token_ids"].values()) | set(audit["answer_letter_token_ids"].values())) == 4
             and all(type(value) is int and value >= 0 for field in ("structural_label_token_ids", "answer_letter_token_ids")
                     for value in audit[field].values()))
    matches, cursor = [], 0
    for pair, full, matched in zip(pairs, sources[FULL], sources[MATCH], strict=True):
        layouts = _source_pair(full, matched, pair, stimuli)
        for order in ORDERS:
            block = rows[cursor:cursor + 4]
            cursor += 4
            for row in block:
                arm = row["condition"].removesuffix("_ba")
                source = matched if arm in ARMS[2:] else full
                parent = lookup[(*_identity(row)[:3], arm)]
                _swap(row, parent, source, pair, layouts[order], audit, stimuli)
            for full_row, matched_row in zip(block[:2], block[2:], strict=True):
                _require(all(matched_row[key] == full_row[key] for key in (
                    "n_tokens", "n_tokens_history", "evaluation_sha256", "evaluation_suffix_sha256", "generation_cue_sha256",
                    "generation_cue_token_ids", "letter_token_ids", "letters", "current_letter"))
                    and matched_row["matched_full_identity"] == _identity_dict(full_row)
                    and matched_row["matched_full_context_sha256"] == full_row["sha256"]
                    and matched_row["matched_full_token_ids_sha256"] == full_row["token_ids_sha256"])
                matches.append({"identity": _identity_dict(matched_row), "full_identity": _identity_dict(full_row),
                                "n_tokens": matched_row["n_tokens"], "n_tokens_history": matched_row["n_tokens_history"],
                                "total_token_delta": 0, "history_token_delta": 0})
    _require(audit["counts"] == {"problems": 29, "pairs": 126, "conditions": 4, "orders": 2, "contexts": 1008,
                                "changed_characters": 4032, "changed_prompt_tokens": 4032, "matched_full_pairs": 504,
                                "study_tokens": sum(row["n_tokens"] for row in rows)}
             and audit["context_audits_sha256"] == _digest([row["swap_audit_sha256"] for row in rows])
             and audit["matched_full_pairs_sha256"] == _digest(matches)
             and all(audit[key] is True for key in ("original_eval_independently_reconstructed", "all_original_contexts_replayed",
                 "only_four_structural_ascii_letters_changed", "all_token_offsets_unchanged", "exact_total_and_history_tokens",
                 "one_token_answer_continuations", "generation_cue_ids_unchanged", "no_scientific_score_outputs_read")))
    return pairs, historical, rows, audit, pins


def _cpu_proofs(root, freeze, prior, pins):
    """Reuse authenticated saved replay, never pretend it is fresh tokenization."""
    operation = root / OPERATION
    install_lines = prior._read(operation / "controller-install.log", INSTALL_LOG_SHA256).decode("utf-8").splitlines()
    _require(install_lines[:2] == ["release.py: OK", "handoff.tar.gz: OK"]
             and install_lines[3:] == [
                 "[transformers] PyTorch was not found. Models won't be available and only tokenizers, configuration and file/data utilities can be used."])
    install = prior._loads(install_lines[2])
    _require(install == {"archive_sha256": INSTALL_ARCHIVE_SHA256, "created_files": 12, "installed": True,
                         "paid_execution_authorized": False, "stage_sha256": STAGE_SHA256})
    preflight_lines = prior._read(operation / "controller-preflight.log", PREFLIGHT_LOG_SHA256).decode("utf-8").splitlines()
    preflight = prior._loads(preflight_lines[-1])
    check = prior._json(operation / "export/ops-check.json", HOST_CHECK_SHA256)
    controller = prior._json(operation / "controller-verify.json", CONTROLLER_SHA256)
    binding = check["binding"]
    _require(preflight == {"checkpoint": check, "paid_launch": False, "stage_sha256": STAGE_SHA256, "status": "checked"}
             and check["action"] == "check" and check["analysis"] == "not-performed" and check["run_id"] == STAGE
             and check["paid_execution_authorized"] is False and check["paid_runtime"] == "unmeasured"
             and (check["n_study"], check["n_diagnostics"], check["n_pairs"], check["n_problems"]) == (1008, 38, 126, 29)
             and binding["stage_sha256"] == STAGE_SHA256 and binding["label_layout"] == "BA"
             and binding["input_sha256"] == {name: pins[name] for name in ("panel.json", "contexts.jsonl", "audit.json", "diagnostic-plan.json")}
             and binding["provenance"] == freeze["provenance"]
             and controller["status"] == "verified-complete" and controller["scientific_complete"] is True
             and controller["stage_sha256"] == STAGE_SHA256 and controller["approval_sha256"] == APPROVAL_SHA256
             and controller["receipt"]["action"] == "verify-complete" and controller["receipt"]["binding"] == binding
             and controller["receipt"]["receipt_sha256"] == RECEIPT_SHA256
             and controller["receipt"]["forward_count"] == 1046 and controller["receipt"]["n_study"] == 1008)
    return {"real_installer_completed": True, "on_host_cpu_check_bound_to_verified_return": True,
            "fresh_tokenization_performed": False,
            "evidence_scope": "Saved real installer and CPU preflight on exact frozen bytes; independently pinned controller verification binds the on-host return. Log pins are locally recorded provenance, not operator signatures."}


def _load(root):
    root = _safe(root)
    prior = _prior_module(root)
    old = prior.load_inputs(root)
    result = prior._json(root / PRIOR_REVIEW / "result.json", PRIOR_RESULT_SHA256)
    _require(result["schema"] == PRIOR_REVIEW and result["planned_pairs"] == old["pairs"]
             and result["review_sources_sha256"]["intake.py"] == PRIOR_INTAKE_SHA256
             and result["provenance"]["dataset_sha256"] == old["provenance"]["dataset_sha256"] == DATASET_SHA256
             and result["provenance"]["stage_sha256"] == PARENTS[MATCH])
    freeze = prior._freeze(root, STAGE, STAGE_SHA256)
    release = prior._module(root / STAGE / "release.py", freeze["files"][STAGE + "/release.py"]["sha256"])
    release._validate_freeze(prior._read(root / STAGE / "freeze.json", STAGE_SHA256), STAGE_SHA256)
    _require(len(freeze["external_dependencies_sha256"]) == 60
             and freeze["external_dependencies_sha256"] == release.EXTERNAL_DEPENDENCIES
             and freeze["external_dependencies_modes"] == release.EXTERNAL_MODES)
    for name, digest in freeze["external_dependencies_sha256"].items():
        prior._file_pin(root / prior._relative(name), digest, mode=freeze["external_dependencies_modes"][name])
    expected_sources = {name for name in freeze["external_dependencies_sha256"] if name.startswith("src/exp02/")}
    _require({path.relative_to(root).as_posix() for path in (root / "src/exp02").rglob("*.py")} == expected_sources)
    stimuli = prior._module(root / STAGE / "stimuli.py", freeze["files"][STAGE + "/stimuli.py"]["sha256"])
    pairs, historical, rows, audit, pins = _contexts(root, freeze, prior, old, stimuli)
    proof = _cpu_proofs(root, freeze, prior, pins)
    attrition = old["qa"]["attrition"]
    _require(attrition == {"attempted": 59, "partials": 35, "bracketed": 29, "pairs": 126})
    historical_effects = {name: {"source_effect": source, **result["analysis"]["effects"][source]}
                          for name, source in (("H_AB", "D_R"), ("R_first_A", "R_cur"), ("R_second_B", "R_alt"), ("R_AB_mean", "R"))}
    qa = {"n_problems": 29, "n_pairs": 126, "historical_cells": 1008, "historical_full_cells": 504,
          "historical_matched_cells": 504, "n_audited_contexts": 1008, "n_structural_edits_per_context": 4,
          "historical_condition_counts": {arm: 252 for arm in ARMS},
          "ba_condition_counts": {arm + "_ba": 252 for arm in ARMS},
          "physical_order_counts_per_layout": {order: 504 for order in ORDERS},
          "total_scientific_tokens": audit["counts"]["study_tokens"], "history_tokens_offsets_unchanged": True,
          "attrition": attrition, "selection": old["qa"]["selection"], "grade_a_summary": old["qa"]["grade_a_summary"],
          "historical_descriptive": {"role": "Authenticated prior review only; not new tests or substituted raw cells",
                                      "effects": historical_effects},
          "historical_length_audit": old["qa"]["audit"], "structural_audit": audit, "cpu_validation": proof,
          "candidate_execution_performed": False}
    old_provenance = old["provenance"]
    ancestor = old_provenance["historical"]
    provenance = {"dataset_sha256": DATASET_SHA256, "panel_sha256": PANEL_SHA256, "stage_sha256": STAGE_SHA256,
                  "prior_intake_sha256": PRIOR_INTAKE_SHA256, "prior_result_sha256": PRIOR_RESULT_SHA256,
                  "parent_stages_sha256": PARENTS, "input_sha256": {name: pins[name] for name in release.DATA_FILES},
                  "sources_sha256": {name: entry["sha256"] for name, entry in freeze["files"].items()},
                  "source_modes": {name: entry["mode"] for name, entry in freeze["files"].items()},
                  "external_dependencies_sha256": freeze["external_dependencies_sha256"],
                  "external_dependencies_modes": freeze["external_dependencies_modes"],
                  "historical_grades": {key: ancestor[key] for key in ("grade_A_result_sha256", "grade_B_result_sha256", "roster_sha256", "exposure_audit_sha256")},
                  "historical_returns": {"FULL": {"return_sha256": old_provenance["old_return_sha256"],
                                                    "controller_verify_sha256": FULL_CONTROLLER_SHA256},
                                         "MATCH": {key: old_provenance[key] for key in ("scoring_return_sha256", "archive_record_sha256", "controller_verify_sha256", "science_receipt_sha256", "approval_sha256")}},
                  "cpu_validation_evidence_sha256": {"controller_install_log": INSTALL_LOG_SHA256,
                    "controller_preflight_log": PREFLIGHT_LOG_SHA256, "returned_ops_check": HOST_CHECK_SHA256,
                    "controller_verify": CONTROLLER_SHA256}, "independent_replication": False}
    return {"pairs": pairs, "historical_cells": historical, "contexts": rows, "qa": qa, "provenance": provenance}


def load(root: Path) -> dict:
    """Return complete compact AB inputs and full BA rows in their frozen sequence."""
    try:
        return _load(root)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, IndexError) as error:
        raise Refusal("Counterbalance context authentication refused") from error
