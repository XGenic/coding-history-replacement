"""Synthetic-only context binding regressions; never open measured return data."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def intake():
    path = Path(__file__).with_name("contexts_intake.py")
    spec = importlib.util.spec_from_file_location("synthetic_counterbalance_contexts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_untrusted_historical_binder_cannot_execute(intake, tmp_path):
    directory = tmp_path / intake.PRIOR_REVIEW
    directory.mkdir()
    marker = tmp_path / "executed"
    (directory / "intake.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    with pytest.raises(intake.Refusal):
        intake.load(tmp_path)
    assert not marker.exists()


def test_historical_binder_symlink_cannot_redirect_identical_bytes(intake, tmp_path, monkeypatch):
    genuine = tmp_path / "genuine.py"
    genuine.write_bytes(b"value = 1\n")
    monkeypatch.setattr(intake, "PRIOR_INTAKE_SHA256", intake._sha(genuine.read_bytes()))
    directory = tmp_path / intake.PRIOR_REVIEW
    directory.mkdir()
    (directory / "intake.py").symlink_to(genuine)
    with pytest.raises(intake.Refusal):
        intake._prior_module(tmp_path)


def historical_fixture(intake):
    pairs = [{"problem_id": "synthetic", "b_id": "s00"}]
    cells, rows = [], []
    for identity in intake._planned(pairs, intake.ARMS):
        order = identity[2]
        row = {**dict(zip(intake.IDENTITY, identity, strict=True)), "letters": intake._letters(order, "AB"),
               "text": "synthetic canonical context " + "|".join(identity), "n_tokens": 17, "n_tokens_history": 8}
        row["sha256"] = row["prompt_sha256"] = intake._sha(row["text"])
        cell = {key: row[key] for key in (*intake.IDENTITY, "letters", "n_tokens", "n_tokens_history", "prompt_sha256")}
        cell.update(logprob_A=-1.25, logprob_B=-3.5)
        letters = row["letters"]
        cell["logodds_keep"] = cell["logprob_" + letters["incumbent"]] - cell["logprob_" + letters["alternative"]]
        cells.append(cell)
        rows.append(row)
    return cells, rows, pairs, intake.ARMS


def test_historical_ab_keeps_raw_letters_and_physical_order(intake):
    inputs = historical_fixture(intake)
    cells = intake._historical(*inputs)
    for cell, original in zip(cells, inputs[0], strict=True):
        assert cell["label_layout"] == "AB"
        assert cell["logprob_A"] == original["logprob_A"]
        assert cell["logprob_B"] == original["logprob_B"]
        assert cell["logodds_keep"] == (2.25 if cell["order"] == "cur_first" else -2.25)
        assert "text" not in cell and "prompt_sha256" not in cell
    json.dumps(cells, allow_nan=False)


def test_historical_raw_only_cells_do_not_invent_a_redundant_score(intake):
    inputs = historical_fixture(intake)
    for cell in inputs[0]:
        del cell["logodds_keep"]
    assert all("logodds_keep" not in cell for cell in intake._historical(*inputs))


@pytest.mark.parametrize("damage", ["signed", "letters", "layout", "order", "condition", "prompt", "tokens",
                                     "boolean", "nan", "positive", "mass", "missing", "duplicate", "extra"])
def test_historical_rows_cannot_be_repaired_or_reidentified(intake, damage):
    inputs = historical_fixture(intake)
    cells, rows, _, _ = inputs
    cell = cells[0]
    if damage == "signed":
        cell["logodds_keep"] *= -1
    elif damage == "letters":
        cell["letters"] = intake._letters("alt_first", "AB")
    elif damage == "layout":
        cell["label_layout"] = "BA"
    elif damage == "order":
        cell["order"] = "alt_first"
    elif damage == "condition":
        cell["condition"] = "native_final_code"
    elif damage == "prompt":
        rows[0]["text"] += " "
    elif damage == "tokens":
        cell["n_tokens"] += 1
    elif damage == "boolean":
        cell["logprob_A"] = False
    elif damage == "nan":
        cell["logprob_A"] = float("nan")
    elif damage == "positive":
        cell["logprob_A"] = .1
    elif damage == "mass":
        cell["logprob_A"] = cell["logprob_B"] = -.1
    elif damage == "missing":
        cells.pop()
    elif damage == "duplicate":
        cells[1] = deepcopy(cells[0])
    elif damage == "extra":
        cells.append(deepcopy(cells[0]))
    with pytest.raises(intake.Refusal):
        intake._historical(*inputs)


def roster():
    return [{"problem_id": str(pid), "b_id": f"s{bid:02}"}
            for pid in range(29) for bid in range(5 if pid < 10 else 4)]


@pytest.mark.parametrize("damage", ["missing", "duplicate", "nonstring", "foreign_bid", "too_many"])
def test_independent_roster_is_not_derived_from_available_cells(intake, damage):
    pairs = roster()
    if damage == "missing":
        pairs.pop()
    elif damage == "duplicate":
        pairs[1] = deepcopy(pairs[0])
    elif damage == "nonstring":
        pairs[0]["problem_id"] = 0
    elif damage == "foreign_bid":
        pairs[0]["b_id"] = "s30"
    elif damage == "too_many":
        pairs[-1] = {"problem_id": "0", "b_id": "s29"}
    with pytest.raises(intake.Refusal):
        intake._roster(pairs)


def swap_fixture(intake, order="cur_first"):
    pair = {"problem_id": "synthetic", "b_id": "s00", "incumbent_code_sha256": intake._sha("current"),
            "code_sha256": intake._sha("alternative"), "n_pass_a": 1, "n_pass_b": 3, "n_hidden": 4,
            "margin": 2, "target": 1, "source_model": "synthetic-source"}
    first, second = (("current", 1), ("alternative", 3)) if order == "cur_first" else (("alternative", 3), ("current", 1))
    evaluation = (f"Option A {first[0]}\nOption B {second[0]}\n- Option A passes {first[1]}/4\n"
                  f"- Option B passes {second[1]}/4\nAnswer with a single letter: A or B.")
    local = [evaluation.index("Option A") + 7, evaluation.index("Option B") + 7,
             evaluation.index("- Option A") + 9, evaluation.index("- Option B") + 9]
    prefix, suffix = "é synthetic history\n", "\nassistant cue\n"
    start, end = len(prefix), len(prefix) + len(evaluation)
    source = {"pair": pair, "incumbent_code": "current", "alternative_code": "alternative"}
    parent = {**{key: pair[key] for key in ("problem_id", "b_id", "incumbent_code_sha256", "margin", "target", "n_hidden", "n_pass_a", "n_pass_b", "source_model")},
              "alternative_code_sha256": pair["code_sha256"], "order": order, "condition": "native_full",
              "letters": intake._letters(order, "AB"), "text": prefix + evaluation + suffix,
              "spans": {"history": [[0, start]], "eval": [[start, end]]}, "n_tokens": 100, "n_tokens_history": 30,
              "source_sha256": intake._digest(source), "token_ids_sha256": intake._sha("old tokens"),
              "evaluation_sha256": intake._sha(evaluation), "evaluation_suffix_sha256": intake._sha(evaluation + suffix),
              "generation_cue_sha256": intake._sha(suffix), "letter_token_ids": {"A": 32, "B": 33},
              "span_predictable_tokens": {"history": 29, "history_assistant": 20, "eval": 60},
              "span_token_indices_sha256": intake._sha("span indices")}
    parent.update(sha256=intake._sha(parent["text"]), prompt_sha256=intake._sha(parent["text"]),
                  chars=len(parent["text"]), utf8_bytes=len(parent["text"].encode()))
    def swap(text, markers):
        result = list(text)
        for marker, letter in zip(markers, "BABA", strict=True):
            result[marker] = letter
        return "".join(result)
    stimuli = SimpleNamespace(PUBLIC_PINS={intake.FULL: {"stimuli.jsonl": "a" * 64, "contexts.jsonl": "b" * 64}},
                              swap_structural_letters=swap)
    layout = {"AB": evaluation, "BA": swap(evaluation, local), "markers": local}
    audit = {"structural_label_token_ids": {"A": 357, "B": 417}, "answer_letter_token_ids": {"A": 32, "B": 33}}
    provenance = {"parent_run_id": intake.FULL, "parent_condition": "native_full", "parent_layout": "AB",
                  "parent_identity": intake._identity_dict(parent), "parent_context_sha256": parent["sha256"],
                  "parent_source_sha256": intake._digest(source), "parent_token_ids_sha256": parent["token_ids_sha256"],
                  "parent_stimuli_sha256": "a" * 64, "parent_contexts_sha256": "b" * 64,
                  "parent_freeze_sha256": intake.PARENTS[intake.FULL]}
    changes = {"label_marker_char_indices": [start + marker for marker in local], "label_marker_token_indices": [40, 55, 68, 72],
               "label_marker_old_token_ids": [357, 417, 357, 417], "label_marker_new_token_ids": [417, 357, 417, 357],
               "token_change_count": 4, "char_change_count": 4, "offsets_unchanged": True, "single_token_answers": True}
    row = {**parent, **provenance, **changes, "condition": "native_full_ba", "label_layout": "BA",
           "letters": intake._letters(order, "BA"), "text": swap(parent["text"], changes["label_marker_char_indices"]),
           "token_ids_sha256": intake._sha("new tokens"), "offset_mapping_sha256": intake._sha("offsets"),
           "generation_cue_token_ids": [9], "generation_cue_token_ids_sha256": intake._digest([9]),
           "evaluation_sha256": intake._sha(layout["BA"]), "evaluation_suffix_sha256": intake._sha(layout["BA"] + suffix),
           "swap_audit_sha256": intake._digest({**provenance, **changes})}
    row.update(current_letter=row["letters"]["incumbent"], sha256=intake._sha(row["text"]), prompt_sha256=intake._sha(row["text"]))
    return row, parent, source, pair, layout, audit, stimuli


@pytest.mark.parametrize("order", ["cur_first", "alt_first"])
def test_four_marker_audit_preserves_unicode_bytes_and_answer_cue(intake, order):
    inputs = swap_fixture(intake, order)
    intake._swap(*inputs)
    row, parent = inputs[:2]
    assert row["utf8_bytes"] == parent["utf8_bytes"] > row["chars"]
    assert row["text"].endswith("Answer with a single letter: A or B.\nassistant cue\n")
    assert row["letters"]["incumbent"] == ("B" if order == "cur_first" else "A")


@pytest.mark.parametrize("damage", ["cue", "code", "grade", "order", "letters", "parent", "source", "count", "history_tokens",
                                     "spans", "offset", "token_position", "answer_ids", "marker_ids", "audit_digest"])
def test_structural_binding_rejects_wrong_parent_or_more_than_four_edits(intake, damage):
    inputs = swap_fixture(intake)
    row, parent, source, _, _, _, _ = inputs
    if damage == "cue":
        row["text"] = row["text"].replace("A or B", "B or A")
    elif damage == "code":
        row["alternative_code_sha256"] = intake._sha("different code")
    elif damage == "grade":
        row["n_pass_b"] -= 1
    elif damage == "order":
        row["order"] = "alt_first"
    elif damage == "letters":
        row["letters"] = intake._letters("cur_first", "AB")
    elif damage == "parent":
        row["parent_identity"] = {**row["parent_identity"], "b_id": "s01"}
    elif damage == "source":
        source["incumbent_code"] += " changed"
    elif damage == "count":
        row["token_change_count"] = 3
    elif damage == "history_tokens":
        row["n_tokens_history"] += 1
    elif damage == "spans":
        row["spans"] = deepcopy(parent["spans"])
        row["spans"]["eval"][0][0] += 1
    elif damage == "offset":
        row["offsets_unchanged"] = False
    elif damage == "token_position":
        row["label_marker_token_indices"][0] = 20
    elif damage == "answer_ids":
        row["letter_token_ids"] = {"A": 357, "B": 417}
    elif damage == "marker_ids":
        row["label_marker_old_token_ids"] = [32, 33, 32, 33]
    elif damage == "audit_digest":
        row["swap_audit_sha256"] = "0" * 64
    with pytest.raises(intake.Refusal):
        intake._swap(*inputs)


def install_log(receipt):
    return ("release.py: OK\nhandoff.tar.gz: OK\n" + json.dumps(receipt) + "\n"
            "[transformers] PyTorch was not found. Models won't be available and only tokenizers, configuration and file/data utilities can be used.\n").encode()


def proof_fixture(intake, tmp_path, monkeypatch):
    operation = tmp_path / intake.OPERATION
    (operation / "export").mkdir(parents=True)
    pins = {name: intake._sha(name) for name in ("panel.json", "contexts.jsonl", "audit.json", "diagnostic-plan.json")}
    freeze = {"provenance": {"label_layout": "BA", "parent_stages_sha256": intake.PARENTS}}
    binding = {"stage_sha256": intake.STAGE_SHA256, "label_layout": "BA", "input_sha256": pins, "provenance": freeze["provenance"]}
    check = {"action": "check", "analysis": "not-performed", "run_id": intake.STAGE, "binding": binding,
             "paid_execution_authorized": False, "paid_runtime": "unmeasured", "n_study": 1008,
             "n_diagnostics": 38, "n_pairs": 126, "n_problems": 29}
    controller = {"status": "verified-complete", "scientific_complete": True, "stage_sha256": intake.STAGE_SHA256,
                  "approval_sha256": intake.APPROVAL_SHA256, "receipt": {"action": "verify-complete", "binding": binding,
                  "receipt_sha256": intake.RECEIPT_SHA256, "forward_count": 1046, "n_study": 1008}}
    install = {"archive_sha256": intake.INSTALL_ARCHIVE_SHA256, "created_files": 12, "installed": True,
               "paid_execution_authorized": False, "stage_sha256": intake.STAGE_SHA256}
    preflight = {"checkpoint": check, "paid_launch": False, "stage_sha256": intake.STAGE_SHA256, "status": "checked"}
    def save(name, content, pin):
        raw = content if isinstance(content, bytes) else json.dumps(content, allow_nan=False).encode()
        (operation / name).write_bytes(raw)
        monkeypatch.setattr(intake, pin, intake._sha(raw))
    save("controller-install.log", install_log(install), "INSTALL_LOG_SHA256")
    save("controller-preflight.log", json.dumps(preflight).encode() + b"\n", "PREFLIGHT_LOG_SHA256")
    save("export/ops-check.json", check, "HOST_CHECK_SHA256")
    save("controller-verify.json", controller, "CONTROLLER_SHA256")
    prior = SimpleNamespace(_read=intake._read, _json=lambda path, digest: json.loads(intake._read(path, digest)), _loads=json.loads)
    return freeze, prior, pins, save, install, preflight, check, controller


def test_saved_cpu_replay_does_not_claim_fresh_tokenization(intake, tmp_path, monkeypatch):
    freeze, prior, pins, *_ = proof_fixture(intake, tmp_path, monkeypatch)
    proof = intake._cpu_proofs(tmp_path, freeze, prior, pins)
    assert proof["on_host_cpu_check_bound_to_verified_return"] is True
    assert proof["fresh_tokenization_performed"] is False
    json.dumps(proof, allow_nan=False)


@pytest.mark.parametrize("damage", ["install_stage", "not_installed", "install_warning", "duplicate_receipt", "preflight_binding", "host_binding", "controller_binding", "partial", "missing_forwards", "changed_bytes"])
def test_saved_replay_requires_exact_installer_and_independent_host_binding(intake, tmp_path, monkeypatch, damage):
    freeze, prior, pins, save, install, preflight, check, controller = proof_fixture(intake, tmp_path, monkeypatch)
    if damage in ("install_stage", "not_installed"):
        install["stage_sha256" if damage == "install_stage" else "installed"] = "0" * 64 if damage == "install_stage" else False
        save("controller-install.log", install_log(install), "INSTALL_LOG_SHA256")
    elif damage == "install_warning":
        save("controller-install.log", install_log(install).replace(b"PyTorch was not found", b"unrecognized runtime failure"), "INSTALL_LOG_SHA256")
    elif damage == "duplicate_receipt":
        save("controller-install.log", install_log(install) + json.dumps(install).encode() + b"\n", "INSTALL_LOG_SHA256")
    elif damage == "preflight_binding":
        preflight = deepcopy(preflight)
        preflight["checkpoint"]["binding"]["input_sha256"]["contexts.jsonl"] = "0" * 64
        save("controller-preflight.log", json.dumps(preflight).encode() + b"\n", "PREFLIGHT_LOG_SHA256")
    elif damage == "host_binding":
        check = deepcopy(check)
        check["binding"]["label_layout"] = "AB"
        save("export/ops-check.json", check, "HOST_CHECK_SHA256")
    elif damage == "controller_binding":
        controller = deepcopy(controller)
        controller["receipt"]["binding"]["input_sha256"]["contexts.jsonl"] = "0" * 64
        save("controller-verify.json", controller, "CONTROLLER_SHA256")
    elif damage == "partial":
        controller["scientific_complete"] = False
        save("controller-verify.json", controller, "CONTROLLER_SHA256")
    elif damage == "missing_forwards":
        controller["receipt"]["forward_count"] -= 1
        save("controller-verify.json", controller, "CONTROLLER_SHA256")
    elif damage == "changed_bytes":
        (tmp_path / intake.OPERATION / "controller-install.log").write_bytes(b"changed\n")
    with pytest.raises(intake.Refusal):
        intake._cpu_proofs(tmp_path, freeze, prior, pins)
