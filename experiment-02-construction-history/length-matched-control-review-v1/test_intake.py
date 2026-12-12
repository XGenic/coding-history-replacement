"""Synthetic binding regressions; no real returns, tokenizers or private suites."""
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest


@pytest.fixture
def intake():
    path = Path(__file__).with_name("intake.py")
    spec = importlib.util.spec_from_file_location("synthetic_length_control_intake", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))
    return sha(encoded(value))


def test_historical_binder_is_authenticated_before_execution(intake, tmp_path):
    directory = tmp_path / intake.OLD_REVIEW
    directory.mkdir()
    marker = tmp_path / "executed"
    (directory / "intake.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    with pytest.raises(intake.Refusal):
        intake.load_inputs(tmp_path)
    assert not marker.exists()


@pytest.mark.parametrize("raw", [b'{"key":1,"key":2}', b'{"key":NaN}', b'{"key":Infinity}', b'{"key":1e999}'])
def test_ambiguous_or_nonfinite_json_cannot_be_bound(intake, raw):
    with pytest.raises(intake.Refusal):
        intake._loads(raw)


def test_same_descriptor_stream_detects_changed_bytes(intake, tmp_path):
    path = tmp_path / "rows.jsonl"
    original = b'{"key":"first"}\n{"key":"second"}\n'
    path.write_bytes(original)
    rows = intake._raw_rows(path, sha(original))
    assert next(rows)[1] == {"key": "first"}
    path.write_bytes(original.replace(b"second", b"edited"))
    with pytest.raises(intake.Refusal):
        list(rows)


def test_frozen_mode_cannot_change_under_identical_payload_bytes(intake, tmp_path):
    path = tmp_path / "program.py"
    path.write_bytes(b"pass\n")
    path.chmod(0o755)
    with pytest.raises(intake.Refusal):
        intake._file_pin(path, sha(b"pass\n"), size=5, mode=0o644)


def make_return(intake, tmp_path, monkeypatch):
    exported = tmp_path / "export"
    common = {"run_id": intake.STAGE, "stage_sha256": intake.STAGE_SHA256,
              "boot_id": "synthetic-boot", "token": "a" * 32}
    for name in intake.EXPORT_FILES - {"export-manifest.json", "public-output.sha256"}:
        save(exported / name, {"synthetic_file": name})
    approval = (exported / "ops-approval.json").read_bytes()
    (tmp_path / "approval.json").write_bytes(approval)
    monkeypatch.setattr(intake, "APPROVAL_SHA256", sha(approval))
    monkeypatch.setattr(intake, "RECEIPT_SHA256", sha((exported / "science/receipt.json").read_bytes()))
    members = {name: sha((exported / name).read_bytes()) for name in intake.EXPORT_FILES
               if name not in {"export-manifest.json", "public-output.sha256"}}
    manifest = {**common, "files_sha256": members, "completion_claim": True,
                "missing_scientific_files": [], "approval_sha256": intake.APPROVAL_SHA256}
    save(exported / "export-manifest.json", manifest)
    hashes = {**members, "export-manifest.json": sha(encoded(manifest))}
    (exported / "public-output.sha256").write_bytes(
        "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)).encode())
    archive = tmp_path / "public-export.tar"
    with tarfile.open(archive, "w", format=tarfile.USTAR_FORMAT) as bundle:
        bundle.add(exported / "science", arcname="science", recursive=False)
        for name in sorted(intake.EXPORT_FILES):
            bundle.add(exported / name, arcname=name, recursive=False)
    monkeypatch.setattr(intake, "RETURN_SHA256", sha(archive.read_bytes()))
    record = {**common, "sha256": intake.RETURN_SHA256, "size": archive.stat().st_size,
              "approval_sha256": intake.APPROVAL_SHA256, "archive": archive.name, "completion_claim": True}
    monkeypatch.setattr(intake, "ARCHIVE_RECORD_SHA256", save(tmp_path / "archive.json", record))
    return exported


@pytest.mark.parametrize("damage", ["extraction", "tar", "approval", "archive_record", "receipt_pin", "extra", "symlink", "self_signed"])
def test_independent_return_is_not_replaced_by_local_self_checks(intake, tmp_path, monkeypatch, damage):
    exported = make_return(intake, tmp_path, monkeypatch)
    hashes, record = intake._archive(tmp_path)
    assert hashes["science/scores.jsonl"] == sha((exported / "science/scores.jsonl").read_bytes())
    assert record["sha256"] == intake.RETURN_SHA256
    if damage == "extraction":
        (exported / "science/scores.jsonl").write_bytes(b"changed\n")
    elif damage == "tar":
        with (tmp_path / "public-export.tar").open("ab") as handle:
            handle.write(b"changed")
    elif damage == "approval":
        (tmp_path / "approval.json").write_bytes(b"replacement\n")
    elif damage == "archive_record":
        record = json.loads((tmp_path / "archive.json").read_bytes())
        record["completion_claim"] = False
        save(tmp_path / "archive.json", record)
    elif damage == "receipt_pin":
        monkeypatch.setattr(intake, "RECEIPT_SHA256", "0" * 64)
    elif damage == "extra":
        (exported / "unexpected.json").write_bytes(b"{}\n")
    elif damage == "symlink":
        (exported / "science/scores.jsonl").unlink()
        (exported / "science/scores.jsonl").symlink_to(exported / "science/result.json")
    else:
        name = "science/scores.jsonl"
        (exported / name).write_bytes(b"changed but locally self-checksummed\n")
        manifest = json.loads((exported / "export-manifest.json").read_bytes())
        manifest["files_sha256"][name] = sha((exported / name).read_bytes())
        save(exported / "export-manifest.json", manifest)
        hashes = {**manifest["files_sha256"], "export-manifest.json": sha(encoded(manifest))}
        (exported / "public-output.sha256").write_bytes(
            "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)).encode())
    with pytest.raises(intake.Refusal):
        intake._archive(tmp_path)


@pytest.mark.parametrize("damage", ["duplicate", "traversal", "hardlink"])
def test_tar_members_cannot_reidentify_an_authentic_extraction(intake, tmp_path, monkeypatch, damage):
    exported = make_return(intake, tmp_path, monkeypatch)
    archive = tmp_path / "public-export.tar"
    with tarfile.open(archive, "a") as bundle:
        if damage == "duplicate":
            bundle.add(exported / "science/result.json", arcname="science/result.json", recursive=False)
        else:
            member = tarfile.TarInfo("../outside" if damage == "traversal" else "unexpected-link")
            if damage == "hardlink":
                member.type, member.linkname = tarfile.LNKTYPE, "science/result.json"
                bundle.addfile(member)
            else:
                member.size = 1
                bundle.addfile(member, io.BytesIO(b"x"))
    monkeypatch.setattr(intake, "RETURN_SHA256", sha(archive.read_bytes()))
    with pytest.raises(intake.Refusal):
        intake._archive(tmp_path)


def context(intake, *, pid="problem", bid="s00", order="cur_first", condition="native_matched", synthetic=False):
    spans = {"history": [] if synthetic else [[0, 10]],
             "history_assistant": [] if synthetic else [[2, 8]], "eval": [[10, 18]]}
    return {"problem_id": pid, "b_id": bid, "order": order, "condition": condition,
            "letters": intake._letters(order), "text": "PUBLIC PROMPT NOT RETURNED", "sha256": "d" * 64,
            "prompt_sha256": "d" * 64, "token_ids_sha256": "e" * 64,
            "letter_token_ids": {"A": 32, "B": 33}, "n_tokens": 30, "n_tokens_history": 0 if synthetic else 10,
            "spans": spans, "span_predictable_tokens": {"history": 0 if synthetic else 9,
                                                         "history_assistant": 0 if synthetic else 5, "eval": 8}}


def observation(intake, row, values, kind):
    counts = {k: row["span_predictable_tokens"][k] for k in ("history", "history_assistant")}
    spans = {k: row["spans"][k] for k in counts}
    # Independently spell the receipt's spaced JSON encoding: public context
    # digests use compact JSON, but forward measurements deliberately do not.
    digest = lambda x: sha(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
    return {"key": intake._key(row), "context": intake._projection(row), "logprob": values,
            "measurement": {"key": intake._key(row), "kind": kind, "condition": row["condition"], "order": row["order"],
                            "prompt_sha256": row["sha256"], "token_ids_sha256": row["token_ids_sha256"],
                            "letter_token_ids": row["letter_token_ids"], "n_tokens": row["n_tokens"],
                            "n_tokens_history": row["n_tokens_history"], "spans_sha256": digest(spans),
                            "full_spans_sha256": digest(row["spans"]), "finite_ab_logprobs": True,
                            "span_token_counts": counts, "seconds": 1.0, "backbone_seconds": .5, "wall_seconds": 1.1,
                            "estimated_peak_vram_gib": 20., "peak_allocated_gib": 20., "peak_reserved_gib": 21.},
            "span_nll": {k: {"n_tokens": n, "mean_nll": 1. if n else None} for k, n in counts.items()}}


def panel_cells(intake):
    pairs = [{"problem_id": "problem", "b_id": "s00"}]
    binding, start, diagnostic_hash = {"stage_sha256": "a" * 64}, {"attempt_id": "b" * 32}, "c" * 64
    scores, rows = [], []
    for order in intake.ORDERS:
        for arm in intake.ARMS:
            row = context(intake, order=order, condition=arm)
            values = {"A": -2., "B": -.5}
            item = observation(intake, row, values, "study")
            item.update({k: row[k] for k in ("problem_id", "b_id", "order", "condition", "letters")})
            item.update(binding=binding, attempt_id=start["attempt_id"], diagnostics_sha256=diagnostic_hash,
                        logprob_A=-2., logprob_B=-.5, logodds_keep=-1.5 if order == "cur_first" else 1.5,
                        precision="bf16", scorer_version="fp32-head-v2", head_dtype="torch.float32", head_vocabulary="full")
            scores.append(item)
            rows.append(row)
    return scores, rows, pairs, binding, start, diagnostic_hash


def test_both_letter_orders_use_raw_letters_and_strip_prompt_bytes(intake):
    inputs = panel_cells(intake)
    cells = intake._cells(*inputs)
    assert [row["logodds_keep"] for row in cells] == [-1.5, -1.5, 1.5, 1.5]
    assert all("text" not in row and "context" not in row for row in cells)


@pytest.mark.parametrize("damage", ["sign", "letters", "raw_nan", "raw_boolean", "positive", "mass", "binding", "digest",
                                     "context", "metric_encoding", "measurement_tokens", "duplicate", "missing", "extra"])
def test_planned_cells_cannot_be_repaired_or_resigned(intake, damage):
    inputs = panel_cells(intake)
    scores, rows = inputs[:2]
    if damage == "sign":
        scores[2]["logodds_keep"] = -1.5
    elif damage == "letters":
        scores[2]["letters"] = {"incumbent": "A", "alternative": "B"}
    elif damage == "raw_nan":
        scores[0]["logprob"]["B"] = float("nan")
    elif damage == "raw_boolean":
        scores[0]["logprob_A"] = False
    elif damage == "positive":
        scores[0]["logprob"]["A"] = .01
    elif damage == "mass":
        scores[0]["logprob"] = {"A": -.1, "B": -.1}
    elif damage == "binding":
        scores[0]["binding"] = {"stage_sha256": "f" * 64}
    elif damage == "digest":
        scores[0]["diagnostics_sha256"] = "f" * 64
    elif damage == "context":
        scores[0]["context"] = {**scores[0]["context"], "evaluation_sha256": "f" * 64}
    elif damage == "metric_encoding":
        scores[0]["measurement"]["full_spans_sha256"] = intake._digest(rows[0]["spans"])
    elif damage == "measurement_tokens":
        scores[0]["measurement"]["token_ids_sha256"] = "f" * 64
    elif damage == "duplicate":
        scores[1] = deepcopy(scores[0])
    elif damage == "missing":
        scores.pop()
    else:
        scores.append(deepcopy(scores[-1]))
    with pytest.raises(ValueError):
        intake._cells(*inputs)


def gate_fixture(intake):
    groups = []
    for field, count, kind in [("bridge_sanity", 2, "bridge-sanity"), ("old_full_bridges", 8, "old-full-bridge"),
                               ("extrema", 8, "extremum"), ("repeats", 2, "repeat")]:
        if field == "repeats":
            rows = groups[2][1][-2:]
        else:
            rows = [context(intake, pid=f"{field}-{i}", order=intake.ORDERS[i % 2],
                            condition="synthetic" if field == "bridge_sanity" else "native_matched",
                            synthetic=field == "bridge_sanity") for i in range(count)]
        groups.append((field, rows, kind))
    start = {"attempt_id": "b" * 32, "binding": {"stage_sha256": "c" * 64}}
    report = {"schema": intake.STAGE + "-checkpoint", "run_id": intake.STAGE, **start,
              "status": "gates-passed", "analysis": "not-performed", "forward_count": 20,
              "wall_seconds": 20., "dependencies": {"torch": "frozen"}, "identity": {"dependencies": {"torch": "frozen"}}}
    for field, rows, kind in groups:
        report[field] = []
        for row in rows:
            values = {"A": -.01, "B": -5.} if row["order"] == "alt_first" else {"A": -5., "B": -.01}
            item = observation(intake, row, values, kind)
            if field != "extrema":
                item["abs_logprob_difference"] = {"A": 0., "B": 0.}
                if field != "repeats":
                    row.update(reference_logprob_A=values["A"], reference_logprob_B=values["B"])
                if field == "bridge_sanity":
                    item["p_switch"] = 1 / (1 + __import__("math").exp(-4.99))
            report[field].append(item)
    checkpoint = SimpleNamespace(_selected=lambda rows, plan: groups)
    return report, {}, [], checkpoint, start


def test_synthetic_switch_probability_uses_switch_letter_in_each_order(intake):
    summary = intake._diagnostics(*gate_fixture(intake))
    assert summary["synthetic_switch"][0] == summary["synthetic_switch"][1] > .9
    assert summary["max_synthetic_drift"] == summary["max_old_bridge_drift"] == summary["max_repeat_drift"] == 0


@pytest.mark.parametrize("damage", ["b_drift", "signed_only", "wrong_probability", "repeat_reference", "missing_old", "extra_extremum"])
def test_gate_replay_checks_both_raw_letters_and_exact_repeat_identity(intake, damage):
    inputs = gate_fixture(intake)
    report, _, _, checkpoint, _ = inputs
    if damage == "b_drift":
        report["old_full_bridges"][0]["logprob"]["B"] -= 2e-5
        report["old_full_bridges"][0]["abs_logprob_difference"]["B"] = 0.
    elif damage == "signed_only":
        del report["old_full_bridges"][0]["logprob"]["B"]
    elif damage == "wrong_probability":
        report["bridge_sanity"][1]["p_switch"] = 1 - report["bridge_sanity"][1]["p_switch"]
    elif damage == "repeat_reference":
        # Equal A-B differences are insufficient: both raw values must repeat.
        report["repeats"][0]["logprob"] = {k: v - .01 for k, v in report["repeats"][0]["logprob"].items()}
    elif damage == "missing_old":
        report["old_full_bridges"].pop()
    else:
        report["extrema"].append(deepcopy(report["extrema"][-1]))
    with pytest.raises(intake.Refusal):
        intake._diagnostics(*inputs)


def legacy_fixture():
    return SimpleNamespace(_USER="<|im_start|>user\n", _END="<|im_end|>\n", CUE="<|im_start|>assistant\n",
                           NEUTRAL_PREAMBLE="Quoted history\n")


def parent_fixture(intake):
    legacy = legacy_fixture()
    messages = [{"role": "user", "content": "Original task"}, {"role": "assistant", "content": "Ordinary prose.\n\n```python\nx\n```"}]
    old_source = {"full_messages": [{"role": "user", "content": "Original task"},
                                      {"role": "assistant", "content": "Authentic construction text"}]}
    pair = {"incumbent_code_sha256": "a" * 64, "code_sha256": "b" * 64,
            "margin": 1, "target": 2, "n_hidden": 4, "n_pass_a": 1, "n_pass_b": 2, "source_model": "qwen"}
    evaluation = {"text": "Choose A or B", "sha256": intake._sha("Choose A or B")}
    source = {"messages": messages, "evaluations": {"cur_first": evaluation}}
    parent_text, parent_spans = intake._render(old_source["full_messages"], evaluation["text"], False, legacy)
    text, spans = intake._render(messages, evaluation["text"], False, legacy)
    start, end = spans["eval"][0]
    parent = {**{k: pair[k] for k in pair if k != "code_sha256"}, "alternative_code_sha256": pair["code_sha256"],
              "problem_id": "problem", "b_id": "s00", "order": "cur_first", "condition": "native_full",
              "sha256": intake._sha(parent_text), "text": parent_text, "spans": parent_spans,
              "source_sha256": intake._digest(old_source), "token_ids_sha256": "c" * 64,
              "n_tokens": 30, "n_tokens_history": 20, "letters": intake._letters("cur_first"),
              "letter_token_ids": {"A": 32, "B": 33}, "evaluation_sha256": evaluation["sha256"],
              "evaluation_suffix_sha256": intake._sha(text[start:]), "generation_cue_sha256": intake._sha(text[end:])}
    row = {**parent, "text": text, "spans": spans, "condition": "native_matched", "sha256": intake._sha(text),
           "prompt_sha256": intake._sha(text), "source_sha256": intake._digest(source),
           "role_content_sha256": intake._digest(messages), "raw_role_content_sha256": intake._digest(messages),
           "matched_original_identity": {k: parent[k] for k in ("problem_id", "b_id", "order", "condition")},
           "matched_original_sha256": parent["sha256"], "matched_original_source_sha256": parent["source_sha256"],
           "matched_original_token_ids_sha256": parent["token_ids_sha256"], "predecessor_contexts_sha256": "d" * 64,
           "template_payload_changed_turns": [], "chars": len(text), "utf8_bytes": len(text.encode()),
           "generation_cue_token_ids": [1, 2], "generation_cue_token_ids_sha256": intake._digest([1, 2])}
    return row, parent, source, old_source, pair, legacy, "d" * 64


@pytest.mark.parametrize("damage", ["wrong_parent_pair", "wrong_parent_tokens", "suffix", "code", "margin", "payload", "order"])
def test_full_parent_binding_rejects_valid_looking_wrong_alignment(intake, damage):
    inputs = parent_fixture(intake)
    intake._parent_binding(*inputs)
    row, parent, source, _, pair = inputs[:5]
    if damage == "wrong_parent_pair":
        row["matched_original_identity"]["b_id"] = "s01"
    elif damage == "wrong_parent_tokens":
        row["matched_original_token_ids_sha256"] = "f" * 64
    elif damage == "suffix":
        row["text"] += "extra suffix"
        row["sha256"] = row["prompt_sha256"] = intake._sha(row["text"])
        row["chars"], row["utf8_bytes"] = len(row["text"]), len(row["text"].encode())
    elif damage == "code":
        row["alternative_code_sha256"] = "f" * 64
    elif damage == "margin":
        row["margin"] = parent["margin"] = 2  # Still not the independent grade-bound panel margin.
    elif damage == "payload":
        source["messages"][1]["content"] = "Different filler with identical nominal count"
        row["source_sha256"] = intake._digest(source)
        row["role_content_sha256"] = row["raw_role_content_sha256"] = intake._digest(source["messages"])
    else:
        row["order"] = "alt_first"
    with pytest.raises((intake.Refusal, KeyError)):
        intake._parent_binding(*inputs)


def test_prior_bridge_references_bind_exact_old_raw_line_not_just_logodds(intake, tmp_path):
    selected = context(intake, condition="native_full")
    selected["text"] = "old authentic context"
    values = {"A": -2., "B": -.5}
    score = {**{k: selected[k] for k in ("problem_id", "b_id", "order", "condition", "letters")},
             "key": intake._key(selected), "context": intake._projection(selected), "logprob": values,
             "logprob_A": -2., "logprob_B": -.5}
    path = tmp_path / intake.OLD_OPERATION / "export/science/scores.jsonl"
    raw = encoded(score)
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    old = {"cells": [{**score}], "provenance": {"returned_files_sha256": {"science/scores.jsonl": sha(raw)}}}
    bridge = intake._references(tmp_path, old, [selected])[0]
    assert bridge["source_score_sha256"] == sha(raw)
    assert bridge["reference_logprob_A"] == -2. and bridge["reference_logprob_B"] == -.5
    old["cells"][0]["logprob_A"] -= .1
    old["cells"][0]["logprob_B"] -= .1
    with pytest.raises(intake.Refusal):
        intake._references(tmp_path, old, [selected])


def test_cost_is_estimate_to_unmount_not_invoice_or_stop_receipt(intake, tmp_path, monkeypatch):
    log = b"VOLUME_UNMOUNTED\n2026-01-01T01:00:00Z\n1767229200\n"
    (tmp_path / "unmount.log").write_bytes(log)
    monkeypatch.setattr(intake, "UNMOUNT_SHA256", sha(log))
    approval = {"gpu_usd_per_hour": "1", "ip_usd_per_hour": ".01", "volume_usd_per_hour": ".02", "other_usd_per_hour": "0",
                "budget_usd": "2", "accrued_usd": ".25", "accounting_as_of_unix": 1767225600,
                "provider_stop_by_unix": 1767230000}
    ops = {"status": {"finished_at_unix": 1767229100, "accounting": {"accrued_usd": "1.2"}}}
    result = intake._cost(tmp_path, approval, ops)
    assert float(result["estimated_to_unmount_usd"]) == 1.28
    assert float(result["rate_usd_per_hour"]) == 1.03
    assert result["provider_invoice_verified"] is False and result["provider_stop_timestamp_verified"] is False
    assert "owner-reported" in result["provider_state"]


def audit_fixture(intake):
    legacy, pid, count = legacy_fixture(), "problem", 117
    corpus = "".join(f"Quiet region {chr(65 + i // 26)}{chr(65 + i % 26)} rests.\n" for i in range(count)).encode()
    sentences = intake._corpus_sentences(corpus)
    first = {"role": "user", "content": "Unchanged original task"}
    messages, original, turns = [dict(first)], [dict(first)], []
    canonical = "```python\nx\n```"
    for i, (filler, span) in enumerate(sentences, 1):
        role = "assistant" if i % 2 else "user"
        payload = filler + ("\n\n" + canonical if i == count else "")
        messages.append({"role": role, "content": payload})
        original.append({"role": role, "content": f"Authentic payload {i}"})
        turns.append({"turn": i, "role": role, "target_payload_tokens": 20, "achieved_payload_tokens": 20,
                      "payload_token_delta": 0, "original_visible_payload_sha256": intake._sha(original[-1]["content"]),
                      "matched_payload_sha256": intake._sha(payload), "filler_sha256": intake._sha(filler),
                      "filler_char_span": [0, len(filler)], "corpus_sentence_indices": [i - 1], "corpus_utf8_spans": [span],
                      "canonical_suffix_sha256": intake._sha(canonical) if i == count else None,
                      "canonical_start_chars_in_payload": len(filler) + 2 if i == count else None})
    history = {"problem_id": pid, "turn_count": len(messages), "roles": [m["role"] for m in messages],
               "first_user_sha256": intake._sha(first["content"]), "canonical_final_payload_sha256": intake._sha(canonical),
               "role_content_sha256": intake._digest(messages), "turns": turns}
    permutation = sorted(range(count), key=lambda i: (intake._sha(f"{intake.STAGE}|{pid}|{i}"), i))
    history["pid_permutation_sha256"] = intake._digest(permutation)
    for wrapper in ("native", "neutral"):
        record = {}
        for name, payloads in (("original", original), ("matched", messages)):
            record[name] = [{**chars, "start_tokens": i * 30 + 1, "end_tokens": i * 30 + 21}
                            for i, chars in enumerate(intake._position_chars(payloads, wrapper == "neutral", legacy))]
        record["start_token_deltas"] = record["end_token_deltas"] = [0] * len(messages)
        history[wrapper + "_payload_positions"] = record
    audit = {"histories": [history], "corpus": {"checks": {"sentences": count}}}
    source = {"messages": messages, "incumbent_code": "x"}
    old_source = {"full_messages": original, "raw_full_messages": [first]}
    return audit, {pid: (source, old_source)}, corpus, legacy


def test_turn_and_both_wrapper_position_audits_keep_all_mutable_turns(intake):
    result = intake._audit_histories(*audit_fixture(intake))
    assert result == {"mutable_turns": 117, "max_turn_token_delta": 0, "max_turn_position_delta": 0}


@pytest.mark.parametrize("damage", ["wrong_span", "reused_sentence", "missing_turn", "payload_budget", "native_boundary", "neutral_boundary"])
def test_structural_audit_cannot_hide_a_turn_or_shift_a_boundary(intake, damage):
    inputs = audit_fixture(intake)
    history = inputs[0]["histories"][0]
    if damage == "wrong_span":
        history["turns"][0]["corpus_utf8_spans"][0] = [1, 10]
    elif damage == "reused_sentence":
        history["turns"][1]["corpus_sentence_indices"] = [0]
    elif damage == "missing_turn":
        history["turns"].pop()
    elif damage == "payload_budget":
        history["turns"][1]["achieved_payload_tokens"] = 19
    else:
        wrapper = "native" if damage == "native_boundary" else "neutral"
        history[wrapper + "_payload_positions"]["matched"][20]["start_tokens"] += 1
    with pytest.raises(intake.Refusal):
        intake._audit_histories(*inputs)


def science_receipts(intake, tmp_path, monkeypatch):
    exported = tmp_path / "export"
    freeze = {"files": {intake.STAGE + "/" + name: {"sha256": str(i) * 64}
                        for i, name in enumerate(("panel.json", "stimuli.jsonl", "contexts.jsonl", "audit.json", "diagnostic-plan.json"))},
              "provenance": {"cohort": "synthetic"}}
    binding = intake._binding(freeze)
    approval = {"stage_sha256": intake.STAGE_SHA256, "host_boot_id": "synthetic-boot",
                "host_machine_id_sha256": "f" * 64, "hostname": "synthetic-host",
                "authorized_diagnostic_forwards": 20, "authorized_scientific_cells": 504,
                "deployment_root": "/offline/deploy", "python_executable": "/offline/python",
                "hf_home": "/offline/hf", "hf_hub_cache": "/offline/hf/hub",
                "volume_fstype": "ext4", "volume_mount": "/offline", "volume_source": "/dev/synthetic",
                "job_deadline_unix": 100, "provider_stop_by_unix": 200}
    monkeypatch.setattr(intake, "APPROVAL_SHA256", save(tmp_path / "approval.json", approval))
    common = {"run_id": intake.STAGE, "stage_sha256": intake.STAGE_SHA256,
              "approval_sha256": intake.APPROVAL_SHA256, "boot_id": "synthetic-boot", "token": "a" * 32}
    process = {"pid": 1, "ppid": 2, "pgid": 3, "start_ticks": 4}
    authorization = {"run_id": intake.STAGE, "stage_sha256": intake.STAGE_SHA256,
                     "approval_sha256": intake.APPROVAL_SHA256, "operation_token": "a" * 32,
                     "supervisor_identity": process, "watchdog_identity": process}
    start = {"schema": intake.STAGE + "-checkpoint", "run_id": intake.STAGE, "binding": binding,
             "authorization": authorization, "attempt_id": "b" * 32, "n_study_expected": 504,
             "n_diagnostics_expected": 20, "forward_count_expected": 524, "status": "incomplete",
             "policy": "synthetic", "analysis": "not-performed", "paid_continuation": False}
    files = {name: {"synthetic": name} for name in intake.SCIENCE_FILES - {"receipt.json", "result.json"}}
    files["start.json"] = start
    result = {"schema": intake.STAGE + "-checkpoint", "run_id": intake.STAGE, "binding": binding,
              "attempt_id": "b" * 32, "status": "complete", "n_study": 504, "n_pairs": 126, "n_problems": 29,
              "condition_counts": dict.fromkeys(intake.ARMS, 252), "analysis": "not-performed", "paid_continuation": False,
              "policy": "synthetic", "metrics": {"diagnostic_attempted": 20, "diagnostic_completed": 20,
                                                 "study_attempted": 504, "study_completed": 504, "forward_count": 524}}
    files["result.json"] = result
    digests = {"science/" + name: save(exported / "science" / name, value) for name, value in files.items()}
    receipt = {**result, "sha256": {name: digests["science/" + name] for name in files}}
    receipt_pin = save(exported / "science/receipt.json", receipt)
    digests["science/receipt.json"] = receipt_pin
    monkeypatch.setattr(intake, "RECEIPT_SHA256", receipt_pin)
    verify = {"action": "verify-complete", "run_id": intake.STAGE, "binding": binding,
              "receipt_sha256": receipt_pin, "n_study": 504, "forward_count": 524,
              "analysis": "not-performed", "paid_continuation": False}
    controller = {"status": "verified-complete", "scientific_complete": True,
                  "stage_sha256": intake.STAGE_SHA256, "approval_sha256": intake.APPROVAL_SHA256, "receipt": verify}
    monkeypatch.setattr(intake, "CONTROLLER_SHA256", save(tmp_path / "controller-verify.json", controller))
    ops = {"verify": verify, "run": receipt,
           "preflight": {**common, **{k: approval[k] for k in ("hostname", "deployment_root", "python_executable", "hf_home", "hf_hub_cache")},
                         "machine_id_sha256": approval["host_machine_id_sha256"], "gpu_forwards": 0,
                         "mount": {"fstype": "ext4", "mount": "/offline", "source": "/dev/synthetic"}},
           "reservation": {**common, **{k: approval[k] for k in ("deployment_root", "python_executable", "job_deadline_unix", "provider_stop_by_unix")}},
           "supervisor": {**common, "identity": process}, "watchdog": {**common, "identity": process},
           "cleanup": {**common, "complete": True, "survivors": []},
           "exit": {**common, "clean_exit": True, "cleanup_complete": True, "worker_returncode": 0, "watchdog_reason": None},
           "worker-result": {**common, "complete": True, "exit_code": 0},
           "status": {**common, "status": "complete", "cleanup_complete": True, "error": None, "exit_code": 0, "worker_returncode": 0}}
    for name, value in ops.items():
        filename = "ops-" + name + ".json"
        digests[filename] = save(exported / filename, value)
    return freeze, digests, common


@pytest.mark.parametrize("damage", ["controller", "receipt_bytes", "missing_forward", "foreign_host", "foreign_parent", "not_clean"])
def test_complete_claim_requires_independent_controller_host_and_full_receipt(intake, tmp_path, monkeypatch, damage):
    inputs = science_receipts(intake, tmp_path, monkeypatch)
    _, _, receipt, _, _, _ = intake._verify_scoring(tmp_path, *inputs)
    assert receipt["n_study"] == 504 and receipt["metrics"]["forward_count"] == 524
    freeze, digests, record = inputs
    if damage == "controller":
        replacement = json.loads((tmp_path / "controller-verify.json").read_bytes())
        replacement["scientific_complete"] = False
        save(tmp_path / "controller-verify.json", replacement)
    elif damage == "receipt_bytes":
        with (tmp_path / "export/science/receipt.json").open("ab") as handle:
            handle.write(b" ")
    elif damage == "missing_forward":
        # Even a resealed self-consistent science/result/ops-run set must retain
        # the full planned count; a complete marker is not sufficient.
        result_path = tmp_path / "export/science/result.json"
        result = json.loads(result_path.read_bytes())
        result["metrics"]["study_completed"] = 503
        digests["science/result.json"] = save(result_path, result)
        changed = {**result, "sha256": {name: digests["science/" + name]
                                       for name in intake.SCIENCE_FILES - {"receipt.json"}}}
        pin = save(tmp_path / "export/science/receipt.json", changed)
        monkeypatch.setattr(intake, "RECEIPT_SHA256", pin)
        digests["science/receipt.json"] = pin
        digests["ops-run.json"] = save(tmp_path / "export/ops-run.json", changed)
        controller = json.loads((tmp_path / "controller-verify.json").read_bytes())
        controller["receipt"]["receipt_sha256"] = pin
        monkeypatch.setattr(intake, "CONTROLLER_SHA256", save(tmp_path / "controller-verify.json", controller))
        digests["ops-verify.json"] = save(tmp_path / "export/ops-verify.json", controller["receipt"])
    else:
        filename = {"foreign_host": "ops-preflight.json", "foreign_parent": "ops-supervisor.json", "not_clean": "ops-cleanup.json"}[damage]
        path = tmp_path / "export" / filename
        value = json.loads(path.read_bytes())
        if damage == "foreign_host":
            value["machine_id_sha256"] = "0" * 64
        elif damage == "foreign_parent":
            value["identity"]["pid"] += 1
        else:
            value["survivors"] = [{"pid": 12}]
        digests[filename] = save(path, value)
    with pytest.raises(intake.Refusal):
        intake._verify_scoring(tmp_path, freeze, digests, record)


def numerical_fixture():
    policy = {"gpu": "synthetic-gpu", "driver": "synthetic-driver", "memory_mib": 81920,
              "torch": "frozen-torch", "transformers": "frozen-transformers", "flash-linear-attention": "frozen-fla",
              "model": "synthetic-model", "revision": "a" * 40, "precision": "bf16", "scorer_version": "fp32-head-v2",
              "head_dtype": "torch.float32", "linear_attention": "frozen-kernel", "fast_linear_attention": True,
              "causal_conv1d": False}
    identity = {"hardware": {"name": policy["gpu"], "driver": policy["driver"], "memory_mib": 81920},
                "device": "cuda:0", "python": "3.13.13",
                "dependencies": {k: policy[k] for k in ("torch", "transformers", "flash-linear-attention")},
                "numerical_settings": {"head_vocabulary": "full", "cuda_matmul_allow_tf32": False},
                "scorer": {k: policy[k] for k in ("model", "revision", "precision", "scorer_version", "head_dtype",
                                                  "linear_attention", "fast_linear_attention", "causal_conv1d")},
                "model_cache": {"model": policy["model"], "revision": policy["revision"], "read_only": True,
                                "snapshot": "/old/machine/cache", "files": {"config.json": {"sha256": "b" * 64, "size": 10}}}}
    old = {k: deepcopy(identity) for k in ("initial", "after_gates", "after_study")}
    current = deepcopy(old)
    for record in current.values():
        record["model_cache"]["snapshot"] = "/new/machine/cache"
        record["scorer"]["allocated_gib"] = 20.
    report = {"identity": current["initial"], "identity_after_gates": current["after_gates"]}
    return current, old, report, policy


def test_numerical_regime_ignores_allocator_and_cache_location_not_model_bytes(intake):
    inputs = numerical_fixture()
    regime = intake._numerical_regime(*inputs)
    assert regime["scorer"]["head_dtype"] == "torch.float32"
    assert "allocated_gib" not in regime["scorer"] and "snapshot" not in regime["model_cache"]


@pytest.mark.parametrize("damage", ["head", "kernel", "weight_pin", "after_study", "tf32"])
def test_numerical_regime_cannot_silently_change_across_sessions_or_phases(intake, damage):
    inputs = numerical_fixture()
    current = inputs[0]
    if damage == "after_study":
        current["after_study"]["scorer"]["precision"] = "fp32"
    else:
        for record in current.values():
            if damage == "head":
                record["scorer"]["head_dtype"] = "torch.bfloat16"
            elif damage == "kernel":
                record["scorer"]["linear_attention"] = "fallback"
            elif damage == "weight_pin":
                record["model_cache"]["files"]["config.json"]["sha256"] = "c" * 64
            else:
                record["numerical_settings"]["cuda_matmul_allow_tf32"] = True
    with pytest.raises(intake.Refusal):
        intake._numerical_regime(*inputs)
