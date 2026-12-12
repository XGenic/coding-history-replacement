"""Synthetic integrity/denominator failures; never open real study/private data."""
from copy import deepcopy
from decimal import Decimal
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

import pytest


@pytest.fixture
def intake():
    path = Path(__file__).with_name("intake.py")
    spec = importlib.util.spec_from_file_location("synthetic_replication_intake", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def test_unauthenticated_executable_never_runs(intake, tmp_path):
    marker = tmp_path / "executed"
    source = tmp_path / "source.py"
    source.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    with pytest.raises(intake.Refusal):
        intake._module(source, "0" * 64)
    assert not marker.exists()


def test_untrusted_release_is_refused_before_any_stage_import(intake, tmp_path):
    (tmp_path / intake.X).mkdir()
    (tmp_path / intake.X / "freeze.json").write_bytes(b"{}\n")
    with pytest.raises(intake.Refusal):
        intake.load_inputs(tmp_path)


@pytest.mark.parametrize("raw", [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}'])
def test_ambiguous_or_nonfinite_json_is_refused(intake, raw):
    with pytest.raises(intake.Refusal):
        intake._loads(raw)


def test_authenticated_stream_detects_mutation_during_consumption(intake, tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"id":"one"}\n{"id":"two"}\n')
    rows = intake._rows(path, sha(path.read_bytes()))
    assert next(rows)["id"] == "one"
    with path.open("ab") as output:
        output.write(b'{"id":"three"}\n')
    with pytest.raises(intake.Refusal):
        list(rows)


def make_return(intake, tmp_path, monkeypatch):
    exported = tmp_path / "export"
    (exported / "science").mkdir(parents=True)
    for name in intake.EXPORT_FILES - {"export-manifest.json", "public-output.sha256"}:
        (exported / name).write_bytes(encoded({"synthetic_file": name}))
    approval = (exported / "ops-approval.json").read_bytes()
    (tmp_path / "approval.json").write_bytes(approval)
    monkeypatch.setattr(intake, "APPROVAL_SHA256", sha(approval))
    members = {name: sha((exported / name).read_bytes()) for name in intake.EXPORT_FILES
               if name not in {"export-manifest.json", "public-output.sha256"}}
    manifest = {"files_sha256": members, "completion_claim": True, "missing_scientific_files": [],
                "stage_sha256": intake.SCORE_SHA256, "approval_sha256": intake.APPROVAL_SHA256}
    (exported / "export-manifest.json").write_bytes(encoded(manifest))
    hashes = {**members, "export-manifest.json": sha(encoded(manifest))}
    checksums = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)).encode()
    (exported / "public-output.sha256").write_bytes(checksums)
    archive = tmp_path / "public-export.tar"
    with tarfile.open(archive, "w", format=tarfile.USTAR_FORMAT) as bundle:
        bundle.add(exported / "science", arcname="science", recursive=False)
        for name in sorted(intake.EXPORT_FILES):
            bundle.add(exported / name, arcname=name, recursive=False)
    monkeypatch.setattr(intake, "RETURN_SHA256", sha(archive.read_bytes()))
    record = {"sha256": intake.RETURN_SHA256, "size": archive.stat().st_size,
              "stage_sha256": intake.SCORE_SHA256, "approval_sha256": intake.APPROVAL_SHA256,
              "archive": archive.name, "completion_claim": True}
    (tmp_path / "archive.json").write_bytes(encoded(record))
    return exported


@pytest.mark.parametrize("damage", ["extracted", "archive", "approval", "extra", "symlink", "self_signed"])
def test_return_requires_actual_independent_tar_and_identical_extraction(intake, tmp_path, monkeypatch, damage):
    exported = make_return(intake, tmp_path, monkeypatch)
    if damage == "extracted":
        (exported / "science/scores.jsonl").write_bytes(b"tampered\n")
    elif damage == "archive":
        with (tmp_path / "public-export.tar").open("ab") as output:
            output.write(b"tampered")
    elif damage == "approval":
        (tmp_path / "approval.json").write_bytes(b"replacement authorization\n")
    elif damage == "extra":
        (exported / "unapproved.json").write_bytes(b"{}\n")
    elif damage == "symlink":
        (exported / "science/scores.jsonl").unlink()
        (exported / "science/scores.jsonl").symlink_to(exported / "science/result.json")
    else:
        name = "science/scores.jsonl"
        (exported / name).write_bytes(b"different but self-checksummed\n")
        manifest = json.loads((exported / "export-manifest.json").read_bytes())
        manifest["files_sha256"][name] = sha((exported / name).read_bytes())
        (exported / "export-manifest.json").write_bytes(encoded(manifest))
        hashes = {**manifest["files_sha256"], "export-manifest.json": sha(encoded(manifest))}
        (exported / "public-output.sha256").write_bytes(
            "".join(f"{hashes[key]}  {key}\n" for key in sorted(hashes)).encode())
    with pytest.raises(intake.Refusal):
        intake._archive(tmp_path)


@pytest.mark.parametrize("damage", ["duplicate", "traversal", "link"])
def test_tar_member_identity_is_not_repaired_by_matching_local_hashes(intake, tmp_path, monkeypatch, damage):
    exported = make_return(intake, tmp_path, monkeypatch)
    archive = tmp_path / "public-export.tar"
    with tarfile.open(archive, "a") as bundle:
        if damage == "duplicate":
            bundle.add(exported / "science/result.json", arcname="science/result.json", recursive=False)
        else:
            info = tarfile.TarInfo("../outside" if damage == "traversal" else "unapproved-link")
            if damage == "link":
                info.type, info.linkname = tarfile.SYMTYPE, "science/result.json"
                bundle.addfile(info)
            else:
                info.size = 1
                bundle.addfile(info, io.BytesIO(b"x"))
    monkeypatch.setattr(intake, "RETURN_SHA256", sha(archive.read_bytes()))
    with pytest.raises(intake.Refusal):
        intake._archive(tmp_path)


def panel_cells(intake):
    pair = {"problem_id": "synthetic", "b_id": "s00", "source_model": "qwen", "target": 1,
            "margin": 1, "n_hidden": 4, "n_pass_a": 1, "n_pass_b": 2,
            "code_sha256": "b" * 64, "incumbent_code_sha256": "a" * 64}
    binding = {"stage_sha256": "c" * 64}
    scores, contexts = [], []
    for order in intake.ORDERS:
        letters = ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                   else {"incumbent": "B", "alternative": "A"})
        for condition in intake.ARMS:
            context = {key: pair[key] for key in ("problem_id", "b_id", "source_model", "target", "margin",
                                                  "n_hidden", "n_pass_a", "n_pass_b", "incumbent_code_sha256")}
            context.update(alternative_code_sha256=pair["code_sha256"], order=order, condition=condition,
                           letters=letters, n_tokens=30, n_tokens_history=10, prompt_sha256="d" * 64,
                           text="PRIVATE-TO-INTAKE PUBLIC CODE/PROSE")
            score = {key: context[key] for key in ("problem_id", "b_id", "order", "condition", "letters")}
            score.update(key="|".join((pair["problem_id"], condition, pair["b_id"], order)),
                         context={key: value for key, value in context.items() if key != "text"},
                         binding=binding, logprob_A=-2.0, logprob_B=-0.5, logprob={"A": -2.0, "B": -0.5},
                         logodds_keep=-1.5 if order == "cur_first" else 1.5)
            contexts.append(context)
            scores.append(score)
    return scores, contexts, [pair], binding


def test_both_order_signs_are_recomputed_without_exposing_prompt_bytes(intake):
    scores, contexts, pairs, binding = panel_cells(intake)
    result = intake._cells(iter(scores), iter(contexts), pairs, binding)
    assert [row["logodds_keep"] for row in result] == [-1.5] * 4 + [1.5] * 4
    assert all("text" not in row and "context" not in row and row["n_tokens"] == 30 for row in result)


@pytest.mark.parametrize("damage", ["sign", "raw_nan", "raw_positive", "raw_boolean", "probability_mass",
                                     "letters", "binding", "context", "panel_counts", "key", "duplicate", "missing", "extra"])
def test_planned_raw_cells_cannot_be_reidentified_repaired_or_pre_signed(intake, damage):
    scores, contexts, pairs, binding = panel_cells(intake)
    if damage == "sign":
        scores[4]["logodds_keep"] = -1.5
    elif damage.startswith("raw_"):
        scores[0]["logprob_A"] = {"raw_nan": float("nan"), "raw_positive": 0.1, "raw_boolean": False}[damage]
    elif damage == "probability_mass":
        scores[0].update(logprob_A=-0.1, logprob_B=-0.1, logprob={"A": -0.1, "B": -0.1}, logodds_keep=0.0)
    elif damage == "letters":
        scores[4]["letters"] = {"incumbent": "A", "alternative": "B"}
    elif damage == "binding":
        scores[0]["binding"] = {"stage_sha256": "e" * 64}
    elif damage == "context":
        scores[0]["context"]["prompt_sha256"] = "e" * 64
    elif damage == "panel_counts":
        contexts[0]["n_pass_b"] = scores[0]["context"]["n_pass_b"] = 3
    elif damage == "key":
        scores[0]["key"] = "foreign|native_full|s00|cur_first"
    elif damage == "duplicate":
        scores[1] = deepcopy(scores[0])
    elif damage == "missing":
        scores.pop()
    else:
        scores.append(deepcopy(scores[-1]))
    with pytest.raises(ValueError):
        intake._cells(iter(scores), iter(contexts), pairs, binding)


def test_wholly_missing_planned_pair_cannot_disappear_from_denominator(intake):
    scores, contexts, pairs, binding = panel_cells(intake)
    pairs.append({**pairs[0], "problem_id": "wholly-absent"})
    with pytest.raises(ValueError):
        intake._cells(scores, contexts, pairs, binding)


@pytest.mark.parametrize("completion_order", [("one", "two"), ("two", "one")])
def test_histories_account_for_all_attempts_and_keep_actual_termination(intake, completion_order):
    rows = [{"problem_id": "one", "rounds": [{"completion_token_ids": [1, 2]}], "stop_reason": "visible_pass"},
            {"problem_id": "two", "rounds": [{"completion_token_ids": [3]}] * 3, "stop_reason": "max_rounds"}]
    by_id = {row["problem_id"]: row for row in rows}
    histories, counts = intake._histories((by_id[pid] for pid in completion_order), ["one", "two"])
    assert list(histories) == ["one", "two"]
    assert histories == {"one": {"rounds": 1, "stop_reason": "visible_pass"},
                         "two": {"rounds": 3, "stop_reason": "max_rounds"}}
    assert counts == {"problems": 2, "requests": 4, "completion_tokens": 5}


@pytest.mark.parametrize("damage", ["duplicate", "missing", "unknown", "no_rounds", "excess_rounds"])
def test_history_membership_and_round_counts_cannot_be_repaired(intake, damage):
    one = {"problem_id": "one", "rounds": [{"completion_token_ids": [1]}], "stop_reason": "visible_pass"}
    two = {"problem_id": "two", "rounds": [{"completion_token_ids": [2]}], "stop_reason": "max_rounds"}
    rows = [two, one]
    if damage == "duplicate":
        rows.append(deepcopy(one))
    elif damage == "missing":
        rows.pop()
    elif damage == "unknown":
        rows[0] = {**two, "problem_id": "foreign"}
    else:
        rows[0] = {**two, "rounds": [] if damage == "no_rounds" else two["rounds"] * 4}
    with pytest.raises(intake.Refusal):
        intake._histories(iter(rows), ["one", "two"])


def test_budget_cap_is_not_paid_spend_and_missing_invoice_is_not_zero(intake):
    approval = {"all_in_budget_usd": "6.25", "gpu_usd_per_hour": "1.41",
                "volume_usd_per_hour": "0.0193548", "other_usd_per_hour": "0.00672",
                "billing_anchor_utc": "2026-01-01T00:00:00Z", "provider_stop_deadline_utc": "2026-01-01T01:00:00Z",
                "accrued_usd": "0", "shutdown_reserve_usd": "0.75"}
    stage = intake._cost_stage("B_qwen", counts={"starts": 525}, approval=approval,
                               reservation={"projected_all_in_usd": "2.19"}, status={"status": "verified"})
    assert stage["budget_cap_usd"] == "6.25"
    assert Decimal(stage["planned_accounting_window_estimate_usd"]) == Decimal("1.4360748")
    assert stage["final_invoice_usd"] is None and stage["reported_accounting"] is None
    assert stage["operation_wall_seconds"] is None
    assert stage["provider_stop_status"] == "not independently evidenced"


def make_science_receipts(intake, tmp_path, monkeypatch, *, n_study=1008):
    directory = tmp_path / "export"
    science = directory / "science"
    science.mkdir(parents=True)
    freeze = {"files": {intake.SCORE + "/" + name: {"sha256": "a" * 64} for name in
                        ("panel.json", "stimuli.jsonl", "contexts.jsonl", "diagnostic-plan.json")},
              "provenance": {"dataset_sha256": intake.DATASET_SHA256}}
    binding = {"stage_sha256": intake.SCORE_SHA256,
               "input_sha256": {Path(name).name: entry["sha256"] for name, entry in freeze["files"].items()},
               "provenance": freeze["provenance"]}
    result = {"binding": binding, "status": "complete", "n_study": n_study, "n_pairs": 126,
              "n_problems": 29, "analysis": "not-performed", "paid_continuation": False}
    for name in intake.SCIENCE_FILES - {"receipt.json"}:
        (science / name).write_bytes(encoded(result if name == "result.json" else {}))
    hashes = {name: sha((science / name).read_bytes()) for name in intake.SCIENCE_FILES - {"receipt.json"}}
    (science / "receipt.json").write_bytes(encoded({**result, "sha256": hashes}))
    digests = {"science/" + name: sha((science / name).read_bytes()) for name in intake.SCIENCE_FILES}
    verified = {"action": "verify-complete", "run_id": intake.SCORE, "binding": binding,
                "receipt_sha256": digests["science/receipt.json"], "n_study": 1008,
                "forward_count": 1020, "analysis": "not-performed", "paid_continuation": False}
    (directory / "ops-verify.json").write_bytes(encoded(verified))
    digests["ops-verify.json"] = sha(encoded(verified))
    controller = {"status": "verified-complete", "scientific_complete": True,
                  "stage_sha256": intake.SCORE_SHA256, "approval_sha256": intake.APPROVAL_SHA256,
                  "receipt": verified}
    (tmp_path / "controller-verify.json").write_bytes(encoded(controller))
    monkeypatch.setattr(intake, "CONTROLLER_VERIFY_SHA256", sha(encoded(controller)))
    return freeze, digests


@pytest.mark.parametrize("damage", ["controller_replacement", "science_bytes", "incomplete_denominator"])
def test_complete_claim_needs_original_controller_and_identical_complete_receipt(intake, tmp_path, monkeypatch, damage):
    freeze, digests = make_science_receipts(intake, tmp_path, monkeypatch,
                                           n_study=999 if damage == "incomplete_denominator" else 1008)
    if damage == "controller_replacement":
        (tmp_path / "controller-verify.json").write_bytes(encoded({"status": "verified-complete"}))
    elif damage == "science_bytes":
        (tmp_path / "export/science/result.json").write_bytes(encoded({"status": "complete", "n_study": 1008}))
    with pytest.raises(intake.Refusal):
        intake._verify_scoring(tmp_path, freeze, digests)
