"""Isolated synthetic contracts; no model, real outcomes, network or publication."""
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

STAGE = Path(__file__).resolve().parent


@pytest.fixture
def d():
    spec = importlib.util.spec_from_file_location("letter_diagnostics_contract", STAGE / "diagnostics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(pid, bid, condition, order, tokens, *, layout="AB"):
    current = ("B" if layout == "BA" else "A") if order == "cur_first" else ("A" if layout == "BA" else "B")
    text = f"SYNTHETIC ONLY:{pid}:{bid}:{condition}:{order}"
    result = {"problem_id": pid, "b_id": bid, "condition": condition, "order": order,
              "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(), "n_tokens": tokens,
              "letters": {"incumbent": current, "alternative": "B" if current == "A" else "A"}}
    if layout == "BA":
        result["label_layout"] = "BA"
    return result


def contexts(d, arms, *, layout="AB"):
    return [row(pid, "s00", arm, order, tokens, layout=layout)
            for pid, tokens in (("a", 10), ("b", 20), ("c", 30))
            for order in d.ORDERS for arm in arms]


def synthetic_pairs():
    return [{"problem_id": f"p{pid:02d}", "b_id": f"s{bid:02d}"}
            for pid in range(29) for bid in range(5 if pid < 10 else 4)]


def fake_freeze(source):
    return {"files": {source.run_id + "/" + name: {"sha256": "a" * 64} for name in source.input_files},
            "provenance": {"synthetic_only": True}}


def fake_bridges(d, source, rows):
    return [{**item, "reference_logprob_A": -1.0, "reference_logprob_B": -2.0,
             "source_score_sha256": "b" * 64, "tolerance": 1e-5}
            for item in d.select_extrema(rows, source.arms)]


def fake_sanity(d):
    original, swapped = [], []
    for order in d.ORDERS:
        old = row("sanity", "sanity", "synthetic", order, 11)
        old.update({"reference_logprob_A": -8.0 if order == "cur_first" else -0.01,
                    "reference_logprob_B": -0.01 if order == "cur_first" else -8.0,
                    "tolerance": 1e-5, "min_switch_probability": 0.9})
        original.append(old)
        new = row("sanity", "sanity", "synthetic_ba", order, 11, layout="BA")
        new.update({"min_switch_probability": 0.9, "current_letter": new["letters"]["incumbent"]})
        swapped.append(new)
    return original, swapped


def test_extrema_ties_ignore_input_and_outcomes(d):
    rows = [row(pid, bid, arm, order, 99, layout="BA")
            for pid, bid in (("b", "s00"), ("a", "s01"), ("a", "s00"))
            for order in d.ORDERS for arm in d.ARMS]
    for index, item in enumerate(rows):
        item["unrelated_outcome"] = index
    selected = d.select_extrema(list(reversed(rows)))
    assert [(item["condition"], item["order"], item["problem_id"], item["b_id"]) for item in selected] == [
        (arm, order, pid, bid) for arm in d.ARMS for order in d.ORDERS
        for pid, bid in (("a", "s00"), ("b", "s00"))]


def test_repeats_cover_both_physical_orders_even_if_one_is_shorter(d):
    rows = contexts(d, d.ARMS, layout="BA")
    for item in rows:
        item["n_tokens"] = 1000 if item["order"] == "cur_first" else 10
    selected = d.select_repeats(list(reversed(d.select_extrema(rows))))
    assert [(item["order"], item["condition"], item["problem_id"]) for item in selected] == [
        (order, "native_full_ba", "a") for order in d.ORDERS]


@pytest.mark.parametrize("defect", ["missing", "duplicate", "reordered", "AB", "missing-layout", "wrong-condition"])
def test_exact_ba_panel_coverage(d, defect):
    pairs = synthetic_pairs()
    rows = [row(pair["problem_id"], pair["b_id"], arm, order, 99, layout="BA")
            for pair in pairs for order in d.ORDERS for arm in d.ARMS]
    d.coverage({"pairs": pairs}, rows)
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows[-1] = deepcopy(rows[-2])
    elif defect == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    elif defect == "AB":
        rows[0]["letters"] = {"incumbent": "A", "alternative": "B"}
    elif defect == "missing-layout":
        del rows[0]["label_layout"]
    else:
        rows[0]["condition"] = "native_full"
    with pytest.raises(ValueError):
        d.coverage({"pairs": pairs}, rows)


def make_operation(d, directory, source, rows, *, defect=None):
    """Build a complete synthetic authenticated domain, not a patched real pin."""
    source = source._replace(run_id="synthetic-" + source.run_id, stage_sha256="c" * 64,
                             n_study=len(rows), forward_count=len(rows) + 38)
    freeze = fake_freeze(source)
    selected = {d.identity(item) for item in d.select_extrema(rows, source.arms)}
    raw_scores, expected = [], []
    for item in rows:
        fields = {name: item[name] for name in ("problem_id", "b_id", "condition", "order")}
        if d.identity(item) not in selected:
            # Deliberately invalid outcome JSON: successful replay proves it was
            # lexically skipped rather than decoded, copied, or normalized.
            raw_scores.append(d._compact({**fields, "key": d.key(item)})[:-1] + b',"unselected_outcome":NaN}\n')
            continue
        values = {"A": -1.0, "B": -2.0}
        score = {**fields, "key": d.key(item), "context": d.projection(item),
                 "binding": d._binding(source, freeze), "letters": item["letters"],
                 "logprob_A": values["A"], "logprob_B": values["B"], "logprob": values,
                 "logodds_keep": values[item["letters"]["incumbent"]] - values[item["letters"]["alternative"]],
                 "precision": "bf16", "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32",
                 "head_vocabulary": "full"}
        if not expected:
            if defect == "context":
                score["context"]["n_tokens"] += 1
            elif defect == "binding":
                score["binding"]["stage_sha256"] = "d" * 64
            elif defect == "wrong-key":
                score["key"] = "foreign"
            elif defect in ("raw-A", "raw-B"):
                score["logprob_" + defect[-1]] -= 0.1
        raw = d._compact(score) + b"\n"
        raw_scores.append(raw)
        expected.append({**item, "reference_logprob_A": -1.0, "reference_logprob_B": -2.0,
                         "tolerance": 1e-5, "source_score_sha256": d._sha(raw)})
    if defect == "missing":
        raw_scores.pop()
    elif defect == "extra":
        raw_scores.append(raw_scores[0])
    payloads = {"science/" + name: b"{}\n" for name in d.SCIENCE_FILES - {"receipt.json"}}
    payloads["science/scores.jsonl"] = b"".join(raw_scores)
    payloads.update({"ops-" + name: b"{}\n" for name in d.OPS_FILES})
    source = source._replace(approval_sha256=d._sha(payloads["ops-approval.json"]))
    receipt = {"binding": d._binding(source, freeze), "status": "complete", "n_study": source.n_study,
               "n_pairs": 126, "n_problems": 29, "analysis": "not-performed", "paid_continuation": False,
               "sha256": {name: d._sha(payloads["science/" + name]) for name in d.SCIENCE_FILES - {"receipt.json"}}}
    payloads["science/receipt.json"] = d._compact(receipt)
    source = source._replace(receipt_sha256=d._sha(payloads["science/receipt.json"]))
    expectation = d._receipt_expectation(source, freeze)
    payloads["ops-verify.json"] = d._compact(expectation)
    manifest = {"files_sha256": {name: d._sha(raw) for name, raw in payloads.items()},
                "stage_sha256": source.stage_sha256, "approval_sha256": source.approval_sha256,
                "completion_claim": True, "missing_scientific_files": []}
    payloads["export-manifest.json"] = d._compact(manifest)
    payloads["public-output.sha256"] = "".join(f"{d._sha(payloads[name])}  {name}\n" for name in sorted(payloads)).encode()
    with tarfile.open(directory / "public-export.tar", "w:") as bundle:
        member = tarfile.TarInfo("science")
        member.type = tarfile.DIRTYPE
        bundle.addfile(member)
        for name, raw in sorted(payloads.items()):
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            bundle.addfile(member, io.BytesIO(raw))
    source = source._replace(return_sha256=d._sha((directory / "public-export.tar").read_bytes()))
    controller = {"receipt": expectation, "status": "verified-complete", "scientific_complete": True,
                  "stage_sha256": source.stage_sha256, "approval_sha256": source.approval_sha256}
    controller_raw = d._compact(controller)
    (directory / "controller-verify.json").write_bytes(controller_raw)
    source = source._replace(controller_verify_sha256=d._sha(controller_raw))
    (directory / "archive.json").write_bytes(d._compact({"sha256": source.return_sha256,
        "size": (directory / "public-export.tar").stat().st_size, "stage_sha256": source.stage_sha256,
        "completion_claim": True, "approval_sha256": source.approval_sha256, "archive": "public-export.tar"}))
    by_identity = {d.identity(item): item for item in expected}
    expected = [by_identity[d.identity(item)] for item in d.select_extrema(rows, source.arms)]
    source = source._replace(reference_sha256=d.reference_digest(expected))
    return source, freeze, expected


@pytest.mark.parametrize("domain", [0, 1])
def test_both_domains_authenticate_selected_raw_references_without_decoding_others(d, tmp_path, domain):
    source = d.SOURCES[domain]
    rows = contexts(d, source.arms)
    source, freeze, expected = make_operation(d, tmp_path, source, rows)
    actual = d._references(tmp_path, source, freeze, rows, d.select_extrema(rows, source.arms), tmp_path)
    assert actual == expected
    d._validate_references(source, actual, d.select_extrema(rows, source.arms))


@pytest.mark.parametrize("defect", ["context", "binding", "wrong-key", "raw-A", "raw-B", "missing", "extra"])
@pytest.mark.parametrize("domain", [0, 1])
def test_authenticated_wrong_score_projections_or_rows_are_rejected(d, tmp_path, domain, defect):
    source = d.SOURCES[domain]
    rows = contexts(d, source.arms)
    source, freeze, _ = make_operation(d, tmp_path, source, rows, defect=defect)
    with pytest.raises(ValueError):
        d._references(tmp_path, source, freeze, rows, d.select_extrema(rows, source.arms), tmp_path)


@pytest.mark.parametrize("dependency", ["public-export.tar", "controller-verify.json", "archive.json"])
def test_return_authentication_rejects_tampering(d, tmp_path, dependency):
    source = d.SOURCES[1]
    rows = contexts(d, source.arms)
    source, freeze, _ = make_operation(d, tmp_path, source, rows)
    path = tmp_path / dependency
    if dependency == "archive.json":
        value = json.loads(path.read_bytes())
        value["stage_sha256"] = "d" * 64
        path.write_bytes(d._compact(value))
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        with d._verified_return(tmp_path, source, freeze, tmp_path):
            pytest.fail("A changed historical dependency was accepted")


@pytest.mark.parametrize("defect", ["A", "B", "lookup", "text", "source-hash", "ordering", "extra-field"])
def test_reference_checksum_binds_both_raw_letters_and_lookup(d, defect):
    source = d.SOURCES[1]
    rows = contexts(d, source.arms)
    selected = d.select_extrema(rows, source.arms)
    bridges = fake_bridges(d, source, rows)
    source = source._replace(reference_sha256=d.reference_digest(bridges))
    d._validate_references(source, bridges, selected)
    if defect in ("A", "B"):
        bridges[0]["reference_logprob_" + defect] -= 0.1
    elif defect == "lookup":
        bridges[0]["b_id"] = "foreign"
    elif defect == "text":
        bridges[0]["text"] += "foreign"
    elif defect == "source-hash":
        bridges[0]["source_score_sha256"] = "0" * 64
    elif defect == "ordering":
        bridges.reverse()
    else:
        bridges[0]["unselected_outcome"] = -1.0
    with pytest.raises(ValueError):
        d._validate_references(source, bridges, selected)


@pytest.mark.parametrize("defect", [None, "old-ref-A", "old-ref-B", "tolerance", "wrong-letters", "wrong-condition"])
def test_fresh_sanity_uses_swapped_target_without_old_raw_reference(d, monkeypatch, defect):
    original, swapped = fake_sanity(d)
    assert [item["letters"]["alternative"] for item in original] == ["B", "A"]
    assert [item["letters"]["alternative"] for item in swapped] == ["A", "B"]
    if defect in ("old-ref-A", "old-ref-B"):
        swapped[0]["reference_logprob_" + defect[-1]] = -8.0
    elif defect == "tolerance":
        swapped[0]["tolerance"] = 1e-5
    elif defect == "wrong-letters":
        swapped[0]["letters"] = deepcopy(original[0]["letters"])
    elif defect == "wrong-condition":
        swapped[0]["condition"] = "synthetic"
    helper = SimpleNamespace(bridge_rows=lambda root, *, label_layout: original if label_layout == "AB" else swapped)
    monkeypatch.setattr(d, "_stimuli", lambda stage: helper)
    if defect:
        with pytest.raises(ValueError):
            d._sanity(STAGE, STAGE.parent, {"bridge_sanity": original})
    else:
        assert d._sanity(STAGE, STAGE.parent, {"bridge_sanity": original}) == (original, swapped)


@pytest.mark.parametrize("defect", [None, "raw-A", "raw-B", "order", "counts", "threshold", "parents", "swapped", "repeat"])
def test_portable_replay_uses_only_public_parents_and_pinned_selected_rows(d, monkeypatch, defect):
    panel = {"pairs": synthetic_pairs()}
    rows = [row(pair["problem_id"], pair["b_id"], arm, order, 99, layout="BA")
            for pair in panel["pairs"] for order in d.ORDERS for arm in d.ARMS]
    original, swapped = fake_sanity(d)
    sources, parents, selections, bridges = [], {}, [], []
    for template in d.SOURCES:
        historical = contexts(d, template.arms)
        selected = d.select_extrema(historical, template.arms)
        refs = fake_bridges(d, template, historical)
        source = template._replace(reference_sha256=d.reference_digest(refs))
        sources.append(source)
        old_plan = {"bridge_sanity": original, "tokenizer": {"synthetic_only": True},
                    "synthetic_source_sha256": "e" * 64}
        parents[source.run_id] = (fake_freeze(source), panel, historical, old_plan)
        selections.append(selected)
        bridges.extend(refs)
    parents[sources[1].run_id][3]["old_full_bridges"] = deepcopy(bridges[:8])
    # Only fixture domains/public inputs are substituted; all reference, schema,
    # selection, target, threshold and commitment checks remain enabled.
    monkeypatch.setattr(d, "SOURCES", tuple(sources))
    monkeypatch.setattr(d, "_public", lambda root: parents)
    monkeypatch.setattr(d, "_sanity", lambda *args: (original, swapped))
    def forbidden(*args, **kwargs):
        pytest.fail("Portable replay opened an old scientific return")
    monkeypatch.setattr(d, "_verified_return", forbidden)
    monkeypatch.setattr(d, "_references", forbidden)
    plan = d._plan(parents, original, swapped, selections, bridges, rows)
    d.validate_plan(STAGE.parent, STAGE, rows, plan)
    if defect in ("raw-A", "raw-B"):
        plan["historical_bridges"][8]["reference_logprob_" + defect[-1]] -= 0.1
    elif defect == "order":
        plan["historical_selection"].reverse()
    elif defect == "counts":
        plan["counts"]["total"] -= 1
    elif defect == "threshold":
        plan["thresholds"]["raw_letter_absolute_tolerance"] *= 2
    elif defect == "parents":
        plan["source_parents"][sources[1].run_id]["return_sha256"] = "0" * 64
    elif defect == "swapped":
        plan["swapped_sanity"] = deepcopy(original)
    elif defect == "repeat":
        plan["repeats"][1] = deepcopy(plan["repeats"][0])
    if defect:
        with pytest.raises(ValueError):
            d.validate_plan(STAGE.parent, STAGE, rows, plan)
