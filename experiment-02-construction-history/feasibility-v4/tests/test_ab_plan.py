"""Synthetic offline a/b handoff tests; no weights, private cases or study runtime."""

from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exp02.common import sha256_text


V4 = Path(__file__).resolve().parents[1]


def _save(module, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = module._SAFE._json_bytes(value)
    path.write_bytes(content)
    return module._SAFE._sha(content)


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_ab_plan", V4 / "ab_plan.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_BASE", tmp_path)
    here = tmp_path / "feasibility-v4"
    here.mkdir()
    for name in (*module.IMPLEMENTATION_PATHS, "feasibility-v4/checkpoint_d.py", "feasibility-v4/score_inputs.py",
                 "feasibility-v4/d_curves.py", "feasibility-v4/review_d.py"):
        (tmp_path / name).write_text("synthetic executable: " + name + "\n")
    pairs, rows = [], []
    for index in range(46):
        pair = {"problem_id": f"p{index % 10}", "b_id": f"b{index}", "margin": index % 7 - 3, "target": index % 5}
        pairs.append(pair)
        for order in module.ORDERS:
            for condition in ("a", "b", "d"):
                # Repeated content hashes must not collapse distinct identities.
                text = condition + ":frozen public history and evaluation"
                start = 2
                rows.append({**pair, "condition": condition, "order": order, "incumbent_kind": "A",
                             "letters": {"incumbent": "A", "alternative": "B"} if order == "cur_first"
                             else {"incumbent": "B", "alternative": "A"},
                             "prompt_version": "synthetic-prompt", "eval_prompt_version": "synthetic-eval",
                             "history_flags": {"think_tag_in_assistant": 0, "trimmed_messages": 0},
                             "text": text, "sha256": sha256_text(text), "n_tokens": len(text), "n_tokens_history": start,
                             "spans": {"history": [[0, start]], "history_assistant": [], "eval": [[start, len(text)]]}})
    scoring = tmp_path / "runs" / module.score_inputs.RUN_ID
    scoring.mkdir(parents=True)
    contexts = b"".join(module._SAFE._jsonl_line(row) for row in rows)
    (scoring / "contexts.jsonl").write_bytes(contexts)
    manifest = {"pairs": pairs, "contexts_sha256": module._SAFE._sha(contexts), "dataset_sha256": "a" * 64,
                "protocol_sha256": "b" * 64, "grade_b_result_sha256": "c" * 64,
                "prompt_version": "synthetic-prompt", "eval_prompt_version": "synthetic-eval",
                "implementation_sha256": {"feasibility-v4/" + name: module._SAFE._file_sha(here / name)
                                          for name in ("checkpoint_d.py", "score_inputs.py")}}
    monkeypatch.setattr(module, "MANIFEST_SHA256", _save(module, scoring / "manifest.json", manifest))
    checkpoint = tmp_path / "runs" / module.checkpoint_d.RUN_ID
    checkpoint.mkdir()
    score_bytes = b"".join(module._SAFE._jsonl_line(row) for row in rows if row["condition"] == "d")
    (checkpoint / "scores_d.jsonl").write_bytes(score_bytes)
    monkeypatch.setattr(module, "SCORES_D_SHA256", module._SAFE._sha(score_bytes))
    benchmark = {"synthetic_previously_verified": True}
    monkeypatch.setattr(module, "BENCHMARK_D_SHA256", _save(module, checkpoint / "benchmark.json", benchmark))
    receipt = {"binding": module.checkpoint_d._binding(manifest, module.MANIFEST_SHA256),
               "sha256": {"scores_d.jsonl": module.SCORES_D_SHA256, "benchmark.json": module.BENCHMARK_D_SHA256},
               "metrics": {"d_forward_count": 92}, "wall_seconds": 10.0}
    monkeypatch.setattr(module, "CHECKPOINT_RECEIPT_SHA256", _save(module, checkpoint / "receipt.json", receipt))
    # The frozen checkpoint's full numeric/thermal replay has its own tests. Here
    # retain its external trust boundary while exercising actual file/hash joins.
    def verified(*, expected_sha256):
        if expected_sha256 != module.MANIFEST_SHA256:
            raise ValueError("Unexpected frozen stage")
        for name, digest in receipt["sha256"].items():
            if module._SAFE._file_sha(checkpoint / name) != digest:
                raise ValueError("Frozen checkpoint artifact mismatch")
        return deepcopy(receipt)
    monkeypatch.setattr(module.checkpoint_d, "verify_complete", verified)
    def forbidden(*args, **kwargs):
        pytest.fail("Offline plan preparation crossed the paid/private runtime boundary")
    monkeypatch.setattr(module.checkpoint_d, "_new_scorer", forbidden)
    monkeypatch.setattr(module.checkpoint_d.checkpoint_x, "_hardware", forbidden)
    review_root = tmp_path / module._REVIEW_ROOT
    inputs = {"action": "review-d", "manifest_sha256": module.MANIFEST_SHA256,
              "checkpoint_receipt_sha256": module.CHECKPOINT_RECEIPT_SHA256,
              "implementation_sha256": {name: module._SAFE._file_sha(here / name) for name in ("d_curves.py", "review_d.py")}}
    monkeypatch.setattr(module, "REVIEW_INPUT_SHA256", _save(module, review_root / "inputs.json", inputs))
    positive = [pair for pair in pairs if pair["margin"] == 1]
    n_positive_problems = len({pair["problem_id"] for pair in positive})
    result = {
        "schema": "feasibility-v4-review-d-v1", "action": "review-d",
        "provenance": {"input_receipt": (module._REVIEW_ROOT / "inputs.json").as_posix(),
                       "input_receipt_sha256": module.REVIEW_INPUT_SHA256,
                       **{name: inputs[name] for name in ("manifest_sha256", "checkpoint_receipt_sha256", "implementation_sha256")},
                       **{name: manifest[name] for name in ("dataset_sha256", "contexts_sha256", "protocol_sha256", "grade_b_result_sha256")},
                       "scores_d_sha256": module.SCORES_D_SHA256, "dependencies": {"numpy": "2.5.4", "scipy": "1.18.1"},
                       "checkpoint_verification": "checkpoint_d.verify_complete (read-only)",
                       "consumed_manifest_and_scores_authenticated": True, "private_cases_accessed": False, "paid_runtime_used": False},
        "counts": {"problems": 10, "pairs": 46, "d_cells": 92, "missing_d_cells": 0},
        "checkpoint_performance": {"wall_seconds": 10.0, "metrics": receipt["metrics"]},
        "a": {"status": "unmeasured", "authorized": False}, "b": {"status": "unmeasured", "authorized": False},
        "ab_authorized": False, "further_paid_continuation_authorized": False,
        "curves": {"n_pairs": 46, "n_problems": 10, "raw": {
            "fit": {"status": "ok", "identification": "identified", "beta0": 0.0, "beta1": -0.5, "m50": 0.0},
            "bootstrap": {"draws": 2000, "n_valid_m50": 1993, "min_valid_draws": 1900, "min_contributing_problems": 2,
                          "n_contributing_problems": 10, "method": "percentile", "unit": "problem_id", "confidence": 0.95,
                          "m50_ci95": [-0.5, 0.5], "m50_ci95_suppression_reason": None}}},
        "descriptive": {"smallest_observed_positive_margin": {"margin": 1, "equal_problem_mean_p_switch": 0.6,
                                                               "n_pairs": len(positive), "n_problems": n_positive_problems}},
        "gate": {"status": "pass", "passed": True, "reasons": [], "ab_authorized": False, "components": {
            "negative_slope": {"passed": True, "reason": None, "beta1": -0.5, "slope_threshold": 1e-8},
            "usable_crossing": {"passed": True, "reason": None, "m50": 0.0, "identification": "identified", "observed_support": [-3, 3]},
            "crossing_uncertainty": {"passed": True, "reason": None, "draws": 2000, "n_valid_m50": 1993,
                                     "contributing_problem_clusters": 10, "m50_ci95": [-0.5, 0.5]},
            "empirical_ceiling": {"passed": True, "reason": None, "smallest_observed_positive_margin": 1, "p_switch": 0.6,
                                  "threshold": 0.95, "comparison": "strictly less than", "n_pairs": len(positive),
                                  "n_problems": n_positive_problems}}},
    }
    monkeypatch.setattr(module, "REVIEW_RESULT_SHA256", _save(module, review_root / "result.json", result))
    state = SimpleNamespace(module=module, root=tmp_path, path=tmp_path / module.PLAN_PATH, manifest=manifest, rows=rows,
                            receipt=receipt, result=result, review_root=review_root, scoring=scoring, checkpoint=checkpoint)
    def reseal_review():
        monkeypatch.setattr(module, "REVIEW_RESULT_SHA256", _save(module, review_root / "result.json", result))
    state.reseal_review = reseal_review
    return state


def test_prepare_and_portable_load_preserve_all_pairs_orders_and_no_consent(handoff):
    p, m = handoff, handoff.module
    digest = m.prepare_plan()
    plan, manifest, ab = m.load_plan(digest)
    assert manifest == p.manifest
    assert len(ab) == 184 and all(row["condition"] in ("a", "b") for row in ab)
    cells = Counter((row["problem_id"], row["b_id"], row["condition"], row["order"]) for row in ab)
    expected = {(pair["problem_id"], pair["b_id"], condition, order)
                for pair in p.manifest["pairs"] for condition in m.CONDITIONS for order in m.ORDERS}
    assert set(cells) == expected and set(cells.values()) == {1}
    assert ab == [p.rows[index] for index in plan["ab_context_indices"]]
    assert plan["ab_contexts_sha256"] == hashlib.sha256(b"".join(m._SAFE._jsonl_line(row) for row in ab)).hexdigest()
    assert plan["wall_seconds_limit"] == 1200
    assert plan["ab_authorized"] is False and plan["renewed_budget_authorization_required"] is True
    assert plan["further_paid_continuation_authorized"] is False
    assert not (p.root / m.OUTPUT_ROOT).exists()
    assert not (p.root / "private").exists()


def test_portable_host_needs_no_review_files_or_analysis_imports(handoff, monkeypatch):
    p, m = handoff, handoff.module
    digest = m.prepare_plan()
    # Authenticated controller evidence is deliberately not part of host overlay.
    for path in p.review_root.iterdir():
        path.unlink()
    (p.root / "feasibility-v4/review_d.py").unlink()
    (p.root / "feasibility-v4/d_curves.py").unlink()
    import builtins
    original = builtins.__import__
    def limited(name, *args, **kwargs):
        if name in {"review_d", "d_curves", "scipy", "torch", "transformers"}:
            pytest.fail("Portable handoff tried to import an analysis/model runtime")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", limited)
    _, _, ab = m.load_plan(digest)
    assert len(ab) == 184


def test_prepare_cli_requires_explicit_action_and_prints_canonical_digest(handoff, capsys):
    p, m = handoff, handoff.module
    with pytest.raises(SystemExit) as error:
        m.main([])
    assert error.value.code == 2 and not p.path.exists()
    capsys.readouterr()
    assert m.main(["--prepare"]) == 0
    assert capsys.readouterr().out == m._SAFE._file_sha(p.path) + "\n"


@pytest.mark.parametrize("digest", [None, "", "A" * 64, "f" * 63, "x" * 64, 1])
def test_load_requires_external_digest_before_touching_inputs(handoff, monkeypatch, digest):
    m = handoff.module
    monkeypatch.setattr(m._SAFE, "_read", lambda path: pytest.fail("Read before validating external SHA"))
    with pytest.raises(ValueError, match="SHA256"):
        m.load_plan(digest)


def test_prepare_is_byte_identical_and_rejects_different_or_partial_outputs(handoff):
    p, m = handoff, handoff.module
    first = m.prepare_plan()
    before, inode = p.path.read_bytes(), p.path.stat().st_ino
    assert m.prepare_plan() == first and p.path.read_bytes() == before and p.path.stat().st_ino == inode
    p.path.write_bytes(b'{"partial":')
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        m.prepare_plan()
    assert p.path.read_bytes() == b'{"partial":'


def test_identical_prepare_after_normal_packaging_preserves_all_files(handoff, monkeypatch):
    p, m = handoff, handoff.module
    digest = m.prepare_plan()
    contents = {"offline-check.json": b'{"checked": true}\n', "host-overlay.tar.gz": b"synthetic packaged bytes"}
    for name, content in contents.items():
        (p.path.parent / name).write_bytes(content)
    inodes = {path.name: path.stat().st_ino for path in p.path.parent.iterdir()}
    original_read = m._SAFE._read
    def without_packaging_inputs(path):
        if path.name in contents:
            pytest.fail("Preparation read a packaging artifact as an input")
        return original_read(path)
    monkeypatch.setattr(m._SAFE, "_read", without_packaging_inputs)
    assert m.prepare_plan() == digest
    assert {path.name: path.stat().st_ino for path in p.path.parent.iterdir()} == inodes
    assert m._SAFE._file_sha(p.path) == digest
    assert all((p.path.parent / name).read_bytes() == content for name, content in contents.items())


@pytest.mark.parametrize("change", ["missing_inputs", "different_inputs", "symlink", "directory", "junk"])
def test_packaging_cannot_bypass_create_only_or_regular_file_guards(handoff, change):
    p, m = handoff, handoff.module
    m.prepare_plan()
    packaged = p.path.parent / "host-overlay.tar.gz"
    packaged.write_bytes(b"original package")
    if change == "missing_inputs":
        p.path.unlink()
    elif change == "different_inputs":
        p.path.write_bytes(b"previous different handoff")
    elif change == "symlink":
        packaged.unlink()
        target = p.root / "outside.tar.gz"
        target.write_bytes(b"outside")
        packaged.symlink_to(target)
    elif change == "directory":
        packaged.unlink()
        packaged.mkdir()
    else:
        (p.path.parent / "unexpected.json").write_bytes(b"junk")
    before = p.path.read_bytes() if p.path.exists() else None
    with pytest.raises(FileExistsError):
        m.prepare_plan()
    assert (p.path.read_bytes() if p.path.exists() else None) == before


def test_ab_staging_scratch_is_not_silently_recovered(handoff):
    p, m = handoff, handoff.module
    p.path.parent.mkdir(parents=True)
    scratch = p.path.parent / ".inputs.json.abandoned.tmp"
    scratch.write_text("partial original")
    with pytest.raises(FileExistsError, match="partial"):
        m.prepare_plan()
    assert scratch.read_text() == "partial original" and not p.path.exists()


@pytest.mark.parametrize("where", ["plan", "parent", "receipt", "contexts", "implementation"])
def test_symlink_inputs_or_outputs_fail_closed(handoff, where):
    p, m = handoff, handoff.module
    if where == "parent":
        target = p.root / "elsewhere"
        target.mkdir()
        p.path.parent.parent.mkdir(parents=True, exist_ok=True)
        p.path.parent.symlink_to(target, target_is_directory=True)
    else:
        path = {"plan": p.path, "receipt": p.checkpoint / "receipt.json",
                "contexts": p.scoring / "contexts.jsonl", "implementation": p.root / m.IMPLEMENTATION_PATHS[1]}[where]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            target = path.with_name(path.name + ".original")
            path.rename(target)
        else:
            target = p.root / "identical-looking.json"
            target.write_text("{}\n")
        path.symlink_to(target)
    with pytest.raises(ValueError, match="Symlink|symlink"):
        m.prepare_plan()


@pytest.mark.parametrize("status", ["incomplete", "failed", "complete"])
def test_prepare_never_reuses_any_existing_ab_attempt(handoff, status):
    p, m = handoff, handoff.module
    output = p.root / m.OUTPUT_ROOT
    output.mkdir(parents=True)
    (output / "outcome.json").write_text(json.dumps({"status": status}))
    with pytest.raises(FileExistsError, match="attempt already exists"):
        m.prepare_plan()
    assert not p.path.exists()


@pytest.mark.parametrize("field", ["manifest", "receipt", "scores", "benchmark", "review", "review_inputs"])
def test_authenticated_upstream_bytes_cannot_be_replaced(handoff, field):
    p, m = handoff, handoff.module
    path = {"manifest": p.scoring / "manifest.json", "receipt": p.checkpoint / "receipt.json",
            "scores": p.checkpoint / "scores_d.jsonl", "benchmark": p.checkpoint / "benchmark.json",
            "review": p.review_root / "result.json", "review_inputs": p.review_root / "inputs.json"}[field]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="mismatch"):
        m.prepare_plan()
    assert not p.path.exists()


@pytest.mark.parametrize("name", ["ab_plan.py", "checkpoint_ab.py", "run_ab.sh", "score_inputs.py", "checkpoint_d.py"])
def test_portable_load_rejects_new_or_frozen_executable_drift(handoff, name):
    p, m = handoff, handoff.module
    digest = m.prepare_plan()
    (p.root / "feasibility-v4" / name).write_text("changed executable\n")
    with pytest.raises(ValueError, match="drift|handoff"):
        m.load_plan(digest)


@pytest.mark.parametrize("change", ["index_missing", "index_duplicate", "index_d", "index_reordered", "index_bool", "consent", "timer", "review_pin"])
def test_even_resealed_plan_cannot_change_frozen_index_or_authorization(handoff, change):
    p, m = handoff, handoff.module
    m.prepare_plan()
    plan = json.loads(p.path.read_bytes())
    if change == "index_bool":
        plan["ab_context_indices"][0] = False
    elif change == "index_missing":
        plan["ab_context_indices"].pop()
    elif change == "index_duplicate":
        plan["ab_context_indices"][1] = plan["ab_context_indices"][0]
    elif change == "index_d":
        plan["ab_context_indices"][0] = next(index for index, row in enumerate(p.rows) if row["condition"] == "d")
    elif change == "index_reordered":
        plan["ab_context_indices"].reverse()
    elif change == "consent":
        plan["ab_authorized"] = True
    elif change == "timer":
        plan["wall_seconds_limit"] = 1201
    else:
        plan["review_d_result_sha256"] = "0" * 64
    digest = _save(m, p.path, plan)
    with pytest.raises(ValueError, match="handoff"):
        m.load_plan(digest)


@pytest.mark.parametrize("change", ["duplicate", "missing", "margin", "target", "letters", "prompt", "span", "hash", "condition"])
def test_context_projection_cannot_drop_or_relabel_pair_order_cells(handoff, change):
    p, m = handoff, handoff.module
    rows = deepcopy(p.rows)
    if change == "duplicate":
        rows[1] = deepcopy(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "margin":
        rows[0]["margin"] += 1
    elif change == "target":
        rows[0]["target"] += 1
    elif change == "letters":
        rows[0]["letters"] = {"incumbent": "B", "alternative": "A"}
    elif change == "prompt":
        rows[0]["eval_prompt_version"] = "changed"
    elif change == "span":
        rows[0]["spans"]["eval"] = [[1, 2]]
    elif change == "hash":
        rows[0]["text"] += "changed"
    else:
        rows[0]["condition"] = "c"
    with pytest.raises(ValueError):
        m._ab_contexts(p.manifest, rows)


@pytest.mark.parametrize("change", ["provenance", "counts", "measured", "consent", "gate", "valid_draws", "clusters", "threshold", "ceiling", "crossing"])
def test_resealed_controller_evidence_cannot_relax_frozen_gate_or_ab_boundary(handoff, change):
    p, m = handoff, handoff.module
    result = p.result
    if change == "provenance":
        result["provenance"]["private_cases_accessed"] = True
    elif change == "counts":
        result["counts"]["missing_d_cells"] = 1
    elif change == "measured":
        result["a"]["status"] = "measured"
    elif change == "consent":
        result["ab_authorized"] = True
    elif change == "gate":
        result["gate"]["passed"] = False
    elif change == "valid_draws":
        result["curves"]["raw"]["bootstrap"]["n_valid_m50"] = 1899
        result["gate"]["components"]["crossing_uncertainty"]["n_valid_m50"] = 1899
    elif change == "clusters":
        result["curves"]["raw"]["bootstrap"]["n_contributing_problems"] = 1
    elif change == "threshold":
        result["curves"]["raw"]["bootstrap"]["min_valid_draws"] = 1800
    elif change == "ceiling":
        result["descriptive"]["smallest_observed_positive_margin"]["equal_problem_mean_p_switch"] = 0.95
        result["gate"]["components"]["empirical_ceiling"]["p_switch"] = 0.95
    else:
        result["curves"]["raw"]["fit"]["m50"] = 100
        result["gate"]["components"]["usable_crossing"]["m50"] = 100
    p.reseal_review()
    with pytest.raises(ValueError):
        m.prepare_plan()
    assert not p.path.exists()


def test_controller_rejects_current_reviewer_code_drift(handoff):
    p, m = handoff, handoff.module
    (p.root / "feasibility-v4/d_curves.py").write_text("new bootstrap implementation\n")
    with pytest.raises(ValueError, match="reviewer"):
        m.prepare_plan()
    assert not p.path.exists()


def test_noncanonical_or_untrusted_plan_is_rejected_before_predecessor(handoff, monkeypatch):
    p, m = handoff, handoff.module
    digest = m.prepare_plan()
    original = p.path.read_bytes()
    p.path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        m.load_plan(digest)
    with pytest.raises(ValueError, match="canonical"):
        m.load_plan(m._SAFE._file_sha(p.path))
