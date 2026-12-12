"""Isolated CPU contracts; no weights, real scores, GPU, network or publication."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest

STAGE = Path(__file__).resolve().parent
BASE = STAGE.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def modules():
    return (load("matched_checkpoint_contract", STAGE / "checkpoint.py"),
            load("matched_diagnostic_contract", STAGE / "diagnostics.py"))


@pytest.fixture
def scratch():
    # Even disposable test outputs stay inside this new RID.
    with tempfile.TemporaryDirectory(prefix=".checkpoint-test-", dir=STAGE) as directory:
        yield Path(directory)


def forbidden(*args, **kwargs):
    pytest.fail("CPU contract crossed a model, CUDA, external score or publication boundary")


def row(pid, bid, arm, order, tokens):
    text = f"SYNTHETIC CONTRACT ONLY:{pid}:{bid}:{arm}:{order}:" + "x" * tokens
    size = len(text)
    return {"problem_id": pid, "b_id": bid, "condition": arm, "order": order,
            "letters": ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                        else {"incumbent": "B", "alternative": "A"}),
            "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "token_ids_sha256": hashlib.sha256(json.dumps(list(range(size)), separators=(",", ":")).encode()).hexdigest(),
            "letter_token_ids": {"A": 100, "B": 101}, "n_tokens": size, "n_tokens_history": 10,
            "spans": {"history": [[0, 10]], "history_assistant": [[3, 9]], "eval": [[10, size]]},
            "span_predictable_tokens": {"history": 10, "history_assistant": 6, "eval": size - 10},
            "span_token_indices_sha256": "9" * 64}


def small_rows(d, arms=None):
    return [row("synthetic", bid, arm, order, 10 if bid == "s00" else 20)
            for bid in ("s00", "s01") for order in d.ORDERS for arm in (arms or d.ARMS)]


def fake_freeze(d):
    return {"files": {d.PREDECESSOR + "/" + name: {"sha256": "a" * 64}
                      for name in ("panel.json", "stimuli.jsonl", "contexts.jsonl", "diagnostic-plan.json")},
            "provenance": {"synthetic_only": True}}


def fake_bridges(d, old):
    return [{**item, "reference_logprob_A": -1.0, "reference_logprob_B": -2.0,
             "source_score_sha256": "b" * 64, "tolerance": 1e-5} for item in d.select_extrema(old, d.OLD_ARMS)]


def fake_old_plan(d):
    sanity = []
    for order in d.ORDERS:
        item = row("sanity", "sanity", "synthetic", order, 0)
        item.update({"n_tokens_history": 0, "spans": {"history": [], "history_assistant": []},
                     "span_predictable_tokens": {"history": 0, "history_assistant": 0},
                     "reference_logprob_A": -8.0 if order == "cur_first" else -0.01,
                     "reference_logprob_B": -0.01 if order == "cur_first" else -8.0,
                     "tolerance": 1e-5, "min_switch_probability": 0.9})
        sanity.append(item)
    return {"bridge_sanity": sanity, "tokenizer": {"synthetic_only": True}, "synthetic_source_sha256": "c" * 64}


def test_arm_order_extrema_ties_and_distinct_repeats(modules):
    _, d = modules
    rows = [row(pid, bid, arm, order, 0) for pid, bid in (("b", "s00"), ("a", "s01"), ("a", "s00"))
            for arm in d.ARMS for order in d.ORDERS]
    # Equalize lengths explicitly so identity, not fixture text length, breaks ties.
    for item in rows:
        item["n_tokens"] = 99
    selected = d.select_extrema(list(reversed(rows)))
    assert [(item["condition"], item["order"], item["problem_id"], item["b_id"]) for item in selected] == [
        (arm, order, pid, bid) for arm in d.ARMS for order in d.ORDERS
        for pid, bid in (("a", "s00"), ("b", "s00"))]
    repeats = d.select_repeats(selected)
    assert [d.identity(item) for item in repeats] == [
        ("a", "s00", "alt_first", "native_matched"), ("a", "s00", "cur_first", "native_matched")]
    assert len({d.identity(item) for item in repeats}) == 2


@pytest.mark.parametrize("defect", ["missing", "extra", "duplicate", "reordered", "letters"])
def test_exact_panel_coverage(modules, defect):
    c, d = modules
    pairs = [{"problem_id": f"p{pid:02d}", "b_id": f"s{bid:02d}"}
             for pid in range(29) for bid in range(5 if pid < 10 else 4)]
    rows = [row(pair["problem_id"], pair["b_id"], arm, order, 0)
            for pair in pairs for order in d.ORDERS for arm in d.ARMS]
    panel = {"pairs": pairs}
    c._coverage(panel, rows)
    d.coverage(panel, rows)
    if defect == "missing":
        rows.pop()
    elif defect == "extra":
        rows.append(deepcopy(rows[-1]))
    elif defect == "duplicate":
        rows[-1] = deepcopy(rows[-2])
    elif defect == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows[0]["letters"] = {"incumbent": "B", "alternative": "A"}
    for validate in (c._coverage, d.coverage):
        with pytest.raises(ValueError):
            validate(panel, rows)


def test_unselected_outcomes_are_lexically_skipped(modules, monkeypatch):
    _, d = modules
    raw = b'{"logprob_A":NaN,"context":{"nested":"key,}\\\""},"problem_id":"p","condition":"native_full","b_id":"s00","order":"cur_first","key":"p|native_full|s00|cur_first"}\n'
    assert d._identity_fields(raw) == {"problem_id": "p", "condition": "native_full", "b_id": "s00",
                                      "order": "cur_first", "key": "p|native_full|s00|cur_first"}


@pytest.mark.parametrize("defect", [None, "wrong-lookup", "context", "raw-A", "raw-B", "missing", "extra"])
def test_selected_old_score_identity_and_raw_projection(modules, monkeypatch, defect):
    _, d = modules
    old = small_rows(d, d.OLD_ARMS)
    selected = d.select_extrema(old, d.OLD_ARMS)
    extra = row("unselected", "s99", "native_final_code", "cur_first", 1)
    all_rows = [*old, extra]
    freeze = fake_freeze(d)
    serialized = []
    for item in old:
        values = {"A": -1.0, "B": -2.0}
        score = {**{name: item[name] for name in ("problem_id", "b_id", "condition", "order", "letters")},
                 "key": d.key(item), "context": d.projection(item), "binding": d._binding(freeze),
                 "logprob_A": values["A"], "logprob_B": values["B"], "logprob": values,
                 "logodds_keep": values[item["letters"]["incumbent"]] - values[item["letters"]["alternative"]],
                 "precision": "bf16", "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32", "head_vocabulary": "full"}
        serialized.append(score)
    if defect == "wrong-lookup":
        serialized[0]["key"] = "foreign|native_full|s00|cur_first"
    elif defect == "context":
        serialized[0]["context"]["n_tokens"] += 1
    elif defect in ("raw-A", "raw-B"):
        serialized[0]["logprob_" + defect[-1]] -= 1
    elif defect == "missing":
        serialized.pop()
    elif defect == "extra":
        serialized.append(deepcopy(serialized[0]))
    # An unselected outcome value is intentionally not valid numeric JSON.
    # Decoding any whole unselected row is forbidden by the test below.
    unselected = {**{name: extra[name] for name in ("problem_id", "b_id", "condition", "order")},
                  "key": d.key(extra), "unselected_outcome_must_not_decode": True}
    payload = b"".join(d._compact(item) + b"\n" for item in [*serialized, unselected])
    loads = d._loads
    def guarded_loads(raw):
        assert b"unselected_outcome_must_not_decode" not in raw
        return loads(raw)
    monkeypatch.setattr(d, "_loads", guarded_loads)
    @contextmanager
    def verified(*args):
        yield SimpleNamespace(extractfile=lambda member: io.BytesIO(payload)), "synthetic-member"
    monkeypatch.setattr(d, "_verified_return", verified)
    if defect:
        with pytest.raises(ValueError):
            d._references(BASE, freeze, all_rows, selected)
    else:
        result = d._references(BASE, freeze, all_rows, selected)
        assert [d.identity(item) for item in result] == [d.identity(item) for item in selected]
        assert all(item["reference_logprob_A"] == -1 and item["reference_logprob_B"] == -2 for item in result)
        assert all(d.projection(item) == d.projection(source) for item, source in zip(result, selected, strict=True))


@pytest.mark.parametrize("defect", ["A", "B", "lookup", "text", "score-hash", "old-order", "new-order", "repeats", "counts"])
def test_portable_plan_rejects_reference_or_selection_changes(modules, monkeypatch, defect):
    _, d = modules
    rows, old = small_rows(d), small_rows(d, d.OLD_ARMS)
    selected = d.select_extrema(old, d.OLD_ARMS)
    bridges = fake_bridges(d, old)
    old_plan = fake_old_plan(d)
    monkeypatch.setattr(d, "_public", lambda root: (fake_freeze(d), {}, old, old_plan))
    monkeypatch.setattr(d, "coverage", lambda *args, **kwargs: None)
    monkeypatch.setattr(d, "_verified_return", forbidden)
    monkeypatch.setattr(d, "REFERENCE_SHA256", d.reference_digest(bridges))
    plan = d._plan(old_plan, selected, bridges, rows)
    d.validate_plan(BASE, STAGE, rows, plan)
    if defect in ("A", "B"):
        plan["old_full_bridges"][0]["reference_logprob_" + defect] -= 0.1
    elif defect == "lookup":
        plan["old_full_bridges"][0]["b_id"] = "foreign"
    elif defect == "text":
        plan["old_full_bridges"][0]["text"] += "foreign"
    elif defect == "score-hash":
        plan["old_full_bridges"][0]["source_score_sha256"] = "0" * 64
    elif defect == "old-order":
        plan["old_full_bridges"].reverse()
    elif defect == "new-order":
        plan["extrema"].reverse()
    elif defect == "repeats":
        plan["repeats"][1] = deepcopy(plan["repeats"][0])
    else:
        plan["counts"]["total"] -= 1
    with pytest.raises(ValueError):
        d.validate_plan(BASE, STAGE, rows, plan)


@pytest.mark.parametrize("letter", ["A", "B"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_both_signed_raw_old_bridge_drifts_fail(modules, letter, sign):
    c, _ = modules
    context = {"reference_logprob_A": -1.0, "reference_logprob_B": -2.0}
    values = {"A": -1.0, "B": -2.0}
    values[letter] += sign * 1.0001e-5
    with pytest.raises(ValueError, match="Raw A/B"):
        c._gate_item({"logprob": values}, "old_full_bridges", context, {}, None)


def test_old_bridge_has_no_preference_gate_and_detects_common_offset(modules):
    c, _ = modules
    context = {"reference_logprob_A": -20.0, "reference_logprob_B": -0.001,
               "letters": {"incumbent": "A", "alternative": "B"}}
    values = {"A": -20.0, "B": -0.001}
    assert c._gate_item({"logprob": values}, "old_full_bridges", context, {}, None) == {
        "abs_logprob_difference": {"A": 0.0, "B": 0.0}}
    with pytest.raises(ValueError, match="Raw A/B"):
        c._gate_item({"logprob": {letter: value - 1e-4 for letter, value in values.items()}},
                     "old_full_bridges", context, {}, None)


@pytest.fixture
def synthetic(modules, scratch, monkeypatch):
    c, dplan = modules
    monkeypatch.syspath_prepend(str(BASE / "src"))
    monkeypatch.syspath_prepend(str(BASE / "feasibility-v4"))
    d = importlib.import_module("checkpoint_d")
    ab = importlib.import_module("checkpoint_ab")
    common = importlib.import_module("exp02.common")
    previous = load("matched_thermal_contract", BASE / "phase1-final-code-v1/checkpoint.py")
    helpers = SimpleNamespace(d=d, ab=ab, common=common, previous=previous, expected_span_counts={})
    stage = scratch / c.RUN_ID
    stage.mkdir()
    monkeypatch.setattr(c, "_BASE", scratch)
    monkeypatch.setattr(c, "_STAGE", stage)
    monkeypatch.setenv("EXP02_MATCHED_SUPERVISOR_TOKEN", "e" * 32)
    rows, old = small_rows(dplan), small_rows(dplan, dplan.OLD_ARMS)
    old_plan = fake_old_plan(dplan)
    plan = dplan._plan(old_plan, dplan.select_extrema(old, dplan.OLD_ARMS), fake_bridges(dplan, old), rows)
    freeze = {"files": {c.RUN_ID + "/" + name: {"sha256": "f" * 64} for name in
                        ("panel.json", "stimuli.jsonl", "contexts.jsonl", "audit.json", "diagnostic-plan.json")},
              "provenance": {"synthetic_only": True}}
    inputs = SimpleNamespace(root=scratch, stage=stage, freeze=freeze, panel={}, study=rows, plan=plan,
                             helpers=helpers, pin="f" * 64)
    p = SimpleNamespace(c=c, inputs=inputs, output=scratch / "runs" / c.RUN_ID, calls=[], hook=None,
                        production_inputs=c._inputs, production_measure=c._measure)
    all_rows = [*rows, *plan["bridge_sanity"], *plan["old_full_bridges"]]
    for item in all_rows:
        helpers.expected_span_counts[c._key(item)] = {name: item["span_predictable_tokens"][name] for name in d._spans(item)}
    identity = {"hardware": dict(c.GPU), "device": "cuda:0", "dependencies": dict(c.DEPENDENCIES), "python": "3.13.13",
                "scorer": {"model": c.MODEL, "revision": c.REVISION, "text_only": True, "precision": "bf16", "quantization": None,
                           "dtype": "torch.bfloat16", "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32",
                           "head_matmul_precision": "ieee", "gpu_name": c.GPU["name"], "torch_version": c.DEPENDENCIES["torch"],
                           "transformers_version": c.DEPENDENCIES["transformers"],
                           "flash_linear_attention_version": c.DEPENDENCIES["flash-linear-attention"], **c.KERNEL, **c.HEAD,
                           "allocated_gib": 20.0, "reserved_gib": 21.0, "device_used_gib": 22.0},
                "numerical_settings": {"float32_matmul_precision": "highest", "global_fp32_precision": "none",
                    "cuda_matmul_fp32_precision": "none", "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": True,
                    "cudnn_benchmark": False, "cudnn_deterministic": False, "cudnn_version": 91900, "cuda_version": "12.8",
                    "attention_implementation": "sdpa", "logit_chunk_size": 64, "backbone_dtype": "torch.bfloat16",
                    "backbone_all_bf16": True, "head_dtype": "torch.float32", "head_vocabulary": "full",
                    "model_eval": True, "model_requires_grad": False},
                "model_cache": {"model": c.MODEL, "revision": c.REVISION, "snapshot": "/SYNTHETIC-ONLY/cache", "read_only": True,
                                "files": {name: {"size": 10, "sha256": digest} for name, digest in c.MODEL_FILES_SHA256.items()}}}
    p.identity = identity
    auth = {"run_id": c.RUN_ID, "stage_sha256": inputs.pin, "approval_sha256": "a" * 64, "operation_token": "e" * 32,
            "supervisor_identity": {"pid": 200, "ppid": 100, "pgid": 200, "start_ticks": 10},
            "watchdog_identity": {"pid": 100, "ppid": 50, "pgid": 100, "start_ticks": 9}}
    monkeypatch.setattr(c, "_inputs", lambda pin, *, cpu: inputs)
    monkeypatch.setattr(c, "_authorize", lambda value, token: deepcopy(auth))
    monkeypatch.setattr(c, "_runtime", lambda value: (dict(c.DEPENDENCIES), deepcopy(identity["model_cache"])))
    def live(*args):
        c._validate_identity(identity, helpers)
        return deepcopy(identity)
    monkeypatch.setattr(c, "_live_identity", live)
    class Scorer:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def score(self, text, *, spans):
            source = next(item for item in all_rows if item["text"] == text)
            p.calls.append(c._key(source))
            values = ({letter: source[f"reference_logprob_{letter}"] for letter in ("A", "B")}
                      if "reference_logprob_A" in source else {"A": -1.0, "B": -2.0})
            result = SimpleNamespace(logprob=values, n_tokens=source["n_tokens"], span_nll={name: {
                "n_tokens": source["span_predictable_tokens"][name],
                "mean_nll": 1.0 if source["span_predictable_tokens"][name] else None} for name in spans})
            self.last_forward_report = {"n_tokens": result.n_tokens, "seconds": 0.01, "backbone_seconds": 0.005,
                                       "estimated_peak_vram_gib": 30.0, "peak_allocated_gib": 28.0, "peak_reserved_gib": 31.0}
            if p.hook:
                p.hook(source, result)
            return result
    monkeypatch.setattr(d, "_new_scorer", lambda guard: Scorer())
    def measure(scorer, item, kind, value, *, on_score=None):
        if on_score:
            on_score()
        result, metric = d._measure(scorer, item, kind)
        metric.update({"token_ids_sha256": item["token_ids_sha256"], "full_spans_sha256": c._digest(item["spans"]),
                       "letter_token_ids": item["letter_token_ids"], "wall_seconds": 0.02})
        c._metric(metric, item, kind, helpers)
        c._logprobs(result.logprob, helpers)
        return result, metric
    monkeypatch.setattr(c, "_measure", measure)
    thermal = {"n_samples": 1, "n_invalid": 0, "n_pauses": 0, "paused_seconds": 0.0,
               "max_cpu_pkg_c": 40.0, "max_acpitz_c": 40.0, "max_gpu_c": 40.0}
    class Guard:
        def __init__(self, path):
            self.path = path
        def __enter__(self):
            self.path.write_text(json.dumps({"time": "2026-12-08T00:00:00+00:00", "cpu_pkg_c": 40.0,
                "acpitz_c": 40.0, "gpu_c": 40.0, "invalid": [], "paused": False}) + "\n")
            return self
        def __exit__(self, *args):
            pass
        def stats(self):
            return deepcopy(thermal)
    @contextmanager
    def lock():
        yield
    monkeypatch.setattr(d, "_guard", Guard)
    helpers.common = SimpleNamespace(create_json=common.create_json, gpu_lock=lock)
    return p


def test_all_twenty_gates_precede_fresh_study_and_cpu_complete_replay(synthetic, monkeypatch):
    p = synthetic
    c = p.c
    receipt = c.run(expected_stage_sha256=p.inputs.pin)
    expected = [c._key(item) for _, contexts, _ in c._selected(p.inputs.study, p.inputs.plan) for item in contexts]
    assert len(expected) == 20
    assert p.calls == [*expected, *[c._key(item) for item in p.inputs.study]]
    assert receipt["metrics"]["forward_count"] == len(p.inputs.study) + 20
    assert receipt["metrics"]["diagnostic_completed"] == 20
    # Completion replay must not touch measurement/runtime/GPU code.
    for name in ("_runtime", "_live_identity", "_measure"):
        monkeypatch.setattr(c, name, forbidden)
    monkeypatch.setattr(p.inputs.helpers.common, "gpu_lock", forbidden)
    verified = c.verify_complete(expected_stage_sha256=p.inputs.pin)
    assert verified["forward_count"] == len(p.inputs.study) + 20
    before = list(p.calls)
    with pytest.raises(FileExistsError):
        c.run(expected_stage_sha256=p.inputs.pin)
    assert p.calls == before


@pytest.mark.parametrize("letter", ["A", "B"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_failed_old_bridge_never_enters_study_or_retries(synthetic, letter, sign):
    p = synthetic
    def drift(source, result):
        if source["condition"] == "native_full":
            result.logprob[letter] += sign * 2e-5
    p.hook = drift
    with pytest.raises(ValueError, match="Raw A/B"):
        p.c.run(expected_stage_sha256=p.inputs.pin)
    assert len(p.calls) == 3  # two synthetic sanity calls, then first old full bridge
    assert not (p.output / "scores.jsonl").exists()
    assert not (p.output / "receipt.json").exists()
    failure = p.c._read(p.output / "failure.json")
    assert failure["study_attempted"] == 0 and failure["diagnostic_attempted"] == 3
    with pytest.raises(FileExistsError):
        p.c.run(expected_stage_sha256=p.inputs.pin)
    assert len(p.calls) == 3


@pytest.mark.parametrize("defect", ["missing", "extra", "duplicate"])
def test_complete_rejects_noncomplete_study_cells(synthetic, defect):
    p = synthetic
    scores = [{} for _ in p.inputs.study]
    if defect == "missing":
        scores.pop()
    elif defect == "extra":
        scores.append({})
    else:
        scores = [dict(p.inputs.study[0]) for _ in p.inputs.study]
    with pytest.raises((ValueError, KeyError)):
        p.c._validate_scores(scores, p.inputs, {}, "0" * 64)


def test_direct_run_has_no_authority_or_markers(modules, scratch, monkeypatch):
    c, _ = modules
    monkeypatch.setattr(c, "_BASE", scratch)
    monkeypatch.delenv("EXP02_MATCHED_SUPERVISOR_TOKEN", raising=False)
    monkeypatch.setattr(c, "_inputs", forbidden)
    with pytest.raises(ValueError, match="owned authorized"):
        c.run(expected_stage_sha256="f" * 64)
    assert not (scratch / "runs").exists()


@pytest.mark.parametrize("defect", ["run", "stage", "approval", "token", "identity", "extra"])
def test_foreign_authorization_is_rejected(modules, defect):
    c, _ = modules
    value = {"run_id": c.RUN_ID, "stage_sha256": "f" * 64, "approval_sha256": "a" * 64,
             "operation_token": "e" * 32,
             "supervisor_identity": {"pid": 200, "ppid": 100, "pgid": 200, "start_ticks": 10},
             "watchdog_identity": {"pid": 100, "ppid": 50, "pgid": 100, "start_ticks": 9}}
    if defect == "run":
        value["run_id"] = "foreign"
    elif defect == "stage":
        value["stage_sha256"] = "0" * 64
    elif defect == "approval":
        value["approval_sha256"] = "not-a-digest"
    elif defect == "token":
        value["operation_token"] = "missing"
    elif defect == "identity":
        value["supervisor_identity"]["start_ticks"] = 0
    else:
        value["unbound"] = True
    with pytest.raises(ValueError):
        c._validate_authorization_record(value, "f" * 64)


@pytest.mark.parametrize("defect", ["prompt", "tokens", "letter-ids", "answer-boundary"])
def test_preforward_identity_precedes_durable_claim(synthetic, monkeypatch, defect):
    p = synthetic
    item = deepcopy(p.inputs.study[0])
    scorer_module = importlib.import_module("exp02.scorer")
    chat = importlib.import_module("exp02.chat")
    ids = list(range(item["n_tokens"]))
    mapped = {"history": list(range(10)), "history_assistant": list(range(3, 9))}
    monkeypatch.setattr(scorer_module, "span_token_indices", lambda text, spans: (ids, mapped))
    monkeypatch.setattr(chat, "encode", lambda model, text: [*ids, item["letter_token_ids"][text[-1]]])
    scorer = SimpleNamespace(letter_ids=dict(item["letter_token_ids"]), score=forbidden)
    if defect == "prompt":
        item["text"] += "CHANGED"
    elif defect == "tokens":
        item["token_ids_sha256"] = "0" * 64
    elif defect == "letter-ids":
        scorer.letter_ids["A"] += 1
    else:
        monkeypatch.setattr(chat, "encode", lambda model, text: [999])
    claims = []
    with pytest.raises(ValueError, match="pre-forward"):
        p.production_measure(scorer, item, "study", p.inputs, on_score=lambda: claims.append(True))
    assert claims == [] and p.calls == []


def test_paid_run_rejects_cpu_guard_before_authentication(synthetic, monkeypatch):
    p = synthetic
    monkeypatch.setenv("USE_TORCH", "1")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(p.c, "_inputs", p.production_inputs)
    monkeypatch.setattr(p.c, "_authenticate", forbidden)
    with pytest.raises(ValueError, match="fresh USE_TORCH=1"):
        p.c.run(expected_stage_sha256=p.inputs.pin)
    assert not (p.inputs.root / "runs").exists()


@pytest.mark.parametrize("defect", ["missing", "extra", "lookup"])
def test_gate_report_requires_exact_raw_observation_lookup(synthetic, defect):
    p = synthetic
    p.c.run(expected_stage_sha256=p.inputs.pin)
    report = p.c._read(p.output / "diagnostics.json")
    start = p.c._read(p.output / "start.json")
    if defect == "missing":
        report["old_full_bridges"].pop()
    elif defect == "extra":
        report["old_full_bridges"].append(deepcopy(report["old_full_bridges"][0]))
    else:
        report["old_full_bridges"][0], report["old_full_bridges"][1] = (
            report["old_full_bridges"][1], report["old_full_bridges"][0])
    with pytest.raises(ValueError):
        p.c._validate_gates(report, p.inputs, start)


@pytest.mark.parametrize("defect", ["weight", "kernel", "head", "tf32", "hardware"])
def test_portable_identity_rejects_numerical_substitutions(synthetic, defect):
    p = synthetic
    identity = deepcopy(p.identity)
    if defect == "weight":
        name = next(name for name in p.c.MODEL_FILES_SHA256 if name.endswith(".safetensors"))
        identity["model_cache"]["files"][name]["sha256"] = "0" * 64
    elif defect == "kernel":
        identity["scorer"]["linear_attention"] = "unapproved.kernel"
    elif defect == "head":
        identity["numerical_settings"]["head_dtype"] = "torch.bfloat16"
    elif defect == "tf32":
        identity["numerical_settings"]["cuda_matmul_allow_tf32"] = True
    else:
        identity["hardware"]["name"] = "Unapproved accelerator"
    with pytest.raises(ValueError):
        p.c._validate_identity(identity, p.inputs.helpers)


def test_cpu_guard_is_real_idempotent_import_veto(monkeypatch):
    release = load("matched_cpu_guard_contract", STAGE / "release.py")
    for name in tuple(sys.modules):
        if name == "torch" or name.startswith("torch."):
            monkeypatch.delitem(sys.modules, name)
    # Track the guard's write so monkeypatch restores the process afterwards.
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "torch")
    release.install_cpu_guard()
    release.install_cpu_guard()
    assert sys.modules["torch"] is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("torch")


def test_wrong_stage_pin_fails_before_release_import(modules, scratch, monkeypatch):
    c, _ = modules
    stage = scratch / c.RUN_ID
    stage.mkdir()
    (stage / "freeze.json").write_text("{}\n")
    monkeypatch.setattr(c, "_load_module", forbidden)
    with pytest.raises(ValueError, match="external controller pin"):
        c._authenticate(scratch, "f" * 64, cpu=True)


def test_changed_executable_fails_before_release_import(modules, scratch, monkeypatch):
    c, _ = modules
    stage = scratch / c.RUN_ID
    stage.mkdir()
    (stage / "checkpoint.py").write_bytes(b"changed source\n")
    (stage / "release.py").write_bytes(b"must never execute\n")
    freeze = {"files": {c.RUN_ID + "/" + name: {"sha256": "0" * 64}
                         for name in ("checkpoint.py", "release.py")}}
    raw = json.dumps(freeze).encode()
    (stage / "freeze.json").write_bytes(raw)
    monkeypatch.setattr(c, "_load_module", forbidden)
    with pytest.raises(ValueError, match="Executable source"):
        c._authenticate(scratch, hashlib.sha256(raw).hexdigest(), cpu=True)
