"""Synthetic CPU contracts only: never weights, CUDA, network or real scores."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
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
def c():
    return load("letter_checkpoint_contract", STAGE / "checkpoint.py")


@pytest.fixture
def scratch():
    with tempfile.TemporaryDirectory(prefix="letter-checkpoint-test-") as directory:
        yield Path(directory)


def forbidden(*args, **kwargs):
    pytest.fail("CPU contract crossed a model, CUDA, external outcome or publication boundary")


def row(pid, bid, arm, order, tokens=0):
    layout = "BA" if arm.endswith("_ba") else "AB"
    current = ("B" if order == "cur_first" else "A") if layout == "BA" else (
        "A" if order == "cur_first" else "B")
    text = f"SYNTHETIC CONTRACT ONLY:{pid}:{bid}:{arm}:{order}:" + "x" * tokens
    size = len(text)
    item = {"problem_id": pid, "b_id": bid, "condition": arm, "order": order,
            "letters": {"incumbent": current, "alternative": "B" if current == "A" else "A"},
            "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "token_ids_sha256": hashlib.sha256(json.dumps(list(range(size)), separators=(",", ":")).encode()).hexdigest(),
            "letter_token_ids": {"A": 100, "B": 101}, "n_tokens": size, "n_tokens_history": 10,
            "spans": {"history": [[0, 10]], "history_assistant": [[3, 9]], "eval": [[10, size]]},
            "span_predictable_tokens": {"history": 10, "history_assistant": 6, "eval": size - 10},
            "span_token_indices_sha256": "9" * 64}
    if layout == "BA":
        parent = arm.removesuffix("_ba")
        item.update({"label_layout": "BA", "current_letter": current,
                     "parent_run_id": "length-matched-control-v1" if "matched" in arm else "replication-final-code-score-v1",
                     "parent_condition": parent, "parent_layout": "AB",
                     "parent_identity": {"problem_id": pid, "b_id": bid, "condition": parent, "order": order},
                     "parent_context_sha256": "7" * 64, "parent_freeze_sha256": "8" * 64})
    return item


def small_rows(c, arms=None):
    return [row("synthetic", bid, arm, order, 0 if bid == "s00" else 20)
            for bid in ("s00", "s01") for order in c.ORDERS for arm in (arms or c.ARMS)]


def make_plan(c, rows):
    extrema = []
    for arm in c.ARMS:
        for order in c.ORDERS:
            ordered = sorted((item for item in rows if item["condition"] == arm and item["order"] == order),
                             key=lambda item: (item["n_tokens"], item["problem_id"], item["b_id"]))
            extrema.extend((ordered[0], ordered[-1]))
    repeats = [min((item for item in extrema if item["order"] == order),
                   key=lambda item: (-item["n_tokens"], item["condition"], item["problem_id"], item["b_id"]))
               for order in c.ORDERS]
    originals, swapped = [], []
    for order in c.ORDERS:
        original = row("sanity", "sanity", "synthetic", order)
        original.update({"n_tokens_history": 0, "spans": {}, "span_predictable_tokens": {},
                         "reference_logprob_A": -8.0 if order == "cur_first" else -0.01,
                         "reference_logprob_B": -0.01 if order == "cur_first" else -8.0,
                         "tolerance": 1e-5, "min_switch_probability": 0.9})
        originals.append(original)
        changed = row("sanity", "sanity", "synthetic_ba", order)
        changed.update({"n_tokens_history": 0, "spans": {}, "span_predictable_tokens": {},
                        "min_switch_probability": 0.9})
        swapped.append(changed)
    bridges = []
    old = small_rows(c, c.HISTORICAL_ARMS)
    for arm in c.HISTORICAL_ARMS:
        for order in c.ORDERS:
            ordered = sorted((item for item in old if item["condition"] == arm and item["order"] == order),
                             key=lambda item: (item["n_tokens"], item["problem_id"], item["b_id"]))
            bridges.extend({**item, "reference_logprob_A": -1.0, "reference_logprob_B": -2.0,
                            "source_score_sha256": "b" * 64, "tolerance": 1e-5}
                           for item in (ordered[0], ordered[-1]))
    return {"bridge_sanity": originals, "swapped_sanity": swapped, "historical_bridges": bridges,
            "extrema": extrema, "repeats": repeats,
            "source_parents": {"synthetic-parent-only": {"stage_sha256": "a" * 64}}}


@pytest.fixture
def synthetic(c, scratch, monkeypatch):
    monkeypatch.setenv("USE_TORCH", "0")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.syspath_prepend(str(BASE / "src"))
    monkeypatch.syspath_prepend(str(BASE / "feasibility-v4"))
    d = importlib.import_module("checkpoint_d")
    ab = importlib.import_module("checkpoint_ab")
    common = importlib.import_module("exp02.common")
    previous = load("letter_thermal_contract", BASE / "phase1-final-code-v1/checkpoint.py")
    helpers = SimpleNamespace(d=d, ab=ab, common=common, previous=previous)
    stage = scratch / c.RUN_ID
    stage.mkdir()
    monkeypatch.setattr(c, "_BASE", scratch)
    monkeypatch.setattr(c, "_STAGE", stage)
    monkeypatch.setenv(c.SUPERVISOR_TOKEN, "e" * 32)
    rows = small_rows(c)
    plan = make_plan(c, rows)
    freeze = {"files": {c.RUN_ID + "/" + name: {"sha256": "f" * 64} for name in
                        ("panel.json", "contexts.jsonl", "audit.json", "diagnostic-plan.json")},
              "provenance": {"synthetic_only": True}}
    inputs = SimpleNamespace(root=scratch, stage=stage, freeze=freeze, panel={}, study=rows, plan=plan,
                             helpers=helpers, pin="f" * 64)
    helpers.expected_span_counts = c._expected_span_counts(rows, plan, helpers)
    p = SimpleNamespace(c=c, inputs=inputs, output=scratch / "runs" / c.RUN_ID, calls=[], kinds=[], hook=None,
                        production_inputs=c._inputs, production_measure=c._measure)
    all_rows = [*rows, *plan["bridge_sanity"], *plan["swapped_sanity"], *plan["historical_bridges"]]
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
            if "reference_logprob_A" in source:
                values = {letter: source[f"reference_logprob_{letter}"] for letter in ("A", "B")}
            elif source["condition"] == "synthetic_ba":
                # Deliberately NOT equal to either original layout's raw values.
                values = {source["letters"]["incumbent"]: -7.0, source["letters"]["alternative"]: -0.2}
            else:
                values = {"A": -1.0, "B": -2.0}
            result = SimpleNamespace(logprob=values, n_tokens=source["n_tokens"], span_nll={name: {
                "n_tokens": source["span_predictable_tokens"][name],
                "mean_nll": 1.0 if source["span_predictable_tokens"][name] else None} for name in spans})
            self.last_forward_report = {"n_tokens": result.n_tokens, "seconds": 0.01, "backbone_seconds": 0.005,
                                       "estimated_peak_vram_gib": 30.0, "peak_allocated_gib": 28.0, "peak_reserved_gib": 31.0}
            if p.hook:
                p.hook(source, result, p.kinds[-1])
            return result
    monkeypatch.setattr(d, "_new_scorer", lambda guard: Scorer())
    def measure(scorer, item, kind, value, *, on_score=None):
        if on_score:
            on_score()
        p.kinds.append(kind)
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
            self.path.write_text(json.dumps({"time": "2026-12-09T00:00:00+00:00", "cpu_pkg_c": 40.0,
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


@pytest.mark.parametrize("defect", ["missing", "extra", "duplicate", "reordered", "letters", "layout", "current"])
def test_exact_panel_coverage(c, defect):
    pairs = [{"problem_id": f"p{pid:02d}", "b_id": f"s{bid:02d}"}
             for pid in range(29) for bid in range(5 if pid < 10 else 4)]
    rows = [row(pair["problem_id"], pair["b_id"], arm, order)
            for pair in pairs for order in c.ORDERS for arm in c.ARMS]
    c._coverage({"pairs": pairs}, rows)
    if defect == "missing":
        rows.pop()
    elif defect == "extra":
        rows.append(deepcopy(rows[-1]))
    elif defect == "duplicate":
        rows[-1] = deepcopy(rows[-2])
    elif defect == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    elif defect == "letters":
        rows[0]["letters"] = {"incumbent": "A", "alternative": "B"}
    elif defect == "layout":
        rows[0]["label_layout"] = "AB"
    else:
        rows[0]["current_letter"] = "A"
    with pytest.raises(ValueError):
        c._coverage({"pairs": pairs}, rows)


def test_extrema_ties_and_one_longest_repeat_per_physical_order(c):
    rows = [row(pid, bid, arm, order) for pid, bid in (("b", "s00"), ("a", "s01"), ("a", "s00"))
            for arm in c.ARMS for order in c.ORDERS]
    for item in rows:
        item["n_tokens"] = 99
    plan = make_plan(c, rows)
    selected = c._selected(list(reversed(rows)), plan)
    assert [field for field, _, _ in selected] == list(c.DIAGNOSTIC_GROUPS)
    assert [(item["condition"], item["order"], item["problem_id"], item["b_id"]) for item in selected[3][1]] == [
        (arm, order, pid, bid) for arm in c.ARMS for order in c.ORDERS for pid, bid in (("a", "s00"), ("b", "s00"))]
    assert [(item["order"], item["condition"], item["problem_id"], item["b_id"]) for item in selected[4][1]] == [
        (order, "native_full_ba", "a", "s00") for order in c.ORDERS]


@pytest.mark.parametrize("defect", ["missing", "reordered", "repeat-order", "repeat-duplicate", "swapped-map", "swapped-reference", "historical-order"])
def test_selection_cannot_substitute_or_relabel_gates(c, defect):
    rows = small_rows(c)
    plan = deepcopy(make_plan(c, rows))
    if defect == "missing":
        plan["extrema"].pop()
    elif defect == "reordered":
        plan["extrema"].reverse()
    elif defect == "repeat-order":
        plan["repeats"].reverse()
    elif defect == "repeat-duplicate":
        plan["repeats"][1] = deepcopy(plan["repeats"][0])
    elif defect == "swapped-map":
        plan["swapped_sanity"][0]["letters"] = {"incumbent": "A", "alternative": "B"}
    elif defect == "swapped-reference":
        plan["swapped_sanity"][0]["reference_logprob_A"] = -1.0
    else:
        plan["historical_bridges"].reverse()
    with pytest.raises(ValueError):
        c._selected(rows, plan)


def test_repeat_baselines_exist_when_longest_lengths_tie_inside_an_arm(c):
    rows = [row("p", bid, arm, order) for bid in ("s00", "s01", "s02")
            for order in c.ORDERS for arm in c.ARMS]
    for item in rows:
        item["n_tokens"] = 10 if item["b_id"] == "s00" else 20
    plan = make_plan(c, rows)
    selected = c._selected(rows, plan)
    extrema_keys = {c._key(item) for item in selected[3][1]}
    assert [item["b_id"] for item in selected[4][1]] == ["s02", "s02"]
    assert all(c._key(item) in extrema_keys for item in selected[4][1])


def test_all_38_gates_precede_fresh_science_and_cpu_complete_replay(synthetic, monkeypatch):
    p, c = synthetic, synthetic.c
    receipt = c.run(expected_stage_sha256=p.inputs.pin)
    expected = [c._key(item) for _, contexts, _ in c._selected(p.inputs.study, p.inputs.plan) for item in contexts]
    assert len(expected) == 38
    assert p.calls == [*expected, *[c._key(item) for item in p.inputs.study]]
    assert p.kinds[:38] == ["bridge-sanity"] * 2 + ["swapped-sanity"] * 2 + ["historical-bridge"] * 16 + ["extremum"] * 16 + ["repeat"] * 2
    assert p.kinds[38:] == ["study"] * len(p.inputs.study)
    assert receipt["metrics"]["forward_count"] == len(p.inputs.study) + 38
    assert receipt["metrics"]["diagnostic_completed"] == 38
    scores = c._rows(p.output / "scores.jsonl")
    assert {item["condition"] for item in scores} == set(c.ARMS)
    assert all(item["label_layout"] == "BA" and item["parent_layout"] == "AB" for item in scores)
    for score in scores:
        expected_keep = score["logprob"][score["letters"]["incumbent"]] - score["logprob"][score["letters"]["alternative"]]
        assert score["logodds_keep"] == expected_keep
    # Both synthetic layouts have real-parent-like absent history spans.
    report = c._read(p.output / "diagnostics.json")
    for group in ("bridge_sanity", "swapped_sanity"):
        assert all(item["measurement"]["span_token_counts"] == {} and item["span_nll"] == {} for item in report[group])
    assert all(set(item) == {"key", "context", "logprob", "measurement", "span_nll", "p_switch"}
               for item in report["swapped_sanity"])
    for name in ("_runtime", "_live_identity", "_measure"):
        monkeypatch.setattr(c, name, forbidden)
    monkeypatch.setattr(p.inputs.helpers.common, "gpu_lock", forbidden)
    assert c.verify_complete(expected_stage_sha256=p.inputs.pin)["forward_count"] == len(p.inputs.study) + 38
    before = list(p.calls)
    with pytest.raises(FileExistsError):
        c.run(expected_stage_sha256=p.inputs.pin)
    assert p.calls == before


@pytest.mark.parametrize("order", ["cur_first", "alt_first"])
def test_signed_keep_uses_actual_letter_map_not_physical_order(c, order):
    item = row("p", "b", "native_full_ba", order)
    values = {"A": -1.0, "B": -4.0}
    observation = {"logprob": values}
    score = c._score(item, observation, {"binding": {}, "attempt_id": "f" * 32}, "d" * 64)
    assert score["logodds_keep"] == (-3.0 if order == "cur_first" else 3.0)
    item["letters"] = {"incumbent": item["letters"]["alternative"], "alternative": item["letters"]["incumbent"]}
    assert c._score(item, observation, {"binding": {}, "attempt_id": "f" * 32}, "d" * 64)["logodds_keep"] == -score["logodds_keep"]


@pytest.mark.parametrize("order_index", [0, 1])
@pytest.mark.parametrize("group", ["bridge_sanity", "swapped_sanity"])
def test_each_synthetic_switch_gate_fails_closed(synthetic, group, order_index):
    p = synthetic
    target = p.c._key(p.inputs.plan[group][order_index])
    def bad_switch(source, result, kind):
        if p.c._key(source) == target:
            result.logprob = {source["letters"]["incumbent"]: -0.2, source["letters"]["alternative"]: -7.0}
    p.hook = bad_switch
    with pytest.raises(ValueError, match="switch probability"):
        p.c.run(expected_stage_sha256=p.inputs.pin)
    assert len(p.calls) == (0 if group == "bridge_sanity" else 2) + order_index + 1
    assert not (p.output / "scores.jsonl").exists()
    assert not (p.output / "receipt.json").exists()


@pytest.mark.parametrize("group,kind,offset", [("bridge_sanity", "bridge-sanity", 0), ("historical_bridges", "historical-bridge", 4), ("repeats", "repeat", 36)])
@pytest.mark.parametrize("letter", ["A", "B"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_both_raw_letters_and_signs_gate_before_science(synthetic, group, kind, offset, letter, sign):
    p = synthetic
    def drift(source, result, actual_kind):
        if actual_kind == kind:
            result.logprob[letter] += sign * 2e-5
    p.hook = drift
    with pytest.raises(ValueError, match="Raw A/B"):
        p.c.run(expected_stage_sha256=p.inputs.pin)
    assert len(p.calls) == offset + 1
    assert not (p.output / "scores.jsonl").exists()
    failure = p.c._read(p.output / "failure.json")
    assert failure["study_attempted"] == 0 and failure["diagnostic_attempted"] == offset + 1
    with pytest.raises(FileExistsError):
        p.c.run(expected_stage_sha256=p.inputs.pin)
    assert len(p.calls) == offset + 1


def test_historical_bridge_has_no_preference_gate_and_detects_common_offset(c):
    context = {"reference_logprob_A": -20.0, "reference_logprob_B": -0.001,
               "letters": {"incumbent": "A", "alternative": "B"}}
    values = {"A": -20.0, "B": -0.001}
    assert c._gate_item({"logprob": values}, "historical_bridges", context, {}, None) == {
        "abs_logprob_difference": {"A": 0.0, "B": 0.0}}
    with pytest.raises(ValueError, match="Raw A/B"):
        c._gate_item({"logprob": {letter: value - 1e-4 for letter, value in values.items()}},
                     "historical_bridges", context, {}, None)


def test_invalid_fresh_extremum_cannot_enter_science(synthetic):
    p = synthetic
    def nonfinite(source, result, kind):
        if kind == "extremum":
            result.logprob["A"] = float("nan")
    p.hook = nonfinite
    with pytest.raises(ValueError, match="finite"):
        p.c.run(expected_stage_sha256=p.inputs.pin)
    assert len(p.calls) == 21
    assert not (p.output / "scores.jsonl").exists()


@pytest.mark.parametrize("group", ["bridge_sanity", "swapped_sanity", "historical_bridges", "extrema", "repeats"])
@pytest.mark.parametrize("defect", ["missing", "extra", "lookup", "summary"])
def test_gate_report_rejects_substitution_or_incomplete_raw_lookup(synthetic, group, defect):
    p = synthetic
    p.c.run(expected_stage_sha256=p.inputs.pin)
    report = p.c._read(p.output / "diagnostics.json")
    start = p.c._read(p.output / "start.json")
    if defect == "missing":
        report[group].pop()
    elif defect == "extra":
        report[group].append(deepcopy(report[group][0]))
    elif defect == "lookup":
        report[group][0], report[group][1] = report[group][1], report[group][0]
    else:
        report[group][0]["substituted_gate"] = True
    with pytest.raises(ValueError):
        p.c._validate_gates(report, p.inputs, start)


@pytest.mark.parametrize("defect", ["raw", "keep", "layout", "parent", "order", "kind", "ledger", "missing", "extra", "duplicate"])
def test_complete_replay_rejects_rehashed_semantic_tampering(synthetic, defect):
    p = synthetic
    p.c.run(expected_stage_sha256=p.inputs.pin)
    scores = p.c._rows(p.output / "scores.jsonl")
    if defect == "ledger":
        attempts = p.c._rows(p.output / "attempts.jsonl")
        attempts[0]["kind"] = "study"
        (p.output / "attempts.jsonl").write_text("".join(p.c._json(item) + "\n" for item in attempts))
    else:
        if defect == "raw":
            scores[0]["logprob_A"] -= 0.1
        elif defect == "keep":
            scores[0]["logodds_keep"] *= -1
        elif defect == "layout":
            scores[0]["label_layout"] = "AB"
        elif defect == "parent":
            scores[0]["parent_run_id"] = p.c.RUN_ID
        elif defect == "order":
            scores[0]["order"] = "alt_first"
        elif defect == "kind":
            scores[0]["measurement"]["kind"] = "extremum"
        elif defect == "missing":
            scores.pop()
        elif defect == "extra":
            scores.append(deepcopy(scores[0]))
        else:
            scores[-1] = deepcopy(scores[0])
        (p.output / "scores.jsonl").write_text("".join(p.c._json(item) + "\n" for item in scores))
    receipt = p.c._read(p.output / "receipt.json")
    receipt["sha256"] = {name: p.c._sha(p.output / name) for name in p.c.HASHED_FILES}
    (p.output / "receipt.json").write_text(p.c._json(receipt) + "\n")
    with pytest.raises(ValueError):
        p.c.verify_complete(expected_stage_sha256=p.inputs.pin)


def test_expected_span_lookup_includes_four_unique_synthetics_and_historical(synthetic):
    p = synthetic
    counts = p.c._expected_span_counts(p.inputs.study, p.inputs.plan, p.inputs.helpers)
    assert len(counts) == len(p.inputs.study) + 20
    for group in ("bridge_sanity", "swapped_sanity"):
        assert all(counts[p.c._key(item)] == {} for item in p.inputs.plan[group])
    plan = deepcopy(p.inputs.plan)
    plan["swapped_sanity"][0]["condition"] = "synthetic"
    with pytest.raises(ValueError, match="distinct"):
        p.c._expected_span_counts(p.inputs.study, plan, p.inputs.helpers)


@pytest.mark.parametrize("defect", ["prompt", "tokens", "letter-ids", "answer-boundary"])
def test_preforward_identity_precedes_durable_attempt_claim(synthetic, monkeypatch, defect):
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


@pytest.mark.parametrize("defect", ["weight", "kernel", "head", "tf32", "hardware", "runtime"])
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
    elif defect == "hardware":
        identity["hardware"]["name"] = "Unapproved accelerator"
    else:
        identity["dependencies"]["torch"] = "foreign"
    with pytest.raises(ValueError):
        p.c._validate_identity(identity, p.inputs.helpers)


def test_cpu_check_never_measures_or_grants_authority(synthetic, monkeypatch):
    p = synthetic
    for name in ("_runtime", "_live_identity", "_measure", "_authorize"):
        monkeypatch.setattr(p.c, name, forbidden)
    result = p.c.check(expected_stage_sha256=p.inputs.pin)
    assert result["n_study"] == 1008 and result["n_diagnostics"] == 38
    assert result["paid_execution_authorized"] is False and result["paid_runtime"] == "unmeasured"
    assert set(result["binding"]["input_sha256"]) == {"panel.json", "contexts.jsonl", "audit.json", "diagnostic-plan.json"}
    assert not (p.inputs.root / "runs").exists()


def test_direct_run_has_no_authority_or_markers(c, scratch, monkeypatch):
    monkeypatch.setattr(c, "_BASE", scratch)
    monkeypatch.delenv(c.SUPERVISOR_TOKEN, raising=False)
    monkeypatch.setenv("EXP02_MATCHED_SUPERVISOR_TOKEN", "e" * 32)
    monkeypatch.setattr(c, "_inputs", forbidden)
    with pytest.raises(ValueError, match="owned authorized"):
        c.run(expected_stage_sha256="f" * 64)
    assert not (scratch / "runs").exists()


def test_paid_run_rejects_cpu_import_veto_before_authentication(synthetic, monkeypatch):
    p = synthetic
    monkeypatch.setenv("USE_TORCH", "1")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(p.c, "_inputs", p.production_inputs)
    monkeypatch.setattr(p.c, "_authenticate", forbidden)
    with pytest.raises(ValueError, match="fresh USE_TORCH=1"):
        p.c.run(expected_stage_sha256=p.inputs.pin)
    assert not (p.inputs.root / "runs").exists()


@pytest.mark.parametrize("defect", ["run", "stage", "approval", "token", "identity", "extra"])
def test_foreign_authorization_record_is_rejected(c, defect):
    value = {"run_id": c.RUN_ID, "stage_sha256": "f" * 64, "approval_sha256": "a" * 64,
             "operation_token": "e" * 32,
             "supervisor_identity": {"pid": 200, "ppid": 100, "pgid": 200, "start_ticks": 10},
             "watchdog_identity": {"pid": 100, "ppid": 50, "pgid": 100, "start_ticks": 9}}
    if defect == "run":
        value["run_id"] = "length-matched-control-v1"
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


@pytest.mark.parametrize("defect", ["reservation", "binding", "supervisor", "watchdog", "dead", "argv", "deadline", "host"])
def test_live_authority_chain_cannot_be_bypassed(c, scratch, monkeypatch, defect):
    stage = scratch / c.RUN_ID
    inputs = SimpleNamespace(root=scratch, stage=stage, pin="f" * 64)
    binding = {"run_id": c.RUN_ID, "stage_sha256": inputs.pin, "token": "e" * 32,
               "approval_sha256": "a" * 64, "boot_id": "synthetic-boot"}
    parent = {"pid": 200, "ppid": 100, "pgid": 200, "start_ticks": 10, "state": "S"}
    grandparent = {"pid": 100, "ppid": 50, "pgid": 100, "start_ticks": 9, "state": "S"}
    records = {"supervisor.json": {**binding, "identity": {key: value for key, value in parent.items() if key != "state"}},
               "watchdog.json": {**binding, "identity": {key: value for key, value in grandparent.items() if key != "state"}}}
    reservation = {"job_deadline_monotonic": time.monotonic() + 1000, "approval_sha256": "a" * 64}
    if defect == "binding":
        records["watchdog.json"]["stage_sha256"] = "0" * 64
    elif defect == "supervisor":
        records["supervisor.json"]["identity"]["start_ticks"] += 1
    elif defect == "watchdog":
        records["watchdog.json"]["identity"]["start_ticks"] += 1
    elif defect == "dead":
        grandparent["state"] = "Z"
    elif defect == "deadline":
        reservation["job_deadline_monotonic"] = time.monotonic()
    def reserved(*args):
        if defect == "reservation":
            raise ValueError("missing live approval reservation")
        return scratch, reservation, {"synthetic_approval": True}
    def host(*args):
        if defect == "host":
            raise ValueError("host or volume identity mismatch")
    launcher = SimpleNamespace(_reserved=reserved, _binding=lambda *args: binding,
        _json=lambda path: records[path.name], _identity=lambda pid: deepcopy(parent if pid == 200 else grandparent),
        _host_preflight=host, EXPORT_RESERVE_SECONDS=180)
    monkeypatch.setattr(c, "_load_module", lambda *args: launcher)
    monkeypatch.setattr(c.os, "getppid", lambda: 200)
    monkeypatch.setattr(c, "_process_argv", lambda pid: [str(stage / "launch.sh").encode(),
        b"--foreign" if defect == "argv" else (b"--_worker" if pid == 200 else b"--_watch")])
    with pytest.raises((ValueError, TimeoutError)):
        c._authorize(inputs, "e" * 32)
    assert not (scratch / "runs").exists()


def test_cpu_guard_is_real_idempotent_import_veto(monkeypatch):
    release = load("letter_cpu_guard_contract", STAGE / "release.py")
    for name in tuple(sys.modules):
        if name == "torch" or name.startswith("torch."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "torch")
    release.install_cpu_guard()
    release.install_cpu_guard()
    assert sys.modules["torch"] is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("torch")


def test_wrong_stage_pin_fails_before_release_import(c, scratch, monkeypatch):
    stage = scratch / c.RUN_ID
    stage.mkdir()
    (stage / "freeze.json").write_text("{}\n")
    monkeypatch.setattr(c, "_load_module", forbidden)
    with pytest.raises(ValueError, match="external controller pin"):
        c._authenticate(scratch, "f" * 64, cpu=True)


def test_changed_executable_fails_before_release_import(c, scratch, monkeypatch):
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
