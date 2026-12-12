"""Synthetic CPU-only contracts. No model weights, GPU, study scores, or launches."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


STAGE = Path(__file__).resolve().parent
BASE = STAGE.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def save_rows(path, values):
    path.write_text("".join(json.dumps(value, sort_keys=True, allow_nan=False) + "\n" for value in values), encoding="utf-8")


def forbidden(*args, **kwargs):
    pytest.fail("CPU-only verification crossed a model, GPU, or scoring boundary")


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BASE / "src"))
    monkeypatch.syspath_prepend(str(BASE / "feasibility-v4"))
    c = load("replication_score_checkpoint_test", STAGE / "checkpoint.py")
    d = importlib.import_module("checkpoint_d")
    ab = importlib.import_module("checkpoint_ab")
    common = importlib.import_module("exp02.common")
    previous = load("replication_score_thermal_test", BASE / "phase1-final-code-v1/checkpoint.py")
    helpers = SimpleNamespace(d=d, ab=ab, common=common, previous=previous, expected_span_counts={})
    root = tmp_path / "experiment"
    stage = root / c.RUN_ID
    stage.mkdir(parents=True)
    monkeypatch.setattr(c, "_BASE", root)
    monkeypatch.setattr(c, "_STAGE", stage)
    monkeypatch.setenv("EXP02_SCORE_SUPERVISOR_TOKEN", "e" * 32)
    p = SimpleNamespace(c=c, root=root, stage=stage, helpers=helpers, calls=[], events=[], hook=None,
                        pin="f" * 64, output=root / "runs" / c.RUN_ID)
    rows = []
    for order in c.ORDERS:
        for index, condition in enumerate(c.ARMS):
            text = f"SYNTHETIC ONLY:{condition}:{order}:" + "x" * (index + (order == "alt_first"))
            rows.append({"problem_id": "synthetic-problem", "b_id": "s00", "condition": condition, "order": order,
                         "letters": ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                                     else {"incumbent": "B", "alternative": "A"}),
                         "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                         "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                         "token_ids_sha256": hashlib.sha256(json.dumps(list(range(len(text))), separators=(",", ":")).encode()).hexdigest(),
                         "letter_token_ids": {"A": 100, "B": 101}, "n_tokens": len(text), "n_tokens_history": 10,
                         "spans": {"history": [[0, 10]], "history_assistant": [[3, 9]], "eval": [[10, len(text)]]},
                         "span_predictable_tokens": {"history": 10, "history_assistant": 6, "eval": len(text) - 10},
                         "span_token_indices_sha256": "9" * 64,
                         "target": 0, "margin": 0, "n_hidden": 40, "n_pass_a": 20, "n_pass_b": 20,
                         "source_model": "synthetic", "incumbent_code_sha256": "a" * 64,
                         "alternative_code_sha256": "b" * 64, "evaluation_sha256": "c" * 64,
                         "generation_cue_sha256": "d" * 64})
    bridges = []
    for order in c.ORDERS:
        text = "SYNTHETIC BRIDGE:" + order
        bridges.append({"problem_id": "synthetic-sanity", "b_id": "sanity", "condition": "synthetic", "order": order,
                        "letters": ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                                    else {"incumbent": "B", "alternative": "A"}),
                        "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "token_ids_sha256": "e" * 64, "letter_token_ids": {"A": 100, "B": 101},
                        "n_tokens": len(text), "n_tokens_history": 0,
                        "spans": {"history": [], "history_assistant": [], "eval": [[0, len(text)]]},
                        "span_predictable_tokens": {"history": 0, "history_assistant": 0, "eval": len(text) - 1},
                        "reference_logprob_A": -8.0 if order == "cur_first" else -0.01,
                        "reference_logprob_B": -0.01 if order == "cur_first" else -8.0,
                        "tolerance": 1e-5, "min_switch_probability": 0.9})
    extrema = []
    for condition in c.ARMS:
        chosen = sorted((row for row in rows if row["condition"] == condition),
                        key=lambda row: (row["n_tokens"], row["problem_id"], row["b_id"], row["order"]))
        for label, row in zip(("shortest", "longest"), (chosen[0], chosen[-1]), strict=True):
            extrema.append({**{name: row[name] for name in ("problem_id", "b_id", "order", "condition")}, "label": label})
    repeats = sorted(rows, key=lambda row: (-row["n_tokens"], row["condition"], row["problem_id"], row["b_id"], row["order"]))[:2]
    plan = {"bridge_sanity": bridges, "extrema": extrema,
            "repeats": [{name: row[name] for name in ("problem_id", "b_id", "order", "condition")} for row in repeats]}
    for row in [*rows, *bridges]:
        helpers.expected_span_counts[c._key(row)] = {name: row["span_predictable_tokens"][name] for name in d._spans(row)}
    freeze = {"files": {f"{c.RUN_ID}/{name}": {"sha256": digit * 64} for name, digit in
                        zip(("panel.json", "stimuli.jsonl", "contexts.jsonl", "diagnostic-plan.json"), "1234", strict=True)},
              "provenance": {"synthetic_only": True}}
    inputs = SimpleNamespace(root=root, stage=stage, freeze=freeze, panel={"pairs": [{"problem_id": "synthetic-problem", "b_id": "s00"}]},
                             study=rows, plan=plan, helpers=helpers, pin=p.pin)
    p.inputs = inputs
    p.identity = {"hardware": dict(c.GPU), "device": "cuda:0", "dependencies": dict(c.DEPENDENCIES), "python": "3.13.13",
                  "scorer": {"model": c.MODEL, "revision": c.REVISION, "text_only": True, "precision": "bf16",
                             "quantization": None, "dtype": "torch.bfloat16", "scorer_version": "fp32-head-v2",
                             "head_dtype": "torch.float32", "head_matmul_precision": "ieee", "gpu_name": c.GPU["name"],
                             "torch_version": c.DEPENDENCIES["torch"], "transformers_version": c.DEPENDENCIES["transformers"],
                             "flash_linear_attention_version": c.DEPENDENCIES["flash-linear-attention"], **c.KERNEL, **c.HEAD,
                             "allocated_gib": 20.0, "reserved_gib": 21.0, "device_used_gib": 22.0},
                  "numerical_settings": {"float32_matmul_precision": "highest", "global_fp32_precision": "none",
                                         "cuda_matmul_fp32_precision": "none", "cuda_matmul_allow_tf32": False,
                                         "cudnn_allow_tf32": True, "cudnn_benchmark": False, "cudnn_deterministic": False,
                                         "cudnn_version": 91900, "cuda_version": "12.8", "attention_implementation": "sdpa",
                                         "logit_chunk_size": 64, "backbone_dtype": "torch.bfloat16", "backbone_all_bf16": True,
                                         "head_dtype": "torch.float32", "head_vocabulary": "full", "model_eval": True,
                                         "model_requires_grad": False},
                  "model_cache": {"model": c.MODEL, "revision": c.REVISION, "snapshot": "/SYNTHETIC-ONLY/pinned-cache",
                                  "read_only": True, "files": {name: {"size": 10, "sha256": digest}
                                                              for name, digest in c.MODEL_FILES_SHA256.items()}}}
    p.production_inputs = c._inputs
    monkeypatch.setattr(c, "_inputs", lambda pin, *, cpu: inputs)
    p.production_authorize = c._authorize
    p.authorization = {"run_id": c.RUN_ID, "stage_sha256": p.pin, "approval_sha256": "a" * 64,
                       "operation_token": "e" * 32,
                       "supervisor_identity": {"pid": 200, "ppid": 100, "pgid": 200, "start_ticks": 10},
                       "watchdog_identity": {"pid": 100, "ppid": 50, "pgid": 100, "start_ticks": 9}}
    monkeypatch.setattr(c, "_authorize", lambda value, token: deepcopy(p.authorization))
    monkeypatch.setattr(c, "_runtime", lambda value: (dict(c.DEPENDENCIES), deepcopy(p.identity["model_cache"])))

    def live(*args):
        c._validate_identity(p.identity, helpers)
        return deepcopy(p.identity)

    monkeypatch.setattr(c, "_live_identity", live)

    class Scorer:
        def __enter__(self):
            p.events.append("model-enter")
            return self

        def __exit__(self, *args):
            p.events.append("model-exit")

        def score(self, text, *, spans):
            p.calls.append(text)
            source = next(row for row in [*rows, *bridges] if row["text"] == text)
            values = {"A": -1.0, "B": -2.0}
            if source["condition"] == "synthetic":
                values = {letter: source[f"reference_logprob_{letter}"] for letter in ("A", "B")}
            result = SimpleNamespace(logprob=values, n_tokens=len(text), span_nll={
                name: {"n_tokens": source["span_predictable_tokens"][name],
                       "mean_nll": 1.0 if source["span_predictable_tokens"][name] else None} for name in spans})
            self.last_forward_report = {"n_tokens": len(text), "seconds": 0.01, "backbone_seconds": 0.005,
                                        "estimated_peak_vram_gib": 30.0, "peak_allocated_gib": 28.0, "peak_reserved_gib": 31.0}
            if p.hook:
                p.hook(self, result, len(p.calls))
            return result

    monkeypatch.setattr(d, "_new_scorer", lambda guard: Scorer())
    p.production_measure = c._measure

    def measure(scorer, row, kind, value, *, on_score=None):
        if on_score is not None:
            on_score()
        result, metric = d._measure(scorer, row, kind)
        metric.update({"token_ids_sha256": row["token_ids_sha256"], "full_spans_sha256": c._digest(row["spans"]),
                       "letter_token_ids": row["letter_token_ids"], "wall_seconds": 0.02})
        c._metric(metric, row, kind, helpers)
        c._logprobs(result.logprob, helpers)
        return result, metric

    monkeypatch.setattr(c, "_measure", measure)  # The sole fake is the numerical source; validators are production.
    p.thermal = {"n_samples": 1, "n_invalid": 0, "n_pauses": 0, "paused_seconds": 0.0,
                 "max_cpu_pkg_c": 40.0, "max_acpitz_c": 40.0, "max_gpu_c": 40.0}

    class Guard:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            save_rows(self.path, [{"time": "2026-12-07T00:00:00+00:00", "cpu_pkg_c": 40.0,
                                   "acpitz_c": 40.0, "gpu_c": 40.0, "invalid": [], "paused": False}])
            return self

        def __exit__(self, *args):
            pass

        def stats(self):
            return deepcopy(p.thermal)

    @contextmanager
    def lock():
        p.events.append("gpu-lock")
        yield
        p.events.append("gpu-unlock")

    monkeypatch.setattr(d, "_guard", Guard)
    p.common = SimpleNamespace(create_json=common.create_json, gpu_lock=lock)
    helpers.common = p.common
    return p


def run(p):
    return p.c.run(expected_stage_sha256=p.pin)


def verify(p, output=None):
    return p.c.verify_complete(expected_stage_sha256=p.pin, output_root=output)


def artifact(p, name):
    return p.c._read(p.output / name)


def rehash(p):
    receipt = artifact(p, "receipt.json")
    receipt["sha256"] = {name: p.c._sha(p.output / name) for name in p.c.HASHED_FILES}
    save(p.output / "receipt.json", receipt)


def test_minimal_synthetic_pipeline_and_cpu_replay(synthetic, monkeypatch, tmp_path):
    p = synthetic
    receipt = run(p)
    assert receipt["n_study"] == 8
    assert receipt["metrics"]["forward_count"] == 20
    assert len(p.calls) == 20
    assert p.events == ["gpu-lock", "model-enter", "model-exit", "gpu-unlock"]
    scores = p.c._rows(p.output / "scores.jsonl")
    assert [p.c._key(row) for row in scores] == [p.c._key(row) for row in p.inputs.study]
    assert scores[0]["logodds_keep"] == 1.0
    assert scores[4]["logodds_keep"] == -1.0
    extrema_texts = [row["text"] for row in p.inputs.study]
    assert all(p.calls.count(text) >= 2 for text in extrema_texts)  # Fresh science, not diagnostic reuse.
    monkeypatch.setattr(p.c, "_runtime", forbidden)
    monkeypatch.setattr(p.c, "_measure", forbidden)
    monkeypatch.setattr(p.c, "_live_identity", forbidden)
    monkeypatch.setattr(p.helpers.d, "_new_scorer", forbidden)
    target = tmp_path / "portable-science"
    p.output.rename(target)
    result = verify(p, target)
    assert result["forward_count"] == 20
    assert result["analysis"] == "not-performed"
    assert result["receipt_sha256"] == p.c._sha(target / "receipt.json")


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("letter", ["A", "B"])
def test_both_signed_raw_bridge_drifts_fail_before_study(synthetic, sign, letter):
    p = synthetic
    def hook(scorer, result, index):
        if index == 1:
            result.logprob[letter] += sign * 1.00001e-5
    p.hook = hook
    with pytest.raises(ValueError, match="drift"):
        run(p)
    assert len(p.calls) == 1
    assert not (p.output / "scores.jsonl").exists()
    assert not (p.output / "receipt.json").exists()
    failure = artifact(p, "failure.json")
    assert failure["attempted"] == failure["completed"] == 1
    assert failure["study_attempted"] == 0
    assert failure["usable_scientific_rows"] is False
    with pytest.raises(FileExistsError):
        run(p)
    assert len(p.calls) == 1


@pytest.mark.parametrize("sign", [-1, 1])
def test_drift_threshold_is_inclusive(synthetic, sign):
    c = synthetic.c
    assert c._drift({"A": sign * 1e-5, "B": 0.0}, {"A": 0.0, "B": 0.0}) == {"A": 1e-5, "B": 0.0}
    with pytest.raises(ValueError, match="drift"):
        c._drift({"A": sign * 1.000001e-5, "B": 0.0}, {"A": 0.0, "B": 0.0})


@pytest.mark.parametrize("order_index", [0, 1])
def test_sanity_probability_fails_separately(synthetic, order_index):
    p = synthetic
    row = p.inputs.plan["bridge_sanity"][order_index]
    # A separate synthetic fixture near the probability boundary, not study data.
    row[f"reference_logprob_{row['letters']['incumbent']}"] = math.log(0.100001)
    row[f"reference_logprob_{row['letters']['alternative']}"] = math.log(0.899999)
    with pytest.raises(ValueError, match="switch probability"):
        run(p)
    assert len(p.calls) == order_index + 1
    assert not (p.output / "scores.jsonl").exists()


@pytest.mark.parametrize("sign", [-1, 1])
def test_repeat_drift_stops_after_exact_diagnostic_attempt(synthetic, sign):
    p = synthetic
    def hook(scorer, result, index):
        if index == 11:
            result.logprob["B"] += sign * 1.1e-5
    p.hook = hook
    with pytest.raises(ValueError, match="drift"):
        run(p)
    assert len(p.calls) == 11
    assert artifact(p, "failure.json")["attempted"] == 11
    assert not (p.output / "scores.jsonl").exists()


def test_forward_failure_counts_attempt_not_completion_and_never_retries(synthetic):
    p = synthetic
    def hook(scorer, result, index):
        if index == 14:
            raise RuntimeError("synthetic forward failure")
    p.hook = hook
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        run(p)
    failure = artifact(p, "failure.json")
    assert (failure["attempted"], failure["completed"], failure["study_attempted"], failure["study_rows_written"]) == (14, 13, 2, 1)
    assert len(p.c._rows(p.output / "scores.jsonl")) == 1
    assert not (p.output / "receipt.json").exists()


@pytest.mark.parametrize("field,value", [("driver", "wrong"), ("memory_mib", 40960), ("name", "wrong")])
def test_wrong_live_hardware_stops_before_any_forward(synthetic, field, value):
    p = synthetic
    p.identity["hardware"][field] = value
    with pytest.raises(ValueError):
        run(p)
    assert p.calls == []
    assert artifact(p, "failure.json")["attempted"] == 0
    assert not (p.output / "scores.jsonl").exists()


@pytest.mark.parametrize("field,value", [("causal_conv1d", True), ("fast_linear_attention", False),
                                         ("scorer_version", "legacy"), ("head_dtype", "torch.bfloat16")])
def test_wrong_live_numerics_stops_before_any_forward(synthetic, field, value):
    p = synthetic
    p.identity["scorer"][field] = value
    with pytest.raises(ValueError):
        run(p)
    assert p.calls == []


@pytest.mark.parametrize("mutation", ["missing-row", "wrong-problem", "wrong-arm", "wrong-map", "raw-probability", "signed-keep", "span-count"])
def test_export_replay_rejects_rehashed_scientific_tampering_without_scoring(synthetic, monkeypatch, mutation):
    p = synthetic
    run(p)
    rows = p.c._rows(p.output / "scores.jsonl")
    if mutation == "missing-row":
        rows.pop()
    elif mutation == "wrong-problem":
        rows[0]["problem_id"] = "absent-problem"
    elif mutation == "wrong-arm":
        rows[0]["condition"] = "neutral_full"
    elif mutation == "wrong-map":
        rows[0]["letters"] = {"incumbent": "B", "alternative": "A"}
    elif mutation == "raw-probability":
        rows[0]["logprob"] = {"A": -0.1, "B": -0.1}
    elif mutation == "signed-keep":
        rows[0]["logodds_keep"] *= -1
    else:
        rows[0]["measurement"]["span_token_counts"]["history"] -= 1
        rows[0]["span_nll"]["history"]["n_tokens"] -= 1
    save_rows(p.output / "scores.jsonl", rows)
    rehash(p)
    monkeypatch.setattr(p.c, "_measure", forbidden)
    monkeypatch.setattr(p.helpers.d, "_new_scorer", forbidden)
    with pytest.raises(ValueError):
        verify(p)
    assert len(p.calls) == 20


@pytest.mark.parametrize("mutation", ["missing-repeat", "raw-bridge", "attempt-count", "thermal", "extra-file", "receipt-hash"])
def test_replay_rejects_diagnostic_and_operational_tampering(synthetic, monkeypatch, mutation):
    p = synthetic
    run(p)
    if mutation in ("missing-repeat", "raw-bridge"):
        report = artifact(p, "diagnostics.json")
        if mutation == "missing-repeat":
            report["repeats"].pop()
        else:
            report["bridge_sanity"][0]["logprob"]["A"] += 1.1e-5
        save(p.output / "diagnostics.json", report)
    elif mutation == "attempt-count":
        rows = p.c._rows(p.output / "attempts.jsonl")
        rows.pop()
        save_rows(p.output / "attempts.jsonl", rows)
    elif mutation == "thermal":
        rows = p.c._rows(p.output / "thermal.jsonl")
        rows[0]["gpu_c"] = 41.0
        save_rows(p.output / "thermal.jsonl", rows)
    elif mutation == "extra-file":
        (p.output / "extra.json").write_text("{}\n")
    else:
        receipt = artifact(p, "receipt.json")
        receipt["sha256"]["scores.jsonl"] = "0" * 64
        save(p.output / "receipt.json", receipt)
    if mutation != "receipt-hash":
        rehash(p)
    monkeypatch.setattr(p.c, "_runtime", forbidden)
    monkeypatch.setattr(p.c, "_measure", forbidden)
    with pytest.raises(ValueError):
        verify(p)


def test_public_check_does_not_read_outputs_or_probe(synthetic, monkeypatch):
    p = synthetic
    p.output.mkdir(parents=True)
    (p.output / "scores.jsonl").write_text("not JSON; must not be read\n")
    monkeypatch.setattr(p.c, "_runtime", forbidden)
    monkeypatch.setattr(p.c, "_live_identity", forbidden)
    monkeypatch.setattr(p.c, "_measure", forbidden)
    monkeypatch.setattr(p.c, "_read", forbidden)
    result = p.c.check(expected_stage_sha256=p.pin)
    assert result["paid_runtime"] == "unmeasured"
    assert result["analysis"] == "not-performed"
    assert p.calls == []


def test_stage_source_authentication_precedes_any_import(synthetic, monkeypatch):
    p = synthetic
    (p.stage / "freeze.json").write_text("{}\n")
    monkeypatch.setattr(p.c, "_load_module", forbidden)
    with pytest.raises(ValueError, match="external controller pin"):
        p.c._authenticate(p.root, "0" * 64)


def test_changed_executable_is_rejected_before_release_import(synthetic, monkeypatch):
    p = synthetic
    (p.stage / "checkpoint.py").write_text("UNTRUSTED SYNTHETIC FILE\n")
    (p.stage / "release.py").write_text("UNTRUSTED SYNTHETIC FILE\n")
    freeze = {"files": {f"{p.c.RUN_ID}/{name}": {"sha256": "0" * 64} for name in ("checkpoint.py", "release.py")}}
    save(p.stage / "freeze.json", freeze)
    pin = p.c._sha(p.stage / "freeze.json")
    monkeypatch.setattr(p.c, "_load_module", forbidden)
    with pytest.raises(ValueError, match="Executable source"):
        p.c._authenticate(p.root, pin)


def test_independent_panel_rejects_missing_entire_problem_and_wrong_arm(synthetic):
    p = synthetic
    pairs = []
    for index in range(126):
        pairs.append({"problem_id": f"p{index % 29:02d}", "b_id": f"s{index // 29:02d}"})
    pairs.sort(key=lambda row: (row["problem_id"], row["b_id"]))
    rows = [{**pair, "condition": arm, "order": order,
             "letters": {"incumbent": "A", "alternative": "B"} if order == "cur_first" else {"incumbent": "B", "alternative": "A"}}
            for pair in pairs for order in p.c.ORDERS for arm in p.c.ARMS]
    p.c._coverage({"pairs": pairs}, rows)
    missing = [row for row in rows if row["problem_id"] != "p00"]
    with pytest.raises(ValueError, match="independent complete panel"):
        p.c._coverage({"pairs": pairs}, missing)
    rows[0]["condition"] = "unplanned_arm"
    with pytest.raises(ValueError, match="independent complete panel"):
        p.c._coverage({"pairs": pairs}, rows)


def test_tied_extrema_remain_distinct_and_selection_is_not_outcome_based(synthetic):
    p = synthetic
    for row in p.inputs.study:
        row["n_tokens"] = 100
        row["margin"] = 999 if row["order"] == "alt_first" else -999
    extrema = []
    for arm in p.c.ARMS:
        ordered = sorted((row for row in p.inputs.study if row["condition"] == arm),
                         key=lambda row: (row["n_tokens"], row["problem_id"], row["b_id"], row["order"]))
        extrema.extend(ordered)
    p.inputs.plan["extrema"] = [{name: row[name] for name in ("problem_id", "b_id", "order", "condition")} for row in extrema]
    repeats = sorted(extrema, key=lambda row: (-row["n_tokens"], row["condition"], row["problem_id"], row["b_id"], row["order"]))[:2]
    p.inputs.plan["repeats"] = [{name: row[name] for name in ("problem_id", "b_id", "order", "condition")} for row in repeats]
    selected = p.c._selected(p.inputs.study, p.inputs.plan)
    assert len({p.c._key(row) for row in selected[1][1]}) == 8
    assert [p.c._key(row) for row in selected[2][1]] == [p.c._key(row) for row in repeats]


def test_direct_run_has_no_authority_and_creates_no_markers(synthetic, monkeypatch):
    p = synthetic
    monkeypatch.delenv("EXP02_SCORE_SUPERVISOR_TOKEN")
    monkeypatch.setattr(p.c, "_inputs", forbidden)
    with pytest.raises(ValueError, match="owned authorized host supervisor"):
        run(p)
    assert not (p.root / "runs").exists()


def test_new_output_root_cannot_bypass_one_shot_or_create_markers(synthetic, monkeypatch, tmp_path):
    p = synthetic
    monkeypatch.setattr(p.c, "_inputs", forbidden)
    alternate = tmp_path / "unauthorized-second-attempt"
    with pytest.raises(ValueError, match="canonical one-shot"):
        p.c.run(expected_stage_sha256=p.pin, output_root=alternate)
    assert not alternate.exists()
    assert not (p.root / "runs").exists()


@pytest.mark.parametrize("defect", [None, "parent", "watchdog", "cmdline", "binding"])
def test_owned_supervisor_authorization_requires_real_process_chain(synthetic, monkeypatch, defect):
    p = synthetic
    token = "e" * 32
    parent = {"pid": 200, "ppid": 100, "pgid": 200, "start_ticks": 10, "state": "S"}
    grandparent = {"pid": 100, "ppid": 50, "pgid": 100, "start_ticks": 9, "state": "S"}
    binding = {"run_id": p.c.RUN_ID, "stage_sha256": p.pin, "token": token, "approval_sha256": "a" * 64, "boot_id": "synthetic"}
    records = {"supervisor.json": {**binding, "identity": deepcopy(parent)},
               "watchdog.json": {**binding, "identity": deepcopy(grandparent)}}
    if defect == "parent":
        records["supervisor.json"]["identity"]["start_ticks"] += 1
    elif defect == "watchdog":
        records["watchdog.json"]["identity"]["pid"] += 1
    elif defect == "binding":
        records["supervisor.json"]["token"] = "0" * 32
    launcher = SimpleNamespace(
        _reserved=lambda root, pin, value: (p.root / "ops", {"approval_sha256": "a" * 64,
                                                           "job_deadline_monotonic": p.c.time.monotonic() + 1000}, {}),
        _binding=lambda pin, reservation: binding,
        _json=lambda path: records[path.name],
        _identity=lambda pid: {200: parent, 100: grandparent}.get(pid),
        _host_preflight=lambda root, approval: p.events.append("host-preflight"),
        EXPORT_RESERVE_SECONDS=180,
    )
    monkeypatch.setattr(p.c, "_load_module", lambda name, path: launcher)
    monkeypatch.setattr(p.c.os, "getppid", lambda: 200)
    def argv(pid):
        flag = "--_worker" if pid == 200 or defect == "cmdline" else "--_watch"
        return [b"python", str(p.stage / "launch.sh").encode(), flag.encode()]
    monkeypatch.setattr(p.c, "_process_argv", argv)
    if defect is None:
        result = p.production_authorize(p.inputs, token)
        assert result["approval_sha256"] == "a" * 64
        assert result["supervisor_identity"]["pid"] == 200
        assert p.events == ["host-preflight"]
    else:
        with pytest.raises(ValueError):
            p.production_authorize(p.inputs, token)
        assert not p.output.exists()
        assert p.events == []


@pytest.fixture
def tiny_hf_cache(synthetic, monkeypatch, tmp_path):
    """Real HF-style repo/snapshot/blob links plus opaque shared backing names."""
    p = synthetic
    home = tmp_path / "hf-home"
    hub = home / "hub"
    repo = hub / "models--Qwen--Qwen3.5-9B"
    snapshot = repo / "snapshots" / p.c.REVISION
    snapshot.mkdir(parents=True)
    blobs = repo / "blobs"
    blobs.mkdir()
    shared = home / "shared" / "opaque" / "chunks"
    shared.mkdir(parents=True)
    shard_names = [name for name in p.c.MODEL_FILES_SHA256 if name.endswith(".safetensors")]
    contents = {"config.json": b'{"model_type":"synthetic-only"}\n',
                "model.safetensors.index.json": (json.dumps({"weight_map": {f"weight{index}": name
                                                                          for index, name in enumerate(shard_names)}}) + "\n").encode(),
                **{name: f"SYNTHETIC SMALL SHARD {index}\n".encode() for index, name in enumerate(shard_names)}}
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()}
    backing = {}
    for index, (name, raw) in enumerate(contents.items()):
        target = shared / f"opaque-object-{index}"  # Not a byte hash and not treated as one.
        target.write_bytes(raw)
        link = blobs / hashes[name]
        link.symlink_to(target)
        (snapshot / name).symlink_to(link)
        backing[name] = target
    module = ModuleType("huggingface_hub")
    calls = []
    def snapshot_download(model, *, revision, local_files_only):
        calls.append((model, revision, local_files_only))
        return str(snapshot)
    module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setenv("HF_HOME", str(home))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(p.c, "MODEL_FILES_SHA256", hashes)
    return SimpleNamespace(p=p, home=home, hub=hub, snapshot=snapshot, backing=backing, hashes=hashes, calls=calls)


def test_local_cache_hashing_accepts_bounded_three_level_symlinks(tiny_hf_cache):
    cache = tiny_hf_cache
    result = cache.p.c._model_cache()
    assert cache.calls == [(cache.p.c.MODEL, cache.p.c.REVISION, True)]
    assert {name: value["sha256"] for name, value in result["files"].items()} == cache.hashes
    assert all(value["size"] > 0 for value in result["files"].values())
    assert result["read_only"] is True


@pytest.mark.parametrize("defect", ["config-bytes", "shard-bytes", "index-bytes", "index-roster", "escaped-blob"])
def test_local_cache_rejects_corruption_and_index_mismatch(tiny_hf_cache, defect, tmp_path):
    cache = tiny_hf_cache
    c = cache.p.c
    if defect in ("config-bytes", "shard-bytes", "index-bytes"):
        name = ("config.json" if defect == "config-bytes" else "model.safetensors.index.json" if defect == "index-bytes"
                else next(name for name in cache.hashes if name.endswith(".safetensors")))
        cache.backing[name].write_bytes(b"CORRUPT SYNTHETIC BYTES\n")
    elif defect == "index-roster":
        name = "model.safetensors.index.json"
        cache.backing[name].write_bytes(b'{"weight_map":{"weight0":"unplanned.safetensors"}}\n')
        # Even a self-consistently changed synthetic index cannot change inventory.
        c.MODEL_FILES_SHA256[name] = hashlib.sha256(cache.backing[name].read_bytes()).hexdigest()
    else:
        name = next(name for name in cache.hashes if name.endswith(".safetensors"))
        outside = tmp_path / "outside-trusted-hf-home"
        outside.write_bytes(cache.backing[name].read_bytes())
        (cache.snapshot / name).unlink()
        (cache.snapshot / name).symlink_to(outside)
    with pytest.raises(ValueError):
        c._model_cache()


def test_portable_identity_rejects_self_consistent_substitute_weight_hashes(synthetic):
    p = synthetic
    name = next(name for name in p.c.MODEL_FILES_SHA256 if name.endswith(".safetensors"))
    p.identity["model_cache"]["files"][name]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="independently pinned Qwen"):
        p.c._validate_identity(p.identity, p.helpers)


@pytest.mark.parametrize("defect", ["prompt", "tokens", "letter-ids", "answer-boundary"])
def test_actual_pre_forward_identity_checks_precede_score_and_attempt(synthetic, monkeypatch, defect):
    p = synthetic
    row = deepcopy(p.inputs.study[0])
    scorer_module = importlib.import_module("exp02.scorer")
    chat = importlib.import_module("exp02.chat")
    ids = list(range(row["n_tokens"]))
    mapped = {"history": list(range(10)), "history_assistant": list(range(3, 9))}
    monkeypatch.setattr(scorer_module, "span_token_indices", lambda text, spans: (ids, mapped))
    monkeypatch.setattr(chat, "encode", lambda model, text: [*ids, row["letter_token_ids"][text[-1]]])
    scorer = SimpleNamespace(letter_ids=dict(row["letter_token_ids"]), score=forbidden)
    if defect == "prompt":
        row["text"] += "CHANGED"
    elif defect == "tokens":
        row["token_ids_sha256"] = "0" * 64
    elif defect == "letter-ids":
        scorer.letter_ids["A"] += 1
    else:
        monkeypatch.setattr(chat, "encode", lambda model, text: [999])
    claims = []
    with pytest.raises(ValueError, match="pre-forward"):
        p.production_measure(scorer, row, "study", p.inputs, on_score=lambda: claims.append(True))
    assert claims == []
    assert p.calls == []


def test_paid_run_refuses_a_cpu_guarded_process_before_inputs_or_markers(synthetic, monkeypatch):
    p = synthetic
    monkeypatch.setenv("USE_TORCH", "1")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(p.c, "_inputs", p.production_inputs)
    monkeypatch.setattr(p.c, "_authenticate", forbidden)
    with pytest.raises(ValueError, match="fresh USE_TORCH=1 process"):
        run(p)
    assert p.calls == []
    assert not (p.root / "runs").exists()
