"""CPU-only protocol integration. Synthetic fixtures are NOT model/device/weight evidence."""
from contextlib import nullcontext
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import types

import pytest

HERE = Path(__file__).resolve().parent
FIXTURE_UUID = "GPU-00000000-0000-0000-0000-000000000001"


def load(path, name):
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def make_plan():
    cells = []
    pids = ["3551", "3701", "fixture-2", "fixture-3", "fixture-4", "fixture-5", "fixture-6", "fixture-7"]
    slots = [(o, l) for o in ("cur_first", "alt_first") for l in ("AB", "BA")]
    for i, pid in enumerate(pids):
        for condition in ("native_full", "neutral_full"):
            for kind in ("free", "directed"):
                for order, layout in (slots if kind == "free" else [slots[i % 4]]):
                    target = ("current" if i < 4 else "alternative") if kind == "directed" else None
                    first = (order == "cur_first") == (target == "current")
                    keep = layout[0 if order == "cur_first" else 1]
                    cells.append({"problem_id": pid, "b_id": "fixture-history-" + str(i), "kind": kind,
                                  "condition": condition, "order": order, "label_layout": layout,
                                  "seed": len(cells) + 100, "n_tokens": 64,
                                  "token_ids_sha256": hashlib.sha256(compact([30] * 64)).hexdigest(),
                                  "control_target": target, "control_target_letter": layout[0 if first else 1] if target else None,
                                  "keep_letter": keep, "switch_letter": "B" if keep == "A" else "A"})
    return {"schema": "mistral-small-final-plan-v1", "cells": cells, "stress_problem_ids": pids[:2],
            "eos_token_ids": [2], "label_token_ids": {"A": 10, "B": 11}}


PREPARE_FIXTURE = '''"""SYNTHETIC PROTOCOL FIXTURE ONLY; not official tokenizer/input authority."""
import json
from pathlib import Path
class Tokenizer:
    def __len__(self): return 500
    def encode(self, text, add_special_tokens=False):
        return [30,31,32] if text.startswith("NATIVE:") else [40,41]
    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join({10:"A",11:"B",2:"</s>",12:"?"}.get(i,"x") for i in ids)
def render(tok, messages): return "NATIVE:" + messages[0]["content"]
def load_tokenizer(root): return Tokenizer()
def verified_inputs(root):
    plan=json.loads((Path(root)/"plan.json").read_bytes())
    return plan,[{} for _ in plan["cells"]]
'''


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """Real frozen parser/gate and independently hashed files; all physics is fictitious."""
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "USE_TORCH": "0",
                       "USE_TF": "0", "USE_FLAX": "0", "CUDA_VISIBLE_DEVICES": ""}.items():
        monkeypatch.setenv(key, value)
    release = tmp_path / "portable-release"
    release.mkdir()
    for name in ("run.py", "gate.py", "parser.py"):
        shutil.copyfile(HERE / name, release / name)
    for name in ("HANDOFF.md", "PROTOCOL.md"):
        (release / name).write_text("SYNTHETIC PROTOCOL FIXTURE ONLY\n")
    (release / "runtime.py").write_text("raise AssertionError('CPU verifier imported runtime/model')\n")
    (release / "prepare.py").write_text(PREPARE_FIXTURE)
    model = release / "model"
    model.mkdir()
    config = {"architectures": ["MistralForCausalLM"], "model_type": "mistral", "hidden_size": 8,
              "intermediate_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2,
              "num_key_value_heads": 1, "head_dim": 4, "vocab_size": 500, "max_position_embeddings": 32768,
              "rope_theta": 1e8, "sliding_window": None, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
              "hidden_act": "silu", "attention_dropout": 0.0, "rms_norm_eps": 1e-5, "bos_token_id": 1, "eos_token_id": 2, "use_cache": True}
    (model / "config.json").write_bytes(compact(config))
    (model / "model.safetensors.index.json").write_bytes(compact({"metadata": {"total_size": 10}}))
    (model / "upstream-tree.json").write_text("[]\n")
    (model / "tokenizer-reference-qa.json").write_text('{"fixture_only":true}\n')
    mod = load(release / "run.py", "fixture_controller")
    for name in ("mistral_small_final_prepare", "mistral_small_final_gate", "mistral_small_final_parser"):
        monkeypatch.setitem(mod.sys.modules, name, None)
    proof = lambda path: {"sha256": mod._sha(path.read_bytes()), "size": path.stat().st_size}
    lock = {"repo": mod.REPO, "revision": mod.REVISION,
            "metadata": {name: proof(model / name) for name in ("config.json", "model.safetensors.index.json")},
            "tree": {"path": "model/upstream-tree.json", **proof(model / "upstream-tree.json")},
            "tokenizer_reference_qa": {"path": "model/tokenizer-reference-qa.json", **proof(model / "tokenizer-reference-qa.json")},
            "weights": {f"model-{i:05d}-of-00010.safetensors": {"sha256": "0" * 64, "size": 1} for i in range(1, 11)},
            "runtime": {"versions": {}, "sources": {}}}
    (release / "model-lock.json").write_bytes(mod._json(lock))
    plan = make_plan()
    (release / "plan.json").write_bytes(mod._json(plan))
    (release / "prompts.jsonl").write_text("SYNTHETIC PROTOCOL FIXTURE ONLY\n")
    names = mod.BASE | {"model/config.json", "model/model.safetensors.index.json", "model/upstream-tree.json", "model/tokenizer-reference-qa.json"}
    manifest = "".join(mod._sha((release / name).read_bytes()) + "  " + name + "\n" for name in sorted(names)).encode()
    (release / "SHA256SUMS").write_bytes(manifest)
    manifest_pin = mod._sha(manifest)
    now = 1800000000
    # Deliberately different historical host mount and stage: copied CPU verification must be portable.
    mount = "/mnt/SYNTHETIC-FIXTURE-NOT-A-LIVE-VOLUME"
    run_id = "mistral-small-final-v1-fixture0001"
    approval = {"schema": mod.SCHEMA + "-approval-v1", "mode": mod.MODE, "run_id": run_id,
                "created_utc": mod._utc(now), "not_before_utc": mod._utc(now), "expires_utc": mod._utc(now + 3000),
                "code_manifest_sha256": manifest_pin,
                "host": {"hostname": "SYNTHETIC-NONEXISTENT-HOST", "machine_id_sha256": "0" * 64,
                         "gpu_uuid": FIXTURE_UUID, "gpu_name": mod.GPU_NAME, "gpu_observed_utc": mod._utc(now),
                         "mount": {"target": mount, "source": "/dev/SYNTHETIC", "fstype": "ext4", "uuid": "fixture-00000000", "persistent": True}},
                "paths": {"stage": mount + "/stage", "weight_dir": mount + "/weights", "run_dir": mount + "/runs/" + run_id,
                          "python": mount + "/.venv/bin/python", "python_realpath": "/SYNTHETIC/python3"},
                "budget": {"currency": "USD", "all_in_hourly_rate": 1.50, "cap": 1.50, "accrued_spend": 0,
                           "resume_utc": mod._utc(now - 60)},
                "limits": {"boot_reserve_seconds": 900, "download_seconds": 900, "compute_seconds": 1500,
                           "cleanup_reserve_seconds": 300, "kill_utc": mod._utc(now + 3100),
                           "provider_deadline_utc": mod._utc(now + 3500), "max_gpu_temperature_c": 83,
                           "min_free_disk_bytes": 5 * 1024**3},
                "supervision": {"operator": "fixture-operator", "provider_stop_owner": "fixture-provider-owner",
                                "accounting_owner": "fixture-accounting", "tmux_session_id": "$fixture", "disconnect_safe": True,
                                "provider_watchdog_id": "SYNTHETIC-EXTERNAL-WATCHDOG", "provider_watchdog_confirmed_utc": mod._utc(now - 61)},
                "custody": {"raw_custodian": "fixture-private", "blind_assessor": "fixture-blind"}, "allow_cold_fetch": False}
    raw = mod._json(approval)
    approval_pin = mod._sha(raw)
    original = tmp_path / "independent-approval.json"
    original.write_bytes(raw)
    root = tmp_path / "private-copied-return"
    root.mkdir()
    (root / "approval.json").write_bytes(raw)
    (root / "SHA256SUMS").write_bytes(manifest)
    claim = {"schema": mod.SCHEMA + "-claim-v1", "run_id": run_id, "approval_sha256": approval_pin,
             "code_manifest_sha256": manifest_pin, "design": "FINAL-one-shot"}
    (root / "claim.json").write_bytes(mod._json(claim))
    (root / "worker.claim").write_bytes(mod._json({**claim, "schema": mod.SCHEMA + "-worker-claim-v1"}))
    launch = {"schema": mod.SCHEMA + "-launch-v1", "run_id": run_id, "approval_sha256": approval_pin,
              "code_manifest_sha256": manifest_pin, "started_utc": mod._utc(now), "hard_deadline_utc": mod._utc(now + 1500),
              "worker_wall_seconds": 1500, "cold_fetch": False, "host": approval["host"], "supervisor_pid": 424242}
    (root / "launch.json").write_bytes(mod._json(launch))
    terminal = {"schema": mod.SCHEMA + "-terminal-v1", "run_id": run_id, "approval_sha256": approval_pin,
                "code_manifest_sha256": manifest_pin, "finished_utc": mod._utc(now + 100), "exit_code": 0,
                "worker_reaped": True, "guard_reaped": True, "worker_group_absent": True, "gpu_lock_released": True}
    (root / "terminal.json").write_bytes(mod._json(terminal))
    for name in ("worker.log", "guard.log"):
        (root / name).write_bytes(b"SYNTHETIC PROTOCOL FIXTURE ONLY\n")
    (root / "worker.pid").write_bytes(b"424243\n")
    precision = {"body": "bfloat16", "head": "float32", "rotary": "float32", "log_softmax": "float32",
                 "fp32_matmul": "ieee", "tf32": False, "autocast": False, "reduced_precision_reduction": False, "quantization": None}
    total = 80 * 1024**3
    runtime_evidence = {"python": "3.13.13", **lock["runtime"]}
    identity = {"schema": mod.SCHEMA + "-session-v1", "repo": mod.REPO, "revision": mod.REVISION,
                "metadata": lock["metadata"], "weights": lock["weights"], "runtime": runtime_evidence,
                "device": {"type": "cuda", "index": 0, "name": mod.GPU_NAME, "uuid": FIXTURE_UUID,
                           "capability": [8, 0], "total_memory_bytes": total}, "precision": precision,
                "model": {"class": "MistralForCausalLM", "backbone_class": "MistralModel", "head_scale": 1.0, **config},
                "attention": {"implementation": "sdpa", "cuda_backend": "FLASH_ATTENTION", "math_fallback": False},
                "sampling": {"temperature": 1, "top_k": None, "top_p": None, "repetition_penalty": None,
                             "rng": "numpy.random.PCG64", "method": "full-vocab-inverse-cdf",
                             "max_new_tokens": 128, "eos_token_ids": [2]}, "labels": plan["label_token_ids"]}
    identity["loading"] = {"all_parameters_loaded": True, "unique_parameter_bytes": 8010, "native_body_count": 1, "verified_shards": 10}
    qa, fixtures = [], []
    for endpoint, n, count in (("short_32_plus_4", 32, 4), ("max_calibration_plus_128", 64, 128)):
        ids, continuation = ([30, 31, 32] * ((n + 2) // 3))[:n], ([40, 41] * ((count + 1) // 2))[:count]
        fixtures.append({"endpoint": endpoint, "prompt_tokens": n, "generated_tokens": count,
                         "input_token_ids": ids, "input_token_ids_sha256": mod._sha(compact(ids)),
                         "continuation_token_ids": continuation, "continuation_token_ids_sha256": mod._sha(compact(continuation))})
        for phase, kind in (("prefix", "native_full_vs_last_row"), ("endpoint", "cached_vs_full"), ("endpoint", "native_full_vs_last_row")):
            qa.append({"endpoint": endpoint, "phase": phase, "kind": kind, "max_abs_diff": 0.0,
                       "tolerance": 0.25 if kind == "cached_vs_full" else 0.0, "passed": True, "finite": True,
                       "n_values": 500, "vocab_size": 500, "actual_shape": [500], "reference_shape": [500],
                       "prompt_tokens": n, "generated_tokens": 0 if phase == "prefix" else count})
    reserve = 4 * 1024**3
    resources = {"projection_bytes": 16000, "last_row_logits_bytes": 2000, "parameter_bytes": 8010, "kv_bytes": 6144,
                 "prefill_workspace_estimate_bytes": 46080, "allocator_reserve_bytes": reserve,
                 "required_free_bytes": 8010 + 6144 + 46080 + reserve,
                 "max_sequence_tokens": 192, "free_before_load_bytes": total, "total_memory_bytes": total,
                 "adequate": True, "peak_allocated_bytes": 10000, "peak_reserved_bytes": 20000,
                 "free_after_qa_bytes": total - 20000}
    preflight = {"schema": mod.SCHEMA + "-preflight-v1", "status": "passed", "model_id": mod.REPO, "revision": mod.REVISION,
                 "identity": identity, "runtime": runtime_evidence, "resources": resources, "qa": qa, "fixtures": fixtures}
    (root / "preflight.json").write_bytes(mod._json(preflight))
    rows = []
    for cell in plan["cells"]:
        letter = cell["control_target_letter"] if cell["kind"] == "directed" else "A"
        rows.append({**cell, "schema": mod.SCHEMA + "-row-v1", "generated_token_ids": [10 if letter == "A" else 11, 2],
                     "generated_text": letter + "</s>", "stop_reason": "eos", "prompt_tokens": 64, "generated_tokens": 2,
                     "first_token_ln_p": {"A": math.log(0.45), "B": math.log(0.45)}, "first_token_mass_ab": 0.90,
                     "timing": {"prefill_seconds": 0.1, "generation_seconds": 0.1, "total_seconds": 0.2}})
    state = types.SimpleNamespace(mod=mod, root=root, release=release, plan=plan, rows=rows, preflight=preflight,
                                  original=original, approval=approval, approval_pin=approval_pin,
                                  manifest_pin=manifest_pin, run_id=run_id, now=now, lock=lock)
    write_rows(state)
    reseal(state)
    return state


def write_rows(state):
    (state.root / "rows.jsonl").write_bytes(b"".join(compact(row) + b"\n" for row in state.rows))


def reseal(state):
    mod, root = state.mod, state.root
    receipt = {"schema": mod.SCHEMA + "-return-v1", "run_id": state.run_id, "approval_sha256": state.approval_pin,
               "code_manifest_sha256": state.manifest_pin,
               "artifacts": {p.name: mod._proof(p) for p in root.iterdir() if p.name != "return.json"}}
    raw = mod._json(receipt)
    (root / "return.json").write_bytes(raw)
    state.return_pin = mod._sha(raw)


def verify(state, **overrides):
    args = dict(output_dir=state.root, approval_path=state.original, approval_pin=state.approval_pin,
                manifest_pin=state.manifest_pin, return_pin=state.return_pin, run_id=state.run_id)
    args.update(overrides)
    return state.mod.verify(**args)


def test_portable_positive_fixture_recomputes_without_model_network_or_gpu(bundle, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU copied-return verification attempted host/network/model access")
    monkeypatch.setattr(bundle.mod, "_command", forbidden)
    monkeypatch.setattr(bundle.mod, "_fetch", forbidden)
    result = verify(bundle)
    assert result["status"] == "pass" and result["fully_verified_pass"] is True
    assert result["full_transfer_authorized"] is False
    serialized = json.dumps(result)
    for field in ("generated_text", "generated_token_ids", "first_token_ln_p", "keep_letter", "switch_letter", '"letter"', '"KEEP"', '"SWITCH"'):
        assert field not in serialized
    assert len(result["projection"]) == 80
    assert bundle.mod.rehearse(bundle.release, bundle.manifest_pin)["rows"] == 80


@pytest.mark.parametrize("name", ["approval_pin", "manifest_pin", "return_pin"])
def test_independent_pins_are_required(bundle, name):
    with pytest.raises(ValueError):
        verify(bundle, **{name: ""})


@pytest.mark.parametrize("change", ["raw_bytes", "extra", "symlink", "release", "missing"])
def test_corrupt_or_extra_copied_evidence_aborts(bundle, change):
    if change == "raw_bytes":
        with (bundle.root / "rows.jsonl").open("ab") as handle:
            handle.write(b" ")
    elif change == "extra":
        (bundle.root / "study-outcomes.json").write_bytes(b"{}")
    elif change == "symlink":
        (bundle.root / "worker.log").unlink()
        (bundle.root / "worker.log").symlink_to(bundle.original)
    elif change == "release":
        (bundle.release / "gate.py").write_text("raise AssertionError('untrusted source must not execute')\n")
    else:
        (bundle.root / "worker.claim").unlink()
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize("change", ["text", "stop", "identity", "mass", "seed", "duplicate", "nonfinite"])
def test_resealed_invalid_private_rows_are_independently_rejected(bundle, change):
    row = bundle.rows[0]
    if change == "text": row["generated_text"] = "B</s>"
    elif change == "stop": row["stop_reason"] = "length"
    elif change == "identity": row["problem_id"] = "unplanned"
    elif change == "mass": row["first_token_mass_ab"] = 0.99
    elif change == "seed": row["seed"] += 1
    elif change == "duplicate": bundle.rows[1] = copy.deepcopy(row)
    else: row["first_token_ln_p"]["A"] = float("nan")
    write_rows(bundle)
    reseal(bundle)
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize("change", ["endpoint", "finite", "raw_width", "native_tolerance", "native_diff", "cache_diff", "uuid", "head_scale", "precision", "fixture_ids", "memory"])
def test_resealed_invalid_numerical_device_or_fixture_evidence_aborts(bundle, change):
    value = bundle.preflight
    if change == "endpoint": value["qa"].pop()
    elif change == "finite": value["qa"][0]["finite"] = False
    elif change == "raw_width": value["qa"][0]["n_values"] = 2
    elif change == "native_tolerance": value["qa"][0]["tolerance"] = 0.25
    elif change == "native_diff": value["qa"][0]["max_abs_diff"] = 1e-7
    elif change == "cache_diff": value["qa"][1]["max_abs_diff"] = 0.25000001
    elif change == "uuid": value["identity"]["device"]["uuid"] = FIXTURE_UUID[:-1] + "2"
    elif change == "head_scale": value["identity"]["model"]["head_scale"] = 12
    elif change == "precision": value["identity"]["precision"]["tf32"] = True
    elif change == "fixture_ids": value["fixtures"][0]["input_token_ids"][0] += 1
    else: value["resources"]["free_after_qa_bytes"] = 0
    (bundle.root / "preflight.json").write_bytes(bundle.mod._json(value))
    reseal(bundle)
    with pytest.raises(ValueError):
        verify(bundle)


def test_exact_cache_threshold_passes_and_zero_native_is_valid(bundle):
    bundle.preflight["qa"][1]["max_abs_diff"] = 0.25
    (bundle.root / "preflight.json").write_bytes(bundle.mod._json(bundle.preflight))
    reseal(bundle)
    assert verify(bundle)["fully_verified_pass"] is True


def test_complete_low_mass_fails_instead_of_becoming_incomplete(bundle):
    for row in bundle.rows:
        row["first_token_ln_p"] = {"A": math.log(0.10), "B": math.log(0.10)}
        row["first_token_mass_ab"] = 0.20
    write_rows(bundle)
    reseal(bundle)
    result = verify(bundle)
    assert result["complete"] is True and result["status"] == "fail"
    assert result["behavior"]["passed"] is True and result["mass"]["suitable"] is False


def test_parseable_wrong_directed_control_fails_frozen_gate(bundle):
    row = next(r for r in bundle.rows if r["kind"] == "directed")
    wrong = "B" if row["control_target_letter"] == "A" else "A"
    row["generated_token_ids"] = [10 if wrong == "A" else 11, 2]
    row["generated_text"] = wrong + "</s>"
    write_rows(bundle)
    reseal(bundle)
    result = verify(bundle)
    assert result["complete"] is True and result["status"] == "fail"
    assert any("wrong_parseable" in reason for reason in result["behavior"]["failure_reasons"])


@pytest.mark.parametrize("tail", [False, True])
def test_partial_or_torn_private_rows_are_incomplete_not_a_reduced_panel(bundle, tail):
    bundle.rows.pop()
    write_rows(bundle)
    if tail:
        with (bundle.root / "rows.jsonl").open("ab") as handle:
            handle.write(b'{"schema":"mistral-small-final-row-v1",')
    reseal(bundle)
    result = verify(bundle)
    assert result["status"] == "incomplete" and result["fully_verified_pass"] is False
    assert result["mass"]["suitable"] is None and result["behavior"]["missing_count"] == 1


def test_valid_terminal_numerical_miss_is_failure_not_missing_draws(bundle):
    value = bundle.preflight
    value["status"] = "failed"
    value["qa"] = value["qa"][:2]
    value["qa"][-1].update(max_abs_diff=0.3, passed=False)
    value["failure"] = {"endpoint": "short_32_plus_4", "kind": "cached_vs_full", "max_abs_diff": 0.3, "message": "frozen numerical threshold exceeded"}
    (bundle.root / "preflight.json").write_bytes(bundle.mod._json(value))
    (bundle.root / "rows.jsonl").unlink()
    terminal = bundle.mod._loads((bundle.root / "terminal.json").read_bytes())
    terminal["exit_code"] = 2
    (bundle.root / "terminal.json").write_bytes(bundle.mod._json(terminal))
    reseal(bundle)
    result = verify(bundle)
    assert result["status"] == "fail" and result["complete"] is False and not result["fully_verified_pass"]


def test_rows_before_numerical_success_are_invalid(bundle):
    (bundle.root / "preflight.json").unlink()
    reseal(bundle)
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize("change", ["budget", "rate", "reserve", "provider", "stale_gpu", "mode", "uuid", "mount", "unknown", "watchdog"])
def test_separate_approval_denies_unsafe_authority(bundle, change):
    value = copy.deepcopy(bundle.approval)
    if change == "budget": value["budget"]["cap"] = 1.51
    elif change == "rate": value["budget"]["all_in_hourly_rate"] = 1
    elif change == "reserve": value["limits"]["cleanup_reserve_seconds"] = 299
    elif change == "provider": value["limits"]["provider_deadline_utc"] = bundle.mod._utc(bundle.now + 3600)
    elif change == "stale_gpu": value["host"]["gpu_observed_utc"] = bundle.mod._utc(bundle.now - 301)
    elif change == "mode": value["mode"] = "study"
    elif change == "uuid": value["host"]["gpu_uuid"] = "0"
    elif change == "mount": value["host"]["mount"]["persistent"] = False
    elif change == "unknown": value["approve_full_study"] = True
    else: value["supervision"]["provider_watchdog_id"] = ""
    raw = bundle.mod._json(value)
    with pytest.raises(ValueError):
        bundle.mod._approval(raw, bundle.mod._sha(raw), bundle.manifest_pin, bundle.run_id, bundle.now)


def test_full_reserves_must_fit_original_resume_deadline(bundle):
    assert bundle.mod._window(bundle.approval, bundle.now, True) == 2400
    with pytest.raises(ValueError):
        bundle.mod._window(bundle.approval, bundle.now + 901, True)


def test_manifest_and_module_authentication_precede_local_execution(bundle):
    bundle.mod._manifest(bundle.release, bundle.manifest_pin)
    (bundle.release / "prepare.py").write_text("raise AssertionError('untrusted source executed')\n")
    with pytest.raises(ValueError):
        bundle.mod._module(bundle.release, "prepare")


def test_default_cache_never_downloads_or_accepts_partial_shards(bundle, tmp_path):
    path = tmp_path / "weights"
    with pytest.raises(ValueError, match="downloads are never the default"):
        bundle.mod._cache(path, bundle.lock, False)
    path.mkdir()
    for name in bundle.lock["weights"]:
        (path / name).write_bytes(b"x")
    bundle.mod._cache(path, bundle.lock, False)
    name = next(iter(bundle.lock["weights"]))
    (path / name).rename(path / (name + ".partial"))
    with pytest.raises(ValueError):
        bundle.mod._cache(path, bundle.lock, False)


def test_fixed_claim_rejects_a_new_run_without_network_or_model(bundle, tmp_path, monkeypatch):
    mod = bundle.mod
    value = copy.deepcopy(bundle.approval)
    value["host"]["mount"]["target"] = str(tmp_path)
    (tmp_path / "ops").mkdir()
    spent = tmp_path / "ops" / mod.CLAIM_NAME
    spent.write_bytes(b"prior terminal attempt; do not delete\n")
    value["paths"]["run_dir"] = str(tmp_path / "new-return")
    monkeypatch.setattr(mod, "_context", lambda *a, **k: (bundle.release, b"manifest", bundle.lock, b"approval", value))
    monkeypatch.setattr(mod, "_cache", lambda *a: None)
    monkeypatch.setattr(mod, "_space", lambda *a: None)
    def forbidden(*args, **kwargs): raise AssertionError("spent claim reached GPU/network/model")
    monkeypatch.setattr(mod, "_gpu_lock", forbidden)
    with pytest.raises(ValueError, match="already attempted"):
        mod.launch(types.SimpleNamespace(cold_fetch=False))
    assert spent.read_bytes() == b"prior terminal attempt; do not delete\n"


def test_one_stream_authenticates_size_and_digest_without_retry(bundle, tmp_path):
    calls = []
    class Response(io.BytesIO):
        headers = {"Content-Length": "6"}
    class Opener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            return Response(b"abcdef")
    target = tmp_path / "shard.partial"
    entry = {"size": 6, "sha256": hashlib.sha256(b"abcdef").hexdigest()}
    bundle.mod._transfer("https://huggingface.co/fixture", target, entry, lambda: None, Opener())
    assert target.read_bytes() == b"abcdef" and len(calls) == 1
    entry["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="authentication failed"):
        bundle.mod._transfer("https://huggingface.co/fixture", tmp_path / "bad.partial", entry, lambda: None, Opener())
    assert len(calls) == 2


def test_tiny_fp32_probability_mass_roundoff_preserves_frozen_clamp(bundle):
    row = bundle.rows[0]
    row["first_token_ln_p"] = {"A": 0.0, "B": -16.0}
    row["first_token_mass_ab"] = 1.0 + math.exp(-16.0)
    write_rows(bundle)
    reseal(bundle)
    assert verify(bundle)["fully_verified_pass"] is True


def test_cold_fetch_has_exactly_ten_pinned_urls_and_keeps_volume_reserve(bundle, tmp_path, monkeypatch):
    mod, urls, reservations = bundle.mod, [], []
    lock = copy.deepcopy(bundle.lock)
    for entry in lock["weights"].values():
        entry.update(size=6, sha256=hashlib.sha256(b"abcdef").hexdigest())
    monkeypatch.setattr(mod, "_space", lambda approval, additional=0: reservations.append(additional))
    def transfer(url, destination, entry, check, opener):
        check()
        urls.append(url)
        destination.write_bytes(b"abcdef")
    monkeypatch.setattr(mod, "_transfer", transfer)
    target = tmp_path / "persistent-cache"
    mod._fetch(target, lock, bundle.approval, lambda: None)
    assert urls == ["https://huggingface.co/" + mod.REPO + "/resolve/" + mod.REVISION + "/" + name + "?download=true"
                    for name in sorted(lock["weights"])]
    assert reservations == list(range(60, 0, -6))
    assert {p.name for p in target.iterdir()} == set(lock["weights"])


@pytest.mark.parametrize("reason", ["STOP", "disconnect"])
def test_independent_guard_kills_worker_without_model_or_network(bundle, monkeypatch, reason):
    mod = bundle.mod
    approval = copy.deepcopy(bundle.approval)
    approval["paths"]["run_dir"] = str(bundle.root)
    monkeypatch.setattr(mod, "_context", lambda *a, **k: (bundle.release, b"", bundle.lock, b"", approval))
    launch = mod._loads((bundle.root / "launch.json").read_bytes())
    launch["hard_deadline_utc"] = mod._utc(mod.time.time() + 60)
    (bundle.root / "launch.json").write_bytes(mod._json(launch))
    if reason == "STOP":
        (bundle.root / "STOP").write_bytes(b"")
    killed = []
    def exists(pid, sig):
        if reason == "disconnect" and pid == launch["supervisor_pid"]:
            raise ProcessLookupError()
    monkeypatch.setattr(mod.os, "kill", exists)
    monkeypatch.setattr(mod, "_stop_pid", lambda pid: killed.append(pid))
    assert mod._guard(types.SimpleNamespace()) == 1
    assert killed == [424243]


@pytest.mark.parametrize("missing", ["worker.claim", "preflight.json", "empty-preflight"])
def test_failed_startup_is_authenticated_incomplete_and_unmeasured(bundle, missing):
    (bundle.root / "rows.jsonl").unlink()
    if missing == "empty-preflight":
        (bundle.root / "preflight.json").write_bytes(b"")
    else:
        (bundle.root / missing).unlink()
    terminal = bundle.mod._loads((bundle.root / "terminal.json").read_bytes())
    terminal["exit_code"] = 1
    (bundle.root / "terminal.json").write_bytes(bundle.mod._json(terminal))
    reseal(bundle)
    result = verify(bundle)
    assert result["status"] == "incomplete" and result["fully_verified_pass"] is False
    assert result["measurements_status"] == "unmeasured"
    assert result["behavior"]["status"] == result["mass"]["status"] == "unmeasured"


def test_nonempty_corrupt_preflight_is_invalid_even_after_failed_startup(bundle):
    (bundle.root / "rows.jsonl").unlink()
    (bundle.root / "preflight.json").write_bytes(b'{"schema":')
    terminal = bundle.mod._loads((bundle.root / "terminal.json").read_bytes())
    terminal["exit_code"] = 1
    (bundle.root / "terminal.json").write_bytes(bundle.mod._json(terminal))
    reseal(bundle)
    with pytest.raises(ValueError):
        verify(bundle)


def test_operational_preflight_error_is_not_a_numerical_gate_miss(bundle):
    (bundle.root / "rows.jsonl").unlink()
    value = {"schema": bundle.mod.SCHEMA + "-preflight-v1", "status": "failed",
             "model_id": bundle.mod.REPO, "revision": bundle.mod.REVISION, "qa": [], "fixtures": [],
             "failure": {"endpoint": "runtime", "kind": "OutOfMemoryError", "message": "fixture operational error"}}
    (bundle.root / "preflight.json").write_bytes(bundle.mod._json(value))
    terminal = bundle.mod._loads((bundle.root / "terminal.json").read_bytes())
    terminal["exit_code"] = 1
    (bundle.root / "terminal.json").write_bytes(bundle.mod._json(terminal))
    reseal(bundle)
    result = verify(bundle)
    assert result["status"] == "incomplete" and result["numerical_status"] == "error"
    assert result["measurements_status"] == "unmeasured"


@pytest.mark.parametrize("field,value", [("worker_group_absent", False), ("worker_group_absent", None),
                                        ("gpu_lock_released", False), ("worker_reaped", False)])
def test_uncertain_or_failed_cleanup_can_never_promote(bundle, field, value):
    terminal = bundle.mod._loads((bundle.root / "terminal.json").read_bytes())
    terminal[field] = value
    (bundle.root / "terminal.json").write_bytes(bundle.mod._json(terminal))
    reseal(bundle)
    result = verify(bundle)
    assert result["status"] == "incomplete" and result["cleanup_verified"] is False
    assert result["fully_verified_pass"] is False


@pytest.mark.parametrize("startup", ["missing-worker-claim", "empty-preflight"])
def test_live_terminal_publishes_actual_receipt_even_for_failed_startup(bundle, tmp_path, monkeypatch, startup):
    mod = bundle.mod
    approval = copy.deepcopy(bundle.approval)
    approval["host"]["mount"]["target"] = str(tmp_path)
    root = tmp_path / "new-terminal-return"
    approval["paths"].update(stage=str(bundle.release), weight_dir=str(tmp_path / "weights"),
                             run_dir=str(root), python=str(tmp_path / ".venv/bin/python"))
    (tmp_path / "ops").mkdir()
    raw = mod._json(approval)
    bundle.approval_pin = mod._sha(raw)
    bundle.original.write_bytes(raw)
    manifest = (bundle.release / "SHA256SUMS").read_bytes()
    monkeypatch.setattr(mod, "_context", lambda *a, **k: (bundle.release, manifest, bundle.lock, raw, approval))
    monkeypatch.setattr(mod, "_cache", lambda *a: None)
    monkeypatch.setattr(mod, "_space", lambda *a: None)
    monkeypatch.setattr(mod, "_gpu", lambda *a, **k: {"temperature_c": 30})
    monkeypatch.setattr(mod, "_gpu_lock", lambda *a: nullcontext(7))
    monkeypatch.setattr(mod, "_group_absent", lambda pid: True)
    monkeypatch.setattr(mod, "time", types.SimpleNamespace(time=lambda: bundle.now))
    spawned = []
    class Process:
        def __init__(self, *args, **kwargs):
            self.worker = not spawned
            self.pid = 424243 if self.worker else 424244
            self.returncode = None
            spawned.append(self)
        def wait(self, timeout=None):
            if self.worker:
                if startup == "empty-preflight":
                    claim = mod._loads((root / "claim.json").read_bytes())
                    claim["schema"] = mod.SCHEMA + "-worker-claim-v1"
                    (root / "worker.claim").write_bytes(mod._json(claim))
                    (root / "preflight.json").write_bytes(b"")
                self.returncode = 1
            return self.returncode
        def poll(self): return self.returncode
        def terminate(self): self.returncode = -15
        def kill(self): self.returncode = -9
    monkeypatch.setattr(mod.subprocess, "Popen", Process)
    args = types.SimpleNamespace(cold_fetch=False, approval_sha256=bundle.approval_pin,
                                 manifest_sha256=bundle.manifest_pin, run_id=bundle.run_id)
    operator = mod.launch(args)
    assert operator["operation_status"] == "incomplete" and (root / "return.json").is_file()
    assert (tmp_path / "ops" / mod.CLAIM_NAME).is_file()
    bundle.root, bundle.return_pin = root, operator["return_sha256"]
    assert verify(bundle)["measurements_status"] == "unmeasured"


def test_exact_mass_roundoff_bound_is_enforced(bundle):
    assert bundle.mod._label_mass({"A": 0.0, "B": math.log(1e-6)}) == 1.0
    with pytest.raises(ValueError):
        bundle.mod._label_mass({"A": 0.0, "B": math.log(1.0001e-6)})


def test_disk_reserve_counts_remaining_cold_bytes_without_double_counting(bundle, monkeypatch):
    approval = copy.deepcopy(bundle.approval)
    approval["limits"]["min_free_disk_bytes"] = 200
    monkeypatch.setattr(bundle.mod.os, "statvfs", lambda path: types.SimpleNamespace(f_bavail=100, f_frsize=10))
    bundle.mod._space(approval, 800)
    with pytest.raises(ValueError, match="reserve"):
        bundle.mod._space(approval, 801)


def test_exact_a100_driver_name_alias_preserves_uuid_and_capacity_checks(bundle, monkeypatch):
    def query(args):
        if "--query-compute-apps=pid" in args:
            return ""
        return FIXTURE_UUID + ", NVIDIA A100-PCIE-80GB, 30, 0, 81920"
    monkeypatch.setattr(bundle.mod, "_command", query)
    assert bundle.mod._gpu(FIXTURE_UUID, idle=True)["total_memory_mib"] == 81920
    with pytest.raises(ValueError):
        bundle.mod._gpu(FIXTURE_UUID[:-1] + "2", idle=True)


@pytest.mark.parametrize("flag", ["USE_TORCH", "USE_TF", "USE_FLAX", "CUDA_VISIBLE_DEVICES"])
def test_live_host_refuses_stale_backend_or_device_flags_before_claim(bundle, monkeypatch, flag):
    mod, approval = bundle.mod, copy.deepcopy(bundle.approval)
    approval["paths"]["python_realpath"] = approval["paths"]["python"]
    monkeypatch.setattr(mod, "sys", types.SimpleNamespace(flags=types.SimpleNamespace(isolated=True, dont_write_bytecode=True),
                                                        executable=approval["paths"]["python"]))
    monkeypatch.setattr(mod.socket, "gethostname", lambda: approval["host"]["hostname"])
    monkeypatch.setattr(mod, "_sha", lambda raw: "0" * 64)
    monkeypatch.setattr(mod, "_read", lambda path: b"fixture machine identity")
    mount = {k: v for k, v in approval["host"]["mount"].items() if k != "persistent"}
    def command(args):
        if args[0] == "timedatectl": return "yes"
        if args[0] == "findmnt": return json.dumps({"filesystems": [mount]})
        if args[0] == "tmux": return approval["supervision"]["tmux_session_id"]
        raise AssertionError("unexpected live command")
    monkeypatch.setattr(mod, "_command", command)
    monkeypatch.setenv("TMUX", "fixture")
    for key in ("USE_TORCH", "USE_TF", "USE_FLAX", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(flag, "1")
    with pytest.raises(ValueError, match="stale backend/device"):
        mod._host(approval)


@pytest.mark.parametrize("state,expected", [("absent", True), ("permission", None), ("descendant-alive", False)])
def test_group_probe_does_not_confuse_reaped_wrapper_with_descendants(bundle, monkeypatch, state, expected):
    def probe(pid, sig):
        if state == "absent": raise ProcessLookupError()
        if state == "permission": raise PermissionError()
    monkeypatch.setattr(bundle.mod.os, "killpg", probe)
    times = iter([0, 4])
    monkeypatch.setattr(bundle.mod, "time", types.SimpleNamespace(monotonic=lambda: next(times)))
    assert bundle.mod._group_absent(424243) is expected
