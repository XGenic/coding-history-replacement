"""CPU-only frontend QA. All return fixtures are explicitly fictitious and temporary.

These tests do not execute launch's live branch, access official shards, or claim
that invented logits measure the official model. Numerical physics is live-only.
"""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / "granite-calibration-v1-release" / "stage"
FIXTURE_NAME = "SYNTHETIC ARTIFACT FIXTURE ONLY"
FIXTURE_UUID = "GPU-00000000-0000-0000-0000-000000000001"


def load(path, name):
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def approval(mod, manifest_pin, run_id, now):
    return {
        "schema": mod.SCHEMA + "-approval-v1", "mode": mod.MODE, "run_id": run_id,
        "created_utc": mod._utc(now), "not_before_utc": mod._utc(now), "expires_utc": mod._utc(now + 900),
        "code_manifest_sha256": manifest_pin,
        "host": {"hostname": mod.HOSTNAME, "machine_id_sha256": mod.MACHINE_SHA256,
                 "gpu_uuid": FIXTURE_UUID, "gpu_name": mod.GPU_NAME,
                 "mount": {"target": mod.MOUNT, "source": "/dev/vdc", "fstype": "ext4", "uuid": mod.VOLUME_UUID}},
        "paths": {"stage": mod.STAGE, "weight_dir": mod.WEIGHTS, "python": mod.PYTHON,
                  "python_realpath": mod.PYTHON_REAL, "run_dir": mod.RUNS + "/" + run_id},
        "budget": {"currency": "USD", "all_in_hourly_rate": 1.50, "cap": 0.50,
                   "accrued_spend": 0.02, "resume_utc": mod._utc(now - 60)},
        "limits": {"worker_wall_seconds": 300, "cleanup_reserve_seconds": 120,
                   "kill_utc": mod._utc(now + 960), "provider_deadline_utc": mod._utc(now + 1020),
                   "max_gpu_temperature_c": 83, "min_free_disk_bytes": 5 * 1024**3},
        "supervision": {"operator": "CPU fixture only", "provider_stop_owner": "NO LIVE OPERATION",
                        "tmux_session_id": "$fixture", "disconnect_safe": True}}


@pytest.fixture(autouse=True)
def operator_identity(monkeypatch):
    monkeypatch.setenv("EXP02_HOSTNAME", "synthetic-nonexistent-host")
    monkeypatch.setenv("EXP02_MACHINE_SHA256", "0" * 64)
    monkeypatch.setenv("EXP02_VOLUME_UUID", "00000000-0000-0000-0000-000000000001")
    monkeypatch.setenv("EXP02_PYTHON_REAL", "/synthetic-nonexistent/python3.13")


@pytest.mark.parametrize("variable", [
    "EXP02_HOSTNAME", "EXP02_MACHINE_SHA256", "EXP02_VOLUME_UUID", "EXP02_PYTHON_REAL",
])
def test_missing_operator_identity_denies_approval(variable, monkeypatch):
    monkeypatch.delenv(variable)
    mod = load(HERE / "run.py", "missing_operator_identity")
    run_id = "granite-decode-diagnostic-v1-CPU_FIXTURE_ONLY"
    manifest_pin = "a" * 64
    raw = mod._json(approval(mod, manifest_pin, run_id, mod._date("2026-12-11T08:00:00Z")))
    with pytest.raises(ValueError, match="Operator-supplied"):
        mod._approval(raw, mod._sha(raw), manifest_pin, run_id)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """Genuinely recomputable evidence, but a conspicuously impossible live device."""
    code = tmp_path / "code"
    code.mkdir()
    mod = load(HERE / "run.py", "frontend_fixture_setup")
    for name in mod.RELEASE:
        (code / name).write_bytes((HERE / name).read_bytes())
    manifest = b"".join((mod._sha((code / name).read_bytes()) + "  " + name + "\n").encode() for name in mod.RELEASE)
    (code / "SHA256SUMS").write_bytes(manifest)
    mod = load(code / "run.py", "frontend_fixture")
    # No production executable contains these substitutions. They keep fixtures
    # visibly distinct while exercising real approval/device binding on CPU.
    monkeypatch.setattr(mod, "GPU_NAME", FIXTURE_NAME)
    engine = load(code / "engine.py", "frontend_fixture_engine")
    native, lock, lock_raw = mod._native(STAGE)
    _, files = native.metadata(STAGE)
    config = files["config.json"]
    identity = {
        "schema": "granite-native-session-v1", "repo": native.REPO, "revision": native.REVISION,
        "metadata": lock["metadata"], "runtime": lock["runtime"], "precision": native.PRECISION,
        "weights": {name: {key: entry[key] for key in ("sha256", "size")} for name, entry in lock["weights"].items()},
        "device": {"type": "cuda", "index": 0, "name": FIXTURE_NAME,
                   "uuid": FIXTURE_UUID.lower().removeprefix("gpu-"), "capability": [8, 0]},
        "model": {"class": "GraniteModel", **{key: config[key] for key in
                  ("vocab_size", "hidden_size", "embedding_multiplier", "attention_multiplier",
                   "residual_multiplier", "logits_scaling")}, "tied_checkpoint": True},
        "sampling": {"temperature": 1.0, "top_k": None, "top_p": None, "repetition_penalty": None,
                     "rng": "numpy.random.PCG64", "method": "full-vocab-inverse-cdf", "max_new_tokens": 128, "stop_ids": [0]},
        "labels": {"A": {"plain": [51], "space": [399]}, "B": {"plain": [52], "space": [551]}}}
    now = mod._date("2026-12-11T08:00:00Z")
    run_id = "granite-decode-diagnostic-v1-CPU_FIXTURE_ONLY"
    manifest_pin = mod._sha(manifest)
    approved = approval(mod, manifest_pin, run_id, now)
    approved_raw = mod._json(approved)
    approval_pin = mod._sha(approved_raw)
    original = tmp_path / "independently-approved.json"
    original.write_bytes(approved_raw)
    root = tmp_path / "SYNTHETIC_RETURN_FIXTURE"
    root.mkdir()
    numerical = root / "numerical"
    numerical.mkdir()
    logits = np.zeros(engine.SHAPE, dtype="<f4")
    evidence = engine._evidence(identity, logits, [engine._cache_record(i) for i in range(engine.STEPS)])
    (numerical / "logits.f32le").write_bytes(logits.tobytes())
    (numerical / "evidence.json").write_bytes(engine._canonical(evidence))
    claim = {"schema": mod.SCHEMA + "-claim-v1", "run_id": run_id,
             "approval_sha256": approval_pin, "code_manifest_sha256": manifest_pin}
    launch = {"schema": mod.SCHEMA + "-launch-v1", "run_id": run_id,
              "approval_sha256": approval_pin, "code_manifest_sha256": manifest_pin,
              "sources": mod._sources(lock), "started_utc": mod._utc(now + 10),
              "hard_deadline_utc": mod._utc(now + 310), "worker_wall_seconds": 300,
              "host": approved["host"], "supervisor_pid": 12345}
    completed = {"schema": mod.SCHEMA + "-completion-v1", "run_id": run_id,
                 "approval_sha256": approval_pin, "code_manifest_sha256": manifest_pin,
                 "sources": mod._sources(lock), "started_utc": mod._utc(now + 11),
                 "finished_utc": mod._utc(now + 12), "identity": identity,
                 "numerical": {name: mod._proof(numerical / name) for name in ("logits.f32le", "evidence.json")}}
    for name, raw in (("approval.json", approved_raw), ("SHA256SUMS", manifest), ("model-lock.json", lock_raw),
                      ("claim.json", mod._json(claim)), ("worker.claim", mod._json({**claim, "schema": mod.SCHEMA + "-worker-claim-v1"})),
                      ("launch.json", mod._json(launch)), ("completion.json", mod._json(completed)),
                      ("worker.log", b"SYNTHETIC CPU ARTIFACT FIXTURE; NO OFFICIAL MODEL EXECUTION\n")):
        (root / name).write_bytes(raw)
    state = types.SimpleNamespace(mod=mod, engine=engine, code=code, root=root, original=original,
                                  approval=approved, approval_pin=approval_pin, manifest_pin=manifest_pin,
                                  run_id=run_id, now=now, lock=lock, lock_raw=lock_raw)
    reseal(state)
    return state


def reseal(state, numerical_changed=False):
    mod, root = state.mod, state.root
    if numerical_changed:
        completed = mod._loads((root / "completion.json").read_bytes())
        completed["numerical"] = {name: mod._proof(root / "numerical" / name) for name in ("logits.f32le", "evidence.json")}
        (root / "completion.json").write_bytes(mod._json(completed))
    receipt = {"schema": mod.SCHEMA + "-return-v1", "complete": True, "run_id": state.run_id,
               "approval_sha256": state.approval_pin, "code_manifest_sha256": state.manifest_pin,
               "artifacts": {name: mod._proof(root / name) for name in mod.ARTIFACTS}}
    raw = mod._json(receipt)
    (root / "return.json").write_bytes(raw)
    state.return_pin = mod._sha(raw)


def verify(state, **overrides):
    args = dict(output_dir=state.root, approval_path=state.original, approval_pin=state.approval_pin,
                manifest_pin=state.manifest_pin, return_pin=state.return_pin, run_id=state.run_id)
    args.update(overrides)
    return state.mod.verify(**args)


def test_verified_fixture_roundtrip_is_cpu_only_and_not_official_physics(bundle, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Copied-return verification must not inspect a live host or load a model")
    monkeypatch.setattr(bundle.mod, "_command", forbidden)
    monkeypatch.setattr(bundle.mod, "_native", forbidden)
    evidence = verify(bundle)
    assert evidence["identity"]["device"]["name"] == FIXTURE_NAME
    assert evidence["case"]["continuation_ids"] == [22290, 376, 5783, 6109]
    assert evidence["complete"] is True


@pytest.mark.parametrize("name", ["approval_pin", "manifest_pin", "return_pin"])
def test_independent_pins_are_mandatory(bundle, name):
    with pytest.raises(ValueError):
        verify(bundle, **{name: ""})


@pytest.mark.parametrize("change", ["mode", "expired", "study_path", "unknown_path", "rate", "cap", "reserve", "volume", "run_id", "provider_budget", "gpu_uuid", "short_worker"])
def test_live_approval_defaults_deny(bundle, change):
    mod = bundle.mod
    value = copy.deepcopy(bundle.approval)
    if change == "mode":
        value["mode"] = "calibration"
    elif change == "expired":
        value["expires_utc"] = mod._utc(bundle.now - 1)
    elif change == "study_path":
        value["paths"]["stage"] = "/tmp/study-inputs"
    elif change == "unknown_path":
        value["paths"]["study"] = "/tmp/hidden-input"
    elif change == "rate":
        value["budget"]["all_in_hourly_rate"] = 1.49
    elif change == "cap":
        value["budget"]["cap"] = 0.51
    elif change == "reserve":
        value["limits"]["cleanup_reserve_seconds"] = 119
    elif change == "volume":
        value["host"]["mount"]["uuid"] = "wrong-volume"
    elif change == "provider_budget":
        value["limits"]["provider_deadline_utc"] = mod._utc(bundle.now + 1100)
    elif change == "gpu_uuid":
        value["host"]["gpu_uuid"] = "GPU-not-an-inventory-UUID"
    elif change == "short_worker":
        value["limits"]["worker_wall_seconds"] = 299
    else:
        value["run_id"] += "_other"
    raw = mod._json(value)
    with pytest.raises(ValueError):
        mod._approval(raw, mod._sha(raw), bundle.manifest_pin, bundle.run_id, bundle.now)


def test_full_window_requires_exact_300_seconds_plus_cleanup_reserve(bundle):
    mod = bundle.mod
    value = copy.deepcopy(bundle.approval)
    value["expires_utc"] = mod._utc(bundle.now + 420)
    for key in ("kill_utc", "provider_deadline_utc"):
        value["limits"][key] = mod._utc(bundle.now + 420)
    assert mod._window(value, bundle.now) == 300
    with pytest.raises(ValueError, match="Full 300-second"):
        mod._window(value, bundle.now + 1)


def test_fixed_one_use_claim_denies_even_a_different_run_id(bundle, tmp_path, monkeypatch):
    mod = bundle.mod
    claimed = tmp_path / "one-use.claim"
    claimed.write_bytes(b"prior attempt, including a possible partial result\n")
    monkeypatch.setattr(mod, "CLAIM", str(claimed))
    value = copy.deepcopy(bundle.approval)
    value["run_id"] += "_second"
    value["paths"]["run_dir"] = mod.RUNS + "/" + value["run_id"]
    raw = mod._json(value)
    args = types.SimpleNamespace(run_id=value["run_id"], approval_sha256=mod._sha(raw), manifest_sha256=bundle.manifest_pin)
    monkeypatch.setattr(mod, "_context", lambda *a, **k: (bundle.code, (bundle.code / "SHA256SUMS").read_bytes(), raw, value))
    monkeypatch.setattr(mod, "_native", lambda *a: (object(), bundle.lock, bundle.lock_raw))
    monkeypatch.setattr(mod, "_prelaunch", lambda *a: None)
    monkeypatch.setattr(mod, "_gpu_lock", lambda *a: nullcontext(0))
    monkeypatch.setattr(mod, "_gpu", lambda *a, **k: {"temperature_c": 25})
    monkeypatch.setattr(mod.time, "time", lambda: bundle.now)
    with pytest.raises(FileExistsError):
        mod.launch(args)
    assert claimed.read_bytes() == b"prior attempt, including a possible partial result\n"


@pytest.mark.parametrize("target", ["return.json", "completion.json", "worker.claim", "numerical/evidence.json", "numerical/logits.f32le"])
def test_partial_returns_are_never_complete(bundle, target):
    (bundle.root / target).unlink()
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize("change", ["bytes", "extra", "symlink", "incomplete", "release"])
def test_copied_or_release_tampering_is_rejected(bundle, change):
    mod, root = bundle.mod, bundle.root
    if change == "bytes":
        path = root / "numerical/logits.f32le"
        raw = bytearray(path.read_bytes())
        raw[0] ^= 1
        path.write_bytes(raw)
    elif change == "extra":
        (root / "unexpected-input.json").write_text("{}")
    elif change == "symlink":
        path = root / "worker.log"
        path.unlink()
        path.symlink_to(bundle.original)
    elif change == "incomplete":
        receipt = mod._loads((root / "return.json").read_bytes())
        receipt["complete"] = False
        raw = mod._json(receipt)
        (root / "return.json").write_bytes(raw)
        bundle.return_pin = mod._sha(raw)
    else:
        with (bundle.code / "engine.py").open("ab") as handle:
            handle.write(b"\n# altered after external pin\n")
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize("change", ["run", "source", "device", "time", "case", "model_lock"])
def test_resealed_wrong_run_source_device_time_or_numerics_are_rejected(bundle, change):
    mod, root, engine = bundle.mod, bundle.root, bundle.engine
    if change in ("run", "source", "time"):
        launch = mod._loads((root / "launch.json").read_bytes())
        if change == "run":
            launch["run_id"] += "_different"
        elif change == "source":
            launch["sources"]["native.py"] = "0" * 64
        else:
            launch["worker_wall_seconds"] = 301
            launch["hard_deadline_utc"] = mod._utc(bundle.now + 311)
        (root / "launch.json").write_bytes(mod._json(launch))
    elif change == "model_lock":
        (root / "model-lock.json").write_text("{}")
    else:
        evidence = mod._loads((root / "numerical/evidence.json").read_bytes())
        if change == "device":
            evidence["identity"]["device"]["uuid"] = "00000000-0000-0000-0000-000000000002"
            evidence["identity_sha256"] = engine._sha(engine._canonical(evidence["identity"]))
            completed = mod._loads((root / "completion.json").read_bytes())
            completed["identity"] = evidence["identity"]
            (root / "completion.json").write_bytes(mod._json(completed))
        else:
            evidence["case"]["continuation_ids"][0] = 0
            evidence["case_sha256"] = engine._sha(engine._canonical(evidence["case"]))
        (root / "numerical/evidence.json").write_bytes(engine._canonical(evidence))
    reseal(bundle, numerical_changed=change in ("device", "case"))
    with pytest.raises(ValueError):
        verify(bundle)


def test_another_fresh_operation_cannot_be_substituted(bundle):
    with pytest.raises(ValueError):
        verify(bundle, run_id=bundle.run_id + "_another")
    other = copy.deepcopy(bundle.approval)
    other["supervision"]["operator"] = "different independently approved operator"
    bundle.original.write_bytes(bundle.mod._json(other))
    with pytest.raises(ValueError):
        verify(bundle, approval_pin=bundle.mod._sha(bundle.original.read_bytes()))


def test_offline_rehearsal_replays_exact_ids_without_torch_network_gpu_or_weights():
    script = r'''
import json, pathlib, sys, types
path = pathlib.Path(sys.argv[1])
mod = types.ModuleType("offline_rehearsal_test")
mod.__file__ = str(path)
exec(compile(path.read_bytes(), str(path), "exec"), mod.__dict__)
def guard(event, args):
    if event in ("socket.connect", "subprocess.Popen"):
        raise AssertionError("Rehearsal attempted network/GPU subprocess")
    if event == "open" and str(args[0]).endswith(".safetensors"):
        raise AssertionError("Rehearsal attempted official weights")
sys.addaudithook(guard)
result = mod.rehearse(sys.argv[2])
assert "torch" not in sys.modules
print(json.dumps(result))
'''
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(HERE / "run.py"), str(STAGE)],
                            check=True, text=True, capture_output=True, timeout=20)
    evidence = json.loads(result.stdout)
    engine = load(HERE / "engine.py", "rehearsal_expected_engine")
    assert evidence["live"] is False
    assert evidence["case"] == engine._frozen_case()


def test_fresh_allocation_uuid_is_explicitly_approved_not_inferred(bundle, monkeypatch):
    mod = bundle.mod
    value = copy.deepcopy(bundle.approval)
    fresh = "GPU-11111111-2222-3333-4444-555555555555"
    value["host"]["gpu_uuid"] = fresh
    raw = mod._json(value)
    parsed = mod._approval(raw, mod._sha(raw), bundle.manifest_pin, bundle.run_id, bundle.now)
    assert parsed["host"]["gpu_uuid"] == fresh
    monkeypatch.setattr(mod, "_command", lambda args: (
        fresh + ", " + mod.GPU_NAME + ", 25, 0, 81920" if "--query-gpu" in " ".join(args) else ""))
    assert mod._gpu(fresh, idle=True)["uuid"] == fresh
    with pytest.raises(ValueError, match="UUID"):
        mod._gpu(FIXTURE_UUID, idle=True)


@pytest.mark.parametrize("value", ["no", ""])
def test_unsynchronized_utc_denies_launch(bundle, monkeypatch, value):
    monkeypatch.setattr(bundle.mod, "_command", lambda args: value)
    with pytest.raises(ValueError, match="synchronized UTC"):
        bundle.mod._synchronized_clock()


@pytest.mark.parametrize("key,value", [("USE_TORCH", "0"), ("USE_TF", "1"), ("USE_FLAX", "1")])
def test_stale_backend_flags_deny_before_claim(bundle, monkeypatch, key, value):
    for name, initial in (("USE_TORCH", "1"), ("USE_TF", "0"), ("USE_FLAX", "0")):
        monkeypatch.setenv(name, initial)
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="Conflicting"):
        bundle.mod._live_environment()


@pytest.mark.parametrize("change", ["missing", "extra", "partial", "symlink", "used_output", "runtime"])
def test_cache_output_and_runtime_are_checked_before_claim_without_payload_reads(bundle, tmp_path, monkeypatch, change):
    mod = bundle.mod
    weights = tmp_path / "cache"
    weights.mkdir()
    entries = {f"model-{i:05d}-of-00004.safetensors": {"size": 1} for i in range(1, 5)}
    for name in entries:
        (weights / name).write_bytes(b"x")
    first = weights / next(iter(entries))
    value = copy.deepcopy(bundle.approval)
    value["paths"]["weight_dir"] = str(weights)
    output = tmp_path / "unused-output"
    value["paths"]["run_dir"] = str(output)
    if change == "missing":
        first.unlink()
    elif change == "extra":
        (weights / "unapproved").write_bytes(b"x")
    elif change == "partial":
        first.write_bytes(b"xx")
    elif change == "symlink":
        first.unlink()
        first.symlink_to(weights / list(entries)[1])
    elif change == "used_output":
        output.mkdir()

    def runtime(lock):
        if change == "runtime":
            raise ValueError("Changed upstream runtime/source")

    def no_payload_reads(*args, **kwargs):
        raise AssertionError("Preclaim checks must not read shard payloads")

    monkeypatch.setattr(mod, "_read", no_payload_reads)
    with pytest.raises(ValueError):
        mod._prelaunch(types.SimpleNamespace(_runtime=runtime), {"weights": entries}, value)


def test_expired_soft_window_never_spawns_even_after_claim(bundle, tmp_path, monkeypatch):
    mod = bundle.mod
    monkeypatch.setattr(mod, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(mod, "CLAIM", str(tmp_path / "fixed-claim"))
    value = copy.deepcopy(bundle.approval)
    value["paths"]["run_dir"] = mod.RUNS + "/" + bundle.run_id
    raw = mod._json(value)
    args = types.SimpleNamespace(run_id=bundle.run_id, approval_sha256=mod._sha(raw), manifest_sha256=bundle.manifest_pin)
    monkeypatch.setattr(mod, "_context", lambda *a, **k: (bundle.code, (bundle.code / "SHA256SUMS").read_bytes(), raw, value))
    monkeypatch.setattr(mod, "_native", lambda *a: (object(), bundle.lock, bundle.lock_raw))
    monkeypatch.setattr(mod, "_prelaunch", lambda *a: None)
    monkeypatch.setattr(mod, "_gpu_lock", lambda *a: nullcontext(0))
    monkeypatch.setattr(mod, "_gpu", lambda *a, **k: {"temperature_c": 25})
    times = iter([bundle.now, bundle.now + 400])
    monkeypatch.setattr(mod.time, "time", lambda: next(times, bundle.now + 400))

    def no_spawn(*args, **kwargs):
        raise AssertionError("Expired worker must not be spawned")

    monkeypatch.setattr(mod.subprocess, "Popen", no_spawn)
    with pytest.raises(ValueError, match="elapsed before spawn"):
        mod.launch(args)
    assert Path(mod.CLAIM).is_file()
    assert not (Path(value["paths"]["run_dir"]) / "return.json").exists()


@pytest.mark.parametrize("slow_preflight", [False, True])
def test_one_second_short_denies_before_claim_including_after_slow_preflight(bundle, tmp_path, monkeypatch, slow_preflight):
    mod = bundle.mod
    claim = tmp_path / "fixed-claim"
    monkeypatch.setattr(mod, "CLAIM", str(claim))
    value = copy.deepcopy(bundle.approval)
    value["expires_utc"] = mod._utc(bundle.now + 420)
    for key in ("kill_utc", "provider_deadline_utc"):
        value["limits"][key] = mod._utc(bundle.now + 420)
    raw = mod._json(value)
    args = types.SimpleNamespace(run_id=bundle.run_id, approval_sha256=mod._sha(raw), manifest_sha256=bundle.manifest_pin)
    current = {"time": bundle.now if slow_preflight else bundle.now + 1}

    def preflight(*args):
        if slow_preflight:
            current["time"] += 1

    monkeypatch.setattr(mod, "_context", lambda *a, **k: (bundle.code, (bundle.code / "SHA256SUMS").read_bytes(), raw, value))
    monkeypatch.setattr(mod, "_native", lambda *a: (object(), bundle.lock, bundle.lock_raw))
    monkeypatch.setattr(mod, "_prelaunch", preflight)
    monkeypatch.setattr(mod, "_gpu_lock", lambda *a: nullcontext(0))
    monkeypatch.setattr(mod, "_gpu", lambda *a, **k: {"temperature_c": 25})
    monkeypatch.setattr(mod.time, "time", lambda: current["time"])
    with pytest.raises(ValueError, match="Full 300-second"):
        mod.launch(args)
    assert not claim.exists()


def test_worker_and_verifier_keep_original_launch_deadline_without_extension(bundle):
    mod = bundle.mod
    launch = mod._loads((bundle.root / "launch.json").read_bytes())
    assert mod._launch_deadline(launch, bundle.approval) == (bundle.now + 10, bundle.now + 310)
    launch["worker_wall_seconds"] = 299
    launch["hard_deadline_utc"] = mod._utc(bundle.now + 309)
    with pytest.raises(ValueError, match="fixed 300-second"):
        mod._launch_deadline(launch, bundle.approval)
