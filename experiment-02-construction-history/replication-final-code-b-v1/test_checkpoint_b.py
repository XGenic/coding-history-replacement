"""Synthetic consumer-visible boundaries; never use study rows, weights or servers."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from threading import Event, Lock
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DIGEST = "d" * 64
SPEC = importlib.util.spec_from_file_location("replication_b_checkpoint_test", HERE / "checkpoint_b.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def forbidden(*args, **kwargs):
    pytest.fail("Offline action crossed a paid, server, weights or tokenizer boundary")


@pytest.fixture(scope="module")
def native():
    paths = list((BASE / "src/exp02").glob("*.py")) + [
        BASE / "feasibility-v4/checkpoint_b.py", BASE / "feasibility-v4/checkpoint_x.py"]
    pins = {p.relative_to(BASE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return runner._runtime(BASE, {"external_dependencies_sha256": pins})


@pytest.fixture
def checkpoint(tmp_path, monkeypatch, native):
    root = tmp_path / "run"
    public = [{"id": f"synthetic-{i}", "title": f"Synthetic {i}", "statement": "Return the argument.",
               "starter_code": "class Solution:\n    def solve(self, value):\n        pass\n",
               "func_name": "solve", "visible_tests": [{"input": "1", "output": "1"}]}
              for i in range(35)]
    plan = {"run_id": runner.RUN_ID, "problem_ids": [row["id"] for row in public],
            "dataset_sha256": "a" * 64, "protocol_sha256": "b" * 64, "grade_result_sha256": "c" * 64}
    loads, renders, calls = [], [], []

    def authenticate(digest):
        loads.append(digest)
        runner._digest(digest)
        if digest != DIGEST:
            raise ValueError("Controller stage digest mismatch")
        return plan, public

    monkeypatch.setattr(runner, "_authenticate", authenticate)
    monkeypatch.setattr(runner, "_runtime", lambda root, plan: native)
    monkeypatch.setattr(runner, "DEFAULT_ROOT", root)

    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return 99999

        def decode(self, ids, **kwargs):
            return bytes(token - 1 for token in ids).decode()

    def render(model, messages, *, add_generation_prompt):
        renders.append((model, messages, add_generation_prompt))
        return model + json.dumps(messages, sort_keys=True) + "assistant:"

    monkeypatch.setattr(native.chat, "render", render)
    monkeypatch.setattr(native.chat, "encode", lambda model, text: [b + 1 for b in text.encode()])
    monkeypatch.setattr(native.chat, "load_tokenizer", lambda model: Tokenizer())
    monkeypatch.setattr(native.checkpoint_x, "_hardware", lambda: runner.GPU)
    monkeypatch.setattr(native.llm_server, "server_build_info", lambda: {"commit": runner.LLAMA_COMMIT})
    monkeypatch.setattr(native.build_loop, "_gguf_provenance", lambda model: (native.hard.GGUF_SHA256[model], {}))
    actual_sha = native.sha256_file

    def model_sha(path):
        for model in runner.SOURCES:
            if path == native.chat.MODELS[model].gguf_path:
                return native.hard.GGUF_SHA256[model]
        return actual_sha(path)

    monkeypatch.setattr(native, "sha256_file", model_sha)

    def metadata(model):
        slots = runner.SLOTS[model]
        return {"props": {"build_info": "b1-620d222", "model_path": str(native.chat.MODELS[model].gguf_path),
                          "model_alias": f"{native.chat.MODELS[model].gguf_path.name}|NVIDIA A100 80GB PCIe|driver 570.195.03",
                          "model_ftype": "Q8_0", "total_slots": slots,
                          "default_generation_settings": {"n_ctx": 16384}},
                "n_parallel": slots, "ctx_per_slot": 16384,
                "slots": [{"id": i, "n_ctx": 16384} for i in range(slots)]}

    live = {"model": "qwen", "mutate": lambda value: value, "hook": None}
    monkeypatch.setattr(native.llm_server, "remote_server_props", lambda url: live["mutate"](metadata(live["model"])))

    def completion(model, tokens, seed, *, parse_failure=False):
        text = "No code supplied." if parse_failure or seed % 2 else "```python\nclass Solution:\n    def solve(self, x):\n        return x\n```"
        return SimpleNamespace(text=text, token_ids=[b + 1 for b in text.encode()] + [99999],
                               n_prompt_tokens=len(tokens), stop_reason="eos", sampler=native.hard._sampling(seed, tokens))

    reservation_lock = Lock()
    reservation_offsets, reservations = {}, set()

    class Server:
        def __init__(self, model, **kwargs):
            assert kwargs == {"n_parallel": runner.SLOTS[model], "ctx_per_slot": 16384,
                              "server_url": "http://127.0.0.1:8080"}
            self.model = model

        def close(self):
            pass

        def complete(self, tokens, *, seed, max_tokens):
            calls.append((self.model, seed))
            assert max_tokens == 4096
            assert (root / f"source_started-{self.model}.json").is_file()
            assert (root / f"server_props-{self.model}.json").is_file()
            # Read each newly appended event once, never reparse the growing
            # completed ledger on every fake request. Ignore an in-progress
            # sibling line; this request's own start must already be durable.
            with reservation_lock, (root / f"attempts-{self.model}.jsonl").open() as handle:
                handle.seek(reservation_offsets.get(self.model, 0))
                while True:
                    position = handle.tell()
                    line = handle.readline()
                    if not line.endswith("\n"):
                        reservation_offsets[self.model] = position
                        break
                    event = json.loads(line)
                    if event["event"] == "started":
                        reservations.add((self.model, event["record"]["seed"]))
                assert (self.model, seed) in reservations
            if live["hook"] is not None:
                live["hook"](self.model, seed)
            return completion(self.model, tokens, seed)

    monkeypatch.setattr(native.llm_server, "LlamaServer", Server)

    def save_events(events, model="qwen"):
        (root / f"attempts-{model}.jsonl").write_text("".join(native._json(row) + "\n" for row in events))

    def seed_block(model="qwen", count=525, certify=True, parse_failures=False):
        _, public_, binding, rendered = runner._environment(DIGEST)
        root.mkdir(exist_ok=True)
        previous = actual_sha(root / "receipt-qwen.json") if model == "ministral" else None
        (root / f"source_started-{model}.json").write_text(native._json(runner._witness(binding, model, previous)) + "\n")
        snapshot = {"schema_version": 1, "binding": binding, "model": model,
                    "gguf_sha256": native.hard.GGUF_SHA256[model], "server_url": runner.SERVER_URL,
                    **metadata(model)}
        (root / f"server_props-{model}.json").write_text(native._json(snapshot) + "\n")
        snap_hash = actual_sha(root / f"server_props-{model}.json")
        rows, events = [], []
        order = [(p.id, index) for p in public_ for index in runner.SOURCE_INDICES[model]]
        for pid, index in order[:count]:
            request = runner._request(native, model, pid, index, binding, rendered, snap_hash)
            row = native._completed(request, completion(model, rendered[model, pid][1], request["seed"], parse_failure=parse_failures))
            rows.append(row)
            events.extend([{"event": "started", "record": request}, {"event": "completed", "record": row}])
        save_events(events, model)
        (root / f"bpool-{model}.jsonl").write_text("".join(native._json(row) + "\n" for row in rows))
        if certify:
            source = {"started": {r["key"]: r for r in rows}, "completed": {r["key"]: r for r in rows}}
            (root / f"receipt-{model}.json").write_text(native._json(runner._receipt(native, root, binding, model, source)) + "\n")
        return rows, events

    return SimpleNamespace(r=runner, n=native, root=root, public=public, plan=plan, loads=loads,
                           renders=renders, calls=calls, live=live, seed_block=seed_block, save_events=save_events)


def test_check_renders_all_70_fresh_public_prompts_without_writes_or_paid_calls(checkpoint, monkeypatch):
    p = checkpoint
    monkeypatch.setattr(p.n.checkpoint_x, "_hardware", forbidden)
    monkeypatch.setattr(p.n.llm_server, "remote_server_props", forbidden)
    monkeypatch.setattr(p.n.llm_server, "LlamaServer", forbidden)
    monkeypatch.setattr(p.r, "_output_root", forbidden)
    result = p.r.check(expected_stage_sha256=DIGEST)
    assert result["n_public_prompts"] == 70
    assert [model for model, _, _ in p.renders] == ["qwen"] * 35 + ["ministral"] * 35
    assert all(cue and len(messages) == 1 and messages[0]["role"] == "user" for _, messages, cue in p.renders)
    assert not p.root.exists()
    assert result["sources"]["qwen"]["expected"] == 525
    assert not result["paid_preflight_performed"]


@pytest.mark.parametrize("digest", [None, "", "0" * 64, "A" * 64])
def test_wrong_external_pin_precedes_render_and_output_creation(checkpoint, monkeypatch, digest):
    monkeypatch.setattr(checkpoint.n.chat, "render", forbidden)
    with pytest.raises(ValueError):
        checkpoint.r.generate("qwen", expected_stage_sha256=digest)
    assert not checkpoint.root.exists()


@pytest.mark.parametrize("model", ["qwen", "ministral"])
def test_either_source_prompt_overflow_is_offline_stop(checkpoint, monkeypatch, model):
    encode = checkpoint.n.chat.encode
    monkeypatch.setattr(checkpoint.n.chat, "encode", lambda source, text: [1] * 12289 if source == model else encode(source, text))
    with pytest.raises(ValueError, match=f"does not fit {model}"):
        checkpoint.r.check(expected_stage_sha256=DIGEST)
    assert not checkpoint.root.exists()


def test_out_of_order_source_does_not_create_output(checkpoint):
    with pytest.raises(ValueError, match="Qwen"):
        checkpoint.r.generate("ministral", expected_stage_sha256=DIGEST)
    assert not checkpoint.root.exists()
    assert checkpoint.calls == []


def test_exact_blocks_parse_failures_consume_and_restarts_never_contact(checkpoint, monkeypatch):
    p = checkpoint
    assert p.r.generate("qwen", expected_stage_sha256=DIGEST)["n_generated"] == 525
    assert p.r.verify_block("qwen", expected_stage_sha256=DIGEST)["n_starts"] == 525
    p.live["model"] = "ministral"
    assert p.r.generate("ministral", expected_stage_sha256=DIGEST)["n_generated"] == 525
    rows = p.n._rows(p.root / "bpool-qwen.jsonl") + p.n._rows(p.root / "bpool-ministral.jsonl")
    assert len(rows) == 1050 and any(row["code"] is None for row in rows) and any(row["code"] is not None for row in rows)
    assert all(row["parse_error"] is not None for row in rows if row["code"] is None)
    assert {(row["source_model"], row["problem_id"], row["sample_index"]) for row in rows} == {
        (model, problem["id"], index) for model in p.r.SOURCES for problem in p.public for index in p.r.SOURCE_INDICES[model]}
    assert all(row["seed"] == p.n.hashed_seed("bpool-replication-final-code-v1", row["source_model"], row["problem_id"], row["sample_index"]) for row in rows)
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    monkeypatch.setattr(p.n, "_attach", forbidden)
    assert p.r.verify_complete(expected_stage_sha256=DIGEST)["n_completed"] == 1050
    for model in p.r.SOURCES:
        with pytest.raises(ValueError, match="already started"):
            p.r.generate(model, expected_stage_sha256=DIGEST)
    assert len(p.calls) == 1050
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


def test_parse_failure_does_not_license_partial_source_resumption(checkpoint, monkeypatch):
    p = checkpoint
    rows, _ = p.seed_block(count=3, certify=False, parse_failures=True)
    assert any(row["parse_error"] is not None for row in rows)
    monkeypatch.setattr(p.n, "_attach", forbidden)
    with pytest.raises(ValueError, match="already started"):
        p.r.generate("qwen", expected_stage_sha256=DIGEST)
    with pytest.raises(ValueError, match="525"):
        p.r.verify_block("qwen", expected_stage_sha256=DIGEST)


def test_uncertain_transport_start_is_consumed_and_never_retried(checkpoint, monkeypatch):
    p = checkpoint
    fail_seed = p.n.hashed_seed(p.r.SEED_NAMESPACE, "qwen", p.public[0]["id"], 0)
    failed = Event()

    def hook(model, seed):
        if seed == fail_seed:
            failed.set()
            raise RuntimeError("synthetic uncertain transport")
        assert failed.wait(5)

    p.live["hook"] = hook
    with pytest.raises(RuntimeError, match="uncertain transport"):
        p.r.generate("qwen", expected_stage_sha256=DIGEST)
    events = p.n._rows(p.root / "attempts-qwen.jsonl")
    assert sum(event["event"] == "started" for event in events) == 8
    assert sum(event["event"] == "completed" for event in events) == 7
    assert not (p.root / "receipt-qwen.json").exists()
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    monkeypatch.setattr(p.n, "_attach", forbidden)
    with pytest.raises(ValueError, match="Ambiguous"):
        p.r.generate("qwen", expected_stage_sha256=DIGEST)
    with pytest.raises(ValueError, match="Ambiguous"):
        p.r.verify_block("qwen", expected_stage_sha256=DIGEST)
    assert len(p.calls) == 8
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


def test_failed_attach_also_consumes_source_witness(checkpoint, monkeypatch):
    def attach(*args):
        raise RuntimeError("synthetic attach failure")

    monkeypatch.setattr(checkpoint.n, "_attach", attach)
    with pytest.raises(RuntimeError, match="attach failure"):
        checkpoint.r.generate("qwen", expected_stage_sha256=DIGEST)
    assert (checkpoint.root / "source_started-qwen.json").is_file()
    with pytest.raises(ValueError, match="incomplete/uncertain"):
        checkpoint.r.generate("qwen", expected_stage_sha256=DIGEST)


@pytest.mark.parametrize("mutation", ["seed", "partition", "order", "duplicate", "raw", "sampler", "tokens"])
def test_offline_verification_rejects_wrong_request_or_raw_completion(checkpoint, mutation):
    p = checkpoint
    _, events = p.seed_block()
    if mutation == "seed":
        events[0]["record"]["seed"] += 1
    elif mutation == "partition":
        events[0]["record"]["sample_index"] = 15
    elif mutation == "order":
        events[:4] = events[2:4] + events[:2]
    elif mutation == "duplicate":
        events.extend(events[:2])
    elif mutation == "raw":
        events[1]["record"]["raw_text"] += "tamper"
    elif mutation == "sampler":
        events[0]["record"]["sampler"]["temperature"] = 0.8
    else:
        events[1]["record"]["generated_token_ids"] = [True]
    p.save_events(events)
    with pytest.raises(ValueError):
        p.r.verify_block("qwen", expected_stage_sha256=DIGEST)
    assert p.calls == []


@pytest.mark.parametrize("mutation", ["missing_export", "extra_export", "missing_start", "missing_receipt", "extra_file", "torn_ledger"])
def test_offline_verification_rejects_missing_extra_or_torn_data(checkpoint, mutation):
    p = checkpoint
    rows, events = p.seed_block()
    if mutation == "missing_export":
        path = p.root / "bpool-qwen.jsonl"
        path.write_text("".join(p.n._json(row) + "\n" for row in rows[:-1]))
    elif mutation == "extra_export":
        with (p.root / "bpool-qwen.jsonl").open("a") as handle:
            handle.write(p.n._json(rows[-1]) + "\n")
    elif mutation == "missing_start":
        p.save_events(events[1:])
    elif mutation == "missing_receipt":
        (p.root / "receipt-qwen.json").unlink()
    elif mutation == "extra_file":
        (p.root / "private.json").write_text("{}\n")
    else:
        with (p.root / "attempts-qwen.jsonl").open("a") as handle:
            handle.write('{"event":')
    with pytest.raises(ValueError):
        p.r.verify_block("qwen", expected_stage_sha256=DIGEST)


def test_uncertified_qwen_and_split_source_artifacts_cannot_unlock_ministral(checkpoint):
    p = checkpoint
    p.seed_block(certify=False)
    with pytest.raises(ValueError, match="receipt"):
        p.r.generate("ministral", expected_stage_sha256=DIGEST)
    assert not (p.root / "source_started-ministral.json").exists()
    (p.root / "source_started-qwen.json").unlink()
    with pytest.raises(ValueError, match="Split/contaminated"):
        p.r.generate("qwen", expected_stage_sha256=DIGEST)
    assert p.calls == []


def test_flat_copied_public_output_verifies_without_host_ops_or_server(checkpoint, monkeypatch, tmp_path):
    p = checkpoint
    p.seed_block()
    p.seed_block("ministral")
    copied = tmp_path / "copied-flat-run"
    copied.mkdir()
    for name in p.r.PUBLIC_FILES:
        shutil.copyfile(p.root / name, copied / name)
    monkeypatch.setattr(p.n.checkpoint_x, "_hardware", forbidden)
    monkeypatch.setattr(p.n.llm_server, "remote_server_props", forbidden)
    monkeypatch.setattr(p.n.llm_server, "LlamaServer", forbidden)
    result = p.r.verify_complete(expected_stage_sha256=DIGEST, output_root=copied)
    assert result["n_completed"] == 1050 and set(result["sha256"]) == set(p.r.PUBLIC_FILES)
    assert not (copied / ".generation.lock").exists()


def test_concurrent_generation_lock_prevents_second_submit(checkpoint):
    p = checkpoint
    entered, release = Event(), Event()

    def hook(model, seed):
        entered.set()
        assert release.wait(10)

    p.live["hook"] = hook
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(p.r.generate, "qwen", expected_stage_sha256=DIGEST)
        assert entered.wait(10)
        try:
            with pytest.raises(ValueError, match="writer lock"):
                p.r.generate("qwen", expected_stage_sha256=DIGEST)
        finally:
            release.set()
        assert future.result()["n_generated"] == 525
    assert len(p.calls) == 525


def test_bootstrap_rejects_tampered_release_before_execution(tmp_path, monkeypatch):
    stage = tmp_path / "replication-final-code-b-v1"
    stage.mkdir()
    source = b'raise AssertionError("untrusted release executed")\n'
    (stage / "release.py").write_bytes(source)
    plan = {"files": {"replication-final-code-b-v1/release.py": {"sha256": "0" * 64}}}
    content = json.dumps(plan).encode()
    (stage / "plan.json").write_bytes(content)
    monkeypatch.setattr(runner, "_BASE", tmp_path)
    monkeypatch.setattr(runner, "_STAGE", stage)
    with pytest.raises(ValueError, match="bootstrap"):
        runner._authenticate(hashlib.sha256(content).hexdigest())


def test_generation_cannot_bypass_once_only_witness_with_a_fresh_root(checkpoint, tmp_path):
    alternate = tmp_path / "fresh-destination"
    with pytest.raises(ValueError, match="verification-only"):
        checkpoint.r.generate("qwen", expected_stage_sha256=DIGEST, output_root=alternate)
    assert not alternate.exists()
    assert not checkpoint.root.exists()
    assert checkpoint.calls == []


@pytest.mark.parametrize("field", ["slots", "context", "build", "alias", "quantization"])
def test_wrong_live_server_identity_stops_before_any_request(checkpoint, field):
    p = checkpoint

    def mutate(value):
        if field == "slots":
            value["slots"][0]["n_ctx"] = 8192
        elif field == "context":
            value["props"]["default_generation_settings"]["n_ctx"] = 8192
        elif field == "build":
            value["props"]["build_info"] = "b1-0000000"
        elif field == "alias":
            value["props"]["model_alias"] = "unapproved"
        else:
            value["props"]["model_ftype"] = "Q4_0"
        return value

    p.live["mutate"] = mutate
    with pytest.raises(ValueError):
        p.r.generate("qwen", expected_stage_sha256=DIGEST)
    assert p.calls == []
    assert (p.root / "source_started-qwen.json").exists()
    assert not (p.root / "receipt-qwen.json").exists()
