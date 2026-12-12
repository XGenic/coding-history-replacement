"""Offline consumer boundaries for authenticated independent B source blocks."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from exp02 import chat
from exp02.common import create_json, hashed_seed, sha256_file
from exp02.problems import PublicProblem


V4 = Path(__file__).resolve().parents[1]
DIGEST = "d" * 64


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_checkpoint_b", V4 / "checkpoint_b.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    root = tmp_path / "runs" / runner.RUN_ID
    monkeypatch.setattr(runner, "DEFAULT_ROOT", root)
    public = [PublicProblem(
        id=f"problem-{i}", title=f"Problem {i}", statement="Return the argument.",
        starter_code="class Solution:\n    def solve(self, value):\n        pass\n",
        func_name="solve", visible_tests=({"input": "1", "output": "1"},),
    ) for i in range(11)]
    plan = {"run_id": runner.RUN_ID, "dataset_sha256": "a" * 64, "protocol_sha256": "b" * 64,
            "source_indices": runner.SOURCE_INDICES, "eligible_problem_ids": [p.id for p in public]}
    loads, renders, calls, hardware = [], [], [], []

    def load_plan(digest):
        loads.append(digest)
        if digest != DIGEST:
            raise ValueError("Controller stage digest mismatch")
        return plan, public

    monkeypatch.setattr(runner.b_plan, "load_plan", load_plan)

    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return 99999

        def decode(self, ids, **kwargs):
            return bytes(token - 1 for token in ids).decode()

    def render(model, messages, *, add_generation_prompt):
        renders.append((model, messages))
        return model + json.dumps(messages, sort_keys=True) + "assistant:"

    monkeypatch.setattr(chat, "render", render)
    monkeypatch.setattr(chat, "encode", lambda model, text: [b + 1 for b in text.encode()])
    monkeypatch.setattr(chat, "load_tokenizer", lambda model: Tokenizer())
    monkeypatch.setattr(runner.checkpoint_x, "_hardware", lambda: hardware.append(True))
    monkeypatch.setattr(runner.llm_server, "server_build_info", lambda: {"commit": runner.checkpoint_x.LLAMA_COMMIT})
    monkeypatch.setattr(runner.build_loop, "_gguf_provenance", lambda model: (runner.hard.GGUF_SHA256[model], {}))
    real_sha = runner.sha256_file
    def model_sha(path):
        for model in runner.SOURCES:
            if path == chat.MODELS[model].gguf_path:
                return runner.hard.GGUF_SHA256[model]
        return real_sha(path)

    monkeypatch.setattr(runner, "sha256_file", model_sha)

    def metadata(model):
        n = runner.SLOTS[model]
        return {"props": {
            "build_info": "b1-620d222", "model_path": str(chat.MODELS[model].gguf_path),
            "model_alias": f"{chat.MODELS[model].gguf_path.name}|NVIDIA A100 80GB PCIe|driver 570.195.03",
            "model_ftype": "Q8_0", "total_slots": n,
            "default_generation_settings": {"n_ctx": 16384},
        }, "n_parallel": n, "ctx_per_slot": 16384,
            "slots": [{"id": i, "n_ctx": 16384} for i in range(n)]}

    live = {"model": "qwen", "mutate": lambda value: value}
    monkeypatch.setattr(runner.llm_server, "remote_server_props", lambda url: live["mutate"](metadata(live["model"])))
    hook = {"call": None}

    class Server:
        def __init__(self, model, **kwargs):
            assert kwargs["server_url"] == "http://127.0.0.1:8080"
            self.model = model

        def close(self):
            pass

        def complete(self, prompt_ids, *, seed, max_tokens):
            calls.append((self.model, seed))
            # A real consumer request cannot occur before a durable source
            # snapshot and a complete start record containing this exact seed.
            assert (root / f"server_props-{self.model}.json").is_file()
            with (root / f"attempts-{self.model}.jsonl").open() as log:
                matching = [json.loads(line) for line in log if f'"seed": {seed},' in line]
            assert any(e["event"] == "started" and e["record"]["seed"] == seed for e in matching)
            if hook["call"] is not None:
                hook["call"](self.model, seed)
            text = "No code supplied." if seed % 2 else "```python\nclass Solution:\n    def solve(self, x):\n        return x\n```"
            if seed % 3 == 0:
                text = "```python\nclass Solution:\n    def solve(self,:\n        return x\n```"
            return SimpleNamespace(text=text, token_ids=[b + 1 for b in text.encode()] + [99999],
                                   n_prompt_tokens=len(prompt_ids), stop_reason="eos",
                                   sampler=runner.hard._sampling(seed, prompt_ids))

    monkeypatch.setattr(runner.llm_server, "LlamaServer", Server)

    def seed_rows(count=1, *, model="qwen", model_path=None):
        public_, binding, rendered = runner._environment(DIGEST)
        root.mkdir(parents=True, exist_ok=True)
        snapshot = {"schema_version": 1, "binding": binding, "model": model,
                    "gguf_sha256": runner.hard.GGUF_SHA256[model], "server_url": runner.SERVER_URL,
                    **metadata(model)}
        if model_path is not None:
            snapshot["props"]["model_path"] = model_path
        create_json(root / f"server_props-{model}.json", snapshot)
        snap_hash = sha256_file(root / f"server_props-{model}.json")
        rows, events = [], []
        for problem in public_:
            for index in runner.SOURCE_INDICES[model]:
                if len(rows) == count:
                    break
                request = runner._request(model, problem.id, index, binding, rendered, snap_hash)
                text = "No code supplied."
                completion = SimpleNamespace(text=text, token_ids=[b + 1 for b in text.encode()],
                                             n_prompt_tokens=len(rendered[model, problem.id][1]),
                                             stop_reason="eos", sampler=request["sampler"])
                row = runner._completed(request, completion)
                rows.append(row)
                events.extend([{"event": "started", "record": request}, {"event": "completed", "record": row}])
        save(events, model=model)
        (root / f"bpool-{model}.jsonl").write_text("".join(runner._json(row) + "\n" for row in rows))
        return rows, events

    def save(events, *, model="qwen"):
        (root / f"attempts-{model}.jsonl").write_text("".join(runner._json(event) + "\n" for event in events))

    return SimpleNamespace(runner=runner, root=root, public=public, plan=plan, loads=loads,
                           renders=renders, calls=calls, hardware=hardware, live=live, hook=hook,
                           seed_rows=seed_rows, save=save)


def forbidden(*args, **kwargs):
    pytest.fail("Offline action contacted a paid/server/runtime boundary")


def test_offline_check_is_read_only_and_renders_both_real_sources(checkpoint, monkeypatch):
    p = checkpoint
    monkeypatch.setattr(p.runner.checkpoint_x, "_hardware", forbidden)
    monkeypatch.setattr(p.runner.llm_server, "remote_server_props", forbidden)
    result = p.runner.check(expected_stage_sha256=DIGEST)
    assert result["sources"] == {
        m: {"expected": 165, "completed": 0, "pending": 165, "export_ready": False}
        for m in ("qwen", "ministral")
    }
    assert not p.root.exists()
    assert [m for m, _ in p.renders] == ["qwen"] * 11 + ["ministral"] * 11
    assert all(len(messages) == 1 and messages[0]["role"] == "user" for _, messages in p.renders)
    assert p.loads == [DIGEST]
    p.seed_rows()
    before = {f.name: f.read_bytes() for f in p.root.iterdir()}
    assert p.runner.check(expected_stage_sha256=DIGEST)["sources"]["qwen"]["completed"] == 1
    with pytest.raises(ValueError, match="Complete B coverage"):
        p.runner.verify_complete(expected_stage_sha256=DIGEST)
    assert {f.name: f.read_bytes() for f in p.root.iterdir()} == before


@pytest.mark.parametrize("digest", [None, "", "0" * 64, "A" * 64])
def test_authentication_precedes_tokenizers_and_output_creation(checkpoint, monkeypatch, digest):
    monkeypatch.setattr(chat, "render", forbidden)
    with pytest.raises(ValueError):
        checkpoint.runner.generate("qwen", expected_stage_sha256=digest)
    assert not checkpoint.root.exists()
    assert checkpoint.calls == []


@pytest.mark.parametrize("source", ["qwen", "ministral"])
def test_offline_check_rejects_either_source_prompt_that_cannot_fit(checkpoint, monkeypatch, source):
    original = chat.encode
    monkeypatch.setattr(chat, "encode", lambda model, text: [1] * 12289 if model == source else original(model, text))
    with pytest.raises(ValueError, match=f"does not fit {source}"):
        checkpoint.runner.check(expected_stage_sha256=DIGEST)
    assert not checkpoint.root.exists()


def test_both_blocks_complete_parse_failures_are_final_and_cache_never_contacts(checkpoint, monkeypatch):
    p = checkpoint
    with pytest.raises(ValueError, match="Complete Qwen"):
        p.runner.generate("ministral", expected_stage_sha256=DIGEST)
    qwen = p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    p.live["model"] = "ministral"
    ministral = p.runner.generate("ministral", expected_stage_sha256=DIGEST)
    assert qwen["n_generated"] == ministral["n_generated"] == 165
    rows = p.runner._rows(p.root / "bpool-qwen.jsonl") + p.runner._rows(p.root / "bpool-ministral.jsonl")
    assert len(rows) == 330 and any(row["code"] is None for row in rows) and any(row["code"] is not None for row in rows)
    invalid = [row for row in rows if "def solve(self,:" in row["raw_text"]]
    no_code = [row for row in rows if row["raw_text"] == "No code supplied."]
    assert invalid and no_code
    assert all(row["code"] is None and row["parse_error"] is not None for row in invalid + no_code)
    assert all(row["extracted_code"] is not None and row["parse_error"] is None
               for row in rows if row["code"] is not None)
    assert {(r["source_model"], r["problem_id"], r["sample_index"]) for r in rows} == {
        (model, problem.id, index) for model in p.runner.SOURCES for problem in p.public
        for index in p.runner.SOURCE_INDICES[model]
    }
    assert all(r["seed"] == hashed_seed("bpool-feasibility-v4", r["source_model"], r["problem_id"], r["sample_index"]) for r in rows)
    before = {f.name: f.read_bytes() for f in p.root.iterdir()}
    monkeypatch.setattr(p.runner, "_attach", forbidden)
    monkeypatch.setattr(p.runner.llm_server, "remote_server_props", forbidden)
    complete = p.runner.verify_complete(expected_stage_sha256=DIGEST)
    assert len(complete["sha256"]) == 6 and all(v["completed"] == 165 for v in complete["sources"].values())
    assert {f.name: f.read_bytes() for f in p.root.iterdir()} == before
    assert p.runner.generate("qwen", expected_stage_sha256=DIGEST)["n_generated"] == 0
    assert p.runner.generate("ministral", expected_stage_sha256=DIGEST)["n_cached"] == 165
    assert len(p.calls) == 330


def test_ordinary_between_requests_restart_keeps_prior_cache(checkpoint):
    p = checkpoint
    previous, _ = p.seed_rows(3)
    result = p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    assert result["n_cached"] == 3 and result["n_generated"] == 162
    assert not {r["seed"] for r in previous} & {seed for _, seed in p.calls}
    assert p.runner._rows(p.root / "bpool-qwen.jsonl")[:3] == previous


def test_interleaved_failure_preserves_successes_and_never_retries_ambiguous_starts(checkpoint, monkeypatch):
    p = checkpoint
    failed = Event()
    fail_seed = hashed_seed("bpool-feasibility-v4", "qwen", p.public[0].id, 1)

    def hook(model, seed):
        if seed == fail_seed:
            failed.set()
            raise RuntimeError("synthetic transport failure")
        assert failed.wait(5)

    p.hook["call"] = hook
    with pytest.raises(RuntimeError, match="synthetic transport"):
        p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    exports = p.runner._rows(p.root / "bpool-qwen.jsonl")
    assert len(exports) >= 1 and fail_seed not in {row["seed"] for row in exports}
    assert all(row["parse_error"] is not None or row["code"] is not None for row in exports)
    events = p.runner._rows(p.root / "attempts-qwen.jsonl")
    assert sum(e["event"] == "started" for e in events) == len(exports) + 1
    before = {f.name: f.read_bytes() for f in p.root.iterdir()}
    monkeypatch.setattr(p.runner, "_attach", forbidden)
    for action in (p.runner.check, p.runner.verify_complete):
        with pytest.raises(ValueError, match="Ambiguous dispatched"):
            action(expected_stage_sha256=DIGEST)
    with pytest.raises(ValueError, match="Ambiguous dispatched"):
        p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    assert {f.name: f.read_bytes() for f in p.root.iterdir()} == before


@pytest.mark.parametrize("mutation", [
    lambda row: row.update(source_model="ministral"),
    lambda row: row.update(sample_index=15),
    lambda row: row.update(schema_version=2),
    lambda row: row.update(schema_version=True),
    lambda row: row["binding"].update(stage_sha256="e" * 64),
    lambda row: row.update(prompt_sha256="f" * 64),
    lambda row: row["sampler"].update(temperature=0.8),
    lambda row: row.update(seed=123),
    lambda row: row.update(code="def solve(x):\n    return 2\n"),
    lambda row: row.update(truncated=True),
    lambda row: row.update(stop_reason="unknown"),
    lambda row: row.update(generated_token_ids=[1]),
    lambda row: row.update(n_prompt_tokens=1),
])
def test_tampered_completed_records_fail_closed_before_attachment(checkpoint, monkeypatch, mutation):
    p = checkpoint
    _, events = p.seed_rows()
    mutation(events[1]["record"])
    p.save(events)
    monkeypatch.setattr(p.runner, "_attach", forbidden)
    with pytest.raises(ValueError):
        p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    assert p.calls == []


@pytest.mark.parametrize("mutation", [
    lambda snapshot: snapshot.update(n_parallel=4),
    lambda snapshot: snapshot["props"].update(total_slots=4),
    lambda snapshot: snapshot["props"].update(model_alias="wrong GPU"),
    lambda snapshot: snapshot["props"].update(model_ftype="Q4_K"),
    lambda snapshot: snapshot["props"].update(model_path="/wrong/path/qwen3.5-9b-q8_0.gguf"),
    lambda snapshot: snapshot["props"].update(build_info="b1-deadbee"),
    lambda snapshot: snapshot["slots"].pop(),
    lambda snapshot: snapshot["slots"][1].update(id=0),
    lambda snapshot: snapshot.update(schema_version=2),
    lambda snapshot: snapshot.update(schema_version=True),
    lambda snapshot: snapshot.update(props=None),
    lambda snapshot: snapshot["props"].update(default_generation_settings=None),
])
def test_saved_source_snapshot_properties_are_independently_validated(checkpoint, mutation):
    p = checkpoint
    p.seed_rows()
    path = p.root / "server_props-qwen.json"
    value = json.loads(path.read_text())
    mutation(value)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        p.runner.check(expected_stage_sha256=DIGEST)
    assert p.calls == []


def test_wrong_live_model_stops_before_any_request(checkpoint):
    p = checkpoint
    p.live["model"] = "ministral"
    with pytest.raises(ValueError, match="Wrong pinned qwen"):
        p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    assert p.calls == []
    assert not (p.root / "attempts-qwen.jsonl").exists()


@pytest.mark.parametrize("damage", ["duplicate-start", "duplicate-completion", "no-start", "torn", "nonfinite", "duplicate-json-key", "out-of-order"])
def test_invalid_ledgers_are_not_repaired_or_retried(checkpoint, damage):
    p = checkpoint
    _, events = p.seed_rows()
    path = p.root / "attempts-qwen.jsonl"
    if damage == "duplicate-start":
        p.save([events[0], events[0], events[1]])
    elif damage == "duplicate-completion":
        p.save(events + [events[1]])
    elif damage == "no-start":
        p.save([events[1]])
    elif damage == "out-of-order":
        events[0]["record"]["sample_index"] = 1
        p.save(events)
    elif damage == "torn":
        path.write_text(path.read_text().rstrip("\n"))
    elif damage == "nonfinite":
        path.write_text('{"event":NaN,"record":{}}\n')
    else:
        path.write_text('{"event":"started","event":"completed","record":{}}\n')
    before = path.read_bytes()
    with pytest.raises(ValueError):
        p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    assert path.read_bytes() == before and p.calls == []


def test_simultaneous_generators_cannot_start_same_key(checkpoint):
    p = checkpoint
    entered, release = Event(), Event()

    def hook(model, seed):
        entered.set()
        assert release.wait(5)

    p.hook["call"] = hook
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(p.runner.generate, "qwen", expected_stage_sha256=DIGEST)
        assert entered.wait(5)
        try:
            with pytest.raises(ValueError, match="writer lock|Ambiguous dispatched"):
                p.runner.generate("qwen", expected_stage_sha256=DIGEST)
        finally:
            release.set()
        assert future.result()["n_generated"] == 165
    assert len(p.calls) == len(set(p.calls)) == 165


def test_copied_host_snapshot_replays_offline_after_controller_relocation(checkpoint, monkeypatch):
    p = checkpoint
    host_path = "/mnt/ikea-work/ikea-effect/experiment-02-construction-history/models/" + chat.MODELS["qwen"].gguf_path.name
    p.seed_rows(model_path=host_path)
    monkeypatch.setattr(p.runner, "_attach", forbidden)
    monkeypatch.setattr(p.runner.checkpoint_x, "_hardware", forbidden)
    monkeypatch.setattr(p.runner.llm_server, "remote_server_props", forbidden)
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    source = p.runner.check(expected_stage_sha256=DIGEST)["sources"]["qwen"]
    assert source["completed"] == 1 and source["export_ready"] is True
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


def test_live_same_basename_in_wrong_directory_is_not_attached(checkpoint):
    p = checkpoint

    def wrong_path(metadata):
        metadata["props"]["model_path"] = "/wrong/directory/" + chat.MODELS["qwen"].gguf_path.name
        return metadata

    p.live["mutate"] = wrong_path
    with pytest.raises(ValueError, match="Wrong pinned qwen"):
        p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    assert p.calls == []
    assert not (p.root / "attempts-qwen.jsonl").exists()


@pytest.mark.parametrize("damage", ["missing", "stale"])
def test_completed_source_recovers_exports_without_server_or_rewriting_correct_sibling(checkpoint, monkeypatch, damage):
    p = checkpoint
    p.seed_rows(165)
    p.seed_rows(165, model="ministral")
    qwen_path = p.root / "bpool-qwen.jsonl"
    ministral_path = p.root / "bpool-ministral.jsonl"
    stable = ministral_path.stat()
    stable_bytes = ministral_path.read_bytes()
    if damage == "missing":
        qwen_path.unlink()
    else:
        qwen_path.write_text(qwen_path.read_text().splitlines()[0] + "\n")
    monkeypatch.setattr(p.runner, "_attach", forbidden)
    monkeypatch.setattr(p.runner.checkpoint_x, "_hardware", forbidden)
    monkeypatch.setattr(p.runner.llm_server, "remote_server_props", forbidden)
    qwen = p.runner.check(expected_stage_sha256=DIGEST)["sources"]["qwen"]
    assert qwen == {"expected": 165, "completed": 165, "pending": 0, "export_ready": False}
    with pytest.raises(ValueError, match="exports are missing/stale"):
        p.runner.verify_complete(expected_stage_sha256=DIGEST)
    recovered = p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    assert recovered["n_cached"] == 165 and recovered["n_generated"] == 0
    assert recovered["sources"]["qwen"]["export_ready"] is True
    assert p.runner.check(expected_stage_sha256=DIGEST)["sources"]["qwen"]["export_ready"] is True
    assert p.runner.verify_complete(expected_stage_sha256=DIGEST)["sources"]["qwen"]["pending"] == 0
    assert ministral_path.read_bytes() == stable_bytes
    assert (ministral_path.stat().st_ino, ministral_path.stat().st_mtime_ns) == (stable.st_ino, stable.st_mtime_ns)
    assert p.calls == [] and p.hardware == []


def test_abandoned_export_scratch_is_read_only_ignored_and_cached_generation_cleans_it(checkpoint, monkeypatch):
    p = checkpoint
    p.seed_rows(165)
    export = p.root / "bpool-qwen.jsonl"
    stable = export.stat()
    temporary = p.root / ".bpool-qwen.jsonl.abcd1234.tmp"
    temporary.write_text('{"unfinished":')
    monkeypatch.setattr(p.runner, "_attach", forbidden)
    source = p.runner.check(expected_stage_sha256=DIGEST)["sources"]["qwen"]
    assert source["completed"] == 165 and source["export_ready"] is True
    assert temporary.read_text() == '{"unfinished":'
    p.runner.generate("qwen", expected_stage_sha256=DIGEST)
    assert not temporary.exists()
    assert (export.stat().st_ino, export.stat().st_mtime_ns) == (stable.st_ino, stable.st_mtime_ns)
    assert p.calls == []


@pytest.mark.parametrize("kind", ["symlink", "directory", "unknown-name"])
def test_scratch_exception_does_not_allow_foreign_files_or_nonregular_artifacts(checkpoint, tmp_path, kind):
    p = checkpoint
    p.seed_rows()
    temporary = p.root / ".bpool-qwen.jsonl.abcd1234.tmp"
    if kind == "symlink":
        target = tmp_path / "outside"
        target.write_text("unrelated")
        temporary.symlink_to(target)
    elif kind == "directory":
        temporary.mkdir()
    else:
        (p.root / ".bpool-qwen.jsonl.unknown.tmp").write_text("unrelated")
    with pytest.raises(ValueError, match="Unexpected non-public"):
        p.runner.check(expected_stage_sha256=DIGEST)
    assert p.calls == []
