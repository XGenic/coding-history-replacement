from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from types import SimpleNamespace
from threading import Thread

import pytest

from exp02.chat import MODELS, encode, render
from exp02.llm_server import Completion, LlamaServer, SAMPLER
from exp02.thermal import ThermalGuard
import exp02.llm_server as llm_server


class FakeTokenizer:
    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 99, "<|endoftext|>": 100}[token]

    def decode(self, ids, **kwargs):
        assert ids == [42]
        assert kwargs == {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
        return "reply"


@pytest.fixture(autouse=True)
def default_vram_budget(monkeypatch):
    monkeypatch.delenv("EXP02_VRAM_GB", raising=False)


@pytest.mark.parametrize(("model", "vram_gb", "token_cap", "slots"), [
    ("qwen", None, 65536, 4),
    ("ministral", None, 32768, 2),
    ("qwen", "24", 150098, 8),
    ("ministral", "24", 70217, 4),
    ("qwen", "32", 234661, 8),
    ("ministral", "32", 107666, 4),
    ("qwen", "12.9", 32768, 2),
    ("ministral", "12.5", 16384, 1),
])
def test_context_slot_budget_scales_with_vram(monkeypatch, model, vram_gb, token_cap, slots):
    if vram_gb is not None:
        monkeypatch.setenv("EXP02_VRAM_GB", vram_gb)
    limits = llm_server.generation_limits(model, workers=100, ctx_per_slot=16384)
    assert limits == {
        "vram_gb": float(vram_gb or 16),
        "max_parallel": llm_server.MAX_PARALLEL[model],
        "max_slot_tokens": token_cap, "ctx_per_slot": 16384, "n_parallel": slots,
    }
    server = LlamaServer(model, n_parallel=slots, ctx_per_slot=16384)
    assert server.limits == limits
    assert llm_server.generation_limits(model, workers=1, ctx_per_slot=16384)["n_parallel"] == 1


@pytest.mark.parametrize(("model", "slots"), [("qwen", 4), ("ministral", 2)])
def test_server_rejects_total_context_above_token_cap(model, slots):
    LlamaServer(model, n_parallel=slots, ctx_per_slot=16384)
    with pytest.raises(ValueError, match="MAX_SLOT_TOKENS"):
        LlamaServer(model, n_parallel=slots + 1, ctx_per_slot=16384)
    with pytest.raises(ValueError, match="MAX_SLOT_TOKENS"):
        llm_server.generation_limits(
            model, workers=1, ctx_per_slot=llm_server.MAX_SLOT_TOKENS[model] + 1,
        )


@pytest.mark.parametrize("model", MODELS)
def test_parallel_caps_remain_in_force_on_larger_cards(monkeypatch, model):
    monkeypatch.setenv("EXP02_VRAM_GB", "24")
    with pytest.raises(ValueError, match="parallel slots"):
        LlamaServer(model, n_parallel=llm_server.MAX_PARALLEL[model] + 1, ctx_per_slot=1)


@pytest.mark.parametrize("vram_gb", ["invalid", "nan", "inf", "-1", "0", "9", "9.8"])
def test_invalid_vram_budget_is_rejected(monkeypatch, vram_gb):
    monkeypatch.setenv("EXP02_VRAM_GB", vram_gb)
    with pytest.raises(ValueError, match="EXP02_VRAM_GB"):
        llm_server.generation_limits("qwen", workers=1, ctx_per_slot=8192)


@pytest.mark.parametrize(("workers", "ctx_per_slot"), [(0, 8192), (1, 0), (-1, 8192), (1, -1)])
def test_slot_limits_must_be_positive(workers, ctx_per_slot):
    with pytest.raises(ValueError, match="positive"):
        llm_server.generation_limits("qwen", workers=workers, ctx_per_slot=ctx_per_slot)


@pytest.mark.parametrize("guarded", [False, True])
def test_completion_sends_exact_token_ids_and_neutral_sampler(monkeypatch, guarded):
    captured = []
    order = []

    def wait():
        order.append("wait")
        return 0.25

    guard = SimpleNamespace(wait_until_cool=wait) if guarded else None

    @contextmanager
    def respond(request, timeout):
        captured.append(json.loads(request.data))
        order.append("request")
        assert request.full_url.endswith("/completion")
        assert timeout == 600
        from io import BytesIO
        yield BytesIO(json.dumps({
            "tokens": [42, 99], "stop_type": "eos", "tokens_evaluated": 3,
        }).encode())

    monkeypatch.setattr(llm_server, "urlopen", respond)
    monkeypatch.setattr(llm_server, "load_tokenizer", lambda _: FakeTokenizer())
    server = LlamaServer("qwen", n_parallel=2, ctx_per_slot=32, guard=guard)
    server.process = SimpleNamespace(poll=lambda: None)
    completion = server.complete([1, 2, 3], seed=17, max_tokens=8)
    params = captured[0]
    assert completion == Completion("reply", [42, 99], "eos", 3, params, 0.25 if guarded else 0.0)
    assert order == (["wait", "request"] if guarded else ["request"])
    assert params["prompt"] == [1, 2, 3]
    assert params["seed"] == 17 and params["n_predict"] == 8
    assert params["return_tokens"] and params["cache_prompt"]
    assert params["ignore_eos"] is False
    assert params["samplers"] == ["temperature"]
    assert params["temperature"] == 0.7
    assert params["top_k"] == 0
    for name in ("top_p", "typical_p", "repeat_penalty"):
        assert params[name] == 1
    for name in ("min_p", "presence_penalty", "frequency_penalty", "dry_multiplier", "xtc_probability", "mirostat"):
        assert params[name] == 0
    assert {name: params[name] for name in SAMPLER} == SAMPLER


def test_complete_many_preserves_input_order(monkeypatch):
    server = LlamaServer("qwen", n_parallel=3)
    calls = []

    def complete(prompt_ids, *, seed, max_tokens):
        calls.append((prompt_ids, seed, max_tokens))
        return Completion(str(seed), [seed], "eos", len(prompt_ids), {})

    monkeypatch.setattr(server, "complete", complete)
    requests = [{"prompt_ids": [i], "seed": i, "max_tokens": 2} for i in range(10)]
    assert [c.text for c in server.complete_many(requests)] == [str(i) for i in range(10)]
    assert sorted(calls) == [([i], i, 2) for i in range(10)]


def test_complete_requires_live_server_and_fitting_context():
    server = LlamaServer("qwen", ctx_per_slot=4)
    with pytest.raises(RuntimeError, match="not running"):
        server.complete([1], seed=1, max_tokens=1)
    server.process = SimpleNamespace(poll=lambda: None)
    with pytest.raises(ValueError, match="fit"):
        server.complete([1, 2, 3], seed=1, max_tokens=2)
    with pytest.raises(ValueError, match="empty"):
        server.complete([], seed=1, max_tokens=1)


def test_transport_failure_is_an_operational_generation_error(monkeypatch):
    from urllib.error import URLError

    server = LlamaServer("qwen", ctx_per_slot=32)
    server.process = SimpleNamespace(poll=lambda: None)
    def disconnected(*args, **kwargs):
        raise URLError("tunnel disconnected")
    monkeypatch.setattr(llm_server, "urlopen", disconnected)
    with pytest.raises(llm_server.GenerationError, match="tunnel disconnected"):
        server.complete([1], seed=1, max_tokens=2)


def test_close_escalates_and_closes_log():
    from io import BytesIO
    import subprocess

    calls = []

    class Process:
        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("llama-server", timeout)
            calls.append("wait")

        def kill(self):
            calls.append("kill")

    server = LlamaServer("qwen")
    server.process = Process()
    log = server._log = BytesIO()
    server.close()
    server.close()
    assert calls == ["terminate", "kill", "wait"]
    assert log.closed and server.process is None


@pytest.mark.parametrize("external", [False, True])
def test_server_owns_only_its_internal_guard(tmp_path, monkeypatch, external):
    from io import BytesIO

    calls = []

    class Guard:
        def __init__(self, path):
            calls.append(("create_guard", path))

        def __enter__(self):
            calls.append("enter_guard")
            return self

        def wait_until_cool(self):
            calls.append("wait")
            return 0.0

        def close(self):
            calls.append("close_guard")

    process = SimpleNamespace(
        poll=lambda: None,
        terminate=lambda: calls.append("terminate"),
        wait=lambda timeout=None: calls.append("wait_process"),
    )
    monkeypatch.setattr(llm_server, "ThermalGuard", Guard)
    monkeypatch.setattr(llm_server, "load_tokenizer", lambda _: FakeTokenizer())
    monkeypatch.setattr(llm_server, "_gpu_alias", lambda name: f"{name}|test GPU|driver 1")
    monkeypatch.setattr(llm_server.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(llm_server, "urlopen", lambda *args, **kwargs: BytesIO(b'{"status": "ok"}'))
    binary = tmp_path / "llama-server"
    binary.touch()
    monkeypatch.setattr(llm_server, "BINARY", binary)
    supplied = Guard(None) if external else None
    with LlamaServer("qwen", n_parallel=1, guard=supplied, run_dir=tmp_path) as server:
        assert server.log_path.parent == tmp_path
        assert calls[-1] == "wait"
    assert calls.count("enter_guard") == (0 if external else 1)
    assert calls.count("close_guard") == (0 if external else 1)
    assert calls[-2:] == (["terminate", "wait_process"] if external else ["wait_process", "close_guard"])



@pytest.fixture
def fake_remote(monkeypatch):
    state = SimpleNamespace(
        props={
            "build_info": f"b1-{llm_server.PINNED_COMMIT[:9]}",
            "model_path": f"/host/models/{MODELS['qwen'].gguf_path.name}",
            "model_alias": f"{MODELS['qwen'].gguf_path.name}|test GPU|driver 1",
            "total_slots": 2,
            "default_generation_settings": {"n_ctx": 32},
        },
        slots_available=True, slot_context=None, requests=[],
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, body, status=200):
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            if self.path == "/health":
                self.send_json({"status": "ok"})
            elif self.path == "/props":
                self.send_json(state.props)
            elif self.path == "/slots" and state.slots_available:
                self.send_json([
                    {"id": index, "n_ctx": state.slot_context or state.props["default_generation_settings"]["n_ctx"]}
                    for index in range(state.props["total_slots"])
                ])
            else:
                self.send_json({"error": "unavailable"}, 404)

        def do_POST(self):
            state.requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_json({"tokens": [42, 99], "stop_type": "eos", "tokens_evaluated": 3})

    monkeypatch.setattr(llm_server, "load_tokenizer", lambda _: FakeTokenizer())
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        state.url = f"http://127.0.0.1:{httpd.server_port}"
        try:
            yield state
        finally:
            httpd.shutdown()
            thread.join()


@pytest.mark.parametrize("slots_available", [True, False])
def test_remote_enter_records_props_and_posts_completion(fake_remote, tmp_path, monkeypatch, slots_available):
    fake_remote.slots_available = slots_available
    monkeypatch.setattr(llm_server.subprocess, "Popen", lambda *a, **kw: pytest.fail("Remote mode must not launch a process"))
    monkeypatch.setattr(llm_server, "ThermalGuard", lambda *a, **kw: pytest.fail("Remote mode must not create a guard"))
    monkeypatch.setattr(llm_server, "BINARY", tmp_path / "absent-binary")
    with LlamaServer(
        "qwen", n_parallel=2, ctx_per_slot=32, server_url=fake_remote.url + "/",
        run_dir=tmp_path, thermal_log=tmp_path / "thermal.jsonl",
    ) as server:
        assert server.process is None
        assert server.guard is None
        assert server.props == fake_remote.props
        completion = server.complete([1, 2, 3], seed=7, max_tokens=8)
        assert completion.text == "reply"
        assert completion.token_ids == [42, 99]
        with pytest.raises(RuntimeError, match="already running"):
            server.__enter__()
    assert server.process is None
    with pytest.raises(RuntimeError, match="not running"):
        server.complete([1], seed=1, max_tokens=1)
    path = tmp_path / "server_props-qwen.json"
    snapshot = json.loads(path.read_text())
    assert snapshot["props"] == fake_remote.props
    assert snapshot["server_url"] == fake_remote.url
    assert datetime.fromisoformat(snapshot["recorded_at"]).tzinfo is not None
    assert (snapshot["slots"] is not None) == slots_available
    assert not (tmp_path / "server_props.json").exists()
    assert not (tmp_path / "thermal.jsonl").exists()
    assert fake_remote.requests == [("/completion", completion.sampler)]
    assert completion.sampler["prompt"] == [1, 2, 3]


@pytest.mark.parametrize(("field", "value", "message"), [
    ("build_info", "b1-badc0de", "build commit mismatch"),
    ("model_path", "/host/models/wrong.gguf", "model file mismatch"),
    ("total_slots", 3, "n_parallel mismatch"),
    ("default_generation_settings", {"n_ctx": 64}, "ctx_per_slot mismatch"),
])
def test_remote_refuses_incompatible_server(fake_remote, tmp_path, field, value, message):
    fake_remote.props[field] = value
    with pytest.raises(ValueError, match=message):
        with LlamaServer("qwen", n_parallel=2, ctx_per_slot=32, server_url=fake_remote.url, run_dir=tmp_path):
            pytest.fail("An incompatible server must not be entered")
    assert not (tmp_path / "server_props-qwen.json").exists()


def test_remote_checks_slots_against_props(fake_remote):
    fake_remote.slot_context = 64
    with pytest.raises(ValueError, match="/slots per-slot context"):
        with LlamaServer("qwen", n_parallel=2, ctx_per_slot=32, server_url=fake_remote.url):
            pass


def test_remote_resume_preserves_snapshot_and_refuses_changed_gpu(fake_remote, tmp_path):
    options = dict(n_parallel=2, ctx_per_slot=32, server_url=fake_remote.url, run_dir=tmp_path)
    with LlamaServer("qwen", **options):
        pass
    path = tmp_path / "server_props-qwen.json"
    original = path.read_bytes()
    fake_remote.props["is_sleeping"] = False
    with LlamaServer("qwen", **options):
        pass
    assert path.read_bytes() == original
    fake_remote.props["model_alias"] = f"{MODELS['qwen'].gguf_path.name}|different GPU|driver 1"
    with pytest.raises(ValueError, match="changed since this run"):
        with LlamaServer("qwen", **options):
            pass
    assert path.read_bytes() == original


def test_remote_uses_supplied_guard_only(fake_remote, tmp_path):
    waits = []
    guard = SimpleNamespace(wait_until_cool=lambda: waits.append("wait") or 0.5)
    with LlamaServer("qwen", n_parallel=2, ctx_per_slot=32, server_url=fake_remote.url, run_dir=tmp_path, guard=guard) as server:
        assert server.guard is guard
        assert server.complete([1, 2, 3], seed=3, max_tokens=8).thermal_wait_seconds == 0.5
    assert waits == ["wait"]


def test_remote_limits_use_host_slots_not_laptop_vram(fake_remote, monkeypatch):
    monkeypatch.setenv("EXP02_VRAM_GB", "invalid on the laptop")
    assert llm_server.remote_generation_limits(fake_remote.url, workers=20, ctx_per_slot=32) == {
        "n_parallel": 2, "workers": 2, "ctx_per_slot": 32, "server_props": fake_remote.props,
    }
    assert llm_server.remote_generation_limits(fake_remote.url, workers=1, ctx_per_slot=32)["workers"] == 1
    with LlamaServer("qwen", n_parallel=2, ctx_per_slot=32, server_url=fake_remote.url):
        pass


def test_serve_refuses_gguf_hash_mismatch(tmp_path, monkeypatch, capsys):
    model_path = tmp_path / "fake.gguf"
    model_path.write_bytes(b"wrong model")
    manifest = tmp_path / "manifest.json"
    expected = "0" * 64
    manifest.write_text(json.dumps({"qwen": {"sha256": expected, "llama_cpp_commit": llm_server.PINNED_COMMIT}}))
    monkeypatch.setitem(MODELS, "qwen", replace(MODELS["qwen"], gguf_path=model_path))
    monkeypatch.setattr(llm_server, "GGUF_MANIFEST", manifest)
    monkeypatch.setattr(llm_server.os, "execv", lambda *args: pytest.fail("Hash mismatch must not exec"))
    with pytest.raises(SystemExit) as error:
        llm_server.main(["--model", "qwen", "--n-parallel", "2", "--ctx-per-slot", "32"])
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "SHA-256 mismatch" in stderr
    assert expected in stderr
    assert llm_server.sha256_file(model_path) in stderr


def test_local_and_serve_use_identical_server_command(tmp_path, monkeypatch, capsys):
    from io import BytesIO

    model_path = tmp_path / "fake.gguf"
    model_path.write_bytes(b"model")
    binary = tmp_path / "llama-server"
    binary.touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"qwen": {
        "sha256": llm_server.sha256_file(model_path), "llama_cpp_commit": llm_server.PINNED_COMMIT,
    }}))
    monkeypatch.setitem(MODELS, "qwen", replace(MODELS["qwen"], gguf_path=model_path))
    monkeypatch.setattr(llm_server, "BINARY", binary)
    monkeypatch.setattr(llm_server, "GGUF_MANIFEST", manifest)
    monkeypatch.setattr(llm_server, "GPU_LOCK_PATH", tmp_path / "gpu.lock")
    monkeypatch.setattr(llm_server, "_gpu_alias", lambda name: f"{name}|test GPU|driver 1")
    monkeypatch.setattr(llm_server, "server_build_info", lambda: {"commit": llm_server.PINNED_COMMIT})
    monkeypatch.setattr(llm_server, "load_tokenizer", lambda _: FakeTokenizer())
    monkeypatch.setattr(llm_server.subprocess, "check_output", lambda *a, **kw: f"version: 0.7.0 (build 1, commit {llm_server.PINNED_COMMIT[:9]})\n")
    monkeypatch.setattr(llm_server, "urlopen", lambda *a, **kw: BytesIO(b'{"status":"ok"}'))
    launched = []
    process = SimpleNamespace(poll=lambda: None, terminate=lambda: None, wait=lambda timeout: None)
    monkeypatch.setattr(llm_server.subprocess, "Popen", lambda argv, **kw: launched.append(argv) or process)
    monkeypatch.setattr(llm_server.os, "execv", lambda binary, argv: launched.append(argv))
    guard = SimpleNamespace(wait_until_cool=lambda: 0)
    with LlamaServer("qwen", n_parallel=2, ctx_per_slot=32, port=18080, run_dir=tmp_path, guard=guard) as server:
        local_command = server.command
    assert llm_server.main(["--model", "qwen", "--n-parallel", "2", "--ctx-per-slot", "32", "--port", "18080"]) == 0
    expected = llm_server.server_command("qwen", n_parallel=2, ctx_per_slot=32, port=18080, binary=binary)
    assert launched == [expected, expected]
    assert local_command == expected
    assert "ssh -N -L 18080:127.0.0.1:18080 USER@HOST" in capsys.readouterr().out


@pytest.mark.parametrize("commit", ["badc0de", "unknown", "620d222"])
def test_serve_refuses_wrong_build_commit(commit):
    if commit == "620d222":
        assert llm_server.verified_build_commit(f"b1-{commit}") == llm_server.PINNED_COMMIT
    else:
        with pytest.raises(ValueError, match="build commit mismatch"):
            llm_server.verified_build_commit(f"b1-{commit}")

@pytest.mark.gpu
@pytest.mark.parametrize("key", MODELS)
def test_gpu_seeded_completion_ends_at_eos(key, tmp_path):
    text = render(key, [{
        "role": "user", "content": "Write only the Python code `def add(a, b): return a + b` with no explanation.",
    }], add_generation_prompt=True)
    with ThermalGuard(tmp_path / f"thermal-{key}.jsonl", interval_s=1) as guard, LlamaServer(
        key, n_parallel=1, ctx_per_slot=2048, guard=guard,
    ) as server:
        first = server.complete(encode(key, text), seed=28341, max_tokens=128)
        second = server.complete(encode(key, text), seed=28341, max_tokens=128)
    assert first.text.strip()
    assert first.stop_reason == "eos"
    assert first.token_ids == second.token_ids
    assert all(token not in first.text for token in MODELS[key].eos_tokens)
    assert {name: first.sampler[name] for name in SAMPLER} == SAMPLER
    assert first.n_prompt_tokens == len(encode(key, text))
