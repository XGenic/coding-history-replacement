"""Scripted completions, real cached HF templates, and real bubblewrap tests."""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from threading import Barrier, Lock

import pytest

from exp02 import build_loop, chat, prompts
from exp02.build_loop import (
    CLI_COMMANDS,
    extract_code,
    retokenization_report,
    run_build_loop,
    run_build_loops,
    verify_transcript,
)
from exp02.common import JsonlAppender, hashed_seed, sha256_text
from exp02.llm_server import Completion
from exp02.problems import PublicProblem

CORRECT = "class Solution:\n    def solve(self, n: int) -> int:\n        return n * 2"
WRONG = "class Solution:\n    def solve(self, n: int) -> int:\n        return n"
OTHER_WRONG = "class Solution:\n    def solve(self, n: int) -> int:\n        return -1"
TRUNCATED_GRID_REPLY = (
    "For example, consider this grid:\n```\n"
    "0 1 0 0 0\n0 1 0 1 0\n0 0 0 1 0\n```\n"
    "The corrected implementation follows:\n```python\nclass Solution:"
)


def fenced(code):
    return f"Here is my solution.\n```python\n{code}\n```"


class ScriptedServer:
    def __init__(self, model, replies, *, barrier=None, n_parallel=8, ctx_per_slot=8192):
        self.model = model
        self.replies = list(replies)
        self.calls = []
        self.lock = Lock()
        self.barrier = barrier
        self.n_parallel = n_parallel
        self.ctx_per_slot = ctx_per_slot

    def complete(self, prompt_ids, *, seed, max_tokens):
        with self.lock:
            index = len(self.calls)
            self.calls.append({"prompt_ids": prompt_ids, "seed": seed, "max_tokens": max_tokens})
            reply = self.replies[index]
        if self.barrier is not None:
            self.barrier.wait(timeout=20)
        if isinstance(reply, BaseException):
            raise reply
        text, stop_reason = reply if isinstance(reply, tuple) else (reply, "eos")
        return Completion(
            text=text,
            token_ids=chat.encode(self.model, text),
            stop_reason=stop_reason,
            n_prompt_tokens=len(prompt_ids),
            sampler={"temperature": 0.7, "seed": seed, "n_predict": max_tokens},
        )


@pytest.fixture(autouse=True)
def default_vram_budget(monkeypatch):
    monkeypatch.delenv("EXP02_VRAM_GB", raising=False)


@pytest.fixture
def problem():
    return PublicProblem(
        id="toy-double",
        title="Double the integer",
        statement="Return twice n. Example 1: n = 2, output 4. Example 2: n = 3, output 6.",
        starter_code="class Solution:\n    def solve(self, n: int) -> int:\n        pass",
        func_name="solve",
        visible_tests=({"input": "2", "output": "4"}, {"input": "3", "output": "6"}),
    )


@pytest.fixture
def cli_guards(monkeypatch):
    from exp02 import thermal

    guards = []

    class RecordingGuard:
        def __init__(self, log_path):
            self.log_path = log_path
            self.active = False
            self.closed = False
            guards.append(self)

        def __enter__(self):
            self.active = True
            return self

        def __exit__(self, *_exc):
            self.active = False
            self.closed = True

        def stats(self):
            assert self.closed
            return {"n_samples": 2, "n_pauses": 1, "paused_seconds": 0.25}

    monkeypatch.setattr(thermal, "ThermalGuard", RecordingGuard)
    return guards


@pytest.mark.parametrize(("reply", "expected"), [
    ("No fenced code.", None),
    ("```python\nunfinished", None),
    (f"{fenced(WRONG)}\n{fenced(CORRECT)}", CORRECT),
    (f"{fenced(CORRECT)}\n```javascript\n{WRONG}\n```", CORRECT),
    (f"```text\n{CORRECT}\n```\n```ruby\n{WRONG}\n```", None),
    (f"```\n{CORRECT}\n```", CORRECT),
    ("```Python\r\n  class Solution: pass\r\n```", "class Solution: pass"),
    (f"```python3\n{CORRECT}\n```", CORRECT),
    (f"```py\n{CORRECT}\n```", CORRECT),
    ("```python\n\n```", None),
    (f"{fenced(CORRECT)}\n```python\nnot closed", CORRECT),
    (TRUNCATED_GRID_REPLY, None),
    (f"{fenced(CORRECT)}\n```\n0 1 0 0 0\n0 1 0 1 0\n```", CORRECT),
    (f"{fenced(CORRECT)}\n```python\ndef helper():\n    return 1\n```", CORRECT),
    (f"{fenced(CORRECT)}\n```python\nclass Solution(:\n```", CORRECT),
    (f"{fenced(WRONG)}\n```\n{CORRECT}\n```", CORRECT),
    ("```python\nlisting = 'class Solution: pass'\n```", None),
    ("```python\ndef Solution(): pass\n```", None),
    ("```python\nclass Other: pass\n```", None),
])
def test_extract_code(reply, expected):
    assert extract_code(reply) == expected


@pytest.mark.parametrize("model", chat.MODELS)
def test_visible_pass_stops_and_replays_real_templates(problem, model):
    server = ScriptedServer(model, [fenced(CORRECT)])
    record = run_build_loop(problem, model, 4, server)
    assert record["key"] == f"{model}|toy-double|4"
    assert record["stop_reason"] == "visible_pass"
    assert record["final_code"] == CORRECT
    assert record["messages"] == [
        {"role": "user", "content": prompts.build_prompt(problem)},
        {"role": "assistant", "content": fenced(CORRECT)},
    ]
    assert len(server.calls) == len(record["rounds"]) == 1
    round_record = record["rounds"][0]
    seed = hashed_seed("build", model, problem.id, 4, 0)
    prompt = chat.render(model, record["messages"][:1], add_generation_prompt=True)
    assert server.calls == [{"prompt_ids": chat.encode(model, prompt), "seed": seed, "max_tokens": 2048}]
    assert round_record["seed"] == seed
    assert round_record["sampler"] == {"temperature": 0.7, "seed": seed, "n_predict": 2048}
    assert round_record["max_tokens"] == 2048
    assert round_record["ctx_per_slot"] == 8192
    assert round_record["prompt_sha256"] == sha256_text(prompt)
    assert round_record["n_prompt_tokens"] == len(server.calls[0]["prompt_ids"])
    generated = chat.encode(model, fenced(CORRECT))
    assert round_record["completion_token_ids"] == generated
    assert round_record["completion_token_ids_sha256"] == sha256_text(json.dumps(generated, separators=(",", ":")))
    assert round_record["visible_run"]["status"] == "ok"
    assert round_record["visible_run"]["n_pass"] == round_record["visible_run"]["n_total"] == 2
    assert round_record["visible_run"]["statuses"] == ["pass", "pass"]
    assert [row["status"] for row in round_record["visible_run"]["results"]] == ["pass", "pass"]
    assert round_record["truncated"] is False
    assert record["prompt_version"] == prompts.PROMPT_VERSION
    assert record["rendered_sha256"] == sha256_text(record["rendered"])
    assert verify_transcript(record) is None
    assert verify_transcript(json.loads(json.dumps(record))) is None
    diagnostic = retokenization_report(record)
    assert diagnostic["all_contained"] is True
    assert diagnostic["rounds"][0]["contained"] is True


@pytest.mark.parametrize("model", chat.MODELS)
def test_preserves_generated_message_whitespace_for_template_replay(problem, model):
    reply = "\n  " + fenced(CORRECT) + "  \n"
    record = run_build_loop(problem, model, 0, ScriptedServer(model, [reply]))
    assert record["messages"][-1]["content"] == reply
    assert record["final_code"] == CORRECT
    verify_transcript(record)


@pytest.mark.parametrize("model", chat.MODELS)
def test_failed_visible_tests_produce_feedback_then_pass(problem, model):
    server = ScriptedServer(model, [fenced(WRONG), fenced(CORRECT)])
    record = run_build_loop(problem, model, 0, server)
    assert record["stop_reason"] == "visible_pass"
    assert record["final_code"] == CORRECT
    assert len(record["rounds"]) == 2
    feedback = record["messages"][2]
    assert feedback["role"] == "user"
    assert "Example 1: failed" in feedback["content"]
    assert "Input: n = 2" in feedback["content"]
    assert "Expected: 4" in feedback["content"]
    assert "got 2" in feedback["content"]
    assert record["rounds"][0]["visible_run"]["statuses"] == ["fail", "fail"]
    assert record["rounds"][1]["seed"] == hashed_seed("build", model, problem.id, 0, 1)
    assert verify_transcript(record) is None
    assert retokenization_report(record)["all_contained"] is True


def test_no_code_requests_fence_and_counts_round(problem):
    server = ScriptedServer("qwen", ["I can solve this.", fenced(CORRECT)])
    record = run_build_loop(problem, "qwen", 0, server)
    assert record["messages"][2] == {"role": "user", "content": prompts.no_code_prompt()}
    assert record["rounds"][0]["extracted_code"] is None
    assert record["rounds"][0]["visible_run"] is None
    assert len(record["rounds"]) == 2
    assert record["stop_reason"] == "visible_pass"
    verify_transcript(record)


def test_no_code_max_rounds_keeps_null_and_assistant_tail(problem):
    server = ScriptedServer("qwen", ["No code.", "Still no code."])
    record = run_build_loop(problem, "qwen", 0, server, max_rounds=2)
    assert record["stop_reason"] == "max_rounds"
    assert record["final_code"] is None
    assert len(record["rounds"]) == 2
    assert record["messages"][-1] == {"role": "assistant", "content": "Still no code."}
    assert len(record["messages"]) == 4
    verify_transcript(record)


def test_failed_max_rounds_has_no_trailing_feedback(problem):
    server = ScriptedServer("qwen", [fenced(WRONG)] * 3)
    record = run_build_loop(problem, "qwen", 2, server)
    assert record["stop_reason"] == "max_rounds"
    assert record["final_code"] == WRONG
    assert len(record["rounds"]) == 3
    assert len(record["messages"]) == 6
    assert record["messages"][-1]["role"] == "assistant"
    verify_transcript(record)


@pytest.mark.parametrize(("replies", "expected"), [
    ([fenced(WRONG), "No more code."], WRONG),
    ([fenced(WRONG), fenced(OTHER_WRONG)], OTHER_WRONG),
])
def test_final_code_is_last_non_none_extraction(problem, replies, expected):
    record = run_build_loop(problem, "qwen", 0, ScriptedServer("qwen", replies), max_rounds=2)
    assert record["final_code"] == expected
    assert record["stop_reason"] == "max_rounds"
    verify_transcript(record)


@pytest.mark.parametrize("model", chat.MODELS)
def test_truncated_grid_never_replaces_round_two_solution(problem, model):
    server = ScriptedServer(model, [
        fenced(WRONG), fenced(OTHER_WRONG), (TRUNCATED_GRID_REPLY, "length"),
    ])
    record = run_build_loop(problem, model, 0, server)
    assert len(record["rounds"]) == 3
    assert record["rounds"][1]["extracted_code"] == OTHER_WRONG
    assert record["rounds"][2]["extracted_code"] is None
    assert record["rounds"][2]["visible_run"] is None
    assert record["rounds"][2]["truncated"] is True
    assert record["final_code"] == OTHER_WRONG
    assert record["stop_reason"] == "max_rounds"
    verify_transcript(record)


@pytest.mark.parametrize(("reason", "expected"), [("length", True), ("eos", False)])
def test_truncated_flag_and_custom_token_limit(problem, reason, expected):
    server = ScriptedServer("qwen", [("```python\nclass Solution:", reason)])
    record = run_build_loop(problem, "qwen", 0, server, max_rounds=1, max_tokens=17)
    assert record["rounds"][0]["truncated"] is expected
    assert record["rounds"][0]["completion_stop_reason"] == reason
    assert server.calls[0]["max_tokens"] == 17
    assert record["rounds"][0]["max_tokens"] == 17
    assert record["rounds"][0]["ctx_per_slot"] == 8192
    assert record["final_code"] is None
    verify_transcript(record)


def test_truncated_reply_still_extracts_and_runs_complete_code(problem):
    server = ScriptedServer("qwen", [(fenced(CORRECT), "length")])
    record = run_build_loop(problem, "qwen", 0, server, max_tokens=1024)
    assert record["rounds"][0]["truncated"] is True
    assert record["rounds"][0]["extracted_code"] == CORRECT
    assert record["rounds"][0]["visible_run"]["n_pass"] == 2
    assert record["final_code"] == CORRECT
    assert record["stop_reason"] == "visible_pass"
    verify_transcript(record)


def test_syntax_error_is_ignored_and_requests_complete_solution(problem):
    server = ScriptedServer("qwen", [fenced("class Solution(:"), fenced(CORRECT)])
    record = run_build_loop(problem, "qwen", 0, server)
    assert record["rounds"][0]["extracted_code"] is None
    assert record["rounds"][0]["visible_run"] is None
    assert record["messages"][2] == {"role": "user", "content": prompts.no_code_prompt()}
    assert record["stop_reason"] == "visible_pass"


@pytest.mark.parametrize("model", chat.MODELS)
@pytest.mark.parametrize("tamper", ["first_message", "last_message", "prompt_hash", "rendered_hash"])
def test_verify_detects_single_byte_tampering(problem, model, tamper):
    record = run_build_loop(problem, model, 0, ScriptedServer(model, [fenced(CORRECT)]))
    changed = deepcopy(record)
    if tamper == "first_message":
        changed["messages"][0]["content"] += "!"
    elif tamper == "last_message":
        changed["messages"][-1]["content"] += "!"
    elif tamper == "prompt_hash":
        value = changed["rounds"][0]["prompt_sha256"]
        changed["rounds"][0]["prompt_sha256"] = ("1" if value[0] == "0" else "0") + value[1:]
    else:
        changed["rendered_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="mismatch"):
        verify_transcript(changed)


def test_retokenization_drift_is_diagnostic_not_verification_failure(problem):
    record = run_build_loop(problem, "qwen", 0, ScriptedServer("qwen", [fenced(CORRECT)]))
    record["rounds"][0]["completion_token_ids"] = [-1]
    report = retokenization_report(record)
    assert report["all_contained"] is False
    assert report["rounds"][0]["start_token"] is None
    assert verify_transcript(record) is None
    del record["rounds"][0]["completion_token_ids"]
    assert retokenization_report(record)["all_contained"] is None


def test_gguf_provenance_and_explicit_missing_note(problem, monkeypatch, tmp_path):
    monkeypatch.setattr(chat, "ROOT", tmp_path)
    record = run_build_loop(problem, "qwen", 0, ScriptedServer("qwen", [fenced(CORRECT)]))
    assert record["gguf_sha256"] is None
    assert "unavailable" in record["gguf_sha256_note"]
    (tmp_path / "models").mkdir()
    (tmp_path / "models/gguf_manifest.json").write_text(json.dumps({"qwen": {"sha256": "a" * 64}}))
    record = run_build_loop(problem, "qwen", 1, ScriptedServer("qwen", [fenced(CORRECT)]))
    assert record["gguf_sha256"] == "a" * 64
    assert "gguf_sha256_note" not in record


def test_parallel_loops_isolate_failure_and_resume(problem, tmp_path):
    second = replace(problem, id="toy-second")
    server = ScriptedServer("qwen", [RuntimeError("scripted failure"), fenced(CORRECT)], barrier=Barrier(2))
    path = tmp_path / "transcripts.jsonl"
    with JsonlAppender(path, key="key") as appender:
        records = run_build_loops([problem, second, problem], "qwen", 0, server, appender=appender, workers=2)
        assert len(records) == len(server.calls) == 2
        assert {record["stop_reason"] for record in records} == {"error", "visible_pass"}
        assert [record["problem_id"] for record in records] == [problem.id, second.id]
        failure = next(record for record in records if "error" in record)
        assert failure["error"] == {"type": "RuntimeError", "message": "scripted failure"}
        with pytest.raises(ValueError, match="Build failed"):
            verify_transcript(failure)
        verify_transcript(next(record for record in records if "error" not in record))
    assert len(path.read_text().splitlines()) == 2
    with JsonlAppender(path, resume=True, key="key") as appender:
        assert run_build_loops([problem, second], "qwen", 0, server, appender=appender, workers=2) == []
    assert len(server.calls) == 2


def test_transport_failure_stays_unfinished_while_other_results_survive(problem, tmp_path):
    from exp02.llm_server import GenerationError

    second = replace(problem, id="toy-second")
    server = ScriptedServer("qwen", [GenerationError("tunnel disconnected"), fenced(CORRECT)], barrier=Barrier(2))
    path = tmp_path / "transcripts.jsonl"
    with JsonlAppender(path, key="key") as appender:
        with pytest.raises(GenerationError, match="disconnected"):
            run_build_loops([problem, second], "qwen", 0, server, appender=appender, workers=2)
        assert len(appender.finished_keys) == 1
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(saved) == 1
    assert saved[0]["stop_reason"] == "visible_pass"
    server.barrier = None
    server.replies.append(fenced(CORRECT))
    with JsonlAppender(path, resume=True, key="key") as appender:
        resumed = run_build_loops([problem, second], "qwen", 0, server, appender=appender, workers=2)
        assert len(resumed) == 1
        assert len(appender.finished_keys) == 2
    assert len(server.calls) == 3


@pytest.mark.parametrize(("workers", "n_parallel", "expected"), [
    (None, 2, 2),
    (12, 3, 3),
    (2, 8, 2),
])
def test_parallel_workers_are_capped_at_server_slots(problem, tmp_path, monkeypatch, workers, n_parallel, expected):
    selected = [replace(problem, id=f"toy-{index}") for index in range(4)]
    server = ScriptedServer("qwen", [fenced(CORRECT)] * 4, n_parallel=n_parallel)
    real_executor = build_loop.ThreadPoolExecutor
    pool_sizes = []

    def executor(*, max_workers):
        pool_sizes.append(max_workers)
        return real_executor(max_workers=max_workers)

    monkeypatch.setattr(build_loop, "ThreadPoolExecutor", executor)
    kwargs = {} if workers is None else {"workers": workers}
    with JsonlAppender(tmp_path / "transcripts.jsonl", key="key") as appender:
        records = run_build_loops(selected, "qwen", 0, server, appender=appender, max_tokens=17, **kwargs)
    assert pool_sizes == [expected]
    assert len(records) == 4
    assert all(record["stop_reason"] == "visible_pass" for record in records)
    assert all(call["max_tokens"] == 17 for call in server.calls)
    assert all(record["rounds"][0]["max_tokens"] == 17 for record in records)


def test_parallel_loops_propagate_interrupt_without_marking_finished(problem, tmp_path):
    server = ScriptedServer("qwen", [KeyboardInterrupt()], n_parallel=1)
    with JsonlAppender(tmp_path / "transcripts.jsonl", key="key") as appender:
        with pytest.raises(KeyboardInterrupt):
            run_build_loops([problem], "qwen", 0, server, appender=appender)
        assert not appender.finished_keys


def test_cli_exports_parser_and_handles_resumed_run_without_server(problem, monkeypatch, tmp_path, capsys, cli_guards):
    parser = argparse.ArgumentParser()
    CLI_COMMANDS["build"](parser)
    args = parser.parse_args(["--run-id", "test", "--model", "qwen", "--split", "all", "--loop-index", "2", "--problems", problem.id])
    assert args.workers == 8
    assert args.max_tokens == 4096
    assert args.ctx_per_slot == 16384
    assert args.server_url is None
    public_row = {"id": problem.id, "title": problem.title, "statement": problem.statement, "starter_code": problem.starter_code, "func_name": problem.func_name, "visible_tests": list(problem.visible_tests)}
    loaded_splits = []

    def load(split):
        loaded_splits.append(split)
        return [public_row]

    monkeypatch.setattr(build_loop, "load_problems", load)
    monkeypatch.setattr(build_loop, "runs_dir", lambda *parts: tmp_path.joinpath(*parts))
    with JsonlAppender(tmp_path / "test/transcripts.jsonl", key="key") as appender:
        appender.append({"key": f"qwen|{problem.id}|2"})
    assert args.handler(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert loaded_splits == [None]
    assert summary["n_records"] == 0
    assert summary["n_skipped"] == 1
    assert summary["verification_failures"] == 0
    assert len(cli_guards) == 1
    assert cli_guards[0].log_path == tmp_path / "test/thermal.jsonl"
    assert summary["thermal"] == cli_guards[0].stats()
    assert summary["generation"] == {
        "vram_gb": 16.0, "max_parallel": 8, "max_slot_tokens": 65536,
        "ctx_per_slot": 16384, "n_parallel": 4, "max_tokens": 4096,
    }


@pytest.mark.parametrize(("model", "vram_gb", "ctx_per_slot", "workers", "n_parallel", "token_cap"), [
    ("qwen", "16", 8192, 2, 2, 65536),
    ("qwen", "16", 16384, 12, 4, 65536),
    ("ministral", "16", 16384, 12, 2, 32768),
    ("qwen", "24", 16384, 12, 8, 150098),
    ("ministral", "24", 16384, 12, 4, 70217),
])
def test_cli_passes_generation_limits_and_reports_stats(
    problem, monkeypatch, tmp_path, capsys, cli_guards,
    model, vram_gb, ctx_per_slot, workers, n_parallel, token_cap,
):
    from exp02 import llm_server

    servers = []
    monkeypatch.setenv("EXP02_VRAM_GB", vram_gb)

    class RecordingServer(ScriptedServer):
        def __init__(self, model, *, n_parallel, ctx_per_slot, guard):
            super().__init__(model, [fenced(CORRECT)], n_parallel=n_parallel, ctx_per_slot=ctx_per_slot)
            self.guard = guard
            self.closed = False
            servers.append(self)

        def __enter__(self):
            assert self.guard.active
            return self

        def __exit__(self, *_exc):
            assert self.guard.active
            self.closed = True

    monkeypatch.setattr(llm_server, "LlamaServer", RecordingServer)
    monkeypatch.setattr(build_loop, "load_problems", lambda split: [asdict(problem)])
    monkeypatch.setattr(build_loop, "runs_dir", lambda *parts: tmp_path.joinpath(*parts))
    parser = argparse.ArgumentParser()
    CLI_COMMANDS["build"](parser)
    args = parser.parse_args([
        "--run-id", "test", "--model", model, "--split", "dev", "--loop-index", "0",
        "--workers", str(workers), "--max-tokens", "1024", "--ctx-per-slot", str(ctx_per_slot),
    ])
    assert args.handler(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert len(servers) == len(cli_guards) == 1
    assert servers[0].guard is cli_guards[0]
    assert servers[0].n_parallel == n_parallel
    assert servers[0].ctx_per_slot == ctx_per_slot
    assert servers[0].calls[0]["max_tokens"] == 1024
    assert servers[0].closed
    assert cli_guards[0].log_path == tmp_path / "test/thermal.jsonl"
    assert summary["thermal"] == cli_guards[0].stats()
    assert summary["stop_reasons"] == {"visible_pass": 1}
    assert summary["rounds_histogram"] == {"1": 1}
    assert summary["verification_failures"] == summary["extraction_failures"] == 0
    assert summary["retokenization"][0]["all_contained"] is True
    assert summary["generation"] == {
        "vram_gb": float(vram_gb), "max_parallel": 8 if model == "qwen" else 4,
        "max_slot_tokens": token_cap, "ctx_per_slot": ctx_per_slot,
        "n_parallel": n_parallel, "max_tokens": 1024,
    }
    record = json.loads((tmp_path / "test/transcripts.jsonl").read_text())
    assert record["rounds"][0]["max_tokens"] == 1024
    assert record["rounds"][0]["ctx_per_slot"] == ctx_per_slot


@pytest.mark.parametrize("workers", [1, 8])
def test_cli_remote_uses_server_slots_without_local_gpu(
    problem, monkeypatch, tmp_path, capsys, cli_guards, workers,
):
    from exp02 import llm_server

    servers = []
    props = {"build_info": "b1-620d2225", "total_slots": 2, "gpu": "remote"}
    url = "http://127.0.0.1:18080"

    class RemoteServer(ScriptedServer):
        def __init__(self, model, *, n_parallel, ctx_per_slot, guard, server_url, run_dir):
            assert n_parallel == 2
            assert guard is None
            assert server_url == url
            assert run_dir == tmp_path / "test"
            super().__init__(model, [fenced(CORRECT)], n_parallel=n_parallel, ctx_per_slot=ctx_per_slot)
            self.props = props
            servers.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

    monkeypatch.setattr(llm_server, "LlamaServer", RemoteServer)
    monkeypatch.setattr(llm_server, "remote_generation_limits", lambda *a, **kw: {
        "n_parallel": 2, "ctx_per_slot": 16384, "workers": min(workers, 2), "server_props": props,
    })
    monkeypatch.setattr(build_loop.common, "gpu_lock", lambda: pytest.fail("Remote build must not lock the GPU"))
    monkeypatch.setattr(build_loop, "load_problems", lambda split: [asdict(problem)])
    monkeypatch.setattr(build_loop, "runs_dir", lambda *parts: tmp_path.joinpath(*parts))
    parser = argparse.ArgumentParser()
    CLI_COMMANDS["build"](parser)
    args = parser.parse_args([
        "--run-id", "test", "--model", "qwen", "--split", "dev", "--loop-index", "0",
        "--workers", str(workers), "--server-url", url,
    ])
    assert args.handler(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert not cli_guards
    assert summary["thermal"] is None
    assert summary["server_url"] == url
    assert summary["server_props"] == props
    assert summary["generation"]["n_parallel"] == 2
    assert summary["generation"]["workers"] == min(workers, 2)
    assert summary["verification_failures"] == 0
    assert servers[0].n_parallel == min(workers, 2)
    assert servers[0].calls[0]["max_tokens"] == 4096



@pytest.mark.parametrize(("max_rounds", "max_tokens"), [(0, 1), (1, 0)])
def test_rejects_empty_loop_limits(problem, max_rounds, max_tokens):
    with pytest.raises(ValueError, match="positive"):
        run_build_loop(problem, "qwen", 0, ScriptedServer("qwen", []), max_rounds=max_rounds, max_tokens=max_tokens)
