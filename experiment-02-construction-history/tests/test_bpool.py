import argparse
import ast
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest

from exp02 import bpool, sandbox
from exp02.common import JsonlAppender, create_jsonl, hashed_seed, sha256_text
from exp02.normalize import normalize
from exp02.problems import public_view


def _code(n_pass, tag="solution"):
    return f'''# remove this comment
"""module doc"""
class Solution :
    """class doc"""
    def solve( self , value ) :
        """method doc"""
        marker = {tag!r}
        return {n_pass}
'''


def _candidate(index, n_pass, *, code=None, **extra):
    code = normalize(_code(n_pass, f"sample-{index}")) if code is None else code
    return {"sample_index": index, "n_pass": n_pass, "code": code, "code_sha256": sha256_text(code), **extra}


def _incumbents(n_pass=4):
    return _candidate(100, n_pass), _candidate(101, n_pass)


def _read(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _problem(problem_id):
    return {
        "id": problem_id, "title": problem_id, "statement": "Return the requested result.",
        "starter_code": "class Solution:\n    def solve(self, value):\n        pass",
        "func_name": "solve", "visible_tests": [{"input": "1", "output": "1"}],
        "hidden_tests": [{"input": f"{10000 + index}", "output": "0"} for index in range(6)],
    }


def _result(code, tests, func_name):
    count = next(node.value.value for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Return))
    results = tuple(sandbox.TestResult(i, "pass" if i < count else "fail", "secret detail") for i in range(len(tests)))
    return sandbox.RunResult("ok", results, sum(r.status == "pass" for r in results), len(tests))


def test_margins_are_recomputed_and_targets_follow_registered_order():
    a, a_prime = _incumbents()
    candidates = [_candidate(i, count, margin=999) for i, count in enumerate((2, 4, 5, 7, 12))]
    bs, missing = bpool.select_bs("p", a, a_prime, candidates)
    assert missing == []
    assert [b["target"] for b in bs] == [0, 1, -2, 3, 8]
    assert all(b["margin"] == b["n_pass"] - a["n_pass"] == b["target"] for b in bs)
    assert all(b["b_id"] == f"s{b['sample_index']:02d}" for b in bs)


def test_missing_equal_target_and_single_above_candidate_is_not_reused():
    a, a_prime = _incumbents()
    bs, missing = bpool.select_bs("p", a, a_prime, [_candidate(7, 10), _candidate(8, 2)])
    assert [(b["target"], b["margin"]) for b in bs] == [(1, 6), (-2, -2)]
    assert missing == [0, 3, 8]


def test_identical_incumbents_excluded_and_duplicate_keeps_lowest_sample():
    a, a_prime = _incumbents()
    duplicate = _candidate(12, 5)
    candidates = [
        {**duplicate, "sample_index": 2}, duplicate,
        _candidate(0, 4, code=a["code"]), _candidate(1, 4, code=a_prime["code"]),
    ]
    bs, missing = bpool.select_bs("p", a, a_prime, candidates)
    assert len(bs) == 1
    assert bs[0]["sample_index"] == 2
    assert bs[0]["target"] == 1
    assert missing == [0, -2, 3, 8]


def test_nearest_margin_then_smaller_absolute_margin_then_seed():
    a, a_prime = _incumbents(10)
    candidates = [_candidate(0, 11), _candidate(1, 12), _candidate(2, 14), _candidate(3, 8), _candidate(4, 8)]
    bs, _ = bpool.select_bs("tie", a, a_prime, list(reversed(candidates)))
    by_target = {b["target"]: b for b in bs}
    assert by_target[1]["sample_index"] == 0
    assert by_target[3]["margin"] == 2  # +2 and +4 equally near +3; choose |m|=2.
    expected = min((3, 4), key=lambda index: hashed_seed("bselect", "tie", f"s{index:02d}"))
    assert by_target[-2]["sample_index"] == expected
    assert bpool.select_bs("tie", a, a_prime, candidates) == bpool.select_bs("tie", a, a_prime, list(reversed(candidates)))


def test_hidden_score_normalizes_and_cache_survives_reopen(tmp_path, monkeypatch):
    calls = []

    def run(code, tests, func_name):
        calls.append((code, tests, func_name))
        return _result(code, tests, func_name)

    monkeypatch.setattr(sandbox, "run", run)
    path = tmp_path / "hidden_runs.jsonl"
    problem = _problem("p")
    with JsonlAppender(path, key=bpool._score_key) as cache:
        first = bpool.hidden_score(problem, _code(2), cache)
        assert bpool.hidden_score(problem, normalize(_code(2)), cache) == first
    with JsonlAppender(path, resume=True, key=bpool._score_key) as cache:
        assert bpool.hidden_score(problem, _code(2), cache) == first
    assert len(calls) == 1
    assert calls[0][0] == normalize(_code(2))
    assert calls[0][1] == tuple(sandbox.TestCase(**test) for test in problem["hidden_tests"])
    assert first == {"problem_id": "p", "code_sha256": sha256_text(normalize(_code(2))), "n_pass": 2, "n_total": 6, "statuses": ["pass", "pass", "fail", "fail", "fail", "fail"]}
    assert "secret detail" not in path.read_text()


def test_batch_hidden_score_deduplicates_per_problem_and_preserves_order(tmp_path, monkeypatch):
    calls = []

    def run_many(jobs, *, workers):
        calls.append((jobs, workers))
        return [_result(*job) for job in jobs]

    monkeypatch.setattr(sandbox, "run_many", run_many)
    p, q = _problem("p"), _problem("q")
    with JsonlAppender(tmp_path / "hidden_runs.jsonl", key=bpool._score_key) as cache:
        scores = bpool.hidden_score_many([(p, _code(2)), (p, normalize(_code(2))), (q, _code(2)), (p, _code(1))], cache, workers=3)
        assert [row["n_pass"] for row in scores] == [2, 2, 2, 1]
        assert scores[0] == scores[1]
        assert len(cache.finished_keys) == 3
        assert bpool.hidden_score_many([(p, _code(1))], cache, workers=3) == [scores[-1]]
    assert len(calls) == 1
    assert len(calls[0][0]) == 3
    assert calls[0][1] == 3


@pytest.mark.parametrize(("reply", "expected"), [
    ("Example:\n```\n0 1 0 0 0\n0 1 0 1 0\n```\n```python\nclass Solution:", None),
    (f"```python\n{_code(2)}```\n```\n0 1 0 0 0\n```", _code(2).strip()),
    (f"```\n{_code(2)}```", _code(2).strip()),
    (f"```python\n{_code(2)}```\n```py\ndef helper(): pass\n```", _code(2).strip()),
])
def test_bpool_uses_shared_solution_extraction(tmp_path, monkeypatch, reply, expected):
    monkeypatch.setattr(bpool.chat, "render", lambda *args, **kwargs: "prompt")
    monkeypatch.setattr(bpool.chat, "encode", lambda *args: [1])
    calls = []
    shared_extract = bpool.build_loop.extract_code

    def extract(text):
        calls.append(text)
        return shared_extract(text)

    monkeypatch.setattr(bpool.build_loop, "extract_code", extract)
    server = SimpleNamespace(
        n_parallel=1, ctx_per_slot=16384,
        complete=lambda *args, **kwargs: SimpleNamespace(
            text=reply, sampler={"temperature": 0.7}, stop_reason="length",
        ),
    )
    path = tmp_path / "pool.jsonl"
    with JsonlAppender(path, key=bpool._sample_key) as appender:
        rows = bpool.sample_bpool(
            [public_view(_problem("p"))], server, appender, n_samples=1, max_tokens=1024,
        )
    assert calls == [reply]
    assert rows[0]["extracted_code"] == expected
    assert rows[0]["code"] == (normalize(expected) if expected is not None else None)
    assert rows[0]["max_tokens"] == 1024
    assert rows[0]["ctx_per_slot"] == 16384
    assert _read(path) == rows


@pytest.fixture(autouse=True)
def fake_thermal_guard(monkeypatch):
    monkeypatch.delenv("EXP02_VRAM_GB", raising=False)
    guards = []

    class FakeGuard:
        def __init__(self, log_path):
            self.log_path = log_path
            self.active = False
            self.waits = 0
            guards.append(self)

        def __enter__(self):
            self.active = True
            return self

        def __exit__(self, *exc):
            self.active = False

        def wait_until_cool(self):
            assert self.active
            self.waits += 1
            return 0.0

        def stats(self):
            return {"n_samples": 1, "n_pauses": 0, "paused_seconds": 0.0}

    monkeypatch.setattr(bpool, "ThermalGuard", FakeGuard)
    return guards


@pytest.fixture
def fake_pipeline(tmp_path, monkeypatch, fake_thermal_guard):
    ids = ("no_code", "syntax", "zero", "full", "no_bracket", "no_match", "match_early", "match_late")
    problems = [_problem(problem_id) for problem_id in ids]
    directory = tmp_path / "run"
    transcript_path = directory / "transcripts.jsonl"
    x_transcripts = []
    for problem in problems:
        problem_id = problem["id"]
        raw = None if problem_id == "no_code" else "def broken(:" if problem_id == "syntax" else _code(0 if problem_id == "zero" else 6 if problem_id == "full" else 2, "a")
        x_transcripts.append({"key": f"qwen|{problem_id}|0", "problem_id": problem_id, "model": "qwen", "loop_index": 0, "final_code": raw})
    create_jsonl(transcript_path, x_transcripts)
    control = SimpleNamespace(
        directory=directory, problems=problems, entered=0, exited=0, active=False,
        requests=[], waves=[], scored=[], normalizations=[], fail_wave=None, fail_summary=False,
        fail_after=None, fail_build_after=None, request_lock=Lock(), guards=fake_thermal_guard, workers=3,
        max_tokens=2048, ctx_per_slot=8192, n_parallel=3, servers=[], server_url=None,
    )
    monkeypatch.setattr(bpool, "runs_dir", lambda run_id: directory)
    monkeypatch.setattr(bpool, "load_problems", lambda split: problems)

    def tracked_normalize(code):
        control.normalizations.append(code)
        return normalize(code)

    monkeypatch.setattr(bpool, "normalize", tracked_normalize)

    def render(key, messages, *, add_generation_prompt):
        assert key == "ministral"
        assert add_generation_prompt is True
        assert [m["role"] for m in messages] == ["user"]
        for problem in problems:
            for test in problem["hidden_tests"]:
                assert test["input"] not in messages[0]["content"]
        return messages[0]["content"]

    monkeypatch.setattr(bpool.chat, "render", render)
    monkeypatch.setattr(bpool.chat, "encode", lambda key, text: [1, 2, 3])
    samples = {}
    for problem in problems:
        problem_id = problem["id"]
        for index in range(30):
            if index == 2:
                text = "```python\ndef broken(:\n```"
            elif index == 3:
                text = "There is no code block here."
            else:
                count = 0 if index in (0, 6) else 6 if index == 1 else index % 7
                if problem_id == "no_bracket":
                    count = max(2, count)
                raw = _code(2, "a") if index == 4 else _code(count, f"b-{0 if index == 6 else index}")
                text = f"Brief explanation.\n```python\n{raw}```"
            samples[hashed_seed("bpool", "ministral", problem_id, index)] = (text, index)

    def assert_locked():
        with Path("/tmp/exp02-gpu.lock").open("a") as handle:
            with pytest.raises(BlockingIOError):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    class FakeServer:
        def __init__(self, key, *, n_parallel, ctx_per_slot, guard, **options):
            assert key == "ministral"
            assert n_parallel == control.n_parallel
            assert ctx_per_slot == control.ctx_per_slot
            if control.server_url:
                assert guard is None
                assert options == {"server_url": control.server_url, "run_dir": directory}
            else:
                assert guard is control.guards[-1]
                assert guard.active
            self.props = {"total_slots": n_parallel, "gpu": "remote"}
            self.n_parallel = n_parallel
            self.ctx_per_slot = ctx_per_slot
            control.servers.append(self)
            self.guard = guard

        def __enter__(self):
            if not control.server_url:
                assert_locked()
            assert not control.active
            control.active = True
            control.entered += 1
            return self

        def __exit__(self, *exc):
            if not control.server_url:
                assert_locked()
            control.active = False
            control.exited += 1

        def complete(self, prompt_ids, *, seed, max_tokens):
            assert control.active
            assert max_tokens == control.max_tokens
            if self.guard is not None:
                self.guard.wait_until_cool()
            request = {"prompt_ids": prompt_ids, "seed": seed, "max_tokens": max_tokens}
            with control.request_lock:
                control.requests.append(request)
                if control.fail_after is not None and len(control.requests) > control.fail_after:
                    raise RuntimeError("interrupted sample request")
            return SimpleNamespace(
                text=samples[seed][0], sampler={"temperature": 0.7},
                stop_reason="length" if samples[seed][1] == 1 else "eos",
            )

    monkeypatch.setattr(bpool, "LlamaServer", FakeServer)

    def run_many(jobs, *, workers):
        assert workers == control.workers <= 8
        for code, tests, func_name in jobs:
            assert code == normalize(code)
            assert func_name == "solve"
            control.scored.append(code)
        return [_result(*job) for job in jobs]

    monkeypatch.setattr(sandbox, "run_many", run_many)

    def build_loops(publics, model_key, loop_index, server, *, appender, workers, max_tokens):
        assert model_key == "ministral"
        assert workers == (min(control.workers, control.n_parallel) if control.server_url else control.n_parallel)
        assert max_tokens == control.max_tokens
        control.waves.append((loop_index, [p.id for p in publics]))
        if control.fail_wave == loop_index:
            control.fail_wave = None
            raise RuntimeError("interrupted build wave")
        rows = []
        for p in publics:
            key = f"ministral|{p.id}|{loop_index}"
            if key in appender.finished_keys:
                continue
            assert control.active and server is not None
            if p.id == "match_early":
                raw = _code(2, "aprime-early")
            elif p.id == "match_late":
                raw = _code(2, "a") if loop_index == 0 else "class broken(:" if loop_index == 1 else _code(2, "aprime-late")
            else:
                raw = [None, "def broken(:", _code(0), _code(2, "a"), _code(6)][loop_index]
            row = {"key": key, "problem_id": p.id, "model": model_key, "loop_index": loop_index, "final_code": raw}
            appender.append(row)
            rows.append(row)
            if control.fail_build_after is not None:
                control.fail_build_after -= 1
                if control.fail_build_after == 0:
                    control.fail_build_after = None
                    raise KeyboardInterrupt("interrupted partial build wave")
        return rows

    monkeypatch.setattr(bpool.build_loop, "run_build_loops", build_loops)
    real_create_json = bpool.create_json

    def create_summary(path, obj):
        if control.fail_summary:
            control.fail_summary = False
            raise RuntimeError("interrupted finalization")
        real_create_json(path, obj)

    monkeypatch.setattr(bpool, "create_json", create_summary)
    return control


def test_screen_stages_normalization_seeds_and_summary(fake_pipeline):
    control = fake_pipeline
    summary = bpool.screen("fake", "dev", workers=3)
    assert summary["counts_per_stage"] == {
        "1": {"entered": 8, "passed": 6, "excluded": 2},
        "2": {"entered": 6, "passed": 4, "excluded": 2},
        "3": {"entered": 4, "passed": 3, "excluded": 1},
        "4": {"entered": 3, "passed": 2, "excluded": 1},
    }
    assert control.entered == control.exited == 1
    assert not control.active
    assert len(control.guards) == 1
    assert control.guards[0].log_path == control.directory / "thermal.jsonl"
    assert not control.guards[0].active
    assert summary["thermal"] == control.guards[0].stats()
    assert control.guards[0].waits == len(control.requests)
    assert control.waves == [
        (0, ["no_match", "match_early", "match_late"]),
        (1, ["no_match", "match_late"]), (2, ["no_match", "match_late"]),
        (3, ["no_match"]), (4, ["no_match"]),
    ]
    pool = _read(control.directory / "bpool.jsonl")
    assert len(pool) == len(control.requests) == 120
    for row in pool:
        assert row["seed"] == hashed_seed("bpool", "ministral", row["problem_id"], row["sample_index"])
        assert row["truncated"] is (row["sample_index"] == 1)
        assert row["max_tokens"] == 2048
        assert row["ctx_per_slot"] == 8192
        if row["code"] is not None:
            assert row["code"] == normalize(row["extracted_code"])
            assert row["extracted_code"] in control.normalizations
            assert row["code_sha256"] == sha256_text(row["code"])
        else:
            assert row["parse_error"]
    transcripts = {row["key"]: row for row in _read(control.directory / "transcripts.jsonl")}
    items = _read(control.directory / "items.jsonl")
    assert [item["problem_id"] for item in items] == ["match_early", "match_late"]
    for item in items:
        assert item["n_hidden"] == 6
        for role in ("a", "a_prime"):
            raw = transcripts[item[role]["transcript_key"]]["final_code"]
            assert item[role]["code"] == normalize(raw)
            assert raw in control.normalizations
            assert item[role]["n_pass"] == 2
        assert item["a"]["code"] != item["a_prime"]["code"]
        assert len({b["code_sha256"] for b in item["bs"]}) == len(item["bs"])
        assert all(b["margin"] == b["n_pass"] - item["a"]["n_pass"] for b in item["bs"])
    exclusions = _read(control.directory / "screen_exclusions.jsonl")
    problem_exclusions = {row["problem_id"]: row["stage"] for row in exclusions if row["kind"] == "problem"}
    assert problem_exclusions == {"no_code": 1, "syntax": 1, "zero": 2, "full": 2, "no_bracket": 3, "no_match": 4}
    assert {"parse_error", "no_code", "duplicate_code", "identical_to_incumbent", "identical_to_a", "pass_count_mismatch"} <= {row["reason"] for row in exclusions}
    assert sum(summary["realized_margin_distribution"].values()) == sum(len(item["bs"]) for item in items)
    assert summary["pass_a_over_n_distribution"]["histogram"] == {str(2 / 6): 2}
    assert all(row["total"] == 2 for row in summary["per_target_fill_rates"].values())
    assert json.loads((control.directory / "screen_summary.json").read_text()) == summary
    assert summary["generation"] == {
        "vram_gb": 16.0, "max_parallel": 4, "max_slot_tokens": 32768,
        "ctx_per_slot": 8192, "n_parallel": 3, "max_tokens": 2048,
    }
    with Path("/tmp/exp02-gpu.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle, fcntl.LOCK_UN)
    with pytest.raises(FileExistsError):
        bpool.screen("fake", "dev", workers=3)


def test_screen_resume_after_build_interruption(fake_pipeline):
    control = fake_pipeline
    control.fail_wave = 1
    with pytest.raises(RuntimeError, match="interrupted build wave"):
        bpool.screen("fake", "dev", workers=3)
    assert not control.active
    assert control.entered == control.exited == 1
    assert not (control.directory / "items.jsonl").exists()
    assert not control.guards[-1].active
    n_samples = len(control.requests)
    summary = bpool.screen("fake", "dev", workers=3)
    assert summary["n_items"] == 2
    assert len(control.requests) == n_samples
    assert control.entered == control.exited == 2
    exclusions = _read(control.directory / "screen_exclusions.jsonl")
    assert len(exclusions) == len({bpool._exclusion_key(row) for row in exclusions})
    rows = _read(control.directory / "hidden_runs.jsonl")
    assert len(rows) == len({bpool._score_key(row) for row in rows})


def test_resume_finalization_uses_cache_without_gpu_or_rewriting_items(fake_pipeline):
    control = fake_pipeline
    control.fail_summary = True
    with pytest.raises(RuntimeError, match="interrupted finalization"):
        bpool.screen("fake", "dev", workers=3)
    paths = [control.directory / filename for filename in ("items.jsonl", "bpool.jsonl", "hidden_runs.jsonl", "screen_exclusions.jsonl", "transcripts.jsonl")]
    before = [path.read_bytes() for path in paths]
    counts = (control.entered, len(control.requests), len(control.scored))
    summary = bpool.screen("fake", "dev", workers=3)
    assert summary["n_items"] == 2
    assert [path.read_bytes() for path in paths] == before
    assert (control.entered, len(control.requests), len(control.scored)) == counts


def test_missing_x_transcripts_is_prerequisite_not_exclusion(tmp_path, monkeypatch):
    monkeypatch.setattr(bpool, "runs_dir", lambda run_id: tmp_path)
    monkeypatch.setattr(bpool, "load_problems", lambda split: [_problem("not_built")])
    with pytest.raises(ValueError, match=r"missing transcripts: qwen\|not_built\|0"):
        bpool.screen("fake", "dev", workers=3)
    assert not (tmp_path / "screen_exclusions.jsonl").exists()


def test_empty_eligible_set_does_not_start_server(tmp_path, monkeypatch):
    monkeypatch.setattr(bpool, "runs_dir", lambda run_id: tmp_path)
    monkeypatch.setattr(bpool, "load_problems", lambda split: [_problem("no_code")])
    create_jsonl(tmp_path / "transcripts.jsonl", [{"model": "qwen", "problem_id": "no_code", "loop_index": 0, "final_code": None}])
    monkeypatch.setattr(bpool, "LlamaServer", lambda *args, **kwargs: pytest.fail("No generation is needed"))
    result = bpool.screen("fake", "dev", workers=3)
    assert result["n_items"] == 0
    assert all(row["rate"] is None for row in result["per_target_fill_rates"].values())


def test_recorded_build_error_blocks_screening_instead_of_scientific_exclusion(tmp_path, monkeypatch):
    monkeypatch.setattr(bpool, "runs_dir", lambda run_id: tmp_path)
    monkeypatch.setattr(bpool, "load_problems", lambda split: [_problem("broken")])
    create_jsonl(tmp_path / "transcripts.jsonl", [{"model": "qwen", "problem_id": "broken", "loop_index": 0,
                                                  "final_code": None, "stop_reason": "error"}])
    with pytest.raises(ValueError, match="recorded X build errors"):
        bpool.screen("fake", "dev", workers=3)
    assert not (tmp_path / "screen_exclusions.jsonl").exists()


@pytest.mark.parametrize(("vram_gb", "slots", "token_cap"), [
    ("16", 2, 32768), ("24", 4, 70217),
])
def test_screen_passes_custom_generation_limits(fake_pipeline, monkeypatch, vram_gb, slots, token_cap):
    control = fake_pipeline
    monkeypatch.setenv("EXP02_VRAM_GB", vram_gb)
    control.workers = 8
    control.max_tokens = 1024
    control.ctx_per_slot = 16384
    control.n_parallel = slots
    summary = bpool.screen("fake", "dev", workers=8, max_tokens=1024, ctx_per_slot=16384)
    assert control.servers[0].n_parallel == slots
    assert summary["generation"] == {
        "vram_gb": float(vram_gb), "max_parallel": 4, "max_slot_tokens": token_cap,
        "ctx_per_slot": 16384, "n_parallel": slots, "max_tokens": 1024,
    }
    pool = _read(control.directory / "bpool.jsonl")
    assert all(row["max_tokens"] == 1024 and row["ctx_per_slot"] == 16384 for row in pool)


def test_screen_cli_contract(monkeypatch):
    parser = argparse.ArgumentParser()
    bpool.CLI_COMMANDS["screen"](parser)
    defaults = parser.parse_args(["--run-id", "r", "--split", "dev"])
    assert defaults.max_tokens == 4096 and defaults.ctx_per_slot == 16384
    assert defaults.server_url is None
    args = parser.parse_args([
        "--run-id", "r", "--split", "pilot_pool", "--workers", "7",
        "--max-tokens", "1024", "--ctx-per-slot", "16384",
        "--server-url", "http://127.0.0.1:8080",
    ])
    calls = []
    monkeypatch.setattr(
        bpool, "screen",
        lambda run_id, split, **kwargs: calls.append((run_id, split, kwargs)) or {},
    )
    assert args.handler(args) == 0
    assert calls == [("r", "pilot_pool", {
        "workers": 7, "max_tokens": 1024, "ctx_per_slot": 16384,
        "server_url": "http://127.0.0.1:8080",
    })]



@pytest.mark.parametrize("slots", [2, 4])
def test_remote_screen_caps_workers_without_guard_or_gpu_lock(fake_pipeline, monkeypatch, slots):
    control = fake_pipeline
    control.server_url = "http://127.0.0.1:18080"
    control.n_parallel = slots
    monkeypatch.setattr(bpool, "remote_generation_limits", lambda *a, **kw: {
        "n_parallel": slots, "ctx_per_slot": 8192, "workers": min(3, slots),
        "server_props": {"total_slots": slots, "gpu": "remote"},
    })
    monkeypatch.setattr(bpool.common, "gpu_lock", lambda: pytest.fail("Remote screen must not lock the GPU"))
    summary = bpool.screen("fake", "dev", workers=3, server_url=control.server_url)
    assert summary["thermal"] is None
    assert not control.guards
    assert summary["server_url"] == control.server_url
    assert summary["server_props"] == {"total_slots": slots, "gpu": "remote"}
    assert control.servers[0].n_parallel == min(3, slots)
    assert summary["generation"]["n_parallel"] == slots
    assert summary["generation"]["workers"] == min(3, slots)


def _uninterrupted_baseline(control, monkeypatch):
    baseline_dir = control.directory.parent / "baseline"
    x_transcripts = [
        row for row in _read(control.directory / "transcripts.jsonl") if row["model"] == "qwen"
    ]
    create_jsonl(baseline_dir / "transcripts.jsonl", x_transcripts)
    control.directory = baseline_dir
    monkeypatch.setattr(bpool, "runs_dir", lambda run_id: baseline_dir)
    summary = bpool.screen("fake", "dev", workers=control.workers)
    return summary, _read(baseline_dir / "items.jsonl")


def _assert_unique_progress(directory):
    for filename, key in (
        ("bpool.jsonl", bpool._sample_key),
        ("hidden_runs.jsonl", bpool._score_key),
        ("transcripts.jsonl", bpool._transcript_key),
        ("screen_exclusions.jsonl", bpool._exclusion_key),
    ):
        rows = _read(directory / filename)
        assert len(rows) == len({key(row) for row in rows})


def test_mid_sample_interruption_preserves_rows_and_matches_uninterrupted_run(fake_pipeline, monkeypatch):
    control = fake_pipeline
    control.fail_after = 7
    with pytest.raises(RuntimeError, match="interrupted sample request"):
        bpool.screen("fake", "dev", workers=3)
    directory = control.directory
    partial = _read(directory / "bpool.jsonl")
    assert len(partial) == 7
    assert not (directory / "items.jsonl").exists()
    assert not (directory / "screen_summary.json").exists()
    assert not control.active
    assert not control.guards[-1].active
    previous_requests = len(control.requests)
    control.fail_after = None
    summary = bpool.screen("fake", "dev", workers=3)
    items = _read(directory / "items.jsonl")
    stored = {bpool._sample_key(row): row for row in _read(directory / "bpool.jsonl")}
    assert len(stored) == 120
    assert all(stored[bpool._sample_key(row)] == row for row in partial)
    assert {row["seed"] for row in partial}.isdisjoint(
        request["seed"] for request in control.requests[previous_requests:]
    )
    _assert_unique_progress(directory)
    baseline_summary, baseline_items = _uninterrupted_baseline(control, monkeypatch)
    assert items == baseline_items
    assert summary == baseline_summary


@pytest.mark.parametrize("stage", ["a", "bpool", "aprime"])
def test_hidden_progress_resumes_each_stage_without_duplicate_rows(fake_pipeline, monkeypatch, stage):
    control = fake_pipeline
    real_append = JsonlAppender.append
    interrupted = False

    def append(appender, row):
        nonlocal interrupted
        appended = real_append(appender, row)
        if appender.path.name == "hidden_runs.jsonl" and not interrupted:
            current_stage = "aprime" if control.waves else "bpool" if control.active else "a"
            if current_stage == stage:
                interrupted = True
                raise KeyboardInterrupt("interrupted hidden score append")
        return appended

    monkeypatch.setattr(JsonlAppender, "append", append)
    with pytest.raises(KeyboardInterrupt, match="interrupted hidden score append"):
        bpool.screen("fake", "dev", workers=3)
    directory = control.directory
    assert interrupted
    assert not (directory / "items.jsonl").exists()
    assert not control.active
    summary = bpool.screen("fake", "dev", workers=3)
    items = _read(directory / "items.jsonl")
    _assert_unique_progress(directory)
    baseline_summary, baseline_items = _uninterrupted_baseline(control, monkeypatch)
    assert items == baseline_items
    assert summary == baseline_summary


def test_partial_build_wave_resumes_without_rebuilding_completed_transcripts(fake_pipeline, monkeypatch):
    control = fake_pipeline
    control.fail_build_after = 2
    with pytest.raises(KeyboardInterrupt, match="interrupted partial build wave"):
        bpool.screen("fake", "dev", workers=3)
    directory = control.directory
    partial = [row for row in _read(directory / "transcripts.jsonl") if row["model"] == "ministral"]
    assert len(partial) == 2
    assert not (directory / "items.jsonl").exists()
    summary = bpool.screen("fake", "dev", workers=3)
    items = _read(directory / "items.jsonl")
    _assert_unique_progress(directory)
    baseline_summary, baseline_items = _uninterrupted_baseline(control, monkeypatch)
    assert items == baseline_items
    assert summary == baseline_summary


def test_screen_recovers_truncated_progress_tails(fake_pipeline):
    control = fake_pipeline
    control.fail_wave = 1
    with pytest.raises(RuntimeError, match="interrupted build wave"):
        bpool.screen("fake", "dev", workers=3)
    for name in ("transcripts.jsonl", "bpool.jsonl", "hidden_runs.jsonl", "screen_exclusions.jsonl"):
        with (control.directory / name).open("ab") as handle:
            handle.write(b'{"interrupted":')
    assert bpool.screen("fake", "dev", workers=3)["n_items"] == 2
    _assert_unique_progress(control.directory)


def test_screen_caps_sandbox_and_build_workers(fake_pipeline):
    control = fake_pipeline
    control.workers = 8
    control.n_parallel = 4
    assert bpool.screen("fake", "dev", workers=100)["n_items"] == 2


def test_hidden_score_many_caps_workers_and_checkpoints_batches(tmp_path, monkeypatch):
    calls = []

    def run_many(jobs, *, workers):
        assert workers == 8
        calls.append(len(jobs))
        return [_result(*job) for job in jobs]

    monkeypatch.setattr(sandbox, "run_many", run_many)
    problem = _problem("p")
    with JsonlAppender(tmp_path / "hidden_runs.jsonl", key=bpool._score_key) as cache:
        rows = bpool.hidden_score_many(
            [(problem, _code(index, str(index))) for index in range(19)], cache, workers=50,
        )
    assert len(rows) == 19
    assert calls == [8, 8, 3]
