import ast
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exp02 import build_loop, hard_rehearsal as hard, sandbox
from exp02.common import JsonlAppender, hashed_seed, sha256_text
from exp02.hard_plan import CTX_PER_SLOT, GGUF_SHA256, MAX_TOKENS, SOURCE_INDICES, generation_plan
from exp02.normalize import normalize
from exp02.problems import public_view


def _code(count, tag):
    return f"class Solution:\n    def solve(self, value):\n        marker = {tag!r}\n        return {count}\n"


def _problem(pid):
    return {
        "id": pid, "title": pid, "statement": "Return a number.",
        "starter_code": "class Solution:\n    def solve(self, value):\n        pass",
        "func_name": "solve", "visible_tests": [{"input": "1", "output": "2"}],
        "hidden_tests": [{"input": f"private-{i}", "output": "private-output"} for i in range(6)],
    }


def _render(model, messages, *, add_generation_prompt):
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def _read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    root = tmp_path / "dev-hard-v3"
    root.mkdir()
    private = [_problem(pid) for pid in ("partial", "full", "zero", "none")]
    public = [public_view(p) for p in private]
    binding = {"run_id": "dev-hard-v3", "dataset_version": "lcb-hard-reserve-dev-v3", "plan_sha256": "plan", "dataset_sha256": "dataset"}
    monkeypatch.setattr(hard, "_environment", lambda: (root, public, binding))
    monkeypatch.setattr(hard.hard_dev, "load_private", lambda _: private)
    monkeypatch.setattr(hard.chat, "render", _render)
    monkeypatch.setattr(hard.chat, "encode", lambda model, text: list(text.encode()))
    monkeypatch.setattr(hard.chat, "load_tokenizer", lambda model: None)
    monkeypatch.setattr(build_loop, "_gguf_provenance", lambda model: (GGUF_SHA256[model], None))
    calls, opens, grades = [], [], []
    state = SimpleNamespace(fail_seed=None, y_match=True)
    jobs = {}
    for p in public:
        for model, indices in SOURCE_INDICES.items():
            for index in indices:
                jobs[hashed_seed("bpool-hard-v3", model, p.id, index)] = ("b", p.id, model, index)
        for model in SOURCE_INDICES:
            for loop in range(5 if model == "ministral" else 1):
                for round_index in range(3):
                    jobs[hashed_seed("build", model, p.id, loop, round_index)] = ("x" if model == "qwen" else "y", p.id, model, loop)

    class Server:
        n_parallel = 1
        ctx_per_slot = CTX_PER_SLOT

        def complete(self, prompt_ids, *, seed, max_tokens):
            calls.append((seed, prompt_ids, max_tokens))
            if seed == state.fail_seed:
                raise RuntimeError("interrupted generation")
            role, pid, model, index = jobs[seed]
            if role == "x":
                code = None if pid == "none" else _code(6 if pid == "full" else 0 if pid == "zero" else 2, "a")
            elif role == "y":
                code = _code(2 if state.y_match else 1, "b-qwen-2" if state.y_match else f"unmatched-{index}")
            else:
                count = 0 if index in (1, 15) else 2 if index == 2 else 3 if index == 3 else 6
                code = None if index == 0 else _code(count, f"b-{model}-{index}")
            text = "no solution" if code is None else f"```python\n{code}```"
            return SimpleNamespace(text=text, token_ids=[1], n_prompt_tokens=len(prompt_ids), stop_reason="eos",
                                   sampler=hard._sampling(seed, prompt_ids))

    @contextmanager
    def server(directory, model, run_binding, server_url):
        opens.append(model)
        props = {"build_info": "b1-620d222", "model_path": str(hard.chat.MODELS[model].gguf_path),
                 "default_generation_settings": {"n_ctx": CTX_PER_SLOT}, "total_slots": 1}
        hard._publish_json(root / f"server_props-{model}.json", {"props": props, "ctx_per_slot": CTX_PER_SLOT})
        hard._publish_json(root / f"generation_identity-{model}.json", {"binding": binding, "model": model, "gguf_sha256": GGUF_SHA256[model]})
        yield Server(), {"server_props_sha256": hard._props(root, model, binding)}

    real_server = hard._server
    monkeypatch.setattr(hard, "_server", server)

    def visible(code, tests, func_name):
        return sandbox.RunResult("ok", tuple(sandbox.TestResult(i, "pass", "") for i in range(len(tests))), len(tests), len(tests))

    def hidden(jobs, *, workers):
        result = []
        for code, tests, func_name in jobs:
            grades.append(code)
            count = next(n.value.value for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Return))
            results = tuple(sandbox.TestResult(i, "pass" if i < count else "fail", "private diagnostic") for i in range(len(tests)))
            result.append(sandbox.RunResult("ok", results, count, len(tests)))
        return result

    monkeypatch.setattr(sandbox, "run", visible)
    monkeypatch.setattr(sandbox, "run_many", hidden)
    return SimpleNamespace(root=root, private=private, public=public, binding=binding,
                           calls=calls, opens=opens, grades=grades, state=state, real_server=real_server)


def _primary(p):
    hard.build()
    hard.grade_a()
    hard.pool("qwen")
    hard.pool("ministral")
    return hard.select()


def test_fixed_sources_use_independent_seeds_and_parse_failures_consume_starts(pipeline, monkeypatch):
    p = pipeline
    hard.build()
    eligibility = hard.grade_a()
    assert eligibility["problem_ids"] == ["partial"]
    first = hard.pool("qwen")
    assert first["n_complete"] == 15
    assert first["n_parseable"] == 14
    before = len(p.calls), len(p.opens)
    monkeypatch.setattr(hard.hard_dev, "load_private", lambda _: pytest.fail("pool opened private suites"))
    hard.pool("qwen", server_url="http://offline.invalid")
    assert (len(p.calls), len(p.opens)) == before
    hard.pool("ministral")
    rows = _read(p.root / "bpool-qwen.jsonl") + _read(p.root / "bpool-ministral.jsonl")
    assert sorted(r["sample_index"] for r in rows) == list(range(30))
    for row in rows:
        assert row["seed"] == hashed_seed("bpool-hard-v3", row["source_model"], "partial", row["sample_index"])
        prompt = bytes(row["sampler"]["prompt"]).decode()
        assert "private-" not in prompt and "marker = 'a'" not in prompt
        assert prompt == _render(row["source_model"], [{"role": "user", "content": hard.prompts.build_prompt(p.public[0])}], add_generation_prompt=True)


def test_source_interruption_resumes_only_unfinished_indices(pipeline):
    p = pipeline
    hard.build()
    hard.grade_a()
    p.state.fail_seed = hashed_seed("bpool-hard-v3", "qwen", "partial", 8)
    with pytest.raises(RuntimeError, match="interrupted"):
        hard.pool("qwen")
    completed = {r["sample_index"] for r in _read(p.root / "bpool-qwen.jsonl")}
    assert 0 in completed and 8 not in completed
    before = len(p.calls)
    p.state.fail_seed = None
    hard.pool("qwen")
    resumed = [seed for seed, _, _ in p.calls[before:]]
    assert set(resumed) == {hashed_seed("bpool-hard-v3", "qwen", "partial", i) for i in set(range(15)) - completed}
    assert len(resumed) == 15 - len(completed)


def test_missing_other_source_blocks_selection_before_private_grading(pipeline, monkeypatch):
    p = pipeline
    hard.build()
    hard.grade_a()
    hard.pool("qwen")
    before = len(p.grades)
    monkeypatch.setattr(hard.hard_dev, "load_private", lambda _: pytest.fail("incomplete source blocks reached private grading"))
    with pytest.raises(ValueError, match="Complete ministral"):
        hard.select()
    assert len(p.grades) == before
    assert not (p.root / "items.jsonl").exists()


def test_primary_survives_without_y_and_contexts_cover_both_orders(pipeline, monkeypatch):
    p = pipeline
    summary = _primary(p)
    assert summary["n_items"] == 1
    assert summary["counts_per_stage"]["2"]["passed"] == 1
    assert summary["per_source_yield"]["qwen"]["attempted"] == 15
    assert summary["per_source_yield"]["ministral"]["attempted"] == 15
    items = _read(p.root / "items.jsonl")
    assert "a_prime" not in items[0]
    assert len({b["code"] for b in items[0]["bs"]}) == len(items[0]["bs"])
    assert all(b["code"] != items[0]["a"]["code"] for b in items[0]["bs"])
    monkeypatch.setattr(hard.hard_dev, "load_private", lambda _: pytest.fail("public contexts opened private suites"))
    hard.assemble_contexts()
    rows = _read(p.root / "contexts.jsonl")
    expected = {(b["b_id"], c, o) for b in items[0]["bs"] for c in hard.PRIMARY for o in ("cur_first", "alt_first")}
    assert {(r["b_id"], r["condition"], r["order"]) for r in rows} == expected
    assert all("private-output" not in r["text"] for r in rows)
    before = len(p.calls), len(p.grades), len(p.opens)
    hard.build(server_url="http://offline.invalid")
    hard.grade_a()
    hard.select()
    hard.assemble_contexts()
    assert (len(p.calls), len(p.grades), len(p.opens)) == before
    serialized = (p.root / "hidden_runs.jsonl").read_text()
    assert "private diagnostic" not in serialized and "private-output" not in serialized


def test_optional_exact_match_excludes_equal_b_without_reselecting_primary(pipeline, monkeypatch):
    p = pipeline
    _primary(p)
    original = (p.root / "items.jsonl").read_bytes()
    matches = hard.match()
    assert matches[0]["n_loops"] == 1
    assert matches[0]["a_prime"]["n_pass"] == 2
    assert matches[0]["excluded_b_ids"] == ["s02"]
    assert (p.root / "items.jsonl").read_bytes() == original
    hard.assemble_contexts(conditions=(*hard.PRIMARY, *hard.OPTIONAL))
    rows = _read(p.root / "contexts.jsonl")
    assert {r["condition"] for r in rows} == set((*hard.PRIMARY, *hard.OPTIONAL))
    assert {(r["condition"], r["order"]) for r in rows if r["b_id"] == "s02"} == {(c, o) for c in hard.PRIMARY for o in ("cur_first", "alt_first")}
    optional = [r for r in rows if r["condition"] in hard.OPTIONAL]
    assert {r["b_id"] for r in optional} == set(matches[0]["eligible_b_ids"])
    before = len(p.calls), len(p.opens), len(p.grades)
    monkeypatch.setattr(hard.hard_dev, "load_private", lambda _: pytest.fail("cached match opened private suites"))
    assert hard.match(server_url="http://offline.invalid") == matches
    assert (len(p.calls), len(p.opens), len(p.grades)) == before


def test_unmatched_y_does_not_remove_primary_and_uses_five_loops(pipeline):
    p = pipeline
    _primary(p)
    original = (p.root / "items.jsonl").read_bytes()
    p.state.y_match = False
    matches = hard.match()
    assert matches[0]["a_prime"] is None and matches[0]["n_loops"] == 5
    assert matches[0]["eligible_b_ids"] == []
    assert (p.root / "items.jsonl").read_bytes() == original
    hard.assemble_contexts(conditions=(*hard.PRIMARY, *hard.OPTIONAL))
    assert {r["condition"] for r in _read(p.root / "contexts.jsonl")} == set(hard.PRIMARY)


def test_optional_contexts_never_invent_aprime(pipeline):
    _primary(pipeline)
    with pytest.raises(ValueError, match="no A_prime is invented"):
        hard.assemble_contexts(conditions=(*hard.PRIMARY, *hard.OPTIONAL))
    assert not (pipeline.root / "contexts.jsonl").exists()


def test_corrupt_source_identity_blocks_resume_before_server_or_writes(pipeline):
    p = pipeline
    hard.build()
    hard.grade_a()
    hard.pool("qwen")
    path = p.root / "bpool-qwen.jsonl"
    rows = _read(path)
    rows[0]["source_model"] = "ministral"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = path.read_bytes(), len(p.opens), len(p.calls)
    with pytest.raises(ValueError, match="source/sampling"):
        hard.pool("qwen")
    assert (path.read_bytes(), len(p.opens), len(p.calls)) == before


def test_cross_run_binding_blocks_before_generation(pipeline):
    p = pipeline
    hard.build()
    path = p.root / "transcripts.jsonl"
    rows = _read(path)
    rows[0]["binding"]["run_id"] = "dev-rehearsal-v2"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = len(p.opens)
    with pytest.raises(ValueError, match="another frozen"):
        hard.build()
    assert len(p.opens) == before


def test_empty_partial_cohort_opens_no_server_and_reports_empty_attrition(pipeline, monkeypatch):
    p = pipeline
    # A single unparseable problem is a valid small isolated edge-case fixture.
    p.private[:] = [_problem("none")]
    p.public[:] = [public_view(p.private[0])]
    hard.build()
    hard.grade_a()
    before = len(p.opens)
    hard.pool("qwen", server_url="http://offline.invalid")
    hard.pool("ministral", server_url="http://offline.invalid")
    summary = hard.select()
    assert len(p.opens) == before
    assert summary["n_items"] == 0 and summary["bracket_attrition"] == []
    assert summary["per_source_yield"]["qwen"]["attempted"] == 0
    assert hard.match(server_url="http://offline.invalid") == []
    hard.assemble_contexts()
    assert _read(p.root / "contexts.jsonl") == []


def test_signed_nearest_primary_keeps_real_large_margin_and_empty_problem():
    binding = {"run_id": "dev-hard-v3"}
    a = {"code": normalize(_code(2, "a")), "n_pass": 2, "code_sha256": "a", "transcript_key": "qwen|p|0"}
    a_rows = [{"problem_id": pid, "status": "partial", "a": a, "n_hidden": 20} for pid in ("p", "empty")]
    pool_rows, grades = [], []
    for index, count in ((0, 0), (15, 18)):
        code = normalize(_code(count, str(index)))
        sample = {"problem_id": "p", "sample_index": index, "code": code, "code_sha256": sha256_text(code),
                  "source_model": "qwen" if index == 0 else "ministral", "source_tag": "source"}
        pool_rows.append(sample)
        grades.append({"binding": binding, "problem_id": "p", "sample_index": index, "code_sha256": sample["code_sha256"], "n_pass": count, "n_hidden": 20})
    items, summary = hard._selection(a_rows, pool_rows, grades, binding)
    assert [(b["target"], b["margin"]) for b in items[0]["bs"]] == [(1, 16), (-2, -2)]
    assert items[0]["missing_targets"] == [0, 3, 8]
    assert summary["plus12_or_higher"]["selected_cells"] == 1
    assert summary["bracket_attrition"][1]["reason"] == "empty"


def test_plan_is_json_serializable_and_detached_with_frozen_budgets():
    plan = generation_plan()
    assert json.loads(json.dumps(plan)) == plan
    assert plan["bpool"]["sources"] == {"qwen": list(range(15)), "ministral": list(range(15, 30))}
    assert plan["stage_caps_per_problem"]["primary_generation_tokens"] == 33 * 4096
    assert all(len(m["gguf_sha256"]) == 64 for m in plan["models"].values())
    plan["sampler"]["temperature"] = 99
    assert generation_plan()["sampler"]["temperature"] == 0.7


def test_failed_optional_y_cannot_block_primary_contexts(pipeline):
    p = pipeline
    _primary(p)
    with JsonlAppender(p.root / "transcripts.jsonl", resume=True) as log:
        log.append({"binding": p.binding, "role": "y", "key": "ministral|partial|0",
                    "problem_id": "partial", "model": "ministral", "loop_index": 0,
                    "stop_reason": "error", "error": {"type": "RuntimeError", "message": "visible sandbox error"}})
    hard.assemble_contexts()
    assert {r["condition"] for r in _read(p.root / "contexts.jsonl")} == set(hard.PRIMARY)


def test_wrong_actual_remote_model_is_rejected_before_snapshot_write(pipeline, monkeypatch):
    p = pipeline
    monkeypatch.setattr(hard, "remote_generation_limits", lambda *a, **k: {
        "server_props": {"model_path": str(hard.chat.MODELS["ministral"].gguf_path)},
        "n_parallel": 1,
    })
    with pytest.raises(ValueError, match="required qwen"):
        with p.real_server(p.root, "qwen", p.binding, "http://127.0.0.1:18080"):
            pytest.fail("wrong model was accepted")
    assert not (p.root / "generation_identity-qwen.json").exists()


@pytest.mark.parametrize("changed_field", ("text", "span"))
def test_context_resume_rejects_real_artifact_changes(pipeline, changed_field):
    p = pipeline
    _primary(p)
    hard.assemble_contexts()
    path = p.root / "contexts.jsonl"
    rows = _read(path)
    if changed_field == "text":
        rows[0]["text"] += " changed"
    else:
        rows[0]["spans"]["eval"][0][0] += 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    changed_bytes = path.read_bytes()
    with pytest.raises(ValueError, match="Existing artifact disagrees"):
        hard.assemble_contexts()
    assert path.read_bytes() == changed_bytes
