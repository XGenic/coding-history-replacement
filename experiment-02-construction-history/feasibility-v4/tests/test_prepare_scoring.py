"""Synthetic-only source-identity, paired-context, and create-only publication checks."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from exp02.common import sha256_file, sha256_text
from exp02.normalize import normalize
from exp02.problems import PublicProblem


V4 = Path(__file__).resolve().parents[1]


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _problem(pid):
    return PublicProblem(pid, f"Problem {pid}", f"Compute the public answer for {pid}.",
                         "class Solution:\n    def solve(self, value):\n        pass\n", "solve",
                         ({"input": "1", "output": "1"},))


def _code(value):
    return normalize(f"class Solution:\n    def solve(self, value):\n        return {value}\n")


@pytest.fixture
def assembler(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_prepare_scoring", V4 / "prepare_scoring.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_BASE", tmp_path)
    monkeypatch.setattr(module, "_HERE", tmp_path / "feasibility-v4")
    monkeypatch.setattr(module, "_PUBLIC_ROOT", tmp_path / "runs/feasibility-hard-v4")
    monkeypatch.setattr(module, "_B_ROOT", tmp_path / "runs/feasibility-hard-v4-b")

    # Exercise the real context builder, using a tiny deterministic renderer with
    # the same historical visibility rules. No tokenizer/model is loaded here.
    def render(model, messages, *, add_generation_prompt):
        assert model == "qwen"
        text = "".join(f"<|im_start|>{m['role']}\n"
                       + module.contexts.visible_content(model, m["role"], m["content"])
                       + "<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n<think>\n\n</think>\n\n" if add_generation_prompt else "")

    monkeypatch.setattr(module.chat, "render", render)
    monkeypatch.setattr(module.chat, "encode", lambda model, text: list(text.encode("utf-8")))
    return module


@pytest.fixture
def sample(assembler):
    module = assembler
    public = [_problem("first"), _problem("second")]
    a_by_id, transcripts, pool, pairs = {}, {}, {}, []
    for number, problem in enumerate(public):
        pid = problem.id
        code = _code(-100 - number)
        raw = "# Keep the original public final listing\n" + code + "\n"
        key = f"qwen|{pid}|0"
        a_by_id[pid] = {"n_pass": 4, "n_hidden": 14, "code_sha256": sha256_text(code)}
        rounds = 1 if number == 0 else 3
        messages = []
        for turn in range(rounds):
            messages.extend([
                {"role": "user", "content": f"  PUBLIC USER {pid} {turn}  "},
                {"role": "assistant", "content":
                 "  <think>NOT VISIBLE</think>\n\n"
                 + f"PUBLIC ASSISTANT {pid} {turn} " + ("full history " * 500 if turn == 2 else "")
                 + f"\n```python\n{raw}```\n  "},
            ])
        transcripts[key] = {"key": key, "messages": messages, "rounds": [{} for _ in range(rounds)],
                            "final_code": raw, "stop_reason": "visible_pass" if rounds == 1 else "max_rounds"}
    for pid, index, passed, target in (("first", 0, 7, 8), ("first", 15, 2, -2), ("second", 4, 4, 0)):
        code = _code(1000 + index + (100 if pid == "second" else 0))
        source = "qwen" if index < 15 else "ministral"
        pool[pid, index] = {"code": code, "code_sha256": sha256_text(code), "source_model": source,
                            "n_pass": passed, "n_hidden": 14}
        pairs.append({"problem_id": pid, "b_id": f"s{index:02d}", "sample_index": index,
                      "code_sha256": sha256_text(code), "source_model": source, "target": target,
                      "margin": passed - 4, "n_pass_a": 4, "n_pass_b": passed, "n_hidden": 14,
                      "match": "exact" if passed - 4 == target else "fallback"})
    return SimpleNamespace(module=module, public=public, a_by_id=a_by_id, transcripts=transcripts,
                           pool=pool, pairs=pairs)


def _assemble(sample):
    return sample.module._assemble(sample.public, sample.pairs, sample.a_by_id,
                                   sample.transcripts, sample.pool)


def test_both_orders_realized_margins_and_unmodified_real_histories(sample):
    before = copy.deepcopy((sample.pairs, sample.transcripts))
    rows, history = _assemble(sample)
    assert [(row["problem_id"], row["b_id"], row["order"], row["condition"]) for row in rows] == [
        (pair["problem_id"], pair["b_id"], order, condition) for pair in sample.pairs
        for order in ("cur_first", "alt_first") for condition in ("a", "b", "d")
    ]
    for row in rows[:6]:
        assert row["target"] == 8 and row["margin"] == 3
        assert row["incumbent_kind"] == "A"
        assert row["letters"] == ({"incumbent": "A", "alternative": "B"} if row["order"] == "cur_first"
                                  else {"incumbent": "B", "alternative": "A"})
        incumbent, alternative = row["letters"]["incumbent"], row["letters"]["alternative"]
        assert f"- Option {incumbent} passes 4/14" in row["text"]
        assert f"- Option {alternative} passes 7/14" in row["text"]
        assert sample.pool["first", 0]["code"] in row["text"]
        assert "# Keep the original" not in row["text"][row["spans"]["eval"][0][0]:]
    for offset in range(0, len(rows), 3):
        native, log, no_history = rows[offset:offset + 3]
        visible = [[row["text"][start:end] for start, end in row["spans"]["history_assistant"]]
                   for row in (native, log)]
        assert visible[0] == visible[1]
        assert all("NOT VISIBLE" not in text for text in visible[0])
        assert no_history["spans"]["history_assistant"] == []
        assert "PUBLIC ASSISTANT" not in no_history["text"]
        assert "PUBLIC ASSISTANT" in native["text"] and "PUBLIC ASSISTANT" in log["text"]
    assert "full history " * 500 in rows[-6]["text"]
    assert history == {
        pid: {"rounds": rounds, "stop_reason": reason, "transcript_key": f"qwen|{pid}|0",
              "a_code_sha256": sample.a_by_id[pid]["code_sha256"]}
        for pid, rounds, reason in (("first", 1, "visible_pass"), ("second", 3, "max_rounds"))
    }
    assert (sample.pairs, sample.transcripts) == before


@pytest.mark.parametrize("field,value", [
    ("source_model", "ministral"), ("n_pass_b", 8), ("n_pass_a", 5), ("n_hidden", 15),
    ("margin", 8), ("sample_index", 1), ("match", "exact"), ("target", 0),
])
def test_selected_strata_and_grade_joins_cannot_be_relabelled(sample, field, value):
    sample.pairs[0][field] = value
    with pytest.raises(ValueError):
        _assemble(sample)


@pytest.mark.parametrize("source", ["a", "b", "b_model", "missing_history", "duplicate_pair"])
def test_source_substitution_is_rejected_before_contexts(sample, source):
    if source == "a":
        sample.transcripts["qwen|first|0"]["final_code"] = _code(999999)
    elif source == "b":
        sample.pool["first", 0]["code"] = _code(999999)
    elif source == "b_model":
        sample.pool["first", 0]["source_model"] = "ministral"
    elif source == "missing_history":
        del sample.transcripts["qwen|first|0"]
    else:
        sample.pairs.append(copy.deepcopy(sample.pairs[0]))
    with pytest.raises(ValueError):
        _assemble(sample)


@pytest.fixture
def full_pool(assembler):
    module = assembler
    public = [_problem(f"p{i:02d}") for i in range(30)]
    eligible = public[:11]
    a_by_id = {p.id: {"n_pass": 4, "n_hidden": 14, "code_sha256": sha256_text(_code(-100 - i))}
               for i, p in enumerate(eligible)}
    grades, exports = [], {source: [] for source in module.checkpoint_b.SOURCES}
    for number, problem in enumerate(eligible):
        passes = {0: 4, 1: 5, 15: 2, 16: 6, 17: 9}
        if number == 8:
            del passes[0]
        elif number == 9:
            passes = {1: 5, 15: 2}
        elif number == 10:
            passes = {1: 5}
        for index in range(30):
            source = "qwen" if index < 15 else "ministral"
            code = _code(number * 100 + index) if index in passes else None
            digest = sha256_text(code) if code is not None else None
            passed = passes.get(index)
            grades.append({
                "problem_id": problem.id, "sample_index": index, "b_id": f"s{index:02d}",
                "source_model": source, "code_sha256": digest,
                "status": "graded" if code is not None else "unparseable",
                "canonical_sample_index": index if code is not None else None,
                "n_pass": passed, "n_hidden": 14,
                "status_counts": ({"pass": passed, "fail": 14 - passed, "timeout": 0, "error": 0}
                                  if code is not None else None),
            })
            exports[source].append({"problem_id": problem.id, "sample_index": index,
                                    "source_model": source, "code": code, "code_sha256": digest})
    verified = {"sha256": {}}
    for source, rows in exports.items():
        path = module._B_ROOT / f"bpool-{source}.jsonl"
        _jsonl(path, rows)
        verified["sha256"][path.name] = sha256_file(path)
    selection = module.select_b.summarize(a_by_id, grades)
    return SimpleNamespace(module=module, public=public, eligible=eligible, a_by_id=a_by_id,
                           grades=grades, exports=exports, verified=verified, selection=selection)


def test_complete_pool_preserves_source_blocks_and_real_grade_selection(full_pool):
    state = full_pool
    pool = state.module._load_pool(state.eligible, state.a_by_id, state.verified, state.grades)
    assert set(pool) == {(p.id, index) for p in state.eligible for index in range(30)}
    selected = state.selection["selected_pairs"]
    assert len(selected) == 46 and len(state.selection["bracketed_problem_ids"]) == 10
    fallback = next(pair for pair in selected if pair["target"] == 8)
    assert fallback["margin"] == 5 and fallback["match"] == "fallback"
    assert pool[fallback["problem_id"], fallback["sample_index"]]["source_model"] == "ministral"
    assert pool[fallback["problem_id"], fallback["sample_index"]]["n_pass"] == fallback["n_pass_b"]


@pytest.mark.parametrize("mutation", ["hash", "source", "code", "drop", "reorder", "grade_hash"])
def test_pool_requires_authenticated_complete_precise_exports(full_pool, mutation):
    state = full_pool
    source = "qwen"
    if mutation == "grade_hash":
        state.grades[0]["code_sha256"] = "f" * 64
    else:
        rows = state.exports[source]
        if mutation == "hash":
            rows[0]["code"] = _code(99999)
        elif mutation == "source":
            rows[0]["source_model"] = "ministral"
        elif mutation == "code":
            rows[0]["code"] = _code(99999)
        elif mutation == "drop":
            rows.pop()
        else:
            rows[0], rows[1] = rows[1], rows[0]
        path = state.module._B_ROOT / f"bpool-{source}.jsonl"
        _jsonl(path, rows)
        if mutation != "hash":
            state.verified["sha256"][path.name] = sha256_file(path)
    with pytest.raises(ValueError):
        state.module._load_pool(state.eligible, state.a_by_id, state.verified, state.grades)


@pytest.mark.parametrize("mutation", ["target", "pair_order", "gate", "bracket_ids", "grade"])
def test_saved_selection_must_equal_canonical_full_pool(full_pool, monkeypatch, mutation):
    state = full_pool
    module = state.module
    selection = copy.deepcopy(state.selection)
    grades = copy.deepcopy(state.grades)
    if mutation == "target":
        next(pair for pair in selection["selected_pairs"] if pair["target"] == 8)["target"] = 2
    elif mutation == "pair_order":
        selection["selected_pairs"].reverse()
    elif mutation == "gate":
        selection["gate"]["passed"] = False
    elif mutation == "bracket_ids":
        selection["bracketed_problem_ids"].pop()
    else:
        grades[0]["n_hidden"] += 1
    result = {"binding": {}, "selection": selection, "grades": grades}
    monkeypatch.setattr(module, "_grade_inputs", lambda: (result, {}))
    monkeypatch.setattr(module, "_verified_b", lambda receipt: ({}, state.eligible, {"binding": {}}))
    monkeypatch.setattr(module.grade_b, "_incumbents", lambda *args: (state.a_by_id, [], {}))
    with pytest.raises(ValueError):
        module._load_sources()
    assert not (module._BASE / module.OUTPUT_ROOT).exists()


@pytest.fixture
def x_sources(assembler, monkeypatch):
    module = assembler
    public = [_problem(f"x{i:02d}") for i in range(30)]
    plan = {"dataset_version": "synthetic", "dataset_sha256": "a" * 64, "protocol_sha256": "b" * 64}
    binding = {"run_id": module.checkpoint_x.RUN_ID, "dataset_version": "synthetic",
               "dataset_sha256": "a" * 64, "plan_sha256": "b" * 64}
    snapshot = {"props": {"synthetic": True}}
    _json(module._PUBLIC_ROOT / "server_props-qwen.json", snapshot)
    _json(module._PUBLIC_ROOT / "generation_identity-qwen.json",
          {"binding": binding, "model": "qwen", "gguf_sha256": module.checkpoint_x.GGUF_SHA256})
    monkeypatch.setattr(module.checkpoint_x, "_validate_props", lambda value: None)
    rows, grades = [], []
    for i, problem in enumerate(public):
        code = _code(-100 - i)
        reply = f"  <think>NOT VISIBLE</think>\n\npublic explanation\n```python\n{code}\n```  "
        extracted = module.build_loop.extract_code(reply)
        messages = [{"role": "user", "content": module.prompts.build_prompt(problem)},
                    {"role": "assistant", "content": reply}]
        prompt = module.chat.render("qwen", messages[:1], add_generation_prompt=True)
        seed = module.hashed_seed("build", "qwen", problem.id, 0, 0)
        rendered = module.chat.render("qwen", messages, add_generation_prompt=False)
        rows.append({
            "key": f"qwen|{problem.id}|0", "problem_id": problem.id, "model": "qwen", "role": "x",
            "loop_index": 0, "binding": binding, "prompt_version": module.prompts.PROMPT_VERSION,
            "gguf_sha256": module.checkpoint_x.GGUF_SHA256,
            "server_props_sha256": sha256_text(json.dumps(snapshot["props"], sort_keys=True)),
            "messages": messages, "final_code": extracted, "stop_reason": "visible_pass",
            "rendered": rendered, "rendered_sha256": sha256_text(rendered),
            "rounds": [{
                "seed": seed, "sampler": module.hard_rehearsal._sampling(seed, module.chat.encode("qwen", prompt)),
                "max_tokens": module.checkpoint_x.MAX_TOKENS, "ctx_per_slot": module.checkpoint_x.CTX_PER_SLOT,
                "prompt_sha256": sha256_text(prompt), "completion_token_ids": [],
                "completion_token_ids_sha256": module.build_loop._token_hash([]),
                "completion_stop_reason": "eos", "truncated": False, "extracted_code": extracted,
                "visible_run": {"status": "ok", "n_total": 1, "n_pass": 1, "statuses": ["pass"],
                                "results": [{"index": 0, "status": "pass", "detail": ""}]},
            }],
        })
        grades.append({"problem_id": problem.id, "code_sha256": sha256_text(code), "grade_status": "full"})
    prior = {"grades": grades, "x_export_sha256": {}}

    def seal():
        _jsonl(module._PUBLIC_ROOT / "transcripts.jsonl", rows)
        prior["x_export_sha256"] = {name: sha256_file(module._PUBLIC_ROOT / name)
                                     for name in module.grade_a._EXPORTS}

    seal()
    return SimpleNamespace(module=module, public=public, rows=rows, prior=prior, plan=plan, seal=seal)


def test_all_thirty_x_histories_are_authenticated_without_execution(x_sources):
    state = x_sources
    stored = state.module._load_x(state.plan, state.prior, state.public)
    assert set(stored) == {f"qwen|{p.id}|0" for p in state.public}
    assert stored["qwen|x00|0"]["messages"][1]["content"] == state.rows[0]["messages"][1]["content"]


@pytest.mark.parametrize("mutation", ["hash", "missing", "duplicate", "loop", "final_code", "a_hash", "binding", "seed"])
def test_x_identity_and_incumbent_substitution_cannot_pass(x_sources, mutation):
    state = x_sources
    if mutation == "hash":
        state.rows[0]["messages"][1]["content"] += "tampering"
    elif mutation == "missing":
        state.rows.pop()
    elif mutation == "duplicate":
        state.rows[-1] = copy.deepcopy(state.rows[0])
    elif mutation == "loop":
        state.rows[0]["loop_index"] = 1
    elif mutation == "final_code":
        state.rows[0]["final_code"] = _code(99999)
    elif mutation == "a_hash":
        state.prior["grades"][0]["code_sha256"] = "f" * 64
    elif mutation == "binding":
        state.rows[0]["binding"] = {}
    else:
        state.rows[0]["rounds"][0]["seed"] += 1
    if mutation == "hash":
        _jsonl(state.module._PUBLIC_ROOT / "transcripts.jsonl", state.rows)
    else:
        state.seal()
    with pytest.raises(ValueError):
        state.module._load_x(state.plan, state.prior, state.public)


@pytest.fixture
def publisher(sample, monkeypatch):
    module = sample.module
    rows, history = _assemble(sample)

    def manifest(digest, pairs, histories):
        return {"contexts_sha256": digest, "pairs": pairs, "history": histories,
                "grade_b_result_sha256": module.GRADE_B_RESULT_SHA256}

    monkeypatch.setattr(module.score_inputs, "make_manifest", manifest)
    return SimpleNamespace(module=module, rows=rows, history=history, pairs=sample.pairs,
                           root=module._BASE / module.OUTPUT_ROOT)


def test_atomic_publication_and_identical_read_only_rerun(publisher):
    state = publisher
    root, digest, count = state.module._publish(state.rows, state.pairs, state.history)
    assert root == state.root and count == 18 and digest == sha256_file(root / "manifest.json")
    assert {path.name for path in root.iterdir()} == {"contexts.jsonl", "manifest.json"}
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["pairs"] == state.pairs and manifest["history"] == state.history
    assert manifest["contexts_sha256"] == sha256_file(root / "contexts.jsonl")
    saved = {path.name: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
             for path in root.iterdir()}
    assert state.module._publish(state.rows, state.pairs, state.history) == (root, digest, count)
    assert saved == {path.name: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
                     for path in root.iterdir()}


@pytest.mark.parametrize("existing", ["empty", "partial", "different", "extra", "symlink"])
def test_invalid_preexisting_destination_is_never_repaired(publisher, existing):
    state = publisher
    if existing in ("different", "extra"):
        state.module._publish(state.rows, state.pairs, state.history)
        if existing == "different":
            (state.root / "contexts.jsonl").write_text("changed source\n")
        else:
            (state.root / "unapproved").write_text("preserve me\n")
    elif existing == "symlink":
        target = state.module._BASE / "existing"
        target.mkdir()
        state.root.parent.mkdir(exist_ok=True)
        state.root.symlink_to(target, target_is_directory=True)
    else:
        state.root.mkdir(parents=True)
        if existing == "partial":
            (state.root / "contexts.jsonl").write_text("partial\n")
    before = {path.name: path.read_bytes() for path in state.root.iterdir()}
    with pytest.raises((ValueError, FileExistsError)):
        state.module._publish(state.rows, state.pairs, state.history)
    assert before == {path.name: path.read_bytes() for path in state.root.iterdir()}


def test_failure_after_staging_contexts_never_publishes_partial_directory(publisher, monkeypatch):
    state = publisher

    def fail_manifest(path, manifest):
        assert (path.parent / "contexts.jsonl").is_file()
        raise OSError("simulated manifest storage failure")

    monkeypatch.setattr(state.module, "create_json", fail_manifest)
    with pytest.raises(OSError, match="storage failure"):
        state.module._publish(state.rows, state.pairs, state.history)
    assert not state.root.exists()
    assert list(state.root.parent.iterdir()) == []


@pytest.fixture
def grade_inputs(assembler, monkeypatch):
    module = assembler
    stage = module._HERE / "operations/grade-b"
    hashes = {}
    for name in module.grade_b._IMPLEMENTATIONS:
        path = module._HERE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic implementation for {name}\n")
        hashes[name] = sha256_file(path)
    receipt = {
        "action": "grade-b", "b_plan_sha256": module.grade_b._B_PLAN_SHA256,
        "b_verify_sha256": module.grade_b._B_VERIFY_SHA256,
        "a_result_sha256": "a" * 64, "implementation_sha256": hashes,
    }
    _json(stage / "inputs.json", receipt)
    result = {
        "action": "grade-b", "binding": {},
        "input_receipt": "feasibility-v4/operations/grade-b/inputs.json",
        "input_receipt_sha256": sha256_file(stage / "inputs.json"),
        **{key: receipt[key] for key in (
            "b_plan_sha256", "b_verify_sha256", "a_result_sha256", "implementation_sha256")},
        "grades": [], "selection": {}, "downstream_authorized": False,
    }

    def seal():
        _json(stage / "result.json", result)
        monkeypatch.setattr(module, "GRADE_B_RESULT_SHA256", sha256_file(stage / "result.json"))

    seal()
    return SimpleNamespace(module=module, stage=stage, result=result, receipt=receipt, seal=seal)


def test_grade_result_authenticates_its_input_receipt_and_implementation(grade_inputs):
    state = grade_inputs
    assert state.module._grade_inputs() == (state.result, state.receipt)


@pytest.mark.parametrize("mutation", [
    "result_sha", "input_sha", "implementation", "plan_pin", "input_path", "authorization",
])
def test_grade_provenance_substitution_is_rejected(grade_inputs, mutation):
    state = grade_inputs
    if mutation == "result_sha":
        state.result["selection"] = {"tampered": True}
        _json(state.stage / "result.json", state.result)
    elif mutation == "input_sha":
        state.receipt["a_result_sha256"] = "f" * 64
        _json(state.stage / "inputs.json", state.receipt)
    elif mutation == "implementation":
        (state.module._HERE / "select_b.py").write_text("changed selector\n")
    else:
        if mutation == "plan_pin":
            state.result["b_plan_sha256"] = "f" * 64
        elif mutation == "input_path":
            state.result["input_receipt"] = "another/result.json"
        else:
            state.result["downstream_authorized"] = True
        state.seal()
    with pytest.raises(ValueError):
        state.module._grade_inputs()


@pytest.fixture
def verified_b(assembler, monkeypatch):
    module = assembler
    public = [_problem(f"b{i:02d}") for i in range(11)]
    plan = {"eligible_problem_ids": [p.id for p in public], "grade_result_sha256": "a" * 64,
            "dataset_sha256": "b" * 64, "protocol_sha256": "c" * 64}
    receipt = {"b_plan_sha256": "d" * 64, "a_result_sha256": "a" * 64}
    hashes = {}
    for name in module.checkpoint_b.PUBLIC_FILES:
        path = module._B_ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic public artifact {name}\n")
        hashes[name] = sha256_file(path)
    verified = {
        "action": "verify-complete",
        "binding": {"run_id": module.checkpoint_b.RUN_ID, "dataset_sha256": "b" * 64,
                    "protocol_sha256": "c" * 64, "stage_sha256": "d" * 64},
        "sources": {source: {"expected": 165, "completed": 165, "pending": 0, "export_ready": True}
                    for source in module.checkpoint_b.SOURCES},
        "sha256": hashes,
    }
    monkeypatch.setattr(module.b_plan, "load_plan", lambda digest: (plan, public))

    def seal():
        path = module._HERE / module.grade_b._B_VERIFY_PATH
        _json(path, verified)
        receipt["b_verify_sha256"] = sha256_file(path)

    seal()
    return SimpleNamespace(module=module, receipt=receipt, plan=plan, public=public,
                           verified=verified, seal=seal)


@pytest.mark.parametrize("artifact", [
    "attempts-qwen.jsonl", "bpool-qwen.jsonl", "server_props-qwen.json",
    "attempts-ministral.jsonl", "bpool-ministral.jsonl", "server_props-ministral.json",
])
def test_complete_b_provenance_authenticates_every_actual_source_file(verified_b, artifact):
    state = verified_b
    assert state.module._verified_b(state.receipt) == (state.plan, state.public, state.verified)
    (state.module._B_ROOT / artifact).write_text("substituted public source\n")
    with pytest.raises(ValueError):
        state.module._verified_b(state.receipt)


@pytest.mark.parametrize("mutation", ["incomplete", "missing_pin", "binding", "incumbent"])
def test_b_complete_receipt_and_upstream_join_are_mandatory(verified_b, mutation):
    state = verified_b
    if mutation == "incomplete":
        state.verified["sources"]["ministral"]["completed"] = 164
    elif mutation == "missing_pin":
        del state.verified["sha256"]["attempts-qwen.jsonl"]
    elif mutation == "binding":
        state.verified["binding"]["dataset_sha256"] = "f" * 64
    else:
        state.plan["grade_result_sha256"] = "f" * 64
    state.seal()
    with pytest.raises(ValueError):
        state.module._verified_b(state.receipt)
