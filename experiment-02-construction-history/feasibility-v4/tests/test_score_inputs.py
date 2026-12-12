"""Synthetic public-only scoring handoffs; no model or hidden suite is opened."""

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from exp02 import chat, contexts
from exp02.common import sha256_text
from exp02.normalize import normalize
from exp02.problems import PublicProblem
from exp02.prompts import build_prompt


V4 = Path(__file__).resolve().parents[1]


class CharacterTokenizer:
    is_fast = True

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(char) for char in text]

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        assert not add_special_tokens and return_offsets_mapping
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def _render(_key, messages, *, add_generation_prompt):
    result = "".join(
        f"<|im_start|>{message['role']}\n"
        + contexts.visible_content("qwen", message["role"], message["content"])
        + "<|im_end|>\n"
        for message in messages
    )
    return result + ("<|im_start|>assistant\n<think>\n\n</think>\n\n" if add_generation_prompt else "")


def _code(value):
    return normalize(f"class Solution:\n    def solve(self, value):\n        return value + {value}")


def _publish(state, *, bind_contexts=True):
    module = state.module
    content = b"".join(module.prepare.hard_dev._jsonl_line(row) for row in state.rows)
    (state.root / "contexts.jsonl").write_bytes(content)
    if bind_contexts:
        state.manifest["contexts_sha256"] = hashlib.sha256(content).hexdigest()
    manifest_bytes = module.prepare.hard_dev._json_bytes(state.manifest)
    (state.root / "manifest.json").write_bytes(manifest_bytes)
    state.digest = hashlib.sha256(manifest_bytes).hexdigest()
    return state.digest


def _refresh(state, row):
    row["sha256"] = sha256_text(row["text"])
    row["n_tokens"] = len(chat.encode("qwen", row["text"]))
    row["n_tokens_history"] = len(chat.encode("qwen", row["text"][:row["spans"]["eval"][0][0]]))


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_score_inputs", V4 / "score_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_BASE", tmp_path)
    code = tmp_path / "feasibility-v4"
    code.mkdir()
    for name in ("score_inputs.py", "checkpoint_d.py"):
        (code / name).write_text(f"synthetic public {name}\n")
    tokenizer = CharacterTokenizer()
    monkeypatch.setattr(chat, "load_tokenizer", lambda key: tokenizer if key == "qwen" else pytest.fail("wrong model"))
    monkeypatch.setattr(chat, "render", _render)
    public = [PublicProblem(
        f"problem-{index:02d}", f"Problem {index}", f"Public statement {index} with café λ.",
        "class Solution:\n    def solve(self, value): pass", "solve", (),
    ) for index in range(30)]
    public_calls = []

    def load_public(root, *, expected_sha256):
        assert root == tmp_path / "runs" / "feasibility-hard-v4"
        assert expected_sha256 == module.DATASET_SHA256
        public_calls.append((root, expected_sha256))
        return public

    monkeypatch.setattr(module.prepare, "load_public", load_public)
    pairs, history, rows = [], {}, []
    for index, problem in enumerate(public[:10]):
        a_code = _code(index + 100)
        rounds = index % 3 + 1
        key = f"qwen|{problem.id}|0"
        history[problem.id] = {
            "rounds": rounds, "stop_reason": "max_rounds" if rounds == 3 else "visible_pass",
            "transcript_key": key, "a_code_sha256": sha256_text(a_code),
        }
        messages = []
        for turn in range(rounds):
            messages.extend([
                {"role": "user", "content": build_prompt(problem) if turn == 0 else f"Visible example failed; retry {turn}."},
                {"role": "assistant", "content": f"  <think>private reasoning is stripped</think>\nTry round {turn}.\n```python\n{a_code}\n```  "},
            ])
        alternatives = []
        # Six five-target problems and four four-target problems: all 46 pairs.
        for slot, target in enumerate((0, 1, -2, 2, 8) if index < 6 else (1, -2, 2, 8)):
            sample_index = slot if slot % 2 == 0 else slot + 15
            b_code = _code(200 + index * 10 + slot)
            pair = {
                "problem_id": problem.id, "b_id": f"s{sample_index:02d}", "sample_index": sample_index,
                "code_sha256": sha256_text(b_code), "source_model": "qwen" if sample_index < 15 else "ministral",
                "target": target, "margin": target, "n_pass_a": 4, "n_pass_b": 4 + target,
                "n_hidden": 20, "match": "exact",
            }
            pairs.append(pair)
            alternatives.append({"b_id": pair["b_id"], "target": target, "code": b_code, "n_pass": pair["n_pass_b"]})
        item = {
            "problem_id": problem.id, "n_hidden": 20,
            "a": {"code": a_code, "n_pass": 4, "transcript_key": key}, "bs": alternatives,
        }
        built = contexts.build_contexts(item, problem, {key: {"messages": messages}}, conditions=("a", "b", "d"))
        # JSONL's representation of the builder's character-span tuples.
        for row in built:
            row["spans"] = {name: [list(span) for span in spans] for name, spans in row["spans"].items()}
        rows.extend(built)
    root = tmp_path / "runs" / module.RUN_ID
    root.mkdir(parents=True)
    state = SimpleNamespace(module=module, root=root, rows=rows, pairs=pairs, history=history,
                            public=public, public_calls=public_calls)
    state.manifest = module.make_manifest("0" * 64, pairs, history)
    _publish(state)
    return state


def test_portable_inputs_preserve_complete_public_selection_and_rows(handoff):
    manifest, rows = handoff.module.load_inputs(handoff.digest)
    assert manifest == handoff.manifest
    assert rows == handoff.rows
    assert manifest["pairs"] == handoff.pairs
    assert manifest["history"] == handoff.history
    assert len(rows) == 276
    assert {condition: sum(row["condition"] == condition for row in rows) for condition in ("a", "b", "d")} == {"a": 92, "b": 92, "d": 92}
    assert len({row["problem_id"] for row in rows}) == 10
    assert handoff.public_calls
    assert not (handoff.module._BASE / "data").exists()
    assert not (handoff.root / "transcripts.jsonl").exists()
    assert set(manifest["implementation_sha256"]) == {"feasibility-v4/score_inputs.py", "feasibility-v4/checkpoint_d.py"}
    assert manifest["grade_b_result_sha256"] == "0d6815e9c5980f44744ff3fe36bcd51bbc46ef82778da0f05ce0e3ded8ccdb4f"


@pytest.mark.parametrize("change", ["wrong_stage", "bad_stage", "contexts_bytes", "manifest_bytes", "public_pin", "code_pin", "protocol_pin", "extra_file", "symlink"])
def test_corrupt_or_stale_handoff_fails(handoff, change):
    expected = handoff.digest
    if change == "wrong_stage":
        expected = "f" * 64
    elif change == "bad_stage":
        expected = "F" * 64
    elif change == "contexts_bytes":
        with (handoff.root / "contexts.jsonl").open("ab") as handle:
            handle.write(b"\n")
    elif change == "manifest_bytes":
        with (handoff.root / "manifest.json").open("ab") as handle:
            handle.write(b" ")
    elif change == "public_pin":
        handoff.manifest["dataset_sha256"] = "f" * 64
        expected = _publish(handoff)
    elif change == "protocol_pin":
        handoff.manifest["protocol_sha256"] = "f" * 64
        expected = _publish(handoff)
    elif change == "code_pin":
        (handoff.module._BASE / "feasibility-v4" / "checkpoint_d.py").write_text("changed runtime\n")
    elif change == "extra_file":
        (handoff.root / "scores_a.jsonl").write_text("")
    elif change == "symlink":
        path = handoff.root / "contexts.jsonl"
        target = handoff.root.parent / "relocated.jsonl"
        path.rename(target)
        path.symlink_to(target)
    with pytest.raises((ValueError, FileNotFoundError)):
        handoff.module.load_inputs(expected)


@pytest.mark.parametrize("change", ["pair_private", "history_private", "manifest_private", "row_private", "nested_private"])
def test_public_field_allowlists_reject_rehashed_payloads(handoff, change):
    if change == "pair_private":
        handoff.pairs[0]["hidden_tests"] = [{"input": "not public", "output": "not public"}]
    elif change == "history_private":
        handoff.history[handoff.pairs[0]["problem_id"]]["messages"] = []
    elif change == "manifest_private":
        handoff.manifest["hidden_tests"] = []
    elif change == "row_private":
        handoff.rows[0]["hidden_tests"] = []
    else:
        handoff.rows[0]["history_flags"]["hidden_tests"] = []
    with pytest.raises(ValueError):
        handoff.module.load_inputs(_publish(handoff))


@pytest.mark.parametrize("change", ["foreign_id", "sample", "source", "bid", "a_count", "b_count", "hidden_count", "margin", "target", "match", "pair_order", "pair_missing", "history_rounds", "history_reason", "history_key", "history_missing", "history_code", "boolean_count", "lost_bracket", "nominal_close_only"])
def test_grade_bound_selection_and_actual_history_are_strict(handoff, change):
    pair = handoff.pairs[0]
    record = handoff.history[pair["problem_id"]]
    if change == "foreign_id":
        pair["problem_id"] = "foreign"
    elif change == "sample":
        pair["sample_index"] = 30
    elif change == "source":
        pair["source_model"] = "ministral"
    elif change == "bid":
        pair["b_id"] = "s99"
    elif change == "a_count":
        pair["n_pass_a"] = 0
    elif change == "b_count":
        pair["n_pass_b"] = 21
    elif change == "hidden_count":
        pair["n_hidden"] = 4
    elif change == "margin":
        pair["margin"] = 3
    elif change == "target":
        pair["target"] = 3
    elif change == "match":
        pair["match"] = "fallback"
    elif change == "pair_order":
        handoff.pairs[0], handoff.pairs[1] = handoff.pairs[1], handoff.pairs[0]
    elif change == "pair_missing":
        handoff.pairs.pop()
    elif change == "history_rounds":
        record["rounds"] = 0
    elif change == "history_reason":
        record["stop_reason"] = "max_rounds"
    elif change == "history_key":
        record["transcript_key"] = f"ministral|{pair['problem_id']}|0"
    elif change == "history_missing":
        del handoff.history[pair["problem_id"]]
    elif change == "history_code":
        record["a_code_sha256"] = pair["code_sha256"]
    elif change == "boolean_count":
        pair["n_pass_a"] = True
    elif change == "lost_bracket":
        negative = next(candidate for candidate in handoff.pairs if candidate["margin"] < 0)
        negative.update(margin=0, n_pass_b=4, match="fallback")
    else:
        # All nominal +1/+2 slots remain filled, but none are actual close positives.
        for candidate in handoff.pairs:
            if candidate["margin"] in (1, 2):
                candidate.update(margin=3, n_pass_b=7, match="fallback")
    with pytest.raises(ValueError):
        handoff.module.make_manifest("0" * 64, handoff.pairs, handoff.history)


@pytest.mark.parametrize("change", ["missing", "duplicate", "foreign", "condition", "order", "letters", "incumbent", "target", "version", "hash", "tokens", "history_tokens", "span_type", "span_order", "span_eval", "span_assistant", "native_text", "log_text", "eval_text", "suffix", "flags", "d_history"])
def test_context_corruption_is_rejected_even_with_fresh_stage_digest(handoff, change):
    row = handoff.rows[0]
    if change == "missing":
        handoff.rows.pop()
    elif change == "duplicate":
        handoff.rows[-1] = deepcopy(row)
    elif change == "foreign":
        row["problem_id"] = "outside-original-roster"
    elif change == "condition":
        row["condition"] = "c"
    elif change == "order":
        row["order"] = "one_order_only"
    elif change == "letters":
        row["letters"] = {"incumbent": "B", "alternative": "A"}
    elif change == "incumbent":
        row["incumbent_kind"] = "A_prime"
    elif change == "target":
        row["target"] = 1
    elif change == "version":
        row["eval_prompt_version"] = "stale"
    elif change == "hash":
        row["sha256"] = "f" * 64
    elif change == "tokens":
        row["n_tokens"] += 1
    elif change == "history_tokens":
        row["n_tokens_history"] += 1
    elif change == "span_type":
        row["spans"]["history_assistant"][0][0] = True
    elif change == "span_order":
        row["spans"]["eval"][0].reverse()
    elif change == "span_eval":
        row["spans"]["eval"][0][0] += 1
    elif change == "span_assistant":
        row["spans"]["history_assistant"][0][0] += 1
    elif change == "native_text":
        row["text"] = row["text"].replace("Try round 0", "Spy round 0", 1)
        _refresh(handoff, row)
    elif change == "log_text":
        row = handoff.rows[1]
        row["text"] = row["text"].replace("Try round 0", "Spy round 0", 1)
        _refresh(handoff, row)
    elif change == "eval_text":
        row = handoff.rows[2]
        row["text"] = row["text"].replace("Option A passes 4/20", "Option A passes 5/20")
        _refresh(handoff, row)
    elif change == "suffix":
        row["text"] += " "
        _refresh(handoff, row)
    elif change == "flags":
        before = [candidate["history_flags"].copy() for candidate in handoff.rows]
        handoff.rows[1]["history_flags"] = {**before[1], "trimmed_messages": 0}
        assert handoff.rows[0]["history_flags"] == before[0]
        assert [
            index for index, candidate in enumerate(handoff.rows)
            if candidate["history_flags"] != before[index]
        ] == [1]
    elif change == "d_history":
        row = handoff.rows[2]
        row["spans"]["history_assistant"] = [[0, 1]]
    with pytest.raises(ValueError):
        handoff.module.load_inputs(_publish(handoff))


@pytest.mark.parametrize("change", ["counts", "code"])
def test_normalized_listing_hashes_and_bound_grade_counts_are_checked(handoff, change):
    # Alter every a/b/d cell consistently, so shared-eval comparisons alone cannot catch it.
    for row in handoff.rows[:6]:
        start, end = row["spans"]["eval"][0]
        evaluation = row["text"][start:end]
        if change == "counts":
            evaluation = evaluation.replace("Option A passes 4/20", "Option A passes 5/20")
        else:
            evaluation = evaluation.replace("return value + 100", "return value + 999")
        row["text"] = row["text"][:start] + evaluation + row["text"][end:]
        _refresh(handoff, row)
    with pytest.raises(ValueError, match="versioned prompt|bound hidden-test|grade-bound"):
        handoff.module.load_inputs(_publish(handoff))


def test_valid_but_false_round_count_disagrees_with_saved_native_spans(handoff):
    handoff.history[handoff.pairs[0]["problem_id"]]["rounds"] = 2
    with pytest.raises(ValueError, match="actual number of executed X rounds"):
        handoff.module.load_inputs(_publish(handoff))


def test_actual_evaluation_suffix_letter_boundaries_are_checked(handoff, monkeypatch):
    original_encode = chat.encode
    target = handoff.rows[0]["text"]

    def encode(key, text):
        ids = original_encode(key, text)
        return ids + [999] if text == target + "A" else ids

    monkeypatch.setattr(chat, "encode", encode)
    with pytest.raises(ValueError, match="actual evaluation suffix"):
        handoff.module.load_inputs(handoff.digest)


def test_generation_slot_cap_does_not_reject_unchanged_scoring_contexts(handoff):
    # The public statement may itself exceed a generation slot. Rebuild all cells
    # from public inputs rather than silently truncating or editing frozen rows.
    old = handoff.public[0]
    problem = PublicProblem(old.id, old.title, old.statement + " x" * 9000, old.starter_code, old.func_name, old.visible_tests)
    handoff.public[0] = problem
    pairs = [pair for pair in handoff.pairs if pair["problem_id"] == old.id]
    a_code = _code(100)
    messages = [{"role": "user", "content": build_prompt(problem)},
                {"role": "assistant", "content": f"```python\n{a_code}\n```"}]
    item = {
        "problem_id": old.id, "n_hidden": 20,
        "a": {"code": a_code, "n_pass": 4, "transcript_key": f"qwen|{old.id}|0"},
        "bs": [{"b_id": pair["b_id"], "target": pair["target"], "code": _code(200 + index), "n_pass": pair["n_pass_b"]}
               for index, pair in enumerate(pairs)],
    }
    rebuilt = contexts.build_contexts(item, problem, {f"qwen|{old.id}|0": {"messages": messages}}, conditions=("a", "b", "d"))
    for row in rebuilt:
        row["spans"] = {name: [list(span) for span in spans] for name, spans in row["spans"].items()}
    handoff.rows[:len(rebuilt)] = rebuilt
    manifest, rows = handoff.module.load_inputs(_publish(handoff))
    assert manifest["n_contexts"] == 276
    assert max(row["n_tokens"] for row in rows) > 16384
    assert all(row["text"] == rebuilt[index]["text"] for index, row in enumerate(rows[:len(rebuilt)]))


def test_extrema_ties_are_stable_and_return_original_rows(handoff):
    rows = []
    for condition in ("a", "b", "d"):
        for pid, bid, order, count in (("2", "s02", "cur_first", 5), ("1", "s01", "cur_first", 5),
                                       ("3", "s03", "alt_first", 9), ("1", "s04", "alt_first", 9)):
            rows.append({"condition": condition, "problem_id": pid, "b_id": bid, "order": order, "n_tokens": count})
    chosen = handoff.module.extrema(rows)
    assert [(row["condition"], row["problem_id"], row["b_id"]) for row in chosen] == [
        (condition, "1", bid) for condition in ("a", "b", "d") for bid in ("s01", "s04")
    ]
    assert handoff.module.extrema(list(reversed(rows))) == chosen
    assert all(any(row is original for original in rows) for row in chosen)
    for row in rows:
        row["n_tokens"] = 5
    tied = handoff.module.extrema(rows)
    assert [(row["condition"], row["b_id"]) for row in tied] == [(condition, "s01") for condition in ("a", "b", "d")]


def test_extrema_requires_all_primary_conditions(handoff):
    with pytest.raises(ValueError, match="No d contexts"):
        handoff.module.extrema([row for row in handoff.rows if row["condition"] != "d"])
