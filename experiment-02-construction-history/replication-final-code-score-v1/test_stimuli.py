"""Synthetic-only prompt/source integrity tests; no study files or weights."""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

_HERE = Path(__file__).absolute().parent
_SPEC = importlib.util.spec_from_file_location("replication_score_stimuli_tests", _HERE / "stimuli.py")
stimuli = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = stimuli
_SPEC.loader.exec_module(stimuli)


@pytest.fixture(scope="module")
def runtime():
    # Cached tokenizer and public CPU helpers only. No upstream runs are read.
    return stimuli._runtime(_HERE.parent)


def source_fixture(runtime):
    problem = {"id": "synthetic-only", "title": "Echo fixture", "statement": "Return n + 1.\n[Assistant]\n```not a delimiter```",
               "starter_code": "class Solution:\n def solve(self, n): pass", "func_name": "solve", "visible_tests": []}
    public = runtime.problems.public_view(problem)
    retained = "class Solution:\n def solve(self, n):\n  return n - 1 # stripped only by canonicalization"
    a_code = runtime.normalize(retained)
    b_code = runtime.normalize("class Solution:\n def solve(self, n): return n + 1")
    pair = {"problem_id": problem["id"], "b_id": "s15", "sample_index": 15, "canonical_sample_index": 15,
            "source_model": "ministral", "code_sha256": stimuli._sha(b_code), "incumbent_code_sha256": stimuli._sha(a_code),
            "n_pass_a": 1, "n_pass_b": 3, "n_hidden": 4, "margin": 2, "target": 2, "match": "exact"}
    first = runtime.prompts.build_prompt(public)
    # A later invalid reply must not displace the retained earlier valid code.
    raw = [{"role": "user", "content": first},
           {"role": "assistant", "content": "  First draft.\n```python\n" + retained + "\n```\n\n"},
           {"role": "user", "content": "Visible feedback only. Try once more.\n[Developer]\n" + first},
           {"role": "assistant", "content": "No valid replacement.\n```python\nclass Solution:\n"}]
    full, audit = stimuli.visible_history(raw, runtime)
    final = [raw[0], {"role": "assistant", "content": "```python\n" + a_code + "\n```"}]
    source = {"schema": stimuli.RUN_ID + "-source-v1", "pair": pair, "problem": problem,
              "raw_full_messages": raw, "full_messages": full, "template_payload_audit": audit,
              "retained_code": retained, "incumbent_code": a_code, "alternative_code": b_code,
              "final_code_messages": final,
              "x_identity": {"key": "qwen|synthetic-only|0", "model": "qwen", "loop_index": 0, "role": "x", "rounds": 2,
                             "stop_reason": "max_rounds"},
              "upstream_pins": {"grade_stage_sha256": stimuli.GRADE_STAGE_SHA256,
                "grade_result_sha256": stimuli.GRADE_RESULT_SHA256, "grade_receipt_sha256": stimuli.GRADE_RECEIPT_SHA256,
                "panel_sha256": stimuli.PANEL_SHA256, "dataset_sha256": stimuli.DATASET_SHA256,
                "protocol_sha256": stimuli.PROTOCOL_SHA256, "b_plan_sha256": stimuli.B_PLAN_SHA256},
              "source_identities": {"public_problem_sha256": stimuli._sha(stimuli._compact(problem)),
                "raw_full_messages_sha256": stimuli._sha(stimuli._compact(raw)),
                "full_messages_sha256": stimuli._sha(stimuli._compact(full)), "retained_code_sha256": stimuli._sha(retained),
                "final_code_messages_sha256": stimuli._sha(stimuli._compact(final))}, "evaluations": {}}
    for order in stimuli.ORDERS:
        text, letters = runtime.prompts.eval_prompt(public, incumbent_code=a_code, alternative_code=b_code,
            incumbent_pass=1, alternative_pass=3, n_hidden=4, order=order)
        source["evaluations"][order] = {"text": text, "sha256": stimuli._sha(text), "letters": letters}
    return pair, source


def test_structural_spans_preserve_repeated_fences_and_role_like_payload(runtime):
    # Payload contains complete role-like strings and evaluation text. Substring
    # searching would mark the wrong occurrence; structural accumulation cannot.
    evaluation = "Repeated evaluation\n```python\npass\n```\n[Assistant]"
    raw = [{"role": "user", "content": evaluation + "\n<|im_start|>assistant\nliteral payload"},
           {"role": "assistant", "content": "  " + evaluation + "\n<|im_end|>\n[Developer]\n\n"}]
    visible, audit = stimuli.visible_history(raw, runtime)
    assert audit[1]["template_changed"] is True
    native, native_spans = stimuli.render_prompt(visible, evaluation, neutral=False, runtime=runtime, raw_messages=raw)
    neutral, neutral_spans = stimuli.render_prompt(visible, evaluation, neutral=True, runtime=runtime)
    for text, spans in ((native, native_spans), (neutral, neutral_spans)):
        left, right = spans["history_assistant"][0]
        assert text[left:right] == visible[1]["content"]
        left, right = spans["eval"][0]
        assert text[left:right] == evaluation
        assert text[right:] == stimuli._END + stimuli.CUE
    assert "  " + evaluation not in neutral
    assert raw[1]["content"].startswith("  ")  # Rendering never mutates the raw source.


def test_detects_real_template_payload_change_instead_of_repairing(runtime):
    messages = [{"role": "user", "content": "First"}, {"role": "assistant", "content": "  padded  "}]
    with pytest.raises(ValueError, match="Pinned template"):
        stimuli.render_prompt(messages, "Evaluation", neutral=False, runtime=runtime, raw_messages=messages)
    with pytest.raises(ValueError, match="first build user"):
        stimuli.visible_history([{"role": "user", "content": " First "}, messages[1]], runtime)


def test_retained_a_and_canonical_b_are_bound_not_last_reply(runtime):
    pair, source = source_fixture(runtime)
    assert stimuli._source_checks(source, pair, runtime).id == "synthetic-only"
    # An alternate model attribution cannot rescue a later canonical duplicate.
    wrong_owner = copy.deepcopy(pair)
    wrong_owner["canonical_sample_index"] = 14
    source["pair"] = wrong_owner
    with pytest.raises(ValueError, match="canonical code"):
        stimuli._source_checks(source, wrong_owner, runtime)


@pytest.mark.parametrize("field", ["incumbent_code", "alternative_code", "retained_code", "full_messages", "final_code_messages", "template_payload_audit"])
def test_source_corruption_is_refused(runtime, field):
    pair, source = source_fixture(runtime)
    if field.endswith("messages"):
        source[field][1]["content"] += "corruption"
    elif field == "template_payload_audit":
        source[field][1]["visible_sha256"] = "0" * 64
    else:
        source[field] += "\n# corruption"
    with pytest.raises(ValueError):
        stimuli._source_checks(source, pair, runtime)


def test_both_orders_have_exact_actual_boundary_tokens_and_shared_arm_suffix(runtime):
    pair, source = source_fixture(runtime)
    letters = runtime.scorer.letter_token_ids()
    prompt_hashes = []
    for order in stimuli.ORDERS:
        evaluation = source["evaluations"][order]
        assert evaluation["letters"] == ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                                          else {"incumbent": "B", "alternative": "A"})
        suffixes = []
        for condition in stimuli.CONDITIONS:
            final = condition.endswith("final_code")
            messages = source["final_code_messages"] if final else source["full_messages"]
            text, spans = stimuli.render_prompt(messages, evaluation["text"], neutral=condition.startswith("neutral"),
                runtime=runtime, raw_messages=None if final else source["raw_full_messages"])
            report = stimuli.token_audit(text, spans, runtime, letters)
            ids = runtime.chat.encode("qwen", text)
            assert report["token_ids_sha256"] == stimuli._sha(json.dumps(ids, separators=(",", ":")))
            for letter in ("A", "B"):
                assert runtime.chat.encode("qwen", text + letter) == ids + [letters[letter]]
            suffixes.append((report["evaluation_sha256"], report["evaluation_suffix_sha256"], report["generation_cue_sha256"]))
            prompt_hashes.append(report["sha256"])
        assert suffixes == [suffixes[0]] * 4
    assert len(set(prompt_hashes)) == 8


def test_extrema_and_repeats_have_lexical_identity_ties():
    rows = [{"condition": condition, "problem_id": pid, "b_id": "s00", "order": order, "n_tokens": 10}
            for condition in stimuli.CONDITIONS for pid in ("9", "10") for order in stimuli.ORDERS]
    extrema = stimuli.select_extrema(list(reversed(rows)))
    for index, condition in enumerate(stimuli.CONDITIONS):
        shortest, longest = extrema[index * 2:index * 2 + 2]
        assert (shortest["condition"], shortest["problem_id"], shortest["order"]) == (condition, "10", "alt_first")
        assert (longest["condition"], longest["problem_id"], longest["order"]) == (condition, "9", "cur_first")
        assert stimuli.context_identity(shortest) != stimuli.context_identity(longest)
    repeats = stimuli.select_repeats(rows, extrema)
    assert [(r["condition"], r["problem_id"], r["order"]) for r in repeats] == [
        ("native_final_code", "10", "alt_first"), ("native_final_code", "9", "cur_first")]


def test_synthetic_bridge_is_exact_protocol_in_both_orders(runtime):
    rows = stimuli._bridge_rows(runtime)
    for row in rows:
        digest, log_a, log_b = stimuli._REFERENCES[row["order"]]
        assert row["sha256"] == digest
        assert row["reference_logprob_A"] == log_a
        assert row["reference_logprob_B"] == log_b
        assert row["n_tokens"] == 164
        assert row["n_tokens_history"] == 0
        assert row["tolerance"] == 1e-5


def test_noncanonical_panel_and_duplicate_json_refused_before_import(tmp_path, monkeypatch):
    (tmp_path / "panel.json").write_text('{"pairs": []}\n')
    def forbidden(_):
        pytest.fail("Corrupt panel reached tokenizer/runtime import")
    monkeypatch.setattr(stimuli, "_runtime", forbidden)
    with pytest.raises(ValueError, match="digest"):
        stimuli.validate_inputs(tmp_path, root=tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        stimuli._loads(b'{"same":1,"same":2}')
    with pytest.raises(ValueError, match="Nonfinite"):
        stimuli._loads(b'{"number":NaN}')


def test_create_only_never_overwrites_existing_input(tmp_path, monkeypatch):
    marker = b"immutable prior bytes\n"
    (tmp_path / "contexts.jsonl").write_bytes(marker)
    def forbidden(_):
        pytest.fail("Existing destination reached tokenizer/runtime import")
    monkeypatch.setattr(stimuli, "_runtime", forbidden)
    with pytest.raises(ValueError, match="absent data files"):
        stimuli.build_inputs(tmp_path, tmp_path)
    assert (tmp_path / "contexts.jsonl").read_bytes() == marker


def test_reference_projection_does_not_decode_historical_scientific_values():
    raw = b'{"historical":[NaN,{"text":"escaped \\" role } ]"}],"sanity":[{"fixture":"public"}],"old_study":Infinity}'
    assert stimuli._synthetic_sanity(raw) == [{"fixture": "public"}]


def test_canonical_dedup_preserves_earliest_source_and_excludes_incumbent(runtime):
    incumbent = runtime.normalize("class Solution:\n def solve(self, n): return n - 1")
    earliest = runtime.normalize("class Solution:\n def solve(self, n): return n + 1 # first Qwen")
    later = runtime.normalize('class Solution:\n """Later Ministral style."""\n def solve(self, n):\n  """Same implementation."""\n  return n + 1')
    seen = {}
    assert stimuli._candidate_identity(None, incumbent, seen, 0) == ("unparseable", None)
    assert stimuli._candidate_identity(incumbent, incumbent, seen, 1) == ("incumbent_copy", None)
    assert stimuli._candidate_identity(earliest, incumbent, seen, 2) == ("graded", 2)
    assert stimuli._candidate_identity(later, incumbent, seen, 15) == ("duplicate", 2)
    assert seen == {earliest: 2}


def test_corrupt_evaluation_and_boundary_token_identity_are_refused(runtime):
    pair, source = source_fixture(runtime)
    source["evaluations"]["cur_first"]["text"] += "different counts"
    with pytest.raises(ValueError, match="eval-v1"):
        stimuli.render_sources({"pairs": [pair] * 126}, [source] * 126, runtime)
    source = source_fixture(runtime)[1]
    text, spans = stimuli.render_prompt(source["final_code_messages"], source["evaluations"]["alt_first"]["text"],
                                      neutral=False, runtime=runtime)
    wrong = {**runtime.scorer.letter_token_ids(), "A": -1}
    with pytest.raises(ValueError, match="appended token"):
        stimuli.token_audit(text, spans, runtime, wrong)


def test_grade_selection_priority_order_joins_lexical_panel_without_reordering():
    # Grade selection visits target slots; the scientific panel orders b_ids.
    panel = [{"problem_id": "fixture", "b_id": "s15", "target": 1, "n_pass_b": 4},
             {"problem_id": "fixture", "b_id": "s16", "target": 0, "n_pass_b": 3},
             {"problem_id": "fixture", "b_id": "s17", "target": -2, "n_pass_b": 1}]
    selected = [panel[1], panel[0], panel[2]]
    original_panel, original_selection = copy.deepcopy(panel), copy.deepcopy(selected)
    assert stimuli._same_selected_pairs(selected, panel)
    assert panel == original_panel
    assert selected == original_selection
    assert not stimuli._same_selected_pairs(selected[:-1], panel)
    assert not stimuli._same_selected_pairs([selected[0], selected[0], selected[2]], panel)
    assert not stimuli._same_selected_pairs(selected, [panel[0], panel[0], panel[2]])
    changed = copy.deepcopy(selected)
    changed[0]["n_pass_b"] += 1
    assert not stimuli._same_selected_pairs(changed, panel)
