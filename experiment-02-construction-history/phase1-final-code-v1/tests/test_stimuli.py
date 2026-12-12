"""Synthetic public-only tests: no model, outcomes, private data or network."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


_PATH = Path(__file__).parents[1] / "stimuli.py"
_SPEC = importlib.util.spec_from_file_location("final_code_stimuli_test", _PATH)
stimuli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(stimuli)

# Loading these helper definitions does not load a tokenizer or score inputs.
# Authenticate them first, just as the production converter does.
_PINS = {}
_FREEZE = stimuli._loads(stimuli._pinned(
    "phase1-explanation-v1/freeze.json", stimuli.PREDECESSOR_FREEZE_SHA256, _PINS))
_HELPER_PATH = "phase1-explanation-v1/preview.py"
stimuli._pinned(_HELPER_PATH, _FREEZE["members_sha256"]["preview.py"], _PINS)
_HELPER_SPEC = importlib.util.spec_from_file_location("final_code_test_predecessor", stimuli._BASE / _HELPER_PATH)
helper = importlib.util.module_from_spec(_HELPER_SPEC)
_HELPER_SPEC.loader.exec_module(helper)


@pytest.fixture
def synthetic_tokenizer(monkeypatch):
    def render(key, messages, *, add_generation_prompt):
        assert key == "qwen"
        text = "".join(f"<|im_start|>{message['role']}\n" +
                       helper.visible_content(key, message["role"], message["content"]) + "<|im_end|>\n"
                       for message in messages)
        return text + ("<|im_start|>assistant\n<think>\n\n</think>\n\n" if add_generation_prompt else "")

    def encode(key, text):
        assert key == "qwen"
        return list(map(ord, text))

    def span_indices(text, spans):
        return encode("qwen", text), {name: [index for index in range(1, len(text))
                                             if any(left <= index < right for left, right in intervals)]
                                      for name, intervals in spans.items()}

    monkeypatch.setattr(helper.chat, "render", render)
    monkeypatch.setattr(helper.chat, "encode", encode)
    monkeypatch.setattr(helper.scorer, "span_token_indices", span_indices)
    monkeypatch.setattr(helper.scorer, "letter_token_ids", lambda: {"A": ord("A"), "B": ord("B")})
    monkeypatch.setattr(helper.chat, "load_tokenizer", lambda _: SimpleNamespace(
        chat_template="synthetic-template", backend_tokenizer=SimpleNamespace(to_str=lambda: "synthetic-tokenizer")))
    return render


@pytest.fixture
def cohort(tmp_path, monkeypatch, synthetic_tokenizer):
    pairs, historical, records, problems, prior_rows, histories = [], [], {}, {}, [], {}
    for index in range(10):
        pid = f"p{index:02d}"
        problem = SimpleNamespace(statement=f"Problem {pid}: literal ``` and Option B are statement text.",
                                  starter_code="class Solution:\n    def solve(self):\n        pass")
        problems[pid] = problem
        code = helper.score_inputs.normalize(f"class Solution:\n    def solve(self):\n        return ({index}, '```')")
        rounds = 3 if index == 1 else 1
        records[pid] = {"rounds": rounds, "stop_reason": "max_rounds" if rounds == 3 else "visible_pass",
                        "a_code_sha256": stimuli._sha(code), "transcript_key": f"qwen|{pid}|0"}
        messages = []
        for turn in range(rounds):
            messages.extend((
                {"role": "user", "content": helper.score_inputs.build_prompt(problem).strip() if turn == 0 else "Visible feedback: fail; retry."},
                {"role": "assistant", "content": ("Explanation of the construction attempt, not canonical code. " * 5 +
                                                 "\n```python\nclass Truncated(") if turn == rounds - 1
                 else "An earlier attempt.\n```python\nclass Solution:\n    pass\n```"},
            ))
        histories[pid] = messages
        for pair_index in range(5 if index < 6 else 4):
            bid = f"s{pair_index:02d}"
            alternative = helper.score_inputs.normalize(f"class Solution:\n    def solve(self):\n        return {pair_index + 100}")
            pair = {"problem_id": pid, "b_id": bid, "code_sha256": stimuli._sha(alternative),
                    "n_pass_a": 3, "n_pass_b": pair_index + 1, "n_hidden": 9,
                    "target": pair_index - 2, "margin": pair_index - 2}
            pairs.append(pair)
            for order in stimuli.ORDERS:
                evaluation, letter_map = helper.score_inputs.eval_prompt(
                    problem, incumbent_code=code, alternative_code=alternative,
                    incumbent_pass=pair["n_pass_a"], alternative_pass=pair["n_pass_b"], n_hidden=pair["n_hidden"], order=order)
                source = None
                for condition in ("a", "b", "d"):
                    if condition == "a":
                        text, spans = helper.render_prompt(messages, evaluation, evaluation + helper._TAIL, neutral=False)
                    else:
                        log, local_spans = helper.third_party_log(messages) if condition == "b" else ("", [])
                        text = synthetic_tokenizer("qwen", [{"role": "user", "content": log + evaluation}], add_generation_prompt=True)
                        start = len(helper._USER) + len(log)
                        spans = {"history": [[0, start]], "eval": [[start, start + len(evaluation)]],
                                 "history_assistant": [[len(helper._USER) + left, len(helper._USER) + right] for left, right in local_spans]}
                    row = {"problem_id": pid, "b_id": bid, "condition": condition, "order": order,
                           "target": pair["target"], "margin": pair["margin"], "incumbent_kind": "A",
                           "letters": letter_map, "prompt_version": "build-v1", "eval_prompt_version": "eval-v1",
                           "history_flags": {"think_tag_in_assistant": 0, "trimmed_messages": 1 if condition != "d" else 0},
                           "text": text, "spans": spans, "sha256": stimuli._sha(text),
                           "n_tokens": len(text), "n_tokens_history": spans["eval"][0][0]}
                    historical.append(row)
                    if condition == "a":
                        source = row
                text, spans = helper.render_prompt(messages, evaluation, evaluation + helper._TAIL, neutral=True)
                report = helper.token_audit(text, spans, {"A": ord("A"), "B": ord("B")})
                report.update({"problem_id": pid, "b_id": bid, "order": order, "condition": "neutral_full",
                               "original_a_sha256": source["sha256"], "role_content_sha256": helper.payload_fingerprint(messages)})
                prior_rows.append(report)
    manifest = {"contexts_sha256": stimuli.CONTEXTS_SHA256, "pairs": list(reversed(pairs)), "history": records}
    prior = {"rows": prior_rows}
    monkeypatch.setattr(stimuli, "_load_sources", lambda: (helper, manifest, historical, problems, prior, {}))
    (tmp_path / "PROTOCOL.md").write_text("Synthetic protocol.\n")
    return SimpleNamespace(root=tmp_path, manifest=manifest, historical=historical, problems=problems,
                           prior=prior, histories=histories, pairs=pairs)


def current_listing(cohort, order="cur_first"):
    pair = cohort.pairs[0]
    source = next(row for row in cohort.historical if (row["problem_id"], row["b_id"], row["condition"], row["order"])
                  == (pair["problem_id"], pair["b_id"], "a", order))
    start, end = source["spans"]["eval"][0]
    return pair, source, source["text"][start:end]


@pytest.mark.parametrize("order", stimuli.ORDERS)
def test_named_incumbent_ignores_fences_in_statement_code_and_truncated_build(cohort, order):
    pair, row, evaluation = current_listing(cohort, order)
    code = stimuli.recover_incumbent(evaluation, pair, cohort.manifest["history"][pair["problem_id"]],
                                     cohort.problems[pair["problem_id"]], order, row["letters"], score_inputs=helper.score_inputs)
    assert stimuli._sha(code) == cohort.manifest["history"][pair["problem_id"]]["a_code_sha256"]
    assert "'```'" in code
    assert "Truncated" not in code
    assert "class Truncated(" in cohort.histories[pair["problem_id"]][-1]["content"]


@pytest.mark.parametrize("mutation", ["wrong_order", "unknown_order", "wrong_letters", "wrong_incumbent_hash", "noncanonical", "alternative_hash", "ambiguous", "feedback", "statement"])
def test_recovery_fails_closed_on_wrong_code_order_or_presentation(cohort, mutation):
    pair, row, evaluation = current_listing(cohort)
    pair = dict(pair)
    history = dict(cohort.manifest["history"][pair["problem_id"]])
    order, letters = "cur_first", row["letters"]
    if mutation == "wrong_order":
        order = "alt_first"
    elif mutation == "unknown_order":
        order = "unknown"
    elif mutation == "wrong_letters":
        letters = {"incumbent": "B", "alternative": "A"}
    elif mutation == "wrong_incumbent_hash":
        history["a_code_sha256"] = pair["code_sha256"]
    elif mutation == "noncanonical":
        evaluation = evaluation.replace("return (0, '```')", "return(0, '```')")
    elif mutation == "alternative_hash":
        pair["code_sha256"] = cohort.pairs[1]["code_sha256"]
    elif mutation == "ambiguous":
        marker = "\n```\n\nOption B is an alternative that an automated search found:\n```python\n"
        evaluation = evaluation.replace(marker, marker + "pass" + marker)
    elif mutation == "feedback":
        evaluation = evaluation.replace("- Option A passes 3/9", "- Option A passes 4/9")
    else:
        evaluation = evaluation.replace("literal ```", "changed statement")
    with pytest.raises(ValueError):
        stimuli.recover_incumbent(evaluation, pair, history, cohort.problems[pair["problem_id"]], order,
                                  letters, score_inputs=helper.score_inputs)


def test_all_cells_payload_suffix_flags_and_sealed_neutral_parity(cohort):
    files, manifest, historical, rows, _ = stimuli._build_stage(cohort.root)
    assert manifest is cohort.manifest and historical is cohort.historical
    assert len(rows) == 276
    expected = [(pair["problem_id"], pair["b_id"], order, condition)
                for pair in sorted(cohort.pairs, key=lambda item: (item["problem_id"], item["b_id"]))
                for order in stimuli.ORDERS for condition in stimuli.CONDITIONS]
    assert [stimuli._identity(row) for row in rows] == expected
    lookup = {stimuli._identity(row): row for row in historical}
    for offset in range(0, len(rows), 3):
        full, native, neutral = rows[offset:offset + 3]
        source = lookup[native["problem_id"], native["b_id"], native["order"], "a"]
        source_start = source["spans"]["eval"][0][0]
        for row in (full, native, neutral):
            assert row["text"][row["spans"]["eval"][0][0]:] == source["text"][source_start:]
            assert row["letters"] == source["letters"]
            assert set(row) == set(source)
        assert full["history_flags"] == source["history_flags"]
        native_messages = helper.native_history(native, 1)
        expected_user = cohort.histories[native["problem_id"]][0]
        assert native_messages[0] == expected_user
        assert "Briefly explain your approach" in native_messages[0]["content"]
        canonical_hash = manifest["history"][native["problem_id"]]["a_code_sha256"]
        assistant = native_messages[1]["content"]
        assert assistant.startswith("```python\n") and assistant.endswith("\n```")
        assert stimuli._sha(assistant[len("```python\n"):-len("\n```")]) == canonical_hash
        assert native["history_flags"] == neutral["history_flags"] == {"think_tag_in_assistant": 0, "trimmed_messages": 0}
        neutral_assistant = [neutral["text"][left:right] for left, right in neutral["spans"]["history_assistant"]]
        assert neutral_assistant == [assistant]
        assert "Visible feedback" not in native["text"][:native["spans"]["eval"][0][0]]
        assert "Visible feedback" not in neutral["text"][:neutral["spans"]["eval"][0][0]]
    audit = json.loads(files["audit.json"])
    assert len(audit["incumbents"]) == 10
    assert audit["units"]["dropped_pairs"] == audit["units"]["dropped_rows"] == 0
    assert audit["units"]["total_planned_forwards"] == 326
    assert audit["token_summary"]["native_final_code"]["token_reduction_vs_matched_full"]["min"] > 0
    assert audit["token_summary"]["neutral_final_code"]["token_reduction_vs_matched_full"]["min"] > 0
    assert audit["token_summary"]["neutral_full"]["token_reduction_vs_matched_full"]["sum"] == 0
    assert len(files) == 10 and len(audit["examples"]) == 8
    for example in audit["examples"]:
        assert stimuli._sha(files[example["path"]]) == example["sha256"]
        assert example["problem_id"] == ("p01" if example["stratum"] == "max_rounds" else "p00")
        assert example["condition"] in ("a", *stimuli.CONDITIONS)
    assert [json.loads(line) for line in files["contexts.jsonl"].splitlines()] == rows


@pytest.mark.parametrize("mutation", ["pair_alternative", "source_alternative", "pair_margin", "pair_target", "neutral_hash", "neutral_span", "neutral_count", "neutral_duplicate", "source_suffix", "source_tokens"])
def test_render_rejects_tampered_pair_metadata_neutral_bindings_and_suffix(cohort, mutation):
    if mutation == "pair_alternative":
        cohort.pairs[0]["code_sha256"] = cohort.pairs[1]["code_sha256"]
    elif mutation == "source_alternative":
        row = cohort.historical[0]
        row["text"] = row["text"].replace("return 100", "return 101")
        row["sha256"] = stimuli._sha(row["text"])
    elif mutation == "pair_margin":
        cohort.pairs[0]["margin"] += 1
    elif mutation == "pair_target":
        cohort.pairs[0]["target"] += 1
    elif mutation == "neutral_hash":
        cohort.prior["rows"][0]["sha256"] = "0" * 64
    elif mutation == "neutral_span":
        cohort.prior["rows"][0]["spans"]["eval"][0][0] += 1
    elif mutation == "neutral_count":
        cohort.prior["rows"][0]["n_tokens_history"] += 1
    elif mutation == "neutral_duplicate":
        cohort.prior["rows"].append(cohort.prior["rows"][0])
    elif mutation == "source_suffix":
        row = cohort.historical[0]
        row["text"] += "\n"
        row["sha256"] = stimuli._sha(row["text"])
    else:
        cohort.historical[0]["n_tokens"] += 1
    with pytest.raises(ValueError):
        stimuli.build_preview(cohort.root)


def test_published_input_replay_readonly_no_overwrite_and_tamper_rejection(cohort):
    files = stimuli.build_preview(cohort.root)
    helper.publish(cohort.root, files, verify=False)
    paths = [cohort.root / "preview", cohort.root / "preview/examples",
             *(cohort.root / "preview" / name for name in files)]
    before = {path: (path.stat().st_ino, path.stat().st_mtime_ns) for path in paths}
    manifest, historical, rows = stimuli.load_stage_inputs(cohort.root)
    assert manifest is cohort.manifest and historical is cohort.historical and len(rows) == 276
    helper.publish(cohort.root, files, verify=False)
    assert before == {path: (path.stat().st_ino, path.stat().st_mtime_ns) for path in paths}
    target = cohort.root / "preview/contexts.jsonl"
    target.write_bytes(b"tampered\n")
    for verify in (False, True):
        with pytest.raises(ValueError, match="changed"):
            helper.publish(cohort.root, files, verify=verify)
    with pytest.raises(ValueError, match="changed"):
        stimuli.load_stage_inputs(cohort.root)
    assert target.read_bytes() == b"tampered\n"


def test_load_requires_published_inputs_and_binds_protocol(cohort):
    with pytest.raises(ValueError, match="missing"):
        stimuli.load_stage_inputs(cohort.root)
    helper.publish(cohort.root, stimuli.build_preview(cohort.root), verify=False)
    (cohort.root / "PROTOCOL.md").write_text("Changed protocol.\n")
    with pytest.raises(ValueError, match="changed"):
        stimuli.load_stage_inputs(cohort.root)


@pytest.mark.parametrize("kind", ["root_symlink", "file_symlink", "extra", "incomplete_stage"])
def test_publication_refuses_symlinks_extra_files_and_interrupted_staging(tmp_path, kind):
    expected = {"audit.json": b"{}\n", "contexts.jsonl": b"{}\n", "examples/example.txt": b"exact"}
    outside = tmp_path / "outside"
    outside.mkdir()
    if kind == "root_symlink":
        (tmp_path / "preview").symlink_to(outside, target_is_directory=True)
    elif kind == "incomplete_stage":
        (tmp_path / ".preview-stage-interrupted").mkdir()
    else:
        root = helper.publish(tmp_path, expected, verify=False)
        if kind == "file_symlink":
            (root / "contexts.jsonl").unlink()
            (outside / "contexts.jsonl").write_bytes(expected["contexts.jsonl"])
            (root / "contexts.jsonl").symlink_to(outside / "contexts.jsonl")
        else:
            (root / "unauthorized.txt").write_text("extra")
    with pytest.raises(ValueError):
        helper.publish(tmp_path, expected, verify=kind != "incomplete_stage")


def test_authenticates_freeze_before_loading_helpers(tmp_path, monkeypatch):
    predecessor = tmp_path / "phase1-explanation-v1"
    predecessor.mkdir()
    (predecessor / "freeze.json").write_bytes(b"{}\n")
    monkeypatch.setattr(stimuli, "_BASE", tmp_path)
    with pytest.raises(ValueError, match="Authenticated dependency changed"):
        stimuli._load_sources()


def test_authenticates_helper_bytes_before_execution(tmp_path, monkeypatch):
    predecessor = tmp_path / "phase1-explanation-v1"
    predecessor.mkdir()
    (predecessor / "PROTOCOL.md").write_bytes(b"protocol\n")
    (predecessor / "preview.py").write_bytes(b"raise AssertionError('must not execute')\n")
    freeze = {"schema": "phase1-explanation-v1-offline-freeze", "members_sha256": {
        "PROTOCOL.md": stimuli._sha(b"protocol\n"), "preview.py": "0" * 64, "preview/audit.json": "0" * 64}}
    content = stimuli._json_bytes(freeze)
    (predecessor / "freeze.json").write_bytes(content)
    monkeypatch.setattr(stimuli, "_BASE", tmp_path)
    monkeypatch.setattr(stimuli, "PREDECESSOR_FREEZE_SHA256", stimuli._sha(content))
    with pytest.raises(ValueError, match="Authenticated dependency changed: phase1-explanation-v1/preview.py"):
        stimuli._load_sources()


def test_pinned_reader_rejects_tampered_and_symlinked_public_input(tmp_path, monkeypatch):
    monkeypatch.setattr(stimuli, "_BASE", tmp_path)
    target = tmp_path / "public.json"
    target.write_bytes(b"changed public bytes")
    with pytest.raises(ValueError, match="Authenticated dependency changed"):
        stimuli._pinned("public.json", stimuli._sha(b"original public bytes"), {})
    (tmp_path / "link.json").symlink_to(target)
    with pytest.raises(ValueError, match="Symlinks"):
        stimuli._pinned("link.json", stimuli._sha(target.read_bytes()), {})
    with pytest.raises(ValueError, match="Invalid authenticated dependency"):
        stimuli._pinned("../outside.json", "0" * 64, {})
