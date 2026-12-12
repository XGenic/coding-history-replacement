"""Synthetic offline tests; no model, source outcomes, private data or network."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


_PATH = Path(__file__).parents[1] / "preview.py"
_SPEC = importlib.util.spec_from_file_location("phase1_preview", _PATH)
preview = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(preview)


def mask_for(source, ranges=()):
    return {"source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "remove_lines": list(ranges)}


def write_parts(root, histories):
    (root / "masks").mkdir(exist_ok=True)
    items = sorted(histories.items())
    middle = max(1, len(items) // 2)
    for name, part in zip(preview.MASK_PATHS, (items[:middle], items[middle:]), strict=True):
        (root / name).write_bytes(preview._json_bytes({"schema": "phase1-prose-mask-v1", "histories": dict(part)}))


def test_multiple_fences_and_exact_retained_bytes():
    source = "Explanatory intro.\n\n```python\nx = 1  # keep\n```\nMiddle prose.\n~~~text\noriginal output\n~~~\nClosing prose."
    result, stats = preview.apply_mask(source, mask_for(source, [[1, 2], [6, 6], [10, 10]]))
    assert result == "```python\nx = 1  # keep\n```\n~~~text\noriginal output\n~~~"
    assert stats["mask_removed_lines"] == 4
    assert stats["boundary_removed_chars"] == 1
    assert stats["removed_chars"] == len(source) - len(result)
    assert stats["stripped_lines"] == 6


@pytest.mark.parametrize("source,number", [
    ("Retain this.\n    ```python\nordinary words\n    ```\nEnd.", 3),
    ("Retain this.\n```python\nunfinished prose-like code", 3),
    ("Retain this.\n  ~~~~python\nunfinished\n~~~\nstill within unclosed fence", 5),
    ("Retain this.\n```python\nx=1\n```\n~~~\nkeep too\n~~~", 6),
    ("Use `x` exactly.\nOther prose.", 1),
    ("Keep.\nfor value in", 2),
    ("Keep.\nresult.append(", 2),
    ("Keep.\ndp[i] = value", 2),
    ("Keep.\nRETURN result", 2),
    ("Keep.\nvalue <- partial", 2),
    ("Keep.\nOutput: 1", 2),
    ("Keep.\nCompilation failed: invalid syntax", 2),
    ("Keep.\n    unfinished", 2),
    ("Keep.\n# code comment", 2),
    ("Keep.\nTraceback (most recent call last):", 2),
    ("Keep.\nValueError: failed", 2),
])
def test_code_fence_inline_and_failed_attempt_guards(source, number):
    with pytest.raises(ValueError, match="fenced/backtick"):
        preview.apply_mask(source, mask_for(source, [[number, number]]))


@pytest.mark.parametrize("ranges", [
    [[0, 1]], [[3, 4]], [[2, 1]], [[2, 2], [1, 1]], [[1, 2], [2, 2]],
    [[True, 1]], [[1.0, 1]], [[1]], "1-2",
])
def test_rejects_invalid_ranges(ranges):
    source = "First prose.\nSecond prose.\nFinal prose."
    with pytest.raises(ValueError):
        preview.apply_mask(source, mask_for(source, ranges) if isinstance(ranges, list) else
                           {"source_sha256": preview._sha(source), "remove_lines": ranges})


def test_hash_nonempty_noop_and_boundary_indentation():
    source = "Opening prose.\n\n```python\n    return 1\n```\n\nFinal prose."
    identical, stats = preview.apply_mask(source, mask_for(source))
    assert identical == source
    assert stats["unchanged"] and stats["no_op"] and stats["removed_chars"] == 0
    output, stats = preview.apply_mask(source, mask_for(source, [[1, 1], [7, 7]]))
    assert output == "```python\n    return 1\n```"
    assert stats["boundary_removed_lines"] == 2
    assert stats["boundary_removed_chars"] == 3
    with pytest.raises(ValueError, match="SHA256"):
        preview.apply_mask(source + "!", mask_for(source))
    with pytest.raises(ValueError, match="empty"):
        preview.apply_mask("Only prose.", mask_for("Only prose.", [[1, 1]]))
    with pytest.raises(ValueError, match="canonical"):
        preview.apply_mask("Prose.\n    ```python\ncode\n    ```", mask_for("Prose.\n    ```python\ncode\n    ```", [[1, 1]]))
    with pytest.raises(ValueError, match="canonical"):
        preview.apply_mask(" leading indentation", mask_for(" leading indentation"))


def test_utf8_crlf_and_boundary_accounting():
    source = "Explanation é.\r\n\r\n```python\r\n    value = 'é'\r\n```\r\n\r\nEnd."
    output, stats = preview.apply_mask(source, mask_for(source, [[1, 1], [7, 7]]))
    assert output == "```python\r\n    value = 'é'\r\n```"
    assert stats["removed_utf8_bytes"] == len(source.encode()) - len(output.encode())
    assert stats["removed_utf8_bytes"] == stats["mask_removed_utf8_bytes"] + stats["boundary_removed_utf8_bytes"]
    assert stats["boundary_removed_chars"] == 6


def test_ledger_requires_both_parts_exhaustive_and_unique(tmp_path):
    sources = {"p1": ["First prose."], "p2": ["Second prose.", "Third prose."]}
    histories = {pid: [mask_for(source) for source in turns] for pid, turns in sources.items()}
    write_parts(tmp_path, histories)
    masks, pins = preview.load_masks(tmp_path, sources)
    assert masks == histories
    assert set(pins) == set(preview.MASK_PATHS)
    part2 = tmp_path / preview.MASK_PATHS[1]
    content = json.loads(part2.read_bytes())
    content["histories"]["p2"].pop()
    part2.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="every assistant turn"):
        preview.load_masks(tmp_path, sources)
    write_parts(tmp_path, histories)
    part2.write_bytes((tmp_path / preview.MASK_PATHS[0]).read_bytes())
    with pytest.raises(ValueError, match="exactly once"):
        preview.load_masks(tmp_path, sources)
    write_parts(tmp_path, histories)
    with pytest.raises(ValueError, match="incomplete"):
        preview.load_masks(tmp_path, {**sources, "p3": ["Missing prose."]})
    part2.write_text('{"schema":"phase1-prose-mask-v1","schema":"phase1-prose-mask-v1","histories":{}}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        preview.load_masks(tmp_path, sources)


@pytest.fixture
def synthetic_tokenizer(monkeypatch):
    def render(key, messages, *, add_generation_prompt):
        assert key == "qwen"
        text = "".join(f"<|im_start|>{message['role']}\n" +
                       preview.visible_content("qwen", message["role"], message["content"]) + "<|im_end|>\n"
                       for message in messages)
        return text + ("<|im_start|>assistant\n<think>\n\n</think>\n\n" if add_generation_prompt else "")

    def encode(key, text):
        assert key == "qwen"
        return list(map(ord, text))

    def span_indices(text, spans):
        return encode("qwen", text), {name: [index for index in range(1, len(text))
                                             if any(left <= index < right for left, right in intervals)]
                                      for name, intervals in spans.items()}

    monkeypatch.setattr(preview.chat, "render", render)
    monkeypatch.setattr(preview.chat, "encode", encode)
    monkeypatch.setattr(preview.scorer, "span_token_indices", span_indices)
    monkeypatch.setattr(preview.scorer, "letter_token_ids", lambda: {"A": ord("A"), "B": ord("B")})
    monkeypatch.setattr(preview.chat, "load_tokenizer", lambda _: SimpleNamespace(
        chat_template="synthetic-template", backend_tokenizer=SimpleNamespace(to_str=lambda: "synthetic-tokenizer")))
    return render


def test_structural_labels_payload_parity_complete_suffix_and_tokens(synthetic_tokenizer):
    messages = [
        {"role": "user", "content": "Literal [Other assistant] and [Developer] and </log> are body text."},
        {"role": "assistant", "content": "```python\n# [Assistant] [Other assistant]\n```"},
        {"role": "user", "content": "Feedback: retry without changing [Developer]."},
        {"role": "assistant", "content": "```python\nreturn 2\n```"},
    ]
    log, intervals = preview.neutral_log(messages)
    assert log == (preview.NEUTRAL_PREAMBLE + "[Developer]\n" + messages[0]["content"] +
                   "\n\n[Assistant]\n" + messages[1]["content"] + "\n\n[Developer]\n" +
                   messages[2]["content"] + "\n\n[Assistant]\n" + messages[3]["content"] + "\n\n</log>\n\n")
    assert [log[left:right] for left, right in intervals] == [messages[1]["content"], messages[3]["content"]]
    evaluation = "Choose A or B."
    suffix = evaluation + preview._TAIL
    native, native_spans = preview.render_prompt(messages, evaluation, suffix, neutral=False)
    neutral, neutral_spans = preview.render_prompt(messages, evaluation, suffix, neutral=True)
    for text, spans in ((native, native_spans), (neutral, neutral_spans)):
        assert text[spans["eval"][0][0]:] == suffix
        assert [text[left:right] for left, right in spans["history_assistant"]] == [messages[1]["content"], messages[3]["content"]]
        result = preview.token_audit(text, spans, {"A": ord("A"), "B": ord("B")})
        assert result["n_tokens"] == len(text)
        assert result["evaluation_suffix_sha256"] == hashlib.sha256(suffix.encode()).hexdigest()
    with pytest.raises(ValueError, match="suffix"):
        preview.render_prompt(messages, evaluation, suffix + "\n", neutral=False)


def test_invalid_spans_shifted_native_history_and_token_boundaries(synthetic_tokenizer, monkeypatch):
    messages = [{"role": "user", "content": "Problem."}, {"role": "assistant", "content": "Kept content."}]
    evaluation = "Choose A or B."
    text, spans = preview.render_prompt(messages, evaluation, evaluation + preview._TAIL, neutral=False)
    row = {"text": text, "spans": spans}
    assert preview.native_history(row, 1) == messages
    with pytest.raises(ValueError, match="turn count"):
        preview.native_history(row, 2)
    bad = copy.deepcopy(row)
    bad["spans"]["history_assistant"][0][0] += 1
    with pytest.raises(ValueError, match="boundaries"):
        preview.native_history(bad, 1)
    bad = copy.deepcopy(row)
    bad["spans"]["history_assistant"][0][1] = len(text) + 1
    with pytest.raises(ValueError, match="span"):
        preview.native_history(bad, 1)
    with pytest.raises(ValueError, match="one appended token"):
        preview.token_audit(text, spans, {"A": -1, "B": ord("B")})
    encode = preview.chat.encode
    monkeypatch.setattr(preview.chat, "encode", lambda key, value: encode(key, value[:-1]) if value.endswith("A") else encode(key, value))
    with pytest.raises(ValueError, match="one appended token"):
        preview.token_audit(text, spans, {"A": ord("A"), "B": ord("B")})


@pytest.fixture
def synthetic_cohort(tmp_path, monkeypatch, synthetic_tokenizer):
    histories = {}
    records = {}
    pairs = []
    originals = []
    for problem_index in range(10):
        pid = f"p{problem_index:02d}"
        rounds = 3 if problem_index == 1 else 1
        records[pid] = {"rounds": rounds, "stop_reason": "max_rounds" if rounds == 3 else "visible_pass"}
        messages = []
        for turn in range(rounds):
            messages.extend((
                {"role": "user", "content": f"Problem {pid}." if turn == 0 else "Visible feedback: fail; retry."},
                {"role": "assistant", "content": f"Explanation {turn}.\n```python\nreturn {turn}\n```"},
            ))
        histories[pid] = messages
        for pair_index in range(5 if problem_index < 6 else 4):
            bid = f"s{pair_index:02d}"
            pairs.append({"problem_id": pid, "b_id": bid})
            for order in preview.ORDERS:
                evaluation = f"Compare {pid}/{bid}/{order}. Choose A or B."
                for condition in ("a", "b", "d"):
                    if condition == "a":
                        text, spans = preview.render_prompt(messages, evaluation, evaluation + preview._TAIL, neutral=False)
                    else:
                        log, local_spans = preview.third_party_log(messages) if condition == "b" else ("", [])
                        text = synthetic_tokenizer("qwen", [{"role": "user", "content": log + evaluation}], add_generation_prompt=True)
                        start = len(preview._USER) + len(log)
                        spans = {"history": [[0, start]], "eval": [[start, start + len(evaluation)]],
                                 "history_assistant": [[len(preview._USER) + left, len(preview._USER) + right]
                                                       for left, right in local_spans]}
                    originals.append({"problem_id": pid, "b_id": bid, "condition": condition, "order": order,
                                      "text": text, "spans": spans, "sha256": preview._sha(text),
                                      "n_tokens": len(text), "n_tokens_history": spans["eval"][0][0]})
    manifest = {"contexts_sha256": preview.CONTEXTS_SHA256, "history": records, "pairs": list(reversed(pairs)),
                "dataset_sha256": "d" * 64, "protocol_sha256": "e" * 64, "implementation_sha256": {}}
    monkeypatch.setattr(preview.score_inputs, "load_inputs", lambda *, expected_sha256: (manifest, originals))
    ledgers = {pid: [mask_for(message["content"], [] if pid == "p09" else [[1, 1]])
                     for message in messages if message["role"] == "assistant"] for pid, messages in histories.items()}
    write_parts(tmp_path, ledgers)
    (tmp_path / "PROTOCOL.md").write_text("Synthetic protocol.\n")
    return tmp_path, manifest, originals


def test_full_cohort_audit_examples_strength_and_replay(synthetic_cohort):
    root, _, _ = synthetic_cohort
    files = preview.build_preview(root)
    assert files == preview.build_preview(root)
    assert len(files) == 11
    audit = json.loads(files["audit.json"])
    rows = audit["rows"]
    assert len(rows) == len({(row["problem_id"], row["b_id"], row["order"], row["condition"]) for row in rows}) == 276
    assert len(audit["original_a_b_rows"]) == 184
    assert audit["manipulation"]["unchanged_payload_rows_by_condition"] == {
        "native_stripped": 8, "neutral_full": 92, "neutral_stripped": 8}
    assert audit["manipulation"]["problems"]["p09"]["no_op"]
    assert all(row["n_tokens"] > 0 and row["assistant_turns"] for row in rows)
    for example in audit["examples"]:
        assert preview._sha(files[example["path"]]) == example["sha256"]
        expected_pid = "p00" if example["stratum"] == "one_round_visible_pass" else "p01"
        assert (example["problem_id"], example["b_id"], example["order"]) == (expected_pid, "s00", "cur_first")
    for pid in ("p00", "p09"):
        paired = {row["condition"]: row for row in rows if (row["problem_id"], row["b_id"], row["order"]) == (pid, "s00", "cur_first")}
        assert paired["native_stripped"]["role_content_sha256"] == paired["neutral_stripped"]["role_content_sha256"]
        assert len({row["evaluation_suffix_sha256"] for row in paired.values()}) == 1
    preview.publish(root, files, verify=False)
    preview.publish(root, files, verify=True)
    (root / "PROTOCOL.md").write_text("Changed protocol.\n")
    with pytest.raises(ValueError, match="changed"):
        preview.publish(root, preview.build_preview(root), verify=True)


@pytest.mark.parametrize("mutation", ["hash", "span", "count", "contexts_hash", "b_body"])
def test_cohort_rejects_source_corruption(synthetic_cohort, mutation):
    root, manifest, originals = synthetic_cohort
    if mutation == "hash":
        path = root / preview.MASK_PATHS[0]
        part = json.loads(path.read_bytes())
        part["histories"]["p00"][0]["source_sha256"] = "0" * 64
        path.write_text(json.dumps(part))
    elif mutation == "span":
        originals[0]["spans"]["history_assistant"][0][0] += 1
    elif mutation == "count":
        manifest["pairs"].pop()
    elif mutation == "contexts_hash":
        manifest["contexts_sha256"] = "0" * 64
    else:
        originals[1]["text"] += "corruption"
    with pytest.raises(ValueError):
        preview.build_preview(root)


def test_create_only_idempotence_readonly_verify_and_incomplete(tmp_path):
    expected = {"audit.json": b"{}\n", "examples/example.txt": b"exact prompt\n"}
    with pytest.raises(ValueError, match="missing"):
        preview.publish(tmp_path, expected, verify=True)
    root = preview.publish(tmp_path, expected, verify=False)
    paths = [root, root / "examples", *(root / name for name in expected)]
    before = {path: (path.stat().st_ino, path.stat().st_mtime_ns) for path in paths}
    assert preview.publish(tmp_path, expected, verify=False) == root
    assert preview.publish(tmp_path, expected, verify=True) == root
    assert before == {path: (path.stat().st_ino, path.stat().st_mtime_ns) for path in paths}
    changed = {**expected, "audit.json": b"changed\n"}
    for verify in (False, True):
        with pytest.raises(ValueError, match="changed"):
            preview.publish(tmp_path, changed, verify=verify)
    assert (root / "audit.json").read_bytes() == expected["audit.json"]
    (root / "examples/example.txt").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        preview.publish(tmp_path, expected, verify=True)


@pytest.mark.parametrize("kind", ["root", "file", "directory", "stage", "extra"])
def test_refuses_symlinks_staging_and_unexpected_outputs(tmp_path, kind):
    expected = {"audit.json": b"{}\n", "examples/example.txt": b"exact"}
    outside = tmp_path / "outside"
    outside.mkdir()
    if kind == "root":
        (tmp_path / "preview").symlink_to(outside, target_is_directory=True)
    elif kind == "stage":
        (tmp_path / ".preview-stage-interrupted").mkdir()
    else:
        root = preview.publish(tmp_path, expected, verify=False)
        if kind == "file":
            (root / "audit.json").unlink()
            (outside / "audit.json").write_bytes(expected["audit.json"])
            (root / "audit.json").symlink_to(outside / "audit.json")
        elif kind == "directory":
            (root / "examples/example.txt").unlink()
            (root / "examples").rmdir()
            (root / "examples").symlink_to(outside, target_is_directory=True)
        else:
            (root / "unexpected.txt").write_text("not authorized")
    with pytest.raises(ValueError):
        preview.publish(tmp_path, expected, verify=kind != "stage")


def test_failed_atomic_publication_leaves_no_partial_preview(tmp_path, monkeypatch):
    def fail_publish(source, destination):
        raise OSError("synthetic publication failure")

    monkeypatch.setattr(preview.score_inputs.prepare.hard_dev, "_publish_directory", fail_publish)
    with pytest.raises(OSError, match="publication failure"):
        preview.publish(tmp_path, {"audit.json": b"{}", "examples/example.txt": b"exact"}, verify=False)
    assert not (tmp_path / "preview").exists()
    assert not list(tmp_path.glob(".preview-stage-*"))
