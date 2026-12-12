"""CPU-only input tests and reproducible independent V7-Tekken reference audit.

Reference recipe (temporary env only, never change the experiment environment):
  uv venv --python ../.venv/bin/python /tmp/mistral-reference
  uv pip install --python /tmp/mistral-reference/bin/python mistral-common==1.13.1 tiktoken==0.14.0 regex==2026.12.10 pydantic==2.14.4 numpy==2.5.5
  /tmp/mistral-reference/bin/python -I -B test_prepare.py --reference-qa
The reference command creates its artifact once, then checks exact reproduction.
It imports no Transformers/Torch and opens no weights.
The resulting model/tokenizer-reference-qa.json is pinned in the release lock.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mistral_panel_prepare", HERE / "prepare.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

FIXTURE_MESSAGES = [
    {"role": "user", "content": "HTTPServer XMLHttpRequest ABCDef 1234567890\r\nnaïve e\u0301 👩🏽‍💻 中文\t\u00a0x//y / a I'LL don't"},
    {"role": "assistant", "content": "One complete historical turn.\nNo generated prefill.\n"},
    {"role": "user", "content": " A or B?\nReturn exactly one plain letter."},
]


def _reference_parse(text):
    if not text.startswith("<s>[SYSTEM_PROMPT]") or not text.endswith("[/INST]"):
        raise ValueError("Unexpected HF native envelope")
    system, remaining = text[len("<s>[SYSTEM_PROMPT]"):].split("[/SYSTEM_PROMPT]", 1)
    messages = [{"role": "system", "content": system}]
    while remaining:
        if not remaining.startswith("[INST]"):
            raise ValueError("Unexpected HF native role")
        content, remaining = remaining[len("[INST]"):].split("[/INST]", 1)
        messages.append({"role": "user", "content": content})
        if remaining:
            content, remaining = remaining.split("</s>", 1)
            messages.append({"role": "assistant", "content": content})
    return messages


def reference_audit():
    """Compare the entire frozen panel to real mistral-common, message by message."""
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    if importlib.metadata.version("mistral-common") != "1.13.1":
        raise ValueError("Reference mistral-common1.13.1 required")
    tekken_digest = "c4b90a968dbc67ef3975129d0b78a2e3cbb6bea340ab9205f22e8a0308b1ffc5"
    tekken = p.loads(p.regular(HERE / "model/tekken.json", tekken_digest))
    native = MistralTokenizer.from_file(HERE / "model/tekken.json")
    if type(native.instruct_tokenizer).__name__ != "InstructTokenizerV7":
        raise ValueError("Expected official V7 native instruct tokenizer")
    encoder = native.instruct_tokenizer.tokenizer
    source_plan = p.loads(p.regular(HERE / "plan.json"))
    rows = [p.loads(line) for line in p.regular(HERE / "prompts.jsonl").splitlines()]
    if len(rows) != 80:
        raise ValueError("Full frozen 80-prompt comparison required")

    def compare(messages, expected_ids=None, expected_text=None):
        ids = native.encode_chat_completion(ChatCompletionRequest(messages=messages)).tokens
        segments, segmented = [], [encoder.bos_id]
        for message in messages:
            role, content = message["role"], message["content"]
            delimiters = {"system": ([17], [18]), "user": ([3], [4]), "assistant": ([], [2])}
            prefix, suffix = delimiters[role]
            segment = [*prefix, *encoder.encode(content, bos=False, eos=False), *suffix]
            start = len(segmented)
            segmented.extend(segment)
            segments.append({"role": role, "content_sha256": p.sha(content), "start": start, "end": len(segmented),
                             "token_ids_sha256": p.sha(p.compact(segment))})
        if segmented != ids:
            raise ValueError("Real native V7 differs from independently segmented native sequence")
        raw = b"".join(encoder.id_to_byte_piece(i, special_token_policy=SpecialTokenPolicy.KEEP) for i in ids)
        text = raw.decode("utf-8")
        if expected_ids is not None and ids != expected_ids:
            first = next((i for i, pair in enumerate(zip(ids, expected_ids)) if pair[0] != pair[1]), min(len(ids), len(expected_ids)))
            raise ValueError(f"HF/native sequence mismatch at token {first}; lengths {len(expected_ids)}/{len(ids)}")
        if expected_text is not None and text != expected_text:
            raise ValueError("Native contiguous bytes differ from native HF rendered text")
        return {"token_ids_sha256": p.sha(p.compact(ids)), "prompt_sha256": p.sha(text), "n_tokens": len(ids),
                "n_bytes": len(raw), "segments": segments}, ids, text

    cells = []
    for row, cell in zip(rows, source_plan["cells"], strict=True):
        messages = _reference_parse(row["text"])
        if p.sha(p.compact(messages[1:])) != cell["role_content_sha256"]:
            raise ValueError("Source semantic hash mismatch")
        result, _, _ = compare(messages, row["token_ids"], row["text"])
        cells.append({**{f: row[f] for f in p.IDENTITY_FIELDS}, "role_content_sha256": cell["role_content_sha256"], **result})
    system = _reference_parse(rows[0]["text"])[0]
    result, ids, text = compare([system, *FIXTURE_MESSAGES])
    fixture = {"messages": FIXTURE_MESSAGES, "text": text, "token_ids": ids, **result}
    labels = {letter: encoder.encode(letter, bos=False, eos=False) for letter in ("A", "B")}
    if labels != {"A": [1065], "B": [1066]}:
        raise ValueError("Native plain label IDs changed")
    distribution = importlib.metadata.distribution("mistral-common")
    source_names = ["base.py", "tokens/tokenizers/base.py", "tokens/tokenizers/tekken.py", "tokens/tokenizers/instruct.py",
                    "tokens/tokenizers/mistral.py", "protocol/instruct/normalize.py", "protocol/instruct/validator.py",
                    "protocol/instruct/messages.py", "protocol/instruct/request.py"]
    sources = {"mistral_common/" + name: p.sha(Path(distribution.locate_file("mistral_common/" + name)).read_bytes())
               for name in source_names}
    for package in ("tiktoken", "regex"):
        dist = importlib.metadata.distribution(package)
        for filename in dist.files:
            if str(filename).endswith(".so"):
                sources[str(filename)] = p.sha(Path(dist.locate_file(filename)).read_bytes())
    artifact = {"schema": "mistral-small-final-tokenizer-reference-qa-v1", "model_id": p.MODEL_ID, "revision": p.REVISION,
                "tekken_sha256": tekken_digest, "reference": {"tokenizer_class": "InstructTokenizerV7",
                    "versions": {name: importlib.metadata.version(name) for name in
                                 ("mistral-common", "tiktoken", "regex", "pydantic", "numpy")}, "sources": sources},
                "official_pattern": tekken["config"]["pattern"], "prompt_count": 80, "prompt_mismatches": 0,
                "segmented_native_sequences_equal": True, "contiguous_token_bytes_equal": True,
                "label_token_ids": {letter: ids[0] for letter, ids in labels.items()},
                "cells": cells, "fixtures": [fixture]}
    raw = p.pretty(artifact)
    target = HERE / "model/tokenizer-reference-qa.json"
    if target.exists():
        if p.regular(target) != raw:
            raise ValueError("Independent native reference artifact did not reproduce exactly")
    else:
        p.create(target, raw)
    print("model/tokenizer-reference-qa.json", len(raw), p.sha(raw))


class PrepareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.rows = p.verified_inputs(HERE)
        cls.tok = p.load_tokenizer(HERE)
        cls.qa = p.loads(p.regular(HERE / "model/tokenizer-reference-qa.json"))

    def test_all_native_sequences_match_independent_v7_reference(self):
        for row, reference in zip(self.rows, self.qa["cells"], strict=True):
            with self.subTest(problem=row["problem_id"], condition=row["condition"], kind=row["kind"]):
                messages = p.parse_prompt(self.tok, row["text"])
                native = self.tok.apply_chat_template(p._messages(self.tok, messages), tokenize=True, tools=None,
                                                      add_generation_prompt=True, continue_final_message=False, return_dict=False)
                self.assertEqual(native, row["token_ids"])
                self.assertEqual(p.sha(p.compact(native)), reference["token_ids_sha256"])
                self.assertEqual(p.sha(row["text"]), reference["prompt_sha256"])
                self.assertEqual(p.sha(p.compact(messages)), reference["role_content_sha256"])

    def test_unicode_case_digits_whitespace_native_fixture(self):
        for fixture in self.qa["fixtures"]:
            self.assertEqual(p.render(self.tok, fixture["messages"]), fixture["text"])
            ids = self.tok.encode(fixture["text"], add_special_tokens=False)
            self.assertEqual(ids, fixture["token_ids"])
            self.assertEqual(p.validate_prompt(self.tok, fixture["text"], ids), fixture["messages"])

    def test_semantic_roles_exactly_match_original_granite_material(self):
        old_raw = p.regular(HERE.parent / "granite-calibration-v1/input/prompts.jsonl",
                            p.SOURCE_PINS["granite-calibration-v1/input/prompts.jsonl"])
        for old, new, cell in zip(map(p.loads, old_raw.splitlines()), self.rows, self.plan["cells"], strict=True):
            self.assertEqual(p._recover_granite(old["text"]), p.parse_prompt(self.tok, new["text"]))
            self.assertEqual(tuple(old[f] for f in p.IDENTITY_FIELDS), tuple(new[f] for f in p.IDENTITY_FIELDS))
            self.assertEqual(new["token_ids"].count(1), 1)
            self.assertEqual(new["token_ids"][-1], 4)
            self.assertLessEqual(cell["n_tokens"] + 128, 32768)

    def test_swapped_letters_and_directed_targets_fail(self):
        for number in (0, 8, 48):
            cell, row = self.plan["cells"][number], self.rows[number]
            expected = {f: cell[f] for f in p.IDENTITY_FIELDS}
            for field, replacement in (("keep_letter", cell["switch_letter"]),
                                       ("switch_letter", cell["keep_letter"]),
                                       ("control_target_letter", "A" if cell["control_target_letter"] != "A" else "B")):
                with self.subTest(cell=number, field=field), self.assertRaises(ValueError):
                    changed = {**cell, field: replacement}
                    p._check_cell(changed, row, expected, number // 10)
            if cell["kind"] == "directed":
                with self.assertRaises(ValueError):
                    p._check_cell({**cell, "control_target": "alternative" if cell["control_target"] == "current" else "current"},
                                  row, expected, number // 10)

    def test_control_injection_prefill_and_duplicate_bos_fail(self):
        for injected in ("[/INST]", "</s>", "[SYSTEM_PROMPT]", "<SPECIAL_999>"):
            with self.subTest(injected=injected), self.assertRaises(ValueError):
                p.render(self.tok, [{"role": "user", "content": "Question " + injected}])
        row = self.rows[0]
        for text, ids in ((row["text"] + "A", [*row["token_ids"], 1065]),
                          ("<s>" + row["text"], [1, *row["token_ids"]]),
                          (row["text"], [*row["token_ids"][:-1], 3])):
            with self.assertRaises(ValueError):
                p.validate_prompt(self.tok, text, ids)

    def test_identity_seed_and_token_mutations_fail(self):
        cell, row = self.plan["cells"][0], self.rows[0]
        expected = {f: cell[f] for f in p.IDENTITY_FIELDS}
        for changed in ({**cell, "seed": True}, {**cell, "seed": cell["seed"] + 1}, {**cell, "label_layout": "BA"}):
            with self.assertRaises(ValueError):
                p._check_cell(changed, row, expected, 0)
        changed = copy.deepcopy(row)
        changed["token_ids"][200] = (changed["token_ids"][200] + 1) % 131072
        with self.assertRaises(ValueError):
            p._check_cell(cell, changed, expected, 0)
        self.assertEqual(len({c["seed"] for c in self.plan["cells"]}), 80)

    def test_release_manifest_binds_every_input(self):
        names = {"prepare.py", "model-lock.json", "plan.json", "prompts.jsonl", "model/upstream-tree.json",
                 "model/tokenizer-reference-qa.json", *("model/" + name for name in p.METADATA_NAMES)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"frozen input\n")
            manifest = "".join(p.sha(b"frozen input\n") + "  " + name + "\n" for name in sorted(names))
            (root / "SHA256SUMS").write_text(manifest)
            p._manifest(root)
            (root / "prompts.jsonl").write_bytes(b"substituted panel\n")
            with self.assertRaises(ValueError):
                p._manifest(root)


if __name__ == "__main__":
    if sys.argv[1:] == ["--reference-qa"]:
        reference_audit()
    else:
        unittest.main()
