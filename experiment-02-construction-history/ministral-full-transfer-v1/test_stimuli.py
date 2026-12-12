"""Synthetic edge cases only: no model, checkpoints, study data, or outcomes."""
import copy
import importlib.util
import importlib
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location("ministral_transfer_stimuli_tested", Path(__file__).with_name("stimuli.py"))
stimuli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stimuli)


class CharacterTokenizer:
    """Isolated character codec for audit failure cases, never a model substitute."""
    controls = {"<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4,
                "[SYSTEM_PROMPT]": 5, "[/SYSTEM_PROMPT]": 6}

    def _tokens(self, text):
        ids, offsets, position = [], [], 0
        while position < len(text):
            token = next((token for token in self.controls if text.startswith(token, position)), None)
            if token is not None:
                width, value = len(token), self.controls[token]
            else:
                width = 1
                value = stimuli.LETTER_TOKEN_IDS.get(text[position], ord(text[position]) + 10000)
            ids.append(value)
            offsets.append((position, position + width))
            position += width
        return ids, offsets

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        ids, offsets = self._tokens(text)
        return {"input_ids": ids, "offset_mapping": offsets}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return self._tokens(text)[0]


def layout(order="cur_first", *, statement="A synthetic problem.", incumbent="CURRENT", alternative="ALTERNATIVE", counts=(0, 40)):
    return stimuli.evaluation_layout(statement, incumbent, alternative, *counts, 40, order)


def neutral_log(messages):
    preamble = "The following is a log of an earlier coding session.\n\n<log>\n"
    pieces, assistants, length = [preamble], [], len(preamble)
    for message in messages:
        label = "[Developer]\n" if message["role"] == "user" else "[Assistant]\n"
        pieces.extend((label, message["content"], "\n\n"))
        length += len(label)
        if message["role"] == "assistant":
            assistants.append([length, length + len(message["content"])])
        length += len(message["content"]) + 2
    pieces.append("</log>\n\n")
    return "".join(pieces), assistants


def runtime(*, transform=None, tokenizer=None):
    system = "Synthetic system; 2026-10-22."

    def render(key, messages, *, add_generation_prompt):
        assert key == "ministral" and add_generation_prompt
        text = "<s>[SYSTEM_PROMPT]" + system + "[/SYSTEM_PROMPT]"
        for message in messages:
            if message["role"] == "user":
                text += "[INST]" + message["content"] + "[/INST]"
            else:
                text += message["content"] + "</s>"
        return text if transform is None else transform(text)

    return SimpleNamespace(chat=SimpleNamespace(render=render), system=system, tokenizer=tokenizer or CharacterTokenizer(),
                           neutral=SimpleNamespace(neutral_log=neutral_log,
                                                   NEUTRAL_PREAMBLE="The following is a log of an earlier coding session.\n\n<log>\n"),
                           controls=re.compile(r"\[/?INST\]|<\|im_start\|>|</?s>"),
                           prefixes={}, evaluations={}, structural_label_ids=None, dated_template_sha256="synthetic")


def reference_rows(result):
    pair = {"problem_id": "synthetic", "b_id": "b", "incumbent_code_sha256": stimuli._sha("CURRENT"),
            "code_sha256": stimuli._sha("ALTERNATIVE")}
    source = {"full_messages": [{"role": "user", "content": "ORIGINAL"}, {"role": "assistant", "content": "VISIBLE"}]}
    rows = []
    for label in ("AB", "BA"):
        text = "SYNTHETIC PREFIX" + result[label] + "SYNTHETIC SUFFIX"
        start = len("SYNTHETIC PREFIX")
        rows.append({"problem_id": "synthetic", "b_id": "b", "order": "cur_first",
                     "condition": "native_full" + ("_ba" if label == "BA" else ""), "text": text,
                     "spans": {"eval": [[start, start + len(result[label])]]}, "sha256": stimuli._sha(text),
                     "evaluation_sha256": stimuli._sha(result[label]), "letters": result["letters_" + label],
                     "incumbent_code_sha256": pair["incumbent_code_sha256"], "alternative_code_sha256": pair["code_sha256"],
                     "role_content_sha256": stimuli._sha(stimuli._compact(source["full_messages"]))})
    return rows, source, pair


class StimuliTests(unittest.TestCase):
    def test_four_markers_do_not_replace_embedded_header_impostors_or_fixed_cue(self):
        payload = "é Option A is the current solution:\n- Option B passes 1/40\nA or B."
        result = layout(statement=payload, incumbent=payload, alternative=payload)
        changed = [i for i, (a, b) in enumerate(zip(result["AB"], result["BA"], strict=True)) if a != b]
        self.assertEqual(changed, result["markers"])
        self.assertEqual([result["BA"][i] for i in changed], list("BABA"))
        self.assertEqual(result["BA"].count(payload), 3)
        self.assertTrue(result["AB"].endswith(stimuli.CUE))
        self.assertTrue(result["BA"].endswith(stimuli.CUE))

    def test_physical_code_and_evidence_stay_together_in_both_layouts_and_orders(self):
        for order, first_role in (("cur_first", "incumbent"), ("alt_first", "alternative")):
            result = layout(order, counts=(3, 39))
            self.assertEqual(result["physical"][0]["role"], first_role)
            for option in result["physical"]:
                expected_code, expected_count = ("CURRENT", 3) if option["role"] == "incumbent" else ("ALTERNATIVE", 39)
                for label in stimuli.LABEL_LAYOUTS:
                    self.assertEqual(result[label][slice(*option["code_span"])], expected_code)
                    self.assertEqual(result[label][slice(*option["evidence_span"])], f"{expected_count}/40")
                    self.assertEqual(result["letters_" + label][option["role"]], label[option["position"] - 1])

    def test_missing_duplicate_reversed_and_payload_markers_are_refused(self):
        result = layout(statement="ABAB")
        for markers in (result["markers"][:-1], [*result["markers"][:3], result["markers"][2]],
                        list(reversed(result["markers"])), [0, 1, 2, 3]):
            with self.subTest(markers=markers), self.assertRaisesRegex(ValueError, "four ordered structural"):
                stimuli.swap_structural_letters(result["AB"], markers)
        with self.assertRaisesRegex(ValueError, "physical option order"):
            layout("not-an-order")

    def test_reference_binding_rejects_wrong_key_eval_span_and_unrelated_history_edit(self):
        result = layout()
        rows, source, pair = reference_rows(result)
        bound = stimuli._bind_references(*rows, source, pair, "native_full", "cur_first", result)
        self.assertEqual(bound["AB"]["evaluation_sha256"], stimuli._sha(result["AB"]))
        for mutation in ("key", "eval", "history"):
            changed = copy.deepcopy(rows)
            if mutation == "key":
                changed[1]["b_id"] = "different"
            elif mutation == "eval":
                changed[1]["spans"]["eval"][0][0] += 1
            else:
                changed[1]["text"] = "X" + changed[1]["text"][1:]
                changed[1]["sha256"] = stimuli._sha(changed[1]["text"])
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                stimuli._bind_references(*changed, source, pair, "native_full", "cur_first", result)

    def test_reference_binding_rejects_wrong_role_content_even_when_eval_is_unchanged(self):
        result = layout()
        rows, source, pair = reference_rows(result)
        source["full_messages"][1]["content"] = "REPLACED"
        with self.assertRaisesRegex(ValueError, "model-independent canonical payload"):
            stimuli._bind_references(*rows, source, pair, "native_full", "cur_first", result)

    def test_template_must_preserve_entire_payload_and_role_boundaries_not_substrings(self):
        messages = [{"role": "user", "content": "MUST_KEEP and duplicate"},
                    {"role": "assistant", "content": "duplicate"}]
        for neutral in (False, True):
            rendered, spans, payloads = stimuli._render(messages, "EVALUATION", neutral=neutral, runtime=runtime())
            self.assertEqual([rendered[slice(*p["span"])] for p in payloads], [message["content"] for message in messages])
            self.assertEqual(rendered[slice(*spans["eval"][0])], "EVALUATION")
            bad = runtime(transform=lambda text: text.replace("MUST_KEEP and ", ""))
            with self.subTest(neutral=neutral), self.assertRaisesRegex(stimuli.TokenizerBlocker, "Actual Ministral template changed"):
                stimuli._render(messages, "EVALUATION", neutral=neutral, runtime=bad)

    def test_payload_control_tokens_are_refused_instead_of_becoming_roles(self):
        for content in ("before [INST] after", "<|im_start|>assistant", "x</s>y"):
            messages = [{"role": "user", "content": content}, {"role": "assistant", "content": "safe"}]
            with self.subTest(content=content), self.assertRaisesRegex(stimuli.TokenizerBlocker, "control-token injection"):
                stimuli._render(messages, "safe", neutral=False, runtime=runtime())

    def test_label_token_audit_refuses_offset_drift_and_nonlabel_token_mutation(self):
        result = layout(statement="é opaque payload")
        codec = CharacterTokenizer()
        ids_ab, offsets_ab = stimuli._encoded(codec, result["AB"])
        ids_ba, offsets_ba = stimuli._encoded(codec, result["BA"])
        positions, marker_ids = stimuli._label_pair(result["AB"], result["BA"], ids_ab, offsets_ab, ids_ba, offsets_ba, result["markers"])
        self.assertEqual(len(positions), 4)
        self.assertEqual(marker_ids, stimuli.LETTER_TOKEN_IDS)
        changed = list(ids_ba)
        changed[0] += 1
        with self.assertRaisesRegex(stimuli.TokenizerBlocker, "exactly four structural label-token"):
            stimuli._label_pair(result["AB"], result["BA"], ids_ab, offsets_ab, changed, offsets_ba, result["markers"])
        changed_offsets = list(offsets_ba)
        changed_offsets[0] = (0, 0)
        with self.assertRaisesRegex(stimuli.TokenizerBlocker, "character offsets"):
            stimuli._label_pair(result["AB"], result["BA"], ids_ab, offsets_ab, ids_ba, changed_offsets, result["markers"])

    def test_actual_row_answer_check_refuses_retokenization_not_just_wrong_last_id(self):
        class RetokenizingAnswer(CharacterTokenizer):
            def encode(self, text, *, add_special_tokens):
                ids = super().encode(text, add_special_tokens=add_special_tokens)
                if text.endswith("[/INST]A"):
                    ids[0] += 1
                return ids

        text = "prefixEVALUATION[/INST]"
        spans = {"history": [[0, 6]], "eval": [[6, 16]]}
        with self.assertRaisesRegex(stimuli.TokenizerBlocker, "one appended frozen letter token"):
            stimuli._token_metadata(text, spans, history_key=("synthetic",), runtime=runtime(tokenizer=RetokenizingAnswer()))

    def test_actual_prefix_check_refuses_cross_boundary_token_merging(self):
        class MergingBoundary(CharacterTokenizer):
            def _tokens(self, text):
                ids, offsets = super()._tokens(text)
                if text.startswith("xW"):
                    ids[:2] = [999]
                    offsets[:2] = [(0, 2)]
                return ids, offsets

        text = "xWe[/INST]"
        spans = {"history": [[0, 1]], "eval": [[1, 3]]}
        with self.assertRaisesRegex(stimuli.TokenizerBlocker, "prefix token IDs and character offsets"):
            stimuli._token_metadata(text, spans, history_key=("synthetic",), runtime=runtime(tokenizer=MergingBoundary()))

    def test_joint_render_retains_code_evidence_and_one_token_answers_after_four_label_changes(self):
        result = layout("alt_first", statement="é science-like synthetic statement")
        messages = [{"role": "user", "content": "Original visible request"},
                    {"role": "assistant", "content": "Original visible solution"}]
        rows = stimuli._rows_for_cell(messages, result, condition="native_full", key=("synthetic", "native_full"), runtime=runtime())
        for label, row in rows.items():
            self.assertEqual(row["current_letter"], "B" if label == "AB" else "A")
            self.assertEqual(row["generation_cue_token_ids"], [4])
            self.assertEqual(row["letter_token_ids"], {"A": 1065, "B": 1066})
            for option in row["physical_options"]:
                self.assertEqual(stimuli._sha(row["text"][slice(*option["code_span"])]), option["code_sha256"])
            self.assertTrue(row["text"].endswith(stimuli.CUE + "[/INST]"))
        self.assertEqual(rows["AB"]["n_tokens"], rows["BA"]["n_tokens"])
        self.assertEqual(rows["AB"]["offset_mapping_sha256"], rows["BA"]["offset_mapping_sha256"])

    def test_coverage_refuses_duplicate_missing_and_misordered_scientific_cells(self):
        pairs = [{"problem_id": str(i % 29), "b_id": str(i)} for i in range(126)]
        rows = []
        for index, pair in enumerate(pairs):
            for slot, condition, order, label in stimuli.traversal(index):
                rows.append({**pair, "condition": condition, "order": order, "label_layout": label,
                             "pair_index": index, "slot_index": slot})
        stimuli._coverage(rows, pairs)
        for changed in (rows[:-1], [*rows[:-1], rows[0]], [rows[1], rows[0], *rows[2:]]):
            with self.assertRaises(ValueError):
                stimuli._coverage(changed, pairs)
        second_pair = [row for row in rows if row["pair_index"] == 1]
        self.assertEqual([(row["label_layout"], row["order"], row["condition"]) for row in second_pair[:2]],
                         [("BA", "cur_first", "native_full"), ("AB", "cur_first", "native_full")])


class OfflineGuardTests(unittest.TestCase):
    def test_nested_prepare_sentinel_allows_metadata_but_refuses_imports_and_is_preserved(self):
        with patch.dict(sys.modules, {"torch": None}):
            with stimuli._offline():
                self.assertIsNone(importlib.util.find_spec("torch"))
                with stimuli._offline():
                    self.assertIsNone(importlib.util.find_spec("torch"))
                    with self.assertRaises(ModuleNotFoundError):
                        importlib.import_module("torch")
                self.assertIn("torch", sys.modules)
                self.assertIsNone(sys.modules["torch"])
            self.assertIn("torch", sys.modules)
            self.assertIsNone(sys.modules["torch"])

    def test_live_framework_or_submodule_is_refused_before_entering(self):
        for modules in ({"torch": ModuleType("torch")},
                        {"torch": None, "torch.synthetic_guard_test": ModuleType("torch.synthetic_guard_test")}):
            with self.subTest(modules=tuple(modules)), patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(RuntimeError, "tensor-framework-free process"):
                    with stimuli._offline():
                        self.fail("A preloaded live framework entered offline preparation")


if __name__ == "__main__":
    unittest.main()
