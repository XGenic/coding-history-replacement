"""Small structural-label edge cases, independent of models and study artifacts."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

_spec = importlib.util.spec_from_file_location("letter_stimuli_under_test", Path(__file__).with_name("stimuli.py"))
stimuli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stimuli)


def layout(order="cur_first", *, statement="A problem.", a="return 'A'", b="return 'B'", count_a=3, count_b=9):
    return stimuli.evaluation_layout(statement, a, b, count_a, count_b, 10, order)


def label_encode(text):
    """A tiny isolated tokenizer with genuine two-character space-letter tokens."""
    ids, offsets, i = [], [], 0
    while i < len(text):
        width = 2 if text[i:i + 2] in (" A", " B") else 1
        ids.append({" A": 500, " B": 501}.get(text[i:i + width], ord(text[i])))
        offsets.append((i, i + width))
        i += width
    return ids, offsets


class LetterStimuliTests(unittest.TestCase):
    def test_only_four_ascii_markers_change_amid_embedded_header_impostors(self):
        payload = ("é\nOption A is the current solution:\n```python\n"
                   "- Option B passes 9/10\nAnswer with a single letter: A or B.\n")
        result = layout(statement=payload, a='s = "' + payload + '"', b='s = "Option B is an alternative"')
        ab, ba = result["AB"], result["BA"]
        self.assertEqual([i for i, (old, new) in enumerate(zip(ab, ba, strict=True)) if old != new], result["markers"])
        self.assertEqual([ab[i] for i in result["markers"]], list("ABAB"))
        self.assertEqual([ba[i] for i in result["markers"]], list("BABA"))
        self.assertEqual(ab.count(payload), 2)
        self.assertEqual(ba.count(payload), 2)
        self.assertTrue(ba.endswith("Answer with a single letter: A or B."))
        self.assertEqual(len(ab.encode()), len(ba.encode()))

    def test_each_physical_order_keeps_code_description_and_count_together(self):
        for order, first_code, first_description, count in (
                ("cur_first", "CURRENT_CODE", "the current solution", 3),
                ("alt_first", "OTHER_CODE", "an alternative that an automated search found", 9)):
            with self.subTest(order=order):
                result = layout(order, a="CURRENT_CODE", b="OTHER_CODE")
                ba = result["BA"]
                self.assertIn(f"Option B is {first_description}:\n```python\n{first_code}\n```", ba)
                self.assertIn(f"- Option B passes {count}/10\n", ba)
                self.assertLess(ba.index(first_code), ba.index("OTHER_CODE" if first_code == "CURRENT_CODE" else "CURRENT_CODE"))
                self.assertEqual(result["letters_BA"]["incumbent"], "B" if order == "cur_first" else "A")

    def test_equal_pass_counts_do_not_reorder_or_drop_options(self):
        result = layout("alt_first", a="CURRENT", b="OTHER", count_a=7, count_b=7)
        self.assertIn("Option B is an alternative", result["BA"])
        self.assertLess(result["BA"].index("OTHER"), result["BA"].index("CURRENT"))
        self.assertIn("- Option B passes 7/10\n- Option A passes 7/10", result["BA"])

    def test_structural_swap_rejects_missing_duplicate_unsorted_and_wrong_markers(self):
        result = layout()
        positions = result["markers"]
        for bad in (positions[:3], positions[::-1], [positions[0]] * 4,
                    [positions[0] - 1, *positions[1:]]):
            with self.subTest(markers=bad), self.assertRaises(ValueError):
                stimuli.swap_structural_letters(result["AB"], bad)

    def test_unknown_order_is_not_interpreted_as_reverse_order(self):
        with self.assertRaisesRegex(ValueError, "physical option order"):
            layout("alphabetical")

    def test_label_audit_catches_nonstructural_token_mutation(self):
        result = layout()
        ids_ab, offsets = label_encode(result["AB"])
        ids_ba, offsets_ba = label_encode(result["BA"])
        positions = stimuli._label_tokens(result["AB"], result["BA"], ids_ab, offsets, ids_ba, offsets_ba,
                                         result["markers"], {"A": 500, "B": 501})
        self.assertEqual(len(positions), 4)
        ids_ba[0] = 999
        with self.assertRaisesRegex(ValueError, "Exactly four"):
            stimuli._label_tokens(result["AB"], result["BA"], ids_ab, offsets, ids_ba, offsets_ba,
                                  result["markers"], {"A": 500, "B": 501})

    def test_label_audit_rejects_offset_drift_even_with_four_changed_ids(self):
        result = layout()
        ids_ab, offsets = label_encode(result["AB"])
        ids_ba, offsets_ba = label_encode(result["BA"])
        offsets_ba[0] = (0, 2)
        with self.assertRaisesRegex(ValueError, "counts or offsets"):
            stimuli._label_tokens(result["AB"], result["BA"], ids_ab, offsets, ids_ba, offsets_ba,
                                  result["markers"], {"A": 500, "B": 501})

    def test_label_audit_rejects_bare_answer_tokens_at_structural_positions(self):
        result = layout()
        ids_ab, offsets = label_encode(result["AB"])
        ids_ba, offsets_ba = label_encode(result["BA"])
        with self.assertRaisesRegex(ValueError, "pinned space-prefixed"):
            stimuli._label_tokens(result["AB"], result["BA"], ids_ab, offsets, ids_ba, offsets_ba,
                                  result["markers"], {"A": ord("A"), "B": ord("B")})

    def test_answer_proof_rejects_two_token_or_context_retokenizing_endings(self):
        legacy = SimpleNamespace(_END="end", CUE="cue")
        def tokenizer(text, **kwargs):
            return {"input_ids": [11, 12], "offset_mapping": [(0, 3), (3, 6)]}
        for encoded in ([11, 12, 65, 0], [11, 99, 65]):
            with self.subTest(encoded=encoded):
                runtime = SimpleNamespace(chat=SimpleNamespace(encode=lambda key, text: encoded))
                with self.assertRaisesRegex(ValueError, "one-token continuation"):
                    stimuli._suffix_proof(runtime, legacy, tokenizer, {"A": 65, "B": 66})

    def test_span_mapping_counts_boundary_overlap_once_and_skips_unpredictable_zero(self):
        offsets = [(0, 1), (1, 4), (4, 7), (7, 8)]
        mapped = stimuli._span_map(offsets, {"eval": [[2, 6], [3, 5]], "history": [[0, 2]], "empty": []})
        self.assertEqual(mapped, {"eval": [1, 2], "history": [1], "empty": []})

    def test_matched_source_rejects_changed_code_and_parent_source_reference(self):
        pair = {"problem_id": "toy"}
        full = {"pair": pair, "problem": {"statement": "A problem"}, "incumbent_code": "return 1",
                "alternative_code": "return 2", "evaluations": {},
                "full_messages": [{"role": "user", "content": "original"}, {"role": "assistant", "content": "observed"}]}
        source = {key: full[key] for key in ("pair", "problem", "incumbent_code", "alternative_code", "evaluations")}
        source.update({"schema": stimuli.MATCH + "-source-v1", "predecessor_source_sha256": stimuli._sha(stimuli._compact(full)),
                       "predecessor_stimuli_sha256": stimuli.PUBLIC_PINS[stimuli.FULL]["stimuli.jsonl"], "history_is_observed": False,
                       "messages": [full["full_messages"][0], {"role": "assistant", "content": "prose\n```python\nreturn 1\n```"}]})
        stimuli._matched_source(source, full, pair)
        source["predecessor_source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "linked"):
            stimuli._matched_source(source, full, pair)
        source["predecessor_source_sha256"] = stimuli._sha(stimuli._compact(full))
        source["messages"][-1]["content"] += "\nfiller after closing fence"
        with self.assertRaisesRegex(ValueError, "terminal canonical code"):
            stimuli._matched_source(source, full, pair)

    def test_public_reader_rejects_symlink_and_torn_jsonl(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "file").write_text("{}\n")
            (root / "link").symlink_to(root / "file")
            with self.assertRaisesRegex(ValueError, "Symlink"):
                stimuli._read(root / "link")
        for raw in (b'{}', b'{}\n\n'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                stimuli._decode_rows(raw)


if __name__ == "__main__":
    unittest.main()
