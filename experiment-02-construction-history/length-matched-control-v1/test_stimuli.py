"""Small, CPU-only consumer-visible invariants; no study artifacts are written."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

_spec = importlib.util.spec_from_file_location("matched_stimuli_under_test", Path(__file__).with_name("stimuli.py"))
stimuli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stimuli)


def character_encode(text):
    return list(text.encode("utf-8"))


class MatchedStimuliTests(unittest.TestCase):
    def test_exact_subset_consumption_preserves_fixed_candidate_order(self):
        sentences = [{"terminated_tokens": 7}, {"terminated_tokens": 11}, {"terminated_tokens": 13}]
        first = stimuli._select_sentences([1, 2, 0], sentences, 18, identity="example")
        self.assertEqual(first, [1, 0])
        self.assertEqual(sum(sentences[i]["terminated_tokens"] for i in first), 18)
        rest = [i for i in [1, 2, 0] if i not in first]
        self.assertEqual(stimuli._select_sentences(rest, sentences, 13, identity="example"), [2])

    def test_unreachable_budget_is_no_go_not_approximation(self):
        with self.assertRaisesRegex(ValueError, "pid=example turn=assistant.*no exact"):
            stimuli._select_sentences([0, 1], [{"terminated_tokens": 8}, {"terminated_tokens": 12}], 19,
                                      identity="pid=example turn=assistant")

    def test_corpus_rejects_duplicated_sentence_with_different_case(self):
        with self.assertRaisesRegex(ValueError, "duplicated sentence"):
            stimuli._leakage(["Soft leaves gather beneath the garden wall.", "SOFT LEAVES GATHER BENEATH THE GARDEN WALL."], label="corpus")

    def test_corpus_rejects_long_repeated_phrase_in_distinct_sentences(self):
        repeated = "Soft leaves gather beneath the garden wall beside a quiet narrow dusty wooden gate"
        with self.assertRaisesRegex(ValueError, "duplicated 12-word ngram"):
            stimuli._leakage([repeated + " near tall reeds.", repeated + " under pale clouds."], label="corpus")

    def test_corpus_rejects_code_role_evidence_and_decision_cues(self):
        for text in ("The assistant rests beside the garden wall.", "The score rests beside the garden wall.",
                     "The gate has three pale wooden panels.", "The gate reveals hidden evidence nearby.",
                     "The gate contains `quiet` wooden panels.", "Choose a pale gate beside the garden wall."):
            with self.subTest(text=text), self.assertRaises(ValueError):
                stimuli._leakage([text], label="corpus")

    def test_short_adjacent_word_loop_is_rejected_below_long_ngram_threshold(self):
        with self.assertRaisesRegex(ValueError, "adjacent word loop"):
            stimuli._leakage(["Pale reeds sway pale reeds sway pale reeds sway."], label="corpus")

    def test_corpus_requires_complete_excerpts_and_records_utf8_boundaries(self):
        raw = "Pale leaves gather beneath the garden wall.\n\nDamp reeds lean across the quiet marsh.\n".encode()
        sentences, audit = stimuli._corpus(raw, character_encode)
        for row in sentences:
            left, right = row["utf8_span"]
            self.assertEqual(raw[left:right].decode(), row["text"])
        self.assertEqual(audit["sentence_delimiter_token_delta"], 2)
        with self.assertRaisesRegex(ValueError, "outside complete|Missing complete"):
            stimuli._corpus(b"Pale leaves gather beneath the garden wall. Broken trailing fragment\n", character_encode)

    def test_history_preserves_first_user_and_terminal_code_without_reusing_prose(self):
        raw = ("Pale leaves gather beneath the garden wall.\n\n"
               "Damp reeds lean across the quiet marsh.\n\n"
               "Warm amber light settles across the empty stone courtyard.\n").encode()
        sentences, corpus_audit = stimuli._corpus(raw, character_encode)
        canonical = "```python\ndef f():\n    return 1\n```"
        lengths = [len(row["text"].encode()) for row in sentences]
        original = [{"role": "user", "content": "Choose 2 options and inspect this code."},
                    {"role": "assistant", "content": "x" * lengths[0]},
                    {"role": "user", "content": "x" * lengths[1]},
                    {"role": "assistant", "content": "x" * (lengths[2] + 2 + len(canonical))}]
        source = {"pair": {"problem_id": "example"}, "full_messages": original,
                  "raw_full_messages": original, "incumbent_code": "def f():\n    return 1",
                  "final_code_messages": [original[0], {"role": "assistant", "content": canonical}]}
        legacy = SimpleNamespace(visible_history=lambda messages, runtime: (messages, []))
        messages, audit = stimuli._make_history(source, sentences, corpus_audit, character_encode, legacy, None)
        self.assertEqual(messages[0], original[0])
        self.assertEqual([m["role"] for m in messages], [m["role"] for m in original])
        self.assertEqual([len(character_encode(m["content"])) for m in messages],
                         [len(character_encode(m["content"])) for m in original])
        self.assertTrue(messages[-1]["content"].endswith(canonical))
        self.assertEqual(messages[-1]["content"].rsplit("```", 1)[1], "")
        final_audit = audit["turns"][-1]
        self.assertEqual(messages[-1]["content"][final_audit["canonical_start_chars_in_payload"]:], canonical)
        self.assertEqual(final_audit["canonical_start_tokens_in_payload"] + final_audit["canonical_payload_tokens"],
                         final_audit["achieved_payload_tokens"])
        selected = [i for turn in audit["turns"] for i in turn["corpus_sentence_indices"]]
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(audit["generated_filler_checks"]["code_role_evidence_number_decision_markers"], 0)
        self.assertEqual(stimuli._make_history(source, sentences, corpus_audit, character_encode, legacy, None), (messages, audit))


if __name__ == "__main__":
    unittest.main()
