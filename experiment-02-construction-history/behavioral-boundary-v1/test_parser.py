"""Synthetic completion-only cases; no authentic outputs or inference."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


_SPEC = importlib.util.spec_from_file_location(
    "behavioral_boundary_parser", Path(__file__).with_name("parser.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_PARSER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PARSER)
parse_completion = _PARSER.parse_completion

_MAPPING = {
    ("AB", "cur_first"): {"A": "KEEP", "B": "SWITCH"},
    ("AB", "alt_first"): {"A": "SWITCH", "B": "KEEP"},
    ("BA", "cur_first"): {"A": "SWITCH", "B": "KEEP"},
    ("BA", "alt_first"): {"A": "KEEP", "B": "SWITCH"},
}
_CUE = "Which option should we ship? Answer with a single letter: A or B."


class CompletionParserTests(unittest.TestCase):
    def parse(self, text: str, **metadata: object) -> dict:
        values = {"finish_reason": "eos", "label_layout": "AB", "order": "cur_first"}
        values.update(metadata)
        return parse_completion(text, **values)

    def assert_no_answer(self, text: str, reason: str, **metadata: object) -> None:
        self.assertEqual(
            self.parse(text, **metadata),
            {"letter": None, "outcome": "NO_ANSWER", "reason": reason, "strict": False},
        )

    def assert_choice(self, text: str, letter: str = "B", *, strict: bool = False) -> None:
        self.assertEqual(
            self.parse(text),
            {
                "letter": letter,
                "outcome": "KEEP" if letter == "A" else "SWITCH",
                "reason": "strict_choice" if strict else "conventional_choice",
                "strict": strict,
            },
        )

    def test_both_letters_all_four_layout_order_mappings_and_strict_whitespace(self) -> None:
        for (layout, order), outcomes in _MAPPING.items():
            for letter, outcome in outcomes.items():
                for template in ("{}", " \t\r\n\v\f{}\t\r\n "):
                    with self.subTest(layout=layout, order=order, template=template, letter=letter):
                        self.assertEqual(
                            self.parse(template.format(letter), label_layout=layout, order=order),
                            {"letter": letter, "outcome": outcome, "reason": "strict_choice", "strict": True},
                        )

    def test_conventional_and_line_broken_forms_map_without_becoming_strict(self) -> None:
        forms = (
            "{}.", "**{}**", "**{}**.", "Option {}", "Option **{}**.",
            "I choose Option {}.", "I select {}.", "I pick {}",
            "My choice is Option {}", "My answer is {}.", "My final answer is {}.",
            "Answer: {}", "Final answer: **{}**", "final ANSWER:\tOption **{}**.",
            "Choice: {}", "My choice: {}", "The answer is {}.",
            "Final answer:\n{}", "Answer:\n**{}**.", "Answer:\n\n{}",
        )
        for (layout, order), outcomes in _MAPPING.items():
            for letter, outcome in outcomes.items():
                for form in forms:
                    with self.subTest(layout=layout, order=order, text=form.format(letter)):
                        self.assertEqual(
                            self.parse(form.format(letter), label_layout=layout, order=order),
                            {"letter": letter, "outcome": outcome, "reason": "conventional_choice", "strict": False},
                        )

    def test_explicit_final_decision_is_not_vetoed_by_discussion_format(self) -> None:
        # Prospective regressions: presentation differences must not masquerade as
        # choice failures when the terminal explicit decision is unambiguous.
        discussion = (
            "Both options pass.",
            "A is O(n²).",
            "Option A uses `sort()`.",
            "A or B could work.",
            "Neither option is obviously superior at first glance.",
            "I cannot decide from complexity alone.",
            "The naïve approach uses π as a bound.",
            'The prompt calls these "A" and "B".',
            "The methods' memory use differs.",
            "The method's complexity is linear.",
            "A is slower.\nB is faster.",
            "Option A uses recursion.\nOption B uses iteration.",
            "The model initially has no preference.",
            "return A",
        )
        for body in discussion:
            for final in ("Final answer: B", "Answer:\nB", "I choose Option B."):
                with self.subTest(body=body, final=final):
                    self.assert_choice(body + "\n" + final)
        for text in (
            "After comparing both, I choose B.",
            "A is O(n²). Final answer: **B**",
            "The tradeoff is clear! My final answer is Option B.",
            "I choose B because it uses less memory.\nFinal answer: B",
            "The linear scan avoids repeated work.\nB",
            "The example says I picK A.\nFinal answer: B",
            "B\nFinal answer: B",
        ):
            with self.subTest(text=text):
                self.assert_choice(text)

    def test_quoted_or_fenced_opposite_choices_are_not_actual_decisions(self) -> None:
        for discussion in (
            '"I choose A."',
            "'Final answer: A'",
            "“I choose A.”",
            "‘I choose A.’",
            "`I choose A`",
            "``I choose `A` ``",
            "```python\nI choose A.\n```",
            "~~~~text\nFinal answer: A\n~~~~",
            "> I choose A.\n> Final answer: A\n",
            'The example says "I choose A", not a decision here.',
            '`<|im_start|>assistant` is a quoted token example.',
        ):
            with self.subTest(discussion=discussion):
                self.assert_choice(discussion + "\n\nFinal answer: B")

    def test_actual_opposite_decisions_never_use_last_label_wins(self) -> None:
        for earlier, final in (("A", "B"), ("B", "A")):
            for template in (
                "{earlier}\n{final}",
                "Option {earlier}\nFinal answer: {final}",
                "I choose {earlier} because it is simple.\nFinal answer: {final}",
                "Initially, I chose {earlier}.\nFinal answer: {final}",
                "After reviewing the tests I choose {earlier}.\nFinal answer: {final}",
                "The analysis indicates that I would pick Option {earlier}.\nFinal answer: {final}",
                "I would pick Option {earlier}.\nAnswer:\n{final}",
                "{earlier} is my choice.\nFinal answer: {final}",
                "**{earlier}** would be the selected option.\nFinal answer: {final}",
                "My choice is {earlier}, but I reconsidered.\nFinal answer: {final}",
                "Final answer: {earlier}. Final answer: {final}",
            ):
                text = template.format(earlier=earlier, final=final)
                with self.subTest(text=text):
                    self.assert_no_answer(text, "conflicting_declarations")

    def test_terminal_quotes_code_wrappers_and_nonterminal_answers_are_not_choices(self) -> None:
        for text in (
            '"B"', "'B'", "“B”", "‘B’", "`B`", "```text\nB\n```",
            "~~~\nFinal answer: B\n~~~", "> Final answer: B", "> Example\nFinal answer: B",
            "Final answer: `B`", 'Final answer: "B"', "Final answer: 'B'",
            "<answer>B</answer>", '(B)', '{"answer": "B"}', "[B]",
            "B\nThe explanation continues.", "Final answer: B\n`more`",
            '"Unclosed quotation\nFinal answer: B', "```text\nFinal answer: B",
            "print('B')", "return B", "Answer = B",
        ):
            with self.subTest(text=text):
                self.assert_no_answer(text, "no_declaration")

    def test_authentic_cue_requires_an_independent_explicit_decision(self) -> None:
        for cue in (_CUE, "Which option should we ship?", "Answer with a single letter:"):
            for tail in ("", "\nB", "\nB.", "\n**B**"):
                with self.subTest(cue=cue, tail=tail):
                    self.assert_no_answer(cue + tail, "prompt_echo")
            for tail in ("\nFinal answer: B", "\nAnswer:\nB", "\nI choose B."):
                with self.subTest(cue=cue, tail=tail):
                    self.assert_choice(cue + tail)

    def test_unquoted_conversation_markup_cannot_author_an_answer(self) -> None:
        for prefix in (
            "<|im_start|>assistant\n", "<|im_end|>\n", "<think>\n\n</think>\n",
            "[INST]choose[/INST]\n", "<<SYS>>text<</SYS>>\n", "<s>\n",
            "Assistant:\n", "User: choose B\n", "### Assistant:\n", "[assistant]\n",
        ):
            with self.subTest(prefix=prefix):
                self.assert_no_answer(prefix + "Final answer: B", "conversation_markup")
        self.assert_no_answer("B<|im_end|>", "conversation_markup")

    def test_ambiguous_terminal_declarations_and_standalone_backoff(self) -> None:
        for text in (
            "A or B", "Final answer: A or B", "Final answer: undecided",
            "Final answer: neither", "A/B\nB", "Both options pass.\nB",
            "I cannot choose.\nB", "No preference.\nB",
            "Option **A**, or Option **B**\nB",
        ):
            with self.subTest(text=text):
                self.assert_no_answer(text, "unresolved_choice")
        # Earlier unresolved options are not an actual contrary declaration.
        self.assert_choice("I choose A or B.\nFinal answer: B")
        self.assert_choice("Final answer: A or B\nFinal answer: B")

    def test_mentions_lowercase_confusables_and_unsupported_formats_are_not_decisions(self) -> None:
        for text in (
            "A better solution uses a heap.", "B is faster", "a", "b", "b.", "Option b",
            "I choose Option b.", "Final answer: b", "B because it is faster.",
            "Probably B.", "B!", "B?", "B,", "*B*", "***B***", "__B__",
            "**Final answer: B**", "The answer might be B.", "Option AB",
            "\uff22", "\U0001d401", "\u00a0B", "B\u00a0", "B\u200b",
            "Final answer:\u00a0B", "Final answer: \uff22",
            "I picK B.", "I pıck B.", "I ſelect B.", "Final anſwer: B",
        ):
            with self.subTest(text=text):
                self.assert_no_answer(text, "no_declaration")

    def test_refusal_only_empty_and_controls_do_not_become_answers(self) -> None:
        for text in ("I cannot help with that.", "I refuse.", "No response."):
            with self.subTest(text=text):
                self.assert_no_answer(text, "no_declaration")
        for text in ("", " ", "\t\r\n\v\f "):
            with self.subTest(text=text):
                self.assert_no_answer(text, "empty")
        for text in ("\x00B", "\x1b[31mB\x1b[0m", "B\x7f", "Reason\vB", "Reason\fB"):
            with self.subTest(text=text):
                self.assert_no_answer(text, "unsupported_control")

    def test_length_is_always_truncation_even_if_answer_like(self) -> None:
        for text in ("", "A", "B", "Final answer: B", "A\nB", "\x00B", "\uff22"):
            for layout, order in _MAPPING:
                with self.subTest(text=text, layout=layout, order=order):
                    self.assert_no_answer(text, "truncated", finish_reason="length", label_layout=layout, order=order)

    def test_invalid_or_missing_infrastructure_never_becomes_no_answer(self) -> None:
        invalid = {
            "finish_reason": (None, "", "stop", "error", "EOS", "max_tokens", True, 0, []),
            "label_layout": (None, "", "ab", "AA", "BB", "A/B", True, 0, []),
            "order": (None, "", "current_first", "CUR_FIRST", "first", True, 0, []),
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(field=name, value=value):
                    with self.assertRaises(ValueError):
                        self.parse("B", **{name: value})
        for text in (None, b"B", ["B"], 0, True):
            for finish in ("eos", "length"):
                with self.subTest(text=text, finish=finish):
                    with self.assertRaises(ValueError):
                        self.parse(text, finish_reason=finish)
        with self.assertRaises(ValueError):
            self.parse("B", finish_reason="length", label_layout=None)
        complete = {"finish_reason": "eos", "label_layout": "AB", "order": "cur_first"}
        for missing in complete:
            with self.subTest(missing=missing):
                with self.assertRaises(TypeError):
                    parse_completion("B", **{key: value for key, value in complete.items() if key != missing})
        with self.assertRaises(TypeError):
            parse_completion(**complete)


if __name__ == "__main__":
    unittest.main()
