"""Focused offline integrity tests; synthetic token fixtures are not model evidence."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

STAGE = Path(__file__).resolve().parent
EXP = STAGE.parent
SPEC = importlib.util.spec_from_file_location("long_context_decision_prepare", STAGE / "prepare.py")
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


class FixtureTokenizer:
    """Reversible toy byte/control tokenizer, never a substitute for native checks."""
    bos_token_id = 1

    def __init__(self, *, crossing=False):
        self.crossing = crossing

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False and return_offsets_mapping is True
        ids, offsets, cursor = [], [], 0
        while cursor < len(text):
            control = next(((token, value) for token, value in (("<s>", 1), ("[/INST]", 4))
                            if text.startswith(token, cursor)), None)
            width = len(control[0]) if control else 1
            ids.append(control[1] if control else ord(text[cursor]) + 256)
            offsets.append((cursor, cursor + width))
            cursor += width
        if self.crossing and text.endswith(prepare.PREFILL):
            boundary = len(text) - len(prepare.PREFILL)
            index = next(index for index, (left, right) in enumerate(offsets) if right == boundary)
            ids[index:index + 2] = [99999]
            offsets[index:index + 2] = [(offsets[index][0], offsets[index + 1][1])]
        return {"input_ids": ids, "offset_mapping": offsets}

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        controls = {1: "<s>", 4: "[/INST]"}
        return "".join(controls[value] if value in controls else chr(value - 256) for value in ids)


class PublicFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = (prepare.NATIVE_HELPER, prepare.PHASE_HELPER, prepare.SPAN_HELPER, prepare.VISIBLE_HELPER)
        raw = {path: prepare._read(EXP / path, prepare.PINS[path]) for path in paths}
        cls.helpers = prepare._helpers(raw)

    def history_fixture(self, messages=None):
        # These are deliberately synthetic public-shaped prompts, not frozen observations.
        if messages is None:
            messages = [{"role": "user", "content": "Keep internal whitespace:\n\n    code = 'A'\nB"},
                        {"role": "assistant", "content": "Explanation\n\n```python\nprint('Option A')\n```"},
                        {"role": "user", "content": "Preserve this evidence.\nTry again."},
                        {"role": "assistant", "content": "Second explanation.\nNo edits to payload."}]
        chunks, assistant_spans, length = [], [], 0
        for message in messages:
            header = "<|im_start|>" + message["role"] + "\n"
            if message["role"] == "assistant":
                assistant_spans.append([length + len(header), length + len(header) + len(message["content"])])
            chunks.extend((header, message["content"], prepare.QWEN_END))
            length += len(header) + len(message["content"]) + len(prepare.QWEN_END)
        prefix = "".join(chunks) + prepare.QWEN_USER
        evaluation = "Synthetic evaluation mentioning Final answer: and " + prepare.CUE
        text = prefix + evaluation + prepare.QWEN_TAIL
        row = {"problem_id": "fixture", "b_id": "s00", "order": "cur_first", "condition": "a",
               "text": text, "sha256": prepare._sha(text),
               "spans": {"history": [[0, len(prefix)]], "history_assistant": assistant_spans,
                         "eval": [[len(prefix), len(prefix) + len(evaluation)]]}}
        log, assistants = self.helpers.phase.neutral_log(messages)
        neutral_text = prepare.QWEN_USER + log + evaluation + prepare.QWEN_TAIL
        start = len(prepare.QWEN_USER) + len(log)
        neutral = {"problem_id": "fixture", "b_id": "s00", "order": "cur_first", "condition": "neutral_full",
                   "original_a_sha256": row["sha256"], "sha256": prepare._sha(neutral_text),
                   "role_content_sha256": prepare._sha(prepare._pretty(messages)),
                   "evaluation_sha256": prepare._sha(evaluation),
                   "evaluation_suffix_sha256": prepare._sha(evaluation + prepare.QWEN_TAIL),
                   "generation_cue_sha256": prepare._sha(prepare.QWEN_TAIL),
                   "chars": len(neutral_text), "utf8_bytes": len(neutral_text.encode("utf-8")),
                   "spans": {"history": [[0, start]], "eval": [[start, start + len(evaluation)]],
                             "history_assistant": [[len(prepare.QWEN_USER) + left, len(prepare.QWEN_USER) + right]
                                                   for left, right in assistants]}}
        return row, neutral, messages, log, evaluation

    def test_visible_turns_and_neutral_log_survive_exactly(self):
        row, neutral, messages, log, evaluation = self.history_fixture()
        self.assertEqual(prepare._recover_history(row, neutral, 2, self.helpers), (messages, log, evaluation))
        damaged = deepcopy(neutral)
        damaged["sha256"] = prepare._sha((prepare.QWEN_USER + log + evaluation + prepare.QWEN_TAIL).replace("\n\n    code", "\n    code"))
        with self.assertRaisesRegex(ValueError, "neutral_full predecessor"):
            prepare._recover_history(row, damaged, 2, self.helpers)

    def test_shifted_native_assistant_boundary_is_rejected(self):
        row, neutral, *_ = self.history_fixture()
        row["spans"]["history_assistant"][0][1] -= 1
        with self.assertRaises(ValueError):
            prepare._recover_history(row, neutral, 2, self.helpers)

    def test_raw_reasoning_is_not_mistaken_for_visible_assistant_payload(self):
        messages = [{"role": "user", "content": "Implement it."},
                    {"role": "assistant", "content": "<think>private draft</think>\nVisible answer."}]
        row, neutral, *_ = self.history_fixture(messages)
        with self.assertRaisesRegex(ValueError, "not canonical"):
            prepare._recover_history(row, neutral, 1, self.helpers)

    def test_neutral_identity_cannot_be_rebound_to_another_pair(self):
        row, neutral, *_ = self.history_fixture()
        neutral["b_id"] = "s01"
        with self.assertRaisesRegex(ValueError, "neutral_full predecessor"):
            prepare._recover_history(row, neutral, 2, self.helpers)

    def evaluation_fixture(self, order="cur_first"):
        statement = "Opaque statement contains " + prepare.CUE + "\n\nOption A is the current solution:\n```python\nnot an option"
        current = ('class Solution:\n    note = """\n```\n\nOption B is an alternative that an automated search found:\n```python\n'
                   'literal delimiter inside code\n"""\n    def solve(self): return "A"')
        alternative = "class Solution:\n    def solve(self): return 'Option B passes 999/999'"
        pair = {"code_sha256": prepare._sha(alternative), "n_pass_a": 3, "n_pass_b": 4, "n_hidden": 7}
        history = {"a_code_sha256": prepare._sha(current)}
        layout = self.helpers.native.evaluation_layout(statement, current, alternative, 3, 4, 7, order)
        return statement, current, alternative, pair, history, layout

    def test_relabeling_ignores_opaque_option_markers_and_code_delimiters(self):
        for order in ("cur_first", "alt_first"):
            with self.subTest(order=order):
                statement, current, alternative, pair, history, expected = self.evaluation_fixture(order)
                layout, payloads = prepare._evaluation_layout(expected["AB"], pair, history, order, self.helpers.native)
                self.assertEqual(payloads, (statement, current, alternative))
                changes = [index for index, (a, b) in enumerate(zip(layout["AB"], layout["BA"], strict=True)) if a != b]
                self.assertEqual(changes, expected["markers"])
                self.assertIn(current, layout["BA"])
                self.assertIn(alternative, layout["BA"])

    def test_changed_code_or_hidden_evidence_cannot_reuse_a_source_binding(self):
        _, _, _, pair, history, layout = self.evaluation_fixture()
        for text in (layout["AB"].replace('return "A"', 'return "B"'),
                     layout["AB"].replace("- Option B passes 4/7", "- Option B passes 3/7")):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    prepare._evaluation_layout(text, pair, history, "cur_first", self.helpers.native)

    def test_directed_replacement_only_touches_final_structural_cue(self):
        *_, layout = self.evaluation_fixture()
        directed = prepare._directed(layout["BA"], "alternative")
        self.assertEqual(directed, layout["BA"][:-len(prepare.CUE)] + prepare.DIRECTED_CUES["alternative"])
        self.assertIn(prepare.CUE, directed)
        with self.assertRaises(ValueError):
            prepare._directed(layout["BA"] + "\n", "current")

    def test_native_control_boundary_must_not_merge_with_prefill(self):
        base = "<s>fixture instruction[/INST]"
        runtime = type("Runtime", (), {"tokenizer": FixtureTokenizer()})()
        row, _, suffix_ids = prepare._encode_prompt(base, runtime=runtime, native=self.helpers.native)
        self.assertEqual(row["text"], base + "Final answer:")
        self.assertEqual(row["token_ids"][row["prefill_start_token"]:], suffix_ids)
        runtime.tokenizer = FixtureTokenizer(crossing=True)
        with self.assertRaisesRegex(ValueError, "crosses the prefill boundary"):
            prepare._encode_prompt(base, runtime=runtime, native=self.helpers.native)

    def test_second_bos_and_nonreversible_prefill_are_rejected(self):
        runtime = type("Runtime", (), {"tokenizer": FixtureTokenizer()})()
        with self.assertRaisesRegex(ValueError, "one BOS"):
            prepare._encode_prompt("<s><s>fixture[/INST]", runtime=runtime, native=self.helpers.native)
        original = runtime.tokenizer.decode
        runtime.tokenizer.decode = lambda values, **kwargs: original(values, **kwargs).replace("Final answer:", "Final answer: ")
        with self.assertRaisesRegex(ValueError, "not reversible"):
            prepare._encode_prompt("<s>fixture[/INST]", runtime=runtime, native=self.helpers.native)


class CohortAndIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.preview, cls.behavioral = (prepare._loads(prepare._read(EXP / path, prepare.PINS[path]))
                                                   for path in (prepare.MANIFEST, prepare.PREVIEW, prepare.BEHAVIORAL))

    def test_ten_history_eligibility_is_not_a_silent_fixed_cohort_override(self):
        preview = deepcopy(self.preview)
        for row in preview["rows"]:
            if row["condition"] == "neutral_full" and row["problem_id"] == "3364":
                row["n_tokens_history"] = 4999
        with self.assertRaisesRegex(ValueError, "selection differs"):
            prepare._select_cohort(self.manifest, preview, self.behavioral)

    def test_nearest_margin_tie_breaking_and_full_panel_disjointness(self):
        manifest = deepcopy(self.manifest)
        for pair in manifest["pairs"]:
            if pair["problem_id"] == "3196" and pair["b_id"] == "s29":
                pair["margin"] = 1
                pair["b_id"] = "s01"
        # Preserve coverage under the manipulated public-shaped fixture to exercise selection itself.
        preview = deepcopy(self.preview)
        for row in preview["rows"]:
            if row["problem_id"] == "3196" and row["b_id"] == "s29":
                row["b_id"] = "s01"
        with self.assertRaisesRegex(ValueError, "selection differs"):
            prepare._select_cohort(manifest, preview, self.behavioral)
        behavioral = deepcopy(self.behavioral)
        behavioral["pairs"].append({"problem_id": "2919"})
        behavioral["cells"].append({"problem_id": "2919"})
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare._select_cohort(self.manifest, self.preview, behavioral)

    def test_missing_preview_cell_and_noninvariant_history_lengths_are_rejected(self):
        preview = deepcopy(self.preview)
        index = next(index for index, row in enumerate(preview["rows"]) if row["condition"] == "neutral_full")
        preview["rows"][index]["n_tokens_history"] += 1
        with self.assertRaisesRegex(ValueError, "invariant"):
            prepare._select_cohort(self.manifest, preview, self.behavioral)
        del preview["rows"][index]
        with self.assertRaisesRegex(ValueError, "cover all ten"):
            prepare._select_cohort(self.manifest, preview, self.behavioral)

    def test_seed_changes_with_kind_and_identity_requires_strings(self):
        cell = dict(zip(prepare.IDENTITY_FIELDS, ("2849", "s07", "free", "native_full", "cur_first", "AB"), strict=True))
        expected = int.from_bytes(__import__("hashlib").sha256(
            b"long-context-decision-v1|ministral|2849|s07|free|native_full|cur_first|AB|0").digest()[:8], "big") & 0x7fffffffffffffff
        self.assertEqual(prepare.cell_seed(cell), expected)
        self.assertNotEqual(prepare.cell_seed(cell), prepare.cell_seed({**cell, "kind": "directed"}))
        with self.assertRaises(ValueError):
            prepare.cell_seed({**cell, "problem_id": 2849})

    def test_length_limits_reject_instead_of_padding_or_trimming(self):
        cell = dict(zip(prepare.IDENTITY_FIELDS, ("3364", "s01", "free", "neutral_full", "alt_first", "BA"), strict=True))
        for pid, boundary in (("3364", 6000), ("3261", 10000), ("3402", 10000)):
            with self.subTest(problem_id=pid):
                prepare._check_lengths([{**cell, "problem_id": pid, "n_tokens": boundary}])
                with self.assertRaisesRegex(ValueError, "no padding/trimming"):
                    prepare._check_lengths([{**cell, "problem_id": pid, "n_tokens": boundary - 1}])

    def test_duplicate_json_identity_field_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate JSON field"):
            prepare._loads('{"problem_id":"2849","problem_id":"3402"}')


class PublicationSafety(unittest.TestCase):
    def test_modified_helper_cannot_execute_before_authentication(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "executed"
            raw = ("from pathlib import Path\nPath(" + repr(str(marker)) + ").write_text('unsafe')\n").encode()
            with self.assertRaisesRegex(ValueError, "Unauthenticated helper"):
                prepare._module(raw, prepare.NATIVE_HELPER)
            self.assertFalse(marker.exists())

    def test_create_only_refusal_preserves_existing_data_and_avoids_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / prepare.RUN_ID
            target = stage / "calibration"
            target.mkdir(parents=True)
            sentinel = target / "plan.json"
            sentinel.write_text("existing user data", encoding="utf-8")
            with mock.patch.object(prepare, "_build") as build:
                with self.assertRaises(FileExistsError):
                    prepare.prepare(root, output_dir=target)
                build.assert_not_called()
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing user data")

    def test_prior_stage_and_symlink_targets_are_never_written(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / prepare.RUN_ID).mkdir()
            prior = root / "prior"
            prior.mkdir()
            with mock.patch.object(prepare, "_build") as build:
                with self.assertRaisesRegex(ValueError, "inside the new decision stage"):
                    prepare.prepare(root, output_dir=prior / "new")
                link = root / prepare.RUN_ID / "link"
                link.symlink_to(prior, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "Symlink"):
                    prepare.prepare(root, output_dir=link / "new")
                build.assert_not_called()
            self.assertFalse((prior / "new").exists())

    def test_failed_build_leaves_no_partial_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / prepare.RUN_ID).mkdir()
            target = root / prepare.RUN_ID / "calibration"
            with mock.patch.object(prepare, "_build", side_effect=ValueError("fixture failed invariant")):
                with self.assertRaisesRegex(ValueError, "failed invariant"):
                    prepare.prepare(root, output_dir=target)
            self.assertFalse(target.exists())

    def test_editable_source_metadata_is_not_discovered_during_package_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / prepare.RUN_ID
            stage.mkdir()
            source = root / "src"
            info = source / "offline_guard_fixture.egg-info"
            info.mkdir(parents=True)
            (info / "top_level.txt").write_text("offline_guard_fixture\n", encoding="utf-8")
            (info / "PKG-INFO").write_text("Name: offline-guard-fixture\nVersion: 1\n", encoding="utf-8")
            with mock.patch.object(sys, "path", [str(source), *sys.path]):
                original_path = sys.path[:]
                with prepare._public_only(root, stage / "new"):
                    self.assertNotIn("offline_guard_fixture", prepare.metadata.packages_distributions())
                    with self.assertRaisesRegex(RuntimeError, "Nonpublic experiment input"):
                        (info / "top_level.txt").read_bytes()
                self.assertEqual(sys.path, original_path)

    def test_public_guard_denies_old_outcomes_and_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / prepare.RUN_ID
            stage.mkdir()
            old = root / "old-result.json"
            old.write_text("do not read", encoding="utf-8")
            with prepare._public_only(root, stage / "new"):
                with self.assertRaisesRegex(RuntimeError, "Nonpublic experiment input"):
                    old.read_bytes()
                with self.assertRaisesRegex(PermissionError, "outside create-only") as denied:
                    (stage / "unowned").write_text("no", encoding="utf-8")
                self.assertEqual(denied.exception.errno, prepare.errno.EACCES)
                with self.assertRaisesRegex(RuntimeError, "Model tensors"):
                    (Path(directory).parent / "fixture-model.gguf").open("rb")


if __name__ == "__main__":
    unittest.main()
