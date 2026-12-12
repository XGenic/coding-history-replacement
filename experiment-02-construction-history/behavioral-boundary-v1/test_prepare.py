"""Synthetic public-file cases only; no authentic outputs, model or tensor access."""
from contextlib import redirect_stderr, redirect_stdout
import io
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location("behavioral_prepare_subject", Path(__file__).with_name("prepare.py"))
prep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prep)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "experiment"
        self.stage = self.root / prep.RUN_ID
        self.stage.mkdir(parents=True)
        for name in prep.SOURCE_FILES:
            (self.stage / name).write_bytes(("synthetic stage source " + name + "\n").encode())
            (self.stage / name).chmod(0o644)
        self.pairs = [
            {"problem_id": "p0", "b_id": "b0", "margin": 0, "n_hidden": 5, "n_pass_a": 1, "n_pass_b": 1,
             "target": 0, "source_model": "qwen", "incumbent_code_sha256": digest("incumbent0"), "code_sha256": digest("alternative0")},
            {"problem_id": "p1", "b_id": "b1", "margin": 2, "n_hidden": 5, "n_pass_a": 1, "n_pass_b": 3,
             "target": 2, "source_model": "ministral", "incumbent_code_sha256": digest("incumbent1"), "code_sha256": digest("alternative1")},
        ]
        panel = prep._json({"binding": {"dataset_sha256": prep.DATASET_SHA256}, "pairs": self.pairs, "n_pairs": 2})
        self.panel_sha = prep._sha(panel)
        self.pins = {}
        self.rows = {stage: [] for stage in prep.PARENT_DIGESTS}
        qwen = {}
        for pair in self.pairs:
            for condition in prep.CONDITIONS:
                for order in prep.ORDERS:
                    for layout in prep.LAYOUTS:
                        stage = prep.FULL if layout == "AB" else prep.SWAPPED
                        row = self.row(pair, condition, order, layout, "qwen")
                        if layout == "BA":
                            ab = qwen[(pair["problem_id"], condition, order, "AB")]
                            row.update(parent_identity={name: ab[name] for name in ("problem_id", "b_id", "condition", "order")},
                                       parent_context_sha256=ab["prompt_sha256"], parent_token_ids_sha256=ab["token_ids_sha256"])
                        qwen[(pair["problem_id"], condition, order, layout)] = row
                        self.rows[stage].append(row)
        tokenizer = {"today": "2026-10-22", "yesterday": "2026-10-21", "date_bound_template_sha256": digest("frozen native template")}
        for pair in self.pairs:
            for condition in prep.CONDITIONS:
                for order in prep.ORDERS:
                    for layout in prep.LAYOUTS:
                        row = self.row(pair, condition, order, layout, "ministral")
                        reference = qwen[(pair["problem_id"], condition, order, layout)]
                        row.update(model_key="ministral", scientific=True,
                                   template_dates={name: tokenizer[name] for name in ("today", "yesterday")},
                                   template_sha256=tokenizer["date_bound_template_sha256"], system_sha256=digest("frozen system"),
                                   source_binding={"panel_sha256": self.panel_sha, "dataset_sha256": prep.DATASET_SHA256,
                                                   "canonical_evaluation_sha256": reference["evaluation_sha256"],
                                                   "semantic_source_sha256": reference["source_sha256"],
                                                   "semantic_messages_sha256": reference["role_content_sha256"],
                                                   "reference": {"parent": prep.FULL if layout == "AB" else prep.SWAPPED,
                                                                 "prompt_sha256": reference["prompt_sha256"],
                                                                 "evaluation_sha256": reference["evaluation_sha256"]}})
                        roles = ("incumbent", "alternative") if order == "cur_first" else ("alternative", "incumbent")
                        row["physical_options"] = [{"position": position, "role": role, "letter": row["letters"][role],
                                                    "code_sha256": pair["incumbent_code_sha256"] if role == "incumbent" else pair["code_sha256"],
                                                    "n_pass": pair["n_pass_a"] if role == "incumbent" else pair["n_pass_b"]}
                                                   for position, role in enumerate(roles, 1)]
                        self.rows[prep.MINISTRAL].append(row)
        for stage in self.pins.keys() | self.rows.keys():
            directory = self.root / stage
            directory.mkdir()
            (directory / "panel.json").write_bytes(panel)
        # AB anchors exist before the BA row provenance is finalized.
        self.write_parent(prep.FULL, tokenizer)
        full_context_sha = prep._sha((self.root / prep.FULL / "contexts.jsonl").read_bytes())
        for row in self.rows[prep.SWAPPED]:
            row.update(parent_freeze_sha256=self.pins[prep.FULL], parent_contexts_sha256=full_context_sha)
        self.write_parent(prep.SWAPPED, tokenizer)
        self.write_parent(prep.MINISTRAL, tokenizer)
        patches = {"PARENT_DIGESTS": self.pins, "PANEL_SHA256": self.panel_sha,
                   "EXPECTED_PAIR_COUNT": 2, "EXPECTED_PROBLEM_COUNT": 2, "EXPECTED_MARGINS": {0: 1, 1: 0, 2: 1}}
        for name, value in patches.items():
            patch = mock.patch.object(prep, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def row(self, pair, condition, order, layout, evaluator):
        text = "synthetic public prompt " + "|".join((pair["problem_id"], condition, order, layout, evaluator))
        incumbent = layout[0 if order == "cur_first" else 1]
        row = {name: pair[name] for name in ("problem_id", "b_id", "margin", "n_hidden", "n_pass_a", "n_pass_b", "target", "source_model", "incumbent_code_sha256")}
        row.update(condition=condition + ("_ba" if evaluator == "qwen" and layout == "BA" else ""), order=order,
                   alternative_code_sha256=pair["code_sha256"], text=text, chars=len(text), utf8_bytes=len(text.encode()),
                   prompt_sha256=digest(text), sha256=digest(text), n_tokens=200, token_ids_sha256=digest("tokens " + text),
                   letters={"incumbent": incumbent, "alternative": "B" if incumbent == "A" else "A"},
                   letter_token_ids=prep.LETTER_IDS[evaluator], source_sha256=digest("source " + pair["problem_id"]),
                   role_content_sha256=digest("history " + pair["problem_id"] + condition),
                   evaluation_sha256=digest("eval " + pair["problem_id"] + order + layout),
                   evaluation_suffix_sha256=digest("suffix " + text), generation_cue_sha256=digest(evaluator + " cue"))
        if evaluator == "ministral" or layout == "BA":
            row["label_layout"] = layout
        return row

    def write_parent(self, stage, tokenizer=None, *, raw_contexts=None):
        directory = self.root / stage
        if raw_contexts is None:
            raw_contexts = b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in self.rows[stage])
        (directory / "contexts.jsonl").write_bytes(raw_contexts)
        files = {prep._member(stage, name): prep._record((directory / name).read_bytes()) for name in ("panel.json", "contexts.jsonl")}
        freeze = {"schema": stage + "-freeze-v1", "run_id": stage, "files": files,
                  "dataset_sha256": prep.DATASET_SHA256, "provenance": {"dataset_sha256": prep.DATASET_SHA256},
                  "tokenizer_dependencies": {"qwen": {"hf_id": "synthetic/qwen", "revision": "synthetic"}}}
        if stage == prep.MINISTRAL:
            if tokenizer is None:
                tokenizer = prep._loads((directory / "freeze.json").read_bytes())["tokenizer"]
            freeze.update(model={"hf_id": "synthetic/ministral", "revision": "synthetic"}, tokenizer=tokenizer,
                          letter_token_ids=prep.LETTER_IDS["ministral"])
        raw = prep._json(freeze)
        (directory / "freeze.json").write_bytes(raw)
        self.pins[stage] = prep._sha(raw)
        for file in directory.iterdir():
            file.chmod(0o644)

    def publish(self, target=None):
        return prep.prepare(self.root, source_dir=self.stage, output_dir=target)

    def verify(self, target=None, **kwargs):
        return prep.verify(self.root, source_dir=self.stage, output_dir=target, **kwargs)

    def assert_unpublished(self):
        self.assertFalse(any((self.stage / name).exists() for name in prep.PUBLICATIONS))

    def test_deterministic_complete_roster_and_independent_verification(self):
        before = {path: path.read_bytes() for parent in prep.PARENT_DIGESTS for path in (self.root / parent).iterdir()}
        receipt = self.publish()
        alternate = self.base / "alternate"
        alternate.mkdir()
        other = self.publish(alternate)
        self.assertEqual(receipt, other)
        for name in (*prep.SOURCE_FILES, *prep.PUBLICATIONS):
            self.assertEqual((self.stage / name).read_bytes(), (alternate / name).read_bytes())
        plan = prep._loads((self.stage / "plan.json").read_bytes())
        self.assertEqual(plan["pairs"], self.pairs)
        self.assertEqual(len(plan["cells"]), 32)
        self.assertEqual(len({tuple(cell[name] for name in prep.CELL_FIELDS) for cell in plan["cells"]}), 32)
        self.assertEqual(len({cell["seed"] for cell in plan["cells"]}), 32)
        for cell in plan["cells"]:
            ref = cell["prompt_ref"]
            line = (self.root / ref["contexts_path"]).read_bytes().splitlines(keepends=True)[ref["row_number"] - 1]
            self.assertEqual(ref["raw_line_sha256"], prep._sha(line))
            source = prep._loads(line)
            self.assertEqual(ref["prompt_sha256"], digest(source["text"]))
            self.assertEqual(cell["letters"], source["letters"])
            self.assertNotIn("text", ref)
            if cell["evaluator"] == "qwen" and cell["label_layout"] == "AB":
                self.assertNotIn("label_layout", ref["source_identity"])
        with mock.patch.object(prep, "_create", side_effect=AssertionError("verification wrote a file")):
            self.assertTrue(self.verify(expect_freeze_sha256=receipt["freeze_sha256"])["verified"])
            self.assertTrue(self.verify(alternate, expect_freeze_sha256=receipt["freeze_sha256"])["verified"])
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        self.assertFalse(receipt["paid_execution_authorized"])
        self.assertEqual(receipt["new_generations"], 0)

    def test_cli_defaults_receipt_and_independent_digest_contract(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(prep, "__file__", str(self.stage / "prepare.py")):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(prep.main(["--prepare"]), 0)
            receipt = prep._loads(stdout.getvalue())
            self.assertEqual(receipt["counts"]["planned_draws"], 32)
            self.assertEqual(receipt["paid_calls"], 0)
            stdout = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(prep.main(["--verify", "--expect-freeze-sha256", receipt["freeze_sha256"]]), 0)
            self.assertTrue(prep._loads(stdout.getvalue())["verified"])
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                prep.main(["--prepare", "--expect-freeze-sha256", receipt["freeze_sha256"]])
            self.assertEqual(error.exception.code, 2)

    def test_missing_stage_source_is_a_runtime_failure_without_publication(self):
        (self.stage / "parser.py").unlink()
        with self.assertRaises(FileNotFoundError):
            self.publish()
        self.assert_unpublished()

    def test_seed_contract_uses_full_identity_and_draw_zero(self):
        material = b"behavioral-boundary-v1|qwen|p0|b0|native_full|cur_first|AB|0"
        expected = int(hashlib.sha256(material).hexdigest()[:16], 16) & ((1 << 63) - 1)
        self.assertEqual(prep.cell_seed("qwen", "p0", "b0", "native_full", "cur_first", "AB"), expected)
        self.assertNotEqual(expected, prep.cell_seed("qwen", "p0", "b0", "native_full", "alt_first", "AB"))

    def test_existing_and_partial_outputs_never_overwrite(self):
        for name in prep.PUBLICATIONS:
            with self.subTest(name=name):
                path = self.stage / name
                path.write_bytes(b"unrelated partial publication")
                with self.assertRaises(FileExistsError):
                    self.publish()
                self.assertEqual(path.read_bytes(), b"unrelated partial publication")
                path.unlink()
        receipt = self.publish()
        with self.assertRaises(FileExistsError):
            self.publish()
        self.verify(expect_freeze_sha256=receipt["freeze_sha256"])

    def test_missing_duplicate_and_mapped_identity_fail_before_publication(self):
        original = copy.deepcopy(self.rows[prep.MINISTRAL])
        for mutation in ("missing", "duplicate", "identity", "grade", "mapping", "token", "semantic", "date"):
            with self.subTest(mutation=mutation):
                rows = copy.deepcopy(original)
                if mutation == "missing":
                    rows.pop()
                elif mutation == "duplicate":
                    rows.append(copy.deepcopy(rows[0]))
                elif mutation == "identity":
                    rows[0]["problem_id"] = "unknown"
                elif mutation == "grade":
                    rows[0]["n_pass_b"] += 1
                elif mutation == "mapping":
                    rows[0]["physical_options"][0]["letter"] = "B"
                elif mutation == "token":
                    rows[0]["letter_token_ids"] = {"A": 32, "B": 33}
                elif mutation == "semantic":
                    rows[0]["source_binding"]["reference"]["prompt_sha256"] = "0" * 64
                else:
                    rows[0]["template_dates"]["today"] = "2099-01-01"
                self.rows[prep.MINISTRAL] = rows
                self.write_parent(prep.MINISTRAL)
                with self.assertRaises((ValueError, KeyError)):
                    self.publish()
                self.assert_unpublished()
        self.rows[prep.MINISTRAL] = original

    def test_duplicate_json_members_fail_even_under_authenticated_fixture(self):
        raw = b"".join(json.dumps(row).encode() + b"\n" for row in self.rows[prep.MINISTRAL])
        raw = raw.replace(b'{"problem_id":', b'{"problem_id":"duplicate", "problem_id":', 1)
        self.write_parent(prep.MINISTRAL, raw_contexts=raw)
        with self.assertRaisesRegex(ValueError, "Duplicate JSON member"):
            self.publish()
        self.assert_unpublished()

    def test_every_public_input_tamper_is_rejected(self):
        self.publish()
        for parent in prep.PARENT_DIGESTS:
            for name in ("freeze.json", "panel.json", "contexts.jsonl"):
                with self.subTest(parent=parent, name=name):
                    path = self.root / parent / name
                    original = path.read_bytes()
                    path.write_bytes(original + b" ")
                    with self.assertRaises((ValueError, KeyError)):
                        self.verify()
                    path.write_bytes(original)

    def test_all_output_member_tampering_and_independent_pin_fail_closed(self):
        receipt = self.publish()
        for name in (*prep.SOURCE_FILES, *prep.PUBLICATIONS):
            with self.subTest(name=name):
                path = self.stage / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    self.verify()
                path.write_bytes(original)
        with mock.patch.object(prep, "_build", side_effect=AssertionError("pin checked too late")):
            with self.assertRaisesRegex(ValueError, "independently"):
                self.verify(expect_freeze_sha256="0" * 64)
            for malformed in ("", "A" * 64, "f" * 63):
                with self.assertRaises(ValueError):
                    self.verify(expect_freeze_sha256=malformed)
        self.verify(expect_freeze_sha256=receipt["freeze_sha256"])

    def test_rehashed_cell_tampering_cannot_replace_deterministic_roster(self):
        self.publish()
        plan_path = self.stage / "plan.json"
        plan = prep._loads(plan_path.read_bytes())
        plan["cells"].pop()
        plan["cells"][0]["seed"] = 1
        raw = prep._json(plan)
        plan_path.write_bytes(raw)
        freeze_path = self.stage / "freeze.json"
        freeze = prep._loads(freeze_path.read_bytes())
        freeze["files"]["plan.json"] = prep._record(raw)
        freeze_path.write_bytes(prep._json(freeze))
        with self.assertRaises(ValueError):
            self.verify()

    def test_failure_before_commit_marker_rolls_back_owned_files_only(self):
        alternate = self.base / "alternate"
        alternate.mkdir()
        create = prep._create
        order = []

        def failing(path, raw):
            order.append(path.name)
            if path.name == "freeze.json":
                raise OSError("synthetic publication failure")
            return create(path, raw)

        with mock.patch.object(prep, "_create", side_effect=failing):
            with self.assertRaises(OSError):
                self.publish(alternate)
        self.assertEqual(order[-1], "freeze.json")
        self.assertEqual(list(alternate.iterdir()), [])
        self.assert_unpublished()

    def test_changed_source_during_build_cannot_get_commit_marker(self):
        build = prep._build

        def changing(root):
            result = build(root)
            (self.stage / "parser.py").write_bytes(b"changed source")
            return result

        # The real builder is pure-read. A malicious extra write is stopped by
        # the process allowlist before publication, rather than silently pinned.
        with mock.patch.object(prep, "_build", side_effect=changing):
            with self.assertRaises(ValueError):
                self.publish()
        self.assert_unpublished()

    def test_links_and_occupied_alternate_are_not_followed_or_modified(self):
        source = self.stage / "parser.py"
        original = source.read_bytes()
        source.unlink()
        backing = self.base / "backing"
        backing.write_bytes(original)
        source.symlink_to(backing)
        with self.assertRaises(ValueError):
            self.publish()
        source.unlink()
        os.link(backing, source)
        with self.assertRaises(ValueError):
            self.publish()
        source.unlink()
        source.write_bytes(original)
        alternate = self.base / "occupied"
        alternate.mkdir()
        (alternate / "unrelated").write_bytes(b"leave intact")
        with self.assertRaises(FileExistsError):
            self.publish(alternate)
        self.assertEqual((alternate / "unrelated").read_bytes(), b"leave intact")
        with self.assertRaises(ValueError):
            self.publish(self.base / "missing")
        self.assert_unpublished()

    def test_allowlist_prevents_network_nonpublic_reads_and_unrelated_writes(self):
        unrelated = self.base / "synthetic-results.json"
        unrelated.write_bytes(b"do not read")
        with prep._offline((), ()):
            with self.assertRaises(ValueError):
                unrelated.read_bytes()
            with self.assertRaises(ValueError):
                unrelated.write_bytes(b"do not write")
            with self.assertRaises(ValueError):
                socket.socket()
        self.assertEqual(unrelated.read_bytes(), b"do not read")


if __name__ == "__main__":
    unittest.main()
