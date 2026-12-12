"""Small inert input-integrity tests: no model, real tokenizer or scientific scores."""
import copy
import hashlib
import json
import mmap
from pathlib import Path
import struct
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def source_module(name, path):
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


STAGE = Path(__file__).resolve().parent
inputs = source_module("full_score_inputs_test", STAGE / "inputs.py")


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(compact(value)).hexdigest()


COMMON = SimpleNamespace(_loads=json.loads, _digest=digest)


def packed(ids):
    return struct.pack("<" + "I" * len(ids), *ids)


class RowCommitments:
    def __init__(self, token_rows):
        self._token_offsets = [0]
        self._token_hashes = []
        for ids in token_rows:
            self._token_offsets.append(self._token_offsets[-1] + len(ids))
            self._token_hashes.append(digest(ids))

    def __len__(self):
        return len(self._token_hashes)


def physical_fixture(order="cur_first", layout="AB"):
    pair = {"incumbent_code_sha256": hashlib.sha256(b"incumbent").hexdigest(),
            "code_sha256": hashlib.sha256(b"alternative").hexdigest(),
            "n_pass_a": 2, "n_pass_b": 7, "n_hidden": 10}
    roles = ("incumbent", "alternative") if order == "cur_first" else ("alternative", "incumbent")
    text, options = "", []
    for position, (role, letter) in enumerate(zip(roles, layout), 1):
        code = role
        count = pair["n_pass_a" if role == "incumbent" else "n_pass_b"]
        begin = len(text)
        text += code
        end = len(text)
        text += ":"
        evidence_begin = len(text)
        text += f"{count}/10"
        evidence_end = len(text)
        text += "\n"
        options.append({"position": position, "role": role, "letter": letter,
                        "code_sha256": pair["incumbent_code_sha256" if role == "incumbent" else "code_sha256"],
                        "n_pass": count, "code_span": [begin, end], "evidence_span": [evidence_begin, evidence_end]})
    letters = dict(zip(roles, layout))
    return pair, {"order": order, "label_layout": layout, "letters": letters,
                  "keep_letter": letters["incumbent"], "current_letter": letters["incumbent"],
                  "switch_letter": letters["alternative"], "alternative_letter": letters["alternative"],
                  "incumbent_code_sha256": pair["incumbent_code_sha256"],
                  "alternative_code_sha256": pair["code_sha256"],
                  "text": text, "spans": {"eval": [[0, len(text)]]}, "physical_options": options}


class PhysicalBindingTests(unittest.TestCase):
    def test_all_layouts_and_orders_derive_labels_from_physical_roles(self):
        for order in inputs.ORDERS:
            for layout in inputs.LAYOUTS:
                with self.subTest(order=order, layout=layout):
                    pair, row = physical_fixture(order, layout)
                    inputs._validate_mapping(row, pair)
                    wrong = copy.deepcopy(row)
                    wrong["keep_letter"] = row["switch_letter"]
                    with self.assertRaisesRegex(ValueError, "KEEP/SWITCH"):
                        inputs._validate_mapping(wrong, pair)

    def test_wrong_physical_code_or_original_evidence_rejected(self):
        pair, row = physical_fixture()
        for field, value in (("role", "alternative"), ("letter", "B"), ("n_pass", 7),
                             ("code_sha256", pair["code_sha256"]), ("evidence_span", [0, 3])):
            with self.subTest(field=field):
                wrong = copy.deepcopy(row)
                wrong["physical_options"][0][field] = value
                with self.assertRaises(ValueError):
                    inputs._validate_mapping(wrong, pair)
        wrong = copy.deepcopy(row)
        wrong["text"] = wrong["text"].replace("2/10", "7/10")
        with self.assertRaises(ValueError):
            inputs._validate_mapping(wrong, pair)

    def test_exact_original_panel_membership_not_just_counts(self):
        # Public immutable selection metadata only, not study prompts or outcomes.
        raw = (STAGE.parent / "ministral-full-transfer-v1" / "panel.json").read_bytes()
        panel = inputs._panel(raw, COMMON)
        self.assertEqual((len(panel["pairs"]), panel["Q"]), (126, 29))
        for replacement in (copy.deepcopy(panel["pairs"][0]), {**panel["pairs"][1], "b_id": "s29"}):
            wrong = copy.deepcopy(panel)
            wrong["pairs"][1] = replacement
            with self.assertRaisesRegex(ValueError, "original panel bytes"):
                inputs._panel(compact(wrong), COMMON)


class BankTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "tokens.u32le"
        self.token_rows = [[11, 12, 4], [21, 22, 4], [31, 32, 4]]
        self.raw = b"".join(map(packed, self.token_rows))
        self.rows = RowCommitments(self.token_rows)
        self.pin = hashlib.sha256(self.raw).hexdigest()

    def open_bank(self, raw=None, pin=None):
        self.path.write_bytes(self.raw if raw is None else raw)
        with patch.object(inputs, "BANK_SHA256", self.pin if pin is None else pin):
            return inputs._Bank(self.path.open("rb"), self.rows, COMMON)

    def test_little_endian_roundtrip_and_each_row_available(self):
        bank = self.open_bank()
        self.addCleanup(bank.close)
        self.assertEqual([bank.ids(i) for i in range(len(self.rows))], self.token_rows)
        self.assertEqual(bank.ids(-1), self.token_rows[-1])
        with self.assertRaises(IndexError):
            bank.ids(len(self.rows))

    def test_malformed_truncated_extended_reordered_and_wrong_endian_rejected(self):
        variants = [self.raw[:-1], self.raw[:-4], self.raw + packed([4]),
                    packed(self.token_rows[1]) + packed(self.token_rows[0]) + packed(self.token_rows[2]),
                    struct.pack(">" + "I" * 9, *(token for row in self.token_rows for token in row))]
        for raw in variants:
            with self.subTest(raw=raw.hex()):
                with self.assertRaises(ValueError):
                    self.open_bank(raw)

    def test_every_row_canonical_id_hash_checked_even_with_matching_bank_seal(self):
        wrong = packed([11, 13, 4]) + self.raw[12:]
        with self.assertRaisesRegex(ValueError, "canonical original token IDs"):
            self.open_bank(wrong, hashlib.sha256(wrong).hexdigest())

    def test_final_generation_cue_is_part_of_canonical_ids(self):
        wrong = packed([11, 12, 5]) + self.raw[12:]
        self.rows._token_hashes[0] = digest([11, 12, 5])
        with self.assertRaisesRegex(ValueError, "canonical original token IDs"):
            self.open_bank(wrong, hashlib.sha256(wrong).hexdigest())

    def test_per_forward_lookup_reauthenticates_post_start_mutation(self):
        bank = self.open_bank()
        self.addCleanup(bank.close)
        with self.path.open("r+b") as stream:
            stream.seek(4)
            stream.write(packed([99]))
            stream.flush()
        with self.assertRaisesRegex(ValueError, "canonical original token IDs"):
            bank.ids(0)
        self.assertEqual(bank.ids(1), self.token_rows[1])


class LazyRowsAndDiagnosticsTests(unittest.TestCase):
    def make_rows(self, values, directory):
        path = Path(directory) / "contexts.jsonl"
        raw_lines = [compact(row) + b"\n" for row in values]
        path.write_bytes(b"".join(raw_lines))
        rows = inputs._Rows(path.open("rb"), COMMON)
        position = 0
        for line in raw_lines:
            rows._entries.append((position, position + len(line), hashlib.sha256(line).hexdigest()))
            position += len(line)
        rows._mapping = mmap.mmap(rows._stream.fileno(), 0, access=mmap.ACCESS_READ)
        self.addCleanup(rows.close)
        return rows, path

    def longest_fixture(self):
        rows = [{"order": "cur_first", "n_tokens": 10, "frozen_traversal_index": 0},
                {"order": "alt_first", "n_tokens": 10, "frozen_traversal_index": 1},
                {"order": "cur_first", "n_tokens": 10, "frozen_traversal_index": 2},
                {"order": "alt_first", "n_tokens": 9, "frozen_traversal_index": 3}]
        cases = [{"row": {"synthetic": index}} for index in range(4)]
        cases += [{"row": copy.deepcopy(rows[index])} for index in (0, 1, 0, 1)]
        return rows, {"cases": cases}

    def test_earliest_longest_tie_and_both_physical_orders_and_repeats(self):
        rows, plan = self.longest_fixture()
        selected = inputs._select_longest(iter(rows), plan)
        self.assertEqual([selected[order]["frozen_traversal_index"] for order in inputs.ORDERS], [0, 1])
        for case_index, replacement in ((4, rows[2]), (5, rows[3]), (6, rows[2]), (7, rows[3])):
            wrong = copy.deepcopy(plan)
            wrong["cases"][case_index]["row"] = copy.deepcopy(replacement)
            with self.subTest(case_index=case_index), self.assertRaisesRegex(ValueError, "earliest longest"):
                inputs._select_longest(iter(rows), wrong)

    def test_six_unique_diagnostic_encodes_repeats_reuse_ids_and_science_skips_nothing(self):
        values, plan = self.longest_fixture()
        with tempfile.TemporaryDirectory() as directory:
            rows, _ = self.make_rows(values, directory)
            seen = []
            def encode(tokenizer, row):
                seen.append(copy.deepcopy(row))
                return [len(seen), 4]
            common = SimpleNamespace(_encode_row=encode)
            diagnostic_ids = inputs._diagnostics(plan, rows, object(), common)
            self.assertEqual(seen, [case["row"] for case in plan["cases"][:6]])
            self.assertIs(diagnostic_ids[6], diagnostic_ids[4])
            self.assertIs(diagnostic_ids[7], diagnostic_ids[5])
            science_calls = []
            bank = SimpleNamespace(ids=lambda index: science_calls.append(index) or [index, 4], close=lambda: None)
            data = inputs._Inputs({}, plan, rows, bank, diagnostic_ids)
            scheduled = [(row["frozen_traversal_index"], data.science_ids(index)) for index, row in enumerate(data.rows)]
            self.assertEqual(science_calls, [0, 1, 2, 3])
            self.assertEqual([index for index, _ in scheduled], [0, 1, 2, 3])
            self.assertEqual([row["frozen_traversal_index"] for row in data.rows[:2]], [0, 1])

    def test_lazy_context_lookup_rejects_post_start_same_size_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, path = self.make_rows([{"text": "original"}], directory)
            self.assertEqual(rows[0]["text"], "original")
            path.write_bytes(compact({"text": "modified"}) + b"\n")
            with self.assertRaisesRegex(ValueError, "after input authentication"):
                rows[0]

    def test_longest_diagnostic_must_be_complete_original_row(self):
        rows, plan = self.longest_fixture()
        wrong = copy.deepcopy(plan)
        wrong["cases"][4]["row"]["n_tokens"] = 9
        common = SimpleNamespace(_encode_row=lambda tokenizer, row: [1, 4])
        with self.assertRaisesRegex(ValueError, "complete original science"):
            inputs._diagnostics(wrong, rows, object(), common)


if __name__ == "__main__":
    unittest.main()
