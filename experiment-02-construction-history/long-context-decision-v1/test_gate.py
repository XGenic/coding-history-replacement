"""Synthetic prospective gate cases only; no scientific returns or subprocesses."""
from __future__ import annotations

from collections import Counter, UserDict
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest


_SPEC = importlib.util.spec_from_file_location(
    "long_context_decision_gate", Path(__file__).with_name("gate.py"),
)
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)

_FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
_ARMS = ("native_full", "neutral_full")
_ROSTER = (
    ("2849", "s07"), ("3196", "s20"), ("3243", "s11"), ("3261", "s16"),
    ("3298", "s28"), ("3327", "s09"), ("3364", "s01"), ("3402", "s06"),
)
_SLOTS = (
    ("cur_first", "AB"), ("cur_first", "BA"),
    ("alt_first", "BA"), ("alt_first", "AB"),
)


def synthetic_projection():
    identities = [
        (problem_id, b_id, "free", arm, order, layout)
        for problem_id, b_id in _ROSTER
        for arm in _ARMS
        for order, layout in _SLOTS
    ] + [
        (problem_id, b_id, "directed", arm, *_SLOTS[index % 4])
        for index, (problem_id, b_id) in enumerate(_ROSTER)
        for arm in _ARMS
    ]
    return [
        {
            **dict(zip(_FIELDS, identity)),
            "answered": True,
            "cap_hit": False,
            "instruction_correct": True if identity[2] == "directed" else None,
        }
        for identity in identities
    ]


def free_unanswered(records, arm, problem_id, slot=0, *, cap_hit=False):
    order, layout = _SLOTS[slot]
    record = next(
        row for row in records
        if row["kind"] == "free" and row["condition"] == arm
        and row["problem_id"] == problem_id and row["order"] == order
        and row["label_layout"] == layout
    )
    record.update(answered=False, cap_hit=cap_hit)


def directed_record(records, arm, problem_id):
    return next(
        row for row in records
        if row["kind"] == "directed" and row["condition"] == arm
        and row["problem_id"] == problem_id
    )


class GateTests(unittest.TestCase):
    def assert_passes(self, records):
        result = gate.evaluate(records)
        self.assertEqual(result["status"], "pass")
        self.assertIs(result["passed"], True)
        self.assertEqual(result["failure_reasons"], [])
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["missing_count"], 0)
        return result

    def assert_fails_only(self, records, reasons):
        result = gate.evaluate(records)
        self.assertEqual(result["status"], "fail")
        self.assertIs(result["passed"], False)
        self.assertEqual(set(result["failure_reasons"]), set(reasons))
        self.assertEqual(result["missing"], [])
        return result

    def test_nominal_pass_and_integer_counts_keep_controls_separate(self):
        records = synthetic_projection()
        result = self.assert_passes(records)
        self.assertEqual(result["expected_records"], 80)
        self.assertEqual(result["recorded_records"], 80)
        for arm in _ARMS:
            counts = result["counts"]["arms"][arm]
            self.assertEqual(counts["free"], {
                "expected": 32, "recorded": 32, "answered": 32, "cap_hit": 0,
            })
            self.assertEqual(counts["stress_free"], {
                "expected": 8, "recorded": 8, "answered": 8, "cap_hit": 0,
            })
            self.assertEqual(counts["directed"], {
                "expected": 8, "recorded": 8, "answered": 8, "cap_hit": 0,
                "correct": 8, "wrong_parseable": 0, "unanswered": 0,
            })
            for problem_id, _ in _ROSTER:
                self.assertEqual(counts["free_by_problem"][problem_id], {
                    "expected": 4, "recorded": 4, "answered": 4, "cap_hit": 0,
                })

        def assert_integer_leaves(value):
            if isinstance(value, dict):
                for child in value.values():
                    assert_integer_leaves(child)
            else:
                self.assertIs(type(value), int)

        assert_integer_leaves(result["counts"])

    def test_exact_roster_and_counterbalanced_directed_targets_and_slots(self):
        cells = gate.expected_cells()
        independent = [
            {field: row[field] for field in _FIELDS}
            for row in synthetic_projection()
        ]
        self.assertEqual(cells, independent)
        self.assertEqual(len({tuple(row[field] for field in _FIELDS) for row in cells}), 80)
        self.assertEqual(Counter(row["kind"] for row in cells), {"free": 64, "directed": 16})
        for arm in _ARMS:
            controls = [
                row for row in cells
                if row["kind"] == "directed" and row["condition"] == arm
            ]
            balance = {"current": Counter(), "alternative": Counter()}
            for index, (problem_id, b_id) in enumerate(_ROSTER):
                row = next(row for row in controls if row["problem_id"] == problem_id)
                expected_target = "current" if index < 4 else "alternative"
                target = gate.directed_target(problem_id, b_id)
                self.assertEqual(target, expected_target)
                self.assertEqual((row["order"], row["label_layout"]), _SLOTS[index % 4])
                current_position = 0 if row["order"] == "cur_first" else 1
                target_position = current_position if target == "current" else 1 - current_position
                target_letter = row["label_layout"][target_position]
                balance[target][("position", target_position)] += 1
                balance[target][("letter", target_letter)] += 1
                balance[target][("slot", row["order"], row["label_layout"])] += 1
            for target in balance:
                self.assertEqual(balance[target][("position", 0)], 2)
                self.assertEqual(balance[target][("position", 1)], 2)
                self.assertEqual(balance[target][("letter", "A")], 2)
                self.assertEqual(balance[target][("letter", "B")], 2)
                for order, layout in _SLOTS:
                    self.assertEqual(balance[target][("slot", order, layout)], 1)

    def test_every_exact_minimum_and_cap_boundary_can_pass_simultaneously(self):
        records = synthetic_projection()
        for arm in _ARMS:
            free_unanswered(records, arm, "2849", cap_hit=True)
            free_unanswered(records, arm, "3261")
            directed_record(records, arm, "3402").update(
                answered=False, cap_hit=True, instruction_correct=None,
            )
        result = self.assert_passes(records)
        for arm in _ARMS:
            counts = result["counts"]["arms"][arm]
            self.assertEqual(counts["free"]["answered"], 30)
            self.assertEqual(counts["free"]["cap_hit"], 1)
            self.assertEqual(counts["free_by_problem"]["2849"]["answered"], 3)
            self.assertEqual(counts["free_by_problem"]["3261"]["answered"], 3)
            self.assertEqual(counts["stress_free"]["answered"], 7)
            self.assertEqual(counts["directed"]["correct"], 7)
            self.assertEqual(counts["directed"]["wrong_parseable"], 0)
            self.assertEqual(counts["directed"]["unanswered"], 1)
        self.assertEqual(result["counts"]["free_answered_gap"], 0)

    def test_free_answer_minimum_one_below_is_required_in_either_arm(self):
        for failing_arm in _ARMS:
            with self.subTest(arm=failing_arm):
                records = synthetic_projection()
                for arm in _ARMS:
                    for problem_id in ("2849", "3196"):
                        free_unanswered(records, arm, problem_id)
                free_unanswered(records, failing_arm, "3243")
                self.assert_fails_only(records, [f"{failing_arm}:free_answered_below_30_of_32"])

    def test_cap_one_over_is_required_in_either_arm(self):
        for failing_arm in _ARMS:
            with self.subTest(arm=failing_arm):
                records = synthetic_projection()
                for arm in _ARMS:
                    free_unanswered(records, arm, "2849", cap_hit=True)
                    free_unanswered(records, arm, "3196", cap_hit=arm == failing_arm)
                self.assert_fails_only(records, [f"{failing_arm}:free_cap_hit_above_1_of_32"])

    def test_per_history_one_below_fails_independently_of_arm_and_stress_totals(self):
        for failing_arm in _ARMS:
            with self.subTest(arm=failing_arm):
                records = synthetic_projection()
                other = next(arm for arm in _ARMS if arm != failing_arm)
                free_unanswered(records, failing_arm, "2849", 0)
                free_unanswered(records, failing_arm, "2849", 1)
                free_unanswered(records, other, "3196")
                free_unanswered(records, other, "3243")
                self.assert_fails_only(records, [f"{failing_arm}:2849:free_answered_below_3_of_4"])

    def test_stress_one_below_fails_independently_of_per_history_and_arm_totals(self):
        for failing_arm in _ARMS:
            with self.subTest(arm=failing_arm):
                records = synthetic_projection()
                other = next(arm for arm in _ARMS if arm != failing_arm)
                free_unanswered(records, failing_arm, "3261")
                free_unanswered(records, failing_arm, "3402")
                free_unanswered(records, other, "2849")
                free_unanswered(records, other, "3196")
                self.assert_fails_only(records, [f"{failing_arm}:stress_free_answered_below_7_of_8"])

    def test_answer_gap_boundary_and_one_over_are_symmetric(self):
        for lower_arm in _ARMS:
            with self.subTest(lower_arm=lower_arm):
                records = synthetic_projection()
                free_unanswered(records, lower_arm, "2849")
                result = self.assert_passes(records)
                self.assertEqual(result["counts"]["free_answered_gap"], 1)
                free_unanswered(records, lower_arm, "3196")
                result = self.assert_fails_only(records, ["free_answered_gap_above_1"])
                self.assertEqual(result["counts"]["free_answered_gap"], 2)

    def test_directed_correctness_one_below_fails_in_either_arm(self):
        for failing_arm in _ARMS:
            with self.subTest(arm=failing_arm):
                records = synthetic_projection()
                for problem_id in ("2849", "3196"):
                    directed_record(records, failing_arm, problem_id).update(
                        answered=False, instruction_correct=None,
                    )
                result = self.assert_fails_only(records, [f"{failing_arm}:directed_correct_below_7_of_8"])
                counts = result["counts"]["arms"][failing_arm]["directed"]
                self.assertEqual((counts["correct"], counts["unanswered"]), (6, 2))
                self.assertEqual(result["counts"]["arms"][failing_arm]["free"]["answered"], 32)

    def test_one_wrong_parseable_directed_choice_fails_despite_seven_correct(self):
        for failing_arm in _ARMS:
            with self.subTest(arm=failing_arm):
                records = synthetic_projection()
                directed_record(records, failing_arm, "2849")["instruction_correct"] = False
                result = self.assert_fails_only(records, [f"{failing_arm}:directed_wrong_parseable_nonzero"])
                counts = result["counts"]["arms"][failing_arm]["directed"]
                self.assertEqual((counts["correct"], counts["wrong_parseable"]), (7, 1))

    def test_one_unparseable_directed_control_is_permitted_but_never_correct(self):
        for arm in _ARMS:
            for cap_hit in (False, True):
                with self.subTest(arm=arm, cap_hit=cap_hit):
                    records = synthetic_projection()
                    directed_record(records, arm, "2849").update(
                        answered=False, cap_hit=cap_hit, instruction_correct=None,
                    )
                    counts = self.assert_passes(records)["counts"]["arms"][arm]["directed"]
                    self.assertEqual((counts["correct"], counts["answered"], counts["unanswered"]), (7, 7, 1))

    def test_all_failures_are_reported_simultaneously(self):
        records = synthetic_projection()
        arm = "native_full"
        free_unanswered(records, arm, "3261", 0, cap_hit=True)
        free_unanswered(records, arm, "3261", 1, cap_hit=True)
        free_unanswered(records, arm, "3402")
        for problem_id in ("2849", "3196"):
            directed_record(records, arm, problem_id)["instruction_correct"] = False
        self.assert_fails_only(records, [
            f"{arm}:free_answered_below_30_of_32",
            f"{arm}:free_cap_hit_above_1_of_32",
            f"{arm}:3261:free_answered_below_3_of_4",
            f"{arm}:stress_free_answered_below_7_of_8",
            f"{arm}:directed_correct_below_7_of_8",
            f"{arm}:directed_wrong_parseable_nonzero",
            "free_answered_gap_above_1",
        ])

    def test_missing_free_or_directed_rows_are_incomplete_not_unanswered(self):
        for kind in ("free", "directed"):
            with self.subTest(kind=kind):
                records = synthetic_projection()
                index = next(index for index, row in enumerate(records) if row["kind"] == kind)
                absent = records.pop(index)
                result = gate.evaluate(records)
                self.assertEqual(result["status"], "incomplete")
                self.assertIs(result["passed"], False)
                self.assertEqual(result["failure_reasons"], ["incomplete_projection"])
                self.assertEqual((result["recorded_records"], result["missing_count"]), (79, 1))
                self.assertEqual(result["missing"], [{field: absent[field] for field in _FIELDS}])
                counts = result["counts"]["arms"][absent["condition"]][kind]
                expected = 32 if kind == "free" else 8
                self.assertEqual(counts["recorded"], expected - 1)
                self.assertEqual(counts["answered"], expected - 1)
                self.assertEqual(counts["cap_hit"], 0)
                if kind == "directed":
                    self.assertEqual(counts["correct"], 7)
                    self.assertEqual(counts["unanswered"], 0)

    def test_empty_projection_and_observed_failures_still_skip_threshold_gates(self):
        result = gate.evaluate([])
        self.assertEqual(result["status"], "incomplete")
        self.assertIs(result["passed"], False)
        self.assertEqual((result["recorded_records"], result["missing_count"]), (0, 80))
        self.assertEqual(result["missing"], gate.expected_cells())
        self.assertEqual(result["failure_reasons"], ["incomplete_projection"])
        for arm in _ARMS:
            self.assertEqual(result["counts"]["arms"][arm]["directed"]["unanswered"], 0)
        records = synthetic_projection()
        records.pop()
        for row in records:
            row.update(answered=False, cap_hit=True, instruction_correct=None)
        result = gate.evaluate(records)
        self.assertEqual(result["failure_reasons"], ["incomplete_projection"])
        self.assertIs(result["passed"], False)

    def test_order_independent_pure_evaluation_and_fresh_roster(self):
        records = synthetic_projection()
        original = deepcopy(records)
        result = gate.evaluate(records)
        self.assertEqual(records, original)
        self.assertEqual(gate.evaluate(tuple(reversed(records))), result)
        cells = gate.expected_cells()
        cells[0]["problem_id"] = "foreign"
        self.assertEqual(gate.expected_cells()[0]["problem_id"], "2849")

    def test_malformed_containers_and_records_are_rejected(self):
        for records in (None, {}, "records", iter(()), 80):
            with self.subTest(container=type(records)):
                with self.assertRaises(ValueError):
                    gate.evaluate(records)
        for record in (None, [], (), "record", UserDict(synthetic_projection()[0])):
            with self.subTest(record=type(record)):
                with self.assertRaises(ValueError):
                    gate.evaluate([record])
        for field in (*_FIELDS, "answered", "cap_hit", "instruction_correct"):
            with self.subTest(missing_field=field):
                record = synthetic_projection()[0]
                del record[field]
                with self.assertRaises(ValueError):
                    gate.evaluate([record])

    def test_identity_fields_require_strings_and_exact_foreign_membership(self):
        for field in _FIELDS:
            for value in (None, 0, True, ""):
                with self.subTest(field=field, value=value):
                    record = synthetic_projection()[0]
                    record[field] = value
                    with self.assertRaises(ValueError):
                        gate.evaluate([record])
        for field, value in (
            ("problem_id", "9999"), ("b_id", "s20"), ("kind", "retry"),
            ("condition", "native"), ("order", "first"), ("label_layout", "AA"),
        ):
            with self.subTest(foreign_field=field):
                record = synthetic_projection()[0]
                record[field] = value
                with self.assertRaisesRegex(ValueError, "foreign"):
                    gate.evaluate([record])
        records = synthetic_projection()
        record = directed_record(records, "native_full", "2849").copy()
        record.update(order="alt_first", label_layout="BA")
        with self.assertRaisesRegex(ValueError, "foreign"):
            gate.evaluate([record])
        for args in (("9999", "s07"), ("2849", "s20"), (2849, "s07")):
            with self.subTest(target=args):
                with self.assertRaises(ValueError):
                    gate.directed_target(*args)

    def test_duplicate_and_visible_retry_records_are_rejected(self):
        records = synthetic_projection()
        with self.assertRaisesRegex(ValueError, "duplicates"):
            gate.evaluate([*records, records[0].copy()])
        records[-1] = records[0].copy()
        with self.assertRaisesRegex(ValueError, "duplicates"):
            gate.evaluate(records)
        for field, value in (("attempt", 0), ("retry", False), ("attempt_id", "0"), ("draw_index", 0)):
            with self.subTest(field=field):
                record = synthetic_projection()[0]
                record[field] = value
                with self.assertRaises(ValueError):
                    gate.evaluate([record])

    def test_boolean_status_and_correctness_consistency_are_strict(self):
        for field in ("answered", "cap_hit"):
            for value in (None, 0, 1, "true", []):
                with self.subTest(field=field, value=value):
                    record = synthetic_projection()[0]
                    record[field] = value
                    with self.assertRaises(ValueError):
                        gate.evaluate([record])
        for kind in ("free", "directed"):
            records = synthetic_projection()
            record = next(row.copy() for row in records if row["kind"] == kind)
            record["cap_hit"] = True
            with self.subTest(answered_cap_hit=kind):
                with self.assertRaises(ValueError):
                    gate.evaluate([record])
        for value in (True, False, 0, "", []):
            with self.subTest(free_correct=value):
                record = synthetic_projection()[0]
                record["instruction_correct"] = value
                with self.assertRaises(ValueError):
                    gate.evaluate([record])
        for value in (None, 0, 1, "true", []):
            with self.subTest(directed_correct=value):
                record = directed_record(synthetic_projection(), "native_full", "2849")
                record["instruction_correct"] = value
                with self.assertRaises(ValueError):
                    gate.evaluate([record])
        for value in (True, False, 0):
            with self.subTest(unanswered_correct=value):
                record = directed_record(synthetic_projection(), "native_full", "2849")
                record.update(answered=False, instruction_correct=value)
                with self.assertRaises(ValueError):
                    gate.evaluate([record])

    def test_extra_fields_and_free_label_leakage_are_rejected_without_echoing(self):
        for field in (
            "letter", "sampled_letter", "free_choice", "preference", "choice",
            "completion", "outcome", "instruction_target", "provenance", "unexpected",
        ):
            with self.subTest(field=field):
                record = synthetic_projection()[0]
                record[field] = "PRIVATE_SAMPLED_VALUE"
                with self.assertRaises(ValueError) as error:
                    gate.evaluate([record])
                self.assertNotIn("PRIVATE_SAMPLED_VALUE", str(error.exception))


if __name__ == "__main__":
    unittest.main()
