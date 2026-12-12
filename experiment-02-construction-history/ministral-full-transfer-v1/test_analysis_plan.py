"""Synthetic regressions only: never open scientific inputs or outcomes."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("ministral_transfer_analysis", Path(__file__).with_name("analysis_plan.py"))
plan = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plan)

STRATA = {("AB", "cur_first"): 0, ("BA", "cur_first"): 1,
          ("BA", "alt_first"): 2, ("AB", "alt_first"): 3}


def fixture(effect=None):
    # Deliberately unequal clusters: 20*5 + 8*3 + 1*2 = 126.
    pairs, rows = [], []
    for i in range(29):
        n = 5 if i < 20 else 3 if i < 28 else 2
        for j in range(n):
            pair = {"problem_id": f"synthetic-{i:02d}", "b_id": f"s{j:02d}"}
            pairs.append(pair)
            for layout in plan.LAYOUTS:
                for order in plan.ORDERS:
                    cell = STRATA[layout, order]
                    f = i + j + 2 * cell if effect is None else effect(i, j, cell)
                    keep = layout[0 if order == "cur_first" else 1]
                    switch = layout[1 if order == "cur_first" else 0]
                    nuisance = 7 + i % 3
                    for condition, signed in zip(plan.CONDITIONS, (nuisance + f, nuisance)):
                        raw = {keep: -256 + signed / 2, switch: -256 - signed / 2}
                        rows.append({**pair, "condition": condition, "order": order, "label_layout": layout,
                                     "letters": {"incumbent": keep, "alternative": switch},
                                     "logprob_A": raw["A"], "logprob_B": raw["B"],
                                     "logodds_keep": raw[keep] - raw[switch]})
    return pairs, rows


def constant_cells(values):
    return fixture(lambda i, j, cell: values[cell])


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.rows = fixture()
        cls.result = plan.analyze(cls.pairs, cls.rows)

    def test_all_pairs_then_equal_problems_not_pair_weighting(self):
        mean_j = (20 * 2 + 8 * 1 + 0.5) / 29
        expected = {"grand_F": 17 + mean_j, "F_first_A": 14 + mean_j,
                    "F_first_B": 16 + mean_j, "F_second_A": 18 + mean_j,
                    "F_second_B": 20 + mean_j, "position_main_effect": 4,
                    "letter_main_effect": 2, "position_letter_interaction": 0}
        self.assertEqual(set(self.result["effects"]), set(expected))
        pair_weighted = sum(i + j + 3 for i in range(29)
                            for j in range(5 if i < 20 else 3 if i < 28 else 2)) / 126
        self.assertNotAlmostEqual(expected["grand_F"], pair_weighted)
        for effect, value in expected.items():
            with self.subTest(effect=effect):
                result = self.result["effects"][effect]
                self.assertAlmostEqual(result["point"], value)
                self.assertEqual(result["n_complete_pairs"], 126)
                self.assertEqual(result["n_complete_problems"], 29)
                self.assertEqual(result["n_valid"], 2000)
        self.assertEqual(sum(item["role"] == "sole_primary" for item in self.result["effects"].values()), 1)
        self.assertEqual(self.result["primary_assessment"]["effect"], "grand_F")
        self.assertEqual(self.result["primary_assessment"]["direction"], "positive")
        self.assertEqual(self.result["primary_assessment"]["magnitude"], "meaningfully_positive")
        self.assertEqual(self.result["input_counts"], {
            "expected": 1008, "present": 1008, "valid": 1008, "invalid": 0, "missing": 0,
            "n_planned_pairs": 126, "n_planned_problems": 29,
            "n_complete_pairs": 126, "n_complete_problems": 29,
            "n_pairs_with_missing": 0, "n_pairs_with_invalid": 0,
            "n_problems_with_missing": 0, "n_problems_with_invalid": 0})
        self.assertEqual(self.result["cell_issues"], [])
        self.assertTrue(all(row["valid"] == row["expected"] == 126 for row in self.result["coverage"]))
        json.dumps(self.result, allow_nan=False)

    def test_shared_original_cluster_bootstrap_seed_and_linear_percentiles(self):
        seed = int.from_bytes(hashlib.sha256(
            b"exp02-pilot-v1|bootstrap-ministral-full-transfer-v1|a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
        ).digest()[:4], "big") & 0x7fffffff
        bootstrap = self.result["design"]["bootstrap"]
        self.assertEqual(bootstrap["seed"], seed)
        sampled = plan.np.sort(plan.np.random.default_rng(seed).integers(29, size=(2000, 29)), axis=1)
        problem_means = plan.np.array([i + (2 if i < 20 else 1 if i < 28 else 0.5) + 3 for i in range(29)])
        expected = plan.np.percentile(problem_means[sampled].mean(axis=1), [2.5, 97.5], method="linear")
        for actual, target in zip(self.result["effects"]["grand_F"]["ci95"], expected):
            self.assertAlmostEqual(actual, target)
        for cell, delta in (("F_first_A", -3), ("F_first_B", -1), ("F_second_A", 1), ("F_second_B", 3)):
            for actual, grand in zip(self.result["effects"][cell]["ci95"], self.result["effects"]["grand_F"]["ci95"]):
                self.assertAlmostEqual(actual, grand + delta)
        self.assertEqual(bootstrap["minimum_distinct_original_clusters"], 2)
        self.assertEqual(bootstrap["unit"], "whole problem jointly across every pair/layout/order/condition/contrast")

    def test_known_position_letter_interaction_and_cancellation_mechanisms(self):
        cases = (
            ((0, 0, 4, 4), (2, 4, 0, 0)),  # pure second-position pattern
            ((0, 4, 0, 4), (2, 0, 4, 0)),  # pure KEEP-B pattern
            ((1, -1, -1, 1), (0, 0, 0, 4)),  # pure interaction, zero grand
            ((1, 3, 5, 11), (5, 6, 4, 4)),  # mixed and interacting
            ((4, -4, 4, -4), (0, 0, -8, 0)),  # grand equivalence hides cells
            ((-2, -2, -2, -2), (-2, 0, 0, 0)),
        )
        names = ("grand_F", "position_main_effect", "letter_main_effect", "position_letter_interaction")
        for cells, expected in cases:
            with self.subTest(cells=cells):
                result = plan.analyze(*constant_cells(cells))
                for name, value in zip(names, expected):
                    self.assertAlmostEqual(result["effects"][name]["point"], value)
                direction = "positive" if expected[0] > 0 else "negative" if expected[0] < 0 else "inconclusive"
                self.assertEqual(result["primary_assessment"]["direction"], direction)
                if expected[0] == 0:
                    self.assertEqual(result["primary_assessment"]["magnitude"], "practically_equivalent_grand_F_only")

    def test_negative_keep_levels_optional_redundant_values_and_permutation(self):
        rows = deepcopy(self.rows)
        for row in rows:
            row[f"logprob_{row['letters']['incumbent']}"] -= 128
            row.pop("logodds_keep")
        self.assertEqual(plan.analyze(reversed(self.pairs), reversed(rows)), self.result)

    def test_missing_problem_never_becomes_complete_case_result(self):
        pid = self.pairs[-1]["problem_id"]
        rows = [row for row in self.rows if row["problem_id"] != pid]
        sampled = plan.np.zeros((2000, 29), dtype=int)
        sampled[:, -1] = 1  # 2,000 finite draws, each avoiding the missing cluster.
        rng = SimpleNamespace(integers=lambda *args, **kwargs: sampled)
        with patch.object(plan.np.random, "default_rng", return_value=rng):
            result = plan.analyze(self.pairs, rows)
        primary = result["effects"]["grand_F"]
        self.assertIsNone(primary["point"])
        self.assertIsNone(primary["ci95"])
        self.assertEqual(primary["ci_reason"], "planned_point_undefined")
        self.assertEqual(primary["n_valid"], 2000)
        self.assertEqual(primary["n_planned_pairs"], 126)
        self.assertEqual(primary["n_complete_pairs"], 124)
        self.assertEqual(primary["n_planned_problems"], 29)
        self.assertEqual(primary["n_complete_problems"], 28)
        self.assertEqual(result["input_counts"]["missing"], 16)
        self.assertTrue(all(row["status"] == "missing" for row in result["cell_issues"]))
        json.dumps(result, allow_nan=False)

    def test_missing_cell_only_suppresses_dependent_effects(self):
        result = plan.analyze(self.pairs, self.rows[1:])
        self.assertIsNone(result["effects"]["grand_F"]["point"])
        self.assertIsNone(result["effects"]["F_first_A"]["point"])
        for effect in ("F_first_B", "F_second_A", "F_second_B"):
            self.assertEqual(result["effects"][effect], self.result["effects"][effect])
        self.assertEqual(result["input_counts"]["missing"], 1)
        self.assertEqual(result["input_counts"]["invalid"], 0)

    def test_invalid_maps_raw_and_redundancy_are_separate_from_missing(self):
        rows = deepcopy(self.rows)
        rows[0]["logprob_A"] = True
        rows[1]["logodds_keep"] += 1e-10
        rows[2]["letters"] = {"incumbent": "A", "alternative": "B"}
        result = plan.analyze(self.pairs, rows)
        self.assertIsNone(result["effects"]["grand_F"]["point"])
        self.assertEqual(result["input_counts"]["invalid"], 3)
        self.assertEqual(result["input_counts"]["missing"], 0)
        self.assertEqual({row["reason"] for row in result["cell_issues"]}, {
            "invalid_raw_logprob", "stored_signed_keep_logodds_mismatch",
            "letters_do_not_match_layout_and_physical_order"})
        self.assertTrue(all(row["status"] == "invalid" for row in result["cell_issues"]))

    def test_raw_measurements_use_exact_physical_keep_map(self):
        for layout in plan.LAYOUTS:
            for order in plan.ORDERS:
                row = next(row for row in self.rows if row["label_layout"] == layout and row["order"] == order)
                self.assertEqual(plan._signed_keep(row, order, layout), (row["logodds_keep"], None))
                wrong_order = plan.ORDERS[1 if order == "cur_first" else 0]
                self.assertEqual(plan._signed_keep(row, wrong_order, layout)[1],
                                 "letters_do_not_match_layout_and_physical_order")
        for change, reason in (
            ({"logprob_A": 0, "logprob_B": 0}, "raw_label_probability_sum_exceeds_one"),
            ({"logprob_A": float("nan")}, "invalid_raw_logprob"),
            ({"logprob_A": float("-inf")}, "invalid_raw_logprob"),
            ({"logprob_A": 0.1}, "invalid_raw_logprob"),
            ({"logprob_A": None}, "invalid_raw_logprob"),
            ({"logprob_A": plan.np.bool_(False)}, "invalid_raw_logprob"),
        ):
            with self.subTest(change=change):
                self.assertEqual(plan._signed_keep({**self.rows[0], **change}, "cur_first", "AB"), (None, reason))

    def test_reject_roster_and_score_identity_errors_without_repairs(self):
        excessive = deepcopy(self.pairs)
        excessive[-1] = {"problem_id": self.pairs[0]["problem_id"], "b_id": "s05"}
        malformed_pairs = (self.pairs[:-1], self.pairs + [self.pairs[0]], excessive,
                           [{**self.pairs[0], "b_id": "s30"}] + self.pairs[1:],
                           [{**self.pairs[0], "problem_id": " padded"}] + self.pairs[1:],
                           [None] + self.pairs[1:])
        for pairs in malformed_pairs:
            with self.subTest(pairs=pairs[0]), self.assertRaises(ValueError):
                plan.analyze(pairs, [])
        no_layout = dict(self.rows[0])
        no_layout.pop("label_layout")
        bad_rows = (None, no_layout, {**self.rows[0], "problem_id": "unknown"},
                    {**self.rows[0], "b_id": "s29"}, {**self.rows[0], "condition": "native_matched"},
                    {**self.rows[0], "condition": "native_full_ba"},
                    {**self.rows[0], "order": "first_A"}, {**self.rows[0], "label_layout": "AA"})
        for row in bad_rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                plan.analyze(self.pairs, [row])
        with self.assertRaises(ValueError):
            plan.analyze(self.pairs, self.rows + [self.rows[0]])

    def test_strict_zero_and_practical_boundary_touches(self):
        for ci in ((0, 1), (-1, 0), (0, 0)):
            self.assertEqual(plan._direction(ci), "inconclusive")
        self.assertEqual(plan._direction((0.01, 1)), "positive")
        self.assertEqual(plan._direction((-1, -0.01)), "negative")
        self.assertEqual(plan._direction(None), "undefined")
        for ci in ((-0.2, 0.19), (-0.19, 0.2), (0.2, 0.3), (-0.3, -0.2), (-0.2, 0.2), (-1, 1)):
            self.assertEqual(plan._magnitude(ci), "magnitude_inconclusive")
        self.assertEqual(plan._magnitude((-0.19, 0.19)), "practically_equivalent_grand_F_only")
        self.assertEqual(plan._magnitude((0.21, 0.3)), "meaningfully_positive")
        self.assertEqual(plan._magnitude((-0.3, -0.21)), "meaningfully_negative")
        self.assertEqual(plan._magnitude(None), "undefined")

    def test_1900_threshold_and_distinct_original_cluster_requirement(self):
        for n_valid in (0, 1899, 1900):
            sampled = plan.np.zeros((2000, 29), dtype=int)
            sampled[:n_valid, -1] = 1
            rng = SimpleNamespace(integers=lambda *args, **kwargs: sampled)
            with self.subTest(n_valid=n_valid), patch.object(plan.np.random, "default_rng", return_value=rng):
                primary = plan.analyze(self.pairs, self.rows)["effects"]["grand_F"]
            self.assertEqual(primary["n_valid"], n_valid)
            self.assertIsNotNone(primary["point"])
            self.assertEqual(primary["ci95"] is not None, n_valid == 1900)
            if n_valid < 1900:
                self.assertEqual(primary["ci_reason"], "fewer_than_1900_valid_draws")
                self.assertEqual(primary["magnitude"], "undefined")

    def test_primitive_f_overflow_does_not_forge_a_grand_mean(self):
        pairs, rows = constant_cells((0, 0, 0, 0))
        for row in rows[:2]:
            a, b = (-1.0, -1.7e308) if row["condition"] == "native_full" else (-1.7e308, -1.0)
            row.update(logprob_A=a, logprob_B=b)
            row.pop("logodds_keep")
        result = plan.analyze(pairs, rows)
        self.assertEqual(result["input_counts"]["invalid"], 0)
        self.assertIsNone(result["effects"]["grand_F"]["point"])
        self.assertEqual(result["effects"]["grand_F"]["point_reason"], "nonfinite_contrast_or_mean")
        json.dumps(result, allow_nan=False)

    def test_numpy_pin_is_not_silently_relaxed(self):
        with patch.object(plan.np, "__version__", "unapproved"), self.assertRaises(RuntimeError):
            plan.analyze(self.pairs, self.rows)


if __name__ == "__main__":
    unittest.main()
