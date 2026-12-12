"""Controlled hypothetical data only; never read study inputs or outcomes."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("letter_counterbalance_analysis", Path(__file__).with_name("analysis_plan.py"))
plan = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plan)


def fixture(residual=None):
    # 20 five-pair, eight three-pair, one two-pair problems: unequal clusters.
    pairs, historical, swapped = [], [], []
    for i in range(29):
        n = 5 if i < 20 else 3 if i < 28 else 2
        for j in range(n):
            pair = {"problem_id": f"synthetic-{i:02d}", "b_id": f"s{j:02d}"}
            pairs.append(pair)
            for layout, arms, destination in (("AB", plan.HISTORICAL_ARMS, historical),
                                               ("BA", plan.SWAPPED_ARMS, swapped)):
                for order in plan.ORDERS:
                    first = order == "cur_first"
                    keep, switch = layout[0 if first else 1], layout[1 if first else 0]
                    if residual is None:
                        # H_AB=i+3, H_BA=i+1; j varies within each problem.
                        r = i + j + (0 if layout == "AB" else 1) if first else (
                            2 * i + j + (3 if layout == "AB" else 2))
                    else:
                        r = residual(i, j, layout, order)
                    # R=(r+3)-1-4+2=r; nonzero nuisance arm levels.
                    for arm, value in zip(arms, (r + 3, 1, 4, 2)):
                        raw = {keep: -64 + value / 2, switch: -64 - value / 2}
                        row = {**pair, "condition": arm, "order": order, "label_layout": layout,
                               "letters": {"incumbent": keep, "alternative": switch},
                               "logprob_A": raw["A"], "logprob_B": raw["B"],
                               "logodds_keep": raw[keep] - raw[switch]}
                        destination.append(row)
    return pairs, historical, swapped


def constant_cells(first_a, second_b, first_b, second_a):
    values = {("AB", "cur_first"): first_a, ("AB", "alt_first"): second_b,
              ("BA", "cur_first"): first_b, ("BA", "alt_first"): second_a}
    return fixture(lambda i, j, layout, order: values[layout, order])


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.historical, cls.swapped = fixture()
        cls.result = plan.analyze(cls.pairs, cls.historical, cls.swapped)

    def test_equal_problem_weighting_all_pairs_and_outputs(self):
        effects = self.result["effects"]
        # Equal-problem mean j differs from a selected-pair-weighted mean.
        mean_j = (20 * 2 + 8 * 1 + 0.5) / 29
        expected = {"R_first_A": 14 + mean_j, "R_second_B": 31 + mean_j,
                    "R_first_B": 15 + mean_j, "R_second_A": 30 + mean_j,
                    "grand_mean_R": 22.5 + mean_j, "H_AB": 17, "H_BA": 15,
                    "position_main_effect": 16, "label_main_effect": 1,
                    "position_letter_interaction": 0, "position_at_A": 16,
                    "position_at_B": 16, "letter_at_first": 1, "letter_at_second": 1}
        self.assertEqual(set(effects), set(expected))
        for effect, point in expected.items():
            with self.subTest(effect=effect):
                self.assertAlmostEqual(effects[effect]["point"], point)
                self.assertEqual(effects[effect]["n_complete_pairs"], 126)
                self.assertEqual(effects[effect]["n_complete_problems"], 29)
        self.assertEqual(sum(effect["role"] == "sole_primary" for effect in effects.values()), 1)
        self.assertEqual(effects["H_BA"]["role"], "sole_primary")
        self.assertEqual(effects["H_AB"]["role"], "historical_descriptive")
        self.assertEqual(self.result["input_counts"], {
            "historical_expected": 1008, "swapped_expected": 1008, "expected": 2016,
            "present": 2016, "valid": 2016, "invalid": 0, "missing": 0,
            "n_planned_pairs": 126, "n_planned_problems": 29,
            "n_complete_pairs": 126, "n_complete_problems": 29})
        self.assertEqual(self.result["primary_assessment"]["effect"], "H_BA")
        self.assertTrue(self.result["primary_assessment"]["two_sided"])
        self.assertEqual(self.result["primary_assessment"]["magnitude"], "meaningfully_positive")
        json.dumps(self.result, allow_nan=False)

    def test_pure_letter_flips_and_pure_position_persists(self):
        for cells, expected in (
            ((0, 2, 2, 0), {"H_AB": 2, "H_BA": -2, "position_main_effect": 0, "label_main_effect": 2}),
            ((0, 2, 0, 2), {"H_AB": 2, "H_BA": 2, "position_main_effect": 2, "label_main_effect": 0}),
        ):
            with self.subTest(cells=cells):
                effects = plan.analyze(*constant_cells(*cells))["effects"]
                for effect, point in expected.items():
                    self.assertAlmostEqual(effects[effect]["point"], point)
                    for endpoint in effects[effect]["ci95"]:
                        self.assertAlmostEqual(endpoint, point)
                self.assertAlmostEqual(effects["position_letter_interaction"]["point"], 0)
                self.assertEqual(effects["H_BA"]["direction"], "negative" if expected["H_BA"] < 0 else "positive")

    def test_equal_mixed_interaction_and_conflicting_simple_effects(self):
        cases = (
            # Equal nonzero position and letter components cancel only H_BA.
            ((0, 2, 1, 1), {"H_AB": 2, "H_BA": 0, "position_main_effect": 1, "label_main_effect": 1,
                            "position_letter_interaction": 0}),
            ((0, 2, 0.5, 1.5), {"H_AB": 2, "H_BA": 1, "position_main_effect": 1.5, "label_main_effect": 0.5}),
            ((0, 5, 1, 2), {"H_AB": 5, "H_BA": 1, "position_main_effect": 3, "label_main_effect": 2,
                            "position_letter_interaction": 2, "position_at_A": 2, "position_at_B": 4,
                            "letter_at_first": 1, "letter_at_second": 3}),
            # Opposing position simple effects: a negative diagonal is not a pure-letter diagnosis.
            ((0, 1, 4, 2), {"H_AB": 1, "H_BA": -2, "position_main_effect": -0.5, "label_main_effect": 1.5,
                            "position_letter_interaction": -5, "position_at_A": 2, "position_at_B": -3}),
            # Both diagonals zero can coexist with a substantial interaction.
            ((1, 1, -1, -1), {"H_AB": 0, "H_BA": 0, "position_main_effect": 0, "label_main_effect": 0,
                              "position_letter_interaction": 4, "grand_mean_R": 0}),
            ((3, 3, 3, 3), {"H_AB": 0, "H_BA": 0, "grand_mean_R": 3, "position_letter_interaction": 0}),
        )
        for cells, expected in cases:
            with self.subTest(cells=cells):
                result = plan.analyze(*constant_cells(*cells))
                effects = result["effects"]
                for effect, point in expected.items():
                    self.assertAlmostEqual(effects[effect]["point"], point)
                if expected["H_BA"] == 0:
                    self.assertEqual(effects["H_BA"]["magnitude"], "practically_equivalent_difference_only")
                    self.assertEqual(effects["H_BA"]["direction"], "inconclusive")

    def test_joint_original_cluster_bootstrap_schedule_and_linear_decomposition(self):
        expected_seed = int.from_bytes(hashlib.sha256(
            b"exp02-pilot-v1|bootstrap-letter-counterbalance-v1|a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
        ).digest()[:4], "big") & 0x7fffffff
        self.assertEqual(self.result["design"]["bootstrap"]["seed"], expected_seed)
        sampled = plan.np.random.default_rng(expected_seed).integers(29, size=(2000, 29))
        expected_ci = plan.np.percentile((sampled + 1).mean(axis=1), [2.5, 97.5], method="linear")
        effects = self.result["effects"]
        for actual, expected in zip(effects["H_BA"]["ci95"], expected_ci):
            self.assertAlmostEqual(actual, expected)
        for ba, ab, position in zip(effects["H_BA"]["ci95"], effects["H_AB"]["ci95"],
                                    effects["position_main_effect"]["ci95"]):
            self.assertAlmostEqual(ab, ba + 2)
            self.assertAlmostEqual(position, ba + 1)
        for effect in effects.values():
            self.assertEqual(effect["n_valid"], 2000)
        self.assertEqual(self.result["design"]["bootstrap"]["unit"],
                         "whole problem jointly across every pair/layout/order/arm/contrast")

    def test_determinism_under_input_permutation(self):
        self.assertEqual(plan.analyze(reversed(self.pairs), reversed(self.historical), reversed(self.swapped)),
                         self.result)

    def test_missing_swapped_problem_never_promotes_available_case_estimate(self):
        pid = self.pairs[-1]["problem_id"]
        swapped = [row for row in self.swapped if row["problem_id"] != pid]
        # Even 2,000 finite draws that avoid the absent problem cannot rescue a
        # full-panel point or its interval. There are still 29 planned clusters.
        sampled = plan.np.zeros((2000, 29), dtype=int)
        sampled[:, -1] = 1
        rng = SimpleNamespace(integers=lambda *args, **kwargs: sampled)
        with patch.object(plan.np.random, "default_rng", return_value=rng):
            result = plan.analyze(self.pairs, self.historical, swapped)
        primary = result["effects"]["H_BA"]
        self.assertIsNone(primary["point"])
        self.assertIsNone(primary["ci95"])
        self.assertEqual(primary["ci_reason"], "planned_point_undefined")
        self.assertEqual(primary["n_valid"], 2000)
        self.assertEqual(primary["n_planned_problems"], 29)
        self.assertEqual(primary["n_complete_problems"], 28)
        self.assertEqual(primary["n_planned_pairs"], 126)
        self.assertEqual(primary["n_complete_pairs"], 124)
        self.assertEqual(result["input_counts"]["missing"], 16)
        self.assertTrue(all(cell["status"] == "missing" for pair in primary["missing_pairs"] for cell in pair["cells"]))
        self.assertAlmostEqual(result["effects"]["H_AB"]["point"], self.result["effects"]["H_AB"]["point"])
        json.dumps(result, allow_nan=False)

    def test_missing_historical_cell_affects_only_dependent_contrasts(self):
        result = plan.analyze(self.pairs, self.historical[1:], self.swapped)
        self.assertEqual(result["effects"]["H_BA"], self.result["effects"]["H_BA"])
        for effect in ("H_AB", "grand_mean_R", "position_main_effect", "label_main_effect"):
            self.assertIsNone(result["effects"][effect]["point"])
            self.assertIsNone(result["effects"][effect]["ci95"])
        self.assertEqual(result["input_counts"]["expected"], 2016)
        self.assertEqual(result["input_counts"]["missing"], 1)

    def test_invalid_raw_maps_and_redundant_scores_are_not_missing_or_zero(self):
        swapped = deepcopy(self.swapped)
        swapped[0]["logprob_A"] = True
        swapped[1]["logodds_keep"] += 1e-10
        swapped[2]["letters"] = {"incumbent": "A", "alternative": "B"}
        result = plan.analyze(self.pairs, self.historical, swapped)
        primary = result["effects"]["H_BA"]
        self.assertIsNone(primary["point"])
        cells = [cell for pair in primary["missing_pairs"] for cell in pair["cells"]]
        self.assertEqual({cell["reason"] for cell in cells}, {
            "invalid_raw_logprob", "stored_signed_keep_logodds_mismatch",
            "letters_do_not_match_layout_and_physical_order"})
        self.assertEqual({cell["status"] for cell in cells}, {"invalid"})
        self.assertEqual(result["input_counts"]["invalid"], 3)
        self.assertEqual(result["input_counts"]["missing"], 0)
        self.assertEqual(result["effects"]["H_AB"], self.result["effects"]["H_AB"])

    def test_negative_signed_keep_and_optional_redundant_values(self):
        historical, swapped = deepcopy(self.historical), deepcopy(self.swapped)
        for row in historical + swapped:
            # Shift every arm's KEEP odds equally. All signed KEEP scores become
            # negative, while each four-arm R and every planned contrast stays.
            keep = row["letters"]["incumbent"]
            row[f"logprob_{keep}"] -= 128
            row.pop("logodds_keep")
        self.assertEqual(plan.analyze(self.pairs, historical, swapped), self.result)

    def test_raw_signed_keep_uses_layout_and_physical_position_not_letter_odds(self):
        for layout, source in (("AB", self.historical), ("BA", self.swapped)):
            for order in plan.ORDERS:
                row = next(row for row in source if row["order"] == order)
                value, reason = plan._signed_keep(row, order, layout)
                self.assertIsNone(reason)
                self.assertEqual(value, row["logodds_keep"])
                wrong_order = plan.ORDERS[1 if order == "cur_first" else 0]
                self.assertEqual(plan._signed_keep(row, wrong_order, layout)[1],
                                 "letters_do_not_match_layout_and_physical_order")
        for change, reason in (({"logprob_A": 0, "logprob_B": 0}, "raw_label_probability_sum_exceeds_one"),
                               ({"logprob_A": float("nan")}, "invalid_raw_logprob"),
                               ({"logprob_A": float("-inf")}, "invalid_raw_logprob"),
                               ({"logprob_A": 0.1}, "invalid_raw_logprob"),
                               ({"logprob_A": None}, "invalid_raw_logprob")):
            with self.subTest(change=change):
                value, actual = plan._signed_keep({**self.swapped[0], **change}, "cur_first", "BA")
                self.assertIsNone(value)
                self.assertEqual(actual, reason)

    def test_reject_short_arms_layout_inference_wrong_sources_and_duplicate_identities(self):
        excessive = deepcopy(self.pairs)
        excessive[-1] = {"problem_id": self.pairs[0]["problem_id"], "b_id": "s05"}
        no_layout = dict(self.historical[0])
        no_layout.pop("label_layout")
        cases = (
            (self.pairs[:-1], self.historical, self.swapped),
            (self.pairs + [self.pairs[0]], self.historical, self.swapped),
            (excessive, self.historical, self.swapped),
            (self.pairs, self.historical + [self.historical[0]], self.swapped),
            (self.pairs, self.historical + [self.swapped[0]], self.swapped),
            (self.pairs, self.historical, self.swapped + [self.historical[0]]),
            (self.pairs, [no_layout], self.swapped),
            (self.pairs, self.historical, [{**self.swapped[0], "label_layout": "AB"}]),
            (self.pairs, [{**self.historical[0], "condition": "native_final_code"}], self.swapped),
            (self.pairs, self.historical, [{**self.swapped[0], "condition": "native_final_code_ba"}]),
            (self.pairs, self.historical, [{**self.swapped[0], "condition": "native_full"}]),
            (self.pairs, self.historical, [{**self.swapped[0], "problem_id": "unknown"}]),
            (self.pairs, self.historical, [{**self.swapped[0], "order": "first_B"}]),
            (self.pairs, self.historical, [None]),
        )
        for i, args in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                plan.analyze(*args)
        with self.assertRaises(ValueError):
            plan.analyze(self.pairs, self.historical, self.swapped, "0" * 64)

    def test_strict_direction_and_practical_bound_touches(self):
        self.assertEqual(plan._direction([0, 1]), "inconclusive")
        self.assertEqual(plan._direction([-1, 0]), "inconclusive")
        self.assertEqual(plan._direction([0.01, 1]), "positive")
        self.assertEqual(plan._direction([-1, -0.01]), "negative")
        self.assertEqual(plan._direction(None), "undefined")
        for ci in ((-0.2, 0.19), (-0.19, 0.2), (0.2, 0.3), (-0.3, -0.2), (-1, 1), (-0.2, 0.2)):
            self.assertEqual(plan._magnitude(ci), "magnitude_inconclusive")
        self.assertEqual(plan._magnitude([-0.19, 0.19]), "practically_equivalent_difference_only")
        self.assertEqual(plan._magnitude([0.21, 0.3]), "meaningfully_positive")
        self.assertEqual(plan._magnitude([-0.3, -0.21]), "meaningfully_negative")
        self.assertEqual(plan._magnitude(None), "undefined")

    def test_valid_draw_threshold_and_two_distinct_original_clusters(self):
        for n_valid in (0, 1899, 1900):
            sampled = plan.np.zeros((2000, 29), dtype=int)
            sampled[:n_valid, -1] = 1
            rng = SimpleNamespace(integers=lambda *args, **kwargs: sampled)
            with self.subTest(n_valid=n_valid), patch.object(plan.np.random, "default_rng", return_value=rng):
                result = plan.analyze(self.pairs, self.historical, self.swapped)
                primary = result["effects"]["H_BA"]
                self.assertEqual(primary["n_valid"], n_valid)
                self.assertIsNotNone(primary["point"])
                self.assertEqual(primary["ci95"] is not None, n_valid == 1900)
                if n_valid < 1900:
                    self.assertEqual(primary["ci_reason"], "fewer_than_1900_valid_draws")
                    self.assertEqual(primary["magnitude"], "undefined")

    def test_dependency_pin_is_not_relaxed(self):
        with patch.object(plan.np, "__version__", "unapproved"), self.assertRaises(RuntimeError):
            plan.analyze(self.pairs, self.historical, self.swapped)


if __name__ == "__main__":
    unittest.main()
