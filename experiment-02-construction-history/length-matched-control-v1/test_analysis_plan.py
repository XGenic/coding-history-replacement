"""Isolated synthetic tests only; no study artifacts or score files are read."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("length_control_analysis", Path(__file__).with_name("analysis_plan.py"))
plan = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plan)


def fixture():
    # 20 five-pair + 8 three-pair + 1 two-pair problems = 126 pairs.
    # Unequal pair counts make pair-weighting an observable error.
    pairs, historical, matched = [], [], []
    for i in range(29):
        n = 5 if i < 20 else 3 if i < 28 else 2
        for j in range(n):
            pair = {"problem_id": f"synthetic-{i:02d}", "b_id": f"s{j:02d}"}
            pairs.append(pair)
            for order in plan.ORDERS:
                letters = {"incumbent": "A", "alternative": "B"} if order == "cur_first" else {
                    "incumbent": "B", "alternative": "A"}
                # R_cur=2+i, R_alt=5+i, P_cur=P_alt=3.
                signed = ({"native_full": 10 + i, "neutral_full": 4,
                           "native_matched": 7, "neutral_matched": 3,
                           "native_final_code": 2, "neutral_final_code": 1}
                          if order == "cur_first" else
                          {"native_full": 14 + i, "neutral_full": 4,
                           "native_matched": 8, "neutral_matched": 3,
                           "native_final_code": 3, "neutral_final_code": 1})
                for arm in plan.ARMS:
                    value = signed[arm]
                    # Both values remain raw (unrenormalized) full-vocabulary logprobs.
                    raw = {letters["incumbent"]: -50 + value / 2,
                           letters["alternative"]: -50 - value / 2}
                    row = {**pair, "condition": arm, "order": order, "letters": dict(letters),
                           "logprob_A": raw["A"], "logprob_B": raw["B"], "logodds_keep": value}
                    (historical if arm in plan.HISTORICAL_ARMS else matched).append(row)
    return pairs, historical, matched


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.historical, cls.matched = fixture()
        cls.result = plan.analyze(cls.pairs, cls.historical, cls.matched)

    def test_signed_orders_equal_problem_weights_and_decomposition(self):
        effects = self.result["effects"]
        # Mean problem index is 14, not the selected-pair-weighted mean.
        expected = {"R": 17.5, "R_cur": 16, "R_alt": 19, "D_R": 3,
                    "padded_minus_short": 3, "D_padded_minus_short": 0,
                    "I": 20.5, "I_cur": 19, "I_alt": 22, "D": 3,
                    "matched_gap": 4.5, "short_gap": 1.5,
                    "native_padded_minus_short": 5, "neutral_padded_minus_short": 2}
        for effect, value in expected.items():
            with self.subTest(effect=effect):
                self.assertAlmostEqual(effects[effect]["point"], value)
        self.assertAlmostEqual(effects["I"]["point"], effects["R"]["point"] + effects["padded_minus_short"]["point"])
        self.assertAlmostEqual(effects["D"]["point"], effects["D_R"]["point"] + effects["D_padded_minus_short"]["point"])
        # P is constant per problem; the shared whole-problem bootstrap must retain I=R+3.
        for residual, original in zip(effects["R"]["ci95"], effects["I"]["ci95"]):
            self.assertAlmostEqual(original, residual + 3)
        self.assertEqual(effects["D_R"]["ci95"], [3.0, 3.0])
        self.assertEqual(sum(item["role"] == "sole_primary" for item in effects.values()), 1)
        self.assertEqual(effects["D_R"]["role"], "descriptive_secondary")
        self.assertEqual(effects["R"]["n_complete_problems"], 29)
        self.assertEqual(self.result["input_counts"]["missing"], 0)
        json.dumps(self.result, allow_nan=False)

    def test_determinism_under_input_permutation(self):
        result = plan.analyze(reversed(self.pairs), reversed(self.historical), reversed(self.matched))
        self.assertEqual(result, self.result)

    def test_missing_whole_problem_keeps_denominator_and_suppresses_ci(self):
        pid = self.pairs[-1]["problem_id"]
        current = [row for row in self.matched if row["problem_id"] != pid]
        result = plan.analyze(self.pairs, self.historical, current)
        residual = result["effects"]["R"]
        self.assertIsNone(residual["point"])
        self.assertIsNone(residual["ci95"])
        self.assertEqual(residual["ci_reason"], "planned_point_undefined")
        self.assertEqual(residual["n_planned_problems"], 29)
        self.assertEqual(residual["n_complete_problems"], 28)
        self.assertEqual(residual["n_planned_pairs"], 126)
        self.assertTrue(all(cell["status"] == "missing" for pair in residual["missing_pairs"] for cell in pair["cells"]))
        # A missing current outcome cannot erase/replace the original complete comparison.
        self.assertEqual(result["effects"]["I"], self.result["effects"]["I"])

    def test_invalid_raw_and_redundant_values_are_not_missing_or_zero(self):
        bad = deepcopy(self.matched)
        bad[0]["logprob_A"] = True
        bad[1]["logodds_keep"] += 1e-12
        result = plan.analyze(self.pairs, self.historical, bad)
        effect = result["effects"]["R"]
        self.assertIsNone(effect["point"])
        reported = [cell for pair in effect["missing_pairs"] for cell in pair["cells"]]
        self.assertEqual({cell["reason"] for cell in reported}, {
            "invalid_raw_logprob", "stored_signed_keep_logodds_mismatch"})
        self.assertEqual({cell["status"] for cell in reported}, {"invalid"})
        self.assertEqual(result["input_counts"]["invalid"], 2)
        self.assertEqual(result["input_counts"]["missing"], 0)

    def test_missing_historical_short_only_invalidates_dependent_components(self):
        removed = next(row for row in self.historical if row["condition"] == "native_final_code")
        historical = [row for row in self.historical if row is not removed]
        result = plan.analyze(self.pairs, historical, self.matched)
        self.assertEqual(result["effects"]["R"], self.result["effects"]["R"])
        self.assertIsNone(result["effects"]["I"]["point"])
        self.assertIsNone(result["effects"]["padded_minus_short"]["point"])

    def test_invalid_probability_maps_and_nonfinite_inputs(self):
        for change, reason in (({"letters": {"incumbent": "B", "alternative": "A"}}, "letters_do_not_match_order"),
                               ({"logprob_A": 0, "logprob_B": 0}, "raw_label_probability_sum_exceeds_one"),
                               ({"logprob_A": float("nan")}, "invalid_raw_logprob"),
                               ({"logprob_A": float("-inf")}, "invalid_raw_logprob"),
                               ({"logprob_A": 0.1}, "invalid_raw_logprob")):
            with self.subTest(change=change):
                value, actual = plan._signed_keep({**self.matched[0], **change}, "cur_first")
                self.assertIsNone(value)
                self.assertEqual(actual, reason)

    def test_malformed_or_duplicate_identity_and_wrong_source_raise(self):
        cases = (
            (self.pairs[:-1], self.historical, self.matched),
            (self.pairs + [self.pairs[0]], self.historical, self.matched),
            (self.pairs, self.historical + [self.historical[0]], self.matched),
            (self.pairs, self.historical + [self.matched[0]], self.matched),
            (self.pairs, self.historical, self.matched + [self.historical[0]]),
            (self.pairs, self.historical, [{**self.matched[0], "problem_id": "unknown"}]),
            (self.pairs, self.historical, [{**self.matched[0], "order": "other"}]),
            (self.pairs, self.historical, [None]),
        )
        for args in cases:
            with self.subTest(case=cases.index(args)):
                with self.assertRaises(ValueError):
                    plan.analyze(*args)
        with self.assertRaises(ValueError):
            plan.analyze(self.pairs, self.historical, self.matched, "0" * 64)

    def test_strict_direction_and_practical_bounds(self):
        self.assertEqual(plan._direction([0, 1]), "inconclusive")
        self.assertEqual(plan._direction([-1, 0]), "inconclusive")
        self.assertEqual(plan._direction([0.01, 1]), "positive")
        self.assertEqual(plan._direction([-1, -0.01]), "negative")
        for ci in ((-0.2, 0.19), (-0.19, 0.2), (0.2, 0.3), (-0.3, -0.2), (-1, 1)):
            self.assertEqual(plan._magnitude(ci), "magnitude_inconclusive")
        self.assertEqual(plan._magnitude([-0.19, 0.19]), "practically_equivalent_for_this_control")
        self.assertEqual(plan._magnitude([0.21, 0.3]), "meaningfully_positive")
        self.assertEqual(plan._magnitude([-0.3, -0.21]), "meaningfully_negative")
        self.assertEqual(plan._magnitude(None), "undefined")

    def test_bootstrap_valid_threshold_and_distinct_original_clusters(self):
        for n_valid in (0, 1899, 1900):
            sampled = plan.np.zeros((2000, 29), dtype=int)
            # All remaining draws are 29 copies of the same original problem.
            sampled[:n_valid, -1] = 1
            rng = SimpleNamespace(integers=lambda *args, **kwargs: sampled)
            with self.subTest(n_valid=n_valid), patch.object(plan.np.random, "default_rng", return_value=rng):
                result = plan.analyze(self.pairs, self.historical, self.matched)
                primary = result["effects"]["R"]
                self.assertEqual(primary["n_valid"], n_valid)
                self.assertEqual(primary["ci95"] is not None, n_valid == 1900)
                self.assertIsNotNone(primary["point"])
                if n_valid < 1900:
                    self.assertEqual(primary["ci_reason"], "fewer_than_1900_valid_draws")
                    self.assertFalse(result["primary_assessment"]["passes_positive_direction"])
                    self.assertEqual(primary["magnitude"], "undefined")

    def test_dependency_pin_is_not_silently_relaxed(self):
        with patch.object(plan.np, "__version__", "unapproved"):
            with self.assertRaises(RuntimeError):
                plan.analyze(self.pairs, self.historical, self.matched)


if __name__ == "__main__":
    unittest.main()
