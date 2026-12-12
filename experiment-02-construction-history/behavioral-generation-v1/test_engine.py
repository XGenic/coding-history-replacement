"""Pure synthetic logits and tiny synthetic cache QA; no model or study input."""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


_SPEC = importlib.util.spec_from_file_location("behavioral_generation_engine", Path(__file__).with_name("engine.py"))
assert _SPEC is not None and _SPEC.loader is not None
engine = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(engine)
_PARSER_PATH = Path(__file__).resolve().parent.parent / "behavioral-boundary-v1" / "parser.py"
_PARSER_BYTES = _PARSER_PATH.read_bytes()
if hashlib.sha256(_PARSER_BYTES).hexdigest() != "c76924167ae01c1401eabd842b70345419d1b05e900925562d02b6dbcd7c71b8":
    raise RuntimeError("Frozen authoritative parser source differs")
_PARSER_SPEC = importlib.util.spec_from_file_location("behavioral_generation_frozen_parser", _PARSER_PATH)
assert _PARSER_SPEC is not None
parser = importlib.util.module_from_spec(_PARSER_SPEC)
exec(compile(_PARSER_BYTES, str(_PARSER_PATH), "exec"), parser.__dict__)


def log_softmax(logits):
    values = np.asarray(logits, dtype=np.float32)
    shifted = values - np.max(values)
    return shifted - np.log(np.sum(np.exp(shifted), dtype=np.float32))


def certain(token):
    logits = np.full(7, -1000, dtype=np.float32)
    logits[token] = 0
    return log_softmax(logits)


def policy():
    return {"vocab_size": 7, "stop_ids": [4], "label_ids": {"A": 0, "B": 1},
            "max_position_embeddings": 256, "calibration_token_ids": [2, 3], "tokenizer_vocab_size": 6}


def cell(name="synthetic-one"):
    result = {"evaluator": "qwen", "problem_id": "synthetic-problem", "b_id": name,
              "condition": "native_full", "order": "cur_first", "label_layout": "AB",
              "letter_token_ids": {"A": 0, "B": 1}}
    material = "|".join(("behavioral-boundary-v1", *(result[key] for key in engine.IDENTITY_FIELDS), "0"))
    result["seed"] = int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") & 0x7fffffffffffffff
    return result


class Tokenizer:
    all_special_ids = [4, 5]
    pieces = {0: "A", 1: "B", 2: "quiet", 3: "Ġ\t", 4: "<eot>", 5: "<other>"}
    texts = {0: "A", 1: "B", 2: "quiet", 3: " \t", 4: "<eot>", 5: "<other>"}

    def __init__(self):
        self.encodings = []
        self.decodes = []

    def encode(self, text, *, add_special_tokens):
        if text != engine.CALIBRATION_TEXT or add_special_tokens is not False:
            raise AssertionError("Calibration tried a non-synthetic encoding")
        self.encodings.append(text)
        return [2, 3]

    def convert_ids_to_tokens(self, token):
        return self.pieces.get(token)

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens is not False or clean_up_tokenization_spaces is not False:
            raise AssertionError("Native whitespace/specials were normalized")
        self.decodes.append(list(ids))
        return "".join(self.texts[token] for token in ids)


class ScriptedState:
    def __init__(self, vectors):
        self.vectors = vectors
        self.index = 0
        self.buffer = vectors[0].copy()
        self.advanced = []
        self.closed = 0
        self.reads = 0

    def logprobs(self):
        self.reads += 1
        return self.buffer

    def advance(self, token):
        self.advanced.append(token)
        self.index += 1
        # Deliberately reuse the first-forward buffer, like a live backend may.
        self.buffer[:] = self.vectors[min(self.index, len(self.vectors) - 1)]

    def close(self):
        self.closed += 1


class ScriptedBackend:
    def __init__(self, vectors):
        self.vectors = vectors
        self.states = []
        self.prompts = []

    def begin(self, prompt):
        self.prompts.append(list(prompt))
        state = ScriptedState(self.vectors)
        self.states.append(state)
        return state


class CalibrationState:
    def __init__(self, backend, prompt):
        self.backend = backend
        self.tokens = list(prompt)
        self.initial_tokens = len(prompt)
        self.updates = []
        self.closed = 0

    def logprobs(self):
        if self.backend.nonfinite_long and self.initial_tokens == 33:
            result = certain(4)
            result[0] = np.nan
            return result
        if self.backend.nondeterministic and len(self.backend.states) == 2:
            return certain(0)
        if self.updates and (self.backend.broken_cache
                             or (self.backend.broken_cache_long and self.initial_tokens == 33)):
            return certain(0)
        # EOS is a legitimate early unforced diagnostic; it must not shorten the
        # separate capacity benchmark or fail a format/preference success gate.
        return certain(4)

    def advance(self, token):
        self.updates.append(token)
        self.tokens.append(token)

    def close(self):
        self.closed += 1


class CalibrationBackend:
    def __init__(self, *, broken_cache=False, broken_cache_long=False, nondeterministic=False, nonfinite_long=False):
        self.broken_cache = broken_cache
        self.broken_cache_long = broken_cache_long
        self.nondeterministic = nondeterministic
        self.nonfinite_long = nonfinite_long
        self.states = []

    def begin(self, prompt):
        state = CalibrationState(self, prompt)
        self.states.append(state)
        return state

    def memory_stats(self):
        return {"allocated_bytes": 16, "reserved_bytes": 32,
                "peak_allocated_bytes": 24, "peak_reserved_bytes": 48}


@unittest.skipUnless(np.__version__ == engine.SAMPLER_NUMPY_VERSION, "Frozen NumPy runtime unavailable")
class GenerationTests(unittest.TestCase):
    def draw(self, vectors, *, tokenizer=None, selected_cell=None, check=lambda: None):
        backend = ScriptedBackend(vectors)
        payload = engine.generate(selected_cell or cell(), [2, 3], tokenizer or Tokenizer(),
                                  backend, policy(), check=check)
        return payload, backend

    def test_strict_cdf_boundary_and_zero_weight_tail(self):
        equal = log_softmax([0, 0])
        self.assertEqual(engine._inverse_cdf(equal, 0.0), 0)
        self.assertEqual(engine._inverse_cdf(equal, 0.5), 1)
        self.assertEqual(engine._inverse_cdf(equal, float(np.nextafter(1.0, 0.0))), 1)
        tail = log_softmax([0, 0, -1000, -1000])
        self.assertEqual(engine._inverse_cdf(tail, 0.5), 1)
        self.assertEqual(engine._inverse_cdf(tail, float(np.nextafter(1.0, 0.0))), 1)

    def test_endpoint_roundoff_uses_last_positive_weight_not_zero_tail(self):
        # Isolate the otherwise rare floating multiplication endpoint. The real
        # FP64 CDF and selection still run; only its roundoff-sized weights vary.
        tiny = np.nextafter(np.float64(0), np.float64(1))
        with patch.object(engine, "_weights", return_value=np.array([tiny, tiny, 0.0])):
            self.assertEqual(engine._inverse_cdf(np.zeros(3, dtype=np.float32), float(np.nextafter(1.0, 0.0))), 1)

    def test_immediate_eos_is_empty_but_first_piece_and_evidence_remain(self):
        payload, backend = self.draw([certain(4)])
        self.assertEqual(payload["token_ids"], [4])
        self.assertEqual(payload["text"], "")
        self.assertEqual(payload["finish_reason"], "eos")
        self.assertEqual(payload["first_token"], {"id": 4, "piece": "<eot>",
                         "piece_utf8_b64": base64.b64encode(b"<eot>").decode("ascii"), "text": "<eot>"})
        self.assertEqual(payload["first_logprob"], {"A": -1000.0, "B": -1000.0})
        self.assertEqual(backend.states[0].advanced, [])
        self.assertEqual(backend.states[0].closed, 1)

    def test_eos_at_128_precedes_cap_and_nonstop_at_128_is_length(self):
        payload, backend = self.draw([certain(0)] * 127 + [certain(4)])
        self.assertEqual(payload["token_ids"], [0] * 127 + [4])
        self.assertEqual((payload["finish_reason"], payload["text"]), ("eos", "A" * 127))
        self.assertEqual(len(backend.states[0].advanced), 127)
        payload, backend = self.draw([certain(0)])
        self.assertEqual((len(payload["token_ids"]), payload["finish_reason"]), (128, "length"))
        self.assertEqual(payload["text"], "A" * 128)
        self.assertEqual(len(backend.states[0].advanced), 127)
        self.assertEqual(backend.states[0].reads, 128)

    def test_nonletter_can_precede_valid_letter_without_whitespace_repair(self):
        tokenizer = Tokenizer()
        payload, _ = self.draw([certain(3), certain(0), certain(4)], tokenizer=tokenizer)
        self.assertEqual(payload["token_ids"], [3, 0, 4])
        self.assertEqual(payload["text"], " \tA")
        self.assertEqual(payload["first_token"]["text"], " \t")
        self.assertEqual(base64.b64decode(payload["first_token"]["piece_utf8_b64"]).decode("utf-8"), "Ġ\t")
        parsed = parser.parse_completion(payload["text"], finish_reason=payload["finish_reason"],
                                         label_layout="AB", order="cur_first")
        self.assertEqual((parsed["outcome"], parsed["strict"]), ("KEEP", True))

    def test_nonterminal_special_is_retained_not_hidden(self):
        payload, _ = self.draw([certain(5), certain(3), certain(4)])
        self.assertEqual(payload["text"], "<other> \t")
        self.assertEqual(payload["first_token"]["piece"], "<other>")

    def test_padded_first_or_later_id_has_no_fabricated_native_piece(self):
        for vectors, index in (([certain(6)], 0), ([certain(0), certain(6)], 1)):
            backend = ScriptedBackend(vectors)
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, f"ID 6 at generated index {index}"):
                engine.generate(cell(), [2, 3], Tokenizer(), backend, policy(), check=lambda: None)
            self.assertEqual(len(backend.states), 1)
            self.assertEqual(backend.states[0].closed, 1)
            self.assertEqual(len(backend.states[0].advanced), index)

    def test_raw_first_evidence_uses_same_forward_even_when_buffer_is_mutated(self):
        first = log_softmax([-2, -3, -10, 12, -8, -10, -10])
        payload, backend = self.draw([first, certain(0), certain(4)])
        self.assertEqual(payload["token_ids"], [3, 0, 4])
        self.assertEqual(payload["first_logprob"], {"A": float(first[0]), "B": float(first[1])})
        self.assertLess(sum(np.exp(value) for value in payload["first_logprob"].values()), 1e-5)
        self.assertFalse(np.array_equal(backend.states[0].buffer, first))
        self.assertEqual(backend.states[0].reads, 3)

    def test_cells_have_independent_pcg64_streams_and_one_uniform_per_token(self):
        distribution = log_softmax([0, 0, -1000, -1000, -1000, -1000, -1000])
        first, _ = self.draw([distribution], selected_cell=cell("one"))
        other, _ = self.draw([distribution], selected_cell=cell("two"))
        repeated, _ = self.draw([distribution], selected_cell=cell("one"))
        self.assertEqual(first, repeated)
        self.assertNotEqual(first["token_ids"], other["token_ids"])
        rng = np.random.Generator(np.random.PCG64(cell("one")["seed"]))
        expected = [int(rng.random() >= 0.5) for _ in range(128)]
        self.assertEqual(first["token_ids"], expected)

    def test_deadline_check_interrupts_cached_generation_without_retry(self):
        backend = ScriptedBackend([certain(0)])
        calls = 0
        def check():
            nonlocal calls
            calls += 1
            if calls == 9:
                raise TimeoutError("synthetic deadline")
        with self.assertRaisesRegex(TimeoutError, "synthetic deadline"):
            engine.generate(cell(), [2, 3], Tokenizer(), backend, policy(), check=check)
        self.assertEqual(len(backend.states), 1)
        self.assertEqual(backend.states[0].closed, 1)
        self.assertLess(len(backend.states[0].advanced), 128)

    def test_invalid_full_vocabulary_numerics_fail_without_retry(self):
        invalid = (
            np.zeros(7, dtype=np.float64),
            np.zeros(6, dtype=np.float32),
            np.full(7, np.nan, dtype=np.float32),
            np.full(7, np.inf, dtype=np.float32),
            np.zeros(7, dtype=np.float32),
            np.full(7, -1000, dtype=np.float32),
        )
        for values in invalid:
            backend = ScriptedBackend([values])
            with self.subTest(values=repr(values)), self.assertRaises(ValueError):
                engine.generate(cell(), [2, 3], Tokenizer(), backend, policy(), check=lambda: None)
            self.assertEqual(len(backend.states), 1)
            self.assertEqual(backend.states[0].closed, 1)
            self.assertEqual(backend.states[0].advanced, [])
        for uniform in (-0.1, 1.0, float("nan")):
            with self.subTest(uniform=uniform), self.assertRaises(ValueError):
                engine._inverse_cdf(log_softmax([0, 0]), uniform)

    def test_wrong_seed_labels_or_capacity_reject_before_any_forward(self):
        for mutation in ("seed", "labels", "capacity"):
            selected, pinned, backend = cell(), policy(), ScriptedBackend([certain(0)])
            if mutation == "seed":
                selected["seed"] ^= 1
            elif mutation == "labels":
                selected["letter_token_ids"] = {"A": 1, "B": 0}
            else:
                pinned["max_position_embeddings"] = 129
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                engine.generate(selected, [2, 3], Tokenizer(), backend, pinned, check=lambda: None)
            self.assertEqual(backend.states, [])


@unittest.skipUnless(np.__version__ == engine.SAMPLER_NUMPY_VERSION, "Frozen NumPy runtime unavailable")
class CalibrationTests(unittest.TestCase):
    def receipt(self):
        tokenizer, backend = Tokenizer(), CalibrationBackend()
        result = engine.calibrate("qwen", tokenizer, backend, policy(), 33, check=lambda: None)
        return result, tokenizer, backend

    def test_short_and_max_length_benchmark_really_performs_127_cached_updates(self):
        receipt, tokenizer, backend = self.receipt()
        self.assertIsNone(engine.validate_calibration("qwen", policy(), 33, receipt))
        self.assertEqual(tokenizer.encodings, [engine.CALIBRATION_TEXT])
        self.assertEqual([state.initial_tokens for state in backend.states], [16, 16, 143, 33, 33, 160])
        for index in (0, 3):
            self.assertEqual(backend.states[index].updates, [2] * 127)
            self.assertTrue(set(backend.states[index].tokens) <= {2, 3})
        for state in backend.states:
            self.assertEqual(state.closed, 1)
        for name, length in (("short", 16), ("long", 33)):
            case = receipt["cases"][name]
            self.assertEqual(case["capacity"]["total_positions"], length + 128)
            self.assertGreater(case["capacity"]["prefill_tokens_per_second"], 0)
            self.assertGreater(case["capacity"]["incremental_tokens_per_second"], 0)
            self.assertEqual(case["unforced"]["token_ids"], [4])
            self.assertEqual(case["unforced"]["text"], "")
            self.assertEqual(case["unforced"]["finish_reason"], "eos")
            self.assertNotEqual(case["unforced"]["seed"], cell()["seed"])
            self.assertEqual(case["first_forward_undefined_tail_mass"], 0.0)
        self.assertNotEqual(receipt["cases"]["short"]["unforced"]["seed"], receipt["cases"]["long"]["unforced"]["seed"])
        json.dumps(receipt, allow_nan=False)

    def test_bad_native_first_cached_parity_or_long_numerics_fail_closed(self):
        for options in ({"broken_cache": True}, {"nondeterministic": True}, {"nonfinite_long": True}):
            backend = CalibrationBackend(**options)
            with self.subTest(options=options), self.assertRaises(ValueError):
                engine.calibrate("qwen", Tokenizer(), backend, policy(), 33, check=lambda: None)
            self.assertTrue(all(state.closed == 1 for state in backend.states))

    def test_failed_parity_retains_named_metrics_tolerances_and_completed_capacity(self):
        for options, case, comparison, forwards in (
            ({"nondeterministic": True}, "short", "independent_first", 2),
            ({"broken_cache": True}, "short", "cached_full_prefix", 3),
            ({"broken_cache_long": True}, "long", "cached_full_prefix", 6),
        ):
            backend = CalibrationBackend(**options)
            with self.subTest(case=case, comparison=comparison), self.assertRaises(ValueError) as caught:
                engine.calibrate("qwen", Tokenizer(), backend, policy(), 33, check=lambda: None)
            evidence = json.loads(str(caught.exception).split(": ", 1)[1])
            self.assertEqual((evidence["evaluator"], evidence["case"], evidence["comparison"]),
                             ("qwen", case, comparison))
            self.assertEqual(evidence["tolerances"], engine._TOLERANCES[comparison])
            self.assertGreater(evidence["observed_metrics"]["max_scaled_logprob_error"], 1)
            self.assertGreater(evidence["observed_metrics"]["total_variation"],
                               evidence["tolerances"]["total_variation"])
            self.assertEqual(set(evidence["completed_capacity"]), {"short", "long"} if case == "long" else {"short"})
            for capacity in evidence["completed_capacity"].values():
                self.assertEqual(capacity["incremental_updates"], 127)
                self.assertGreater(capacity["wall_seconds"], 0)
                self.assertEqual(capacity["memory_after"]["peak_allocated_bytes"], 24)
                self.assertEqual(capacity["memory_after"]["peak_reserved_bytes"], 48)
            self.assertEqual(len(backend.states), forwards)
            self.assertTrue(all(state.closed == 1 for state in backend.states))

    def test_undefined_tail_mass_is_measured_without_masking_or_success_gate(self):
        uniforms = [np.random.Generator(np.random.PCG64(engine._calibration_seed("qwen", name))).random()
                    for name in ("short", "long")]
        mass = min(0.01, (1 - max(uniforms)) / 16)
        logits = np.full(7, -1000, dtype=np.float32)
        logits[4], logits[6] = np.log1p(-mass), np.log(mass)
        values = log_softmax(logits)
        with patch.object(CalibrationState, "logprobs", return_value=values):
            receipt, _, _ = self.receipt()
        expected = float(np.exp(np.float64(values[6])))
        self.assertGreater(expected, 0)
        self.assertEqual(receipt["undefined_tail_start_id"], 6)
        for case in receipt["cases"].values():
            self.assertAlmostEqual(case["first_forward_undefined_tail_mass"], expected, delta=expected * 1e-14)
        self.assertIsNone(engine.validate_calibration("qwen", policy(), 33, receipt))

    def test_calibration_receipt_corruption_is_rejected_for_both_lengths(self):
        original, _, _ = self.receipt()
        mutations = (
            lambda r, c: c["capacity"].__setitem__("incremental_updates", 126),
            lambda r, c: c["capacity"].__setitem__("total_positions", 128),
            lambda r, c: c.__setitem__("prompt_ids_sha256", "0" * 64),
            lambda r, c: c.__setitem__("first_forward_undefined_tail_mass", float("nan")),
            lambda r, c: c.__setitem__("first_forward_undefined_tail_mass", -0.1),
            lambda r, c: c.__setitem__("first_forward_undefined_tail_mass", 1.1),
            lambda r, c: r.__setitem__("undefined_tail_start_id", 5),
            lambda r, c: c["capacity"].__setitem__("prefill_tokens_per_second", 1.0),
            lambda r, c: c["capacity"].__setitem__("incremental_seconds", float("nan")),
            lambda r, c: c["capacity"]["memory_after"].__setitem__("allocated_bytes", 1000),
            lambda r, c: c["parity"]["cached_full_prefix"].__setitem__("max_scaled_logprob_error", 1.01),
            lambda r, c: c["parity"]["independent_first"].__setitem__("total_variation", 0.1),
            lambda r, c: c["unforced"].__setitem__("seed", cell()["seed"]),
            lambda r, c: c["unforced"]["first_token"].__setitem__("piece_utf8_b64", ""),
            lambda r, c: c["unforced"].__setitem__("finish_reason", "length"),
            lambda r, c: c["unforced"]["first_logprob"].__setitem__("A", float("inf")),
            lambda r, c: c["cached_recompute"].__setitem__("prompt_tokens", 16),
            lambda r, c: r["synthetic_source"]["cycle_token_ids"].__setitem__(0, 0),
            lambda r, c: r["tolerances"]["cached_full_prefix"].__setitem__("atol", 100.0),
            lambda r, c: r.__setitem__("wall_seconds", 0.0),
        )
        for name in ("short", "long"):
            for number, mutate in enumerate(mutations):
                corrupted = copy.deepcopy(original)
                mutate(corrupted, corrupted["cases"][name])
                with self.subTest(case=name, mutation=number), self.assertRaises(ValueError):
                    engine.validate_calibration("qwen", policy(), 33, corrupted)

    def test_returned_receipt_cannot_mutate_pinned_tolerances_or_policy(self):
        pinned = policy()
        receipt = engine.calibrate("qwen", Tokenizer(), CalibrationBackend(), pinned, 33, check=lambda: None)
        receipt["tolerances"]["cached_full_prefix"]["atol"] = 100.0
        receipt["synthetic_source"]["cycle_token_ids"][0] = 0
        receipt["stop_ids"].append(5)
        receipt["label_ids"]["A"] = 2
        self.assertEqual(pinned, policy())
        self.assertEqual(engine._TOLERANCES["cached_full_prefix"]["atol"], 0.125)
        with self.assertRaises(ValueError):
            engine.validate_calibration("qwen", pinned, 33, receipt)

    def test_calibration_source_or_capacity_cannot_be_substituted(self):
        for mutation in ("source", "capacity", "special"):
            pinned, tokenizer, backend = policy(), Tokenizer(), CalibrationBackend()
            if mutation == "source":
                pinned["calibration_token_ids"] = [3, 2]
            elif mutation == "capacity":
                pinned["max_position_embeddings"] = 160
            else:
                tokenizer.all_special_ids = [2, 4, 5]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                engine.calibrate("qwen", tokenizer, backend, pinned, 33, check=lambda: None)
            self.assertEqual(backend.states, [])


class RuntimeVersionTests(unittest.TestCase):
    def test_wrong_numpy_fails_before_any_model_work(self):
        backend = CalibrationBackend()
        with patch.object(np, "__version__", "unapproved"):
            with self.assertRaisesRegex(ValueError, "NumPy 2.5.4"):
                engine.generate(cell(), [2, 3], Tokenizer(), backend, policy(), check=lambda: None)
            with self.assertRaisesRegex(ValueError, "NumPy 2.5.4"):
                engine.calibrate("qwen", Tokenizer(), backend, policy(), 33, check=lambda: None)
        self.assertEqual(backend.states, [])


if __name__ == "__main__":
    unittest.main()
