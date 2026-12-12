"""Tiny CPU-only calibration control-flow/portable-replay tests; no model tensors."""
from contextlib import contextmanager
import copy
import hashlib
import math
from pathlib import Path
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def source_module(name, path):
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


STAGE = Path(__file__).resolve().parent
checkpoint = source_module("calibration_checkpoint_test", STAGE / "checkpoint.py")
backend = source_module("calibration_backend_test", STAGE / "backend.py")
TOTAL = 80 * 2**30
UUID = "GPU-00000000-1111-2222-3333-444444444444"


class ThermalFixture:
    def __init__(self):
        self.samples = []

    def sample(self):
        value = {"monotonic_ns": time.monotonic_ns(), "uuid": UUID, "name": "NVIDIA A100 80GB PCIe",
                 "driver": "570.195.03", "memory_mib": 81920, "temperature_c": 40.0, "power_w": 50.0}
        self.samples.append(value)
        return copy.deepcopy(value)

    def __enter__(self):
        self.sample()
        return self

    def __exit__(self, *args):
        self.sample()


class WeightsFixture:
    @contextmanager
    def verified_snapshot(self, manifest, policy):
        receipt = {"fixture": "authenticated-tiny-CPU-only", "complete": False}
        yield Path("/unused"), {}, receipt
        receipt["complete"] = True

    def validate_receipt(self, receipt, manifest, policy):
        if receipt != {"fixture": "authenticated-tiny-CPU-only", "complete": True}:
            raise ValueError("Invalid synthetic weight evidence")


class ScorerFixture:
    def __init__(self, identity, fail_at=None, wrong_gate=None, drift_at=None, invalid_raw=None, change_identity=None):
        self.identity = copy.deepcopy(identity)
        self.calls = []
        self.closed = False
        self.fail_at, self.wrong_gate, self.drift_at = fail_at, wrong_gate, drift_at
        self.invalid_raw, self.change_identity = invalid_raw, change_identity

    def score(self, ids, letter_ids, *, oracle):
        index = len(self.calls)
        self.calls.append((list(ids), dict(letter_ids), oracle))
        if index == self.fail_at:
            raise RuntimeError("Synthetic forward failure")
        correct = ("B", "A", "A", "B", "A", "B", "A", "B")[index]
        raw = {letter: math.log(0.95 if letter == correct else 0.01) for letter in "AB"}
        if index == self.wrong_gate:
            raw = {"A": math.log(0.4), "B": math.log(0.4)}
        if index == self.drift_at:
            raw["A"] += 2e-5
        if index == self.invalid_raw:
            raw = {"A": 0.0, "B": 0.0}
        if index == self.change_identity:
            self.identity["attention"]["math_fallback"] = True
        parity = {"passed": True, "same_backbone": True, "max_abs_logit_error": 0.0,
                  "max_abs_logprob_error": 0.0, "atol": 1e-5, "raw_logprob": dict(raw)} if oracle else None
        metric = {"schema": backend.METRICS_SCHEMA, "n_tokens": len(ids), "model_evaluations": 1,
                  "wall_seconds": 1e-9, "peak_allocated_bytes": 1024, "peak_reserved_bytes": 2048,
                  "memory_total_bytes": TOTAL,
                  "telemetry": {"free_bytes": TOTAL - 2048, "total_bytes": TOTAL,
                                "allocated_bytes": 1024, "reserved_bytes": 2048}, "oracle": parity}
        return raw, metric

    def close(self):
        self.closed = True


def make_fixture(directory, **scorer_options):
    root = Path(directory)
    stage = root / checkpoint.RUN_ID
    stage.mkdir()
    for name in ("plan.json", "runtime-policy.json", "weight-manifest.json"):
        (stage / name).write_text("{}\n", encoding="utf-8")
    policy = {"model": {"hf_id": checkpoint.MODEL, "revision": checkpoint.REVISION},
              "runtime": {"python": "synthetic", "versions": {}, "sources_sha256": {}},
              "selected_route": {"model_class": "synthetic-model", "backbone_class": "synthetic-backbone"},
              "checkpoint": {"text_tensor_count": 1, "excluded_vision_projector_tensor_count": 0,
                             "shards": {"synthetic.safetensors": {}}}}
    identity = {"schema": backend.IDENTITY_SCHEMA, "model_id": checkpoint.MODEL, "revision": checkpoint.REVISION,
                "runtime": {**policy["runtime"], "cuda_runtime": "12.8"},
                "device": {"name": "NVIDIA A100 80GB PCIe", "uuid": UUID, "total_memory_bytes": TOTAL,
                           "capability": [8, 0], "visible_devices": 1},
                "precision": copy.deepcopy(backend.PRECISION), "attention": copy.deepcopy(backend.ATTENTION),
                "loading": {"route": backend.LOAD_ROUTE, "conversion": backend.CONVERSION,
                            "model_class": "synthetic-model", "backbone_class": "synthetic-backbone",
                            "text_tensors": 1, "excluded_tensors": 0, "shards": ["synthetic.safetensors"],
                            "header_verified": True, "all_parameters_loaded": True, "no_meta_tensors": True,
                            "rotary_native_fp32": True, "wall_seconds": 1e-9, "peak_allocated_bytes": 1024,
                            "peak_reserved_bytes": 2048}}
    cases = []
    for index in range(8):
        cases.append({"kind": "synthetic" if index < 4 else "longest" if index < 6 else "repeat",
                      "source_index": index if index < 4 else (index - 4) % 2,
                      "row": {"text": "tiny synthetic input", "n_tokens": 4,
                              "order": "cur_first" if index % 2 == 0 else "alt_first",
                              "label_layout": "AB" if index < 2 else "BA"}})
    scorer = ScorerFixture(identity, **scorer_options)
    backend_fixture = SimpleNamespace(load_backend=lambda *args: scorer,
                                      validate_identity=backend.validate_identity, validate_metrics=backend.validate_metrics)
    inputs = SimpleNamespace(root=root, stage=stage, pin="a" * 64, policy=policy, manifest={},
                             plan={"cases": cases}, token_ids=[[1, 2, 3, 4] for _ in range(8)],
                             weights=WeightsFixture(), backend=backend_fixture)
    authorization = {"run_id": checkpoint.RUN_ID, "stage_sha256": inputs.pin, "approval_sha256": "b" * 64,
                     "operation_token": "c" * 32,
                     "watchdog_identity": {"pid": 11, "ppid": 10, "pgid": 11, "start_ticks": 123},
                     "supervisor_identity": {"pid": 12, "ppid": 11, "pgid": 12, "start_ticks": 124}}
    output = root / "calibration"
    output.mkdir()
    return inputs, scorer, authorization, output


def plan_fixture():
    cases = []
    for index in range(8):
        order = "cur_first" if index % 2 == 0 else "alt_first"
        layout = "AB" if index < 2 else "BA"
        alternative_position = 1 if order == "cur_first" else 0
        switch, keep = layout[alternative_position], layout[1 - alternative_position]
        row = {"order": order, "label_layout": layout, "prompt_sha256": checkpoint.PROMPT_PINS[index if index < 6 else index - 2],
               "n_tokens": 685 if index < 4 else 14330, "letter_token_ids": dict(checkpoint.LETTER_IDS),
               "model": checkpoint.MODEL, "revision": checkpoint.REVISION, "status": "ready_offline",
               "switch_letter": switch, "alternative_letter": switch, "keep_letter": keep, "current_letter": keep,
               "letters": {"incumbent": keep, "alternative": switch},
               "physical_options": [{"position": position + 1, "role": "alternative" if position == alternative_position else "incumbent",
                                     "letter": layout[position], "n_pass": 40 if position == alternative_position else 0}
                                    for position in range(2)],
               "problem_id": "synthetic-add-one" if index < 4 else "3411",
               "b_id": "synthetic-add-one" if index < 4 else "s16", "condition": "synthetic" if index < 4 else "neutral_full",
               "scientific": index >= 4}
        row["sha256"] = row["prompt_sha256"]
        if index < 4:
            row.update(expected_switch_letter=switch, expected_keep_letter=keep, minimum_conditional_switch_probability=0.9)
        else:
            row["frozen_traversal_index"] = 12 if index % 2 == 0 else 14
        cases.append({"kind": "synthetic" if index < 4 else "longest" if index < 6 else "repeat",
                      "source_index": index if index < 4 else (index - 4) % 2, "row": row})
    return {"schema": checkpoint.RUN_ID + "-plan-v1", "parent_sha256": checkpoint.PARENT_SHA256,
            "cases": cases, "requirements": dict(checkpoint.REQUIREMENTS), "scientific_forwards": 0}


class CheckpointTests(unittest.TestCase):
    def test_success_exact_eight_and_portable_raw_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            with patch.object(checkpoint, "_ThermalGuard", ThermalFixture):
                receipt = checkpoint._execute(inputs, output, authorization)
            self.assertTrue(scorer.closed)
            self.assertEqual([call[2] for call in scorer.calls], [True] + [False] * 7)
            self.assertEqual(set(path.name for path in output.iterdir()), checkpoint.EXPORT_FILES)
            self.assertEqual(receipt["scientific_forwards"], 0)
            self.assertEqual(receipt["maximum_repeat_drift"], 0)
            verified = checkpoint._verify_output(inputs, output)
            self.assertEqual(verified["n_diagnostics"], 8)
            self.assertTrue(verified["calibration_complete"])
            self.assertEqual(checkpoint._read(output / "receipt.json"), receipt)

    def test_bad_synthetic_gate_stops_before_next_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory, wrong_gate=1)
            with patch.object(checkpoint, "_ThermalGuard", ThermalFixture), self.assertRaisesRegex(ValueError, "switch gate"):
                checkpoint._execute(inputs, output, authorization)
            self.assertEqual(len(scorer.calls), 2)
            self.assertTrue(scorer.closed)
            attempts = checkpoint._rows(output / "attempts.jsonl")
            self.assertEqual([row["event"] for row in attempts], ["begin", "end", "begin", "end"])
            self.assertEqual(attempts[-1]["status"], "failed")
            self.assertEqual(attempts[1]["observation"]["raw_logprob"], {"A": math.log(0.01), "B": math.log(0.95)})
            self.assertEqual(attempts[-1]["observation"]["raw_logprob"], {"A": math.log(0.4), "B": math.log(0.4)})
            self.assertEqual(attempts[-1]["observation"]["context"]["row"]["order"], "alt_first")
            self.assertGreater(attempts[-1]["observation"]["metrics"]["peak_reserved_bytes"], 0)
            partial = checkpoint._read(output / "diagnostics.json")
            self.assertEqual(partial["status"], "failed")
            self.assertEqual(partial["observations"], [attempts[1]["observation"]])
            self.assertFalse((output / "receipt.json").exists())
            self.assertFalse(checkpoint._read(output / "failure.json")["calibration_complete"])

    def test_exception_identity_raw_mass_and_repeat_abort_without_retry(self):
        for options, count in (({"fail_at": 0}, 1), ({"change_identity": 2}, 3), ({"wrong_gate": 2}, 3),
                               ({"invalid_raw": 3}, 4), ({"drift_at": 6}, 7)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                inputs, scorer, authorization, output = make_fixture(directory, **options)
                with patch.object(checkpoint, "_ThermalGuard", ThermalFixture), self.assertRaises((ValueError, RuntimeError)):
                    checkpoint._execute(inputs, output, authorization)
                self.assertEqual(len(scorer.calls), count)
                self.assertEqual(checkpoint._rows(output / "attempts.jsonl")[-1]["status"], "failed")
                if options.get("fail_at") == 0:
                    self.assertIsNone(checkpoint._rows(output / "attempts.jsonl")[-1]["observation"])
                self.assertFalse((output / "receipt.json").exists())

    def test_journal_io_failure_prevents_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            with patch.object(checkpoint, "_ThermalGuard", ThermalFixture), patch.object(checkpoint, "_append", side_effect=OSError("disk full")), self.assertRaises(OSError):
                checkpoint._execute(inputs, output, authorization)
            self.assertEqual(scorer.calls, [])
            self.assertTrue(scorer.closed)
            self.assertFalse((output / "receipt.json").exists())

    def test_portable_verifier_rejects_tamper_and_extra_file(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            with patch.object(checkpoint, "_ThermalGuard", ThermalFixture):
                checkpoint._execute(inputs, output, authorization)
            (output / "scores.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "allowlist"):
                checkpoint._verify_output(inputs, output)
            (output / "scores.jsonl").unlink()
            report = checkpoint._read(output / "diagnostics.json")
            report["observations"][0]["gate"]["correct_switch_letter"] = "A"
            (output / "diagnostics.json").write_text(checkpoint._json(report) + "\n", encoding="utf-8")
            receipt = checkpoint._read(output / "receipt.json")
            receipt["sha256"]["diagnostics.json"] = checkpoint._sha(output / "diagnostics.json")
            (output / "receipt.json").write_text(checkpoint._json(receipt) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "gate does not replay"):
                checkpoint._verify_output(inputs, output)

    def test_fixed_plan_rejects_mapping_count_identity_and_reorder(self):
        checkpoint._validate_plan(plan_fixture())
        mutations = [lambda p: p["cases"].pop(),
                     lambda p: p["cases"][0]["row"].update(expected_switch_letter="A"),
                     lambda p: p["cases"][0]["row"]["letters"].update(alternative="A"),
                     lambda p: p["cases"][4]["row"].update(problem_id="different"),
                     lambda p: p["cases"].reverse(),
                     lambda p: p["cases"][6]["row"].update(n_tokens=14329)]
        for mutate in mutations:
            plan = plan_fixture()
            mutate(plan)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                checkpoint._validate_plan(plan)

    def test_oracle_requires_actual_raw_letter_parity(self):
        raw = {"A": -4.0, "B": -0.1}
        metric = {"oracle": {"raw_logprob": {"A": -4.1, "B": -0.1}}}
        with self.assertRaisesRegex(ValueError, "oracle"):
            checkpoint._oracle(raw, metric, first=True)
        for invalid in ({"A": float("nan"), "B": -1}, {"A": 0, "B": 0}, {"A": True, "B": -1}):
            with self.subTest(raw=invalid), self.assertRaises(ValueError):
                checkpoint._logprobs(invalid)

    def test_run_without_genuine_supervisor_never_opens_inputs(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(checkpoint, "_bootstrap_payload") as bootstrap:
            with self.assertRaisesRegex(ValueError, "genuine"):
                checkpoint.run(expected_stage_sha256="a" * 64)
            bootstrap.assert_not_called()

    def test_duplicate_or_nonfinite_json_is_rejected(self):
        for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                checkpoint._loads(raw)

    def test_actual_suffix_encoding_rejects_two_token_continuation(self):
        class Tokenizer:
            broken = False
            def __call__(self, text, **kwargs):
                if not text:
                    return {"input_ids": [], "offset_mapping": []}
                return {"input_ids": [120, 4], "offset_mapping": [[0, 1], [1, 8]]}
            def encode(self, text, **kwargs):
                extra = [99] if self.broken else []
                return [120, 4] + extra + [checkpoint.LETTER_IDS[text[-1]]]
        text = "x[/INST]"
        spans = {"eval": [[0, 1]], "generation_cue": [[1, 8]], "history": [], "history_assistant": [], "system": []}
        mapped = {key: [1] if key == "generation_cue" else [] for key in spans}
        digest_text = lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
        row = {"text": text, "prompt_sha256": digest_text(text), "chars": 8, "utf8_bytes": 8, "n_tokens": 2,
               "token_ids_sha256": checkpoint._digest([120, 4]), "offset_mapping_sha256": checkpoint._digest([[0, 1], [1, 8]]),
               "spans": spans, "generation_cue_token_ids": [4], "evaluation_sha256": digest_text("x"),
               "evaluation_suffix_sha256": digest_text(text), "generation_cue_sha256": digest_text("[/INST]"),
               "span_token_indices_sha256": checkpoint._digest(mapped), "span_predictable_tokens": {key: len(value) for key, value in mapped.items()},
               "n_tokens_history": 0, "physical_options": [{"code_span": [0, 1], "code_sha256": digest_text("x")}]}
        tokenizer = Tokenizer()
        self.assertEqual(checkpoint._encode_row(tokenizer, row), [120, 4])
        tokenizer.broken = True
        with self.assertRaisesRegex(ValueError, "one frozen continuation"):
            checkpoint._encode_row(tokenizer, row)

    def test_portable_raw_sanity_repeat_and_journal_replay_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            with patch.object(checkpoint, "_ThermalGuard", ThermalFixture):
                checkpoint._execute(inputs, output, authorization)
            start = checkpoint._read(output / "start.json")
            identities = checkpoint._read(output / "identity.json")
            report = checkpoint._read(output / "diagnostics.json")
            attempts = checkpoint._rows(output / "attempts.jsonl")
            for index, raw, message in ((1, {"A": math.log(0.4), "B": math.log(0.4)}, "switch gate"),
                                        (6, {**report["observations"][6]["raw_logprob"],
                                             "A": report["observations"][6]["raw_logprob"]["A"] + 2e-5}, "repeat drift")):
                altered = copy.deepcopy(report)
                altered["observations"][index]["raw_logprob"] = raw
                with self.subTest(index=index), self.assertRaisesRegex(ValueError, message):
                    checkpoint._validate_records(inputs, start, identities, altered, attempts)
            with self.assertRaisesRegex(ValueError, "eight durable"):
                checkpoint._validate_records(inputs, start, identities, report, attempts[:-1])

    def test_nonfinite_return_never_serializes_nan_or_creates_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            original = scorer.score
            def nonfinite(*args, **kwargs):
                raw, metrics = original(*args, **kwargs)
                raw["A"] = float("nan")
                return raw, metrics
            with patch.object(checkpoint, "_ThermalGuard", ThermalFixture), patch.object(scorer, "score", side_effect=nonfinite), self.assertRaises(ValueError):
                checkpoint._execute(inputs, output, authorization)
            entries = checkpoint._rows(output / "attempts.jsonl")
            self.assertEqual(len(scorer.calls), 1)
            self.assertEqual(entries[-1]["status"], "failed")
            self.assertNotIn("raw_logprob", entries[-1]["observation"])
            self.assertFalse((output / "receipt.json").exists())


if __name__ == "__main__":
    unittest.main()
