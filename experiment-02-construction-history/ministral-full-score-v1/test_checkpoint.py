"""Inert CPU-only worker/replay tests: generated IDs, no tokenizer/model/cache reads."""
from contextlib import contextmanager
import copy
import hashlib
import io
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
CAL = STAGE.parent / "ministral-calibration-v1"
checkpoint = source_module("full_score_checkpoint_test", STAGE / "checkpoint.py")
common = source_module("full_score_common_test", CAL / "checkpoint.py")
backend = source_module("full_score_backend_test", CAL / "backend.py")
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
        receipt = {"fixture": "generated-CPU-only", "complete": False}
        yield Path("/unused"), {}, receipt
        receipt["complete"] = True

    def validate_receipt(self, receipt, manifest, policy):
        if receipt != {"fixture": "generated-CPU-only", "complete": True}:
            raise ValueError("Invalid synthetic weight evidence")


class DataFixture:
    def __init__(self, rows, cases):
        self.rows, self.plan = rows, {"cases": cases}
        self.closed = False

    def science_ids(self, index):
        return [1, 2, index + 10, 4]

    def diagnostic_ids(self, index):
        return list(self.plan["cases"][index]["row"]["fixture_ids"])

    def close(self):
        self.closed = True


class ScorerFixture:
    def __init__(self, identity, fail_at=None, wrong_gate=None, drift_at=None, invalid_raw=None,
                 change_identity=None, bad_oracle=False):
        self.identity = copy.deepcopy(identity)
        self.calls, self.closed = [], False
        self.fail_at, self.wrong_gate, self.drift_at = fail_at, wrong_gate, drift_at
        self.invalid_raw, self.change_identity, self.bad_oracle = invalid_raw, change_identity, bad_oracle

    def score(self, ids, letter_ids, *, oracle):
        index = len(self.calls)
        self.calls.append((list(ids), dict(letter_ids), oracle))
        if index == self.fail_at:
            raise RuntimeError("Synthetic forward failure")
        correct = ("B", "A", "A", "B", "A", "B", "A", "B")[index] if index < 8 else "A"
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
        if oracle and self.bad_oracle:
            parity["raw_logprob"]["A"] -= 0.1
        metrics = {"schema": backend.METRICS_SCHEMA, "n_tokens": len(ids), "model_evaluations": 1,
                   "wall_seconds": 1e-9, "peak_allocated_bytes": 1024, "peak_reserved_bytes": 2048,
                   "memory_total_bytes": TOTAL,
                   "telemetry": {"free_bytes": TOTAL - 2048, "total_bytes": TOTAL,
                                 "allocated_bytes": 1024, "reserved_bytes": 2048}, "oracle": parity}
        return raw, metrics

    def close(self):
        self.closed = True


def row_fixture(pair, traversal, condition, order, layout, ids):
    switch_position = 1 if order == "cur_first" else 0
    switch, keep = layout[switch_position], layout[1 - switch_position]
    text = "generated inert row " + str(traversal)
    prompt_sha = hashlib.sha256(text.encode()).hexdigest()
    return {"problem_id": pair[0], "b_id": pair[1], "condition": condition, "order": order,
            "label_layout": layout, "letters": {"incumbent": keep, "alternative": switch},
            "current_letter": keep, "keep_letter": keep, "alternative_letter": switch, "switch_letter": switch,
            "text": text, "n_tokens": len(ids), "token_ids_sha256": checkpoint._digest(ids),
            "prompt_sha256": prompt_sha, "sha256": prompt_sha, "frozen_traversal_index": traversal,
            "letter_token_ids": dict(checkpoint.LETTER_IDS), "fixture_ids": list(ids),
            "model": checkpoint.MODEL, "revision": checkpoint.REVISION,
            "physical_options": [{"position": i + 1, "letter": layout[i],
                                  "role": "alternative" if i == switch_position else "incumbent"} for i in range(2)]}


def make_fixture(directory, **scorer_options):
    root = Path(directory)
    stage = root / checkpoint.RUN_ID
    stage.mkdir()
    pairs = []
    if checkpoint.N_PAIRS == 126:
        for problem in range(29):
            pairs.extend((str(1000 + problem), "s" + str(b).zfill(2)) for b in range(5 if problem < 10 else 4))
    else:
        pairs = [(str(1000 + i), "s00") for i in range(checkpoint.N_PAIRS)]
    rows = []
    for pair_index, pair in enumerate(pairs):
        for slot in range(8):
            t = slot ^ (pair_index % 8)
            rows.append(row_fixture(pair, len(rows), ("native_full", "neutral_full")[(t >> 2) & 1],
                                    ("cur_first", "alt_first")[(t >> 1) & 1], ("AB", "BA")[t & 1],
                                    [1, 2, len(rows) + 10, 4]))
    cases = []
    for index in range(4):
        row = row_fixture(("synthetic-add-one", "synthetic-add-one"), index, "synthetic",
                          "cur_first" if index % 2 == 0 else "alt_first", "AB" if index < 2 else "BA", [1, 2, 3, 4])
        cases.append({"kind": "synthetic", "source_index": index, "row": row})
    for order in ("cur_first", "alt_first"):
        row = next(row for row in rows if row["order"] == order)
        cases.append({"kind": "longest", "source_index": 0 if order == "cur_first" else 1, "row": copy.deepcopy(row)})
    cases.extend({"kind": "repeat", "source_index": index, "row": copy.deepcopy(cases[index + 4]["row"])} for index in range(2))
    policy = {"model": {"hf_id": checkpoint.MODEL, "revision": checkpoint.REVISION},
              "runtime": {"python": "generated", "versions": {}, "sources_sha256": {}},
              "selected_route": {"model_class": "generated-model", "backbone_class": "generated-backbone"},
              "checkpoint": {"text_tensor_count": 1, "excluded_vision_projector_tensor_count": 0,
                             "shards": {"generated.safetensors": {}}}}
    identity = {"schema": backend.IDENTITY_SCHEMA, "model_id": checkpoint.MODEL, "revision": checkpoint.REVISION,
                "runtime": {**policy["runtime"], "cuda_runtime": "12.8"},
                "device": {"name": "NVIDIA A100 80GB PCIe", "uuid": UUID, "total_memory_bytes": TOTAL,
                           "capability": [8, 0], "visible_devices": 1},
                "precision": copy.deepcopy(backend.PRECISION), "attention": copy.deepcopy(backend.ATTENTION),
                "loading": {"route": backend.LOAD_ROUTE, "conversion": backend.CONVERSION,
                            "model_class": "generated-model", "backbone_class": "generated-backbone",
                            "text_tensors": 1, "excluded_tensors": 0, "shards": ["generated.safetensors"],
                            "header_verified": True, "all_parameters_loaded": True, "no_meta_tensors": True,
                            "rotary_native_fp32": True, "wall_seconds": 1e-9, "peak_allocated_bytes": 1024,
                            "peak_reserved_bytes": 2048}}
    data = DataFixture(rows, cases)
    scorer = ScorerFixture(identity, **scorer_options)
    inputs = SimpleNamespace(root=root, stage=stage, pin="a" * 64, policy=policy, manifest={}, data=data,
                             binding={"stage_sha256": "a" * 64, "protocol_sha256": checkpoint.PARENT_SHA256},
                             evidence={"regime": checkpoint._regime(identity)}, common=common, weights=WeightsFixture(),
                             backend=SimpleNamespace(load_backend=lambda *args: scorer,
                                                     validate_identity=backend.validate_identity,
                                                     validate_metrics=backend.validate_metrics, _same=backend._same))
    authorization = {"run_id": checkpoint.RUN_ID, "stage_sha256": inputs.pin, "approval_sha256": "b" * 64,
                     "operation_token": "c" * 32,
                     "watchdog_identity": {"pid": 11, "ppid": 10, "pgid": 11, "start_ticks": 123},
                     "supervisor_identity": {"pid": 12, "ppid": 11, "pgid": 12, "start_ticks": 124}}
    output = root / "output"
    output.mkdir()
    return inputs, scorer, authorization, output


@contextmanager
def bounded():
    with patch.multiple(checkpoint, N_SCIENCE=16, N_FORWARDS=24, N_PAIRS=2, N_PROBLEMS=2):
        yield


def execute(inputs, output, authorization):
    with patch.object(common, "_ThermalGuard", ThermalFixture):
        return checkpoint._execute(inputs, output, authorization)


def rewrite(path, value):
    path.write_text(checkpoint._json(value) + "\n", encoding="utf-8")


def reseal(output):
    receipt = checkpoint._read(output / "receipt.json")
    receipt["sha256"] = {name: checkpoint._sha(output / name) for name in checkpoint.HASHED_FILES}
    rewrite(output / "receipt.json", receipt)


class CheckpointTests(unittest.TestCase):
    def test_exact_1016_calls_and_1008_fresh_full_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            with patch.object(checkpoint, "_verify_fresh_gates", wraps=checkpoint._verify_fresh_gates) as verify:
                receipt = execute(inputs, output, authorization)
            self.assertEqual(verify.call_count, 1)
            self.assertTrue(scorer.closed)
            self.assertEqual(len(scorer.calls), 1016)
            self.assertEqual([call[2] for call in scorer.calls], [True] + [False] * 1015)
            self.assertEqual(receipt["scientific_forwards"], 1008)
            self.assertEqual((receipt["n_problems"], receipt["n_pairs"]), (29, 126))
            self.assertEqual({path.name for path in output.iterdir()}, checkpoint.EXPORT_FILES)
            science = checkpoint._rows(output / "scores.jsonl")
            self.assertEqual([row["context"]["source_index"] for row in science], list(range(1008)))
            self.assertEqual([row["context"]["row_sha256"] for row in science], [checkpoint._digest(row) for row in inputs.data.rows])
            self.assertEqual([call[0] for call in scorer.calls[8:]], [inputs.data.science_ids(i) for i in range(1008)])
            self.assertEqual(scorer.calls[4][0], scorer.calls[6][0])
            self.assertIn(scorer.calls[4][0], [call[0] for call in scorer.calls[8:]])
            self.assertEqual(len(checkpoint._rows(output / "attempts.jsonl")), 2032)
            report = checkpoint._verify_output(inputs, output)
            self.assertTrue(report["scientific_complete"])
            self.assertEqual(report["scientific_forwards"], 1008)

    def test_all_four_maps_and_both_arms_keep_frozen_mixed_order(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            execute(inputs, output, authorization)
            scores = checkpoint._rows(output / "scores.jsonl")
            identities = [(r["condition"], r["order"], r["label_layout"]) for r in scores]
            self.assertEqual(identities[:8], [(r["condition"], r["order"], r["label_layout"]) for r in inputs.data.rows[:8]])
            self.assertNotEqual(identities[:8], identities[8:])
            for score in scores:
                physical = score["context"]["row"]["physical_options"]
                keep = next(option["letter"] for option in physical if option["role"] == "incumbent")
                self.assertEqual(score["letters"]["incumbent"], keep)
                self.assertEqual(score["logprob_A"], score["raw_logprob"]["A"])
                self.assertEqual(score["logprob_B"], score["raw_logprob"]["B"])
            # Arbitrary study preference is accepted: only the diagnostic fixtures have a preference gate.
            self.assertTrue(checkpoint._verify_output(inputs, output)["scientific_complete"])

    def test_failed_gates_and_first_oracle_stop_before_science_without_retry(self):
        for options, count in (({"wrong_gate": 1}, 2), ({"drift_at": 6}, 7), ({"bad_oracle": True}, 1),
                               ({"invalid_raw": 3}, 4), ({"change_identity": 7}, 8)):
            with self.subTest(options=options), bounded(), tempfile.TemporaryDirectory() as directory:
                inputs, scorer, authorization, output = make_fixture(directory, **options)
                with self.assertRaises(ValueError):
                    execute(inputs, output, authorization)
                self.assertEqual(len(scorer.calls), count)
                self.assertTrue(scorer.closed)
                self.assertEqual((output / "scores.jsonl").read_bytes(), b"")
                self.assertEqual(checkpoint._rows(output / "attempts.jsonl")[-1]["status"], "failed")
                self.assertFalse((output / "receipt.json").exists())
                self.assertFalse(checkpoint._read(output / "failure.json")["scientific_complete"])
                with self.assertRaises(ValueError):
                    checkpoint._verify_output(inputs, output)

    def test_fresh_gate_replay_failure_blocks_first_scientific_call(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            with patch.object(checkpoint, "_verify_fresh_gates", side_effect=ValueError("fresh replay failed")):
                with self.assertRaisesRegex(ValueError, "fresh replay failed"):
                    execute(inputs, output, authorization)
            self.assertEqual(len(scorer.calls), 8)
            self.assertEqual((output / "scores.jsonl").read_bytes(), b"")
            self.assertFalse((output / "receipt.json").exists())

    def test_weight_guard_exit_failure_after_all_rows_never_completes(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            @contextmanager
            def changed_snapshot(*args):
                yield Path("/unused"), {}, {"fixture": "generated-CPU-only", "complete": False}
                raise ValueError("held weight descriptor changed")
            with patch.object(inputs.weights, "verified_snapshot", changed_snapshot):
                with self.assertRaisesRegex(ValueError, "descriptor changed"):
                    execute(inputs, output, authorization)
            self.assertEqual(len(scorer.calls), 24)
            self.assertEqual(len(checkpoint._rows(output / "scores.jsonl")), 16)
            self.assertTrue(scorer.closed)
            self.assertFalse((output / "receipt.json").exists())
            with self.assertRaises(ValueError):
                checkpoint._verify_output(inputs, output)

    def test_failed_science_preserves_raw_prefix_and_cannot_resume(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory, fail_at=11)
            with self.assertRaisesRegex(RuntimeError, "forward failure"):
                execute(inputs, output, authorization)
            self.assertEqual(len(scorer.calls), 12)
            self.assertEqual(len(checkpoint._rows(output / "scores.jsonl")), 3)
            self.assertEqual(checkpoint._rows(output / "attempts.jsonl")[-1]["index"], 11)
            self.assertEqual(checkpoint._read(output / "failure.json")["scientific_forwards"], 3)
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            with self.assertRaisesRegex(FileExistsError, "retried or resumed"):
                execute(inputs, output, authorization)
            self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, before)
            self.assertEqual(len(scorer.calls), 12)

    def test_durable_begin_failure_never_runs_forward(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            with patch.object(checkpoint, "_append", side_effect=OSError("disk full")), self.assertRaises(OSError):
                execute(inputs, output, authorization)
            self.assertEqual(scorer.calls, [])
            self.assertTrue(scorer.closed)
            self.assertFalse((output / "receipt.json").exists())

    def test_nonfinite_raw_return_is_never_serialized_as_nan(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            original = scorer.score
            def nonfinite(*args, **kwargs):
                raw, metric = original(*args, **kwargs)
                raw["A"] = float("nan")
                return raw, metric
            with patch.object(scorer, "score", side_effect=nonfinite), self.assertRaises(ValueError):
                execute(inputs, output, authorization)
            attempts = checkpoint._rows(output / "attempts.jsonl")
            self.assertEqual(len(scorer.calls), 1)
            self.assertNotIn("raw_logprob", attempts[-1]["observation"])
            self.assertFalse((output / "receipt.json").exists())

    def test_raw_maps_rows_sessions_and_prompt_tamper_fail_even_after_rehash(self):
        mutations = [lambda rows: rows[0].update(logprob_A=-99.0),
                     lambda rows: rows[0]["letters"].update(incumbent="B" if rows[0]["letters"]["incumbent"] == "A" else "A"),
                     lambda rows: rows[0]["context"]["row"].update(prompt_sha256="f" * 64),
                     lambda rows: rows[0]["context"]["row"].update(frozen_traversal_index=False),
                     lambda rows: rows[0].update(attempt_id="f" * 32),
                     lambda rows: rows[0].update(run_id="ministral-calibration-v1"),
                     lambda rows: rows[0].update(session_identity_sha256="f" * 64),
                     lambda rows: rows[0].update(approval_sha256="f" * 64),
                     lambda rows: rows[0]["raw_logprob"].update(A=True),
                     lambda rows: rows.reverse(), lambda rows: rows.pop(), lambda rows: rows.append(copy.deepcopy(rows[-1]))]
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            execute(inputs, output, authorization)
            original_scores = checkpoint._rows(output / "scores.jsonl")
            original_receipt = (output / "receipt.json").read_bytes()
            for mutate in mutations:
                rows = copy.deepcopy(original_scores)
                mutate(rows)
                with (output / "scores.jsonl").open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(checkpoint._json(row) + "\n")
                reseal(output)
                with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                    checkpoint._verify_output(inputs, output)
                (output / "receipt.json").write_bytes(original_receipt)

    def test_replay_rejects_raw_gate_forgery_wrong_ledger_and_weight_evidence(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            execute(inputs, output, authorization)
            start, identities, report = (checkpoint._read(output / name) for name in ("start.json", "identity.json", "diagnostics.json"))
            attempts, scores = checkpoint._rows(output / "attempts.jsonl"), checkpoint._rows(output / "scores.jsonl")
            changed = copy.deepcopy(report)
            changed["observations"][1]["raw_logprob"] = {"A": math.log(0.4), "B": math.log(0.4)}
            with self.assertRaisesRegex(ValueError, "switch gate"):
                checkpoint._validate_records(inputs, start, identities, changed, attempts, scores)
            changed = copy.deepcopy(report)
            changed["observations"][6]["raw_logprob"]["A"] += 2e-5
            with self.assertRaisesRegex(ValueError, "repeat drift"):
                checkpoint._validate_records(inputs, start, identities, changed, attempts, scores)
            for journal in (attempts[:-1], attempts + attempts[-2:], attempts[2:] + attempts[:2]):
                with self.subTest(journal_length=len(journal)), self.assertRaises(ValueError):
                    checkpoint._validate_records(inputs, start, identities, report, journal, scores)
            changed = copy.deepcopy(report)
            changed["weights"]["complete"] = False
            with self.assertRaisesRegex(ValueError, "weight evidence"):
                checkpoint._validate_records(inputs, start, identities, changed, attempts, scores)

    def test_thermal_regime_wallclock_and_gate_boundary_are_replayed(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            execute(inputs, output, authorization)
            start, identities, report = (checkpoint._read(output / name) for name in ("start.json", "identity.json", "diagnostics.json"))
            attempts, scores = checkpoint._rows(output / "attempts.jsonl"), checkpoint._rows(output / "scores.jsonl")
            mutations = [lambda r: r["thermal"][0].update(temperature_c=80),
                         lambda r: r["thermal"][1].update(uuid="GPU-9999"),
                         lambda r: r.update(ended_unix_ns=r["ended_unix_ns"] + 6_000_000_000),
                         lambda r: r.update(gates_verified_monotonic_ns=scores[0]["ended_monotonic_ns"]),
                         lambda r: r["observations"][0]["metrics"].update(model_evaluations=2)]
            for mutate in mutations:
                altered = copy.deepcopy(report)
                mutate(altered)
                with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                    checkpoint._validate_records(inputs, start, identities, altered, attempts, scores)
            altered_identity = copy.deepcopy(identities)
            altered_identity["final"]["device"]["uuid"] = "new-session"
            with self.assertRaisesRegex(ValueError, "same-session"):
                checkpoint._validate_records(inputs, start, altered_identity, report, attempts, scores)

    def test_calibration_compares_regime_not_session_measurements(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            identity = copy.deepcopy(scorer.identity)
            identity["device"]["uuid"] = "different-approved-allocation"
            identity["loading"].update(wall_seconds=2.0, peak_allocated_bytes=4096, peak_reserved_bytes=8192)
            checkpoint._identity(inputs, identity)
            inputs.evidence["regime"]["runtime"]["sources_sha256"] = {"changed.py": "0" * 64}
            with self.assertRaisesRegex(ValueError, "verified calibration"):
                checkpoint._identity(inputs, identity)

    def test_extra_partial_files_and_truncated_rows_never_complete(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            execute(inputs, output, authorization)
            for extra in ("scores-table.json", "failure.json"):
                (output / extra).write_text("{}\n")
                with self.assertRaisesRegex(ValueError, "allowlist"):
                    checkpoint._verify_output(inputs, output)
                (output / extra).unlink()
            attempts = (output / "attempts.jsonl").read_bytes()
            (output / "attempts.jsonl").write_bytes(attempts[:-1])
            reseal(output)
            with self.assertRaisesRegex(ValueError, "complete nonempty"):
                checkpoint._verify_output(inputs, output)

    def test_public_cpu_entries_close_bank_and_check_binds_start(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            execute(inputs, output, authorization)
            with patch.object(checkpoint, "_inputs", return_value=inputs):
                report = checkpoint.check(root=inputs.root, pin=inputs.pin)
                self.assertEqual(report["binding"], checkpoint._read(output / "start.json")["binding"])
                self.assertTrue(inputs.data.closed)
                inputs.data.closed = False
                self.assertTrue(checkpoint.verify_complete(expected_stage_sha256=inputs.pin, output_root=output)["scientific_complete"])
                self.assertTrue(inputs.data.closed)

    def test_run_requires_supervisor_before_bootstrap_or_noncanonical_output(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(checkpoint, "_bootstrap_payload") as bootstrap:
            with self.assertRaisesRegex(ValueError, "genuine"):
                checkpoint.run(expected_stage_sha256="a" * 64)
            bootstrap.assert_not_called()
            with self.assertRaisesRegex(ValueError, "canonical"):
                checkpoint.run(expected_stage_sha256="a" * 64, output_root="relative-output")
            bootstrap.assert_not_called()

    def test_run_stdout_is_exact_canonical_receipt_bytes(self):
        with bounded(), tempfile.TemporaryDirectory() as directory:
            inputs, scorer, authorization, output = make_fixture(directory)
            receipt = execute(inputs, output, authorization)
            stream = io.StringIO()
            with patch.object(checkpoint, "run", return_value=receipt), patch("sys.stdout", stream):
                checkpoint.main(["--run", "--expect-stage-sha256", inputs.pin])
            self.assertEqual(stream.getvalue().encode("utf-8"), (output / "receipt.json").read_bytes())

    def test_bootstrap_rejects_unpinned_release_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / checkpoint.RUN_ID
            stage.mkdir()
            source = (STAGE / "checkpoint.py").read_bytes()
            (stage / "checkpoint.py").write_bytes(source)
            tampered_release = b"raise AssertionError('must not execute')\n"
            pinned_release = b"#" + b"x" * (len(tampered_release) - 2) + b"\n"
            (stage / "release.py").write_bytes(pinned_release)
            records = {checkpoint.RUN_ID + "/checkpoint.py": {"size": len(source), "sha256": hashlib.sha256(source).hexdigest(), "mode": 0o644},
                       checkpoint.RUN_ID + "/release.py": {"size": len(pinned_release), "sha256": hashlib.sha256(pinned_release).hexdigest(), "mode": 0o644}}
            raw = (checkpoint._json({"schema": checkpoint.RUN_ID + "-freeze-v1", "run_id": checkpoint.RUN_ID, "files": records}) + "\n").encode()
            (stage / "freeze.json").write_bytes(raw)
            for name in ("checkpoint.py", "release.py", "freeze.json"):
                (stage / name).chmod(0o644)
            (stage / "release.py").write_bytes(tampered_release)
            with self.assertRaisesRegex(ValueError, "source differs"):
                checkpoint._bootstrap_payload(root, hashlib.sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, "controller-held"):
                checkpoint._bootstrap_payload(root, "f" * 64)

    def test_duplicate_nonfinite_json_and_invalid_logprobs_fail_closed(self):
        for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                checkpoint._loads(raw)
        for raw in ({"A": True, "B": -1}, {"A": 0.0, "B": 0.0}, {"A": float("nan"), "B": -1}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                common._logprobs(raw)


if __name__ == "__main__":
    unittest.main()
