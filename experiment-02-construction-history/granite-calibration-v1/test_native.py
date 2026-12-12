"""Offline tests only: public tokenizer and synthetic CPU tensors, never model weights."""
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import struct
import tempfile
import time
import unittest
from unittest.mock import patch

STAGE = Path(__file__).parent


def load(name):
    spec = importlib.util.spec_from_file_location("granite_test_" + name, STAGE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


native = load("native")
fetch = load("fetch_weights")


class NativeTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = native.tokenizer(STAGE)

    def test_explicit_system_is_byte_identical_to_ibm_default_at_fixed_date(self):
        messages = [{"role": "user", "content": "Choose A or B."}]
        expected = self.tok.apply_chat_template(
            messages, tokenize=False, thinking=False, controls=[], add_generation_prompt=True,
            strftime_now=lambda _: "October 22, 2026")
        self.assertEqual(native.render(self.tok, messages), expected)
        self.assertTrue(expected.endswith("<|start_of_role|>assistant<|end_of_role|>"))
        self.assertNotIn("<think>", expected)

    def test_genuine_history_roundtrips_without_assistant_prefill(self):
        messages = [{"role": "user", "content": "Earlier question\n"},
                    {"role": "assistant", "content": "Earlier answer\n"},
                    {"role": "user", "content": "Now choose A or B."}]
        rendered = native.render(self.tok, messages)
        ids = native.encode(self.tok, messages)
        native.validate_prompt(self.tok, rendered, ids)
        self.assertEqual(self.tok.decode(ids, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False), rendered)
        with self.assertRaises(ValueError):
            native.validate_prompt(self.tok, rendered + "A", ids)
        with self.assertRaises(ValueError):
            native.validate_prompt(self.tok, rendered.replace("October 22", "October 23"), ids)
        with self.assertRaises(ValueError):
            native.validate_prompt(self.tok, rendered, ids[:-1])

    def test_no_foreign_system_or_completed_assistant_turn(self):
        for messages in ([{"role": "system", "content": "other"}, {"role": "user", "content": "q"}],
                         [{"role": "assistant", "content": "prefill"}]):
            with self.assertRaises(ValueError):
                native.render(self.tok, messages)

    def test_exact_plain_and_space_label_ids_and_eos(self):
        lock, files = native.metadata(STAGE)
        self.assertEqual(native._labels(self.tok), {"A": {"plain": [51], "space": [399]},
                                                    "B": {"plain": [52], "space": [551]}})
        self.assertEqual(native._stops(files, self.tok), [0])
        self.assertEqual(lock["repo"], native.REPO)
        self.assertEqual(len(self.tok), 49159)


class AuthenticationTests(unittest.TestCase):
    def test_small_shard_digest_and_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "shard"
            path.write_bytes(b"synthetic BF16 bytes")
            expected = {"size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            held = native._HeldShard(path, expected, lambda: None)
            try:
                path.write_bytes(b"changed checkpoint!!")
                with self.assertRaises(ValueError):
                    held.assert_unchanged()
            finally:
                held.close()
            with self.assertRaises(ValueError):
                native._HeldShard(path, expected, lambda: None)

    def test_symlink_and_abort_rejected_before_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "real"
            path.write_bytes(b"abc")
            link = Path(temporary) / "link"
            link.symlink_to(path)
            expected = {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
            with self.assertRaises(OSError):
                native._HeldShard(link, expected, lambda: None)
            def abort():
                raise PermissionError("revoked")
            with self.assertRaises(PermissionError):
                native._HeldShard(path, expected, abort)

    def test_bf16_header_geometry_and_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "safetensors"
            header = json.dumps({"model.weight": {"dtype": "BF16", "shape": [2],
                                                  "data_offsets": [0, 4]}}).encode()
            raw = struct.pack("<Q", len(header)) + header + b"\0" * 4
            path.write_bytes(raw)
            held = native._HeldShard(path, {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}, lambda: None)
            index = {"weight_map": {"model.weight": "s"}, "metadata": {"total_size": 4}}
            try:
                inventory = native._inventory({"s": held}, index)
                self.assertEqual(inventory["model.weight"]["shape"], [2])
                with self.assertRaises(ValueError):
                    native._inventory({"s": held}, {**index, "metadata": {"total_size": 8}})
            finally:
                held.close()

    def test_unpinned_stage_never_opens_network(self):
        with patch.object(fetch.urllib.request, "build_opener", side_effect=AssertionError("network")):
            with self.assertRaises(ValueError):
                fetch.stage_weights(STAGE, "/unused", approval_path="/unused",
                                    expect_stage_sha256="not-a-pin", expect_approval_sha256="0" * 64)

    def test_existing_output_refused_before_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(fetch, "_authority", return_value=(
                    native, {"check": lambda: None, "max_seconds": 30,
                             "deadline_epoch": time.time() + 30})):
                with patch.object(fetch.urllib.request, "build_opener", side_effect=AssertionError("network")):
                    with self.assertRaises(FileExistsError):
                        fetch.stage_weights(STAGE, temporary, approval_path="/unused",
                                            expect_stage_sha256="0" * 64, expect_approval_sha256="0" * 64)

    def test_bad_public_digest_cannot_publish_shard(self):
        class Response(io.BytesIO):
            headers = {"Content-Length": "3"}
        class Opener:
            def open(self, *args, **kwargs):
                return Response(b"bad")
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "partial"
            with self.assertRaises(ValueError):
                fetch._transfer(Opener(), "https://huggingface.co/public", destination,
                                {"size": 3, "sha256": hashlib.sha256(b"yes").hexdigest()},
                                float("inf"), lambda: None)
            self.assertEqual(destination.read_bytes(), b"bad")

    def test_revoked_transfer_stops_before_network_or_output(self):
        def revoked():
            raise RuntimeError("stop")
        class Opener:
            def open(self, *args, **kwargs):
                raise AssertionError("network")
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "partial"
            with self.assertRaises(RuntimeError):
                fetch._transfer(Opener(), "https://huggingface.co/public", destination,
                                {"size": 3, "sha256": "0" * 64}, float("inf"), revoked)
            self.assertFalse(destination.exists())

    def test_provisioning_claims_survive_failure_and_refuse_any_design_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "claims"
            authority = {"check": lambda: None,
                         "approval": {"approval_id": "approval-one", "paths": {"ledger": str(ledger)}}}
            fetch._claim_provision(authority, "a" * 64, "b" * 64, Path(temporary) / "weights")
            initial = {path.name: path.read_bytes() for path in ledger.iterdir()}
            changed = {"check": lambda: None,
                       "approval": {"approval_id": "approval-two", "paths": {"ledger": str(ledger)}}}
            with self.assertRaises(FileExistsError):
                fetch._claim_provision(changed, "c" * 64, "d" * 64, Path(temporary) / "other")
            self.assertEqual({path.name: path.read_bytes() for path in ledger.iterdir()}, initial)

    def test_cli_help_works_without_runtime_or_authority(self):
        result = subprocess.run([sys.executable, "-I", "-B", str(STAGE / "fetch_weights.py"), "--help"],
                                capture_output=True, text=True, timeout=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--freeze-sha256", result.stdout)
        self.assertIn("--approval-sha256", result.stdout)

    def test_cli_invalid_pin_fails_before_any_download_or_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "freeze.json").write_text("{}")
            output = root / "weights"
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(STAGE / "fetch_weights.py"),
                 "--stage", str(root), "--freeze-sha256", "0" * 64,
                 "--approval", str(root / "absent-approval.json"), "--approval-sha256", "0" * 64,
                 "--output", str(output)], capture_output=True, text=True, timeout=3)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("Pinned weight acquisition failed (ValueError)", result.stderr)
            self.assertFalse(output.exists())
            self.assertEqual({path.name for path in root.iterdir()}, {"freeze.json"})

    def test_short_authority_timer_interrupts_blocking_read_and_restores_handlers(self):
        authority = {"check": lambda: None, "max_seconds": 0.03,
                     "deadline_epoch": time.time() + 0.03}
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGALRM, signal.SIGTERM)}
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            with fetch._acquisition_deadline(authority, 1740):
                time.sleep(1)
        self.assertLess(time.monotonic() - started, 0.8)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))
        for sig, handler in handlers.items():
            self.assertEqual(signal.getsignal(sig), handler)


class SamplingTests(unittest.TestCase):
    def test_uniform_full_vocabulary_inverse_cdf_and_seed_independence(self):
        import numpy as np
        logs = np.full(49159, -math_log(49159), dtype=np.float32)
        first = np.random.Generator(np.random.PCG64(179))
        expected = np.random.Generator(np.random.PCG64(179))
        actual = [native._inverse_cdf(logs, first) for _ in range(10)]
        self.assertEqual(actual, [int(expected.random() * 49159) for _ in range(10)])
        again = np.random.Generator(np.random.PCG64(179))
        self.assertEqual(actual, [native._inverse_cdf(logs, again) for _ in range(10)])
        self.assertTrue(any(token not in (0, 51, 52, 399, 551) for token in actual))

    def test_eos_at_limit_takes_precedence_and_full_vocab_logprob_not_pooled(self):
        import torch
        class Tok:
            _granite_stage = "stage"
            def __len__(self):
                return 49159
            def decode(self, ids, **kwargs):
                return ",".join(map(str, ids))
        class Backend:
            qualified_max = 10
            stage = "stage"
            identity = {"labels": {"A": {"plain": [51], "space": [399]},
                                   "B": {"plain": [52], "space": [551]}},
                        "sampling": {"stop_ids": [0]}}
            def forward(self, ids, cache, check):
                logits = torch.zeros(49159, dtype=torch.float32)
                logits[51], logits[52], logits[399], logits[551] = 1, 2, 8, 9
                return logits, object()
            @contextmanager
            def operations(self, check):
                check()
                yield
            def guard(self, check):
                check()
        samples = iter([100] * 127 + [0])
        with patch.object(native, "_inverse_cdf", side_effect=lambda *_: next(samples)):
            result = native.draw(Backend(), Tok(), [10, 20], 123, lambda: None)
        self.assertEqual(result["finish_reason"], "eos")
        self.assertEqual(result["token_ids"], [100] * 127 + [0])
        logits, _ = Backend().forward([], None, lambda: None)
        logs = torch.log_softmax(logits, dim=-1)
        self.assertEqual(result["first_logprob"], {"A": logs[51].item(), "B": logs[52].item()})
        self.assertEqual(result["text"], ",".join(map(str, result["token_ids"])))

    def test_unqualified_session_cannot_sample(self):
        class Backend:
            qualified_max = None
        with self.assertRaises(ValueError):
            native.draw(Backend(), [0] * 49159, [1], 0, lambda: None)


def math_log(value):
    import math
    return math.log(value)


if __name__ == "__main__":
    unittest.main()
