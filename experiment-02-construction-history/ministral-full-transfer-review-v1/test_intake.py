"""Synthetic integrity edges only; no real returns, estimator, runtime or inference."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

STAGE = Path(__file__).resolve().parent
intake = ModuleType("transfer_review_intake_test")
intake.__file__ = str(STAGE / "intake.py")
exec(compile((STAGE / "intake.py").read_bytes(), intake.__file__, "exec"), intake.__dict__)


def raw(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


class OriginalReturn:
    """An inert original with externally retained pins, not a scientific fixture."""
    def __init__(self, root):
        self.root = root
        self.operation = root / intake.OPERATION
        self.directory = self.operation / "export"
        (self.directory / "science").mkdir(parents=True)
        self.controller = {"status": "verified-complete", "scientific_complete": True,
                           "receipt": {"receipt_sha256": "original-receipt"}}
        self.files = {
            "ops-approval.json": raw({"approved": "synthetic-original"}),
            "science/receipt.json": raw({"scientific_complete": True}),
            "science/identity.json": raw({"model_id": "synthetic-original-model"}),
            # Deliberately not parseable: authentication must finish before row decoding.
            "science/scores.jsonl": b"not-yet-authorized-to-decode\n",
        }
        self.publish()
        approval = self.files["ops-approval.json"]
        (self.operation / "approval.json").write_bytes(approval)
        (self.operation / "controller-verify.json").write_bytes(raw(self.controller))
        archive = self.operation / "public-export.tar"
        metadata = {"sha256": sha(archive.read_bytes()), "archive": archive.name,
                    "scientific_complete": True}
        (self.operation / "archive.json").write_bytes(raw(metadata))
        self.pins = {"archive": metadata["sha256"], "archive_metadata": sha(raw(metadata)),
                     "approval": sha(approval), "controller_verify": sha(raw(self.controller)),
                     "receipt": sha(self.files["science/receipt.json"]),
                     "scores": sha(self.files["science/scores.jsonl"])}

    def publish(self):
        manifest = raw({"files_sha256": {name: sha(value) for name, value in self.files.items()}})
        files = {**self.files, "export-manifest.json": manifest}
        for name, value in files.items():
            (self.directory / name).write_bytes(value)
        with tarfile.open(self.operation / "public-export.tar", "w") as archive:
            directory = tarfile.TarInfo("science")
            directory.type = tarfile.DIRTYPE
            archive.addfile(directory)
            for name, value in sorted(files.items()):
                member = tarfile.TarInfo(name)
                member.size = len(value)
                archive.addfile(member, io.BytesIO(value))


class IntakeIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="intake-test-", dir=STAGE)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.original = OriginalReturn(self.root)
        self.pins = patch.object(intake, "RETURN_PINS", self.original.pins)
        self.pins.start()
        self.addCleanup(self.pins.stop)

    def test_rehashed_alternate_model_return_cannot_replace_original_archive(self):
        self.original.files["science/identity.json"] = raw({"model_id": "foreign-model"})
        self.original.publish()  # All the attacker's returned file hashes are now consistent.
        with self.assertRaisesRegex(intake.Refusal, "original archive SHA-256"):
            intake._original_export(self.original.operation)

    def test_changed_archive_is_rejected_before_extracted_rows(self):
        archive = self.original.operation / "public-export.tar"
        archive.write_bytes(archive.read_bytes() + b"foreign-trailer")
        with self.assertRaisesRegex(intake.Refusal, "original archive SHA-256"):
            intake._original_export(self.original.operation)

    def test_pre_replay_raw_tamper_is_not_repaired_by_rehashing_manifest(self):
        score = self.original.directory / "science/scores.jsonl"
        score.write_bytes(b'{"logprob_A":-0.1,"logprob_B":-2.0}\n')
        manifest_path = self.original.directory / "export-manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["files_sha256"]["science/scores.jsonl"] = sha(score.read_bytes())
        manifest_path.write_bytes(raw(manifest))
        with self.assertRaisesRegex(intake.Refusal, "Independent input SHA-256"):
            intake._original_export(self.original.operation)

    def test_missing_raw_cells_are_not_a_complete_return(self):
        (self.original.directory / "science/scores.jsonl").unlink()
        with self.assertRaisesRegex(intake.Refusal, "inventory differ"):
            intake._original_export(self.original.operation)

    def test_post_replay_raw_or_identity_tamper_aborts_bind(self):
        inputs = {"score": {"files": {intake.SCORING + "/launch.sh": {"sha256": "trusted-launch"}}}}
        for name in ("science/scores.jsonl", "science/identity.json"):
            with self.subTest(name=name):
                self.original.publish()
                def tamper(*_):
                    (self.original.directory / name).write_bytes(b"post-replay-foreign-bytes\n")
                    return self.original.controller
                with patch.object(intake, "_inputs", return_value=inputs), patch.object(intake, "_replay", side_effect=tamper):
                    with self.assertRaisesRegex(intake.Refusal, "Independent input SHA-256"):
                        intake.bind(self.root)

    def test_rows_are_not_decoded_if_authenticated_replay_refuses(self):
        inputs = {"score": {"files": {intake.SCORING + "/launch.sh": {"sha256": "trusted-launch"}}}}
        with patch.object(intake, "_inputs", return_value=inputs), patch.object(
                intake, "_replay", side_effect=intake.Refusal("original replay refused")):
            with self.assertRaisesRegex(intake.Refusal, "original replay refused"):
                intake.bind(self.root)

    def _replay(self, response):
        python = self.root / ".venv/bin/python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_bytes(b"inert interpreter placeholder; never executed")
        python.chmod(0o755)
        result = SimpleNamespace(returncode=0, stdout=raw(response), stderr=b"")
        with patch.object(intake.subprocess, "run", return_value=result):
            return intake._replay(self.root, self.original.operation, "launch-pin", self.original.controller)

    def test_genuinely_verified_partial_return_never_authorizes_estimate(self):
        with self.assertRaisesRegex(intake.Refusal, "Partial or failed return"):
            self._replay({"status": "verified-partial", "scientific_complete": False})

    def test_foreign_complete_receipt_cannot_replace_original_controller(self):
        foreign = {**self.original.controller, "receipt": {"receipt_sha256": "foreign-rehashed-receipt"}}
        with self.assertRaisesRegex(intake.Refusal, "original pinned controller"):
            self._replay(foreign)

    def test_duplicate_archive_member_is_rejected_even_under_fixture_pin(self):
        archive_path = self.original.operation / "public-export.tar"
        with tarfile.open(archive_path, "a") as archive:
            value = self.original.files["science/scores.jsonl"]
            duplicate = tarfile.TarInfo("science/scores.jsonl")
            duplicate.size = len(value)
            archive.addfile(duplicate, io.BytesIO(value))
        # This synthetic pin lets the test reach the structural validation, not a production override.
        self.original.pins["archive"] = sha(archive_path.read_bytes())
        with self.assertRaisesRegex(intake.Refusal, "duplicate archive member"):
            intake._original_export(self.original.operation)

    def test_authenticated_source_cannot_be_replaced_with_new_self_hashes(self):
        stage = "synthetic-stage"
        directory = self.root / stage
        directory.mkdir()
        source = directory / "helper.py"
        source.write_bytes(b"original authenticated source\n")
        source.chmod(0o644)
        def seal():
            return raw({"run_id": stage, "schema": stage + "-freeze-v1", "files": {
                "helper.py": {"sha256": sha(source.read_bytes()), "size": source.stat().st_size, "mode": 0o644}}})
        original = seal()
        (directory / "freeze.json").write_bytes(original)
        source.write_bytes(b"foreign executable source\n")
        (directory / "freeze.json").write_bytes(seal())
        with self.assertRaisesRegex(intake.Refusal, "Independent input SHA-256"):
            intake._seal(self.root, stage, sha(original), prefixed=False, capture={"helper.py"})


if __name__ == "__main__":
    unittest.main()
