"""Isolated stdlib release regressions; never use study data or a paid runtime."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

_STAGE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("replication_release_tests", _STAGE / "release.py")
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def put(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def fixture(root, *, payload=True):
    """A synthetic installed dependency tree, not a reduced scientific dataset."""
    dependencies = {}
    names = sorted(release.STATIC_DEPS) + [f"src/exp02/module_{index:02}.py" for index in range(25)]
    for name in names:
        raw = ("synthetic dependency: " + name + "\n").encode()
        put(root / name, raw)
        dependencies[name] = hashlib.sha256(raw).hexdigest()
    put(root / "tools/llama_cpp_build.json", release.json_bytes({
        "commit": release.LLAMA_COMMIT, "binary": "/different/host/llama-server", "flags": ["host-specific"]}))
    (root / "runs").mkdir(exist_ok=True)
    if not payload:
        return
    for name in release.STAGE_FILES:
        put(root / release.RUN_ID / name, ("synthetic public stage: " + name + "\n").encode())
    protocol = (root / release.RUN_ID / "PROTOCOL.md").read_bytes()
    roster = release.json_bytes([{"id": f"synthetic-{index}"} for index in range(59)])
    public = b'{"synthetic_public_only":true}\n'
    run = root / "runs" / release.RUN_ID
    put(run / "roster.json", roster)
    put(run / "public_problems.jsonl", public)
    dataset = {
        "run_id": release.RUN_ID, "dataset_version": release.DATASET_VERSION, "split": "replication",
        "problem_ids": [f"synthetic-{index}" for index in range(59)],
        "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
        "roster_sha256": hashlib.sha256(roster).hexdigest(),
        "public_problems_sha256": hashlib.sha256(public).hexdigest(),
        "implementation_sha256": dependencies,
        "dependency_pins": {"python": "3.13.13", "requirements_sha256": dependencies["requirements.txt"],
                            "pyproject_sha256": dependencies["pyproject.toml"],
                            "llama_cpp": {"tag": "v0.7.0", "commit": release.LLAMA_COMMIT}},
    }
    put(run / "dataset.json", release.json_bytes(dataset))


def pins(report):
    return {"expected_release": report["release_sha256"], "expected_archive": report["archive_sha256"],
            "expected_dataset": report["dataset_sha256"]}


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="replication-release-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "controller"
        self.root.mkdir()
        fixture(self.root)

    def prepare(self):
        return release.prepare(self.root)

    def archive(self):
        return self.root / release.RUN_ID / "handoff.tar.gz"

    def test_deterministic_exact_allowlist_excludes_private_and_tests(self):
        put(self.root / release.RUN_ID / "test_release.py", b"not for the host")
        put(self.root / "data/raw/private.json", b"private sentinel")
        put(self.root / "runs/old/receipt.json", b"old result sentinel")
        first = self.prepare()
        other = Path(self.temp.name) / "independent"
        other.mkdir()
        fixture(other)
        second = release.prepare(other)
        self.assertEqual(first, second)
        self.assertEqual(self.archive().read_bytes(), (other / release.RUN_ID / "handoff.tar.gz").read_bytes())
        with tarfile.open(self.archive(), "r:gz") as archive:
            members = archive.getmembers()
            self.assertEqual({member.name for member in members}, set(release.PAYLOAD) | {release.FREEZE_PATH})
            self.assertEqual(len(members), 11)
            self.assertTrue(all(member.isfile() for member in members))
        self.assertTrue(release.verify(self.root, **pins(first))["verified"])

    def test_publication_never_overwrites_complete_or_partial_controls(self):
        report = self.prepare()
        before = self.archive().read_bytes()
        with self.assertRaises(FileExistsError):
            release.prepare(self.root)
        self.assertEqual(before, self.archive().read_bytes())
        other = Path(self.temp.name) / "partial"
        other.mkdir()
        fixture(other)
        put(other / release.RUN_ID / "freeze.json", b"retained partial")
        with self.assertRaises(FileExistsError):
            release.prepare(other)
        self.assertFalse((other / release.RUN_ID / "handoff.tar.gz").exists())
        self.assertEqual(report["archive_members"], 11)

    def test_mismatched_dependency_or_extra_source_prevents_publication(self):
        put(self.root / "src/exp02/extra.py", b"unfrozen import")
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.prepare()
        self.assertFalse((self.root / release.RUN_ID / "freeze.json").exists())

    def test_build_metadata_is_commit_bound_not_host_path_byte_bound(self):
        dataset = release.loads((self.root / "runs" / release.RUN_ID / "dataset.json").read_bytes())
        release.verify_dependencies(self.root, dataset)
        put(self.root / "tools/llama_cpp_build.json", release.json_bytes({
            "commit": release.LLAMA_COMMIT, "flags": ["other native architecture"], "binary": "/another/native/path"}))
        release.verify_dependencies(self.root, dataset)
        put(self.root / "tools/llama_cpp_build.json", release.json_bytes({"commit": "wrong"}))
        with self.assertRaisesRegex(ValueError, "commit"):
            release.verify_dependencies(self.root, dataset)

    def test_independent_pins_and_changed_member_fail_closed(self):
        report = self.prepare()
        with self.assertRaisesRegex(ValueError, "release freeze"):
            release.verify(self.root, **dict(pins(report), expected_release="0" * 64))
        put(self.root / release.RUN_ID / "checkpoint_x.py", b"tampered executable")
        with self.assertRaisesRegex(ValueError, "differs"):
            release.verify_installed(self.root, expected_release=report["release_sha256"],
                                     expected_dataset=report["dataset_sha256"])

    def mutated_archive(self, report, *, extra_name=None, kind=tarfile.REGTYPE):
        target = Path(self.temp.name) / "mutated.tar.gz"
        with tarfile.open(self.archive(), "r:gz") as original, tarfile.open(target, "w:gz") as archive:
            for member in original:
                if kind != tarfile.REGTYPE and member.name == extra_name:
                    continue
                archive.addfile(member, original.extractfile(member))
            member = tarfile.TarInfo(extra_name or release.PAYLOAD[0])
            member.type = kind
            member.mode = release._mode(member.name)
            if kind != tarfile.REGTYPE:
                member.linkname = "../../private"
            archive.addfile(member, io.BytesIO(b""))
        return target, dict(pins(report), expected_archive=hashlib.sha256(target.read_bytes()).hexdigest())

    def test_duplicate_traversal_extra_and_link_members_are_rejected(self):
        report = self.prepare()
        for name, kind in ((release.PAYLOAD[0], tarfile.REGTYPE), ("../escape", tarfile.REGTYPE),
                           ("data/raw/private.json", tarfile.REGTYPE), (release.PAYLOAD[0], tarfile.SYMTYPE),
                           (release.PAYLOAD[0], tarfile.LNKTYPE)):
            with self.subTest(name=name, kind=kind):
                target, arguments = self.mutated_archive(report, extra_name=name, kind=kind)
                with self.assertRaises(ValueError):
                    release.inspect_archive(target, **arguments)

    def test_noncanonical_archive_and_duplicate_json_freeze_are_rejected(self):
        report = self.prepare()
        # A byte-correct member set with a different gzip header is not this deterministic release.
        expanded = gzip.decompress(self.archive().read_bytes())
        target = Path(self.temp.name) / "noncanonical.tar.gz"
        target.write_bytes(gzip.compress(expanded, mtime=123))
        with self.assertRaisesRegex(ValueError, "canonical"):
            release.inspect_archive(target, **dict(pins(report), expected_archive=hashlib.sha256(target.read_bytes()).hexdigest()))
        raw = b'{"files":{},"files":{}}'
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            release._freeze_read(raw, hashlib.sha256(raw).hexdigest())

    def test_symlinked_payload_and_hardlinked_dependencies_are_rejected(self):
        protocol = self.root / release.RUN_ID / "PROTOCOL.md"
        original = protocol.read_bytes()
        protocol.unlink()
        target = Path(self.temp.name) / "outside"
        target.write_bytes(original)
        protocol.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            self.prepare()
        protocol.unlink()
        protocol.write_bytes(original)
        dependency = self.root / "requirements.txt"
        import os
        os.link(dependency, Path(self.temp.name) / "hardlink")
        with self.assertRaisesRegex(ValueError, "not a link"):
            self.prepare()

    def test_installer_checks_dependencies_before_creating_either_destination(self):
        report = self.prepare()
        host = Path(self.temp.name) / "host"
        host.mkdir()
        fixture(host, payload=False)
        put(host / "src/exp02/module_00.py", b"different installed source")
        with self.assertRaisesRegex(ValueError, "dependency SHA"):
            release.install(host, self.archive(), **pins(report))
        self.assertFalse((host / release.RUN_ID).exists())
        self.assertFalse((host / "runs" / release.RUN_ID).exists())

    def test_install_is_fresh_and_never_changes_existing_runtime(self):
        report = self.prepare()
        host = Path(self.temp.name) / "host"
        host.mkdir()
        fixture(host, payload=False)
        original_verify = release.verify_dependencies
        # The fixture is deliberately not a production venv. Keep actual byte and
        # inventory checks; isolate only the installed-interpreter prerequisite.
        def fixture_runtime(root, dataset, *, runtime=False):
            return original_verify(root, dataset, runtime=False)
        before = {path.relative_to(host): path.read_bytes() for path in host.rglob("*") if path.is_file()}
        with patch.object(release, "verify_dependencies", fixture_runtime):
            release.install(host, self.archive(), **pins(report))
            with self.assertRaises(FileExistsError):
                release.install(host, self.archive(), **pins(report))
        for name, raw in before.items():
            self.assertEqual((host / name).read_bytes(), raw)
        self.assertEqual({path.name for path in (host / "runs" / release.RUN_ID).iterdir()}, set(release.PUBLIC_FILES))
        self.assertFalse((host / release.RUN_ID / "test_release.py").exists())

    def test_archive_bound_rejects_before_decompression(self):
        report = self.prepare()
        with patch.object(release, "MAX_ARCHIVE", self.archive().stat().st_size - 1):
            with self.assertRaisesRegex(ValueError, "bound"):
                release.inspect_archive(self.archive(), **pins(report))

    def test_paid_outputs_block_pristine_release(self):
        put(self.root / "runs" / release.RUN_ID / "attempt.json", b"prior attempt")
        with self.assertRaisesRegex(ValueError, "pristine"):
            self.prepare()

    def test_clean_export_requires_exact_outputs_controls_and_receipt_hashes(self):
        report = self.prepare()
        target = Path(self.temp.name) / "returned"
        run = target / "runs" / release.RUN_ID
        source = self.root / "runs" / release.RUN_ID
        for name in release.PUBLIC_FILES:
            put(run / name, (source / name).read_bytes())
        for name in release.OUTPUT_FILES[:-1]:
            put(run / name, b"synthetic completed output: " + name.encode())
        dataset = release.loads((source / "dataset.json").read_bytes())
        binding = {"run_id": release.RUN_ID, "dataset_version": release.DATASET_VERSION,
                   "split": "replication", "dataset_sha256": report["dataset_sha256"],
                   "protocol_sha256": dataset["protocol_sha256"]}
        receipt = {"schema_version": "replication-final-code-x-receipt-v1", "binding": binding,
                   "status": "complete", "n_problems": 59, "n_complete": 59,
                   "problem_ids": dataset["problem_ids"],
                   "artifacts_sha256": {name: release.sha(run / name)
                                        for name in release.PUBLIC_FILES + release.OUTPUT_FILES[:-1]}}
        put(run / "receipt.json", release.json_bytes(receipt))
        identity = {"run_id": release.RUN_ID, "release_sha256": report["release_sha256"],
                    "dataset_sha256": report["dataset_sha256"], "token": "c" * 32}
        operation = target / "ops" / release.RUN_ID
        put(operation / "reservation.json", release.json_bytes(dict(identity, whole_job_seconds=2700)))
        put(operation / "status.json", release.json_bytes(dict(identity, status="verified",
                                                             exit_code=0, paid_continuation=False)))
        allowlist = dict(identity, schema=release.RUN_ID + "-export-v1", status="verified",
                         paid_continuation=False, files=[
                             {"path": f"runs/{release.RUN_ID}/{name}", "sha256": release.sha(run / name)}
                             for name in release.OUTPUT_FILES])
        put(operation / "export-allowlist.json", release.json_bytes(allowlist))
        original_verify = release.verify_dependencies
        def fixture_runtime(root, dataset, *, runtime=False):
            return original_verify(root, dataset, runtime=False)
        arguments = {"expected_release": report["release_sha256"], "expected_dataset": report["dataset_sha256"]}
        with patch.object(release, "verify_dependencies", fixture_runtime):
            self.assertTrue(release.verify_export(self.root, target, **arguments)["export_verified"])
            put(run / "transcripts.jsonl", b"changed return transcript")
            allowlist["files"] = [{"path": f"runs/{release.RUN_ID}/{name}", "sha256": release.sha(run / name)}
                                 for name in release.OUTPUT_FILES]
            put(operation / "export-allowlist.json", release.json_bytes(allowlist))
            with self.assertRaisesRegex(ValueError, "receipt"):
                release.verify_export(self.root, target, **arguments)
            put(operation / "run.log", b"unapproved log")
            with self.assertRaisesRegex(ValueError, "precisely"):
                release.verify_export(self.root, target, **arguments)


if __name__ == "__main__":
    unittest.main()
