#!/usr/bin/env python3
"""Offline package corruption/create-only regressions; no science is executed."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch


STAGE = Path(__file__).resolve().parents[1]
EXPERIMENT = STAGE.parent
SPEC = importlib.util.spec_from_file_location("ops2_package", STAGE / "package.py")
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)


class Fixture:
    def __init__(self, owner):
        temporary = tempfile.TemporaryDirectory(prefix="ops2 package fixture ")
        owner.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stage = self.root / PACKAGE.OPERATION_ID
        self.science = self.root / PACKAGE.SCIENCE_ID
        self.stage.mkdir()
        self.science.mkdir()
        for name in ("freeze.json", "handoff.tar.gz"):
            shutil.copyfile(EXPERIMENT / PACKAGE.SCIENCE_ID / name, self.science / name)
        # Contents are inert and deliberately unrelated to any runtime gate.
        for name in PACKAGE.OPS_MEMBERS:
            path = self.stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"offline package fixture: {name}\n".encode())
        self.freeze = self.stage / "freeze.json"
        self.archive = self.stage / "handoff.tar.gz"

    def snapshot(self):
        return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in (self.freeze, self.archive) if path.exists()}

    def rewrite(self, raw, mutate=None, add=None):
        output = io.BytesIO()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as source:
            with tarfile.open(fileobj=output, mode="w:gz") as target:
                for index, original in enumerate(source.getmembers()):
                    info = copy.copy(original)
                    with source.extractfile(original) as stream:
                        content = stream.read()
                    if mutate is not None:
                        info, content = mutate(index, info, content)
                    info.size = len(content)
                    target.addfile(info, io.BytesIO(content))
                if add is not None:
                    info, content = add
                    info.size = len(content)
                    target.addfile(info, io.BytesIO(content))
        self.archive.write_bytes(output.getvalue())


class PackageTests(unittest.TestCase):
    def test_deterministic_create_only_bundle_preserves_all_science_bytes(self):
        first = Fixture(self)
        second = Fixture(self)
        report = PACKAGE.prepare(first.root)
        other = PACKAGE.prepare(second.root)
        self.assertEqual(report, other)
        self.assertEqual(first.freeze.read_bytes(), second.freeze.read_bytes())
        self.assertEqual(first.archive.read_bytes(), second.archive.read_bytes())
        self.assertEqual(report["release_sha256"], hashlib.sha256(first.freeze.read_bytes()).hexdigest())
        self.assertEqual(report["handoff_sha256"], hashlib.sha256(first.archive.read_bytes()).hexdigest())
        self.assertEqual(PACKAGE.verify_package(first.root), report)
        with tarfile.open(first.science / "handoff.tar.gz", "r:gz") as old:
            with tarfile.open(first.archive, "r:gz") as new:
                old_members = old.getmembers()
                new_members = new.getmembers()
                expected = {member.name for member in old_members}
                expected.update(f"{PACKAGE.OPERATION_ID}/{name}" for name in PACKAGE.OPS_MEMBERS)
                expected.add(f"{PACKAGE.OPERATION_ID}/freeze.json")
                self.assertEqual(len(old_members), 81)
                self.assertEqual(len(new_members), 88)
                self.assertEqual({member.name for member in new_members}, expected)
                self.assertTrue(all(member.isfile() and not member.linkname for member in new_members))
                for member in old_members:
                    with self.subTest(science_member=member.name):
                        with old.extractfile(member) as source, new.extractfile(member.name) as bundled:
                            self.assertEqual(source.read(), bundled.read())
        snapshot = first.snapshot()
        self.assertEqual(PACKAGE.prepare(first.root), report)
        self.assertEqual(first.snapshot(), snapshot)

    def test_changed_original_archive_or_freeze_creates_nothing(self):
        for name in ("handoff.tar.gz", "freeze.json"):
            with self.subTest(source=name):
                fixture = Fixture(self)
                path = fixture.science / name
                raw = path.read_bytes()
                path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    PACKAGE.prepare(fixture.root)
                self.assertFalse(fixture.freeze.exists())
                self.assertFalse(fixture.archive.exists())

    def test_published_source_or_freeze_corruption_is_never_overwritten(self):
        for name in ("launch.py", "tests/test_real_tmux.py", "freeze.json"):
            with self.subTest(changed=name):
                fixture = Fixture(self)
                PACKAGE.prepare(fixture.root)
                path = fixture.stage / name
                path.write_bytes(path.read_bytes() + b"\nchanged after seal\n")
                snapshot = fixture.snapshot()
                for action in (PACKAGE.verify_package, PACKAGE.prepare):
                    with self.assertRaises(ValueError):
                        action(fixture.root)
                    self.assertEqual(fixture.snapshot(), snapshot)

    def test_compressed_archive_corruption_is_never_overwritten(self):
        fixture = Fixture(self)
        PACKAGE.prepare(fixture.root)
        raw = fixture.archive.read_bytes()
        for damaged in (raw[: len(raw) // 2], b"not a gzip archive", raw + b"unexpected trailer"):
            with self.subTest(damaged_size=len(damaged)):
                fixture.archive.write_bytes(damaged)
                snapshot = fixture.snapshot()
                for action in (PACKAGE.verify_package, PACKAGE.prepare):
                    with self.assertRaises((ValueError, OSError, EOFError, tarfile.TarError)):
                        action(fixture.root)
                    self.assertEqual(fixture.snapshot(), snapshot)

    def test_valid_tar_with_changed_frozen_file_is_rejected(self):
        fixture = Fixture(self)
        PACKAGE.prepare(fixture.root)
        raw = fixture.archive.read_bytes()
        for name in (f"{PACKAGE.SCIENCE_ID}/checkpoint.py", f"{PACKAGE.OPERATION_ID}/launch.py"):
            with self.subTest(member=name):
                def mutate(index, info, content):
                    return info, content + b"\ncorrupt\n" if info.name == name else content
                fixture.rewrite(raw, mutate=mutate)
                snapshot = fixture.snapshot()
                with self.assertRaisesRegex(ValueError, "Archive member SHA-256 mismatch"):
                    PACKAGE.verify_package(fixture.root)
                with self.assertRaises(ValueError):
                    PACKAGE.prepare(fixture.root)
                self.assertEqual(fixture.snapshot(), snapshot)

    def test_unsafe_duplicate_link_and_extra_tar_members_are_rejected(self):
        fixture = Fixture(self)
        PACKAGE.prepare(fixture.root)
        raw = fixture.archive.read_bytes()
        for name in ("../escape", "/escape", "a//b", "a/./b", "."):
            with self.subTest(unsafe=name):
                def mutate(index, info, content):
                    if index == 0:
                        info.name = name
                    return info, content
                fixture.rewrite(raw, mutate=mutate)
                with self.assertRaisesRegex(ValueError, "Unsafe member path"):
                    PACKAGE.verify_package(fixture.root)
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE):
            with self.subTest(nonregular=kind):
                def mutate(index, info, content):
                    if index == 0:
                        info.type = kind
                        info.linkname = "target" if kind != tarfile.DIRTYPE else ""
                        content = b""
                    return info, content
                fixture.rewrite(raw, mutate=mutate)
                with self.assertRaisesRegex(ValueError, "Non-regular archive member"):
                    PACKAGE.verify_package(fixture.root)
        first_name = "feasibility-v4/PROTOCOL.md"
        fixture.rewrite(raw, add=(tarfile.TarInfo(first_name), b"duplicate"))
        with self.assertRaisesRegex(ValueError, "Duplicate archive member"):
            PACKAGE.verify_package(fixture.root)
        fixture.rewrite(raw, add=(tarfile.TarInfo("unlisted.txt"), b"extra"))
        with self.assertRaisesRegex(ValueError, "exactly 81 science files"):
            PACKAGE.verify_package(fixture.root)

    def test_noncanonical_recompression_is_not_an_existing_release(self):
        fixture = Fixture(self)
        PACKAGE.prepare(fixture.root)
        fixture.rewrite(fixture.archive.read_bytes())
        snapshot = fixture.snapshot()
        with self.assertRaisesRegex(ValueError, "deterministic archive bytes"):
            PACKAGE.prepare(fixture.root)
        self.assertEqual(fixture.snapshot(), snapshot)

    def test_partial_outputs_and_interrupted_creation_remain_untouched(self):
        for names in (("freeze.json",), ("handoff.tar.gz",), ("freeze.json", "handoff.tar.gz")):
            with self.subTest(partial=names):
                fixture = Fixture(self)
                for name in names:
                    (fixture.stage / name).write_bytes(b"interrupted release")
                snapshot = fixture.snapshot()
                with self.assertRaises((ValueError, OSError, tarfile.TarError)):
                    PACKAGE.prepare(fixture.root)
                self.assertEqual(fixture.snapshot(), snapshot)
        fixture = Fixture(self)
        with patch.object(PACKAGE.os, "fsync", side_effect=OSError("interrupted write")):
            with self.assertRaises(OSError):
                PACKAGE.prepare(fixture.root)
        self.assertTrue(fixture.freeze.exists())
        self.assertFalse(fixture.archive.exists())
        snapshot = fixture.snapshot()
        with self.assertRaisesRegex(ValueError, "Partial release"):
            PACKAGE.prepare(fixture.root)
        self.assertEqual(fixture.snapshot(), snapshot)

    def test_unlisted_or_symlinked_operational_sources_stop_publication(self):
        for kind in ("extra", "symlink", "broken-output"):
            with self.subTest(kind=kind):
                fixture = Fixture(self)
                if kind == "extra":
                    (fixture.stage / "unlisted.py").write_text("not approved\n")
                elif kind == "symlink":
                    path = fixture.stage / "launch.py"
                    path.unlink()
                    path.symlink_to(fixture.science / "freeze.json")
                else:
                    fixture.archive.symlink_to(fixture.root / "absent")
                with self.assertRaises(ValueError):
                    PACKAGE.prepare(fixture.root)
                self.assertFalse(fixture.freeze.exists())

    def test_portable_tree_verification_needs_neither_archive_nor_host_metadata(self):
        fixture = Fixture(self)
        report = PACKAGE.prepare(fixture.root)
        temporary = tempfile.TemporaryDirectory(prefix="ops2 extracted fixture ")
        self.addCleanup(temporary.cleanup)
        extracted = Path(temporary.name)
        with tarfile.open(fixture.archive, "r:gz") as archive:
            for member in archive.getmembers():
                path = extracted / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream:
                    path.write_bytes(stream.read())
        PACKAGE.verify_release(extracted, report["release_sha256"])
        with self.assertRaisesRegex(ValueError, "Expected release SHA-256 mismatch"):
            PACKAGE.verify_release(extracted, "0" * 64)
        checkpoint = extracted / PACKAGE.SCIENCE_ID / "checkpoint.py"
        checkpoint.write_bytes(checkpoint.read_bytes() + b"\nchanged\n")
        with self.assertRaisesRegex(ValueError, "Extracted science member SHA-256 mismatch"):
            PACKAGE.verify_release(extracted, report["release_sha256"])


if __name__ == "__main__":
    unittest.main()
