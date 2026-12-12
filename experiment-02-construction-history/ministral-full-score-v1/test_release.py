"""Inert portable-release/security fixtures; no cache, model, network or CUDA access."""
from __future__ import annotations

from contextlib import ExitStack
import gzip
import importlib.util
import io
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

_STAGE = Path(__file__).absolute().parent
_spec = importlib.util.spec_from_file_location("full_score_release_tests", _STAGE / "release.py")
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def put(path, raw, permissions=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.chmod(permissions)


class TinyRelease:
    """Rescale byte pins, not the validation paths, for a disposable three-token bank."""
    def __init__(self, case, *, runtime_ok=True):
        self.stack = ExitStack()
        case.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.base = Path(self.directory)
        self.policy = {"runtime": {"fixture_ok": runtime_ok}, "tokenizer": {"fixture": "pinned"}}
        self.policy_raw = release.json_bytes(self.policy)
        self.backend_original = (
            b"def score(self):\n"
            b"    if self._cases >= 8:\n"
            b"        raise ValueError('Exactly eight ordered cases with first-case-only oracle are allowed')\n")
        self.generated = {
            "weights.py": b"def check_metadata(manifest, policy):\n    if manifest != {'tiny': True}:\n        raise ValueError('metadata differs')\n",
            "cal_common.py": b"LETTER_IDS = {'A': 1065, 'B': 1066}\n",
            "cal_runtime.py": b"def verify_runtime(policy):\n    if policy['runtime']['fixture_ok'] is not True:\n        raise ValueError('runtime differs')\n",
        }
        self.data = {"plan.json": b'{"tiny":"diagnostics"}\n', "weight-manifest.json": b'{"tiny":true}\n',
                     "runtime-policy.json": self.policy_raw, "panel.json": b'{"tiny":"panel"}\n',
                     "contexts.jsonl": b'{"tiny":"science"}\n',
                     "tokens.u32le": b'\x01\0\0\0\x02\0\0\0\x03\0\0\0'}
        inherited = {name: (release.INHERITED[name][0], release.sha(raw))
                     for name, raw in self.generated.items()}
        self.counts = {**release.COUNTS, "total_tokens": 3}
        for name, value in (("POLICY_SHA256", release.sha(self.policy_raw)), ("INHERITED", inherited),
                            ("BACKEND_SHA256", release.sha(self.backend_original)),
                            ("UNCHANGED_DATA", {name: release.sha(raw) for name, raw in self.data.items()}),
                            ("COUNTS", self.counts)):
            self.stack.enter_context(patch.object(release, name, value))
        self.evidence = {"schema": release.RUN_ID + "-calibration-evidence-v1", "run_id": release.RUN_ID,
                         "prior_scientific_forwards": 0, "authorizes_execution": False,
                         "regime": {}, "measurements": {},
                         "provenance": {"protocol_sha256": release.PARENT_SHA256,
                                        "calibration_stage_sha256": release.CAL_SHA256,
                                        "operation_id": release.OPERATION_ID,
                                        "controller_verify_sha256": release.CONTROLLER_SHA256,
                                        "archive_sha256": release.CAL_ARCHIVE_SHA256,
                                        "receipt_sha256": release.CAL_RECEIPT_SHA256}}
        self.sources = {name: b"INERT = True\n" for name in release.CONTROLLER_SOURCES}
        self.sources["launch.sh"] = b"ACTUAL_FILENAME = __file__\n"
        self.sources.update(self.generated)
        self.sources["backend.py"] = release.derive_backend(self.backend_original)
        self.contents = {release.RUN_ID + "/" + name: raw for name, raw in {**self.sources, **self.data,
                         "calibration-evidence.json": release.json_bytes(self.evidence)}.items()}
        self.seal()
        release._AUTH_CACHE.clear()

    def seal(self):
        self.contents.pop(release.FREEZE_PATH, None)
        self.freeze = {"schema": release.RUN_ID + "-freeze-v1", "run_id": release.RUN_ID,
                       "parent_sha256": release.PARENT_SHA256, "calibration_stage_sha256": release.CAL_SHA256,
                       "calibration_receipt_sha256": release.CAL_RECEIPT_SHA256,
                       "counts": self.counts, "external_dependencies_sha256": {},
                       "external_libraries": self.policy["runtime"], "tokenizer": self.policy["tokenizer"],
                       "runtime_policy_sha256": release.POLICY_SHA256, "scientific_forwards": 0,
                       "paid_execution_authorized": False, "inference_performed": False,
                       "files": {name: {"sha256": release.sha(raw), "size": len(raw), "mode": release.mode(name)}
                                 for name, raw in sorted(self.contents.items())}}
        self.contents[release.FREEZE_PATH] = release.json_bytes(self.freeze)
        self.pin = release.sha(self.contents[release.FREEZE_PATH])

    def archive(self, name="handoff.tar.gz"):
        raw = release.bundle(self.contents)
        path = self.base / name
        put(path, raw)
        return path, release.sha(raw)

    def installed(self):
        root = self.base / "public"
        root.mkdir()
        archive, archive_pin = self.archive()
        release.install(root, archive, expected_stage_sha256=self.pin, expected_archive_sha256=archive_pin)
        return root


class ReleaseTests(unittest.TestCase):
    def test_portable_install_uses_only_trusted_installer_and_fixed_payload(self):
        fixture = TinyRelease(self)
        marker = fixture.base / "archive-code-ran"
        malicious = f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n".encode()
        fixture.contents[release.RUN_ID + "/release.py"] = malicious
        fixture.contents[release.RUN_ID + "/checkpoint.py"] = malicious
        fixture.seal()
        root = fixture.installed()
        before = dict(os.environ)
        torch_before = sys.modules.get("torch", "absent")
        actual = release.verify_payload(root, fixture.pin)
        self.assertEqual(actual, fixture.freeze)
        self.assertFalse(marker.exists())
        self.assertEqual(os.environ, before)
        self.assertIs(sys.modules.get("torch", "absent"), torch_before)
        self.assertEqual({p.name for p in (root / release.RUN_ID).iterdir()},
                         {*release.SOURCE_FILES, *release.DATA_FILES, "freeze.json"})
        self.assertFalse(any(root.glob("**/approval.json")))
        self.assertEqual((root / release.RUN_ID / "contexts.jsonl").read_bytes(), fixture.data["contexts.jsonl"])
        self.assertEqual((root / release.RUN_ID / "tokens.u32le").read_bytes(), fixture.data["tokens.u32le"])

    def test_launch_authentication_executes_actual_filename(self):
        fixture = TinyRelease(self)
        root = fixture.installed()
        module = release.auth_module(root, fixture.pin, "launch.sh")
        self.assertEqual(module.ACTUAL_FILENAME, str(root / release.RUN_ID / "launch.sh"))
        with self.assertRaises(ValueError):
            release.auth_module(root, fixture.pin, "test_release.py")

    def test_tampered_executable_is_never_executed(self):
        fixture = TinyRelease(self)
        root = fixture.installed()
        marker = fixture.base / "tamper-ran"
        put(root / release.RUN_ID / "launch.sh",
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n".encode(), 0o755)
        with self.assertRaises(ValueError):
            release.auth_module(root, fixture.pin, "launch.sh")
        self.assertFalse(marker.exists())

    def test_changed_science_bank_invalidates_cached_authentication(self):
        fixture = TinyRelease(self)
        root = fixture.installed()
        release.verify_payload(root, fixture.pin)
        path = root / release.RUN_ID / "tokens.u32le"
        previous = path.stat()
        put(path, b'\x04\0\0\0\x02\0\0\0\x03\0\0\0')
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        with self.assertRaises(ValueError):
            release.verify_payload(root, fixture.pin)

    def test_mode_symlink_and_hardlink_tampering_fail_closed(self):
        fixture = TinyRelease(self)
        root = fixture.installed()
        path = root / release.RUN_ID / "panel.json"
        path.chmod(0o600)
        with self.assertRaises(ValueError):
            release.verify_payload(root, fixture.pin)
        path.chmod(0o644)
        raw = path.read_bytes()
        path.unlink()
        outside = fixture.base / "outside.json"
        put(outside, raw)
        path.symlink_to(outside)
        with self.assertRaises(ValueError):
            release.verify_payload(root, fixture.pin)
        path.unlink()
        os.link(outside, path)
        with self.assertRaises(ValueError):
            release.verify_payload(root, fixture.pin)

    def test_independent_archive_and_stage_pins_are_required_before_install(self):
        fixture = TinyRelease(self)
        archive, archive_pin = fixture.archive()
        root = fixture.base / "public"
        root.mkdir()
        for stage_pin, arc_pin in (("0" * 64, archive_pin), (fixture.pin, "0" * 64), ("", archive_pin)):
            with self.assertRaises(ValueError):
                release.install(root, archive, expected_stage_sha256=stage_pin, expected_archive_sha256=arc_pin)
            self.assertEqual(list(root.iterdir()), [])

    def test_install_is_create_only_even_for_partial_stage(self):
        fixture = TinyRelease(self)
        archive, archive_pin = fixture.archive()
        root = fixture.base / "public"
        target = root / release.RUN_ID
        target.mkdir(parents=True)
        sentinel = target / "user-owned"
        put(sentinel, b"keep")
        with self.assertRaises(FileExistsError):
            release.install(root, archive, expected_stage_sha256=fixture.pin, expected_archive_sha256=archive_pin)
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.assertEqual({p.name for p in target.iterdir()}, {"user-owned"})

    def test_publish_freeze_last_and_rollback_preserves_foreign_file(self):
        fixture = TinyRelease(self)
        target = fixture.base / "partial"
        target.mkdir()
        sentinel = target / "occupied"
        put(sentinel, b"keep")
        with self.assertRaises(FileExistsError):
            release._publish(target, [("created", b"new"), ("occupied", b"bad"), ("freeze.json", b"seal")],
                             new_stage=False)
        self.assertEqual({p.name for p in target.iterdir()}, {"occupied"})
        self.assertEqual(sentinel.read_bytes(), b"keep")
        created = []
        original = release.create
        def observe(path, raw, permissions=0o644):
            created.append(Path(path).name)
            return original(path, raw, permissions)
        root = fixture.base / "install"
        root.mkdir()
        archive, archive_pin = fixture.archive()
        with patch.object(release, "create", observe):
            release.install(root, archive, expected_stage_sha256=fixture.pin, expected_archive_sha256=archive_pin)
        self.assertEqual(created[-1], "freeze.json")

    def test_backend_rejects_unapproved_numerical_edits_and_duplicate_patch(self):
        fixture = TinyRelease(self)
        derived = release.derive_backend(fixture.backend_original)
        self.assertEqual(release.derive_backend(derived, reverse=True), fixture.backend_original)
        for raw in (derived + b"NUMERICAL_CHANGE = True\n", derived.replace(b">= 1016", b">= 1015")):
            with self.assertRaises(ValueError):
                release.derive_backend(raw, reverse=True)
        with patch.object(release, "BACKEND_SHA256", release.sha(fixture.backend_original * 2)):
            with self.assertRaises(ValueError):
                release.derive_backend(fixture.backend_original * 2)

    def test_resealed_backend_cannot_bypass_calibrated_preimage(self):
        fixture = TinyRelease(self)
        fixture.contents[release.RUN_ID + "/backend.py"] += b"UNAPPROVED = True\n"
        fixture.seal()
        archive, archive_pin = fixture.archive()
        with self.assertRaises(ValueError):
            release.inspect_archive(archive, expected_stage_sha256=fixture.pin, expected_archive_sha256=archive_pin)

    def test_resealed_old_evidence_cannot_authorize_execution(self):
        fixture = TinyRelease(self)
        fixture.evidence["authorizes_execution"] = True
        fixture.contents[release.RUN_ID + "/calibration-evidence.json"] = release.json_bytes(fixture.evidence)
        fixture.seal()
        archive, archive_pin = fixture.archive()
        with self.assertRaises(ValueError):
            release.inspect_archive(archive, expected_stage_sha256=fixture.pin, expected_archive_sha256=archive_pin)

    def test_payload_verification_is_distinct_from_runtime_verification(self):
        fixture = TinyRelease(self, runtime_ok=False)
        root = fixture.installed()
        release.verify_payload(root, fixture.pin)
        before = sys.modules.get("torch", "absent")
        with self.assertRaisesRegex(ValueError, "runtime differs"):
            release.load_freeze(root, fixture.pin)
        self.assertIs(sys.modules.get("torch", "absent"), before)

    def test_bad_tar_members_and_trailing_data_are_not_published(self):
        fixture = TinyRelease(self)
        for attack in ("../escape", release.RUN_ID + "/unlisted.py", "link", "trailing"):
            root = fixture.base / ("public-" + attack.replace("/", "_"))
            root.mkdir()
            if attack == "trailing":
                raw = release.bundle(fixture.contents) + b"not canonical"
            else:
                buffer = io.BytesIO()
                with gzip.GzipFile(fileobj=buffer, mode="wb", filename="", mtime=0) as compressed:
                    with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                        member = tarfile.TarInfo(attack)
                        member.mode = 0o644
                        if attack == "link":
                            member.type, member.linkname = tarfile.SYMTYPE, "../escape"
                        tar.addfile(member)
                raw = buffer.getvalue()
            path = fixture.base / "attack.tar.gz"
            put(path, raw)
            with self.assertRaises((ValueError, OSError)):
                release.install(root, path, expected_stage_sha256=fixture.pin, expected_archive_sha256=release.sha(raw))
            self.assertEqual(list(root.iterdir()), [])
            self.assertFalse((fixture.base / "escape").exists())

    def test_prepare_refuses_existing_derivative_before_any_original_access(self):
        fixture = TinyRelease(self)
        root = fixture.base / "controller"
        source = root / release.RUN_ID
        source.mkdir(parents=True)
        put(source / "tokens.u32le", b"partial")
        with patch.object(release, "_original_stage", side_effect=AssertionError("must not read ancestor")):
            with self.assertRaises(FileExistsError):
                release.prepare(root)
        self.assertEqual((source / "tokens.u32le").read_bytes(), b"partial")

    def test_prepare_mirror_requires_existing_empty_non_symlink_root(self):
        fixture = TinyRelease(self)
        root = fixture.base / "controller"
        (root / release.RUN_ID).mkdir(parents=True)
        output = fixture.base / "output"
        output.mkdir()
        put(output / "keep", b"user")
        for destination in (output, fixture.base / "missing"):
            with self.assertRaises(ValueError):
                release.prepare(root, output_root=destination)
        self.assertEqual((output / "keep").read_bytes(), b"user")

    def test_prepare_stages_helpers_before_builder_and_publishes_no_temporary_files(self):
        fixture = TinyRelease(self)
        root = fixture.base / "controller"
        source = root / release.RUN_ID
        source.mkdir(parents=True)
        build_source = (
            "from pathlib import Path\n"
            "def build_tokens(contexts, panel, plan, policy, common, runtime, destination):\n"
            "    stage = Path(destination).parent\n"
            "    if Path(common.__file__).parent != stage or Path(runtime.__file__).parent != stage:\n"
            "        raise ValueError('helper escaped disposable stage')\n"
            "    for name in ('backend.py', 'weights.py', 'cal_common.py', 'cal_runtime.py'):\n"
            "        if not (stage / name).is_file():\n"
            "            raise ValueError('helper not generated before tokenizer')\n"
            "    with Path(destination).open('xb') as stream:\n"
            "        stream.write(bytes.fromhex('010000000200000003000000'))\n"
            "    Path(destination).chmod(0o644)\n"
            "    return {'n_contexts': 1008}\n").encode()
        check_source = (
            "from pathlib import Path\n"
            "def check(root, pin):\n"
            "    stage = Path(__file__).parent\n"
            "    if not (stage / 'freeze.json').is_file() or not (stage / 'tokens.u32le').is_file():\n"
            "        raise ValueError('incomplete disposable sealed payload')\n"
            "    if stage.parent != Path(root):\n"
            "        raise ValueError('wrong disposable root')\n"
            "    return {'checked': True}\n").encode()
        for name in release.CONTROLLER_SOURCES:
            raw = build_source if name == "inputs.py" else check_source if name == "checkpoint.py" else fixture.sources[name]
            put(source / name, raw, release.mode(release.RUN_ID + "/" + name))
        cal_bytes = {fixture_key: fixture.generated[name] for name, (fixture_key, _) in release.INHERITED.items()}
        cal_bytes.update({"backend.py": fixture.backend_original, **fixture.data})
        parent_bytes = {"PROTOCOL.md": b"original protocol", "audit.json": b"{}\n",
                        "compatibility.json": fixture.policy_raw, "panel.json": fixture.data["panel.json"],
                        "contexts.jsonl": fixture.data["contexts.jsonl"]}
        parent_counts = {key: fixture.counts[key] for key in
                         ("n_problems", "n_pairs", "n_contexts", "total_tokens", "min_tokens", "max_tokens")}
        def originals(base, stage_id, pin, *, prefixed):
            if stage_id == release.PARENT_ID:
                return root / stage_id, {"counts": parent_counts}, parent_bytes.__getitem__
            return root / stage_id, {}, cal_bytes.__getitem__
        saved_torch = {name: module for name, module in tuple(sys.modules.items())
                       if name == "torch" or name.startswith("torch.")}
        self.addCleanup(lambda: sys.modules.update(saved_torch))
        self.addCleanup(lambda: sys.modules.pop("torch", None) if not saved_torch else None)
        with patch.object(release, "_original_stage", originals), \
             patch.object(release, "_calibration_evidence", return_value=fixture.evidence), \
             patch.dict(sys.modules, {"torch": None}):
            result = release.prepare(root)
        stage_pin = result["stage_sha256"]
        release.verify_payload(root, stage_pin)
        self.assertEqual((source / "tokens.u32le").read_bytes(), fixture.data["tokens.u32le"])
        self.assertFalse(any(path.name.startswith(".ministral-full-score-build-") for path in source.iterdir()))
        self.assertEqual((source / "cal_common.py").read_bytes(), fixture.generated["cal_common.py"])
        self.assertFalse((source / "approval.json").exists())
        self.assertEqual(result["payload_members"], 16)


class ProvenanceTests(unittest.TestCase):
    def test_inherited_helper_and_sparse_bank_cannot_be_resealed(self):
        for filename in ("cal_common.py", "tokens.u32le"):
            fixture = TinyRelease(self)
            key = release.RUN_ID + "/" + filename
            fixture.contents[key] = (b"\0" * len(fixture.contents[key]) if filename == "tokens.u32le"
                                     else fixture.contents[key] + b"UNAPPROVED = True\n")
            fixture.seal()
            archive, archive_pin = fixture.archive()
            with self.assertRaises(ValueError):
                release.inspect_archive(archive, expected_stage_sha256=fixture.pin,
                                        expected_archive_sha256=archive_pin)

    def test_original_calibration_archive_authenticates_exact_extraction_and_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            operation = Path(directory)
            contents = {name: b"{}\n" for name in release.EXPORT_FILES
                        if name not in ("export-manifest.json", "public-output.sha256")}
            manifest = {"files_sha256": {name: release.sha(raw) for name, raw in contents.items()}}
            contents["export-manifest.json"] = release.json_bytes(manifest)
            contents["public-output.sha256"] = "".join(
                release.sha(contents[name]) + "  " + name + "\n" for name in sorted(contents)).encode()
            for name, raw in contents.items():
                put(operation / "export" / name, raw)
            def archive_bytes():
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                    directory_entry = tarfile.TarInfo("calibration/")
                    directory_entry.type, directory_entry.mode = tarfile.DIRTYPE, 0o700
                    archive.addfile(directory_entry)
                    for name, raw in sorted(contents.items()):
                        entry = tarfile.TarInfo(name)
                        entry.mode, entry.size = 0o664, len(raw)
                        archive.addfile(entry, io.BytesIO(raw))
                return buffer.getvalue()
            raw = archive_bytes()
            put(operation / "public-export.tar", raw)
            with patch.object(release, "CAL_ARCHIVE_SHA256", release.sha(raw)):
                actual, actual_manifest, size = release._calibration_archive(operation)
                self.assertEqual(actual, contents)
                self.assertEqual(actual_manifest, manifest)
                self.assertEqual(size, len(raw))
                put(operation / "export" / "ops-status.json", b'{"tampered":true}\n')
                with self.assertRaises(ValueError):
                    release._calibration_archive(operation)
                put(operation / "export" / "ops-status.json", contents["ops-status.json"])
                (operation / "export" / "extra-directory").mkdir()
                with self.assertRaises(ValueError):
                    release._calibration_archive(operation)
                (operation / "export" / "extra-directory").rmdir()
            # Even an independently authenticated archive is rejected if its own
            # preserved inventory and actual bytes disagree.
            contents["ops-status.json"] = b'{"changed-without-inventory":true}\n'
            put(operation / "export" / "ops-status.json", contents["ops-status.json"])
            raw = archive_bytes()
            put(operation / "public-export.tar", raw)
            with patch.object(release, "CAL_ARCHIVE_SHA256", release.sha(raw)):
                with self.assertRaises(ValueError):
                    release._calibration_archive(operation)


if __name__ == "__main__":
    unittest.main()
