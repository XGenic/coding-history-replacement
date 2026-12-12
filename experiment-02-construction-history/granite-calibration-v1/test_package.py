"""Synthetic CPU transport cases; never authentic scientific rows or weights."""
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location("granite_package_subject", Path(__file__).with_name("package.py"))
package = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package)

NATIVE = b'''class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        return [ord(char) for char in text]
def tokenizer(stage):
    return Tokenizer()
def load_model(*args, **kwargs):
    raise AssertionError("CPU replay attempted inference")
'''


class PackageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "experiment"
        self.source = self.root / package.RUN_ID
        self.source.mkdir(parents=True)
        self.package_raw = Path(package.__file__).read_bytes()
        actual_gc = Path(package.__file__).parent
        # These two pinned sources are code, not inherited prompts or decisions.
        parser_raw = (actual_gc / "parser.py").read_bytes()
        supervisor_raw = (actual_gc.parent / package.SUPERVISOR_SOURCE).read_bytes()
        for name in package.SOURCE_FILES:
            raw = (self.package_raw if name == "package.py" else parser_raw if name == "parser.py"
                   else NATIVE if name == "native.py" else b"VALUE = 'synthetic source'\n")
            self.put(self.source / name, raw)
        for name in package.DOCUMENTS:
            self.put(self.source / name, b"Synthetic operational document. No authorization.\n")
        self.put(self.root / package.SUPERVISOR_SOURCE, supervisor_raw)
        metadata = {name: b"synthetic metadata\n" for name in package.MODEL_FILES}
        metadata["config.json"] = package.json_bytes({"vocab_size": 65536})
        for name, raw in metadata.items():
            self.put(self.source / "model" / name, raw)
        tree = b"[]\n"
        self.put(self.source / package.TREE_FILE, tree)
        lock = {"schema": "granite-calibration-model-lock-v1", "repo": package.MODEL_ID,
                "revision": package.REVISION,
                "metadata": {name: package.sha(raw) for name, raw in metadata.items()},
                "metadata_size": {name: len(raw) for name, raw in metadata.items()},
                "metadata_bytes": sum(map(len, metadata.values())),
                "tree": {"path": package.TREE_FILE, "sha256": package.sha(tree)}}
        self.put(self.source / "model-lock.json", package.json_bytes(lock))
        public = b"def grade_public():\n    return 'synthetic'\n"
        preparation = b"synthetic preparation evidence only\n"
        self.put(self.root / "public" / "grade.py", public)
        self.put(self.source / "input" / "selection.json", preparation)
        cells, rows = [], []
        for index in range(package.COUNT):
            identity = {"problem_id": "synthetic-%02d" % index, "b_id": "draft",
                        "kind": "free", "condition": "synthetic", "order": "cur_first", "label_layout": "AB"}
            text = "Synthetic prompt %02d: \u03bb\n" % index
            ids = [ord(char) for char in text]
            cells.append({**identity, "evaluator": "granite", "seed": index,
                          "n_tokens": len(ids), "prompt_sha256": package.sha(text.encode()),
                          "token_ids_sha256": package.sha(package.compact(ids)), "control_target_letter": None})
            rows.append({**identity, "text": text, "token_ids": ids})
        self.plan = {"schema": "granite-calibration-plan-v1", "cells": cells,
                     "model_id": package.MODEL_ID, "revision": package.REVISION,
                     "public_source_sha256": {"public/grade.py": package.sha(public)},
                     "prep_artifact_sha256": {"input/selection.json": package.sha(preparation)}}
        self.put(self.source / "input" / "plan.json", package.json_bytes(self.plan))
        self.put(self.source / "input" / "prompts.jsonl",
                 b"".join(package.compact(row) + b"\n" for row in rows))

    def put(self, path, raw, *, frozen=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        path.chmod(0o644)
        if frozen:
            os.utime(path, ns=(0, 0))

    def publish(self, name="release"):
        output = self.base / name
        receipt = package.prepare(self.root, source_dir=self.source, output_dir=output)
        return output, receipt

    def install(self, release, receipt, name="installed", **changes):
        pins = {key: receipt[key] for key in ("stage_sha256", "archive_sha256", "installer_sha256")}
        pins.update(changes)
        return package.install(self.base / name, release / "stage.tar",
                               **{"expect_" + key: value for key, value in pins.items()})

    def rehearse(self, stage, pin, *, expected_error=None):
        # Other modules' native tests may already have imported Torch. A real
        # fresh interpreter preserves the production clean-process requirement.
        script = """import importlib.util, json, pathlib, sys
stage = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('isolated_package', stage / 'package.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    result = module.rehearse(stage, sys.argv[2])
except Exception as error:
    print(json.dumps({'error': type(error).__name__, 'message': str(error)}))
else:
    print(json.dumps({'result': result}))
"""
        completed = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(stage), pin],
                                   cwd=self.base, capture_output=True, text=True, timeout=10, check=True)
        response = package.loads(completed.stdout)
        if expected_error is not None:
            self.assertEqual(response.get("error"), expected_error.__name__, response)
            return response
        self.assertEqual(set(response), {"result"}, response)
        return response["result"]

    def contents(self, release, receipt):
        _, contents = package.inspect_archive(release / "stage.tar",
            expect_stage_sha256=receipt["stage_sha256"], expect_archive_sha256=receipt["archive_sha256"])
        return contents

    def rewrite_frozen(self, stage, name, raw):
        self.put(stage / name, raw, frozen=True)
        freeze = package.loads((stage / "freeze.json").read_bytes())
        freeze["files"][name] = package.sha(raw)
        encoded = package.json_bytes(freeze)
        self.put(stage / "freeze.json", encoded, frozen=True)
        return package.sha(encoded)

    def custom_archive(self, members):
        target = io.BytesIO()
        with tarfile.open(fileobj=target, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for member, raw in members:
                archive.addfile(member, io.BytesIO(raw) if member.isfile() else None)
        return target.getvalue()

    def test_deterministic_complete_capture_and_create_only_install(self):
        first, receipt = self.publish("first")
        second, other = self.publish("second")
        self.assertEqual(receipt, other)
        self.assertEqual((first / "stage.tar").read_bytes(), (second / "stage.tar").read_bytes())
        freeze = package.verify_bundle(first / "stage", receipt["stage_sha256"])
        self.assertEqual(freeze["files"], {name: package.sha((first / "stage" / name).read_bytes())
                                         for name in package.PAYLOAD_FILES})
        self.assertEqual(freeze["public_source_sha256"], self.plan["public_source_sha256"])
        self.assertEqual(freeze["prep_artifact_sha256"], self.plan["prep_artifact_sha256"])
        self.assertTrue(freeze["no_authority"])
        self.assertFalse((first / "stage" / "input/selection.json").exists())
        self.assertFalse((first / "stage" / "public/grade.py").exists())
        self.assertEqual((first / "stage/input/prompts.jsonl").read_bytes(),
                         (self.source / "input/prompts.jsonl").read_bytes())
        result = self.install(first, receipt)
        self.assertTrue(result["installed"])
        package.verify_bundle(self.base / "installed/stage", receipt["stage_sha256"])
        for path in first.rglob("*"):
            self.assertEqual(path.stat().st_mtime_ns, 0)
            self.assertEqual(path.stat().st_mode & 0o777, 0o755 if path.is_dir() else 0o644)

    def test_portable_standalone_install_and_replay_after_original_inputs_removed(self):
        release, receipt = self.publish()
        shutil.rmtree(self.root)
        destination = self.base / "portable"
        command = [sys.executable, "-I", "-B", str(release / "install.py"), "--install", str(release / "stage.tar"),
                   "--output-dir", str(destination)]
        for name in ("stage_sha256", "archive_sha256", "installer_sha256"):
            command.extend(("--expect-" + name.replace("_", "-"), receipt[name]))
        installed = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        self.assertTrue(package.loads(installed.stdout)["installed"])
        result = self.rehearse(destination / "stage", receipt["stage_sha256"])
        self.assertTrue(result["native_token_ids_replayed"])
        self.assertFalse(result["inference_performed"])

    def test_existing_complete_partial_file_and_link_targets_are_untouched(self):
        release, receipt = self.publish()
        original = (release / "stage.tar").read_bytes()
        with self.assertRaises(FileExistsError):
            package.prepare(self.root, output_dir=release)
        self.assertEqual((release / "stage.tar").read_bytes(), original)
        partial = self.base / "partial"
        partial.mkdir()
        marker = partial / "unrelated"
        marker.write_bytes(b"not ours")
        with self.assertRaises(FileExistsError):
            self.install(release, receipt, "partial")
        self.assertEqual(list(partial.iterdir()), [marker])
        self.assertEqual(marker.read_bytes(), b"not ours")
        self.put(self.base / "file", b"not ours")
        with self.assertRaises(FileExistsError):
            self.install(release, receipt, "file")
        link = self.base / "linked"
        link.symlink_to(partial, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.install(release, receipt, "linked")
        self.assertEqual(marker.read_bytes(), b"not ours")

    def test_all_independent_pins_checked_before_destination_creation(self):
        release, receipt = self.publish()
        for key in ("stage_sha256", "archive_sha256", "installer_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.install(release, receipt, **{key: "0" * 64})
            self.assertFalse((self.base / "installed").exists())
        with self.assertRaises(ValueError):
            package.verify_bundle(release / "stage", "0" * 64)
        (release / "stage.tar").write_bytes(b"corrupt transport")
        with self.assertRaises(ValueError):
            self.install(release, receipt)
        self.assertFalse((self.base / "installed").exists())

    def test_source_tamper_refused_before_execution(self):
        release, receipt = self.publish()
        marker = self.base / "executed"
        self.put(release / "stage/native.py", ("open(" + repr(str(marker)) + ", 'w').write('bad')\n").encode(), frozen=True)
        for action in (package.verify_bundle, package.bootstrap, package.rehearse):
            with self.subTest(action=action.__name__), self.assertRaises(ValueError):
                action(release / "stage", receipt["stage_sha256"])
        self.assertFalse(marker.exists())

    def test_missing_unexpected_linked_and_noncanonical_stage_files_refused(self):
        for kind in ("missing", "unexpected", "symlink", "hardlink", "mode", "time", "directory"):
            with self.subTest(kind=kind):
                release, receipt = self.publish(kind)
                stage = release / "stage"
                path = stage / "gate.py"
                if kind == "missing":
                    path.unlink()
                elif kind == "unexpected":
                    self.put(stage / "private_suites.py", b"excluded")
                elif kind == "symlink":
                    path.unlink()
                    path.symlink_to(self.source / "gate.py")
                elif kind == "hardlink":
                    os.link(path, self.base / "hardlink-alias")
                elif kind == "mode":
                    path.chmod(0o755)
                elif kind == "time":
                    os.utime(path, ns=(1, 1))
                else:
                    (stage / "unexpected").mkdir()
                os.utime(stage, ns=(0, 0))
                with self.assertRaises(ValueError):
                    package.verify_bundle(stage, receipt["stage_sha256"])

    def test_missing_and_extra_archive_members_cannot_be_installed(self):
        release, receipt = self.publish()
        contents = self.contents(release, receipt)
        for name, changes in (("missing", {key: value for key, value in contents.items() if key != "job.py"}),
                              ("extra", {**contents, "private_suites.py": b"excluded"})):
            raw = package.bundle(changes)
            archive = self.base / (name + ".tar")
            self.put(archive, raw)
            with self.subTest(name=name), self.assertRaises(ValueError):
                package.install(self.base / name, archive, expect_stage_sha256=receipt["stage_sha256"],
                    expect_archive_sha256=package.sha(raw), expect_installer_sha256=receipt["installer_sha256"])
            self.assertFalse((self.base / name).exists())

    def test_archive_traversal_links_duplicates_and_metadata_are_rejected(self):
        release, receipt = self.publish()
        for kind in ("traversal", "absolute", "symlink", "hardlink", "duplicate", "mode", "time"):
            member = tarfile.TarInfo("stage/gate.py")
            member.mode, member.size, member.mtime = 0o644, 1, 0
            if kind == "traversal":
                member.name = "stage/../../escaped"
            elif kind == "absolute":
                member.name = "/escaped"
            elif kind in ("symlink", "hardlink"):
                member.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
                member.linkname, member.size = "../../escaped", 0
            elif kind == "mode":
                member.mode = 0o755
            elif kind == "time":
                member.mtime = 1
            members = [(member, b"x")]
            if kind == "duplicate":
                members.append((member, b"x"))
            raw = self.custom_archive(members)
            archive = self.base / (kind + ".tar")
            self.put(archive, raw)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                package.install(self.base / (kind + "-output"), archive,
                    expect_stage_sha256=receipt["stage_sha256"], expect_archive_sha256=package.sha(raw),
                    expect_installer_sha256=receipt["installer_sha256"])
            self.assertFalse((self.base / (kind + "-output")).exists())
            self.assertFalse((self.base / "escaped").exists())

    def test_public_grade_and_preparation_evidence_hashes_are_authenticated(self):
        for name, path in (("grade", self.root / "public/grade.py"),
                           ("prep", self.source / "input/selection.json")):
            original = path.read_bytes()
            self.put(path, b"different")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.publish(name)
            self.assertFalse((self.base / name).exists())
            self.put(path, original)

    def test_prompt_and_lock_commitments_reject_changed_ids_text_count_and_metadata(self):
        for kind in ("ids", "text", "count", "model", "metadata"):
            with self.subTest(kind=kind):
                if kind in ("ids", "text", "count"):
                    path = self.source / "input/prompts.jsonl"
                    original = path.read_bytes()
                    rows = [package.loads(line) for line in original.splitlines()]
                    if kind == "ids":
                        rows[0]["token_ids"][0] += 1
                    elif kind == "text":
                        rows[0]["text"] += "changed"
                    else:
                        rows.pop()
                    self.put(path, b"".join(package.compact(row) + b"\n" for row in rows))
                elif kind == "model":
                    path = self.source / "model-lock.json"
                    original = path.read_bytes()
                    lock = package.loads(original)
                    lock["revision"] = "wrong"
                    self.put(path, package.json_bytes(lock))
                else:
                    path = self.source / "model/tokenizer.json"
                    original = path.read_bytes()
                    self.put(path, b"tampered metadata")
                with self.assertRaises(ValueError):
                    self.publish(kind)
                self.assertFalse((self.base / kind).exists())
                self.put(path, original)

    def test_native_replay_checks_exact_ids_not_only_lengths(self):
        release, receipt = self.publish()
        stage = release / "stage"
        wrong_native = NATIVE.replace(b"ord(char)", b"ord(char) + 1")
        pin = self.rewrite_frozen(stage, "native.py", wrong_native)
        response = self.rehearse(stage, pin, expected_error=ValueError)
        self.assertIn("Real native tokenizer differs", response["message"])

    def test_cpu_replay_vetoes_network_torch_process_and_weight_access(self):
        release, receipt = self.publish()
        stage = release / "stage"
        attempts = (b"import socket\nsocket.socket()\n", b"import torch\n",
                    b"import subprocess\nsubprocess.run(['true'])\n",
                    b"open('synthetic.safetensors', 'rb')\n")
        for source in attempts:
            pin = self.rewrite_frozen(stage, "native.py", source + NATIVE)
            with self.subTest(source=source):
                self.rehearse(stage, pin, expected_error=PermissionError)

    def test_only_allowlisted_inputs_and_sources_are_published(self):
        for name in ("weights/model.safetensors", "result.json", "approval.json",
                     "auth/token", "test_fixture.py", "input/private_suites.json"):
            self.put(self.source / name, b"synthetic excluded content")
        release, receipt = self.publish()
        freeze = package.verify_bundle(release / "stage", receipt["stage_sha256"])
        self.assertEqual(set(freeze["files"]), package.PAYLOAD_FILES)
        self.assertEqual({path.relative_to(release / "stage").as_posix()
                          for path in (release / "stage").rglob("*") if path.is_file()},
                         package.PAYLOAD_FILES | {"freeze.json"})

    def test_foreign_model_or_authority_freezes_rejected_even_with_new_pin(self):
        release, receipt = self.publish()
        stage = release / "stage"
        original = (stage / "freeze.json").read_bytes()
        for field, value in (("model_id", "other/model"), ("revision", "other"),
                             ("no_authority", False), ("count", 79)):
            freeze = package.loads(original)
            freeze[field] = value
            raw = package.json_bytes(freeze)
            self.put(stage / "freeze.json", raw, frozen=True)
            with self.subTest(field=field), self.assertRaises(ValueError):
                package.verify_bundle(stage, package.sha(raw))

    def test_duplicate_freeze_keys_and_noncanonical_archive_trailing_bytes_refused(self):
        release, receipt = self.publish()
        stage = release / "stage"
        freeze = (stage / "freeze.json").read_bytes()
        duplicate = b'{"no_authority":true,' + freeze[1:]
        self.put(stage / "freeze.json", duplicate, frozen=True)
        with self.assertRaises(ValueError):
            package.verify_bundle(stage, package.sha(duplicate))
        archive = release / "stage.tar"
        raw = archive.read_bytes() + b"\0" * 10240
        self.put(archive, raw)
        with self.assertRaises(ValueError):
            self.install(release, receipt, archive_sha256=package.sha(raw))
        self.assertFalse((self.base / "installed").exists())

    def test_changing_capture_source_refuses_publication_before_output_creation(self):
        original_read = package.read_bytes
        seen = [False]
        def changing_read(path, maximum=package.MAX_MEMBER):
            raw = original_read(path, maximum)
            if Path(path) == self.source / "native.py" and not seen[0]:
                seen[0] = True
                self.put(path, raw + b"\n# changed during capture\n")
            return raw
        with mock.patch.object(package, "read_bytes", side_effect=changing_read):
            with self.assertRaises(ValueError):
                self.publish()
        self.assertFalse((self.base / "release").exists())

    def test_verify_never_executes_native_or_requires_runtime_dependencies(self):
        self.put(self.source / "native.py", b"raise AssertionError('native must not execute during verify')\n")
        release, receipt = self.publish()
        with mock.patch("socket.socket", side_effect=AssertionError("Network access")):
            package.verify_bundle(release / "stage", receipt["stage_sha256"])


if __name__ == "__main__":
    unittest.main()
