"""Public-mirror integrity and a tiny CPU tokenizer regression; no study runs."""
from __future__ import annotations

from contextlib import ExitStack
import gzip
import importlib.machinery
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

_STAGE = Path(__file__).absolute().parent
_spec = importlib.util.spec_from_file_location("score_release_tests", _STAGE / "release.py")
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def put(path, raw, permissions=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.chmod(permissions)


# This is a wholly synthetic source provider. It only implements the pinned
# helper interface for archive/install tests; actual package shadowing and
# preauthentication ordering are exercised separately below.
HELPER = b'''from pathlib import Path
import hashlib

def verify_runtime(root, plan):
    if (root / ".venv/version").read_text() != plan["dependency_pins"]["python"]:
        raise ValueError("interpreter mismatch")

def _tokenizer_paths(model):
    return {"tokenizer.json": (Path(__file__).parents[1] / "tokenizer/tokenizer.json", None)}

def _tokenizer_hash(path, expected):
    return hashlib.sha256(path.read_bytes()).hexdigest()
'''
BUILDER = b'''from pathlib import Path

FILES = {"panel.json": b'{"synthetic_panel":true}\\n',
         "stimuli.jsonl": b'{"synthetic_selected_source":true}\\n',
         "contexts.jsonl": b'{"synthetic_rendered_context":true}\\n',
         "diagnostic-plan.json": b'{"synthetic_diagnostics":true}\\n'}

def build_inputs(root, destination):
    assert (root / "public-builder-input.txt").read_bytes() == b"public synthetic input"
    for name, raw in FILES.items():
        with (destination / name).open("xb") as handle:
            handle.write(raw)

def validate_inputs(directory, *, root):
    for name, raw in FILES.items():
        if (directory / name).read_bytes() != raw:
            raise ValueError("synthetic reconstruction mismatch")
    return {}, [], {}
'''
PANEL = b'{"synthetic_panel":true}\n'


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="score-release-test-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "controller"
        self.root.mkdir()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ))
        self.stack.enter_context(patch.object(sys, "dont_write_bytecode", sys.dont_write_bytecode))
        self.stack.enter_context(patch.object(release, "_CPU_GUARD_INSTALLED", False))
        loaded = {name: module for name, module in tuple(sys.modules.items())
                  if name in ("exp02", "torch") or name.startswith(("exp02.", "torch."))}
        def restore_modules():
            for name in tuple(sys.modules):
                if name in ("exp02", "torch") or name.startswith(("exp02.", "torch.")):
                    sys.modules.pop(name)
            sys.modules.update(loaded)
        self.addCleanup(restore_modules)
        for name in loaded:
            sys.modules.pop(name)
        self.dependencies = {
            release.HELPER_PATH: release.sha(HELPER),
            "src/exp02/__init__.py": release.sha(b""),
            "requirements.txt": release.sha(b"synthetic-package==1\n"),
            "pyproject.toml": release.sha(b"# synthetic public project\n"),
        }
        self.tokenizers = {"qwen": {"hf_id": "synthetic/model", "revision": "synthetic-revision",
                                   "files": {"tokenizer.json": release.sha(b"synthetic tokenizer")}}}
        for name, value in (("EXTERNAL_DEPENDENCIES", self.dependencies),
                            ("HELPER_SHA256", release.sha(HELPER)),
                            ("TOKENIZER_DEPENDENCIES", self.tokenizers),
                            ("PANEL_SHA256", release.sha(PANEL))):
            self.stack.enter_context(patch.object(release, name, value))
        # Package provenance uses a dedicated synthetic distribution fixture in
        # its own tests; the remaining runtime/source/cache checks are real here.
        self.stack.enter_context(patch.object(release, "_distribution_origins"))
        self.fixture_dependencies(self.root)
        for name in release.SOURCE_FILES:
            raw = BUILDER if name == "stimuli.py" else ("# synthetic public " + name + "\n").encode()
            put(self.root / release.RUN_ID / name, raw, release.mode(release.RUN_ID + "/" + name))
        put(self.root / "public-builder-input.txt", b"public synthetic input")
        self.stack.enter_context(patch.object(release, "_verify_controller_grade", return_value={}))
        self.stack.enter_context(patch.object(release, "_authenticate_controller", return_value={}))

    def fixture_dependencies(self, root):
        for name, raw in ((release.HELPER_PATH, HELPER), ("src/exp02/__init__.py", b""),
                          ("requirements.txt", b"synthetic-package==1\n"),
                          ("pyproject.toml", b"# synthetic public project\n"),
                          (".venv/version", b"3.13.13"),
                          ("tokenizer/tokenizer.json", b"synthetic tokenizer")):
            put(root / name, raw)

    def prepare(self, root=None, output_root=None):
        return release.prepare(root or self.root, output_root=output_root)

    def pins(self, receipt):
        return {"expected_stage_sha256": receipt["stage_sha256"],
                "expected_archive_sha256": receipt["archive_sha256"]}

    def archive(self, root=None):
        return (root or self.root) / release.RUN_ID / "handoff.tar.gz"

    def test_disposable_prepare_is_identical_and_never_copies_private_or_old_runs(self):
        put(self.root / "data/private-tests.json", b"PRIVATE SENTINEL")
        put(self.root / "runs/old/scores.jsonl", b"OLD SCIENTIFIC SCORE SENTINEL")
        put(self.root / release.RUN_ID / "test_release.py", b"controller-only test sentinel")
        mirror = self.base / "disposable"
        mirror.mkdir()
        old_umask = os.umask(0o077)
        try:
            disposable = self.prepare(output_root=mirror)
        finally:
            os.umask(old_umask)
        self.assertFalse((self.root / release.FREEZE_PATH).exists())
        original = self.prepare()
        self.assertEqual(disposable, original)
        self.assertEqual(self.archive(mirror).read_bytes(), self.archive().read_bytes())
        with tarfile.open(self.archive(), "r:gz") as archive:
            members = archive.getmembers()
        self.assertEqual([member.name for member in members], sorted(release.PAYLOAD))
        self.assertTrue(all(member.type == tarfile.REGTYPE for member in members))
        self.assertEqual({path.name for path in (mirror / release.RUN_ID).iterdir()},
                         set(release.SOURCE_FILES) | set(release.PUBLICATIONS))
        portable = release.verify_payload(mirror, original["stage_sha256"])
        self.assertEqual(portable["files"][release.RUN_ID + "/panel.json"]["sha256"], release.sha(PANEL))
        self.assertEqual(original["external_bootstrap_source_sha256"],
                         portable["files"][release.RUN_ID + "/release.py"]["sha256"])
        self.assertNotIn("release-receipt.json", {Path(name).name for name in release.PAYLOAD})

    def test_install_public_only_mirror_then_verify_without_controller_artifacts(self):
        receipt = self.prepare()
        host = self.base / "host"
        host.mkdir()
        self.fixture_dependencies(host)
        put(host / "tools/host-owned.json", b"host settings stay untouched")
        report = release.install(host, self.archive(), **self.pins(receipt))
        self.assertEqual(report["created_files"], len(release.PAYLOAD))
        self.assertEqual(release.load_freeze(host, receipt["stage_sha256"])["counts"], release.COUNTS)
        self.assertEqual((host / "tools/host-owned.json").read_bytes(), b"host settings stay untouched")
        self.assertFalse((host / release.GRADE_DIR).exists())
        self.assertFalse((host / "runs").exists())
        self.assertFalse((host / release.DATA_PATH).exists())
        self.assertEqual(release.install(host, self.archive(), **self.pins(receipt))["created_files"], 0)

    def test_tampered_payload_mode_pin_and_forged_backend_are_rejected(self):
        receipt = self.prepare()
        pin = receipt["stage_sha256"]
        path = self.root / release.RUN_ID / "checkpoint.py"
        original = path.read_bytes()
        put(path, original + b"# changed\n")
        with self.assertRaises(ValueError):
            release.verify_payload(self.root, pin)
        put(path, original, 0o755)
        with self.assertRaises(ValueError):
            release.verify_payload(self.root, pin)
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            release.verify_payload(self.root, "0" * 64)
        freeze_path = self.root / release.FREEZE_PATH
        freeze = release.loads(freeze_path.read_bytes())
        freeze["numerical_policy"]["precision"] = "q8"
        forged = release.json_bytes(freeze)
        put(freeze_path, forged)
        with self.assertRaises(ValueError):
            release.verify_payload(self.root, release.sha(forged))

    def test_dependency_tokenizer_python_and_extra_source_drift_prevents_import(self):
        auth = {"external_dependencies_sha256": self.dependencies,
                "tokenizer_dependencies": self.tokenizers}
        put(self.root / "requirements.txt", b"spoofed-package==1\n")
        with patch.object(release, "_source_module") as importer:
            with self.assertRaises(ValueError):
                release.verify_dependencies(self.root, auth)
            importer.assert_not_called()
        put(self.root / "requirements.txt", b"synthetic-package==1\n")
        put(self.root / "tokenizer/tokenizer.json", b"wrong resolved cache bytes")
        with self.assertRaises(ValueError):
            release.verify_dependencies(self.root, auth)
        put(self.root / "tokenizer/tokenizer.json", b"synthetic tokenizer")
        put(self.root / ".venv/version", b"3.13.12")
        with self.assertRaises(ValueError):
            release.verify_dependencies(self.root, auth)
        put(self.root / ".venv/version", b"3.13.13")
        put(self.root / "src/exp02/extra.py", b"unapproved source")
        with self.assertRaises(ValueError):
            release.verify_dependencies(self.root, auth)

    def test_partial_publication_is_unusable_and_not_repaired(self):
        put(self.root / release.RUN_ID / "contexts.jsonl", b"retained partial")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertFalse((self.root / release.FREEZE_PATH).exists())
        mirror = self.base / "not-empty"
        mirror.mkdir()
        put(mirror / "sentinel", b"do not overwrite")
        with self.assertRaises(ValueError):
            self.prepare(output_root=mirror)
        self.assertEqual((mirror / "sentinel").read_bytes(), b"do not overwrite")

    def test_failed_final_write_never_publishes_a_usable_freeze(self):
        real_create = release.create
        def fail_receipt(path, raw, permissions=0o644):
            if Path(path).name == "release-receipt.json":
                raise OSError("synthetic interrupted publication")
            real_create(path, raw, permissions)
        with patch.object(release, "create", side_effect=fail_receipt):
            with self.assertRaises(OSError):
                self.prepare()
        self.assertTrue(self.archive().exists())
        self.assertFalse((self.root / release.FREEZE_PATH).exists())
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_install_refuses_partial_collision_symlink_and_hardlink(self):
        receipt = self.prepare()
        host = self.base / "host"
        host.mkdir()
        self.fixture_dependencies(host)
        stage = host / release.RUN_ID
        stage.mkdir()
        put(stage / "stimuli.py", b"partial unrelated destination")
        with self.assertRaises(FileExistsError):
            release.install(host, self.archive(), **self.pins(receipt))
        self.assertFalse((stage / "freeze.json").exists())
        other = self.base / "symlink-host"
        other.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            release.install(other, self.archive(), **self.pins(receipt))
        alias = self.base / "archive-hardlink.tar.gz"
        os.link(self.archive(), alias)
        with self.assertRaises(ValueError):
            release.inspect_archive(alias, **self.pins(receipt))

    def malicious_archive(self, receipt, mutator):
        _, contents = release.inspect_archive(self.archive(), **self.pins(receipt))
        target = io.BytesIO()
        with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                for index, (name, raw) in enumerate(sorted(contents.items())):
                    member = tarfile.TarInfo(name)
                    member.size, member.mode = len(raw), release.mode(name)
                    mutator(archive, index, member, raw)
        path = self.base / "malicious.tar.gz"
        put(path, target.getvalue())
        return path, release.sha(target.getvalue())

    def test_archive_traversal_duplicates_links_modes_and_forbidden_files(self):
        receipt = self.prepare()
        def mutate(kind):
            def apply(archive, index, member, raw):
                if index == 0:
                    if kind == "traversal":
                        member.name = "../escape"
                    elif kind == "absolute":
                        member.name = "/escape"
                    elif kind == "backslash":
                        member.name = "folder\\escape"
                    elif kind == "symlink":
                        member.type, member.linkname, member.size = tarfile.SYMTYPE, "/escape", 0
                    elif kind == "hardlink":
                        member.type, member.linkname, member.size = tarfile.LNKTYPE, "escape", 0
                    elif kind == "mode":
                        member.mode = 0o777
                    elif kind == "private":
                        member.name = "data/private-tests.json"
                    elif kind == "oversized":
                        member.size = release.MAX_MEMBER + 1
                        # A malformed header alone must be refused before reading.
                        archive.fileobj.write(member.tobuf(format=tarfile.USTAR_FORMAT))
                        return
                    if kind == "duplicate":
                        archive.addfile(member, io.BytesIO(raw))
                archive.addfile(member, io.BytesIO(raw) if member.isfile() else None)
            return apply
        for kind in ("traversal", "absolute", "backslash", "symlink", "hardlink", "mode", "private", "duplicate", "oversized"):
            with self.subTest(kind=kind):
                path, archive_pin = self.malicious_archive(receipt, mutate(kind))
                with self.assertRaises((ValueError, tarfile.TarError)):
                    release.inspect_archive(path, expected_stage_sha256=receipt["stage_sha256"],
                                            expected_archive_sha256=archive_pin)

    def test_archive_pin_mismatch_and_duplicate_json_are_refused(self):
        receipt = self.prepare()
        with self.assertRaises(ValueError):
            release.inspect_archive(self.archive(), expected_stage_sha256=receipt["stage_sha256"],
                                    expected_archive_sha256="0" * 64)
        with self.assertRaises(ValueError):
            release.loads(b'{"sha256":"first","sha256":"second"}')
        with self.assertRaises(ValueError):
            release.loads(b'{"value":NaN}')

    def test_archive_expansion_bound_applies_before_tar_iteration(self):
        path = self.base / "bomb.tar.gz"
        raw = gzip.compress(b"x" * 8192, mtime=0)
        put(path, raw)
        with patch.object(release, "MAX_EXPANDED", 1024):
            with self.assertRaises(ValueError):
                release.inspect_archive(path, expected_stage_sha256="0" * 64,
                                        expected_archive_sha256=release.sha(raw))

    def test_prepare_authenticates_controller_before_candidate_builder_import(self):
        with patch.object(release, "_verify_controller_grade", side_effect=ValueError("pin mismatch")), \
             patch.object(release, "_source_module", wraps=release._source_module) as importer:
            with self.assertRaises(ValueError):
                self.prepare()
        self.assertEqual([call.args[0].name for call in importer.call_args_list], ["release.py"])
        self.assertFalse((self.root / release.FREEZE_PATH).exists())

    def test_grade_action_is_only_verify_and_requires_both_independent_pins(self):
        panel = {"scoring": {"synthetic": True}}
        result = {"action": "verify", "status": "complete", "stage_sha256": release.GRADE_INPUT_SHA256,
                  "result_sha256": release.GRADE_RESULT_SHA256, "panel_sha256": release.PANEL_SHA256,
                  "candidate_execution_performed": False, "Q": release.COUNTS["selected_problems"],
                  "n_pairs": release.COUNTS["selected_pairs"], "scoring": panel["scoring"]}
        verified = subprocess.CompletedProcess([], 0, release.json_bytes(result), b"")
        with patch.object(release, "_authenticate_controller", return_value=panel) as auth, \
             patch.object(release.subprocess, "run", return_value=verified) as runner:
            # setUp replaces this entrypoint to keep all preparation synthetic.
            method = _REAL_VERIFY_CONTROLLER_GRADE
            self.assertEqual(method(self.root), panel)
        command = runner.call_args.args[0]
        self.assertIn("--verify", command)
        self.assertNotIn("--grade", command)
        self.assertEqual(command[command.index("--expect-stage-sha256") + 1], release.GRADE_INPUT_SHA256)
        self.assertEqual(command[command.index("--expect-result-sha256") + 1], release.GRADE_RESULT_SHA256)
        self.assertEqual(runner.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(auth.call_count, 2)
        result["candidate_execution_performed"] = True
        with patch.object(release, "_authenticate_controller", return_value=panel), \
             patch.object(release.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, release.json_bytes(result), b"")):
            with self.assertRaises(ValueError):
                method(self.root)

    def test_original_controller_grade_panel_exposure_and_data_paths_are_pinned(self):
        audit = {"overlap": [], "synthetic_identifier_audit": True}
        dataset = {
            "protocol_sha256": release.sha(b"synthetic protocol"),
            "dependency_pins": {"requirements_sha256": self.dependencies["requirements.txt"]},
            "source": {"v2_problems_sha256": release.sha(b"synthetic raw original"),
                       "v2_summary_sha256": release.sha(b"synthetic summary")},
            "exposure_audit": audit,
            "problem_ids": [f"synthetic-{index:02}" for index in range(59)],
        }
        sources = {name: release.sha(("synthetic source " + name).encode())
                   for name in ("grade_b.py", "intake.py", "selection.py")}
        inputs_raw = release.json_bytes({"sources_sha256": sources})
        panel_raw = release.json_bytes({
            "status": "complete", "stage_sha256": release.sha(inputs_raw),
            "Q": 29, "n_pairs": 126, "downstream_authorized": False,
        })
        result_raw = b'{"synthetic_aggregate_result":true}\n'
        receipt_raw = release.json_bytes({
            "status": "complete", "stage_sha256": release.sha(inputs_raw),
            "result_sha256": release.sha(result_raw), "panel_sha256": release.sha(panel_raw),
        })
        a_helpers = {"replication-final-code-grade-a-v1/" + name: release.sha(b"synthetic A helper")
                     for name in ("grade_a.py", "private_suites.py")}
        files = {
            release.GRADE_DIR + "/inputs.json": inputs_raw,
            release.GRADE_DIR + "/panel.json": panel_raw,
            release.GRADE_DIR + "/result.json": result_raw,
            release.GRADE_DIR + "/result-receipt.json": receipt_raw,
            release.B_RUN_ID + "/plan.json": b"synthetic plan",
            release.X_RUN_ID + "/PROTOCOL.md": b"synthetic protocol",
            release.X_EXPORT + "/dataset.json": release.json_bytes(dataset),
            release.X_EXPORT + "/roster.json": b"synthetic roster",
            release.X_EXPORT + "/public_problems.jsonl": b"synthetic public statements\n",
            release.DATA_PATH: b"synthetic raw original",
            release.SUMMARY_PATH: b"synthetic summary",
        }
        files.update({release.GRADE_DIR + "/" + name: ("synthetic source " + name).encode()
                      for name in sources})
        files.update({name: b"synthetic A helper" for name in a_helpers})
        pins = {
            "GRADER_SHA256": sources, "A_HELPERS": a_helpers,
            "GRADE_INPUT_SHA256": release.sha(inputs_raw), "PANEL_SHA256": release.sha(panel_raw),
            "GRADE_RESULT_SHA256": release.sha(result_raw), "GRADE_RECEIPT_SHA256": release.sha(receipt_raw),
            "B_PLAN_SHA256": release.sha(b"synthetic plan"),
            "PROTOCOL_SHA256": release.sha(b"synthetic protocol"),
            "DATASET_SHA256": release.sha(release.json_bytes(dataset)),
            "ROSTER_SHA256": release.sha(b"synthetic roster"),
            "PUBLIC_SHA256": release.sha(b"synthetic public statements\n"),
            "DATA_SHA256": release.sha(b"synthetic raw original"),
            "SUMMARY_SHA256": release.sha(b"synthetic summary"),
            "EXPOSURE_AUDIT_SHA256": release.sha(release.json_bytes(audit)),
        }
        with ExitStack() as stack:
            for name, value in pins.items():
                stack.enter_context(patch.object(release, name, value))
            for name, raw in files.items():
                put(self.root / name, raw)
            self.assertEqual(_REAL_AUTHENTICATE_CONTROLLER(self.root)["Q"], 29)
            for name in (release.GRADE_DIR + "/grade_b.py", release.GRADE_DIR + "/panel.json",
                         release.GRADE_DIR + "/result-receipt.json", release.GRADE_DIR + "/inputs.json",
                         release.X_EXPORT + "/dataset.json", release.DATA_PATH):
                with self.subTest(path=name):
                    put(self.root / name, files[name] + b"tampered")
                    with self.assertRaises(ValueError):
                        _REAL_AUTHENTICATE_CONTROLLER(self.root)
                    put(self.root / name, files[name])

    def test_cpu_guard_is_real_import_veto_and_refuses_preloaded_or_foreign_backend(self):
        with patch.dict(sys.modules, {"torch": ModuleType("torch")}):
            with self.assertRaises(ValueError):
                release.install_cpu_guard()
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(ValueError):
                release.install_cpu_guard()
        release.install_cpu_guard()
        with self.assertRaises(ModuleNotFoundError):
            __import__("torch")
        release.install_cpu_guard()
        with patch.dict(sys.modules, {"torch.foreign": ModuleType("torch.foreign")}):
            with self.assertRaises(ValueError):
                release.install_cpu_guard()


_REAL_VERIFY_CONTROLLER_GRADE = release._verify_controller_grade
_REAL_DISTRIBUTION_ORIGINS = release._distribution_origins
_REAL_AUTHENTICATE_CONTROLLER = release._authenticate_controller


class DistributionOriginTests(unittest.TestCase):
    def test_same_version_spoof_package_outside_installed_distribution_is_refused(self):
        with tempfile.TemporaryDirectory(prefix="score-package-origin-") as directory:
            root = Path(directory)
            expected = root / ".venv/lib/site-packages/torch/__init__.py"
            spoof = root / "torch/__init__.py"
            put(expected, b"# synthetic installed package")
            put(spoof, b"# same metadata, different backend")
            dist = SimpleNamespace(locate_file=lambda _: expected)
            spec = importlib.machinery.ModuleSpec("torch", loader=None, origin=str(spoof))
            with patch.object(release.importlib.metadata, "distribution", return_value=dist), \
                 patch.object(release.importlib.machinery.PathFinder, "find_spec", return_value=spec):
                with self.assertRaises(ValueError):
                    _REAL_DISTRIBUTION_ORIGINS(root)


class CpuTokenizerTests(unittest.TestCase):
    def test_pinned_real_tokenizer_and_repeated_authentication_have_no_torch_runtime(self):
        root = _STAGE.parent
        executable = root / ".venv/bin/python"
        if not executable.is_file():
            self.skipTest("Requires the provisioned pinned offline tokenizer environment")
        program = r'''
import importlib.util, json, sys
from pathlib import Path
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("cpu_release_probe", root / "replication-final-code-score-v1/release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
auth = {"external_dependencies_sha256": release.EXTERNAL_DEPENDENCIES,
        "tokenizer_dependencies": release.TOKENIZER_DEPENDENCIES}
release.verify_dependencies(root, auth)
release.install_cpu_guard()
sys.path.insert(0, str(root / "src"))
from exp02 import chat
ids = chat.encode("qwen", "A")
release.verify_dependencies(root, auth)
print(json.dumps({"ids": ids, "torch_veto": "torch" in sys.modules and sys.modules["torch"] is None,
                  "torch_submodules": sorted(name for name in sys.modules if name.startswith("torch.")),
                  "repeated_authentication": True}))
'''
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           USE_TORCH="0", USE_TF="0", USE_FLAX="0", PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([str(executable), "-I", "-B", "-c", program, str(root)],
                                cwd=root, env=environment, capture_output=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
        self.assertEqual(release.loads(result.stdout), {
            "ids": [32], "torch_veto": True, "torch_submodules": [], "repeated_authentication": True,
        })


if __name__ == "__main__":
    unittest.main()
