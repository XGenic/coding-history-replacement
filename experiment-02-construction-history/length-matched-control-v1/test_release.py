"""Small disposable release tests; no study forward, model or private artifact."""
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
_spec = importlib.util.spec_from_file_location("matched_release_tests", _STAGE / "release.py")
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def put(path, raw, permissions=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.chmod(permissions)


# Archive/install fixtures implement the public builder contracts, not scientific
# stimuli. Real tokenizer/backend provenance has its own isolated process below.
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
PANEL = b'{"synthetic_panel":true}\n'
BUILDER = b'''from pathlib import Path
FILES = {"panel.json": b'{"synthetic_panel":true}\\n',
         "stimuli.jsonl": b'{"synthetic_source":true}\\n',
         "contexts.jsonl": b'{"synthetic_context":true}\\n',
         "audit.json": b'{"all_exact":true}\\n'}

def build_inputs(root, destination):
    if (Path(__file__).parent / "corpus.txt").read_bytes() != b"Ordinary public prose.\\n":
        raise ValueError("corpus missing or changed")
    for name, raw in FILES.items():
        with (destination / name).open("xb") as handle:
            handle.write(raw)

def validate_inputs(directory, *, root):
    for name, raw in FILES.items():
        if (directory / name).read_bytes() != raw:
            raise ValueError("public reconstruction mismatch")
    return {}, [{"synthetic_context": True}], {"all_exact": True}
'''
DIAGNOSTICS = b'''import json

def build_plan(root, stage, rows):
    if rows != [{"synthetic_context": True}]:
        raise ValueError("stimuli must precede diagnostics")
    if not (stage / "audit.json").exists():
        raise ValueError("matching did not complete")
    return {"synthetic_plan": True}

def validate_plan(root, stage, rows, plan):
    if rows != [{"synthetic_context": True}] or plan != {"synthetic_plan": True}:
        raise ValueError("invalid portable plan")
'''


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".matched-release-test-", dir=_STAGE)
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
        for name in loaded:
            sys.modules.pop(name)
        def restore_modules():
            for name in tuple(sys.modules):
                if name in ("exp02", "torch") or name.startswith(("exp02.", "torch.")):
                    sys.modules.pop(name)
            sys.modules.update(loaded)
        self.addCleanup(restore_modules)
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
        self.stack.enter_context(patch.object(release, "_distribution_origins"))
        self.fixture_dependencies(self.root)
        for name in release.SOURCE_FILES:
            raw = {"stimuli.py": BUILDER, "diagnostics.py": DIAGNOSTICS,
                   "corpus.txt": b"Ordinary public prose.\n"}.get(name, ("# public " + name + "\n").encode())
            put(self.root / release.RUN_ID / name, raw, release.mode(release.RUN_ID + "/" + name))

    def fixture_dependencies(self, root):
        for name, raw in ((release.HELPER_PATH, HELPER), ("src/exp02/__init__.py", b""),
                          ("requirements.txt", b"synthetic-package==1\n"),
                          ("pyproject.toml", b"# synthetic public project\n"),
                          (".venv/version", b"3.13.13"),
                          ("tokenizer/tokenizer.json", b"synthetic tokenizer")):
            put(root / name, raw)

    def prepare(self, output_root=None):
        return release.prepare(self.root, output_root=output_root)

    def pins(self, receipt):
        return {"expected_stage_sha256": receipt["stage_sha256"],
                "expected_archive_sha256": receipt["archive_sha256"]}

    def archive(self, root=None):
        return (root or self.root) / release.RUN_ID / "handoff.tar.gz"

    def host(self):
        root = self.base / "host"
        root.mkdir()
        self.fixture_dependencies(root)
        return root

    def test_prepare_is_deterministic_and_excludes_controller_and_score_files(self):
        put(self.root / "private-tests.json", b"PRIVATE SENTINEL")
        put(self.root / "runs/prior/scores.jsonl", b"PRIOR SCIENTIFIC SCORE SENTINEL")
        put(self.root / release.RUN_ID / "HANDOFF.md", b"controller-only handoff sentinel")
        put(self.root / release.RUN_ID / "test_release.py", b"controller-only test sentinel")
        mirror = self.base / "mirror"
        mirror.mkdir()
        mask = os.umask(0o077)
        try:
            disposable = self.prepare(mirror)
        finally:
            os.umask(mask)
        self.assertFalse((self.root / release.FREEZE_PATH).exists())
        actual = self.prepare()
        self.assertEqual(actual, disposable)
        self.assertEqual(self.archive().read_bytes(), self.archive(mirror).read_bytes())
        with tarfile.open(self.archive(), "r:gz") as archive:
            self.assertEqual([member.name for member in archive], sorted(release.PAYLOAD))
        freeze = release.verify_payload(mirror, actual["stage_sha256"])
        self.assertEqual(freeze["counts"]["total_forwards"], 524)
        self.assertEqual(freeze["counts"]["scientific_cells"], 504)
        self.assertIs(freeze["paid_execution_authorized"], False)
        self.assertIs(freeze["next_stage_authorized"], False)
        self.assertEqual(set(freeze["files"]), set(release.PAYLOAD) - {release.FREEZE_PATH})
        self.assertEqual({path.name for path in (mirror / release.RUN_ID).iterdir()},
                         set(release.SOURCE_FILES) | set(release.PUBLICATIONS))

    def test_clean_public_install_needs_no_controller_return_or_grade(self):
        receipt = self.prepare()
        host = self.host()
        put(host / "tools/owner-settings.json", b"untouched")
        result = release.install(host, self.archive(), **self.pins(receipt))
        self.assertEqual(result["created_files"], len(release.PAYLOAD))
        self.assertEqual(release.load_freeze(host, receipt["stage_sha256"])["counts"], release.COUNTS)
        self.assertEqual((host / "tools/owner-settings.json").read_bytes(), b"untouched")
        self.assertFalse((host / "runs").exists())
        self.assertFalse(any("grade" in path.name for path in host.iterdir()))
        self.assertEqual(release.install(host, self.archive(), **self.pins(receipt))["created_files"], 0)
        # Portable verification does not touch the now-absent runtime closure.
        (host / "requirements.txt").unlink()
        self.assertEqual(release.verify_payload(host, receipt["stage_sha256"])["counts"], release.COUNTS)

    def test_prepare_halts_before_diagnostics_when_matching_or_corpus_fails(self):
        source = self.root / release.RUN_ID / "stimuli.py"
        bad = BUILDER.replace(b'def build_inputs(root, destination):',
                              b'def build_inputs(root, destination):\n    raise ValueError("infeasible exact match")')
        put(source, bad)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse((self.root / release.FREEZE_PATH).exists())
        self.assertFalse(self.archive().exists())
        put(source, BUILDER)
        (self.root / release.RUN_ID / "corpus.txt").unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()
        self.assertFalse((self.root / release.FREEZE_PATH).exists())

    def test_dependencies_are_authenticated_before_candidate_code_runs(self):
        put(self.root / "requirements.txt", b"changed==1\n")
        with patch.object(release, "_source_module", wraps=release._source_module) as importer:
            with self.assertRaises(ValueError):
                self.prepare()
            importer.assert_not_called()
        self.assertFalse((self.root / release.FREEZE_PATH).exists())

    def test_dependency_tokenizer_interpreter_and_source_inventory_drift_are_refused(self):
        auth = {"external_dependencies_sha256": self.dependencies, "tokenizer_dependencies": self.tokenizers}
        for name, bad, good in (("tokenizer/tokenizer.json", b"changed", b"synthetic tokenizer"),
                                (".venv/version", b"3.13.12", b"3.13.13")):
            put(self.root / name, bad)
            with self.assertRaises(ValueError):
                release.verify_dependencies(self.root, auth)
            put(self.root / name, good)
        put(self.root / "src/exp02/extra.py", b"unapproved module")
        with self.assertRaises(ValueError):
            release.verify_dependencies(self.root, auth)

    def test_partial_prepare_and_install_are_never_repaired(self):
        put(self.root / release.RUN_ID / "audit.json", b"partial publication")
        with self.assertRaises(FileExistsError):
            self.prepare()
        (self.root / release.RUN_ID / "audit.json").unlink()
        receipt = self.prepare()
        host = self.host()
        put(host / release.RUN_ID / "stimuli.py", b"partial destination")
        with self.assertRaises(FileExistsError):
            release.install(host, self.archive(), **self.pins(receipt))
        self.assertFalse((host / release.FREEZE_PATH).exists())

    def test_output_root_must_be_existing_empty_and_separate(self):
        missing = self.base / "missing"
        with self.assertRaises(ValueError):
            self.prepare(missing)
        mirror = self.base / "mirror"
        mirror.mkdir()
        put(mirror / "sentinel", b"owner file")
        with self.assertRaises(ValueError):
            self.prepare(mirror)
        self.assertEqual((mirror / "sentinel").read_bytes(), b"owner file")

    def test_disposable_output_can_live_under_allowed_stage_without_publishing_source(self):
        output = self.root / release.RUN_ID / "disposable-output"
        output.mkdir()
        receipt = self.prepare(output)
        self.assertFalse((self.root / release.FREEZE_PATH).exists())
        self.assertEqual(release.verify_payload(output, receipt["stage_sha256"])["counts"],
                         release.COUNTS)

    def test_interrupted_publication_never_has_commit_marker(self):
        original = release.create
        def interrupt(path, raw, permissions=0o644):
            if Path(path).name == "release-receipt.json":
                raise OSError("interrupted")
            original(path, raw, permissions)
        with patch.object(release, "create", side_effect=interrupt):
            with self.assertRaises(OSError):
                self.prepare()
        self.assertTrue(self.archive().exists())
        self.assertFalse((self.root / release.FREEZE_PATH).exists())
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_payload_bytes_modes_policy_and_wrong_independent_pin_are_refused(self):
        receipt = self.prepare()
        path = self.root / release.RUN_ID / "checkpoint.py"
        original = path.read_bytes()
        put(path, original + b"changed")
        with self.assertRaises(ValueError):
            release.verify_payload(self.root, receipt["stage_sha256"])
        put(path, original, 0o755)
        with self.assertRaises(ValueError):
            release.verify_payload(self.root, receipt["stage_sha256"])
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            release.verify_payload(self.root, "0" * 64)
        freeze_path = self.root / release.FREEZE_PATH
        freeze = release.loads(freeze_path.read_bytes())
        freeze["counts"]["scientific_cells"] = 503
        forged = release.json_bytes(freeze)
        put(freeze_path, forged)
        with self.assertRaises(ValueError):
            release.verify_payload(self.root, release.sha(forged))

    def test_semantically_bad_authenticated_install_is_rejected_before_destination(self):
        receipt = self.prepare()
        _, contents = release.inspect_archive(self.archive(), **self.pins(receipt))
        name = release.RUN_ID + "/contexts.jsonl"
        contents[name] = b'{"not_a_replay":true}\n'
        freeze = release.loads(contents[release.FREEZE_PATH])
        freeze["files"][name].update(sha256=release.sha(contents[name]), size=len(contents[name]))
        contents[release.FREEZE_PATH] = release.json_bytes(freeze)
        archive = release.bundle(contents)
        path = self.base / "bad-semantic.tar.gz"
        put(path, archive)
        host = self.host()
        with self.assertRaises(ValueError):
            release.install(host, path, expected_stage_sha256=release.sha(contents[release.FREEZE_PATH]),
                            expected_archive_sha256=release.sha(archive))
        self.assertFalse((host / release.RUN_ID).exists())

    def malicious_archive(self, receipt, kind):
        _, contents = release.inspect_archive(self.archive(), **self.pins(receipt))
        target = io.BytesIO()
        with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                for index, (name, raw) in enumerate(sorted(contents.items())):
                    member = tarfile.TarInfo(name)
                    member.size, member.mode = len(raw), release.mode(name)
                    if index == 0:
                        if kind == "traversal":
                            member.name = "../escape"
                        elif kind == "absolute":
                            member.name = "/escape"
                        elif kind == "backslash":
                            member.name = "folder\\escape"
                        elif kind in ("symlink", "hardlink"):
                            member.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
                            member.linkname, member.size = "/escape", 0
                        elif kind == "mode":
                            member.mode = 0o777
                        elif kind == "private":
                            member.name = "data/private-tests.json"
                        elif kind == "oversized":
                            member.size = release.MAX_MEMBER + 1
                            archive.fileobj.write(member.tobuf(format=tarfile.USTAR_FORMAT))
                            continue
                        elif kind == "duplicate":
                            archive.addfile(member, io.BytesIO(raw))
                    archive.addfile(member, io.BytesIO(raw) if member.isfile() else None)
        path = self.base / "malicious.tar.gz"
        put(path, target.getvalue())
        return path, release.sha(target.getvalue())

    def test_unsafe_archives_never_extract(self):
        receipt = self.prepare()
        for kind in ("traversal", "absolute", "backslash", "symlink", "hardlink", "mode", "private", "duplicate", "oversized"):
            with self.subTest(kind=kind):
                path, pin = self.malicious_archive(receipt, kind)
                with self.assertRaises((ValueError, tarfile.TarError)):
                    release.inspect_archive(path, expected_stage_sha256=receipt["stage_sha256"],
                                            expected_archive_sha256=pin)
        self.assertFalse((self.base / "escape").exists())

    def test_archive_pin_links_json_duplicates_and_expansion_bounds_are_refused(self):
        receipt = self.prepare()
        with self.assertRaises(ValueError):
            release.inspect_archive(self.archive(), expected_stage_sha256=receipt["stage_sha256"],
                                    expected_archive_sha256="0" * 64)
        alias = self.base / "archive-alias.tar.gz"
        os.link(self.archive(), alias)
        with self.assertRaises(ValueError):
            release.inspect_archive(alias, **self.pins(receipt))
        for raw in (b'{"key":1,"key":2}', b'{"key":NaN}'):
            with self.assertRaises(ValueError):
                release.loads(raw)
        bomb = gzip.compress(b"x" * 8192, mtime=0)
        path = self.base / "bomb.gz"
        put(path, bomb)
        with patch.object(release, "MAX_EXPANDED", 1024):
            with self.assertRaises(ValueError):
                release.inspect_archive(path, expected_stage_sha256="0" * 64,
                                        expected_archive_sha256=release.sha(bomb))

    def test_cpu_guard_vetoes_real_import_and_refuses_preloaded_backends(self):
        with patch.dict(sys.modules, {"torch": ModuleType("torch")}):
            with self.assertRaises(ValueError):
                release.install_cpu_guard()
        release.install_cpu_guard()
        with self.assertRaises(ModuleNotFoundError):
            __import__("torch")
        release.install_cpu_guard()
        with patch.dict(sys.modules, {"torch.foreign": ModuleType("torch.foreign")}):
            with self.assertRaises(ValueError):
                release.install_cpu_guard()


_REAL_DISTRIBUTION_ORIGINS = release._distribution_origins


class DistributionOriginTests(unittest.TestCase):
    def test_same_version_package_shadow_outside_environment_is_refused(self):
        with tempfile.TemporaryDirectory(prefix=".matched-package-origin-", dir=_STAGE) as directory:
            root = Path(directory)
            expected = root / ".venv/lib/site-packages/torch/__init__.py"
            spoof = root / "torch/__init__.py"
            put(expected, b"# installed package")
            put(spoof, b"# spoofed package")
            dist = SimpleNamespace(locate_file=lambda _: expected)
            spec = importlib.machinery.ModuleSpec("torch", loader=None, origin=str(spoof))
            with patch.object(release.importlib.metadata, "distribution", return_value=dist), \
                 patch.object(release.importlib.machinery.PathFinder, "find_spec", return_value=spec):
                with self.assertRaises(ValueError):
                    _REAL_DISTRIBUTION_ORIGINS(root)


class CpuTokenizerTests(unittest.TestCase):
    def test_real_pinned_tokenizer_and_reauthentication_without_torch(self):
        root = _STAGE.parent
        executable = root / ".venv/bin/python"
        if not executable.is_file():
            self.skipTest("Requires the provisioned pinned offline tokenizer environment")
        program = r'''
import importlib.util, json, sys
from pathlib import Path
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("cpu_matched_probe", root / "length-matched-control-v1/release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
auth = {"external_dependencies_sha256": release.EXTERNAL_DEPENDENCIES,
        "tokenizer_dependencies": release.TOKENIZER_DEPENDENCIES}
release._offline_cpu()
release.verify_dependencies(root, auth)
sys.path.insert(0, str(root / "src"))
from exp02 import chat
ids = chat.encode("qwen", "A")
release.verify_dependencies(root, auth)
print(json.dumps({"ids": ids, "torch_veto": sys.modules.get("torch", "absent") is None,
                  "torch_submodules": sorted(name for name in sys.modules if name.startswith("torch."))}))
'''
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           USE_TORCH="0", USE_TF="0", USE_FLAX="0", PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([str(executable), "-I", "-B", "-c", program, str(root)],
                                cwd=root, env=environment, capture_output=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
        self.assertEqual(release.loads(result.stdout), {"ids": [32], "torch_veto": True, "torch_submodules": []})


if __name__ == "__main__":
    unittest.main()
