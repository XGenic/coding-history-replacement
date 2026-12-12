"""Tiny disposable package tests; no network, torch, model weights or GPU."""
from __future__ import annotations

from contextlib import ExitStack
import gzip
import importlib.machinery
import importlib.util
import io
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

_STAGE = Path(__file__).absolute().parent
_spec = importlib.util.spec_from_file_location("calibration_release_tests", _STAGE / "release.py")
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def put(path, raw, permissions=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.chmod(permissions)


def tiny_plan():
    rows = []
    for index, (layout, order, switch) in enumerate((
            ("AB", "cur_first", "B"), ("AB", "alt_first", "A"),
            ("BA", "cur_first", "A"), ("BA", "alt_first", "B"))):
        text = "tiny synthetic prompt " + str(index)
        rows.append({"problem_id": "synthetic-add-one", "label_layout": layout, "order": order,
                     "expected_switch_letter": switch, "minimum_conditional_switch_probability": 0.9,
                     "scientific": False, "text": text, "prompt_sha256": release.sha(text.encode())})
    for index, order in enumerate(("cur_first", "alt_first")):
        text = "tiny context byte fixture " + str(index)
        rows.append({"problem_id": "3411", "b_id": "s16", "condition": "neutral_full", "label_layout": "BA",
                     "order": order, "n_tokens": 14330, "scientific": True, "text": text,
                     "prompt_sha256": release.sha(text.encode())})
    return {"schema": release.RUN_ID + "-plan-v1", "parent_sha256": release.PARENT_SHA256,
            "cases": [{"kind": kind, "source_index": index,
                       "row": rows[index if kind == "synthetic" else 4 + index]}
                      for kind, index in release.SEQUENCE],
            "requirements": dict(release.REQUIREMENTS), "scientific_forwards": 0}


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ministral-release-test-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "controller"
        self.root.mkdir()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.plan = tiny_plan()
        self.policy = {"model": {"hf_id": release.HF_ID, "revision": release.REVISION},
                       "runtime": {"python": sys.version.split()[0], "versions": {}, "sources_sha256": {}},
                       "tokenizer": {"files": {}}}
        self.policy_raw = release.json_bytes(self.policy)
        self.stack.enter_context(patch.object(release, "POLICY_SHA256", release.sha(self.policy_raw)))
        self.contents = {release.RUN_ID + "/" + name: b"VALUE = 7\n" for name in release.SOURCE_FILES}
        self.contents.update({release.RUN_ID + "/plan.json": release.json_bytes(self.plan),
                              release.RUN_ID + "/runtime-policy.json": self.policy_raw,
                              release.RUN_ID + "/weight-manifest.json": b'{}\n'})
        self.seal()

    def seal(self):
        self.contents.pop(release.FREEZE_PATH, None)
        self.freeze = {"schema": release.RUN_ID + "-freeze-v1", "run_id": release.RUN_ID,
                       "parent_sha256": release.PARENT_SHA256, "counts": dict(release.COUNTS),
                       "external_dependencies_sha256": {}, "external_libraries": self.policy["runtime"],
                       "tokenizer": self.policy["tokenizer"], "runtime_policy_sha256": release.POLICY_SHA256,
                       "scientific_forwards": 0, "paid_execution_authorized": False, "inference_performed": False,
                       "files": {name: {"sha256": release.sha(raw), "size": len(raw), "mode": release.mode(name)}
                                 for name, raw in sorted(self.contents.items())}}
        self.contents[release.FREEZE_PATH] = release.json_bytes(self.freeze)
        self.pin = release.sha(self.contents[release.FREEZE_PATH])

    def archive(self, contents=None, name="handoff.tar.gz"):
        path = self.base / name
        raw = release.bundle(self.contents if contents is None else contents)
        put(path, raw)
        return path, release.sha(raw)

    def host(self):
        root = self.base / "public"
        root.mkdir()
        return root

    def install(self, root, archive=None):
        path, archive_pin = self.archive() if archive is None else archive
        return release.install(root, path, expected_stage_sha256=self.pin, expected_archive_sha256=archive_pin)

    def installed(self):
        root = self.host()
        self.install(root)
        return root

    def test_exact_nine_portable_members_and_modes(self):
        root = self.installed()
        with patch.object(release, "verify_runtime", side_effect=AssertionError("portable verification touched runtime")):
            freeze = release.verify_payload(root, self.pin)
        self.assertEqual(freeze["counts"]["diagnostic_forwards"], 8)
        self.assertEqual(freeze["scientific_forwards"], 0)
        self.assertEqual({path.name for path in (root / release.RUN_ID).iterdir()},
                         {Path(name).name for name in release.PAYLOAD})
        self.assertFalse((root / release.PARENT_ID).exists())
        for name in release.PAYLOAD:
            self.assertEqual((root / name).stat().st_mode & 0o777, release.mode(name))
        self.assertEqual(freeze["external_dependencies_sha256"], {})

    def test_deterministic_archive_ignores_input_dictionary_order(self):
        self.assertEqual(release.bundle(self.contents), release.bundle(dict(reversed(list(self.contents.items())))))
        path, pin = self.archive()
        with tarfile.open(path, "r:gz") as archive:
            self.assertEqual([member.name for member in archive], sorted(release.PAYLOAD))
        self.assertEqual(release.inspect_archive(path, expected_stage_sha256=self.pin,
                                               expected_archive_sha256=pin)[1], self.contents)

    def test_install_never_executes_even_authenticated_archive_code(self):
        marker = self.base / "executed"
        for name in release.SOURCE_FILES:
            self.contents[release.RUN_ID + "/" + name] = f"open({str(marker)!r}, 'x').close()\n".encode()
        self.seal()
        root = self.installed()
        self.assertFalse(marker.exists())
        self.assertEqual(release.verify_payload(root, self.pin)["run_id"], release.RUN_ID)

    def test_wrong_archive_or_stage_pin_writes_nothing(self):
        root = self.host()
        path, pin = self.archive()
        for stage_pin, archive_pin in (("0" * 64, pin), (self.pin, "0" * 64)):
            with self.subTest(stage_pin=stage_pin, archive_pin=archive_pin), self.assertRaises(ValueError):
                release.install(root, path, expected_stage_sha256=stage_pin, expected_archive_sha256=archive_pin)
            self.assertEqual(list(root.iterdir()), [])

    def test_missing_extra_and_changed_payloads_are_rejected(self):
        for mutation in ("missing", "extra", "changed", "seal"):
            contents = dict(self.contents)
            if mutation == "missing":
                contents.pop(release.RUN_ID + "/backend.py")
            elif mutation == "extra":
                contents[release.RUN_ID + "/scores.jsonl"] = b"forbidden\n"
            elif mutation == "changed":
                contents[release.RUN_ID + "/checkpoint.py"] += b"raise RuntimeError()\n"
            else:
                contents[release.FREEZE_PATH] += b" "
            path, pin = self.archive(contents, mutation + ".tar.gz")
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                release.inspect_archive(path, expected_stage_sha256=self.pin, expected_archive_sha256=pin)

    def malicious_archive(self, member):
        output = io.BytesIO()
        with gzip.GzipFile(fileobj=output, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                archive.addfile(member, io.BytesIO(b"x" * member.size))
        raw = output.getvalue()
        path = self.base / "malicious.tar.gz"
        put(path, raw)
        return path, release.sha(raw)

    def test_traversal_links_special_files_and_bad_modes_are_rejected(self):
        for variant in ("traversal", "absolute", "symlink", "hardlink", "directory", "mode"):
            member = tarfile.TarInfo(release.RUN_ID + "/release.py")
            member.size, member.mode = 1, 0o644
            if variant == "traversal":
                member.name = "../escape"
            elif variant == "absolute":
                member.name = "/escape"
            elif variant in ("symlink", "hardlink"):
                member.type = tarfile.SYMTYPE if variant == "symlink" else tarfile.LNKTYPE
                member.linkname = "../../escape"
                member.size = 0
            elif variant == "directory":
                member.type, member.size = tarfile.DIRTYPE, 0
            else:
                member.mode = 0o777
            path, pin = self.malicious_archive(member)
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                release.inspect_archive(path, expected_stage_sha256=self.pin, expected_archive_sha256=pin)
        self.assertFalse((self.base / "escape").exists())

    def test_duplicate_members_and_trailing_bytes_are_rejected(self):
        raw = io.BytesIO()
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                for _ in range(2):
                    member = tarfile.TarInfo(release.RUN_ID + "/release.py")
                    member.size, member.mode = 1, 0o644
                    archive.addfile(member, io.BytesIO(b"x"))
        for index, data in enumerate((raw.getvalue(), release.bundle(self.contents) + b"trailing")):
            path = self.base / (str(index) + ".tar.gz")
            put(path, data)
            with self.subTest(index=index), self.assertRaises((ValueError, OSError, EOFError)):
                release.inspect_archive(path, expected_stage_sha256=self.pin,
                                        expected_archive_sha256=release.sha(data))

    def test_partial_archive_does_not_create_stage(self):
        path, _ = self.archive()
        raw = path.read_bytes()[:40]
        put(path, raw)
        root = self.host()
        with self.assertRaises((ValueError, OSError, EOFError, tarfile.TarError)):
            self.install(root, (path, release.sha(raw)))
        self.assertEqual(list(root.iterdir()), [])

    def test_create_only_install_preserves_partial_and_complete_destinations(self):
        root = self.host()
        stage = root / release.RUN_ID
        stage.mkdir()
        put(stage / "partial", b"owned by somebody else")
        with self.assertRaises(FileExistsError):
            self.install(root)
        self.assertEqual((stage / "partial").read_bytes(), b"owned by somebody else")
        (stage / "partial").unlink()
        stage.rmdir()
        self.install(root)
        with self.assertRaises(FileExistsError):
            self.install(root)
        self.assertEqual((root / release.FREEZE_PATH).read_bytes(), self.contents[release.FREEZE_PATH])

    def test_failed_write_rolls_back_only_its_new_files(self):
        root = self.host()
        put(root / "untouched", b"existing")
        original = release.create
        def fail_checkpoint(path, raw, permissions=0o644):
            if Path(path).name == "checkpoint.py":
                raise OSError("synthetic full disk")
            return original(path, raw, permissions)
        with patch.object(release, "create", side_effect=fail_checkpoint), self.assertRaises(OSError):
            self.install(root)
        self.assertFalse((root / release.RUN_ID).exists())
        self.assertEqual((root / "untouched").read_bytes(), b"existing")

    def test_changed_modes_symlinks_and_hardlinks_fail_portable_verification(self):
        root = self.installed()
        path = root / release.RUN_ID / "backend.py"
        path.chmod(0o755)
        with self.assertRaises(ValueError):
            release.verify_payload(root, self.pin)
        path.chmod(0o644)
        copy = self.base / "outside"
        put(copy, path.read_bytes())
        path.unlink()
        path.symlink_to(copy)
        with self.assertRaises(ValueError):
            release.verify_payload(root, self.pin)
        path.unlink()
        os.link(copy, path)
        with self.assertRaises(ValueError):
            release.verify_payload(root, self.pin)

    def test_bootstrap_authenticates_release_before_executing_it(self):
        marker = self.base / "bootstrap-executed"
        self.contents[release.RUN_ID + "/release.py"] = f"open({str(marker)!r}, 'x').close()\n".encode()
        self.seal()
        root = self.installed()
        with self.assertRaises(ValueError):
            release.bootstrap(root, "0" * 64)
        put(root / release.RUN_ID / "release.py", b"raise AssertionError('unauthenticated source executed')\n")
        with self.assertRaises(ValueError):
            release.bootstrap(root, self.pin)
        self.assertFalse(marker.exists())

    def test_authenticated_siblings_ignore_pyc_and_reject_source_tamper(self):
        root = self.installed()
        put(root / release.RUN_ID / "__pycache__/backend.cpython-313.pyc", b"untrusted bytecode")
        backend = release.auth_module(root, self.pin, "backend.py")
        self.assertEqual(backend.VALUE, 7)
        put(root / release.RUN_ID / "backend.py", b"raise AssertionError('tampered source ran')\n")
        with self.assertRaises(ValueError):
            release.auth_module(root, self.pin, "backend.py")
        with self.assertRaises(ValueError):
            release.auth_module(root, self.pin, "../release.py")

    def test_plan_preserves_group_indices_rows_and_repeat_bytes(self):
        release.validate_plan(self.plan)
        self.assertEqual([case["source_index"] for case in self.plan["cases"]], [0, 1, 2, 3, 0, 1, 0, 1])
        self.assertIs(self.plan["cases"][4]["row"]["scientific"], True)
        changed = release.loads(release.json_bytes(self.plan))
        changed["cases"][6]["row"]["text"] += " changed"
        with self.assertRaises(ValueError):
            release.validate_plan(changed)
        changed = release.loads(release.json_bytes(self.plan))
        changed["cases"][4]["source_index"] = 12
        with self.assertRaises(ValueError):
            release.validate_plan(changed)

    def test_existing_publication_blocks_preparation_without_touching_sources(self):
        stage = self.root / release.RUN_ID
        stage.mkdir()
        put(stage / "release.py", b"controller source")
        put(stage / "plan.json", b"partial publication")
        with self.assertRaises(FileExistsError):
            release.prepare(self.root)
        self.assertEqual((stage / "release.py").read_bytes(), b"controller source")
        self.assertEqual((stage / "plan.json").read_bytes(), b"partial publication")

    def test_parent_selection_uses_earliest_traversal_on_ties_and_exact_rows(self):
        parent = self.root / release.PARENT_ID
        rows = []
        for index in range(1008):
            row = dict(self.plan["cases"][4 + index % 2]["row"])
            row.update(frozen_traversal_index=index, n_tokens=14330 if index < 4 else 1,
                       text="tiny original parent row " + str(index), original_extra={"index": index})
            row["prompt_sha256"] = release.sha(row["text"].encode())
            rows.append(row)
        context_raw = b"".join(release.json_bytes(row).replace(b"\n", b"") + b"\n" for row in rows)
        identity = ("problem_id", "b_id", "condition", "label_layout", "order", "n_tokens",
                    "frozen_traversal_index", "prompt_sha256")
        longest = [{key: rows[index][key] for key in identity} for index in range(2)]
        repeats = [dict(row, scientific=False, diagnostic_kind="repeat_longest_identity", repeat_of=index + 4)
                   for index, row in enumerate(longest)]
        longest = [dict(row, scientific=False, diagnostic_kind="longest_science_identity") for row in longest]
        audit = {"schema": release.PARENT_ID + "-audit-v1", "run_id": release.PARENT_ID,
                 "compatibility_sha256": release.POLICY_SHA256, "n_contexts": 1008, "max_tokens": 14330,
                 "diagnostic_plan": {"n_forwards": 8, "requirements": dict(release.REQUIREMENTS),
                                     "sequence": [{"kind": kind, "index": index} for kind, index in release.SEQUENCE],
                                     "scientific": False,
                                     "synthetic": [case["row"] for case in self.plan["cases"][:4]],
                                     "longest": longest, "repeats": repeats}}
        inputs = {"contexts.jsonl": context_raw, "audit.json": release.json_bytes(audit),
                  "compatibility.json": self.policy_raw}
        parent_freeze = {"schema": release.PARENT_ID + "-freeze-v1", "run_id": release.PARENT_ID,
                         "files": {name: {"sha256": release.sha(raw), "size": len(raw), "mode": 0o644}
                                   for name, raw in inputs.items()}}
        seal = release.json_bytes(parent_freeze)
        for name, raw in {**inputs, "freeze.json": seal}.items():
            put(parent / name, raw)
        with patch.object(release, "PARENT_SHA256", release.sha(seal)):
            plan, policy_raw, _ = release._parent_inputs(self.root)
            self.assertEqual(plan["cases"][4]["row"], rows[0])
            self.assertEqual(plan["cases"][5]["row"], rows[1])
            self.assertEqual(plan["cases"][6]["row"], rows[0])
            self.assertEqual(plan["cases"][7]["row"], rows[1])
            self.assertEqual([case["source_index"] for case in plan["cases"]], [0, 1, 2, 3, 0, 1, 0, 1])
            self.assertEqual(policy_raw, self.policy_raw)
            put(parent / "contexts.jsonl", context_raw.replace(b"original", b"tampered", 1))
            with self.assertRaises(ValueError):
                release._parent_inputs(self.root)

    def test_prepare_mirror_and_default_are_deterministic_and_create_only(self):
        stage = self.root / release.RUN_ID
        source = {name: b"VALUE = 7\n" for name in release.SOURCE_FILES}
        source["weights.py"] = (b"def build_manifest():\n    return {}\n"
                                b"def check_metadata(manifest, policy):\n    return {}\n")
        source["checkpoint.py"] = b"def check(root, pin):\n    return {}\n"
        for name, raw in source.items():
            put(stage / name, raw, release.mode(release.RUN_ID + "/" + name))
        put(stage / "test-not-shipped.py", b"controller-only")
        mirror = self.base / "mirror"
        mirror.mkdir()
        with patch.dict(sys.modules), patch.object(release, "install_cpu_guard"), \
                patch.object(release, "_parent_inputs", return_value=(self.plan, self.policy_raw, self.policy)), \
                patch.object(release, "verify_runtime"):
            mirrored = release.prepare(self.root, output_root=mirror)
            self.assertFalse((stage / "freeze.json").exists())
            default = release.prepare(self.root)
            with self.assertRaises(FileExistsError):
                release.prepare(self.root)
            with self.assertRaises(ValueError):
                release.prepare(self.root, output_root=mirror)
        self.assertEqual(default, mirrored)
        self.assertEqual((stage / "handoff.tar.gz").read_bytes(),
                         (mirror / release.RUN_ID / "handoff.tar.gz").read_bytes())
        self.assertEqual({path.name for path in (mirror / release.RUN_ID).iterdir()},
                         set(release.SOURCE_FILES) | set(release.PUBLICATIONS))
        self.assertEqual(release.verify_payload(mirror, default["stage_sha256"])["scientific_forwards"], 0)
        self.assertEqual((stage / "test-not-shipped.py").read_bytes(), b"controller-only")

    def test_metadata_paths_support_copied_git_and_two_hop_shared_xet_layouts(self):
        cache = self.base / "hub"
        repository = cache / ("models--" + release.HF_ID.replace("/", "--"))
        snapshot = repository / "snapshots" / release.REVISION
        config, index, template, tokenizer = b"config metadata", b"index metadata", b"template metadata", b"tokenizer metadata"
        put(snapshot / "config.json", config)
        put(snapshot / "model.safetensors.index.json", index)
        git = repository / "blobs" / ("2" * 40)
        put(git, template)
        (snapshot / "chat_template.jinja").symlink_to("../../blobs/" + git.name)
        lfs = repository / "blobs" / ("1" * 64)
        xet_name = "ab" + "c" * 62
        shared = cache / "blobs" / xet_name[:2] / xet_name
        put(shared, tokenizer)
        lfs.symlink_to("../../blobs/" + xet_name[:2] + "/" + xet_name)
        (snapshot / "tokenizer.json").symlink_to("../../blobs/" + lfs.name)
        os.link(snapshot / "config.json", self.base / "config-cache-copy")
        os.link(git, self.base / "template-cache-copy")
        os.link(shared, self.base / "tokenizer-cache-copy")
        policy = {"model": {"hf_id": release.HF_ID, "revision": release.REVISION,
                            "config_sha256": release.sha(config), "index_sha256": release.sha(index)},
                  "tokenizer": {"files": {"chat_template.jinja": release.sha(template),
                                           "tokenizer.json": release.sha(tokenizer)}}}
        with patch.dict(os.environ, {"HF_HUB_CACHE": str(cache)}):
            paths = release.metadata_paths(policy)
            self.assertEqual(paths["config.json"], snapshot / "config.json")
            self.assertEqual(paths["chat_template.jinja"], git)
            self.assertEqual(paths["tokenizer.json"], shared)
            self.assertFalse(any(path.is_symlink() for path in paths.values()))
            put(shared, b"tampered tokenizer")
            with self.assertRaises(ValueError):
                release.metadata_paths(policy)
            put(shared, tokenizer)
            outside = self.base / "outside"
            put(outside, tokenizer)
            lfs.unlink()
            lfs.symlink_to(outside)
            with self.assertRaises(ValueError):
                release.metadata_paths(policy)

    def test_runtime_source_hardlinks_are_authenticated_without_relaxing_stage_reads(self):
        prefix = self.base / "runtime"
        origin = prefix / "transformers/__init__.py"
        source = prefix / "transformers/models/native.py"
        raw = b"# tiny hardlinked runtime source\n"
        put(origin, b"# package metadata\n")
        put(source, raw)
        uv_copy = self.base / "uv-cache-copy"
        os.link(source, uv_copy)
        spec = importlib.util.spec_from_file_location("transformers", origin)
        policy = {"runtime": {"python": sys.version.split()[0], "versions": {"transformers": "test"},
                               "sources_sha256": {"models/native.py": release.sha(raw)}}}
        dist = SimpleNamespace(locate_file=lambda name: prefix / name)
        with patch.dict(sys.modules), patch.object(sys, "prefix", str(prefix)), \
                patch.object(importlib.metadata, "version", return_value="test"), \
                patch.object(importlib.metadata, "distribution", return_value=dist), \
                patch.object(importlib.machinery.PathFinder, "find_spec", return_value=spec):
            for name in tuple(sys.modules):
                if name == "transformers" or name.startswith("transformers."):
                    sys.modules.pop(name)
            release.verify_runtime(policy)
            with self.assertRaises(ValueError):
                release.read(source)
            put(uv_copy, b"tampered through the uv hardlink\n")
            with self.assertRaises(ValueError):
                release.verify_runtime(policy)

    def test_dependency_hash_rejects_replacement_during_authentication(self):
        path = self.base / "dependency.py"
        replacement = self.base / "replacement.py"
        raw = b"# identical bytes, different inode\n"
        put(path, raw)
        put(replacement, raw)
        original = release.hashlib.file_digest
        def replace_after_read(stream, algorithm):
            checksum = original(stream, algorithm)
            replacement.replace(path)
            return checksum
        with patch.object(release.hashlib, "file_digest", side_effect=replace_after_read), self.assertRaises(ValueError):
            release._dependency_sha(path)

    def test_transformers_sysmodules_only_alias_proves_factory_code_and_target(self):
        origin = self.base / "transformers/__init__.py"
        source = b'''import importlib
import sys
import types
def _create_module_alias(alias, target):
    module = types.ModuleType(alias)
    module.__doc__ = f"Alias module for backward compatibility with `{target}`."
    module.__file__ = None
    def _get_target():
        return importlib.import_module(target, __name__)
    module.__getattr__ = lambda name: getattr(_get_target(), name)
    module.__dir__ = lambda: dir(_get_target())
    sys.modules[alias] = module
    return module
def getattr_factory(target):
    def _getattr(name):
        return getattr(importlib.import_module(target, __name__), name)
    return _getattr
'''
        put(origin, source)
        put(origin.parent / "models/fake/image_processing_fake.py", b"# upstream target metadata\n")
        spec = importlib.util.spec_from_file_location("transformers", origin)
        namespace = {"__name__": "transformers", "__file__": str(origin), "__spec__": spec}
        exec(compile(source, str(origin), "exec", dont_inherit=True), namespace)
        name = "transformers.models.fake.image_processing_fake_fast"
        target = ".models.fake.image_processing_fake"
        with patch.dict(sys.modules), patch.object(release, "TRANSFORMERS_INIT_SHA256", release.sha(source)):
            sys.modules.pop("transformers.models.fake", None)
            module = namespace["_create_module_alias"](name, target)
            module.__getattr__ = namespace["getattr_factory"](target)
            codes = release._transformers_alias_codes(origin)
            release._transformers_alias(name, module, origin, codes)
            self.assertNotIn("transformers.models.fake", sys.modules)
            module.__getattr__ = namespace["getattr_factory"](".models.foreign.image_processing_foreign")
            with self.assertRaises(ValueError):
                release._transformers_alias(name, module, origin, codes)
            module.__getattr__ = lambda name: None
            with self.assertRaises(ValueError):
                release._transformers_alias(name, module, origin, codes)
            put(origin, source + b"# changed factory source\n")
            with self.assertRaises(ValueError):
                release._transformers_alias_codes(origin)

    def test_torch_generated_namespace_does_not_require_instance_file_attribute(self):
        package = self.base / "torch"
        origin = package / "_ops.py"
        put(origin, b"# tiny namespace implementation metadata\n")
        implementation = ModuleType("torch._ops")
        implementation.__file__ = str(origin)
        implementation.__spec__ = importlib.util.spec_from_file_location("torch._ops", origin)
        exec("from types import ModuleType\nclass _Ops(ModuleType):\n    __file__ = 'torch.ops'\n",
             vars(implementation))
        parent = ModuleType("torch")
        module = implementation._Ops("torch.ops")
        parent.ops = module
        with patch.dict(sys.modules, {"torch": parent, "torch._ops": implementation, "torch.ops": module}):
            release._generated_torch_namespace("torch.ops", module, package)
            forged = ModuleType("torch.ops")
            parent.ops = forged
            sys.modules["torch.ops"] = forged
            with self.assertRaises(ValueError):
                release._generated_torch_namespace("torch.ops", forged, package)

    def test_runtime_authenticates_loaded_identity_without_installing_cpu_veto(self):
        prefix = self.base / "runtime"
        origin = prefix / "torch/__init__.py"
        put(origin, b"# tiny package metadata only\n")
        spec = importlib.util.spec_from_file_location("torch", origin)
        loaded = ModuleType("torch")
        loaded.__file__, loaded.__spec__ = str(origin), spec
        child = ModuleType("torch.generated")
        loaded.generated = child
        policy = {"runtime": {"python": sys.version.split()[0], "versions": {"torch": "test"},
                               "sources_sha256": {}}}
        dist = SimpleNamespace(locate_file=lambda name: prefix / name)
        before = dict(os.environ)
        with patch.dict(sys.modules), patch.object(sys, "prefix", str(prefix)), \
                patch.object(importlib.metadata, "version", return_value="test"), \
                patch.object(importlib.metadata, "distribution", return_value=dist), \
                patch.object(importlib.machinery.PathFinder, "find_spec", return_value=spec):
            for name in tuple(sys.modules):
                if name == "torch" or name.startswith("torch."):
                    sys.modules.pop(name)
            sys.modules.update({"torch": loaded, "torch.generated": child})
            release.verify_runtime(policy)
            self.assertIs(sys.modules["torch"], loaded)
            self.assertEqual(dict(os.environ), before)
            loaded.generated = ModuleType("torch.generated")
            with self.assertRaises(ValueError):
                release.verify_runtime(policy)
            sys.modules.pop("torch.generated")
            foreign = self.base / "foreign.py"
            put(foreign, b"# foreign origin\n")
            loaded.__spec__ = importlib.util.spec_from_file_location("torch", foreign)
            with self.assertRaises(ValueError):
                release.verify_runtime(policy)

    def test_guard_accepts_intentional_none_and_refuses_real_or_child_modules(self):
        names = {name: module for name, module in tuple(sys.modules.items())
                 if name == "torch" or name.startswith("torch.")}
        for name in names:
            sys.modules.pop(name)
        try:
            sys.modules["torch"] = None
            release.install_cpu_guard()
            release.install_cpu_guard()
            self.assertIsNone(sys.modules["torch"])
            sys.modules["torch.child"] = ModuleType("torch.child")
            with self.assertRaises(ValueError):
                release.install_cpu_guard()
            sys.modules.pop("torch.child")
            sys.modules["torch"] = ModuleType("torch")
            with self.assertRaises(ValueError):
                release.install_cpu_guard()
        finally:
            for name in tuple(sys.modules):
                if name == "torch" or name.startswith("torch."):
                    sys.modules.pop(name)
            sys.modules.update(names)


if __name__ == "__main__":
    unittest.main()
