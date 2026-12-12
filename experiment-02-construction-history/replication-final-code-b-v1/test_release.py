"""Synthetic release-boundary tests; never read or execute study inputs."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import gzip
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("_synthetic_b_release", HERE / "release.py")
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def synthetic_rows(ids):
    return [{"id": pid, "title": "Synthetic public task " + pid, "statement": "Return the input integer.",
             "starter_code": "class Solution:\n    def solve(self, n): pass", "func_name": "solve",
             "visible_tests": [{"input": "{\"n\": 3}", "output": "3"}]} for pid in ids]


def tokenizer_pins():
    return {model: {"hf_id": identity[0], "revision": identity[1],
                    "files": {name: release.sha((model + name).encode()) for name in release.TOKENIZER_REQUIRED}}
            for model, identity in release.MODEL_IDENTITIES.items()}


def fixture():
    ids = [str(900000 + index) for index in range(35)]
    rows = synthetic_rows(ids)
    contents = {f"{release.RUN_ID}/release.py": b"# synthetic public release source\n",
                f"{release.RUN_ID}/checkpoint_b.py": b"# synthetic public checkpoint source\n",
                f"{release.RUN_ID}/launch.sh": b"#!/bin/sh\nexit 2\n",
                release.PUBLIC_PATH: b"".join(map(release.jsonl_line, rows))}
    dependencies = {name: release.sha(("synthetic:" + name).encode()) for name in release.EXTERNAL_NAMES}
    dependencies["feasibility-v4/checkpoint_b.py"] = release.B_HELPER_SHA256
    plan = {"schema": release.RUN_ID + "-plan-v1", "run_id": release.RUN_ID, **release._provenance(),
            "problem_ids": ids, "public_row_sha256": {row["id"]: release.sha(release.jsonl_line(row)) for row in rows},
            "files": {name: {"sha256": release.sha(raw), "size": len(raw), "mode": release.mode(name)} for name, raw in contents.items()},
            "external_dependencies_sha256": dependencies,
            "dependency_pins": {"python": "3.13.13", "llama_cpp": {"tag": "v0.7.0", "commit": release.LLAMA_COMMIT},
                                "requirements_sha256": dependencies["requirements.txt"], "pyproject_sha256": dependencies["pyproject.toml"]},
            "model_pins": copy.deepcopy(release.MODEL_PINS), "tokenizer_dependencies": tokenizer_pins(),
            "recipe": release.recipe(), "request_identity_sha256": release.request_commitment(ids)}
    contents[release.PLAN_PATH] = release.json_bytes(plan)
    return plan, rows, contents


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        # All transient synthetic files stay inside this assignment's namespace.
        self.temporary = tempfile.TemporaryDirectory(prefix=".test-release-", dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan, self.rows, self.contents = fixture()
        self.pin = release.sha(self.contents[release.PLAN_PATH])

    def publish(self, contents=None, root=None):
        root = root or self.root
        for name, raw in (contents or self.contents).items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            path.chmod(release.mode(name))

    def archive(self, raw=None):
        raw = raw if raw is not None else release.bundle(self.contents)
        path = self.root / "synthetic-handoff.tar.gz"
        path.write_bytes(raw)
        return path, release.sha(raw)

    def repin(self, plan, contents=None):
        contents = dict(contents or self.contents)
        contents[release.PLAN_PATH] = release.json_bytes(plan)
        return contents, release.sha(contents[release.PLAN_PATH])

    def rebind_public(self, plan, rows):
        raw = b"".join(map(release.jsonl_line, rows))
        contents = dict(self.contents)
        contents[release.PUBLIC_PATH] = raw
        plan["files"][release.PUBLIC_PATH].update(sha256=release.sha(raw), size=len(raw))
        plan["public_row_sha256"] = {row["id"]: release.sha(release.jsonl_line(row)) for row in rows}
        return self.repin(plan, contents)

    def test_portable_payload_needs_no_private_or_runtime_files(self):
        self.publish()
        with mock.patch.object(release, "verify_dependencies", side_effect=AssertionError("must not inspect installed runtime")):
            plan, rows = release.verify_payload(self.root, self.pin)
        self.assertEqual(plan["problem_ids"], [row["id"] for row in rows])
        self.assertFalse((self.root / release.GRADE_DIR).exists())
        self.assertFalse((self.root / "src").exists())
        self.assertFalse((self.root / release.X_EXPORT).exists())

    def test_authenticated_load_requires_external_dependencies(self):
        self.publish()
        with mock.patch.object(release, "verify_dependencies", side_effect=ValueError("synthetic dependency tamper")) as verify:
            with self.assertRaisesRegex(ValueError, "dependency tamper"):
                release.load_plan(self.root, self.pin)
        verify.assert_called_once()

    def test_source_tamper_and_replaced_plan_fail_independent_pin(self):
        self.publish()
        source = self.root / release.RUN_ID / "checkpoint_b.py"
        source.write_bytes(b"# different consumer behavior\n")
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            release.verify_payload(self.root, self.pin)
        changed = copy.deepcopy(self.plan)
        changed["files"][f"{release.RUN_ID}/checkpoint_b.py"].update(sha256=release.file_sha(source), size=source.stat().st_size)
        (self.root / release.PLAN_PATH).write_bytes(release.json_bytes(changed))
        with self.assertRaisesRegex(ValueError, "stage plan SHA-256"):
            release.verify_payload(self.root, self.pin)

    def test_public_private_fields_rejected_even_with_rebound_manifest(self):
        for field in ("hidden_tests", "n_hidden", "n_pass", "grade_status", "canonical_A", "transcript"):
            with self.subTest(field=field):
                rows = copy.deepcopy(self.rows)
                rows[0][field] = "PRIVATE_LEAK_SENTINEL"
                contents, pin = self.rebind_public(copy.deepcopy(self.plan), rows)
                with self.assertRaisesRegex(ValueError, "forbidden fields"):
                    release._validate_contents(contents, pin)

    def test_private_test_fields_rejected_inside_visible_tests(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["visible_tests"][0]["hidden"] = True
        contents, pin = self.rebind_public(copy.deepcopy(self.plan), rows)
        with self.assertRaisesRegex(ValueError, "Visible tests"):
            release._validate_contents(contents, pin)

    def test_plan_leakage_and_nonpublic_member_rejected(self):
        plan = copy.deepcopy(self.plan)
        plan["grade_summary"] = {"private": "PRIVATE_LEAK_SENTINEL"}
        contents, pin = self.repin(plan)
        with self.assertRaisesRegex(ValueError, "forbidden plan fields"):
            release._validate_contents(contents, pin)
        contents = dict(self.contents, **{f"{release.RUN_ID}/result.json": b"PRIVATE_LEAK_SENTINEL"})
        with self.assertRaisesRegex(ValueError, "exactly five"):
            release._validate_contents(contents, self.pin)

    def test_missing_public_row_and_eligible_subset_are_not_complete(self):
        contents, pin = self.rebind_public(copy.deepcopy(self.plan), self.rows[:-1])
        with self.assertRaises(ValueError):
            release._validate_contents(contents, pin)
        plan = copy.deepcopy(self.plan)
        plan["problem_ids"].pop()
        plan["request_identity_sha256"] = release.request_commitment(plan["problem_ids"])
        plan["public_row_sha256"].pop(self.rows[-1]["id"])
        contents, pin = self.repin(plan)
        with self.assertRaisesRegex(ValueError, "complete ordered"):
            release._validate_contents(contents, pin)

    def test_wrong_public_order_or_duplicated_ids_are_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0], rows[1] = rows[1], rows[0]
        contents, pin = self.rebind_public(copy.deepcopy(self.plan), rows)
        with self.assertRaisesRegex(ValueError, "membership/order"):
            release._validate_contents(contents, pin)
        for ids in ([self.rows[0]["id"]] * 35, [["unhashable"]] * 35):
            with self.assertRaises(ValueError):
                release.identifiers(ids, 35)

    def test_recipe_and_seed_identity_tampering_are_rejected(self):
        mutations = [lambda plan: plan["recipe"].update(temperature=0.8),
                     lambda plan: plan["recipe"]["slots"].update(ministral=8),
                     lambda plan: plan["recipe"]["sampling"].update(mirostat=False),
                     lambda plan: plan.update(request_identity_sha256="0" * 64)]
        for mutation in mutations:
            plan = copy.deepcopy(self.plan)
            mutation(plan)
            contents, pin = self.repin(plan)
            with self.assertRaisesRegex(ValueError, "recipe|identity"):
                release._validate_contents(contents, pin)

    def test_request_commitment_covers_sources_order_and_every_start(self):
        identities = list(release.request_identities(self.plan["problem_ids"]))
        expected = []
        for model, indices in (("qwen", range(15)), ("ministral", range(15, 30))):
            for pid in self.plan["problem_ids"]:
                for index in indices:
                    payload = f"exp02-pilot-v1|bpool-replication-final-code-v1|{model}|{pid}|{index}".encode()
                    seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7fffffff
                    expected.append([model, pid, index, seed])
        self.assertEqual(identities, expected)
        self.assertEqual(len({tuple(row[:3]) for row in identities}), 1050)
        reordered = self.plan["problem_ids"][::-1]
        self.assertNotEqual(release.request_commitment(reordered), self.plan["request_identity_sha256"])

    def test_plan_cannot_omit_source_or_installed_dependency_pins(self):
        for category, key in (("files", f"{release.RUN_ID}/release.py"),
                              ("external_dependencies_sha256", "src/exp02/chat.py")):
            plan = copy.deepcopy(self.plan)
            del plan[category][key]
            contents, pin = self.repin(plan)
            with self.assertRaises(ValueError):
                release._validate_contents(contents, pin)

    def test_archive_requires_both_independent_pins(self):
        path, archive_pin = self.archive()
        for stage, archive in (("0" * 64, archive_pin), (self.pin, "0" * 64)):
            with self.assertRaises(ValueError):
                release.inspect_archive(path, expected_stage_sha256=stage, expected_archive_sha256=archive)
        _, _, contents = release.inspect_archive(path, expected_stage_sha256=self.pin, expected_archive_sha256=archive_pin)
        self.assertEqual(contents, self.contents)

    def malicious_archive(self, name, kind=tarfile.REGTYPE, duplicate=False):
        raw = io.BytesIO()
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                entries = list(self.contents.items()) if duplicate else []
                entries.append((name, b"synthetic attack"))
                for member_name, payload in entries:
                    member = tarfile.TarInfo(member_name)
                    member.mode = release.mode(member_name)
                    member.type = kind if member_name == name else tarfile.REGTYPE
                    if member.type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                        member.linkname = "../../outside"
                    else:
                        member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload) if member.size else None)
        return raw.getvalue()

    def test_archive_rejects_traversal_foreign_duplicates_and_links(self):
        attacks = [("../escape", tarfile.REGTYPE, False), ("/absolute", tarfile.REGTYPE, False),
                   (f"{release.RUN_ID}/../escape", tarfile.REGTYPE, False),
                   (f"{release.RUN_ID}/private.json", tarfile.REGTYPE, False),
                   (f"{release.RUN_ID}/release.py", tarfile.REGTYPE, True),
                   (f"{release.RUN_ID}/release.py", tarfile.SYMTYPE, False),
                   (f"{release.RUN_ID}/release.py", tarfile.LNKTYPE, False)]
        for name, kind, duplicate in attacks:
            with self.subTest(name=name, kind=kind):
                path, pin = self.archive(self.malicious_archive(name, kind, duplicate))
                with self.assertRaises(ValueError):
                    release.inspect_archive(path, expected_stage_sha256=self.pin, expected_archive_sha256=pin)
        self.assertFalse((self.root / "escape").exists())

    def test_archive_decompression_and_member_byte_caps(self):
        path, pin = self.archive(gzip.compress(b"0" * 2048, mtime=0))
        with mock.patch.object(release, "MAX_EXPANDED", 1024):
            with self.assertRaisesRegex(ValueError, "decompression"):
                release.inspect_archive(path, expected_stage_sha256=self.pin, expected_archive_sha256=pin)
        path, pin = self.archive()
        with mock.patch.object(release, "MAX_MEMBER", 4096):
            with self.assertRaises(ValueError):
                release.inspect_archive(path, expected_stage_sha256=self.pin, expected_archive_sha256=pin)

    def test_install_create_only_and_identical_collision_reuse(self):
        path, archive_pin = self.archive()
        destination = self.root / "installed-experiment"
        destination.mkdir()
        with mock.patch.object(release, "verify_dependencies"):
            first = release.install(destination, path, expected_stage_sha256=self.pin, expected_archive_sha256=archive_pin)
            timestamps = {name: (destination / name).stat().st_mtime_ns for name in release.PAYLOAD}
            second = release.install(destination, path, expected_stage_sha256=self.pin, expected_archive_sha256=archive_pin)
        self.assertEqual(first["created_files"], 5)
        self.assertEqual(second["created_files"], 0)
        self.assertEqual(timestamps, {name: (destination / name).stat().st_mtime_ns for name in release.PAYLOAD})
        self.assertEqual(release.verify_payload(destination, self.pin)[0], self.plan)

    def test_differing_install_collision_creates_nothing_else(self):
        path, archive_pin = self.archive()
        destination = self.root / "collision-experiment"
        stage = destination / release.RUN_ID
        stage.mkdir(parents=True)
        collision = stage / "release.py"
        collision.write_bytes(b"# existing unrelated source\n")
        with mock.patch.object(release, "verify_dependencies"):
            with self.assertRaises(FileExistsError):
                release.install(destination, path, expected_stage_sha256=self.pin, expected_archive_sha256=archive_pin)
        self.assertEqual({entry.name for entry in stage.iterdir()}, {"release.py"})
        self.assertEqual(collision.read_bytes(), b"# existing unrelated source\n")

    def test_symlink_install_collision_is_never_followed(self):
        path, archive_pin = self.archive()
        destination = self.root / "linked-experiment"
        stage = destination / release.RUN_ID
        stage.mkdir(parents=True)
        target = self.root / "unrelated"
        target.write_bytes(b"do not modify")
        (stage / "checkpoint_b.py").symlink_to(target)
        with mock.patch.object(release, "verify_dependencies"):
            with self.assertRaises(ValueError):
                release.install(destination, path, expected_stage_sha256=self.pin, expected_archive_sha256=archive_pin)
        self.assertEqual(target.read_bytes(), b"do not modify")
        self.assertFalse((stage / "plan.json").exists())

    def test_prepare_exports_only_public_allowlist_and_controller_receipt_is_not_shipped(self):
        stage = self.root / release.RUN_ID
        stage.mkdir()
        for name in ("release.py", "checkpoint_b.py", "launch.sh"):
            (stage / name).write_bytes(self.contents[f"{release.RUN_ID}/{name}"])
        sentinel = b"PRIVATE_LEAK_SENTINEL_DO_NOT_EXPORT"
        (stage / "unrelated-private.json").write_bytes(sentinel)
        public = {"problem_ids": self.plan["problem_ids"], "public_bytes": self.contents[release.PUBLIC_PATH],
                  "external_dependencies_sha256": self.plan["external_dependencies_sha256"],
                  "dependency_pins": self.plan["dependency_pins"], "model_pins": self.plan["model_pins"]}
        with mock.patch.object(release, "_controller_inputs", return_value=public), \
             mock.patch.object(release, "tokenizer_dependencies", return_value=self.plan["tokenizer_dependencies"]), \
             mock.patch.object(release, "verify_dependencies"):
            receipt = release.prepare(self.root)
        archive = (stage / "handoff.tar.gz").read_bytes()
        self.assertNotIn(sentinel, gzip.decompress(archive))
        self.assertEqual(receipt["archive_sha256"], release.sha(archive))
        self.assertEqual(receipt["stage_sha256"], release.file_sha(stage / "plan.json"))
        _, _, contents = release.inspect_archive(stage / "handoff.tar.gz", expected_stage_sha256=receipt["stage_sha256"],
                                                 expected_archive_sha256=receipt["archive_sha256"])
        self.assertEqual(set(contents), set(release.PAYLOAD))
        self.assertFalse(any("receipt" in name or "private" in name for name in contents))
        with mock.patch.object(release, "_controller_inputs", side_effect=AssertionError("must refuse before reading")):
            with self.assertRaises(FileExistsError):
                release.prepare(self.root)

    def test_controller_verifies_pinned_grade_without_candidate_execution(self):
        grade = self.root / release.GRADE_DIR
        grade.mkdir()
        grader = {"grade_a.py": b"# synthetic grader source\n", "private_suites.py": b"# synthetic suite helper\n"}
        grader_pins = {name: release.sha(raw) for name, raw in grader.items()}
        input_raw = release.json_bytes({"grader_sha256": grader_pins})
        sealed = {**grader, "inputs.json": input_raw, "result.json": b"PRIVATE_AGGREGATES_NOT_DECODED",
                  "result-receipt.json": b"opaque synthetic receipt"}
        for name, raw in sealed.items():
            (grade / name).write_bytes(raw)
        overrides = {"GRADER_SHA256": grader_pins, "GRADE_INPUT_SHA256": release.sha(input_raw),
                     "GRADE_RESULT_SHA256": release.sha(sealed["result.json"]),
                     "GRADE_RECEIPT_SHA256": release.sha(sealed["result-receipt.json"])}
        verified = {"action": "verify", "status": "complete", "stage_sha256": overrides["GRADE_INPUT_SHA256"],
                    "result_sha256": overrides["GRADE_RESULT_SHA256"], "n_problems": 59,
                    "eligible_problem_ids": self.plan["problem_ids"], "candidate_execution_performed": False,
                    "summary": {"private_sentinel": "MUST_NOT_RETURN"}}
        with ExitStack() as stack:
            for name, value in overrides.items():
                stack.enter_context(mock.patch.object(release, name, value))
            child = stack.enter_context(mock.patch.object(release.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, release.json_bytes(verified), b"")))
            self.assertEqual(release._verify_controller_grade(self.root), self.plan["problem_ids"])
            command = child.call_args.args[0]
            self.assertIn("--verify", command)
            self.assertNotIn("--grade", command)
            self.assertEqual(command[1:3], ["-I", "-B"])
            verified["candidate_execution_performed"] = True
            child.return_value = subprocess.CompletedProcess([], 0, release.json_bytes(verified), b"")
            with self.assertRaisesRegex(ValueError, "identity differs"):
                release._verify_controller_grade(self.root)
            (grade / "grade_a.py").write_bytes(b"tampered verifier")
            child.reset_mock()
            with self.assertRaises(ValueError):
                release._verify_controller_grade(self.root)
            child.assert_not_called()

    def test_controller_authenticates_all_x_public_bytes_before_selecting_exact_eligible_rows(self):
        x_ids = [str(900000 + index) for index in range(59)]
        all_rows = synthetic_rows(x_ids)
        roster_raw = release.json_bytes([{"id": row["id"], "title": row["title"]} for row in all_rows])
        public_raw = b"".join(map(release.jsonl_line, all_rows))
        source = b"# synthetic stdlib verifier; methods supplied by fixture\n"
        protocol = b"synthetic immutable public protocol\n"
        helper = b"# synthetic public leaf helper\n"
        x_source = self.root / release.X_RUN_ID
        x_source.mkdir()
        (x_source / "release.py").write_bytes(source)
        (x_source / "freeze.json").write_bytes(b"opaque synthetic X freeze")
        (x_source / "PROTOCOL.md").write_bytes(protocol)
        public_root = self.root / release.X_EXPORT / "runs" / release.X_RUN_ID
        public_root.mkdir(parents=True)
        (public_root / "roster.json").write_bytes(roster_raw)
        public_path = public_root / "public_problems.jsonl"
        public_path.write_bytes(public_raw)
        (public_root / "dataset.json").write_bytes(b"opaque synthetic public dataset")
        helper_path = self.root / "feasibility-v4/checkpoint_b.py"
        helper_path.parent.mkdir()
        helper_path.write_bytes(helper)
        dependencies = {name: value for name, value in self.plan["external_dependencies_sha256"].items()
                        if name != "feasibility-v4/checkpoint_b.py"}
        dataset = {"problem_ids": x_ids, "protocol_sha256": release.sha(protocol),
                   "roster_sha256": release.sha(roster_raw), "public_problems_sha256": release.sha(public_raw),
                   "implementation_sha256": dependencies, "dependency_pins": self.plan["dependency_pins"],
                   "model_pins": self.plan["model_pins"]}
        verifier = types.ModuleType("_synthetic_upstream_verifier")
        verifier._freeze_read = mock.Mock(return_value={"implementation_sha256": dependencies})
        verifier._dataset = mock.Mock(return_value=dataset)
        verifier.verify_dependencies = mock.Mock()
        overrides = {"X_RELEASE_SOURCE_SHA256": release.sha(source), "PROTOCOL_SHA256": release.sha(protocol),
                     "X_ROSTER_SHA256": release.sha(roster_raw), "X_PUBLIC_SHA256": release.sha(public_raw),
                     "B_HELPER_SHA256": release.sha(helper)}
        with ExitStack() as stack:
            for name, value in overrides.items():
                stack.enter_context(mock.patch.object(release, name, value))
            stack.enter_context(mock.patch.object(release.importlib.util, "module_from_spec", return_value=verifier))
            grade = stack.enter_context(mock.patch.object(release, "_verify_controller_grade", return_value=self.plan["problem_ids"]))
            selected = release._controller_inputs(self.root)
            self.assertEqual(selected["public_bytes"], self.contents[release.PUBLIC_PATH])
            self.assertEqual(selected["problem_ids"], self.plan["problem_ids"])
            self.assertEqual(set(selected), {"problem_ids", "public_bytes", "external_dependencies_sha256",
                                             "dependency_pins", "model_pins"})
            verifier._dataset.assert_called_with(b"opaque synthetic public dataset", release.DATASET_SHA256)
            grade.reset_mock()
            public_path.write_bytes(public_raw + b" ")
            with self.assertRaisesRegex(ValueError, "Immutable X public rows"):
                release._controller_inputs(self.root)
            grade.assert_not_called()
            public_path.write_bytes(public_raw)
            grade.return_value = list(reversed(self.plan["problem_ids"]))
            with self.assertRaisesRegex(ValueError, "complete frozen result order"):
                release._controller_inputs(self.root)

    def test_installed_dependency_tamper_and_extra_python_are_rejected(self):
        dependencies = {}
        for name in release.EXTERNAL_NAMES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = release.json_bytes(release.MODEL_PINS) if name == "models/gguf_manifest.json" else ("# synthetic " + name + "\n").encode()
            path.write_bytes(raw)
            dependencies[name] = release.sha(raw)
        tools = self.root / "tools"
        tools.mkdir()
        (tools / "llama_cpp_build.json").write_bytes(release.json_bytes({"tag": "v0.7.0", "commit": release.LLAMA_COMMIT,
                                                                          "binary": "/host-specific/path"}))
        plan = {"external_dependencies_sha256": dependencies, "tokenizer_dependencies": tokenizer_pins()}
        with mock.patch.object(release, "verify_tokenizers") as tokenizers, mock.patch.object(release, "verify_runtime"):
            release.verify_dependencies(self.root, plan)
            tokenizers.assert_called_once_with(plan["tokenizer_dependencies"])
            (self.root / "src/exp02/unapproved.py").write_bytes(b"# synthetic unexpected import\n")
            with self.assertRaisesRegex(ValueError, "inventory"):
                release.verify_dependencies(self.root, plan)
            (self.root / "src/exp02/unapproved.py").unlink()
            (self.root / "src/exp02/prompts.py").write_bytes(b"# different prompt behavior\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                release.verify_dependencies(self.root, plan)

    def test_runtime_metadata_rejects_wrong_interpreter_and_distribution_versions(self):
        venv = self.root / ".venv"
        venv.mkdir()
        (self.root / "requirements.txt").write_bytes(b"# synthetic exact pins\nsynthetic-package==1.2.3\n")
        plan = {"dependency_pins": {"python": "3.13.13"}}
        with mock.patch.object(release.sys, "version_info", (3, 13, 13)), \
             mock.patch.object(release.sys, "prefix", str(venv)), \
             mock.patch.object(release.importlib.metadata, "version", return_value="1.2.3") as version:
            release.verify_runtime(self.root, plan)
            version.assert_called_once_with("synthetic-package")
            version.return_value = "1.2.4"
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                release.verify_runtime(self.root, plan)
            version.reset_mock()
            with mock.patch.object(release.sys, "version_info", (3, 13, 12)):
                with self.assertRaisesRegex(ValueError, "interpreter"):
                    release.verify_runtime(self.root, plan)
            version.assert_not_called()

    def test_tokenizer_byte_inventory_and_symlink_boundaries(self):
        hub = self.root / "synthetic-hf-cache"
        paths = {}
        payload_pins = {
            model: {name: release.sha(("synthetic-tokenizer:" + model + name).encode())
                    for name in ("tokenizer.json", "tekken.json") if name == "tokenizer.json" or model == "ministral"}
            for model in release.MODEL_IDENTITIES
        }
        for model, (hf_id, revision) in release.MODEL_IDENTITIES.items():
            repository = hub / ("models--" + hf_id.replace("/", "--"))
            blobs = repository / "blobs"
            snapshot = repository / "snapshots" / revision
            blobs.mkdir(parents=True)
            snapshot.mkdir(parents=True)
            paths[model] = snapshot
            names = release.TOKENIZER_REQUIRED | set(payload_pins[model])
            for name in names:
                payload = ("synthetic-tokenizer:" + model + name).encode()
                target = blobs / release.sha(payload)
                target.write_bytes(payload)
                (snapshot / name).symlink_to(target)
            (snapshot / "model.safetensors").write_bytes(b"WEIGHT_BYTES_MUST_NOT_BE_READ")
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub), "TRANSFORMERS_CACHE": ""}), \
             mock.patch.object(release, "TOKENIZER_BLOB_SHA256", payload_pins):
            pins = release.tokenizer_dependencies()
            self.assertEqual(set(pins["qwen"]["files"]), release.TOKENIZER_REQUIRED)
            release.verify_tokenizers(pins)
            shared_blobs = {}
            for model, snapshot in paths.items():
                # The model-local object names are payload hashes; cache-wide
                # shard/leaf keys are opaque and deliberately differ here.
                model_blob = (snapshot / "tokenizer.json").resolve()
                raw = model_blob.read_bytes()
                address = release.sha(("synthetic-opaque-storage-key:" + model).encode())
                self.assertNotEqual(address, model_blob.name)
                shared = hub / "blobs" / address[:2] / address
                shared.parent.mkdir(parents=True, exist_ok=True)
                shared.write_bytes(raw)
                model_blob.unlink()
                model_blob.symlink_to(shared)
                shared_blobs[model] = (model_blob, shared, raw)
                # Regular snapshot copies and hardlinks are equivalent byte
                # layouts, not separate tokenizer/template implementations.
                copied = snapshot / "tokenizer_config.json"
                raw_config = copied.read_bytes()
                copied.unlink()
                copied.write_bytes(raw_config)
                hardlinked = snapshot / "config.json"
                config_blob = hardlinked.resolve()
                hardlinked.unlink()
                os.link(config_blob, hardlinked)
            release.verify_tokenizers(pins)
            model_blob, shared, raw = shared_blobs["qwen"]
            shared.write_bytes(b"tampered shared tokenizer bytes")
            with self.assertRaisesRegex(ValueError, "Pinned tokenizer payload SHA-256"):
                release.verify_tokenizers(pins)
            shared.write_bytes(raw)
            altered = b"changed payload stored under its recomputed digest"
            recomputed_key = release.sha(altered)
            recomputed = hub / "blobs" / recomputed_key[:2] / recomputed_key
            recomputed.parent.mkdir(parents=True, exist_ok=True)
            recomputed.write_bytes(altered)
            model_blob.unlink()
            model_blob.symlink_to(recomputed)
            with self.assertRaisesRegex(ValueError, "Pinned tokenizer payload SHA-256"):
                release.tokenizer_dependencies()
            model_blob.unlink()
            model_blob.symlink_to(shared)
            malformed = hub / "blobs" / "zz" / shared.name
            malformed.parent.mkdir()
            malformed.write_bytes(raw)
            model_blob.unlink()
            model_blob.symlink_to(malformed)
            with self.assertRaisesRegex(ValueError, "model-cache"):
                release.tokenizer_dependencies()
            model_blob.unlink()
            model_blob.symlink_to(shared)
            (paths["qwen"] / "special_tokens_map.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "inventory changed"):
                release.verify_tokenizers(pins)
            (paths["qwen"] / "special_tokens_map.json").unlink()
            tokenizer = paths["qwen"] / "tokenizer_config.json"
            tokenizer.resolve().write_bytes(b"changed tokenization semantics")
            with self.assertRaisesRegex(ValueError, "bytes or inventory"):
                release.verify_tokenizers(pins)
            tokenizer.unlink()
            outside = self.root / "outside-tokenizer-cache"
            outside.write_bytes(b"outside model cache")
            tokenizer.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "model-cache"):
                release.tokenizer_dependencies()


if __name__ == "__main__":
    unittest.main()
