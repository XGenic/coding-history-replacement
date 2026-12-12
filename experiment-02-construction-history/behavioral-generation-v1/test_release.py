"""Synthetic portable-release cases only; no authentic prompts, weights or runs."""
import copy
import importlib.util
import io
import os
from pathlib import Path
import socket
import tarfile
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location("behavioral_release_subject", Path(__file__).with_name("release.py"))
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)

RUNTIME = b'''import sys
class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]
def make_policy():
    return {"runtime": {"python": sys.version.split()[0], "versions": {}, "transformers_sources_sha256": {},
        "fla_sources_sha256": {}},
        "models": {name: {"stop_ids": [0], "vocab_size": 2048, "hf_id": "synthetic/" + name,
        "revision": "synthetic"} for name in ("qwen", "ministral")}}
def bundle_metadata(policy):
    return {"model-metadata/" + name + "/config.json": b"{}\\n" for name in policy["models"]}
def tokenizer_for(evaluator, policy):
    return Tokenizer()
'''


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "experiment"
        self.sources = self.root / release.RUN_ID
        self.sources.mkdir(parents=True)
        self.release_raw = Path(release.__file__).read_bytes()
        for name in release.SOURCE_FILES:
            raw = RUNTIME if name == "runtime.py" else self.release_raw if name == "release.py" else b"VALUE = 'synthetic'\n"
            self.put(self.sources / name, raw)
        self.parent_dir = self.root / release.PARENT_ID
        self.parent_dir.mkdir()
        self.letters = {name: {"A": ord("A"), "B": ord("B")} for name in release.EVALUATORS}
        self.rows = {}
        self.source_pins = {}
        parents = {}
        for evaluator, stage in (("qwen", "replication-final-code-score-v1"), ("ministral", "ministral-full-transfer-v1")):
            directory = self.root / stage
            directory.mkdir()
            text = "synthetic exact prompt " + evaluator + " \u03bb\n"
            ids = [ord(char) for char in text]
            row = {"problem_id": "p", "b_id": "b", "condition": "native_full", "order": "cur_first",
                   "text": text, "chars": len(text), "utf8_bytes": len(text.encode()), "n_tokens": len(ids),
                   "prompt_sha256": release.sha(text.encode()), "token_ids_sha256": release.sha(release.compact(ids))}
            for field in ("source_sha256", "role_content_sha256", "evaluation_sha256", "evaluation_suffix_sha256", "generation_cue_sha256"):
                row[field] = release.sha(field.encode())
            raw = release.compact(row) + b"\n"
            self.put(directory / "contexts.jsonl", raw)
            member = "contexts.jsonl" if evaluator == "ministral" else stage + "/contexts.jsonl"
            source = {"schema": stage + "-freeze-v1", "run_id": stage, "files": {member: release.record(raw)}}
            seal = release.json_bytes(source)
            self.put(directory / "freeze.json", seal)
            self.source_pins[stage] = release.sha(seal)
            parents[stage] = {"freeze_sha256": release.sha(seal), "public_members": {"contexts.jsonl": release.record(raw)}}
            self.rows[evaluator] = (stage, row, raw)
        cells = []
        for evaluator in release.EVALUATORS:
            stage, row, raw = self.rows[evaluator]
            ref = {key: value for key, value in row.items() if key not in ("problem_id", "b_id", "condition", "order", "text")}
            ref.update(stage=stage, freeze_sha256=self.source_pins[stage], contexts_path=stage + "/contexts.jsonl",
                       contexts_sha256=release.sha(raw), row_number=1, raw_line_sha256=release.sha(raw),
                       source_identity={key: row[key] for key in ("problem_id", "b_id", "condition", "order")})
            cells.append({"evaluator": evaluator, "problem_id": "p", "b_id": "b", "condition": "native_full",
                          "order": "cur_first", "label_layout": "AB", "letter_token_ids": self.letters[evaluator], "prompt_ref": ref})
        self.plan = {"schema": release.PARENT_ID + "-plan-v1", "run_id": release.PARENT_ID,
                     "cell_fields": list(release.CELL_FIELDS), "cells": cells, "pairs": [{"problem_id": "p", "b_id": "b"}],
                     "counts": {"cells": 2, "pairs": 1, "problems": 1}, "prompt_policy": {"max_new_tokens": 128}}
        plan_raw = release.json_bytes(self.plan)
        self.put(self.parent_dir / "plan.json", plan_raw)
        frozen = {name: b"def parse_completion(*args, **kwargs):\n    return 'synthetic'\n" for name in release.FROZEN_SOURCES}
        for name, raw in frozen.items():
            self.put(self.parent_dir / name, raw)
        self.parent = {"schema": release.PARENT_ID + "-freeze-v1", "run_id": release.PARENT_ID,
                       "files": {"plan.json": release.record(plan_raw), **{name: release.record(raw) for name, raw in frozen.items()}},
                       "parent_stages": parents}
        self.parent_raw = release.json_bytes(self.parent)
        self.put(self.parent_dir / "freeze.json", self.parent_raw)
        self.patches = {"PARENT_SHA256": release.sha(self.parent_raw), "PARENT_DIGESTS": self.source_pins,
                        "COUNTS": self.plan["counts"], "LETTER_IDS": self.letters}
        for name, value in self.patches.items():
            patch = mock.patch.object(release, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def put(self, path, raw):
        path.write_bytes(raw)
        path.chmod(0o644)

    def publish(self, name="published"):
        target = self.base / name
        receipt = release.prepare(self.root, source_dir=self.sources, output_dir=target)
        return target, receipt

    def install(self, publication, receipt, name="installed", **changes):
        pins = {key: receipt[key] for key in ("stage_sha256", "installer_sha256", "archive_sha256")}
        pins.update(changes)
        return release.install(self.base / name, publication / "stage.tar",
            expect_stage_sha256=pins["stage_sha256"], expect_installer_sha256=pins["installer_sha256"],
            expect_archive_sha256=pins["archive_sha256"])

    def reseal(self, stage, change):
        freeze = release.loads((stage / "freeze.json").read_bytes())
        change(freeze)
        raw = release.json_bytes(freeze)
        self.put(stage / "freeze.json", raw)
        return release.sha(raw)

    def test_deterministic_publication_installation_and_exact_prompts(self):
        first, receipt = self.publish("first")
        second, other = self.publish("second")
        self.assertEqual(receipt, other)
        self.assertEqual((first / "stage.tar").read_bytes(), (second / "stage.tar").read_bytes())
        self.assertEqual(receipt["installer_sha256"], release.sha(self.release_raw))
        seal = release.verify_bundle(first / "stage", receipt["stage_sha256"])
        prompts = [release.loads(raw)["text"] for raw in (first / "stage" / "prompts.jsonl").read_bytes().splitlines()]
        self.assertEqual(prompts, [self.rows[name][1]["text"] for name in release.EVALUATORS])
        self.assertEqual((first / "stage" / "plan.json").read_bytes(), (self.parent_dir / "plan.json").read_bytes())
        self.assertEqual(set(seal["files"]), set((*release.SOURCE_FILES, *release.FROZEN_SOURCES, *release.DATA_FILES,
            "model-metadata/qwen/config.json", "model-metadata/ministral/config.json")))
        installed = self.install(first, receipt)
        self.assertTrue(installed["installed"])
        release.verify_bundle(self.base / "installed" / "stage", receipt["stage_sha256"])

    def test_create_only_refuses_complete_and_partial_outputs(self):
        publication, receipt = self.publish()
        original = (publication / "stage.tar").read_bytes()
        with self.assertRaises(FileExistsError):
            release.prepare(self.root, source_dir=self.sources, output_dir=publication)
        self.assertEqual((publication / "stage.tar").read_bytes(), original)
        partial = self.base / "partial"
        partial.mkdir()
        marker = partial / "unrelated"
        marker.write_text("not ours")
        with self.assertRaises(FileExistsError):
            self.install(publication, receipt, "partial")
        self.assertEqual(marker.read_text(), "not ours")
        self.assertEqual(set(path.name for path in partial.iterdir()), {"unrelated"})

    def test_independent_stage_installer_and_archive_pins_are_required(self):
        publication, receipt = self.publish()
        for key in ("stage_sha256", "installer_sha256", "archive_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.install(publication, receipt, **{key: "0" * 64})
            self.assertFalse((self.base / "installed").exists())
        with self.assertRaises(ValueError):
            release.verify_bundle(publication / "stage", "f" * 64)

    def test_bootstrap_refuses_release_tamper_before_execution(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        marker = self.base / "bootstrap-executed"
        self.put(stage / "release.py", ("open(" + repr(str(marker)) + ", 'w').write('bad')\n").encode())
        for pin in (receipt["stage_sha256"], "0" * 64):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                release.bootstrap(stage, pin)
        self.assertFalse(marker.exists())

    def test_foreign_release_identity_is_rejected_even_with_replacement_pin(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        pin = self.reseal(stage, lambda seal: seal.update(run_id="foreign-stage"))
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, pin)

    def test_tampered_source_and_foreign_files_are_refused_without_execution(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        marker = self.base / "executed"
        self.put(stage / "engine.py", ("open(" + repr(str(marker)) + ", 'w').write('bad')\n").encode())
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, receipt["stage_sha256"])
        with self.assertRaises(ValueError):
            release.load_module(stage, "engine", release.loads((stage / "freeze.json").read_bytes()))
        self.assertFalse(marker.exists())
        self.put(stage / "engine.py", b"VALUE = 'synthetic'\n")
        self.put(stage / "foreign-score.jsonl", b"{}\n")
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, receipt["stage_sha256"])

    def test_foreign_or_changed_parent_and_plan_remain_rejected_after_reseal(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        original = (stage / "plan.json").read_bytes()
        foreign = copy.deepcopy(self.plan)
        foreign["cells"][0]["problem_id"] = "foreign"
        self.put(stage / "plan.json", release.json_bytes(foreign))
        pin = self.reseal(stage, lambda seal: seal["files"].update({"plan.json": release.record((stage / "plan.json").read_bytes())}))
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, pin)
        self.put(stage / "plan.json", original)
        self.put(stage / "parent-freeze.json", b"{}\n")
        pin = self.reseal(stage, lambda seal: seal["files"].update({"plan.json": release.record(original), "parent-freeze.json": release.record(b"{}\n")}))
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, pin)

    def test_prompt_order_and_exact_utf8_commitments_are_independent_of_manifest(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        lines = (stage / "prompts.jsonl").read_bytes().splitlines(keepends=True)
        self.put(stage / "prompts.jsonl", b"".join(reversed(lines)))
        pin = self.reseal(stage, lambda seal: seal["files"].update({"prompts.jsonl": release.record((stage / "prompts.jsonl").read_bytes())}))
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, pin)

    def test_source_raw_row_and_whole_context_pin_are_authenticated(self):
        stage, row, raw = self.rows["qwen"]
        self.put(self.root / stage / "contexts.jsonl", raw + b"{}\n")
        target = self.base / "refused"
        with self.assertRaises(ValueError):
            release.prepare(self.root, source_dir=self.sources, output_dir=target)
        self.assertFalse(target.exists())

    def test_genuine_token_length_hash_and_boundary_checks_precede_publication(self):
        cases = {
            "wrong-token-hash": RUNTIME.replace(b"return [ord(char) for char in text]", b"return [ord(char) + 1 for char in text]"),
            "wrong-length": RUNTIME.replace(b"return [ord(char) for char in text]", b"return [ord(char) for char in text][:-1]"),
            "wrong-boundary": RUNTIME.replace(b"return [ord(char) for char in text]", b"return [ord(char) for char in text] if not text.endswith(('A', 'B')) else [0]"),
        }
        for name, runtime in cases.items():
            with self.subTest(name=name):
                self.put(self.sources / "runtime.py", runtime)
                target = self.base / name
                with self.assertRaises(ValueError):
                    release.prepare(self.root, source_dir=self.sources, output_dir=target)
                self.assertFalse(target.exists())

    def test_native_rehearsal_and_cheap_verify_have_distinct_cpu_scope(self):
        publication, receipt = self.publish()
        with mock.patch.object(release, "_source", side_effect=AssertionError("cheap verifier executed source")):
            release.verify_bundle(publication / "stage", receipt["stage_sha256"])
        result = release.rehearse(publication / "stage", receipt["stage_sha256"])
        self.assertEqual(result["native_token_verification"]["cells"], 2)
        self.assertFalse(result["inference_performed"])
        tensor = self.base / "synthetic.safetensors"
        tensor.write_bytes(b"synthetic forbidden bytes")
        with release.cpu_only():
            with self.assertRaises(PermissionError):
                tensor.read_bytes()
            with self.assertRaises(PermissionError):
                socket.socket()
        self.assertEqual(tensor.read_bytes(), b"synthetic forbidden bytes")

    def test_runtime_gate_authenticates_python_packages_and_native_sources(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        freeze = release.verify_bundle(stage, receipt["stage_sha256"])
        policy = release.verify_runtime(stage, freeze)
        native = self.base / "dependencies" / "transformers" / "native.py"
        native.parent.mkdir(parents=True)
        native.write_bytes(b"synthetic native implementation\n")
        policy["runtime"]["versions"] = {"synthetic-package": "1"}
        policy["runtime"]["transformers_sources_sha256"] = {"native.py": release.sha(native.read_bytes())}
        raw = release.json_bytes(policy)
        self.put(stage / "model-policy.json", raw)
        freeze["files"]["model-policy.json"] = release.record(raw)
        distribution = mock.Mock()
        distribution.locate_file.side_effect = lambda name: native.parent.parent / name
        with mock.patch.object(release.importlib.metadata, "version", return_value="1"), \
                mock.patch.object(release.importlib.metadata, "distribution", return_value=distribution):
            self.assertEqual(release.verify_runtime(stage, freeze), policy)
            native.write_bytes(b"foreign native implementation\n")
            with self.assertRaises(ValueError):
                release.verify_runtime(stage, freeze)
        with mock.patch.object(release.importlib.metadata, "version", return_value="2"), self.assertRaises(ValueError):
            release.verify_runtime(stage, freeze)
        policy["runtime"]["python"] = "0.0.0"
        raw = release.json_bytes(policy)
        self.put(stage / "model-policy.json", raw)
        freeze["files"]["model-policy.json"] = release.record(raw)
        with self.assertRaises(ValueError):
            release.verify_runtime(stage, freeze)

    def test_runtime_gate_authenticates_both_fla_distributions_and_source_drift(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        freeze = release.verify_bundle(stage, receipt["stage_sha256"])
        policy = release.verify_runtime(stage, freeze)
        dependencies = self.base / "fla-dependencies"
        distributions = {}
        files = {}
        for distribution, name in (("flash-linear-attention", "fla/layers/linear.py"),
                                   ("fla-core", "fla/ops/core.py")):
            path = dependencies / name
            path.parent.mkdir(parents=True)
            raw = ("synthetic " + distribution + " implementation\n").encode()
            path.write_bytes(raw)
            files[name] = raw
            package = mock.Mock()
            package.files = [Path(name), Path("unrelated/ignored.py")]
            package.locate_file.side_effect = lambda member: dependencies / member
            distributions[distribution] = package
        policy["runtime"]["versions"] = {name: "1" for name in distributions}
        policy["runtime"]["fla_sources_sha256"] = {name: release.sha(raw) for name, raw in files.items()}
        raw = release.json_bytes(policy)
        self.put(stage / "model-policy.json", raw)
        freeze["files"]["model-policy.json"] = release.record(raw)
        with mock.patch.object(release.importlib.metadata, "version", return_value="1"), \
                mock.patch.object(release.importlib.metadata, "distribution", side_effect=distributions.__getitem__):
            self.assertEqual(release.verify_runtime(stage, freeze), policy)
            for name, original in files.items():
                with self.subTest(source=name):
                    (dependencies / name).write_bytes(b"foreign FLA implementation\n")
                    with self.assertRaises(ValueError):
                        release.verify_runtime(stage, freeze)
                    (dependencies / name).write_bytes(original)
            package = distributions["fla-core"]
            package.files.append(Path("fla/ops/unreviewed.py"))
            with self.assertRaises(ValueError):
                release.verify_runtime(stage, freeze)
            package.files.pop()
            package.files = []
            with self.assertRaises(ValueError):
                release.verify_runtime(stage, freeze)

    def test_archive_foreign_path_duplicate_and_symlink_are_rejected(self):
        publication, receipt = self.publish()
        for kind in ("foreign", "duplicate", "symlink"):
            with self.subTest(kind=kind):
                output = io.BytesIO()
                with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                    with tarfile.open(publication / "stage.tar", "r:") as authentic:
                        for member in authentic:
                            if kind == "symlink" and member.name == "stage/engine.py":
                                continue
                            archive.addfile(member, authentic.extractfile(member))
                    name = "../escape" if kind == "foreign" else "stage/engine.py" if kind == "symlink" else "stage/plan.json"
                    member = tarfile.TarInfo(name)
                    member.mode = 0o644
                    if kind == "symlink":
                        member.type, member.linkname = tarfile.SYMTYPE, "../../outside"
                        archive.addfile(member)
                    else:
                        member.size = 3
                        archive.addfile(member, io.BytesIO(b"{}\n"))
                raw = output.getvalue()
                archive_path = self.base / (kind + ".tar")
                self.put(archive_path, raw)
                with self.assertRaises(ValueError):
                    release.inspect_archive(archive_path, expect_stage_sha256=receipt["stage_sha256"], expect_archive_sha256=release.sha(raw))

    def test_symlink_and_mode_tamper_are_refused(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        source = stage / "engine.py"
        source.chmod(0o600)
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, receipt["stage_sha256"])
        source.chmod(0o644)
        source.unlink()
        source.symlink_to(self.sources / "engine.py")
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, receipt["stage_sha256"])

    def test_partial_write_rolls_back_only_new_publication(self):
        target = self.base / "interrupted"
        original_open = os.open
        def interrupted(path, flags, *args, **kwargs):
            if flags & os.O_EXCL and str(path).endswith("/prompts.jsonl"):
                raise OSError("synthetic publication failure")
            return original_open(path, flags, *args, **kwargs)
        with mock.patch.object(os, "open", side_effect=interrupted), self.assertRaises(OSError):
            release.prepare(self.root, source_dir=self.sources, output_dir=target)
        self.assertFalse(target.exists())
        self.assertTrue((self.parent_dir / "plan.json").exists())


if __name__ == "__main__":
    unittest.main()
