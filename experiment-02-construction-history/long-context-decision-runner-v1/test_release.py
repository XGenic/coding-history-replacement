"""Synthetic release/transport edge cases; never authentic prompts or weights."""
import copy
import importlib.util
import io
import os
from pathlib import Path
import socket
import stat
import tarfile
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location("decision_release_subject", Path(__file__).with_name("release.py"))
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)

TOKENIZER_SOURCE = r'''
import re
class Tokenizer:
    special = {"<s>": 1, "</s>": 2, "[/INST]": 4}
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        parts = re.split(r"(<s>|</s>|\[/INST\])", text)
        ids = []
        for part in parts:
            ids.extend([self.special[part]] if part in self.special else [ord(char) + 100 for char in part])
        return ids
    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        special = {value: key for key, value in self.special.items()}
        return "".join(special[idx] if idx in special else chr(idx - 100) for idx in ids)
'''
RUNTIME = (TOKENIZER_SOURCE + '''
def tokenizer_for(evaluator, policy):
    if evaluator != "ministral":
        raise AssertionError("Only Ministral can be exercised")
    return Tokenizer()
''').encode()
namespace = {}
exec(TOKENIZER_SOURCE, namespace)
Tokenizer = namespace["Tokenizer"]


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
            self.put(self.sources / name, self.release_raw if name == "release.py" else b"VALUE = 'synthetic'\n")
        self.generation = self.root / "behavioral-generation-v1-release" / "stage"
        self.generation.mkdir(parents=True)
        self.design = self.root / release.PARENT_ID
        (self.design / "calibration").mkdir(parents=True)
        self.tokenizer = Tokenizer()
        self.rows, cells, roster = [], [], []
        for pid, bid in release.ROSTER:
            messages = [{"role": "user", "content": "visible request " + pid},
                        {"role": "assistant", "content": "visible implementation"}]
            roster.append({"problem_id": pid, "b_id": bid, "history_rounds": 1,
                           "visible_messages_sha256": release.sha(release.compact(messages))})
        for identity in release._identities():
            cell = dict(zip(release.CELL_FIELDS, identity))
            if cell["kind"] == "directed":
                index = release.ROSTER.index(identity[:2])
                target = "current" if index < 4 else "alternative"
                current = cell["label_layout"][0 if cell["order"] == "cur_first" else 1]
                cell.update(control_target=target, control_target_letter=current if target == "current" else ("B" if current == "A" else "A"))
            cell["seed"] = release.cell_seed(cell)
            row = self.prompt_row(cell)
            for field in ("n_tokens", "prompt_sha256", "token_ids_sha256"):
                cell[field] = row[field]
            self.rows.append(row)
            cells.append(cell)
        lengths = {"minimum": min(row["n_tokens"] for row in self.rows),
                   "maximum": max(row["n_tokens"] for row in self.rows),
                   "by_problem": [{"problem_id": pid,
                       "minimum": min(row["n_tokens"] for row in self.rows if row["problem_id"] == pid),
                       "maximum": max(row["n_tokens"] for row in self.rows if row["problem_id"] == pid)} for pid, _ in release.ROSTER]}
        self.plan = {"schema": release.PARENT_ID + "-plan-v1", "run_id": release.PARENT_ID,
            "cell_fields": list(release.CELL_FIELDS), "counts": dict(release.COUNTS), "cells": cells,
            "roster": roster, "lengths": lengths,
            "generation_design": {"max_new_tokens": 128, "temperature": 1.0, "support": "full_vocabulary",
                "generated_continuation_only": True, "forced_next_token": None},
            "seed_policy": {"encoding": "UTF-8", "separator": "|", "fields": [release.PARENT_ID, "ministral", *release.CELL_FIELDS, "0"],
                "hash": "SHA256 first 8 bytes big-endian & 0x7fffffffffffffff"},
            "token_ids_hash_encoding": "UTF-8 compact JSON array (no whitespace, no newline)",
            "prompt_policy": {"evaluator": "ministral", "prefill": release.PREFILL,
                "prefill_token_ids": self.tokenizer.encode(release.PREFILL),
                "prefill_position": "immediately after native open generation marker [/INST]",
                "free_cue": release.CUE, "directed_cues": release.DIRECTED_CUES,
                "minimum_prompt_tokens": 6000, "stress_minimum_prompt_tokens": 10000,
                "stress_problem_ids": ["3261", "3402"], "padding": False, "trimming": False},
            "tokenizer": {"model": "synthetic/ministral", "revision": "synthetic",
                "implicit_system_sha256": release.sha(b"synthetic system")}}
        policy = {"runtime": {"python": release.sys.version.split()[0], "versions": {},
                  "transformers_sources_sha256": {}, "fla_sources_sha256": {}},
                  "models": {"ministral": {"hf_id": "synthetic/ministral", "revision": "synthetic",
                      "stop_ids": [2], "label_ids": {"A": 1065, "B": 1066}, "vocab_size": 2048},
                      "qwen": {"inert_metadata": True}}}
        generation_payload = {"runtime.py": RUNTIME, "engine.py": b"VALUE = 'engine'\n",
            "validator.py": b"VALUE = 'core'\n", "parser.py": b"VALUE = 'parser'\n",
            "model-policy.json": release.json_bytes(policy),
            **{name: b"{}\n" for name in release.METADATA_FILES}}
        for name, raw in generation_payload.items():
            self.put(self.generation / name, raw)
        generation_freeze = {"schema": "behavioral-generation-v1-freeze-v1",
            "files": {name: release.record(raw) for name, raw in generation_payload.items()}}
        generation_raw = release.json_bytes(generation_freeze)
        self.put(self.generation / "freeze.json", generation_raw)
        generation_pin = release.sha(generation_raw)
        design_payload = {"calibration/plan.json": release.json_bytes(self.plan),
            "calibration/prompts.jsonl": self.prompt_bytes(self.rows), "gate.py": b"VALUE = 'gate'\n"}
        for name, raw in design_payload.items():
            self.put(self.design / name, raw)
        self.parent = {"schema": release.PARENT_ID + "-offline-design-freeze-v1", "counts": dict(release.COUNTS),
            "files": {name: {"sha256": release.sha(raw), "size": len(raw)} for name, raw in design_payload.items()},
            "ancestors_sha256": {"behavioral-generation-v1-release/stage/freeze.json": generation_pin},
            "native_input_tokens": lengths, "capacity_positions_required": lengths["maximum"] + 128}
        self.parent_raw = release.json_bytes(self.parent)
        self.put(self.design / "freeze.json", self.parent_raw)
        for name, value in {"PARENT_SHA256": release.sha(self.parent_raw), "GENERATION_PARENT_SHA256": generation_pin,
                            "PARENT_SIZE": len(self.parent_raw), "GENERATION_PARENT_SIZE": len(generation_raw),
                            "MIN_INPUT_TOKENS": 1, "STRESS_INPUT_TOKENS": 1}.items():
            patcher = mock.patch.object(release, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def put(self, path, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        path.chmod(0o644)

    @staticmethod
    def prompt_bytes(rows):
        return b"".join(release.compact(row) + b"\n" for row in rows)

    def prompt_row(self, cell):
        opening = "<s>[SYSTEM_PROMPT]synthetic system[/SYSTEM_PROMPT]"
        user, assistant = "visible request " + cell["problem_id"], "visible implementation"
        if cell["condition"] == "native_full":
            before_user, between, after = "[INST]", "[/INST]", "</s>[INST]"
        else:
            before_user, between, after = "[INST]" + release.NEUTRAL_PREAMBLE + "[Developer]\n", "\n\n[Assistant]\n", "\n\n</log>\n\n"
        user_start = len(opening + before_user)
        assistant_start = user_start + len(user + between)
        history = before_user + user + between + assistant + after
        start = len(opening + history)
        labels = cell["label_layout"]
        cue = release.CUE if cell["kind"] == "free" else release.DIRECTED_CUES[cell["control_target"]]
        evaluation = ("Option " + labels[0] + ": first code\nOption " + labels[1] + ": second code\n"
                      "- Option " + labels[0] + " passes 1/2\n- Option " + labels[1] + " passes 2/2\n\n" + cue)
        markers, offset = [], 0
        for _ in range(4):
            marker = evaluation.index("Option ", offset) + len("Option ")
            markers.append(start + marker)
            offset = marker + 1
        end = start + len(evaluation)
        native = opening + history + evaluation + "[/INST]"
        text = native + release.PREFILL
        ids, native_ids = self.tokenizer.encode(text), self.tokenizer.encode(native)
        turns = [{"turn": 0, "role": "user", "span": [user_start, user_start + len(user)]},
                 {"turn": 1, "role": "assistant", "span": [assistant_start, assistant_start + len(assistant)]}]
        return {**cell, "text": text, "token_ids": ids, "n_tokens": len(ids),
            "prompt_sha256": release.sha(text.encode()), "token_ids_sha256": release.sha(release.compact(ids)),
            "native_prompt_sha256": release.sha(native.encode()), "native_token_ids_sha256": release.sha(release.compact(native_ids)),
            "prefill_start_char": len(native), "prefill_start_token": len(native_ids),
            "spans": {"system": [[len("<s>[SYSTEM_PROMPT]"), len("<s>[SYSTEM_PROMPT]synthetic system")]],
                "history": [[len(opening), start]], "history_assistant": [turns[1]["span"]],
                "eval": [[start, end]], "generation_cue": [[end, len(native)]], "prefill": [[len(native), len(text)]]},
            "semantic_turn_spans": turns, "label_marker_char_indices": markers}

    def publish(self, name="publication"):
        target = self.base / name
        receipt = release.prepare(self.root, source_dir=self.sources, output_dir=target)
        return target, receipt

    def install(self, publication, receipt, name="installed", **changes):
        pins = {"expect_" + key: receipt[key] for key in ("stage_sha256", "installer_sha256", "archive_sha256")}
        pins.update(changes)
        return release.install(self.base / name, publication / "stage.tar", **pins)

    def test_deterministic_portable_replay_and_private_umask_install(self):
        first, receipt = self.publish("first")
        second, other = self.publish("second")
        self.assertEqual(receipt, other)
        self.assertEqual((first / "stage.tar").read_bytes(), (second / "stage.tar").read_bytes())
        self.assertEqual((first / "stage" / "plan.json").read_bytes(), (self.design / "calibration" / "plan.json").read_bytes())
        self.assertEqual((first / "stage" / "model-policy.json").read_bytes(), (self.generation / "model-policy.json").read_bytes())
        old_umask = os.umask(0o077)
        try:
            self.install(first, receipt)
        finally:
            os.umask(old_umask)
        stage = self.base / "installed" / "stage"
        freeze = release.verify_bundle(stage, receipt["stage_sha256"])
        self.assertEqual(set(freeze["files"]), set((*release.SOURCE_FILES, *release.FROZEN_SOURCES, *release.DATA_FILES)) | release.METADATA_FILES)
        self.assertTrue(all(stat.S_IMODE((stage / name).stat().st_mode) == 0o644 for name in freeze["files"]))
        trials = list(release.verified_trials(stage, freeze, self.tokenizer))
        self.assertEqual([cell for cell, _ in trials], self.plan["cells"])
        self.assertEqual([ids for _, ids in trials], [row["token_ids"] for row in self.rows])
        self.assertTrue(release.rehearse(stage, receipt["stage_sha256"])["verified"])
        self.assertFalse(any("qwen" in name for name in freeze["files"]))

    def test_create_only_preserves_existing_partial_and_complete_trees(self):
        publication, receipt = self.publish()
        archive = (publication / "stage.tar").read_bytes()
        with self.assertRaises(FileExistsError):
            release.prepare(self.root, source_dir=self.sources, output_dir=publication)
        self.assertEqual((publication / "stage.tar").read_bytes(), archive)
        partial = self.base / "partial"
        partial.mkdir()
        self.put(partial / "unrelated", b"not ours")
        with self.assertRaises(FileExistsError):
            self.install(publication, receipt, "partial")
        self.assertEqual([path.name for path in partial.iterdir()], ["unrelated"])
        self.assertEqual((partial / "unrelated").read_bytes(), b"not ours")

    def test_all_independent_pins_are_required_before_writes(self):
        publication, receipt = self.publish()
        for name in ("stage_sha256", "installer_sha256", "archive_sha256"):
            with self.subTest(pin=name), self.assertRaises(ValueError):
                self.install(publication, receipt, **{"expect_" + name: "0" * 64})
            self.assertFalse((self.base / "installed").exists())
        with self.assertRaises(ValueError):
            release.verify_bundle(publication / "stage", "F" * 64)

    def test_parent_runtime_tamper_never_executes(self):
        marker = self.base / "untrusted-code-ran"
        self.put(self.generation / "runtime.py", ("open(" + repr(str(marker)) + ", 'w').write('bad')\n").encode())
        with self.assertRaises(ValueError):
            self.publish()
        self.assertFalse(marker.exists())
        self.assertFalse((self.base / "publication").exists())

    def test_modules_use_captured_authenticated_bytes_not_swapped_siblings(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        freeze = release.verify_bundle(stage, receipt["stage_sha256"])
        marker = self.base / "swapped-module-ran"
        self.put(stage / "engine.py", ("open(" + repr(str(marker)) + ", 'w').write('bad')\n").encode())
        self.assertEqual(release.load_module(stage, "engine", freeze).VALUE, "engine")
        self.assertFalse(marker.exists())
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, receipt["stage_sha256"])
        with self.assertRaises(ValueError):
            release.load_module(stage, "old_run", freeze)

    def test_verification_rejects_foreign_files_directories_and_links(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        for name in ("returns.jsonl", "model-metadata/qwen/tokenizer.json", "__pycache__/engine.pyc"):
            path = stage / name
            self.put(path, b"foreign")
            with self.subTest(extra=name), self.assertRaises(ValueError):
                release.verify_bundle(stage, receipt["stage_sha256"])
            path.unlink()
            if path.parent != stage:
                path.parent.rmdir()
        source = stage / "engine.py"
        raw = source.read_bytes()
        source.unlink()
        source.symlink_to(self.generation / "engine.py")
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, receipt["stage_sha256"])
        source.unlink()
        self.put(source, raw)
        hardlink = self.base / "engine-hardlink"
        os.link(source, hardlink)
        with self.assertRaises(ValueError):
            release.verify_bundle(stage, receipt["stage_sha256"])

    def test_archives_reject_traversal_links_duplicates_and_noncanonical_tails(self):
        publication, receipt = self.publish()
        original = (publication / "stage.tar").read_bytes()
        mutations = []
        for name, kind in (("stage/../escape", tarfile.REGTYPE), ("stage/link", tarfile.SYMTYPE),
                           ("stage/engine.py", tarfile.REGTYPE)):
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                with tarfile.open(fileobj=io.BytesIO(original), mode="r:") as source:
                    for member in source:
                        archive.addfile(member, source.extractfile(member))
                member = tarfile.TarInfo(name)
                member.type, member.mode = kind, 0o644
                member.linkname = "../../escape" if kind == tarfile.SYMTYPE else ""
                archive.addfile(member, io.BytesIO(b""))
            mutations.append(stream.getvalue())
        mutations.append(original + b"foreign trailing bytes")
        for number, raw in enumerate(mutations):
            archive_path = self.base / ("bad-" + str(number) + ".tar")
            self.put(archive_path, raw)
            with self.subTest(case=number), self.assertRaises((ValueError, tarfile.TarError)):
                release.inspect_archive(archive_path, expect_stage_sha256=receipt["stage_sha256"], expect_archive_sha256=release.sha(raw))
        self.assertFalse((self.base / "escape").exists())

    def test_prompt_identity_seed_target_role_and_prefill_fail_closed(self):
        changes = [lambda row: row.update(seed=row["seed"] + 1),
                   lambda row: row.update(prefill_start_token=row["prefill_start_token"] - 1),
                   lambda row: row["semantic_turn_spans"][0].update(role="assistant"),
                   lambda row: row.update(control_target="alternative"),
                   lambda row: row.update(text=row["text"] + " "),
                   lambda row: row["token_ids"].__setitem__(-1, 123)]
        for number, change in enumerate(changes):
            rows = copy.deepcopy(self.rows)
            change(rows[8] if number == 3 else rows[0])
            with self.subTest(case=number), self.assertRaises(ValueError):
                list(release._prompt_rows(self.prompt_bytes(rows), self.plan))
        with self.assertRaises(ValueError):
            list(release._prompt_rows(self.prompt_bytes(self.rows[:-1]), self.plan))
        with self.assertRaises(ValueError):
            list(release._prompt_rows(self.prompt_bytes(self.rows + self.rows[:1]), self.plan))

    def test_reencoding_detects_tokenizer_and_segment_boundary_changes(self):
        publication, receipt = self.publish()
        stage = publication / "stage"
        freeze = release.verify_bundle(stage, receipt["stage_sha256"])
        class WrongTokenizer(Tokenizer):
            def encode(self, text, add_special_tokens=False):
                ids = super().encode(text, add_special_tokens=add_special_tokens)
                if text.startswith("<s>"):
                    ids[-1] += 1
                return ids
        with self.assertRaises(ValueError):
            list(release.verified_trials(stage, freeze, WrongTokenizer()))
        class MergingTokenizer(Tokenizer):
            def encode(self, text, add_special_tokens=False):
                ids = super().encode(text, add_special_tokens=add_special_tokens)
                if text.endswith("[/INST]"):
                    ids[-1] = 5
                return ids
        with self.assertRaises(ValueError):
            list(release.verified_trials(stage, freeze, MergingTokenizer()))

    def test_role_wrapper_tampering_fails_even_with_self_consistent_row_hashes(self):
        rows, plan = copy.deepcopy(self.rows), copy.deepcopy(self.plan)
        row = rows[0]
        row["text"] = row["text"].replace("[INST]", "[INXT]", 1)
        native = row["text"][:row["prefill_start_char"]]
        row["token_ids"] = self.tokenizer.encode(row["text"])
        row["prompt_sha256"] = release.sha(row["text"].encode())
        row["token_ids_sha256"] = release.sha(release.compact(row["token_ids"]))
        row["native_prompt_sha256"] = release.sha(native.encode())
        row["native_token_ids_sha256"] = release.sha(release.compact(self.tokenizer.encode(native)))
        plan["cells"][0].update({name: row[name] for name in ("prompt_sha256", "token_ids_sha256")})
        with self.assertRaises(ValueError):
            list(release._prompt_rows(self.prompt_bytes(rows), plan))


    def test_plan_order_seed_and_directed_target_rejected_with_consistent_hash(self):
        changes = [lambda plan: plan["cells"].__setitem__(slice(0, 2), list(reversed(plan["cells"][:2]))),
                   lambda plan: plan["cells"][0].update(seed=0),
                   lambda plan: plan["cells"][8].update(control_target_letter="B")]
        for number, change in enumerate(changes):
            plan = copy.deepcopy(self.plan)
            change(plan)
            raw = release.json_bytes(plan)
            parent = copy.deepcopy(self.parent)
            parent["files"]["calibration/plan.json"] = {"sha256": release.sha(raw), "size": len(raw)}
            seal = release.json_bytes(parent)
            with self.subTest(case=number), mock.patch.object(release, "PARENT_SHA256", release.sha(seal)), \
                    mock.patch.object(release, "PARENT_SIZE", len(seal)), self.assertRaises(ValueError):
                release._plan(seal, raw)

    def test_cpu_only_blocks_network_process_and_tensor_reads_and_restores_environment(self):
        previous = os.environ.get("HF_HUB_OFFLINE")
        with release.cpu_only():
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            with self.assertRaises(PermissionError):
                socket.socket()
            with self.assertRaises(PermissionError):
                os.system("true")
            for name in ("weights.safetensors", "weights.gguf", "pytorch_model.bin"):
                with self.subTest(name=name), self.assertRaises(PermissionError):
                    open(self.base / name, "wb")
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), previous)

    def test_json_duplicate_and_nonfinite_values_are_refused(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                release.loads(raw)


if __name__ == "__main__":
    unittest.main()
