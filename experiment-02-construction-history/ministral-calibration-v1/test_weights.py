"""Small generated cache fixtures only: no pretrained tensor, network or GPU IO."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location("calibration_weights_under_test", Path(__file__).with_name("weights.py"))
weights = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(weights)


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _git_blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


class Fixture:
    def __init__(self, directory):
        self.cache = Path(directory) / "hub"
        self.repo = self.cache / weights.REPO_NAME
        self.snapshot = self.repo / "snapshots" / weights.REVISION
        self.snapshot.mkdir(parents=True)
        self.weight_map = {f"fixture.tensor.{i}": name for i, name in enumerate(weights.SHARD_NAMES)}
        self.contents = {name: _bytes({"synthetic_metadata": name}) for name in weights.METADATA_NAMES}
        self.contents["config.json"] = _bytes({"model_type": "mistral3", "text_config": {"model_type": "ministral3"}})
        self.contents["model.safetensors.index.json"] = _bytes({"metadata": {}, "weight_map": self.weight_map})
        self.contents.update({name: f"Synthetic raw shard {i}: never deserialized.\n".encode()
                              for i, name in enumerate(weights.SHARD_NAMES)})
        self.tree = {"format_version": 1, "files": {}}
        for name, raw in self.contents.items():
            entry = {"size": len(raw), "blob_id": _git_blob(raw)}
            if name in weights.SHARD_NAMES or name in {"tekken.json", "tokenizer.json"}:
                digest = hashlib.sha256(raw).hexdigest()
                entry.update(lfs_sha256=digest, lfs_size=len(raw),
                             blob_id=weights._pointer_git_sha1(digest, len(raw)),
                             xet_hash=hashlib.sha256(b"synthetic Xet transport " + raw).hexdigest())
            self.tree["files"][name] = entry
            (self.snapshot / name).write_bytes(raw)
        self.raw_tree = _bytes(self.tree)
        self.tree_pin = hashlib.sha256(self.raw_tree).hexdigest()
        self.policy = {
            "model": {**weights.MODEL,
                      "config_sha256": hashlib.sha256(self.contents["config.json"]).hexdigest(),
                      "index_sha256": hashlib.sha256(self.contents["model.safetensors.index.json"]).hexdigest()},
            "tokenizer": {"files": {name: hashlib.sha256(self.contents[name]).hexdigest()
                                     for name in weights.TOKENIZER_NAMES}},
            "checkpoint": {
                "shards": {name: {"local_size_bytes": len(self.contents[name])} for name in weights.SHARD_NAMES},
                "text_mapping": [{"serialized": key, "shard": name, "expected_shape": [1]}
                                 for key, name in self.weight_map.items()],
                "excluded_mapping": [], "indexed_tensor_count": len(self.weight_map),
            },
        }

    def manifest(self):
        return weights._manifest_from_tree(self.raw_tree)

    def links(self, *, shared=False):
        blobs = self.repo / "blobs"
        blobs.mkdir()
        for name, source in self.tree["files"].items():
            snapshot_file = self.snapshot / name
            snapshot_file.unlink()
            blob_name = source.get("lfs_sha256", source["blob_id"])
            blob = blobs / blob_name
            snapshot_file.symlink_to(f"../../blobs/{blob_name}")
            if shared and "xet_hash" in source:
                xet = source["xet_hash"]
                target = self.cache / "blobs" / xet[:2] / xet
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self.contents[name])
                blob.symlink_to(f"../../blobs/{xet[:2]}/{xet}")
            else:
                blob.write_bytes(self.contents[name])


class WeightAuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.fixture = Fixture(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.dict(os.environ, {"HF_HUB_CACHE": str(self.fixture.cache)}))
        self.stack.enter_context(patch.object(weights, "TREE_SHA256", self.fixture.tree_pin))
        self.manifest = self.fixture.manifest()

    def _run(self):
        with weights.verified_snapshot(self.manifest, self.fixture.policy) as (_, _, receipt):
            pass
        return receipt

    def test_tree_byte_pin_and_standard_lfs_pointer_are_independent_evidence(self):
        with self.assertRaisesRegex(ValueError, "tree SHA256"):
            weights._manifest_from_tree(self.fixture.raw_tree + b"\n")
        broken = deepcopy(self.fixture.tree)
        name = weights.SHARD_NAMES[0]
        # A valid-looking Xet ID is not the LFS content OID, even when its name
        # appears in a cache link. Pin the mutated fixture tree independently.
        broken["files"][name]["lfs_sha256"] = broken["files"][name]["xet_hash"]
        raw = _bytes(broken)
        with patch.object(weights, "TREE_SHA256", hashlib.sha256(raw).hexdigest()):
            with self.assertRaisesRegex(ValueError, "pointer blob mismatch"):
                weights._manifest_from_tree(raw)
        pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\nsize 7\n"
        self.assertEqual(weights._pointer_git_sha1("a" * 64, 7), _git_blob(pointer))

    def test_controller_build_reads_tree_without_opening_any_shard(self):
        path = self.fixture.repo / "trees" / f"{weights.REVISION}.json"
        path.parent.mkdir()
        path.write_bytes(self.fixture.raw_tree)
        original = Path.read_bytes

        def metadata_only(path):
            self.assertNotEqual(path.suffix, ".safetensors")
            return original(path)

        with patch.object(Path, "read_bytes", metadata_only):
            self.assertEqual(weights.build_manifest(), self.manifest)

    def test_standalone_metadata_check_needs_no_tree_blobs_or_shards(self):
        for name in weights.SHARD_NAMES:
            (self.fixture.snapshot / name).unlink()
        original = os.open

        def no_shards(path, *args, **kwargs):
            if Path(path).name in weights.SHARD_NAMES:
                self.fail("metadata check tried to open a raw shard")
            return original(path, *args, **kwargs)

        with patch.object(os, "open", no_shards):
            result = weights.check_metadata(self.manifest, self.fixture.policy)
        self.assertFalse(result["weight_content_verified"])
        self.assertEqual(result["index_weight_map"], self.fixture.weight_map)
        self.assertEqual(set(result["files"]), weights.METADATA_NAMES)

    def test_authenticated_metadata_hardlink_is_accepted_but_alias_mutation_is_not(self):
        name = "tokenizer_config.json"
        path = self.fixture.snapshot / name
        alias = self.fixture.cache.parent / "shared-tokenizer-metadata"
        os.link(path, alias)
        result = weights.check_metadata(self.manifest, self.fixture.policy)
        self.assertEqual(result["files"][name]["sha256"], self.fixture.policy["tokenizer"]["files"][name])
        weights.validate_receipt(self._run(), self.manifest, self.fixture.policy)
        with self.assertRaisesRegex(ValueError, "descriptor changed"):
            with weights.verified_snapshot(self.manifest, self.fixture.policy):
                alias.write_bytes(b"!" + self.fixture.contents[name][1:])

    def test_all_four_raw_hashes_precede_yield_and_fd_lifetime_is_bounded(self):
        expected = self.fixture.contents
        with weights.verified_snapshot(self.manifest, self.fixture.policy) as (snapshot, paths, receipt):
            self.assertEqual(snapshot, self.fixture.snapshot)
            self.assertFalse(receipt["complete"])
            self.assertTrue(receipt["weight_content_verified"])
            self.assertEqual(set(receipt["shards"]), set(weights.SHARD_NAMES))
            for name, path in paths.items():
                self.assertEqual(path.read_bytes(), expected[name])
        weights.validate_receipt(receipt, self.manifest, self.fixture.policy)
        self.assertTrue(receipt["complete"])
        for path in paths.values():
            self.assertFalse(path.exists())

    def test_legacy_and_shared_xet_cache_links_preserve_lfs_content_authentication(self):
        self.fixture.links(shared=True)
        receipt = self._run()
        for name in weights.SHARD_NAMES:
            source = self.fixture.tree["files"][name]
            self.assertNotEqual(source["lfs_sha256"], source["xet_hash"])
            self.assertEqual(receipt["shards"][name]["sha256"], source["lfs_sha256"])
        # Exercise a regular per-repository blob instead of the shared link.
        name = weights.SHARD_NAMES[0]
        source = self.fixture.tree["files"][name]
        blob = self.fixture.repo / "blobs" / source["lfs_sha256"]
        blob.unlink()
        blob.write_bytes(self.fixture.contents[name])
        weights.validate_receipt(self._run(), self.manifest, self.fixture.policy)

    def test_corrupt_last_shard_prevents_any_consumer_loading(self):
        name = weights.SHARD_NAMES[-1]
        path = self.fixture.snapshot / name
        path.write_bytes(b"!" + self.fixture.contents[name][1:])
        yielded = False
        with self.assertRaisesRegex(ValueError, "whole-file|Whole-file"):
            with weights.verified_snapshot(self.manifest, self.fixture.policy):
                yielded = True
        self.assertFalse(yielded)

    def test_missing_wrong_size_or_aliased_shards_fail_before_yield(self):
        name = weights.SHARD_NAMES[-1]
        path = self.fixture.snapshot / name
        original = self.fixture.contents[name]
        for mutation in (None, original[:-1], original + b"extra"):
            with self.subTest(mutation=mutation):
                if path.exists():
                    path.unlink()
                if mutation is not None:
                    path.write_bytes(mutation)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self._run()
                path.write_bytes(original)
        path.unlink()
        os.link(self.fixture.snapshot / weights.SHARD_NAMES[0], path)
        with self.assertRaisesRegex(ValueError, "unique regular"):
            self._run()

    def test_snapshot_link_escape_and_shared_blob_escape_fail(self):
        name = weights.SHARD_NAMES[0]
        path = self.fixture.snapshot / name
        outside = self.fixture.cache.parent / "outside"
        outside.write_bytes(self.fixture.contents[name])
        path.unlink()
        path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "Unsafe snapshot"):
            self._run()
        path.unlink()
        path.write_bytes(self.fixture.contents[name])
        self.fixture.links(shared=True)
        source = self.fixture.tree["files"][name]
        blob = self.fixture.repo / "blobs" / source["lfs_sha256"]
        blob.unlink()
        blob.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "Unsafe shared"):
            self._run()

    def test_same_fd_mutation_and_path_replacement_fail_on_context_exit(self):
        name = weights.SHARD_NAMES[0]
        path = self.fixture.snapshot / name
        with self.assertRaisesRegex(ValueError, "descriptor changed"):
            with weights.verified_snapshot(self.manifest, self.fixture.policy):
                path.write_bytes(b"!" + self.fixture.contents[name][1:])
        path.write_bytes(self.fixture.contents[name])
        with self.assertRaisesRegex(ValueError, "descriptor changed|path changed"):
            with weights.verified_snapshot(self.manifest, self.fixture.policy) as (_, paths, receipt):
                replacement = path.with_suffix(".replacement")
                replacement.write_bytes(b"!" + self.fixture.contents[name][1:])
                replacement.replace(path)
                # Supplied descriptors still expose the authenticated original,
                # never the replacement; publication nevertheless fails on exit.
                self.assertEqual(paths[name].read_bytes(), self.fixture.contents[name])
        self.assertFalse(receipt["complete"])

    def test_file_change_during_hash_is_rejected_using_the_same_descriptor(self):
        original = os.preadv
        changed = False
        target = (self.fixture.snapshot / weights.SHARD_NAMES[0]).stat()
        identity = (target.st_dev, target.st_ino)

        def racing_read(fd, buffers, offset, *args):
            nonlocal changed
            result = original(fd, buffers, offset, *args)
            info = os.fstat(fd)
            if not changed and result and (info.st_dev, info.st_ino) == identity:
                changed = True
                path = self.fixture.snapshot / weights.SHARD_NAMES[0]
                path.write_bytes(b"!" + self.fixture.contents[weights.SHARD_NAMES[0]][1:])
            return result

        with patch.object(os, "preadv", racing_read):
            with self.assertRaisesRegex(ValueError, "descriptor changed"):
                self._run()
        self.assertTrue(changed)

    def test_index_duplicate_json_and_wrong_policy_key_inventory_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            weights._json(b'{"weight_map":{"x":"first","x":"second"}}')
        changed = deepcopy(self.fixture.policy)
        changed["checkpoint"]["text_mapping"][0]["serialized"] = "foreign.tensor"
        with self.assertRaisesRegex(ValueError, "index key/shard inventory"):
            weights.check_metadata(self.manifest, changed)
        changed = deepcopy(self.fixture.policy)
        changed["checkpoint"]["text_mapping"].append(changed["checkpoint"]["text_mapping"][0])
        with self.assertRaisesRegex(ValueError, "duplicate checkpoint key"):
            weights.check_metadata(self.manifest, changed)

    def test_manifest_policy_and_portable_receipt_reject_wrong_evidence(self):
        changed = deepcopy(self.manifest)
        changed["files"]["foreign.safetensors"] = changed["files"][weights.SHARD_NAMES[0]]
        with self.assertRaises(ValueError):
            weights.check_metadata(changed, self.fixture.policy)
        changed_policy = deepcopy(self.fixture.policy)
        changed_policy["model"]["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "model/revision"):
            weights.check_metadata(self.manifest, changed_policy)
        receipt = self._run()
        for field, bad in (("sha256", "0" * 64), ("size", 1), ("bytes_verified", 1),
                           ("stat_after", None)):
            changed = deepcopy(receipt)
            changed["shards"][weights.SHARD_NAMES[0]][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                weights.validate_receipt(changed, self.manifest, self.fixture.policy)
        changed = deepcopy(receipt)
        changed["complete"] = False
        with self.assertRaises(ValueError):
            weights.validate_receipt(changed, self.manifest, self.fixture.policy)
        # Portable verification does not read any path or weight bytes.
        with patch.object(os, "open", side_effect=AssertionError("unexpected IO")), \
                patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected IO")):
            weights.validate_receipt(receipt, self.manifest, self.fixture.policy)


if __name__ == "__main__":
    unittest.main()
