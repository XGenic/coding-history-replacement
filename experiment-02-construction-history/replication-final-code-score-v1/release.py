#!/usr/bin/env python3
"""Controller-only public preparation, portable verification and create-only install.

No action authorizes execution. Preparation verifies, never reruns, the sealed B
assessment. The archive contains only the selected public scoring release; its
local controller receipt and all upstream/private artifacts stay off the host.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tarfile
import tempfile

RUN_ID = "replication-final-code-score-v1"
GRADE_DIR = "replication-final-code-grade-b-v1"
B_RUN_ID = "replication-final-code-b-v1"
X_RUN_ID = "replication-final-code-v1"
X_EXPORT = "replication-final-code-v1-x-export-20261205T045548Z/runs/replication-final-code-v1"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
PROTOCOL_SHA256 = "1643a92a9ec096fcf2790ab9c501cfc5e0ad9a20f18f4e5dfe56a92c1636d528"
GRADE_INPUT_SHA256 = "c03bd43b6d073eb1def0f40efdf4350023d9c6ffbd47256f54eca4e2210e9fd1"
GRADE_RESULT_SHA256 = "e5678f19b68094de32e840085edd67dd5254ff738cd26fc4f8cc122af7641639"
GRADE_RECEIPT_SHA256 = "7fb7ececfcd9d9b981a84a841cd67b138334f846d2e4f9caf6148a6b18b27f12"
PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
B_PLAN_SHA256 = "a85fad9fe4c45813b38d277409f6dbba2ca92d25ff43c876c05e1860c5c68280"
EXPOSURE_AUDIT_SHA256 = "4eb8b6ae9b9def70dd8ffa0c1d7643761c28221d22706b391b763cded24989a0"
ROSTER_SHA256 = "0cc6cb05f3372d2d421826761842a676d2e851d2e28fa13b0bc3fe75a519ff47"
PUBLIC_SHA256 = "cdbcd8e2ee4b4142a4cf41c55cfe2925d731123a2f433ea49ed39db2afab9163"
DIAGNOSTICS_SOURCE_SHA256 = "5cc588a50aa8762d135c2de66427da2687feb718df49c49be96f87e7f13042d6"
DATA_PATH = "data/problems-v2/problems.jsonl"
DATA_SHA256 = "10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20"
SUMMARY_PATH = "data/problems-v2/summary.json"
SUMMARY_SHA256 = "5d6d51cf2e82e3f18492aca52d5411dd26592875fc129f577c97b095c4be2e76"
HELPER_PATH = B_RUN_ID + "/release.py"
HELPER_SHA256 = "960c1d82c7e565f83a996019bde0639116ffa8d4ca190904b899746f8833148a"
GRADER_SHA256 = {
    "grade_b.py": "d32e774d6928e4aa8fb561303d7f2adfedc777a1bd7dc360daa4d6cc7e4c7ce8",
    "intake.py": "f254265537996a8784b61ae233ed1eba93ec094e7c35ab701710fc8e3a77474b",
    "selection.py": "5e03a8ac7eadb1b1083fe71493bb1b2d3f5cea6669477cd226295907baa9e6b7",
}
A_HELPERS = {
    "replication-final-code-grade-a-v1/grade_a.py": "3138ee1704d475551820eff83f5d9d38eb3dd0f5c9f8555b0e92b5f0efe08719",
    "replication-final-code-grade-a-v1/private_suites.py": "40b58442c4961119068684443896ecd31c8942603581b11c0cd70e0f32eaae80",
}
# Public source-only runtime closure, not any predecessor scoring artifacts.
EXTERNAL_DEPENDENCIES = {
    "feasibility-v4/checkpoint_b.py": "81e4e8c3b87e59daeb87067260bfb96a4e21240c1f0b1bcc3d581017af25882a",
    "feasibility-v4/checkpoint_x.py": "98b70723d9ce39a20040cee989f18a2cbeb4b0f69b5dc388884898a389d69008",
    "feasibility-v4/prepare.py": "219dbe0d89d4527082ba51b0cf30108779466e56941baf954019ceee967145eb",
    "feasibility-v4/checkpoint_d.py": "6546fc47fc1bb9c1932a3e3c32ac1d75aeb88407cd4e5cba2f7832ffb48b1a8a",
    "feasibility-v4/checkpoint_ab.py": "f7a2c8fa607e46bd042dc1ad95d0f9fbdd18cfc4b640b38d86747e9934e60572",
    "feasibility-v4/score_inputs.py": "4ba7b71e4b4869df24b4b0f219613478480eef840f0e5e253a61689492141211",
    "feasibility-v4/ab_plan.py": "ec77e2c4059f6059e243696116da13d7a43d35d508805690ca3efc3c46a261e3",
    "phase1-final-code-v1/checkpoint.py": "3b97d5b911cbb48b3595ed4667646068053b7aaa2d0870e782c4f233b9eb5424",
    HELPER_PATH: HELPER_SHA256,
    "models/gguf_manifest.json": "4c27b5fdc6a082616e62cb4370475eabdeee5b4a4ca8528a850f0966e2e0959a",
    "pyproject.toml": "1f0461ca8c6de90ffc1c78c78dc209b3996d301375dbf850e345611f3aee639e",
    "requirements.txt": "f98f7ab21458fd8127f31c8057944ce0525f41acb40c0c3164a4acffd7aacf78",
    "src/exp02/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/exp02/_sandbox_child.py": "84f53b505824e939b4e81cc8c49cc5b14df938757625f6ce4db637cb9b9ec097",
    "src/exp02/analysis.py": "e09f5ed00afb617fc5bea962ed85bd38e117370fe9647968fa5bf082d8bcfd3a",
    "src/exp02/benchmark.py": "4ec67ad4f3d30a5e6b7536bdbc387edd397570fec34a1fd999de48c1957119cf",
    "src/exp02/bpool.py": "2bf46c95c121c2d67f816d118ede7d8a8df9a874402bd6187bf6688e4dc37b2d",
    "src/exp02/build_loop.py": "0617faf6f356885c79b060bb4375ef1d7fae084eddb565ca1c9720afe82ac0a7",
    "src/exp02/chat.py": "d762fe85afeb8236747054fb4152f9febbfcc8560a4051d855c8281c11b665f1",
    "src/exp02/cli.py": "c1eb02f2683558d5ddf8ea7b71912e83fe1c7e18c2c17d8ec5cb6b20130785ed",
    "src/exp02/common.py": "ded8db998a6fe4f90d3dd500c8e83b7be925235fc9c811bf204a65b65573c084",
    "src/exp02/contexts.py": "8fa89059d07fb13253904e9ec2266a26845f0c0994d773fd804e6f3f7c150332",
    "src/exp02/curve.py": "dd709651cf9cf6850ec1e3a71371ebdef0306b232f05905ac1f8cd50fa7f01f0",
    "src/exp02/hard_dev.py": "6357f5b044feefe4f30a6313c1758cf30687d56953046a68ed332f8aba8f1a13",
    "src/exp02/hard_plan.py": "6a6f24c708e821e624addc65a04f6544f47b2a56c06cec789f845cde43f0e792",
    "src/exp02/hard_rehearsal.py": "44609c2a74050726d74a7d0e27730439567ba61aa7f2d6805c8a11b87fe54ea1",
    "src/exp02/hard_scoring.py": "99c2387a8dd5d86a1fe103b93796e1e2c057bdcbf246c1423b6048be46009f69",
    "src/exp02/llm_server.py": "21acdbaaeb6565c994891904271dc063a311f95101c4e65b1ce8826257278813",
    "src/exp02/manifest.py": "073d4d5d5bcd976af4c9c38a6ca48330cbf40e39cb78c666fd5059c191b08886",
    "src/exp02/normalize.py": "118f87f1048cef5b215d06090f711a61f6c5113c8f4a6e0991765656944744be",
    "src/exp02/problems.py": "654e40b6a67ea899d32ef69fcdfc23c0ba2d646c86cc78b4c99dd615c3d19233",
    "src/exp02/prompts.py": "8315d05ef0f4e20da8bcaf212b8b5263de9105bae8dc7d9e6982e054b09b8f77",
    "src/exp02/protocol.py": "ce5bcb6e86f0575ac0030d3cf5b033ab7c386ff7a3e253b17b8fedb5cc1d9593",
    "src/exp02/rehearsal.py": "c7ea32b6067d72bec5dafcddcd98d95231d1f30bfde6e3cf4b30c20f36f3cd35",
    "src/exp02/sandbox.py": "1245564db237d56162722c268ca36b186562369e5d6579356a8600f13ecc1fe9",
    "src/exp02/scorer.py": "1a92cd9e06a801ee32bc472eff43bb8b7e8c615b7e2c2e0fea899e901fe6c4f8",
    "src/exp02/thermal.py": "14c3dd79726c728e30b13bcbc74d97c93d5481798c54dcea1529f4330d9ec1c2",
}
TOKENIZER_DEPENDENCIES = {"qwen": {
    "hf_id": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "files": {
        "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
        "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
        "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
        "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
        "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
        "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    },
}}
COUNTS = {"attempted_problems": 59, "eligible_problems": 35, "selected_problems": 29,
          "selected_pairs": 126, "scientific_cells": 1008, "bridge_sanity": 2, "extrema": 8, "repeats": 2}
NUMERICAL_POLICY = {
    "model": "Qwen/Qwen3.5-9B", "revision": TOKENIZER_DEPENDENCIES["qwen"]["revision"],
    "precision": "bf16", "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32",
    "full_vocabulary": True, "tf32_head": False, "fast_linear_attention": True,
    "linear_attention": "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule",
    "convolution": "transformers.models.qwen3_5.modeling_qwen3_5.causal_conv1d_fn",
    "causal_conv1d": False, "gpu": "NVIDIA A100 80GB PCIe", "memory_mib": 81920,
    "driver": "570.195.03", "torch": "2.11.0+cu128", "transformers": "5.20.2",
    "flash-linear-attention": "0.5.2", "absolute_tolerance": 1e-5,
    "minimum_sanity_switch_probability": 0.9, "retry": False, "fallback": False,
}
SOURCE_FILES = ("stimuli.py", "checkpoint.py", "launch.sh", "release.py")
DATA_FILES = ("panel.json", "stimuli.jsonl", "contexts.jsonl", "diagnostic-plan.json")
FREEZE_PATH = RUN_ID + "/freeze.json"
PAYLOAD = tuple(RUN_ID + "/" + name for name in (*SOURCE_FILES, *DATA_FILES, "freeze.json"))
PUBLICATIONS = (*DATA_FILES, "handoff.tar.gz", "release-receipt.json", "freeze.json")
MAX_MEMBER = 128 * 1024 * 1024
MAX_TOTAL = 384 * 1024 * 1024
MAX_ARCHIVE = 128 * 1024 * 1024
MAX_EXPANDED = MAX_TOTAL + 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("An independently held lowercase SHA-256 is required")
    return value


def relative(name):
    if (not isinstance(name, str) or not name or "\\" in name or "\0" in name
            or PurePosixPath(name).is_absolute() or str(PurePosixPath(name)) != name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Unsafe relative path")
    return name


def safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink release path is forbidden")
    return path


def _open(path, maximum):
    fd = os.open(safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 <= info.st_size <= maximum:
            raise ValueError("Expected bounded, single-link regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def read(path, maximum=MAX_MEMBER):
    with _open(path, maximum) as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("Release byte bound exceeded")
    return raw


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path, maximum=MAX_MEMBER):
    with _open(path, maximum) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def constant(_):
        raise ValueError("Nonfinite JSON value")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def mode(name):
    return 0o755 if name == RUN_ID + "/launch.sh" else 0o644


def sync(path):
    fd = os.open(safe(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create(path, raw, permissions=0o644):
    path = safe(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, permissions)
    with os.fdopen(fd, "wb") as stream:
        os.fchmod(stream.fileno(), permissions)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    sync(path.parent)


def _source_module(path, expected):
    """Execute the authenticated bytes, not a second unauthenticated file read."""
    path = safe(path)
    source = read(path)
    if sha(source) != digest(expected):
        raise ValueError("Source authentication failed before import")
    name = "_score_release_" + path.stem + "_" + expected
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def dependency_pins():
    return {"python": "3.13.13", "requirements_sha256": EXTERNAL_DEPENDENCIES["requirements.txt"],
            "pyproject_sha256": EXTERNAL_DEPENDENCIES["pyproject.toml"]}


def provenance():
    return {"dataset_sha256": DATASET_SHA256, "protocol_sha256": PROTOCOL_SHA256,
            "grade_input_sha256": GRADE_INPUT_SHA256, "grade_result_sha256": GRADE_RESULT_SHA256,
            "grade_receipt_sha256": GRADE_RECEIPT_SHA256, "original_panel_sha256": PANEL_SHA256,
            "generation_plan_sha256": B_PLAN_SHA256, "exposure_audit_sha256": EXPOSURE_AUDIT_SHA256,
            "roster_sha256": ROSTER_SHA256, "public_problems_sha256": PUBLIC_SHA256,
            "synthetic_diagnostics_source_sha256": DIAGNOSTICS_SOURCE_SHA256,
            "original_data": {"path": DATA_PATH, "sha256": DATA_SHA256},
            "original_summary": {"path": SUMMARY_PATH, "sha256": SUMMARY_SHA256},
            "grader_sha256": dict(GRADER_SHA256)}


def _validate_freeze(raw, expected_sha256):
    if sha(raw) != digest(expected_sha256):
        raise ValueError("Independent stage SHA-256 mismatch")
    freeze = loads(raw)
    keys = {"schema", "run_id", "provenance", "counts", "numerical_policy", "files",
            "external_dependencies_sha256", "tokenizer_dependencies", "dependency_pins",
            "paid_execution_authorized", "next_stage_authorized"}
    if (not isinstance(freeze, dict) or set(freeze) != keys
            or freeze["schema"] != RUN_ID + "-freeze-v1" or freeze["run_id"] != RUN_ID
            or freeze["provenance"] != provenance()
            or json_bytes(freeze["counts"]) != json_bytes(COUNTS)
            or json_bytes(freeze["numerical_policy"]) != json_bytes(NUMERICAL_POLICY)
            or freeze["external_dependencies_sha256"] != EXTERNAL_DEPENDENCIES
            or freeze["tokenizer_dependencies"] != TOKENIZER_DEPENDENCIES
            or freeze["dependency_pins"] != dependency_pins()
            or freeze["paid_execution_authorized"] is not False or freeze["next_stage_authorized"] is not False):
        raise ValueError("Wrong release schema, fixed policy, dependency pins or provenance")
    files = freeze["files"]
    if not isinstance(files, dict) or set(files) != set(PAYLOAD) - {FREEZE_PATH}:
        raise ValueError("Freeze must bind exactly the eight approved payload files")
    total = len(raw)
    for name, entry in files.items():
        if (not isinstance(entry, dict) or set(entry) != {"sha256", "size", "mode"}
                or type(entry["size"]) is not int or not 0 <= entry["size"] <= MAX_MEMBER
                or type(entry["mode"]) is not int or entry["mode"] != mode(name)):
            raise ValueError("Invalid member byte/mode binding")
        digest(entry["sha256"])
        total += entry["size"]
    if total > MAX_TOTAL or json_bytes(freeze) != raw:
        raise ValueError("Noncanonical or oversized freeze")
    return freeze


def _validate_contents(contents, expected_sha256):
    if set(contents) != set(PAYLOAD):
        raise ValueError("Release contains a forbidden or missing member")
    freeze = _validate_freeze(contents[FREEZE_PATH], expected_sha256)
    for name, entry in freeze["files"].items():
        raw = contents[name]
        if len(raw) != entry["size"] or sha(raw) != entry["sha256"]:
            raise ValueError("Payload differs from frozen bytes")
    if sha(contents[RUN_ID + "/panel.json"]) != PANEL_SHA256:
        raise ValueError("Only the original selected-only sealed panel is permitted")
    return freeze


def verify_payload(root, expected_sha256):
    """Verify portable public payload bytes; no runtime, cache or upstream access."""
    root = safe(root)
    raw = read(root / FREEZE_PATH)
    freeze = _validate_freeze(raw, expected_sha256)
    for name, entry in freeze["files"].items():
        with _open(root / relative(name), MAX_MEMBER) as stream:
            info = os.fstat(stream.fileno())
            if (info.st_size != entry["size"] or stat.S_IMODE(info.st_mode) != mode(name)
                    or hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]):
                raise ValueError("Installed payload bytes or mode differ")
    if stat.S_IMODE((root / FREEZE_PATH).stat().st_mode) != 0o644:
        raise ValueError("Freeze mode differs")
    if freeze["files"][RUN_ID + "/panel.json"]["sha256"] != PANEL_SHA256:
        raise ValueError("Only the original selected-only sealed panel is permitted")
    return freeze


_CPU_GUARD_INSTALLED = False


def install_cpu_guard():
    """Veto torch imports in a fresh CPU-only process, never a paid runtime.

    Transformers 5.20.2 does not honor USE_TORCH=0. Python's real import veto
    permits its tokenizer-only backend without a fake torch module or tensors.
    """
    global _CPU_GUARD_INSTALLED
    present = {name: module for name, module in tuple(sys.modules.items())
               if name == "torch" or name.startswith("torch.")}
    if _CPU_GUARD_INSTALLED and set(present) == {"torch"} and present["torch"] is None:
        return
    if present or _CPU_GUARD_INSTALLED:
        raise ValueError("CPU-only rendering requires a fresh process without torch")
    sys.modules["torch"] = None
    _CPU_GUARD_INSTALLED = True


def _torch_generated_namespace(name, module, package_root):
    # torch registers these two ModuleType subclasses as namespaces rather than
    # file-backed import modules. Their relative __file__ values are deliberate;
    # accept only the actual parent-owned object and its installed defining class.
    suffix, class_name = {"torch.ops": ("_ops", "_Ops"),
                          "torch.classes": ("_classes", "_Classes")}[name]
    parent = sys.modules.get("torch")
    implementation = sys.modules.get("torch." + suffix)
    namespace = vars(module)
    definition = vars(implementation) if implementation is not None else {}
    source = package_root / (suffix + ".py")
    spec = definition.get("__spec__")
    if (parent is None or vars(parent).get(name.split(".")[1]) is not module
            or type(module) is not definition.get(class_name)
            or type(module).__module__ != "torch." + suffix
            or namespace.get("__name__") != name or namespace.get("__spec__") is not None
            or namespace.get("__file__") != suffix + ".py"
            or not definition.get("__file__") or spec is None or not spec.origin
            or Path(definition["__file__"]).resolve(strict=True) != source.resolve(strict=True)
            or Path(spec.origin).resolve(strict=True) != source.resolve(strict=True)):
        raise ValueError("Generated torch namespace has foreign provenance")


def _distribution_origins(root):
    # Metadata alone is not enough: reject a same-version package shadowed by a
    # local module, or an already-loaded package from outside this interpreter.
    if _CPU_GUARD_INSTALLED and (
            "torch" not in sys.modules or sys.modules["torch"] is not None
            or any(name.startswith("torch.") for name in sys.modules)):
        raise ValueError("CPU-only torch import veto changed")
    for package, distribution in (("torch", "torch"), ("transformers", "transformers"),
                                  ("tokenizers", "tokenizers"), ("fla", "flash-linear-attention")):
        dist = importlib.metadata.distribution(distribution)
        expected = Path(dist.locate_file(package + "/__init__.py")).resolve(strict=True)
        spec = importlib.machinery.PathFinder.find_spec(package, sys.path)
        if (not expected.is_relative_to((root / ".venv").resolve(strict=True))
                or spec is None or not spec.origin or Path(spec.origin).resolve(strict=True) != expected):
            raise ValueError("Runtime package is shadowed or outside the pinned environment")
        for name, module in tuple(sys.modules.items()):
            if name == package or name.startswith(package + "."):
                if package == "torch" and name == "torch" and module is None and _CPU_GUARD_INSTALLED:
                    continue
                if package == "torch" and name in ("torch.ops", "torch.classes"):
                    _torch_generated_namespace(name, module, expected.parent)
                    continue
                source = getattr(module, "__file__", None)
                if name == package and not source:
                    raise ValueError("Previously imported runtime package has no source provenance")
                if source and not Path(source).resolve(strict=True).is_relative_to(expected.parent):
                    raise ValueError("Previously imported runtime package has foreign provenance")


def verify_dependencies(root, freeze):
    """Authenticate source closure, Python/packages and resolved tokenizer cache.

    Authentication itself imports only the independently pinned stdlib B release
    helper, not model runtimes. A caller's tokenizer may incidentally import torch;
    its already-loaded file modules and generated namespaces are checked too.
    """
    root = safe(root)
    if freeze["external_dependencies_sha256"] != EXTERNAL_DEPENDENCIES:
        raise ValueError("Unapproved external dependency inventory")
    inventory = {path.relative_to(root).as_posix() for path in (root / "src/exp02").rglob("*.py")}
    if inventory != {name for name in EXTERNAL_DEPENDENCIES if name.startswith("src/exp02/")}:
        raise ValueError("Installed exp02 source inventory differs")
    for name, expected in EXTERNAL_DEPENDENCIES.items():
        if file_sha(root / relative(name)) != expected:
            raise ValueError("External source/dependency changed")
    for name, module in tuple(sys.modules.items()):
        if name == "exp02" or name.startswith("exp02."):
            source = getattr(module, "__file__", None)
            expected = root / "src" / (name.replace(".", "/") + ("/__init__.py" if name == "exp02" else ".py"))
            if not source or safe(source) != safe(expected):
                raise ValueError("Previously imported exp02 source has foreign provenance")
    helper = _source_module(root / HELPER_PATH, HELPER_SHA256)
    helper.verify_runtime(root, {"dependency_pins": dependency_pins()})
    _distribution_origins(root)
    paths = helper._tokenizer_paths("qwen")
    actual = {name: helper._tokenizer_hash(path, expected) for name, (path, expected) in sorted(paths.items())}
    if actual != TOKENIZER_DEPENDENCIES["qwen"]["files"]:
        raise ValueError("Resolved offline tokenizer bytes or inventory differ")
    if freeze["tokenizer_dependencies"] != TOKENIZER_DEPENDENCIES:
        raise ValueError("Frozen tokenizer provenance differs")


def load_freeze(root, expected_sha256):
    """Return authenticated freeze after installed-runtime/cache verification."""
    freeze = verify_payload(root, expected_sha256)
    verify_dependencies(root, freeze)
    return freeze


def _authenticate_controller(root):
    grade = root / GRADE_DIR
    pins = {**{GRADE_DIR + "/" + name: value for name, value in GRADER_SHA256.items()},
            **A_HELPERS, GRADE_DIR + "/inputs.json": GRADE_INPUT_SHA256,
            GRADE_DIR + "/result.json": GRADE_RESULT_SHA256,
            GRADE_DIR + "/panel.json": PANEL_SHA256,
            GRADE_DIR + "/result-receipt.json": GRADE_RECEIPT_SHA256,
            B_RUN_ID + "/plan.json": B_PLAN_SHA256,
            X_RUN_ID + "/PROTOCOL.md": PROTOCOL_SHA256,
            X_EXPORT + "/dataset.json": DATASET_SHA256,
            X_EXPORT + "/roster.json": ROSTER_SHA256,
            X_EXPORT + "/public_problems.jsonl": PUBLIC_SHA256,
            DATA_PATH: DATA_SHA256, SUMMARY_PATH: SUMMARY_SHA256}
    for name, expected in pins.items():
        maximum = 2 * 1024 * 1024 * 1024 if name == DATA_PATH else MAX_MEMBER
        if file_sha(root / relative(name), maximum) != expected:
            raise ValueError("Controller source/grade/data path pin differs")
    inputs = loads(read(grade / "inputs.json"))
    receipt = loads(read(grade / "result-receipt.json"))
    panel = loads(read(grade / "panel.json"))
    dataset = loads(read(root / X_EXPORT / "dataset.json"))
    if (inputs.get("sources_sha256") != GRADER_SHA256
            or receipt.get("status") != "complete" or receipt.get("stage_sha256") != GRADE_INPUT_SHA256
            or receipt.get("result_sha256") != GRADE_RESULT_SHA256 or receipt.get("panel_sha256") != PANEL_SHA256
            or panel.get("stage_sha256") != GRADE_INPUT_SHA256 or panel.get("status") != "complete"
            or panel.get("Q") != COUNTS["selected_problems"] or panel.get("n_pairs") != COUNTS["selected_pairs"]
            or panel.get("downstream_authorized") is not False
            or dataset.get("protocol_sha256") != PROTOCOL_SHA256
            or dataset.get("dependency_pins", {}).get("requirements_sha256") != EXTERNAL_DEPENDENCIES["requirements.txt"]
            or dataset.get("source", {}).get("v2_problems_sha256") != DATA_SHA256
            or dataset.get("source", {}).get("v2_summary_sha256") != SUMMARY_SHA256
            or sha(json_bytes(dataset.get("exposure_audit"))) != EXPOSURE_AUDIT_SHA256
            or dataset.get("exposure_audit", {}).get("overlap") != []
            or len(dataset.get("problem_ids", [])) != COUNTS["attempted_problems"]):
        raise ValueError("Controller grade, original panel or membership/exposure lineage differs")
    return panel


def _verify_controller_grade(root):
    """The sealed verifier only replays aggregate records; it never regrades."""
    panel = _authenticate_controller(root)
    command = [sys.executable, "-I", "-B", str(root / GRADE_DIR / "grade_b.py"), "--verify",
               "--expect-stage-sha256", GRADE_INPUT_SHA256, "--expect-result-sha256", GRADE_RESULT_SHA256]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", USE_TORCH="0", USE_TF="0", USE_FLAX="0")
    verified = subprocess.run(command, cwd=root, env=environment, capture_output=True, timeout=180, check=False)
    if verified.returncode != 0 or len(verified.stdout) > 128 * 1024 or len(verified.stderr) > 128 * 1024:
        raise ValueError("Independent grade verification refused")
    result = loads(verified.stdout)
    if (not isinstance(result, dict) or result.get("action") != "verify" or result.get("status") != "complete"
            or result.get("stage_sha256") != GRADE_INPUT_SHA256 or result.get("result_sha256") != GRADE_RESULT_SHA256
            or result.get("panel_sha256") != PANEL_SHA256 or result.get("candidate_execution_performed") is not False
            or result.get("Q") != COUNTS["selected_problems"] or result.get("n_pairs") != COUNTS["selected_pairs"]
            or result.get("scoring") != panel.get("scoring")):
        raise ValueError("Independent grade verifier returned a different identity")
    _authenticate_controller(root)
    return panel


def bundle(contents):
    target = io.BytesIO()
    with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0, compresslevel=9) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, raw in sorted(contents.items()):
                member = tarfile.TarInfo(name)
                member.size, member.mode, member.mtime = len(raw), mode(name), 0
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                archive.addfile(member, io.BytesIO(raw))
    return target.getvalue()


def inspect_archive(archive_path, *, expected_stage_sha256, expected_archive_sha256):
    raw = read(archive_path, MAX_ARCHIVE)
    if sha(raw) != digest(expected_archive_sha256):
        raise ValueError("Independent archive SHA-256 mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as compressed:
        expanded = compressed.read(MAX_EXPANDED + 1)
    if len(expanded) > MAX_EXPANDED:
        raise ValueError("Archive decompression exceeds byte bound")
    contents, total = {}, 0
    with tarfile.open(fileobj=io.BytesIO(expanded), mode="r:") as archive:
        for member in archive:
            relative(member.name)
            if (member.name not in PAYLOAD or member.name in contents or member.type != tarfile.REGTYPE
                    or member.linkname or member.pax_headers or member.issparse()
                    or not 0 <= member.size <= MAX_MEMBER or member.mode != mode(member.name)
                    or member.uid or member.gid or member.uname or member.gname or member.mtime):
                raise ValueError("Unapproved member type, identity, mode, path or size")
            total += member.size
            if total > MAX_TOTAL:
                raise ValueError("Archive total byte bound exceeded")
            with archive.extractfile(member) as stream:
                contents[member.name] = stream.read(member.size + 1)
            if len(contents[member.name]) != member.size:
                raise ValueError("Truncated archive member")
    freeze = _validate_contents(contents, expected_stage_sha256)
    if bundle(contents) != raw:
        raise ValueError("Noncanonical deterministic archive encoding")
    return freeze, contents


def _unspent(target):
    for name in PUBLICATIONS:
        if os.path.lexists(target / name):
            raise FileExistsError("Create-only preparation refuses existing or partial publication")


def prepare(root, *, output_root=None):
    """Build on the controller; optionally publish into an existing empty mirror."""
    root = safe(root)
    source_stage = safe(root / RUN_ID)
    if not source_stage.is_dir():
        raise ValueError("Controller stage sources are required")
    if output_root is None:
        target = source_stage
        _unspent(target)
    else:
        output_root = safe(output_root)
        if not output_root.is_dir() or any(output_root.iterdir()):
            raise ValueError("Disposable output root must already exist and be empty")
        if output_root == root or output_root.is_relative_to(source_stage):
            raise ValueError("Disposable mirror must be separate from controller stage")
        target = output_root / RUN_ID
    # Authenticate every external runtime dependency and upstream verification
    # source BEFORE executing even the candidate input builder's top level.
    auth = {"external_dependencies_sha256": EXTERNAL_DEPENDENCIES,
            "tokenizer_dependencies": TOKENIZER_DEPENDENCIES}
    verify_dependencies(root, auth)
    _verify_controller_grade(root)
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      USE_TORCH="0", USE_TF="0", USE_FLAX="0", PYTHONDONTWRITEBYTECODE="1")
    install_cpu_guard()
    source_contents = {RUN_ID + "/" + name: read(source_stage / name) for name in SOURCE_FILES}
    stimuli = _source_module(source_stage / "stimuli.py", sha(source_contents[RUN_ID + "/stimuli.py"]))
    # The hidden workspace is disposable and never usable as a public freeze.
    with tempfile.TemporaryDirectory(prefix=".score-release-", dir=root if output_root is None else output_root) as directory:
        work = safe(directory)
        stimuli.build_inputs(root, work)
        if {path.name for path in work.iterdir()} != set(DATA_FILES):
            raise ValueError("Builder produced forbidden or missing files")
        stimuli.validate_inputs(work, root=root)
        contents = dict(source_contents)
        contents.update({RUN_ID + "/" + name: read(work / name) for name in DATA_FILES})
        freeze = {"schema": RUN_ID + "-freeze-v1", "run_id": RUN_ID, "provenance": provenance(),
                  "counts": dict(COUNTS), "numerical_policy": dict(NUMERICAL_POLICY),
                  "external_dependencies_sha256": dict(EXTERNAL_DEPENDENCIES),
                  "tokenizer_dependencies": TOKENIZER_DEPENDENCIES, "dependency_pins": dependency_pins(),
                  "files": {name: {"sha256": sha(raw), "size": len(raw), "mode": mode(name)}
                            for name, raw in sorted(contents.items())},
                  "paid_execution_authorized": False, "next_stage_authorized": False}
        freeze_raw = json_bytes(freeze)
        stage_pin = sha(freeze_raw)
        contents[FREEZE_PATH] = freeze_raw
        _validate_contents(contents, stage_pin)
        archive = bundle(contents)
        if len(archive) > MAX_ARCHIVE:
            raise ValueError("Archive byte bound exceeded")
        # Reauthenticate external/controller closure and candidate source bytes
        # before publication; no upstream/private bytes are ever copied.
        verify_dependencies(root, auth)
        _authenticate_controller(root)
        for name, raw in source_contents.items():
            if read(root / name) != raw:
                raise ValueError("Candidate implementation changed during preparation")
        receipt = {"schema": RUN_ID + "-release-receipt-v1", "stage_sha256": stage_pin,
                   "archive_sha256": sha(archive),
                   "external_bootstrap_source_sha256": sha(source_contents[RUN_ID + "/release.py"]),
                   "payload_members": len(PAYLOAD), "dataset_sha256": DATASET_SHA256,
                   "grade_result_sha256": GRADE_RESULT_SHA256, "paid_execution_authorized": False,
                   "next_stage_authorized": False}
        if output_root is not None:
            target.mkdir(mode=0o755)
            sync(output_root)
            target.chmod(0o755)
            for name in SOURCE_FILES:
                create(target / name, contents[RUN_ID + "/" + name], mode(RUN_ID + "/" + name))
        else:
            _unspent(target)
        for name in DATA_FILES:
            create(target / name, contents[RUN_ID + "/" + name])
        create(target / "handoff.tar.gz", archive)
        create(target / "release-receipt.json", json_bytes(receipt))
        # Atomic commit marker LAST. Any interrupted publication has no freeze;
        # any existing partial publication is permanently refused on another try.
        create(target / "freeze.json", freeze_raw)
    return receipt


def install(root, archive_path, *, expected_stage_sha256, expected_archive_sha256):
    root = safe(root)
    if not root.is_dir():
        raise ValueError("Install requires an existing provisioned public experiment root")
    freeze, contents = inspect_archive(archive_path, expected_stage_sha256=expected_stage_sha256,
                                       expected_archive_sha256=expected_archive_sha256)
    verify_dependencies(root, freeze)
    stage = safe(root / RUN_ID)
    if stage.exists():
        if not stage.is_dir() or not (stage / "freeze.json").exists():
            raise FileExistsError("Create-only install refuses a partial destination")
        # A complete identical install may be reused, never rewritten or repaired.
        verify_payload(root, expected_stage_sha256)
        return {"installed": True, "stage_sha256": expected_stage_sha256,
                "archive_sha256": expected_archive_sha256, "created_files": 0,
                "paid_execution_authorized": False}
    stage.mkdir(mode=0o755)
    stage.chmod(0o755)
    sync(root)
    for name, raw in sorted(contents.items()):
        if name != FREEZE_PATH:
            create(root / name, raw, mode(name))
    create(root / FREEZE_PATH, contents[FREEZE_PATH])
    return {"installed": True, "stage_sha256": expected_stage_sha256,
            "archive_sha256": expected_archive_sha256, "created_files": len(contents),
            "paid_execution_authorized": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--install", metavar="ARCHIVE", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parent.parent)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--expect-stage-sha256")
    parser.add_argument("--expect-archive-sha256")
    args = parser.parse_args(argv)
    if args.prepare and (args.expect_stage_sha256 is not None or args.expect_archive_sha256 is not None):
        parser.error("--prepare creates independent pins, never accepts replacement pins")
    if not args.prepare and args.expect_stage_sha256 is None:
        parser.error("--verify/--install requires --expect-stage-sha256")
    if args.install is not None and args.expect_archive_sha256 is None:
        parser.error("--install requires --expect-archive-sha256")
    if args.install is None and args.expect_archive_sha256 is not None:
        parser.error("--expect-archive-sha256 applies only to --install")
    if args.output_root is not None and not args.prepare:
        parser.error("--output-root applies only to controller --prepare")
    try:
        if args.prepare:
            result = prepare(args.root, output_root=args.output_root)
        elif args.install is not None:
            result = install(args.root, args.install, expected_stage_sha256=args.expect_stage_sha256,
                             expected_archive_sha256=args.expect_archive_sha256)
        else:
            freeze = verify_payload(args.root, args.expect_stage_sha256)
            result = {"verified": True, "stage_sha256": args.expect_stage_sha256,
                      "counts": freeze["counts"], "portable_payload_only": True,
                      "external_dependencies_verified": False, "paid_execution_authorized": False}
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError,
            subprocess.SubprocessError, importlib.metadata.PackageNotFoundError):
        # Never expose a verifier's private paths, outputs or exception strings.
        parser.exit(2, f"{parser.prog}: integrity or publication refused; no execution authorized\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
