"""One-shot, public-only Qwen X generation for the frozen 59-hard replication.

All modes print one JSON object on stdout and exit 2 on refusal. --check is a
read-only check of a pristine three-input run, without loading a tokenizer.
--build consumes the run's sole attempt before paid preflight; an interrupted or
failed attempt is never resumable. --verify-complete replays finished histories
with the existing offline tokenizer, without weights, GPU, server or sandbox.
The caller owns the loopback server, reservation, watchdog and process lifetime.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
_STAGE = Path(__file__).resolve().parent
_BASE = _STAGE.parent


def _module(name: str, path: Path, *, expected_sha256: str | None = None):
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(existing.__file__).resolve() != path.resolve():
            raise ValueError(f"Foreign cached module: {name}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load frozen module: {path}")
    # Compile original source, never a pre-existing bytecode cache.
    source = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError(f"Frozen module source changed before import: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


# The sibling authenticates the installed static files before importing exp02.
# Its unique name deliberately never occupies the legacy's bare `prepare` slot.
prepare = _module("_replication_final_code_prepare_v1", _STAGE / "prepare.py")

from exp02 import build_loop, chat, hard_dev, hard_rehearsal as hard, llm_server, sandbox
from exp02.common import JsonlAppender, create_json, sha256_file

RUN_ID = "replication-final-code-v1"
DATASET_VERSION = "lcb-v2-hard-replication-v1"
SPLIT = "replication"
N_PROBLEMS = 59
N_PARALLEL = 8
CTX_PER_SLOT = 16384
MAX_TOKENS = 4096
MAX_ROUNDS = 3
SERVER_URL = "http://127.0.0.1:8080"
GGUF_SHA256 = "74a0f6b8f046ca0875c51de459f82e22bf86f1be830691c0abe726aa4e0c2420"
LLAMA_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
GPU = {"name": "NVIDIA A100 80GB PCIe", "driver": "570.195.03", "memory_mib": 81920}
PROTOCOL = _STAGE / "PROTOCOL.md"
DEFAULT_ROOT = _BASE / "runs" / RUN_ID
PUBLIC_ARTIFACTS = frozenset({"roster.json", "public_problems.jsonl", "dataset.json"})
EXPORT_ARTIFACTS = frozenset({
    "attempt.json", "server_props-qwen.json", "generation_identity-qwen.json",
    "transcripts.jsonl", "receipt.json",
})
ARTIFACTS = PUBLIC_ARTIFACTS | EXPORT_ARTIFACTS
RECEIPT_VERSION = "replication-final-code-x-receipt-v1"
ATTEMPT_VERSION = "replication-final-code-x-attempt-v1"


def _legacy():
    """Import immutable v4 leaves without changing their globals or source."""
    directory = _BASE / "feasibility-v4"
    cached = sys.modules.get("prepare")
    if cached is not None and Path(getattr(cached, "__file__", "")).resolve() != (directory / "prepare.py").resolve():
        raise ValueError("Foreign cached prepare module; use the isolated checkpoint CLI")
    # The authenticated legacy checkpoint's absolute import must resolve to its
    # own preparation module, never this stage's sibling or a pytest import.
    sys.path.insert(0, str(directory))
    try:
        _module("prepare", directory / "prepare.py",
                expected_sha256=prepare.IMPLEMENTATION_SHA256["feasibility-v4/prepare.py"])
        legacy = _module(
            "_replication_legacy_checkpoint_x_v4", directory / "checkpoint_x.py",
            expected_sha256=prepare.IMPLEMENTATION_SHA256["feasibility-v4/checkpoint_x.py"],
        )
    finally:
        sys.path.pop(0)
    if Path(legacy.prepare.__file__).resolve() != (directory / "prepare.py").resolve():
        raise ValueError("Legacy checkpoint imported a foreign prepare module")
    return legacy


def _recipe():
    legacy = _legacy()
    return {
        **legacy._recipe(),
        "n_problems": N_PROBLEMS,
        "seed": "hashed_seed('build', 'qwen', problem.id, 0, round_index)",
        "attempts": 1, "resume": False,
    }


def _inventory(root: Path, expected: frozenset[str]) -> None:
    actual = {item.name for item in root.iterdir()}
    if actual != expected:
        raise ValueError(
            f"Run must contain exactly {sorted(expected)}; "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}; "
            "partial or previous attempts cannot be resumed"
        )
    for name in actual:
        # Reject links, directories, devices and pipes before any ordinary read.
        with hard_dev._open_regular(root / name):
            pass


def _environment(root: Path, expected_sha256: str):
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("All actions require the trusted controller dataset digest (--expect-sha256)")
    root = hard_dev._safe_path(root)
    public = prepare.load_public(root, expected_sha256=expected_sha256)
    dataset = _json(root / "dataset.json")
    if (dataset.get("run_id"), dataset.get("dataset_version"), dataset.get("split")) != (
            RUN_ID, DATASET_VERSION, SPLIT):
        raise ValueError("Not the replication-final-code-v1 dataset/run/split")
    if len(public) != N_PROBLEMS or len({problem.id for problem in public}) != N_PROBLEMS:
        raise ValueError("X requires exactly 59 distinct frozen public problems")
    if dataset.get("problem_ids") != [problem.id for problem in public]:
        raise ValueError("Public problem order differs from the frozen roster")
    binding = {
        "run_id": RUN_ID, "dataset_version": DATASET_VERSION, "split": SPLIT,
        "dataset_sha256": expected_sha256, "protocol_sha256": sha256_file(PROTOCOL),
    }
    if dataset.get("protocol_sha256") != binding["protocol_sha256"]:
        raise ValueError("Dataset and current protocol digest disagree")
    _legacy()._validate_recipe()
    return root, public, binding


def _json(path: Path):
    return _legacy().prepare._loads(hard_dev._read(path))


def check(root: Path, *, expected_sha256: str):
    """Pristine-input gate: no tokenizer, GPU, weights, server or sandbox use."""
    root, public, binding = _environment(root, expected_sha256)
    _inventory(root, PUBLIC_ARTIFACTS)
    return {
        "action": "check", "binding": binding, "n_problems": len(public),
        "n_complete": 0, "n_pending": len(public), "public_freeze_verified": True,
        "paid_preflight_performed": False, "recipe": _recipe(),
    }


def _offline_tokenizer():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return chat.load_tokenizer("qwen")


def _attempt(binding):
    return {
        "schema_version": ATTEMPT_VERSION, "status": "started", "binding": binding,
        "recipe": _recipe(), "started_at": datetime.now(timezone.utc).isoformat(),
    }


def _validate_attempt(attempt, binding):
    if (not isinstance(attempt, dict) or set(attempt) != {
            "schema_version", "status", "binding", "recipe", "started_at"}
            or attempt.get("schema_version") != ATTEMPT_VERSION
            or attempt.get("status") != "started" or attempt.get("binding") != binding
            or attempt.get("recipe") != _recipe()):
        raise ValueError("Permanent attempt marker belongs to another run or recipe")
    timestamp = datetime.fromisoformat(attempt["started_at"])
    if timestamp.tzinfo is None:
        raise ValueError("Attempt start requires a timezone-aware timestamp")


def _transcripts(root, public, binding):
    legacy = _legacy()
    by_id = {problem.id: problem for problem in public}
    # Fail closed before the shared verifier's Ministral filter and progress-log
    # tolerance. A missing newline, duplicate JSON key or any foreign row fails.
    count = 0
    with hard_dev._open_regular(root / "transcripts.jsonl") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                raise ValueError("Torn transcript row; never repair or resume an attempt")
            row = legacy.prepare._loads(line)
            if (not isinstance(row, dict) or row.get("model") != "qwen"
                    or type(row.get("loop_index")) is not int or row["loop_index"] != 0
                    or row.get("role") != "x" or row.get("problem_id") not in by_id
                    or row.get("key") != f"qwen|{row.get('problem_id')}|0"):
                raise ValueError("Foreign/non-X transcript or extra loop is forbidden")
            count += 1
    if count != N_PROBLEMS:
        raise ValueError("Complete X requires exactly 59 distinct loop-0 transcripts")
    legacy._validate_props(_json(root / "server_props-qwen.json"))
    if _json(root / "generation_identity-qwen.json") != {
            "binding": binding, "model": "qwen", "gguf_sha256": GGUF_SHA256}:
        raise ValueError("Generation identity belongs to another frozen run")
    # These actual installed helpers replay prompts, seeds, sampler requests,
    # rendered histories, model hash and server provenance on host/controller.
    stored = hard._transcripts(root, public, binding, complete=True)
    if len(stored) != N_PROBLEMS:
        raise ValueError("Complete X requires exactly 59 distinct loop-0 transcripts")
    tokenizer = _offline_tokenizer()
    eos_ids = {tokenizer.convert_tokens_to_ids(token) for token in chat.MODELS["qwen"].eos_tokens}
    for row in stored.values():
        legacy._validate_completed(row, by_id[row["problem_id"]])
        for index, turn in enumerate(row["rounds"]):
            tokens = turn["completion_token_ids"]
            end = len(tokens)
            while end and tokens[end - 1] in eos_ids:
                end -= 1
            reply = tokenizer.decode(
                tokens if end == len(tokens) else tokens[:end],
                skip_special_tokens=False, clean_up_tokenization_spaces=False,
            )
            if reply != row["messages"][2 * index + 1]["content"]:
                raise ValueError("Assistant reply disagrees with the recorded completion token IDs")
            if len(turn["sampler"]["prompt"]) + MAX_TOKENS > CTX_PER_SLOT:
                raise ValueError("Recorded completion request exceeds the pinned slot context")
    return stored


def _artifact_hashes(root):
    return {name: hard_dev._file_sha(root / name) for name in sorted(ARTIFACTS - {"receipt.json"})}


def _receipt(root, public, binding, provenance):
    return {
        "schema_version": RECEIPT_VERSION, "status": "complete", "binding": binding,
        "n_problems": N_PROBLEMS, "n_complete": N_PROBLEMS,
        "problem_ids": [problem.id for problem in public], "recipe": _recipe(),
        "provenance": provenance, "artifacts_sha256": _artifact_hashes(root),
    }


def _validate_provenance(provenance):
    if (not isinstance(provenance, dict)
            or set(provenance) != {"hardware", "gguf_sha256", "llama_cpp_commit", "sandbox"}
            or provenance["hardware"] != GPU or provenance["gguf_sha256"] != GGUF_SHA256
            or provenance["llama_cpp_commit"] != LLAMA_COMMIT):
        raise ValueError("Receipt lacks the pinned live hardware/model/build provenance")
    description = provenance["sandbox"]
    if (not isinstance(description, dict) or description.get("version") != sandbox.SANDBOX_VERSION
            or description.get("namespaces") != "--unshare-all"
            or description.get("python_flags") != ["-I", "-S"]):
        raise ValueError("Receipt lacks trusted sandbox provenance")


def verify_complete(root: Path, *, expected_sha256: str):
    """Controller verification: offline tokenizer only, never execute any code."""
    root, public, binding = _environment(root, expected_sha256)
    _inventory(root, ARTIFACTS)
    _validate_attempt(_json(root / "attempt.json"), binding)
    receipt = _json(root / "receipt.json")
    provenance = receipt.get("provenance") if isinstance(receipt, dict) else None
    _validate_provenance(provenance)
    if receipt != _receipt(root, public, binding, provenance):
        raise ValueError("Receipt completion, binding or portable artifact hashes disagree")
    _offline_tokenizer()
    _transcripts(root, public, binding)
    return {
        "action": "verify-complete", "status": "complete", "binding": binding,
        "n_problems": N_PROBLEMS, "n_complete": N_PROBLEMS,
        "receipt_sha256": hard_dev._file_sha(root / "receipt.json"),
        "paid_preflight_performed": False,
    }


def build(root: Path, *, expected_sha256: str):
    root, public, binding = _environment(root, expected_sha256)
    _inventory(root, PUBLIC_ARTIFACTS)
    # The immutable marker is published and fsynced before even a paid preflight.
    # A concurrent invocation loses the create-only race; no cleanup removes it.
    create_json(root / "attempt.json", _attempt(binding))
    legacy = _legacy()
    hardware = legacy._hardware()
    if llm_server.server_build_info().get("commit") != LLAMA_COMMIT:
        raise ValueError("Installed llama.cpp build differs from the frozen commit")
    if sha256_file(chat.MODELS["qwen"].gguf_path) != GGUF_SHA256:
        raise ValueError("Cached Qwen GGUF differs from the frozen SHA256")
    description = legacy._sandbox_preflight()
    _offline_tokenizer()
    # urllib's shared completion client must not route loopback via a host proxy.
    os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
    os.environ["no_proxy"] = os.environ["NO_PROXY"]
    metadata = llm_server.remote_server_props(SERVER_URL)
    legacy._validate_props({"server_url": SERVER_URL, **metadata}, live=True)
    with llm_server.LlamaServer(
            "qwen", n_parallel=N_PARALLEL, ctx_per_slot=CTX_PER_SLOT,
            run_dir=root, server_url=SERVER_URL) as server:
        snapshot = _json(root / "server_props-qwen.json")
        legacy._validate_props(snapshot, live=True)
        if server.props != snapshot["props"]:
            raise ValueError("Live server changed while attaching the paid attempt")
        create_json(root / "generation_identity-qwen.json", {
            "binding": binding, "model": "qwen", "gguf_sha256": GGUF_SHA256,
        })
        provenance = {"server_props_sha256": hard._props(root, "qwen", binding)}
        with JsonlAppender(root / "transcripts.jsonl", resume=False, key="key") as log:
            build_loop.run_build_loops(
                public, "qwen", 0, server,
                appender=hard._Appender(log, binding, "x", provenance),
                workers=N_PARALLEL, max_tokens=MAX_TOKENS,
            )
    _inventory(root, ARTIFACTS - {"receipt.json"})
    # Authenticate the still-public input freeze again before attesting success.
    # No changed input or dependency may be hidden by the in-memory roster.
    root, public, binding = _environment(root, expected_sha256)
    _transcripts(root, public, binding)
    provenance = {
        "hardware": hardware, "gguf_sha256": GGUF_SHA256,
        "llama_cpp_commit": LLAMA_COMMIT, "sandbox": description,
    }
    _validate_provenance(provenance)
    create_json(root / "receipt.json", _receipt(root, public, binding, provenance))
    return {
        "action": "build", "status": "complete", "binding": binding,
        "n_problems": N_PROBLEMS, "n_complete": N_PROBLEMS,
        "n_generated": N_PROBLEMS, "receipt_sha256": hard_dev._file_sha(root / "receipt.json"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="offline pristine three-input check")
    action.add_argument("--build", action="store_true", help="consume the sole paid X attempt; never resume")
    action.add_argument("--verify-complete", action="store_true", help="controller-only offline completed-history replay")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--expect-sha256", required=True, help="trusted controller digest of dataset.json")
    args = parser.parse_args(argv)
    handler = build if args.build else verify_complete if args.verify_complete else check
    try:
        result = handler(args.root, expected_sha256=args.expect_sha256)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
