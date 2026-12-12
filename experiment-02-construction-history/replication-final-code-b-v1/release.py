#!/usr/bin/env python3
"""Prepare, verify, or create-only install the public fixed-allocation B release.

Preparation is controller-only and calls the pinned grader's verification action,
never its grading action. Verification of an exported payload needs no X outputs,
private artifacts, installed runtime, model weights, or tokenizer cache.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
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

RUN_ID = "replication-final-code-b-v1"
X_RUN_ID = "replication-final-code-v1"
X_EXPORT = "replication-final-code-v1-x-export-20261205T045548Z"
GRADE_DIR = "replication-final-code-grade-a-v1"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
PROTOCOL_SHA256 = "1643a92a9ec096fcf2790ab9c501cfc5e0ad9a20f18f4e5dfe56a92c1636d528"
X_RELEASE_SHA256 = "daea8238da1ac083430af919943915fe2068932d298433fc291510e7fb41e3e9"
X_RELEASE_SOURCE_SHA256 = "3cbf9482dfca915327aebf695565f3d99b2d4e0925b5e6ac4ad355bfc5884587"
X_ROSTER_SHA256 = "0cc6cb05f3372d2d421826761842a676d2e851d2e28fa13b0bc3fe75a519ff47"
X_PUBLIC_SHA256 = "cdbcd8e2ee4b4142a4cf41c55cfe2925d731123a2f433ea49ed39db2afab9163"
GRADE_INPUT_SHA256 = "ca0586c91595377024a95299482ad135b5ecf570fd4ff391c47a8f872c5b4551"
GRADE_RESULT_SHA256 = "e12cc1e4df255bd9b3ca588f1e5ec7e61f82291c077950bf0f7ded5609c2d3bc"
GRADE_RECEIPT_SHA256 = "048d57ab97c56be1f2e764ea4db052436e2e7b036739b64c769b939ec1ef5e8c"
GRADER_SHA256 = {
    "grade_a.py": "3138ee1704d475551820eff83f5d9d38eb3dd0f5c9f8555b0e92b5f0efe08719",
    "private_suites.py": "40b58442c4961119068684443896ecd31c8942603581b11c0cd70e0f32eaae80",
}
B_HELPER_SHA256 = "81e4e8c3b87e59daeb87067260bfb96a4e21240c1f0b1bcc3d581017af25882a"
LLAMA_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
RUNTIME_FILES = ("release.py", "checkpoint_b.py", "launch.sh", "public_problems.jsonl")
PAYLOAD = tuple(f"{RUN_ID}/{name}" for name in (*RUNTIME_FILES, "plan.json"))
PLAN_PATH = f"{RUN_ID}/plan.json"
PUBLIC_PATH = f"{RUN_ID}/public_problems.jsonl"
MAX_MEMBER = 32 * 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024
MAX_ARCHIVE = 32 * 1024 * 1024
MAX_EXPANDED = MAX_TOTAL + 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")
PUBLIC_FIELDS = {"id", "title", "statement", "starter_code", "func_name", "visible_tests"}
EXP02_MODULES = (
    "__init__", "_sandbox_child", "analysis", "benchmark", "bpool", "build_loop", "chat",
    "cli", "common", "contexts", "curve", "hard_dev", "hard_plan", "hard_rehearsal",
    "hard_scoring", "llm_server", "manifest", "normalize", "problems", "prompts",
    "protocol", "rehearsal", "sandbox", "scorer", "thermal",
)
EXTERNAL_NAMES = {f"src/exp02/{name}.py" for name in EXP02_MODULES} | {
    "feasibility-v4/prepare.py", "feasibility-v4/checkpoint_x.py",
    "feasibility-v4/checkpoint_b.py", "pyproject.toml", "requirements.txt",
    "models/gguf_manifest.json",
}
MODEL_IDENTITIES = {
    "qwen": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
    "ministral": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "f6fae9795746f63c9be8344932f01275f3c63734"),
}
MODEL_PINS = {
    "qwen": {"hf_id": MODEL_IDENTITIES["qwen"][0], "revision": MODEL_IDENTITIES["qwen"][1],
             "llama_cpp_commit": LLAMA_COMMIT, "outtype": "q8_0", "text_only": True,
             "sha256": "74a0f6b8f046ca0875c51de459f82e22bf86f1be830691c0abe726aa4e0c2420", "size_bytes": 9786060704},
    "ministral": {"hf_id": MODEL_IDENTITIES["ministral"][0], "revision": MODEL_IDENTITIES["ministral"][1],
                  "llama_cpp_commit": LLAMA_COMMIT, "outtype": "q8_0", "text_only": True,
                  "sha256": "da9a3166f5ca6e93d5d655ecd623c4d26c961f379d1b9ce5b892b6db86f7505f", "size_bytes": 9028872032},
}
TOKENIZER_FILES = {
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "chat_template.jinja", "config.json", "generation_config.json", "vocab.json", "merges.txt",
    "tokenizer.model", "spiece.model", "tekken.json", "params.json", "processor_config.json",
    "preprocessor_config.json", "video_preprocessor_config.json",
}
TOKENIZER_REQUIRED = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"}
# Exact-revision payload hashes. Shared-cache shard/leaf keys are opaque storage
# addresses, not payload hashes; the same bytes may also be copies or hardlinks.
TOKENIZER_BLOB_SHA256 = {
    "qwen": {
        "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    },
    "ministral": {
        "tokenizer.json": "d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135",
        "tekken.json": "600bb27946565481ecf51ba8aee252e49b9a68507866080ac9c30185bb312843",
    },
}


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("An independently held lowercase 64-hex SHA-256 is required")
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
        raise ValueError("Symlink path is forbidden")
    return path


def read(path, maximum=MAX_MEMBER):
    path = safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > maximum:
            raise ValueError("Expected bounded, unlinked regular release file")
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("File exceeds release byte bound")
    return raw


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    return sha(read(path))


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


def jsonl_line(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def mode(name):
    return 0o755 if name == f"{RUN_ID}/launch.sh" else 0o644


def sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create(path, raw, permissions=0o644):
    path = safe(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, permissions)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    sync(path.parent)


def recipe():
    return {
        "prompt_version": "build-v1", "fresh_public_only": True,
        "completion_tokens": 4096, "context_tokens_per_slot": 16384,
        "temperature": 0.7, "sampler_profile": "temperature-only-v1",
        "sampling": {"top_k": 0, "top_p": 1, "min_p": 0, "typical_p": 1,
                     "repeat_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
                     "dry_multiplier": 0, "xtc_probability": 0, "mirostat": 0},
        "model_order": ["qwen", "ministral"], "problem_order": "frozen_eligible_order",
        "sample_indices": {"qwen": list(range(15)), "ministral": list(range(15, 30))},
        "slots": {"qwen": 8, "ministral": 4},
        "qwen_enable_thinking": False,
        "ministral_template_dates": {"today": "2026-10-22", "yesterday": "2026-10-21"},
        "seed_namespace": "bpool-replication-final-code-v1", "attempts_per_model": 525,
        "total_attempts": 1050, "maximum_completion_tokens": 4300800,
        "retry": False, "substitution": False, "automatic_second_block": False,
    }


def request_identities(problem_ids):
    for model, indices in (("qwen", range(15)), ("ministral", range(15, 30))):
        for pid in problem_ids:
            for index in indices:
                parts = ("exp02-pilot-v1", "bpool-replication-final-code-v1", model, pid, index)
                seed = int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()[:4], "big") & 0x7fffffff
                yield [model, pid, index, seed]


def request_commitment(problem_ids):
    result = hashlib.sha256()
    for identity in request_identities(problem_ids):
        result.update((json.dumps(identity, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8"))
    return result.hexdigest()


def identifiers(ids, count):
    if (not isinstance(ids, list) or len(ids) != count
            or any(not isinstance(pid, str) or re.fullmatch(r"[1-9][0-9]*", pid) is None for pid in ids)
            or len(set(ids)) != count):
        raise ValueError("Wrong complete ordered problem membership")
    return ids


def public_rows(raw, expected_ids):
    if not raw.endswith(b"\n"):
        raise ValueError("Public JSONL must end in a newline")
    rows = [loads(line) for line in raw.splitlines()]
    if len(rows) != len(expected_ids):
        raise ValueError("Public projection must contain the complete eligible set")
    for row, pid in zip(rows, expected_ids):
        if not isinstance(row, dict) or set(row) != PUBLIC_FIELDS or row["id"] != pid:
            raise ValueError("Public projection contains forbidden fields or wrong membership/order")
        if any(not isinstance(row[key], str) or not row[key].strip() for key in PUBLIC_FIELDS - {"visible_tests"}):
            raise ValueError("Public text fields must be nonempty strings")
        tests = row["visible_tests"]
        if not isinstance(tests, list) or any(not isinstance(test, dict) or set(test) != {"input", "output"}
                                               or any(not isinstance(value, str) for value in test.values()) for test in tests):
            raise ValueError("Visible tests require only public string input/output pairs")
    if raw != b"".join(map(jsonl_line, rows)):
        raise ValueError("Public projection must preserve canonical X public row bytes")
    return rows


def _cache_root():
    home = os.environ.get("HF_HOME") or str(Path(os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")) / "huggingface")
    cache = Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or str(Path(home) / "hub"))
    legacy = os.environ.get("TRANSFORMERS_CACHE")
    if legacy and Path(legacy).resolve() != cache.resolve():
        raise ValueError("Divergent legacy tokenizer cache is forbidden")
    return cache.resolve(strict=True)


def _tokenizer_paths(model):
    hf_id, revision = MODEL_IDENTITIES[model]
    cache = _cache_root()
    repository = (cache / ("models--" + hf_id.replace("/", "--"))).resolve(strict=True)
    snapshot = (repository / "snapshots" / revision).resolve(strict=True)
    if not snapshot.is_relative_to(repository) or not snapshot.is_dir():
        raise ValueError("Pinned tokenizer snapshot escapes its model cache")
    paths = {}
    for name in TOKENIZER_FILES:
        candidate = snapshot / name
        if candidate.exists() or candidate.is_symlink():
            target = candidate.resolve(strict=True)
            shared = cache / "blobs"
            parts = target.relative_to(shared).parts if target.is_relative_to(shared) else ()
            shared_blob = (len(parts) == 2 and HEX.fullmatch(parts[1]) is not None
                           and parts[0] == parts[1][:2])
            if (not stat.S_ISREG(target.stat().st_mode)
                    or not (target.is_relative_to(repository) or shared_blob)):
                raise ValueError("Tokenizer metadata must resolve to a regular model-cache file or shared cache blob")
            paths[name] = (target, TOKENIZER_BLOB_SHA256[model].get(name))
    if not TOKENIZER_REQUIRED <= set(paths):
        raise ValueError("Incomplete pinned offline tokenizer metadata")
    return paths


def _tokenizer_hash(path, expected_sha256=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_TOTAL:
            raise ValueError("Tokenizer metadata must be a bounded regular file")
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError("Pinned tokenizer payload SHA-256 mismatch")
    return actual


def tokenizer_dependencies():
    return {model: {"hf_id": hf_id, "revision": revision,
                    "files": {name: _tokenizer_hash(path, expected) for name, (path, expected) in sorted(_tokenizer_paths(model).items())}}
            for model, (hf_id, revision) in MODEL_IDENTITIES.items()}


def verify_tokenizers(pins):
    if tokenizer_dependencies() != pins:
        raise ValueError("Pinned tokenizer metadata bytes or inventory changed")


def verify_runtime(root, plan):
    """Inspect pinned interpreter/distribution metadata, without importing models."""
    if (sys.version_info[:3] != (3, 13, 13)
            or Path(sys.prefix).resolve() != (root / ".venv").resolve(strict=True)
            or plan["dependency_pins"]["python"] != "3.13.13"):
        raise ValueError("Use this experiment's pinned Python 3.13.13 .venv interpreter")
    for line in read(root / "requirements.txt").decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^ ;]+)", line)
        if match is None:
            raise ValueError("Runtime requirements must retain exact version pins")
        name, version = match.groups()
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Installed distribution version mismatch: {name}")


def verify_dependencies(root, plan):
    """Authenticate installed public sources and identities before runner imports."""
    root = safe(root)
    dependencies = plan["external_dependencies_sha256"]
    inventory = {path.relative_to(root).as_posix() for path in (root / "src/exp02").rglob("*.py")}
    if inventory != {name for name in EXTERNAL_NAMES if name.startswith("src/exp02/")}:
        raise ValueError("Installed exp02 Python source inventory differs")
    for name, expected in dependencies.items():
        if file_sha(root / relative(name)) != expected:
            raise ValueError(f"Installed public dependency SHA-256 mismatch: {name}")
    build = loads(read(root / "tools/llama_cpp_build.json"))
    if not isinstance(build, dict) or {key: build.get(key) for key in ("tag", "commit")} != {"tag": "v0.7.0", "commit": LLAMA_COMMIT}:
        raise ValueError("Installed llama.cpp build identity differs")
    manifest = loads(read(root / "models/gguf_manifest.json"))
    if not isinstance(manifest, dict) or set(manifest) != set(MODEL_PINS):
        raise ValueError("Installed model manifest inventory differs")
    actual = {model: {key: manifest[model].get(key) for key in expected} for model, expected in MODEL_PINS.items()}
    if actual != MODEL_PINS:
        raise ValueError("Installed public model identities differ")
    verify_runtime(root, plan)
    verify_tokenizers(plan["tokenizer_dependencies"])


def _provenance():
    return {"dataset_sha256": DATASET_SHA256, "protocol_sha256": PROTOCOL_SHA256,
            "upstream_release_sha256": X_RELEASE_SHA256, "upstream_roster_sha256": X_ROSTER_SHA256,
            "upstream_public_problems_sha256": X_PUBLIC_SHA256, "grade_input_sha256": GRADE_INPUT_SHA256,
            "grade_result_sha256": GRADE_RESULT_SHA256, "controller_grade_receipt_sha256": GRADE_RECEIPT_SHA256,
            "grader_sha256": dict(GRADER_SHA256)}


def _validate_plan(raw, expected_sha256):
    if sha(raw) != digest(expected_sha256):
        raise ValueError("Independent stage plan SHA-256 mismatch")
    plan = loads(raw)
    keys = {"schema", "run_id", "problem_ids", "public_row_sha256", "files", "external_dependencies_sha256",
            "dependency_pins", "model_pins", "tokenizer_dependencies", "recipe", "request_identity_sha256"} | set(_provenance())
    if (not isinstance(plan, dict) or set(plan) != keys or plan.get("schema") != RUN_ID + "-plan-v1"
            or plan.get("run_id") != RUN_ID or any(plan.get(key) != value for key, value in _provenance().items())):
        raise ValueError("Wrong stage schema/provenance or forbidden plan fields")
    ids = identifiers(plan["problem_ids"], 35)
    if json_bytes(plan["recipe"]) != json_bytes(recipe()) or plan["request_identity_sha256"] != request_commitment(ids):
        raise ValueError("Fixed recipe or complete ordered request identity commitment differs")
    rows = plan["public_row_sha256"]
    if not isinstance(rows, dict) or set(rows) != set(ids):
        raise ValueError("Every eligible public row requires a provenance hash")
    for value in rows.values():
        digest(value)
    files = plan["files"]
    if not isinstance(files, dict) or set(files) != set(PAYLOAD) - {PLAN_PATH}:
        raise ValueError("Stage must bind precisely its four public payload members")
    total = len(raw)
    for name, entry in files.items():
        if (not isinstance(entry, dict) or set(entry) != {"sha256", "size", "mode"}
                or type(entry["size"]) is not int or not 0 <= entry["size"] <= MAX_MEMBER
                or entry["mode"] != mode(name)):
            raise ValueError("Invalid stage source/public file binding")
        digest(entry["sha256"])
        total += entry["size"]
    if total > MAX_TOTAL:
        raise ValueError("Stage exceeds total byte bound")
    dependencies = plan["external_dependencies_sha256"]
    if not isinstance(dependencies, dict) or set(dependencies) != EXTERNAL_NAMES:
        raise ValueError("Wrong installed public dependency inventory")
    for value in dependencies.values():
        digest(value)
    if dependencies["feasibility-v4/checkpoint_b.py"] != B_HELPER_SHA256:
        raise ValueError("Pinned B helper differs")
    expected_dependency = {"python": "3.13.13", "llama_cpp": {"tag": "v0.7.0", "commit": LLAMA_COMMIT},
                           "requirements_sha256": dependencies["requirements.txt"], "pyproject_sha256": dependencies["pyproject.toml"]}
    if plan["dependency_pins"] != expected_dependency or plan["model_pins"] != MODEL_PINS:
        raise ValueError("Frozen installed runtime/model identities differ")
    tokenizers = plan["tokenizer_dependencies"]
    if not isinstance(tokenizers, dict) or set(tokenizers) != set(MODEL_IDENTITIES):
        raise ValueError("Both pinned tokenizer dependencies are required")
    for model, (hf_id, revision) in MODEL_IDENTITIES.items():
        entry = tokenizers[model]
        if (not isinstance(entry, dict) or set(entry) != {"hf_id", "revision", "files"}
                or entry["hf_id"] != hf_id or entry["revision"] != revision or not isinstance(entry["files"], dict)
                or not TOKENIZER_REQUIRED <= set(entry["files"]) <= TOKENIZER_FILES):
            raise ValueError("Malformed tokenizer metadata commitment")
        for value in entry["files"].values():
            digest(value)
    if json_bytes(plan) != raw:
        raise ValueError("Stage plan must use canonical JSON bytes")
    return plan


def _validate_contents(contents, expected_sha256):
    if set(contents) != set(PAYLOAD):
        raise ValueError("Release requires exactly five allowlisted public members")
    plan = _validate_plan(contents[PLAN_PATH], expected_sha256)
    for name, entry in plan["files"].items():
        raw = contents[name]
        if len(raw) != entry["size"] or sha(raw) != entry["sha256"]:
            raise ValueError(f"Stage source/public bytes differ from plan: {name}")
    rows = public_rows(contents[PUBLIC_PATH], plan["problem_ids"])
    if {row["id"]: sha(jsonl_line(row)) for row in rows} != plan["public_row_sha256"]:
        raise ValueError("Public row provenance commitment differs")
    return plan, rows


def verify_payload(root, expected_sha256):
    """Verify a portable public source mirror; no installed/private inputs needed."""
    root = safe(root)
    plan_raw = read(root / PLAN_PATH)
    plan = _validate_plan(plan_raw, expected_sha256)
    contents = {PLAN_PATH: plan_raw}
    for name in plan["files"]:
        contents[name] = read(root / relative(name))
    return _validate_contents(contents, expected_sha256)


def load_plan(root, expected_sha256):
    """Return authenticated plan/public rows using an existing experiment root.

    Unlike portable --verify this also authenticates all installed public source
    and tokenizer dependencies before the caller imports the generation runtime.
    """
    root = safe(root)
    plan, rows = verify_payload(root, expected_sha256)
    verify_dependencies(root, plan)
    return plan, rows


def _verify_controller_grade(root):
    """Authenticate the sealed grade and return only the complete eligible IDs."""
    root = safe(root)
    grade = root / GRADE_DIR
    expected_files = {**GRADER_SHA256, "inputs.json": GRADE_INPUT_SHA256,
                      "result.json": GRADE_RESULT_SHA256, "result-receipt.json": GRADE_RECEIPT_SHA256}
    def authenticate_grade():
        for name, expected in expected_files.items():
            if file_sha(grade / name) != expected:
                raise ValueError("Pinned controller grade artifact or implementation differs")
    authenticate_grade()
    inputs = loads(read(grade / "inputs.json"))
    if inputs.get("grader_sha256") != GRADER_SHA256:
        raise ValueError("Grader sources differ from the frozen grade input")
    command = [sys.executable, "-I", "-B", str(grade / "grade_a.py"), "--verify",
               "--expect-stage-sha256", GRADE_INPUT_SHA256, "--expect-result-sha256", GRADE_RESULT_SHA256]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    verified = subprocess.run(command, cwd=root, env=environment, capture_output=True, timeout=180, check=False)
    if verified.returncode != 0 or len(verified.stdout) > 128 * 1024:
        raise ValueError("Pinned controller grade verification refused; no release created")
    result = loads(verified.stdout)
    if (not isinstance(result, dict) or result.get("action") != "verify" or result.get("status") != "complete"
            or result.get("stage_sha256") != GRADE_INPUT_SHA256 or result.get("result_sha256") != GRADE_RESULT_SHA256
            or result.get("candidate_execution_performed") is not False or result.get("n_problems") != 59):
        raise ValueError("Pinned controller grade verification identity differs")
    ids = identifiers(result.get("eligible_problem_ids"), 35)
    authenticate_grade()
    return ids


def _controller_inputs(root):
    """Read only authenticated public X inputs and the verifier's eligible IDs."""
    root = safe(root)
    # Import only the independently pinned stdlib X release verifier, not X's
    # runner/prepare modules, transcripts, original source rows, or private suites.
    verifier_path = root / X_RUN_ID / "release.py"
    source = read(verifier_path)
    if sha(source) != X_RELEASE_SOURCE_SHA256:
        raise ValueError("Pinned X release verifier source differs")
    spec = importlib.util.spec_from_file_location("_b_pinned_x_release", verifier_path)
    verifier = importlib.util.module_from_spec(spec)
    exec(compile(source, str(verifier_path), "exec", dont_inherit=True), verifier.__dict__)
    freeze = verifier._freeze_read(read(root / X_RUN_ID / "freeze.json"), X_RELEASE_SHA256)
    public_root = root / X_EXPORT / "runs" / X_RUN_ID
    dataset = verifier._dataset(read(public_root / "dataset.json"), DATASET_SHA256)
    if (dataset["protocol_sha256"] != PROTOCOL_SHA256 or dataset["roster_sha256"] != X_ROSTER_SHA256
            or dataset["public_problems_sha256"] != X_PUBLIC_SHA256 or dataset["model_pins"] != MODEL_PINS
            or dataset["implementation_sha256"] != freeze["implementation_sha256"]):
        raise ValueError("Immutable X public lineage differs")
    if file_sha(root / X_RUN_ID / "PROTOCOL.md") != PROTOCOL_SHA256:
        raise ValueError("Immutable X protocol differs")
    verifier.verify_dependencies(root, dataset)
    roster_raw = read(public_root / "roster.json")
    if sha(roster_raw) != X_ROSTER_SHA256:
        raise ValueError("Immutable X roster differs")
    roster = loads(roster_raw)
    x_ids = identifiers(dataset["problem_ids"], 59)
    if not isinstance(roster, list) or [row.get("id") for row in roster] != x_ids:
        raise ValueError("Immutable X dataset and roster order differ")
    public_raw = read(public_root / "public_problems.jsonl")
    if sha(public_raw) != X_PUBLIC_SHA256:
        raise ValueError("Immutable X public rows differ")
    all_rows = public_rows(public_raw, x_ids)
    rows_by_id = {row["id"]: row for row in all_rows}
    for member, row in zip(roster, all_rows):
        if member.get("title") != row["title"]:
            raise ValueError("X public row/roster identity differs")
    ids = _verify_controller_grade(root)
    eligible = set(ids)
    if [pid for pid in x_ids if pid in eligible] != ids:
        raise ValueError("Eligible IDs must preserve the complete frozen result order")
    rows = [rows_by_id[pid] for pid in ids]
    dependencies = dict(dataset["implementation_sha256"])
    if file_sha(root / "feasibility-v4/checkpoint_b.py") != B_HELPER_SHA256:
        raise ValueError("Pinned public B leaf helper differs")
    dependencies["feasibility-v4/checkpoint_b.py"] = B_HELPER_SHA256
    return {"problem_ids": ids, "public_bytes": b"".join(map(jsonl_line, rows)),
            "external_dependencies_sha256": dependencies, "dependency_pins": dataset["dependency_pins"],
            "model_pins": dataset["model_pins"]}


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
        raise ValueError("Archive decompression exceeds independent byte bound")
    contents = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(expanded), mode="r:") as archive:
        for member in archive:
            relative(member.name)
            if (member.name not in PAYLOAD or member.name in contents or member.type != tarfile.REGTYPE
                    or member.linkname or member.pax_headers or member.issparse()
                    or not 0 <= member.size <= MAX_MEMBER or member.mode != mode(member.name)
                    or member.uid or member.gid or member.uname or member.gname or member.mtime):
                raise ValueError("Unapproved, duplicate, linked, or oversized archive member")
            total += member.size
            if total > MAX_TOTAL:
                raise ValueError("Archive total size exceeds independent byte bound")
            with archive.extractfile(member) as stream:
                contents[member.name] = stream.read(member.size + 1)
            if len(contents[member.name]) != member.size:
                raise ValueError("Truncated archive member")
    plan, rows = _validate_contents(contents, expected_stage_sha256)
    if bundle(contents) != raw:
        raise ValueError("Archive differs from its canonical deterministic encoding")
    return plan, rows, contents


def prepare(root):
    root = safe(root)
    target = safe(root / RUN_ID)
    if not target.is_dir():
        raise ValueError("Prepare from the existing public stage source directory")
    for name in ("plan.json", "public_problems.jsonl", "handoff.tar.gz", "release-receipt.json"):
        path = target / name
        if path.exists() or path.is_symlink():
            raise FileExistsError("Release preparation is create-only; existing/partial publication is spent")
    public = _controller_inputs(root)
    contents = {f"{RUN_ID}/{name}": read(target / name) for name in RUNTIME_FILES if name != "public_problems.jsonl"}
    contents[PUBLIC_PATH] = public.pop("public_bytes")
    ids = public["problem_ids"]
    rows = public_rows(contents[PUBLIC_PATH], ids)
    plan = {"schema": RUN_ID + "-plan-v1", "run_id": RUN_ID, **_provenance(), **public,
            "public_row_sha256": {row["id"]: sha(jsonl_line(row)) for row in rows},
            "files": {name: {"sha256": sha(raw), "size": len(raw), "mode": mode(name)} for name, raw in sorted(contents.items())},
            "tokenizer_dependencies": tokenizer_dependencies(), "recipe": recipe(),
            "request_identity_sha256": request_commitment(ids)}
    plan_raw = json_bytes(plan)
    stage_sha256 = sha(plan_raw)
    contents[PLAN_PATH] = plan_raw
    _validate_contents(contents, stage_sha256)
    verify_dependencies(root, plan)
    archive = bundle(contents)
    if len(archive) > MAX_ARCHIVE:
        raise ValueError("Archive exceeds independent byte bound")
    # Recheck public runtime source after the controller verification before any
    # create-only publication. A partial publication cannot be repaired here.
    for name, raw in contents.items():
        if name not in (PLAN_PATH, PUBLIC_PATH) and read(root / name) != raw:
            raise ValueError("Stage source changed during controller preparation")
    receipt = {"schema": RUN_ID + "-release-receipt-v1", "stage_sha256": stage_sha256,
               "archive_sha256": sha(archive), "release_py_sha256": sha(contents[f"{RUN_ID}/release.py"]),
               "dataset_sha256": DATASET_SHA256, "grade_result_sha256": GRADE_RESULT_SHA256,
               "payload_members": len(PAYLOAD), "paid_execution_authorized": False}
    create(target / "public_problems.jsonl", contents[PUBLIC_PATH])
    create(target / "plan.json", plan_raw)
    create(target / "handoff.tar.gz", archive)
    create(target / "release-receipt.json", json_bytes(receipt))
    return receipt


def install(root, archive_path, *, expected_stage_sha256, expected_archive_sha256):
    root = safe(root)
    if not root.is_dir():
        raise ValueError("Install requires an existing provisioned experiment root")
    plan, _, contents = inspect_archive(archive_path, expected_stage_sha256=expected_stage_sha256,
                                        expected_archive_sha256=expected_archive_sha256)
    verify_dependencies(root, plan)
    # Check every collision before creating anything. Identical installed files
    # may be reused, but are never rewritten, chmodded, or otherwise repaired.
    missing = []
    for name, raw in sorted(contents.items()):
        path = safe(root / name)
        if path.exists() or path.is_symlink():
            if read(path) != raw or stat.S_IMODE(path.stat().st_mode) != mode(name):
                raise FileExistsError("Create-only install refuses a differing destination collision")
        else:
            missing.append((path, raw, mode(name)))
    stage = safe(root / RUN_ID)
    if not stage.exists():
        stage.mkdir(mode=0o755)
        sync(root)
    elif not stage.is_dir():
        raise FileExistsError("Stage destination must be a real directory")
    for path, raw, permissions in missing:
        create(path, raw, permissions)
    verify_payload(root, expected_stage_sha256)
    return {"installed": True, "stage_sha256": expected_stage_sha256,
            "archive_sha256": expected_archive_sha256, "created_files": len(missing), "paid_execution_authorized": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--install", metavar="ARCHIVE", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--expect-stage-sha256")
    parser.add_argument("--expect-archive-sha256")
    args = parser.parse_args(argv)
    if args.prepare and (args.expect_stage_sha256 is not None or args.expect_archive_sha256 is not None):
        parser.error("--prepare creates controller pins; it does not accept replacement pins")
    if not args.prepare and args.expect_stage_sha256 is None:
        parser.error("--verify/--install requires an independently supplied --expect-stage-sha256")
    if args.install is not None and args.expect_archive_sha256 is None:
        parser.error("--install requires an independently supplied --expect-archive-sha256")
    if args.verify and args.expect_archive_sha256 is not None:
        parser.error("--expect-archive-sha256 applies only to --install")
    try:
        if args.prepare:
            result = prepare(args.root)
        elif args.install is not None:
            result = install(args.root, args.install, expected_stage_sha256=args.expect_stage_sha256,
                             expected_archive_sha256=args.expect_archive_sha256)
        else:
            plan, _ = verify_payload(args.root, args.expect_stage_sha256)
            result = {"verified": True, "stage_sha256": args.expect_stage_sha256, "problem_count": len(plan["problem_ids"]),
                      "portable_payload_only": True, "external_dependencies_verified": False, "paid_execution_authorized": False}
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError, subprocess.SubprocessError,
            importlib.metadata.PackageNotFoundError):
        # A controller verifier may inspect private provenance internally; do not
        # echo its output, exception strings, aggregate grades, or private paths.
        parser.exit(2, f"{parser.prog}: integrity or publication refused; no paid action authorized\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
