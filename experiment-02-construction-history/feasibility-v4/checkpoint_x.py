"""Public-only feasibility X checkpoint; paid execution is a separate opt-in."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import prepare
from exp02 import build_loop, chat, hard_rehearsal as hard, prompts, sandbox
from exp02.common import JsonlAppender, sha256_file
from exp02 import llm_server


RUN_ID = "feasibility-hard-v4"
DATASET_VERSION = "lcb-hard-reserve-feasibility-v4"
SERVER_URL = "http://127.0.0.1:8080"
PROTOCOL = Path(__file__).with_name("PROTOCOL.md")
DEFAULT_ROOT = Path("runs") / RUN_ID
N_PROBLEMS = 30
N_PARALLEL = 8
CTX_PER_SLOT = 16384
MAX_TOKENS = 4096
MAX_ROUNDS = 3
GGUF_SHA256 = "74a0f6b8f046ca0875c51de459f82e22bf86f1be830691c0abe726aa4e0c2420"
LLAMA_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
HF_ID = "Qwen/Qwen3.5-9B"
HF_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
GPU = {"name": "NVIDIA A100 80GB PCIe", "driver": "570.195.03", "memory_mib": 81920}
SAMPLER = {
    "samplers": ["temperature"], "temperature": 0.7, "top_k": 0,
    "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0, "repeat_penalty": 1.0,
    "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0,
    "xtc_probability": 0.0, "mirostat": 0,
}
ARTIFACTS = {
    "roster.json", "dataset.json", "public_problems.jsonl", "transcripts.jsonl",
    "server_props-qwen.json", "generation_identity-qwen.json",
}


def _recipe():
    return {
        "model": "qwen", "hf_id": HF_ID, "revision": HF_REVISION,
        "gguf_sha256": GGUF_SHA256, "llama_cpp_commit": LLAMA_COMMIT,
        "loop_index": 0, "n_problems": N_PROBLEMS, "max_visible_rounds": MAX_ROUNDS,
        "n_parallel": N_PARALLEL, "ctx_per_slot": CTX_PER_SLOT,
        "max_tokens": MAX_TOKENS, "sampler": SAMPLER, "server_url": SERVER_URL,
        "hardware": GPU,
    }


def _validate_recipe():
    spec = chat.MODELS["qwen"]
    if (spec.hf_id != HF_ID or spec.revision != HF_REVISION
            or spec.gguf_path.name != "qwen3.5-9b-q8_0.gguf"
            or spec.template_kwargs != {"enable_thinking": False}
            or prompts.PROMPT_VERSION != "build-v1"
            or llm_server.PINNED_COMMIT != LLAMA_COMMIT
            or llm_server.SAMPLER != SAMPLER
            or hard.CTX_PER_SLOT != CTX_PER_SLOT or hard.MAX_TOKENS != MAX_TOKENS
            or hard.GGUF_SHA256["qwen"] != GGUF_SHA256
            or build_loop._gguf_provenance("qwen")[0] != GGUF_SHA256):
        raise ValueError("Installed generation recipe differs from the frozen Qwen X recipe")


def _environment(root: Path, expected_sha256: str | None):
    # The external controller digest authenticates the self-consistent public freeze.
    public = prepare.load_public(root, expected_sha256=expected_sha256)
    dataset = hard._json(root / "dataset.json")
    if (dataset.get("run_id"), dataset.get("dataset_version"), dataset.get("split")) != (
            RUN_ID, DATASET_VERSION, "feasibility"):
        raise ValueError("Not the feasibility-v4 dataset/run/split")
    if len(public) != N_PROBLEMS or len({p.id for p in public}) != N_PROBLEMS:
        raise ValueError("X requires exactly 30 distinct frozen public problems")
    if dataset.get("problem_ids") != [p.id for p in public]:
        raise ValueError("Public problem order differs from the frozen roster")
    unexpected = sorted(p.name for p in root.iterdir() if p.name not in ARTIFACTS)
    if unexpected:
        raise ValueError(f"Non-X artifacts are not allowed in this checkpoint: {unexpected}")
    binding = {
        "run_id": RUN_ID, "dataset_version": DATASET_VERSION,
        "dataset_sha256": sha256_file(root / "dataset.json"),
        "plan_sha256": sha256_file(PROTOCOL),
    }
    if dataset.get("protocol_sha256") != binding["plan_sha256"]:
        raise ValueError("Dataset and current protocol digest disagree")
    _validate_recipe()
    return public, binding


def _validate_props(snapshot, *, live=False):
    props = snapshot["props"]
    expected_alias = f"qwen3.5-9b-q8_0.gguf|{GPU['name']}|driver {GPU['driver']}"
    llm_server.verified_build_commit(props.get("build_info", ""))
    if (snapshot.get("server_url") != SERVER_URL
            or snapshot.get("n_parallel") != N_PARALLEL
            or snapshot.get("ctx_per_slot") != CTX_PER_SLOT
            or props.get("total_slots") != N_PARALLEL
            or props.get("default_generation_settings", {}).get("n_ctx") != CTX_PER_SLOT
            or Path(props.get("model_path", "")).name != chat.MODELS["qwen"].gguf_path.name
            or live and Path(props.get("model_path", "")).resolve() != chat.MODELS["qwen"].gguf_path.resolve()
            or props.get("model_alias") != expected_alias
            or props.get("model_ftype") != "Q8_0"):
        raise ValueError("Server must be pinned Qwen on the fixed A100 with exactly 8 x 16384 slots")
    slots = snapshot.get("slots")
    if (not isinstance(slots, list) or len(slots) != N_PARALLEL
            or any(slot.get("n_ctx") != CTX_PER_SLOT for slot in slots)):
        raise ValueError("Actual server slots must independently confirm 8 x 16384 contexts")


def _validate_visible(problem, turn, reply):
    code = build_loop.extract_code(reply)
    if turn.get("extracted_code") != code:
        raise ValueError("Stored extracted code disagrees with the assistant reply")
    visible = turn.get("visible_run")
    if code is None:
        if visible is not None:
            raise ValueError("Unparseable assistant reply cannot have a visible run")
        return None, prompts.no_code_prompt(), False
    if not isinstance(visible, dict):
        raise ValueError("Extracted code requires the recorded public-example results")
    results = visible.get("results")
    if (not isinstance(results, list) or len(results) != len(problem.visible_tests)
            or visible.get("n_total") != len(results)
            or visible.get("status") not in {"ok", "syntax_error", "load_error", "no_entrypoint"}):
        raise ValueError("Invalid public-example run in transcript")
    for index, result in enumerate(results):
        if (not isinstance(result, dict) or result.get("index") != index
                or result.get("status") not in {"pass", "fail", "timeout", "error"}
                or not isinstance(result.get("detail"), str)):
            raise ValueError("Invalid public-example result in transcript")
    statuses = [result["status"] for result in results]
    n_pass = statuses.count("pass")
    if visible.get("statuses") != statuses or visible.get("n_pass") != n_pass:
        raise ValueError("Public-example counts/statuses disagree")
    passed = visible["status"] == "ok" and len(results) > 0 and n_pass == len(results)
    feedback = prompts.feedback_prompt(problem, [SimpleNamespace(**r) for r in results])
    return code, feedback, passed


def _validate_completed(row, problem):
    rounds, messages = row["rounds"], row["messages"]
    final_code = None
    last_passed = False
    for index, turn in enumerate(rounds):
        tokens = turn.get("completion_token_ids")
        if (not isinstance(tokens, list) or len(tokens) > MAX_TOKENS
                or any(type(token) is not int or token < 0 for token in tokens)
                or turn.get("completion_token_ids_sha256") != build_loop._token_hash(tokens)):
            raise ValueError("Completion token IDs/hash disagree")
        if turn.get("truncated") != (turn.get("completion_stop_reason") in {"length", "limit", "max_tokens"}):
            raise ValueError("Completion truncation provenance disagrees")
        code, feedback, last_passed = _validate_visible(problem, turn, messages[2 * index + 1]["content"])
        if code is not None:
            final_code = code
        if index + 1 < len(rounds):
            if last_passed:
                raise ValueError("X continued after passing the public examples")
            if messages[2 * index + 2] != {"role": "user", "content": feedback}:
                raise ValueError("X feedback differs from the recorded public-example results")
    expected_stop = "visible_pass" if last_passed else "max_rounds"
    if (row.get("final_code") != final_code or row.get("stop_reason") != expected_stop
            or not last_passed and len(rounds) != MAX_ROUNDS):
        raise ValueError("Incomplete or inconsistent completed X transcript; no scientific retries")


def _transcripts(root, public, binding, *, complete=False):
    # Validate every row before the v3 helper, which otherwise filters Ministral out.
    # Fail closed on torn JSON as well: --check must never repair or discard data.
    rows = hard._rows(root / "transcripts.jsonl")
    by_id = {p.id: p for p in public}
    for row in rows:
        if (not isinstance(row, dict) or row.get("model") != "qwen"
                or type(row.get("loop_index")) is not int or row["loop_index"] != 0
                or row.get("role") != "x" or row.get("problem_id") not in by_id
                or row.get("key") != f"qwen|{row.get('problem_id')}|0"):
            raise ValueError("Foreign/non-X transcript or extra loop is forbidden")
    snapshot = root / "server_props-qwen.json"
    if snapshot.exists():
        _validate_props(hard._json(snapshot))
    identity_path = root / "generation_identity-qwen.json"
    if identity_path.exists() and hard._json(identity_path) != {
            "binding": binding, "model": "qwen", "gguf_sha256": GGUF_SHA256}:
        raise ValueError("Generation identity belongs to another frozen run")
    stored = hard._transcripts(root, public, binding, complete=complete)
    for row in stored.values():
        _validate_completed(row, by_id[row["problem_id"]])
    if len(stored) > N_PROBLEMS or complete and len(stored) != N_PROBLEMS:
        raise ValueError("Complete X checkpoint requires exactly 30 distinct loop-0 transcripts")
    return stored


def check(root: Path, *, expected_sha256: str | None = None):
    """Read-only public consistency check; no server, GPU, sandbox or downloads."""
    public, binding = _environment(root, expected_sha256)
    stored = _transcripts(root, public, binding)
    return {
        "action": "check", "binding": binding, "n_problems": len(public),
        "n_complete": len(stored), "n_pending": len(public) - len(stored),
        "public_freeze_verified": True, "paid_preflight_performed": False,
        "recipe": _recipe(),
    }


def _hardware():
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    devices = [line.split(",") for line in output.splitlines() if line.strip()]
    if len(devices) != 1 or len(devices[0]) != 3:
        raise ValueError("Paid X requires exactly one NVIDIA A100 80GB PCIe")
    name, driver, memory = (value.strip() for value in devices[0])
    actual = {"name": name, "driver": driver, "memory_mib": int(memory)}
    if actual != GPU:
        raise ValueError(f"Paid X hardware mismatch: expected {GPU}, received {actual}")
    return actual


def _sandbox_preflight():
    description = sandbox.describe_sandbox()
    result = sandbox.run(
        "class Solution:\n    def solve(self, value):\n        if value == 2:\n            while True:\n                pass\n        return value\n",
        (sandbox.TestCase("0", "0"), sandbox.TestCase("1", "0"), sandbox.TestCase("2", "2")),
        "solve", per_test_timeout_s=0.25,
    )
    if (result.status != "ok" or result.n_total != 3 or result.n_pass != 1
            or [test.status for test in result.results] != ["pass", "fail", "timeout"]):
        raise ValueError("Trusted sandbox pass/fail/timeout preflight failed; paid generation blocked")
    return description


def build(root: Path, *, expected_sha256: str):
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("Paid --build requires --expect-sha256 with the trusted controller dataset digest")
    public, binding = _environment(root, expected_sha256)
    stored = _transcripts(root, public, binding)
    pending = [p for p in public if f"qwen|{p.id}|0" not in stored]
    if pending:
        _hardware()
        if (llm_server.server_build_info().get("commit") != LLAMA_COMMIT
                or sha256_file(chat.MODELS["qwen"].gguf_path) != GGUF_SHA256):
            raise ValueError("Installed llama.cpp/GGUF differs from the frozen paid recipe")
        _sandbox_preflight()
        # Both tokenizer rendering and cached-row validation are local_files_only.
        chat.load_tokenizer("qwen")
        metadata = llm_server.remote_server_props(SERVER_URL)
        _validate_props({"server_url": SERVER_URL, **metadata}, live=True)
        with hard._server(root, "qwen", binding, SERVER_URL) as (server, provenance):
            _validate_props(hard._json(root / "server_props-qwen.json"))
            _validate_props({
                "server_url": SERVER_URL, "n_parallel": server.n_parallel,
                "ctx_per_slot": server.ctx_per_slot, "props": server.props,
                "slots": metadata["slots"],
            }, live=True)
            with JsonlAppender(root / "transcripts.jsonl", resume=True, key="key") as log:
                build_loop.run_build_loops(
                    pending, "qwen", 0, server,
                    appender=hard._Appender(log, binding, "x", provenance),
                    workers=N_PARALLEL, max_tokens=MAX_TOKENS,
                )
    _transcripts(root, public, binding, complete=True)
    return {
        "action": "build", "binding": binding, "n_problems": len(public),
        "n_cached": len(public) - len(pending), "n_generated": len(pending),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="read-only offline public-freeze/readiness check")
    action.add_argument("--build", action="store_true", help="explicit paid Qwen X-only action on the existing local server")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--expect-sha256", help="dataset.json digest obtained from the trusted controller")
    args = parser.parse_args(argv)
    if args.build and args.expect_sha256 is None:
        parser.error("--build requires --expect-sha256 from the trusted controller")
    try:
        result = (build if args.build else check)(args.root, expected_sha256=args.expect_sha256)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
