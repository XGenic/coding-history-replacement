"""Authenticate the public-only B allocation; never open incumbent or grade data."""

from __future__ import annotations

from pathlib import Path
import re

import checkpoint_x
import prepare
from exp02 import chat, hard_plan, llm_server
from exp02.problems import PublicProblem


_BASE = Path(__file__).resolve().parent.parent
RUN_ID = "feasibility-hard-v4-b"
PUBLIC_ROOT = Path("runs") / prepare.RUN_ID
OUTPUT_ROOT = Path("runs") / RUN_ID
PLAN_PATH = Path("feasibility-v4/operations/checkpoint-b/plan.json")
SOURCE_INDICES = hard_plan.SOURCE_INDICES
SEED_NAMESPACE = "bpool-feasibility-v4"
N_ELIGIBLE = 11
GRADE_RESULT_SHA256 = "ed3564edbaeb644e715498540a3eb8f883c54fce45328de1b734e95ad8f775ec"
GRADE_RECEIPT_SHA256 = "56bfd5c0ebad8170744fec7dfb63a78ceb8b1cae8a39a71d130760d68a08139a"
IMPLEMENTATION_PATHS = (
    "feasibility-v4/b_plan.py",
    "feasibility-v4/checkpoint_b.py",
    "feasibility-v4/run_b.sh",
)


def _digest(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected stage/file SHA256 must be 64 lowercase hexadecimal characters")
    return value


def _implementation_hashes() -> dict[str, str]:
    return {name: prepare.hard_dev._file_sha(_BASE / name) for name in IMPLEMENTATION_PATHS}


def _recipe() -> dict:
    # Reuse definitions already authenticated by prepare.load_public, rather than
    # inventing a second copy of the frozen model, sampler or request settings.
    frozen = hard_plan.generation_plan()
    recipe = {key: frozen[key] for key in (
        "models", "llama_cpp_commit", "sampler_revision", "sampler",
        "completion_request", "prompt_version", "max_tokens", "ctx_per_slot",
    )}
    recipe.update({
        "quantization": "Q8_0",
        "server_url": checkpoint_x.SERVER_URL,
        "hardware": dict(checkpoint_x.GPU),
        "parallel_slots": {model: llm_server.MAX_PARALLEL[model] for model in SOURCE_INDICES},
        "eos_tokens": {model: list(chat.MODELS[model].eos_tokens) for model in SOURCE_INDICES},
        "render": {
            "messages": "one fresh user message: prompts.build_prompt(PublicProblem)",
            "add_generation_prompt": True,
            "add_special_tokens": False,
            "local_files_only": True,
            "completion_input": "rendered prompt token IDs",
        },
        "seed_namespace": SEED_NAMESPACE,
        "seed": "hashed_seed('bpool-feasibility-v4', model, problem.id, sample_index)",
        "source_tag": "bpool-feasibility-v4:{model}",
        "single_shot": True,
        "feedback": False,
        "replacement": False,
        "parse_failures_consume_start": True,
        "allocation_independent_of_outcomes": True,
        "sample_order": "frozen problem order, then ascending source sample_index",
        "reservation": "durable before dispatch; an incomplete dispatched attempt forbids replacement",
        "grading": "controller only, after both complete source blocks",
    })
    return recipe


def _manifest(eligible: list[str], dataset_sha256: str, protocol_sha256: str) -> dict:
    return {
        "stage": "checkpoint-b",
        "run_id": RUN_ID,
        "dataset_version": prepare.DATASET_VERSION,
        "public_root": PUBLIC_ROOT.as_posix(),
        "output_root": OUTPUT_ROOT.as_posix(),
        "dataset_sha256": _digest(dataset_sha256),
        "protocol_sha256": _digest(protocol_sha256),
        "grade_result_sha256": GRADE_RESULT_SHA256,
        "grade_receipt_sha256": GRADE_RECEIPT_SHA256,
        "eligible_problem_ids": list(eligible),
        "source_indices": {model: list(indices) for model, indices in SOURCE_INDICES.items()},
        "n_starts": N_ELIGIBLE * sum(map(len, SOURCE_INDICES.values())),
        "recipe": _recipe(),
        "implementation_sha256": _implementation_hashes(),
    }


def load_plan(expected_sha256: str) -> tuple[dict, list[PublicProblem]]:
    """Load an externally authenticated ID-only plan and its ordered public subset.

    The mandatory controller-held digest is the authority for eligibility. Only
    this plan, the original public freeze and executable/dependency pins are read;
    old outputs may coexist on the host but are never consulted.
    """
    _digest(expected_sha256)
    content = prepare.hard_dev._read(_BASE / PLAN_PATH)
    if prepare._sha(content) != expected_sha256:
        raise ValueError("B plan differs from the controller-held stage SHA256")
    plan = prepare._loads(content)
    fields = {
        "stage", "run_id", "dataset_version", "public_root", "output_root",
        "dataset_sha256", "protocol_sha256", "grade_result_sha256", "grade_receipt_sha256",
        "eligible_problem_ids", "source_indices", "n_starts", "recipe", "implementation_sha256",
    }
    if not isinstance(plan, dict) or set(plan) != fields:
        raise ValueError("B plan must contain exactly the public manifest fields")
    eligible = plan["eligible_problem_ids"]
    if (not isinstance(eligible, list) or len(eligible) != N_ELIGIBLE
            or any(not isinstance(pid, str) or not pid for pid in eligible)
            or len(set(eligible)) != N_ELIGIBLE):
        raise ValueError("B requires exactly 11 distinct public problem IDs")
    expected = _manifest(eligible, plan["dataset_sha256"], plan["protocol_sha256"])
    if content != prepare.hard_dev._json_bytes(expected):
        raise ValueError("B plan identity, allocation, recipe or current implementation hashes differ")
    public = prepare.load_public(_BASE / PUBLIC_ROOT, expected_sha256=plan["dataset_sha256"])
    if prepare.hard_dev._file_sha(_BASE / "feasibility-v4/PROTOCOL.md") != plan["protocol_sha256"]:
        raise ValueError("B plan protocol differs from the current public freeze")
    selected = set(eligible)
    projected = [problem for problem in public if problem.id in selected]
    if [problem.id for problem in projected] != eligible:
        raise ValueError("B eligible IDs must be a subset in the frozen public roster order")
    return plan, projected
