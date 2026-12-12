"""Frozen, development-only hard-reserve rehearsal recipe."""

from copy import deepcopy

from . import chat
from .llm_server import PINNED_COMMIT, SAMPLER


GGUF_SHA256 = {
    "qwen": "74a0f6b8f046ca0875c51de459f82e22bf86f1be830691c0abe726aa4e0c2420",
    "ministral": "da9a3166f5ca6e93d5d655ecd623c4d26c961f379d1b9ce5b892b6db86f7505f",
}
MAX_TOKENS = 4096
CTX_PER_SLOT = 16384
SOURCE_INDICES = {"qwen": tuple(range(15)), "ministral": tuple(range(15, 30))}


def generation_plan() -> dict:
    """Return fresh JSON-serializable pins; never infer a plan from outcomes."""
    return {
        "run_id": "dev-hard-v3",
        "dataset_version": "lcb-hard-reserve-dev-v3",
        "split": "dev",
        "purpose": "development descriptive a/b/d; optional exact-pass-count c/dprime subset; not pilot",
        "cohort_recipe": {
            "source": "livecodebench/code_generation_lite",
            "revision": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
            "reserve": "outside_recent_pool exclusions matched by (problem_id,lcb_file)",
            "platform": "leetcode", "difficulty": "hard",
            "exclude": "all IDs in the pinned v2 160; never modify its 10/150 split",
            "candidate_count": 40, "problem_count": 10,
            "order": "ascending (hashed_seed('dev-hard-v3', id), id), then first 10",
            "private_recipe": "existing prepare_problem: first unique private pairs minus public overlap",
            "selection_before_private_decode": True,
            "replacement_on_selected_ineligibility": False,
        },
        "models": {
            key: {
                "hf_id": spec.hf_id, "revision": spec.revision,
                "gguf_file": spec.gguf_path.name, "gguf_sha256": GGUF_SHA256[key],
                "template_kwargs": dict(spec.template_kwargs),
            }
            for key, spec in chat.MODELS.items()
        },
        "llama_cpp_commit": PINNED_COMMIT,
        "sampler_revision": "temperature-only-v1",
        "sampler": deepcopy(SAMPLER),
        "completion_request": {
            "return_tokens": True, "cache_prompt": True, "stream": False, "ignore_eos": False,
        },
        "prompt_version": "build-v1",
        "max_tokens": MAX_TOKENS, "ctx_per_slot": CTX_PER_SLOT,
        "x": {
            "model": "qwen", "loop_index": 0, "max_visible_rounds": 3,
            "seed": "hashed_seed('build', 'qwen', problem.id, 0, round_index)",
            "grade": "sandbox on normalized final A; retain strictly 0 < n_pass < n_hidden",
        },
        "bpool": {
            "n_starts_per_partial": 30, "single_shot": True,
            "sources": {key: list(indices) for key, indices in SOURCE_INDICES.items()},
            "source_tag": "bpool-hard-v3:{model_key}",
            "seed": "hashed_seed('bpool-hard-v3', model_key, problem.id, sample_index)",
            "prompt": "one fresh existing build-v1 user prompt from PublicProblem only",
            "forbidden_inputs": ["A", "A transcript", "private tests", "hidden pass counts", "hidden feedback", "Y loops"],
            "allocation_independent_of_outcomes": True,
            "parse_failures_consume_start": True, "replacement": False,
            "grade": "controller-only normalized-code sandbox, after both complete source blocks",
        },
        "selection": {
            "stage": 3, "requires": "at least one distinct normalized B below and above A",
            "targets": [-2, 0, 1, 3, 8],
            "rule": "existing select_bs signed-nearest; target order (abs(target),target); no duplicate A/B code",
            "tie_seed": "hashed_seed('bselect', problem.id, 's{sample_index:02d}')",
            "select_once_before_y": True,
            "report": ["per-source yield", "missing targets", "realized margins", "bracket attrition including empty", "+12-or-higher descriptive only"],
        },
        "y": {
            "optional": True, "model": "ministral", "max_loops": 5,
            "max_visible_rounds": 3,
            "seed": "hashed_seed('build', 'ministral', problem.id, loop_index, round_index)",
            "match": "first normalized code different from A with exactly A's hidden pass count",
            "subset": "keep primary Bs except B == A_prime; never reselect or replace primary Bs",
            "not_a_primary_inclusion_gate": True,
        },
        "contexts": {
            "primary_conditions": ["a", "b", "d"],
            "optional_conditions": ["c", "dprime"],
            "orders": ["cur_first", "alt_first"],
            "history": "verified saved Qwen transcript; existing build_contexts",
        },
        "stage_caps_per_problem": {
            "x_requests": 3, "bpool_requests": 30, "optional_y_requests": 15,
            "primary_generation_tokens": 33 * MAX_TOKENS,
            "including_optional_generation_tokens": 48 * MAX_TOKENS,
        },
        "cohort_generation_caps": {
            "primary_requests": 330, "including_optional_requests": 480,
            "primary_tokens": 330 * MAX_TOKENS, "including_optional_tokens": 480 * MAX_TOKENS,
        },
        "role_separation": {
            "generation": "public roster and public eligibility only; no private suites or hidden feedback in prompts",
            "hidden_grading": "controller only; only code/hash/count/status projections enter run artifacts",
            "model_server": "attach to explicit URL (default loopback); check actual props and pinned model/build",
            "scoring": "separate later authorized phase; no scoring or pilot actions during preparation",
            "interpretation": "mixed-source pooling controls spend; same-family style may affect preferences",
        },
    }
