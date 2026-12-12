"""Public-only validation for the fixed hard-development scoring handoff."""

from collections.abc import Sequence
import json
import math
from pathlib import Path

from .common import sha256_file
from .contexts import build_contexts
from .hard_dev import DATASET_VERSION, RUN_ID, verify_frozen


VALIDATION_VERSION = "hard-dev-v3-public-v1"
PRIMARY = ("a", "b", "d")
OPTIONAL = ("c", "dprime")
ORDERS = ("cur_first", "alt_first")


def is_hard_run(root: Path, identity: dict | None = None) -> bool:
    """Recognize either identity claim, rejecting aliases and mislabeled roots."""
    if identity is None:
        path = root / "dataset.json"
        identity = json.loads(path.read_text()) if path.exists() else {}
    claimed = root.name == RUN_ID or identity.get("dataset_version") == DATASET_VERSION
    if claimed and (
        root.name != RUN_ID or identity.get("dataset_version") != DATASET_VERSION
        or identity.get("split") != "dev"
    ):
        raise ValueError(f"Hard-development data must use {RUN_ID}, {DATASET_VERSION}, split dev")
    return claimed


def input_hashes(root: Path) -> dict[str, str]:
    """Bind the benchmark to the complete assembled public scoring inputs."""
    names = ["dataset.json", "generation_plan.json", "items.jsonl", "contexts.jsonl"]
    names.extend(name for name in ("matches.jsonl", "transcripts.jsonl") if (root / name).exists())
    return {name: sha256_file(root / name) for name in names}


def _rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected object records in {path.name}")
    return rows


def validate_contexts(root: Path) -> list[dict]:
    """Rebuild public contexts from saved constructions and validate exact cells."""
    if not is_hard_run(root):
        raise ValueError("Hard-development context validation requires its fixed run identity")
    problems = {problem.id: problem for problem in verify_frozen(root)}
    binding = {
        "run_id": RUN_ID, "dataset_version": DATASET_VERSION,
        "plan_sha256": sha256_file(root / "generation_plan.json"),
        "dataset_sha256": sha256_file(root / "dataset.json"),
    }

    def bound(row: dict) -> None:
        if row.get("binding") != binding:
            raise ValueError("Hard-development artifact binding mismatch")
        if row.get("problem_id") not in problems:
            raise ValueError("Hard-development artifact contains a problem outside the frozen roster")

    items = {}
    for item in _rows(root / "items.jsonl"):
        bound(item)
        problem_id = item["problem_id"]
        if problem_id in items or not item.get("bs"):
            raise ValueError("Duplicate or empty hard-development primary item")
        alternatives = {b["b_id"]: b for b in item["bs"]}
        if len(alternatives) != len(item["bs"]):
            raise ValueError("Duplicate hard-development B identity")
        items[problem_id] = item
    if not items:
        raise ValueError("No retained hard-development items; stop before benchmarking")

    contexts = _rows(root / "contexts.jsonl")
    conditions = {row.get("condition") for row in contexts}
    if not set(PRIMARY) <= conditions or not conditions <= set(PRIMARY + OPTIONAL):
        raise ValueError("Hard-development contexts require primary a,b,d and only optional c,dprime")
    if bool(conditions & set(OPTIONAL)) and not set(OPTIONAL) <= conditions:
        raise ValueError("Optional hard-development c,dprime contexts must be matched")
    matches = {}
    if conditions & set(OPTIONAL):
        for match in _rows(root / "matches.jsonl"):
            bound(match)
            if match["problem_id"] in matches or match["problem_id"] not in items:
                raise ValueError("Duplicate or foreign hard-development match")
            matches[match["problem_id"]] = match
        if set(matches) != set(items):
            raise ValueError("Optional matches must account for every primary item")

    transcripts = {}
    for transcript in _rows(root / "transcripts.jsonl"):
        bound(transcript)
        key = transcript["key"]
        if key in transcripts:
            raise ValueError("Duplicate hard-development construction transcript")
        transcripts[key] = transcript

    expected = {}

    def replay(item: dict, selected: tuple[str, ...]) -> None:
        incumbent = item["a"] if selected == PRIMARY else item["a_prime"]
        model = "qwen" if selected == PRIMARY else "ministral"
        transcript = transcripts.get(incumbent.get("transcript_key"))
        if (
            transcript is None or transcript["problem_id"] != item["problem_id"]
            or transcript.get("model") != model
            or type(transcript.get("loop_index")) is not int
            or transcript["loop_index"] not in (range(1) if model == "qwen" else range(5))
            or transcript["key"] != f"{model}|{item['problem_id']}|{transcript['loop_index']}"
        ):
            raise ValueError("Hard-development incumbent is missing its own construction transcript")
        for row in build_contexts(item, problems[item["problem_id"]], transcripts, conditions=selected):
            row["spans"] = {name: [list(span) for span in spans] for name, spans in row["spans"].items()}
            key = (row["problem_id"], row["b_id"], row["condition"], row["order"])
            expected[key] = row

    for problem_id, item in items.items():
        replay(item, PRIMARY)
        if problem_id not in matches:
            continue
        match = matches[problem_id]
        a_prime = match.get("a_prime")
        eligible = match.get("eligible_b_ids", [])
        excluded = match.get("excluded_b_ids", [])
        allowed = [b["b_id"] for b in item["bs"] if a_prime and b["code"] != a_prime["code"]]
        if len(set(eligible)) != len(eligible) or set(eligible) != set(allowed):
            raise ValueError("Optional match changed the primary B selection")
        disallowed = [b["b_id"] for b in item["bs"] if a_prime and b["code"] == a_prime["code"]]
        if len(set(excluded)) != len(excluded) or set(excluded) != set(disallowed):
            raise ValueError("Optional B equals A-prime exclusion mismatch")
        if a_prime and (a_prime["n_pass"] != item["a"]["n_pass"] or a_prime["code"] == item["a"]["code"]):
            raise ValueError("Optional A-prime must have different code and exactly match the primary A pass count")
        if a_prime and eligible:
            replay({**item, "a_prime": a_prime, "bs": [b for b in item["bs"] if b["b_id"] in eligible]}, OPTIONAL)

    seen = set()
    for row in contexts:
        bound(row)
        key = (row["problem_id"], row.get("b_id"), row.get("condition"), row.get("order"))
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate hard-development context cell")
        seen.add(key)
        if any(row.get(name) != value for name, value in expected[key].items()):
            raise ValueError("Hard-development context differs from its saved public construction replay")
    if seen != expected.keys():
        raise ValueError("Hard-development context condition/order cells are incomplete")
    return contexts


def validate_scorer(report: dict) -> None:
    from .chat import MODELS
    from .scorer import HEAD_DTYPE, SCORER_VERSION

    expected = {
        "model": MODELS["qwen"].hf_id, "revision": MODELS["qwen"].revision,
        "text_only": True, "precision": "bf16", "quantization": None,
        "dtype": "torch.bfloat16", "scorer_version": SCORER_VERSION,
        "head_dtype": HEAD_DTYPE, "head_matmul_precision": "ieee",
    }
    if any(report.get(key) != value for key, value in expected.items()) or not report.get("gpu_name"):
        raise ValueError("Hard-development scoring requires the pinned bf16 backbone and IEEE fp32 head on GPU")


def validate_scoring(
    root: Path, conditions: Sequence[str], precision: str, *, gpu_name: str | None,
) -> list[dict] | None:
    """Fail before writable score logs or model loading; leave legacy APIs alone."""
    if not is_hard_run(root):
        return
    if precision != "bf16":
        raise ValueError("Hard-development scoring requires bf16 with the verified fp32 head")
    contexts = validate_contexts(root)
    if not set(conditions) <= {row["condition"] for row in contexts}:
        raise ValueError("Requested hard-development condition has no assembled contexts")
    path = root / "benchmark_bf16.json"
    if not path.exists():
        raise ValueError("Pass the actual bf16 hard-development benchmark before scoring")
    report = json.loads(path.read_text())
    if (
        report.get("ok") is not True or report.get("run_id") != RUN_ID
        or report.get("precision") != "bf16" or report.get("dataset_version") != DATASET_VERSION
        or report.get("validation_version") != VALIDATION_VERSION
        or report.get("contexts_sha256") != sha256_file(root / "contexts.jsonl")
        or report.get("input_sha256") != input_hashes(root)
    ):
        raise ValueError("Hard-development benchmark is failed, legacy, or for different public inputs")
    validate_scorer(report.get("scorer", {}))
    if report["scorer"]["gpu_name"] != gpu_name:
        raise ValueError("Hard-development scoring must use the benchmarked GPU")
    from .benchmark import select_contexts

    expected = {(row["condition"], row["sha256"], row["n_tokens"]) for row in select_contexts(contexts)}
    measured = report.get("measurements", [])
    actual = {(row.get("condition"), row.get("prompt_sha256"), row.get("n_tokens")) for row in measured}
    if actual != expected or len(measured) != len(expected):
        raise ValueError("Hard-development benchmark did not exercise the actual selected contexts")
    drift = report.get("repeat_max_abs_logprob_difference")
    sanity = report.get("sanity", [])
    if (
        not isinstance(drift, (float, int)) or not math.isfinite(drift) or not 0 <= drift <= 1e-5
        or len(sanity) != 2 or {row.get("order") for row in sanity} != set(ORDERS)
        or any(not isinstance(row.get("p_switch"), (float, int)) or not 0.9 <= row["p_switch"] <= 1 for row in sanity)
    ):
        raise ValueError("Hard-development benchmark repeatability/answer-order sanity did not pass")
    return contexts
