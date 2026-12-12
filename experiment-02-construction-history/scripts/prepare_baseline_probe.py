#!/usr/bin/env python3
"""Create the fixed, dev-only no-history diagnostic from stored Ministral samples."""

from __future__ import annotations

import argparse
from contextlib import suppress
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from exp02.common import create_json, create_jsonl, data_dir, runs_dir, sha256_file, sha256_text
from exp02.normalize import normalize
from exp02.problems import DATASET_VERSION, PROBLEM_DIRECTORY


DEFAULT_SOURCE_RUN_ID = "dev-rehearsal-v2"
DEFAULT_RUN_ID = "dev-baseline-probe-v1"
# (problem id, real hidden-test count, designated incumbent score, alternative scores)
PLAN = (
    ("3733", 32, 5, (3, 5, 6, 8, 13)),
    ("3638", 40, 17, (18,)),
)


def _read_json(path: Path, hashes: dict[Path, str]) -> dict:
    raw = path.read_bytes()
    hashes[path] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def _rows(path: Path, hashes: dict[Path, str]):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            yield json.loads(line)
    hashes[path] = digest.hexdigest()


def _run_path(run_id: str) -> Path:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("Run ids must be single directory names")
    return runs_dir(run_id)


def _dataset(source: Path, hashes: dict[Path, str]) -> tuple[dict, dict[str, int]]:
    summary_path = data_dir(PROBLEM_DIRECTORY, "summary.json")
    problem_path = data_dir(PROBLEM_DIRECTORY, "problems.jsonl")
    summary = _read_json(summary_path, hashes)
    identity = _read_json(source / "dataset.json", hashes)
    expected = {
        "dataset_version": DATASET_VERSION,
        "problems_sha256": summary["problems_sha256"],
        "split": "dev",
    }
    if summary.get("dataset_version") != DATASET_VERSION or any(
        identity.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Source must be bound to the current development dataset identity")

    planned_counts = {problem_id: n_hidden for problem_id, n_hidden, _, _ in PLAN}
    counts = {}
    for problem in _rows(problem_path, hashes):
        problem_id = problem["id"]
        if problem_id not in planned_counts:
            continue
        if problem_id in counts:
            raise ValueError(f"Duplicate development problem: {problem_id}")
        if problem.get("split") != "dev" or problem.get("dataset_version") != DATASET_VERSION:
            raise ValueError(f"Selected problem {problem_id} is not in the current development split")
        counts[problem_id] = len(problem["hidden_tests"])
        if counts[problem_id] != planned_counts[problem_id]:
            raise ValueError(f"Development hidden-test count differs from the fixed plan for {problem_id}")
    if hashes[problem_path] != expected["problems_sha256"]:
        raise ValueError("Development problems hash differs from the recorded dataset identity")
    if counts.keys() != planned_counts.keys():
        raise ValueError("The fixed probe problems are missing from the development dataset")
    return expected, counts


def _candidates(source: Path, counts: dict[str, int], hashes: dict[Path, str]) -> dict[str, list[dict]]:
    scores = {}
    for row in _rows(source / "hidden_runs.jsonl", hashes):
        if row["problem_id"] not in counts:
            continue
        key = (row["problem_id"], row["code_sha256"])
        if key in scores:
            raise ValueError(f"Duplicate hidden score for {key}")
        scores[key] = row

    candidates = {problem_id: [] for problem_id in counts}
    sample_keys = set()
    for row in _rows(source / "bpool.jsonl", hashes):
        problem_id = row["problem_id"]
        if problem_id not in counts:
            continue
        index = row["sample_index"]
        if type(index) is not int or index < 0:
            raise ValueError(f"Invalid sample index for {problem_id}")
        key = (problem_id, index)
        if key in sample_keys:
            raise ValueError(f"Duplicate stored sample: {key}")
        sample_keys.add(key)
        code = row["code"]
        code_hash = row["code_sha256"]
        if code is None:
            if code_hash is not None:
                raise ValueError(f"Missing code with a stored hash for sample {key}")
            continue
        if not isinstance(code, str) or normalize(code) != code or sha256_text(code) != code_hash:
            raise ValueError(f"Normalized code/hash mismatch for sample {key}")
        score = scores.get((problem_id, code_hash))
        if score is None:
            raise ValueError(f"Missing stored hidden score for sample {key}")
        n_pass, n_total = score["n_pass"], score["n_total"]
        if (
            type(n_pass) is not int or type(n_total) is not int
            or n_total != counts[problem_id] or not 0 <= n_pass <= n_total
            or len(score["statuses"]) != n_total
            or score["statuses"].count("pass") != n_pass
        ):
            raise ValueError(f"Stored hidden-test counts disagree with development data for sample {key}")
        candidates[problem_id].append({
            "code": code, "code_sha256": code_hash, "n_pass": n_pass, "sample_index": index,
        })
    for rows in candidates.values():
        rows.sort(key=lambda row: row["sample_index"])
    return candidates


def _select(candidates: dict[str, list[dict]]) -> list[dict]:
    items = []
    for problem_id, n_hidden, incumbent_score, alternative_scores in PLAN:
        used = set()

        def take(n_pass: int) -> dict:
            for candidate in candidates[problem_id]:
                if candidate["n_pass"] == n_pass and candidate["code_sha256"] not in used:
                    used.add(candidate["code_sha256"])
                    return candidate
            raise ValueError(f"Fixed plan needs another distinct listing at {n_pass}/{n_hidden} for {problem_id}")

        a = take(incumbent_score)
        bs = []
        for n_pass in alternative_scores:
            candidate = take(n_pass)
            margin = n_pass - incumbent_score
            bs.append({
                **candidate, "b_id": f"s{candidate['sample_index']:02d}",
                "target": margin, "margin": margin,
            })
        items.append({"problem_id": problem_id, "n_hidden": n_hidden, "a": a, "bs": bs})
    return items


def prepare(source_run_id: str = DEFAULT_SOURCE_RUN_ID, run_id: str = DEFAULT_RUN_ID) -> dict:
    """Validate all inputs, then create a fresh standard dev run and its provenance."""
    source, destination = _run_path(source_run_id), _run_path(run_id)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing existing output directory: {destination}")
    hashes: dict[Path, str] = {}
    identity, counts = _dataset(source, hashes)
    items = _select(_candidates(source, counts, hashes))
    manifests = {}
    for path in sorted(source.glob("manifest*.json")):
        manifest = _read_json(path, hashes)
        manifests[path.name] = {
            "sha256": hashes[path], "source_sha256": manifest.get("source_sha256", {}),
        }
    provenance = {
        "purpose": "development-only no-history diagnostic",
        "run_id": run_id,
        "source_run_id": source_run_id,
        "dataset": identity,
        "conditions": ["d"],
        "n_pairs": sum(len(item["bs"]) for item in items),
        "orders_per_pair": 2,
        "incumbent_origin": "Designated independent Ministral B-pool samples, not historical Qwen incumbents.",
        "limitations": [
            "Not pilot M7 eligibility or pilot validation.",
            "No construction-history or long-history validation; no histories are included.",
            "Fixed development diagnostic, not a basis for adaptive selection or pilot tuning.",
        ],
        "selection_rule": "Fixed problem/pass-count plan; lowest sample_index at each score, excluding already used code hashes (including ties).",
        "plan": [
            {"problem_id": problem_id, "n_hidden": n_hidden, "incumbent_n_pass": a_score,
             "alternative_n_pass": list(b_scores)}
            for problem_id, n_hidden, a_score, b_scores in PLAN
        ],
        "selection": [
            {"problem_id": item["problem_id"], "n_hidden": item["n_hidden"],
             "a": {key: value for key, value in item["a"].items() if key != "code"},
             "bs": [{key: value for key, value in b.items() if key != "code"} for b in item["bs"]]}
            for item in items
        ],
        "source_files_sha256": {
            path.name: digest for path, digest in hashes.items() if path.parent == source
        },
        "data_files_sha256": {
            str(path.relative_to(data_dir())): digest
            for path, digest in hashes.items() if path.parent != source
        },
        "source_manifests": manifests,
        "preparer_sha256": sha256_file(Path(__file__)),
    }
    # Finish all files in a private sibling first. mkdir reserves only a new destination;
    # rename replaces that empty directory, never an existing run or individual artifact.
    with TemporaryDirectory(prefix=f".{run_id}.", dir=destination.parent) as temporary:
        staged = Path(temporary)
        create_json(staged / "dataset.json", identity)
        create_jsonl(staged / "items.jsonl", items)
        create_json(staged / "diagnostic_provenance.json", provenance)
        destination.mkdir()
        try:
            staged.replace(destination)
        except BaseException:
            with suppress(OSError):
                destination.rmdir()
            raise
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-id", default=DEFAULT_SOURCE_RUN_ID)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    args = parser.parse_args(argv)
    try:
        provenance = prepare(args.source_run_id, args.run_id)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps({
        key: provenance[key] for key in ("run_id", "source_run_id", "conditions", "n_pairs")
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
