"""Create and authenticate the fixed, controller-prepared hard development cohort."""

from collections import Counter
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, fields
from datetime import datetime
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .common import EXP_DIR, create_json, create_jsonl, hashed_seed
from .problems import PublicProblem, prepare_problem, public_view


RUN_ID = "dev-hard-v3"
DATASET_VERSION = "lcb-hard-reserve-dev-v3"
_PRIVATE_DIRECTORY = "hard-dev-v3"
_SOURCE_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
_PINNED_SOURCE_SHA256 = {
    "test.jsonl": "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f",
    "test2.jsonl": "095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3",
    "test3.jsonl": "28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79",
    "test4.jsonl": "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da",
    "test5.jsonl": "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214",
    "test6.jsonl": "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
}
_PINNED_SUMMARY_SHA256 = "5d6d51cf2e82e3f18492aca52d5411dd26592875fc129f577c97b095c4be2e76"
_PINNED_EXCLUSIONS_SHA256 = "ed8e640cdbd94e4e0b8c388cfeab99dc81622f1ca6f60d500d2a00cf0f74b114"
_PINNED_V2_SHA256 = "10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20"
# Receipt of public metadata, ranked before private decoding; not a tunable roster.
_PINNED_CANDIDATES_SHA256 = "4ded19183e877895a7c33955f312f3f8f0056df0e73c9ae78f08c714d21bb966"
_PINNED_IDS = ("3017", "3376", "3382", "3212", "3211", "3091", "2827", "3025", "2839", "3313")
_RUN_FILES = {"dataset.json", "public_problems.jsonl", "cohort_provenance.json", "generation_plan.json"}
_PUBLIC_FIELDS = {field.name for field in fields(PublicProblem)}


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _jsonl_line(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _reject_constant(value: str):
    raise ValueError(f"Non-JSON constant: {value}")


def _loads(value: bytes):
    return json.loads(value, parse_constant=_reject_constant)


def _safe_path(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    for component in (*reversed(path.parents), path):
        if component.is_symlink():
            raise ValueError(f"Symlinks are forbidden in frozen cohort paths: {component}")
    return path


@contextmanager
def _open_regular(path: Path):
    path = _safe_path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular cohort input: {path}")
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        yield handle


def _read(path: Path) -> bytes:
    with _open_regular(path) as handle:
        return handle.read()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with _open_regular(path) as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_root(root: Path) -> Path:
    root = _safe_path(root)
    if root.name != RUN_ID or root.parent.name != "runs":
        raise ValueError(f"Hard development inputs require runs/{RUN_ID}")
    if not root.is_dir():
        raise ValueError(f"Missing frozen run directory: {root}")
    return root


def _recipe_hashes() -> dict[str, str]:
    # Include the public scoring gates as well as selection, prompts and generation.
    source = Path(__file__).parent
    return {f"src/exp02/{path.name}": _file_sha(path) for path in sorted(source.glob("*.py"))}


def _source_provenance() -> dict:
    return {
        "repository": "livecodebench/code_generation_lite",
        "revision": _SOURCE_REVISION,
        "source_sha256": _PINNED_SOURCE_SHA256,
        "v2_summary_sha256": _PINNED_SUMMARY_SHA256,
        "v2_exclusions_sha256": _PINNED_EXCLUSIONS_SHA256,
        "v2_problems_sha256": _PINNED_V2_SHA256,
        "excluded_v2_problem_count": 160,
        "excluded_v2_splits": ["dev", "pilot_pool"],
    }


def _validate_candidates(candidates: list[dict]) -> None:
    if not isinstance(candidates, list) or len(candidates) != 40 or _sha(_json_bytes(candidates)) != _PINNED_CANDIDATES_SHA256:
        raise ValueError("Hard reserve metadata differs from the trusted 40-question receipt")
    ids = [row["id"] for row in candidates]
    if len(set(ids)) != 40 or tuple(ids[:10]) != _PINNED_IDS:
        raise ValueError("Hard development membership differs from the fixed ranked roster")
    if ids != sorted(ids, key=lambda problem_id: (hashed_seed(RUN_ID, problem_id), problem_id)):
        raise ValueError("Hard reserve metadata has a different selection order")


def _provenance(candidates: list[dict], public_rows: list[dict]) -> dict:
    dates = [row["release_date"] for row in candidates[:10]]
    return {
        "run_id": RUN_ID,
        "dataset_version": DATASET_VERSION,
        "split": "dev",
        "source": _source_provenance(),
        "selection": {
            "eligibility": "outside_recent_pool in its recorded source file; LeetCode hard; absent from all v2 IDs",
            "ordering": ["hashed_seed('dev-hard-v3', id)", "id"],
            "candidate_count": 40,
            "sample_size": 10,
            "selected_before_private_decode": True,
            "replacement": False,
            "test_deduplication": "prepare_problem: first unique parsed argument/output pair, excluding public overlap",
        },
        "candidate_metadata_sha256": _PINNED_CANDIDATES_SHA256,
        "candidates": candidates,
        "selected_problem_ids": list(_PINNED_IDS),
        "public_statistics": {
            "problem_count": 10,
            "difficulty_counts": {"hard": 10},
            "release_date_range": {"min": min(dates), "max": max(dates)},
            "visible_test_counts": {row["id"]: len(row["visible_tests"]) for row in public_rows},
        },
        "recipe_sha256": _recipe_hashes(),
    }


def _dataset(public_sha: str, private_sha: str, provenance_sha: str, plan_sha: str) -> dict:
    return {
        "run_id": RUN_ID,
        "dataset_version": DATASET_VERSION,
        "split": "dev",
        "problem_ids": list(_PINNED_IDS),
        "public_problems_sha256": public_sha,
        "problems_sha256": private_sha,
        "cohort_provenance_sha256": provenance_sha,
        "generation_plan_sha256": plan_sha,
    }


def _verify_artifacts(directory: Path) -> tuple[list[PublicProblem], dict]:
    from .hard_plan import generation_plan

    dataset_bytes = _read(directory / "dataset.json")
    dataset = _loads(dataset_bytes)
    if not isinstance(dataset, dict) or not isinstance(dataset.get("problems_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", dataset["problems_sha256"]):
        raise ValueError("Invalid frozen dataset identity")
    plan_bytes = _read(directory / "generation_plan.json")
    if plan_bytes != _json_bytes(generation_plan()):
        raise ValueError("Frozen generation plan differs from the canonical hard development plan")
    public_bytes = _read(directory / "public_problems.jsonl")
    public_rows = [_loads(line) for line in public_bytes.splitlines()]
    if len(public_rows) != 10:
        raise ValueError("The fixed hard development cohort requires ten public problems")
    for row in public_rows:
        if not isinstance(row, dict) or set(row) != _PUBLIC_FIELDS:
            raise ValueError("Frozen public problems must contain exactly PublicProblem fields")
        if any(not isinstance(row[field], str) or not row[field] for field in _PUBLIC_FIELDS - {"visible_tests"}):
            raise ValueError("Invalid public problem text")
        tests = row["visible_tests"]
        if not isinstance(tests, list) or any(not isinstance(test, dict) or set(test) != {"input", "output"} or any(not isinstance(value, str) for value in test.values()) for test in tests):
            raise ValueError("Invalid frozen visible tests")
    if tuple(row["id"] for row in public_rows) != _PINNED_IDS:
        raise ValueError("Public cohort differs from the trusted hard development membership")
    if public_bytes != b"".join(_jsonl_line(row) for row in public_rows):
        raise ValueError("Public problems do not use the frozen canonical encoding")
    provenance_bytes = _read(directory / "cohort_provenance.json")
    provenance = _loads(provenance_bytes)
    if not isinstance(provenance, dict):
        raise ValueError("Invalid frozen cohort provenance")
    candidates = provenance.get("candidates")
    _validate_candidates(candidates)
    if any(row["title"] != candidate["title"] for row, candidate in zip(public_rows, candidates)):
        raise ValueError("Public titles differ from the trusted hard reserve metadata")
    if provenance_bytes != _json_bytes(_provenance(candidates, public_rows)):
        raise ValueError("Frozen cohort provenance or source recipe differs")
    expected = _dataset(_sha(public_bytes), dataset["problems_sha256"], _sha(provenance_bytes), _sha(plan_bytes))
    if dataset_bytes != _json_bytes(expected):
        raise ValueError("Frozen dataset identity or input hashes differ")
    return [public_view(row) for row in public_rows], dataset


def verify_frozen(root: Path) -> list[PublicProblem]:
    """Authenticate public-only run inputs, without opening raw or private data."""
    public, _ = _verify_artifacts(_run_root(root))
    return public


def _read_private(path: Path, public: list[PublicProblem], dataset: dict) -> list[dict]:
    digest = hashlib.sha256()
    rows = []
    with _open_regular(path) as handle:
        for line in handle:
            digest.update(line)
            rows.append(_loads(line))
    if digest.hexdigest() != dataset["problems_sha256"]:
        raise ValueError("Controller private cohort differs from its frozen hash")
    if len(rows) != 10:
        raise ValueError("Controller private cohort must contain the same ten problems")
    for row, projection in zip(rows, public):
        if not isinstance(row, dict) or row.get("dataset_version") != DATASET_VERSION or row.get("split") != "dev" or row.get("difficulty") != "hard":
            raise ValueError("Controller private cohort has a different dataset or split")
        if public_view(row) != projection:
            raise ValueError("Controller private and frozen public projections differ")
    return rows


def load_private(root: Path) -> list[dict]:
    """Load the authenticated controller-only suites for this exact frozen run."""
    root = _run_root(root)
    public, dataset = _verify_artifacts(root)
    return _read_private(root.parents[1] / "data" / _PRIVATE_DIRECTORY / "problems.jsonl", public, dataset)


def _load_v2(base: Path) -> tuple[set[str], dict[str, str]]:
    directory = base / "data" / "problems-v2"
    summary_bytes = _read(directory / "summary.json")
    if _sha(summary_bytes) != _PINNED_SUMMARY_SHA256:
        raise ValueError("The v2 summary differs from the pinned source manifest")
    summary = _loads(summary_bytes)
    if summary.get("dataset_version") != "lcb-unique-v2" or summary.get("source_files") != sorted(_PINNED_SOURCE_SHA256) or summary.get("source_sha256") != _PINNED_SOURCE_SHA256 or summary.get("problems_sha256") != _PINNED_V2_SHA256:
        raise ValueError("The v2 manifest has a different source or problem roster")
    digest = hashlib.sha256()
    ids = set()
    splits = Counter()
    with _open_regular(directory / "problems.jsonl") as handle:
        for line in handle:
            digest.update(line)
            row = _loads(line)
            problem_id = row["id"]
            if not isinstance(problem_id, str) or problem_id in ids:
                raise ValueError("The v2 problem roster has invalid or duplicate IDs")
            ids.add(problem_id)
            splits[row["split"]] += 1
    if digest.hexdigest() != _PINNED_V2_SHA256 or len(ids) != 160 or splits != {"dev": 10, "pilot_pool": 150}:
        raise ValueError("The v2 problem roster differs from its pinned hash or split")
    exclusion_bytes = _read(directory / "exclusions.jsonl")
    if _sha(exclusion_bytes) != _PINNED_EXCLUSIONS_SHA256:
        raise ValueError("The v2 exclusions differ from their pinned hash")
    reserve = {}
    for line in exclusion_bytes.splitlines():
        row = _loads(line)
        if row["reason"] != "outside_recent_pool":
            continue
        problem_id, source = row["problem_id"], row["lcb_file"]
        if row["stage"] != "m1_selection" or problem_id in ids or problem_id in reserve or source not in _PINNED_SOURCE_SHA256:
            raise ValueError("Invalid or overlapping v2 reserve exclusion")
        reserve[problem_id] = source
    return ids, reserve


def _select(base: Path) -> tuple[list[dict], list[tuple[dict, str]]]:
    v2_ids, reserve = _load_v2(base)
    raw = _safe_path(base / "data" / "raw" / "lcb")
    if {path.name for path in raw.glob("test*.jsonl")} != set(_PINNED_SOURCE_SHA256):
        raise ValueError("Raw source file set differs from the pinned LiveCodeBench release")
    candidates = []
    selected = []
    seen = set()
    for name, expected_sha in sorted(_PINNED_SOURCE_SHA256.items()):
        digest = hashlib.sha256()
        with _open_regular(raw / name) as handle:
            for line in handle:
                digest.update(line)
                row = _loads(line)
                problem_id = str(row.get("question_id", ""))
                if reserve.get(problem_id) != name or problem_id in v2_ids or row.get("platform") != "leetcode" or str(row.get("difficulty", "")).lower() != "hard" or problem_id in seen:
                    continue
                seen.add(problem_id)
                candidates.append({
                    "id": problem_id,
                    "title": row["question_title"],
                    "release_date": datetime.fromisoformat(row["contest_date"]).date().isoformat(),
                    "lcb_file": name,
                    "difficulty": "hard",
                    "platform": "leetcode",
                })
                key = (hashed_seed(RUN_ID, problem_id), problem_id)
                if len(selected) < 10 or key < selected[-1][0]:
                    selected.append((key, row, name))
                    selected.sort(key=lambda item: item[0])
                    if len(selected) > 10:
                        selected.pop()
        if digest.hexdigest() != expected_sha:
            raise ValueError(f"Raw LiveCodeBench source differs from its pinned hash: {name}")
    candidates.sort(key=lambda row: (hashed_seed(RUN_ID, row["id"]), row["id"]))
    candidates = [{**row, "rank": index + 1, "selection_seed": hashed_seed(RUN_ID, row["id"])} for index, row in enumerate(candidates)]
    _validate_candidates(candidates)
    return candidates, [(row, name) for _, row, name in selected]


def _stage(path: Path, names: set[str]) -> None:
    path = _safe_path(path)
    path.mkdir(exist_ok=True)
    if not path.is_dir():
        raise FileExistsError(f"Unrecognized preparation staging contents: {path}")
    scratch = []
    for item in path.iterdir():
        if item.name in names:
            continue
        if not any(re.fullmatch(rf"\.{re.escape(name)}\.[a-z0-9_]{{8}}\.tmp", item.name) for name in names) or not stat.S_ISREG(item.lstat().st_mode):
            raise FileExistsError(f"Unrecognized preparation staging contents: {path}")
        scratch.append(item)
    # Only the atomic writer's abandoned scratch files, never published outputs.
    # The data-directory lock excludes another preparer still writing these.
    for item in scratch:
        item.unlink()


def _write_json(path: Path, value: object) -> str:
    expected = _json_bytes(value)
    if os.path.lexists(path):
        if _read(path) != expected:
            raise FileExistsError(f"Refusing to replace differing preparation output: {path}")
    else:
        create_json(path, value)
    return _sha(expected)


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    if os.path.lexists(path):
        digest = hashlib.sha256()
        with _open_regular(path) as handle:
            for row in rows:
                line = handle.readline()
                if line != _jsonl_line(row):
                    raise FileExistsError(f"Refusing to replace differing preparation output: {path}")
                digest.update(line)
            if handle.read(1):
                raise FileExistsError(f"Refusing to replace differing preparation output: {path}")
        return digest.hexdigest()
    create_jsonl(path, rows)
    return _file_sha(path)


def _publish_directory(source: Path, destination: Path) -> None:
    # rename() can replace an existing empty directory; RENAME_NOREPLACE cannot.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(code, "Refusing to replace an existing cohort directory", str(destination))
        raise OSError(code, os.strerror(code), str(destination))
    fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prepare() -> Path:
    """Publish the fixed offline cohort; reruns never replace published artifacts.

    Interrupted publication is recovered automatically from matching staging files.
    A complete existing run is always refused, even when its bytes would match.
    """
    base = _safe_path(EXP_DIR)
    fd = os.open(_safe_path(base / "data"), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _prepare(base)
    finally:
        os.close(fd)


def _prepare(base: Path) -> Path:
    from .hard_plan import generation_plan

    root = _safe_path(base / "runs" / RUN_ID)
    private = _safe_path(base / "data" / _PRIVATE_DIRECTORY)
    if os.path.lexists(root):
        raise FileExistsError(f"Refusing to overwrite an existing run: {root}")
    run_stage = _safe_path(root.with_name(f".{RUN_ID}.preparing"))
    private_stage = _safe_path(private.with_name(f".{_PRIVATE_DIRECTORY}.preparing"))
    if os.path.lexists(private):
        # Private publication happens first. A complete public stage is its receipt.
        if not run_stage.is_dir() or {path.name for path in run_stage.iterdir()} != _RUN_FILES or not private.is_dir() or {path.name for path in private.iterdir()} != {"problems.jsonl"}:
            raise FileExistsError(f"Existing private cohort has no complete recoverable preparation: {private}")
        public, dataset = _verify_artifacts(run_stage)
        _read_private(private / "problems.jsonl", public, dataset)
        _publish_directory(run_stage, root)
        return root

    candidates, selected = _select(base)
    problems = []
    for row, name in selected:
        problem, failures = prepare_problem(row, name)
        if problem is None or failures:
            raise ValueError(f"Selected problem {row['question_id']} failed eligibility; no replacements: {failures}")
        problem["dataset_version"] = DATASET_VERSION
        problem["split"] = "dev"
        problems.append(problem)
    public_rows = [asdict(public_view(problem)) for problem in problems]
    root.parent.mkdir(exist_ok=True)
    _stage(run_stage, _RUN_FILES)
    _stage(private_stage, {"problems.jsonl"})
    private_sha = _write_jsonl(private_stage / "problems.jsonl", problems)
    public_sha = _write_jsonl(run_stage / "public_problems.jsonl", public_rows)
    plan_sha = _write_json(run_stage / "generation_plan.json", generation_plan())
    provenance_sha = _write_json(run_stage / "cohort_provenance.json", _provenance(candidates, public_rows))
    _write_json(run_stage / "dataset.json", _dataset(public_sha, private_sha, provenance_sha, plan_sha))
    _publish_directory(private_stage, private)
    _publish_directory(run_stage, root)
    return root


def main() -> None:
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(prepare())


if __name__ == "__main__":
    main()
