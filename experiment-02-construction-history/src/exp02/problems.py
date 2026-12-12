"""Stream the pinned LiveCodeBench release into the Experiment 02 problem pool."""

import ast
import base64
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import pickle
import statistics
from typing import Any
import zlib

from .common import create_json, create_jsonl, data_dir, hashed_seed, sha256_file


DATASET_VERSION = "lcb-unique-v2"
PROBLEM_DIRECTORY = "problems-v2"


@dataclass(frozen=True)
class PublicProblem:
    id: str
    title: str
    statement: str
    starter_code: str
    func_name: str
    visible_tests: tuple[dict[str, str], ...]


def public_view(problem: Mapping[str, Any]) -> PublicProblem:
    return PublicProblem(
        id=problem["id"],
        title=problem["title"],
        statement=problem["statement"],
        starter_code=problem["starter_code"],
        func_name=problem["func_name"],
        visible_tests=tuple(
            {"input": test["input"], "output": test["output"]}
            for test in problem["visible_tests"]
        ),
    )


def load_problems(split: str | None = None) -> list[dict[str, Any]]:
    if split not in (None, "dev", "pilot_pool"):
        raise ValueError(f"Unknown problem split: {split}")
    with data_dir(PROBLEM_DIRECTORY, "problems.jsonl").open(encoding="utf-8") as handle:
        return [row for line in handle if (row := json.loads(line))["split"] == split or split is None]


class _StringUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError("Globals are forbidden in LCB test payloads")


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-JSON constant: {value}")


def _loads(value: str) -> Any:
    return json.loads(value, parse_constant=_reject_constant)


def decode_private_tests(encoded: str) -> list[dict[str, str]]:
    """LCB encodes a JSON string using pickle, zlib, then base64 (in that order)."""
    payload = zlib.decompress(base64.b64decode(encoded, validate=True))
    text = _StringUnpickler(io.BytesIO(payload)).load()
    if not isinstance(text, str):
        raise ValueError("Private test pickle must contain a JSON string")
    tests = _loads(text)
    if not isinstance(tests, list):
        raise ValueError("Private test JSON must be a list")
    return tests


def signature(starter_code: str, func_name: str) -> ast.FunctionDef:
    """Parse even LCB's intentionally body-less starter-code method stubs."""
    source = starter_code.rstrip()
    if source.endswith(":"):
        final_line = source.splitlines()[-1]
        indentation = final_line[: len(final_line) - len(final_line.lstrip())]
        source += "\n" + indentation + "    pass\n"
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name == func_name:
                    return method
    raise ValueError(f"No Solution.{func_name} method in starter code")


def parameter_names(starter_code: str, func_name: str) -> tuple[str, ...]:
    method = signature(starter_code, func_name)
    args = [*method.args.posonlyargs, *method.args.args]
    if args and args[0].arg in ("self", "cls"):
        args = args[1:]
    return tuple(arg.arg for arg in args)


_JSON_NAMES = {"int", "float", "bool", "str", "None", "NoneType", "Any"}
_JSON_CONTAINERS = {"list", "List", "dict", "Dict", "tuple", "Tuple", "Sequence", "Mapping", "Optional", "Union", "Literal"}


def _unsupported_annotation(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return set() if node.id in _JSON_NAMES | _JSON_CONTAINERS else {node.id}
    if isinstance(node, ast.Attribute):
        # Only recognized typing-qualified names are accepted; user-defined
        # modules with a coincidentally familiar class name are not JSON types.
        if isinstance(node.value, ast.Name) and node.value.id == "typing":
            return set() if node.attr in _JSON_NAMES | _JSON_CONTAINERS else {ast.unparse(node)}
        return {ast.unparse(node)}
    if isinstance(node, ast.Subscript):
        return _unsupported_annotation(node.value) | _unsupported_annotation(node.slice)
    if isinstance(node, ast.Tuple):
        return set().union(*(_unsupported_annotation(item) for item in node.elts))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _unsupported_annotation(node.left) | _unsupported_annotation(node.right)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            try:
                return _unsupported_annotation(ast.parse(node.value, mode="eval").body)
            except SyntaxError:
                return {node.value}
        if node.value is None or node.value is Ellipsis or isinstance(node.value, (bool, int, float)):
            return set()
    return {ast.unparse(node)}


def _canonical_test(test: Mapping[str, str]) -> str:
    args = [_loads(line) for line in test["input"].split("\n")]
    result = _loads(test["output"])
    return json.dumps([args, result], sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def dedupe_hidden_tests(
    visible_tests: Sequence[Mapping[str, str]], private_tests: Sequence[Mapping[str, str]]
) -> list[dict[str, str]]:
    """Keep first unique private pairs absent from public tests, in source order."""
    return _dedupe_hidden_tests(visible_tests, private_tests)[0]


def _dedupe_hidden_tests(visible_tests, private_tests) -> tuple[list[dict], list[dict]]:
    visible = {_canonical_test(test) for test in visible_tests}
    seen = {}
    hidden, removed = [], []
    for index, test in enumerate(private_tests):
        key = _canonical_test(test)
        if key in visible:
            removed.append({"private_index": index, "reason": "public_overlap"})
        elif key in seen:
            removed.append({"private_index": index, "reason": "duplicate_hidden_pair",
                            "first_private_index": seen[key]})
        else:
            seen[key] = index
            hidden.append({"input": test["input"], "output": test["output"]})
    return hidden, removed


def prepare_problem(
    row: Mapping[str, Any], lcb_file: str
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate one row and return either its private problem record or exclusions."""
    problem_id = str(row.get("question_id", ""))
    exclusions: list[dict[str, Any]] = []

    def reject(reason: str, **details: Any) -> None:
        exclusions.append({"problem_id": problem_id, "stage": "m1_eligibility", "reason": reason, "lcb_file": lcb_file, **details})

    if row.get("platform") != "leetcode":
        reject("platform_not_leetcode", platform=row.get("platform"))
        return None, exclusions
    difficulty = str(row.get("difficulty", "")).lower()
    if difficulty not in {"medium", "hard"}:
        reject("difficulty_not_medium_or_hard", difficulty=difficulty)

    func_name = None
    try:
        metadata = _loads(row["metadata"])
        func_name = metadata.get("func_name")
        if not isinstance(func_name, str) or not func_name.strip():
            reject("missing_func_name")
            func_name = None
    except (KeyError, TypeError, ValueError, AttributeError):
        reject("invalid_metadata")

    if func_name:
        try:
            method = signature(row["starter_code"], func_name)
            args = [*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs]
            if method.args.vararg:
                args.append(method.args.vararg)
            if method.args.kwarg:
                args.append(method.args.kwarg)
            annotations = [arg.annotation for arg in args if arg.annotation is not None]
            if method.returns is not None:
                annotations.append(method.returns)
            bad = set().union(*(_unsupported_annotation(annotation) for annotation in annotations))
            if bad:
                reject("non_json_signature", unsupported_types=sorted(bad))
        except (KeyError, TypeError, ValueError, SyntaxError) as exc:
            reject("invalid_signature", detail=str(exc)[:300])

    decoded: dict[str, list[dict[str, str]]] = {}
    for kind, decoder in (("visible", _loads), ("private", decode_private_tests)):
        field = "public_test_cases" if kind == "visible" else "private_test_cases"
        try:
            tests = decoder(row[field])
            if not isinstance(tests, list):
                raise ValueError("Tests must be a list")
        except (KeyError, TypeError, ValueError, zlib.error, pickle.UnpicklingError, EOFError) as exc:
            reject(f"invalid_{kind}_test_cases", detail=str(exc)[:300])
            continue
        bad_tests = False
        nonfunctional = []
        non_json = []
        for index, test in enumerate(tests):
            if not isinstance(test, dict) or test.get("testtype") != "functional":
                nonfunctional.append(index)
            try:
                if not isinstance(test, dict) or not isinstance(test.get("input"), str) or not isinstance(test.get("output"), str):
                    raise ValueError("Test input/output must be strings")
                _canonical_test(test)
            except (ValueError, TypeError, KeyError) as exc:
                non_json.append({"index": index, "detail": str(exc)[:300]})
        if nonfunctional:
            reject("non_functional_tests", test_set=kind, indices=nonfunctional)
            bad_tests = True
        if non_json:
            reject("non_json_tests", test_set=kind, tests=non_json)
            bad_tests = True
        if not bad_tests:
            decoded[kind] = tests

    hidden = None
    if "visible" in decoded and "private" in decoded:
        hidden, removed = _dedupe_hidden_tests(decoded["visible"], decoded["private"])
        if not hidden:
            reject("no_hidden_tests_after_dedupe")

    try:
        release = datetime.fromisoformat(row["contest_date"])
        for field in ("question_title", "question_content", "starter_code"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Missing {field}")
        if not problem_id:
            raise ValueError("Missing question_id")
    except (KeyError, TypeError, ValueError) as exc:
        reject("invalid_problem_fields", detail=str(exc)[:300])
    if exclusions:
        return None, exclusions
    assert func_name is not None and hidden is not None
    return {
        "dataset_version": DATASET_VERSION,
        "id": problem_id,
        "title": row["question_title"],
        "release_date": release.date().isoformat(),
        "difficulty": difficulty,
        "statement": row["question_content"],
        "starter_code": row["starter_code"],
        "func_name": func_name,
        "visible_tests": [{"input": test["input"], "output": test["output"]} for test in decoded["visible"]],
        "hidden_tests": hidden,
        "test_deduplication": removed,
        "lcb_file": lcb_file,
    }, []


def split_problems(
    problems: Sequence[Mapping[str, Any]], *, dev_size: int = 10
) -> list[dict[str, Any]]:
    if not 0 <= dev_size <= len(problems):
        raise ValueError("dev_size must be between zero and the pool size")
    dev_ids = {
        problem["id"]
        for problem in sorted(problems, key=lambda p: (hashed_seed("split", p["id"]), p["id"]))[:dev_size]
    }
    return [{**problem, "split": "dev" if problem["id"] in dev_ids else "pilot_pool"} for problem in problems]


def build_problem_files(
    raw_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    pool_size: int = 160,
    dev_size: int = 10,
) -> dict[str, Any]:
    """Create versioned M1 outputs; retain legacy datasets and runs unchanged."""
    raw_dir = Path(raw_dir) if raw_dir is not None else data_dir("raw", "lcb")
    output_dir = Path(output_dir) if output_dir is not None else data_dir(PROBLEM_DIRECTORY)
    paths = [output_dir / name for name in ("problems.jsonl", "exclusions.jsonl", "summary.json", "test_deduplication.jsonl")]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite derived output: {path}")
    if pool_size <= 0 or not 0 <= dev_size <= pool_size:
        raise ValueError("Require a positive pool_size and 0 <= dev_size <= pool_size")
    files = sorted(raw_dir.glob("test*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No test*.jsonl files in {raw_dir}")

    pool: list[tuple[tuple[float, str], dict[str, Any]]] = []
    exclusions: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    seen: dict[str, str] = {}
    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    row = _loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid raw JSON at {path}:{line_number}: {exc}") from exc
                counts["raw_rows"] += 1
                if row.get("platform") == "leetcode":
                    counts["leetcode_rows"] += 1
                problem, failures = prepare_problem(row, path.name)
                if failures:
                    exclusions.extend(failures)
                    counts["ineligible_rows"] += 1
                    continue
                assert problem is not None
                problem_id = problem["id"]
                if problem_id in seen:
                    exclusions.append({"problem_id": problem_id, "stage": "m1_selection", "reason": "duplicate_problem_id", "lcb_file": path.name, "first_lcb_file": seen[problem_id]})
                    continue
                seen[problem_id] = path.name
                counts["eligible_unique_problems"] += 1
                release = datetime.fromisoformat(row["contest_date"])
                if release.tzinfo is None:
                    release = release.replace(tzinfo=timezone.utc)
                pool.append(((-release.timestamp(), problem_id), problem))
                pool.sort(key=lambda item: item[0])
                if len(pool) > pool_size:
                    _, dropped = pool.pop()
                    exclusions.append({"problem_id": dropped["id"], "stage": "m1_selection", "reason": "outside_recent_pool", "lcb_file": dropped["lcb_file"], "release_date": dropped["release_date"]})
    if len(pool) != pool_size:
        raise ValueError(f"Need {pool_size} eligible problems; found {len(pool)}")

    problems = split_problems([problem for _, problem in pool], dev_size=dev_size)
    hidden_counts = [len(problem["hidden_tests"]) for problem in problems]
    quartiles = statistics.quantiles(hidden_counts, n=4, method="inclusive") if len(hidden_counts) > 1 else hidden_counts * 3
    summary = {
        "dataset_version": DATASET_VERSION,
        "source_files": [path.name for path in files],
        "source_sha256": {path.name: sha256_file(path) for path in files},
        "counts": {**dict(counts), "selected_problems": len(problems), "exclusion_rows": len(exclusions)},
        "counts_by_reason": dict(sorted(Counter(row["reason"] for row in exclusions).items())),
        "split_difficulty_counts": {
            split: dict(sorted(Counter(problem["difficulty"] for problem in problems if problem["split"] == split).items()))
            for split in ("dev", "pilot_pool")
        },
        "release_date_range": {"min": min(p["release_date"] for p in problems), "max": max(p["release_date"] for p in problems)},
        "hidden_test_counts": {
            "min": min(hidden_counts), "q1": quartiles[0], "median": statistics.median(hidden_counts), "q3": quartiles[2], "max": max(hidden_counts),
            "quartile_method": "inclusive (linear interpolation)",
            "histogram": {str(n): count for n, count in sorted(Counter(hidden_counts).items())},
        },
        "test_deduplication": {
            "problems_with_repeated_hidden_pairs": sum(
                any(row["reason"] == "duplicate_hidden_pair" for row in p["test_deduplication"])
                for p in problems
            ),
            "removed_by_reason": dict(sorted(Counter(
                row["reason"] for p in problems for row in p["test_deduplication"]
            ).items())),
            "unique_hidden_tests": sum(hidden_counts),
        },
    }
    create_jsonl(paths[0], problems)
    create_jsonl(paths[1], exclusions)
    create_jsonl(paths[3], (
        {"problem_id": p["id"], "split": p["split"], **row}
        for p in problems for row in p["test_deduplication"]
    ))
    summary["problems_sha256"] = sha256_file(paths[0])
    create_json(paths[2], summary)
    return summary


def bind_run_dataset(run_dir: Path, split: str | None = None) -> dict:
    """Bind CLI stages to a dataset hash; never silently reuse a legacy run."""
    summary = json.loads(data_dir(PROBLEM_DIRECTORY, "summary.json").read_text())
    if summary.get("dataset_version") != DATASET_VERSION:
        raise ValueError("Rebuild the unique-test dataset with the problems command")
    if sha256_file(data_dir(PROBLEM_DIRECTORY, "problems.jsonl")) != summary["problems_sha256"]:
        raise ValueError("Derived problem file differs from its recorded dataset hash")
    path = run_dir / "dataset.json"
    identity = {name: summary[name] for name in ("dataset_version", "problems_sha256")}
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing.get(name) != value for name, value in identity.items()):
            raise ValueError("Run uses a different dataset; use a new run id")
        if split is not None and existing["split"] != split:
            raise ValueError("Run uses a different split; use a new run id")
        return existing
    if any(run_dir.glob("*.jsonl")):
        raise ValueError("Existing run has no dataset identity; use a new run id")
    if split is None:
        raise ValueError("Build the run before constructing contexts")
    identity["split"] = split
    create_json(path, identity)
    return identity
