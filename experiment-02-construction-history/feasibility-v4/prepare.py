"""Create-only public freeze for the prospectively fixed feasibility cohort.

The controller-held SHA256 of dataset.json is the external authentication root.
Without that digest, verification establishes consistency, not authenticity.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, fields
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import BinaryIO, Iterator

_BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BASE / "src"))

from exp02 import hard_dev
from exp02.common import create_json, create_jsonl, sha256_file
from exp02.problems import PublicProblem, public_view


RUN_ID = "feasibility-hard-v4"
DATASET_VERSION = "lcb-hard-reserve-feasibility-v4"
SPLIT = "feasibility"
_PINNED_BASELINE_SHA256 = "20c68fcb198cfaeb5a719b315e1f20096e5511fcda1153474b40e9d7a4aedfec"
_PINNED_ROSTER_SHA256 = "094fd88ccaf121aa2f67c7b8aa51d084a6a18cd480ecd76a2850a8c0a4619cae"
_PINNED_FILES = {
    "requirements.txt": "f98f7ab21458fd8127f31c8057944ce0525f41acb40c0c3164a4acffd7aacf78",
    "pyproject.toml": "1f0461ca8c6de90ffc1c78c78dc209b3996d301375dbf850e345611f3aee639e",
}
_PINNED_BUILD = {"tag": "v0.7.0", "commit": "620d2225cc436ab0b001e3200e590e3b286ef9ab"}
_PINNED_MODELS = {
    "qwen": {
        "hf_id": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "sha256": "74a0f6b8f046ca0875c51de459f82e22bf86f1be830691c0abe726aa4e0c2420",
        "size_bytes": 9786060704,
        "outtype": "q8_0",
        "llama_cpp_commit": _PINNED_BUILD["commit"],
        "text_only": True,
    },
    "ministral": {
        "hf_id": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "revision": "f6fae9795746f63c9be8344932f01275f3c63734",
        "sha256": "da9a3166f5ca6e93d5d655ecd623c4d26c961f379d1b9ce5b892b6db86f7505f",
        "size_bytes": 9028872032,
        "outtype": "q8_0",
        "llama_cpp_commit": _PINNED_BUILD["commit"],
        "text_only": True,
    },
}
_RUN_FILES = {"roster.json", "public_problems.jsonl", "dataset.json"}
_PUBLIC_FIELDS = {field.name for field in fields(PublicProblem)}
_RAW_FIELDS = {
    "question_id", "question_title", "question_content", "platform", "contest_date",
    "starter_code", "difficulty", "public_test_cases", "metadata",
}
_STRING_SPECIAL = re.compile(rb'["\\\x00-\x1f]')
_VALUE_SPECIAL = re.compile(rb'["{}\[\],\x00-\x20]')
_SPACE = re.compile(rb"[ \t\r\n]*")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _loads(value: bytes | str):
    return json.loads(value, parse_constant=hard_dev._reject_constant, object_pairs_hook=_pairs)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class _PublicProjectionStream:
    """Project JSONL objects while hashing, never materializing skipped values.

    In particular, arbitrarily long private strings and nested v2 hidden suites
    are skipped in bounded chunks, rather than decoded or retained as rows.
    """

    def __init__(self, handle: BinaryIO, *, chunk_size: int = 1024 * 1024):
        self.handle = handle
        self.chunk_size = chunk_size
        self.buffer = b""
        self.position = 0
        self.digest = hashlib.sha256()

    def _fill(self) -> bool:
        if self.position < len(self.buffer):
            return True
        self.buffer = self.handle.read(self.chunk_size)
        self.position = 0
        self.digest.update(self.buffer)
        return bool(self.buffer)

    def _peek(self) -> int | None:
        return self.buffer[self.position] if self._fill() else None

    def _space(self) -> None:
        while self._fill():
            self.position = _SPACE.match(self.buffer, self.position).end()
            if self.position < len(self.buffer):
                return

    def _take(self, expected: int) -> None:
        if self._peek() != expected:
            raise ValueError("Invalid source JSON object")
        self.position += 1

    def _string(self, keep: bool):
        self._take(34)
        pieces = [b'"'] if keep else None
        while self._fill():
            start = self.position
            match = _STRING_SPECIAL.search(self.buffer, start)
            end = match.start() if match else len(self.buffer)
            if keep:
                pieces.append(self.buffer[start:end])
            self.position = end
            if match is None:
                continue
            byte = self.buffer[self.position]
            self.position += 1
            if byte == 34:
                if keep:
                    pieces.append(b'"')
                    return _loads(b"".join(pieces))
                return None
            if byte != 92:
                raise ValueError("Unescaped control character in source JSON string")
            if not self._fill():
                break
            escaped = self.buffer[self.position:self.position + 1]
            self.position += 1
            if keep:
                pieces.extend((b"\\", escaped))
        raise ValueError("Unterminated source JSON string")

    def _skip_value(self) -> None:
        self._space()
        if self._peek() == 34:
            self._string(False)
            return
        depth = 0
        consumed = False
        while self._fill():
            match = _VALUE_SPECIAL.search(self.buffer, self.position)
            if match is None:
                consumed = True
                self.position = len(self.buffer)
                continue
            consumed = consumed or match.start() > self.position
            self.position = match.start()
            byte = self.buffer[self.position]
            if depth == 0 and (byte in (44, 125) or byte <= 32):
                if not consumed:
                    raise ValueError("Missing source JSON value")
                return
            if byte == 34:
                self._string(False)
            else:
                self.position += 1
                if byte in (123, 91):
                    depth += 1
                elif byte in (125, 93):
                    depth -= 1
                    if depth < 0:
                        raise ValueError("Unbalanced source JSON value")
                    if depth == 0:
                        return
            consumed = True
        raise ValueError("Unterminated source JSON value")

    def rows(self, wanted: set[str]) -> Iterator[dict]:
        self._space()
        while self._peek() is not None:
            self._take(123)
            row = {}
            seen = set()
            self._space()
            if self._peek() != 125:
                while True:
                    key = self._string(True)
                    if key in seen:
                        raise ValueError(f"Duplicate source JSON field: {key}")
                    seen.add(key)
                    self._space()
                    self._take(58)
                    self._space()
                    if key in wanted:
                        # These actual LCB/v2 projection columns are strings.
                        row[key] = self._string(True)
                    else:
                        self._skip_value()
                    self._space()
                    if self._peek() != 44:
                        break
                    self.position += 1
                    self._space()
            self._take(125)
            if self._peek() not in (None, 10, 13, 32, 9):
                raise ValueError("Source objects must be separated by whitespace")
            yield row
            self._space()


def _read_roster(root: Path) -> tuple[list[dict], bytes]:
    content = hard_dev._read(root / "roster.json")
    roster = _loads(content)
    if not isinstance(roster, list) or len(roster) != 30:
        raise ValueError("The fixed feasibility roster requires exactly 30 problems")
    if content != hard_dev._json_bytes(roster) or _sha(content) != _PINNED_ROSTER_SHA256:
        raise ValueError("Roster differs from authenticated reserve ranks 11 through 40")
    return roster, content


def _validate_public(row: object) -> None:
    if not isinstance(row, dict) or set(row) != _PUBLIC_FIELDS:
        raise ValueError("Public rows must contain exactly the PublicProblem allowlist")
    if any(not isinstance(row[key], str) or not row[key].strip() for key in _PUBLIC_FIELDS - {"visible_tests"}):
        raise ValueError("Public text fields must be nonempty strings")
    tests = row["visible_tests"]
    if not isinstance(tests, list) or any(
        not isinstance(test, dict) or set(test) != {"input", "output"}
        or any(not isinstance(value, str) for value in test.values())
        for test in tests
    ):
        raise ValueError("Visible tests must contain only string input/output pairs")


def _implementation_hashes() -> dict[str, str]:
    package = hard_dev._safe_path(_BASE / "src" / "exp02")
    paths = sorted(package.rglob("*.py"))
    result = {path.relative_to(_BASE).as_posix(): hard_dev._file_sha(path) for path in paths}
    for name, expected in _PINNED_FILES.items():
        actual = hard_dev._file_sha(_BASE / name)
        if actual != expected:
            raise ValueError(f"Current dependency pin differs: {name}")
        result[name] = actual
    for name in ("PROTOCOL.md", "prepare.py", "checkpoint_x.py"):
        relative = f"feasibility-v4/{name}"
        result[relative] = hard_dev._file_sha(_BASE / relative)
    return result


def _build_pin() -> dict:
    build = _loads(hard_dev._read(_BASE / "tools" / "llama_cpp_build.json"))
    actual = {key: build[key] for key in _PINNED_BUILD}
    if actual != _PINNED_BUILD:
        raise ValueError("Current llama.cpp source tag/commit differs from its pin")
    return actual


def _model_pins() -> dict:
    manifest = _loads(hard_dev._read(_BASE / "models" / "gguf_manifest.json"))
    if not isinstance(manifest, dict) or set(manifest) != set(_PINNED_MODELS):
        raise ValueError("Current model manifest differs from the two prescribed models")
    actual = {
        name: {key: manifest[name][key] for key in expected}
        for name, expected in _PINNED_MODELS.items()
    }
    if hard_dev._json_bytes(actual) != hard_dev._json_bytes(_PINNED_MODELS):
        raise ValueError("Current model identity or GGUF bytes differ from their pins")
    return actual


def _dataset(roster: list[dict], public_sha: str) -> dict:
    implementation = _implementation_hashes()
    return {
        "run_id": RUN_ID,
        "dataset_version": DATASET_VERSION,
        "split": SPLIT,
        "problem_ids": [row["id"] for row in roster],
        "roster_sha256": _PINNED_ROSTER_SHA256,
        "public_problems_sha256": public_sha,
        "protocol_sha256": implementation["feasibility-v4/PROTOCOL.md"],
        "implementation_sha256": implementation,
        "source": {
            **hard_dev._source_provenance(),
            "baseline_run_id": hard_dev.RUN_ID,
            "baseline_cohort_provenance_sha256": _PINNED_BASELINE_SHA256,
            "candidate_metadata_sha256": hard_dev._PINNED_CANDIDATES_SHA256,
            "reserve_ranks": [11, 40],
            "replacement": False,
        },
        "dependency_pins": {
            "python": "3.13.13",
            "requirements_sha256": _PINNED_FILES["requirements.txt"],
            "pyproject_sha256": _PINNED_FILES["pyproject.toml"],
            "llama_cpp": _build_pin(),
        },
        "model_pins": _model_pins(),
    }


def load_public(root: Path, *, expected_sha256: str | None = None) -> list[PublicProblem]:
    """Verify relocated public inputs against current code and optional trusted SHA.

    No raw source, old run, v2 dataset, model weights, or private suite is opened.
    A controller-supplied expected_sha256 authenticates dataset.json; omitting it
    checks internal consistency only and cannot authorize paid generation.
    """
    root = hard_dev._safe_path(root)
    if root.name != RUN_ID or root.parent.name != "runs" or not root.is_dir():
        raise ValueError(f"Expected an existing runs/{RUN_ID} directory")
    dataset_bytes = hard_dev._read(root / "dataset.json")
    dataset = _loads(dataset_bytes)
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
            raise ValueError("Expected dataset SHA256 must be 64 lowercase hexadecimal characters")
        if _sha(dataset_bytes) != expected_sha256:
            raise ValueError("Dataset differs from the controller-held SHA256")
    roster, _ = _read_roster(root)
    public_bytes = hard_dev._read(root / "public_problems.jsonl")
    rows = [_loads(line) for line in public_bytes.splitlines()]
    if len(rows) != 30:
        raise ValueError("The fixed feasibility cohort requires exactly 30 public rows")
    for row, metadata in zip(rows, roster):
        _validate_public(row)
        if row["id"] != metadata["id"] or row["title"] != metadata["title"]:
            raise ValueError("Public IDs/titles or their order differ from the fixed roster")
    if public_bytes != b"".join(hard_dev._jsonl_line(row) for row in rows):
        raise ValueError("Public rows do not use the frozen canonical JSONL encoding")
    expected = _dataset(roster, _sha(public_bytes))
    if dataset != expected or dataset_bytes != hard_dev._json_bytes(expected):
        raise ValueError("Dataset bindings or current protocol/implementation hashes differ")
    return [public_view(row) for row in rows]


def _baseline_roster() -> tuple[list[dict], list[dict]]:
    path = _BASE / "runs" / hard_dev.RUN_ID / "cohort_provenance.json"
    content = hard_dev._read(path)
    if _sha(content) != _PINNED_BASELINE_SHA256:
        raise ValueError("Baseline public cohort provenance differs from its pinned receipt")
    provenance = _loads(content)
    candidates = provenance["candidates"]
    hard_dev._validate_candidates(candidates)
    if provenance["source"] != hard_dev._source_provenance():
        raise ValueError("Baseline source provenance differs from the pinned source")
    if provenance["recipe_sha256"] != hard_dev._recipe_hashes():
        raise ValueError("Current original exp02 source differs from baseline source pins")
    roster = candidates[10:]
    if _sha(hard_dev._json_bytes(roster)) != _PINNED_ROSTER_SHA256:
        raise ValueError("Baseline ranks 11 through 40 differ from the fixed roster")
    return candidates, roster


def _prior_eligibility(candidates: list[dict]) -> None:
    """Authenticate original v2 IDs without decoding their hidden test arrays."""
    directory = _BASE / "data" / "problems-v2"
    summary_bytes = hard_dev._read(directory / "summary.json")
    if _sha(summary_bytes) != hard_dev._PINNED_SUMMARY_SHA256:
        raise ValueError("V2 summary differs from the pinned eligibility receipt")
    summary = _loads(summary_bytes)
    if (summary["dataset_version"] != "lcb-unique-v2"
            or summary["source_sha256"] != hard_dev._PINNED_SOURCE_SHA256
            or summary["source_files"] != sorted(hard_dev._PINNED_SOURCE_SHA256)
            or summary["problems_sha256"] != hard_dev._PINNED_V2_SHA256):
        raise ValueError("V2 source identity differs from the pinned release")
    ids = set()
    splits = Counter()
    with hard_dev._open_regular(directory / "problems.jsonl") as handle:
        stream = _PublicProjectionStream(handle)
        for row in stream.rows({"id", "split"}):
            problem_id = row["id"]
            if problem_id in ids:
                raise ValueError("Duplicate original v2 problem ID")
            ids.add(problem_id)
            splits[row["split"]] += 1
    if (stream.digest.hexdigest() != hard_dev._PINNED_V2_SHA256
            or len(ids) != 160 or splits != {"dev": 10, "pilot_pool": 150}):
        raise ValueError("Original v2 IDs differ from the pinned 160-problem dataset")
    exclusion_bytes = hard_dev._read(directory / "exclusions.jsonl")
    if _sha(exclusion_bytes) != hard_dev._PINNED_EXCLUSIONS_SHA256:
        raise ValueError("V2 exclusions differ from the pinned eligibility receipt")
    reserve = {}
    for line in exclusion_bytes.splitlines():
        row = _loads(line)
        if row["reason"] != "outside_recent_pool":
            continue
        problem_id, name = row["problem_id"], row["lcb_file"]
        if (row["stage"] != "m1_selection" or problem_id in ids or problem_id in reserve
                or name not in hard_dev._PINNED_SOURCE_SHA256):
            raise ValueError("Invalid or overlapping prior reserve eligibility")
        reserve[problem_id] = name
    if any(row["id"] in ids or reserve.get(row["id"]) != row["lcb_file"] for row in candidates):
        raise ValueError("Authenticated reserve overlaps v2 or lacks recorded prior eligibility")


def _project_public(raw: dict) -> dict:
    metadata = _loads(raw["metadata"])
    tests = _loads(raw["public_test_cases"])
    if not isinstance(metadata, dict) or not isinstance(tests, list):
        raise ValueError("Invalid public raw metadata or visible test list")
    # public_view preserves the input/output strings, including their JSON text;
    # it does not parse those strings into values or retain source test metadata.
    problem = public_view({
        "id": raw["question_id"],
        "title": raw["question_title"],
        "statement": raw["question_content"],
        "starter_code": raw["starter_code"],
        "func_name": metadata["func_name"],
        "visible_tests": tests,
    })
    row = asdict(problem)
    # asdict preserves tuples; the freeze stores the corresponding JSON array.
    row["visible_tests"] = list(row["visible_tests"])
    _validate_public(row)
    return row


def _public_rows(roster: list[dict]) -> list[dict]:
    raw_directory = hard_dev._safe_path(_BASE / "data" / "raw" / "lcb")
    if {path.name for path in raw_directory.glob("test*.jsonl")} != set(hard_dev._PINNED_SOURCE_SHA256):
        raise ValueError("Raw source file set differs from the pinned release")
    selected = {row["id"]: row for row in roster}
    public = {}
    selected_files = {row["lcb_file"] for row in roster}
    for name, expected_sha in sorted(hard_dev._PINNED_SOURCE_SHA256.items()):
        if name not in selected_files:
            if hard_dev._file_sha(raw_directory / name) != expected_sha:
                raise ValueError(f"Raw source differs from its pinned SHA256: {name}")
            continue
        with hard_dev._open_regular(raw_directory / name) as handle:
            stream = _PublicProjectionStream(handle)
            for raw in stream.rows(_RAW_FIELDS):
                problem_id = raw["question_id"]
                expected = selected.get(problem_id)
                if expected is None or expected["lcb_file"] != name:
                    continue
                if problem_id in public:
                    raise ValueError(f"Duplicate selected source ID: {problem_id}")
                actual = {
                    "id": problem_id, "title": raw["question_title"], "lcb_file": name,
                    "release_date": datetime.fromisoformat(raw["contest_date"]).date().isoformat(),
                    "difficulty": raw["difficulty"].lower(), "platform": raw["platform"],
                    "rank": expected["rank"], "selection_seed": expected["selection_seed"],
                }
                if actual != expected:
                    raise ValueError(f"Public source metadata differs from the ranked receipt: {problem_id}")
                public[problem_id] = _project_public(raw)
        if stream.digest.hexdigest() != expected_sha:
            raise ValueError(f"Raw source differs from its pinned SHA256: {name}")
    if set(public) != set(selected):
        raise ValueError("A fixed selected source row is missing; replacements are forbidden")
    return [public[row["id"]] for row in roster]


def prepare() -> Path:
    """Publish only the three public artifacts, never replacing an existing run."""
    base = hard_dev._safe_path(_BASE)
    root = hard_dev._safe_path(base / "runs" / RUN_ID)
    if os.path.lexists(root):
        raise FileExistsError(f"Refusing to overwrite an existing run: {root}")
    root.parent.mkdir(exist_ok=True)
    fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.path.lexists(root):
            raise FileExistsError(f"Refusing to overwrite an existing run: {root}")
        candidates, roster = _baseline_roster()
        _prior_eligibility(candidates)
        _implementation_hashes()
        rows = _public_rows(roster)
        public_sha = _sha(b"".join(hard_dev._jsonl_line(row) for row in rows))
        dataset = _dataset(roster, public_sha)
        with tempfile.TemporaryDirectory(prefix=f".{RUN_ID}.preparing-", dir=root.parent) as temporary:
            stage = Path(temporary)
            create_json(stage / "roster.json", roster)
            create_jsonl(stage / "public_problems.jsonl", rows)
            create_json(stage / "dataset.json", dataset)
            if {path.name for path in stage.iterdir()} != _RUN_FILES:
                raise ValueError("Unexpected file in public-only preparation stage")
            hard_dev._publish_directory(stage, root)
        return root
    finally:
        os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="verify the existing public-only run without raw/private data")
    parser.add_argument("--expect-sha256", metavar="SHA256", help="authenticate dataset.json against a controller-held digest (requires --verify)")
    args = parser.parse_args()
    if args.expect_sha256 is not None and not args.verify:
        parser.error("--expect-sha256 requires --verify")
    root = _BASE / "runs" / RUN_ID
    if args.verify:
        load_public(root, expected_sha256=args.expect_sha256)
        mode = "authenticated" if args.expect_sha256 else "internally consistent; no external authentication"
        print(f"Verified {mode}: {root}")
    else:
        root = prepare()
        print(root)
        print(f"dataset_sha256={sha256_file(root / 'dataset.json')}")


if __name__ == "__main__":
    main()
