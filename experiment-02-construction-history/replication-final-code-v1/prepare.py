"""Offline, create-only freeze of every original v2 pilot_pool hard.

Use the installed .venv interpreter with -I -B.  Verification needs only the
three public run inputs, the protocol, and the pinned installed source files;
it never opens historical runs, bulk problems, model weights, or private tests.
The controller-held dataset digest is mandatory for relocated verification.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

sys.dont_write_bytecode = True
_BASE = Path(os.path.abspath(__file__)).parent.parent
_STAGE = Path(os.path.abspath(__file__)).parent
RUN_ID = "replication-final-code-v1"
DATASET_VERSION = "lcb-v2-hard-replication-v1"
SPLIT = "replication"
N_PROBLEMS = 59
_V2_COUNTS = {("dev", "hard"): 2, ("dev", "medium"): 8, ("pilot_pool", "hard"): 59, ("pilot_pool", "medium"): 91}
_ATTEMPT_EVENTS = 330
_N_EXPOSED = 50
_PUBLIC_FIELDS = {"id", "title", "statement", "starter_code", "func_name", "visible_tests"}
_ROSTER_FIELDS = {"id", "title", "split", "difficulty", "lcb_file"}
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[1-9][0-9]*\Z")

# These are original installed sources, not generated release files.  Authenticate
# them before importing even the controller's legacy streaming projection helper.
IMPLEMENTATION_SHA256 = {
    "src/exp02/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/exp02/_sandbox_child.py": "84f53b505824e939b4e81cc8c49cc5b14df938757625f6ce4db637cb9b9ec097",
    "src/exp02/analysis.py": "e09f5ed00afb617fc5bea962ed85bd38e117370fe9647968fa5bf082d8bcfd3a",
    "src/exp02/benchmark.py": "4ec67ad4f3d30a5e6b7536bdbc387edd397570fec34a1fd999de48c1957119cf",
    "src/exp02/bpool.py": "2bf46c95c121c2d67f816d118ede7d8a8df9a874402bd6187bf6688e4dc37b2d",
    "src/exp02/build_loop.py": "0617faf6f356885c79b060bb4375ef1d7fae084eddb565ca1c9720afe82ac0a7",
    "src/exp02/chat.py": "d762fe85afeb8236747054fb4152f9febbfcc8560a4051d855c8281c11b665f1",
    "src/exp02/cli.py": "c1eb02f2683558d5ddf8ea7b71912e83fe1c7e18c2c17d8ec5cb6b20130785ed",
    "src/exp02/common.py": "ded8db998a6fe4f90d3dd500c8e83b7be925235fc9c811bf204a65b65573c084",
    "src/exp02/contexts.py": "8fa89059d07fb13253904e9ec2266a26845f0c0994d773fd804e6f3f7c150332",
    "src/exp02/curve.py": "dd709651cf9cf6850ec1e3a71371ebdef0306b232f05905ac1f8cd50fa7f01f0",
    "src/exp02/hard_dev.py": "6357f5b044feefe4f30a6313c1758cf30687d56953046a68ed332f8aba8f1a13",
    "src/exp02/hard_plan.py": "6a6f24c708e821e624addc65a04f6544f47b2a56c06cec789f845cde43f0e792",
    "src/exp02/hard_rehearsal.py": "44609c2a74050726d74a7d0e27730439567ba61aa7f2d6805c8a11b87fe54ea1",
    "src/exp02/hard_scoring.py": "99c2387a8dd5d86a1fe103b93796e1e2c057bdcbf246c1423b6048be46009f69",
    "src/exp02/llm_server.py": "21acdbaaeb6565c994891904271dc063a311f95101c4e65b1ce8826257278813",
    "src/exp02/manifest.py": "073d4d5d5bcd976af4c9c38a6ca48330cbf40e39cb78c666fd5059c191b08886",
    "src/exp02/normalize.py": "118f87f1048cef5b215d06090f711a61f6c5113c8f4a6e0991765656944744be",
    "src/exp02/problems.py": "654e40b6a67ea899d32ef69fcdfc23c0ba2d646c86cc78b4c99dd615c3d19233",
    "src/exp02/prompts.py": "8315d05ef0f4e20da8bcaf212b8b5263de9105bae8dc7d9e6982e054b09b8f77",
    "src/exp02/protocol.py": "ce5bcb6e86f0575ac0030d3cf5b033ab7c386ff7a3e253b17b8fedb5cc1d9593",
    "src/exp02/rehearsal.py": "c7ea32b6067d72bec5dafcddcd98d95231d1f30bfde6e3cf4b30c20f36f3cd35",
    "src/exp02/sandbox.py": "1245564db237d56162722c268ca36b186562369e5d6579356a8600f13ecc1fe9",
    "src/exp02/scorer.py": "1a92cd9e06a801ee32bc472eff43bb8b7e8c615b7e2c2e0fea899e901fe6c4f8",
    "src/exp02/thermal.py": "14c3dd79726c728e30b13bcbc74d97c93d5481798c54dcea1529f4330d9ec1c2",
    "feasibility-v4/prepare.py": "219dbe0d89d4527082ba51b0cf30108779466e56941baf954019ceee967145eb",
    "feasibility-v4/checkpoint_x.py": "98b70723d9ce39a20040cee989f18a2cbeb4b0f69b5dc388884898a389d69008",
    "pyproject.toml": "1f0461ca8c6de90ffc1c78c78dc209b3996d301375dbf850e345611f3aee639e",
    "requirements.txt": "f98f7ab21458fd8127f31c8057944ce0525f41acb40c0c3164a4acffd7aacf78",
    "models/gguf_manifest.json": "4c27b5fdc6a082616e62cb4370475eabdeee5b4a4ca8528a850f0966e2e0959a",
}
SUMMARY_SHA256 = "5d6d51cf2e82e3f18492aca52d5411dd26592875fc129f577c97b095c4be2e76"
V2_SHA256 = "10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20"
RAW_SHA256 = {
    "test.jsonl": "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f",
    "test2.jsonl": "095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3",
    "test3.jsonl": "28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79",
    "test4.jsonl": "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da",
    "test5.jsonl": "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214",
    "test6.jsonl": "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
}
BUILD_PIN = {"tag": "v0.7.0", "commit": "620d2225cc436ab0b001e3200e590e3b286ef9ab"}
_VERIFY_TREE = "phase1-final-code-ops-v2-verification-20261205T040853Z"
EXPOSURE_INVENTORY_SHA256 = {
    "runs": "b48559f88f747e6bea05b9e3c870ded87aed7d7b4b1fdafa11120a507dd45946",
    "feasibility-v4": "0e61b62f5c1d51cf8d0022a72cb039e982bb33841a5cf6383603a88462fe1c0a",
    "phase1-final-code-v1": "ac84094edf3e3e4b2aa66dfa1aee7801f1afe1fdc7b4386b83d5e1a76245ae5e",
    "phase1-explanation-v1": "a5b48f02926018da33c668d2b9d5d6c65ef712b3614193d4a4a0fb2695e21ea3",
    "phase1-final-code-ops-v2": "f7e4f4fe88b0fabe21bca66642c0250ee85b7707d951dcac3ed33d02f1d588d0",
    "phase1-final-code-review-v1": "1d1c7a611b7dfc17969defdbd8b3347f7d086745de665c9e945e851f4202f75f",
    _VERIFY_TREE: "73b81cc72c2a9566118863ac31a712df02bf8171ce33f68c7d6d894ce578aa68",
}
# Every historical generation, grade, pool, context and score JSONL is scanned
# independently.  Only the identifier column (or attempts.record.problem_id)
# is decoded, never code, N, grades, score values, or other outcome fields.
EXPOSURE_SHA256 = {
    "runs/dev-baseline-probe-fp32-v2/contexts.jsonl": "9c735468b3a08c7dc62d71f9c1073655dab2af6af9c5386f9a08d9c3b3228388",
    "runs/dev-baseline-probe-fp32-v2/items.jsonl": "92c4457b37b853348372a4337e221305b419dd495751568083c4040079d4b982",
    "runs/dev-baseline-probe-fp32-v2/scores_d.jsonl": "080d700d292ada1ee1288e1864a1363ebeffe5e453b88a94e071d1282a6dc70b",
    "runs/dev-baseline-probe-v1/contexts.jsonl": "9c735468b3a08c7dc62d71f9c1073655dab2af6af9c5386f9a08d9c3b3228388",
    "runs/dev-baseline-probe-v1/items.jsonl": "92c4457b37b853348372a4337e221305b419dd495751568083c4040079d4b982",
    "runs/dev-baseline-probe-v1/scores_d.jsonl": "304b06db83c8dda87ac03d93e705a2c2c08483c5f56222f94029afe462814549",
    "runs/dev-gen-v1/transcripts.jsonl": "65e91eca95717f2191cc67448a90245266432b9e9f0b36052fe3bf7750104acb",
    "runs/dev-hard-v3/a_grades.jsonl": "d2ec37eda1754cbb49fed654dd148a6daabd16afd49973846c50430380d07f8b",
    "runs/dev-hard-v3/b_grades.jsonl": "03fc4e67b1c1a6244a18c631995a9507b7e7a378f48366765072c7d341ea4d10",
    "runs/dev-hard-v3/bpool-ministral.jsonl": "f72a173458e9e900183acc36c07bde835f4f4b385b738d9ac1b67ab646e534d8",
    "runs/dev-hard-v3/bpool-qwen.jsonl": "2675c6086adac4bda021cdb30d546ca171831a01ab893bedb95f5f41cc826c4a",
    "runs/dev-hard-v3/contexts.jsonl": "ff709dc1fb10ed418d7ac11eb9b25ca28cdeef72787dfcdd5f88451576aeb021",
    "runs/dev-hard-v3/hidden_runs.jsonl": "b6ae43c0a7978dc99db231550f76c5461a223881737b76f393c2d9067e376427",
    "runs/dev-hard-v3/items.jsonl": "623e293ba4789ff28aac0b74811c27ee6f76776ea8bc9945b2bd2e5889d1364c",
    "runs/dev-hard-v3/public_problems.jsonl": "2c0c3101ef7e450d20048cc2229c76380190db061a41c19222ed06d48c207add",
    "runs/dev-hard-v3/scores_a.jsonl": "9ccf34268759a6a46c7fea0b8973f73c258a8d27343c7d63de00a002a5eb13b8",
    "runs/dev-hard-v3/scores_b.jsonl": "acbf2fdb00e1591615c3c3c541d083a93dea77d70af98fba93671e023dcc6121",
    "runs/dev-hard-v3/scores_d.jsonl": "97a478fec79f14a1e8f3250c8abde2907a718a28c9b302d30a0de6ba8f6b550e",
    "runs/dev-hard-v3/transcripts.jsonl": "21bf2ea5c6d7be5b5c26e9df4d30c04cb11a2cc315fcaba3adcd10f38b569d9c",
    "runs/dev-rehearsal-v2/bpool.jsonl": "b41403ab979fe763a1022f882a910ae534859bafc08a5aecf9d0a50cf963948a",
    "runs/dev-rehearsal-v2/hidden_runs.jsonl": "2ffe08be92dc9075da6d6f24ff0dfead10f370d5a5f15e499418116345b746ce",
    "runs/dev-rehearsal-v2/items.jsonl": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "runs/dev-rehearsal-v2/screen_exclusions.jsonl": "8376e8f55f1e73f83bc53aa156ee0f7698ddcf3104f860e0477e882a35f3bb38",
    "runs/dev-rehearsal-v2/transcripts.jsonl": "84c3219f5a202d5503e1d9b52f037c41dbf477170b0caffee30e5c69b77e3796",
    "runs/feasibility-hard-v4-b/attempts-ministral.jsonl": "9bd073211fb3551148399ff0f4f500ce0a342de063c84d721ce7abd28c237909",
    "runs/feasibility-hard-v4-b/attempts-qwen.jsonl": "77a979477dae281a8a2b356f1a2f53d5c9849a62c297f2ea7efe5627c74cbc1f",
    "runs/feasibility-hard-v4-b/bpool-ministral.jsonl": "2873ed98cd853b29dd47353ca734e49dcb5cda2b31b5eab6aead48fb9545fa23",
    "runs/feasibility-hard-v4-b/bpool-qwen.jsonl": "91b63ee424a560aa101f5e68ad06d5b9962cd41dc4c8e146578091fefc72dabb",
    "runs/feasibility-hard-v4-checkpoint-ab/scores_ab.jsonl": "ba3ff95014fb2dd6d64a6d59f90f77d75fc415e693ef0f7e09257dfd390287ca",
    "runs/feasibility-hard-v4-checkpoint-ab/scores_ab.partial.jsonl": "ba3ff95014fb2dd6d64a6d59f90f77d75fc415e693ef0f7e09257dfd390287ca",
    "runs/feasibility-hard-v4-checkpoint-d/scores_d.jsonl": "d3a3eaa4d71f18c6c9edefc313e7824a62d7a7523e1d5c5fff9ef9c50cf491ca",
    "runs/feasibility-hard-v4-checkpoint-d/scores_d.partial.jsonl": "d3a3eaa4d71f18c6c9edefc313e7824a62d7a7523e1d5c5fff9ef9c50cf491ca",
    "runs/feasibility-hard-v4-scoring/contexts.jsonl": "82dfe8b62c635031d7e5aaf2c4554d40d6aa389ad0d7732a4829bd24b6b320d3",
    "runs/feasibility-hard-v4/public_problems.jsonl": "062495cf601793ac716b086c786f35295128b3a09607548496acbafe3a45ddc2",
    "runs/feasibility-hard-v4/transcripts.jsonl": "cb5d3be507fd28aca47231015d9a0258f0b78deb78abdd11ac71e1cc8ea1a9a7",
    "phase1-final-code-v1/preview/contexts.jsonl": "d1aca03a72b6a0fb301f58056f364842128ac0be82210b24671719f2d4547228",
    f"{_VERIFY_TREE}/phase1-final-code-v1/preview/contexts.jsonl": "d1aca03a72b6a0fb301f58056f364842128ac0be82210b24671719f2d4547228",
    f"{_VERIFY_TREE}/runs/feasibility-hard-v4-checkpoint-ab/scores_ab.jsonl": "ba3ff95014fb2dd6d64a6d59f90f77d75fc415e693ef0f7e09257dfd390287ca",
    f"{_VERIFY_TREE}/runs/feasibility-hard-v4-scoring/contexts.jsonl": "82dfe8b62c635031d7e5aaf2c4554d40d6aa389ad0d7732a4829bd24b6b320d3",
    f"{_VERIFY_TREE}/runs/feasibility-hard-v4/public_problems.jsonl": "062495cf601793ac716b086c786f35295128b3a09607548496acbafe3a45ddc2",
    f"{_VERIFY_TREE}/runs/phase1-final-code-v1/scores.jsonl": "77c5ecd0c339f675a85910ee6dc7e834e640dc1e77424788bc1beadcb98a76ac",
}
# These public metadata documents also carry identifier lists.  The metadata-only
# scanner descends only through named metadata containers, skipping score/N/code.
METADATA_SHA256 = {
    "phase1-explanation-v1/preview/audit.json": "42e1e633efb1a983d3fb1f648c34dea82f502275dc271011ed55574fdc6c0034",
    "phase1-explanation-v1/masks/part-1.json": "59e5e2a7cd87f9180b3bbae587ef25c117cb679120d4b1ffdaa37ea2d55c7fb8",
    "phase1-explanation-v1/masks/part-2.json": "e230373f76a107a17af04610c55b4759e3c037168927836e2cd80679a664e855",
    "phase1-final-code-v1/preview/audit.json": "e2f5fe7f98c7ad8fc1bef1d7485d36bab29923a3245e69045f06ff6f5d006ace",
    "phase1-final-code-review-v1/result.json": "afccd5dabc270a7816fb9992434c27f98b81d833da3ed518a114291fb8994357",
    f"{_VERIFY_TREE}/phase1-explanation-v1/preview/audit.json": "42e1e633efb1a983d3fb1f648c34dea82f502275dc271011ed55574fdc6c0034",
    f"{_VERIFY_TREE}/phase1-explanation-v1/masks/part-1.json": "59e5e2a7cd87f9180b3bbae587ef25c117cb679120d4b1ffdaa37ea2d55c7fb8",
    f"{_VERIFY_TREE}/phase1-explanation-v1/masks/part-2.json": "e230373f76a107a17af04610c55b4759e3c037168927836e2cd80679a664e855",
    f"{_VERIFY_TREE}/phase1-final-code-v1/preview/audit.json": "e2f5fe7f98c7ad8fc1bef1d7485d36bab29923a3245e69045f06ff6f5d006ace",
}


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _jsonl_line(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


def _loads(content):
    return json.loads(content, object_pairs_hook=_pairs, parse_constant=_reject_constant)


def _safe_path(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlinks are forbidden in authenticated input paths")
    return path


@contextmanager
def _open_regular(path: Path):
    fd = os.open(_safe_path(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular authenticated input")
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


def _implementation_hashes() -> dict[str, str]:
    package = _safe_path(_BASE / "src" / "exp02")
    actual_paths = {p.relative_to(_BASE).as_posix() for p in package.rglob("*.py")}
    expected_paths = {p for p in IMPLEMENTATION_SHA256 if p.startswith("src/exp02/")}
    if actual_paths != expected_paths:
        raise ValueError("Installed exp02 Python source inventory differs from its pin")
    for name, expected in IMPLEMENTATION_SHA256.items():
        if _file_sha(_BASE / name) != expected:
            raise ValueError(f"Installed original source/static pin differs: {name}")
    return dict(IMPLEMENTATION_SHA256)


_implementation_hashes()


class _PinnedSourceLoader(importlib.abc.Loader):
    """Execute authenticated source, never a pre-existing bytecode cache."""
    def __init__(self, path: Path):
        self.path = path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        content = _read(self.path)
        relative = self.path.relative_to(_BASE).as_posix()
        if _sha(content) != IMPLEMENTATION_SHA256[relative]:
            raise ValueError(f"Source changed before import: {relative}")
        exec(compile(content, str(self.path), "exec", dont_inherit=True), module.__dict__)


class _PinnedSourceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "exp02" and not fullname.startswith("exp02."):
            return None
        relative = "src/exp02/__init__.py" if fullname == "exp02" else f"src/{fullname.replace('.', '/')}.py"
        if relative not in IMPLEMENTATION_SHA256:
            raise ImportError(f"Unpinned exp02 module: {fullname}")
        source = _BASE / relative
        return importlib.util.spec_from_file_location(
            fullname, source, loader=_PinnedSourceLoader(source),
            submodule_search_locations=[str(source.parent)] if fullname == "exp02" else None,
        )


for _name, _module in tuple(sys.modules.items()):
    if _name == "exp02" or _name.startswith("exp02."):
        _origin = getattr(_module, "__file__", None)
        if _origin is None or _safe_path(Path(_origin)) != _BASE / ("src/exp02/__init__.py" if _name == "exp02" else f"src/{_name.replace('.', '/')}.py"):
            raise ImportError("An unrelated exp02 package was already imported")
sys.meta_path.insert(0, _PinnedSourceFinder())

from exp02 import hard_dev
from exp02.problems import PublicProblem, public_view

_legacy_path = _BASE / "feasibility-v4" / "prepare.py"
_legacy_spec = importlib.util.spec_from_file_location("_replication_pinned_legacy_prepare", _legacy_path)
_legacy = importlib.util.module_from_spec(_legacy_spec)
_legacy_source = _read(_legacy_path)
if _sha(_legacy_source) != IMPLEMENTATION_SHA256["feasibility-v4/prepare.py"]:
    raise ValueError("Legacy projection helper changed before import")
exec(compile(_legacy_source, str(_legacy_path), "exec", dont_inherit=True), _legacy.__dict__)
_PublicProjectionStream = _legacy._PublicProjectionStream
MODEL_PINS = _legacy._PINNED_MODELS


def _identifier(value: object) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError("Malformed public problem identifier")
    return value


def _ids(values: object) -> list[str]:
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise ValueError("Expected a sorted problem identifier list")
    for value in values:
        _identifier(value)
    if values != sorted(set(values)):
        raise ValueError("Problem identifiers must be unique and lexicographically ordered")
    return values


def _select_roster(directory: Path) -> list[dict]:
    # Hash summary bytes without decoding its hidden-count statistics.
    if _file_sha(directory / "summary.json") != SUMMARY_SHA256:
        raise ValueError("Original v2 summary differs from its fixed pin")
    selected, seen, splits = [], set(), Counter()
    wanted = {"id", "split", "difficulty", "lcb_file", "title"}
    with _open_regular(directory / "problems.jsonl") as handle:
        stream = _PublicProjectionStream(handle)
        for row in stream.rows(wanted):
            if set(row) != wanted:
                raise ValueError("Missing original v2 public selection metadata")
            pid = _identifier(row["id"])
            if pid in seen:
                raise ValueError("Duplicate original v2 problem identifier")
            seen.add(pid)
            if row["split"] not in {"dev", "pilot_pool"} or row["difficulty"] not in {"medium", "hard"}:
                raise ValueError("Unrecognized original v2 membership metadata")
            if row["lcb_file"] not in RAW_SHA256 or not row["title"].strip():
                raise ValueError("Malformed original v2 public provenance")
            splits[(row["split"], row["difficulty"])] += 1
            if row["split"] == "pilot_pool" and row["difficulty"] == "hard":
                selected.append(row)
    if stream.digest.hexdigest() != V2_SHA256:
        raise ValueError("Original v2 bulk bytes differ from their fixed pin")
    if splits != _V2_COUNTS:
        raise ValueError("Original v2 membership differs; substitutes are forbidden")
    selected.sort(key=lambda row: row["id"])
    _validate_roster(selected)
    return selected


def _validate_roster(roster: object) -> None:
    if not isinstance(roster, list) or len(roster) != N_PROBLEMS:
        raise ValueError("Exactly all 59 original v2 pilot_pool hards are required")
    for row in roster:
        if not isinstance(row, dict) or set(row) != _ROSTER_FIELDS:
            raise ValueError("Roster must contain exactly public membership metadata")
        if row["split"] != "pilot_pool" or row["difficulty"] != "hard" or not isinstance(row["lcb_file"], str) or row["lcb_file"] not in RAW_SHA256:
            raise ValueError("Roster contains an ineligible or substituted problem")
        if not isinstance(row["title"], str) or not row["title"].strip():
            raise ValueError("Roster title is missing")
    _ids([row["id"] for row in roster])


class _IdentifierMetadataStream(_PublicProjectionStream):
    """Decode identifiers only through an explicit metadata-container allowlist."""
    _CONTAINERS = {"record", "examples", "rows", "units", "incumbents", "histories", "analysis", "design", "coverage", "provenance", "problems", "pairs", "cells", "by_problem"}

    def identifiers(self, *, containers: set[str] | None = None):
        result, count = set(), 0
        allowed = self._CONTAINERS if containers is None else containers

        def value(parent=None):
            nonlocal count
            self._space()
            byte = self._peek()
            if byte == 123:
                self._take(123)
                seen = set()
                self._space()
                if self._peek() != 125:
                    while True:
                        key = self._string(True)
                        if key in seen:
                            raise ValueError("Duplicate identifier metadata field")
                        seen.add(key)
                        self._space()
                        self._take(58)
                        self._space()
                        if key == "problem_id":
                            if containers == {"record"} and parent != "record":
                                raise ValueError("B attempt identity must be nested in record")
                            result.add(_identifier(self._string(True)))
                            count += 1
                        elif key == "problem_ids":
                            self._take(91)
                            self._space()
                            if self._peek() != 93:
                                while True:
                                    result.add(_identifier(self._string(True)))
                                    count += 1
                                    self._space()
                                    if self._peek() != 44:
                                        break
                                    self.position += 1
                                    self._space()
                            self._take(93)
                        elif key in allowed:
                            value(key)
                        elif parent in {"histories", "by_problem"}:
                            # Public history maps use either a bare problem ID or
                            # the original source|problem|loop composite identity.
                            match = re.fullmatch(r"(?:qwen\|)?([1-9][0-9]*)(?:\|0)?", key)
                            if match is None:
                                raise ValueError("Ambiguous public history-map identifier")
                            result.add(match[1])
                            count += 1
                            self._skip_value()
                        else:
                            self._skip_value()
                        self._space()
                        if self._peek() != 44:
                            break
                        self.position += 1
                        self._space()
                self._take(125)
            elif byte == 91:
                self._take(91)
                self._space()
                if self._peek() != 93:
                    while True:
                        value(parent)
                        self._space()
                        if self._peek() != 44:
                            break
                        self.position += 1
                        self._space()
                self._take(93)
            else:
                self._skip_value()

        self._space()
        records = 0
        while self._peek() is not None:
            if self._peek() != 123:
                raise ValueError("Expected an identifier metadata object")
            before = count
            value()
            if self._peek() not in (None, 9, 10, 13, 32):
                raise ValueError("Metadata objects must be whitespace-separated")
            records += 1
            if containers == {"record"} and count != before + 1:
                raise ValueError("Each B attempt must expose exactly record.problem_id")
            self._space()
        return sorted(result), records


def _inventory(base: Path, relative: str) -> list[str]:
    root = _safe_path(base / relative)
    if not root.is_dir():
        raise ValueError(f"Missing recorded exposure root: {relative}")
    paths = []
    for path in root.rglob("*"):
        if {"tests", "__pycache__", ".pytest_cache"}.intersection(path.parts):
            continue
        _safe_path(path)
        if path.is_file():
            paths.append(path.relative_to(base).as_posix())
    return sorted(paths)


def _audit_exposure(base: Path, selected_ids: list[str]) -> dict:
    # An unfamiliar sibling study/run root is not evidence of non-exposure.
    known = set(EXPOSURE_INVENTORY_SHA256) | {RUN_ID, "data", "models", "src", "scripts", "tools", "tests", ".venv", ".pytest_cache", "__pycache__"}
    for path in base.iterdir():
        if not path.is_dir() or path.name in known:
            continue
        raise ValueError(f"Unrecognized prior-data root requires an independent audit: {path.name}")
    expected_runs = {path.split("/")[1] for path in EXPOSURE_SHA256 if path.startswith("runs/")}
    actual_runs = {path.name for path in (base / "runs").iterdir() if path.is_dir()}
    if actual_runs != expected_runs:
        raise ValueError("An unrecognized or missing historical run requires an independent exposure audit")
    for relative, expected in EXPOSURE_INVENTORY_SHA256.items():
        if _sha(_json_bytes(_inventory(base, relative))) != expected:
            raise ValueError(f"Changed or unrecognized recorded exposure inventory: {relative}")
    sources, exposed = [], set()
    for relative, expected in sorted((EXPOSURE_SHA256 | METADATA_SHA256).items()):
        with _open_regular(base / relative) as handle:
            if relative in METADATA_SHA256 or Path(relative).name.startswith("attempts-"):
                stream = _IdentifierMetadataStream(handle)
                ids, records = stream.identifiers(containers={"record"} if Path(relative).name.startswith("attempts-") else None)
            else:
                field = "id" if Path(relative).name == "public_problems.jsonl" else "problem_id"
                stream = _PublicProjectionStream(handle)
                found, records = set(), 0
                for row in stream.rows({field}):
                    if set(row) != {field}:
                        raise ValueError(f"Missing prior-exposure identifier: {relative}")
                    found.add(_identifier(row[field]))
                    records += 1
                ids = sorted(found)
        if stream.digest.hexdigest() != expected:
            raise ValueError(f"Prior exposure source differs from its fixed pin: {relative}")
        if not ids and expected != _sha(b""):
            raise ValueError(f"Ambiguous source without identifier evidence: {relative}")
        if Path(relative).name.startswith("attempts-") and records != _ATTEMPT_EVENTS:
            raise ValueError("The historical B ledger must include all 330 nested attempt events")
        exposed.update(ids)
        sources.append({"path": relative, "sha256": expected, "records": records, "problem_ids": ids})
    overlap = sorted(exposed.intersection(selected_ids))
    if overlap:
        raise ValueError(f"Replication membership overlaps recorded prior exposure: {', '.join(overlap)}")
    if len(exposed) != _N_EXPOSED:
        raise ValueError("Recorded exposure identifier coverage differs from the independent audit")
    return {
        "schema": "replication-exposure-audit-v1",
        "method": "pinned identifier-only independent generation/scoring and public-metadata projection",
        "inventory_sha256": dict(EXPOSURE_INVENTORY_SHA256),
        "sources": sources,
        "problem_ids": sorted(exposed),
        "overlap": [],
        "unknown_external_usage_or_training": "unknown",
    }


def _validate_audit(audit: object, selected_ids: list[str]) -> None:
    keys = {"schema", "method", "inventory_sha256", "sources", "problem_ids", "overlap", "unknown_external_usage_or_training"}
    if not isinstance(audit, dict) or set(audit) != keys:
        raise ValueError("Missing or malformed recorded exposure audit")
    if audit["schema"] != "replication-exposure-audit-v1" or audit["method"] != "pinned identifier-only independent generation/scoring and public-metadata projection":
        raise ValueError("Unrecognized exposure audit method")
    if audit["inventory_sha256"] != EXPOSURE_INVENTORY_SHA256 or audit["unknown_external_usage_or_training"] != "unknown" or audit["overlap"] != []:
        raise ValueError("Exposure audit provenance differs or claims unknown external usage")
    expected = EXPOSURE_SHA256 | METADATA_SHA256
    if not isinstance(audit["sources"], list) or len(audit["sources"]) != len(expected):
        raise ValueError("Exposure audit source coverage is incomplete")
    exposed = set()
    paths = []
    for source in audit["sources"]:
        if not isinstance(source, dict) or set(source) != {"path", "sha256", "records", "problem_ids"}:
            raise ValueError("Malformed exposure source receipt")
        path = source["path"]
        if not isinstance(path, str) or expected.get(path) != source["sha256"]:
            raise ValueError("Unrecognized exposure source receipt")
        if type(source["records"]) is not int or source["records"] < 0:
            raise ValueError("Malformed exposure source record count")
        ids = _ids(source["problem_ids"])
        if not ids and source["sha256"] != _sha(b"") or bool(ids) != bool(source["records"]):
            raise ValueError("Missing recorded exposure identifier evidence")
        if Path(path).name.startswith("attempts-") and source["records"] != _ATTEMPT_EVENTS:
            raise ValueError("Missing nested B attempt events")
        exposed.update(ids)
        paths.append(path)
    if paths != sorted(expected) or _ids(audit["problem_ids"]) != sorted(exposed) or len(exposed) != _N_EXPOSED or exposed.intersection(selected_ids):
        raise ValueError("Exposure membership is ambiguous, changed, or overlaps the replication")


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


def _public_rows(directory: Path, roster: list[dict]) -> list[dict]:
    directory = _safe_path(directory)
    if {p.name for p in directory.glob("test*.jsonl")} != set(RAW_SHA256):
        raise ValueError("Raw source file set differs from the fixed release")
    selected = {row["id"]: row for row in roster}
    public = {}
    for name, expected in sorted(RAW_SHA256.items()):
        with _open_regular(directory / name) as handle:
            stream = _PublicProjectionStream(handle)
            for raw in stream.rows(_legacy._RAW_FIELDS):
                if set(raw) != _legacy._RAW_FIELDS:
                    raise ValueError("Missing raw public projection fields")
                pid = raw["question_id"]
                member = selected.get(pid)
                if member is None:
                    continue
                if pid in public or member["lcb_file"] != name:
                    raise ValueError("Duplicate or ambiguous selected raw source identity")
                if raw["question_title"] != member["title"] or raw["difficulty"].lower() != "hard" or raw["platform"] != "leetcode":
                    raise ValueError("Raw public metadata disagrees with original v2 membership")
                row = _legacy._project_public(raw)
                _validate_public(row)
                public[pid] = row
        if stream.digest.hexdigest() != expected:
            raise ValueError(f"Raw source differs from its fixed pin: {name}")
    if set(public) != set(selected):
        raise ValueError("A selected public source row is missing; no replacements are permitted")
    return [public[row["id"]] for row in roster]


def _runtime_pins() -> tuple[dict, dict]:
    if sys.version_info[:3] != (3, 13, 13):
        raise ValueError("Use the pinned installed Python 3.13.13 .venv interpreter")
    # Bind source identity, not host-specific flags, binary paths, or metadata bytes.
    build = _loads(_read(_BASE / "tools" / "llama_cpp_build.json"))
    if not isinstance(build, dict) or {key: build.get(key) for key in BUILD_PIN} != BUILD_PIN:
        raise ValueError("Installed llama.cpp source tag/commit differs from its pin")
    manifest = _loads(_read(_BASE / "models" / "gguf_manifest.json"))
    if not isinstance(manifest, dict) or set(manifest) != set(MODEL_PINS):
        raise ValueError("Installed public model manifest differs from its pin")
    actual = {}
    for name, expected in MODEL_PINS.items():
        if not isinstance(manifest[name], dict):
            raise ValueError("Malformed public model identity")
        actual[name] = {key: manifest[name].get(key) for key in expected}
    if _json_bytes(actual) != _json_bytes(MODEL_PINS):
        raise ValueError("Installed model identities differ from the prescribed Q8 artifacts")
    return {
        "python": "3.13.13",
        "requirements_sha256": IMPLEMENTATION_SHA256["requirements.txt"],
        "pyproject_sha256": IMPLEMENTATION_SHA256["pyproject.toml"],
        "llama_cpp": dict(BUILD_PIN),
    }, actual


def _dataset(roster: list[dict], roster_sha: str, public_sha: str, audit: dict) -> dict:
    dependency, models = _runtime_pins()
    return {
        "run_id": RUN_ID,
        "dataset_version": DATASET_VERSION,
        "split": SPLIT,
        "problem_ids": [row["id"] for row in roster],
        "roster_sha256": roster_sha,
        "public_problems_sha256": public_sha,
        "protocol_sha256": _file_sha(_STAGE / "PROTOCOL.md"),
        "implementation_sha256": _implementation_hashes(),
        "source": {
            "repository": "livecodebench/code_generation_lite",
            "revision": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
            "v2_summary_sha256": SUMMARY_SHA256,
            "v2_problems_sha256": V2_SHA256,
            "source_sha256": dict(RAW_SHA256),
            "selection": {"split": "pilot_pool", "difficulty": "hard", "all": True, "count": N_PROBLEMS, "order": "lexicographic_id", "replacement": False},
        },
        "exposure_audit": audit,
        "dependency_pins": dependency,
        "model_pins": models,
    }


def load_public(root: Path, *, expected_sha256: str) -> list[PublicProblem]:
    """Authenticate portable public inputs without historical data or execution."""
    if not isinstance(expected_sha256, str) or _HEX.fullmatch(expected_sha256) is None:
        raise ValueError("A controller-held lowercase dataset SHA256 is required")
    root = _safe_path(root)
    if root.name != RUN_ID or root.parent.name != "runs" or not root.is_dir():
        raise ValueError(f"Expected an existing runs/{RUN_ID} directory")
    dataset_bytes = _read(root / "dataset.json")
    if _sha(dataset_bytes) != expected_sha256:
        raise ValueError("Dataset differs from the controller-held SHA256")
    dataset = _loads(dataset_bytes)
    roster_bytes = _read(root / "roster.json")
    roster = _loads(roster_bytes)
    _validate_roster(roster)
    if roster_bytes != _json_bytes(roster):
        raise ValueError("Roster does not use the frozen canonical JSON encoding")
    public_bytes = _read(root / "public_problems.jsonl")
    rows = [_loads(line) for line in public_bytes.splitlines()]
    if len(rows) != N_PROBLEMS:
        raise ValueError("Exactly 59 public rows are required")
    for row, member in zip(rows, roster):
        _validate_public(row)
        if row["id"] != member["id"] or row["title"] != member["title"]:
            raise ValueError("Public IDs/titles or ordering differ from the fixed roster")
    if public_bytes != b"".join(_jsonl_line(row) for row in rows):
        raise ValueError("Public problems do not use the frozen canonical JSONL encoding")
    if not isinstance(dataset, dict):
        raise ValueError("Malformed dataset receipt")
    audit = dataset.get("exposure_audit")
    _validate_audit(audit, [row["id"] for row in roster])
    expected = _dataset(roster, _sha(roster_bytes), _sha(public_bytes), audit)
    if dataset_bytes != _json_bytes(expected):
        raise ValueError("Dataset bindings, provenance, or installed protocol/source pins differ")
    return [public_view(row) for row in rows]


def _write_new(path: Path, content: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
    with os.fdopen(fd, "wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def prepare() -> Path:
    """Create only three immutable public inputs, stopping on any prior exposure."""
    base = _safe_path(_BASE)
    root = _safe_path(base / "runs" / RUN_ID)
    if os.path.lexists(root):
        raise FileExistsError(f"Refusing to overwrite an existing run: {root}")
    if not root.parent.is_dir():
        raise ValueError("The original controller runs directory is required for exposure auditing")
    fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.path.lexists(root):
            raise FileExistsError(f"Refusing to overwrite an existing run: {root}")
        _implementation_hashes()
        roster = _select_roster(base / "data" / "problems-v2")
        audit = _audit_exposure(base, [row["id"] for row in roster])
        _validate_audit(audit, [row["id"] for row in roster])
        rows = _public_rows(base / "data" / "raw" / "lcb", roster)
        roster_bytes = _json_bytes(roster)
        public_bytes = b"".join(_jsonl_line(row) for row in rows)
        dataset_bytes = _json_bytes(_dataset(roster, _sha(roster_bytes), _sha(public_bytes), audit))
        with tempfile.TemporaryDirectory(prefix=f".{RUN_ID}.preparing-", dir=root.parent) as temporary:
            stage = Path(temporary)
            _write_new(stage / "roster.json", roster_bytes)
            _write_new(stage / "public_problems.jsonl", public_bytes)
            _write_new(stage / "dataset.json", dataset_bytes)
            hard_dev._publish_directory(stage, root)
        return root
    finally:
        os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="controller-only, create the three public inputs once")
    mode.add_argument("--verify", action="store_true", help="verify portable public inputs without generation or grading")
    parser.add_argument("--expect-sha256", metavar="SHA256")
    parser.add_argument("--run-root", type=Path, help="existing relocated run (verification only)")
    args = parser.parse_args()
    if args.prepare:
        if args.expect_sha256 is not None or args.run_root is not None:
            parser.error("--expect-sha256/--run-root are verification-only")
        root = prepare()
        print(root)
        print(f"dataset_sha256={_file_sha(root / 'dataset.json')}")
    else:
        if args.expect_sha256 is None:
            parser.error("--verify requires the controller-held --expect-sha256")
        root = args.run_root or _BASE / "runs" / RUN_ID
        load_public(root, expected_sha256=args.expect_sha256)
        print(f"Verified authenticated public-only inputs: {root}")


if __name__ == "__main__":
    main()
