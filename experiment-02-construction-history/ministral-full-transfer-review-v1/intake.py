"""Bind the one original FULL return offline; never estimate or execute a model."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tarfile

PROTOCOL = "ministral-full-transfer-v1"
SCORING = "ministral-full-score-v1"
CALIBRATION = "ministral-calibration-v1"
OPERATION = "ministral-full-score-v1-operation-20261210T043230Z"
SOURCE_PINS = {
    "protocol": "993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad",
    "estimator": "20014525dd40c150e93c4c22498198b2bf2153a0d840ef2c5f61afe929809399",
    "scoring": "460ee67fa91735125a38972a694ddbcf2212713939d554881ba99ba541b89550",
    "calibration": "fc99bef6dc4cb7b905d24e6c0931200f693048a1dec3b799f349f4e5716f6f2c",
}
RETURN_PINS = {
    "archive": "a5f6c1ca35d2da8efa0fb652b919b7836d0b2f0416d5d543b18ec8a62b832a59",
    "archive_metadata": "95613abd87577e3b817aecfd7f41badca5bd7a7468afd4070c6ac76fa0c32579",
    "approval": "54eb2bd15c34800b9aaffb662a3ca8beba7e38ca0b7e5fddb3079acf2b91dc8a",
    "controller_verify": "b27366915574aa3620556149b5327231e157cd359e1d976f4cc6a62cf82e24b3",
    "receipt": "6770bc1bb1403d0ca96fb7a153e1dde5259cc72f322f32958f27f561c673204b",
    "scores": "4036e15af38407a713acb39564bddb845b6f003770200aacb43aba5fbf0dcd66",
}
PANEL_PIN = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
DATASET_PIN = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
MAX_BYTES = 128 * 1024 * 1024
ROW_FIELDS = ("problem_id", "b_id", "condition", "order", "label_layout", "letters",
              "logprob_A", "logprob_B")
CAPTURE_EXPORT = {"export-manifest.json", "ops-approval.json", "ops-status.json",
                  "ops-cleanup.json", "ops-exit.json", "science/receipt.json",
                  "science/diagnostics.json", "science/identity.json", "science/scores.jsonl"}


class Refusal(ValueError):
    """The original complete scientific return was not authenticated."""


def _require(condition, message):
    if not condition:
        raise Refusal(message)


def _loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result
    def constant(_):
        raise Refusal("Nonfinite JSON value")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _relative(name):
    value = PurePosixPath(name)
    _require(isinstance(name, str) and name and not value.is_absolute()
             and str(value) == name and "\\" not in name and "\0" not in name
             and all(part not in ("", ".", "..") for part in name.split("/")),
             "Unsafe authenticated member path")
    return name


def _safe(path):
    path = Path(os.path.abspath(path))
    _require(not any(part.is_symlink() for part in (path, *path.parents)), "Symlink input path")
    return path


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_nlink, info.st_size, info.st_mode,
            info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1
                 and 0 <= before.st_size <= MAX_BYTES, "Unbounded or nonregular input")
        yield stream, before
        _require(_stamp(before) == _stamp(os.fstat(stream.fileno()))
                 == _stamp(path.stat(follow_symlinks=False)), "Input changed while reading")


def _read(path, pin=None, entry=None, *, capture=True):
    with _open(path) as (stream, info):
        raw = stream.read() if capture else None
        digest = hashlib.sha256(raw).hexdigest() if capture else hashlib.file_digest(stream, "sha256").hexdigest()
        if pin is not None:
            _require(digest == pin, "Independent input SHA-256 differs: " + str(path))
        if entry is not None:
            _require({"sha256": digest, "size": info.st_size, "mode": stat.S_IMODE(info.st_mode)} == entry,
                     "Frozen member differs: " + str(path))
        return raw


def _seal(root, stage, pin, *, prefixed, capture):
    freeze = _loads(_read(root / stage / "freeze.json", pin))
    _require(freeze["run_id"] == stage and freeze["schema"] == stage + "-freeze-v1",
             "Frozen stage identity differs")
    contents = {}
    for name, entry in freeze["files"].items():
        name = _relative(name)
        local = PurePosixPath(name)
        _require((prefixed and local.parts == (stage, local.name))
                 or (not prefixed and len(local.parts) == 1), "Frozen stage member escapes")
        raw = _read(root / name if prefixed else root / stage / name,
                    entry=entry, capture=local.name in capture)
        if raw is not None:
            contents[local.name] = raw
    _require(set(contents) == set(capture), "Frozen source inventory differs")
    return freeze, contents


def _inputs(root):
    protocol, public = _seal(root, PROTOCOL, SOURCE_PINS["protocol"], prefixed=False,
                             capture={"PROTOCOL.md", "analysis_plan.py", "panel.json", "audit.json", "compatibility.json"})
    _require(hashlib.sha256(public["analysis_plan.py"]).hexdigest() == SOURCE_PINS["estimator"],
             "Frozen estimator identity differs")
    _require(protocol["dataset_sha256"] == DATASET_PIN and protocol["original_panel_sha256"] == PANEL_PIN,
             "Protocol panel/dataset commitment differs")
    parents = {}
    for stage, commitment in protocol["parent_stages"].items():
        parent = _loads(_read(root / stage / "freeze.json", commitment["freeze_sha256"]))
        _require(parent["run_id"] == stage, "Parent stage identity differs")
        for name, entry in commitment["verified_public_members"].items():
            _require(PurePosixPath(_relative(name)).parts == (stage, PurePosixPath(name).name)
                     and parent["files"][name] == entry, "Parent input commitment differs")
            _read(root / name, entry=entry, capture=False)
        parents[stage] = parent
    dataset = _loads(_read(root / "runs/replication-final-code-v1/dataset.json", DATASET_PIN))
    _require(dataset["run_id"] == "replication-final-code-v1" and dataset["split"] == "replication",
             "Original dataset identity differs")
    calibration, _ = _seal(root, CALIBRATION, SOURCE_PINS["calibration"], prefixed=True, capture=set())
    score, scored = _seal(root, SCORING, SOURCE_PINS["scoring"], prefixed=True,
                          capture={"panel.json", "runtime-policy.json", "calibration-evidence.json", "weight-manifest.json", "launch.sh"})
    _require(score["parent_sha256"] == calibration["parent_sha256"] == SOURCE_PINS["protocol"]
             and score["calibration_stage_sha256"] == SOURCE_PINS["calibration"]
             and score["runtime_policy_sha256"] == calibration["runtime_policy_sha256"]
             == protocol["files"]["compatibility.json"]["sha256"], "Release calibrated regime differs")
    _require(scored["panel.json"] == public["panel.json"]
             and hashlib.sha256(public["panel.json"]).hexdigest() == PANEL_PIN
             and scored["runtime-policy.json"] == public["compatibility.json"],
             "Protocol and scored release panel/compatibility differ")
    panel, audit = _loads(public["panel.json"]), _loads(public["audit.json"])
    _require(panel["binding"]["dataset_sha256"] == audit["dataset_sha256"] == DATASET_PIN
             and audit["panel_sha256"] == PANEL_PIN, "Panel/audit dataset binding differs")
    full = parents["replication-final-code-score-v1"]
    counts = {key: full["counts"][key] for key in
              ("attempted_problems", "eligible_problems", "selected_problems", "selected_pairs")}
    _require(tuple(counts.values()) == (59, 35, 29, 126)
             and full["provenance"]["dataset_sha256"] == DATASET_PIN, "Original selection provenance differs")
    pairs = [{key: pair[key] for key in ("problem_id", "b_id")} for pair in panel["pairs"]]
    sources = dict(Counter(pair["source_model"] for pair in panel["pairs"]))
    _require(len(pairs) == 126 and len({(p["problem_id"], p["b_id"]) for p in pairs}) == 126
             and len({p["problem_id"] for p in pairs}) == 29
             and sources == {"ministral": 64, "qwen": 62}, "Original panel selection differs")
    selection = {**counts, "b_source_counts": sources,
                 "parent_stage_sha256": protocol["parent_stages"]["replication-final-code-score-v1"]["freeze_sha256"],
                 "basis": "Original older construction/grading/bracketing selection, independent of this evaluator return; no new selection."}
    return {"protocol": protocol, "score": score, "public": public, "scored": scored,
            "pairs": pairs, "selection": selection}


def _export_files(directory):
    directory = _safe(directory)
    science = _safe(directory / "science")
    _require(science.is_dir(), "Missing science export directory")
    paths = list(directory.iterdir())
    _require(all(p == science or (not p.is_symlink() and p.is_file()) for p in paths),
             "Nonflat export inventory")
    science_paths = list(science.iterdir())
    _require(all(not p.is_symlink() and p.is_file() for p in science_paths), "Nonflat science inventory")
    return {p.name for p in paths if p != science} | {"science/" + p.name for p in science_paths}


def _original_export(operation):
    """An original external archive pin, not a newly rehashed return, roots trust."""
    archive = operation / "public-export.tar"
    members = {}
    directories = set()
    with _open(archive) as (stream, _):
        _require(hashlib.file_digest(stream, "sha256").hexdigest() == RETURN_PINS["archive"],
                 "Independent original archive SHA-256 differs")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as bundle:
            total = 0
            for item in bundle:
                name = _relative(item.name.rstrip("/") if item.isdir() else item.name)
                if item.isdir():
                    _require(name == "science" and name not in directories, "Unexpected archive directory")
                    directories.add(name)
                    continue
                _require(item.isfile() and name not in members and 0 <= item.size <= MAX_BYTES,
                         "Invalid or duplicate archive member")
                total += item.size
                _require(total <= MAX_BYTES, "Oversized public archive")
                with bundle.extractfile(item) as member:
                    members[name] = hashlib.file_digest(member, "sha256").hexdigest()
    _require(directories == {"science"} and _export_files(operation / "export") == set(members),
             "Archive and extracted inventory differ")
    _require(members.get("ops-approval.json") == RETURN_PINS["approval"]
             and members.get("science/receipt.json") == RETURN_PINS["receipt"]
             and members.get("science/scores.jsonl") == RETURN_PINS["scores"], "Original return pins differ")
    _capture_export(operation / "export", members, capture=set())
    return members


def _capture_export(directory, members, *, capture=CAPTURE_EXPORT):
    _require(_export_files(directory) == set(members), "Extracted return inventory changed")
    return {name: raw for name, pin in members.items()
            if (raw := _read(directory / _relative(name), pin, capture=name in capture)) is not None}


_BOOTSTRAP = """import hashlib, pathlib, sys
path = pathlib.Path(sys.argv[1])
raw = path.read_bytes()
if hashlib.sha256(raw).hexdigest() != sys.argv[2]:
    raise SystemExit('Authenticated export verifier source changed')
sys.argv = [str(path), *sys.argv[3:]]
exec(compile(raw, str(path), 'exec'), {'__name__':'__main__', '__file__':str(path)})
"""


def _replay(root, operation, launch_pin, expected):
    python = root / ".venv/bin/python"
    _require(python.is_file() and os.access(python, os.X_OK), "Trusted local .venv interpreter unavailable")
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "TMUX", "TMUX_PANE", "EXP02_FULL_SCORE_SUPERVISOR_TOKEN"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
               USE_TORCH="0", USE_TF="0", USE_FLAX="0")
    command = [str(python), "-I", "-B", "-c", _BOOTSTRAP, str(root / SCORING / "launch.sh"), launch_pin,
               "--verify-export", "--expect-stage-sha256", SOURCE_PINS["scoring"],
               "--approval", str(operation / "approval.json"), "--export-root", str(operation / "export")]
    try:
        result = subprocess.run(command, cwd=root, env=env, capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Refusal("Offline original export replay could not complete") from error
    _require(result.returncode == 0, "Authenticated original export replay failed")
    verified = _loads(result.stdout)
    _require(verified.get("status") == "verified-complete" and verified.get("scientific_complete") is True,
             "Partial or failed return: no scientific estimate authorized")
    _require(verified == expected, "Replay differs from original pinned controller receipt")
    return verified


def bind(root: Path):
    """Return only authenticated complete raw inputs and outcome-blind provenance."""
    root = _safe(root)
    inputs = _inputs(root)
    operation = root / OPERATION
    approval_raw = _read(operation / "approval.json", RETURN_PINS["approval"])
    controller = _loads(_read(operation / "controller-verify.json", RETURN_PINS["controller_verify"]))
    archive_metadata = _loads(_read(operation / "archive.json", RETURN_PINS["archive_metadata"]))
    _require(archive_metadata["sha256"] == RETURN_PINS["archive"]
             and archive_metadata["archive"] == "public-export.tar"
             and archive_metadata["scientific_complete"] is True, "Original archive receipt differs")
    members = _original_export(operation)
    launch_pin = inputs["score"]["files"][SCORING + "/launch.sh"]["sha256"]
    verified = _replay(root, operation, launch_pin, controller)
    # Capture, authenticate, then parse these very bytes. No scores are parsed before replay.
    exported = _capture_export(operation / "export", members)
    _read(operation / "public-export.tar", RETURN_PINS["archive"], capture=False)
    _read(operation / "approval.json", RETURN_PINS["approval"], capture=False)
    receipt = _loads(exported["science/receipt.json"])
    identity = _loads(exported["science/identity.json"])
    diagnostics = _loads(exported["science/diagnostics.json"])
    observations = diagnostics["observations"]
    rows = [{key: row[key] for key in ROW_FIELDS}
            for line in exported["science/scores.jsonl"].splitlines() for row in [_loads(line)]]
    _require(len(rows) == 1008, "Incomplete raw scientific return")
    provenance = {
        "source_pins": dict(SOURCE_PINS),
        "pins": {**RETURN_PINS, "dataset": DATASET_PIN, "panel": PANEL_PIN,
                 "protocol_files": inputs["protocol"]["files"], "scoring_files": inputs["score"]["files"],
                 "export_files": members},
        "selection": inputs["selection"],
        "model": {"initial": identity["initial"], "final": identity["final"],
                  "policy": _loads(inputs["scored"]["runtime-policy.json"]),
                  "tokenizer": inputs["protocol"]["tokenizer"],
                  "weight_manifest": _loads(inputs["scored"]["weight-manifest.json"])},
        "diagnostics": {
            "inherited_calibration": _loads(inputs["scored"]["calibration-evidence.json"]),
            "same_session": {"passed": True, "n_diagnostics": len(observations),
                             "synthetic_switch_probabilities": [o["gate"]["conditional_switch_probability"] for o in observations[:4]],
                             "maximum_repeat_drift": receipt["maximum_repeat_drift"],
                             "raw_parity": receipt["raw_parity"],
                             "observations": [{key: o[key] for key in ("index", "context", "raw_logprob", "gate", "metrics")}
                                              for o in observations]}},
        "operations": {"operation_id": OPERATION, "verification": verified, "receipt": receipt,
                       "approval": _loads(approval_raw), "archive": archive_metadata,
                       "status": _loads(exported["ops-status.json"]),
                       "cleanup": _loads(exported["ops-cleanup.json"]), "exit": _loads(exported["ops-exit.json"])},
    }
    return {"pairs": inputs["pairs"], "rows": rows, "analysis_source": inputs["public"]["analysis_plan.py"],
            "provenance": provenance}
