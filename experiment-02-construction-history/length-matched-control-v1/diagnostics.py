"""Outcome-blind diagnostic selection and portable, score-free plan replay.

Only build_plan opens the independently authenticated predecessor return. It
selects identities from frozen lengths first, then decodes exactly those eight
scientific rows. Portable validation never opens any predecessor score return.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
import tarfile

RUN_ID = "length-matched-control-v1"
PREDECESSOR = "replication-final-code-score-v1"
OPERATION = "replication-final-code-score-v1-operation-20261208T050008Z"
PREDECESSOR_SHA256 = "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972"
RETURN_SHA256 = "647ac540f1719568163058337ac4415b13b6ee22b5ac2ed7564ce45e6e843470"
RECEIPT_SHA256 = "21522ddb75eb70e8dd9c3608defd9f91adbd48db7266482e81b959bbbd83705a"
APPROVAL_SHA256 = "170e5216fd02c52aff11451cf9750a9f526247cbc300d7f1dd22424f1282e974"
CONTROLLER_VERIFY_SHA256 = "d6bbf6c551387c509fa0280d753afdb9833b612d55c56af689637c5a8c644a53"
# Digest of only the eight authorized, length-selected raw-letter references.
# The controller authenticates the return again when preparing a real release.
REFERENCE_SHA256 = "6c1406408fe68beb1b761f5c04f3afb227d9a891669e1787d5c792e42ec49bd8"
ARMS = ("native_matched", "neutral_matched")
OLD_ARMS = ("native_full", "neutral_full")
OLD_ALL_ARMS = (*OLD_ARMS, "native_final_code", "neutral_final_code")
ORDERS = ("cur_first", "alt_first")
GROUPS = ("bridge_sanity", "old_full_bridges", "extrema", "repeats")
COUNTS = {"bridge_sanity": 2, "old_full_bridges": 8, "extrema": 8,
          "repeats": 2, "scientific": 504, "diagnostic": 20, "total": 524}
THRESHOLDS = {"raw_letter_absolute_tolerance": 1e-5, "synthetic_min_switch_probability": 0.9}
SCIENCE_FILES = frozenset({"start.json", "identity.json", "diagnostics.json", "attempts.jsonl",
                           "scores.jsonl", "thermal.jsonl", "result.json", "receipt.json"})
OPS_FILES = frozenset({"approval.json", "reservation.json", "preflight.json", "watchdog.json",
                      "supervisor.json", "check.json", "run.json", "verify.json", "worker-result.json",
                      "cleanup.json", "exit.json", "status.json", "run.log"})
EXPORT_FILES = ({"science/" + name for name in SCIENCE_FILES}
                | {"ops-" + name for name in OPS_FILES}
                | {"export-manifest.json", "public-output.sha256"})
MAX_BYTES = 128 * 1024 * 1024


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlinked diagnostic dependency refused")
    return path


@contextmanager
def _open(path):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > MAX_BYTES:
            raise ValueError("Diagnostic dependency must be a bounded regular single-link file")
        yield handle
        def stamp(info):
            return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
                    info.st_mtime_ns, info.st_ctime_ns)
        if stamp(before) != stamp(os.fstat(handle.fileno())) or stamp(before) != stamp(path.stat()):
            raise ValueError("Diagnostic dependency changed during authentication")


def _read(path, expected=None):
    with _open(path) as handle:
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or expected is not None and _sha(raw) != expected:
        raise ValueError("Diagnostic dependency differs from its authenticated digest")
    return raw


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate diagnostic JSON key")
            result[key] = value
        return result
    def constant(_):
        raise ValueError("Nonfinite diagnostic JSON value")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def identity(row):
    return tuple(row[name] for name in ("problem_id", "b_id", "order", "condition"))


def key(row):
    return "|".join(row[name] for name in ("problem_id", "condition", "b_id", "order"))


def projection(row):
    return {name: value for name, value in row.items() if name not in
            {"text", "reference_logprob_A", "reference_logprob_B", "tolerance", "min_switch_probability",
             "source_score_sha256"}}


def _letters(order):
    return ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
            else {"incumbent": "B", "alternative": "A"})


def coverage(panel, rows, *, old=False):
    pairs = panel.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("Frozen selected panel required")
    planned = [(row["problem_id"], row["b_id"]) for row in pairs]
    if (len(planned) != 126 or len(set(planned)) != 126 or planned != sorted(planned)
            or len({pid for pid, _ in planned}) != 29):
        raise ValueError("Requires the exact 29-problem, 126-pair panel")
    arms = OLD_ALL_ARMS if old else ARMS
    expected = [(pid, bid, order, arm) for pid, bid in planned for order in ORDERS for arm in arms]
    if len(rows) != len(expected) or [identity(row) for row in rows] != expected:
        raise ValueError("Missing, extra, duplicated or reordered scientific cell")
    if any(row.get("letters") != _letters(row["order"]) for row in rows):
        raise ValueError("Frozen order-specific letter map changed")


def select_extrema(rows, arms=ARMS):
    """Arm, then order, then shortest/longest; ties use (tokens,pid,b_id)."""
    if len({identity(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate context identity")
    selected = []
    for arm in arms:
        for order in ORDERS:
            ordered = sorted((row for row in rows if row["condition"] == arm and row["order"] == order),
                             key=lambda row: (row["n_tokens"], row["problem_id"], row["b_id"]))
            if len(ordered) < 2 or any(type(row["n_tokens"]) is not int or row["n_tokens"] <= 0 for row in ordered):
                raise ValueError("Each diagnostic arm/order requires distinct positive-length extrema")
            selected.extend((ordered[0], ordered[-1]))
    return selected


def select_repeats(extrema):
    ordered = sorted({identity(row): row for row in extrema}.values(),
                     key=lambda row: (-row["n_tokens"], row["condition"], row["problem_id"], row["b_id"], row["order"]))
    if len(ordered) < 2:
        raise ValueError("Two distinct repeat identities required")
    return ordered[:2]


def _selector(row, *, label=None):
    result = {name: row[name] for name in ("problem_id", "condition", "b_id", "order", "n_tokens")}
    if label is not None:
        result["label"] = label
    return result


def _public(root):
    """Authenticate only public predecessor inputs, never its scientific results."""
    root = _safe(root)
    stage = root / PREDECESSOR
    freeze = _loads(_read(stage / "freeze.json", PREDECESSOR_SHA256))
    if freeze.get("run_id") != PREDECESSOR:
        raise ValueError("Wrong predecessor stage identity")
    values = {}
    for name in ("panel.json", "contexts.jsonl", "diagnostic-plan.json"):
        raw = _read(stage / name, freeze["files"][PREDECESSOR + "/" + name]["sha256"])
        values[name] = ([_loads(line) for line in raw.splitlines()] if name.endswith(".jsonl") else _loads(raw))
    panel, rows, sanity = values["panel.json"], values["contexts.jsonl"], values["diagnostic-plan.json"]
    coverage(panel, rows, old=True)
    return freeze, panel, rows, sanity


def _binding(freeze):
    return {"stage_sha256": PREDECESSOR_SHA256,
            "input_sha256": {name: freeze["files"][PREDECESSOR + "/" + name]["sha256"]
                             for name in ("panel.json", "stimuli.jsonl", "contexts.jsonl", "diagnostic-plan.json")},
            "provenance": freeze["provenance"]}


def _receipt_expectation(freeze):
    return {"action": "verify-complete", "run_id": PREDECESSOR, "binding": _binding(freeze),
            "receipt_sha256": RECEIPT_SHA256, "n_study": 1008, "forward_count": 1020,
            "analysis": "not-performed", "paid_continuation": False}


@contextmanager
def _verified_return(root, freeze):
    """Hash the independent tar and every member without decoding any score."""
    operation = _safe(root) / OPERATION
    with _open(operation / "public-export.tar") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != RETURN_SHA256:
            raise ValueError("Predecessor return archive differs from independent pin")
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r:") as bundle:
            members, digests = {}, {}
            for member in bundle:
                name = member.name
                if (not name or "\\" in name or "\0" in name or PurePosixPath(name).is_absolute()
                        or any(part in ("", ".", "..") for part in name.split("/")) or name in members):
                    raise ValueError("Unsafe or duplicate predecessor archive member")
                members[name] = member
                if member.isdir():
                    if name != "science":
                        raise ValueError("Unexpected predecessor archive directory")
                    continue
                if not member.isfile() or name not in EXPORT_FILES or member.size > MAX_BYTES:
                    raise ValueError("Unexpected predecessor archive payload")
                with bundle.extractfile(member) as stream:
                    digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            if set(members) != EXPORT_FILES | {"science"}:
                raise ValueError("Predecessor return member set changed")
            def raw(name):
                with bundle.extractfile(members[name]) as stream:
                    return stream.read()
            receipt = _loads(raw("science/receipt.json"))
            expected = _receipt_expectation(freeze)
            controller = _loads(_read(operation / "controller-verify.json", CONTROLLER_VERIFY_SHA256))
            archive = _loads(_read(operation / "archive.json"))
            manifest = _loads(raw("export-manifest.json"))
            if (digests["science/receipt.json"] != RECEIPT_SHA256
                    or digests["ops-approval.json"] != APPROVAL_SHA256
                    or receipt.get("binding") != _binding(freeze) or receipt.get("status") != "complete"
                    or receipt.get("n_study") != 1008 or receipt.get("n_pairs") != 126 or receipt.get("n_problems") != 29
                    or receipt.get("analysis") != "not-performed" or receipt.get("paid_continuation") is not False
                    or receipt.get("sha256") != {name: digests["science/" + name] for name in SCIENCE_FILES - {"receipt.json"}}
                    or _loads(raw("ops-verify.json")) != expected
                    or controller.get("receipt") != expected or controller.get("status") != "verified-complete"
                    or controller.get("scientific_complete") is not True
                    or controller.get("stage_sha256") != PREDECESSOR_SHA256
                    or controller.get("approval_sha256") != APPROVAL_SHA256
                    or archive.get("sha256") != RETURN_SHA256 or archive.get("size") != os.fstat(handle.fileno()).st_size
                    or archive.get("stage_sha256") != PREDECESSOR_SHA256 or archive.get("completion_claim") is not True
                    or archive.get("approval_sha256") != APPROVAL_SHA256 or archive.get("archive") != "public-export.tar"
                    or manifest.get("files_sha256") != {name: value for name, value in digests.items()
                                                       if name not in {"export-manifest.json", "public-output.sha256"}}
                    or manifest.get("stage_sha256") != PREDECESSOR_SHA256
                    or manifest.get("approval_sha256") != APPROVAL_SHA256 or manifest.get("completion_claim") is not True
                    or manifest.get("missing_scientific_files") != []):
                raise ValueError("Authenticated predecessor completion/receipt/binding does not replay")
            checksums = "".join(f"{digests[name]}  {name}\n" for name in sorted(digests) if name != "public-output.sha256")
            if raw("public-output.sha256") != checksums.encode("ascii"):
                raise ValueError("Predecessor export checksums differ")
            yield bundle, members["science/scores.jsonl"]


def _identity_fields(raw):
    """Decode top-level identity strings only; lexically skip every outcome value."""
    text = raw.decode("utf-8")
    decoder, result, seen, position = json.JSONDecoder(), {}, set(), 0
    def spaces(index):
        while index < len(text) and text[index].isspace():
            index += 1
        return index
    position = spaces(position)
    if text[position:position + 1] != "{":
        raise ValueError("Scientific row must be a JSON object")
    position += 1
    while True:
        position = spaces(position)
        if text[position:position + 1] == "}":
            if spaces(position + 1) != len(text):
                raise ValueError("Trailing scientific row data")
            return result
        name, position = decoder.raw_decode(text, position)
        if not isinstance(name, str) or name in seen:
            raise ValueError("Invalid scientific row key")
        seen.add(name)
        position = spaces(position)
        if text[position:position + 1] != ":":
            raise ValueError("Invalid scientific row separator")
        position = spaces(position + 1)
        start, depth, quoted, escaped = position, 0, False, False
        while position < len(text):
            char = text[position]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
            elif char in "]}":
                if depth == 0:
                    break
                depth -= 1
            elif char == "," and depth == 0:
                break
            position += 1
        if position == start or quoted or depth != 0:
            raise ValueError("Malformed scientific row value")
        if name in {"problem_id", "b_id", "condition", "order", "key"}:
            value = decoder.decode(text[start:position])
            if not isinstance(value, str):
                raise ValueError("Scientific identity must be a string")
            result[name] = value
        char = text[position:position + 1]
        if char == ",":
            position += 1
        elif char != "}":
            raise ValueError("Malformed scientific row terminator")


def _references(root, freeze, rows, selected):
    """All selections are already final before this first scientific score read."""
    wanted = {identity(row): row for row in selected}
    if len(wanted) != 8:
        raise ValueError("Exactly eight distinct old full bridges required")
    found, identities = {}, []
    binding = _binding(freeze)
    with _verified_return(root, freeze) as (bundle, member):
        with bundle.extractfile(member) as stream:
            for raw in stream:
                if not raw.endswith(b"\n") or len(raw) > MAX_BYTES:
                    raise ValueError("Malformed scientific JSONL row")
                fields = _identity_fields(raw)
                row_id = identity(fields)
                if fields.get("key") != key(fields):
                    raise ValueError("Predecessor scientific key/identity mismatch")
                identities.append(row_id)
                if row_id not in wanted:
                    continue  # Do not decode unselected outcome values.
                if row_id in found:
                    raise ValueError("Duplicate selected predecessor scientific row")
                score, context = _loads(raw), wanted[row_id]
                values = {letter: score.get("logprob_" + letter) for letter in ("A", "B")}
                letters = context["letters"]
                if (score.get("context") != projection(context) or score.get("binding") != binding
                        or score.get("letters") != letters or score.get("logprob") != values
                        or any(type(value) not in (int, float) or not math.isfinite(value) or value > 0 for value in values.values())
                        or math.fsum(math.exp(value) for value in values.values()) > 1 + 1e-6
                        or score.get("logodds_keep") != values[letters["incumbent"]] - values[letters["alternative"]]
                        or score.get("precision") != "bf16" or score.get("scorer_version") != "fp32-head-v2"
                        or score.get("head_dtype") != "torch.float32" or score.get("head_vocabulary") != "full"):
                    raise ValueError("Selected predecessor raw-letter projection/identity mismatch")
                found[row_id] = {**context, "reference_logprob_A": values["A"], "reference_logprob_B": values["B"],
                                 "tolerance": 1e-5, "source_score_sha256": _sha(raw)}
    if identities != [identity(row) for row in rows] or set(found) != set(wanted):
        raise ValueError("Missing, extra, duplicate or reordered predecessor scientific cell")
    return [found[identity(row)] for row in selected]


def reference_digest(bridges):
    return _sha(_compact([{**_selector(row), **{name: row[name] for name in
                        ("reference_logprob_A", "reference_logprob_B", "source_score_sha256")}} for row in bridges]))


def _plan(old_plan, selected, bridges, rows):
    extrema = select_extrema(rows)
    return {"schema": RUN_ID + "-diagnostic-plan-v1", "bridge_sanity": old_plan["bridge_sanity"],
            "old_full_bridges": bridges,
            "old_full_selection": [_selector(row, label=("shortest" if index % 2 == 0 else "longest"))
                                   for index, row in enumerate(selected)],
            "extrema": [_selector(row, label=("shortest" if index % 2 == 0 else "longest"))
                        for index, row in enumerate(extrema)],
            "repeats": [_selector(row) for row in select_repeats(extrema)],
            "counts": dict(COUNTS), "thresholds": dict(THRESHOLDS), "tokenizer": old_plan["tokenizer"],
            "synthetic_source_sha256": old_plan["synthetic_source_sha256"],
            "predecessor": {"run_id": PREDECESSOR, "stage_sha256": PREDECESSOR_SHA256,
                            "return_sha256": RETURN_SHA256, "receipt_sha256": RECEIPT_SHA256,
                            "selected_references_sha256": reference_digest(bridges)},
            "selection_before_scientific_decode": True, "unselected_historical_outcomes_shipped": False,
            "comparator_reuse_requires_all_bridges": True}


def build_plan(root, stage, rows):
    """Controller only: authenticate, select by lengths, then decode eight rows."""
    freeze, panel, old_rows, old_plan = _public(root)
    coverage(panel, rows)
    selected = select_extrema(old_rows, OLD_ARMS)
    bridges = _references(root, freeze, old_rows, selected)
    plan = _plan(old_plan, selected, bridges, rows)
    validate_plan(root, stage, rows, plan)
    return plan


def validate_plan(root, stage, rows, plan):
    """Portable CPU replay: predecessor public inputs only, no old score files."""
    _, panel, old_rows, old_plan = _public(root)
    coverage(panel, rows)
    selected = select_extrema(old_rows, OLD_ARMS)
    bridges = plan.get("old_full_bridges")
    if not isinstance(bridges, list) or len(bridges) != 8:
        raise ValueError("Exactly eight old full raw-letter bridges required")
    for actual, expected in zip(bridges, selected, strict=True):
        stripped = {name: value for name, value in actual.items() if name not in
                    {"reference_logprob_A", "reference_logprob_B", "tolerance", "source_score_sha256"}}
        if (stripped != expected or actual.get("tolerance") != 1e-5
                or set(actual) != set(expected) | {"reference_logprob_A", "reference_logprob_B", "tolerance", "source_score_sha256"}):
            raise ValueError("Old full bridge context differs from exact frozen predecessor context")
    if reference_digest(bridges) != REFERENCE_SHA256:
        raise ValueError("Old full raw-letter reference lookup differs from authenticated selected rows")
    if plan != _plan(old_plan, selected, bridges, rows):
        raise ValueError("Diagnostic groups, ordering, ties, thresholds or public identities changed")
    return plan
