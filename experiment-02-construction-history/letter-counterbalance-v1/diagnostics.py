"""Outcome-blind two-session bridges and portable, selected-reference replay.

Only build_plan opens authenticated historical returns. Both eight-row selections
are finalized from frozen public lengths before any score row is decoded. The
portable validator needs public parents and sixteen pinned references, not returns.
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
from types import ModuleType
from typing import NamedTuple

RUN_ID = "letter-counterbalance-v1"
ARMS = ("native_full_ba", "neutral_full_ba", "native_matched_ba", "neutral_matched_ba")
ORDERS = ("cur_first", "alt_first")
GROUPS = ("bridge_sanity", "swapped_sanity", "historical_bridges", "extrema", "repeats")
COUNTS = {"bridge_sanity": 2, "swapped_sanity": 2, "historical_bridges": 16,
          "extrema": 16, "repeats": 2, "scientific": 1008, "diagnostic": 38, "total": 1046}
THRESHOLDS = {"raw_letter_absolute_tolerance": 1e-5, "synthetic_min_switch_probability": 0.9}
REFERENCE_FIELDS = frozenset({"reference_logprob_A", "reference_logprob_B", "tolerance", "source_score_sha256"})
SCIENCE_FILES = frozenset({"start.json", "identity.json", "diagnostics.json", "attempts.jsonl",
                           "scores.jsonl", "thermal.jsonl", "result.json", "receipt.json"})
OPS_FILES = frozenset({"approval.json", "reservation.json", "preflight.json", "watchdog.json",
                      "supervisor.json", "check.json", "run.json", "verify.json", "worker-result.json",
                      "cleanup.json", "exit.json", "status.json", "run.log"})
EXPORT_FILES = ({"science/" + name for name in SCIENCE_FILES}
                | {"ops-" + name for name in OPS_FILES}
                | {"export-manifest.json", "public-output.sha256"})
MAX_BYTES = 128 * 1024 * 1024


class Source(NamedTuple):
    run_id: str
    operation: str
    stage_sha256: str
    return_sha256: str
    receipt_sha256: str
    approval_sha256: str
    controller_verify_sha256: str
    reference_sha256: str
    arms: tuple[str, ...]
    all_arms: tuple[str, ...]
    input_files: tuple[str, ...]
    n_study: int
    forward_count: int


SOURCES = (
    Source("replication-final-code-score-v1", "replication-final-code-score-v1-operation-20261208T050008Z",
           "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972",
           "647ac540f1719568163058337ac4415b13b6ee22b5ac2ed7564ce45e6e843470",
           "21522ddb75eb70e8dd9c3608defd9f91adbd48db7266482e81b959bbbd83705a",
           "170e5216fd02c52aff11451cf9750a9f526247cbc300d7f1dd22424f1282e974",
           "d6bbf6c551387c509fa0280d753afdb9833b612d55c56af689637c5a8c644a53",
           "6c1406408fe68beb1b761f5c04f3afb227d9a891669e1787d5c792e42ec49bd8",
           ("native_full", "neutral_full"),
           ("native_full", "neutral_full", "native_final_code", "neutral_final_code"),
           ("panel.json", "stimuli.jsonl", "contexts.jsonl", "diagnostic-plan.json"), 1008, 1020),
    Source("length-matched-control-v1", "length-matched-control-v1-operation-20261209T035901Z",
           "bed6db9c63ffa30ff25756b00d11b13796a74614f8cd80e00e710e1341a7afbb",
           "b4d5a856e23fe8a9070d4125932db72f30e4deca148c908879a648f74ac65949",
           "76cf5e963399cdbd64dd7a78495054aab30d00988bc1382410b323c634728d8f",
           "ae361768959d23e8de3ac14a9c16a8de3978fa5235a1b6feca021a5a5cff045e",
           "367329e8f224fa6eccd50fe6420e3da2f79c59f959cc53a9e0743b352f1e487a",
           "aec541a1aad944d4eed19624307692aa7a5a5e58dfee99e94bb70924c0ea6053",
           ("native_matched", "neutral_matched"), ("native_matched", "neutral_matched"),
           ("panel.json", "stimuli.jsonl", "contexts.jsonl", "audit.json", "diagnostic-plan.json"), 504, 524),
)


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
        for name, value in items:
            if name in result:
                raise ValueError("Duplicate diagnostic JSON key")
            result[name] = value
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
            {"text", *REFERENCE_FIELDS, "min_switch_probability"}}


def _letters(order, layout):
    current = ("B" if layout == "BA" else "A") if order == "cur_first" else ("A" if layout == "BA" else "B")
    return {"incumbent": current, "alternative": "B" if current == "A" else "A"}


def coverage(panel, rows, *, arms=ARMS, label_layout="BA"):
    pairs = panel.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("Frozen selected panel required")
    planned = [(row["problem_id"], row["b_id"]) for row in pairs]
    if (len(planned) != 126 or len(set(planned)) != 126 or planned != sorted(planned)
            or len({pid for pid, _ in planned}) != 29):
        raise ValueError("Requires the exact 29-problem, 126-pair panel")
    expected = [(pid, bid, order, arm) for pid, bid in planned for order in ORDERS for arm in arms]
    if [identity(row) for row in rows] != expected:
        raise ValueError("Missing, extra, duplicated or reordered scientific cell")
    if any(row.get("letters") != _letters(row["order"], label_layout)
           or label_layout == "BA" and row.get("label_layout") != "BA" for row in rows):
        raise ValueError("Frozen physical-order letter layout changed")


def select_extrema(rows, arms=ARMS):
    """Arm, physical order, shortest/longest; ties use (tokens,pid,b_id)."""
    if len({identity(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate context identity")
    selected = []
    for arm in arms:
        for order in ORDERS:
            candidates = [row for row in rows if row["condition"] == arm and row["order"] == order]
            if len(candidates) < 2 or any(type(row["n_tokens"]) is not int or row["n_tokens"] <= 0 for row in candidates):
                raise ValueError("Each diagnostic arm/order requires distinct positive-length extrema")
            ordered = sorted(candidates, key=lambda row: (row["n_tokens"], row["problem_id"], row["b_id"]))
            selected.extend((ordered[0], ordered[-1]))
    return selected


def select_repeats(rows):
    """One longest row for each physical order, cur_first then alt_first."""
    if len({identity(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate repeat candidate identity")
    selected = []
    for order in ORDERS:
        candidates = [row for row in rows if row["order"] == order]
        if not candidates or any(type(row["n_tokens"]) is not int or row["n_tokens"] <= 0 for row in candidates):
            raise ValueError("A positive-length repeat is required for each physical order")
        selected.append(min(candidates, key=lambda row: (-row["n_tokens"], row["condition"], row["problem_id"], row["b_id"])))
    return selected


def _selector(row, *, label=None):
    result = {name: row[name] for name in ("problem_id", "condition", "b_id", "order", "n_tokens")}
    if label is not None:
        result["label"] = label
    return result


def _public(root):
    """Authenticate both public parents without opening either scientific return."""
    root, parents = _safe(root), {}
    for source in SOURCES:
        stage = root / source.run_id
        freeze = _loads(_read(stage / "freeze.json", source.stage_sha256))
        if freeze.get("run_id") != source.run_id:
            raise ValueError("Wrong historical parent identity")
        values = {}
        for name in ("panel.json", "contexts.jsonl", "diagnostic-plan.json"):
            raw = _read(stage / name, freeze["files"][source.run_id + "/" + name]["sha256"])
            if name.endswith(".jsonl"):
                if not raw or not raw.endswith(b"\n") or any(not line for line in raw.splitlines()):
                    raise ValueError("Historical public contexts must be complete JSONL")
                values[name] = [_loads(line) for line in raw.splitlines()]
            else:
                values[name] = _loads(raw)
        coverage(values["panel.json"], values["contexts.jsonl"], arms=source.all_arms, label_layout="AB")
        parents[source.run_id] = (freeze, values["panel.json"], values["contexts.jsonl"], values["diagnostic-plan.json"])
    full, matched = (parents[source.run_id] for source in SOURCES)
    if full[1] != matched[1] or full[3]["bridge_sanity"] != matched[3]["bridge_sanity"]:
        raise ValueError("Historical parents do not share the exact panel and original sanity contexts")
    return parents


def _binding(source, freeze):
    return {"stage_sha256": source.stage_sha256,
            "input_sha256": {name: freeze["files"][source.run_id + "/" + name]["sha256"] for name in source.input_files},
            "provenance": freeze["provenance"]}


def _receipt_expectation(source, freeze):
    return {"action": "verify-complete", "run_id": source.run_id, "binding": _binding(source, freeze),
            "receipt_sha256": source.receipt_sha256, "n_study": source.n_study,
            "forward_count": source.forward_count, "analysis": "not-performed", "paid_continuation": False}


@contextmanager
def _verified_return(root, source, freeze, operation=None):
    """Hash each complete return and member, but never decode unselected scores."""
    operation = _safe(operation if operation is not None else _safe(root) / source.operation)
    with _open(operation / "public-export.tar") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != source.return_sha256:
            raise ValueError("Historical return archive differs from independent pin")
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r:") as bundle:
            members, digests = {}, {}
            for member in bundle:
                name = member.name
                if (not name or "\\" in name or "\0" in name or PurePosixPath(name).is_absolute()
                        or any(part in ("", ".", "..") for part in name.split("/")) or name in members):
                    raise ValueError("Unsafe or duplicate historical archive member")
                members[name] = member
                if member.isdir():
                    if name != "science":
                        raise ValueError("Unexpected historical archive directory")
                    continue
                if not member.isfile() or name not in EXPORT_FILES or member.size > MAX_BYTES:
                    raise ValueError("Unexpected historical archive payload")
                with bundle.extractfile(member) as stream:
                    digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            if set(members) != EXPORT_FILES | {"science"}:
                raise ValueError("Historical return member set changed")
            def raw(name):
                with bundle.extractfile(members[name]) as stream:
                    return stream.read()
            receipt = _loads(raw("science/receipt.json"))
            expected = _receipt_expectation(source, freeze)
            controller = _loads(_read(operation / "controller-verify.json", source.controller_verify_sha256))
            archive = _loads(_read(operation / "archive.json"))
            manifest = _loads(raw("export-manifest.json"))
            if (digests["science/receipt.json"] != source.receipt_sha256
                    or digests["ops-approval.json"] != source.approval_sha256
                    or receipt.get("binding") != _binding(source, freeze) or receipt.get("status") != "complete"
                    or receipt.get("n_study") != source.n_study or receipt.get("n_pairs") != 126 or receipt.get("n_problems") != 29
                    or receipt.get("analysis") != "not-performed" or receipt.get("paid_continuation") is not False
                    or receipt.get("sha256") != {name: digests["science/" + name] for name in SCIENCE_FILES - {"receipt.json"}}
                    or _loads(raw("ops-verify.json")) != expected
                    or controller.get("receipt") != expected or controller.get("status") != "verified-complete"
                    or controller.get("scientific_complete") is not True
                    or controller.get("stage_sha256") != source.stage_sha256
                    or controller.get("approval_sha256") != source.approval_sha256
                    or archive.get("sha256") != source.return_sha256 or archive.get("size") != os.fstat(handle.fileno()).st_size
                    or archive.get("stage_sha256") != source.stage_sha256 or archive.get("completion_claim") is not True
                    or archive.get("approval_sha256") != source.approval_sha256 or archive.get("archive") != "public-export.tar"
                    or manifest.get("files_sha256") != {name: value for name, value in digests.items()
                                                       if name not in {"export-manifest.json", "public-output.sha256"}}
                    or manifest.get("stage_sha256") != source.stage_sha256
                    or manifest.get("approval_sha256") != source.approval_sha256 or manifest.get("completion_claim") is not True
                    or manifest.get("missing_scientific_files") != []):
                raise ValueError("Authenticated historical completion/receipt/context binding does not replay")
            checksums = "".join(f"{digests[name]}  {name}\n" for name in sorted(digests) if name != "public-output.sha256")
            if raw("public-output.sha256") != checksums.encode("ascii"):
                raise ValueError("Historical export checksums differ")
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


def _references(root, source, freeze, rows, selected, operation=None):
    """Selections for both sessions are final before this function is called."""
    wanted = {identity(row): row for row in selected}
    if len(selected) != 8 or len(wanted) != 8:
        raise ValueError("Exactly eight distinct historical bridges required per session")
    found, identities = {}, []
    binding = _binding(source, freeze)
    with _verified_return(root, source, freeze, operation) as (bundle, member):
        with bundle.extractfile(member) as stream:
            for raw in stream:
                if not raw.endswith(b"\n") or len(raw) > MAX_BYTES:
                    raise ValueError("Malformed historical scientific JSONL row")
                fields = _identity_fields(raw)
                row_id = identity(fields)
                if fields.get("key") != key(fields):
                    raise ValueError("Historical scientific key/identity mismatch")
                identities.append(row_id)
                if row_id not in wanted:
                    continue
                if row_id in found:
                    raise ValueError("Duplicate selected historical scientific row")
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
                    raise ValueError("Selected historical raw-letter projection/context binding mismatch")
                found[row_id] = {**context, "reference_logprob_A": values["A"], "reference_logprob_B": values["B"],
                                 "tolerance": 1e-5, "source_score_sha256": _sha(raw)}
    if identities != [identity(row) for row in rows] or set(found) != set(wanted):
        raise ValueError("Missing, extra, duplicate or reordered historical scientific cell")
    return [found[identity(row)] for row in selected]


def reference_digest(bridges):
    return _sha(_compact([{**_selector(row), **{name: row[name] for name in
                        ("reference_logprob_A", "reference_logprob_B", "source_score_sha256")}} for row in bridges]))


def _validate_references(source, bridges, selected):
    if not isinstance(bridges, list) or len(bridges) != 8:
        raise ValueError("Exactly eight historical raw-letter bridges required per session")
    for actual, expected in zip(bridges, selected, strict=True):
        if (not isinstance(actual, dict) or set(actual) != set(expected) | REFERENCE_FIELDS
                or {name: value for name, value in actual.items() if name not in REFERENCE_FIELDS} != expected
                or actual.get("tolerance") != 1e-5):
            raise ValueError("Historical bridge context differs from exact frozen parent context")
        values = [actual["reference_logprob_" + letter] for letter in ("A", "B")]
        checksum = actual["source_score_sha256"]
        if (any(type(value) not in (int, float) or not math.isfinite(value) or value > 0 for value in values)
                or math.fsum(math.exp(value) for value in values) > 1 + 1e-6
                or not isinstance(checksum, str) or len(checksum) != 64 or any(char not in "0123456789abcdef" for char in checksum)):
            raise ValueError("Malformed historical raw-letter reference")
    if reference_digest(bridges) != source.reference_sha256:
        raise ValueError("Historical reference lookup differs from authenticated selected rows")


def _stimuli(stage):
    path = _safe(stage) / "stimuli.py"
    raw = _read(path)
    module = ModuleType("_letter_diagnostic_stimuli")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _sanity(stage, root, old_plan):
    helper = _stimuli(stage)
    original = helper.bridge_rows(root, label_layout="AB")
    swapped = helper.bridge_rows(root, label_layout="BA")
    if original != old_plan["bridge_sanity"]:
        raise ValueError("Original Add-one sanity contexts changed")
    if (len(original) != 2 or len(swapped) != 2
            or [row["order"] for row in swapped] != list(ORDERS)
            or any(row.get("condition") != "synthetic_ba" or row.get("label_layout") != "BA"
                   or row.get("letters") != _letters(row["order"], "BA")
                   or row.get("min_switch_probability") != 0.9
                   or any(name in row for name in REFERENCE_FIELDS) for row in swapped)):
        raise ValueError("Fresh BA sanity requires swapped targets without old numerical references")
    return original, swapped


def _plan(parents, original, swapped, selections, bridges, rows):
    old_plan = parents[SOURCES[0].run_id][3]
    extrema = select_extrema(rows)
    return {"schema": RUN_ID + "-diagnostic-plan-v1", "bridge_sanity": original,
            "swapped_sanity": swapped, "historical_bridges": bridges,
            "historical_selection": [_selector(row, label="shortest" if index % 2 == 0 else "longest")
                                     for selected in selections for index, row in enumerate(selected)],
            "extrema": [_selector(row, label="shortest" if index % 2 == 0 else "longest")
                        for index, row in enumerate(extrema)],
            "repeats": [_selector(row) for row in select_repeats(extrema)],
            "counts": dict(COUNTS), "thresholds": dict(THRESHOLDS), "tokenizer": old_plan["tokenizer"],
            "synthetic_source_sha256": old_plan["synthetic_source_sha256"],
            "source_parents": {source.run_id: {"stage_sha256": source.stage_sha256,
                                              "return_sha256": source.return_sha256,
                                              "receipt_sha256": source.receipt_sha256,
                                              "approval_sha256": source.approval_sha256,
                                              "controller_verify_sha256": source.controller_verify_sha256,
                                              "selected_references_sha256": source.reference_sha256,
                                              "input_sha256": _binding(source, parents[source.run_id][0])["input_sha256"]}
                               for source in SOURCES},
            "selection_before_scientific_decode": True, "unselected_historical_outcomes_shipped": False,
            "comparator_reuse_requires_all_bridges": True}


def build_plan(root, stage, rows, *, controller_sources=None):
    """Controller only: authenticate both returns and decode sixteen selected rows."""
    parents = _public(root)
    coverage(parents[SOURCES[0].run_id][1], rows)
    if controller_sources is not None and (not isinstance(controller_sources, dict)
                                          or set(controller_sources) != {source.run_id for source in SOURCES}):
        raise ValueError("Controller sources must name exactly both historical parent operations")
    selections = [select_extrema(parents[source.run_id][2], source.arms) for source in SOURCES]
    original, swapped = _sanity(stage, root, parents[SOURCES[0].run_id][3])
    bridges = []
    for source, selected in zip(SOURCES, selections, strict=True):
        freeze, _, old_rows, _ = parents[source.run_id]
        operation = None if controller_sources is None else controller_sources[source.run_id]
        selected_bridges = _references(root, source, freeze, old_rows, selected, operation)
        _validate_references(source, selected_bridges, selected)
        bridges.extend(selected_bridges)
    if bridges[:8] != parents[SOURCES[1].run_id][3]["old_full_bridges"]:
        raise ValueError("Original full-session bridge references differ from their prior authenticated commitment")
    plan = _plan(parents, original, swapped, selections, bridges, rows)
    validate_plan(root, stage, rows, plan)
    return plan


def validate_plan(root, stage, rows, plan):
    """Portable CPU replay: public parents only; never open historical returns."""
    parents = _public(root)
    coverage(parents[SOURCES[0].run_id][1], rows)
    selections = [select_extrema(parents[source.run_id][2], source.arms) for source in SOURCES]
    if not isinstance(plan, dict) or not isinstance(plan.get("historical_bridges"), list) or len(plan["historical_bridges"]) != 16:
        raise ValueError("Exactly sixteen two-session historical bridges required")
    bridges = plan["historical_bridges"]
    for index, (source, selected) in enumerate(zip(SOURCES, selections, strict=True)):
        _validate_references(source, bridges[index * 8:(index + 1) * 8], selected)
    if bridges[:8] != parents[SOURCES[1].run_id][3]["old_full_bridges"]:
        raise ValueError("Original full-session bridge references differ from their prior authenticated commitment")
    original, swapped = _sanity(stage, root, parents[SOURCES[0].run_id][3])
    if plan != _plan(parents, original, swapped, selections, bridges, rows):
        raise ValueError("Diagnostic schema, groups, ordering, targets, ties, counts, thresholds or source commitments changed")
    return plan
