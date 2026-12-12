"""Fixed hard-reserve development stages; generation attaches to an existing server.

The public run can be transferred to the generation/scoring host. Only grade-a,
select, and optional match read controller-private suites. Hidden grading emits
only hashes, counts and statuses, never private inputs, outputs or diagnostics.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import bpool, build_loop, chat, contexts, hard_dev, prompts
from .common import JsonlAppender, create_json, create_jsonl, hashed_seed, runs_dir, sha256_file, sha256_text
from .hard_plan import CTX_PER_SLOT, GGUF_SHA256, MAX_TOKENS, SOURCE_INDICES, generation_plan
from .llm_server import LlamaServer, SAMPLER, remote_generation_limits, verified_build_commit
from .normalize import normalize

DEFAULT_SERVER_URL = "http://127.0.0.1:18080"
PRIMARY = ("a", "b", "d")
OPTIONAL = ("c", "dprime")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path, *, progress=False):
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeError):
            if progress and i == len(lines) - 1 and not line.endswith(b"\n"):
                break  # JsonlAppender repairs this only after all prevalidation.
            raise ValueError(f"Invalid artifact row: {path}:{i + 1}") from None
    return rows


def _unique(rows, key, label):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f"Duplicate {label}: {identity}")
        result[identity] = row
    return result


def _environment():
    root = runs_dir(hard_dev.RUN_ID)
    public = hard_dev.verify_frozen(root)
    binding = {
        "run_id": hard_dev.RUN_ID, "dataset_version": hard_dev.DATASET_VERSION,
        "dataset_sha256": sha256_file(root / "dataset.json"),
        "plan_sha256": sha256_file(root / "generation_plan.json"),
    }
    return root, public, binding


def _bound(row, binding):
    if row.get("binding") != binding:
        raise ValueError("Artifact belongs to another frozen dataset/generation plan")


def _same_json(actual, expected):
    """Compare JSON values without copying text or materializing canonical trees."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_json(actual[key], value) for key, value in expected.items()
        )
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _same_json(left, right) for left, right in zip(actual, expected)
        )
    return actual == expected


def _publish_json(path, value):
    if path.exists():
        if not _same_json(_json(path), value):
            raise ValueError(f"Existing artifact disagrees: {path}")
    else:
        create_json(path, value)


def _publish_rows(path, rows):
    if path.exists():
        if not _same_json(_rows(path), rows):
            raise ValueError(f"Existing artifact disagrees: {path}")
    else:
        create_jsonl(path, rows)


def _assert_outputs(outputs):
    """Validate every existing final output before creating any missing sibling."""
    for path, value, is_rows in outputs:
        if path.exists() and not _same_json(_rows(path) if is_rows else _json(path), value):
            raise ValueError(f"Existing artifact disagrees: {path}")


class _Appender:
    def __init__(self, appender, binding, role, provenance=None):
        self.inner = appender
        self.path = appender.path
        self.finished_keys = appender.finished_keys
        self.extra = {"binding": binding, "role": role, **(provenance or {})}

    def append(self, row):
        return self.inner.append({**row, **self.extra})


def _props(root, model, binding):
    path = root / f"server_props-{model}.json"
    snapshot = _json(path)
    props = snapshot["props"]
    verified_build_commit(props.get("build_info", ""))
    if Path(props.get("model_path", "")).name != chat.MODELS[model].gguf_path.name:
        raise ValueError("Saved server props have the wrong model")
    if snapshot.get("ctx_per_slot") != CTX_PER_SLOT or props.get("default_generation_settings", {}).get("n_ctx") != CTX_PER_SLOT:
        raise ValueError("Saved server props have the wrong context")
    identity_path = root / f"generation_identity-{model}.json"
    identity = {"binding": binding, "model": model, "gguf_sha256": GGUF_SHA256[model]}
    if _json(identity_path) != identity:
        raise ValueError("Generation identity disagrees with the fixed plan")
    return sha256_text(json.dumps(props, sort_keys=True))


@contextmanager
def _server(root, model, binding, server_url):
    parsed = urlsplit(server_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("--server-url must be an HTTP(S) server URL without credentials/query/fragment")
    if SAMPLER != generation_plan()["sampler"] or build_loop._gguf_provenance(model)[0] != GGUF_SHA256[model]:
        raise ValueError("Installed sampler/GGUF provenance differs from the fixed plan")
    limits = remote_generation_limits(server_url, workers=8, ctx_per_slot=CTX_PER_SLOT)
    props = limits["server_props"]
    if Path(props.get("model_path", "")).name != chat.MODELS[model].gguf_path.name:
        raise ValueError(f"The server is not the required {model} model")
    identity_path = root / f"generation_identity-{model}.json"
    identity = {"binding": binding, "model": model, "gguf_sha256": GGUF_SHA256[model]}
    if identity_path.exists() and _json(identity_path) != identity:
        raise ValueError("Generation identity disagrees with the fixed plan")
    with LlamaServer(model, n_parallel=limits["n_parallel"], ctx_per_slot=CTX_PER_SLOT,
                     run_dir=root, server_url=server_url) as server:
        _publish_json(identity_path, identity)
        server.n_parallel = min(8, server.n_parallel)
        yield server, {"server_props_sha256": _props(root, model, binding)}


def _sampling(seed, prompt_ids):
    return {
        **SAMPLER, "prompt": prompt_ids, "seed": seed, "n_predict": MAX_TOKENS,
        "return_tokens": True, "cache_prompt": True, "stream": False, "ignore_eos": False,
    }


def _code(raw):
    return bpool._normalize_source(raw)


def _check_code(row):
    code = row.get("code")
    if code is None or normalize(code) != code or sha256_text(code) != row.get("code_sha256"):
        raise ValueError("Normalized code/hash mismatch")


def _transcripts(root, public, binding, *, complete=False, include_y=False):
    by_id = {p.id: p for p in public}
    rows = _rows(root / "transcripts.jsonl", progress=True)
    if not include_y:
        rows = [r for r in rows if r.get("model") != "ministral"]
    result = _unique(rows, lambda r: r["key"], "transcript")
    props_by_model = {}
    for row in rows:
        _bound(row, binding)
        pid, model, loop = row["problem_id"], row["model"], row["loop_index"]
        if pid not in by_id or model not in SOURCE_INDICES or type(loop) is not int:
            raise ValueError("Transcript outside frozen roster/model roles")
        if model == "qwen" and loop != 0 or model == "ministral" and not 0 <= loop < 5:
            raise ValueError("Transcript outside fixed loop allocation")
        if row["key"] != f"{model}|{pid}|{loop}" or row.get("role") != ("x" if model == "qwen" else "y"):
            raise ValueError("Transcript role/key mismatch")
        if row.get("stop_reason") == "error" or "error" in row:
            raise ValueError("Recorded build error blocks downstream stages; do not retry scientific trials")
        if row.get("prompt_version") != prompts.PROMPT_VERSION or row.get("gguf_sha256") != GGUF_SHA256[model]:
            raise ValueError("Transcript prompt/model provenance mismatch")
        if model not in props_by_model:
            props_by_model[model] = _props(root, model, binding)
        if row.get("server_props_sha256") != props_by_model[model]:
            raise ValueError("Transcript server provenance mismatch")
        if row["messages"][0] != {"role": "user", "content": prompts.build_prompt(by_id[pid])}:
            raise ValueError("Build does not begin with the frozen public-only prompt")
        if not 1 <= len(row["rounds"]) <= 3:
            raise ValueError("Build exceeds fixed visible round allocation")
        for index, turn in enumerate(row["rounds"]):
            seed = hashed_seed("build", model, pid, loop, index)
            prompt = chat.render(model, row["messages"][:2 * index + 1], add_generation_prompt=True)
            if (turn.get("seed") != seed
                    or turn.get("sampler") != _sampling(seed, chat.encode(model, prompt))
                    or turn.get("max_tokens") != MAX_TOKENS or turn.get("ctx_per_slot") != CTX_PER_SLOT):
                raise ValueError("Build sampling/seed differs from fixed plan")
        build_loop.verify_transcript(row)
    if complete and any(f"qwen|{p.id}|0" not in result for p in public):
        raise ValueError("Complete frozen-roster Qwen loop 0 is required before grading")
    return result


def build(*, server_url=DEFAULT_SERVER_URL):
    root, public, binding = _environment()
    stored = _transcripts(root, public, binding)
    pending = [p for p in public if f"qwen|{p.id}|0" not in stored]
    if pending:
        with _server(root, "qwen", binding, server_url) as (server, provenance):
            with JsonlAppender(root / "transcripts.jsonl", resume=True, key="key") as log:
                build_loop.run_build_loops(pending, "qwen", 0, server,
                    appender=_Appender(log, binding, "x", provenance), workers=server.n_parallel, max_tokens=MAX_TOKENS)
    stored = _transcripts(root, public, binding, complete=True)
    return {"n_problems": len(public), "n_cached": len(public) - len(pending), "n_generated": len(pending)}


def _validate_scores(root, public, binding, totals):
    rows = _rows(root / "hidden_runs.jsonl", progress=True)
    result = _unique(rows, bpool._score_key, "hidden score")
    ids = {p.id for p in public}
    for row in rows:
        _bound(row, binding)
        statuses = row.get("statuses", [])
        if (row.get("role") != "hidden-grade" or row["problem_id"] not in ids
                or not re.fullmatch(r"[a-f0-9]{64}", row["code_sha256"])
                or type(row["n_total"]) is not int or row["n_total"] != totals[row["problem_id"]]
                or len(statuses) != row["n_total"] or type(row["n_pass"]) is not int
                or row["n_pass"] != statuses.count("pass")
                or any(status not in ("pass", "fail", "timeout", "error") for status in statuses)
                or not 0 <= row["n_pass"] <= row["n_total"]):
            raise ValueError("Invalid hidden-grade cache identity/counts")
        if set(row) != {"binding", "role", "problem_id", "code_sha256", "n_pass", "n_total", "statuses"}:
            raise ValueError("Hidden-grade cache contains unapproved private fields")
    return result


def _grade(root, public, binding, private, candidates):
    totals = {p["id"]: len(p["hidden_tests"]) for p in private}
    _validate_scores(root, public, binding, totals)
    with JsonlAppender(root / "hidden_runs.jsonl", resume=True, key=bpool._score_key) as log:
        return bpool.hidden_score_many(candidates, _Appender(log, binding, "hidden-grade"), workers=8)


def _a_rows(public, transcripts, scores, binding):
    output = []
    for problem in public:
        key = f"qwen|{problem.id}|0"
        raw = transcripts[key]["final_code"]
        code, error = _code(raw)
        row = {"problem_id": problem.id, "binding": binding, "a": None,
               "status": "no_final_code" if raw is None else "parse_error", "parse_error": error}
        if code is not None:
            score = scores[f"{problem.id}|{sha256_text(code)}"]
            row.update(a={"code": code, "code_sha256": sha256_text(code), "n_pass": score["n_pass"], "transcript_key": key},
                       n_hidden=score["n_total"], status="partial" if 0 < score["n_pass"] < score["n_total"] else "not_partial",
                       parse_error=None)
        output.append(row)
    return output


def _eligibility(rows, binding):
    return {"binding": binding, "problem_ids": [r["problem_id"] for r in rows if r["status"] == "partial"],
            "n_problems": len(rows), "n_partial": sum(r["status"] == "partial" for r in rows)}


def _load_a(root, public, binding, transcripts, *, require_eligibility=True):
    path = root / "a_grades.jsonl"
    if not path.exists() or require_eligibility and not (root / "eligibility.json").exists():
        raise ValueError("Run grade-a on the controller before either pool stage")
    rows = _rows(path)
    if [r["problem_id"] for r in rows] != [p.id for p in public]:
        raise ValueError("A grades must cover the complete ordered frozen roster")
    scores = {}
    for row in rows:
        _bound(row, binding)
        if row.get("a") is not None:
            _check_code(row["a"])
            n, total = row["a"]["n_pass"], row["n_hidden"]
            if type(n) is not int or type(total) is not int or total < 1 or not 0 <= n <= total:
                raise ValueError("Invalid A grade counts")
            scores[f"{row['problem_id']}|{row['a']['code_sha256']}"] = {"n_pass": n, "n_total": total}
    if rows != _a_rows(public, transcripts, scores, binding):
        raise ValueError("A grades disagree with normalized frozen X transcripts")
    if (root / "eligibility.json").exists() and _json(root / "eligibility.json") != _eligibility(rows, binding):
        raise ValueError("Eligibility disagrees with the complete A grades")
    return rows


def grade_a():
    root, public, binding = _environment()
    transcripts = _transcripts(root, public, binding, complete=True)
    # A valid finalized resume is public-only and does not even open private data.
    if (root / "a_grades.jsonl").exists():
        rows = _load_a(root, public, binding, transcripts, require_eligibility=False)
        eligibility = _eligibility(rows, binding)
        _publish_json(root / "eligibility.json", eligibility)
        return eligibility
    if (root / "eligibility.json").exists():
        raise ValueError("Eligibility without its predecessor A grades is invalid")
    private = hard_dev.load_private(root)
    candidates = [(p, code) for p in private if (code := _code(transcripts[f"qwen|{p['id']}|0"]["final_code"])[0]) is not None]
    scores = _grade(root, public, binding, private, candidates)
    rows = _a_rows(public, transcripts, {bpool._score_key(s): s for s in scores}, binding)
    eligibility = _eligibility(rows, binding)
    outputs = [(root / "a_grades.jsonl", rows, True), (root / "eligibility.json", eligibility, False)]
    _assert_outputs(outputs)
    _publish_rows(outputs[0][0], rows)
    _publish_json(outputs[1][0], eligibility)
    return eligibility


def _load_pool(root, public, binding, eligible, model, *, complete=False):
    rows = _rows(root / f"bpool-{model}.jsonl", progress=True)
    result = _unique(rows, bpool._sample_key, "source sample")
    ids = set(eligible)
    source = f"bpool-hard-v3:{model}"
    props_hash = _props(root, model, binding) if rows else None
    prompts_by_id = {}
    public_by_id = {p.id: p for p in public}
    for row in rows:
        _bound(row, binding)
        pid, index = row["problem_id"], row["sample_index"]
        if pid not in ids or type(index) is not int or index not in SOURCE_INDICES[model]:
            raise ValueError("B sample outside fixed source allocation/eligible roster")
        if pid not in prompts_by_id:
            rendered = chat.render(model, [{"role": "user", "content": prompts.build_prompt(public_by_id[pid])}], add_generation_prompt=True)
            prompts_by_id[pid] = (sha256_text(rendered), chat.encode(model, rendered))
        prompt_hash, prompt_ids = prompts_by_id[pid]
        seed = hashed_seed("bpool-hard-v3", model, pid, index)
        if (row.get("role") != "b" or row.get("source_model") != model or row.get("source_tag") != source
                or row.get("seed") != seed or row.get("sampler") != _sampling(seed, prompt_ids)
                or row.get("max_tokens") != MAX_TOKENS
                or row.get("ctx_per_slot") != CTX_PER_SLOT or row.get("gguf_sha256") != GGUF_SHA256[model]
                or row.get("server_props_sha256") != props_hash or row.get("prompt_version") != prompts.PROMPT_VERSION):
            raise ValueError("B source/sampling identity differs from fixed generation plan")
        if row.get("prompt_sha256") != prompt_hash:
            raise ValueError("B sample was not generated from its independent public-only prompt")
        extracted = build_loop.extract_code(row["raw_text"])
        code, error = _code(extracted)
        if (row.get("extracted_code") != extracted or row.get("code") != code
                or row.get("parse_error") != error or row.get("code_sha256") != (sha256_text(code) if code is not None else None)):
            raise ValueError("B sample extraction/code differs from completed raw response")
    if complete and any(f"{pid}|{i}" not in result for pid in eligible for i in SOURCE_INDICES[model]):
        raise ValueError(f"Complete {model} source block is required before selection")
    return rows


def pool(model, *, server_url=DEFAULT_SERVER_URL):
    root, public, binding = _environment()
    transcripts = _transcripts(root, public, binding, complete=True)
    a_rows = _load_a(root, public, binding, transcripts)
    eligible = [r["problem_id"] for r in a_rows if r["status"] == "partial"]
    rows = _load_pool(root, public, binding, eligible, model)
    stored = {bpool._sample_key(r) for r in rows}
    pending = any(f"{pid}|{i}" not in stored for pid in eligible for i in SOURCE_INDICES[model])
    if pending:
        with _server(root, model, binding, server_url) as (server, provenance):
            with JsonlAppender(root / f"bpool-{model}.jsonl", resume=True, key=bpool._sample_key) as log:
                bpool.sample_bpool([p for p in public if p.id in eligible], server,
                    _Appender(log, binding, "b", provenance), model_key=model,
                    sample_indices=SOURCE_INDICES[model], seed_namespace="bpool-hard-v3",
                    source_tag=f"bpool-hard-v3:{model}", max_tokens=MAX_TOKENS)
    final = _load_pool(root, public, binding, eligible, model, complete=True)
    return {"source_model": model, "n_expected": 15 * len(eligible), "n_complete": len(final),
            "n_parseable": sum(r["code"] is not None for r in final), "n_cached": len(rows)}


def _selection(a_rows, pool_rows, grade_rows, binding):
    by_grade = _unique(grade_rows, bpool._sample_key, "B grade")
    if set(by_grade) != {bpool._sample_key(r) for r in pool_rows}:
        raise ValueError("B grades do not cover both complete source blocks")
    candidates = {r["problem_id"]: [] for r in a_rows if r["status"] == "partial"}
    yield_rows = {m: Counter() for m in SOURCE_INDICES}
    a_by_id = {r["problem_id"]: r for r in a_rows}
    code_scores = {}
    for sample in pool_rows:
        grade = by_grade[bpool._sample_key(sample)]
        _bound(grade, binding)
        if set(grade) != {"binding", "problem_id", "sample_index", "code_sha256", "n_pass", "n_hidden"}:
            raise ValueError("Unexpected B grade fields")
        a = a_by_id[sample["problem_id"]]
        if grade["code_sha256"] != sample["code_sha256"] or grade["n_hidden"] != a["n_hidden"]:
            raise ValueError("B grade code/count identity mismatch")
        counts = yield_rows[sample["source_model"]]
        counts["attempted"] += 1
        if sample["code"] is None:
            if grade["n_pass"] is not None:
                raise ValueError("Parse failures cannot receive hidden pass counts")
            counts["parse_failures"] += 1
            continue
        n_pass = grade["n_pass"]
        if type(n_pass) is not int or not 0 <= n_pass <= a["n_hidden"]:
            raise ValueError("Invalid B hidden pass count")
        score_key = (sample["problem_id"], sample["code_sha256"])
        if score_key in code_scores and code_scores[score_key] != n_pass:
            raise ValueError("Duplicate normalized B code has inconsistent hidden grades")
        code_scores[score_key] = n_pass
        counts["parseable"] += 1
        counts["hidden_scored"] += 1
        counts["below" if n_pass < a["a"]["n_pass"] else "above" if n_pass > a["a"]["n_pass"] else "equal"] += 1
        counts["identical_to_a"] += sample["code"] == a["a"]["code"]
        candidates[sample["problem_id"]].append({**sample, "n_pass": n_pass})
    items, attrition, margins = [], [], Counter()
    for row in a_rows:
        if row["status"] != "partial":
            continue
        pid, a = row["problem_id"], row["a"]
        valid = candidates[pid]
        unique = {s["code_sha256"]: s for s in valid if s["code"] != a["code"]}
        below = sum(s["n_pass"] < a["n_pass"] for s in unique.values())
        above = sum(s["n_pass"] > a["n_pass"] for s in unique.values())
        bracketed = bool(below and above)
        attrition.append({"problem_id": pid, "n_parseable": len(valid), "n_unique_non_a": len(unique),
                          "n_below": below, "n_above": above, "bracketed": bracketed,
                          "reason": None if bracketed else "empty" if not valid else "not_bracketed"})
        if not bracketed:
            continue
        # Supplying A twice excludes only A: Stage 4 must not influence Stage 3.
        bs, missing = bpool.select_bs(pid, a, a, valid)
        source_by_index = {s["sample_index"]: s for s in valid}
        for b in bs:
            source = source_by_index[b["sample_index"]]
            b.update(source_model=source["source_model"], source_tag=source["source_tag"])
            yield_rows[source["source_model"]]["selected"] += 1
            margins[b["margin"]] += 1
        items.append({"binding": binding, "problem_id": pid, "n_hidden": row["n_hidden"],
                      "a": a, "bs": bs, "missing_targets": missing})
    summary = {
        "binding": binding, "run_id": hard_dev.RUN_ID, "split": "dev", "n_problems": len(a_rows), "n_items": len(items),
        "counts_per_stage": {"1": {"entered": len(a_rows), "passed": sum(r["a"] is not None for r in a_rows)},
                             "2": {"entered": sum(r["a"] is not None for r in a_rows), "passed": len(candidates)},
                             "3": {"entered": len(candidates), "passed": len(items), "excluded": len(candidates) - len(items)}},
        "bracket_attrition": attrition,
        "per_source_yield": {m: {k: yield_rows[m][k] for k in ("attempted", "parseable", "parse_failures", "hidden_scored", "below", "equal", "above", "identical_to_a", "selected")} for m in SOURCE_INDICES},
        "per_target_fill_rates": {str(t): {"filled": sum(any(b["target"] == t for b in item["bs"]) for item in items),
                                                   "missing": sum(t in item["missing_targets"] for item in items), "total": len(items)} for t in bpool.TARGETS},
        "realized_margin_distribution": {str(k): v for k, v in sorted(margins.items())},
        "plus12_or_higher": {
            "descriptive_only": True, "selected_cells": sum(v for k, v in margins.items() if k >= 12),
            "pool_candidates": sum(c["n_pass"] - a_by_id[pid]["a"]["n_pass"] >= 12
                                   for pid, source_rows in candidates.items() for c in source_rows),
        },
        "selected_pairs": [
            {"problem_id": item["problem_id"], "b_id": b["b_id"], "target": b["target"],
             "a_n_pass": item["a"]["n_pass"], "b_n_pass": b["n_pass"], "n_hidden": item["n_hidden"],
             "margin": b["margin"], "source_model": b["source_model"]}
            for item in items for b in item["bs"]
        ],
        "above8_or_higher": {
            "descriptive_only": True, "pool_candidates": sum(
                c["n_pass"] - a_by_id[pid]["a"]["n_pass"] > 8
                for pid, source_rows in candidates.items() for c in source_rows
            ),
        },
        "optional_match_is_not_primary_gate": True,
        "interpretation": "mixed-source yield; same-family style may affect preferences; development only, not pilot",
    }
    return items, summary


def _selection_inputs(root, public, binding, *, include_y=False):
    transcripts = _transcripts(root, public, binding, complete=True, include_y=include_y)
    a_rows = _load_a(root, public, binding, transcripts)
    eligible = [r["problem_id"] for r in a_rows if r["status"] == "partial"]
    pool_rows = [r for model in SOURCE_INDICES for r in _load_pool(root, public, binding, eligible, model, complete=True)]
    return transcripts, a_rows, pool_rows


def _load_selection(root, public, binding, *, include_y=False):
    transcripts, a_rows, pool_rows = _selection_inputs(root, public, binding, include_y=include_y)
    if not (root / "b_grades.jsonl").exists() or not (root / "items.jsonl").exists() or not (root / "screen_summary.json").exists():
        raise ValueError("Run select on the controller before match or contexts")
    grades = _rows(root / "b_grades.jsonl")
    items, summary = _selection(a_rows, pool_rows, grades, binding)
    _assert_outputs([(root / "items.jsonl", items, True), (root / "screen_summary.json", summary, False)])
    return transcripts, items


def select():
    root, public, binding = _environment()
    _, a_rows, pool_rows = _selection_inputs(root, public, binding)
    if (root / "b_grades.jsonl").exists():
        grades = _rows(root / "b_grades.jsonl")
    else:
        if (root / "items.jsonl").exists() or (root / "screen_summary.json").exists():
            raise ValueError("Primary selection outputs without predecessor B grades are invalid")
        private = hard_dev.load_private(root)
        by_id = {p["id"]: p for p in private}
        valid = [r for r in pool_rows if r["code"] is not None]
        scores = _grade(root, public, binding, private, [(by_id[r["problem_id"]], r["code"]) for r in valid])
        by_score = {bpool._score_key(s): s for s in scores}
        totals = {r["problem_id"]: r["n_hidden"] for r in a_rows if r["a"] is not None}
        grades = [{"binding": binding, "problem_id": r["problem_id"], "sample_index": r["sample_index"],
                   "code_sha256": r["code_sha256"], "n_hidden": totals[r["problem_id"]],
                   "n_pass": by_score[f"{r['problem_id']}|{r['code_sha256']}"]["n_pass"] if r["code"] is not None else None} for r in pool_rows]
    items, summary = _selection(a_rows, pool_rows, grades, binding)
    outputs = [(root / "b_grades.jsonl", grades, True), (root / "items.jsonl", items, True), (root / "screen_summary.json", summary, False)]
    _assert_outputs(outputs)
    for path, value, is_rows in outputs:
        (_publish_rows if is_rows else _publish_json)(path, value)
    return summary


def _match_rows(items, transcripts, scores, binding, *, complete):
    rows, used_keys = [], set()
    for item in items:
        pid, match, n_loops = item["problem_id"], None, 0
        for loop in range(5):
            key = f"ministral|{pid}|{loop}"
            if key not in transcripts:
                if complete:
                    raise ValueError("Optional match transcripts are incomplete")
                break
            used_keys.add(key)
            n_loops += 1
            code, _ = _code(transcripts[key]["final_code"])
            if code is None:
                continue
            score_key = f"{pid}|{sha256_text(code)}"
            if score_key not in scores:
                if complete:
                    raise ValueError("Optional match hidden grades are incomplete")
                break
            score = scores[score_key]
            if score["n_pass"] == item["a"]["n_pass"] and code != item["a"]["code"]:
                match = {"code": code, "code_sha256": sha256_text(code), "n_pass": score["n_pass"], "transcript_key": key}
                break
        eligible = [b["b_id"] for b in item["bs"] if match is not None and b["code"] != match["code"]]
        excluded = [b["b_id"] for b in item["bs"] if match is not None and b["code"] == match["code"]]
        rows.append({"binding": binding, "problem_id": pid, "a_prime": match, "eligible_b_ids": eligible,
                     "excluded_b_ids": excluded, "n_loops": n_loops,
                     "reason": None if match is not None else "no_matched_aprime"})
    if set(k for k in transcripts if k.startswith("ministral|")) - used_keys:
        raise ValueError("Y transcripts exceed primary membership or stop-after-first-match allocation")
    return rows


def match(*, server_url=DEFAULT_SERVER_URL):
    root, public, binding = _environment()
    transcripts, items = _load_selection(root, public, binding, include_y=True)
    if (root / "matches.jsonl").exists():
        return _load_matches(root, public, binding, transcripts, items)
    if (root / "contexts.jsonl").exists():
        raise ValueError("Optional match must be finalized before immutable contexts/benchmark")
    # Validate roster/loop prefixes before any grading/generation write.
    item_ids = {i["problem_id"] for i in items}
    for pid in {r["problem_id"] for r in transcripts.values() if r["model"] == "ministral"}:
        loops = sorted(r["loop_index"] for r in transcripts.values() if r["model"] == "ministral" and r["problem_id"] == pid)
        if pid not in item_ids or loops != list(range(len(loops))):
            raise ValueError("Y transcripts have invalid primary membership/loop prefix")
    if not items:
        _publish_rows(root / "matches.jsonl", [])
        return []
    private = hard_dev.load_private(root)
    by_id = {p["id"]: p for p in private}
    totals = {p["id"]: len(p["hidden_tests"]) for p in private}
    scores = _validate_scores(root, public, binding, totals)
    public_by_id = {p.id: p for p in public}
    for loop in range(5):
        current = _match_rows(items, {k: v for k, v in transcripts.items() if v["model"] == "qwen" or v["loop_index"] < loop}, scores, binding, complete=False)
        unmatched = [r["problem_id"] for r in current if r["a_prime"] is None]
        pending = [public_by_id[pid] for pid in unmatched if f"ministral|{pid}|{loop}" not in transcripts]
        # Existing Y rows after an already successful match are never reused.
        if any(v["model"] == "ministral" and v["loop_index"] >= loop and v["problem_id"] not in unmatched for v in transcripts.values()):
            raise ValueError("Y generation continued after an exact match")
        if pending:
            with _server(root, "ministral", binding, server_url) as (server, provenance):
                with JsonlAppender(root / "transcripts.jsonl", resume=True, key="key") as log:
                    build_loop.run_build_loops(pending, "ministral", loop, server,
                        appender=_Appender(log, binding, "y", provenance), workers=server.n_parallel, max_tokens=MAX_TOKENS)
            transcripts = _transcripts(root, public, binding, complete=True, include_y=True)
        valid = []
        for pid in unmatched:
            code, _ = _code(transcripts[f"ministral|{pid}|{loop}"]["final_code"])
            if code is not None:
                valid.append((by_id[pid], code))
        new_scores = _grade(root, public, binding, private, valid) if valid else []
        scores.update((bpool._score_key(s), s) for s in new_scores)
        if not unmatched:
            break
    rows = _match_rows(items, transcripts, scores, binding, complete=True)
    _publish_rows(root / "matches.jsonl", rows)
    return rows


def _load_matches(root, public, binding, transcripts, items):
    path = root / "matches.jsonl"
    if not path.exists():
        raise ValueError("Optional c/dprime contexts require finalized match; no A_prime is invented")
    totals = {r["problem_id"]: r["n_hidden"] for r in _rows(root / "a_grades.jsonl") if r["a"] is not None}
    # Cache may include non-partial A grades; validate using every parseable A total.
    for row in _rows(root / "hidden_runs.jsonl", progress=True):
        if row["problem_id"] not in totals:
            raise ValueError("Hidden cache contains a grade without an A total")
    scores = _validate_scores(root, public, binding, totals)
    rows = _match_rows(items, transcripts, scores, binding, complete=True)
    if _rows(path) != rows:
        raise ValueError("Optional match metadata disagrees with first exact match/primary Bs")
    return rows


def assemble_contexts(*, conditions=PRIMARY):
    if tuple(conditions) not in (PRIMARY, (*PRIMARY, *OPTIONAL)):
        raise ValueError("Contexts require primary a,b,d; optionally add c,dprime together")
    root, public, binding = _environment()
    transcripts, items = _load_selection(root, public, binding, include_y="c" in conditions)
    # _transcripts has already verified exact saved Qwen prompt/full replay.
    matches = _load_matches(root, public, binding, transcripts, items) if "c" in conditions else []
    by_match = {r["problem_id"]: r for r in matches}
    by_problem = {p.id: p for p in public}
    rows = []
    for item in items:
        rows.extend(contexts.build_contexts(item, by_problem[item["problem_id"]], transcripts, conditions=PRIMARY))
        matched = by_match.get(item["problem_id"])
        if matched is not None and matched["a_prime"] is not None:
            optional_item = {**item, "a_prime": matched["a_prime"],
                             "bs": [b for b in item["bs"] if b["b_id"] in matched["eligible_b_ids"]]}
            rows.extend(contexts.build_contexts(optional_item, by_problem[item["problem_id"]], transcripts, conditions=OPTIONAL))
    for row in rows:
        row["binding"] = binding
    summary = {"binding": binding, "conditions": {c: {"count": sum(r["condition"] == c for r in rows)} for c in conditions},
               "n_primary_items": len(items), "n_matched_items": sum(r["a_prime"] is not None for r in matches),
               "orders": list(contexts.ORDERS), "primary_only": "c" not in conditions}
    outputs = [(root / "contexts.jsonl", rows, True), (root / "contexts_summary.json", summary, False)]
    _assert_outputs(outputs)
    for path, value, is_rows in outputs:
        (_publish_rows if is_rows else _publish_json)(path, value)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m exp02.hard_rehearsal")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "grade-a", "pool-qwen", "pool-ministral", "select", "match", "contexts"):
        child = sub.add_parser(command)
        if command in ("build", "pool-qwen", "pool-ministral", "match"):
            child.add_argument("--server-url", default=DEFAULT_SERVER_URL)
        if command == "contexts":
            child.add_argument("--conditions", choices=("a,b,d", "a,b,d,c,dprime"), default="a,b,d")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            result = build(server_url=args.server_url)
        elif args.command == "grade-a":
            result = grade_a()
        elif args.command.startswith("pool-"):
            result = pool(args.command.removeprefix("pool-"), server_url=args.server_url)
        elif args.command == "select":
            result = select()
        elif args.command == "match":
            result = match(server_url=args.server_url)
        else:
            result = assemble_contexts(conditions=tuple(args.conditions.split(",")))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
