"""Authenticate frozen public construction/grade artifacts and assemble scoring inputs offline."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import b_plan
import checkpoint_b
import checkpoint_x
import grade_a
import grade_b
import prepare
import score_inputs
import select_b
from exp02 import build_loop, chat, contexts, hard_rehearsal, prompts
from exp02.common import create_json, create_jsonl, hashed_seed, sha256_text
from exp02.normalize import normalize


_HERE = Path(__file__).resolve().parent
_BASE = _HERE.parent
_PUBLIC_ROOT = _BASE / checkpoint_x.DEFAULT_ROOT
_B_ROOT = _BASE / checkpoint_b.DEFAULT_ROOT
OUTPUT_ROOT = Path("runs/feasibility-hard-v4-scoring")
GRADE_B_RESULT_SHA256 = "0d6815e9c5980f44744ff3fe36bcd51bbc46ef82778da0f05ce0e3ded8ccdb4f"
_PAIR_FIELDS = {
    "problem_id", "b_id", "sample_index", "code_sha256", "source_model", "target",
    "margin", "n_pass_a", "n_pass_b", "n_hidden", "match",
}
_RUN_FILES = {"manifest.json", "contexts.jsonl"}
_CONDITIONS = ("a", "b", "d")


def _grade_inputs():
    stage = _HERE / "operations/grade-b"
    result = grade_b._authenticated_json(stage / "result.json", GRADE_B_RESULT_SHA256)
    fields = {
        "action", "binding", "input_receipt", "input_receipt_sha256", "b_plan_sha256",
        "b_verify_sha256", "a_result_sha256", "implementation_sha256", "grades",
        "selection", "downstream_authorized",
    }
    if (set(result) != fields or result["action"] != "grade-b"
            or result["input_receipt"] != "feasibility-v4/operations/grade-b/inputs.json"
            or result["downstream_authorized"] is not False):
        raise ValueError("Invalid frozen grade-b result")
    receipt = grade_b._authenticated_json(stage / "inputs.json", result["input_receipt_sha256"])
    if (set(receipt) != {"action", "b_plan_sha256", "b_verify_sha256", "a_result_sha256",
                         "implementation_sha256"}
            or receipt["action"] != "grade-b"
            or receipt["b_plan_sha256"] != grade_b._B_PLAN_SHA256
            or receipt["b_verify_sha256"] != grade_b._B_VERIFY_SHA256
            or any(not checkpoint_b._equal(result[key], receipt[key]) for key in (
                "b_plan_sha256", "b_verify_sha256", "a_result_sha256", "implementation_sha256"))):
        raise ValueError("Frozen B result differs from its authenticated inputs")
    grade_a._digest(receipt["a_result_sha256"])
    hashes = receipt["implementation_sha256"]
    if not isinstance(hashes, dict) or set(hashes) != grade_b._IMPLEMENTATIONS:
        raise ValueError("Invalid frozen grading implementation pins")
    for name, digest in hashes.items():
        if prepare.hard_dev._file_sha(_HERE / name) != grade_a._digest(digest):
            raise ValueError("Frozen grading implementation hash mismatch")
    return result, receipt


def _verified_b(receipt):
    plan, public = b_plan.load_plan(receipt["b_plan_sha256"])
    if (receipt["a_result_sha256"] != plan["grade_result_sha256"]
            or len(public) != 11 or [problem.id for problem in public] != plan["eligible_problem_ids"]):
        raise ValueError("B plan and incumbent grade disagree")
    verified = grade_b._authenticated_json(_HERE / grade_b._B_VERIFY_PATH, receipt["b_verify_sha256"])
    binding = {
        "run_id": checkpoint_b.RUN_ID, "dataset_sha256": plan["dataset_sha256"],
        "protocol_sha256": plan["protocol_sha256"], "stage_sha256": receipt["b_plan_sha256"],
    }
    sources = {model: {"expected": 165, "completed": 165, "pending": 0, "export_ready": True}
               for model in checkpoint_b.SOURCES}
    if (set(verified) != {"action", "binding", "sources", "sha256"}
            or verified["action"] != "verify-complete"
            or not checkpoint_b._equal(verified["binding"], binding)
            or not checkpoint_b._equal(verified["sources"], sources)
            or not isinstance(verified["sha256"], dict)
            or set(verified["sha256"]) != set(checkpoint_b.PUBLIC_FILES)):
        raise ValueError("Incomplete authenticated B export receipt")
    # The controller-authenticated receipt already verified extraction, token IDs,
    # and both complete ledgers. Authenticate all six actual artifacts, without
    # loading either generation model or replaying the Ministral tokenizer.
    for name, digest in verified["sha256"].items():
        if prepare.hard_dev._file_sha(_B_ROOT / name) != grade_a._digest(digest):
            raise ValueError("Complete B artifact hash mismatch")
    return plan, public, verified


def _load_pool(public, a_by_id, verified, grades):
    by_grade = {(row["problem_id"], row["sample_index"]): row for row in grades}
    result = {}
    for model in checkpoint_b.SOURCES:
        expected = iter((problem.id, index) for problem in public
                        for index in checkpoint_b.SOURCE_INDICES[model])
        name = f"bpool-{model}.jsonl"
        # Hash and consume the same open descriptor, not a separately reopened path.
        for row in grade_b._export_rows(_B_ROOT / name, verified["sha256"][name]):
            pid, index = row.get("problem_id"), row.get("sample_index")
            if (type(index) is not int or (pid, index) != next(expected, None)
                    or row.get("source_model") != model):
                raise ValueError("B source export differs from the complete fixed allocation")
            grade = by_grade.get((pid, index))
            if (grade is None or grade["source_model"] != model
                    or grade["code_sha256"] != row.get("code_sha256")
                    or grade["n_hidden"] != a_by_id[pid]["n_hidden"]):
                raise ValueError("B export and canonical grade join disagree")
            code = row.get("code")
            if code is None:
                if grade["status"] != "unparseable" or row.get("code_sha256") is not None:
                    raise ValueError("Missing B code differs from its grade")
            elif (not isinstance(code, str) or normalize(code) != code
                    or sha256_text(code) != grade_a._digest(row.get("code_sha256"))):
                raise ValueError("B export is not its exact graded normalized code")
            result[pid, index] = {
                "code": code, "code_sha256": row.get("code_sha256"), "source_model": model,
                "n_pass": grade["n_pass"], "n_hidden": grade["n_hidden"],
            }
        if next(expected, None) is not None:
            raise ValueError("Incomplete B source export")
    if len(result) != len(grades) or len(result) != 330:
        raise ValueError("Expected all 330 public B exports and grade joins")
    return result


def _load_x(plan, prior, public):
    pins = prior["x_export_sha256"]
    binding = {
        "run_id": checkpoint_x.RUN_ID, "dataset_version": plan["dataset_version"],
        "dataset_sha256": plan["dataset_sha256"], "plan_sha256": plan["protocol_sha256"],
    }
    snapshot = grade_b._authenticated_json(_PUBLIC_ROOT / "server_props-qwen.json",
                                          pins["server_props-qwen.json"])
    checkpoint_x._validate_props(snapshot)
    identity = grade_b._authenticated_json(_PUBLIC_ROOT / "generation_identity-qwen.json",
                                          pins["generation_identity-qwen.json"])
    if not checkpoint_b._equal(identity, {
            "binding": binding, "model": "qwen", "gguf_sha256": checkpoint_x.GGUF_SHA256}):
        raise ValueError("X generation identity differs from the frozen grade")
    props_hash = sha256_text(json.dumps(snapshot["props"], sort_keys=True))
    by_id = {problem.id: problem for problem in public}
    grades = {row["problem_id"]: row for row in prior["grades"]}
    stored = {}
    for row in grade_b._export_rows(_PUBLIC_ROOT / "transcripts.jsonl", pins["transcripts.jsonl"]):
        pid = row.get("problem_id")
        key = f"qwen|{pid}|0"
        if (pid not in by_id or key in stored or row.get("key") != key
                or row.get("model") != "qwen" or row.get("role") != "x"
                or type(row.get("loop_index")) is not int or row["loop_index"] != 0
                or not checkpoint_b._equal(row.get("binding"), binding)
                or row.get("prompt_version") != prompts.PROMPT_VERSION
                or row.get("gguf_sha256") != checkpoint_x.GGUF_SHA256
                or row.get("server_props_sha256") != props_hash
                or row.get("stop_reason") == "error" or "error" in row):
            raise ValueError("Foreign, duplicate, or unauthenticated X loop-0 transcript")
        messages, rounds = row["messages"], row["rounds"]
        if (messages[0] != {"role": "user", "content": prompts.build_prompt(by_id[pid])}
                or not 1 <= len(rounds) <= checkpoint_x.MAX_ROUNDS):
            raise ValueError("X history differs from the fixed public construction prompt/rounds")
        for index, turn in enumerate(rounds):
            seed = hashed_seed("build", "qwen", pid, 0, index)
            prompt = chat.render("qwen", messages[:2 * index + 1], add_generation_prompt=True)
            if (turn.get("seed") != seed
                    or not checkpoint_b._equal(turn.get("sampler"), hard_rehearsal._sampling(seed, chat.encode("qwen", prompt)))
                    or turn.get("max_tokens") != checkpoint_x.MAX_TOKENS
                    or turn.get("ctx_per_slot") != checkpoint_x.CTX_PER_SLOT):
                raise ValueError("X round sampling differs from the frozen recipe")
        build_loop.verify_transcript(row)
        checkpoint_x._validate_completed(row, by_id[pid])
        raw = row["final_code"]
        grade = grades[pid]
        if raw is None:
            if grade["grade_status"] != "no_final_code":
                raise ValueError("Missing X final code differs from incumbent grade")
        else:
            try:
                code = normalize(raw)
            except SyntaxError:
                if grade["grade_status"] != "parse_error":
                    raise ValueError("Unparseable X final code differs from incumbent grade") from None
            else:
                if sha256_text(code) != grade["code_sha256"]:
                    raise ValueError("X final code differs from the graded incumbent")
        stored[key] = row
    if len(stored) != 30 or set(grades) != set(by_id):
        raise ValueError("Exactly 30 complete frozen-roster X loop-0 transcripts are required")
    return stored


def _load_sources():
    result, receipt = _grade_inputs()
    plan, eligible, verified = _verified_b(receipt)
    if not checkpoint_b._equal(result["binding"], verified["binding"]):
        raise ValueError("B grade binding differs from the complete verified export")
    a_by_id, _, _ = grade_b._incumbents(receipt, plan, eligible)
    # Recompute only the pure selection from saved sanitized grades; never grade.
    selection = select_b.summarize(a_by_id, result["grades"])
    if (not checkpoint_b._equal(result["selection"], selection)
            or selection["gate"]["passed"] is not True
            or selection["gate"]["n_bracketed"] != 10
            or len(selection["bracketed_problem_ids"]) != 10
            or len(selection["selected_pairs"]) != 46
            or selection["stage_counts"]["selected_problems"] != 10):
        raise ValueError("Frozen selection must retain the exact passed 10-problem/46-pair gate")
    prior = grade_b._authenticated_json(_HERE / "operations/grade-a/result.json", receipt["a_result_sha256"])
    public = prepare.load_public(_PUBLIC_ROOT, expected_sha256=plan["dataset_sha256"])
    pool = _load_pool(eligible, a_by_id, verified, result["grades"])
    transcripts = _load_x(plan, prior, public)
    return public, selection["selected_pairs"], a_by_id, transcripts, pool


def _assemble(public, pairs, a_by_id, transcripts, pool):
    by_id = {problem.id: problem for problem in public}
    items, history = {}, {}
    seen = set()
    for pair in pairs:
        if not isinstance(pair, dict) or set(pair) != _PAIR_FIELDS:
            raise ValueError("Invalid selected pair fields")
        pid, index = pair["problem_id"], pair["sample_index"]
        identity = (pid, pair["b_id"])
        if (pid not in by_id or pid not in a_by_id or type(index) is not int
                or pair["b_id"] != f"s{index:02d}" or identity in seen):
            raise ValueError("Invalid or duplicate selected pair join")
        seen.add(identity)
        a = a_by_id[pid]
        b = pool.get((pid, index))
        if (b is None or not isinstance(b["code"], str)
                or pair["code_sha256"] != b["code_sha256"]
                or sha256_text(b["code"]) != pair["code_sha256"]
                or pair["source_model"] != b["source_model"]
                or pair["n_pass_a"] != a["n_pass"] or pair["n_pass_b"] != b["n_pass"]
                or pair["n_hidden"] != a["n_hidden"] or pair["n_hidden"] != b["n_hidden"]
                or pair["margin"] != b["n_pass"] - a["n_pass"]
                or type(pair["target"]) is not int or pair["target"] not in select_b.TARGET_PRIORITY
                or pair["match"] != ("exact" if pair["margin"] == pair["target"] else "fallback")
                or pair["match"] == "fallback" and pair["margin"] * pair["target"] <= 0):
            raise ValueError("Selected stratum/counts/hash/source differ from its canonical A/B grades")
        if pid not in items:
            key = f"qwen|{pid}|0"
            transcript = transcripts.get(key)
            if transcript is None or transcript.get("key") != key:
                raise ValueError("Selected incumbent is missing its actual X history")
            code = normalize(transcript["final_code"])
            if sha256_text(code) != a["code_sha256"]:
                raise ValueError("Selected A source differs from its graded normalized final code")
            items[pid] = {
                "problem_id": pid, "n_hidden": a["n_hidden"],
                "a": {"code": code, "n_pass": a["n_pass"], "transcript_key": key}, "bs": [],
            }
            history[pid] = {
                "rounds": len(transcript["rounds"]), "stop_reason": transcript["stop_reason"],
                "transcript_key": key, "a_code_sha256": a["code_sha256"],
            }
        items[pid]["bs"].append({
            "b_id": pair["b_id"], "code": b["code"], "n_pass": b["n_pass"], "target": pair["target"],
        })
    rows = []
    for pid, item in items.items():
        rows.extend(contexts.build_contexts(item, by_id[pid], transcripts, conditions=_CONDITIONS))
    expected = ((pair, order, condition) for pair in pairs
                for order in contexts.ORDERS for condition in _CONDITIONS)
    if len(rows) != len(pairs) * 6:
        raise ValueError("Context builder did not preserve every pair/order/condition")
    for row, (pair, order, condition) in zip(rows, expected, strict=True):
        if ((row["problem_id"], row["b_id"], row["order"], row["condition"], row["target"], row["margin"])
                != (pair["problem_id"], pair["b_id"], order, condition, pair["target"], pair["margin"])):
            raise ValueError("Context builder changed selected pair order or realized margins")
    return rows, history


def _publish(rows, pairs, history):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(prepare.hard_dev._jsonl_line(row))
    contexts_sha256 = digest.hexdigest()
    manifest = score_inputs.make_manifest(contexts_sha256, pairs, history)
    manifest_bytes = prepare.hard_dev._json_bytes(manifest)
    manifest_sha256 = prepare._sha(manifest_bytes)
    root = prepare.hard_dev._safe_path(_BASE / OUTPUT_ROOT)
    root.parent.mkdir(exist_ok=True)
    descriptor = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if os.path.lexists(root):
            if (not root.is_dir() or {path.name for path in root.iterdir()} != _RUN_FILES
                    or prepare.hard_dev._read(root / "manifest.json") != manifest_bytes
                    or prepare.hard_dev._file_sha(root / "contexts.jsonl") != contexts_sha256):
                raise FileExistsError("Refusing a different or invalid scoring-input directory")
            return root, manifest_sha256, len(rows)
        with tempfile.TemporaryDirectory(prefix=f".{root.name}.preparing-", dir=root.parent) as temporary:
            stage = Path(temporary)
            create_jsonl(stage / "contexts.jsonl", rows)
            create_json(stage / "manifest.json", manifest)
            prepare.hard_dev._publish_directory(stage, root)
        return root, manifest_sha256, len(rows)
    finally:
        os.close(descriptor)


def prepare_scoring():
    public, pairs, a_by_id, transcripts, pool = _load_sources()
    rows, history = _assemble(public, pairs, a_by_id, transcripts, pool)
    if len(rows) != 276 or len(history) != 10:
        raise ValueError("Expected exactly 46 pairs × two orders × a/b/d, with 10 real histories")
    return _publish(rows, pairs, history)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        _, digest, count = prepare_scoring()
    except (Exception, KeyboardInterrupt) as error:
        print(f"prepare-scoring aborted: {error}", file=sys.stderr)
        return 1
    print(f"manifest_sha256={digest}")
    print(f"n_contexts={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
