"""Authenticated, public-only B sampling; generation attaches to the fixed local server."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import b_plan
import checkpoint_x
from exp02 import bpool, build_loop, chat, hard_rehearsal as hard, llm_server, prompts
from exp02.common import create_json, hashed_seed, sha256_file, sha256_text


RUN_ID = "feasibility-hard-v4-b"
DEFAULT_ROOT = Path("runs") / RUN_ID
SERVER_URL = checkpoint_x.SERVER_URL
MAX_TOKENS = 4096
CTX_PER_SLOT = 16384
N_PROBLEMS = 11
SOURCES = ("qwen", "ministral")
SOURCE_INDICES = {"qwen": list(range(15)), "ministral": list(range(15, 30))}
SLOTS = {"qwen": 8, "ministral": 4}
SCHEMA_VERSION = 1
PUBLIC_FILES = tuple(
    f"{prefix}-{model}.{extension}"
    for model in SOURCES
    for prefix, extension in (("attempts", "jsonl"), ("bpool", "jsonl"), ("server_props", "json"))
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _read_json(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular public artifact: {path}")
    value = _loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a public JSON object: {path.name}")
    return value


def _loads(value):
    # The public preparation parser rejects duplicate keys and nonfinite numbers.
    return checkpoint_x.prepare._loads(value)


def _iter_rows(path):
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular public log: {path}")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.endswith("\n") or not line.strip():
                raise ValueError(f"Torn or empty record in {path.name}")
            row = _loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Non-object record in {path.name}")
            yield row


def _rows(path):
    return list(_iter_rows(path))


def _equal(actual, expected):
    """Compare JSON recursively without copies or bool/integer equivalence."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_equal(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _environment(expected_stage_sha256):
    if (not isinstance(expected_stage_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_stage_sha256) is None):
        raise ValueError("A trusted controller --expect-stage-sha256 digest is mandatory")
    # Authenticate before loading tokenizers or even looking at B output files.
    plan, public = b_plan.load_plan(expected_stage_sha256)
    if (plan.get("run_id") != RUN_ID or not _equal(plan.get("source_indices"), SOURCE_INDICES)
            or len(public) != N_PROBLEMS or len({p.id for p in public}) != N_PROBLEMS
            or [p.id for p in public] != plan.get("eligible_problem_ids")):
        raise ValueError("B plan differs from the fixed ordered 11-problem source allocation")
    if (prompts.PROMPT_VERSION != "build-v1" or llm_server.SAMPLER != checkpoint_x.SAMPLER
            or hard.MAX_TOKENS != MAX_TOKENS or hard.CTX_PER_SLOT != CTX_PER_SLOT
            or llm_server.PINNED_COMMIT != checkpoint_x.LLAMA_COMMIT):
        raise ValueError("Installed B prompt/sampling/build recipe differs from the public freeze")
    binding = {
        "run_id": RUN_ID, "dataset_sha256": plan["dataset_sha256"],
        "protocol_sha256": plan["protocol_sha256"], "stage_sha256": expected_stage_sha256,
    }
    rendered = {}
    for model in SOURCES:
        for problem in public:
            text = chat.render(model, [{"role": "user", "content": prompts.build_prompt(problem)}],
                               add_generation_prompt=True)
            ids = chat.encode(model, text)
            if (not ids or any(type(token) is not int or token < 0 for token in ids)
                    or len(ids) + MAX_TOKENS > CTX_PER_SLOT):
                raise ValueError(f"Public B prompt does not fit {model} 16384 context: {problem.id}")
            rendered[model, problem.id] = (sha256_text(text), ids)
    return public, binding, rendered


def _validate_props(snapshot, model, binding, *, live=False):
    fields = {"schema_version", "binding", "model", "gguf_sha256", "server_url",
              "props", "slots", "n_parallel", "ctx_per_slot"}
    if (not isinstance(snapshot, dict) or set(snapshot) != fields
            or not isinstance(snapshot["props"], dict)
            or not isinstance(snapshot["props"].get("default_generation_settings"), dict)):
        raise ValueError(f"Malformed {model} server snapshot")
    props = snapshot["props"]
    spec = chat.MODELS[model]
    expected_alias = f"{spec.gguf_path.name}|{checkpoint_x.GPU['name']}|driver {checkpoint_x.GPU['driver']}"
    llm_server.verified_build_commit(props.get("build_info", ""))
    if (type(snapshot.get("schema_version")) is not int or snapshot["schema_version"] != SCHEMA_VERSION
            or not _equal(snapshot.get("binding"), binding) or snapshot.get("model") != model
            or snapshot.get("gguf_sha256") != hard.GGUF_SHA256[model]
            or snapshot.get("server_url") != SERVER_URL
            or type(snapshot.get("n_parallel")) is not int or snapshot["n_parallel"] != SLOTS[model]
            or type(snapshot.get("ctx_per_slot")) is not int or snapshot["ctx_per_slot"] != CTX_PER_SLOT
            or type(props.get("total_slots")) is not int or props["total_slots"] != SLOTS[model]
            or type(props.get("default_generation_settings", {}).get("n_ctx")) is not int
            or props["default_generation_settings"]["n_ctx"] != CTX_PER_SLOT
            or Path(props.get("model_path", "")).name != spec.gguf_path.name
            or live and Path(props.get("model_path", "")).resolve() != spec.gguf_path.resolve()
            or props.get("model_alias") != expected_alias or props.get("model_ftype") != "Q8_0"):
        raise ValueError(f"Wrong pinned {model} server properties or B binding")
    slots = snapshot.get("slots")
    if (not isinstance(slots, list) or len(slots) != SLOTS[model]
            or any(not isinstance(slot, dict) or type(slot.get("id")) is not int
                   or type(slot.get("n_ctx")) is not int or slot["n_ctx"] != CTX_PER_SLOT for slot in slots)
            or {slot["id"] for slot in slots} != set(range(SLOTS[model]))):
        raise ValueError(f"Actual {model} slots must confirm exactly {SLOTS[model]} x {CTX_PER_SLOT}")


def _key(pid, index):
    return f"{pid}|{index}"


def _request(model, pid, index, binding, rendered, snapshot_hash):
    prompt_hash, ids = rendered[model, pid]
    seed = hashed_seed("bpool-feasibility-v4", model, pid, index)
    return {
        "schema_version": SCHEMA_VERSION, "binding": binding, "role": "b",
        "key": _key(pid, index), "problem_id": pid, "sample_index": index,
        "source_model": model, "source_tag": f"bpool-feasibility-v4:{model}",
        "gguf_sha256": hard.GGUF_SHA256[model], "server_props_sha256": snapshot_hash,
        "prompt_version": "build-v1", "prompt_sha256": prompt_hash,
        "seed": seed, "sampler": hard._sampling(seed, ids),
        "max_tokens": MAX_TOKENS, "ctx_per_slot": CTX_PER_SLOT,
    }


def _validate_completed(row, request):
    expected_fields = set(request) | {
        "raw_text", "generated_token_ids", "n_prompt_tokens", "stop_reason", "truncated",
        "extracted_code", "code", "parse_error", "code_sha256",
    }
    if set(row) != expected_fields or any(not _equal(row.get(k), v) for k, v in request.items()):
        raise ValueError("B completed source/sampler/prompt/binding differs from its reserved request")
    ids = row["generated_token_ids"]
    if (not isinstance(row["raw_text"], str) or not isinstance(ids, list)
            or any(type(token) is not int or token < 0 for token in ids) or len(ids) > MAX_TOKENS
            or type(row["n_prompt_tokens"]) is not int
            or row["n_prompt_tokens"] != len(request["sampler"]["prompt"])
            or row["stop_reason"] not in ("eos", "length")
            or type(row["truncated"]) is not bool
            or row["truncated"] != (row["stop_reason"] == "length")
            or row["truncated"] and len(ids) != MAX_TOKENS):
        raise ValueError("B completion has inconsistent tokens, stop reason or truncation")
    tokenizer = chat.load_tokenizer(request["source_model"])
    eos = {tokenizer.convert_tokens_to_ids(token) for token in chat.MODELS[request["source_model"]].eos_tokens}
    end = len(ids)
    while end and ids[end - 1] in eos:
        end -= 1
    if tokenizer.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False) != row["raw_text"]:
        raise ValueError("Generated token IDs do not decode to the completed raw response")
    extracted = build_loop.extract_code(row["raw_text"])
    code, error = bpool._normalize_source(extracted)
    if not _equal({k: row[k] for k in ("extracted_code", "code", "parse_error", "code_sha256")}, {
        "extracted_code": extracted, "code": code, "parse_error": error,
        "code_sha256": sha256_text(code) if code is not None else None,
    }):
        raise ValueError("B extraction/normalized code/hash differs from the raw completion")


def _export_temporary(path):
    """Recognize only our abandoned regular derived-export scratch files."""
    return (re.fullmatch(r"\.bpool-(?:qwen|ministral)\.jsonl\.[a-z0-9_]{8}\.tmp", path.name) is not None
            and not path.is_symlink() and path.is_file())


def _state(root, public, binding, rendered):
    if root.is_symlink() or root.exists() and not root.is_dir():
        raise ValueError("B output root must be a regular directory")
    if root.exists():
        unexpected = sorted(p.name for p in root.iterdir()
                            if p.name not in (*PUBLIC_FILES, ".generation.lock") and not _export_temporary(p))
        if unexpected:
            raise ValueError(f"Unexpected non-public B artifacts: {unexpected}")
    state = {}
    public_ids = {p.id for p in public}
    for model in SOURCES:
        snapshot_path = root / f"server_props-{model}.json"
        snapshot_hash = None
        if snapshot_path.exists() or snapshot_path.is_symlink():
            _validate_props(_read_json(snapshot_path), model, binding)
            snapshot_hash = sha256_file(snapshot_path)
        started, completed = {}, {}
        order = [(p.id, i) for p in public for i in SOURCE_INDICES[model]]
        for event in _iter_rows(root / f"attempts-{model}.jsonl"):
            if set(event) != {"event", "record"} or event["event"] not in ("started", "completed"):
                raise ValueError("Malformed B attempt event")
            row = event["record"]
            if not isinstance(row, dict):
                raise ValueError("Malformed B attempt record")
            pid, index = row.get("problem_id"), row.get("sample_index")
            if (type(index) is not int or not isinstance(pid, str) or pid not in public_ids
                    or index not in SOURCE_INDICES[model] or snapshot_hash is None):
                raise ValueError("B attempt outside the fixed source block or missing durable snapshot")
            key = _key(pid, index)
            request = _request(model, pid, index, binding, rendered, snapshot_hash)
            if event["event"] == "started":
                if key in started or not _equal(row, request):
                    raise ValueError("Duplicate or mismatched B start reservation")
                if len(started) >= len(order) or (pid, index) != order[len(started)]:
                    raise ValueError("B starts do not follow the fixed source/problem/index order")
                if len(started) - len(completed) >= SLOTS[model]:
                    raise ValueError("B ledger exceeds the fixed number of simultaneous source slots")
                started[key] = request
            else:
                if key not in started or key in completed:
                    raise ValueError("Duplicate B completion or completion without a durable start")
                _validate_completed(row, started[key])
                # Prompt IDs are authenticated above; share the locally rendered
                # list rather than retaining one decoded copy per cached call.
                row["sampler"] = started[key]["sampler"]
                completed[key] = row
        # Derived exports can lag after a hard interruption, but may never invent,
        # reorder or disagree with any authoritative completed ledger record.
        export = _iter_rows(root / f"bpool-{model}.jsonl")
        exported_keys, exported_set = [], set()
        for row in export:
            key = row.get("key")
            if key in exported_set or key not in completed or not _equal(row, completed[key]):
                raise ValueError("Public B export disagrees with its completed attempt ledger")
            exported_keys.append(key)
            exported_set.add(key)
        canonical = [_key(pid, i) for pid, i in order if _key(pid, i) in completed]
        if exported_keys != [key for key in canonical if key in exported_set]:
            raise ValueError("Public B export is not in fixed source order")
        state[model] = {"started": started, "completed": completed, "order": order,
                        "snapshot_hash": snapshot_hash, "export_ready": exported_keys == canonical
                        and (root / f"bpool-{model}.jsonl").is_file()}
    if state["ministral"]["started"] and len(state["qwen"]["completed"]) != N_PROBLEMS * 15:
        raise ValueError("Ministral may start only after the entire Qwen source block is complete")
    ambiguous = [f"{model}:{key}" for model in SOURCES
                 for key in state[model]["started"] if key not in state[model]["completed"]]
    if ambiguous:
        raise ValueError(f"Ambiguous dispatched B attempts; refuse replacement or retry: {', '.join(ambiguous)}")
    return state


def _counts(state):
    return {model: {"expected": N_PROBLEMS * 15, "completed": len(state[model]["completed"]),
                    "pending": N_PROBLEMS * 15 - len(state[model]["completed"]),
                    "export_ready": state[model]["export_ready"]} for model in SOURCES}


def check(*, expected_stage_sha256):
    """Authenticate, render/tokenize all 22 prompts and inspect B data; never write/contact a server."""
    public, binding, rendered = _environment(expected_stage_sha256)
    state = _state(DEFAULT_ROOT, public, binding, rendered)
    return {"action": "check", "binding": binding, "sources": _counts(state),
            "public_prompts_fit": True, "paid_preflight_performed": False,
            "exports_ready": all(state[m]["export_ready"] for m in SOURCES)}


def verify_complete(*, expected_stage_sha256):
    public, binding, rendered = _environment(expected_stage_sha256)
    state = _state(DEFAULT_ROOT, public, binding, rendered)
    if any(len(state[m]["completed"]) != N_PROBLEMS * 15 for m in SOURCES):
        raise ValueError("Complete B coverage requires all 165 Qwen and 165 Ministral records")
    if not all(state[m]["export_ready"] for m in SOURCES):
        raise ValueError("Complete B exports are missing/stale; rerun explicit --generate to publish cached rows")
    return {"action": "verify-complete", "binding": binding, "sources": _counts(state),
            "sha256": {name: sha256_file(DEFAULT_ROOT / name) for name in PUBLIC_FILES}}


def _fsync_directory(root):
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _writer(root):
    if root.is_symlink() or root.exists() and not root.is_dir():
        raise ValueError("B output root must be a regular directory")
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".generation.lock"
    if path.is_symlink():
        raise ValueError("B writer lock must not be a symlink")
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another B generator holds the writer lock") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _publish_exports(root, state):
    for path in root.iterdir():
        if _export_temporary(path):
            path.unlink()
    for model in SOURCES:
        if state[model]["export_ready"]:
            continue
        path = root / f"bpool-{model}.jsonl"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=root,
                                             prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                for pid, index in state[model]["order"]:
                    row = state[model]["completed"].get(_key(pid, index))
                    if row is not None:
                        handle.write(_json(row) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            _fsync_directory(root)
            state[model]["export_ready"] = True
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _attach(model, binding, root):
    checkpoint_x._hardware()
    spec = chat.MODELS[model]
    if (llm_server.server_build_info().get("commit") != checkpoint_x.LLAMA_COMMIT
            or sha256_file(spec.gguf_path) != hard.GGUF_SHA256[model]
            or build_loop._gguf_provenance(model)[0] != hard.GGUF_SHA256[model]):
        raise ValueError("Installed B llama.cpp build/GGUF bytes differ from the pinned recipe")
    metadata = llm_server.remote_server_props(SERVER_URL)
    snapshot = {"schema_version": SCHEMA_VERSION, "binding": binding, "model": model,
                "gguf_sha256": hard.GGUF_SHA256[model], "server_url": SERVER_URL, **metadata}
    _validate_props(snapshot, model, binding, live=True)
    path = root / f"server_props-{model}.json"
    if path.exists():
        previous = _read_json(path)
        _validate_props(previous, model, binding)
        # Slots include transient runtime state; the independently validated slot
        # layout is stable, while all advertised model/default properties must agree.
        if not _equal(previous["props"], snapshot["props"]):
            raise ValueError("Live B server properties changed from the durable source snapshot")
    else:
        create_json(path, snapshot)
    # Never enter a lifecycle that can start a process or rewrite a snapshot. The
    # existing client only posts /completion after this explicit remote attachment.
    server = llm_server.LlamaServer(model, n_parallel=SLOTS[model], ctx_per_slot=CTX_PER_SLOT,
                                    server_url=SERVER_URL)
    server.props = metadata["props"]
    server._remote_entered = True
    return server, sha256_file(path)


def _completed(request, completion):
    extracted = build_loop.extract_code(completion.text)
    code, error = bpool._normalize_source(extracted)
    row = {**request, "raw_text": completion.text, "generated_token_ids": completion.token_ids,
           "n_prompt_tokens": completion.n_prompt_tokens, "stop_reason": completion.stop_reason,
           "truncated": completion.stop_reason == "length", "extracted_code": extracted,
           "code": code, "parse_error": error, "code_sha256": sha256_text(code) if code is not None else None}
    if not _equal(completion.sampler, request["sampler"]):
        raise ValueError("Actual completion sampler differs from the durably reserved request")
    _validate_completed(row, request)
    return row


def _sample(model, server, snapshot_hash, state, binding, rendered, root):
    source = state[model]
    pending = iter((pid, i) for pid, i in source["order"] if _key(pid, i) not in source["completed"])
    path = root / f"attempts-{model}.jsonl"
    # All appends and dispatch happen on the coordinator thread, under the
    # process-wide file lock. fsync(start) always precedes submitting that call.
    with path.open("a", encoding="utf-8", newline="\n") as log, ThreadPoolExecutor(max_workers=SLOTS[model]) as pool:
        _fsync_directory(root)

        def append(event, row):
            log.write(_json({"event": event, "record": row}) + "\n")
            log.flush()
            os.fsync(log.fileno())

        def submit_one():
            item = next(pending, None)
            if item is None:
                return False
            pid, index = item
            request = _request(model, pid, index, binding, rendered, snapshot_hash)
            append("started", request)
            source["started"][request["key"]] = request
            future = pool.submit(server.complete, rendered[model, pid][1], seed=request["seed"], max_tokens=MAX_TOKENS)
            active[future] = request
            return True

        active = {}
        error = None
        try:
            for _ in range(SLOTS[model]):
                if not submit_one():
                    break
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    request = active.pop(future)
                    try:
                        row = _completed(request, future.result())
                        append("completed", row)
                        source["completed"][request["key"]] = row
                        source["export_ready"] = False
                    except BaseException as exc:
                        if error is None:
                            error = exc
                if error is None:
                    for _ in done:
                        if not submit_one():
                            break
        except BaseException as exc:
            error = exc
            # Preserve every valid in-flight completion even when the coordinator
            # is interrupted; never turn a successful sibling into a retry.
            for future, request in active.items():
                try:
                    row = _completed(request, future.result())
                    append("completed", row)
                    source["completed"][request["key"]] = row
                    source["export_ready"] = False
                except BaseException:
                    pass
        if error is not None:
            raise error


def generate(model, *, expected_stage_sha256):
    if model not in SOURCES:
        raise ValueError("Unknown B source model")
    public, binding, rendered = _environment(expected_stage_sha256)
    if not DEFAULT_ROOT.exists() and not DEFAULT_ROOT.is_symlink() and model == "ministral":
        raise ValueError("Complete Qwen source block required before generating Ministral")
    with _writer(DEFAULT_ROOT):
        state = _state(DEFAULT_ROOT, public, binding, rendered)
        if model == "ministral" and len(state["qwen"]["completed"]) != N_PROBLEMS * 15:
            raise ValueError("Complete Qwen source block required before generating Ministral")
        cached = len(state[model]["completed"])
        server = None
        try:
            if cached != N_PROBLEMS * 15:
                server, snapshot_hash = _attach(model, binding, DEFAULT_ROOT)
                _sample(model, server, snapshot_hash, state, binding, rendered, DEFAULT_ROOT)
        finally:
            try:
                if server is not None:
                    server.close()
            finally:
                _publish_exports(DEFAULT_ROOT, state)
        return {"action": "generate", "source_model": model, "binding": binding,
                "sources": _counts(state), "n_cached": cached,
                "n_generated": len(state[model]["completed"]) - cached}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="read-only offline public readiness/coverage check")
    action.add_argument("--generate", choices=SOURCES, help="explicit generation using the existing fixed loopback server")
    action.add_argument("--verify-complete", action="store_true", help="read-only strict full B coverage/export verification")
    parser.add_argument("--expect-stage-sha256", required=True, help="public B plan digest from the trusted controller")
    args = parser.parse_args(argv)
    try:
        if args.generate:
            result = generate(args.generate, expected_stage_sha256=args.expect_stage_sha256)
        else:
            result = (verify_complete if args.verify_complete else check)(expected_stage_sha256=args.expect_stage_sha256)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    print(_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
