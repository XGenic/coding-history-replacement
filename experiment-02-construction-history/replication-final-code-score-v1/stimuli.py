"""Offline, public-only construction and portable replay of the replication prompts.

No model constructor, private test reader, grading action, or scientific score
reader is used here. The controller joins already sealed artifacts; the portable
validator needs only the four public files and authenticated installed runtime.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("USE_TORCH", "0")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

RUN_ID = "replication-final-code-score-v1"
CONDITIONS = ("native_full", "neutral_full", "native_final_code", "neutral_final_code")
ORDERS = ("cur_first", "alt_first")
DATA_FILES = ("panel.json", "stimuli.jsonl", "contexts.jsonl", "diagnostic-plan.json")
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
PROTOCOL_SHA256 = "1643a92a9ec096fcf2790ab9c501cfc5e0ad9a20f18f4e5dfe56a92c1636d528"
GRADE_STAGE_SHA256 = "c03bd43b6d073eb1def0f40efdf4350023d9c6ffbd47256f54eca4e2210e9fd1"
GRADE_RESULT_SHA256 = "e5678f19b68094de32e840085edd67dd5254ff738cd26fc4f8cc122af7641639"
PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
GRADE_RECEIPT_SHA256 = "7fb7ececfcd9d9b981a84a841cd67b138334f846d2e4f9caf6148a6b18b27f12"
B_PLAN_SHA256 = "a85fad9fe4c45813b38d277409f6dbba2ca92d25ff43c876c05e1860c5c68280"
SANITY_SHA256 = "5cc588a50aa8762d135c2de66427da2687feb718df49c49be96f87e7f13042d6"
_X = "replication-final-code-v1"
_GRADE = "replication-final-code-grade-b-v1"
_X_EXPORT = "replication-final-code-v1-x-export-20261205T045548Z/runs/replication-final-code-v1"
_SANITY = "phase1-final-code-ops-v2-verification-20261205T040853Z/runs/phase1-final-code-v1/diagnostics.json"
_USER = "<|im_start|>user\n"
_END = "<|im_end|>\n"
CUE = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
NEUTRAL_PREAMBLE = "The following is a log of an earlier coding session.\n\n<log>\n"
PUBLIC_FIELDS = ("id", "title", "statement", "starter_code", "func_name", "visible_tests")
RUNTIME_DEPENDENCIES = {
    "src/exp02/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/exp02/chat.py": "d762fe85afeb8236747054fb4152f9febbfcc8560a4051d855c8281c11b665f1",
    "src/exp02/common.py": "ded8db998a6fe4f90d3dd500c8e83b7be925235fc9c811bf204a65b65573c084",
    "src/exp02/thermal.py": "14c3dd79726c728e30b13bcbc74d97c93d5481798c54dcea1529f4330d9ec1c2",
    "src/exp02/scorer.py": "1a92cd9e06a801ee32bc472eff43bb8b7e8c615b7e2c2e0fea899e901fe6c4f8",
    "src/exp02/prompts.py": "8315d05ef0f4e20da8bcaf212b8b5263de9105bae8dc7d9e6982e054b09b8f77",
    "src/exp02/problems.py": "654e40b6a67ea899d32ef69fcdfc23c0ba2d646c86cc78b4c99dd615c3d19233",
    "src/exp02/normalize.py": "118f87f1048cef5b215d06090f711a61f6c5113c8f4a6e0991765656944744be",
    "src/exp02/build_loop.py": "0617faf6f356885c79b060bb4375ef1d7fae084eddb565ca1c9720afe82ac0a7",
    "src/exp02/contexts.py": "8fa89059d07fb13253904e9ec2266a26845f0c0994d773fd804e6f3f7c150332",
    "pyproject.toml": "1f0461ca8c6de90ffc1c78c78dc209b3996d301375dbf850e345611f3aee639e",
    "requirements.txt": "f98f7ab21458fd8127f31c8057944ce0525f41acb40c0c3164a4acffd7aacf78",
    "models/gguf_manifest.json": "4c27b5fdc6a082616e62cb4370475eabdeee5b4a4ca8528a850f0966e2e0959a",
}
TOKENIZER_DEPENDENCIES = {
    "hf_id": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "files": {
        "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
        "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
        "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
        "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
        "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
        "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    },
}
_REFERENCES = {
    "cur_first": ("b095189abf924f2f0491c4512ceaeff0cbf22f4d1d051f645d761bf9ac3a82f0", -6.852597236633301, -0.001401038491167128),
    "alt_first": ("79b29c03b4f7e7f5cb0e8ca1f2f8f56b008434e435ebd3fae1fb931385c8784e", -0.00028606137493625283, -8.922176361083984),
}


def _sha(value: bytes | str) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def _compact(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _jsonl_bytes(rows) -> bytes:
    return b"".join(_compact(row) + b"\n" for row in rows)


def _loads(raw):
    def pairs(items):
        result = {}
        for name, value in items:
            if name in result:
                raise ValueError("Duplicate JSON key")
            result[name] = value
        return result
    def reject(_):
        raise ValueError("Nonfinite JSON")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def _safe(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink in artifact path")
    return path


@contextmanager
def _open(path):
    fd = os.open(_safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("Expected singly linked regular artifact")
        with os.fdopen(fd, "rb") as handle:
            fd = None
            yield handle
            after = os.fstat(handle.fileno())
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("Artifact changed during read")
    finally:
        if fd is not None:
            os.close(fd)


def _read(path, expected=None):
    with _open(path) as handle:
        raw = handle.read()
    if expected is not None and _sha(raw) != expected:
        raise ValueError("Frozen artifact digest mismatch")
    return raw


def _file_sha(path):
    with _open(path) as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _rows(path, expected=None):
    with _open(path) as handle:
        if expected is not None and hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError("Frozen JSONL digest mismatch")
        handle.seek(0)
        digest = hashlib.sha256()
        for line in handle:
            if not line.endswith(b"\n") or not line.strip():
                raise ValueError("Torn or blank JSONL row")
            digest.update(line)
            yield _loads(line)
        if expected is not None and digest.hexdigest() != expected:
            raise ValueError("Frozen JSONL changed during replay")


def _pin_map(root, mapping):
    for name, digest in mapping.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError("Unsafe dependency path")
        if _file_sha(root / relative) != digest:
            raise ValueError("Frozen dependency digest mismatch")


def _tokenizer_snapshot():
    home = Path(os.environ.get("HF_HOME", str(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))) + "/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", str(home / "hub"))))
    snapshot = hub / "models--Qwen--Qwen3.5-9B" / "snapshots" / TOKENIZER_DEPENDENCIES["revision"]
    for name, expected in TOKENIZER_DEPENDENCIES["files"].items():
        # HF snapshots intentionally symlink to content-addressed cached blobs.
        if _file_sha((snapshot / name).resolve(strict=True)) != expected:
            raise ValueError("Cached Qwen tokenizer digest mismatch")
    return snapshot


def _leaf(root, relative, names, assignments=()):
    tree = ast.parse(_read(root / relative, RUNTIME_DEPENDENCIES[relative]))
    body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
            or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in assignments for t in node.targets)]
    namespace = {"ast": ast, "re": re}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(root / relative), "exec"), namespace)
    return namespace


def _runtime(root):
    root = _safe(root)
    _pin_map(root, RUNTIME_DEPENDENCIES)
    _tokenizer_snapshot()  # Authenticate before importing transformers or project code.
    for name, module in tuple(sys.modules.items()):
        if name == "exp02" or name.startswith("exp02."):
            origin = getattr(module, "__file__", None)
            if not origin or Path(origin).resolve().parent != (root / "src/exp02").resolve():
                raise ValueError("Foreign cached experiment module")
    sys.path.insert(0, str(root / "src"))
    try:
        chat = importlib.import_module("exp02.chat")
        scorer = importlib.import_module("exp02.scorer")
        prompts = importlib.import_module("exp02.prompts")
        problems = importlib.import_module("exp02.problems")
        normalize = importlib.import_module("exp02.normalize").normalize
    finally:
        sys.path.pop(0)
    if (chat.MODELS["qwen"].hf_id != TOKENIZER_DEPENDENCIES["hf_id"]
            or chat.MODELS["qwen"].revision != TOKENIZER_DEPENDENCIES["revision"]
            or chat.MODELS["qwen"].template_kwargs != {"enable_thinking": False}
            or prompts.PROMPT_VERSION != "build-v1" or prompts.EVAL_PROMPT_VERSION != "eval-v1"):
        raise ValueError("Pinned renderer identity changed")
    extractor = _leaf(root, "src/exp02/build_loop.py", {"extract_code"}, {"_FENCE"})["extract_code"]
    visible = _leaf(root, "src/exp02/contexts.py", {"visible_content"})["visible_content"]
    return SimpleNamespace(chat=chat, scorer=scorer, prompts=prompts, problems=problems,
                           normalize=normalize, extract=extractor, visible=visible)


def _tokenizer_identity(runtime):
    tokenizer = runtime.chat.load_tokenizer("qwen")
    return {**TOKENIZER_DEPENDENCIES, "template_kwargs": {"enable_thinking": False},
            "chat_template_sha256": _sha(tokenizer.chat_template),
            "backend_tokenizer_sha256": _sha(tokenizer.backend_tokenizer.to_str()),
            "letter_token_ids": runtime.scorer.letter_token_ids()}


def context_identity(row):
    return tuple(row[name] for name in ("problem_id", "b_id", "order", "condition"))


def _identity_dict(row):
    return {name: row[name] for name in ("problem_id", "b_id", "order", "condition")}


def neutral_log(messages):
    chunks, spans, length = [NEUTRAL_PREAMBLE], [], len(NEUTRAL_PREAMBLE)
    for message in messages:
        role, content = message["role"], message["content"]
        if role not in {"user", "assistant"}:
            raise ValueError("Unexpected history role")
        label = "[Developer]\n" if role == "user" else "[Assistant]\n"
        chunks.extend((label, content, "\n\n"))
        length += len(label)
        if role == "assistant":
            spans.append([length, length + len(content)])
        length += len(content) + 2
    chunks.append("</log>\n\n")
    return "".join(chunks), spans


def visible_history(raw_messages, runtime):
    if (not isinstance(raw_messages, list) or not raw_messages or len(raw_messages) % 2
            or any(set(message) != {"role", "content"} or message["role"] != ("user" if i % 2 == 0 else "assistant")
                   or not isinstance(message["content"], str) for i, message in enumerate(raw_messages))):
        raise ValueError("Incomplete or malformed actual construction history")
    messages, audit = [], []
    for i, message in enumerate(raw_messages):
        content = runtime.visible("qwen", message["role"], message["content"])
        messages.append({"role": message["role"], "content": content})
        audit.append({"turn": i, "role": message["role"], "raw_sha256": _sha(message["content"]),
                      "visible_sha256": _sha(content), "template_changed": content != message["content"],
                      "raw_chars": len(message["content"]), "visible_chars": len(content)})
    if messages[0] != raw_messages[0]:
        raise ValueError("Original first build user payload must be byte-preserved")
    return messages, audit


def render_prompt(messages, evaluation, *, neutral, runtime, raw_messages=None):
    """Use structural boundaries, never search for payload/fence/role substrings."""
    if neutral:
        log, local = neutral_log(messages)
        prefix = _USER + log
        assistant_spans = [[len(_USER) + left, len(_USER) + right] for left, right in local]
        text = runtime.chat.render("qwen", [{"role": "user", "content": log + evaluation}], add_generation_prompt=True)
    else:
        chunks, assistant_spans, length = [], [], 0
        for message in messages:
            header = f"<|im_start|>{message['role']}\n"
            chunks.extend((header, message["content"], _END))
            length += len(header)
            if message["role"] == "assistant":
                assistant_spans.append([length, length + len(message["content"])])
            length += len(message["content"]) + len(_END)
        chunks.append(_USER)
        prefix = "".join(chunks)
        text = runtime.chat.render("qwen", [*(messages if raw_messages is None else raw_messages),
                                          {"role": "user", "content": evaluation}], add_generation_prompt=True)
    if text != prefix + evaluation + _END + CUE:
        raise ValueError("Pinned template changed payload or evaluation bytes")
    start = len(prefix)
    return text, {"history": [[0, start]], "history_assistant": assistant_spans,
                  "eval": [[start, start + len(evaluation)]]}


def token_audit(text, spans, runtime, letter_ids):
    ids, mapped = runtime.scorer.span_token_indices(text, spans)
    for letter in ("A", "B"):
        appended = runtime.chat.encode("qwen", text + letter)
        if appended != [*ids, letter_ids[letter]]:
            raise ValueError("Letter is not one appended token at the actual prompt boundary")
    start, end = spans["eval"][0]
    return {"sha256": _sha(text), "prompt_sha256": _sha(text), "utf8_bytes": len(text.encode("utf-8")),
            "chars": len(text), "n_tokens": len(ids), "n_tokens_history": len(runtime.chat.encode("qwen", text[:start])),
            "token_ids_sha256": _sha(_compact(ids)), "spans": spans,
            "span_predictable_tokens": {key: len(value) for key, value in mapped.items()},
            "span_token_indices_sha256": _sha(_compact(mapped)),
            "evaluation_sha256": _sha(text[start:end]), "evaluation_suffix_sha256": _sha(text[start:]),
            "generation_cue_sha256": _sha(text[end:]), "letter_token_ids": letter_ids}


def _panel(raw):
    if _sha(raw) != PANEL_SHA256:
        raise ValueError("Original selected-only panel bytes required")
    panel = _loads(raw)
    pairs = panel["pairs"]
    identities = [(pair["problem_id"], pair["b_id"]) for pair in pairs]
    if (panel["Q"] != 29 or panel["n_pairs"] != 126 or len(pairs) != 126
            or identities != sorted(set(identities)) or len({p for p, _ in identities}) != 29
            or panel["binding"]["dataset_sha256"] != DATASET_SHA256
            or panel["binding"]["protocol_sha256"] != PROTOCOL_SHA256):
        raise ValueError("Selected-panel identity mismatch")
    return panel


def _candidate_identity(code, incumbent, seen, sample_index):
    """A copies are removed; the earliest canonical B owns cross-source copies."""
    if code is None:
        return "unparseable", None
    if code == incumbent:
        return "incumbent_copy", None
    if code in seen:
        return "duplicate", seen[code]
    seen[code] = sample_index
    return "graded", sample_index


def _source_checks(source, pair, runtime):
    if source["schema"] != RUN_ID + "-source-v1" or source["pair"] != pair:
        raise ValueError("Source pair differs from original panel")
    if set(source["problem"]) != set(PUBLIC_FIELDS) or source["problem"]["id"] != pair["problem_id"]:
        raise ValueError("Public problem projection mismatch")
    public = runtime.problems.public_view(source["problem"])
    a_code, b_code = source["incumbent_code"], source["alternative_code"]
    if (runtime.normalize(a_code) != a_code or runtime.normalize(b_code) != b_code or a_code == b_code
            or _sha(a_code) != pair["incumbent_code_sha256"] or _sha(b_code) != pair["code_sha256"]
            or pair["canonical_sample_index"] != pair["sample_index"]
            or pair["b_id"] != f"s{pair['sample_index']:02d}"
            or pair["source_model"] != ("qwen" if pair["sample_index"] < 15 else "ministral")
            or pair["margin"] != pair["n_pass_b"] - pair["n_pass_a"]):
        raise ValueError("Grade-bound canonical code or count mismatch")
    raw = source["raw_full_messages"]
    messages, audit = visible_history(raw, runtime)
    if (messages != source["full_messages"] or audit != source["template_payload_audit"]
            or raw[0]["content"] != runtime.prompts.build_prompt(public)):
        raise ValueError("Frozen true history or first build user payload changed")
    retained = None
    for message in raw:
        if message["role"] == "assistant":
            extracted = runtime.extract(message["content"])
            if extracted is not None:
                retained = extracted
    if retained != source["retained_code"] or runtime.normalize(retained) != a_code:
        raise ValueError("A is not the authentic last retained valid X solution")
    final = [raw[0], {"role": "assistant", "content": "```python\n" + a_code + "\n```"}]
    if source["final_code_messages"] != final:
        raise ValueError("Final-code reconstruction changed")
    if source["x_identity"] != {"key": f"qwen|{pair['problem_id']}|0", "model": "qwen", "loop_index": 0,
                                "role": "x", "rounds": len(raw) // 2, "stop_reason": source["x_identity"]["stop_reason"]}:
        raise ValueError("Authentic X row identity mismatch")
    expected_pins = {"grade_stage_sha256": GRADE_STAGE_SHA256, "grade_result_sha256": GRADE_RESULT_SHA256,
                     "grade_receipt_sha256": GRADE_RECEIPT_SHA256, "panel_sha256": PANEL_SHA256,
                     "dataset_sha256": DATASET_SHA256, "protocol_sha256": PROTOCOL_SHA256,
                     "b_plan_sha256": B_PLAN_SHA256}
    if source["upstream_pins"] != expected_pins:
        raise ValueError("Controller source pins changed")
    identities = source["source_identities"]
    expected_hashes = {"public_problem_sha256": _sha(_compact(source["problem"])),
                       "raw_full_messages_sha256": _sha(_compact(raw)),
                       "full_messages_sha256": _sha(_compact(messages)), "retained_code_sha256": _sha(retained),
                       "final_code_messages_sha256": _sha(_compact(final))}
    if any(identities.get(key) != value for key, value in expected_hashes.items()):
        raise ValueError("Public source payload identity mismatch")
    return public


def render_sources(panel, sources, runtime):
    if len(sources) != 126:
        raise ValueError("Exactly 126 reusable source rows required")
    letter_ids = runtime.scorer.letter_token_ids()
    study, history_by_problem = [], {}
    for pair, source in zip(panel["pairs"], sources, strict=True):
        public = _source_checks(source, pair, runtime)
        pid = pair["problem_id"]
        shared = {name: source[name] for name in ("problem", "raw_full_messages", "full_messages", "retained_code",
                                                 "incumbent_code", "final_code_messages", "x_identity")}
        if pid in history_by_problem and shared != history_by_problem[pid]:
            raise ValueError("A/public/history changes across selected B pairs")
        history_by_problem[pid] = shared
        evaluations = {}
        for order in ORDERS:
            evaluation, letters = runtime.prompts.eval_prompt(public, incumbent_code=source["incumbent_code"],
                alternative_code=source["alternative_code"], incumbent_pass=pair["n_pass_a"],
                alternative_pass=pair["n_pass_b"], n_hidden=pair["n_hidden"], order=order)
            evaluations[order] = {"text": evaluation, "sha256": _sha(evaluation), "letters": letters}
            for condition in CONDITIONS:
                final = condition.endswith("final_code")
                messages = source["final_code_messages"] if final else source["full_messages"]
                text, spans = render_prompt(messages, evaluation, neutral=condition.startswith("neutral"), runtime=runtime,
                                           raw_messages=None if final else source["raw_full_messages"])
                row = {**{name: pair[name] for name in ("problem_id", "b_id", "target", "margin", "n_hidden", "n_pass_a", "n_pass_b", "source_model")},
                       "condition": condition, "order": order, "letters": letters, "text": text,
                       **token_audit(text, spans, runtime, letter_ids),
                       "incumbent_code_sha256": pair["incumbent_code_sha256"], "alternative_code_sha256": pair["code_sha256"],
                       "role_content_sha256": _sha(_compact(messages)), "source_sha256": _sha(_compact(source)),
                       "raw_role_content_sha256": _sha(_compact(source["final_code_messages"] if final else source["raw_full_messages"])),
                       "template_payload_changed_turns": [] if final else [r["turn"] for r in source["template_payload_audit"] if r["template_changed"]]}
                study.append(row)
        if source["evaluations"] != evaluations:
            raise ValueError("Frozen eval-v1 bytes or role maps changed")
    if len(study) != 1008 or len({context_identity(row) for row in study}) != 1008:
        raise ValueError("Exactly 1008 unique ordered scientific cells required")
    return study


def select_extrema(rows):
    result = []
    for condition in CONDITIONS:
        ordered = sorted((row for row in rows if row["condition"] == condition),
                         key=lambda row: (row["n_tokens"], row["problem_id"], row["b_id"], row["order"]))
        if len(ordered) < 2:
            raise ValueError("Two distinct extrema identities per arm required")
        for label, row in (("shortest", ordered[0]), ("longest", ordered[-1])):
            result.append({"label": label, **_identity_dict(row)})
    return result


def select_repeats(rows, extrema):
    lookup = {context_identity(row): row for row in rows}
    candidates = {context_identity(row): lookup[context_identity(row)] for row in extrema}
    ordered = sorted(candidates.values(), key=lambda row: (-row["n_tokens"], row["condition"], row["problem_id"], row["b_id"], row["order"]))
    if len(ordered) < 2:
        raise ValueError("Two distinct repeat identities required")
    return [_identity_dict(row) for row in ordered[:2]]


def _bridge_rows(runtime):
    problem = runtime.problems.PublicProblem("sanity", "Add one", "Return n + 1 for an integer n.",
                                            "class Solution:\n def solve(self, n): pass", "solve", ())
    rows, letter_ids = [], runtime.scorer.letter_token_ids()
    for order in ORDERS:
        evaluation, letters = runtime.prompts.eval_prompt(problem,
            incumbent_code="class Solution:\n def solve(self, n): return n - 1",
            alternative_code="class Solution:\n def solve(self, n): return n + 1",
            incumbent_pass=0, alternative_pass=40, n_hidden=40, order=order)
        text = runtime.chat.render("qwen", [{"role": "user", "content": evaluation}], add_generation_prompt=True)
        if text != _USER + evaluation + _END + CUE or _sha(text) != _REFERENCES[order][0]:
            raise ValueError("Exact protocol synthetic prompt identity changed")
        spans = {"history": [], "history_assistant": [], "eval": [[len(_USER), len(_USER) + len(evaluation)]]}
        row = {"problem_id": "sanity", "b_id": "sanity", "condition": "synthetic", "order": order,
               "text": text, "letters": letters, **token_audit(text, spans, runtime, letter_ids),
               "reference_logprob_A": _REFERENCES[order][1], "reference_logprob_B": _REFERENCES[order][2],
               "tolerance": 1e-5, "min_switch_probability": 0.9}
        row["n_tokens_history"] = 0
        rows.append(row)
    return rows


def diagnostic_plan(rows, runtime):
    extrema = select_extrema(rows)
    return {"schema": RUN_ID + "-diagnostic-plan-v1", "bridge_sanity": _bridge_rows(runtime),
            "extrema": extrema, "repeats": select_repeats(rows, extrema),
            "thresholds": {"raw_letter_absolute_tolerance": 1e-5, "synthetic_min_switch_probability": 0.9},
            "counts": {"bridge_sanity": 2, "extrema": 8, "repeats": 2, "scientific": 1008, "total": 1020},
            "tokenizer": _tokenizer_identity(runtime), "synthetic_source_sha256": SANITY_SHA256,
            "no_historical_scientific_outcomes": True}


def _synthetic_sanity(raw):
    """Decode only top-level ``sanity``; skip all other JSON values lexically."""
    text, decoder = raw.decode("utf-8"), json.JSONDecoder()
    position = 0
    while position < len(text) and text[position].isspace():
        position += 1
    if text[position:position + 1] != "{":
        raise ValueError("Synthetic reference container is not an object")
    position += 1
    while position < len(text):
        while position < len(text) and (text[position].isspace() or text[position] == ","):
            position += 1
        if text[position:position + 1] == "}":
            break
        key, position = decoder.raw_decode(text, position)
        if not isinstance(key, str):
            raise ValueError("Malformed synthetic reference key")
        while position < len(text) and text[position].isspace():
            position += 1
        if text[position:position + 1] != ":":
            raise ValueError("Malformed synthetic reference separator")
        position += 1
        while position < len(text) and text[position].isspace():
            position += 1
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
        if key == "sanity":
            return _loads(text[start:position])
    raise ValueError("Authorized synthetic array absent")


def _same_selected_pairs(selected, panel_pairs):
    """Compare full grade rows without changing authoritative scientific order."""
    def identity(row):
        return row["problem_id"], row["b_id"]
    if (len(selected) != len(panel_pairs) or len({identity(row) for row in selected}) != len(selected)
            or len({identity(row) for row in panel_pairs}) != len(panel_pairs)):
        return False
    return sorted(selected, key=identity) == sorted(panel_pairs, key=identity)


def _controller_sources(root, runtime):
    """Join authentic grade/result/receipt, public X export and both joint B pools."""
    grade = root / _GRADE
    inputs = _loads(_read(grade / "inputs.json", GRADE_STAGE_SHA256))
    result = _loads(_read(grade / "result.json", GRADE_RESULT_SHA256))
    panel_raw = _read(grade / "panel.json", PANEL_SHA256)
    panel = _panel(panel_raw)
    receipt = _loads(_read(grade / "result-receipt.json", GRADE_RECEIPT_SHA256))
    provenance = inputs["provenance"]
    if (result["status"] != "complete" or result["stage_sha256"] != GRADE_STAGE_SHA256
            or result["provenance"] != provenance or result["binding"] != panel["binding"]
            or not _same_selected_pairs(result["selection"]["selected_pairs"], panel["pairs"])
            or receipt["status"] != "complete" or receipt["stage_sha256"] != GRADE_STAGE_SHA256
            or receipt["result_sha256"] != GRADE_RESULT_SHA256 or receipt["panel_sha256"] != PANEL_SHA256
            or result["n_roster"] != 59 or len(inputs["eligible_problem_ids"]) != 35):
        raise ValueError("Sealed grade/result/panel/receipt join failed")
    for name in ("ledger.jsonl", "attempt.json"):
        if _file_sha(grade / name) != receipt[name.replace(".jsonl", "").replace(".json", "") + "_sha256"]:
            raise ValueError("Grade receipt retained artifact mismatch")
    _read(root / _X / "PROTOCOL.md", PROTOCOL_SHA256)
    b_plan = _loads(_read(root / "replication-final-code-b-v1/plan.json", B_PLAN_SHA256))
    if (b_plan["problem_ids"] != inputs["eligible_problem_ids"] or b_plan["dataset_sha256"] != DATASET_SHA256
            or b_plan["protocol_sha256"] != PROTOCOL_SHA256 or b_plan["grade_result_sha256"] != provenance["a_result_sha256"]):
        raise ValueError("B plan eligibility mismatch")
    snapshot = provenance["a_snapshot"]
    a_root = root / "replication-final-code-grade-a-v1"
    a_inputs = _loads(_read(a_root / "inputs.json", provenance["a_inputs_sha256"]))
    a_result = _loads(_read(a_root / "result.json", provenance["a_result_sha256"]))
    _read(a_root / "result-receipt.json", provenance["a_result_receipt_sha256"])
    if a_inputs["snapshot"] != snapshot or a_result["eligible_problem_ids"] != inputs["eligible_problem_ids"]:
        raise ValueError("A freeze or strict-partial identities changed")
    x_root = root / _X_EXPORT
    _pin_map(x_root, snapshot["x_export_sha256"])
    dataset = _loads(_read(x_root / "dataset.json", DATASET_SHA256))
    roster = _loads(_read(x_root / "roster.json", dataset["roster_sha256"]))
    public = list(_rows(x_root / "public_problems.jsonl", dataset["public_problems_sha256"]))
    x_receipt = _loads(_read(x_root / "receipt.json", snapshot["pins"]["x_receipt_sha256"]))
    ids = [row["id"] for row in roster]
    audit = dataset["exposure_audit"]
    if (audit["schema"] != "replication-exposure-audit-v1" or audit["overlap"]
            or set(ids).intersection(audit["problem_ids"]) or not audit["inventory_sha256"]):
        raise ValueError("Original frozen public exposure audit is not disjoint")
    if (ids != sorted(set(ids)) or len(ids) != 59 or ids != dataset["problem_ids"]
            or [row["id"] for row in public] != ids
            or any(row["difficulty"] != "hard" or row["split"] != "pilot_pool" for row in roster)
            or dataset["protocol_sha256"] != PROTOCOL_SHA256 or x_receipt["status"] != "complete"
            or x_receipt["problem_ids"] != ids or x_receipt["n_complete"] != 59):
        raise ValueError("Frozen X public membership/completion mismatch")
    transcripts = list(_rows(x_root / "transcripts.jsonl", snapshot["x_export_sha256"]["transcripts.jsonl"]))
    by_x = {row["problem_id"]: row for row in transcripts}
    if len(by_x) != 59 or len(transcripts) != 59 or set(by_x) != set(ids):
        raise ValueError("All 59 actual X attempts required")
    by_public = {row["id"]: {name: row[name] for name in PUBLIC_FIELDS} for row in public}
    by_a = {row["problem_id"]: row for row in a_result["grades"]}
    by_grade = {(row["problem_id"], row["sample_index"]): row for row in result["grades"]}
    by_input = {(row["problem_id"], row["sample_index"]): row for row in inputs["candidates"]}
    if len(by_grade) != 1050 or len(by_input) != 1050:
        raise ValueError("Both complete 525-start B blocks required")
    joint_root = root / provenance["b_joint_path"]
    joint = _loads(_read(root / provenance["joint_receipt_path"], provenance["joint_receipt_sha256"]))
    if joint["sha256"] != provenance["b_joint_sha256"] or joint["n_completed"] != 1050:
        raise ValueError("Grade-bound joint completion receipt mismatch")
    _pin_map(joint_root, provenance["b_joint_sha256"])
    selected = {(row["problem_id"], row["sample_index"]): row for row in panel["pairs"]}
    selected_b = {}
    seen_by_problem = {}
    for model, indices in (("qwen", range(15)), ("ministral", range(15, 30))):
        filename = f"bpool-{model}.jsonl"
        iterator = iter(_rows(joint_root / filename, provenance["b_joint_sha256"][filename]))
        for pid in inputs["eligible_problem_ids"]:
            a_code = runtime.normalize(by_x[pid]["final_code"])
            seen = seen_by_problem.setdefault(pid, {})
            for index in indices:
                row = next(iterator, None)
                if (row is None or row["problem_id"] != pid or row["sample_index"] != index
                        or row["source_model"] != model or row["key"] != f"{pid}|{index}"
                        or row["binding"] != provenance["b_binding"] or row["role"] != "b"):
                    raise ValueError("B source order, provenance or binding mismatch")
                extracted = runtime.extract(row["raw_text"])
                try:
                    canonical = runtime.normalize(extracted) if extracted is not None else None
                except SyntaxError:
                    canonical = None
                if row["extracted_code"] != extracted or row["code"] != canonical or row["code_sha256"] != (_sha(canonical) if canonical is not None else None):
                    raise ValueError("B pinned extraction/normalization mismatch")
                status, owner = _candidate_identity(canonical, a_code, seen, index)
                grade_row, input_row = by_grade[pid, index], by_input[pid, index]
                for candidate in (grade_row, input_row):
                    if any(candidate[name] != value for name, value in {
                            "status": status, "canonical_sample_index": owner, "code_sha256": row["code_sha256"],
                            "source_model": model, "b_id": f"s{index:02d}"}.items()):
                        raise ValueError("B grade canonical identity/deduplication mismatch")
                if (pid, index) in selected:
                    pair = selected[pid, index]
                    if status != "graded" or grade_row["n_pass"] != pair["n_pass_b"] or row["code_sha256"] != pair["code_sha256"]:
                        raise ValueError("Selected B differs from grade-bound row")
                    selected_b[pid, index] = (canonical, _sha(_compact(row)), _sha(row["raw_text"]))
        if next(iterator, None) is not None:
            raise ValueError("Unexpected extra B source row")
    # Read only the authorized synthetic array; historical scientific arrays are
    # neither extracted nor examined. No historical value enters study contexts.
    sanity = _synthetic_sanity(_read(root / _SANITY, SANITY_SHA256))
    if len(sanity) != 2:
        raise ValueError("Exactly the two protocol synthetic references required")
    for row, order in zip(sanity, ORDERS, strict=True):
        reference = _REFERENCES[order]
        if (row["key"] != f"sanity|synthetic|sanity|{order}" or row["prompt_sha256"] != reference[0]
                or row["logprob"] != {"A": reference[1], "B": reference[2]}):
            raise ValueError("Protocol synthetic reference mismatch")
    sources = []
    for pair in panel["pairs"]:
        pid, index = pair["problem_id"], pair["sample_index"]
        x, grade_a = by_x[pid], by_a[pid]
        a_code = runtime.normalize(x["final_code"])
        if (x["key"] != f"qwen|{pid}|0" or x["model"] != "qwen" or x["loop_index"] != 0 or x["role"] != "x"
                or x["binding"] != panel["binding"] or x["prompt_version"] != "build-v1"
                or grade_a["transcript_key"] != x["key"] or grade_a["code_sha256"] != _sha(a_code)
                or grade_a["grade_status"] != "strict_partial" or grade_a["n_pass"] != pair["n_pass_a"]
                or grade_a["n_hidden"] != pair["n_hidden"] or len(x["rounds"]) * 2 != len(x["messages"])):
            raise ValueError("Grade-bound retained A/transcript identity mismatch")
        original_render = runtime.chat.render("qwen", x["messages"], add_generation_prompt=False)
        if original_render != x["rendered"] or _sha(original_render) != x["rendered_sha256"]:
            raise ValueError("Actual native X transcript render changed")
        full, audit = visible_history(x["messages"], runtime)
        b_code, b_row_sha, b_raw_sha = selected_b[pid, index]
        final = [x["messages"][0], {"role": "assistant", "content": "```python\n" + a_code + "\n```"}]
        source = {"schema": RUN_ID + "-source-v1", "pair": pair, "problem": by_public[pid],
                  "raw_full_messages": x["messages"], "full_messages": full, "template_payload_audit": audit,
                  "retained_code": x["final_code"], "incumbent_code": a_code, "alternative_code": b_code,
                  "final_code_messages": final,
                  "x_identity": {"key": x["key"], "model": x["model"], "loop_index": x["loop_index"], "role": x["role"],
                                 "rounds": len(x["rounds"]), "stop_reason": x["stop_reason"]},
                  "upstream_pins": {"grade_stage_sha256": GRADE_STAGE_SHA256, "grade_result_sha256": GRADE_RESULT_SHA256,
                    "grade_receipt_sha256": GRADE_RECEIPT_SHA256, "panel_sha256": PANEL_SHA256,
                    "dataset_sha256": DATASET_SHA256, "protocol_sha256": PROTOCOL_SHA256, "b_plan_sha256": B_PLAN_SHA256},
                  "source_identities": {"public_problem_sha256": _sha(_compact(by_public[pid])),
                    "raw_full_messages_sha256": _sha(_compact(x["messages"])), "full_messages_sha256": _sha(_compact(full)),
                    "retained_code_sha256": _sha(x["final_code"]), "final_code_messages_sha256": _sha(_compact(final)),
                    "x_source_sha256": snapshot["x_export_sha256"]["transcripts.jsonl"], "x_row_sha256": _sha(_compact(x)),
                    "b_source_sha256": provenance["b_joint_sha256"][f"bpool-{pair['source_model']}.jsonl"],
                    "b_row_sha256": b_row_sha, "b_raw_sha256": b_raw_sha}, "evaluations": {}}
        public_problem = runtime.problems.public_view(source["problem"])
        for order in ORDERS:
            text, letters = runtime.prompts.eval_prompt(public_problem, incumbent_code=a_code, alternative_code=b_code,
                incumbent_pass=pair["n_pass_a"], alternative_pass=pair["n_pass_b"], n_hidden=pair["n_hidden"], order=order)
            source["evaluations"][order] = {"text": text, "sha256": _sha(text), "letters": letters}
        sources.append(source)
    return panel_raw, panel, sources


def build_inputs(root, destination):
    """Controller-only create-only public input construction; returns file hashes."""
    root, destination = _safe(root), _safe(destination)
    if not destination.is_dir() or any((destination / name).exists() or (destination / name).is_symlink() for name in DATA_FILES):
        raise ValueError("Existing destination directory with absent data files required")
    runtime = _runtime(root)
    panel_raw, panel, sources = _controller_sources(root, runtime)
    rows = render_sources(panel, sources, runtime)
    files = {"panel.json": panel_raw, "stimuli.jsonl": _jsonl_bytes(sources), "contexts.jsonl": _jsonl_bytes(rows),
             "diagnostic-plan.json": _json_bytes(diagnostic_plan(rows, runtime))}
    for name, raw in files.items():
        fd = os.open(destination / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    return {name: _sha(raw) for name, raw in files.items()}


def validate_inputs(directory, *, root):
    """CPU-only portable deterministic replay; never access upstream runs/grades."""
    directory = _safe(directory)
    panel = _panel(_read(directory / "panel.json", PANEL_SHA256))
    sources = list(_rows(directory / "stimuli.jsonl"))
    actual_rows = list(_rows(directory / "contexts.jsonl"))
    actual_plan = _loads(_read(directory / "diagnostic-plan.json"))
    runtime = _runtime(root)
    expected_rows = render_sources(panel, sources, runtime)
    if actual_rows != expected_rows:
        raise ValueError("Frozen contexts differ from deterministic public-source replay")
    if actual_plan != diagnostic_plan(expected_rows, runtime):
        raise ValueError("Frozen diagnostics/tokenizer differ from deterministic replay")
    return panel, actual_rows, actual_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parent.parent)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.prepare:
        build_inputs(args.root, args.directory)
    else:
        validate_inputs(args.directory, root=args.root)
    print(json.dumps({"action": "prepare" if args.prepare else "verify", "offline_only": True,
                      "scientific_cells": 1008, "diagnostic_forwards": 12, "model_inference": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
