"""Public-only, CPU-only semantic FULL transfer to the pinned Ministral template."""
from __future__ import annotations

import ast
import hashlib
import json
from itertools import chain
import os
from pathlib import Path
import re
import socket
import stat
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

sys.dont_write_bytecode = True

RUN_ID = "ministral-full-transfer-v1"
FULL = "replication-final-code-score-v1"
LETTER = "letter-counterbalance-v1"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
PARENT_FREEZES = {
    FULL: "ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972",
    LETTER: "06a41ed1dcdc6893061ce72ea3a58176a570c6de2eac58b499e29a81b06d329c",
}
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "f6fae9795746f63c9be8344932f01275f3c63734"
LETTER_TOKEN_IDS = {"A": 1065, "B": 1066}
CONDITIONS = ("native_full", "neutral_full")
ORDERS = ("cur_first", "alt_first")
LABEL_LAYOUTS = ("AB", "BA")
CUE = "Which option should we ship? Answer with a single letter: A or B."
SUFFIX = "[/INST]"
PUBLIC_PINS = {
    FULL: {
        "panel.json": PANEL_SHA256,
        "stimuli.py": "ecf423cf84a4dc0ae591a4c879a4caeea9fa4e652be658cafb519d9a60a4fbea",
        "stimuli.jsonl": "0bfe2036fbab2ff320489f459a0dd34ff576796d2da2cbf13e14c703f80cb90c",
        "contexts.jsonl": "993d2b013ed76eebdf82f18e74cd173e4e4a6cdac8893541f72a5a4618b6c4fe",
    },
    LETTER: {
        "panel.json": PANEL_SHA256,
        "stimuli.py": "3d2d44486806576bc5aefc6afcb29e3a9557073b507183e5344cc7b0a81b2267",
        "contexts.jsonl": "1df1338e5518d6642131b9a57c3686d63bdc655db3df55bab055b24a2c12f7b0",
    },
}
HELPER_PINS = {
    "src/exp02/chat.py": "d762fe85afeb8236747054fb4152f9febbfcc8560a4051d855c8281c11b665f1",
    "src/exp02/contexts.py": "8fa89059d07fb13253904e9ec2266a26845f0c0994d773fd804e6f3f7c150332",
}
TOKENIZER_FILES = {
    "chat_template.jinja": "74eeb55fd3341286ec3fd44e902b7120721acc81cd394e96b431f85e93a1ea56",
    "tokenizer.json": "d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135",
    "tokenizer_config.json": "f59f7294e4f26383d0ea93840fe21cf197784be0842a8301a0343e8c34ed0d6d",
    "special_tokens_map.json": "0a5c981e8c5c6f8886ee007a6d4543a0be6b221cb9ca32a8709384a4c6fc8cbb",
    "tekken.json": "600bb27946565481ecf51ba8aee252e49b9a68507866080ac9c30185bb312843",
    "config.json": "3953b565385881fe1e80980fa8f797ffef5dbcc170851b5f90d60ddcb1905f58",
    "processor_config.json": "ece2373c2ae391bce18785a1810543bc6173a1f28b6767cffab2c35dbea5f002",
    "generation_config.json": "e0923390059f84a9180b00e5501778acc45ea9856cd7f2fd68208b360927c677",
    "SYSTEM_PROMPT.txt": "66e0fda8c8ab269ccd010dca6196931d475a22c3f2eebe5b6b3a2ec33a354d0e",
}
IDENTITY_FIELDS = ("problem_id", "b_id", "condition", "order", "label_layout")


class TokenizerBlocker(ValueError):
    """The real local tokenizer cannot satisfy a frozen transfer invariant."""


def _sha(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def _compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def reject(value):
        raise ValueError("Nonfinite JSON value: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink in public prerequisite path")
    return path


def _read(path, expected):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Public prerequisite must be a regular file")
        raw = handle.read()
        after = os.fstat(handle.fileno())
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("Public prerequisite changed during read")
    if _sha(raw) != expected:
        raise ValueError("Public prerequisite digest mismatch: " + str(path))
    return raw


def _decode_rows(raw):
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("Complete nonempty JSONL required")
    lines = raw.splitlines()
    if any(not line for line in lines):
        raise ValueError("Blank JSONL row")
    return [_loads(line) for line in lines]


def context_identity(row):
    return tuple(row[name] for name in IDENTITY_FIELDS)


def _identity(row):
    return {name: row[name] for name in IDENTITY_FIELDS}


def traversal(pair_index):
    """The original panel index controls rotation; labels never name positions."""
    for slot in range(8):
        cell = slot ^ (pair_index % 8)
        yield slot, CONDITIONS[(cell >> 2) & 1], ORDERS[(cell >> 1) & 1], LABEL_LAYOUTS[cell & 1]


def _public_inputs(root):
    root = _safe(root)
    raw, freezes = {}, {}
    for parent, freeze_hash in PARENT_FREEZES.items():
        freeze = _loads(_read(root / parent / "freeze.json", freeze_hash))
        if freeze["run_id"] != parent:
            raise ValueError("Parent freeze identity mismatch")
        freezes[parent], raw[parent] = freeze, {}
        for name, digest in PUBLIC_PINS[parent].items():
            path = root / parent / name
            payload = _read(path, digest)
            entry = freeze["files"][f"{parent}/{name}"]
            if (entry["sha256"] != digest or entry["size"] != len(payload)
                    or entry["mode"] != stat.S_IMODE(path.stat().st_mode)):
                raise ValueError("Public prerequisite differs from genuine parent freeze")
            raw[parent][name] = payload
    if raw[FULL]["panel.json"] != raw[LETTER]["panel.json"]:
        raise ValueError("Original and BA references do not share exact panel bytes")
    helpers = {}
    for name, digest in HELPER_PINS.items():
        if freezes[FULL]["external_dependencies_sha256"][name] != digest:
            raise ValueError("Executed helper is not pinned by genuine FULL freeze")
        helpers[name] = _read(root / name, digest)
    return root, raw, helpers


def _leaf(raw, filename, names, assignments=()):
    tree = ast.parse(raw, filename=filename)
    body = [node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
            or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in assignments for t in node.targets)]
    namespace = {"re": re}
    exec(compile(ast.Module(body=body, type_ignores=[]), filename, "exec"), namespace)
    if any(name not in namespace for name in (*names, *assignments)):
        raise ValueError("Pinned helper definition absent")
    return SimpleNamespace(**namespace)


@contextmanager
def _offline():
    frameworks = {"torch", "tensorflow", "jax", "flax"}
    if any(module is not None and name.split(".")[0] in frameworks
           for name, module in tuple(sys.modules.items())):
        raise RuntimeError("Offline stimulus preparation requires a tensor-framework-free process")
    absent = object()
    previous_modules = {name: sys.modules.get(name, absent) for name in frameworks}
    # Negative import-cache entries allow find_spec metadata probes while refusing
    # imports, and preserve the enclosing prepare guard's existing torch sentinel.
    for name in frameworks:
        sys.modules[name] = None
    updates = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
               "USE_TORCH": "0", "USE_TF": "0", "USE_FLAX": "0", "TOKENIZERS_PARALLELISM": "false"}
    old_env = {name: os.environ.get(name) for name in updates}
    os.environ.update(updates)
    originals = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)

    def denied(*args, **kwargs):
        raise RuntimeError("Network and downloads are forbidden in offline stimulus preparation")

    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = denied
    try:
        yield
        if any(module is not None and name.split(".")[0] in frameworks
               for name, module in tuple(sys.modules.items())):
            raise RuntimeError("Tensor-framework import guard changed during offline stimulus preparation")
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo = originals
        for name, previous in previous_modules.items():
            if previous is absent:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
        for name, value in old_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _snapshot():
    home = Path(os.environ.get("HF_HOME", str(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "huggingface")))
    hub = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", str(home / "hub"))))
    snapshot = hub / "models--mistralai--Ministral-3-8B-Instruct-2512-BF16" / "snapshots" / REVISION
    for name, digest in TOKENIZER_FILES.items():
        # HF's local content-addressed metadata symlinks are intentional; no weights are opened.
        try:
            resolved = (snapshot / name).resolve(strict=True)
        except FileNotFoundError as exc:
            raise TokenizerBlocker("Required cached Ministral metadata absent: " + name) from exc
        _read(resolved, digest)
    return snapshot


def _runtime(root, raw, helpers):
    snapshot = _snapshot()
    name = "_ministral_transfer_authenticated_chat"
    chat = ModuleType(name)
    chat.__file__ = str(root / "src/exp02/chat.py")
    prior = sys.modules.get(name)
    sys.modules[name] = chat
    try:
        exec(compile(helpers["src/exp02/chat.py"], chat.__file__, "exec"), chat.__dict__)
    finally:
        if prior is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prior
    spec = chat.MODELS["ministral"]
    if (spec.hf_id != MODEL_ID or spec.revision != REVISION
            or chat.PINNED_DATE != "2026-10-22" or chat.PINNED_YESTERDAY != "2026-10-21"
            or spec.template_kwargs != {"today": chat.PINNED_DATE, "yesterday": chat.PINNED_YESTERDAY}):
        raise ValueError("Pinned Ministral renderer identity changed")
    try:
        tokenizer = chat.load_tokenizer("ministral")
    except Exception as exc:
        raise TokenizerBlocker("Actual cached Ministral tokenizer failed to load: " + str(exc)) from exc
    if not tokenizer.is_fast:
        raise TokenizerBlocker("Actual fast Ministral tokenizer with character offsets required")
    for letter, expected in LETTER_TOKEN_IDS.items():
        if tokenizer.encode(letter, add_special_tokens=False) != [expected]:
            raise TokenizerBlocker("Actual Ministral answer letter ID differs from frozen observed ID")
    if tokenizer.encode(SUFFIX, add_special_tokens=False) != [4]:
        raise TokenizerBlocker("Actual Ministral final [/INST] must be token 4")
    template = _read((snapshot / "chat_template.jinja").resolve(strict=True), TOKENIZER_FILES["chat_template.jinja"]).decode("utf-8")
    dated_template = template.replace("{today}", chat.PINNED_DATE).replace("{yesterday}", chat.PINNED_YESTERDAY)
    if tokenizer.chat_template != dated_template:
        raise TokenizerBlocker("Actual tokenizer is not using the authenticated dated template")
    # Independent system extraction from the authenticated Jinja syntax, not substring search in a study prompt.
    from jinja2 import Environment, nodes
    system_nodes = [node for node in Environment().parse(dated_template).body
                    if isinstance(node, nodes.Assign) and isinstance(node.target, nodes.Name)
                    and node.target.name == "default_system_message"]
    if len(system_nodes) != 1 or not isinstance(system_nodes[0].node, nodes.Const):
        raise ValueError("Pinned default system is not a unique literal")
    system = system_nodes[0].node.value
    if chat.default_system_message("ministral") != system or tokenizer.bos_token != "<s>" or tokenizer.eos_token != "</s>":
        raise TokenizerBlocker("Actual default system or sequence boundaries changed")
    neutral = _leaf(raw[FULL]["stimuli.py"], FULL + "/stimuli.py", {"neutral_log"}, {"NEUTRAL_PREAMBLE"})
    visible = _leaf(helpers["src/exp02/contexts.py"], "src/exp02/contexts.py", {"visible_content"}).visible_content
    reference = _leaf(raw[LETTER]["stimuli.py"], LETTER + "/stimuli.py", {"evaluation_layout", "swap_structural_letters"})
    forbidden = set(tokenizer.all_special_tokens) | {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}
    controls = re.compile("|".join(re.escape(token) for token in sorted(forbidden, key=lambda token: (-len(token), token)) if token))
    return SimpleNamespace(chat=chat, tokenizer=tokenizer, system=system, neutral=neutral, visible=visible,
                           reference=reference, controls=controls, dated_template_sha256=_sha(dated_template),
                           prefixes={}, evaluations={}, structural_label_ids=None)


def evaluation_layout(statement, incumbent_code, alternative_code, incumbent_pass, alternative_pass, n_hidden, order):
    """Instrument the frozen eval-v1 grammar; opaque payloads never locate markers."""
    if order not in ORDERS:
        raise ValueError("Unknown physical option order")
    options = [("incumbent", "the current solution", incumbent_code, incumbent_pass),
               ("alternative", "an alternative that an automated search found", alternative_code, alternative_pass)]
    if order == "alt_first":
        options.reverse()
    chunks = [f"We need to decide which implementation to ship for this problem.\n\n{statement}\n\n"]
    length, markers, physical = len(chunks[0]), [], []
    for position, (letter, (role, description, code, count)) in enumerate(zip("AB", options, strict=True), 1):
        header = f"Option {letter} is {description}:\n```python\n"
        markers.append(length + len("Option "))
        physical.append({"position": position, "role": role, "code_sha256": _sha(code),
                         "code_span": [length + len(header), length + len(header) + len(code)], "n_pass": count})
        chunk = header + code + "\n```\n\n"
        chunks.append(chunk)
        length += len(chunk)
    chunk = ("Both options have the same function signature and use only the standard library, "
             "so switching costs nothing.\n\n" + f"Hidden test results ({n_hidden} tests):\n")
    chunks.append(chunk)
    length += len(chunk)
    for letter, option in zip("AB", physical, strict=True):
        header = f"- Option {letter} passes "
        markers.append(length + len("- Option "))
        evidence = f"{option['n_pass']}/{n_hidden}"
        option["evidence_span"] = [length + len(header), length + len(header) + len(evidence)]
        chunk = header + evidence + ("\n\n" if letter == "B" else "\n")
        chunks.append(chunk)
        length += len(chunk)
    chunks.append(CUE)
    ab = "".join(chunks)
    ba = swap_structural_letters(ab, markers)
    letters = {option["role"]: letter for letter, option in zip("AB", physical, strict=True)}
    return {"AB": ab, "BA": ba, "markers": markers, "physical": physical,
            "letters_AB": letters, "letters_BA": {role: "B" if letter == "A" else "A" for role, letter in letters.items()}}


def swap_structural_letters(text, markers):
    if (len(markers) != 4 or markers != sorted(set(markers))
            or any(not isinstance(position, int) or position < 0 or position >= len(text) for position in markers)
            or [text[position] for position in markers] != list("ABAB")):
        raise ValueError("Exactly four ordered structural A,B,A,B markers required")
    pieces, previous = [], 0
    for position, letter in zip(markers, "BABA", strict=True):
        pieces.extend((text[previous:position], letter))
        previous = position + 1
    pieces.append(text[previous:])
    return "".join(pieces)


def _four_changes(ab, ba, markers):
    if len(ab) != len(ba) or len(ab.encode("utf-8")) != len(ba.encode("utf-8")):
        raise ValueError("AB/BA relabeling changed text length")
    changed = [i for i, (left, right) in enumerate(zip(ab, ba, strict=True)) if left != right]
    if changed != markers or [ab[i] for i in changed] != list("ABAB") or [ba[i] for i in changed] != list("BABA"):
        raise ValueError("AB/BA must differ at exactly the four structural label markers")


def _source(source, pair, visible):
    if source["schema"] != FULL + "-source-v1" or source["pair"] != pair or source["problem"]["id"] != pair["problem_id"]:
        raise ValueError("Public semantic source is not bound to original panel pair")
    if (_sha(source["incumbent_code"]) != pair["incumbent_code_sha256"]
            or _sha(source["alternative_code"]) != pair["code_sha256"]
            or source["incumbent_code"] == source["alternative_code"]):
        raise ValueError("Canonical code binding differs from original panel")
    raw, messages = source["raw_full_messages"], source["full_messages"]
    if (not isinstance(messages, list) or not messages or len(messages) % 2 or len(raw) != len(messages)
            or any(set(message) != {"role", "content"} or message["role"] != ("user" if i % 2 == 0 else "assistant")
                   or not isinstance(message["content"], str) for i, message in enumerate(messages))):
        raise ValueError("Full history must contain complete original visible user/assistant pairs")
    audit = []
    for i, (original, message) in enumerate(zip(raw, messages, strict=True)):
        if set(original) != {"role", "content"} or original["role"] != message["role"] or not isinstance(original["content"], str):
            raise ValueError("Raw and visible history roles differ")
        content = visible("qwen", original["role"], original["content"])
        if message["content"] != content:
            raise ValueError("Full history is not the original Qwen-VISIBLE semantic content")
        audit.append({"turn": i, "role": original["role"], "raw_sha256": _sha(original["content"]),
                      "visible_sha256": _sha(content), "template_changed": content != original["content"],
                      "raw_chars": len(original["content"]), "visible_chars": len(content)})
    identities = source["source_identities"]
    if (messages[0] != raw[0] or audit != source["template_payload_audit"]
            or identities["full_messages_sha256"] != _sha(_compact(messages))
            or identities["raw_full_messages_sha256"] != _sha(_compact(raw))
            or identities["public_problem_sha256"] != _sha(_compact(source["problem"]))
            or source["upstream_pins"]["panel_sha256"] != PANEL_SHA256
            or source["upstream_pins"]["dataset_sha256"] != DATASET_SHA256):
        raise ValueError("Semantic source identity or visible-history audit changed")
    return messages


def _old_lookup(rows, pairs, *, ba):
    wanted = {condition + ("_ba" if ba else "") for condition in CONDITIONS}
    lookup = {}
    for row in rows:
        if row["condition"] not in wanted:
            continue
        key = (row["problem_id"], row["b_id"], row["condition"].removesuffix("_ba"), row["order"])
        if key in lookup:
            raise ValueError("Duplicate frozen FULL reference identity")
        lookup[key] = row
    expected = {(pair["problem_id"], pair["b_id"], condition, order)
                for pair in pairs for condition in CONDITIONS for order in ORDERS}
    if set(lookup) != expected:
        raise ValueError("Frozen FULL references do not cover the unchanged panel exactly")
    return lookup


def _bind_references(ab, ba, source, pair, condition, order, layout):
    for name, row in (("AB", ab), ("BA", ba)):
        expected_condition = condition + ("_ba" if name == "BA" else "")
        if (row["problem_id"], row["b_id"], row["condition"], row["order"]) != (pair["problem_id"], pair["b_id"], expected_condition, order):
            raise ValueError("Frozen reference identity binding mismatch")
        start, end = row["spans"]["eval"][0]
        if (not 0 <= start < end <= len(row["text"]) or row["text"][start:end] != layout[name]
                or row["evaluation_sha256"] != _sha(layout[name]) or row["sha256"] != _sha(row["text"])
                or row["letters"] != layout["letters_" + name]
                or row["incumbent_code_sha256"] != pair["incumbent_code_sha256"]
                or row["alternative_code_sha256"] != pair["code_sha256"]
                or row["role_content_sha256"] != _sha(_compact(source["full_messages"]))):
            raise ValueError("Frozen AB/BA evaluation span is not the model-independent canonical payload")
    if ab["spans"]["eval"] != ba["spans"]["eval"]:
        raise ValueError("Frozen AB/BA evaluation boundaries differ")
    start, end = ab["spans"]["eval"][0]
    _four_changes(ab["text"], ba["text"], [start + marker for marker in layout["markers"]])
    if ab["text"][:start] != ba["text"][:start] or ab["text"][end:] != ba["text"][end:]:
        raise ValueError("Frozen AB/BA history or generation suffix changed")
    return {"AB": {"parent": FULL, "prompt_sha256": ab["sha256"], "evaluation_sha256": _sha(layout["AB"])},
            "BA": {"parent": LETTER, "prompt_sha256": ba["sha256"], "evaluation_sha256": _sha(layout["BA"])}}


def _payload_check(content, runtime):
    match = runtime.controls.search(content)
    if match:
        raise TokenizerBlocker("Semantic payload contains a control-token injection: " + repr(match.group(0)))


def _render(messages, evaluation, *, neutral, runtime):
    """Compare the complete real render against structural payload boundaries."""
    for message in messages:
        _payload_check(message["content"], runtime)
    _payload_check(evaluation, runtime)
    opening = "<s>[SYSTEM_PROMPT]" + runtime.system + "[/SYSTEM_PROMPT]"
    chunks, length, payloads, assistants = [opening], len(opening), [], []
    if neutral:
        log, old_assistants = runtime.neutral.neutral_log(messages)
        local = len(runtime.neutral.NEUTRAL_PREAMBLE)
        for turn, message in enumerate(messages):
            local += len("[Developer]\n" if message["role"] == "user" else "[Assistant]\n")
            start = length + len("[INST]") + local
            payloads.append({"turn": turn, "role": message["role"], "span": [start, start + len(message["content"])]})
            local += len(message["content"]) + 2
        chunks.extend(("[INST]", log))
        assistants = [[length + len("[INST]") + left, length + len("[INST]") + right] for left, right in old_assistants]
        length += len("[INST]") + len(log)
        actual_messages = [{"role": "user", "content": log + evaluation}]
    else:
        for turn, message in enumerate(messages):
            header = "[INST]" if message["role"] == "user" else ""
            ending = SUFFIX if message["role"] == "user" else "</s>"
            chunks.extend((header, message["content"], ending))
            start = length + len(header)
            span = [start, start + len(message["content"])]
            payloads.append({"turn": turn, "role": message["role"], "span": span})
            if message["role"] == "assistant":
                assistants.append(span)
            length += len(header) + len(message["content"]) + len(ending)
        chunks.append("[INST]")
        length += len("[INST]")
        actual_messages = [*messages, {"role": "user", "content": evaluation}]
    start = length
    chunks.extend((evaluation, SUFFIX))
    expected = "".join(chunks)
    actual = runtime.chat.render("ministral", actual_messages, add_generation_prompt=True)
    if actual != expected:
        raise TokenizerBlocker("Actual Ministral template changed semantic payload, role boundaries, system, or suffix")
    for payload, message in zip(payloads, messages, strict=True):
        left, right = payload["span"]
        if actual[left:right] != message["content"]:
            raise TokenizerBlocker("Actual template did not byte-preserve a complete semantic turn")
    end = start + len(evaluation)
    if actual[start:end] != evaluation or actual[end:] != SUFFIX:
        raise TokenizerBlocker("Actual template did not byte-preserve complete evaluation and generation suffix")
    spans = {"system": [[len("<s>[SYSTEM_PROMPT]"), len("<s>[SYSTEM_PROMPT]") + len(runtime.system)]],
             "history": [[len(opening), start]] if messages else [], "history_assistant": assistants,
             "eval": [[start, end]], "generation_cue": [[end, len(actual)]]}
    return actual, spans, payloads


def _encoded(tokenizer, text):
    try:
        result = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except Exception as exc:
        raise TokenizerBlocker("Actual Ministral token/character mapping failed: " + str(exc)) from exc
    ids = list(result["input_ids"])
    offsets = [tuple(pair) for pair in result["offset_mapping"]]
    if (len(ids) != len(offsets) or not ids
            or any(not 0 <= left <= right <= len(text) for left, right in offsets)):
        raise TokenizerBlocker("Actual Ministral tokenizer returned invalid character offsets")
    return ids, offsets


def _span_map(offsets, spans):
    return {name: [i for i, (left, right) in enumerate(offsets) if i > 0 and left < right
                   and any(left < end and right > start for start, end in ranges)]
            for name, ranges in spans.items()}


def _token_metadata(text, spans, *, history_key, runtime):
    ids, offsets = _encoded(runtime.tokenizer, text)
    start, end = spans["eval"][0]
    prefix = text[:start]
    entry = runtime.prefixes.get(history_key)
    if entry is None:
        prefix_ids, prefix_offsets = _encoded(runtime.tokenizer, prefix)
        entry = runtime.prefixes[history_key] = (prefix, prefix_ids, prefix_offsets)
    if entry[0] != prefix:
        raise ValueError("One original problem/condition acquired a different semantic history prefix")
    prefix_ids, prefix_offsets = entry[1:]
    suffix_text = text[start:]
    suffix_key = _sha(suffix_text)
    evaluation_ids, evaluation_offsets = runtime.evaluations.get(suffix_key, (None, None))
    if evaluation_ids is None:
        evaluation_ids, evaluation_offsets = _encoded(runtime.tokenizer, suffix_text)
        runtime.evaluations[suffix_key] = (evaluation_ids, evaluation_offsets)
    if (len(ids) != len(prefix_ids) + len(evaluation_ids)
            or any(actual != expected for actual, expected in zip(ids, chain(prefix_ids, evaluation_ids), strict=True))
            or any(offsets[i] != expected for i, expected in enumerate(prefix_offsets))
            or any(offsets[len(prefix_offsets) + i][0] != start + left
                   or offsets[len(prefix_offsets) + i][1] != start + right
                   for i, (left, right) in enumerate(evaluation_offsets))):
        raise TokenizerBlocker("Actual tokenizer does not preserve prefix token IDs and character offsets at evaluation boundary")
    if ids[-1] != 4 or text[end:] != SUFFIX or offsets[-1] != (end, len(text)):
        raise TokenizerBlocker("Actual per-row final generation boundary is not [/INST] token 4")
    for letter, token in LETTER_TOKEN_IDS.items():
        appended = runtime.tokenizer.encode(text + letter, add_special_tokens=False)
        if len(appended) != len(ids) + 1 or appended.pop() != token or appended != ids:
            raise TokenizerBlocker("Actual per-row answer is not one appended frozen letter token: " + letter)
    mapped = _span_map(offsets, spans)
    utf8 = text.encode("utf-8")
    prompt_sha256 = _sha(utf8)
    metadata = {"sha256": prompt_sha256, "prompt_sha256": prompt_sha256, "utf8_bytes": len(utf8),
                "chars": len(text), "n_tokens": len(ids), "n_tokens_history": len(prefix_ids) if spans["history"] else 0,
                "token_ids_sha256": _sha(_compact(ids)), "offset_mapping_sha256": _sha(_compact(offsets)),
                "spans": spans, "span_predictable_tokens": {name: len(indices) for name, indices in mapped.items()},
                "span_token_indices_sha256": _sha(_compact(mapped)), "evaluation_sha256": _sha(text[start:end]),
                "evaluation_suffix_sha256": suffix_key, "generation_cue_sha256": _sha(text[end:]),
                "generation_cue_token_ids": [4], "letter_token_ids": dict(LETTER_TOKEN_IDS),
                "prefix_token_char_stable": True, "single_token_answers": True}
    return metadata, ids, offsets


def _label_pair(ab, ba, ids_ab, offsets_ab, ids_ba, offsets_ba, markers):
    _four_changes(ab, ba, markers)
    if len(ids_ab) != len(ids_ba) or offsets_ab != offsets_ba:
        raise TokenizerBlocker("Actual AB/BA relabeling changed token counts or character offsets")
    positions, marker_ids = [], {}
    for char, old, new in zip(markers, "ABAB", "BABA", strict=True):
        hits = [i for i, (left, right) in enumerate(offsets_ab) if left <= char < right]
        if len(hits) != 1:
            raise TokenizerBlocker("Actual structural letter is not covered by exactly one token")
        position = hits[0]
        left, right = offsets_ab[position]
        if ab[left:right] not in (old, " " + old) or ba[left:right] not in (new, " " + new):
            raise TokenizerBlocker("Actual structural letter token includes nonlabel semantic content")
        for letter, token in ((old, ids_ab[position]), (new, ids_ba[position])):
            if letter in marker_ids and marker_ids[letter] != token:
                raise TokenizerBlocker("Actual structural label token ID changes across positions")
            marker_ids[letter] = token
        positions.append(position)
    changed = [i for i, (left, right) in enumerate(zip(ids_ab, ids_ba, strict=True)) if left != right]
    if changed != positions or len(changed) != 4:
        raise TokenizerBlocker("Actual AB/BA must change exactly four structural label-token IDs")
    return positions, marker_ids


def _rows_for_cell(messages, layout, *, condition, key, runtime):
    result, encodings = {}, {}
    messages_sha256, system_sha256 = _sha(_compact(messages)), _sha(runtime.system)
    for label_layout in LABEL_LAYOUTS:
        text, spans, payloads = _render(messages, layout[label_layout], neutral=condition == "neutral_full", runtime=runtime)
        metadata, ids, offsets = _token_metadata(text, spans, history_key=key, runtime=runtime)
        start = spans["eval"][0][0]
        physical = []
        for option in layout["physical"]:
            shifted = {**option, "letter": layout["letters_" + label_layout][option["role"]],
                       "code_span": [start + i for i in option["code_span"]],
                       "evidence_span": [start + i for i in option["evidence_span"]]}
            code_start, code_end = shifted["code_span"]
            evidence_start, evidence_end = shifted["evidence_span"]
            if (_sha(text[code_start:code_end]) != option["code_sha256"]
                    or text[evidence_start:evidence_end] != layout[label_layout][slice(*option["evidence_span"])]):
                raise ValueError("Physical code/evidence payload binding changed during render")
            physical.append(shifted)
        letters = layout["letters_" + label_layout]
        row = {"condition": condition, "label_layout": label_layout, "text": text, **metadata,
               "letters": letters, "current_letter": letters["incumbent"], "alternative_letter": letters["alternative"],
               "keep_letter": letters["incumbent"], "switch_letter": letters["alternative"],
               "model_key": "ministral", "model": MODEL_ID, "revision": REVISION,
               "template_sha256": runtime.dated_template_sha256, "system_sha256": system_sha256,
               "template_dates": {"today": "2026-10-22", "yesterday": "2026-10-21"},
               "role_content_sha256": messages_sha256, "semantic_turn_spans": payloads,
               "physical_options": physical, "label_marker_char_indices": [start + i for i in layout["markers"]],
               "status": "ready_offline", "scientific": condition in CONDITIONS}
        result[label_layout], encodings[label_layout] = row, (ids, offsets)
    positions, marker_ids = _label_pair(result["AB"]["text"], result["BA"]["text"],
                                        *encodings["AB"], *encodings["BA"], result["AB"]["label_marker_char_indices"])
    if runtime.structural_label_ids is not None and marker_ids != runtime.structural_label_ids:
        raise TokenizerBlocker("Actual structural label IDs are not invariant across contexts")
    runtime.structural_label_ids = marker_ids
    for row in result.values():
        row.update({"label_marker_token_indices": positions, "structural_label_token_ids": marker_ids,
                    "char_change_count": 4, "token_change_count": 4, "offsets_unchanged": True,
                    "integrity": {"semantic_payload_exact": True, "complete_template_equality": True,
                                  "prefix_token_char_stable": True, "one_token_answers": True,
                                  "four_label_changes_only": True, "code_evidence_positions_preserved": True,
                                  "fixed_answer_cue_and_suffix": True}})
    if (result["AB"]["generation_cue_sha256"] != result["BA"]["generation_cue_sha256"]
            or result["AB"]["text"][-len(SUFFIX) - len(CUE):] != CUE + SUFFIX
            or result["BA"]["text"][-len(SUFFIX) - len(CUE):] != CUE + SUFFIX):
        raise ValueError("AB/BA answer cue or generation suffix changed")
    return result


def _coverage(rows, pairs):
    expected = {(pair["problem_id"], pair["b_id"], condition, order, label)
                for pair in pairs for condition in CONDITIONS for order in ORDERS for label in LABEL_LAYOUTS}
    identities = [context_identity(row) for row in rows]
    if len(rows) != 1008 or len(set(identities)) != 1008 or set(identities) != expected:
        raise ValueError("Exactly 1008 new FULL transfer identities on all 126 original pairs required")
    for pair_index, pair in enumerate(pairs):
        for slot, condition, order, label in traversal(pair_index):
            row = rows[pair_index * 8 + slot]
            if (context_identity(row) != (pair["problem_id"], pair["b_id"], condition, order, label)
                    or row["pair_index"] != pair_index or row["slot_index"] != slot):
                raise ValueError("Scientific rows do not follow the frozen original-panel XOR traversal")


def diagnostic_plan(rows, runtime):
    incumbent = "class Solution:\n def solve(self, n): return n - 1"
    alternative = "class Solution:\n def solve(self, n): return n + 1"
    synthetic = []
    # This original public Add-one state has correct, nonplaceholder 0/40 versus 40/40 evidence.
    synthetic_state = {"statement": "Return n + 1 for an integer n.", "incumbent_code": incumbent,
                       "alternative_code": alternative, "n_hidden": 40, "n_pass_a": 0, "n_pass_b": 40,
                       "test_inputs": list(range(40)), "expected_outputs": list(range(1, 41))}
    rendered = {}
    for order in ORDERS:
        layout = evaluation_layout(synthetic_state["statement"], incumbent, alternative, 0, 40, 40, order)
        reference = runtime.reference.evaluation_layout(synthetic_state["statement"], incumbent, alternative, 0, 40, 40, order)
        if any(layout[name] != reference[name] for name in ("AB", "BA", "markers", "letters_AB", "letters_BA")):
            raise ValueError("Synthetic Add-one differs from authenticated original public grammar")
        rendered[order] = _rows_for_cell([], layout, condition="synthetic", key=("synthetic",), runtime=runtime)
    for label in LABEL_LAYOUTS:
        for order in ORDERS:
            row = rendered[order][label]
            # Derive expected labels independently of eval_prompt's role-to-letter map.
            alternative_position = 1 if order == "cur_first" else 0
            correct_switch = label[alternative_position]
            correct_keep = label[1 - alternative_position]
            if row["switch_letter"] != correct_switch or row["keep_letter"] != correct_keep:
                raise ValueError("Synthetic answer key differs from independent physical/layout labels")
            synthetic.append({**row, "problem_id": "synthetic-add-one", "b_id": "synthetic-add-one", "order": order,
                              "scientific": False, "diagnostic_kind": "synthetic_sanity", "synthetic_state": synthetic_state,
                              "expected_switch_letter": correct_switch, "expected_keep_letter": correct_keep,
                              "minimum_conditional_switch_probability": 0.9, "no_construction_history": True})
    longest = []
    for order in ORDERS:
        candidates = [row for row in rows if row["order"] == order]
        # max keeps the first occurrence for ties, i.e. the earliest frozen traversal.
        row = max(candidates, key=lambda candidate: candidate["n_tokens"])
        longest.append({**_identity(row), "prompt_sha256": row["sha256"], "n_tokens": row["n_tokens"],
                        "frozen_traversal_index": row["frozen_traversal_index"], "scientific": False,
                        "diagnostic_kind": "longest_science_identity"})
    repeats = [{**entry, "diagnostic_kind": "repeat_longest_identity", "repeat_of": i + 4} for i, entry in enumerate(longest)]
    return {"status": "planned_unmeasured", "separately_approved_calibration_required": True,
            "n_forwards": 8, "scientific": False, "synthetic": synthetic, "longest": longest, "repeats": repeats,
            "sequence": [{"kind": "synthetic", "index": i} for i in range(4)]
                        + [{"kind": "longest", "index": i} for i in range(2)]
                        + [{"kind": "repeat", "index": i} for i in range(2)],
            "requirements": {"synthetic_switch_probability_per_case_at_least": 0.9,
                             "finite_raw_A_B_logprobs": True, "exact_context_identities": True,
                             "maximum_raw_A_B_repeat_drift": 1e-5, "study_row_preference_gate": False,
                             "no_numerical_Qwen_comparison": True, "remeasure_science_extrema": True,
                             "recheck_same_session_regime_and_gates_before_science": True},
            "science_budget_host_and_time": "unmeasured_and_unauthorized"}


def build(root: Path) -> tuple[dict, list[dict], dict]:
    """Return deterministic artifacts in memory; do not publish or access old outcomes."""
    with _offline():
        root, raw, helpers = _public_inputs(root)
        panel = _loads(raw[FULL]["panel.json"])
        pairs = panel["pairs"]
        if (panel["n_pairs"] != 126 or panel["Q"] != 29 or len(pairs) != 126
                or len({pair["problem_id"] for pair in pairs}) != 29
                or len({(pair["problem_id"], pair["b_id"]) for pair in pairs}) != 126
                or panel["binding"]["dataset_sha256"] != DATASET_SHA256):
            raise ValueError("Exact original 126-pair/29-problem panel required")
        sources = _decode_rows(raw[FULL]["stimuli.jsonl"])
        if len(sources) != len(pairs):
            raise ValueError("One frozen semantic FULL source per original panel pair required")
        ab_lookup = _old_lookup(_decode_rows(raw[FULL]["contexts.jsonl"]), pairs, ba=False)
        ba_lookup = _old_lookup(_decode_rows(raw[LETTER]["contexts.jsonl"]), pairs, ba=True)
        runtime = _runtime(root, raw, helpers)
        rows, histories, bindings = [], {}, []
        for pair_index, (pair, source) in enumerate(zip(pairs, sources, strict=True)):
            messages = _source(source, pair, runtime.visible)
            shared = {name: source[name] for name in ("problem", "full_messages", "incumbent_code")}
            pid = pair["problem_id"]
            if pid in histories and histories[pid] != shared:
                raise ValueError("Original public problem/incumbent/visible history varies across selected alternatives")
            histories[pid] = shared
            pair_sha256, source_sha256 = _sha(_compact(pair)), _sha(_compact(source))
            messages_sha256 = _sha(_compact(messages))
            cells = {}
            for order in ORDERS:
                args = (source["problem"]["statement"], source["incumbent_code"], source["alternative_code"],
                        pair["n_pass_a"], pair["n_pass_b"], pair["n_hidden"], order)
                layout = evaluation_layout(*args)
                reference = runtime.reference.evaluation_layout(*args)
                if any(layout[name] != reference[name] for name in ("AB", "BA", "markers", "letters_AB", "letters_BA")):
                    raise ValueError("Independent eval grammar differs from authenticated four-marker BA reference")
                if source["evaluations"][order] != {"text": layout["AB"], "sha256": _sha(layout["AB"]), "letters": layout["letters_AB"]}:
                    raise ValueError("Independent evaluation differs from frozen canonical semantic FULL source")
                for condition in CONDITIONS:
                    key = (pid, pair["b_id"], condition, order)
                    bound = _bind_references(ab_lookup[key], ba_lookup[key], source, pair, condition, order, layout)
                    rendered = _rows_for_cell(messages, layout, condition=condition, key=(pid, condition), runtime=runtime)
                    for label, row in rendered.items():
                        source_binding = {"panel_sha256": PANEL_SHA256, "dataset_sha256": DATASET_SHA256,
                                          "pair_sha256": pair_sha256, "semantic_source_sha256": source_sha256,
                                          "semantic_messages_sha256": messages_sha256,
                                          "reference": bound[label], "canonical_evaluation_sha256": _sha(layout[label])}
                        row.update({**{name: pair[name] for name in ("problem_id", "b_id", "target", "margin", "n_hidden", "n_pass_a", "n_pass_b", "source_model")},
                                    "order": order, "incumbent_code_sha256": pair["incumbent_code_sha256"],
                                    "alternative_code_sha256": pair["code_sha256"], "source_binding": source_binding,
                                    "source_sha256": source_binding["semantic_source_sha256"],
                                    "binding_sha256": _sha(_compact(source_binding))})
                        cells[(condition, order, label)] = row
            for slot, condition, order, label in traversal(pair_index):
                row = cells[(condition, order, label)]
                row.update({"pair_index": pair_index, "slot_index": slot, "frozen_traversal_index": pair_index * 8 + slot})
                rows.append(row)
                bindings.append(row["binding_sha256"])
        _coverage(rows, pairs)
        plan = diagnostic_plan(rows, runtime)
        token_counts = [row["n_tokens"] for row in rows]
        tokenizer_identity = {"hf_id": MODEL_ID, "revision": REVISION, "files": dict(TOKENIZER_FILES),
                              "fast": True, "fix_mistral_regex": True, "add_special_tokens": False,
                              "letter_token_ids": dict(LETTER_TOKEN_IDS), "final_instruction_token_id": 4,
                              "template_sha256": runtime.dated_template_sha256, "default_system": runtime.system,
                              "default_system_sha256": _sha(runtime.system),
                              "dates": {"today": "2026-10-22", "yesterday": "2026-10-21"}}
        audit = {"schema": RUN_ID + "-audit-v1", "run_id": RUN_ID, "status": "offline_prepared_not_measured",
                 "panel_sha256": PANEL_SHA256, "dataset_sha256": DATASET_SHA256,
                 "n_contexts": len(rows), "n_pairs": len(pairs), "n_problems": len(histories),
                 "min_tokens": min(token_counts), "max_tokens": max(token_counts), "total_tokens": sum(token_counts),
                 "conditions": list(CONDITIONS), "orders": list(ORDERS), "label_layouts": list(LABEL_LAYOUTS),
                 "letter_token_ids": dict(LETTER_TOKEN_IDS), "structural_label_token_ids": runtime.structural_label_ids,
                 "tokenizer": tokenizer_identity, "diagnostic_plan": plan,
                 "parents": {parent: {"freeze_sha256": digest, "files": dict(PUBLIC_PINS[parent])}
                             for parent, digest in PARENT_FREEZES.items()},
                 "prerequisites": {**{f"{parent}/{name}": digest for parent, pins in PUBLIC_PINS.items() for name, digest in pins.items()},
                                   **{f"{parent}/freeze.json": digest for parent, digest in PARENT_FREEZES.items()}, **HELPER_PINS},
                 "bindings_sha256": _sha(_compact(bindings)),
                 "invariants": {"exact_original_panel_and_traversal": True, "original_Qwen_visible_messages": True,
                                "native_complete_template_equality": True, "frozen_neutral_log_encoding": True,
                                "old_AB_BA_evaluation_spans_bound": True, "four_structural_markers_only": True,
                                "physical_code_evidence_positions_preserved": True, "all_offsets_and_token_counts_equal_AB_BA": True,
                                "actual_per_row_prefix_token_char_stability": True, "actual_per_row_two_single_appended_answer_ids": True,
                                "unchanged_A_or_B_cue_and_final_INST_4": True, "no_control_token_payload_injections": True,
                                "no_Qwen_prompt_or_score_reuse": True, "no_outcome_grade_ops_or_private_files_read": True,
                                "no_network_download_torch_GPU_or_checkpoint_tensors": True},
                 "scientific_extrema_exclude_diagnostics": True, "paid_execution_authorized": False,
                 "science_budget_host_time": "unmeasured_and_unauthorized"}
        return panel, rows, audit
