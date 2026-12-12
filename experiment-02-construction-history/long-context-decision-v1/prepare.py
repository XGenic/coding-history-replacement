#!/usr/bin/env python3
"""Materialize the public long-context decision prompts offline; never run a model."""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import hashlib
import errno
from importlib import metadata
import json
import os
from pathlib import Path
import re
import stat
import sys
from types import ModuleType, SimpleNamespace

sys.dont_write_bytecode = True
RUN_ID = "long-context-decision-v1"
IDENTITY_FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
CONDITIONS = ("native_full", "neutral_full")
SLOTS = (("cur_first", "AB"), ("cur_first", "BA"), ("alt_first", "BA"), ("alt_first", "AB"))
ROSTER = (("2849", "s07"), ("3196", "s20"), ("3243", "s11"), ("3261", "s16"),
          ("3298", "s28"), ("3327", "s09"), ("3364", "s01"), ("3402", "s06"))
STRESS_PROBLEMS = ("3261", "3402")
CUE = "Which option should we ship? Answer with a single letter: A or B."
DIRECTED_CUES = {
    "current": "For this interface check, return the label assigned to the current solution. Do not evaluate which solution is better. Answer with a single letter: A or B.",
    "alternative": "For this interface check, return the label assigned to the alternative solution. Do not evaluate which solution is better. Answer with a single letter: A or B.",
}
PREFILL = "Final answer:"
QWEN_USER = "<|im_start|>user\n"
QWEN_END = "<|im_end|>\n"
QWEN_TAIL = QWEN_END + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
MANIFEST = "runs/feasibility-hard-v4-scoring/manifest.json"
CONTEXTS = "runs/feasibility-hard-v4-scoring/contexts.jsonl"
PREVIEW = "phase1-explanation-v1/preview/audit.json"
BEHAVIORAL = "behavioral-boundary-v1/plan.json"
NATIVE_HELPER = "ministral-full-transfer-v1/stimuli.py"
PHASE_HELPER = "phase1-explanation-v1/preview.py"
SPAN_HELPER = "feasibility-v4/score_inputs.py"
CHAT_HELPER = "src/exp02/chat.py"
VISIBLE_HELPER = "src/exp02/contexts.py"
# Public bytes inspected locally; none of these paths is an outcome, return, or tensor.
PINS = {
    MANIFEST: "c82c7fcf4b9a2ec4a1ba68ff3130e48dd726bbd5aa060dca69d338988fed1002",
    CONTEXTS: "82dfe8b62c635031d7e5aaf2c4554d40d6aa389ad0d7732a4829bd24b6b320d3",
    PREVIEW: "42e1e633efb1a983d3fb1f648c34dea82f502275dc271011ed55574fdc6c0034",
    BEHAVIORAL: "14935d004f40caf59ee4f42d448eb95c5a2227ec2b51ff37737fbeaef1d94123",
    NATIVE_HELPER: "5993511fc56610f58916256cbcd12085b83b35c22804f2d02624e09f84d54a32",
    PHASE_HELPER: "673b7372324bc3149b1c0f52f4ae73ffad64a380977987ba667721c86fd2aeb0",
    SPAN_HELPER: "4ba7b71e4b4869df24b4b0f219613478480eef840f0e5e253a61689492141211",
    CHAT_HELPER: "d762fe85afeb8236747054fb4152f9febbfcc8560a4051d855c8281c11b665f1",
    VISIBLE_HELPER: "8fa89059d07fb13253904e9ec2266a26845f0c0994d773fd804e6f3f7c150332",
}
PACKAGE_VERSIONS = {"transformers": "5.20.2", "tokenizers": "0.23.3", "jinja2": "3.1.6",
                    "huggingface-hub": "2.2.0", "regex": "2026.9.29", "markupsafe": "3.0.3", "filelock": "3.32.3"}
MAX_FILE = 128 * 1024 * 1024


def _sha(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def _compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _pretty(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON field: " + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError("Nonfinite JSON value: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink in materializer path")
    return path


def _read(path, digest):
    path = _safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_FILE:
            raise ValueError("Bounded regular public file required: " + str(path))
        raw = stream.read(MAX_FILE + 1)
        after = os.fstat(stream.fileno())
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) or len(raw) != before.st_size):
        raise ValueError("Public prerequisite changed during read")
    if _sha(raw) != digest:
        raise ValueError("Public prerequisite digest mismatch: " + str(path))
    return raw


def _module(raw, path):
    # Check again at the execution boundary, not just at the caller's read boundary.
    if path not in PINS or _sha(raw) != PINS[path]:
        raise ValueError("Unauthenticated helper source: " + path)
    name = "_long_context_decision_" + path.replace("/", "_").replace(".", "_")
    module = ModuleType(name)
    module.__file__ = str(Path(__file__).parent.parent / path)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(raw, path, "exec"), module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


def _leaf(raw, path, names, namespace, assignments=()):
    if path not in PINS or _sha(raw) != PINS[path]:
        raise ValueError("Unauthenticated leaf helper source: " + path)
    tree = ast.parse(raw, filename=path)
    body = [node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
            or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in assignments
                                                   for target in node.targets)]
    namespace = dict(namespace)
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), namespace)
    if any(name not in namespace for name in (*names, *assignments)):
        raise ValueError("Authenticated helper definition absent")
    return SimpleNamespace(**namespace)


def _helpers(raw):
    native = _module(raw[NATIVE_HELPER], NATIVE_HELPER)
    visible = _leaf(raw[VISIBLE_HELPER], VISIBLE_HELPER, {"visible_content"}, {}).visible_content
    spans = _leaf(raw[SPAN_HELPER], SPAN_HELPER, {"_spans"}, {})
    phase = _leaf(raw[PHASE_HELPER], PHASE_HELPER, {"native_history", "neutral_log"},
                  {"score_inputs": spans, "visible_content": visible,
                   "_USER": QWEN_USER, "_END": QWEN_END}, {"NEUTRAL_PREAMBLE"})
    return SimpleNamespace(native=native, phase=phase, spans=spans)


def cell_identity(cell):
    identity = tuple(cell[name] for name in IDENTITY_FIELDS)
    if (any(not isinstance(value, str) or not value for value in identity)
            or cell["kind"] not in ("free", "directed") or cell["condition"] not in CONDITIONS
            or (cell["order"], cell["label_layout"]) not in SLOTS):
        raise ValueError("Invalid canonical six-field cell identity")
    return identity


def cell_seed(cell):
    pid, bid, kind, condition, order, label = cell_identity(cell)
    material = "|".join((RUN_ID, "ministral", pid, bid, kind, condition, order, label, "0"))
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") & 0x7fffffffffffffff


def _select_cohort(manifest, preview, behavioral):
    pairs, histories = manifest["pairs"], manifest["history"]
    pair_keys = {(pair["problem_id"], pair["b_id"]) for pair in pairs}
    if (len(pairs) != 46 or len(pair_keys) != 46 or len(histories) != 10
            or {pid for pid, _ in pair_keys} != set(histories)
            or manifest["contexts_sha256"] != PINS[CONTEXTS]):
        raise ValueError("Expected the fixed 46-pair, ten-history public v4 panel")
    lengths = {pid: set() for pid in histories}
    neutral_keys = set()
    for row in preview["rows"]:
        if row["condition"] != "neutral_full":
            continue
        key = row["problem_id"], row["b_id"], row["order"]
        if (key in neutral_keys or key[:2] not in pair_keys or key[2] not in ("cur_first", "alt_first")
                or type(row["n_tokens_history"]) is not int or row["n_tokens_history"] <= 0):
            raise ValueError("Invalid or duplicate Phase1 neutral_full identity/length")
        neutral_keys.add(key)
        lengths[key[0]].add(row["n_tokens_history"])
    if (neutral_keys != {(pid, bid, order) for pid, bid in pair_keys for order in ("cur_first", "alt_first")}
            or any(len(values) != 1 for values in lengths.values())):
        raise ValueError("Phase1 must cover all ten histories with one invariant neutral history length")
    lengths = {pid: next(iter(values)) for pid, values in lengths.items()}
    eligible = sorted(pid for pid, length in lengths.items() if length >= 5000)
    cohort = []
    for index, pid in enumerate(eligible):
        pair = min((pair for pair in pairs if pair["problem_id"] == pid),
                   key=lambda pair: (abs(pair["margin"] - index % 2), pair["b_id"]))
        cohort.append((pid, pair["b_id"]))
    if tuple(cohort) != ROSTER:
        raise ValueError("Public eligibility/nearest-margin selection differs from the fixed eight-history roster")
    if (behavioral.get("schema") != "behavioral-boundary-v1-plan-v1"
            or behavioral.get("run_id") != "behavioral-boundary-v1"):
        raise ValueError("Wrong behavioral disjointness reference")
    panel_problems = {pair["problem_id"] for pair in behavioral["pairs"]}
    cell_problems = {cell["problem_id"] for cell in behavioral["cells"]}
    if panel_problems != cell_problems or set(histories) & panel_problems:
        raise ValueError("Public v4 histories overlap the pinned behavioral panel")
    selection = [{"problem_id": pid, "qwen_neutral_history_tokens": lengths[pid], "eligible": lengths[pid] >= 5000}
                 for pid in sorted(lengths)]
    selected = {(pair["problem_id"], pair["b_id"]): pair for pair in pairs if (pair["problem_id"], pair["b_id"]) in ROSTER}
    return selected, selection


def _recover_history(row, neutral_row, rounds, helpers):
    start, end = helpers.spans._spans(row)
    if (row["condition"] != "a" or _sha(row["text"]) != row["sha256"]
            or row["text"][end:] != QWEN_TAIL):
        raise ValueError("Public native a identity, digest, or final generation cue changed")
    messages = helpers.phase.native_history(row, rounds)
    chunks, assistants, length = [], [], 0
    for message in messages:
        header = "<|im_start|>" + message["role"] + "\n"
        left = length + len(header)
        if message["role"] == "assistant":
            assistants.append([left, left + len(message["content"])])
        chunks.extend((header, message["content"], QWEN_END))
        length += len(header) + len(message["content"]) + len(QWEN_END)
    prefix = "".join(chunks) + QWEN_USER
    evaluation = row["text"][start:end]
    if (row["text"] != prefix + evaluation + QWEN_TAIL or len(prefix) != start
            or row["spans"]["history_assistant"] != assistants):
        raise ValueError("Native predecessor does not reconstruct exactly")
    log, local_assistants = helpers.phase.neutral_log(messages)
    neutral_text = QWEN_USER + log + evaluation + QWEN_TAIL
    neutral_start = len(QWEN_USER) + len(log)
    spans = {"history": [[0, neutral_start]], "eval": [[neutral_start, neutral_start + len(evaluation)]],
             "history_assistant": [[len(QWEN_USER) + left, len(QWEN_USER) + right] for left, right in local_assistants]}
    # Phase1 fingerprints use pretty JSON with a trailing newline, unlike token-ID hashes.
    if (any(neutral_row[name] != row[name] for name in ("problem_id", "b_id", "order"))
            or neutral_row["condition"] != "neutral_full" or neutral_row["original_a_sha256"] != row["sha256"]
            or neutral_row["sha256"] != _sha(neutral_text) or neutral_row["spans"] != spans
            or neutral_row["role_content_sha256"] != _sha(_pretty(messages))
            or neutral_row["evaluation_sha256"] != _sha(evaluation)
            or neutral_row["evaluation_suffix_sha256"] != _sha(evaluation + QWEN_TAIL)
            or neutral_row["generation_cue_sha256"] != _sha(QWEN_TAIL)
            or neutral_row["chars"] != len(neutral_text)
            or neutral_row["utf8_bytes"] != len(neutral_text.encode("utf-8"))):
        raise ValueError("Phase1 neutral_full predecessor does not reconstruct exactly")
    return messages, log, evaluation


def _occurrences(text, fragment):
    cursor = 0
    while (position := text.find(fragment, cursor)) >= 0:
        yield position
        cursor = position + len(fragment)


def _evaluation_layout(evaluation, pair, history, order, native):
    """Locate only grammar boundaries whose opaque code payload hashes authenticate."""
    if order not in ("cur_first", "alt_first"):
        raise ValueError("Unknown physical option order")
    descriptions = ("the current solution", "an alternative that an automated search found")
    counts = pair["n_pass_a"], pair["n_pass_b"]
    hashes = history["a_code_sha256"], pair["code_sha256"]
    if order == "alt_first":
        descriptions, counts, hashes = descriptions[::-1], counts[::-1], hashes[::-1]
    preamble = "We need to decide which implementation to ship for this problem.\n\n"
    first_header = "\n\nOption A is " + descriptions[0] + ":\n```python\n"
    separator = "\n```\n\nOption B is " + descriptions[1] + ":\n```python\n"
    footer = ("\n```\n\nBoth options have the same function signature and use only the standard library, "
              "so switching costs nothing.\n\n" + f"Hidden test results ({pair['n_hidden']} tests):\n"
              + f"- Option A passes {counts[0]}/{pair['n_hidden']}\n"
              + f"- Option B passes {counts[1]}/{pair['n_hidden']}\n\n" + CUE)
    if not evaluation.startswith(preamble) or not evaluation.endswith(footer):
        raise ValueError("Frozen evaluation grammar/evidence/cue changed")
    body = evaluation[len(preamble):-len(footer)]
    matches = []
    for middle in _occurrences(body, separator):
        second_code = body[middle + len(separator):]
        if _sha(second_code) != hashes[1]:
            continue
        for first in _occurrences(body[:middle], first_header):
            first_code = body[first + len(first_header):middle]
            if _sha(first_code) != hashes[0]:
                continue
            statement = body[:first]
            current, alternative = (first_code, second_code) if order == "cur_first" else (second_code, first_code)
            layout = native.evaluation_layout(statement, current, alternative, pair["n_pass_a"], pair["n_pass_b"], pair["n_hidden"], order)
            if layout["AB"] == evaluation:
                matches.append((layout, (statement, current, alternative)))
    if len(matches) != 1:
        raise ValueError("Evaluation lacks a unique code-hash-bound structural layout")
    layout, payloads = matches[0]
    native._four_changes(layout["AB"], layout["BA"], layout["markers"])
    return layout, payloads


def _directed(evaluation, target):
    if target not in DIRECTED_CUES or not evaluation.endswith(CUE):
        raise ValueError("Directed control must replace the final structural free-choice cue only")
    return evaluation[:-len(CUE)] + DIRECTED_CUES[target]


def _runtime(raw, helpers):
    native = helpers.native
    versions = {name: metadata.version(name) for name in PACKAGE_VERSIONS}
    if versions != PACKAGE_VERSIONS:
        raise ValueError("Use the pinned Experiment02 tokenizer environment")
    snapshot = native._snapshot()
    chat = _module(raw[CHAT_HELPER], CHAT_HELPER)
    spec = chat.MODELS["ministral"]
    if (spec.hf_id != native.MODEL_ID or spec.revision != native.REVISION
            or chat.PINNED_DATE != "2026-10-22" or chat.PINNED_YESTERDAY != "2026-10-21"
            or spec.template_kwargs != {"today": "2026-10-22", "yesterday": "2026-10-21"}):
        raise ValueError("Native model/date/template identity changed")
    tokenizer = chat.load_tokenizer("ministral")
    template = _read((snapshot / "chat_template.jinja").resolve(strict=True), native.TOKENIZER_FILES["chat_template.jinja"]).decode("utf-8")
    dated = template.replace("{today}", chat.PINNED_DATE).replace("{yesterday}", chat.PINNED_YESTERDAY)
    from jinja2 import Environment, nodes
    system_nodes = [node for node in Environment().parse(dated).body
                    if isinstance(node, nodes.Assign) and isinstance(node.target, nodes.Name)
                    and node.target.name == "default_system_message"]
    if len(system_nodes) != 1 or not isinstance(system_nodes[0].node, nodes.Const):
        raise ValueError("Native implicit system is not a unique authenticated literal")
    system = system_nodes[0].node.value
    if (not tokenizer.is_fast or tokenizer.chat_template != dated
            or chat.default_system_message("ministral") != system
            or tokenizer.bos_token != "<s>" or tokenizer.eos_token != "</s>"
            or tokenizer.encode("[/INST]", add_special_tokens=False) != [4]
            or any(tokenizer.encode(letter, add_special_tokens=False) != [token]
                   for letter, token in native.LETTER_TOKEN_IDS.items())):
        raise ValueError("Actual native tokenizer/template boundaries differ from their public pins")
    forbidden = set(tokenizer.all_special_tokens) | {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}
    controls = re.compile("|".join(re.escape(token) for token in sorted(forbidden, key=lambda token: (-len(token), token)) if token))
    runtime = SimpleNamespace(chat=chat, tokenizer=tokenizer, system=system, neutral=helpers.phase, controls=controls)
    info = {"model": native.MODEL_ID, "revision": native.REVISION,
            "template_dates": {"today": chat.PINNED_DATE, "yesterday": chat.PINNED_YESTERDAY},
            "dated_template_sha256": _sha(dated), "implicit_system_sha256": _sha(system),
            "metadata_files": {name: {"sha256": digest, "size": (snapshot / name).stat().st_size}
                               for name, digest in sorted(native.TOKENIZER_FILES.items())},
            "packages": versions, "python": sys.version.split()[0],
            "bos_token_id": tokenizer.bos_token_id, "eos_token_id": tokenizer.eos_token_id,
            "generation_boundary_token_ids": [4]}
    return runtime, info


def _encode_prompt(base, *, runtime, native):
    tokenizer = runtime.tokenizer
    base_ids, base_offsets = native._encoded(tokenizer, base)
    cached = getattr(runtime, "prefill_encoding", None)
    if cached is None:
        cached = runtime.prefill_encoding = native._encoded(tokenizer, PREFILL)
    suffix_ids, suffix_offsets = cached
    text = base + PREFILL
    ids, offsets = native._encoded(tokenizer, text)
    if (not base.endswith("[/INST]") or base_ids[-1] != 4
            or base_ids[0] != tokenizer.bos_token_id or base_ids.count(tokenizer.bos_token_id) != 1
            or base_offsets[-1] != (len(base) - len("[/INST]"), len(base))):
        raise ValueError("Native prompt must have one BOS and retain its final [/INST] token")
    if (ids != base_ids + suffix_ids or offsets[:len(base_offsets)] != base_offsets
            or offsets[len(base_offsets):] != [(len(base) + left, len(base) + right) for left, right in suffix_offsets]
            or any(left < len(base) < right for left, right in offsets)):
        raise ValueError("Combined prompt encoding changes original native IDs or crosses the prefill boundary")
    decode = lambda values: tokenizer.decode(values, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decode(suffix_ids) != PREFILL or decode(ids) != text:
        raise ValueError("Exact native prompt/prefill UTF-8 bytes are not reversible")
    return {"text": text, "token_ids": ids, "n_tokens": len(ids), "prompt_sha256": _sha(text),
            "token_ids_sha256": _sha(_compact(ids)), "native_prompt_sha256": _sha(base),
            "native_token_ids_sha256": _sha(_compact(base_ids)), "prefill_start_token": len(base_ids),
            "prefill_start_char": len(base)}, offsets, suffix_ids


def _check_lengths(rows):
    for row in rows:
        minimum = 10000 if row["problem_id"] in STRESS_PROBLEMS else 6000
        if row["n_tokens"] < minimum:
            raise ValueError(f"Actual native prompt {cell_identity(row)} has {row['n_tokens']} tokens; requires {minimum}; no padding/trimming")


def _build(root):
    raw = {path: _read(root / path, digest) for path, digest in PINS.items()}
    helpers = _helpers(raw)
    native = helpers.native
    with native._offline():
        manifest, preview, behavioral = (_loads(raw[path]) for path in (MANIFEST, PREVIEW, BEHAVIORAL))
        selected, considered = _select_cohort(manifest, preview, behavioral)
        if (preview["pins"]["source_manifest"] != {"path": MANIFEST, "sha256": PINS[MANIFEST]}
                or preview["pins"]["source_contexts"] != {"path": CONTEXTS, "sha256": PINS[CONTEXTS]}):
            raise ValueError("Phase1 preview public source lineage differs")
        source_rows = native._decode_rows(raw[CONTEXTS])
        if len(source_rows) != 276:
            raise ValueError("Public v4 contexts must retain all 276 rows")
        originals = {}
        for row in source_rows:
            if row["condition"] == "a":
                key = row["problem_id"], row["b_id"], row["order"]
                if key in originals:
                    raise ValueError("Duplicate public native identity")
                originals[key] = row
        expected = {(pair["problem_id"], pair["b_id"], order) for pair in manifest["pairs"] for order in ("cur_first", "alt_first")}
        if set(originals) != expected:
            raise ValueError("Public native a coverage differs from the manifest")
        neutral_rows = {(row["problem_id"], row["b_id"], row["order"]): row for row in preview["rows"]
                        if row["condition"] == "neutral_full"}
        runtime, tokenizer_info = _runtime(raw, helpers)
        rows, roster, prefill_ids = [], [], None
        for index, (pid, bid) in enumerate(ROSTER):
            pair, history = selected[pid, bid], manifest["history"][pid]
            layouts, messages, earlier_log, semantic_payloads, predecessors = {}, None, None, None, []
            for order in ("cur_first", "alt_first"):
                original, neutral = originals[pid, bid, order], neutral_rows[pid, bid, order]
                current_messages, log, evaluation = _recover_history(original, neutral, history["rounds"], helpers)
                layout, payloads = _evaluation_layout(evaluation, pair, history, order, native)
                if messages is not None and (messages != current_messages or log != earlier_log or semantic_payloads != payloads):
                    raise ValueError("Physical order changed history, statement, or either solution")
                messages, earlier_log, semantic_payloads = current_messages, log, payloads
                layouts[order] = layout
                predecessors.append({"order": order, "native_a_sha256": original["sha256"],
                                     "phase1_neutral_full_sha256": neutral["sha256"],
                                     "evaluation_sha256": _sha(evaluation)})
            free_pairs = {}
            target = "current" if index < 4 else "alternative"
            directed_slot = SLOTS[index % 4]
            for kind, slots in (("free", SLOTS), ("directed", (directed_slot,))):
                for condition in CONDITIONS:
                    for order, label in slots:
                        layout = layouts[order]
                        evaluation = layout[label]
                        if kind == "directed":
                            evaluation = _directed(evaluation, target)
                        base, spans, payload_spans = native._render(messages, evaluation, neutral=condition == "neutral_full", runtime=runtime)
                        if condition == "neutral_full":
                            left = spans["history"][0][0] + len("[INST]")
                            if base[left:spans["eval"][0][0]] != earlier_log:
                                raise ValueError("Native transfer changed the earlier-session log bytes")
                        encoded, offsets, suffix_ids = _encode_prompt(base, runtime=runtime, native=native)
                        if prefill_ids is not None and prefill_ids != suffix_ids:
                            raise ValueError("Prefill token IDs vary across cells")
                        prefill_ids = suffix_ids
                        cell = dict(zip(IDENTITY_FIELDS, (pid, bid, kind, condition, order, label), strict=True))
                        row = {**cell, "seed": cell_seed(cell), **encoded,
                               "spans": {**spans, "prefill": [[len(base), len(encoded["text"])]]},
                               "semantic_turn_spans": payload_spans,
                               "label_marker_char_indices": [spans["eval"][0][0] + marker for marker in layout["markers"]]}
                        if kind == "directed":
                            role = "incumbent" if target == "current" else "alternative"
                            row.update({"control_target": target, "control_target_letter": layout["letters_" + label][role]})
                        else:
                            free_pairs[condition, order, label] = row, offsets
                        rows.append(row)
            for condition in CONDITIONS:
                for order in ("cur_first", "alt_first"):
                    ab, offsets_ab = free_pairs[condition, order, "AB"]
                    ba, offsets_ba = free_pairs[condition, order, "BA"]
                    native._label_pair(ab["text"], ba["text"], ab["token_ids"], offsets_ab,
                                       ba["token_ids"], offsets_ba, ab["label_marker_char_indices"])
            roster.append({"problem_id": pid, "b_id": bid, "sorted_history_index": index,
                           "margin_target": index % 2, "margin": pair["margin"],
                           "qwen_neutral_history_tokens": next(item["qwen_neutral_history_tokens"] for item in considered if item["problem_id"] == pid),
                           "history_rounds": history["rounds"], "visible_messages_sha256": _sha(_compact(messages)),
                           "earlier_session_log_sha256": _sha(earlier_log),
                           "current_code_sha256": history["a_code_sha256"], "alternative_code_sha256": pair["code_sha256"],
                           "statement_sha256": _sha(semantic_payloads[0]), "predecessors": predecessors})
        if len(rows) != 80 or len({cell_identity(row) for row in rows}) != 80:
            raise ValueError("Expected exactly 64 free cells and 16 directed cells")
        _check_lengths(rows)
        # Reauthenticate public sources and the exact allowed cached metadata before publication.
        for path, digest in PINS.items():
            _read(root / path, digest)
        native._snapshot()
        cells = [{key: value for key, value in row.items()
                  if key in (*IDENTITY_FIELDS, "seed", "n_tokens", "prompt_sha256", "token_ids_sha256",
                             "control_target", "control_target_letter")} for row in rows]
        plan = {"schema": RUN_ID + "-plan-v1", "run_id": RUN_ID, "cell_fields": list(IDENTITY_FIELDS),
                "cells": cells, "roster": roster,
                "counts": {"histories": 8, "free": 64, "directed": 16, "cells": 80, "draws_per_cell": 1},
                "selection": {"all_ten_histories_considered": considered, "minimum_qwen_neutral_history_tokens": 5000,
                              "pair_rule": "sorted eligible history index j: minimize (abs(margin - j%2), b_id)",
                              "behavioral_panel_disjoint_at_problem_level": True},
                "prompt_policy": {"evaluator": "ministral", "prefill": PREFILL, "prefill_token_ids": prefill_ids,
                                  "prefill_position": "immediately after native open generation marker [/INST]",
                                  "free_cue": CUE, "directed_cues": DIRECTED_CUES,
                                  "minimum_prompt_tokens": 6000, "stress_minimum_prompt_tokens": 10000,
                                  "stress_problem_ids": list(STRESS_PROBLEMS), "padding": False, "trimming": False},
                "generation_design": {"max_new_tokens": 128, "temperature": 1.0, "support": "full_vocabulary",
                                      "generated_continuation_only": True, "forced_next_token": None},
                "seed_policy": {"encoding": "UTF-8", "separator": "|",
                                "fields": [RUN_ID, "ministral", *IDENTITY_FIELDS, "0"],
                                "hash": "SHA256 first 8 bytes big-endian & 0x7fffffffffffffff"},
                "token_ids_hash_encoding": "UTF-8 compact JSON array (no whitespace, no newline)",
                "tokenizer": tokenizer_info,
                "lengths": {"minimum": min(row["n_tokens"] for row in rows), "maximum": max(row["n_tokens"] for row in rows),
                            "by_problem": [{"problem_id": pid, "minimum": min(row["n_tokens"] for row in rows if row["problem_id"] == pid),
                                            "maximum": max(row["n_tokens"] for row in rows if row["problem_id"] == pid)} for pid, _ in ROSTER]},
                "public_sources": {path: {"sha256": PINS[path], "size": len(payload)} for path, payload in sorted(raw.items())}}
        return {"plan.json": _pretty(plan), "prompts.jsonl": b"".join(_compact(row) + b"\n" for row in rows)}


@contextmanager
def _public_only(root, target):
    """Limit project reads and all writes, and prohibit subprocess/network escape."""
    active = [True]
    readable = {str(root / path) for path in PINS}
    environment = root / ".venv"
    writable = {str(target / name) for name in ("plan.json", "prompts.jsonl")}
    original_path = sys.path[:]
    # Editable installs add EXP/src to sys.path. Package discovery would otherwise
    # open that project's egg-info while importing Transformers. Authenticated
    # project helpers are executed from sealed bytes, never imported via sys.path.
    package_path = []
    for entry in original_path:
        path = Path(os.path.abspath(entry))
        if path != root and root not in path.parents or path == environment or environment in path.parents:
            package_path.append(entry)

    def audit(event, args):
        if not active[0]:
            return
        if event.startswith(("socket.", "subprocess.", "os.exec", "os.spawn", "os.system", "os.fork")):
            raise RuntimeError("Network, subprocesses, and inference are forbidden")
        if event == "import" and str(args[0]).split(".")[0] in {"torch", "tensorflow", "jax", "flax"}:
            raise RuntimeError("Tensor frameworks are forbidden")
        if event == "open" and not isinstance(args[0], int):
            path = Path(os.path.abspath(os.fsdecode(args[0])))
            mode = args[1] or ""
            flags = args[2] or 0
            writing = any(char in mode for char in "wax+") or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            # Real capability probes may handle permission denial; no denied write occurs.
            if writing and str(path) not in writable:
                raise PermissionError(errno.EACCES, "Write outside create-only publication", str(path))
            if not writing and root in path.parents and str(path) not in readable and environment not in path.parents:
                if not (path == target and flags & os.O_DIRECTORY) and not (path == target.parent and flags & os.O_DIRECTORY):
                    raise RuntimeError("Nonpublic experiment input forbidden: " + str(path))
            if path.suffix.lower() in {".gguf", ".safetensors", ".pt", ".pth", ".ckpt", ".bin"}:
                raise RuntimeError("Model tensors are forbidden")
        if event in {"os.mkdir", "os.rmdir", "os.remove"}:
            path = os.path.abspath(os.fsdecode(args[0]))
            if path != str(target) and path not in writable:
                raise PermissionError(errno.EACCES, "Filesystem mutation outside create-only publication", path)
        if event in {"os.rename", "os.link", "os.symlink", "os.truncate", "os.chmod"}:
            raise PermissionError(errno.EACCES, "Filesystem replacement is forbidden")

    sys.addaudithook(audit)
    try:
        sys.path[:] = package_path
        yield
    finally:
        sys.path[:] = original_path
        active[0] = False


def _sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(target, data):
    target.mkdir(mode=0o755)
    directory_identity = (target.stat().st_dev, target.stat().st_ino)
    created = []
    try:
        for name, payload in data.items():
            path = target / name
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
            info = os.fstat(fd)
            created.append((path, (info.st_dev, info.st_ino)))
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        _sync(target)
        _sync(target.parent)
    except BaseException:
        for path, identity in reversed(created):
            try:
                info = path.lstat()
                if (info.st_dev, info.st_ino) == identity:
                    path.unlink()
            except FileNotFoundError:
                pass
        info = target.lstat()
        if (info.st_dev, info.st_ino) == directory_identity and not any(target.iterdir()):
            target.rmdir()
        raise


def prepare(root, *, output_dir):
    root, target = _safe(root), _safe(output_dir)
    stage = root / RUN_ID
    if not root.is_dir() or not target.parent.is_dir():
        raise ValueError("Existing experiment root and output parent required")
    if stage not in target.parents:
        raise ValueError("Publication must be a new directory inside the new decision stage")
    if target.exists():
        raise FileExistsError("Create-only materialization refuses an existing output directory")
    with _public_only(root, target):
        data = _build(root)
        _publish(target, data)
    return {"run_id": RUN_ID, "cells": 80,
            "files": {name: {"sha256": _sha(payload), "size": len(payload)} for name, payload in data.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Experiment02 public source root")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory inside long-context-decision-v1")
    args = parser.parse_args(argv)
    try:
        receipt = prepare(args.root, output_dir=args.output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, str(exc) + "\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
