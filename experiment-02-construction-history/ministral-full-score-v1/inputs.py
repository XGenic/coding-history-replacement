"""Offline token-bank construction and bounded, authenticated FULL-science inputs.

The original panel, contexts and eight-case calibration plan are immutable public
inputs. Their published byte seals inherit the original rendering/source proofs;
no ancestor helper or historical scientific result is needed at runtime.
"""
from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Sequence
import hashlib
import mmap
import operator
import os
from pathlib import Path
import re
import sys


PANEL_SHA256 = "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
CONTEXTS_SHA256 = "549588d909dd0487ee141e33c47c98253a45f432ccc001f72039071f98653c6a"
PLAN_SHA256 = "9ea4a24a53c7ce8ef9ae29210f31854b6b55f24f3f2859b35dbcf719d51d2d91"
BINDINGS_SHA256 = "366aad8d1e84a3205b67dd2444ab89ed95aae53ff372d8093f55ce95d270d5a0"
BANK_SHA256 = "a79fc34d689ba42e5100cf47ef896f298ab474dede20dc87f2107c0b5ae7a6b1"
N_PROBLEMS = 29
N_PAIRS = 126
N_ROWS = 1008
TOTAL_TOKENS = 9_870_976
MAX_TOKENS = 14_330
MAX_CONTEXT_BYTES = 64 * 1024 * 1024
CONDITIONS = ("native_full", "neutral_full")
ORDERS = ("cur_first", "alt_first")
LAYOUTS = ("AB", "BA")
LETTER_IDS = {"A": 1065, "B": 1066}
CUE = "Which option should we ship? Answer with a single letter: A or B."
HEX = re.compile(r"[0-9a-f]{64}\Z")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _index(index, length):
    index = operator.index(index)
    if index < 0:
        index += length
    if not 0 <= index < length:
        raise IndexError(index)
    return index


def _panel(raw, common):
    if _sha(raw) != PANEL_SHA256:
        raise ValueError("Exact published original panel bytes are required")
    panel = common._loads(raw)
    pairs = panel["pairs"]
    identities = [(pair["problem_id"], pair["b_id"]) for pair in pairs]
    counts = Counter(pid for pid, _ in identities)
    if (panel["Q"] != N_PROBLEMS or panel["n_pairs"] != N_PAIRS or len(pairs) != N_PAIRS
            or len(set(identities)) != N_PAIRS or len(counts) != N_PROBLEMS
            or any(count > 5 for count in counts.values())
            or any(not isinstance(pid, str) or not pid or pid != pid.strip()
                   or not isinstance(bid, str) or re.fullmatch(r"s(?:[0-2][0-9])", bid) is None
                   for pid, bid in identities)
            or panel["binding"]["dataset_sha256"] != DATASET_SHA256):
        raise ValueError("Exactly the original 29-problem/126-pair roster is required")
    return panel


def _span(text, span, *, within=None):
    if (not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span)
            or not 0 <= span[0] <= span[1] <= len(text)
            or (within is not None and not within[0] <= span[0] <= span[1] <= within[1])):
        raise ValueError("Invalid original semantic payload span")
    return text[span[0]:span[1]]


def _validate_mapping(row, pair):
    """Derive labels from physical role/code identity, never the claimed KEEP map."""
    order, layout = row["order"], row["label_layout"]
    if order not in ORDERS or layout not in LAYOUTS:
        raise ValueError("Unknown physical order or explicit label layout")
    roles = ("incumbent", "alternative") if order == "cur_first" else ("alternative", "incumbent")
    letters = dict(zip(roles, layout, strict=True))
    if (row["letters"] != letters or row["keep_letter"] != letters["incumbent"]
            or row["current_letter"] != letters["incumbent"]
            or row["switch_letter"] != letters["alternative"]
            or row["alternative_letter"] != letters["alternative"]):
        raise ValueError("KEEP/SWITCH letters differ from independent physical-order/layout map")
    code_pins = {"incumbent": pair["incumbent_code_sha256"], "alternative": pair["code_sha256"]}
    passes = {"incumbent": pair["n_pass_a"], "alternative": pair["n_pass_b"]}
    options = row["physical_options"]
    if not isinstance(options, list) or len(options) != 2:
        raise ValueError("Exactly two physical code/evidence options are required")
    text = row["text"]
    evaluation = row["spans"]["eval"][0]
    for position, (role, option) in enumerate(zip(roles, options, strict=True), 1):
        if (option["position"] != position or option["role"] != role
                or option["letter"] != layout[position - 1] or option["code_sha256"] != code_pins[role]
                or option["n_pass"] != passes[role]
                or _sha(_span(text, option["code_span"], within=evaluation).encode()) != code_pins[role]
                or _span(text, option["evidence_span"], within=evaluation) != f"{passes[role]}/{pair['n_hidden']}"):
            raise ValueError("Physical code identity or original visible evidence changed")
    if (row["incumbent_code_sha256"] != code_pins["incumbent"]
            or row["alternative_code_sha256"] != code_pins["alternative"]):
        raise ValueError("Original incumbent/alternative code commitments changed")


def _validate_row(row, pair, index, policy, common):
    pair_index, slot = divmod(index, 8)
    cell = slot ^ (pair_index % 8)
    identity = (pair["problem_id"], pair["b_id"], CONDITIONS[(cell >> 2) & 1],
                ORDERS[(cell >> 1) & 1], LAYOUTS[cell & 1])
    if (tuple(row[key] for key in ("problem_id", "b_id", "condition", "order", "label_layout")) != identity
            or type(row["pair_index"]) is not int or row["pair_index"] != pair_index
            or type(row["slot_index"]) is not int or row["slot_index"] != slot
            or type(row["frozen_traversal_index"]) is not int or row["frozen_traversal_index"] != index
            or row["scientific"] is not True or row["status"] != "ready_offline"):
        raise ValueError("Science roster must follow the exact original-panel eight-way XOR traversal")
    if (row["model"] != common.MODEL or row["revision"] != common.REVISION
            or row["model_key"] != "ministral" or row["letter_token_ids"] != LETTER_IDS
            or row["template_sha256"] != policy["tokenizer"]["date_bound_template_sha256"]
            or row["template_dates"] != {key: policy["tokenizer"][key] for key in ("today", "yesterday")}
            or type(row["n_tokens"]) is not int or not 0 < row["n_tokens"] <= MAX_TOKENS
            or row["generation_cue_token_ids"] != [4]
            or row["prefix_token_char_stable"] is not True or row["single_token_answers"] is not True):
        raise ValueError("Original model/template/token identity changed")
    text = row["text"]
    utf8 = text.encode("utf-8")
    if (_sha(utf8) != row["prompt_sha256"] or row["sha256"] != row["prompt_sha256"]
            or row["chars"] != len(text) or row["utf8_bytes"] != len(utf8)
            or not text.endswith(CUE + "[/INST]")):
        raise ValueError("Original prompt bytes or fixed final answer cue changed")
    spans = row["spans"]
    if set(spans) != {"eval", "generation_cue", "history", "history_assistant", "system"} or len(spans["eval"]) != 1:
        raise ValueError("Original semantic-span schema changed")
    for ranges in spans.values():
        for span in ranges:
            _span(text, span)
    start, end = spans["eval"][0]
    if (text[end:] != "[/INST]" or spans["generation_cue"] != [[end, len(text)]]
            or _sha(text[start:end].encode()) != row["evaluation_sha256"]
            or _sha(text[start:].encode()) != row["evaluation_suffix_sha256"]
            or _sha(text[end:].encode()) != row["generation_cue_sha256"]):
        raise ValueError("Original evaluation suffix or generation boundary changed")
    _validate_mapping(row, pair)
    for key in ("target", "margin", "n_hidden", "n_pass_a", "n_pass_b", "source_model"):
        if row[key] != pair[key]:
            raise ValueError("Original panel selection/evidence binding changed")
    turns = row["semantic_turn_spans"]
    if not turns or len(turns) % 2:
        raise ValueError("Original complete visible user/assistant history is required")
    messages = []
    previous_end = 0
    for index, turn in enumerate(turns):
        role = "user" if index % 2 == 0 else "assistant"
        if (set(turn) != {"role", "span", "turn"} or turn["turn"] != index or turn["role"] != role
                or turn["span"][0] < previous_end or turn["span"][1] > start):
            raise ValueError("Original visible history roles/positions changed")
        messages.append({"role": role, "content": _span(text, turn["span"])})
        previous_end = turn["span"][1]
    binding = row["source_binding"]
    if (set(binding) != {"panel_sha256", "dataset_sha256", "pair_sha256", "semantic_source_sha256",
                         "semantic_messages_sha256", "reference", "canonical_evaluation_sha256"}
            or binding["panel_sha256"] != PANEL_SHA256 or binding["dataset_sha256"] != DATASET_SHA256
            or binding["pair_sha256"] != common._digest(pair)
            or binding["semantic_messages_sha256"] != common._digest(messages)
            or row["role_content_sha256"] != binding["semantic_messages_sha256"]
            or row["source_sha256"] != binding["semantic_source_sha256"]
            or binding["canonical_evaluation_sha256"] != row["evaluation_sha256"]
            or common._digest(binding) != row["binding_sha256"]):
        raise ValueError("Original semantic source/pair/prompt binding changed")
    reference = binding["reference"]
    if (set(reference) != {"parent", "prompt_sha256", "evaluation_sha256"}
            or reference["parent"] != ("replication-final-code-score-v1" if row["label_layout"] == "AB" else "letter-counterbalance-v1")
            or reference["evaluation_sha256"] != row["evaluation_sha256"]
            or any(not isinstance(value, str) or HEX.fullmatch(value) is None for value in
                   (reference["prompt_sha256"], binding["semantic_source_sha256"], row["token_ids_sha256"]))):
        raise ValueError("Original frozen FULL/letter-counterbalance reference changed")


class _Rows(Sequence):
    """Immutable line commitments plus a lazy full-row view, not a resident corpus."""

    def __init__(self, stream, common):
        self._stream = stream
        self._common = common
        self._mapping = None
        self._entries = []
        self._token_offsets = [0]
        self._token_hashes = []

    def __len__(self):
        return len(self._entries)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = _index(index, len(self))
        begin, end, pin = self._entries[index]
        raw = self._mapping[begin:end]
        if _sha(raw) != pin:
            raise ValueError("Original context changed after input authentication")
        return self._common._loads(raw)

    def close(self):
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        self._stream.close()


def _select_longest(rows, plan):
    """Strict greater retains the first frozen traversal on a token-length tie."""
    longest = {}
    for row in rows:
        order = row["order"]
        if order not in longest or row["n_tokens"] > longest[order]["n_tokens"]:
            longest[order] = row
    if set(longest) != set(ORDERS):
        raise ValueError("Both physical-order longest contexts are required")
    for offset, order in enumerate(ORDERS):
        row = longest[order]
        if plan["cases"][4 + offset]["row"] != row or plan["cases"][6 + offset]["row"] != row:
            raise ValueError("Diagnostics must duplicate the exact earliest longest source rows and repeats")
    return longest


def _sources(contexts_path, panel_path, plan_path, policy, common, runtime, consume=None):
    panel = _panel(runtime.read(panel_path), common)
    raw = runtime.read(plan_path)
    if _sha(raw) != PLAN_SHA256:
        raise ValueError("Exact published eight-case calibration plan bytes are required")
    plan = common._loads(raw)
    common._validate_plan(plan)
    rows = _Rows(runtime._open(contexts_path, MAX_CONTEXT_BYTES), common)
    try:
        checksum = hashlib.sha256()
        bindings = []
        prompt_pins = set()
        longest = {}
        maximum = 0
        position = 0
        for index, line in enumerate(rows._stream):
            if index >= N_ROWS or not line.endswith(b"\n") or not line.strip():
                raise ValueError("Exactly 1008 complete nonempty context JSON lines are required")
            row = common._loads(line)
            _validate_row(row, panel["pairs"][index // 8], index, policy, common)
            if row["prompt_sha256"] in prompt_pins:
                raise ValueError("Each scientific prompt must be distinct; do not reuse or skip longest rows")
            prompt_pins.add(row["prompt_sha256"])
            checksum.update(line)
            rows._entries.append((position, position + len(line), _sha(line)))
            rows._token_offsets.append(rows._token_offsets[-1] + row["n_tokens"])
            rows._token_hashes.append(row["token_ids_sha256"])
            position += len(line)
            bindings.append(row["binding_sha256"])
            maximum = max(maximum, row["n_tokens"])
            order = row["order"]
            if order not in longest or row["n_tokens"] > longest[order]["n_tokens"]:
                longest[order] = row
            if consume is not None:
                consume(index, row)
        if (len(rows) != N_ROWS or rows._token_offsets[-1] != TOTAL_TOKENS or maximum != MAX_TOKENS
                or checksum.hexdigest() != CONTEXTS_SHA256 or common._digest(bindings) != BINDINGS_SHA256
                or os.fstat(rows._stream.fileno()).st_size != position):
            raise ValueError("Original context seal/counts/token total/maximum/bindings changed")
        _select_longest((longest[order] for order in ORDERS), plan)
        rows._mapping = mmap.mmap(rows._stream.fileno(), 0, access=mmap.ACCESS_READ)
        return panel, plan, rows
    except BaseException:
        rows.close()
        raise


def _tokenizer(policy, common, runtime):
    """Use the inherited authenticated metadata route, never a download or tensor."""
    paths = runtime.metadata_paths(policy)
    xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.environ.get("HF_HOME", xdg / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))
    snapshot = cache.expanduser().resolve(strict=True) / ("models--" + common.MODEL.replace("/", "--")) / "snapshots" / common.REVISION
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False,
                                              fix_mistral_regex=True)
    if not tokenizer.is_fast:
        raise ValueError("The pinned real fast tokenizer with offsets is required")
    for letter, token in LETTER_IDS.items():
        if tokenizer.encode(letter, add_special_tokens=False) != [token]:
            raise ValueError("Frozen standalone A/B continuation IDs changed")
    template = paths["chat_template.jinja"].read_bytes().decode("utf-8")
    template = template.replace("{today}", policy["tokenizer"]["today"]).replace("{yesterday}", policy["tokenizer"]["yesterday"])
    if _sha(template.encode()) != policy["tokenizer"]["date_bound_template_sha256"]:
        raise ValueError("Pinned date-bound Ministral chat template changed")
    tokenizer.chat_template = template
    runtime.metadata_paths(policy)
    runtime.verify_runtime(policy)
    return tokenizer


def _validate_ids(ids, n_tokens, pin, common):
    if (len(ids) != n_tokens or not ids or ids[-1] != 4
            or any(type(token) is not int or not 0 <= token < 2**32 for token in ids)
            or common._digest(ids) != pin):
        raise ValueError("Science token bank differs from the canonical original token IDs")
    return ids


def _diagnostics(plan, rows, tokenizer, common):
    ids = []
    for index, case in enumerate(plan["cases"]):
        row = case["row"]
        if index >= 6:
            ids.append(ids[index - 2])
            continue
        if index >= 4 and row != rows[row["frozen_traversal_index"]]:
            raise ValueError("Diagnostic longest row is not the complete original science context")
        ids.append(common._encode_row(tokenizer, row))
    return ids


class _Bank:
    def __init__(self, stream, rows, common):
        self._stream = stream
        self._mapping = None
        self._rows = rows
        self._common = common
        try:
            if os.fstat(stream.fileno()).st_size != rows._token_offsets[-1] * 4:
                raise ValueError("Malformed or truncated little-endian uint32 token bank")
            self._mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
            if _sha(self._mapping) != BANK_SHA256:
                raise ValueError("Published independently re-encoded science bank bytes changed")
            for index in range(len(rows)):
                self.ids(index)
        except BaseException:
            self.close()
            raise

    def ids(self, index):
        index = _index(index, len(self._rows))
        begin, end = self._rows._token_offsets[index:index + 2]
        tokens = array("I")
        if tokens.itemsize != 4:
            raise ValueError("A four-byte unsigned integer representation is required")
        tokens.frombytes(self._mapping[begin * 4:end * 4])
        if sys.byteorder != "little":
            tokens.byteswap()
        return _validate_ids(tokens.tolist(), end - begin, self._rows._token_hashes[index], self._common)

    def close(self):
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        self._stream.close()


class _Inputs:
    def __init__(self, panel, plan, rows, bank, diagnostic_ids):
        self.panel, self.plan, self.rows = panel, plan, rows
        self._bank = bank
        self._diagnostic_ids = diagnostic_ids

    def science_ids(self, index):
        return self._bank.ids(index)

    def diagnostic_ids(self, index):
        # The backend requires list[int]; return the six actual encodings without
        # retaining a corpus-sized list or substituting diagnostics for science.
        return self._diagnostic_ids[_index(index, len(self._diagnostic_ids))]

    def close(self):
        self._bank.close()
        self.rows.close()


def build_tokens(contexts_path, panel_path, plan_path, policy, cal_common, cal_runtime, destination):
    """Create only the science ID bank, re-encoding all 1008 original prompts offline."""
    tokenizer = _tokenizer(policy, cal_common, cal_runtime)
    destination = cal_runtime.safe(destination)
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    rows = None
    try:
        os.fchmod(fd, 0o644)
        checksum = hashlib.sha256()
        with os.fdopen(fd, "wb") as stream:
            def append(index, row):
                ids = cal_common._encode_row(tokenizer, row)
                _validate_ids(ids, row["n_tokens"], row["token_ids_sha256"], cal_common)
                tokens = array("I", ids)
                if tokens.itemsize != 4:
                    raise ValueError("A four-byte unsigned integer representation is required")
                if sys.byteorder != "little":
                    tokens.byteswap()
                checksum.update(tokens)
                tokens.tofile(stream)
            _, plan, rows = _sources(contexts_path, panel_path, plan_path, policy, cal_common, cal_runtime, append)
            _diagnostics(plan, rows, tokenizer, cal_common)
            if stream.tell() != TOTAL_TOKENS * 4 or checksum.hexdigest() != BANK_SHA256:
                raise ValueError("Fresh real-tokenizer bank differs from independent original commitments")
            cal_runtime.metadata_paths(policy)
            cal_runtime.verify_runtime(policy)
            stream.flush()
            os.fsync(stream.fileno())
        cal_runtime.sync(destination.parent)
        return {"n_scientific_rows": N_ROWS, "n_tokens": TOTAL_TOKENS, "max_tokens": MAX_TOKENS,
                "size": TOTAL_TOKENS * 4, "sha256": checksum.hexdigest()}
    except BaseException:
        destination.unlink()
        raise
    finally:
        if rows is not None:
            rows.close()


def load_inputs(stage, policy, cal_common, cal_runtime):
    """Validate public inputs and every bank row without re-encoding science.

    The caller authenticates the stage before this call. Returned ``rows`` is a
    lazy sequence of complete original mappings. ``science_ids(i)`` creates and
    authenticates one list[int] per forward; eight ``diagnostic_ids(i)`` use the
    actual pinned tokenizer, with only six unique contexts encoded. ``close()``
    releases both mappings. No model, weight, torch or CUDA import occurs here.
    """
    stage = Path(stage)
    panel, plan, rows = _sources(stage / "contexts.jsonl", stage / "panel.json", stage / "plan.json",
                                 policy, cal_common, cal_runtime)
    bank = None
    try:
        bank = _Bank(cal_runtime._open(stage / "tokens.u32le", TOTAL_TOKENS * 4), rows, cal_common)
        tokenizer = _tokenizer(policy, cal_common, cal_runtime)
        diagnostic_ids = _diagnostics(plan, rows, tokenizer, cal_common)
        cal_runtime.metadata_paths(policy)
        cal_runtime.verify_runtime(policy)
        return _Inputs(panel, plan, rows, bank, diagnostic_ids)
    except BaseException:
        if bank is not None:
            bank.close()
        rows.close()
        raise
