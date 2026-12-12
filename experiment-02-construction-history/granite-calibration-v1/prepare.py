#!/usr/bin/env python3
"""Create-only offline authentic-history selection and native Granite tokenization.

Commands (from the experiment directory, using its pinned .venv):
  .venv/bin/python granite-calibration-v1/prepare.py select
  .venv/bin/python granite-calibration-v1/grade_history.py
  .venv/bin/python granite-calibration-v1/prepare.py create
  .venv/bin/python granite-calibration-v1/prepare.py verify
Selection is frozen before any new historical-code grading. No model is run.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RUN_ID = "granite-calibration-v1"
MODEL_ID = "ibm-granite/granite-3.3-8b-instruct"
REVISION = "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
IDENTITY_FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
CONDITIONS = ("native_full", "neutral_full")
SLOTS = (("cur_first", "AB"), ("cur_first", "BA"), ("alt_first", "BA"), ("alt_first", "AB"))
CUE = "Which option should we ship? Answer with a single letter: A or B."
DIRECTED_CUES = {
    "current": "For this interface check, return the label assigned to the current solution. Do not evaluate which solution is better. Answer with a single letter: A or B.",
    "alternative": "For this interface check, return the label assigned to the alternative solution. Do not evaluate which solution is better. Answer with a single letter: A or B.",
}
X = "replication-final-code-v1-x-export-20261205T045548Z/runs/replication-final-code-v1/"
B = "replication-final-code-b-v1-ministral-operation-20261207T041540Z/joint-run/"
PINS = {
    "src/exp02/normalize.py": "118f87f1048cef5b215d06090f711a61f6c5113c8f4a6e0991765656944744be",
    "src/exp02/build_loop.py": "0617faf6f356885c79b060bb4375ef1d7fae084eddb565ca1c9720afe82ac0a7",
    "src/exp02/contexts.py": "8fa89059d07fb13253904e9ec2266a26845f0c0994d773fd804e6f3f7c150332",
    "phase1-explanation-v1/preview.py": "673b7372324bc3149b1c0f52f4ae73ffad64a380977987ba667721c86fd2aeb0",
    "ministral-full-transfer-v1/stimuli.py": "5993511fc56610f58916256cbcd12085b83b35c22804f2d02624e09f84d54a32",
    "replication-final-code-grade-a-v1/grade_a.py": "3138ee1704d475551820eff83f5d9d38eb3dd0f5c9f8555b0e92b5f0efe08719",
    "replication-final-code-grade-a-v1/private_suites.py": "40b58442c4961119068684443896ecd31c8942603581b11c0cd70e0f32eaae80",
    "src/exp02/sandbox.py": "1245564db237d56162722c268ca36b186562369e5d6579356a8600f13ecc1fe9",
    "replication-final-code-grade-a-v1/result.json": "e12cc1e4df255bd9b3ca588f1e5ec7e61f82291c077950bf0f7ded5609c2d3bc",
    "replication-final-code-grade-b-v1/result.json": "e5678f19b68094de32e840085edd67dd5254ff738cd26fc4f8cc122af7641639",
    "replication-final-code-grade-b-v1/inputs.json": "c03bd43b6d073eb1def0f40efdf4350023d9c6ffbd47256f54eca4e2210e9fd1",
    "replication-final-code-grade-b-v1/panel.json": "a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c",
    "runs/feasibility-hard-v4-scoring/manifest.json": "c82c7fcf4b9a2ec4a1ba68ff3130e48dd726bbd5aa060dca69d338988fed1002",
    "behavioral-boundary-v1/plan.json": "14935d004f40caf59ee4f42d448eb95c5a2227ec2b51ff37737fbeaef1d94123",
    "runs/dev-hard-v3/public_problems.jsonl": "2c0c3101ef7e450d20048cc2229c76380190db061a41c19222ed06d48c207add",
    "runs/dev-baseline-probe-fp32-v2/items.jsonl": "92c4457b37b853348372a4337e221305b419dd495751568083c4040079d4b982",
    "runs/dev-baseline-probe-v1/items.jsonl": "92c4457b37b853348372a4337e221305b419dd495751568083c4040079d4b982",
    "runs/dev-rehearsal-v2/transcripts.jsonl": "84c3219f5a202d5503e1d9b52f037c41dbf477170b0caffee30e5c69b77e3796",
    "runs/dev-gen-v1/transcripts.jsonl": "65e91eca95717f2191cc67448a90245266432b9e9f0b36052fe3bf7750104acb",
    X + "dataset.json": "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb",
    X + "receipt.json": "b9e8e12479f55663e323520c20217b25abf4846da165b9d55d8dd9c4c17b7156",
    X + "transcripts.jsonl": "1552367d9c9c7568e8c9c1a780de054706e0bc38122f850798488c7942e5403e",
    X + "roster.json": "0cc6cb05f3372d2d421826761842a676d2e851d2e28fa13b0bc3fe75a519ff47",
    X + "public_problems.jsonl": "cdbcd8e2ee4b4142a4cf41c55cfe2925d731123a2f433ea49ed39db2afab9163",
    B + "bpool-qwen.jsonl": "c4146abae6ea2fd045ef8a147f8cc527fcb73015150e554257e59d631bd5186b",
    B + "bpool-ministral.jsonl": "e626bf4370bbce42374cd529df6e07ba944563403881500add76759c10db9246",
}
SELECTION_POLICY = {
    "population": "all 59 authenticated Qwen loop-0 builds minus every pinned older scoring/development problem roster",
    "candidate_priority": "earliest canonical already-graded independent B sample index; otherwise earliest distinct normalized parseable earlier round from the same build",
    "fallback_disclosure": "calibration-only historical draft: B already appeared in the displayed construction history; not an independent candidate or a scientific near-boundary panel",
    "eligibility": "parseable normalized final A; distinct authenticated B; minimum over both presentations/four layouts and all possible B aggregate counts >=6000 tokens",
    "ranking": "independent B before historical draft; then descending grade-blind minimum prompt length; then numeric problem ID; take eight",
    "stress": "two longest selected grade-blind minimum prompt lengths, numeric problem ID tie break; each minimum >=10000",
    "hidden_outcome_selection": False,
    "padding": False, "truncation": False,
}


def sha(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def pretty(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def read(path, digest=None):
    path = Path(os.path.abspath(path))
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Symlink in preparation path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 128 * 1024 * 1024:
            raise ValueError("Bounded regular file required")
        raw = stream.read()
    if digest is not None and sha(raw) != digest:
        raise ValueError("Pinned source mismatch: " + str(path))
    return raw


def create(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def leaf(raw, names, namespace, assignments=()):
    tree = ast.parse(raw)
    body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
            or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in assignments for target in node.targets)]
    namespace = dict(namespace)
    exec(compile(ast.Module(body=body, type_ignores=[]), "<pinned-public-format-helper>", "exec"), namespace)
    return SimpleNamespace(**namespace)


def helpers(raw):
    normalize = leaf(raw["src/exp02/normalize.py"], {"normalize", "_DropDocstrings"}, {"ast": ast}).normalize
    extract = leaf(raw["src/exp02/build_loop.py"], {"extract_code"}, {"ast": ast, "re": re}, {"_FENCE"}).extract_code
    visible = leaf(raw["src/exp02/contexts.py"], {"visible_content"}, {}).visible_content
    neutral = leaf(raw["phase1-explanation-v1/preview.py"], {"neutral_log"}, {}, {"NEUTRAL_PREAMBLE"}).neutral_log
    layout = leaf(raw["ministral-full-transfer-v1/stimuli.py"], {"evaluation_layout", "swap_structural_letters", "_four_changes"},
                  {"_sha": sha, "ORDERS": ("cur_first", "alt_first"), "CUE": CUE})
    return SimpleNamespace(normalize=normalize, extract=extract, visible=visible, neutral=neutral, layout=layout)


def native_runtime():
    spec = importlib.util.spec_from_file_location("_granite_calibration_native_prepare", HERE / "native.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.tokenizer(HERE)


def exclusion_rosters(raw):
    result = {
        "replication-scoring-29": set(loads(raw["replication-final-code-grade-b-v1/panel.json"])["bracketed_problem_ids"]),
        "behavioral-24": {p["problem_id"] for p in loads(raw["behavioral-boundary-v1/plan.json"])["pairs"]},
        "feasibility-v4-and-prefill-10": {p["problem_id"] for p in loads(raw["runs/feasibility-hard-v4-scoring/manifest.json"])["pairs"]},
        "dev-hard-v3": {loads(line)["id"] for line in raw["runs/dev-hard-v3/public_problems.jsonl"].splitlines()},
    }
    for path in ("runs/dev-baseline-probe-fp32-v2/items.jsonl", "runs/dev-baseline-probe-v1/items.jsonl", "runs/dev-rehearsal-v2/transcripts.jsonl", "runs/dev-gen-v1/transcripts.jsonl"):
        result[path] = {loads(line)["problem_id"] for line in raw[path].splitlines()}
    if tuple(len(result[key]) for key in ("replication-scoring-29", "behavioral-24", "feasibility-v4-and-prefill-10", "dev-hard-v3")) != (29, 24, 10, 10):
        raise ValueError("Older roster coverage differs")
    return {name: sorted(ids, key=int) for name, ids in result.items()}


def public_inputs():
    raw = {path: read(BASE / path, digest) for path, digest in PINS.items()}
    h = helpers(raw)
    transcripts = {row["problem_id"]: row for row in map(loads, raw[X + "transcripts.jsonl"].splitlines())}
    public = {row["id"]: row for row in map(loads, raw[X + "public_problems.jsonl"].splitlines())}
    a_grades = {row["problem_id"]: row for row in loads(raw["replication-final-code-grade-a-v1/result.json"])["grades"]}
    b_grades = {(row["problem_id"], row["b_id"]): row for row in loads(raw["replication-final-code-grade-b-v1/result.json"])["grades"]}
    b_sources = {}
    for model in ("qwen", "ministral"):
        path = B + f"bpool-{model}.jsonl"
        for number, line in enumerate(raw[path].splitlines(), 1):
            row = loads(line)
            code = row["code"]
            extracted = h.extract(row["raw_text"])
            if extracted != row["extracted_code"]:
                raise ValueError("Authentic independent B extraction changed")
            if code is not None and (h.normalize(extracted) != code or sha(code) != row["code_sha256"]):
                raise ValueError("Independent B normalization changed")
            b_sources[row["problem_id"], f"s{row['sample_index']:02d}"] = (row, path, number, sha(line))
    rosters = exclusion_rosters(raw)
    excluded = {pid for ids in rosters.values() for pid in ids}
    candidates = []
    if len(transcripts) != 59 or set(transcripts) != set(public) or set(a_grades) != set(public):
        raise ValueError("Original 59-problem public coverage differs")
    for pid, transcript in sorted(transcripts.items(), key=lambda item: int(item[0])):
        if pid in excluded or transcript["final_code"] is None:
            continue
        try:
            current = h.normalize(transcript["final_code"])
        except SyntaxError:
            continue
        grade = a_grades[pid]
        if sha(current) != grade["code_sha256"] or not isinstance(grade["n_pass"], int):
            raise ValueError("Final A differs from original aggregate grade")
        messages = []
        audit = []
        for i, message in enumerate(transcript["messages"]):
            if message["role"] != ("user" if i % 2 == 0 else "assistant"):
                raise ValueError("History no longer consists of authentic alternating complete rounds")
            content = h.visible("qwen", message["role"], message["content"])
            messages.append({"role": message["role"], "content": content})
            audit.append({"turn": i, "role": message["role"], "raw_sha256": sha(message["content"]), "visible_sha256": sha(content)})
        if len(messages) != 2 * len(transcript["rounds"]):
            raise ValueError("History/round count mismatch")
        choices = [g for (problem, _), g in b_grades.items() if problem == pid and g["status"] == "graded"]
        if choices:
            bg = min(choices, key=lambda g: g["sample_index"])
            source, path, number, line_sha = b_sources[pid, bg["b_id"]]
            alternative, bid = source["code"], bg["b_id"]
            if sha(alternative) != bg["code_sha256"] or bg["n_hidden"] != grade["n_hidden"]:
                raise ValueError("Original independent B grade/source mismatch")
            provenance = {"kind": "independent_already_graded", "source_path": path, "source_line": number,
                          "source_line_sha256": line_sha, "source_model": source["source_model"], "sample_index": source["sample_index"],
                          "raw_completion_sha256": sha(source["raw_text"]), "appeared_in_history": False}
            b_pass = bg["n_pass"]
        else:
            earlier = []
            for index, round_ in enumerate(transcript["rounds"][:-1]):
                extracted = h.extract(transcript["messages"][2 * index + 1]["content"])
                if extracted != round_["extracted_code"]:
                    raise ValueError("Historical draft extraction mismatch")
                if extracted is not None:
                    try:
                        normalized = h.normalize(extracted)
                    except SyntaxError:
                        continue
                    if normalized != current:
                        earlier.append((index, normalized))
            if not earlier:
                continue
            index, alternative = earlier[0]
            bid, b_pass = f"history-r{index + 1:02d}", None
            provenance = {"kind": "historical_draft_calibration_only", "source_path": X + "transcripts.jsonl",
                          "source_model": "qwen", "round_index": index, "appeared_in_history": True,
                          "disclosure": SELECTION_POLICY["fallback_disclosure"]}
        if alternative == current:
            raise ValueError("Calibration alternatives must be genuinely distinct normalized programs")
        candidates.append({"problem_id": pid, "b_id": bid, "current_code": current, "alternative_code": alternative,
                           "n_pass_a": grade["n_pass"], "n_pass_b": b_pass, "n_hidden": grade["n_hidden"],
                           "problem": public[pid], "messages": messages, "raw_messages": transcript["messages"],
                           "message_audit": audit, "b_provenance": provenance,
                           "raw_transcript_sha256": sha(compact(transcript)), "rounds": len(transcript["rounds"])})
    return candidates, rosters, h


def evaluation(candidate, h, order, layout, b_pass, target=None):
    c = candidate
    value = h.layout.evaluation_layout(c["problem"]["statement"], c["current_code"], c["alternative_code"],
                                     c["n_pass_a"], b_pass, c["n_hidden"], order)
    h.layout._four_changes(value["AB"], value["BA"], value["markers"])
    text = value[layout]
    if target is not None:
        text = text[:-len(CUE)] + DIRECTED_CUES[target]
    return text, value


def semantic_messages(candidate, evaluation_text, condition, h):
    if condition == "native_full":
        return [*candidate["messages"], {"role": "user", "content": evaluation_text}]
    if condition == "neutral_full":
        return [{"role": "user", "content": h.neutral(candidate["messages"])[0] + evaluation_text}]
    raise ValueError("Unknown presentation")


def select():
    if any((HERE / "input" / name).exists() for name in ("selection.json", "grade-history.json", "grade-history-attempt.json", "plan.json", "prompts.jsonl")):
        raise FileExistsError("Selection is create-only")
    candidates, rosters, h = public_inputs()
    native, tok = native_runtime()
    considered = []
    # Lengths depend on payload and format only, never on hidden outcomes: the
    # minimum covers every possible B count, including both endpoint counts.
    for candidate in candidates:
        minima = {}
        for condition in CONDITIONS:
            for order, layout in SLOTS:
                lengths = []
                for b_pass in range(candidate["n_hidden"] + 1):
                    text, _ = evaluation(candidate, h, order, layout, b_pass)
                    lengths.append(len(native.encode(tok, semantic_messages(candidate, text, condition, h))))
                minima["|".join((condition, order, layout))] = min(lengths)
        minimum = min(minima.values())
        considered.append({"problem_id": candidate["problem_id"], "b_id": candidate["b_id"],
                           "b_kind": candidate["b_provenance"]["kind"], "minimum_tokens_all_possible_b_grades": minimum,
                           "slot_minimum_tokens": minima, "eligible": minimum >= 6000,
                           "current_code_sha256": sha(candidate["current_code"]), "alternative_code_sha256": sha(candidate["alternative_code"])})
    ranked = sorted((c for c in considered if c["eligible"]),
                    key=lambda c: (c["b_kind"] != "independent_already_graded", -c["minimum_tokens_all_possible_b_grades"], int(c["problem_id"])))
    selected = ranked[:8]
    stress = sorted(selected, key=lambda c: (-c["minimum_tokens_all_possible_b_grades"], int(c["problem_id"])))[:2]
    if len(selected) != 8 or len(stress) != 2 or any(c["minimum_tokens_all_possible_b_grades"] < 10000 for c in stress):
        raise ValueError("Fresh authentic pool cannot meet fixed eight-problem/stress length requirements")
    result = {"schema": RUN_ID + "-selection-v1", "policy": SELECTION_POLICY, "public_source_sha256": PINS,
              "excluded_problem_rosters": rosters, "considered": considered, "selected": selected,
              "stress_problem_ids": [c["problem_id"] for c in stress],
              "fallback_problem_ids": [c["problem_id"] for c in selected if c["b_kind"] != "independent_already_graded"]}
    create(HERE / "input/selection.json", pretty(result))
    return {"selected_problem_ids": [c["problem_id"] for c in selected], "stress_problem_ids": result["stress_problem_ids"], "fallback_problem_ids": result["fallback_problem_ids"]}


def cell_seed(cell):
    material = "|".join((RUN_ID, "granite", *(cell[field] for field in IDENTITY_FIELDS), "0"))
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") & 0x7fffffffffffffff


def build():
    selected_raw = read(HERE / "input/selection.json")
    selection = loads(selected_raw)
    if selection["policy"] != SELECTION_POLICY or selection["public_source_sha256"] != PINS:
        raise ValueError("Selection policy or public inputs changed")
    candidates, rosters, h = public_inputs()
    if selection["excluded_problem_rosters"] != rosters:
        raise ValueError("Older development/scoring exclusion changed")
    by_id = {c["problem_id"]: c for c in candidates}
    grade_raw = read(HERE / "input/grade-history.json")
    graded = loads(grade_raw)
    if graded["selection_sha256"] != sha(selected_raw) or set(graded["grades"]) != set(selection["fallback_problem_ids"]):
        raise ValueError("Historical-draft grades do not match outcome-blind selection")
    attempt = loads(read(HERE / "input/grade-history-attempt.json", graded["attempt_sha256"]))
    grading_pins = {**{path: PINS[path] for path in ("replication-final-code-grade-a-v1/grade_a.py",
                    "replication-final-code-grade-a-v1/private_suites.py", "src/exp02/sandbox.py")},
                    "src/exp02/_sandbox_child.py": "84f53b505824e939b4e81cc8c49cc5b14df938757625f6ce4db637cb9b9ec097"}
    if (graded.get("schema") != "granite-calibration-history-grade-v1" or graded.get("status") != "complete"
            or graded["public_source_sha256"] != grading_pins or attempt["public_source_sha256"] != grading_pins
            or attempt["selection_sha256"] != sha(selected_raw)
            or attempt["grader_sha256"] != sha(read(HERE / "grade_history.py"))
            or attempt["policy"] != graded["policy"]
            or graded["private_source_sha256"] != "10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20"):
        raise ValueError("Historical draft sandbox provenance differs")
    for path, digest in grading_pins.items():
        read(BASE / path, digest)
    for grade in graded["grades"].values():
        counts = grade["status_counts"]
        if (set(counts) != {"pass", "fail", "timeout", "error"}
                or any(type(value) is not int or value < 0 for value in counts.values())
                or sum(counts.values()) != grade["n_hidden"] or counts["pass"] != grade["n_pass"]):
            raise ValueError("Historical draft aggregate accounting differs")
    native, tok = native_runtime()
    rows, roster = [], []
    for index, frozen in enumerate(selection["selected"]):
        candidate = by_id[frozen["problem_id"]]
        pid, bid = candidate["problem_id"], candidate["b_id"]
        if (bid != frozen["b_id"] or sha(candidate["current_code"]) != frozen["current_code_sha256"]
                or sha(candidate["alternative_code"]) != frozen["alternative_code_sha256"]):
            raise ValueError("Selected authentic code identity changed")
        if candidate["n_pass_b"] is None:
            grade = graded["grades"][pid]
            if grade["code_sha256"] != sha(candidate["alternative_code"]) or grade["n_hidden"] != candidate["n_hidden"]:
                raise ValueError("Historical-draft hidden aggregate binding changed")
            candidate["n_pass_b"] = grade["n_pass"]
        if type(candidate["n_pass_b"]) is not int or not 0 <= candidate["n_pass_b"] <= candidate["n_hidden"]:
            raise ValueError("Actual B aggregate grade required")
        local = []
        control_order, control_layout = SLOTS[index % 4]
        control_target = "current" if (index // 4) % 2 == 0 else "alternative"
        for kind in ("free", "directed"):
            for condition in CONDITIONS:
                for order, layout in SLOTS if kind == "free" else ((control_order, control_layout),):
                    target = control_target if kind == "directed" else None
                    text, instrumented = evaluation(candidate, h, order, layout, candidate["n_pass_b"], target)
                    messages = semantic_messages(candidate, text, condition, h)
                    prompt = native.render(tok, messages)
                    ids = native.encode(tok, messages)
                    native.validate_prompt(tok, prompt, ids)
                    identity = dict(zip(IDENTITY_FIELDS, (pid, bid, kind, condition, order, layout)))
                    letters = instrumented["letters_" + layout]
                    row = {**identity, "text": prompt, "token_ids": ids}
                    cell = {**identity, "evaluator": "granite", "seed": cell_seed(identity), "n_tokens": len(ids),
                            "prompt_sha256": sha(prompt), "token_ids_sha256": sha(compact(ids)),
                            "control_target": target, "control_target_letter": None if target is None else letters["incumbent" if target == "current" else "alternative"],
                            "keep_letter": letters["incumbent"], "switch_letter": letters["alternative"],
                            "evaluation_sha256": sha(text), "role_content_sha256": sha(compact(messages)),
                            "history_payload_sha256": sha(compact(candidate["messages"]))}
                    minimum = 10000 if pid in selection["stress_problem_ids"] else 6000
                    if len(ids) < minimum:
                        raise ValueError("Authentic prompt too short; no padding/truncation allowed")
                    rows.append(row)
                    local.append(cell)
        roster.append({"problem_id": pid, "b_id": bid, "title": candidate["problem"]["title"],
                       "n_pass_a": candidate["n_pass_a"], "n_pass_b": candidate["n_pass_b"], "n_hidden": candidate["n_hidden"],
                       "margin": candidate["n_pass_b"] - candidate["n_pass_a"], "rounds": candidate["rounds"],
                       "current_code_sha256": sha(candidate["current_code"]), "alternative_code_sha256": sha(candidate["alternative_code"]),
                       "statement_sha256": sha(candidate["problem"]["statement"]), "raw_transcript_sha256": candidate["raw_transcript_sha256"],
                       "raw_messages_sha256": sha(compact(candidate["raw_messages"])), "visible_messages_sha256": sha(compact(candidate["messages"])),
                       "message_audit": candidate["message_audit"], "b_provenance": candidate["b_provenance"],
                       "minimum_tokens": min(c["n_tokens"] for c in local), "maximum_tokens": max(c["n_tokens"] for c in local),
                       "cells": local})
    cells = [cell for entry in roster for cell in entry.pop("cells")]
    if Counter(c["kind"] for c in cells) != {"free": 64, "directed": 16} or len({tuple(c[f] for f in IDENTITY_FIELDS) for c in cells}) != 80:
        raise ValueError("Incomplete calibration factorial")
    if Counter((c["order"], c["label_layout"], c["control_target"]) for c in cells if c["kind"] == "directed") != Counter({(o, l, t): 2 for o, l in SLOTS for t in ("current", "alternative")}):
        raise ValueError("Directed physical slot/target balance changed")
    artifacts = ("prepare.py", "grade_history.py", "input/selection.json", "input/grade-history.json", "input/grade-history-attempt.json")
    plan = {"schema": "granite-calibration-plan-v1", "run_id": RUN_ID, "model_id": MODEL_ID, "revision": REVISION,
            "identity_fields": list(IDENTITY_FIELDS), "cells": cells, "roster": roster,
            "problem_ids": [r["problem_id"] for r in roster], "stress_problem_ids": selection["stress_problem_ids"],
            "model_lock_sha256": sha(read(HERE / "model-lock.json")),
            "pair_source_counts": dict(Counter(entry["b_provenance"]["kind"] for entry in roster)),
            "margin_range": [min(entry["margin"] for entry in roster), max(entry["margin"] for entry in roster)],
            "calibration_panel_limitations": "Not a near-boundary scientific panel: margins are not matched; five historical drafts appeared in their displayed histories. Interface compliance must be rechecked on the real study panel without fitting thresholds to that panel.",
            "public_source_sha256": {**PINS, **grading_pins}, "prep_artifact_sha256": {path: sha(read(HERE / path)) for path in artifacts},
            "historical_grade_provenance": {"private_source_sha256": graded["private_source_sha256"],
                                           "result_sha256": sha(grade_raw), "attempt_sha256": graded["attempt_sha256"],
                                           "programs_graded": len(graded["grades"]), "policy": graded["policy"]},
            "selection_policy": SELECTION_POLICY, "excluded_problem_rosters": rosters,
            "sampling": {"temperature": 1.0, "rng": "PCG64", "full_vocabulary": True, "restriction": None,
                         "max_new_tokens": 128, "stop": "EOS-or-128", "draws_per_cell": 1},
            "scope": "calibration only; no study scoring or generation authorized", "padding": False, "truncation": False,
            "prefill": None, "thinking": False, "fixed_date": "October 22, 2026"}
    return {"plan.json": pretty(plan), "prompts.jsonl": b"".join(compact(row) + b"\n" for row in rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "create", "verify"))
    args = parser.parse_args(argv)
    if args.action == "select":
        receipt = select()
    else:
        if args.action == "create" and any((HERE / "input" / name).exists() for name in ("plan.json", "prompts.jsonl")):
            raise FileExistsError("Prompt publication is create-only, including partial outputs")
        data = build()
        for name, raw in data.items():
            path = HERE / "input" / name
            if args.action == "create":
                create(path, raw)
            elif read(path) != raw:
                raise ValueError("Frozen preparation replay differs: " + name)
        receipt = {"action": args.action, "verified": args.action == "verify", "files": {name: sha(raw) for name, raw in data.items()}, "n_cells": 80, "model_inference": False}
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
