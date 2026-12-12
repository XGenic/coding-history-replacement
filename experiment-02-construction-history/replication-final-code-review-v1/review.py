"""Authenticated offline review; never generates, grades, or invokes a model.

Use the experiment's .venv/bin/python -I -B with this script's absolute path.
--analyze creates result.json and summary.md without replacement; --verify
recomputes and compares both exact bytes without writing. --output-dir may be
this review directory/a child, or an explicit empty directory outside the repo.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import statistics
import sys
import tempfile

REVIEW_DIR = Path(__file__).resolve().parent
ANALYSIS_SHA256 = "07298b5105bd17d1d3bedbf0cf656a5b6cad31b426df02a07f5d9ffdef16c286"
PROTOCOL_SHA256 = "1643a92a9ec096fcf2790ab9c501cfc5e0ad9a20f18f4e5dfe56a92c1636d528"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
DEPENDENCIES = {
    "src/exp02/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/exp02/common.py": "ded8db998a6fe4f90d3dd500c8e83b7be925235fc9c811bf204a65b65573c084",
    "requirements.txt": "f98f7ab21458fd8127f31c8057944ce0525f41acb40c0c3164a4acffd7aacf78",
}
TERMINATIONS = (
    "one_round_visible_pass", "multi_round_visible_pass", "max_rounds", "other_or_incomplete",
)
DESCRIPTIVE_EFFECTS = (
    "interaction", "interaction_cur_first", "interaction_alt_first", "order_difference",
    "native_simple_cur_first", "native_simple_alt_first",
    "neutral_simple_cur_first", "neutral_simple_alt_first",
)
LABELS = {
    "interaction": "I: order-averaged interaction (primary)",
    "order_difference": "D: alt-first minus cur-first interaction",
    "native_simple": "Native full minus final-code",
    "neutral_simple": "Neutral full minus final-code",
    "code_gap": "Final-code native minus neutral",
    "interaction_cur_first": "Interaction, cur-first",
    "interaction_alt_first": "Interaction, alt-first",
}


def _read(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"Not a regular file: {path}")
        return handle.read()


def _authenticated(path: Path, expected: str) -> bytes:
    source = _read(path)
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"Authenticated source changed: {path.name}")
    return source


def _module(name: str, path: Path, source: bytes, *, package=False):
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    return module


def _load_estimator(root: Path):
    stage = root / "replication-final-code-v1"
    source = _authenticated(stage / "analysis_plan.py", ANALYSIS_SHA256)
    _authenticated(stage / "PROTOCOL.md", PROTOCOL_SHA256)
    dependencies = {relative: _authenticated(root / relative, digest)
                    for relative, digest in DEPENDENCIES.items()}
    # Execute only the authenticated installed package/seed helper; no prepare,
    # model loading, historical result import, or cwd/PYTHONPATH import search.
    for name, relative in (("exp02", "src/exp02/__init__.py"),
                           ("exp02.common", "src/exp02/common.py")):
        existing = sys.modules.get(name)
        if existing is not None:
            origins = (getattr(existing, "__file__", None),
                       getattr(getattr(existing, "__spec__", None), "origin", None))
            if any(origin is None or Path(origin).resolve() != (root / relative).resolve()
                   for origin in origins):
                raise ValueError(f"Unrelated preloaded module: {name}")
        loaded = _module(name, root / relative, dependencies[relative], package=name == "exp02")
        if name == "exp02.common":
            sys.modules["exp02"].common = loaded
    return _module("_review_frozen_analysis", stage / "analysis_plan.py", source)


def _termination(history: dict) -> str:
    if history.get("stop_reason") == "visible_pass":
        if history.get("rounds") == 1:
            return "one_round_visible_pass"
        if history.get("rounds") in (2, 3):
            return "multi_round_visible_pass"
    if history.get("stop_reason") == "max_rounds":
        return "max_rounds"
    return "other_or_incomplete"


def _mean(values):
    if not values or any(value is None for value in values):
        return None
    try:
        value = math.fsum(item / len(values) for item in values)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def descriptive(pairs: list[dict], cells: list[dict], histories: dict, estimator) -> dict:
    """No intervals/tests: complete planned contrasts and equal problem weights."""
    signed = {}
    for cell in cells:
        value, reason = estimator._signed_keep(cell, cell["order"])
        signed[(cell["problem_id"], cell["b_id"], cell["condition"], cell["order"])] = (
            None if reason else value
        )
    by_problem = defaultdict(list)
    pair_values = []
    for pair in sorted(pairs, key=lambda item: (item["problem_id"], item["b_id"])):
        pid, bid = pair["problem_id"], pair["b_id"]
        simple = {}
        for order in estimator.ORDERS:
            for frame in ("native", "neutral"):
                full = signed.get((pid, bid, frame + "_full", order))
                final = signed.get((pid, bid, frame + "_final_code", order))
                simple[frame + "_simple_" + order] = (
                    None if full is None or final is None else full - final
                )
        values = dict(simple)
        for order in estimator.ORDERS:
            native, neutral = simple["native_simple_" + order], simple["neutral_simple_" + order]
            values["interaction_" + order] = None if native is None or neutral is None else native - neutral
        cur, alt = values["interaction_cur_first"], values["interaction_alt_first"]
        values["interaction"] = _mean([cur, alt])
        values["order_difference"] = None if cur is None or alt is None else alt - cur
        values = {name: value if value is None or math.isfinite(value) else None
                  for name, value in values.items()}
        row = {"problem_id": pid, "b_id": bid, "effects": values}
        pair_values.append(row)
        by_problem[pid].append(row)
    problem_values = [
        {"problem_id": pid, "n_pairs": len(rows),
         "termination": _termination(histories.get(pid, {})),
         "effects": {name: _mean([row["effects"][name] for row in rows])
                     for name in DESCRIPTIVE_EFFECTS}}
        for pid, rows in sorted(by_problem.items())
    ]
    groups = {}
    for category in (*TERMINATIONS, "combined_visible_pass", "all_qualified"):
        members = [row for row in problem_values if category == "all_qualified" or
                   (category == "combined_visible_pass" and row["termination"] in TERMINATIONS[:2]) or
                   row["termination"] == category]
        ids = {row["problem_id"] for row in members}
        planned_pairs = [row for row in pair_values if row["problem_id"] in ids]
        groups[category] = {
            "n_problems": len(members), "n_pairs": len(planned_pairs),
            "effects": {name: {
                "point": _mean([row["effects"][name] for row in members]),
                "n_complete_problems": sum(row["effects"][name] is not None for row in members),
                "n_complete_pairs": sum(row["effects"][name] is not None for row in planned_pairs),
            } for name in DESCRIPTIVE_EFFECTS},
        }
    return {"weighting": "Mean planned pairs within problem, then equal problem weights; no complete-case replacement.",
            "inference": "Descriptive point estimates only; no subgroup tests, intervals, or outcome-selected cutoffs.",
            "groups": groups, "problems": problem_values, "pairs": pair_values}


def support(pairs: list[dict]) -> dict:
    problem_ids = {pair["problem_id"] for pair in pairs}
    q = len(problem_ids)
    targets = []
    for target in (-2, 0, 1, 2, 8):
        rows = [pair for pair in pairs if pair["target"] == target]
        targets.append({"target": target, "denominator": q, "filled": len(rows),
                        "exact": sum(pair["match"] == "exact" for pair in rows),
                        "fallback": sum(pair["match"] == "fallback" for pair in rows),
                        "missing": q - len(rows),
                        "actual_margins": dict(sorted(Counter(pair["margin"] for pair in rows).items()))})
    coverage = {}
    for name, predicate in (("near_boundary", lambda margin: -2 <= margin <= 2),
                            ("close_positive", lambda margin: margin in (1, 2))):
        rows = [pair for pair in pairs if predicate(pair["margin"])]
        coverage[name] = {"pairs": {"numerator": len(rows), "denominator": len(pairs)},
                          "problems": {"numerator": len({pair["problem_id"] for pair in rows}), "denominator": q}}
    sources = {}
    for source in sorted({pair["source_model"] for pair in pairs}):
        rows = [pair for pair in pairs if pair["source_model"] == source]
        sources[source] = {"pairs": len(rows), "pair_denominator": len(pairs),
                           "problems": len({pair["problem_id"] for pair in rows}), "problem_denominator": q}
    return {"n_problems": q, "n_pairs": len(pairs), "maximum_slots": 5 * q,
            "missing_slots": 5 * q - len(pairs), "targets": targets,
            "actual_margin_counts": dict(sorted(Counter(pair["margin"] for pair in pairs).items())),
            "actual_coverage": coverage, "selected_sources": sources}


def length_summaries(cells: list[dict], estimator) -> list[dict]:
    result = []
    for arm in estimator.ARMS:
        for order in estimator.ORDERS:
            rows = [cell for cell in cells if cell["condition"] == arm and cell["order"] == order]
            entry = {"condition": arm, "order": order, "n_cells": len(rows)}
            for field in ("n_tokens", "n_tokens_history"):
                values = [row[field] for row in rows if row.get(field) is not None]
                entry[field] = {"n_measured": len(values), "minimum": min(values) if values else None,
                                "median": statistics.median(values) if values else None,
                                "maximum": max(values) if values else None}
            result.append(entry)
    return result


def make_result(inputs: dict, estimator) -> dict:
    provenance = inputs["provenance"]
    if provenance["dataset_sha256"] != DATASET_SHA256:
        raise ValueError("Input dataset differs from authenticated replication")
    analysis = estimator.analyze(inputs["pairs"], inputs["cells"], provenance["dataset_sha256"])
    selection = inputs["grade_b"]["selection"]
    # Never publish grade rows, solution code, transcripts, prompts, or private tests.
    reporting_selection = {key: selection[key] for key in
                           ("stage_counts", "stage_yields", "per_source", "per_target", "coverage")}
    invalid = {}
    for effect in analysis["effects"].values():
        for pair in effect["missing_pairs"]:
            for cell in pair["cells"]:
                key = (pair["problem_id"], pair["b_id"], cell["condition"], cell["order"])
                invalid[key] = {"problem_id": key[0], "b_id": key[1], **cell}
    terminations = Counter(_termination(history) for history in inputs["histories"].values())
    return {
        "schema": "replication-final-code-review-v1", "analysis": analysis,
        "provenance": provenance,
        "population": {"n_attempted_problems": inputs["grade_a"]["summary"]["n_problems"],
                       "x_grade_summary": inputs["grade_a"]["summary"],
                       "x_termination_counts": {key: terminations[key] for key in TERMINATIONS},
                       "histories": inputs["histories"]},
        "selection": reporting_selection, "support": support(inputs["pairs"]),
        "planned_pairs": inputs["pairs"],
        "scoring_panel": {"planned_cells": 8 * len(inputs["pairs"]),
                          "received_cells": len(inputs["cells"]),
                          "length_summaries": length_summaries(inputs["cells"], estimator),
                          "missing_or_invalid_cells": [invalid[key] for key in sorted(invalid)]},
        "descriptive": descriptive(inputs["pairs"], inputs["cells"], inputs["histories"], estimator),
        "diagnostics": inputs["diagnostics"], "costs": inputs["costs"],
        "review_sources_sha256": {
            name: hashlib.sha256(_read(REVIEW_DIR / name)).hexdigest()
            for name in ("review.py", "intake.py")
        },
    }


def compute(root: Path) -> dict:
    # Artifact authentication comes before importing/calling the original estimator.
    intake = _module("_review_intake", REVIEW_DIR / "intake.py", _read(REVIEW_DIR / "intake.py"))
    inputs = intake.load_inputs(root)
    return make_result(inputs, _load_estimator(root))


def _number(value):
    return "unmeasured/undefined" if value is None else f"{value:.6f}"


def _compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _ratio(value):
    return f"{value['numerator']}/{value['denominator']}"


def _histogram(counts):
    return "; ".join(f"{int(margin):+d}: {count}" for margin, count in sorted(counts.items(), key=lambda item: int(item[0]))) or "none"


def _gate(name, gate):
    if not gate["eligible"]:
        return f"{name}: formal positive-direction test not unlocked ({gate['reason']})."
    if gate["passes_positive_direction"]:
        return f"{name}: formal positive-direction criterion passed (95% CI lower bound strictly > 0)."
    return f"{name}: formal test eligible, but the prespecified positive-direction criterion did not pass."


def summary(result: dict) -> str:
    analysis, population, selected = result["analysis"], result["population"], result["support"]
    effects, sequence = analysis["effects"], analysis["formal_sequence"]
    primary, difference = effects["interaction"], effects["order_difference"]
    lines = ["# Independent final-code replication: offline review", "",
             "## Result and practical interpretation", "",
             f"I = {_number(primary['point'])}; D = {_number(difference['point'])}, in signed KEEP log-odds.",
             _gate("I (first)", sequence["primary"]),
             _gate("D (only after I)", sequence["secondary"]),
             f"Both formal directional gates passed: {str(sequence['both_pass']).lower()}."]
    magnitude = {
        "practically_equivalent": "I's entire 95% CI lies strictly inside (-0.20, +0.20): practical equivalence for this intervention.",
        "meaningfully_positive": "I's entire 95% CI exceeds +0.20: a meaningfully positive interaction under the prespecified practical bound.",
        "meaningfully_negative": "I's entire 95% CI is below -0.20: a meaningfully negative interaction under the prespecified practical bound.",
        "magnitude_inconclusive": "I's practical magnitude is inconclusive: its CI meets none of the strict equivalence/meaningful-effect criteria.",
        "undefined": "I's practical magnitude is undefined because its interval is unavailable; this is not equivalence.",
    }
    lines += [magnitude[primary["magnitude"]],
              "Direction and practical equivalence are separate decisions; boundary touches do not pass. The ±0.20 bounds apply only to I, not D or the companions.",
              "", "Positive I means the full-to-final-code change in KEEP preference is larger in native than neutral presentation. It does not by itself mean either arm generally favors keeping A.",
              f"Native and neutral full-minus-final-code effects are {_number(effects['native_simple']['point'])} and {_number(effects['neutral_simple']['point'])}; read them separately rather than treating I as a common history effect.",
              "", "## All seven prespecified estimands", "",
              "| Estimand | Point | Nominal 95% CI | Complete pairs / planned | Complete problems / Q | Valid draws / 2,000 |",
              "|---|---:|---|---:|---:|---:|"]
    point_reasons = []
    for name in analysis["effects"]:
        effect = effects[name]
        ci = effect["ci95"]
        interval = f"[{ci[0]:.6f}, {ci[1]:.6f}]" if ci is not None else f"suppressed: {effect['ci_reason']}"
        lines.append(f"| {LABELS[name]} | {_number(effect['point'])} | {interval} | "
                     f"{effect['n_complete_pairs']}/{effect['n_planned_pairs']} | "
                     f"{effect['n_complete_problems']}/{effect['n_planned_problems']} | {effect['n_valid']}/{effect['n_draws']} |")
        if effect["point_reason"]:
            point_reasons.append(f"{name} point undefined: {effect['point_reason']}.")
    lines.extend(["", *point_reasons] if point_reasons else [])
    lines += ["", "Displayed estimates and intervals are rounded to six decimals; decisions use the unrounded values retained in result.json."]
    bootstrap = analysis["design"]["bootstrap"]
    lines += ["", "Each contrast averages planned pairs within problem and then gives every qualifying problem equal weight; both orders use the same sealed panel. Orders/pairs are not additional independent problems.",
              f"One joint whole-problem bootstrap: NumPy {bootstrap['numpy_version']}, seed {bootstrap['seed']}, exactly 2,000 draws; sorted sampled string IDs retain multiplicity; linear 2.5/97.5 percentiles. Each valid draw needs at least two distinct original clusters; CI needs a defined complete planned point and at least 1,900 valid draws.",
              "Formal claims also require Q ≥ 10. Companion/order-specific CIs are descriptive, not extra primaries; D is the paired alt-minus-cur contrast, never a comparison of separate significance labels. No independently established power guarantee follows from reaching ten clusters.",
              "", "## Population, attrition, and realized support", ""]
    a = population["x_grade_summary"]
    p = result["selection"]["stage_counts"]["strict_partial_problems"]
    q = selected["n_problems"]
    lines += [f"X: {population['n_attempted_problems']}/59 original hard problems accounted for; {a['n_scored']} have graded usable A. X status counts (denominator 59): {_compact(a['grade_status_counts'])}.",
              f"P = {p}/59 strict partials; Q = {q}/{p} strict partials and {q}/59 original problems bracketed. No replacements, top-up, N-band filtering, historical score reuse, or discovery-data pooling.",
              f"B stage counts: {_compact(result['selection']['stage_counts'])}.",
              "", "| B source | Attempted / 15P | Parseable | Parse failure | Duplicate | Incumbent copy | Graded unique | Selected |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for source, counts in sorted(result["selection"]["per_source"].items()):
        lines.append(f"| {source} | {counts['attempted']}/{15*p} | {counts['parseable']} | "
                     f"{counts['attempted']-counts['parseable']} | {counts['duplicates']} | "
                     f"{counts['incumbent_copies']} | {counts['graded_unique']} | {counts['selected']} |")
    lines += ["", "Parse/duplicate/copy counts use each source's attempted-start denominator; graded unique is the once-graded distinct usable yield after exclusions. Earliest canonical sample owns duplicate attribution; sources are not independent evaluator families.",
              f"Selected {selected['n_pairs']}/{selected['maximum_slots']} possible target slots ({selected['missing_slots']} missing); all qualifying problems and selected pairs remain in the planned panel.",
              "", "| Nominal target | Filled / Q | Exact | Fallback | Missing | Actual raw-count margin: pair count |",
              "|---:|---:|---:|---:|---:|---|"]
    for target in selected["targets"]:
        lines.append(f"| {target['target']:+d} | {target['filled']}/{q} | {target['exact']} | {target['fallback']} | {target['missing']} | {_histogram(target['actual_margins'])} |")
    lines += ["", "Margin = pass(B) − pass(A), not a percentage or model preference. Exact-match pass preceded fallback; nominal targets are not actual-margin evidence.",
              f"Actual selected margin distribution: {_histogram(selected['actual_margin_counts'])}."]
    for name, label in (("near_boundary", "Near boundary (−2 ≤ actual margin ≤ +2)"),
                        ("close_positive", "Close positive (actual margin +1 or +2)")):
        coverage = selected["actual_coverage"][name]
        lines.append(f"{label}: {_ratio(coverage['pairs'])} selected pairs; {_ratio(coverage['problems'])} qualifying problems with any support.")
    for pool in ("usable_pool", "bracketed_pool"):
        coverage = result["selection"]["coverage"][pool]
        lines.append(f"{pool}: near-boundary candidates {_ratio(coverage['candidates']['near_boundary'])}, "
                     f"problems {_ratio(coverage['problems']['near_boundary'])}; close-positive candidates "
                     f"{_ratio(coverage['candidates']['close_positive'])}, problems {_ratio(coverage['problems']['close_positive'])}.")
    lines += [
              f"Selected source support: {_compact(selected['selected_sources'])}. Problem support can overlap sources; source allocation does not change equal-problem weights.",
              "", "## X termination: prespecified descriptive breakdown", "",
              f"All-59 actual X termination counts: {_compact(population['x_termination_counts'])}.",
              "One-round visible pass means rounds=1; multi-round means rounds=2 or 3. Visible tests are not private-suite correctness. Groups use actual termination, not effect signs. Combined visible-pass overlaps its two component rows.",
              "", "| Termination among qualified problems | Problems | Pairs | I | I cur-first | I alt-first | D |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    groups = result["descriptive"]["groups"]
    for category in (*TERMINATIONS, "combined_visible_pass", "all_qualified"):
        group = groups[category]
        values = [group["effects"][name]["point"] for name in DESCRIPTIVE_EFFECTS[:4]]
        lines.append(f"| {category} | {group['n_problems']} | {group['n_pairs']} | " + " | ".join(_number(value) for value in values) + " |")
    lines += ["", "These are equally problem-weighted descriptive points only: no subgroup intervals, formal tests, new cutoffs, or causal comparisons of history lengths. An empty/incomplete planned subgroup is undefined, not zero; complete counts and problem/pair identities are in result.json.",
              "", "Order-specific decomposition on the same complete planned panel (descriptive points):", "",
              "| Order | Native full − final-code | Neutral full − final-code | Interaction |",
              "|---|---:|---:|---:|"]
    all_effects = groups["all_qualified"]["effects"]
    for order in ("cur_first", "alt_first"):
        lines.append(f"| {order} | {_number(all_effects['native_simple_' + order]['point'])} | "
                     f"{_number(all_effects['neutral_simple_' + order]['point'])} | {_number(all_effects['interaction_' + order]['point'])} |")
    panel, diagnostics = result["scoring_panel"], result["diagnostics"]
    receipt = diagnostics.get("controller_receipt", {})
    receipt_status = {key: receipt[key] for key in ("schema", "action", "status", "n_rows", "n_study")
                      if key in receipt}
    lines += ["", "## Scoring completeness and numerical gate", "",
              f"Scientific cells: {panel['received_cells']}/{panel['planned_cells']} received (four arms × two orders per pair); {len(panel['missing_or_invalid_cells'])} missing/invalid required identities."]
    for cell in panel["missing_or_invalid_cells"]:
        lines.append(f"- {cell['problem_id']}/{cell['b_id']}/{cell['condition']}/{cell['order']}: {cell['reason']}")
    lines += ["Missing/invalid required cells make each affected full planned contrast undefined; no available-pair repair, imputation, problem deletion, or reweighting.",
              f"Authenticated scoring/diagnostic status: {diagnostics['status']}. Controller receipt status: {_compact(receipt_status)} (full binding in result.json).",
              "For a nonempty panel the required diagnostic allocation is two public synthetic bridge/sanity forwards, eight frozen shortest/longest arm extrema, and two longest-context repeats. Bridge raw-letter and repeat drift tolerance ≤1e-5; each synthetic order requires conditional P(SWITCH) ≥0.9. These are technical gates, not scientific eligibility or historical study outcomes."]
    if "summary" in diagnostics:
        lines.append(f"Observed diagnostic summary: {_compact(diagnostics['summary'])}.")
    lines += [f"Scoring counters/timing/memory: {_compact(diagnostics['metrics'])}; whole checkpoint wall seconds: {_compact(diagnostics.get('wall_seconds'))}.",
              f"Thermal accounting: {_compact(diagnostics.get('thermal'))}. Sanitized diagnostic identities and measurements are retained in result.json; none replace fresh scientific cells.",
              "The authorized scoring method is the separately authenticated bf16 backbone/full-vocabulary fp32-head-v2 release; actual completion is governed by the receipt above. No generation, private decoding, grading, GPU execution, or additional scoring occurs in this review.",
              "", "Frozen context-length summaries (scientific cell units; descriptive only):", "",
              "| Arm | Order | Measured cells | Total tokens min / median / max | History tokens min / median / max |",
              "|---|---|---:|---|---|"]
    for entry in panel["length_summaries"]:
        values = []
        for field in ("n_tokens", "n_tokens_history"):
            stats = entry[field]
            values.append(" / ".join("unknown" if stats[key] is None else f"{stats[key]:g}"
                                     for key in ("minimum", "median", "maximum")))
        lines.append(f"| {entry['condition']} | {entry['order']} | "
                     f"{entry['n_tokens']['n_measured']}/{entry['n_cells']} | {values[0]} | {values[1]} |")
    lines += ["", "## Paid-stage accounting and stopping", ""]
    for stage in result["costs"]["stages"]:
        lines += [f"### {stage['stage']}", "",
                  f"Reported accounting: {_compact(stage.get('reported_accounting'))}.",
                  f"Budget cap USD: {_compact(stage.get('budget_cap_usd'))}; approved hourly rates: {_compact(stage.get('approval_rates_usd_per_hour'))}; operation wall seconds: {_compact(stage.get('operation_wall_seconds'))}.",
                  f"Scientific counts: {_compact(stage.get('scientific_counts'))}; timing: {_compact(stage.get('scientific_timing'))}.",
                  f"Denominators: {_compact(stage.get('denominators'))}; basis: {_compact(stage.get('basis'))}.",
                  f"Stop reason: {_compact(stage.get('stop_reason'))}; provider stop status: {_compact(stage.get('provider_stop_status'))}; final invoice USD: {_compact(stage.get('final_invoice_usd'))}.", ""]
    lines += [f"Final invoices known: {str(result['costs']['final_invoices_known']).lower()}. Caps, model/forward timings, operation wall time, and reported projections are not final all-in invoices. Setup, loading, idle time, transfers, storage, shutdown lag and billing windows can differ. Local cleanup/export/verification does not prove that provider billing stopped.",
              "", "## Scope and mechanism limits", "",
              "This selected-yield replication concerns same-family Qwen construction/evaluation; B includes Ministral style. Stateless replay does not establish experienced effort, ownership, or a general human-like bias. Full-to-final-code removes a bundle of drafts, prose, visible evidence, repeated turns, recency, and length; canonicalization also removes comments/docstrings and changes formatting.",
              "Exact A duplication/lexical overlap, the unmet explanation request, native/log framing, order-letter association and context length can affect the token log-probabilities. Both orders and D do not eliminate letter/position/length confounding. Hidden-suite equality is finite-suite equality, not semantic equivalence; conditional label log-odds are not generated choices. External/model-training exposure remains unknown and same-family contamination remains possible. New evaluator families, behavioral tests, controls or cohorts need separate authorization, not reinterpretation of this report.",
              "", "## Authentication and reproducibility", "",
              f"Dataset SHA-256: `{result['provenance']['dataset_sha256']}`.",
              f"Unchanged protocol SHA-256: `{PROTOCOL_SHA256}`.",
              f"Unchanged original estimator SHA-256: `{ANALYSIS_SHA256}`.",
              "The complete original 59-ID membership/exposure commitments and downstream artifact digests are retained in result.json. Only the new sealed panel and new scientific score cells contribute outcomes; discovery supplied neither outcomes nor clusters.",
              "`--verify` re-authenticates inputs, invokes the same unchanged estimator, and compares result.json and this summary byte-for-byte without replacement. Results contain no wall-clock analysis timestamp or output-directory-dependent values.", ""]
    return "\n".join(lines)


def documents(result: dict) -> dict[str, bytes]:
    return {"result.json": (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                                      allow_nan=False) + "\n").encode(),
            "summary.md": summary(result).encode()}


def publish(output_dir: Path, content: dict[str, bytes]) -> None:
    """Fsync complete bytes, then create-only links; never truncate a prior file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(os.path.lexists(output_dir / name) for name in content):
        raise FileExistsError("Review outputs already exist; use --verify, never overwrite")
    created = []
    with tempfile.TemporaryDirectory(prefix=".review-publish-", dir=output_dir) as temporary:
        try:
            for name, data in content.items():
                path = Path(temporary) / name
                with path.open("xb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                path.chmod(0o444)
            for name in content:
                os.link(Path(temporary) / name, output_dir / name)
                created.append(name)
            fd = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except BaseException:
            for name in created:
                (output_dir / name).unlink()
            raise


def verify(output_dir: Path, content: dict[str, bytes]) -> None:
    for name, expected in content.items():
        if _read(output_dir / name) != expected:
            raise ValueError(f"Recomputed review differs: {name}")


def _output_directory(path: Path | None, root: Path, *, analyzing: bool) -> Path:
    output = REVIEW_DIR if path is None else path.resolve()
    if output.is_relative_to(root.parent) and not output.is_relative_to(REVIEW_DIR):
        raise ValueError("Output must not modify another repository location/stage")
    if analyzing and not output.is_relative_to(REVIEW_DIR) and output.exists() and any(output.iterdir()):
        raise ValueError("External rehearsal output directory must be empty")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--analyze", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, default=REVIEW_DIR.parent)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if (not sys.flags.isolated or not sys.dont_write_bytecode or
            Path(sys.prefix).resolve() != (root / ".venv").resolve() or
            sys.version_info[:3] != (3, 13, 13)):
        parser.error("Use the pinned experiment .venv/bin/python -I -B (Python 3.13.13)")
    try:
        output = _output_directory(args.output_dir, root, analyzing=args.analyze)
        if args.analyze and any(os.path.lexists(output / name) for name in ("result.json", "summary.md")):
            raise FileExistsError("Review outputs already exist; use --verify")
        content = documents(compute(root))
        if args.analyze:
            publish(output, content)
        else:
            verify(output, content)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Review stopped: {error}\n")
    print(f"{'Created' if args.analyze else 'Verified unchanged'} review: {output}")


if __name__ == "__main__":
    main()
