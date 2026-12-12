"""Authenticated offline letter-counterbalance review; no generation or scoring.

Use the experiment's .venv/bin/python -I -B with this script's absolute path.
--analyze creates result.json and summary.md once; --verify reauthenticates,
recomputes and byte-compares without writing. Main alone publishes real results.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys

REVIEW_DIR = Path(__file__).resolve().parent
ANALYSIS_SHA256 = "8b8c5299080b80b84de91fb319721c0072694c947c041043a216e909728e7d70"
PROTOCOL_SHA256 = "f5d6e68f9c0a3eac9f7c57f5238f1c347d412c98a0f00aaca247dd4e0e05799e"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
REQUIREMENTS_SHA256 = "f98f7ab21458fd8127f31c8057944ce0525f41acb40c0c3164a4acffd7aacf78"
PUBLICATION_SHA256 = "f24bb751248359550054ac2f8c047535a575677220c3440e0e23bb0722628d9f"
PUBLICATION_PATH = "length-matched-control-review-v1/review.py"
OUTPUT_NAMES = ("result.json", "summary.md")
SOURCE_NAMES = ("review.py", "contexts_intake.py", "return_intake.py")
LABELS = {
    "R_first_A": "R first, KEEP=A (historical AB)",
    "R_second_B": "R second, KEEP=B (historical AB)",
    "R_first_B": "R first, KEEP=B (new BA)",
    "R_second_A": "R second, KEEP=A (new BA)",
    "grand_mean_R": "Grand mean R",
    "H_AB": "H_AB: historical diagonal",
    "H_BA": "H_BA: new BA diagonal",
    "position_main_effect": "Position: second minus first, averaged over KEEP letters",
    "label_main_effect": "Letter: KEEP=B minus KEEP=A, averaged over positions",
    "position_letter_interaction": "Position × letter interaction",
    "position_at_A": "Position simple effect at KEEP=A",
    "position_at_B": "Position simple effect at KEEP=B",
    "letter_at_first": "Letter simple effect at first position",
    "letter_at_second": "Letter simple effect at second position",
}


def _read(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"Not a regular file: {path.name}")
        return handle.read()


def _authenticated(path: Path, expected: str) -> bytes:
    source = _read(path)
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"Authenticated source changed: {path.name}")
    return source


def _module(name: str, path: Path, source: bytes):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    return module


def _publication(root: Path):
    """Reuse only authenticated create-only publication and read-only verification."""
    path = root / PUBLICATION_PATH
    return _module("_letter_review_publication", path, _authenticated(path, PUBLICATION_SHA256))


def _load_estimator(root: Path):
    stage = root / "letter-counterbalance-v1"
    source = _authenticated(stage / "analysis_plan.py", ANALYSIS_SHA256)
    _authenticated(stage / "PROTOCOL.md", PROTOCOL_SHA256)
    _authenticated(root / "requirements.txt", REQUIREMENTS_SHA256)
    # The frozen callable imports only NumPy and standard-library modules and
    # independently refuses any NumPy version other than the mandated 2.5.4.
    return _module("_letter_review_frozen_analysis", stage / "analysis_plan.py", source)


def factorial_coverage(analysis: dict) -> dict:
    """Distinguish missing from present-invalid, retaining the independent roster."""
    counts = analysis["input_counts"]
    affected = {status: {"pairs": set(), "problems": set()}
                for status in ("missing", "invalid")}
    # The grand mean requires every factorial cell. Other effects may have
    # narrower coverage, which remains separately visible in the locked output.
    for pair in analysis["effects"]["grand_mean_R"]["missing_pairs"]:
        for cell in pair["cells"]:
            status = affected[cell["status"]]
            status["pairs"].add((pair["problem_id"], pair["b_id"]))
            status["problems"].add(pair["problem_id"])
    return {
        **counts,
        "missing_pairs": len(affected["missing"]["pairs"]),
        "missing_problems": len(affected["missing"]["problems"]),
        "invalid_pairs": len(affected["invalid"]["pairs"]),
        "invalid_problems": len(affected["invalid"]["problems"]),
        "counting_note": "Missing and invalid affected pair/problem sets can overlap; neither changes the planned denominator.",
    }


def make_result(contexts: dict, returned: dict, estimator, source_pins: dict) -> dict:
    # Authentication and complete source binding belong to the two independent
    # binders. Do not guess names inside their sanitized QA/provenance objects.
    analysis = estimator.analyze(contexts["pairs"], contexts["historical_cells"],
                                 returned["swapped_cells"], dataset_sha256=DATASET_SHA256)
    return {
        "schema": "letter-counterbalance-review-v1",
        "analysis": analysis,
        "planned_pairs": [{"problem_id": pair["problem_id"], "b_id": pair["b_id"]}
                          for pair in contexts["pairs"]],
        "factorial_coverage": factorial_coverage(analysis),
        "qa": {"contexts_intake": contexts["qa"], "return_intake": returned["qa"]},
        "provenance": {"contexts_intake": contexts["provenance"],
                       "return_intake": returned["provenance"]},
        "cost": returned["cost"],
        "review_metadata": {
            "python": ".".join(map(str, sys.version_info[:3])),
            "estimator_sha256": ANALYSIS_SHA256,
            "protocol_sha256": PROTOCOL_SHA256,
            "requirements_sha256": REQUIREMENTS_SHA256,
            "predecessor_dataset_sha256": DATASET_SHA256,
            "publication_helper": {"path": PUBLICATION_PATH, "sha256": PUBLICATION_SHA256},
            "outcome_scope": "Known selected panel; historical AB controls reused, only BA arms newly measured; diagnostics are not scientific cells.",
            "local_execution": "Offline authentication and pure NumPy analysis; no model, grading, inference or new scores.",
        },
        "review_sources_sha256": source_pins,
    }


def compute(root: Path) -> dict:
    estimator = _load_estimator(root)
    sources = {name: _read(REVIEW_DIR / name) for name in SOURCE_NAMES}
    contexts_intake = _module("_letter_review_contexts_intake", REVIEW_DIR / "contexts_intake.py",
                              sources["contexts_intake.py"])
    return_intake = _module("_letter_review_return_intake", REVIEW_DIR / "return_intake.py",
                            sources["return_intake.py"])
    contexts = contexts_intake.load(root)
    returned = return_intake.load(root, contexts)
    return make_result(contexts, returned, estimator,
                       {name: hashlib.sha256(source).hexdigest() for name, source in sources.items()})


def _number(value):
    return "unmeasured/undefined" if value is None else f"{value:.6f}"


def _interval(effect):
    ci = effect["ci95"]
    return (f"[{ci[0]:.6f}, {ci[1]:.6f}]" if ci is not None
            else f"suppressed: {effect['ci_reason']}")


def _direction(primary):
    return {
        "positive": "H_BA's nominal 95% CI is strictly above zero: positive direction, net position-dominant under the signed definitions.",
        "negative": "H_BA's nominal 95% CI is strictly below zero: negative direction, net letter-B-dominant under the signed definitions.",
        "inconclusive": "H_BA's direction is inconclusive: its nominal 95% CI touches or crosses zero.",
        "undefined": "H_BA's direction is undefined because its interval is unavailable.",
    }[primary["direction"]]


def _magnitude(primary):
    return {
        "practically_equivalent_difference_only": "H_BA's entire nominal 95% CI lies strictly inside (-0.20, +0.20) log-odds: practical equivalence of this diagonal difference only, not absence of component effects or interaction.",
        "meaningfully_positive": "H_BA's entire nominal 95% CI exceeds +0.20 log-odds: meaningfully positive under the frozen practical bound.",
        "meaningfully_negative": "H_BA's entire nominal 95% CI is below -0.20 log-odds: meaningfully negative under the frozen practical bound.",
        "magnitude_inconclusive": "H_BA's practical magnitude is inconclusive: its interval meets none of the strict practical criteria; this is not evidence of equality.",
        "undefined": "H_BA's practical magnitude is undefined because its interval is unavailable; this is not practical equivalence.",
    }[primary["magnitude"]]


def _money(value):
    return "unmeasured/unknown" if value is None else f"{float(value):.2f}"


def _drift(value):
    return "unmeasured/undefined" if value is None else f"{value:.9g}"


def summary(result: dict) -> str:
    analysis = result["analysis"]
    effects = analysis["effects"]
    primary = effects["H_BA"]
    contexts_qa, return_qa = result["qa"]["contexts_intake"], result["qa"]["return_intake"]
    attrition, coverage, cost = contexts_qa["attrition"], result["factorial_coverage"], result["cost"]
    lines = [
        "# Letter counterbalance: conditional offline review", "",
        "## Sole new primary: H_BA", "",
        f"H_BA = {_number(primary['point'])} signed KEEP log-odds; nominal 95% CI {_interval(primary)}.",
        _direction(primary), _magnitude(primary),
        "Direction and magnitude are separate strict decisions for H_BA only. An interval touching zero is direction-inconclusive; touching either ±0.20 practical bound cannot establish equivalence or the corresponding meaningful magnitude. Bounds are log-odds, not percentage points. No formal secondary test is performed.",
        "Positive H_BA compares the signed position and letter components, not their absolute magnitudes. Neither sign identifies a pure, exclusive or causal mechanism. Practical equivalence of this difference does not show small components, absent interaction or equal mechanisms; imprecision is not evidence of equality.", "",
        "## All 14 frozen estimates and nominal intervals", "",
        "Each R is (native_full − neutral_full) − (native_matched − neutral_matched), using the corresponding _ba arms for BA. Raw full-vocabulary log probabilities determine L = log P(KEEP) − log P(SWITCH), not a generated choice, percentage or raw A preference. Physical order never means alphabetical order.",
        "AB cur_first: KEEP=A, SWITCH=B; AB alt_first: KEEP=B, SWITCH=A. BA cur_first: KEEP=B, SWITCH=A; BA alt_first: KEEP=A, SWITCH=B. R subscripts denote physical KEEP position and KEEP letter.",
        "All points and intervals below are in signed KEEP log-odds units. Nonprimary intervals are nominal descriptive intervals only; they are not multiplicity-adjusted claims or additional confirmatory tests.", "",
        "| Estimand | Frozen role | Point | Nominal 95% CI / suppression reason | Complete / planned pairs | Complete / planned problems | Valid / planned draws |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for name, effect in effects.items():
        lines.append(f"| {LABELS[name]} | {effect['role']} | {_number(effect['point'])} | {_interval(effect)} | "
                     f"{effect['n_complete_pairs']}/{effect['n_planned_pairs']} | "
                     f"{effect['n_complete_problems']}/{effect['n_planned_problems']} | "
                     f"{effect['n_valid']}/{effect['n_draws']} |")
    lines.append("")
    for name, effect in effects.items():
        if effect["point_reason"] is not None:
            lines.append(f"{name} point undefined: {effect['point_reason']}.")
    lines += ["", "Displayed estimates are rounded to six decimals; decisions use unrounded frozen-estimator values retained in result.json. Full definitions are retained there. Never add or subtract interval endpoints: every interval is computed directly from the shared draws.", "",
              "## Observed diagonals and possible differing simple effects", "",
              f"Recomputed historical H_AB = R_second,B − R_first,A = {_number(effects['H_AB']['point'])}; new H_BA = R_second,A − R_first,B = {_number(primary['point'])} log-odds. The previously known rounded H_AB is context, not a fixed replacement for the authenticated raw AB recomputation.",
              f"H_AB = position + letter and H_BA = position − letter: position = {_number(effects['position_main_effect']['point'])}, letter = {_number(effects['label_main_effect']['point'])} log-odds. Grand mean R = {_number(effects['grand_mean_R']['point'])}. These are conditional algebraic descriptions, not separately randomized causes.",
              f"Position simple effects (second minus first) are {_number(effects['position_at_A']['point'])} at KEEP=A and {_number(effects['position_at_B']['point'])} at KEEP=B; letter simple effects (B minus A) are {_number(effects['letter_at_first']['point'])} at first and {_number(effects['letter_at_second']['point'])} at second position. Their difference (position at B minus position at A, equivalently letter at second minus letter at first) is the interaction {_number(effects['position_letter_interaction']['point'])} log-odds.",
              "Simple effects can differ, reinforce, oppose or cancel; both diagonals can even be zero despite interaction. A positive pure second-position pattern would persist across diagonals, while a positive pure B-label pattern would flip, but mixed and interacting patterns can yield the same diagonal. No pure-pattern classification or formal companion test follows from these descriptive estimates.", "",
              "## Planned cohort, original selection and missingness", "",
              f"Original attrition: {attrition['attempted']} attempted hard problems → {attrition['partials']} strict partials → {attrition['bracketed']} bracketed problems, with {attrition['pairs']} selected pairs.",
              "The independent frozen reduced-panel roster is 29 problems / 126 pairs, with 1,008 historical AB and 1,008 new BA scientific cells (2,016 total): four required arms × two physical orders × two layouts per pair. Diagnostics and the old final-code/short arms are not factorial observations or extra clusters. The contexts binder authenticates unchanged panel and original grade/code/margin/selection lineage; the complete original attrition and reduced-panel integrity records remain under qa.contexts_intake in result.json.",
              "Original selection conditioned on successful construction, finite-suite grades, bracketing and the selected candidate pool. This is not a newly sampled independent cohort. No new pairs, exclusion, promotion, top-up, quality/length screen or available-case roster is permitted.",
              f"Factorial cells: {coverage['present']}/{coverage['expected']} present, {coverage['valid']} valid, {coverage['missing']} missing and {coverage['invalid']} present-invalid. Complete pairs {coverage['n_complete_pairs']}/{coverage['n_planned_pairs']}; complete problems {coverage['n_complete_problems']}/{coverage['n_planned_problems']}. Missing cells affect {coverage['missing_pairs']} pairs / {coverage['missing_problems']} problems; invalid cells affect {coverage['invalid_pairs']} pairs / {coverage['invalid_problems']} problems (affected sets may overlap).",
              "All frozen selected pairs are averaged within each problem, then all 29 problems equally; neither pairs nor orders are independent bootstrap clusters. Affected full-planned-panel points and intervals remain undefined even if many draws avoid affected problems. No imputation, denominator change or available-case reweighting is allowed; unaffected contrasts are not substitutes for the primary. Per-estimate coverage, suppression reasons and affected identities remain in result.json.", ""]
    bootstrap = analysis["design"]["bootstrap"]
    lines += ["## One shared whole-problem bootstrap", "",
              f"NumPy {bootstrap['numpy_version']}; original dataset digest `{DATASET_SHA256}`; seed namespace `{bootstrap['seed_namespace']}`, seed {bootstrap['seed']}; exactly {bootstrap['n_draws']} draws of {bootstrap['sample_size']} whole problems with replacement. Start from lexicographically sorted string IDs, retain sampled multiplicity and sort for stable arithmetic. Every pair/arm/order/layout/contrast travels jointly through this schedule.",
              f"A valid draw requires finite complete values and ≥{bootstrap['minimum_distinct_original_clusters']} distinct original contributing problems. A nominal 95% percentile CI requires a defined complete planned point and ≥{bootstrap['minimum_valid_draws']} valid draws; percentiles [2.5, 97.5], method='linear'. No alternate seed, extra draws or formal secondary test is used.", "",
              "## Authenticated historical inputs and structural audit", "",
              f"Audited BA contexts: {contexts_qa['n_audited_contexts']}; structural marker edits per context: {contexts_qa['n_structural_edits_per_context']}; total scientific context tokens: {contexts_qa['total_scientific_tokens']}. History-token counts and offsets unchanged: {str(contexts_qa['history_tokens_offsets_unchanged']).lower()}.",
              "The contexts binder authenticates both original parents and complete raw AB returns, original grades/codes/margins and physical identities, the unchanged panel, and frozen parent/BA context bijections. Only four structural markers change A,B,A,B → B,A,B,A; code/evidence physical order, histories, wrappers, suffixes and the instruction `Answer with a single letter: A or B.` remain unchanged.",
              "The exact tokenizer/chat-template audit binds byte/token offsets, old/new token IDs and commitments, equal history/total token counts and exactly four changed prompt-token positions. Structural marker tokens are not confused with one-token answer continuations. The AB/BA physical KEEP/SWITCH mapping above is independently authenticated. Exact tokens and positions do not establish semantic, salience, attention or canonical-layout equivalence.", "",
              "## New diagnostic calibration and BA return integrity", "",
              "The fixed pre-science sequence is 2 bridge_sanity, 2 swapped_sanity, 16 historical_bridges, 16 BA extrema and 2 repeats: 38 diagnostics, then 1,008 scientific forwards (1,046 total). Historical bridges select (n_tokens, problem_id, b_id) minima/maxima per arm/order without inspecting outcomes. Repeats select the longest existing BA extremum per physical order with the frozen tie-break. Extrema are remeasured in science, never substituted for cells.",
              "Unchanged sanity and historical bridges constrain both raw A/B absolute drifts to ≤1e-5; unchanged and swapped sanity require SWITCH probability ≥0.9 under their own maps. There is no AB/BA numerical-equality bridge. Repeats require both raw drifts ≤1e-5. BA extrema require finite values and exact identity/numerical policy, never preference gates. Every diagnostic must pass before science; no retry, resume, alternative session or comparator substitution is permitted.",
              "Returned diagnostic counts: " + ", ".join(f"{name}={count}" for name, count in sorted(return_qa["diagnostic_counts"].items())) + ".",
              f"Maximum raw A/B bridge drift: {_drift(return_qa['max_bridge_drift'])}; repeat drift: {_drift(return_qa['max_repeat_drift'])}. Swapped-sanity SWITCH probabilities (cur_first, alt_first): " + ", ".join(_drift(value) for value in return_qa["swapped_sanity_switch"]) + ".",
              "The complete authenticated diagnostic selection/status, numerical/runtime identity and operational completion records are retained under qa.return_intake and provenance.return_intake. They are calibration/QA, separate from both historical AB and new BA science, not scientific observations or extra formal tests.", "",
              "## Spending, limits and lifecycle status", "",
              f"Authorized budget: USD {_money(cost['budget_usd'])}; estimated spending through unmount: USD {_money(cost['estimated_usd_through_unmount'])}. Provider state: {cost['provider_state']}.",
              "The full sanitized cost record in result.json retains the supplied accrued/rate/deadline/accounting and unmount evidence. A budget is a limit, not observed spend; absent or continuing charges are not zero. The authorized job is at most 75 minutes including cleanup/export and must end at least ten minutes before its absolute provider-stop deadline.",
              "The owner reports detached/hibernated state. No provider invoice is available; actual provider billing stop, stop timestamp and final all-in spend are independently unverified. Local export, process cleanup and unmount do not establish provider shutdown or stop billing. Setup/loading, idle time, transfers, storage and IP charges may remain outside a runtime estimate.", "",
              "## Comparability and interpretation limits", "",
              "Historical AB outcomes, new diagnostic calibration and new BA scientific results are distinct. This is a known-panel conditional follow-up, not an independent replication or fresh behavioral study; historical H_AB was already known. Historical AB versus new BA is confounded with session, and BA uses a noncanonical B-before-A presentation. Order mixing and the A-or-B answer cue are held constant. Bridges bound selected numerical hardware/runtime drift; they do not randomize sessions or establish semantic invariance, prompt equivalence, canonical-layout comparability or other generalization.",
              "Main effects, interaction and simple effects are algebraic descriptions conditional on these contexts and comparability assumptions, not isolated causal position/letter effects. Same-family construction/evaluation, B-source style, original finite-suite selection and possible training exposure remain. Finite-suite equality is not semantic equivalence. Full authentic versus matched synthetic histories differ in semantics, wrappers, salience, code duplication/recency and attention; exact length and four-marker control do not remove these differences.",
              "Token log-odds are not generated decisions, downstream behavior or human ownership. Neither H_BA's sign, passing bridges, a component estimate nor practical equivalence of this diagonal difference licenses a pure/exclusive mechanism, causal author-bias, independent-replication or universal IKEA-effect claim. No outcome automatically authorizes a new panel, arm, control, analysis, paid action or next stage.", "",
              "## Authentication and reproducibility", "",
              f"Frozen estimator SHA-256: `{ANALYSIS_SHA256}`.",
              f"Frozen protocol SHA-256: `{PROTOCOL_SHA256}`.",
              f"Requirements SHA-256: `{REQUIREMENTS_SHA256}`.",
              f"Authenticated reusable publication helper: `{PUBLICATION_PATH}` SHA-256 `{PUBLICATION_SHA256}`.", ""]
    for name, digest in sorted(result["review_sources_sha256"].items()):
        lines.append(f"{name} SHA-256: `{digest}`.")
    lines += ["", "All stage, parent, panel, audit, return, approval, operational receipt and source commitments remain in the independently namespaced provenance/qa fields in result.json, without raw transcripts or scientific score rows. Only the authenticated frozen estimator supplies the 14 estimates and intervals; neither source namespace is merged or overwritten. This offline review does not load models, invoke a GPU or paid host, decode private tests, grade, generate solutions or measure new scores.",
              "Run the pinned experiment `.venv/bin/python -I -B` with this script's absolute path and `--analyze` to create result.json and summary.md once; `--output-dir` must remain under this review directory without symlinks. Main alone publishes real outcomes. `--verify` reauthenticates, recomputes and compares both exact byte strings without writes. Existing/partial outputs are never replaced or repaired; no wall-clock timestamp or output path enters the documents.", ""]
    return "\n".join(lines)


def documents(result: dict) -> dict[str, bytes]:
    return {"result.json": (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                                      allow_nan=False) + "\n").encode(),
            "summary.md": summary(result).encode()}


def _output_directory(path: Path | None, *, analyzing: bool) -> Path:
    output = REVIEW_DIR if path is None else path.absolute()
    resolved = output.resolve()
    if (not resolved.is_relative_to(REVIEW_DIR)
            or any(part.is_symlink() for part in (output, *output.parents))):
        raise ValueError("Output must remain inside this review directory without symlinks")
    if analyzing and resolved.exists() and not resolved.is_dir():
        raise ValueError("Output must be a directory")
    return resolved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--analyze", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, default=REVIEW_DIR.parent)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if (not sys.flags.isolated or not sys.dont_write_bytecode
            or Path(sys.prefix).resolve() != (root / ".venv").resolve()
            or sys.version_info[:3] != (3, 13, 13)):
        parser.error("Use the pinned experiment .venv/bin/python -I -B (Python 3.13.13)")
    try:
        output = _output_directory(args.output_dir, analyzing=args.analyze)
        if args.analyze and any(os.path.lexists(output / name) for name in OUTPUT_NAMES):
            raise FileExistsError("Review outputs already exist; use --verify")
        publication = _publication(root)
        content = documents(compute(root))
        if args.analyze:
            publication.publish(output, content)
        else:
            publication.verify(output, content)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Review stopped: {error}\n")
    print(f"{'Created' if args.analyze else 'Verified unchanged'} review: {output}")


if __name__ == "__main__":
    main()
