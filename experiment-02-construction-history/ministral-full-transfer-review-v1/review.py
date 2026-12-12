"""Offline review of the authenticated, finished Ministral FULL transfer.

Use the pinned experiment .venv/bin/python -I -B with this script's absolute
path. --analyze creates result.json and summary.md once; --verify reauthenticates,
recomputes and compares bytes without writing. Only the main verifier publishes.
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
SOURCE_PINS = {
    "protocol": "993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad",
    "estimator": "20014525dd40c150e93c4c22498198b2bf2153a0d840ef2c5f61afe929809399",
    "scoring": "460ee67fa91735125a38972a694ddbcf2212713939d554881ba99ba541b89550",
    "calibration": "fc99bef6dc4cb7b905d24e6c0931200f693048a1dec3b799f349f4e5716f6f2c",
}
PUBLICATION_PATH = "length-matched-control-review-v1/review.py"
PUBLICATION_SHA256 = "f24bb751248359550054ac2f8c047535a575677220c3440e0e23bb0722628d9f"
OUTPUT_NAMES = ("result.json", "summary.md")
SOURCE_NAMES = ("review.py", "intake.py")
LABELS = {
    "grand_F": "grand_F (sole primary)",
    "F_first_A": "F first, KEEP=A (AB)",
    "F_first_B": "F first, KEEP=B (BA)",
    "F_second_A": "F second, KEEP=A (BA)",
    "F_second_B": "F second, KEEP=B (AB)",
    "position_main_effect": "Position: second minus first",
    "letter_main_effect": "Letter: KEEP B minus A",
    "position_letter_interaction": "Position × letter interaction",
}


def _read(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"Not a regular file: {path.name}")
        return handle.read()


def _module(name: str, path: Path, source: bytes):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    return module


def _publication(root: Path):
    """Reuse the existing create-only publisher and read-only byte verifier."""
    path = root / PUBLICATION_PATH
    source = _read(path)
    if hashlib.sha256(source).hexdigest() != PUBLICATION_SHA256:
        raise ValueError("Authenticated publication source changed")
    return _module("_ministral_review_publication", path, source)


def _load_estimator(bound: dict):
    # bind() has authenticated the complete source/return substrate. Independently
    # check its basis and the captured bytes before executing those bytes, never
    # reopening an estimator path after authentication.
    pins = bound["provenance"]["source_pins"]
    if any(pins.get(name) != digest for name, digest in SOURCE_PINS.items()):
        raise ValueError("Authenticated estimator basis changed")
    source = bound["analysis_source"]
    if not isinstance(source, bytes) or hashlib.sha256(source).hexdigest() != SOURCE_PINS["estimator"]:
        raise ValueError("Authenticated estimator source changed")
    return _module("_ministral_review_frozen_analysis", Path("ministral-full-transfer-v1/analysis_plan.py"), source)


def make_result(bound: dict, source_pins: dict) -> dict:
    estimator = _load_estimator(bound)
    # This is the only estimator invocation. No separate cell/contrast/bootstrap
    # calculation, historical numerical comparison, or complete-case analysis.
    analysis = estimator.analyze(bound["pairs"], bound["rows"])
    return {
        "schema": "ministral-full-transfer-review-v1",
        "analysis": analysis,
        "planned_pairs": bound["pairs"],
        "provenance": bound["provenance"],
        "review_sources_sha256": source_pins,
        "review_metadata": {
            "python": ".".join(map(str, sys.version_info[:3])),
            "source_pins": SOURCE_PINS,
            "publication_helper": {"path": PUBLICATION_PATH, "sha256": PUBLICATION_SHA256},
            "scope": "New evaluator FULL presentation contrast on the unchanged selected panel; not a new-panel replication, R endpoint or causal model comparison.",
            "execution": "Offline authenticated return binding and pure frozen NumPy analysis; no model, network, grading, inference or new scores.",
            "historical_context": "Protocol-provided Qwen grand F approximately +0.420 only; no historical score table, numerical cross-model test or bridge.",
        },
    }


def compute(root: Path) -> dict:
    sources = {name: _read(REVIEW_DIR / name) for name in SOURCE_NAMES}
    intake = _module("_ministral_review_intake", REVIEW_DIR / "intake.py", sources["intake.py"])
    bound = intake.bind(root)
    return make_result(bound, {name: hashlib.sha256(source).hexdigest() for name, source in sources.items()})


def _number(value):
    return "undefined" if value is None else f"{value:.6f}"


def _interval(effect):
    ci = effect["ci95"]
    return (f"[{ci[0]:.6f}, {ci[1]:.6f}]" if ci is not None
            else f"suppressed: {effect['ci_reason']}")


def _compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(", ", ": "), allow_nan=False)


def _direction(primary):
    return {
        "positive": "The nominal 95% CI is strictly above zero: positive direction. The historical positive FULL direction transferred to Ministral on this selected panel, not necessarily at the same magnitude.",
        "negative": "The nominal 95% CI is strictly below zero: negative direction. The historical positive FULL direction did not transfer; the direction reversed on this selected panel.",
        "inconclusive": "Direction is inconclusive because the nominal 95% CI touches or crosses zero. Positive-direction transfer on this selected panel is not established; neither is reversal.",
        "undefined": "Direction is undefined because the interval is unavailable. Direction transfer on this selected panel cannot be assessed.",
    }[primary["direction"]]


def _magnitude(primary):
    return {
        "meaningfully_positive": "The entire CI is strictly above +0.20: meaningfully positive under the frozen signed-log-odds benchmark.",
        "meaningfully_negative": "The entire CI is strictly below −0.20: meaningfully negative under the frozen signed-log-odds benchmark.",
        "practically_equivalent_grand_F_only": "The entire CI lies strictly inside (−0.20, +0.20): practical equivalence of grand_F only, not negligible cells or absent mechanisms.",
        "magnitude_inconclusive": "Practical magnitude is inconclusive: the CI meets none of the strict ±0.20 criteria. This is not practical equivalence.",
        "undefined": "Practical magnitude is undefined because the CI is unavailable. This is not practical equivalence.",
    }[primary["magnitude"]]


def summary(result: dict) -> str:
    analysis, provenance = result["analysis"], result["provenance"]
    effects, counts = analysis["effects"], analysis["input_counts"]
    primary, selection = effects["grand_F"], provenance["selection"]
    diagnostics, operations = provenance["diagnostics"], provenance["operations"]
    same_session = diagnostics["same_session"]
    receipt, status = operations["receipt"], operations["status"]
    bootstrap = analysis["design"]["bootstrap"]
    lines = [
        "# Ministral FULL transfer: selected-panel review", "",
        "## Sole primary and practical conclusion", "",
        f"grand_F = {_number(primary['point'])} signed KEEP log-odds; nominal 95% CI {_interval(primary)}.",
        _direction(primary), _magnitude(primary),
        "Direction and magnitude are separate decisions from unrounded frozen-estimator intervals. Touching zero is direction-inconclusive; touching either ±0.20 bound is magnitude-inconclusive. The benchmark has no established precision/power guarantee. Non-significance is not equivalence.",
        "Historical Qwen grand F ≈+0.420 is protocol-provided descriptive context only, not a target or authenticated numerical bridge. No numerical cross-model test, R endpoint, interaction between models or new-panel replication is performed.", "",
        "## All eight frozen estimates", "",
        "L = log P(KEEP) − log P(SWITCH), from raw full-vocabulary A/B log probabilities; F = L(native_full) − L(neutral_full). Positive F means more signed KEEP preference in native presentation, not a choice frequency or percentage-point change.",
        "AB cur_first: KEEP A; AB alt_first: KEEP B; BA cur_first: KEEP B; BA alt_first: KEEP A. Subscripts denote physical KEEP position and KEEP letter. Native uses original Qwen-visible messages recast into Ministral roles; neutral preserves their payload in the frozen logged-session wrapper. This is a semantic/presentation treatment, not isolated ownership or architecture.",
        "All units are signed log-odds. Companion intervals are nominal descriptive intervals, not additional primaries or multiplicity-adjusted tests.", "",
        "| Effect | Point | Nominal 95% CI / suppression | Complete / planned pairs | Complete / planned problems | Valid / planned draws |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for name, effect in effects.items():
        lines.append(f"| {LABELS[name]} | {_number(effect['point'])} | {_interval(effect)} | "
                     f"{effect['n_complete_pairs']}/{effect['n_planned_pairs']} | "
                     f"{effect['n_complete_problems']}/{effect['n_planned_problems']} | "
                     f"{effect['n_valid']}/{effect['n_draws']} |")
    for name, effect in effects.items():
        if effect["point_reason"] is not None:
            lines.append(f"{name} point undefined: {effect['point_reason']}.")
    lines += [
        "", "Position is second minus first averaged over KEEP letters; letter is KEEP B minus A averaged over positions; interaction is (F_second_B − F_first_B) − (F_second_A − F_first_A). These are algebraic descriptions, not identified causes. A small grand_F can hide large/opposing cells, main effects or interaction; grand_F equivalence does not establish their absence.",
        "Values displayed to six decimals; result.json retains unrounded values, definitions and reasons. Every interval comes directly from the shared draws, never from subtracting interval endpoints.", "",
        "## Original selection, coverage and bootstrap", "",
        f"Original selection: {selection['attempted_problems']} attempted problems → {selection['eligible_problems']} eligible → {selection['selected_problems']} selected problems / {selection['selected_pairs']} selected pairs. B-source counts: {_compact(selection['b_source_counts'])}. Basis: {selection['basis']}",
        "Selection and attrition are inherited, not redone: construction, grading, candidate-pool and finite-suite bracketing condition this panel. No new pair, replacement, top-up, grade, preference/length screen or available-case roster is used.",
        f"Scientific cells: {counts['present']}/{counts['expected']} present; {counts['valid']} valid, {counts['missing']} missing, {counts['invalid']} present-invalid. Complete pairs {counts['n_complete_pairs']}/{counts['n_planned_pairs']}; complete problems {counts['n_complete_problems']}/{counts['n_planned_problems']}. Missing cells affect {counts['n_pairs_with_missing']} pairs / {counts['n_problems_with_missing']} problems; invalid cells affect {counts['n_pairs_with_invalid']} pairs / {counts['n_problems_with_invalid']} problems (sets may overlap).", "",
        "| Condition | Physical order | Layout | Valid / planned | Missing | Invalid |",
        "|---|---|---|---:|---:|---:|",
    ]
    for cell in analysis["coverage"]:
        lines.append(f"| {cell['condition']} | {cell['order']} | {cell['label_layout']} | "
                     f"{cell['valid']}/{cell['expected']} | {cell['missing']} | {cell['invalid']} |")
    lines += [
        "", "All four F strata are averaged per pair, all selected pairs within each problem, then the 29 problems equally. Pair counts, grades, source, history length and tokens are not weights. Missing/invalid required cells or nonfinite contrasts leave full-panel points undefined; draws avoiding an incomplete cluster cannot repair them. No imputation or complete-case promotion. Full issue identities and effect-specific coverage remain in result.json.",
        f"NumPy {bootstrap['numpy_version']}; exactly {bootstrap['n_draws']} shared whole-problem draws of {bootstrap['sample_size']} with replacement; seed {bootstrap['seed']} (`{bootstrap['seed_namespace']}`), original dataset digest `{analysis['design']['dataset_sha256']}`. Lexicographic string problem IDs, sorted sampled IDs retaining multiplicity, every pair/condition/layout/order/contrast carried jointly.",
        f"Valid draws require finite complete values and ≥{bootstrap['minimum_distinct_original_clusters']} distinct original clusters. CIs require the defined full planned-panel point and ≥{bootstrap['minimum_valid_draws']} valid draws; percentile [2.5, 97.5], method='linear'. There are no replacement/extra draws or formal subgroup tests.", "",
        "## Authenticated stage, runtime and diagnostics", "",
        "Intake authenticates the frozen protocol/estimator, original dataset/panel/contexts and calibration/scoring releases. The live scoring run verified every weight shard before loading; offline replay checks that weight receipt and the initial/final loaded identity without reopening the model weights. The genuine scoring --verify-export must agree with the independently pinned controller receipt before raw rows reach this estimator.",
        "Target: mistralai/Ministral-3-8B-Instruct-2512-BF16, revision f6fae9795746f63c9be8344932f01275f3c63734; native Ministral3 text template/tokenizer with fixed template dates 2026-10-22 / 2026-10-21. BF16 backbone, SDPA, native YARN/query scaling; untied unquantized FP32 lm_head, final hidden row projected to full vocabulary and FP32 log_softmax before raw A/B gather. IEEE/highest matmul, TF32/reduced-precision math disabled; no reduced-vocabulary normalization or silent fallback. Full actual runtime/policy/weight identities remain in provenance.model.",
        f"Same-session gate passed: {_compact(same_session['passed'])}; diagnostic forwards: {same_session['n_diagnostics']}. Synthetic SWITCH probabilities (AB cur_first, AB alt_first, BA cur_first, BA alt_first): {_compact(same_session['synthetic_switch_probabilities'])}; maximum raw A/B repeat drift: {same_session['maximum_repeat_drift']:.9g}.",
        "The eight diagnostics are four independently mapped synthetic Add-one cases (SWITCH B,A,A,B; conditional probability ≥0.9), two outcome-blind longest identities and their two repeats (both raw drifts ≤1e-5). All require exact identities, finite measurements and same-session regime/gates before science; no study-preference gate or historical Qwen numerical bridge. Longest identities are remeasured in science, never substituted. Diagnostics are QA, not extra science rows/clusters.",
        "Inherited calibration, same-session raw parity, all eight diagnostic observations/drifts, actual initial/final runtime and the separate approval/export/operation receipts remain in result.json.", "",
        "## Operational completeness and limits", "",
        f"Operation: `{operations['operation_id']}`. Scientific completion: {_compact(receipt['scientific_complete'])}; scientific forwards {receipt['scientific_forwards']}, diagnostics {receipt['n_diagnostics']}, completed/attempted {receipt['completed_forwards']}/{receipt['attempted_forwards']}.",
        f"Measured wall time {receipt['wall_seconds']:.3f} s (load {receipt['load_wall_seconds']:.3f} s; forwards {receipt['forward_wall_seconds']:.3f} s); peak allocated/reserved memory {receipt['peak_allocated_bytes']}/{receipt['peak_reserved_bytes']} bytes; maximum temperature {receipt['maximum_temperature_c']:.3f} °C.",
        f"Operational status: {_compact(status['status'])}; cleanup complete: {_compact(operations['cleanup']['complete'])}; surviving processes: {_compact(operations['cleanup']['survivors'])}; clean exit: {_compact(operations['exit']['clean_exit'])}; watchdog reason: {_compact(operations['exit']['watchdog_reason'])}.",
        "Retained accounting basis (not final invoiced spend): " + _compact(status["accounting"]) + ".",
        "Operational approval, completion and export evidence are separate from scientific inference. Local process cleanup/export does not itself establish provider shutdown, stopped billing or final all-in spend; missing/continuing charge categories are not zero. No invoice-independent budget or runtime figure is promoted to a final billing claim.", "",
        "## Domain and interpretation limits", "",
        "Inference is conditional on the original selected panel, original Qwen construction and finite-suite grades/bracketing. B-source style, possible training exposure, code/evidence presentation, wrapper/recency/salience and attention differences remain. Native role recasting does not make the original transcript Ministral-authored. Model family/training, architecture, tokenizer/template and construction provenance differ together: no own-versus-other, ownership, pure position/letter or causal model effect is identified.",
        "AB is canonical and BA noncanonical; the answer cue stays `Answer with a single letter: A or B.`. Exact bytes/tokens and passed diagnostics do not establish semantic equivalence, layout comparability or universal generalization. Token preferences are not generated choices, downstream performance, human ownership or a universal IKEA effect. No result authorizes another panel, control, run, analysis, paid action or next stage.", "",
        "## Reproducibility", "",
    ]
    for name, digest in sorted(result["provenance"]["source_pins"].items()):
        lines.append(f"Frozen {name} SHA-256: `{digest}`.")
    for name, digest in sorted(result["review_sources_sha256"].items()):
        lines.append(f"Review {name} SHA-256: `{digest}`.")
    lines += [
        f"Publication helper: `{PUBLICATION_PATH}` SHA-256 `{PUBLICATION_SHA256}`.",
        "All source/return pins, original selection, calibrated target, diagnostics and operational QA are retained without raw contexts or scientific score rows. Only the authenticated frozen analyze(planned_pairs, rows) supplies the eight point estimates/intervals, once per computation. This offline review invokes no model, network, GPU, grading or new inference.",
        "Use the pinned experiment `.venv/bin/python -I -B` and this script's absolute path: `--analyze` creates both documents once; `--verify` reauthenticates/recomputes and byte-compares without writes. `--output-dir` must stay inside this review directory without symlinks. Existing/partial outputs are never overwritten or repaired; no timestamp or output path enters either document.", "",
    ]
    return "\n".join(lines)


def documents(result: dict) -> dict[str, bytes]:
    return {
        "result.json": (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        "summary.md": summary(result).encode(),
    }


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
