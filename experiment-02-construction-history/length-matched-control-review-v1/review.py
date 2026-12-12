"""Authenticated offline length-control review; no generation, grading or scoring.

Use the experiment's .venv/bin/python -I -B with this script's absolute path.
--analyze creates result.json and summary.md without replacement; --verify
recomputes and compares their exact bytes without writing. --output-dir must
remain in this review directory. Only the main verifier publishes real results.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile

REVIEW_DIR = Path(__file__).resolve().parent
ANALYSIS_SHA256 = "fa15342d4e7016c1d13fc67f3a89809d6a840f58182b3401d795ec3d70998781"
PROTOCOL_SHA256 = "32c2e3874118bfee77bb6896d8b6cd790c7b79210e645789222a72820f237ee2"
DATASET_SHA256 = "a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb"
REQUIREMENTS_SHA256 = "f98f7ab21458fd8127f31c8057944ce0525f41acb40c0c3164a4acffd7aacf78"
OUTPUT_NAMES = ("result.json", "summary.md")
LABELS = {
    "R": "R: full minus matched native–neutral contrast",
    "R_cur": "R cur-first",
    "R_alt": "R alt-first",
    "D_R": "D_R: R alt-first minus cur-first",
    "padded_minus_short": "P: matched minus short interaction",
    "padded_minus_short_cur": "P cur-first",
    "padded_minus_short_alt": "P alt-first",
    "D_padded_minus_short": "D_P: P alt-first minus cur-first",
    "I": "I: original full minus short interaction",
    "I_cur": "Original I cur-first",
    "I_alt": "Original I alt-first",
    "D": "D: original I alt-first minus cur-first",
    "full_gap": "F: full native minus neutral",
    "matched_gap": "M: matched native minus neutral",
    "short_gap": "S: short native minus neutral",
    "D_matched_gap": "M alt-first minus cur-first",
    "D_short_gap": "S alt-first minus cur-first",
    "native_padded_minus_short": "Native matched minus short (simple effect)",
    "neutral_padded_minus_short": "Neutral matched minus short (simple effect)",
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


def _load_estimator(root: Path):
    stage = root / "length-matched-control-v1"
    source = _authenticated(stage / "analysis_plan.py", ANALYSIS_SHA256)
    _authenticated(stage / "PROTOCOL.md", PROTOCOL_SHA256)
    _authenticated(root / "requirements.txt", REQUIREMENTS_SHA256)
    # This authenticated callable imports only NumPy and the standard library.
    return _module("_length_review_frozen_analysis", stage / "analysis_plan.py", source)


def _mean(values):
    if not values or any(value is None for value in values):
        return None
    try:
        value = math.fsum(value / len(values) for value in values)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def arm_levels(pairs: list[dict], historical: list[dict], matched: list[dict], estimator) -> list[dict]:
    """One descriptive table; no intervals, tests, subgrouping or available cases."""
    planned = defaultdict(list)
    for pair in pairs:
        planned[pair["problem_id"]].append(pair["b_id"])
    signed = {}
    for cells in (historical, matched):
        for row in cells:
            value, reason = estimator._signed_keep(row, row["order"])
            signed[(row["problem_id"], row["b_id"], row["condition"], row["order"])] = (
                value if reason is None else None)
    result = []
    for arm in estimator.ARMS:
        for order in estimator.ORDERS:
            problem_means, complete_pairs = [], 0
            for pid in sorted(planned):
                values = [signed.get((pid, bid, arm, order)) for bid in sorted(planned[pid])]
                complete_pairs += sum(value is not None for value in values)
                problem_means.append(_mean(values))
            result.append({"condition": arm, "order": order, "point": _mean(problem_means),
                           "n_complete_pairs": complete_pairs, "n_planned_pairs": len(pairs),
                           "n_complete_problems": sum(value is not None for value in problem_means),
                           "n_planned_problems": len(planned)})
    return result


def historical_points(analysis: dict, provenance: dict) -> dict:
    """Lineage comparison only; original intervals do not enter this analysis."""
    result = {}
    for current, original in (("I", "interaction"), ("D", "order_difference")):
        old = provenance["historical_review_effects"][original]["point"]
        new = analysis["effects"][current]["point"]
        result[current] = {
            "original_effect": original, "original_point": old, "current_point": new,
            "current_minus_original": None if old is None or new is None else new - old,
            "interval_comparability": "same historical point estimand; new prespecified joint draw schedule, not original CIs",
        }
    return result


def make_result(inputs: dict, estimator) -> dict:
    provenance = inputs["provenance"]
    if provenance["dataset_sha256"] != DATASET_SHA256:
        raise ValueError("Input dataset differs from the frozen predecessor")
    if provenance["estimator_sha256"] != ANALYSIS_SHA256:
        raise ValueError("Input estimator differs from the frozen length-control plan")
    analysis = estimator.analyze(inputs["pairs"], inputs["historical_cells"],
                                 inputs["matched_cells"], provenance["dataset_sha256"])
    # Retain the entire locked output, including all 19 intervals, roles, coverage,
    # suppression reasons and missing identities. Never publish raw scores/code.
    return {
        "schema": "length-matched-control-review-v1",
        "analysis": analysis,
        "planned_pairs": inputs["pairs"],
        "qa": inputs["qa"],
        "provenance": provenance,
        "cost": inputs["cost"],
        "descriptive": {
            "role": "secondary descriptive signed KEEP levels; no intervals or tests",
            "arm_levels": arm_levels(inputs["pairs"], inputs["historical_cells"],
                                     inputs["matched_cells"], estimator),
        },
        "historical_point_comparison": historical_points(analysis, provenance),
        "review_metadata": {
            "python": ".".join(map(str, sys.version_info[:3])),
            "estimator_sha256": ANALYSIS_SHA256,
            "protocol_sha256": PROTOCOL_SHA256,
            "requirements_sha256": REQUIREMENTS_SHA256,
            "outcome_scope": "known selected cohort; historical comparators reused, only matched arms newly scored",
            "local_execution": "offline authentication and pure NumPy analysis; no model, grading or new scores",
        },
        "review_sources_sha256": {
            name: hashlib.sha256(_read(REVIEW_DIR / name)).hexdigest()
            for name in ("review.py", "intake.py")
        },
    }


def compute(root: Path) -> dict:
    intake = _module("_length_review_intake", REVIEW_DIR / "intake.py", _read(REVIEW_DIR / "intake.py"))
    # The binder authenticates every source and numerical gate before any estimate.
    inputs = intake.load_inputs(root)
    return make_result(inputs, _load_estimator(root))


def _number(value):
    return "unmeasured/undefined" if value is None else f"{value:.6f}"


def _compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _interval(effect):
    ci = effect["ci95"]
    return (f"[{ci[0]:.6f}, {ci[1]:.6f}]" if ci is not None
            else f"suppressed: {effect['ci_reason']}")


def _direction(primary):
    return {
        "positive": "R is positive: full histories have a larger native-minus-neutral signed KEEP contrast than the matched synthetic histories (95% CI lower bound strictly > 0).",
        "negative": "R is negative: full histories have a smaller native-minus-neutral signed KEEP contrast than the matched synthetic histories (95% CI upper bound strictly < 0).",
        "inconclusive": "R's direction is inconclusive: its nominal 95% CI touches or crosses zero; the prespecified positive direction is not established.",
        "undefined": "R's direction is undefined because its interval is unavailable; the prespecified positive direction is not established.",
    }[primary["direction"]]


def _magnitude(primary):
    return {
        "practically_equivalent_for_this_control": "R's entire 95% CI lies strictly inside (-0.20, +0.20) log-odds: practical equivalence for this specified control only.",
        "meaningfully_positive": "R's entire 95% CI exceeds +0.20 log-odds: a meaningfully positive residual under the frozen practical bound.",
        "meaningfully_negative": "R's entire 95% CI is below -0.20 log-odds: a meaningfully negative residual under the frozen practical bound.",
        "magnitude_inconclusive": "R's practical magnitude is inconclusive: its CI meets none of the strict equivalence or meaningful-effect criteria; this is not evidence of equality.",
        "undefined": "R's practical magnitude is undefined because its interval is unavailable; this is not practical equivalence.",
    }[primary["magnitude"]]


def summary(result: dict) -> str:
    analysis, qa, cost = result["analysis"], result["qa"], result["cost"]
    effects, primary = analysis["effects"], analysis["effects"]["R"]
    lines = [
        "# Length-matched control: conditional offline review", "",
        "## Sole primary: residual R", "",
        f"R = {_number(primary['point'])} signed KEEP log-odds; nominal 95% CI {_interval(primary)}.",
        _direction(primary), _magnitude(primary),
        "Direction and magnitude are separate decisions. Zero and ±0.20 boundary touches do not pass the respective strict criteria. The ±0.20 bounds are log-odds, not percentage points, and apply only to R, not D_R or any companion.",
        "Positive R compares the native–neutral contrast under full versus matched histories; it does not mean either arm generally favors KEEP. A small R does not establish small common padded/history effects. No result here is causal proof or independent replication.", "",
        "## All 19 locked estimates and nominal intervals", "",
        "All points, contrasts and interval endpoints below are signed KEEP log-odds. Cur-first maps KEEP to A and SWITCH to B; alt-first maps KEEP to B and SWITCH to A. Raw full-vocabulary A/B log probabilities, not saved signed-only or rounded scores, determine these signs.", "",
        "| Estimand | Locked role | Point | Nominal 95% CI | Complete / planned pairs | Complete / planned problems | Valid / 2,000 draws |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    point_reasons = []
    for name, effect in effects.items():
        lines.append(f"| {LABELS[name]} | {effect['role']} | {_number(effect['point'])} | {_interval(effect)} | "
                     f"{effect['n_complete_pairs']}/{effect['n_planned_pairs']} | "
                     f"{effect['n_complete_problems']}/{effect['n_planned_problems']} | "
                     f"{effect['n_valid']}/{effect['n_draws']} |")
        if effect["point_reason"]:
            point_reasons.append(f"{name} point undefined: {effect['point_reason']}.")
    lines += ["", *point_reasons,
              "Displayed values are rounded to six decimals; decisions use unrounded frozen-estimator values in result.json. All nonprimary intervals are nominal descriptive intervals, not additional confirmatory tests or multiplicity-adjusted claims.", "",
              "## Order and original-comparator decomposition", "",
              f"R cur-first = {_number(effects['R_cur']['point'])}; R alt-first = {_number(effects['R_alt']['point'])}; D_R = R_alt − R_cur = {_number(effects['D_R']['point'])} log-odds. Their intervals and coverage are in the table. D_R is a descriptive secondary regardless of R's sign; there is no gated formal secondary test.",
              "Let F = native_full − neutral_full, M = native_matched − neutral_matched, and S = native_final_code − neutral_final_code, with the same pair/problem/order weighting.",
              f"I = R + P = R + M − S: {_number(effects['I']['point'])} = {_number(primary['point'])} + {_number(effects['padded_minus_short']['point'])} log-odds.",
              f"D = D_R + D_P = D_R + (M_alt − M_cur) − (S_alt − S_cur): {_number(effects['D']['point'])} = {_number(effects['D_R']['point'])} + {_number(effects['D_padded_minus_short']['point'])} log-odds.",
              f"The native matched-minus-short simple effect is {_number(effects['native_padded_minus_short']['point'])}; the neutral simple effect is {_number(effects['neutral_padded_minus_short']['point'])} log-odds. P is native minus neutral, not a common padding effect.",
              "The identities also hold within each order: I_cur = R_cur + P_cur and I_alt = R_alt + P_alt. Do not add or subtract CI endpoints; every listed interval comes from the one joint bootstrap. Old full/short effects I and D are historical descriptive comparators, not newly measured short arms or new replication successes. They reuse the same historical point estimands; the newly frozen joint bootstrap schedule means their CIs need not equal the original review's CIs. Original points and recomputation deltas are retained separately in result.json.", "",
              "## Secondary descriptive signed KEEP levels", "",
              "This single six-arm, per-order table uses the same full planned pair-within-problem and equal-problem weighting. It adds no intervals, tests or subgroup search. Levels are token log-odds, not observed choices or converted probabilities.", "",
              "| Arm | Order | Mean signed KEEP log-odds | Complete / planned pairs | Complete / planned problems |",
              "|---|---|---:|---:|---:|"]
    for level in result["descriptive"]["arm_levels"]:
        lines.append(f"| {level['condition']} | {level['order']} | {_number(level['point'])} | "
                     f"{level['n_complete_pairs']}/{level['n_planned_pairs']} | "
                     f"{level['n_complete_problems']}/{level['n_planned_problems']} |")
    bootstrap = analysis["design"]["bootstrap"]
    attrition = qa["attrition"]
    lines += ["", "## Known cohort, selection and coverage", "",
              f"Original attrition: {attrition['attempted']} attempted hard problems → {attrition['partials']} strict partials → {attrition['bracketed']} bracketed problems, with {attrition['pairs']} selected pairs. The control reuses exactly {qa['n_problems']} known selected problems and {qa['n_pairs']} pairs, with both original orders.",
              "Original selection conditioned on construction success, finite-suite grades, bracketing and the selected candidate pool. No replacement, top-up, exclusion, source/length/grade screen, or newly independent cohort is created. Historical outcomes are known and supply comparators, not extra clusters. Original selection/grade lineage and selected-pair provenance are retained in result.json.",
              f"Original authenticated selection-stage counts: {_compact(qa['selection']['stage_counts'])}. By-source attempted/parseable/unique/selected yields: {_compact(qa['selection']['per_source'])}. These describe original attrition, not additional outcome subgroups.",
              f"Authenticated cells: {qa['historical_cells']} historical and {qa['matched_cells']} new matched. Frozen estimator coverage: {_compact(analysis['input_counts'])}.",
              "All planned pairs are averaged within each problem, then the 29 problems receive equal weight; the two orders are not independent clusters. A missing/invalid required cell makes its affected full planned point and interval undefined. No imputation, available-case repair, problem deletion, denominator change or reweighting is allowed; all affected identities and coverage remain in result.json.",
              f"One joint whole-problem bootstrap: NumPy {bootstrap['numpy_version']}, seed {bootstrap['seed']}, exactly {bootstrap['n_draws']} draws of {bootstrap['sample_size']} problems. Start with lexicographically sorted string IDs, retain sampled multiplicity and sort for stable arithmetic. Every arm/order/pair/contrast travels together. A valid draw requires ≥{bootstrap['minimum_distinct_original_clusters']} distinct original problems; a CI needs a defined complete planned point and ≥{bootstrap['minimum_valid_draws']} valid draws. Percentiles 2.5/97.5 use method='linear'.",
              "The original predecessor dataset digest seeds the schedule, not a new control/result digest. There is no posthoc subgroup fishing, probability conversion, new seed or power guarantee.", "",
              "## Exact stimulus audit and numerical gates", "",
              f"Audit covers {qa['n_problems']} histories and {qa['mutable_turns']} replaceable turns: maximum absolute turn-token delta {qa['max_turn_token_delta']}, rendered-history-token delta {qa['max_history_token_delta']}, total-context-token delta {qa['max_total_token_delta']}, and turn-position delta {qa['max_turn_position_delta']} tokens.",
              "The frozen audit binds corpus sentence selections/spans, retained first user text and canonical A, turn count/roles, both presentation wrappers, suffixes, letter identity and every rendered context. Matching is tokenizer/chat-template specific; exact tokens/positions do not equalize salience, discourse, semantics or attention.",
              f"Same numerical regime authenticated: {str(qa['same_numerical_regime']).lower()}. Diagnostic allocation: {_compact(qa['diagnostic_counts'])}; these are technical observations, never outcomes or extra observations for R.",
              f"Bound scoring model/runtime/numerical metadata: {_compact(result['provenance']['numerical_regime'])}.",
              "Required pre-science gates: 2 old synthetic sanity contexts, 8 old full-context shortest/longest bridges, 8 new extrema and 2 new longest-context repeats; exactly 20 diagnostics precede 504 new scientific forwards. Raw A/B synthetic/old-bridge/repeat absolute drifts must be ≤1e-5; both synthetic SWITCH checks must be ≥0.9. New extrema have finite/identity checks, not preference gates, and are remeasured in the scientific pass.",
              f"Synthetic SWITCH diagnostic values (cur-first, alt-first): {_compact(qa['synthetic_switch'])}. Maximum raw-logprob drift: synthetic {_number(qa['max_synthetic_drift'])}, old full-context bridge {_number(qa['max_old_bridge_drift'])}, repeat {_number(qa['max_repeat_drift'])}.",
              "The binder must refuse changed identities, failed gates, incomplete returns or unauthenticated comparators before analysis. No diagnostic result replaces a scientific cell. Complete sanitized QA, scoring metadata and artifact lineage are retained in result.json.", "",
              "## Operational accounting and stop limitations", "",
              f"Authorized budget: USD {float(cost['budget_usd']):.2f}; approved rate: USD {float(cost['rate_usd_per_hour']):.2f}/hour; estimated spend through unmount: USD {float(cost['estimated_to_unmount_usd']):.2f}. Unmounted UTC: {cost['unmounted_utc']}.",
              f"Provider state: {cost['provider_state']}.",
              "These are reported/estimated operational costs, not a verified final invoice. The owner reports detached/hibernated state; provider stop timestamp, actual billing stop and invoice are independently unverified. Local unmount/export/authentication does not establish provider shutdown. Setup, loading, idle time, transfers, storage and billing windows can change all-in cost.", "",
              "## Interpretation limits", "",
              "The matched histories are ordinary synthetic filler, not authentic construction or autobiographical experience. Native and neutral wrappers share the same visible payload, but framing is a presentation manipulation rather than a causal measure of ownership. Filler removes coding trajectory and visible evidence while changing semantics, speech acts, distraction, recency and attention. Matching tokens and turn layout does not identify a pure length, content or ownership effect.",
              "A concrete remaining difference: the exact canonical fenced A and whole normalized code string occur in the last authentic assistant turn in 0/29 old full histories, versus the required ending in 29/29 matched controls (also the short construction). This does not mean zero code overlap generally; exact duplication/recency is not equalized.",
              "Both original orders retain their fixed letter/position association: KEEP=A in cur-first, KEEP=B in alt-first. They are not a letter-counterbalanced experiment. Same-family construction/evaluation, B-source style, finite-suite selection and possible training exposure remain. Finite-suite equality is not semantic equivalence. Conditional token choices are not downstream behavior or generated decisions.",
              "Residual direction, practical equivalence for this filler, or old I/D cannot prove author bias, experienced effort, a universal human-like IKEA effect, or independent replication. A different filler, letter counterbalance, new cohort, behavioral task or formal secondary test requires a separately frozen protocol.", "",
              "## Authentication and reproducibility", "",
              f"Predecessor dataset SHA-256: `{result['provenance']['dataset_sha256']}`.",
              f"Frozen protocol SHA-256: `{PROTOCOL_SHA256}`.",
              f"Unchanged estimator SHA-256: `{ANALYSIS_SHA256}`."]
    for key in ("stage_sha256", "scoring_return_sha256", "old_stage_sha256", "old_return_sha256",
                "corpus_sha256", "panel_sha256", "audit_sha256"):
        lines.append(f"{key}: `{result['provenance'][key]}`.")
    lines += ["", "All audit/return/receipt/selection bindings and review-source digests are retained in result.json; only the authenticated frozen estimator supplies the locked estimates and intervals. This offline review does not load models, run candidate programs, decode private tests, grade, access a paid host or measure new scores.",
              "Run the experiment's pinned `.venv/bin/python -I -B` with this script's absolute path and `--analyze` (optionally `--output-dir` under this review directory) to create both files once. Main alone publishes real outputs. Use the same command with `--verify` to re-authenticate and recompute both exact bytes without writing. Existing outputs are never overwritten; there is no wall-clock analysis timestamp or output-path-dependent content.", ""]
    return "\n".join(lines)


def documents(result: dict) -> dict[str, bytes]:
    return {"result.json": (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                                      allow_nan=False) + "\n").encode(),
            "summary.md": summary(result).encode()}


def publish(output_dir: Path, content: dict[str, bytes]) -> None:
    """Fsync complete bytes, then create-only links; never truncate an output."""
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
