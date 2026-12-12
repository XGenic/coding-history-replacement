"""Paired history contrasts, with whole-problem bootstrap uncertainty.

Log-odds contrasts remain defined when the switching curves are flat or at a
ceiling. Switching-point contrasts are reported only for decreasing curves
whose 50% point lies within observed margin support. Every condition uses the
same complete panel; each problem has equal weight, regardless of missing B
targets. This is an exploratory analysis, not a test of construction-specific
psychology or a causal mediation analysis of perplexity.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .common import create_json, hashed_seed, runs_dir, sha256_text
from .curve import CONDITIONS, BOOTSTRAP_RESAMPLES, _fit_logistic, _pair_scores, _read_jsonl


CONTRASTS = {
    "replay_vs_log": {"a": 1, "b": -1},
    "own_history": {"a": 1, "d": -1},
    "other_history": {"c": 1, "dprime": -1},
    "baseline_adjusted_history": {"a": 1, "d": -1, "c": -1, "dprime": 1},
}


def _scorer_identity(row: dict) -> dict:
    report = row.get("scorer", {})
    return {"precision": row.get("precision"), "gpu_name": row.get("gpu_name"), **{
        name: report.get(name) for name in (
            "revision", "dtype", "scorer_version", "head_dtype",
            "torch_version", "transformers_version",
            "flash_linear_attention_version", "linear_attention", "causal_convolution",
        )
    }}


def paired_panel(items: list[dict], scores: dict[str, list[dict]]) -> tuple[list[dict], dict]:
    if any(item.get("a_prime", {}).get("n_pass", item["a"]["n_pass"]) != item["a"]["n_pass"] for item in items):
        raise ValueError("A and A-prime must have matched hidden-test pass counts")
    by_condition, incomplete = {}, {}
    identities = []
    for condition in CONDITIONS:
        pairs, missing = _pair_scores(items, scores[condition], condition)
        by_condition[condition] = {(p["problem_id"], p["b_id"]): p for p in pairs}
        incomplete[condition] = missing
        identities.extend(_scorer_identity(row) for row in scores[condition])
    if identities and any(identity != identities[0] for identity in identities):
        raise ValueError("Cannot analyse mixed scoring precision, GPU, revision, scorer version, head dtype or software")
    shared = set.intersection(*(set(rows) for rows in by_condition.values()))
    panel = []
    for key in sorted(shared):
        rows = {condition: by_condition[condition][key] for condition in CONDITIONS}
        reference = rows["d"]
        if any(row["margin"] != reference["margin"] for row in rows.values()):
            raise ValueError(f"Unmatched margins across conditions: {key}")
        panel.append({
            "problem_id": key[0], "b_id": key[1], "margin": reference["margin"],
            "logodds": {c: rows[c]["logodds_keep_mean"] for c in CONDITIONS},
            "p_keep": {c: rows[c]["p_keep"] for c in CONDITIONS},
        })
    return panel, incomplete


def _switching_fit(panel, condition, weights):
    margins = np.array([p["margin"] for p in panel], dtype=float)
    fit = _fit_logistic(margins, np.array([p["p_keep"][condition] for p in panel]), weights)
    midpoint = fit["margin_50"]
    active = margins[weights > 0]
    if fit["status"] != "ok":
        reason = fit["status"]
    elif fit["beta1"] >= -1e-8:
        reason = "flat_or_wrong_direction"
    elif midpoint is None or not active.min() <= midpoint <= active.max():
        reason = "crossing_outside_observed_margins"
    else:
        reason = "identified"
    return {**fit, "identification": reason,
            "identified_margin_50": midpoint if reason == "identified" else None}


def analyse_panel(panel: list[dict], *, seed: int, n_resamples: int = BOOTSTRAP_RESAMPLES) -> dict:
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    ids = sorted({p["problem_id"] for p in panel})
    index = {problem: i for i, problem in enumerate(ids)}
    group = np.array([index[p["problem_id"]] for p in panel], dtype=int)
    counts = np.bincount(group, minlength=len(ids))
    weights = 1 / counts[group] if panel else np.array([])
    fits = {c: _switching_fit(panel, c, weights) for c in CONDITIONS}
    values = np.array([[p["logodds"][c] for c in CONDITIONS] for p in panel])
    item_means = np.array([values[group == i].mean(axis=0) for i in range(len(ids))])
    samples = {name: {"logodds": [], "margin_50": []} for name in CONTRASTS}

    def differences(means, fitted):
        output = {}
        for name, terms in CONTRASTS.items():
            midpoints = [fitted[c]["identified_margin_50"] for c in terms]
            output[name] = {
                "logodds": float(sum(sign * means[CONDITIONS.index(c)] for c, sign in terms.items())),
                "margin_50": sum(terms[c] * fitted[c]["identified_margin_50"] for c in terms)
                if all(v is not None for v in midpoints) else None,
            }
        return output

    estimates = differences(item_means.mean(axis=0), fits) if ids else {
        name: {"logodds": None, "margin_50": None} for name in CONTRASTS
    }
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples if ids else 0):
        sampled = rng.integers(len(ids), size=len(ids))
        multiplicities = np.bincount(sampled, minlength=len(ids))
        boot_fits = {c: _switching_fit(panel, c, weights * multiplicities[group]) for c in CONDITIONS}
        draw = differences(item_means[sampled].mean(axis=0), boot_fits)
        for name, outcomes in draw.items():
            for outcome, value in outcomes.items():
                if value is not None:
                    samples[name][outcome].append(value)
    contrasts = {}
    for name, outcomes in estimates.items():
        contrasts[name] = {}
        for outcome, value in outcomes.items():
            valid = samples[name][outcome]
            # Degenerate bootstrap draws must not masquerade as a precise CI.
            reliable = len(ids) >= 2 and len(valid) >= 0.95 * n_resamples and value is not None
            contrasts[name][outcome] = {
                "estimate": value,
                "ci95": np.percentile(valid, [2.5, 97.5]).tolist() if reliable else None,
                "n_valid_bootstrap": len(valid),
            }
    return {
        "n_problems": len(ids), "n_pairs": len(panel), "weighting": "equal_problem",
        "bootstrap": {"unit": "problem_id", "seed": seed, "n_resamples": n_resamples,
                      "confidence": 0.95, "minimum_valid_fraction": 0.95},
        "fits": fits, "contrasts": contrasts,
        "problem_logodds": {problem: dict(zip(CONDITIONS, item_means[i].tolist()))
                            for i, problem in enumerate(ids)},
    }


def analyse_run(run_id: str) -> dict:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be one directory name")
    root = runs_dir(run_id)
    output = root / "analysis.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    items = _read_jsonl(root / "items.jsonl")
    scores = {c: _read_jsonl(root / f"scores_{c}.jsonl") for c in CONDITIONS}
    contexts = {}
    for row in _read_jsonl(root / "contexts.jsonl"):
        key = (row["problem_id"], row["condition"], row["b_id"], row["order"])
        if key in contexts or sha256_text(row["text"]) != row["sha256"]:
            raise ValueError(f"Duplicate context or context hash mismatch: {key}")
        contexts[key] = row["sha256"]
    for rows in scores.values():
        for row in rows:
            key = (row["problem_id"], row["condition"], row["b_id"], row["order"])
            if row.get("prompt_sha256") != contexts.get(key) or key not in contexts:
                raise ValueError(f"Score/context hash mismatch: {key}")
    panel, incomplete = paired_panel(items, scores)
    summary = {
        "run_id": run_id,
        **analyse_panel(panel, seed=hashed_seed("analysis-bootstrap", run_id)),
        "n_item_problems": len(items), "incomplete_by_condition": incomplete,
        "n_expected_pairs": sum(len(item["bs"]) for item in items),
        "interpretation": "Exploratory transcript/framing contrasts; baseline adjustment does not isolate familiarity.",
    }
    create_json(output, summary)
    return summary


def _configure_analysis(parser: argparse.ArgumentParser) -> None:
    parser.description = "Analyse complete paired conditions with a whole-problem bootstrap."
    parser.add_argument("--run-id", required=True)
    parser.set_defaults(handler=lambda args: print(json.dumps(analyse_run(args.run_id), indent=2)) or 0)


CLI_COMMANDS = {"analyse": _configure_analysis}
