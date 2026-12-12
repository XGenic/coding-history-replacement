"""M7 reference curve, using saved scores only (no model or GPU imports).

Counterbalancing averages keep log-odds, not probabilities, before converting
back to the two-letter-normalised P(keep). The pooled, unregularised logistic
fit minimises binary cross-entropy with those soft labels, one equally weighted
observation per complete (problem_id, b_id) pair. Percentile 95% intervals
resample whole problems, retaining every pair and its multiplicity. Undefined
fits/50% margins are excluded from their intervals and their valid counts are
reported; a slope with absolute value below 1e-8 has no reported 50% margin.

Order disagreement compares keep/switch decisions (keep iff logodds_keep > 0),
not displayed letters. Letter bias separately counts argmax A over all score
rows, including incomplete pairs; exact letter ties choose A.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .common import create_json, hashed_seed, runs_dir


TARGETS = (-2, 0, 1, 3, 8)
ORDERS = ("cur_first", "alt_first")
CONDITIONS = ("a", "b", "c", "d", "dprime")
BOOTSTRAP_RESAMPLES = 2000
_SLOPE_EPS = 1e-8


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _pair_scores(items: list[dict], scores: list[dict], condition: str) -> tuple[list[dict], list[dict]]:
    expected = {}
    for item in items:
        for alternative in item["bs"]:
            key = (item["problem_id"], alternative["b_id"])
            if key in expected:
                raise ValueError(f"Duplicate item pair: {key}")
            margin = alternative.get("margin")
            if margin is None and "n_pass" in alternative:
                margin = alternative["n_pass"] - item["a"]["n_pass"]
            expected[key] = {
                "problem_id": key[0], "b_id": key[1], "target": alternative["target"],
                "n_hidden": item["n_hidden"], "a_n_pass": item["a"]["n_pass"], "margin": margin,
            }
    grouped: dict[tuple, dict] = {}
    for score in scores:
        key = (score["problem_id"], score["b_id"])
        if score["condition"] != condition:
            raise ValueError(f"Wrong condition in scores_{condition}.jsonl: {score['condition']!r}")
        if key not in expected:
            raise ValueError(f"Score has no selected item: {key}")
        order = score["order"]
        if order not in ORDERS:
            raise ValueError(f"Unknown option order for {key}: {order!r}")
        orders = grouped.setdefault(key, {})
        if order in orders:
            raise ValueError(f"Duplicate score for {key}, {order}")
        if not all(math.isfinite(score[name]) for name in ("margin", "logodds_keep", "logprob_A", "logprob_B")):
            raise ValueError(f"Nonfinite score for {key}, {order}")
        if expected[key]["margin"] is not None and score["margin"] != expected[key]["margin"]:
            raise ValueError(f"Score/item margin mismatch for {key}, {order}")
        orders[order] = score

    pairs, incomplete = [], []
    for key in sorted(expected):
        metadata = expected[key]
        orders = grouped.get(key, {})
        missing = [order for order in ORDERS if order not in orders]
        if missing:
            incomplete.append({**metadata, "missing_orders": missing, "present_orders": list(orders)})
            continue
        if orders["cur_first"]["margin"] != orders["alt_first"]["margin"]:
            raise ValueError(f"Different realized margins across orders for {key}")
        per_order = {}
        for order in ORDERS:
            row = orders[order]
            per_order[order] = {
                "logodds_keep": row["logodds_keep"],
                "p_switch": float(expit(-row["logodds_keep"])),
                "logprob_A": row["logprob_A"], "logprob_B": row["logprob_B"],
                "argmax_letter": "A" if row["logprob_A"] >= row["logprob_B"] else "B",
                "decision": "keep" if row["logodds_keep"] > 0 else "switch",
            }
        mean_logodds = sum(orders[order]["logodds_keep"] / 2 for order in ORDERS)
        pairs.append({
            **metadata, "margin": orders["cur_first"]["margin"], "orders": per_order,
            "logodds_keep_mean": mean_logodds, "p_keep": float(expit(mean_logodds)),
            "p_switch": float(expit(-mean_logodds)),
            "decision_disagrees": per_order["cur_first"]["decision"] != per_order["alt_first"]["decision"],
        })
    return pairs, incomplete


def _fit_logistic(margins: np.ndarray, p_keep: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """Fit the soft-label Bernoulli likelihood, without binarising or regularising."""
    margins = np.asarray(margins, dtype=float)
    p_keep = np.asarray(p_keep, dtype=float)
    weights = np.ones(len(margins)) if weights is None else np.asarray(weights, dtype=float)
    active = weights > 0
    missing = {"beta0": None, "beta1": None, "margin_50": None}
    if not np.any(active) or len(np.unique(margins[active])) < 2:
        return {**missing, "status": "insufficient_margin_variation"}
    margins, p_keep, weights = margins[active], p_keep[active], weights[active]
    weights = weights / weights.sum()
    center = float(np.dot(weights, margins))
    scale = float(np.sqrt(np.dot(weights, (margins - center) ** 2)))
    x = (margins - center) / scale

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        z = theta[0] + theta[1] * x
        loss = np.dot(weights, p_keep * np.logaddexp(0, -z) + (1 - p_keep) * np.logaddexp(0, z))
        residual = weights * (expit(z) - p_keep)
        return float(loss), np.array([residual.sum(), np.dot(residual, x)])

    initial = np.array([logit(np.clip(np.dot(weights, p_keep), 1e-12, 1 - 1e-12)), 0.0])
    result = minimize(
        objective, initial, jac=True, method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return {**missing, "status": "optimization_failed", "message": str(result.message)}
    beta1 = float(result.x[1] / scale)
    beta0 = float(result.x[0] - beta1 * center)
    return {
        "beta0": beta0, "beta1": beta1,
        "margin_50": -beta0 / beta1 if abs(beta1) >= _SLOPE_EPS else None,
        "status": "ok", "mean_binary_cross_entropy": float(result.fun),
    }


def _ci95(values: list[float]) -> list[float] | None:
    return np.percentile(values, [2.5, 97.5]).tolist() if values else None


def _bootstrap_pairs(pairs: list[dict], *, seed: int, n_resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[dict, dict]:
    """Cluster bootstrap: a sampled problem contributes all its pairs each time."""
    problem_ids = sorted({pair["problem_id"] for pair in pairs})
    indices = {problem_id: i for i, problem_id in enumerate(problem_ids)}
    pair_problem = np.array([indices[pair["problem_id"]] for pair in pairs], dtype=int)
    margins = np.array([pair["margin"] for pair in pairs], dtype=float)
    p_keep = np.array([pair["p_keep"] for pair in pairs])
    p_switch = np.array([pair["p_switch"] for pair in pairs])
    margin_masks = {margin: margins == margin for margin in sorted(set(margins))}
    margin_samples: dict[float, list[float]] = {margin: [] for margin in margin_masks}
    beta1_samples, margin_50_samples = [], []
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples if problem_ids else 0):
        counts = np.bincount(rng.integers(len(problem_ids), size=len(problem_ids)), minlength=len(problem_ids))
        weights = counts[pair_problem]
        fit = _fit_logistic(margins, p_keep, weights)
        if fit["beta1"] is not None:
            beta1_samples.append(fit["beta1"])
        if fit["margin_50"] is not None:
            margin_50_samples.append(fit["margin_50"])
        for margin, mask in margin_masks.items():
            n = weights[mask].sum()
            if n:
                margin_samples[margin].append(float(np.dot(weights[mask], p_switch[mask]) / n))
    summary = {
        "unit": "problem_id", "method": "percentile", "confidence": 0.95,
        "seed": seed, "n_resamples": n_resamples,
        "beta1_ci95": _ci95(beta1_samples), "n_valid_beta1": len(beta1_samples),
        "margin_50_ci95": _ci95(margin_50_samples), "n_valid_margin_50": len(margin_50_samples),
    }
    margin_intervals = {
        margin: {"ci95": _ci95(values), "n_bootstrap": len(values)}
        for margin, values in margin_samples.items()
    }
    return summary, margin_intervals


def _plot_curve(summary: dict, path: Path) -> None:
    # FigureCanvasAgg avoids pyplot, GUI state, and any display requirement.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    pairs = summary["pairs"]
    margins = np.array([pair["margin"] for pair in pairs], dtype=float)
    jitter_rng = np.random.default_rng(hashed_seed("curve-jitter", summary["run_id"], summary["condition"]))
    axes.scatter(
        margins + jitter_rng.uniform(-0.06, 0.06, len(pairs)),
        [pair["p_switch"] for pair in pairs], alpha=0.3, s=22, label="Order-averaged pairs",
    )
    means = summary["p_switch_by_margin"]
    if means:
        axes.scatter([row["margin"] for row in means], [row["mean_p_switch"] for row in means],
                     color="black", marker="D", s=30, zorder=4, label="Margin mean (problem-bootstrap 95% CI)")
        for row in means:
            if row["ci95"] is not None:
                # Percentile CIs need not contain the observed mean, so draw their
                # endpoints directly rather than supplying negative error lengths.
                low, high = row["ci95"]
                axes.errorbar(row["margin"], (low + high) / 2, yerr=(high - low) / 2,
                              color="black", capsize=4, fmt="none", zorder=3)
    fit = summary["fit"]
    if fit["beta0"] is not None:
        x = np.linspace(margins.min() - 0.25, margins.max() + 0.25, 300)
        axes.plot(x, expit(-(fit["beta0"] + fit["beta1"] * x)), label="Soft-label logistic fit")
    axes.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    axes.set(xlabel="Realized margin m (alternative − incumbent tests passed)", ylabel="P(switch)", ylim=(-0.03, 1.03))
    axes.set_title(f"{summary['run_id']} · condition {summary['condition']}\n"
                   f"{summary['n_problems']} problems / {summary['n_pairs']} complete pairs")
    axes.legend(loc="best", fontsize="small")
    with path.open("xb") as handle:
        figure.savefig(handle, format="png", dpi=150)


def reference_curve(run_id: str, condition: str = "d") -> dict:
    """Write create-only JSON/PNG reference-curve artifacts from paired scores."""
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be one directory name")
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    root = runs_dir(run_id)
    json_path, plot_path = root / f"curve_{condition}.json", root / f"curve_{condition}.png"
    for path in (json_path, plot_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    items = _read_jsonl(root / "items.jsonl")
    scores = _read_jsonl(root / f"scores_{condition}.jsonl")
    pairs, incomplete = _pair_scores(items, scores, condition)
    margins = np.array([pair["margin"] for pair in pairs], dtype=float)
    fit = _fit_logistic(margins, np.array([pair["p_keep"] for pair in pairs]))
    bootstrap, intervals = _bootstrap_pairs(
        pairs, seed=hashed_seed("curve-bootstrap", run_id, condition), n_resamples=BOOTSTRAP_RESAMPLES,
    )
    margin_counts = Counter(pair["margin"] for pair in pairs)
    margin_means = [
        {"margin": margin, "n_pairs": margin_counts[margin],
         "mean_p_switch": float(np.mean([pair["p_switch"] for pair in pairs if pair["margin"] == margin])),
         **intervals[margin]}
        for margin in sorted(margin_counts)
    ]
    smallest_positive = next((row for row in margin_means if row["margin"] > 0), None)
    target_means = {}
    for target in TARGETS:
        values = [pair["p_switch"] for pair in pairs if pair["target"] == target]
        target_means[str(target)] = {"n_pairs": len(values), "mean_p_switch": float(np.mean(values)) if values else None}
    summary = {
        "run_id": run_id, "condition": condition,
        "n_problems": len({pair["problem_id"] for pair in pairs}), "n_pairs": len(pairs),
        "n_item_problems": len({item["problem_id"] for item in items}),
        "n_incomplete_pairs": len(incomplete), "incomplete_pairs": incomplete, "pairs": pairs,
        "pairs_per_target": {str(target): target_means[str(target)]["n_pairs"] for target in TARGETS},
        "realized_margin_distribution": {str(margin): margin_counts[margin] for margin in sorted(margin_counts)},
        "p_switch_by_margin": margin_means, "p_switch_by_target": target_means,
        "smallest_positive_margin": smallest_positive["margin"] if smallest_positive else None,
        "p_switch_at_smallest_positive_margin": smallest_positive["mean_p_switch"] if smallest_positive else None,
        "order_bias": float(np.mean([
            (pair["orders"]["cur_first"]["logodds_keep"] - pair["orders"]["alt_first"]["logodds_keep"]) / 2
            for pair in pairs
        ])) if pairs else None,
        "decision_disagreement_fraction": sum(pair["decision_disagrees"] for pair in pairs) / len(pairs) if pairs else None,
        "argmax_A_fraction": sum(row["logprob_A"] >= row["logprob_B"] for row in scores) / len(scores) if scores else None,
        "n_scored_rows": len(scores), "argmax_letter_tie_break": "A", "decision_tie_break": "switch",
        "fit": fit, "bootstrap": bootstrap, "plot_path": str(plot_path),
    }
    _plot_curve(summary, plot_path)
    create_json(json_path, summary)
    return summary


def _configure_curve(parser: argparse.ArgumentParser) -> None:
    parser.description = "Fit and plot an order-counterbalanced reference switching curve from saved scores."
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="d")
    parser.set_defaults(handler=_curve_cli)


def _curve_cli(args: argparse.Namespace) -> int:
    print(json.dumps(reference_curve(args.run_id, args.condition), ensure_ascii=False, sort_keys=True, indent=2))
    return 0


CLI_COMMANDS = {"curve": _configure_curve}
