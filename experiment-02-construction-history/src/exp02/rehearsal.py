"""Readiness checks and development-run diagnostics. Never provisions compute."""

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess

from . import chat, problems, sandbox
from .common import create_json, data_dir, runs_dir, sha256_file
from .curve import TARGETS


def preflight(role: str = "controller") -> dict:
    """Offline checks only: no server startup, model load, download or rental."""
    if role not in ("controller", "host"):
        raise ValueError("role must be controller or host")
    checks = []

    def check(name, function):
        try:
            detail = function()
        except Exception as exc:
            checks.append({"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"})
        else:
            checks.append({"name": name, "ok": True, "detail": detail})

    def pins():
        mismatches = []
        for line in (chat.ROOT / "requirements.txt").read_text().splitlines():
            if "==" not in line or line.startswith("#"):
                continue
            name, expected = line.strip().split("==", 1)
            try:
                actual = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                actual = "missing"
            if actual != expected:
                mismatches.append(f"{name}: expected {expected}, found {actual}")
        if mismatches:
            raise ValueError("; ".join(mismatches))
        return "requirements.txt matches installed packages"

    def model_pins():
        manifest = json.loads((chat.ROOT / "models/gguf_manifest.json").read_text())
        from .llm_server import PINNED_COMMIT

        for key, spec in chat.MODELS.items():
            row = manifest[key]
            if (row["hf_id"], row["revision"], row["llama_cpp_commit"]) != (
                spec.hf_id, spec.revision, PINNED_COMMIT,
            ):
                raise ValueError(f"Manifest pins differ for {key}")
            if not row.get("converter_packages") or len(row.get("sha256", "")) != 64:
                raise ValueError(f"Missing conversion pins/hash for {key}")
        return "both model revisions, converter packages and GGUF hashes are pinned"

    check("packages", pins)
    check("model_manifest", model_pins)
    for key in chat.MODELS:
        check(f"tokenizer_{key}", lambda key=key: {
            "revision": chat.MODELS[key].revision,
            "probe_tokens": len(chat.encode(key, chat.render(
                key, [{"role": "user", "content": "Offline template probe."}], add_generation_prompt=True,
            ))),
        })

    if role == "controller":
        def dataset():
            summary = json.loads(data_dir(problems.PROBLEM_DIRECTORY, "summary.json").read_text())
            if summary.get("dataset_version") != problems.DATASET_VERSION:
                raise ValueError("Build problems-v2 first")
            if sha256_file(data_dir(problems.PROBLEM_DIRECTORY, "problems.jsonl")) != summary["problems_sha256"]:
                raise ValueError("Problem data hash mismatch")
            pool = problems.load_problems()
            for problem in pool:
                if problems.dedupe_hidden_tests(problem["visible_tests"], problem["hidden_tests"]) != problem["hidden_tests"]:
                    raise ValueError(f"Nonunique hidden tests: {problem['id']}")
            split_counts = dict(Counter(p["split"] for p in pool))
            if split_counts != {"dev": 10, "pilot_pool": 150}:
                raise ValueError(f"Unexpected split counts: {split_counts}")
            return {"version": problems.DATASET_VERSION, "splits": split_counts,
                    "unique_hidden_tests": sum(len(p["hidden_tests"]) for p in pool)}

        def isolation():
            cases = [sandbox.TestCase("1", "1"), sandbox.TestCase("2", "2")]
            correct = sandbox.run("class Solution:\n def solve(self, n): return n", cases, "solve")
            wrong = sandbox.run("class Solution:\n def solve(self, n): return -1", cases, "solve")
            stall = sandbox.run("class Solution:\n def solve(self, n):\n  while True: pass", cases[:1],
                                "solve", per_test_timeout_s=0.1)
            if correct.n_pass != 2 or wrong.n_pass != 0 or stall.results[0].status != "timeout":
                raise ValueError("Sandbox pass/fail/timeout smoke failed")
            return sandbox.describe_sandbox()

        check("unique_dataset", dataset)
        check("sandbox", isolation)
    else:
        from huggingface_hub import snapshot_download

        def weights(key):
            spec = chat.MODELS[key]
            manifest = json.loads((chat.ROOT / "models/gguf_manifest.json").read_text())
            if sha256_file(spec.gguf_path) != manifest[key]["sha256"]:
                raise ValueError(f"GGUF checksum mismatch: {key}")
            snapshot = Path(snapshot_download(spec.hf_id, revision=spec.revision, local_files_only=True))
            index = json.loads((snapshot / "model.safetensors.index.json").read_text())
            if any(not (snapshot / file).is_file() for file in set(index["weight_map"].values())):
                raise ValueError(f"Incomplete HF snapshot: {key}")
            return "GGUF hash verified; pinned HF checkpoint shards present"

        check("cuda_compiler", lambda: subprocess.check_output(["nvcc", "--version"], text=True, timeout=15).strip())
        check("gpu", lambda: subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader",
        ], text=True, timeout=15).strip())
        for key in chat.MODELS:
            check(f"weights_{key}", lambda key=key: weights(key))
        def server_build():
            from .llm_server import BINARY, verified_build_commit
            version = subprocess.check_output([str(BINARY), "--version"], text=True,
                                              stderr=subprocess.STDOUT, timeout=15)
            return verified_build_commit(next((line for line in version.splitlines() if "commit " in line), ""))
        check("llama_cpp", server_build)
    return {"role": role, "ok": all(check["ok"] for check in checks), "checks": checks,
            "free_disk_gib": shutil.disk_usage(chat.ROOT).free / 2**30,
            "gpu_validation": "pending: run benchmark on the selected GPU after contexts are assembled"}


def rehearsal_report(run_id: str) -> dict:
    """Report attrition and coverage without relaxing any inclusion rule."""
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be one directory name")
    root = runs_dir(run_id)
    identity = json.loads((root / "dataset.json").read_text())
    if identity.get("split") != "dev" or identity.get("dataset_version") != problems.DATASET_VERSION:
        raise ValueError("Rehearsal requires a current, dev-only run")
    dev_ids = {p["id"] for p in problems.load_problems("dev")}

    def rows(filename):
        path = root / filename
        output = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if any(row["problem_id"] not in dev_ids for row in output):
            raise ValueError(f"Non-development problem in {filename}")
        return output

    transcripts = rows("transcripts.jsonl")
    bpool = rows("bpool.jsonl")
    items = rows("items.jsonl")
    contexts = rows("contexts.jsonl")
    screen_path = root / "screen_summary.json"
    screen = json.loads(screen_path.read_text()) if screen_path.exists() else {}
    targets = Counter(b["target"] for item in items for b in item["bs"])
    margins = Counter(b["margin"] for item in items for b in item["bs"])
    rounds = [r for t in transcripts for r in t.get("rounds", [])]
    flags = []
    if not screen:
        flags.append("Screening is incomplete; no attrition estimate is available.")
    if any(t.get("stop_reason") == "error" for t in transcripts):
        flags.append("Build errors require inspection; do not count transport/runtime failures as scientific exclusions.")
    if not items:
        flags.append("No qualified development items; inspect extraction, bracketing and exact-match attrition.")
    if not any(0 < margin <= 3 for margin in margins):
        flags.append("No alternatives near the positive switching boundary (realized +1 to +3).")
    curve_path = root / "curve_d.json"
    reference = json.loads(curve_path.read_text()) if curve_path.exists() else None
    if reference is None:
        flags.append("Reference switching curve has not been checked.")
    elif (reference["fit"]["beta1"] or 0) >= 0:
        flags.append("Reference curve is flat or in the wrong direction; inspect before pilot scoring.")
    elif (reference.get("p_switch_at_smallest_positive_margin") or 0) >= 0.95:
        flags.append("Reference curve may be at ceiling; inspect actual +1/+2 coverage before freezing.")
    benchmark_path = root / "benchmark_bf16.json"
    benchmark = json.loads(benchmark_path.read_text()) if benchmark_path.exists() else None
    if not benchmark or not benchmark.get("ok"):
        flags.append("Full-size bf16 benchmark is pending or failed.")
    elif benchmark.get("contexts_sha256") != sha256_file(root / "contexts.jsonl"):
        flags.append("Benchmark used different contexts; repeat under a new run id.")
    elif benchmark.get("scorer", {}).get("fast_linear_attention") is False:
        flags.append("Benchmark uses slow reference linear attention; inspect throughput before pilot budgeting.")
    n_x = len({t["problem_id"] for t in transcripts if t.get("model") == "qwen" and t.get("loop_index") == 0})
    if n_x != len(dev_ids):
        flags.append("All ten X development builds must finish before projecting screening yield.")
    return {
        "run_id": run_id, "dataset": identity, "scope": "development_only",
        "n_x_builds": n_x, "n_bpool_samples": len(bpool), "n_items": len(items),
        "counts_per_stage": screen.get("counts_per_stage", {}),
        "per_target_fill_rates": {str(t): targets[t] / len(items) if items else None for t in TARGETS},
        "realized_margin_distribution": {str(m): count for m, count in sorted(margins.items())},
        "truncation": {"build_rounds": sum(r.get("truncated", False) for r in rounds),
                       "n_build_rounds": len(rounds),
                       "bpool": sum(r.get("truncated", False) for r in bpool)},
        "n_contexts": len(contexts), "max_context_tokens": max((r["n_tokens"] for r in contexts), default=None),
        "pilot_items_at_observed_dev_yield": 150 * len(items) / n_x if n_x == len(dev_ids) else None,
        "yield_caveat": "Ten development problems give an unstable projection, not a power calculation.",
        "hard_output_token_cap": {"dev": 10 * 48 * 4096, "pilot_pool": 150 * 48 * 4096},
        "review_flags": flags,
        "decision": "review_required" if flags else "development_checks_passed; inspect results before pilot freeze",
    }


def _configure_preflight(parser):
    parser.description = "Check offline controller/host readiness without loading models or starting compute."
    parser.add_argument("--role", choices=("controller", "host"), default="controller")
    parser.add_argument("--output", type=Path, help="Optional create-only JSON report")
    def run(args):
        report = preflight(args.role)
        if args.output:
            create_json(args.output, report)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    parser.set_defaults(handler=run)


def _configure_rehearsal(parser):
    parser.description = "Read development-run attrition, coverage and benchmark diagnostics."
    parser.add_argument("--run-id", required=True)
    parser.set_defaults(handler=lambda args: print(json.dumps(rehearsal_report(args.run_id), indent=2)) or 0)


CLI_COMMANDS = {"preflight": _configure_preflight, "rehearsal": _configure_rehearsal}
