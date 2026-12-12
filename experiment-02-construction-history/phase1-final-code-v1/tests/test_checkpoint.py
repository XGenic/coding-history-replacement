"""CPU-only synthetic contracts; never access historical item outcomes or a model."""
from contextlib import contextmanager
from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


STAGE = Path(__file__).resolve().parents[1]
REAL_BASE = STAGE.parent


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def lines(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value, sort_keys=True, allow_nan=False) + "\n" for value in values))


def forbidden(*args, **kwargs):
    pytest.fail("Portable operation crossed a paid runtime or historical score-value boundary")


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REAL_BASE / "src"))
    monkeypatch.syspath_prepend(str(REAL_BASE / "feasibility-v4"))
    spec = importlib.util.spec_from_file_location("final_code_checkpoint_test", STAGE / "checkpoint.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    d = importlib.import_module("checkpoint_d")
    ab = importlib.import_module("checkpoint_ab")
    common = importlib.import_module("exp02.common")
    helpers = SimpleNamespace(d=d, ab=ab, common=common)
    base, stage = tmp_path / "experiment", tmp_path / "experiment" / runner.RUN_ID
    stage.mkdir(parents=True)
    monkeypatch.setattr(runner, "_BASE", base)
    monkeypatch.setattr(runner, "_STAGE", stage)
    monkeypatch.setattr(runner, "_helpers", lambda: helpers)
    p = SimpleNamespace(runner=runner, helpers=helpers, base=base, stage=stage, calls=[], events=[], hook=None,
                        reconstructions=[], hardware=dict(d.checkpoint_x.GPU))
    pairs = [{"problem_id": f"p{index % 10:02d}", "b_id": f"s{index:02d}",
              "margin": index % 7 - 3, "target": index % 7 - 3} for index in range(46)]
    historical, study = [], []
    for index, pair in enumerate(sorted(pairs, key=lambda pair: (pair["problem_id"], pair["b_id"]))):
        for order in runner.ORDERS:
            for condition in ("a", "b", "d", *runner.ARMS):
                text = f"{condition}:{pair['problem_id']}:{pair['b_id']}:{order}:" + "x" * (100 + index % 11)
                row = {**pair, "condition": condition, "order": order, "incumbent_kind": "A",
                       "letters": ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                                   else {"incumbent": "B", "alternative": "A"}),
                       "text": text, "sha256": common.sha256_text(text), "n_tokens": len(text),
                       "n_tokens_history": 40, "history_flags": {"think_tag_in_assistant": False, "trimmed_messages": False},
                       "spans": {"history": [[0, 40]], "history_assistant": [[10, 30]], "eval": [[40, len(text)]]}}
                (historical if condition in ("a", "b", "d") else study).append(row)
    manifest = {"pairs": pairs, "contexts_sha256": "c" * 64, "dataset_sha256": "a" * 64}
    p.historical, p.study, p.manifest = historical, study, manifest
    p.report = {"model": d.checkpoint_x.HF_ID, "revision": d.checkpoint_x.HF_REVISION,
                "text_only": True, "precision": "bf16", "quantization": None, "dtype": "torch.bfloat16",
                "scorer_version": "fp32-head-v2", "head_dtype": "torch.float32", "head_matmul_precision": "ieee",
                "gpu_name": d.checkpoint_x.GPU["name"], "torch_version": "2.11.0+cu128",
                "transformers_version": "5.20.2", "flash_linear_attention_version": "0.5.2",
                "linear_attention": "fla.synthetic", "fast_linear_attention": True,
                "causal_convolution": "torch.synthetic", "causal_conv1d": False,
                "allocated_gib": 20.0, "reserved_gib": 21.0, "device_used_gib": 22.0,
                "warnings": ["synthetic warning"]}
    identity = {"hardware": dict(d.checkpoint_x.GPU), "device": "cuda:0", "scorer": deepcopy(p.report)}
    for name in runner.REQUIRED_MEMBERS | {"preview/examples/example.txt", "tests/test_stimuli.py"}:
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic sealed member\n")
    for name in runner.REQUIRED_DEPENDENCIES | {"src/exp02/__init__.py", "feasibility-v4/PROTOCOL.md"}:
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic sealed dependency\n")
    save(base / runner.V4_MANIFEST, manifest)
    lines(base / runner.V4_CONTEXTS, historical)
    old_binding = {"manifest_sha256": runner._sha(base / runner.V4_MANIFEST),
                   "contexts_sha256": runner._sha(base / runner.V4_CONTEXTS)}
    old_start = {"binding": old_binding, "attempt_id": "d" * 32}
    old_benchmark = {"schema": ab.SCHEMA, "run_id": ab.RUN_ID, "binding": old_binding,
                     "attempt_id": old_start["attempt_id"], "ok": True,
                     "identity": identity, "dependencies": dict(d.DEPENDENCIES)}
    save(base / runner.AB_BENCHMARK, old_benchmark)
    old_scores = []
    for context in historical:
        if context["condition"] not in ("a", "b"):
            continue
        metric = metric_for(p, context, "ab")
        result = SimpleNamespace(logprob={"A": -1.0, "B": -2.0}, n_tokens=context["n_tokens"],
                                 span_nll=span_nll(metric))
        old_scores.append({**d._score_row(context, result, metric, old_start, runner._sha(base / runner.AB_BENCHMARK)),
                           "spans": d._spans(context), "span_nll": result.span_nll})
    lines(base / runner.AB_SCORES, old_scores)
    old_receipt = {"schema": ab.SCHEMA, "run_id": ab.RUN_ID, "status": "complete", "n_ab": 184,
                   **old_start, "sha256": {"benchmark.json": runner._sha(base / runner.AB_BENCHMARK),
                                           "scores_ab.jsonl": runner._sha(base / runner.AB_SCORES)}}
    save(base / runner.AB_RECEIPT, old_receipt)
    predecessor_members = {name: runner._sha(base / f"phase1-explanation-v1/{name}")
                           for name in ("PROTOCOL.md", "preview.py", "preview/audit.json")}
    predecessor = {"members_sha256": predecessor_members,
                   "prior_v4_inputs_sha256": {name: runner._sha(base / name)
                                              for name in (runner.V4_MANIFEST, runner.V4_CONTEXTS, runner.AB_RECEIPT)}}
    save(base / runner.PREDECESSOR, predecessor)
    monkeypatch.setattr(runner, "PREDECESSOR_SHA256", runner._sha(base / runner.PREDECESSOR))
    p.freeze = {"schema": "phase1-final-code-v1-freeze", "run_id": runner.RUN_ID,
                "predecessor_freeze_sha256": runner.PREDECESSOR_SHA256,
                "members_sha256": {path.relative_to(stage).as_posix(): runner._sha(path)
                                   for path in stage.rglob("*") if path.is_file()},
                "dependencies_sha256": {path.relative_to(base).as_posix(): runner._sha(path)
                                        for path in base.rglob("*") if path.is_file() and stage not in path.parents}}
    reseal(p)

    def reconstruct():
        p.reconstructions.append(True)
        return manifest, historical, study

    monkeypatch.setattr(runner, "_stimuli", reconstruct)
    sanity = []
    for order in runner.ORDERS:
        text = "synthetic:" + order
        sanity.append({"problem_id": "sanity", "b_id": "sanity", "condition": "synthetic", "order": order,
                       "text": text, "sha256": common.sha256_text(text), "n_tokens": len(text), "spans": {},
                       "letters": ({"incumbent": "A", "alternative": "B"} if order == "cur_first"
                                   else {"incumbent": "B", "alternative": "A"})})
    monkeypatch.setattr(d, "_sanity_inputs", lambda: deepcopy(sanity))

    class Scorer:
        def __init__(self):
            p.events.append("load")
            self.load_report = deepcopy(p.report)
            self.device, self.gpu_name = "cuda:0", self.load_report["gpu_name"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            p.events.append("unload")

        def score(self, text, *, spans):
            p.calls.append(text)
            values = {"A": -1.0, "B": -2.0}
            if text == "synthetic:cur_first":
                values = {"A": -8.0, "B": -0.01}
            elif text == "synthetic:alt_first":
                values = {"A": -0.01, "B": -8.0}
            result = SimpleNamespace(logprob=values, n_tokens=len(text), span_nll={
                name: {"n_tokens": sum(right - left for left, right in intervals), "mean_nll": 1.0}
                for name, intervals in spans.items()})
            self.last_forward_report = {"n_tokens": len(text), "seconds": 0.01, "backbone_seconds": 0.005,
                                        "estimated_peak_vram_gib": 30.0, "peak_allocated_gib": 28.0,
                                        "peak_reserved_gib": 31.0}
            if p.hook:
                p.hook(self, result, len(p.calls))
            return result

    p.thermal = {"n_samples": 1, "n_invalid": 0, "n_pauses": 0, "paused_seconds": 0.0,
                 "max_cpu_pkg_c": 40.0, "max_acpitz_c": 40.0, "max_gpu_c": 40.0}

    class Guard:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            p.events.append("guard")
            lines(self.path, [{"time": "2026-12-04T00:00:00+00:00", "cpu_pkg_c": 40.0, "acpitz_c": 40.0,
                               "gpu_c": 40.0, "invalid": [], "paused": False}])
            return self

        def __exit__(self, *args):
            p.events.append("guard-close")

        def wait_until_cool(self):
            p.events.append("cool")

        def stats(self):
            return deepcopy(p.thermal)

    @contextmanager
    def lock():
        p.events.append("lock")
        yield
        p.events.append("unlock")

    monkeypatch.setattr(d, "_dependencies", lambda: dict(d.DEPENDENCIES))
    monkeypatch.setattr(d, "_guard", Guard)
    monkeypatch.setattr(d, "_new_scorer", lambda guard: Scorer())
    monkeypatch.setattr(ab, "_hardware", lambda: deepcopy(p.hardware))
    monkeypatch.setattr(common, "gpu_lock", lock)
    return p


def metric_for(p, row, kind):
    d = p.helpers.d
    return {"key": d._key(row), "kind": kind, "condition": row["condition"], "order": row["order"],
            "prompt_sha256": row["sha256"], "n_tokens": row["n_tokens"], "n_tokens_history": row.get("n_tokens_history", 0),
            "spans_sha256": d._digest(d._spans(row)), "span_token_counts": {
                name: sum(right - left for left, right in intervals) for name, intervals in d._spans(row).items()},
            "finite_ab_logprobs": True, "wall_seconds": 0.01, "seconds": 0.01, "backbone_seconds": 0.005,
            "estimated_peak_vram_gib": 30.0, "peak_allocated_gib": 28.0, "peak_reserved_gib": 31.0}


def span_nll(metric):
    return {name: {"n_tokens": count, "mean_nll": 1.0 if count else None}
            for name, count in metric["span_token_counts"].items()}


def reseal(p):
    save(p.stage / "freeze.json", p.freeze)
    p.sha = p.runner._sha(p.stage / "freeze.json")


def run(p):
    return p.runner.run(expected_sha256=p.sha)


def verify(p):
    return p.runner.verify_complete(expected_sha256=p.sha)


def read_export(p, name):
    return json.loads((p.runner._root() / name).read_text())


def rehash_export(p):
    receipt = read_export(p, "receipt.json")
    receipt["sha256"] = {name: p.runner._sha(p.runner._root() / name) for name in p.runner.HASHED_FILES}
    save(p.runner._root() / "receipt.json", receipt)


def no_runtime(p, monkeypatch):
    for name in ("_dependencies", "_guard", "_new_scorer", "_identity", "_measure"):
        monkeypatch.setattr(p.helpers.d, name, forbidden)
    monkeypatch.setattr(p.helpers.ab, "_hardware", forbidden)
    monkeypatch.setattr(p.helpers.common, "gpu_lock", forbidden)


def test_check_is_offline_opaque_and_read_only(checkpoint, monkeypatch):
    p = checkpoint
    no_runtime(p, monkeypatch)
    monkeypatch.setattr(p.runner, "_reference", forbidden)
    result = p.runner.check(expected_sha256=p.sha)
    assert result["forward_count"] == 326 and result["n_study"] == 276
    assert result["n_new_code_only"] == 184 and result["n_prior_unscored_neutral_full"] == 92
    assert len(result["bridge_keys"]) == 40 and len(result["extrema_keys"]) == 6
    assert len(set(result["repeat_keys"])) == 2
    assert not p.runner._root().exists() and not p.calls and not p.events
    assert len(p.reconstructions) == 1


def test_independent_controller_sha_is_required(checkpoint):
    p = checkpoint
    for digest in (None, "", "F" * 64, "0" * 64):
        with pytest.raises(ValueError):
            p.runner.check(expected_sha256=digest)
    assert not p.reconstructions and not p.calls


@pytest.mark.parametrize("field,name", [("members_sha256", "launch.sh"), ("members_sha256", "checkpoint.py"),
                                        ("dependencies_sha256", "feasibility-v4/checkpoint_d.py"),
                                        ("dependencies_sha256", "src/exp02/__init__.py"),
                                        ("dependencies_sha256", "runs/feasibility-hard-v4/public_problems.jsonl"),
                                        ("dependencies_sha256", "runs/feasibility-hard-v4-checkpoint-ab/scores_ab.jsonl")])
def test_required_code_data_and_host_entrypoint_bindings(checkpoint, field, name):
    p = checkpoint
    del p.freeze[field][name]
    reseal(p)
    with pytest.raises(ValueError):
        p.runner.check(expected_sha256=p.sha)
    assert not p.reconstructions


@pytest.mark.parametrize("name", ["../outside", "/absolute", "preview/../checkpoint.py", "preview//audit.json", "a\\b"])
def test_unsafe_freeze_paths_rejected(checkpoint, name):
    p = checkpoint
    p.freeze["members_sha256"][name] = "a" * 64
    reseal(p)
    with pytest.raises((ValueError, OSError)):
        p.runner.check(expected_sha256=p.sha)


@pytest.mark.parametrize("kind", ["symlink-file", "symlink-parent", "directory", "fifo"])
def test_unsafe_file_types_rejected_without_opening(checkpoint, kind):
    p = checkpoint
    path = p.stage / "preview/audit.json"
    if kind == "symlink-parent":
        original = p.stage / "preview"
        moved = p.stage / "moved-preview"
        original.rename(moved)
        original.symlink_to(moved, target_is_directory=True)
    else:
        path.unlink()
        if kind == "symlink-file":
            path.symlink_to(p.stage / "PROTOCOL.md")
        elif kind == "directory":
            path.mkdir()
        else:
            import os
            os.mkfifo(path)
    with pytest.raises((ValueError, OSError)):
        p.runner.check(expected_sha256=p.sha)


@pytest.mark.parametrize("dependency", [False, True])
def test_tampered_member_and_dependency_rejected(checkpoint, dependency):
    p = checkpoint
    path = p.base / "feasibility-v4/checkpoint_d.py" if dependency else p.stage / "stimuli.py"
    path.write_text("tampered\n")
    with pytest.raises(ValueError, match="Frozen file changed"):
        p.runner.check(expected_sha256=p.sha)
    assert not p.reconstructions


@pytest.mark.parametrize("which", ["stable-identity", "receipt-score-pin", "predecessor"])
def test_authenticated_baseline_lineage_rejected(checkpoint, which):
    p = checkpoint
    if which == "predecessor":
        p.freeze["predecessor_freeze_sha256"] = "f" * 64
    else:
        relative = p.runner.AB_BENCHMARK if which == "stable-identity" else p.runner.AB_RECEIPT
        value = json.loads((p.base / relative).read_text())
        if which == "stable-identity":
            value["identity"]["scorer"]["scorer_version"] = "legacy"
        else:
            value["sha256"]["scores_ab.jsonl"] = "f" * 64
        save(p.base / relative, value)
        p.freeze["dependencies_sha256"][relative] = p.runner._sha(p.base / relative)
    reseal(p)
    with pytest.raises(ValueError):
        p.runner.check(expected_sha256=p.sha)


@pytest.mark.parametrize("kind", ["duplicate", "missing", "wrong-letter", "wrong-prompt", "wrong-order"])
def test_context_identity_coverage_rejected(checkpoint, kind):
    p = checkpoint
    if kind == "duplicate":
        p.study[-1] = deepcopy(p.study[0])
    elif kind == "missing":
        p.study.pop()
    elif kind == "wrong-letter":
        p.study[0]["letters"] = {"incumbent": "B", "alternative": "A"}
    elif kind == "wrong-prompt":
        p.study[0]["text"] += "changed"
    else:
        p.study[0], p.study[1] = p.study[1], p.study[0]
    with pytest.raises(ValueError):
        p.runner.check(expected_sha256=p.sha)


def test_exact_gate_selection_is_design_only(checkpoint):
    p = checkpoint
    selected = p.runner._bridge(p.historical)
    for row in selected:
        assert row["condition"] in ("a", "b")
        assert row["b_id"] == min(other["b_id"] for other in p.historical if other["problem_id"] == row["problem_id"])
    extrema = p.runner._extrema(p.study)
    for arm, shortest, longest in zip(p.runner.ARMS, extrema[::2], extrema[1::2], strict=True):
        rows = [row for row in p.study if row["condition"] == arm]
        assert shortest is min(rows, key=lambda row: (row["n_tokens"], p.runner._tie(row)))
        assert longest is min(rows, key=lambda row: (-row["n_tokens"], p.runner._tie(row)))
    repeats = p.runner._repeat_inputs(p.study)
    assert len({p.runner._key(row) for row in repeats}) == 2
    assert repeats == sorted({p.runner._key(row): row for row in extrema}.values(),
                             key=lambda row: (-row["n_tokens"], p.runner._tie(row)))[:2]


def test_complete_one_shot_run_and_cpu_replay(checkpoint, monkeypatch):
    p = checkpoint
    receipt = run(p)
    assert receipt["status"] == "complete" and receipt["forward_count"] == 326
    assert receipt["condition_counts"] == {arm: 92 for arm in p.runner.ARMS}
    assert len(p.calls) == 326 and p.events.count("cool") == 326
    assert {path.name for path in p.runner._root().iterdir()} == p.runner.FILES
    assert len(p.reconstructions) == 1
    no_runtime(p, monkeypatch)
    assert verify(p) == receipt
    assert len(p.calls) == 326 and len(p.reconstructions) == 2
    with pytest.raises(FileExistsError):
        p.runner.check(expected_sha256=p.sha)
    with pytest.raises(FileExistsError):
        run(p)
    assert len(p.calls) == 326


def test_no_prompt_hash_deduplication(checkpoint):
    p = checkpoint
    for name in ("text", "sha256", "n_tokens"):
        p.study[1][name] = p.study[0][name]
    run(p)
    assert len(p.calls) == 326
    scores = p.runner._rows(p.runner._root() / "scores.jsonl")
    assert scores[0]["key"] != scores[1]["key"]
    assert scores[0]["prompt_sha256"] == scores[1]["prompt_sha256"]


def test_existing_empty_root_is_not_resumable(checkpoint):
    p = checkpoint
    p.runner._root().mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run(p)
    assert not p.calls and not p.events


@pytest.mark.parametrize("which", ["hardware", "scorer"])
def test_wrong_live_identity_blocks_all_forwards(checkpoint, which):
    p = checkpoint
    if which == "hardware":
        p.hardware["driver"] = "wrong"
    else:
        p.report["revision"] = "wrong"
    with pytest.raises(ValueError):
        run(p)
    assert not p.calls and not (p.runner._root() / "receipt.json").exists()
    assert not (p.runner._root() / "scores.jsonl").exists()


@pytest.mark.parametrize("index,delta", [(1, 0.00002), (47, 0.00002)])
def test_bridge_and_repeat_raw_tolerance_blocks_study(checkpoint, index, delta):
    p = checkpoint
    def hook(scorer, result, count):
        if count == index:
            result.logprob["A"] += delta
    p.hook = hook
    with pytest.raises(ValueError, match="drift"):
        run(p)
    assert len(p.calls) == index
    assert not (p.runner._root() / "scores.jsonl").exists()
    assert not (p.runner._root() / "receipt.json").exists()
    with pytest.raises(ValueError):
        verify(p)
    with pytest.raises(FileExistsError):
        run(p)


def test_subtolerance_bridge_drift_is_accepted(checkpoint):
    p = checkpoint
    def hook(scorer, result, count):
        if count == 1:
            result.logprob["A"] += 0.000009
    p.hook = hook
    assert run(p)["status"] == "complete"
    assert verify(p)["status"] == "complete"


@pytest.mark.parametrize("index", [49, 50])
def test_each_sanity_order_gates_before_study(checkpoint, index):
    p = checkpoint
    def hook(scorer, result, count):
        if count == index:
            result.logprob.update({"A": -2.0, "B": -2.0})
    p.hook = hook
    with pytest.raises(ValueError, match="sanity"):
        run(p)
    assert len(p.calls) == index and not (p.runner._root() / "scores.jsonl").exists()


@pytest.mark.parametrize("values", [{"A": float("nan"), "B": -2.0}, {"A": 0.01, "B": -2.0},
                                    {"A": -0.01, "B": -0.01}, {"A": -1.0}, {"A": -1.0, "B": float("-inf")}])
def test_invalid_full_vocab_logps_fail_closed(checkpoint, values):
    p = checkpoint
    def hook(scorer, result, count):
        if count == 51:
            result.logprob.clear()
            result.logprob.update(values)
    p.hook = hook
    with pytest.raises(ValueError):
        run(p)
    assert len(p.calls) == 51 and not (p.runner._root() / "receipt.json").exists()
    assert (p.runner._root() / "scores.jsonl").read_bytes() == b""


def test_mid_study_failure_leaves_only_durable_unusable_partial(checkpoint):
    p = checkpoint
    def hook(scorer, result, count):
        if count == 54:
            raise RuntimeError("synthetic interruption")
    p.hook = hook
    with pytest.raises(RuntimeError, match="interruption"):
        run(p)
    assert len(p.runner._rows(p.runner._root() / "scores.jsonl")) == 3
    assert not (p.runner._root() / "receipt.json").exists()
    with pytest.raises(ValueError):
        verify(p)
    with pytest.raises(FileExistsError):
        run(p)


@pytest.mark.parametrize("kind", ["byte-tamper", "missing-file", "extra-file", "symlink", "duplicate-score", "missing-score",
                                  "wrong-letter", "non-normalized", "wrong-scorer", "thermal", "gate-raw", "repeat-raw", "sanity-raw"])
def test_portable_verifier_replays_semantics_not_only_hashes(checkpoint, monkeypatch, kind):
    p = checkpoint
    run(p)
    root = p.runner._root()
    if kind == "byte-tamper":
        with (root / "scores.jsonl").open("a") as handle:
            handle.write("{}\n")
    elif kind == "missing-file":
        (root / "thermal.jsonl").unlink()
    elif kind == "extra-file":
        (root / "unexpected.json").write_text("{}\n")
    elif kind == "symlink":
        (root / "thermal.jsonl").unlink()
        (root / "thermal.jsonl").symlink_to(p.stage / "PROTOCOL.md")
    elif kind in ("gate-raw", "repeat-raw", "sanity-raw"):
        report = read_export(p, "diagnostics.json")
        field = {"gate-raw": "bridge", "repeat-raw": "repeats", "sanity-raw": "sanity"}[kind]
        report[field][0]["logprob"]["A"] -= 0.1 if kind != "sanity-raw" else 100
        if kind == "sanity-raw":
            report[field][0]["logprob"]["B"] = -100.0
        save(root / "diagnostics.json", report)
        # Bind scientific rows to the modified diagnostics, so raw gate replay is necessary.
        scores = p.runner._rows(root / "scores.jsonl")
        for score in scores:
            score["diagnostics_sha256"] = p.runner._sha(root / "diagnostics.json")
        lines(root / "scores.jsonl", scores)
        rehash_export(p)
    elif kind == "wrong-scorer":
        receipt = read_export(p, "receipt.json")
        receipt["identity_after_study"]["scorer"]["head_dtype"] = "torch.bfloat16"
        save(root / "receipt.json", receipt)
    elif kind == "thermal":
        rows = p.runner._rows(root / "thermal.jsonl")
        rows[0]["paused"] = True
        lines(root / "thermal.jsonl", rows)
        rehash_export(p)
    else:
        scores = p.runner._rows(root / "scores.jsonl")
        if kind == "duplicate-score":
            scores[-1] = deepcopy(scores[0])
        elif kind == "missing-score":
            scores.pop()
        elif kind == "wrong-letter":
            scores[0]["letters"] = {"incumbent": "B", "alternative": "A"}
        else:
            scores[0]["logprob_A"] = scores[0]["logprob_B"] = -0.01
            scores[0]["logodds_keep"] = 0.0
        lines(root / "scores.jsonl", scores)
        rehash_export(p)
    no_runtime(p, monkeypatch)
    with pytest.raises((ValueError, OSError)):
        verify(p)
    assert len(p.calls) == 326


def test_cli_returns_single_success_json_without_runtime(checkpoint, monkeypatch, capsys):
    p = checkpoint
    no_runtime(p, monkeypatch)
    assert p.runner.main(["--check", "--expect-stage-sha256", p.sha]) == 0
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 1 and json.loads(output[0])["status"] == "not-started"
    with pytest.raises(SystemExit):
        p.runner.main(["--check", "--run", "--expect-stage-sha256", p.sha])
