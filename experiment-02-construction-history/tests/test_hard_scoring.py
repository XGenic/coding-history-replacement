"""Public-only hard-development gates: no model, private suite or raw data needed."""

from contextlib import nullcontext
from copy import deepcopy
import json

import pytest

from exp02 import benchmark, chat, cli, common, contexts as context_builder, hard_scoring, protocol, scorer
from exp02.hard_dev import DATASET_VERSION, RUN_ID
from exp02.problems import DATASET_VERSION as PILOT_DATASET_VERSION, PublicProblem
from exp02.prompts import build_prompt


def _json(path, value):
    path.write_text(json.dumps(value) + "\n")


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _replay(item, problem, transcripts, conditions):
    rows = context_builder.build_contexts(item, problem, transcripts, conditions=conditions)
    for row in rows:
        row["binding"] = item["binding"]
        row["spans"] = {name: [list(span) for span in spans] for name, spans in row["spans"].items()}
    return rows


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    root = tmp_path / "runs" / RUN_ID
    root.mkdir(parents=True)
    _json(root / "dataset.json", {"dataset_version": DATASET_VERSION, "split": "dev"})
    _json(root / "generation_plan.json", {"fixed": "generation plan"})
    public = [PublicProblem(str(index), f"Problem {index}", f"Public statement {index}",
                            "class Solution:\n def solve(self, n): pass", "solve", ())
              for index in range(10)]
    monkeypatch.setattr(hard_scoring, "verify_frozen", lambda checked: public if checked == root else pytest.fail("wrong root"))
    binding = {
        "run_id": RUN_ID, "dataset_version": DATASET_VERSION,
        "plan_sha256": common.sha256_file(root / "generation_plan.json"),
        "dataset_sha256": common.sha256_file(root / "dataset.json"),
    }
    item = {
        "binding": binding, "problem_id": "0", "n_hidden": 8,
        "a": {"code": "def solve(n): return n", "n_pass": 3, "transcript_key": "qwen|0|0"},
        "bs": [{"b_id": "s00", "code": "def solve(n): return n + 1", "n_pass": 5, "target": 1}],
    }
    _jsonl(root / "items.jsonl", [item])
    transcript = {
        "binding": binding, "key": "qwen|0|0", "problem_id": "0", "model": "qwen", "loop_index": 0,
        "messages": [
            {"role": "user", "content": build_prompt(public[0])},
            {"role": "assistant", "content": "Use the input unchanged.\n```python\ndef solve(n): return n\n```"},
        ],
    }
    _jsonl(root / "transcripts.jsonl", [transcript])
    contexts = _replay(item, public[0], {transcript["key"]: transcript}, hard_scoring.PRIMARY)
    _jsonl(root / "contexts.jsonl", contexts)
    monkeypatch.setattr(common, "EXP_DIR", tmp_path)
    monkeypatch.setattr(scorer, "_gpu_name", lambda: "Test GPU")
    return root, item, contexts


def _scorer_report():
    return {
        "model": chat.MODELS["qwen"].hf_id, "revision": chat.MODELS["qwen"].revision,
        "text_only": True, "precision": "bf16", "quantization": None,
        "dtype": "torch.bfloat16", "scorer_version": scorer.SCORER_VERSION,
        "head_dtype": scorer.HEAD_DTYPE, "head_matmul_precision": "ieee", "gpu_name": "Test GPU",
    }


def _benchmark(root, contexts):
    report = {
        "run_id": RUN_ID, "precision": "bf16", "dataset_version": DATASET_VERSION,
        "validation_version": hard_scoring.VALIDATION_VERSION, "ok": True,
        "contexts_sha256": common.sha256_file(root / "contexts.jsonl"),
        "input_sha256": hard_scoring.input_hashes(root), "scorer": _scorer_report(),
        "measurements": [{"condition": row["condition"], "prompt_sha256": row["sha256"],
                          "n_tokens": row["n_tokens"]} for row in benchmark.select_contexts(contexts)],
        "repeat_max_abs_logprob_difference": 0.0,
        "sanity": [{"order": order, "p_switch": 0.99} for order in hard_scoring.ORDERS],
    }
    _json(root / "benchmark_bf16.json", report)
    return report


@pytest.mark.parametrize("change", ["mixed_roster", "hash", "evaluation", "order", "condition", "missing_pair", "binding",
                                   "swapped_ab", "stripped_history", "lost_spans", "missing_transcripts"])
def test_tampered_contexts_fail_before_benchmark_model_load(handoff, monkeypatch, change):
    root, _item, contexts = handoff
    if change == "mixed_roster":
        contexts[0]["problem_id"] = "old-v2-problem"
    elif change == "hash":
        contexts[0]["text"] += "tampered"
    elif change == "evaluation":
        contexts[0]["text"] = contexts[0]["text"].replace("Public statement 0", "Foreign statement")
        contexts[0]["sha256"] = common.sha256_text(contexts[0]["text"])
        contexts[0]["spans"]["eval"][0][1] = len(contexts[0]["text"])
    elif change == "order":
        contexts[0]["order"] = "unbalanced"
    elif change == "condition":
        contexts[0]["condition"] = "c"
    elif change == "missing_pair":
        contexts.pop()
    elif change == "binding":
        contexts[0]["binding"] = {**contexts[0]["binding"], "plan_sha256": "foreign-plan"}
    elif change == "swapped_ab":
        a = next(row for row in contexts if row["condition"] == "a")
        b = next(row for row in contexts if row["condition"] == "b" and row["order"] == a["order"])
        for name in ("text", "sha256", "n_tokens", "n_tokens_history", "spans", "history_flags"):
            a[name], b[name] = b[name], a[name]
    elif change == "stripped_history":
        a = next(row for row in contexts if row["condition"] == "a")
        d = next(row for row in contexts if row["condition"] == "d" and row["order"] == a["order"])
        for name in ("text", "sha256", "n_tokens", "n_tokens_history", "spans", "history_flags"):
            a[name] = deepcopy(d[name])
    elif change == "lost_spans":
        contexts[0]["spans"]["history_assistant"] = []
    elif change == "missing_transcripts":
        (root / "transcripts.jsonl").unlink()
    _jsonl(root / "contexts.jsonl", contexts)
    monkeypatch.setattr(benchmark, "Scorer", lambda **_kwargs: pytest.fail("must validate before GPU load"))
    with pytest.raises((ValueError, FileNotFoundError)):
        benchmark.benchmark_run(RUN_ID)
    assert not (root / "benchmark_bf16.json").exists()


@pytest.mark.parametrize("change", ["missing", "failed", "legacy", "wrong_dtype", "wrong_head", "wrong_gpu", "missing_measurement", "sanity", "drift", "plan", "context"])
def test_scoring_rejects_unqualified_benchmark_before_logs(handoff, monkeypatch, change):
    root, _item, contexts = handoff
    report = _benchmark(root, contexts)
    if change == "missing":
        (root / "benchmark_bf16.json").unlink()
    elif change == "failed":
        report["ok"] = False
    elif change == "legacy":
        report.pop("validation_version")
    elif change == "wrong_dtype":
        report["scorer"]["dtype"] = "torch.float32"
    elif change == "wrong_head":
        report["scorer"]["head_dtype"] = "torch.bfloat16"
    elif change == "wrong_gpu":
        report["scorer"]["gpu_name"] = "Different GPU"
    elif change == "missing_measurement":
        report["measurements"].pop()
    elif change == "sanity":
        report["sanity"][0]["p_switch"] = 0.5
    elif change == "drift":
        report["repeat_max_abs_logprob_difference"] = 0.1
    elif change == "plan":
        _json(root / "generation_plan.json", {"fixed": "changed"})
    elif change == "context":
        # Even a new self-consistent text hash cannot reuse an older benchmark.
        contexts[0]["text"] = "new prefix\n" + contexts[0]["text"]
        contexts[0]["sha256"] = common.sha256_text(contexts[0]["text"])
        contexts[0]["spans"]["eval"] = [[index + 11 for index in contexts[0]["spans"]["eval"][0]]]
        _jsonl(root / "contexts.jsonl", contexts)
    if change != "missing":
        _json(root / "benchmark_bf16.json", report)
    monkeypatch.setattr(scorer, "Scorer", lambda **_kwargs: pytest.fail("must reject before GPU load"))
    monkeypatch.setattr(scorer, "ThermalGuard", lambda *_args, **_kwargs: pytest.fail("must reject before logs"))
    with pytest.raises(ValueError):
        scorer.score_contexts(RUN_ID, ["d"])
    assert not list(root.glob("scores_*"))
    assert not (root / "thermal.jsonl").exists()


@pytest.mark.parametrize("change", [None, "equal_b", "replacement", "missing_order", "same_a"])
def test_optional_subset_keeps_primary_pairs_and_excludes_equal_aprime(handoff, change):
    root, item, contexts = handoff
    a_prime = {"code": "def solve(n): return n - 1", "n_pass": 3, "transcript_key": "ministral|0|0"}
    item["bs"].append({"b_id": "s01", "code": a_prime["code"], "n_pass": 3, "target": 0})
    problem = PublicProblem("0", "Problem 0", "Public statement 0",
                            "class Solution:\n def solve(self, n): pass", "solve", ())
    transcripts = {row["key"]: row for row in hard_scoring._rows(root / "transcripts.jsonl")}
    transcripts[a_prime["transcript_key"]] = {
        "binding": item["binding"], "key": a_prime["transcript_key"], "problem_id": "0",
        "model": "ministral", "loop_index": 0, "messages": [
            {"role": "user", "content": build_prompt(problem)},
            {"role": "assistant", "content": "Try subtracting one.\n```python\ndef solve(n): return n - 1\n```"},
        ],
    }
    _jsonl(root / "transcripts.jsonl", transcripts.values())
    contexts = _replay(item, problem, transcripts, hard_scoring.PRIMARY)
    contexts.extend(_replay({**item, "a_prime": a_prime, "bs": [item["bs"][0]]},
                            problem, transcripts, hard_scoring.OPTIONAL))
    match = {"binding": item["binding"], "problem_id": "0", "a_prime": a_prime,
             "eligible_b_ids": ["s00"], "excluded_b_ids": ["s01"]}
    if change == "equal_b":
        match.update(eligible_b_ids=["s00", "s01"], excluded_b_ids=[])
    elif change == "replacement":
        match["eligible_b_ids"].append("replacement-b")
    elif change == "missing_order":
        contexts.pop()
    elif change == "same_a":
        match["a_prime"] = dict(item["a"])
    _jsonl(root / "items.jsonl", [item])
    _jsonl(root / "matches.jsonl", [match])
    _jsonl(root / "contexts.jsonl", contexts)
    if change:
        with pytest.raises(ValueError):
            hard_scoring.validate_contexts(root)
    else:
        validated = hard_scoring.validate_contexts(root)
        assert len(validated) == 16
        assert {row["b_id"] for row in validated if row["condition"] in hard_scoring.OPTIONAL} == {"s00"}
        assert {row["b_id"] for row in validated if row["condition"] == "d"} == {"s00", "s01"}


def test_foreign_saved_score_cannot_contaminate_new_condition(handoff, monkeypatch):
    root, _item, contexts = handoff
    _benchmark(root, contexts)
    saved = {"problem_id": "v2-foreign", "condition": "d", "b_id": "s00", "order": "cur_first",
             "precision": "bf16", "gpu_name": "Test GPU", "scorer": _scorer_report(),
             "prompt_sha256": contexts[0]["sha256"]}
    path = root / "scores_d.jsonl"
    _jsonl(path, [saved])
    original = path.read_bytes()
    monkeypatch.setattr(scorer, "Scorer", lambda **_kwargs: pytest.fail("must reject foreign saved scores"))
    with pytest.raises(ValueError, match="outside the exact assembled contexts"):
        scorer.score_contexts(RUN_ID, ["a", "b"])
    assert path.read_bytes() == original
    assert not (root / "scores_a.jsonl").exists()


def test_int8_does_not_qualify_hard_benchmark_or_scoring(handoff):
    root, _item, contexts = handoff
    _benchmark(root, contexts)
    with pytest.raises(ValueError, match="requires bf16"):
        benchmark.benchmark_run(RUN_ID, precision="int8")
    with pytest.raises(ValueError, match="requires bf16"):
        scorer.score_contexts(RUN_ID, ["d"], precision="int8")
    assert not (root / "benchmark_int8.json").exists()
    assert not list(root.glob("scores_*"))


def test_benchmark_public_handoff_is_usable_for_d_then_ab(handoff, monkeypatch):
    root, _item, contexts = handoff
    by_text = {row["text"]: row for row in contexts}

    class Guard:
        def __init__(self, *_args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def wait_until_cool(self):
            return 0.0

        def stats(self):
            return {}

    class Model:
        def __init__(self, **_kwargs):
            self.gpu_name = "Test GPU"
            self.load_report = _scorer_report()
            self.last_forward_report = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def score(self, text, **_kwargs):
            preferred = "A" if "Option A is an alternative" in text else "B"
            return scorer.ScoreResult({preferred: -0.01, "B" if preferred == "A" else "A": -5.0},
                                      by_text[text]["n_tokens"] if text in by_text else 10, {})

    monkeypatch.setattr(benchmark, "Scorer", Model)
    monkeypatch.setattr(benchmark, "ThermalGuard", Guard)
    monkeypatch.setattr(benchmark, "gpu_lock", nullcontext)
    monkeypatch.setattr(scorer, "Scorer", Model)
    monkeypatch.setattr(scorer, "ThermalGuard", Guard)
    monkeypatch.setattr(scorer, "gpu_lock", lambda *_args: nullcontext())
    assert benchmark.benchmark_run(RUN_ID)["ok"] is True
    assert scorer.score_contexts(RUN_ID, ["d"]) == {"d": 2}
    assert scorer.score_contexts(RUN_ID, ["a", "b"]) == {"a": 2, "b": 2}
    saved = [json.loads(line) for line in (root / "scores_d.jsonl").read_text().splitlines()]
    assert {row["prompt_sha256"] for row in saved} == {row["sha256"] for row in contexts if row["condition"] == "d"}
    assert all(row["scorer"]["head_dtype"] == "torch.float32" for row in saved)
    assert not (root.parent.parent / "data").exists()


@pytest.mark.parametrize("run_id,version,split", [
    ("hard-copy", DATASET_VERSION, "dev"),
    (RUN_ID, PILOT_DATASET_VERSION, "dev"),
    (RUN_ID, DATASET_VERSION, "pilot_pool"),
    (RUN_ID, PILOT_DATASET_VERSION, "pilot_pool"),
])
def test_v3_identity_cannot_be_aliased_or_registered_as_pilot(tmp_path, monkeypatch, run_id, version, split):
    root = tmp_path / "runs" / run_id
    root.mkdir(parents=True)
    _json(root / "dataset.json", {"dataset_version": version, "split": split})
    monkeypatch.setattr(common, "EXP_DIR", tmp_path)
    with pytest.raises(ValueError, match="Hard-development"):
        hard_scoring.is_hard_run(root)
    with pytest.raises(ValueError, match="pilot_pool"):
        protocol.freeze_protocol(run_id)
    with pytest.raises(SystemExit) as error:
        cli.main(["score", "--run-id", run_id, "--conditions", "a"])
    assert error.value.code == 2
    assert not (root / "protocol_freeze.json").exists()
    assert not list(root.glob("scores_*"))


def test_v2_pilot_history_still_requires_protocol_freeze(tmp_path, monkeypatch):
    root = tmp_path / "runs" / "pilot-v2"
    root.mkdir(parents=True)
    _json(root / "dataset.json", {"dataset_version": PILOT_DATASET_VERSION, "split": "pilot_pool"})
    monkeypatch.setattr(common, "EXP_DIR", tmp_path)
    with pytest.raises(SystemExit) as error:
        cli.main(["score", "--run-id", "pilot-v2", "--conditions", "a,b"])
    assert error.value.code == 2
    assert not list(root.glob("scores_*"))


@pytest.mark.parametrize("command", ["build", "screen", "contexts"])
def test_v2_generation_entrypoints_reject_hard_roster(handoff, command):
    root, _item, _contexts = handoff
    saved_transcripts = (root / "transcripts.jsonl").read_bytes()
    args = [command, "--run-id", RUN_ID]
    if command == "build":
        args.extend(["--model", "qwen", "--split", "dev", "--loop-index", "0"])
    elif command == "screen":
        args.extend(["--split", "dev"])
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert (root / "transcripts.jsonl").read_bytes() == saved_transcripts
