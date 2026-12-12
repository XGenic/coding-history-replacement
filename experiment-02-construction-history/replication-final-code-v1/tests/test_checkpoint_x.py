"""Behavioral boundaries for the one-shot public-only replication X gate."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


STAGE = Path(__file__).resolve().parents[1]


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("replication_checkpoint_x_tests", STAGE / "checkpoint_x.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    legacy = runner._legacy()
    root = tmp_path / "runs" / runner.RUN_ID
    root.mkdir(parents=True)
    from exp02.problems import PublicProblem

    public = [PublicProblem(
        id=f"problem-{index}", title=f"Problem {index}", statement="Return the value.",
        starter_code="class Solution:\n    def solve(self, value):\n        pass\n",
        func_name="solve", visible_tests=({"input": "1", "output": "1"},),
    ) for index in range(59)]
    dataset = {
        "run_id": runner.RUN_ID, "dataset_version": runner.DATASET_VERSION,
        "split": runner.SPLIT, "problem_ids": [problem.id for problem in public],
        "protocol_sha256": runner.sha256_file(runner.PROTOCOL),
    }
    (root / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    (root / "roster.json").write_text("[]\n", encoding="utf-8")
    (root / "public_problems.jsonl").write_text("", encoding="utf-8")
    digest = runner.sha256_file(root / "dataset.json")
    loads = []

    def load_public(directory, *, expected_sha256):
        loads.append((directory, expected_sha256))
        if runner.sha256_file(directory / "dataset.json") != expected_sha256:
            raise ValueError("Dataset differs from the controller-held SHA256")
        return public

    monkeypatch.setattr(runner.prepare, "load_public", load_public)

    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return 256

        def decode(self, tokens, **kwargs):
            return bytes(tokens).decode("utf-8")

    tokenizer = Tokenizer()
    monkeypatch.setattr(runner.chat, "load_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(runner.chat, "render", lambda model, messages, *, add_generation_prompt: (
        json.dumps(messages, sort_keys=True) + ("assistant:" if add_generation_prompt else "")
    ))
    monkeypatch.setattr(runner.chat, "encode", lambda model, text: list(text.encode("utf-8")))
    props = {
        "build_info": "b1-620d222", "model_path": str(runner.chat.MODELS["qwen"].gguf_path),
        "model_alias": "qwen3.5-9b-q8_0.gguf|NVIDIA A100 80GB PCIe|driver 570.195.03",
        "model_ftype": "Q8_0", "total_slots": 8,
        "default_generation_settings": {"n_ctx": 16384},
    }
    metadata = {
        "props": props, "n_parallel": 8, "ctx_per_slot": 16384,
        "slots": [{"id": index, "n_ctx": 16384} for index in range(8)],
    }
    calls = []
    replies = {"text": "No code supplied."}

    class Server:
        n_parallel = 8
        ctx_per_slot = 16384

        def __init__(self, model, *, run_dir, server_url, **kwargs):
            self.root = run_dir
            self.url = server_url
            self.props = props

        def __enter__(self):
            runner.create_json(self.root / "server_props-qwen.json", {
                "server_url": self.url, **metadata,
            })
            return self

        def __exit__(self, *args):
            pass

        def complete(self, prompt_ids, *, seed, max_tokens):
            calls.append(seed)
            text = replies["text"]
            return SimpleNamespace(
                text=text, token_ids=[*text.encode("utf-8"), 256],
                n_prompt_tokens=len(prompt_ids), stop_reason="eos",
                sampler=runner.hard._sampling(seed, prompt_ids),
            )

    monkeypatch.setattr(runner.llm_server, "LlamaServer", Server)
    monkeypatch.setattr(runner.llm_server, "remote_server_props", lambda url: metadata)
    monkeypatch.setattr(runner.llm_server, "server_build_info", lambda: {
        "commit": runner.LLAMA_COMMIT, "binary": "/host-specific/llama-server",
    })
    monkeypatch.setattr(legacy, "_hardware", lambda: dict(runner.GPU))
    sandbox_description = {
        "version": runner.sandbox.SANDBOX_VERSION,
        "namespaces": "--unshare-all", "python_flags": ["-I", "-S"],
    }
    monkeypatch.setattr(legacy, "_sandbox_preflight", lambda: dict(sandbox_description))
    real_sha = runner.sha256_file
    monkeypatch.setattr(runner, "sha256_file", lambda path: (
        runner.GGUF_SHA256 if path == runner.chat.MODELS["qwen"].gguf_path else real_sha(path)
    ))

    def read_rows():
        return [json.loads(line) for line in (root / "transcripts.jsonl").read_text().splitlines()]

    def write_rows(rows):
        (root / "transcripts.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
        )

    def rehash_receipt():
        receipt_path = root / "receipt.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["artifacts_sha256"] = runner._artifact_hashes(root)
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    return SimpleNamespace(
        runner=runner, legacy=legacy, root=root, public=public, digest=digest,
        loads=loads, calls=calls, metadata=metadata, replies=replies,
        read_rows=read_rows, write_rows=write_rows, rehash_receipt=rehash_receipt,
    )


def _forbidden(*args, **kwargs):
    pytest.fail("Unauthorized paid/runtime action")


def _forbid_paid(p, monkeypatch):
    monkeypatch.setattr(p.legacy, "_hardware", _forbidden)
    monkeypatch.setattr(p.legacy, "_sandbox_preflight", _forbidden)
    monkeypatch.setattr(p.runner.llm_server, "remote_server_props", _forbidden)
    monkeypatch.setattr(p.runner.llm_server, "server_build_info", _forbidden)
    monkeypatch.setattr(p.runner.llm_server, "LlamaServer", _forbidden)
    monkeypatch.setattr(p.runner.sandbox, "run", _forbidden)
    monkeypatch.setattr(p.runner, "sha256_file", lambda path: (
        _forbidden() if path == p.runner.chat.MODELS["qwen"].gguf_path
        else p.runner.hard_dev._file_sha(path)
    ))


def test_check_is_pristine_read_only_and_zero_runtime(checkpoint, monkeypatch):
    p = checkpoint
    _forbid_paid(p, monkeypatch)
    monkeypatch.setattr(p.runner.chat, "load_tokenizer", _forbidden)
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    result = p.runner.check(p.root, expected_sha256=p.digest)
    assert result["n_complete"] == 0 and result["n_pending"] == 59
    assert result["paid_preflight_performed"] is False
    assert p.loads == [(p.root, p.digest)]
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


@pytest.mark.parametrize("action", ["check", "build", "verify_complete"])
@pytest.mark.parametrize("digest", [None, "", "a" * 63, "A" * 64])
def test_every_action_requires_controller_pin(checkpoint, monkeypatch, action, digest):
    p = checkpoint
    _forbid_paid(p, monkeypatch)
    with pytest.raises(ValueError, match="trusted controller"):
        getattr(p.runner, action)(p.root, expected_sha256=digest)
    assert p.loads == []
    assert {path.name for path in p.root.iterdir()} == p.runner.PUBLIC_ARTIFACTS


def test_wrong_controller_digest_never_consumes_attempt(checkpoint, monkeypatch):
    p = checkpoint
    _forbid_paid(p, monkeypatch)
    with pytest.raises(ValueError, match="controller-held"):
        p.runner.build(p.root, expected_sha256="0" * 64)
    assert {path.name for path in p.root.iterdir()} == p.runner.PUBLIC_ARTIFACTS


@pytest.mark.parametrize("field,value", [
    ("run_id", "feasibility-hard-v4"), ("dataset_version", "lcb-hard-reserve-feasibility-v4"),
    ("split", "dev"),
])
def test_mismatched_run_cannot_enter_paid_preflight(checkpoint, monkeypatch, field, value):
    p = checkpoint
    dataset_path = p.root / "dataset.json"
    dataset = json.loads(dataset_path.read_text())
    dataset[field] = value
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    _forbid_paid(p, monkeypatch)
    with pytest.raises(ValueError, match="dataset/run/split"):
        p.runner.build(p.root, expected_sha256=p.runner.sha256_file(dataset_path))
    assert not (p.root / "attempt.json").exists()


def test_duplicate_or_reduced_cohort_is_never_silently_skipped(checkpoint):
    p = checkpoint
    p.public[-1] = p.public[0]
    with pytest.raises(ValueError, match="59 distinct"):
        p.runner.check(p.root, expected_sha256=p.digest)


@pytest.mark.parametrize("name,content", [
    ("transcripts.jsonl", '{"partial":true}\n'), ("attempt.json", "{}\n"),
    ("hidden_runs.jsonl", ""), ("receipt.json", "{}\n"),
])
def test_existing_partial_or_other_stage_refuses_build_without_repair(checkpoint, monkeypatch, name, content):
    p = checkpoint
    (p.root / name).write_text(content, encoding="utf-8")
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    _forbid_paid(p, monkeypatch)
    with pytest.raises(ValueError, match="cannot be resumed"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


def test_failed_preflight_permanently_consumes_attempt(checkpoint, monkeypatch):
    p = checkpoint
    calls = []

    def hardware_failure():
        calls.append(True)
        raise ValueError("Wrong live hardware")

    monkeypatch.setattr(p.legacy, "_hardware", hardware_failure)
    with pytest.raises(ValueError, match="Wrong live hardware"):
        p.runner.build(p.root, expected_sha256=p.digest)
    marker = (p.root / "attempt.json").read_bytes()
    with pytest.raises(ValueError, match="cannot be resumed"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert len(calls) == 1 and p.calls == []
    assert (p.root / "attempt.json").read_bytes() == marker


def test_fresh_attempt_generates_all_59_exact_seeded_loops_and_never_replays(checkpoint, monkeypatch):
    p = checkpoint
    result = p.runner.build(p.root, expected_sha256=p.digest)
    assert result["status"] == "complete" and result["n_generated"] == 59
    rows = p.read_rows()
    assert len(rows) == 59
    assert {row["key"] for row in rows} == {f"qwen|{problem.id}|0" for problem in p.public}
    assert sorted(p.calls) == sorted(
        p.runner.hard.hashed_seed("build", "qwen", problem.id, 0, index)
        for problem in p.public for index in range(3)
    )
    assert all(row["stop_reason"] == "max_rounds" and len(row["rounds"]) == 3 for row in rows)
    receipt = json.loads((p.root / "receipt.json").read_text())
    assert set(receipt["artifacts_sha256"]) == p.runner.ARTIFACTS - {"receipt.json"}
    assert set(path.name for path in p.root.iterdir()) == p.runner.ARTIFACTS
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    _forbid_paid(p, monkeypatch)
    assert p.runner.verify_complete(p.root, expected_sha256=p.digest)["n_complete"] == 59
    with pytest.raises(ValueError, match="cannot be resumed"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


def test_visible_pass_ends_each_loop_without_extra_feedback_rounds(checkpoint, monkeypatch):
    p = checkpoint
    p.replies["text"] = "```python\nclass Solution:\n    def solve(self, value):\n        return value\n```"
    monkeypatch.setattr(p.runner.sandbox, "run", lambda *args, **kwargs: p.runner.sandbox.RunResult(
        "ok", (p.runner.sandbox.TestResult(0, "pass", ""),), 1, 1,
    ))
    p.runner.build(p.root, expected_sha256=p.digest)
    assert len(p.calls) == 59
    assert all(len(row["rounds"]) == 1 and row["stop_reason"] == "visible_pass" for row in p.read_rows())
    assert p.runner.verify_complete(p.root, expected_sha256=p.digest)["status"] == "complete"


def test_completion_verifier_refuses_partial_before_loading_tokenizer(checkpoint, monkeypatch):
    p = checkpoint
    _forbid_paid(p, monkeypatch)
    monkeypatch.setattr(p.runner.chat, "load_tokenizer", _forbidden)
    with pytest.raises(ValueError, match="missing="):
        p.runner.verify_complete(p.root, expected_sha256=p.digest)


@pytest.mark.parametrize("change", [
    "binding", "duplicate", "foreign_model", "extra_loop", "incomplete", "error",
    "seed", "sampler", "token_hash", "token_text", "final_code", "feedback", "torn", "partial",
])
def test_rehashed_invalid_histories_still_fail_actual_replay(checkpoint, change):
    p = checkpoint
    p.runner.build(p.root, expected_sha256=p.digest)
    rows = p.read_rows()
    row = rows[0]
    if change == "binding":
        row["binding"]["run_id"] = "another-run"
    elif change == "duplicate":
        rows[-1] = deepcopy(row)
    elif change == "foreign_model":
        row["model"] = "ministral"
    elif change == "extra_loop":
        row["loop_index"] = 1
    elif change == "incomplete":
        row["rounds"].pop()
        row["messages"] = row["messages"][:-2]
    elif change == "error":
        row["stop_reason"] = "error"
        row["error"] = {"type": "ValueError", "message": "failed"}
    elif change == "seed":
        row["rounds"][0]["seed"] += 1
    elif change == "sampler":
        row["rounds"][0]["sampler"]["temperature"] = 0.9
    elif change == "token_hash":
        row["rounds"][0]["completion_token_ids_sha256"] = "0" * 64
    elif change == "token_text":
        turn = row["rounds"][0]
        turn["completion_token_ids"][0] = ord("X")
        turn["completion_token_ids_sha256"] = p.runner.build_loop._token_hash(turn["completion_token_ids"])
    elif change == "final_code":
        row["final_code"] = "class Solution: pass"
    elif change == "feedback":
        row["messages"][2]["content"] = "Private grading says try again"
    elif change == "partial":
        rows.pop()
    p.write_rows(rows)
    if change == "torn":
        path = p.root / "transcripts.jsonl"
        path.write_bytes(path.read_bytes().rstrip(b"\n"))
    p.rehash_receipt()
    with pytest.raises(ValueError):
        p.runner.verify_complete(p.root, expected_sha256=p.digest)
    assert len(p.calls) == 59 * 3


@pytest.mark.parametrize("artifact", ["attempt.json", "server_props-qwen.json", "generation_identity-qwen.json"])
def test_receipt_hashes_bind_every_portable_export(checkpoint, artifact):
    p = checkpoint
    p.runner.build(p.root, expected_sha256=p.digest)
    with (p.root / artifact).open("a", encoding="utf-8") as handle:
        handle.write(" ")
    with pytest.raises(ValueError, match="artifact hashes"):
        p.runner.verify_complete(p.root, expected_sha256=p.digest)


def test_controller_accepts_relocated_host_paths_without_weights_or_gpu(checkpoint, monkeypatch):
    p = checkpoint
    p.runner.build(p.root, expected_sha256=p.digest)
    snapshot_path = p.root / "server_props-qwen.json"
    snapshot = json.loads(snapshot_path.read_text())
    snapshot["props"]["model_path"] = "/host/install/models/qwen3.5-9b-q8_0.gguf"
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    props_hash = p.runner.hard.sha256_text(json.dumps(snapshot["props"], sort_keys=True))
    rows = p.read_rows()
    for row in rows:
        row["server_props_sha256"] = props_hash
    p.write_rows(rows)
    p.rehash_receipt()
    _forbid_paid(p, monkeypatch)
    assert p.runner.verify_complete(p.root, expected_sha256=p.digest)["status"] == "complete"


@pytest.mark.parametrize("field,value", [("n_parallel", 4), ("ctx_per_slot", 8192), ("slots", [])])
def test_live_actual_slots_not_just_requested_configuration_are_required(checkpoint, field, value):
    p = checkpoint
    p.metadata[field] = value
    with pytest.raises(ValueError, match="Server must|Actual server slots"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert (p.root / "attempt.json").exists() and p.calls == []
    assert not (p.root / "receipt.json").exists()


def test_foreign_cached_prepare_cannot_cross_contaminate_legacy_helpers(checkpoint, monkeypatch):
    p = checkpoint
    monkeypatch.setitem(sys.modules, "prepare", SimpleNamespace(__file__=str(STAGE / "prepare.py")))
    with pytest.raises(ValueError, match="Foreign cached prepare"):
        p.runner.check(p.root, expected_sha256=p.digest)
    assert p.calls == []


def test_cached_gguf_mismatch_consumes_attempt_without_generation(checkpoint, monkeypatch):
    p = checkpoint
    real_sha = p.runner.sha256_file
    monkeypatch.setattr(p.runner, "sha256_file", lambda path: (
        "0" * 64 if path == p.runner.chat.MODELS["qwen"].gguf_path else real_sha(path)
    ))
    monkeypatch.setattr(p.legacy, "_sandbox_preflight", _forbidden)
    with pytest.raises(ValueError, match="Cached Qwen GGUF"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert (p.root / "attempt.json").exists() and p.calls == []
    assert not (p.root / "receipt.json").exists()


def test_correct_model_basename_at_wrong_live_path_is_rejected(checkpoint):
    p = checkpoint
    p.metadata["props"]["model_path"] = "/another/install/models/qwen3.5-9b-q8_0.gguf"
    with pytest.raises(ValueError, match="Server must be pinned Qwen"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert (p.root / "attempt.json").exists() and p.calls == []


def test_rehashed_receipt_cannot_move_an_attempt_to_another_run(checkpoint):
    p = checkpoint
    p.runner.build(p.root, expected_sha256=p.digest)
    path = p.root / "attempt.json"
    attempt = json.loads(path.read_text())
    attempt["binding"]["run_id"] = "another-run"
    path.write_text(json.dumps(attempt), encoding="utf-8")
    p.rehash_receipt()
    with pytest.raises(ValueError, match="Permanent attempt marker"):
        p.runner.verify_complete(p.root, expected_sha256=p.digest)


def test_cli_requires_digest_and_mutually_exclusive_modes(checkpoint):
    p = checkpoint
    for args in (["--check"], ["--build"], ["--verify-complete"],
                 ["--check", "--build", "--expect-sha256", p.digest]):
        with pytest.raises(SystemExit) as error:
            p.runner.main(args)
        assert error.value.code == 2
