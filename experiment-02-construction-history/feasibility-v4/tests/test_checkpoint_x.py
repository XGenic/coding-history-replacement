"""Offline consumer-visible boundaries for the separately authorized X runner."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager

import pytest

from exp02 import build_loop, chat, hard_rehearsal as hard, sandbox
from exp02.common import hashed_seed, sha256_file
from exp02.problems import PublicProblem


V4 = Path(__file__).resolve().parents[1]


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(V4))
    spec = importlib.util.spec_from_file_location("feasibility_checkpoint_x", V4 / "checkpoint_x.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    root = tmp_path / "runs" / runner.RUN_ID
    root.mkdir(parents=True)
    public = [PublicProblem(
        id=f"problem-{index}", title=f"Problem {index}", statement="Return the value.",
        starter_code="class Solution:\n    def solve(self, value):\n        pass\n",
        func_name="solve", visible_tests=({"input": "1", "output": "1"},),
    ) for index in range(30)]
    dataset = {
        "run_id": runner.RUN_ID, "dataset_version": runner.DATASET_VERSION,
        "split": "feasibility", "problem_ids": [p.id for p in public],
        "protocol_sha256": sha256_file(runner.PROTOCOL),
    }
    (root / "dataset.json").write_text(json.dumps(dataset))
    (root / "roster.json").write_text("[]\n")
    (root / "public_problems.jsonl").write_text("")
    digest = sha256_file(root / "dataset.json")
    loads = []

    def load_public(directory, *, expected_sha256=None):
        loads.append((directory, expected_sha256))
        if expected_sha256 is not None and sha256_file(directory / "dataset.json") != expected_sha256:
            raise ValueError("Dataset differs from the controller-held SHA256")
        return public

    monkeypatch.setattr(runner.prepare, "load_public", load_public)
    binding = {
        "run_id": runner.RUN_ID, "dataset_version": runner.DATASET_VERSION,
        "dataset_sha256": digest, "plan_sha256": dataset["protocol_sha256"],
    }
    props = {
        "build_info": "b1-620d222", "model_path": str(chat.MODELS["qwen"].gguf_path),
        "model_alias": "qwen3.5-9b-q8_0.gguf|NVIDIA A100 80GB PCIe|driver 570.195.03",
        "model_ftype": "Q8_0", "total_slots": 8,
        "default_generation_settings": {"n_ctx": 16384},
    }
    metadata = {
        "props": props, "n_parallel": 8, "ctx_per_slot": 16384,
        "slots": [{"id": index, "n_ctx": 16384} for index in range(8)],
    }

    def render(model, messages, *, add_generation_prompt):
        return json.dumps(messages, sort_keys=True) + ("assistant:" if add_generation_prompt else "")

    monkeypatch.setattr(chat, "render", render)
    monkeypatch.setattr(chat, "encode", lambda model, text: list(text.encode()))
    monkeypatch.setattr(chat, "load_tokenizer", lambda model: None)
    calls = []

    class Server:
        n_parallel = 8
        ctx_per_slot = 16384

        def __init__(self):
            self.props = props

        def complete(self, prompt_ids, *, seed, max_tokens):
            calls.append(seed)
            return SimpleNamespace(
                text="No code supplied.", token_ids=[1], n_prompt_tokens=len(prompt_ids),
                stop_reason="eos", sampler=hard._sampling(seed, prompt_ids),
            )

    server = Server()

    def save_rows(rows):
        (root / "server_props-qwen.json").write_text(json.dumps({"server_url": runner.SERVER_URL, **metadata}))
        (root / "generation_identity-qwen.json").write_text(json.dumps({
            "binding": binding, "model": "qwen", "gguf_sha256": runner.GGUF_SHA256,
        }))
        (root / "transcripts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def row(problem):
        record = build_loop.run_build_loop(problem, "qwen", 0, server, max_tokens=4096)
        return {**record, "binding": binding, "role": "x",
                "server_props_sha256": hard.sha256_text(json.dumps(props, sort_keys=True))}

    @contextmanager
    def attached(directory, model, run_binding, url):
        save_rows([]) if not (root / "transcripts.jsonl").exists() else None
        yield server, {"server_props_sha256": hard._props(root, "qwen", binding)}

    monkeypatch.setattr(runner.llm_server, "remote_server_props", lambda url: metadata)
    monkeypatch.setattr(hard, "_server", attached)
    monkeypatch.setattr(runner, "_hardware", lambda: runner.GPU)
    monkeypatch.setattr(runner, "_sandbox_preflight", lambda: {})
    real_sha = runner.sha256_file
    monkeypatch.setattr(runner, "sha256_file", lambda path: (
        runner.GGUF_SHA256 if path == chat.MODELS["qwen"].gguf_path else real_sha(path)
    ))
    monkeypatch.setattr(runner.llm_server, "server_build_info", lambda: {"commit": runner.LLAMA_COMMIT})
    return SimpleNamespace(runner=runner, root=root, public=public, binding=binding, digest=digest,
                           loads=loads, row=row, save_rows=save_rows, calls=calls, metadata=metadata)


def _forbidden(*args, **kwargs):
    pytest.fail("An unauthorized paid/preflight action was reached")


def test_check_is_read_only_and_requires_no_paid_runtime(checkpoint, monkeypatch):
    p = checkpoint
    for name in ("_hardware", "_sandbox_preflight"):
        monkeypatch.setattr(p.runner, name, _forbidden)
    monkeypatch.setattr(p.runner.llm_server, "remote_server_props", _forbidden)
    monkeypatch.setattr(chat, "load_tokenizer", _forbidden)
    before = {path.name: path.read_bytes() for path in p.root.iterdir()}
    result = p.runner.check(p.root, expected_sha256=p.digest)
    assert result["n_complete"] == 0 and result["n_pending"] == 30
    assert result["paid_preflight_performed"] is False
    assert p.loads == [(p.root, p.digest)]
    assert {path.name: path.read_bytes() for path in p.root.iterdir()} == before


@pytest.mark.parametrize("digest", [None, "", "a" * 63, "A" * 64])
def test_paid_action_requires_explicit_trusted_digest(checkpoint, monkeypatch, digest):
    p = checkpoint
    monkeypatch.setattr(p.runner, "_hardware", _forbidden)
    with pytest.raises(ValueError, match="trusted controller"):
        p.runner.build(p.root, expected_sha256=digest)
    assert p.loads == []


def test_wrong_controller_digest_blocks_before_any_paid_artifacts(checkpoint, monkeypatch):
    p = checkpoint
    monkeypatch.setattr(p.runner, "_hardware", _forbidden)
    with pytest.raises(ValueError, match="controller-held"):
        p.runner.build(p.root, expected_sha256="0" * 64)
    assert {path.name for path in p.root.iterdir()} == {"roster.json", "dataset.json", "public_problems.jsonl"}


def test_duplicate_roster_cannot_be_silently_skipped(checkpoint):
    p = checkpoint
    p.public[-1] = p.public[0]
    with pytest.raises(ValueError, match="30 distinct"):
        p.runner.check(p.root)


@pytest.mark.parametrize("changes", [
    {"model": "ministral", "role": "y"}, {"loop_index": 1}, {"role": "b"},
    {"problem_id": "not-in-roster"}, {"key": "qwen|problem-0|99"},
])
def test_foreign_rows_and_extra_loops_are_not_filtered_or_resumed(checkpoint, changes):
    p = checkpoint
    record = {"problem_id": p.public[0].id, "model": "qwen", "loop_index": 0,
              "role": "x", "key": f"qwen|{p.public[0].id}|0", **changes}
    (p.root / "transcripts.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="Foreign/non-X"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert p.calls == []


def test_recorded_scientific_error_blocks_retry(checkpoint):
    p = checkpoint
    record = {"problem_id": p.public[0].id, "model": "qwen", "loop_index": 0,
              "role": "x", "key": f"qwen|{p.public[0].id}|0", "binding": p.binding,
              "stop_reason": "error", "error": {"type": "RuntimeError", "message": "scientific failure"}}
    (p.root / "transcripts.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="do not retry scientific"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert p.calls == []


def test_torn_transcript_fails_closed_without_repair(checkpoint):
    p = checkpoint
    path = p.root / "transcripts.jsonl"
    content = b'{"model":"qwen"'
    path.write_bytes(content)
    with pytest.raises(ValueError, match="Invalid artifact row"):
        p.runner.check(p.root)
    assert path.read_bytes() == content


def test_exact_resume_generates_only_missing_x_loop_zero(checkpoint, monkeypatch):
    p = checkpoint
    p.save_rows([p.row(problem) for problem in p.public[:-1]])
    p.calls.clear()
    result = p.runner.build(p.root, expected_sha256=p.digest)
    assert result["n_cached"] == 29 and result["n_generated"] == 1
    assert p.calls == [hashed_seed("build", "qwen", p.public[-1].id, 0, index) for index in range(3)]
    rows = [json.loads(line) for line in (p.root / "transcripts.jsonl").read_text().splitlines()]
    assert {row["key"] for row in rows} == {f"qwen|{problem.id}|0" for problem in p.public}
    assert len(rows) == 30
    monkeypatch.setattr(p.runner, "_hardware", _forbidden)
    monkeypatch.setattr(p.runner, "_sandbox_preflight", _forbidden)
    monkeypatch.setattr(p.runner.llm_server, "remote_server_props", _forbidden)
    before = (p.root / "transcripts.jsonl").read_bytes()
    assert p.runner.build(p.root, expected_sha256=p.digest)["n_generated"] == 0
    assert (p.root / "transcripts.jsonl").read_bytes() == before


@pytest.mark.parametrize("change", ["binding", "duplicate", "incomplete", "final_code", "token_hash"])
def test_invalid_completed_records_block_before_new_requests(checkpoint, monkeypatch, change):
    p = checkpoint
    record = p.row(p.public[0])
    if change == "binding":
        record["binding"] = {**p.binding, "run_id": "dev-hard-v3"}
    elif change == "incomplete":
        record["rounds"].pop()
        record["messages"] = record["messages"][:-2]
    elif change == "final_code":
        record["final_code"] = "class Solution: pass"
    elif change == "token_hash":
        record["rounds"][0]["completion_token_ids_sha256"] = "0" * 64
    p.save_rows([record, record] if change == "duplicate" else [record])
    p.calls.clear()
    monkeypatch.setattr(p.runner, "_hardware", _forbidden)
    with pytest.raises(ValueError):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert p.calls == []


@pytest.mark.parametrize("field,value", [("n_parallel", 4), ("ctx_per_slot", 8192), ("slots", [])])
def test_actual_server_not_just_requested_limits_are_enforced(checkpoint, field, value):
    p = checkpoint
    metadata = {"server_url": p.runner.SERVER_URL, **p.metadata, field: value}
    with pytest.raises(ValueError, match="Server must|Actual server slots"):
        p.runner._validate_props(metadata)


def test_check_accepts_exported_host_snapshot_on_relocated_controller(checkpoint):
    p = checkpoint
    p.metadata["props"]["model_path"] = (
        "/mnt/ikea-work/ikea-effect/experiment-02-construction-history/models/qwen3.5-9b-q8_0.gguf"
    )
    p.save_rows([p.row(p.public[0])])
    result = p.runner.check(p.root, expected_sha256=p.digest)
    assert result["n_complete"] == 1 and result["n_pending"] == 29


def test_paid_preflight_rejects_wrong_live_model_path_with_correct_basename(checkpoint):
    p = checkpoint
    p.metadata["props"]["model_path"] = (
        "/another-checkout/models/qwen3.5-9b-q8_0.gguf"
    )
    with pytest.raises(ValueError, match="Server must be pinned Qwen"):
        p.runner.build(p.root, expected_sha256=p.digest)
    assert p.calls == []
    assert {path.name for path in p.root.iterdir()} == {"roster.json", "dataset.json", "public_problems.jsonl"}
