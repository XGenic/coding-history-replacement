import json

import pytest

from exp02 import common, protocol
from exp02.problems import DATASET_VERSION


def _inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    monkeypatch.setattr(common, "EXP_DIR", tmp_path)
    (tmp_path / "src/exp02").mkdir(parents=True)
    (tmp_path / "src/exp02/analysis.py").write_text("analysis v1")
    for name in ("PROTOCOL.md", "PLAN.md", "requirements.txt", "models/gguf_manifest.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pinned")
    root = common.runs_dir("pilot")
    common.create_json(root / "dataset.json", {"split": "pilot_pool", "dataset_version": DATASET_VERSION})
    for name in ("items.jsonl", "transcripts.jsonl", "contexts.jsonl"):
        common.create_jsonl(root / name, [])
    return root


@pytest.mark.parametrize("change", ["src/exp02/analysis.py", "PROTOCOL.md", "runs/pilot/contexts.jsonl", "runs/pilot/dataset.json"])
def test_freeze_refuses_source_protocol_and_input_drift(tmp_path, monkeypatch, change):
    root = _inputs(tmp_path, monkeypatch)
    record = protocol.freeze_protocol("pilot")
    assert record["run_id"] == "pilot"
    assert json.loads((root / "protocol_freeze.json").read_text()) == record
    protocol.verify_freeze(root)
    (tmp_path / change).write_text("changed")
    with pytest.raises(ValueError, match="changed after freeze"):
        protocol.verify_freeze(root)


def test_freeze_is_create_only_and_must_precede_history_scores(tmp_path, monkeypatch):
    root = _inputs(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="before pilot scoring"):
        protocol.verify_freeze(root)
    common.create_jsonl(root / "scores_a.jsonl", [{"score": 1}])
    with pytest.raises(ValueError, match="precede scoring"):
        protocol.freeze_protocol("pilot")
    (root / "scores_a.jsonl").unlink()
    common.create_jsonl(root / "scores_d.jsonl", [{"reference": 1}])
    protocol.freeze_protocol("pilot")
    with pytest.raises(FileExistsError):
        protocol.freeze_protocol("pilot")
