"""Synthetic-only publication tests: no real panel build, model, tensors or scores."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("ministral_prepare_test_subject", HERE / "prepare.py")
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    root.mkdir()
    stage = root / prepare.RUN_ID
    stage.mkdir()
    # Deliberately noncanonical JSON formatting must survive publication verbatim.
    panel = b'{ "synthetic_only": true, "pairs": [1, 2, 3] }\n'
    monkeypatch.setattr(prepare, "PANEL_SHA256", prepare._sha(panel))
    digests = {}
    for parent in prepare.PARENT_DIGESTS:
        directory = root / parent
        directory.mkdir()
        contents = {"panel.json": panel, "stimuli.py": b"PUBLIC_SOURCE = True\n"}
        if parent == prepare.FULL_ID:
            contents.update({"contexts.jsonl": b'{"synthetic_only":true}\n',
                             "stimuli.jsonl": b'{"synthetic_only":true}\n'})
        files = {}
        for name, raw in contents.items():
            path = directory / name
            path.write_bytes(raw)
            path.chmod(0o644)
            files[parent + "/" + name] = prepare._record(raw)
        freeze = prepare._json({"schema": parent + "-freeze-v1", "run_id": parent, "files": files})
        (directory / "freeze.json").write_bytes(freeze)
        digests[parent] = prepare._sha(freeze)
    monkeypatch.setattr(prepare, "PARENT_DIGESTS", digests)
    sources = {
        "PROTOCOL.md": b"Synthetic fixture only. Diagnostics not measured.\n",
        "analysis_plan.py": b"SYNTHETIC_ONLY = True\n",
        "prepare.py": (HERE / "prepare.py").read_bytes(),
        "compatibility.py": b'''def audit(root):
    return {"schema":"synthetic-only-v1", "model":{"hf_id":"synthetic","revision":"toy"},
            "tokenizer":{"files":{},"versions":{},"template_sha256":"synthetic-only"},
            "verdict":"Synthetic offline fixture; no measured model diagnostics.",
            "execution":{"inference_performed":False,"scientific_scores":0,
                         "paid_execution_authorized":False}}
''',
        "stimuli.py": b'''import json

def build(root):
    panel = json.loads((root / "replication-final-code-score-v1" / "panel.json").read_bytes())
    rows = [{"synthetic_only":True, "index":index, "text":"toy context", "n_tokens":4}
            for index in range(1008)]
    return panel, rows, {"n_contexts":1008,"n_pairs":126,"n_problems":29,
                        "min_tokens":4,"max_tokens":4,"total_tokens":4032,
                        "letter_token_ids":{"A":10,"B":11},
                        "diagnostic_plan":{"synthetic_only":True,"planned_forwards":8}}
''',
    }
    for name, raw in sources.items():
        (stage / name).write_bytes(raw)
        (stage / name).chmod(0o644)
    return root, stage, panel


def publish(synthetic, target=None):
    root, stage, _ = synthetic
    return prepare.prepare(root, source_dir=stage, output_dir=target)


def verify(synthetic, target=None, **kwargs):
    root, stage, _ = synthetic
    return prepare.verify(root, source_dir=stage, output_dir=target, **kwargs)


def test_default_and_alternate_are_identical_without_mutating_inputs(synthetic, tmp_path):
    root, stage, panel = synthetic
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    alternate = tmp_path / "alternate"
    alternate.mkdir()
    receipt = publish(synthetic, alternate)
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    assert set(path.name for path in alternate.iterdir()) == set(prepare.SOURCE_FILES) | set(prepare.PUBLICATIONS)
    assert (alternate / "panel.json").read_bytes() == panel
    rows = [json.loads(line) for line in (alternate / "contexts.jsonl").read_text().splitlines()]
    assert [row["index"] for row in rows] == list(range(1008))
    default_receipt = publish(synthetic)
    assert default_receipt == receipt
    for name in (*prepare.SOURCE_FILES, *prepare.PUBLICATIONS):
        assert (stage / name).read_bytes() == (alternate / name).read_bytes()
    assert verify(synthetic, alternate, expect_freeze_sha256=receipt["freeze_sha256"])["verified"] is True
    assert verify(synthetic)["scientific_scores"] == 0
    audit = json.loads((alternate / "audit.json").read_bytes())
    assert audit["paid_execution_authorized"] is False
    assert audit["diagnostic_plan"]["planned_forwards"] == 8
    assert "NOT MEASURED" in audit["diagnostic_verdict"]


@pytest.mark.parametrize("name", prepare.PUBLICATIONS)
def test_existing_or_partial_outputs_are_immutable(synthetic, name):
    _, stage, _ = synthetic
    path = stage / name
    path.write_bytes(b"pre-existing partial output")
    before = {item.name: item.read_bytes() for item in stage.iterdir()}
    with pytest.raises(FileExistsError):
        publish(synthetic)
    assert {item.name: item.read_bytes() for item in stage.iterdir()} == before


def test_repeated_prepare_does_not_overwrite_complete_publication(synthetic):
    _, stage, _ = synthetic
    publish(synthetic)
    before = {path.name: path.read_bytes() for path in stage.iterdir()}
    with pytest.raises(FileExistsError):
        publish(synthetic)
    assert {path.name: path.read_bytes() for path in stage.iterdir()} == before


def test_builder_failure_publishes_nothing(synthetic, monkeypatch, tmp_path):
    target = tmp_path / "empty"
    target.mkdir()

    def fail(*args):
        raise ValueError("synthetic builder failure")

    monkeypatch.setattr(prepare, "_build", fail)
    with pytest.raises(ValueError, match="synthetic builder failure"):
        publish(synthetic, target)
    assert list(target.iterdir()) == []


def test_publication_failure_removes_only_owned_members_and_freeze_is_last(synthetic, monkeypatch, tmp_path):
    target = tmp_path / "empty"
    target.mkdir()
    create = prepare._create
    attempted = []

    def fail(path, raw):
        attempted.append(path.name)
        if path.name == "freeze.json":
            raise OSError("synthetic publication failure")
        return create(path, raw)

    monkeypatch.setattr(prepare, "_create", fail)
    with pytest.raises(OSError, match="synthetic publication failure"):
        publish(synthetic, target)
    assert attempted == [*prepare.SOURCE_FILES, *prepare.DATA_FILES, "freeze.json"]
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("name", (*prepare.SOURCE_FILES, *prepare.PUBLICATIONS))
def test_verification_rejects_each_tampered_member(synthetic, name):
    _, stage, _ = synthetic
    publish(synthetic)
    with (stage / name).open("ab") as stream:
        stream.write(b"\nTAMPER\n")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        verify(synthetic)


def test_independent_pin_is_checked_before_recomputation(synthetic, monkeypatch):
    receipt = publish(synthetic)

    def forbidden(*args):
        pytest.fail("A mismatched expected digest must not execute helpers")

    monkeypatch.setattr(prepare, "_build", forbidden)
    wrong = ("0" if receipt["freeze_sha256"][0] != "0" else "1") + receipt["freeze_sha256"][1:]
    with pytest.raises(ValueError, match="independently expected"):
        verify(synthetic, expect_freeze_sha256=wrong)
    for malformed in ("", "a" * 63, "A" * 64, "z" * 64):
        with pytest.raises(ValueError, match="lowercase hexadecimal"):
            verify(synthetic, expect_freeze_sha256=malformed)


@pytest.mark.parametrize("member", ("freeze.json", "stimuli.py", "panel.json", "contexts.jsonl"))
def test_verification_rejects_changed_parent_roots(synthetic, member):
    root, _, _ = synthetic
    publish(synthetic)
    path = root / prepare.FULL_ID / member
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="parent|panel"):
        verify(synthetic)


def test_rehashed_tampered_data_still_fails_exact_recomputation(synthetic):
    _, stage, _ = synthetic
    publish(synthetic)
    contexts = stage / "contexts.jsonl"
    tampered = contexts.read_bytes().replace(b"toy context", b"bad context", 1)
    contexts.write_bytes(tampered)
    freeze_path = stage / "freeze.json"
    freeze = json.loads(freeze_path.read_bytes())
    freeze["files"]["contexts.jsonl"] = prepare._record(tampered)
    freeze_path.write_bytes(prepare._json(freeze))
    with pytest.raises(ValueError, match="exact deterministic"):
        verify(synthetic)


@pytest.mark.parametrize("hardlink", (False, True))
def test_linked_sources_are_rejected_before_publication(synthetic, tmp_path, hardlink):
    _, stage, _ = synthetic
    source = stage / "stimuli.py"
    other = tmp_path / "linked-source.py"
    if hardlink:
        os.link(source, other)
    else:
        source.rename(other)
        source.symlink_to(other)
    with pytest.raises(ValueError, match="link|Symlink"):
        publish(synthetic)
    assert not any((stage / name).exists() for name in prepare.PUBLICATIONS)


def test_linked_output_directory_and_dangling_partial_are_rejected(synthetic, tmp_path):
    _, stage, _ = synthetic
    target = tmp_path / "empty"
    target.mkdir()
    link = tmp_path / "output-link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        publish(synthetic, link)
    (stage / "freeze.json").symlink_to(stage / "does-not-exist")
    with pytest.raises(FileExistsError):
        publish(synthetic)
    assert list(target.iterdir()) == []


def test_output_requires_existing_empty_directory(synthetic, tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="existing directory"):
        publish(synthetic, missing)
    assert not missing.exists()
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "unrelated").write_bytes(b"leave untouched")
    with pytest.raises(FileExistsError):
        publish(synthetic, occupied)
    assert (occupied / "unrelated").read_bytes() == b"leave untouched"


def test_source_changed_during_build_is_not_published(synthetic, monkeypatch):
    _, stage, _ = synthetic
    build = prepare._build
    # An editor with an already-open descriptor can change a source while the
    # guarded preparation runs. Prepublication authentication must catch it.
    fd = os.open(stage / "analysis_plan.py", os.O_WRONLY | os.O_APPEND)

    def changed(*args):
        result = build(*args)
        os.write(fd, b"\n# synthetic concurrent edit\n")
        return result

    monkeypatch.setattr(prepare, "_build", changed)
    try:
        with pytest.raises(ValueError, match="Frozen"):
            publish(synthetic)
    finally:
        os.close(fd)
    assert not any((stage / name).exists() for name in prepare.PUBLICATIONS)


def test_panel_reconstruction_mismatch_is_not_published(synthetic):
    _, stage, _ = synthetic
    source = stage / "stimuli.py"
    source.write_bytes(source.read_bytes().replace(b"return panel, rows", b"return {\"wrong\":True}, rows"))
    with pytest.raises(ValueError, match="panel differs"):
        publish(synthetic)
    assert not any((stage / name).exists() for name in prepare.PUBLICATIONS)


def test_offline_guard_blocks_tensors_torch_and_network(tmp_path):
    toy = tmp_path / "synthetic.gguf"
    toy.write_bytes(b"not model weights")
    import socket
    with prepare._offline(()):
        with pytest.raises(ModuleNotFoundError):
            __import__("torch")
        with pytest.raises(ValueError, match="checkpoint tensor"):
            toy.read_bytes()
        with pytest.raises(ValueError, match="network"):
            socket.socket()
    assert toy.read_bytes() == b"not model weights"


def test_cli_receipt_and_verify_pin_contract(synthetic, monkeypatch, capsys):
    root, stage, _ = synthetic
    monkeypatch.setattr(prepare, "__file__", str(stage / "prepare.py"))
    assert prepare.main(["--prepare", "--root", str(root)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["paid_execution_authorized"] is False
    assert receipt["scientific_scores"] == 0
    assert prepare.main(["--verify", "--root", str(root), "--expect-freeze-sha256", receipt["freeze_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    with pytest.raises(SystemExit) as failure:
        prepare.main(["--prepare", "--root", str(root), "--expect-freeze-sha256", "0" * 64])
    assert failure.value.code == 2


def test_data_corrupted_during_publication_never_gets_a_commit_marker(synthetic, monkeypatch):
    _, stage, _ = synthetic
    create = prepare._create
    attempted = []

    def corrupt(path, raw):
        attempted.append(path.name)
        identity = create(path, raw)
        if path.name == "contexts.jsonl":
            with path.open("ab") as stream:
                stream.write(b"synthetic concurrent corruption")
        return identity

    monkeypatch.setattr(prepare, "_create", corrupt)
    with pytest.raises(ValueError, match="Frozen"):
        publish(synthetic)
    assert "freeze.json" not in attempted
    assert not any((stage / name).exists() for name in prepare.PUBLICATIONS)


def test_paid_execution_claim_is_rejected_without_publication(synthetic):
    _, stage, _ = synthetic
    source = stage / "compatibility.py"
    source.write_bytes(source.read_bytes().replace(b'"paid_execution_authorized":False',
                                                  b'"paid_execution_authorized":True'))
    with pytest.raises(ValueError, match="offline-only execution"):
        publish(synthetic)
    assert not any((stage / name).exists() for name in prepare.PUBLICATIONS)


def test_linked_inherited_panel_is_rejected(synthetic, tmp_path):
    root, stage, _ = synthetic
    os.link(root / prepare.FULL_ID / "panel.json", tmp_path / "panel-link")
    with pytest.raises(ValueError, match="single-link"):
        publish(synthetic)
    assert not any((stage / name).exists() for name in prepare.PUBLICATIONS)


def test_nonobject_freeze_is_rejected_as_invalid_identity(synthetic):
    _, stage, _ = synthetic
    publish(synthetic)
    (stage / "freeze.json").write_bytes(b"[]\n")
    with pytest.raises(ValueError, match="identity"):
        verify(synthetic)
