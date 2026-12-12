"""Create/verify an immutable pre-scoring protocol and input hash snapshot."""

import argparse
import json
from pathlib import Path

from .chat import ROOT
from .common import create_json, runs_dir, sha256_file
from .problems import DATASET_VERSION


def freeze_inputs(root: Path) -> dict:
    paths = [ROOT / name for name in (
        "PROTOCOL.md", "PLAN.md", "requirements.txt", "models/gguf_manifest.json",
    )]
    paths.extend(sorted((ROOT / "src/exp02").glob("*.py")))
    run_paths = [root / name for name in ("dataset.json", "items.jsonl", "transcripts.jsonl", "contexts.jsonl")]
    return {
        "source_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in paths},
        "input_sha256": {path.name: sha256_file(path) for path in run_paths},
    }


def freeze_protocol(run_id: str) -> dict:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be one directory name")
    root = runs_dir(run_id)
    identity = json.loads((root / "dataset.json").read_text())
    from .hard_dev import DATASET_VERSION as HARD_DATASET_VERSION, RUN_ID as HARD_RUN_ID

    if run_id == HARD_RUN_ID or identity.get("dataset_version") == HARD_DATASET_VERSION:
        raise ValueError("Hard-development data cannot be registered as a pilot_pool run")
    if identity.get("dataset_version") != DATASET_VERSION or identity.get("split") != "pilot_pool":
        raise ValueError("Freeze requires a current pilot_pool run")
    if any(root.glob("scores_*.jsonl")) and any(
        p.stat().st_size for p in root.glob("scores_*.jsonl") if p.name != "scores_d.jsonl"
    ):
        raise ValueError("Freeze must precede scoring conditions beyond d")
    record = {"run_id": run_id, "dataset": identity, **freeze_inputs(root)}
    create_json(root / "protocol_freeze.json", record)
    return record


def verify_freeze(root: Path) -> None:
    path = root / "protocol_freeze.json"
    if not path.exists():
        raise ValueError("Freeze the protocol with the freeze command before pilot scoring beyond d")
    frozen = json.loads(path.read_text())
    current = freeze_inputs(root)
    if any(frozen.get(key) != value for key, value in current.items()):
        raise ValueError("Protocol/source/input hashes changed after freeze; use a new run id")


def _configure_freeze(parser):
    parser.description = "Freeze protocol/source/input hashes before pilot scoring beyond condition d."
    parser.add_argument("--run-id", required=True)
    parser.set_defaults(handler=lambda args: print(json.dumps(freeze_protocol(args.run_id), indent=2)) or 0)


CLI_COMMANDS = {"freeze": _configure_freeze}
