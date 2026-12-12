"""Collect the hardware, pinned models, runtime and source provenance of a run."""

from __future__ import annotations

import hashlib
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

from .chat import MODELS, PINNED_DATE, ROOT, default_system_message, load_tokenizer
from .llm_server import server_build_info
from .common import sha256_file


def _command(args: list[str], *, cwd: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            args, cwd=cwd, check=True, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _packages(requirements: Path) -> dict[str, str | None]:
    versions = {}
    if not requirements.is_file():
        return versions
    for line in requirements.read_text().splitlines():
        match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", line)
        if match is None:
            continue
        name = match[1]
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect_manifest(extra: dict) -> dict:
    """Return JSON-serializable provenance; absent optional tools are null.

    Caller metadata is retained under ``extra`` so seeds/run settings cannot
    overwrite measured hardware, package or source provenance.
    """
    try:
        import torch
    except ImportError:
        torch_cuda = None
    else:
        torch_cuda = torch.version.cuda
    gpu_output = _command([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ])
    gpus = []
    for line in (gpu_output or "").splitlines():
        name, driver, memory = (part.strip() for part in line.split(",", 2))
        gpus.append({"name": name, "driver": driver, "memory_total_mib": int(memory)})
    stored_path = ROOT / "models/gguf_manifest.json"
    stored = json.loads(stored_path.read_text()) if stored_path.is_file() else {}
    models = {}
    for key, spec in MODELS.items():
        try:
            tokenizer = load_tokenizer(key)
            template = tokenizer.chat_template
            implicit_system = default_system_message(key)
        except (OSError, ImportError):
            # Manifest collection is also useful before setup/downloads finish.
            template = None
            implicit_system = None
        models[key] = {
            "hf_id": spec.hf_id,
            "revision": spec.revision,
            "gguf_path": str(spec.gguf_path.relative_to(ROOT)),
            "gguf_sha256": sha256_file(spec.gguf_path) if spec.gguf_path.is_file() else None,
            "gguf_conversion": stored.get(key),
            "template_kwargs": spec.template_kwargs,
            "tokenizer_kwargs": {"fix_mistral_regex": True} if key == "ministral" else {},
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest() if template else None,
            "default_system_message": implicit_system,
            "eos_tokens": list(spec.eos_tokens),
        }
    return {
        "gpu": gpus,
        "cuda": {"torch": torch_cuda, "nvcc": _command(["nvcc", "--version"])},
        "python": {"version": sys.version, "executable": sys.executable, "platform": platform.platform()},
        "packages": _packages(ROOT / "requirements.txt"),
        "models": models,
        "template_date": PINNED_DATE,
        "llama_cpp": server_build_info(),
        "git_head": _command(["git", "rev-parse", "HEAD"], cwd=ROOT),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in sorted((ROOT / "src/exp02").glob("*.py"))
        },
        "extra": dict(extra),
    }


def _configure_manifest(parser):
    parser.description = "Save create-only hardware, package, model and source provenance without running inference."
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--role", required=True, choices=("controller", "host"))
    def run(args):
        from .common import create_json

        create_json(args.output, collect_manifest({"role": args.role}))
        print(str(args.output))
        return 0
    parser.set_defaults(handler=run)


CLI_COMMANDS = {"manifest": _configure_manifest}
