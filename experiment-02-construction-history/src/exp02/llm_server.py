"""Local or SSH-tunnelled llama-server lifecycle and token-exact completion client.

Each call uses its own HTTP connection, so complete() can be called by multiple
threads. Completion.token_ids contains exactly the generated ids returned by
the server (including an EOG id if returned); text excludes terminal EOG ids.
The raw API may omit EOG ids; stop_reason="eos" records its stop_type in that
case, without inventing an extra generated token.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import time
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .chat import MODELS, ROOT, load_tokenizer
from .common import GPU_LOCK_PATH, create_json, sha256_file
from .thermal import ThermalGuard

# Conservative 16 GB laptop budgets beside Q8_0 weights; per-token KV sizes
# are 32 KB for Qwen and 136 KB for Ministral. Keep the per-model parallel caps
# even when a larger EXP02_VRAM_GB increases the total context-token budget.
MAX_PARALLEL = {"qwen": 8, "ministral": 4}
MAX_SLOT_TOKENS = {"qwen": 8 * 8192, "ministral": 4 * 8192}
WEIGHTS_GB = {"qwen": 9.8, "ministral": 9.0}
BINARY = ROOT / "tools/llama.cpp/build/bin/llama-server"
BUILD_INFO = ROOT / "tools/llama_cpp_build.json"
GGUF_MANIFEST = ROOT / "models/gguf_manifest.json"
PINNED_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"

# Only temperature participates in the sampler chain. These explicit neutral
# settings also make the recorded request unambiguous to downstream analyses.
SAMPLER = {
    "samplers": ["temperature"],
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "min_p": 0.0,
    "typical_p": 1.0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "dry_multiplier": 0.0,
    "xtc_probability": 0.0,
    "mirostat": 0,
}


class GenerationError(RuntimeError):
    """Server/transport failure, never a completed scientific build trial."""


def generation_limits(model_key: str, *, workers: int, ctx_per_slot: int) -> dict:
    """Select slots within the model's parallel and effective VRAM token caps."""
    if workers < 1 or ctx_per_slot < 1:
        raise ValueError("workers and ctx_per_slot must be positive")
    try:
        vram_gb = float(os.environ.get("EXP02_VRAM_GB", "16"))
    except ValueError as exc:
        raise ValueError("EXP02_VRAM_GB must be a finite number") from exc
    weights_gb = WEIGHTS_GB[model_key]
    if not math.isfinite(vram_gb) or vram_gb <= weights_gb:
        raise ValueError(f"EXP02_VRAM_GB must be finite and greater than {weights_gb} GB for {model_key}")
    scale = (vram_gb - weights_gb) / (16 - weights_gb)
    max_slot_tokens = math.floor(MAX_SLOT_TOKENS[model_key] * scale)
    n_parallel = min(workers, MAX_PARALLEL[model_key], max_slot_tokens // ctx_per_slot)
    if n_parallel < 1:
        raise ValueError(
            f"ctx_per_slot={ctx_per_slot} exceeds {model_key}'s effective "
            f"MAX_SLOT_TOKENS={max_slot_tokens} at EXP02_VRAM_GB={vram_gb}"
        )
    return {
        "vram_gb": vram_gb,
        "max_parallel": MAX_PARALLEL[model_key],
        "max_slot_tokens": max_slot_tokens,
        "ctx_per_slot": ctx_per_slot,
        "n_parallel": n_parallel,
    }


@dataclass(frozen=True)
class Completion:
    text: str
    token_ids: list[int]
    stop_reason: str
    n_prompt_tokens: int
    sampler: dict[str, Any]
    thermal_wait_seconds: float = 0.0


def server_build_info() -> dict:
    if BUILD_INFO.exists():
        return json.loads(BUILD_INFO.read_text())
    return {"commit": None, "flags": [], "binary": str(BINARY)}


def _gpu_alias(model_file: str) -> str:
    """Expose GPU type/driver through llama.cpp's model_alias in /props."""
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader",
    ], text=True, timeout=10)
    devices = []
    for line in output.splitlines():
        name, driver = line.rsplit(",", 1)
        devices.append(f"{name.strip()}|driver {driver.strip()}")
    if not devices:
        raise ValueError("nvidia-smi returned no GPU identity")
    return f"{model_file}|{'; '.join(devices)}"


def server_command(
    model_key: str, *, n_parallel: int, ctx_per_slot: int, port: int,
    host: str = "127.0.0.1", binary: Path = BINARY, gguf_path: Path | None = None,
) -> list[str]:
    """The shared local/host launch flags; context is total across all slots."""
    if n_parallel < 1 or ctx_per_slot < 1:
        raise ValueError("n_parallel and ctx_per_slot must be positive")
    return [
        str(binary), "--model", str(gguf_path or MODELS[model_key].gguf_path),
        "--alias", _gpu_alias(Path(gguf_path or MODELS[model_key].gguf_path).name),
        "--host", host, "--port", str(port),
        "--n-gpu-layers", "999", "--parallel", str(n_parallel),
        "--ctx-size", str(n_parallel * ctx_per_slot),
        "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--batch-size", "512", "--ubatch-size", "512",
        "--no-context-shift", "--no-webui",
    ]


def verified_build_commit(build_info: str) -> str:
    """llama.cpp advertises an abbreviated commit in `b<build>-<commit>`."""
    commits = re.findall(r"(?<![0-9a-f])([0-9a-f]{7,40})(?![0-9a-f])", str(build_info))
    if len(commits) != 1 or not PINNED_COMMIT.startswith(commits[0]):
        raise ValueError(
            f"llama.cpp build commit mismatch: expected {PINNED_COMMIT}, "
            f"received build_info={build_info!r}"
        )
    return PINNED_COMMIT


def remote_server_props(server_url: str) -> dict:
    """Read a healthy server's immutable configuration, not laptop GPU limits."""
    base_url = server_url.rstrip("/")
    with urlopen(f"{base_url}/health", timeout=10) as response:
        health = json.load(response)
    if health.get("status") != "ok":
        raise ValueError(f"Remote llama-server is not healthy: {health!r}")
    with urlopen(f"{base_url}/props", timeout=10) as response:
        props = json.load(response)
    verified_build_commit(props.get("build_info", ""))
    slots = None
    try:
        with urlopen(f"{base_url}/slots", timeout=10) as response:
            slots = json.load(response)
    except HTTPError as exc:
        if exc.code not in (403, 404, 501):
            raise
    n_parallel = props.get("total_slots")
    ctx_per_slot = props.get("default_generation_settings", {}).get("n_ctx")
    if type(n_parallel) is not int or n_parallel < 1:
        raise ValueError(f"Remote /props has invalid total_slots: {n_parallel!r}")
    if type(ctx_per_slot) is not int or ctx_per_slot < 1:
        raise ValueError(f"Remote /props has invalid per-slot context: {ctx_per_slot!r}")
    if slots is not None:
        if not isinstance(slots, list) or len(slots) != n_parallel:
            raise ValueError("Remote /slots count disagrees with /props total_slots")
        if any(slot.get("n_ctx") != ctx_per_slot for slot in slots):
            raise ValueError("Remote /slots per-slot context disagrees with /props")
    return {"props": props, "slots": slots, "n_parallel": n_parallel, "ctx_per_slot": ctx_per_slot}


def remote_generation_limits(
    server_url: str, *, workers: int, ctx_per_slot: int,
) -> dict:
    if workers < 1 or ctx_per_slot < 1:
        raise ValueError("workers and ctx_per_slot must be positive")
    metadata = remote_server_props(server_url)
    if metadata["ctx_per_slot"] != ctx_per_slot:
        raise ValueError(
            f"Remote per-slot context mismatch: expected {ctx_per_slot}, "
            f"received {metadata['ctx_per_slot']}"
        )
    return {
        "ctx_per_slot": ctx_per_slot, "n_parallel": metadata["n_parallel"],
        "workers": min(workers, metadata["n_parallel"]),
        "server_props": metadata["props"],
    }


def _resume_identity(snapshot: dict) -> dict:
    props = snapshot["props"]
    return {
        "commit": verified_build_commit(props.get("build_info", "")),
        "model_file": Path(props.get("model_path", "")).name,
        "model_alias": props.get("model_alias"),
        "n_parallel": props.get("total_slots"),
        "ctx_per_slot": props.get("default_generation_settings", {}).get("n_ctx"),
        "gpu_props": {
            key: value for key, value in props.items()
            if any(term in key.lower() for term in ("gpu", "cuda", "device", "backend"))
        },
    }



class LlamaServer:
    def __init__(
        self, model_key: str, *, n_parallel: int = 8,
        ctx_per_slot: int = 8192, port: int | None = None,
        thermal_log: Path | None = None, guard: ThermalGuard | None = None,
        run_dir: Path | None = None, server_url: str | None = None,
    ):
        self.spec = MODELS[model_key]
        if n_parallel < 1 or ctx_per_slot < 1:
            raise ValueError("n_parallel and ctx_per_slot must be positive")
        if n_parallel > MAX_PARALLEL[model_key]:
            raise ValueError(f"{model_key} supports at most {MAX_PARALLEL[model_key]} parallel slots")
        self.limits = None
        if server_url is None:
            self.limits = generation_limits(model_key, workers=n_parallel, ctx_per_slot=ctx_per_slot)
            if n_parallel * ctx_per_slot > self.limits["max_slot_tokens"]:
                raise ValueError(
                    f"n_parallel * ctx_per_slot exceeds {model_key}'s effective "
                    f"MAX_SLOT_TOKENS={self.limits['max_slot_tokens']}"
                )
        self.model_key = model_key
        self.n_parallel = n_parallel
        self.ctx_per_slot = ctx_per_slot
        if port is None and server_url is None:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
        self.port = port
        self.server_url = server_url.rstrip("/") if server_url is not None else None
        self.base_url = self.server_url or f"http://127.0.0.1:{port}"
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.props: dict | None = None
        self._remote_entered = False
        self.process: subprocess.Popen | None = None
        self._log = None
        log_dir = Path(run_dir) if run_dir is not None else ROOT / "tools"
        self.log_path = log_dir / f"llama-server-{model_key}-{port}.log"
        if thermal_log is None and run_dir is not None and guard is None and server_url is None:
            thermal_log = Path(run_dir) / "thermal.jsonl"
        self.guard = guard
        self._owned_guard = ThermalGuard(thermal_log) if server_url is None and guard is None and thermal_log is not None else None
        if self._owned_guard is not None:
            self.guard = self._owned_guard
        self._guard_entered = False
        self.build_info = server_build_info()
        self.command: list[str] = []

    def __enter__(self) -> LlamaServer:
        if self.process is not None or self._remote_entered:
            raise RuntimeError("This server is already running")
        if self.server_url is not None:
            metadata = remote_server_props(self.server_url)
            model_file = Path(metadata["props"].get("model_path", "")).name
            if model_file != self.spec.gguf_path.name:
                raise ValueError(
                    f"Remote model file mismatch: expected {self.spec.gguf_path.name!r}, "
                    f"received {model_file!r}"
                )
            for field, expected in (("n_parallel", self.n_parallel), ("ctx_per_slot", self.ctx_per_slot)):
                if metadata[field] != expected:
                    raise ValueError(
                        f"Remote {field} mismatch: expected {expected}, received {metadata[field]}"
                    )
            self.props = metadata["props"]
            snapshot = {
                "server_url": self.server_url,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                **metadata,
            }
            if self.run_dir is not None:
                path = self.run_dir / f"server_props-{self.model_key}.json"
                if path.exists():
                    previous = json.loads(path.read_text())
                    if _resume_identity(previous) != _resume_identity(snapshot):
                        raise ValueError(f"Remote server changed since this run's snapshot: {path}")
                else:
                    create_json(path, snapshot)
            load_tokenizer(self.model_key)
            self.build_info = {"commit": PINNED_COMMIT, "build_info": self.props["build_info"]}
            self._remote_entered = True
            return self
        if not BINARY.is_file():
            raise FileNotFoundError(f"Run scripts/setup_llama_cpp.sh first: {BINARY}")
        if not self.spec.gguf_path.is_file():
            raise FileNotFoundError(f"Missing converted model: {self.spec.gguf_path}")
        # Load before startup, not concurrently on the first completion.
        load_tokenizer(self.model_key)
        self.command = server_command(
            self.model_key, n_parallel=self.n_parallel, ctx_per_slot=self.ctx_per_slot,
            port=self.port, binary=BINARY,
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("wb")
        try:
            if self._owned_guard is not None:
                self._owned_guard.__enter__()
                self._guard_entered = True
            if self.guard is not None:
                self.guard.wait_until_cool()
            self.process = subprocess.Popen(self.command, stdout=self._log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server exited; see {self.log_path}")
                try:
                    with urlopen(f"{self.base_url}/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            return self
                except (HTTPError, URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.2)
            raise TimeoutError(f"llama-server was not healthy within 300 seconds; see {self.log_path}")
        except BaseException:
            self.close()
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        self._remote_entered = False
        process, self.process = self.process, None
        try:
            if process is not None:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                else:
                    process.wait()
        finally:
            if self._log is not None:
                self._log.close()
                self._log = None
            if self._guard_entered:
                self._owned_guard.close()
                self._guard_entered = False

    def complete(self, prompt_ids: list[int], *, seed: int, max_tokens: int) -> Completion:
        if not self._remote_entered and (self.process is None or self.process.poll() is not None):
            raise GenerationError("llama-server is not running; enter its context first")
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        if max_tokens < 1 or len(prompt_ids) + max_tokens > self.ctx_per_slot:
            raise ValueError("prompt plus max_tokens must fit ctx_per_slot")
        params = {
            **SAMPLER,
            "samplers": list(SAMPLER["samplers"]),
            "prompt": list(prompt_ids),
            "seed": seed,
            "n_predict": max_tokens,
            "return_tokens": True,
            "cache_prompt": True,
            "stream": False,
            "ignore_eos": False,
        }
        waited = self.guard.wait_until_cool() if self.guard is not None else 0.0
        request = Request(
            f"{self.base_url}/completion", data=json.dumps(params).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urlopen(request, timeout=600) as response:
                result = json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise GenerationError(f"llama-server HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
            raise GenerationError(f"llama-server request failed: {exc}") from exc
        if "tokens" not in result:
            raise GenerationError("llama-server omitted generated token ids despite return_tokens=true")
        token_ids = result["tokens"]
        tokenizer = load_tokenizer(self.model_key)
        eos_ids = {tokenizer.convert_tokens_to_ids(token) for token in self.spec.eos_tokens}
        decoded_ids = list(token_ids)
        while decoded_ids and decoded_ids[-1] in eos_ids:
            decoded_ids.pop()
        stop_type = result.get("stop_type")
        if stop_type == "eos" or result.get("stopped_eos"):
            stop_reason = "eos"
        elif stop_type == "limit" or result.get("stopped_limit"):
            stop_reason = "length"
        else:
            stop_reason = stop_type or ("stop" if result.get("stopped_word") else "unknown")
        return Completion(
            text=tokenizer.decode(decoded_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
            token_ids=list(token_ids), stop_reason=stop_reason,
            n_prompt_tokens=result["tokens_evaluated"], sampler=params,
            thermal_wait_seconds=waited,
        )

    def complete_many(self, requests: Sequence[Mapping[str, Any]]) -> list[Completion]:
        """Complete {prompt_ids, seed, max_tokens} requests in input order."""
        def call(request):
            return self.complete(**request)

        with ThreadPoolExecutor(max_workers=self.n_parallel) as executor:
            return list(executor.map(call, requests))


def _configure_serve(parser: argparse.ArgumentParser) -> None:
    parser.description = "Verify the pinned model/build and serve through an SSH tunnel."
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--n-parallel", required=True, type=int)
    parser.add_argument("--ctx-per-slot", required=True, type=int)
    parser.add_argument("--port", type=int, default=8080)
    parser.set_defaults(handler=_serve)


def _serve(args: argparse.Namespace) -> int:
    limits = generation_limits(args.model, workers=args.n_parallel, ctx_per_slot=args.ctx_per_slot)
    if limits["n_parallel"] != args.n_parallel:
        raise ValueError(
            f"Requested {args.n_parallel} slots exceeds the effective cap {limits['n_parallel']}: {limits}"
        )
    manifest = json.loads(GGUF_MANIFEST.read_text())
    expected = manifest[args.model]["sha256"]
    actual = sha256_file(MODELS[args.model].gguf_path)
    if actual != expected:
        raise ValueError(
            f"GGUF SHA-256 mismatch for {MODELS[args.model].gguf_path}: "
            f"expected {expected}, actual {actual}"
        )
    if manifest[args.model]["llama_cpp_commit"] != PINNED_COMMIT:
        raise ValueError(f"GGUF manifest is not pinned to llama.cpp {PINNED_COMMIT}")
    if server_build_info().get("commit") != PINNED_COMMIT:
        raise ValueError(f"llama.cpp build record must have commit {PINNED_COMMIT}")
    version = subprocess.check_output(
        [str(BINARY), "--version"], text=True, stderr=subprocess.STDOUT, timeout=30,
    )
    verified_build_commit(next((line for line in version.splitlines() if "commit " in line), ""))
    command = server_command(
        args.model, n_parallel=args.n_parallel, ctx_per_slot=args.ctx_per_slot,
        port=args.port, binary=BINARY,
    )
    print(f"SSH tunnel (run on the laptop): ssh -N -L {args.port}:127.0.0.1:{args.port} USER@HOST", flush=True)
    print(f"Serving: {shlex.join(command)}", flush=True)
    # Preserve the GPU lock across exec: the foreground server owns this fd
    # until it exits. Pipeline clients in remote mode never acquire the lock.
    with GPU_LOCK_PATH.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.set_inheritable(lock.fileno(), True)
        os.execv(command[0], command)
    return 0


CLI_COMMANDS = {"serve": _configure_serve}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m exp02.llm_server")
    _configure_serve(parser)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
