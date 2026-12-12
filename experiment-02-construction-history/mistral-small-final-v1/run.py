"""One-use Mistral calibration authority and CPU copied-return verifier; never a study launcher."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import stat
import statistics
import subprocess
import sys
import time
import types

SCHEMA = "mistral-small-final"
MODE = "calibration-only"
REPO = "mistralai/Mistral-Small-24B-Instruct-2501"
REVISION = "8f4e4ef338fcc155464a42e15580e27a3bc91dd9"
GPU_NAME = "NVIDIA A100 80GB PCIe"
BASE = frozenset(("run.py", "runtime.py", "prepare.py", "gate.py", "parser.py", "HANDOFF.md",
                  "PROTOCOL.md", "model-lock.json", "plan.json", "prompts.jsonl"))
FIELDS = ("problem_id", "b_id", "kind", "condition", "order", "label_layout")
PARSER_SHA256 = "c76924167ae01c1401eabd842b70345419d1b05e900925562d02b6dbcd7c71b8"
CLAIM_NAME = "mistral-small-final-v1.one-use.claim"
ARTIFACTS = frozenset(("approval.json", "SHA256SUMS", "claim.json", "launch.json",
                       "worker.log", "guard.log", "terminal.json"))
_AUTHENTICATED = {}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(path):
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected an ordinary single-link file: " + str(path))
    return path.read_bytes()


def _loads(raw):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate JSON key")
            value[key] = item
        return value
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _json(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _create(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    directory = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _keys(value, names):
    if type(value) is not dict or set(value) != set(names.split()):
        raise ValueError("Unexpected schema fields: " + names)


def _pin(raw, expected, label):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected) or _sha(raw) != expected:
        raise ValueError(label + " SHA-256 mismatch or missing independent pin")


def _date(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value):
        raise ValueError("An explicit UTC timestamp is required")
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def _utc(epoch=None):
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Invalid finite numerical value")
    return value


def _real(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("Expected a canonical absolute nonsymlink path")
    return path


def _model_lock(raw):
    lock = _loads(raw)
    if lock.get("repo") != REPO or lock.get("revision") != REVISION:
        raise ValueError("Only the frozen Mistral checkpoint is authorized")
    expected = {f"model-{i:05d}-of-00010.safetensors" for i in range(1, 11)}
    if set(lock.get("weights", {})) != expected:
        raise ValueError("Exactly ten official HF sharded BF16 files are required; no consolidated weights")
    for entry in lock["weights"].values():
        if (type(entry) is not dict or type(entry.get("size")) is not int or entry["size"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", ""))):
            raise ValueError("Invalid pinned shard length/digest")
    if not isinstance(lock.get("metadata"), dict) or not lock["metadata"]:
        raise ValueError("Missing official metadata whitelist")
    for name in lock["metadata"]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name.endswith(".safetensors"):
            raise ValueError("Invalid metadata basename")
    tree = lock.get("tree", {})
    if tree.get("path") != "model/upstream-tree.json":
        raise ValueError("Missing pinned official upstream tree")
    return lock


def _manifest(root, pin, deployment=False):
    """Authenticate all executable and input bytes before any local import or network."""
    root = _real(root)
    raw = _read(root / "SHA256SUMS")
    _pin(raw, pin, "release manifest")
    entries = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_./-]+)", line)
        if match is None or match[2] in entries:
            raise ValueError("Invalid or duplicate release manifest entry")
        name = match[2]
        if name not in BASE and not re.fullmatch(r"model/[A-Za-z0-9_.-]+", name):
            raise ValueError("Unapproved deployment file: " + name)
        entries[name] = match[1]
    if not raw.endswith(b"\n") or not BASE <= entries.keys():
        raise ValueError("Incomplete exact source/input manifest")
    for name, digest in entries.items():
        _pin(_read(root / name), digest, "release " + name)
    lock = _model_lock(_read(root / "model-lock.json"))
    reference = lock.get("tokenizer_reference_qa", {})
    if reference.get("path") != "model/tokenizer-reference-qa.json":
        raise ValueError("Missing pinned independent native-tokenizer reference QA")
    expected = BASE | {"model/" + name for name in lock["metadata"]} | {lock["tree"]["path"], reference["path"]}
    if entries.keys() != expected:
        raise ValueError("Manifest must name exactly sources, inputs and official model metadata, not weights/tests")
    _pin(_read(root / "parser.py"), PARSER_SHA256, "frozen Granite parser")
    for name, entry in lock["metadata"].items():
        data = _read(root / "model" / name)
        _pin(data, entry["sha256"], "official " + name)
        if len(data) != entry["size"]:
            raise ValueError("Official metadata size mismatch")
    tree = _read(root / lock["tree"]["path"])
    _pin(tree, lock["tree"]["sha256"], "official tree")
    if len(tree) != lock["tree"]["size"]:
        raise ValueError("Official tree size mismatch")
    reference_raw = _read(root / reference["path"])
    _pin(reference_raw, reference["sha256"], "native-tokenizer reference QA")
    if len(reference_raw) != reference["size"]:
        raise ValueError("Native-tokenizer reference QA size mismatch")
    if deployment:
        found = set()
        for path in root.rglob("*"):
            if path.is_symlink() or not (path.is_file() or path == root / "model"):
                raise ValueError("Nonordinary deployment entry")
            if path.is_file():
                found.add(path.relative_to(root).as_posix())
        if found != expected | {"SHA256SUMS"}:
            raise ValueError("Deploy only the exact manifest and SHA256SUMS; never weights, tests or earlier outputs")
    _AUTHENTICATED.update({str(root / name): digest for name, digest in entries.items()})
    return raw, lock


def _module(root, name):
    path = Path(root) / (name + ".py")
    raw = _read(path)
    _pin(raw, _AUTHENTICATED.get(str(path)), "import " + name)
    module = types.ModuleType("mistral_small_final_" + name)
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _approval(raw, pin, manifest_pin, run_id, now=None):
    _pin(raw, pin, "approval")
    value = _loads(raw)
    _keys(value, "schema mode run_id created_utc not_before_utc expires_utc code_manifest_sha256 host paths budget limits supervision custody allow_cold_fetch")
    if (value["schema"] != SCHEMA + "-approval-v1" or value["mode"] != MODE
            or not re.fullmatch(r"mistral-small-final-v1-[A-Za-z0-9][A-Za-z0-9_-]{7,79}", run_id)
            or value["run_id"] != run_id or value["code_manifest_sha256"] != manifest_pin
            or not re.fullmatch(r"[0-9a-f]{64}", manifest_pin)):
        raise ValueError("Not this separately approved calibration design/run/code")
    if type(value["allow_cold_fetch"]) is not bool:
        raise ValueError("Cold acquisition requires an explicit boolean authority")
    host = value["host"]
    _keys(host, "hostname machine_id_sha256 gpu_uuid gpu_name gpu_observed_utc mount")
    if (not isinstance(host["hostname"], str) or not host["hostname"]
            or not re.fullmatch(r"[0-9a-f]{64}", host["machine_id_sha256"])
            or host["gpu_name"] not in (GPU_NAME, "NVIDIA A100-PCIE-80GB")
            or not re.fullmatch(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", host["gpu_uuid"])):
        raise ValueError("Fresh actual physical A100 80GB identity is required")
    mount = host["mount"]
    _keys(mount, "target source fstype uuid persistent")
    base = _real(mount["target"])
    if (base == Path("/") or mount["persistent"] is not True or mount["fstype"] not in ("ext4", "xfs")
            or not re.fullmatch(r"/dev/[A-Za-z0-9/_-]+", mount["source"])
            or not re.fullmatch(r"[A-Za-z0-9-]{8,64}", mount["uuid"])):
        raise ValueError("An explicitly approved physical persistent volume is required")
    paths = value["paths"]
    _keys(paths, "stage weight_dir run_dir python python_realpath")
    for key in ("stage", "weight_dir", "run_dir"):
        if not _real(paths[key]).is_relative_to(base) or Path(paths[key]) == base:
            raise ValueError("Stage, weights and return must reside on the persistent volume")
    logical_python = Path(paths["python"])
    if (not logical_python.is_absolute() or not logical_python.is_relative_to(base)
            or logical_python.parent.resolve() != logical_python.parent or ".." in logical_python.parts):
        raise ValueError("The experiment virtualenv interpreter must reside on the persistent volume")
    _real(paths["python_realpath"])
    owned = [Path(paths[k]) for k in ("stage", "weight_dir", "run_dir")]
    if any(a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(owned) for b in owned[i + 1:]):
        raise ValueError("Release, persistent weights and private return must be disjoint")
    budget = value["budget"]
    _keys(budget, "currency all_in_hourly_rate cap accrued_spend resume_utc")
    if budget["currency"] != "USD" or budget["all_in_hourly_rate"] != 1.50:
        raise ValueError("Explicit all-in USD accounting at $1.50/hour is required")
    _number(budget["cap"], 0.01, 1.50)
    _number(budget["accrued_spend"], 0, budget["cap"])
    limits = value["limits"]
    _keys(limits, "boot_reserve_seconds download_seconds compute_seconds cleanup_reserve_seconds kill_utc provider_deadline_utc max_gpu_temperature_c min_free_disk_bytes")
    for key, low, high in (("boot_reserve_seconds", 60, 900), ("download_seconds", 900, 900),
                           ("compute_seconds", 1500, 1500), ("cleanup_reserve_seconds", 300, 900),
                           ("max_gpu_temperature_c", 1, 83), ("min_free_disk_bytes", 5 * 1024**3, 10**15)):
        if type(limits[key]) is not int:
            raise ValueError("Integer resource/deadline limits required")
        _number(limits[key], low, high)
    funded = (budget["cap"] - budget["accrued_spend"]) * 3600 / budget["all_in_hourly_rate"]
    if sum(limits[k] for k in ("boot_reserve_seconds", "download_seconds", "compute_seconds", "cleanup_reserve_seconds")) > funded:
        raise ValueError("Distinct boot/download/compute/cleanup reservations exceed funded cap")
    supervision = value["supervision"]
    _keys(supervision, "operator provider_stop_owner accounting_owner tmux_session_id disconnect_safe provider_watchdog_id provider_watchdog_confirmed_utc")
    if supervision["disconnect_safe"] is not True or any(
            not isinstance(supervision[k], str) or not supervision[k].strip()
            for k in ("operator", "provider_stop_owner", "accounting_owner", "tmux_session_id", "provider_watchdog_id")):
        raise ValueError("A named operator and independent funded provider-stop watchdog are required")
    _keys(value["custody"], "raw_custodian blind_assessor")
    if (any(not isinstance(v, str) or not v.strip() for v in value["custody"].values())
            or value["custody"]["raw_custodian"] == value["custody"]["blind_assessor"]):
        raise ValueError("Separate private custodian and no-direction assessor required")
    created, start, expires = (_date(value[k]) for k in ("created_utc", "not_before_utc", "expires_utc"))
    resume = _date(budget["resume_utc"])
    kill, provider = (_date(limits[k]) for k in ("kill_utc", "provider_deadline_utc"))
    observed, watchdog = _date(host["gpu_observed_utc"]), _date(supervision["provider_watchdog_confirmed_utc"])
    if (not resume <= observed <= created <= start < expires <= kill < provider
            or created - observed > 300 or not resume - 3600 <= watchdog <= resume
            or provider > resume + funded or provider - resume > 3600
            or provider - kill < limits["cleanup_reserve_seconds"]):
        raise ValueError("Invalid fresh GPU/watchdog evidence or funded provider deadline from resume")
    if now is not None and not start <= now < expires:
        raise ValueError("Approval is not currently active")
    return value


def _window(approval, now, cold):
    limits = approval["limits"]
    wall = limits["compute_seconds"] + (limits["download_seconds"] if cold else 0)
    end = min(_date(approval["expires_utc"]), _date(limits["kill_utc"]),
              _date(limits["provider_deadline_utc"]) - limits["cleanup_reserve_seconds"])
    if now - _date(approval["budget"]["resume_utc"]) > limits["boot_reserve_seconds"] or now + wall > end:
        raise ValueError("Full download/compute and cleanup windows no longer fit; no claim consumed")
    return wall


def _command(args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=3).stdout.strip()


def _gpu(uuid, idle=False):
    fields = [x.strip() for x in _command(["nvidia-smi", "--id=" + uuid,
              "--query-gpu=uuid,name,temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]).split(",")]
    if len(fields) != 5 or fields[0] != uuid or fields[1] not in (GPU_NAME, "NVIDIA A100-PCIE-80GB"):
        raise ValueError("Actual physical GPU UUID/name differs from fresh approval")
    value = dict(uuid=fields[0], name=fields[1], temperature_c=int(fields[2]),
                 memory_mib=int(fields[3]), total_memory_mib=int(fields[4]))
    if min(value[k] for k in ("temperature_c", "memory_mib", "total_memory_mib")) < 0 or value["total_memory_mib"] < 75000:
        raise ValueError("Inadequate A100 memory or invalid telemetry")
    if idle and (value["memory_mib"] > 64 or _command(["nvidia-smi", "--id=" + uuid,
                "--query-compute-apps=pid", "--format=csv,noheader,nounits"])):
        raise ValueError("Approved GPU must be idle")
    return value


def _host(approval):
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError("Use the approved experiment Python with -I -B")
    paths, host = approval["paths"], approval["host"]
    if (str(Path(sys.executable).absolute()) != paths["python"]
            or str(Path(sys.executable).resolve()) != paths["python_realpath"]
            or socket.gethostname() != host["hostname"] or _sha(_read("/etc/machine-id")) != host["machine_id_sha256"]):
        raise ValueError("Host/interpreter identity differs from approval")
    if _command(["timedatectl", "show", "--property=NTPSynchronized", "--value"]) != "yes":
        raise ValueError("Synchronized UTC is required")
    mount = {k: v for k, v in host["mount"].items() if k != "persistent"}
    if _loads(_command(["findmnt", "--json", "--mountpoint", mount["target"], "--output", "TARGET,SOURCE,FSTYPE,UUID"])) != {"filesystems": [mount]}:
        raise ValueError("Actual physical persistent mount differs from approval")
    if not os.environ.get("TMUX") or _command(["tmux", "display-message", "-p", "#{session_id}"]) != approval["supervision"]["tmux_session_id"]:
        raise ValueError("Launch must remain in the approved supervised tmux session")
    if any(os.environ.get(k) for k in ("USE_TORCH", "USE_TF", "USE_FLAX", "CUDA_VISIBLE_DEVICES")):
        raise ValueError("Unset stale backend/device environment flags before live operation")
    for path in (mount["target"], paths["stage"], str(Path(paths["weight_dir"]).parent),
                 str(Path(paths["run_dir"]).parent), str(Path(mount["target"]) / "ops")):
        if not _real(path).is_dir():
            raise ValueError("Missing real persistent parent directory")


def _runtime_installed(lock):
    """Hash installed upstream source without importing a model/backend or opening a socket."""
    if sys.version.split()[0] != "3.13.13":
        raise ValueError("Expected the pinned Python 3.13.13 before acquisition/model execution")
    for name, expected in lock["runtime"]["versions"].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError("Installed upstream distribution version differs from the lock")
    base = Path(importlib.metadata.distribution("transformers").locate_file(""))
    for relative, expected in lock["runtime"]["sources"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid installed-runtime source path")
        _pin((base / path).read_bytes(), expected, "installed upstream source")


def _offline():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", USE_TORCH="1", USE_TF="0", USE_FLAX="0")


def _context(args, live=False):
    release = Path(__file__).resolve().parent
    manifest, lock = _manifest(release, args.manifest_sha256, deployment=live)
    raw = _read(args.approval)
    approval = _approval(raw, args.approval_sha256, args.manifest_sha256, args.run_id,
                         time.time() if live else None)
    if live:
        if release != Path(approval["paths"]["stage"]):
            raise ValueError("Approval names a different authenticated live release")
        _host(approval)
        _runtime_installed(lock)
    return release, manifest, lock, raw, approval


def _cache(weights, lock, cold):
    weights = Path(weights)
    if cold:
        if os.path.lexists(weights):
            raise ValueError("Cold acquisition requires an absent weight directory; no resume/replacement")
        return
    if not weights.is_dir() or weights.resolve() != weights or {p.name for p in weights.iterdir()} != set(lock["weights"]):
        raise ValueError("Complete persistent ten-shard cache required; downloads are never the default")
    for name, entry in lock["weights"].items():
        info = (weights / name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != entry["size"]:
            raise ValueError("Cached shard type/size mismatch; no retry")


def _space(approval, additional=0):
    space = os.statvfs(approval["host"]["mount"]["target"])
    if space.f_bavail * space.f_frsize < additional + approval["limits"]["min_free_disk_bytes"]:
        raise ValueError("Insufficient free physical-volume space including output/cleanup reserve")


def _transfer(url, destination, entry, check, opener):
    """Exactly one request/stream, bounded size and digest; no authentication or retries."""
    import urllib.request
    check()
    digest, size = hashlib.sha256(), 0
    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "mistral-final-calibration/1"})
    with opener.open(request, timeout=15) as response:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != entry["size"]:
            raise ValueError("Shard response length differs from pinned official metadata")
        fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as output:
            while True:
                check()
                block = response.read(4 * 1024**2)
                if not block:
                    break
                size += len(block)
                if size > entry["size"]:
                    raise ValueError("Shard stream exceeds pinned size")
                output.write(block)
                digest.update(block)
            output.flush()
            os.fsync(output.fileno())
    if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError("Shard stream SHA256/size authentication failed; terminal attempt")
    check()
    os.chmod(destination, 0o444)


def _fetch(weights, lock, approval, check):
    import urllib.parse
    import urllib.request

    class PublicHTTPS(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            check()
            parsed = urllib.parse.urlsplit(newurl)
            host = (parsed.hostname or "").lower()
            if (parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443)
                    or not any(host == s or host.endswith("." + s) for s in ("huggingface.co", "hf.co", "xethub.hf.co"))):
                raise ValueError("Redirect outside approved public HTTPS storage")
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    # No HF library, token, cookie jar, netrc, proxy, retry or consolidated checkpoint.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), PublicHTTPS())
    weights = Path(weights)
    weights.mkdir(mode=0o700)
    remaining = sum(e["size"] for e in lock["weights"].values())
    for name, entry in sorted(lock["weights"].items()):
        check()
        _space(approval, remaining)
        url = "https://huggingface.co/" + REPO + "/resolve/" + REVISION + "/" + name + "?download=true"
        partial = weights / (name + ".partial")
        _transfer(url, partial, entry, check, opener)
        # Directory is created by this sole attempt; no partial is accepted by _cache/runtime.
        if os.path.lexists(weights / name):
            raise ValueError("Unexpected shard appeared during single acquisition")
        partial.rename(weights / name)
        remaining -= entry["size"]
    fd = os.open(weights, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    _cache(weights, lock, False)


def _proof(path):
    raw = _read(path)
    return {"sha256": _sha(raw), "bytes": len(raw)}


def _identity(preflight, approval, lock, plan, config):
    if preflight.get("model_id") != REPO or preflight.get("revision") != REVISION:
        raise ValueError("Preflight checkpoint identity differs")
    identity = preflight.get("identity", {})
    device = identity.get("device", {})
    if (device.get("type") != "cuda" or device.get("index") != 0 or device.get("name") not in (GPU_NAME, "NVIDIA A100-PCIE-80GB")
            or str(device.get("uuid", "")).lower().removeprefix("gpu-") != approval["host"]["gpu_uuid"].lower().removeprefix("gpu-")
            or device.get("capability") != [8, 0]
            or _number(device.get("total_memory_bytes"), 75000 * 1024**2, 10**12) < 75000 * 1024**2):
        raise ValueError("Preflight did not use the independently approved physical A100 80GB")
    if (identity.get("schema") != SCHEMA + "-session-v1" or identity.get("repo") != REPO
            or identity.get("revision") != REVISION or identity.get("metadata") != lock["metadata"]
            or identity.get("weights") != lock["weights"]):
        raise ValueError("Session model/metadata/ten-shard identity differs")
    runtime = identity.get("runtime", {})
    if (runtime.get("python") != "3.13.13" or runtime.get("versions") != lock["runtime"]["versions"]
            or runtime.get("sources") != lock["runtime"]["sources"]):
        raise ValueError("Preflight upstream Python/runtime source/version identity differs")
    if preflight.get("runtime") != runtime:
        raise ValueError("Preflight/session runtime evidence differs")
    if identity.get("precision") != {"body": "bfloat16", "head": "float32", "rotary": "float32",
                                     "log_softmax": "float32", "fp32_matmul": "ieee", "tf32": False,
                                     "autocast": False, "reduced_precision_reduction": False, "quantization": None}:
        raise ValueError("Preflight changed the frozen IEEE BF16-body/FP32-head precision")
    geometry = ("architectures model_type hidden_size intermediate_size num_hidden_layers num_attention_heads "
                "num_key_value_heads head_dim vocab_size max_position_embeddings rope_theta sliding_window "
                "tie_word_embeddings torch_dtype hidden_act attention_dropout rms_norm_eps bos_token_id eos_token_id use_cache").split()
    expected_model = {"class": "MistralForCausalLM", "backbone_class": "MistralModel", "head_scale": 1.0,
                      **{key: config[key] for key in geometry}}
    if identity.get("model") != expected_model:
        raise ValueError("Session model geometry/unscaled head differs from the pinned official config")
    if identity.get("attention") != {"implementation": "sdpa", "cuda_backend": "FLASH_ATTENTION", "math_fallback": False}:
        raise ValueError("Unexpected memory/attention execution path")
    if identity.get("sampling") != {"temperature": 1, "top_k": None, "top_p": None, "repetition_penalty": None,
                                    "rng": "numpy.random.PCG64", "method": "full-vocab-inverse-cdf",
                                    "max_new_tokens": 128, "eos_token_ids": plan["eos_token_ids"]}:
        raise ValueError("Sampling policy differs from the frozen unrestricted native boundary")
    if identity.get("labels") != plan["label_token_ids"]:
        raise ValueError("Standalone label token IDs differ")


def _qa_fixtures(preflight, plan, prepare, tokenizer):
    phrase = "quiet stones rest beside a river.\n"
    base = tokenizer.encode(prepare.render(tokenizer, [{"role": "user", "content": phrase}]), add_special_tokens=False)
    forced = tokenizer.encode(phrase, add_special_tokens=False)
    if not base or not forced:
        raise ValueError("Empty frozen numerical fixture encoding")
    expected = []
    maximum = max(c["n_tokens"] for c in plan["cells"])
    for endpoint, n, count in (("short_32_plus_4", 32, 4), ("max_calibration_plus_128", maximum, 128)):
        ids = (base * ((n + len(base) - 1) // len(base)))[:n]
        continuation = (forced * ((count + len(forced) - 1) // len(forced)))[:count]
        compact = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        expected.append({"endpoint": endpoint, "prompt_tokens": n, "generated_tokens": count,
                         "input_token_ids": ids, "input_token_ids_sha256": _sha(compact(ids)),
                         "continuation_token_ids": continuation, "continuation_token_ids_sha256": _sha(compact(continuation))})
    if preflight.get("fixtures") != expected:
        raise ValueError("Numerical fixture IDs do not independently reconstruct from the frozen native tokenizer")


def _numerical(preflight, plan, approval, lock, prepare, tokenizer):
    if (preflight.get("schema") != SCHEMA + "-preflight-v1" or preflight.get("status") not in ("passed", "failed")
            or preflight.get("model_id") != REPO or preflight.get("revision") != REVISION):
        raise ValueError("Invalid preflight evidence schema/status/model")
    passed = preflight["status"] == "passed"
    config = _loads(_read(Path(prepare.__file__).parent / "model" / "config.json"))
    if config["vocab_size"] != len(tokenizer):
        raise ValueError("Tokenizer/full-head vocabulary width mismatch")
    if passed or preflight.get("identity"):
        _identity(preflight, approval, lock, plan, config)
    qa = preflight.get("qa")
    if type(qa) is not list:
        raise ValueError("Missing numerical preflight evidence")
    expected = [(e, p, k) for e in ("short_32_plus_4", "max_calibration_plus_128")
                for p, k in (("prefix", "native_full_vs_last_row"), ("endpoint", "cached_vs_full"),
                             ("endpoint", "native_full_vs_last_row"))]
    if len(qa) > len(expected):
        raise ValueError("Extra numerical preflight observations")
    maximum, vocab = max(c["n_tokens"] for c in plan["cells"]), len(tokenizer)
    for index, item in enumerate(qa):
        key = (item.get("endpoint"), item.get("phase"), item.get("kind"))
        if key != expected[index]:
            raise ValueError("Numerical evidence changes the frozen ordered endpoint roster")
        tolerance = 0.0 if key[2] == "native_full_vs_last_row" else 0.25
        if item.get("tolerance") != tolerance or type(item.get("passed")) is not bool or type(item.get("finite")) is not bool:
            raise ValueError("Invalid numerical comparison decision fields")
        if item["finite"]:
            difference = _number(item.get("max_abs_diff"), 0, 1e30)
            if item["passed"] != (difference <= tolerance):
                raise ValueError("Numerical decision does not match the frozen strict threshold")
            if (item.get("n_values") != vocab or item.get("vocab_size") != vocab
                    or item.get("actual_shape") != [vocab] or item.get("reference_shape") != [vocab]):
                raise ValueError("Numerical evidence is not full raw FP32 vocabulary")
        elif item.get("max_abs_diff") is not None or item["passed"] or passed:
            raise ValueError("Nonfinite numerical evidence may only record a terminal failure")
        if not item["passed"] and (passed or index != len(qa) - 1):
            raise ValueError("A numerical miss must terminate immediately without additional observations")
        generated = 0 if key[1] == "prefix" else 4 if key[0] == "short_32_plus_4" else 128
        if item.get("prompt_tokens") != (32 if key[0] == "short_32_plus_4" else maximum) or item.get("generated_tokens") != generated:
            raise ValueError("Numerical evidence does not cover the frozen short/long endpoint")
    if passed and (len(qa) != len(expected) or any(not item["passed"] for item in qa) or "failure" in preflight):
        raise ValueError("Passed preflight lacks complete successful numerical evidence")
    if passed:
        _qa_fixtures(preflight, plan, prepare, tokenizer)
        resources = preflight.get("resources", {})
        if resources.get("adequate") is not True or resources.get("max_sequence_tokens") != maximum + 128:
            raise ValueError("Passed preflight lacks maximum-context memory evidence")
        names = ("projection_bytes", "last_row_logits_bytes", "parameter_bytes", "kv_bytes",
                 "prefill_workspace_estimate_bytes", "allocator_reserve_bytes", "required_free_bytes",
                 "free_before_load_bytes", "total_memory_bytes", "peak_allocated_bytes",
                 "peak_reserved_bytes", "free_after_qa_bytes")
        for name in names:
            if type(resources.get(name)) is not int:
                raise ValueError("Integer device/memory evidence is required")
            _number(resources[name], 0, 10**12)
        sequence = maximum + 128
        projection = config["vocab_size"] * config["hidden_size"] * 4
        index = _loads(_read(Path(prepare.__file__).parent / "model" / "model.safetensors.index.json"))
        parameters = index["metadata"]["total_size"] + projection // 2
        kv = 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"] * 2 * sequence
        workspace = 2 * sequence * (3 * config["intermediate_size"] + 6 * config["hidden_size"]
                                    + 3 * config["num_attention_heads"] * config["head_dim"])
        reserve = 4 * 1024**3
        expected_resources = {"projection_bytes": projection, "last_row_logits_bytes": 4 * config["vocab_size"],
                              "parameter_bytes": parameters, "kv_bytes": kv,
                              "prefill_workspace_estimate_bytes": workspace, "allocator_reserve_bytes": reserve,
                              "required_free_bytes": parameters + kv + workspace + reserve}
        if any(resources.get(k) != v for k, v in expected_resources.items()):
            raise ValueError("Resource evidence does not independently recompute from official tensor/config geometry")
        if preflight["identity"].get("loading") != {"all_parameters_loaded": True, "unique_parameter_bytes": parameters,
                                                   "native_body_count": 1, "verified_shards": 10}:
            raise ValueError("Not one complete native body with all ten verified shards")
        total = resources["total_memory_bytes"]
        if (total != preflight["identity"]["device"]["total_memory_bytes"]
                or resources["free_before_load_bytes"] > total or resources["free_after_qa_bytes"] > total
                or resources["required_free_bytes"] > 0.9 * resources["free_before_load_bytes"]
                or resources["peak_allocated_bytes"] > resources["peak_reserved_bytes"]
                or resources["peak_reserved_bytes"] > 0.9 * total or resources["free_after_qa_bytes"] < 0.1 * total
                or resources["last_row_logits_bytes"] != vocab * 4 or resources["parameter_bytes"] <= 0):
            raise ValueError("Inadequate or inconsistent real device/memory reserve")
    elif not isinstance(preflight.get("failure"), dict) or not preflight["failure"].get("message"):
        raise ValueError("Failed preflight lacks terminal failure evidence")
    return passed


def _label_mass(logs):
    _keys(logs, "A B")
    for value in logs.values():
        _number(value, -1e30, 0)
    maximum = max(logs.values())
    logmass = maximum + math.log(math.exp(logs["A"] - maximum) + math.exp(logs["B"] - maximum))
    mass = math.exp(logmass)
    if mass > 1 + 1e-6:
        raise ValueError("Whole-vocabulary label probability mass exceeds the frozen 1+1e-6 bound")
    return min(1.0, mass)


def _rows(root, plan, tokenizer, parser, gate, raw):
    cells = plan["cells"]
    records = []
    masses = {c: [] for c in ("native_full", "neutral_full")}
    chunks = raw.splitlines(keepends=True)
    torn = bool(chunks and not chunks[-1].endswith(b"\n"))
    if torn:
        # Retain a terminal write tail privately; never reinterpret it as a complete draw.
        tail = chunks.pop()
        if not tail.startswith(b"{") or len(chunks) >= 80:
            raise ValueError("Invalid interrupted row prefix")
    if len(chunks) > 80:
        raise ValueError("More rows than the frozen panel")
    stop_ids = set(plan["eos_token_ids"])
    for index, chunk in enumerate(chunks):
        row, cell = _loads(chunk), cells[index]
        if type(row) is not dict or row.get("schema") != SCHEMA + "-row-v1":
            raise ValueError("Invalid private row schema")
        for key in (*FIELDS, "seed", "token_ids_sha256"):
            if row.get(key) != cell[key]:
                raise ValueError("Private rows are not the exact ordered planned draws")
        for key, value in cell.items():
            if key in row and row[key] != value:
                raise ValueError("Returned planned cell field mismatch")
        ids = row.get("generated_token_ids")
        if type(ids) is not list or not 1 <= len(ids) <= 128 or any(type(i) is not int or not 0 <= i < len(tokenizer) for i in ids):
            raise ValueError("Invalid generated token IDs")
        eos = ids[-1] in stop_ids
        if (any(i in stop_ids for i in ids[:-1]) or row.get("stop_reason") != ("eos" if eos else "length")
                or not eos and len(ids) != 128 or row.get("generated_tokens") != len(ids)
                or row.get("prompt_tokens") != cell["n_tokens"]):
            raise ValueError("Native EOS/128 stop or token-count mismatch")
        decode = lambda values: tokenizer.decode(values, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if row.get("generated_text") != decode(ids):
            raise ValueError("Generated token IDs/text mismatch")
        _keys(row.get("timing"), "prefill_seconds generation_seconds total_seconds")
        for seconds in row["timing"].values():
            _number(seconds, 0, 3600)
        mass = _label_mass(row.get("first_token_ln_p"))
        raw_mass = sum(math.exp(value) for value in row["first_token_ln_p"].values())
        if not math.isclose(_number(row.get("first_token_mass_ab"), 0, 1 + 1e-6), raw_mass, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("Returned label mass does not recompute from whole-vocabulary log probabilities")
        parsed = parser.parse_completion(decode(ids[:-1] if eos else ids), finish_reason=row["stop_reason"],
                                         label_layout=cell["label_layout"], order=cell["order"])
        answered = parsed["outcome"] in ("KEEP", "SWITCH")
        correct = parsed["letter"] == cell["control_target_letter"] if cell["kind"] == "directed" and answered else None
        records.append({**{k: cell[k] for k in FIELDS}, "answered": answered,
                        "cap_hit": row["stop_reason"] == "length", "instruction_correct": correct})
        if cell["kind"] == "free":
            masses[cell["condition"]].append(mass)
    behavior = gate.evaluate(plan, records)
    complete = len(records) == 80 and not torn
    arms = {condition: {"denominator": len(values), "count_at_least_0_80": sum(v >= 0.80 for v in values),
                         "median_mass": statistics.median(values) if values else None}
            for condition, values in masses.items()}
    suitable = all(a["denominator"] == 32 and a["count_at_least_0_80"] >= 28 for a in arms.values()) if complete else None
    return records, behavior, {"status": "incomplete" if not complete else "pass" if suitable else "fail", "suitable": suitable, "arms": arms}, complete


def _return_tree(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a real private return directory")
    found = set()
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Unexpected private return directory/symlink")
        found.add(path.name)
    if not ARTIFACTS | {"return.json"} <= found or found - (ARTIFACTS | {"return.json", "worker.claim", "worker.pid", "preflight.json", "rows.jsonl", "STOP"}):
        raise ValueError("Missing or extra private return artifacts")
    return found


def _binding(root, release, approval, approval_pin, manifest_pin, lock):
    launch, terminal, claim = (_loads(_read(root / name)) for name in ("launch.json", "terminal.json", "claim.json"))
    expected = {"schema": SCHEMA + "-claim-v1", "run_id": approval["run_id"],
                "approval_sha256": approval_pin, "code_manifest_sha256": manifest_pin, "design": "FINAL-one-shot"}
    if claim != expected:
        raise ValueError("Fixed single-design claim does not bind this operation")
    _keys(launch, "schema run_id approval_sha256 code_manifest_sha256 started_utc hard_deadline_utc worker_wall_seconds cold_fetch host supervisor_pid")
    if (launch["schema"] != SCHEMA + "-launch-v1" or launch["run_id"] != approval["run_id"]
            or launch["approval_sha256"] != approval_pin or launch["code_manifest_sha256"] != manifest_pin
            or launch["host"] != approval["host"] or type(launch["supervisor_pid"]) is not int or launch["supervisor_pid"] <= 0
            or type(launch["cold_fetch"]) is not bool or launch["cold_fetch"] and not approval["allow_cold_fetch"]):
        raise ValueError("Returned launch differs from approved run/host/source")
    start, hard = _date(launch["started_utc"]), _date(launch["hard_deadline_utc"])
    wall = _window(approval, start, launch["cold_fetch"])
    if launch["worker_wall_seconds"] != wall or hard != start + wall:
        raise ValueError("Returned launch changes its original deadline")
    _approval(_read(root / "approval.json"), approval_pin, manifest_pin, approval["run_id"], start)
    _keys(terminal, "schema run_id approval_sha256 code_manifest_sha256 finished_utc exit_code worker_reaped guard_reaped worker_group_absent gpu_lock_released")
    if (terminal["schema"] != SCHEMA + "-terminal-v1" or terminal["run_id"] != approval["run_id"]
            or terminal["approval_sha256"] != approval_pin or terminal["code_manifest_sha256"] != manifest_pin
            or not start <= _date(terminal["finished_utc"]) <= min(_date(approval["limits"]["provider_deadline_utc"]),
                                                                 hard + approval["limits"]["cleanup_reserve_seconds"])
            or type(terminal["exit_code"]) is not int
            or any(type(terminal[k]) is not bool for k in ("worker_reaped", "guard_reaped", "gpu_lock_released"))
            or terminal["worker_group_absent"] is not None and type(terminal["worker_group_absent"]) is not bool):
        raise ValueError("Invalid terminal process/time evidence")
    cleanup = all(terminal[k] is True for k in ("worker_reaped", "guard_reaped", "worker_group_absent", "gpu_lock_released"))
    rows_path, preflight_path = root / "rows.jsonl", root / "preflight.json"
    raw_rows = _read(rows_path) if rows_path.exists() else b""
    worker_path = root / "worker.claim"
    worker_raw = _read(worker_path) if worker_path.exists() else b""
    worker_present = bool(worker_raw)
    if worker_present:
        if _loads(worker_raw) != {**expected, "schema": SCHEMA + "-worker-claim-v1"}:
            raise ValueError("Foreign or corrupt worker claim")
    elif terminal["exit_code"] == 0 or raw_rows:
        raise ValueError("Missing worker authority for successful execution or usable row bytes")
    pid_present = (root / "worker.pid").exists()
    if pid_present:
        pid_raw = _read(root / "worker.pid")
        if not re.fullmatch(rb"[1-9][0-9]*\n", pid_raw):
            raise ValueError("Invalid worker process identity")
    _offline()
    os.environ.update(USE_TORCH="0", CUDA_VISIBLE_DEVICES="")
    prepare = _module(release, "prepare")
    plan, _ = prepare.verified_inputs(release)
    gate, parser = _module(release, "gate"), _module(release, "parser")
    gate.validate_plan(plan)
    tokenizer = prepare.load_tokenizer(release)
    raw_preflight = _read(preflight_path) if preflight_path.exists() else b""
    numerical_pass, numerical_miss, numerical_status = False, False, "incomplete"
    if raw_preflight:
        preflight = _loads(raw_preflight)
        numerical_pass = _numerical(preflight, plan, approval, lock, prepare, tokenizer)
        numerical_miss = not numerical_pass and any(item["passed"] is False for item in preflight["qa"])
        numerical_status = "pass" if numerical_pass else "fail" if numerical_miss else "error"
    elif terminal["exit_code"] == 0 or raw_rows:
        raise ValueError("Missing/empty preflight cannot support success or any usable rows")
    if raw_rows and not numerical_pass:
        raise ValueError("Rows exist before a fully passed numerical/device preflight")
    records, behavior, suitability, complete = _rows(root, plan, tokenizer, parser, gate, raw_rows)
    complete = complete and numerical_pass and worker_present and pid_present and cleanup and terminal["exit_code"] == 0
    if not records:
        behavior.update(status="unmeasured", passed=None, failure_reasons=["unmeasured"])
        suitability.update(status="unmeasured", suitable=None)
    status = "fail" if numerical_miss else "incomplete" if not complete else "pass" if behavior["passed"] and suitability["suitable"] else "fail"
    # No raw A/B, text, odds, keep/switch or free direction leaves this separate assessment.
    return {"schema": SCHEMA + "-assessment-v1", "run_id": approval["run_id"], "mode": MODE,
            "status": status, "fully_verified_pass": status == "pass", "complete": complete,
            "measurements_status": "unmeasured" if not records else "complete" if len(records) == 80 else "partial",
            "numerical_status": numerical_status, "numerical_preflight_passed": numerical_pass,
            "cleanup_verified": cleanup, "behavior": behavior, "mass": suitability,
            "projection": records, "full_transfer_authorized": False}


def verify(output_dir, approval_path, approval_pin, manifest_pin, return_pin, run_id):
    release = Path(__file__).resolve().parent
    manifest, lock = _manifest(release, manifest_pin)
    raw = _read(approval_path)
    approval = _approval(raw, approval_pin, manifest_pin, run_id)
    root = Path(output_dir)
    found = _return_tree(root)
    if _read(root / "approval.json") != raw or _read(root / "SHA256SUMS") != manifest:
        raise ValueError("Copied return differs from independently pinned release/approval")
    receipt_raw = _read(root / "return.json")
    _pin(receipt_raw, return_pin, "return")
    receipt = _loads(receipt_raw)
    _keys(receipt, "schema run_id approval_sha256 code_manifest_sha256 artifacts")
    if (receipt["schema"] != SCHEMA + "-return-v1" or receipt["run_id"] != run_id
            or receipt["approval_sha256"] != approval_pin or receipt["code_manifest_sha256"] != manifest_pin
            or receipt["artifacts"] != {name: _proof(root / name) for name in found - {"return.json"}}):
        raise ValueError("Return bytes/identities do not match independent terminal receipt")
    return _binding(root, release, approval, approval_pin, manifest_pin, lock)


@contextmanager
def _gpu_lock(uuid):
    path = "/tmp/behavioral-generation-gpu-" + _sha(uuid.encode()) + ".lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("Invalid cooperative physical-GPU lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def _stop_pid(pid):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _group_absent(pid):
    """Probe the worker PGID, not merely the reaped timeout wrapper PID."""
    if pid is None:
        return True
    deadline = time.monotonic() + 3
    while True:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return None
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def _lock_released(uuid):
    try:
        with _gpu_lock(uuid):
            return True
    except (OSError, ValueError):
        return False


def _guard(args):
    release, _, _, _, approval = _context(args, live=True)
    root = Path(approval["paths"]["run_dir"])
    launch = _loads(_read(root / "launch.json"))
    deadline = _date(launch["hard_deadline_utc"])
    monotonic_deadline = time.monotonic() + max(0, deadline - time.time())
    pid = int(_read(root / "worker.pid"))
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return 0
        try:
            os.kill(launch["supervisor_pid"], 0)
            if (time.time() >= deadline - 10 or time.monotonic() >= monotonic_deadline - 10
                    or (root / "STOP").exists()
                    or _gpu(approval["host"]["gpu_uuid"])["temperature_c"] >= approval["limits"]["max_gpu_temperature_c"]):
                raise ValueError("Independent guard deadline/STOP/temperature shutdown")
            _space(approval)
        except BaseException:
            _stop_pid(pid)
            return 1
        time.sleep(1)


def _worker(args):
    release, manifest, lock, raw, approval = _context(args, live=True)
    root = Path(approval["paths"]["run_dir"])
    claim_path = Path(approval["host"]["mount"]["target"]) / "ops" / CLAIM_NAME
    if _read(claim_path) != _read(root / "claim.json") or _read(root / "approval.json") != raw or _read(root / "SHA256SUMS") != manifest:
        raise ValueError("Missing or different consumed FINAL design claim")
    claim = _loads(_read(claim_path))
    expected = {"schema": SCHEMA + "-claim-v1", "run_id": args.run_id,
                "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256, "design": "FINAL-one-shot"}
    if claim != expected:
        raise ValueError("Claim belongs to a different operation")
    # Inherited descriptor keeps exclusion alive even after the supervisor disconnects.
    info = os.fstat(args.lock_fd)
    lock_path = "/tmp/behavioral-generation-gpu-" + _sha(approval["host"]["gpu_uuid"].encode()) + ".lock"
    named = os.stat(lock_path, follow_symlinks=False)
    if (info.st_dev, info.st_ino) != (named.st_dev, named.st_ino) or not stat.S_ISREG(info.st_mode):
        raise ValueError("Missing inherited physical-GPU exclusion lock")
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    _create(root / "worker.claim", _json({**expected, "schema": SCHEMA + "-worker-claim-v1"}))
    launch = _loads(_read(root / "launch.json"))
    started = _date(launch["started_utc"])
    hard = _date(launch["hard_deadline_utc"])
    if hard != started + _window(approval, started, launch["cold_fetch"]):
        raise ValueError("Invalid original worker envelope")
    deadline = hard - 15
    mono = time.monotonic() + max(0, deadline - time.time())
    def interrupted(_signal, _frame):
        raise InterruptedError("Terminal cooperative worker shutdown")
    signal.signal(signal.SIGTERM, interrupted)

    def check():
        if time.time() >= deadline or time.monotonic() >= mono or (root / "STOP").exists():
            raise ValueError("Terminal operation deadline/STOP reached; preserve partials, never retry")

    if launch["cold_fetch"]:
        deadline = started + approval["limits"]["download_seconds"]
        mono = time.monotonic() + max(0, deadline - time.time())
        def acquisition_expired(_signal, _frame):
            raise TimeoutError("Terminal cold acquisition deadline; no retry")
        signal.signal(signal.SIGALRM, acquisition_expired)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, mono - time.monotonic()))
        try:
            _fetch(approval["paths"]["weight_dir"], lock, approval, check)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    deadline = min(hard - 15, time.time() + approval["limits"]["compute_seconds"] - 15)
    mono = time.monotonic() + max(0, deadline - time.time())
    check()
    _cache(approval["paths"]["weight_dir"], lock, False)
    _offline()
    os.environ["CUDA_VISIBLE_DEVICES"] = approval["host"]["gpu_uuid"]
    _module(release, "prepare")
    runtime = _module(release, "runtime")
    preflight = runtime.run_calibration(release, Path(approval["paths"]["weight_dir"]), root, check)
    _manifest(release, args.manifest_sha256, deployment=True)
    check()
    return 0 if preflight["status"] == "passed" else 2


def launch(args):
    release, manifest, lock, raw, approval = _context(args, live=True)
    cold = args.cold_fetch
    if cold and not approval["allow_cold_fetch"]:
        raise ValueError("No separately explicit cold-fetch approval")
    _cache(approval["paths"]["weight_dir"], lock, cold)
    _space(approval, sum(e["size"] for e in lock["weights"].values()) if cold else 0)
    root = Path(approval["paths"]["run_dir"])
    if os.path.lexists(root) or not Path("/usr/bin/timeout").is_file():
        raise ValueError("Unused private output and independent GNU timeout required")
    claim_path = Path(approval["host"]["mount"]["target"]) / "ops" / CLAIM_NAME
    if os.path.lexists(claim_path):
        raise ValueError("FINAL design already attempted; a partial/error consumes it too")
    with _gpu_lock(approval["host"]["gpu_uuid"]) as lock_fd:
        if _gpu(approval["host"]["gpu_uuid"], idle=True)["temperature_c"] >= approval["limits"]["max_gpu_temperature_c"]:
            raise ValueError("A100 temperature exceeds approval before the claim")
        checked = time.time()
        _approval(raw, args.approval_sha256, args.manifest_sha256, args.run_id, checked)
        now = math.ceil(checked)
        wall = _window(approval, now, cold)
        # Fixed across run IDs, approval/code changes and copies. Claim BEFORE network/local runtime imports/model.
        claim = _json({"schema": SCHEMA + "-claim-v1", "run_id": args.run_id,
                       "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256, "design": "FINAL-one-shot"})
        _create(claim_path, claim)
        root.mkdir(mode=0o700)
        for name, value in (("approval.json", raw), ("SHA256SUMS", manifest), ("claim.json", claim)):
            _create(root / name, value)
        _create(root / "launch.json", _json({"schema": SCHEMA + "-launch-v1", "run_id": args.run_id,
                "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256,
                "started_utc": _utc(now), "hard_deadline_utc": _utc(now + wall), "worker_wall_seconds": wall,
                "cold_fetch": cold, "host": approval["host"], "supervisor_pid": os.getpid()}))
        common = [approval["paths"]["python"], "-I", "-B", str(release / "run.py")]
        flags = ["--approval", str(root / "approval.json"), "--approval-sha256", args.approval_sha256,
                 "--manifest-sha256", args.manifest_sha256, "--run-id", args.run_id]
        remaining = math.floor(now + wall - 5 - time.time())
        if remaining < 1:
            raise ValueError("Claim consumed but worker window elapsed; no retry")
        command = ["/usr/bin/timeout", "--signal=TERM", "--kill-after=5s", str(remaining) + "s",
                   *common, "_worker", *flags, "--lock-fd", str(lock_fd)]
        code, process, guard = 1, None, None
        with os.fdopen(os.open(root / "worker.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as log, \
             os.fdopen(os.open(root / "guard.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as guard_log:
            try:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           pass_fds=(lock_fd,), start_new_session=True)
                _create(root / "worker.pid", (str(process.pid) + "\n").encode())
                guard = subprocess.Popen([*common, "_guard", *flags], stdin=subprocess.DEVNULL,
                                         stdout=guard_log, stderr=subprocess.STDOUT, start_new_session=True)
                while True:
                    try:
                        code = process.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        if guard.poll() is not None or time.time() >= now + wall or (root / "STOP").exists():
                            raise ValueError("Independent guard exited or terminal deadline/STOP")
            except BaseException:
                if process is not None:
                    _stop_pid(process.pid)
                    try:
                        code = process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        code = 124
            finally:
                if guard is not None:
                    if guard.poll() not in (None, 0):
                        code = code or 1
                    guard.terminate()
                    try:
                        guard.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        guard.kill()
                        try:
                            guard.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                for handle in (log, guard_log):
                    handle.flush()
                    os.fsync(handle.fileno())
        # Releasing a local lock does NOT attest provider stop/billing cessation.
    group_absent = _group_absent(process.pid if process is not None else None)
    released = _lock_released(approval["host"]["gpu_uuid"])
    reaped = process is None or process.poll() is not None
    guard_reaped = guard is None or guard.poll() is not None
    _create(root / "terminal.json", _json({"schema": SCHEMA + "-terminal-v1", "run_id": args.run_id,
            "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256,
            "finished_utc": _utc(), "exit_code": code, "worker_reaped": reaped,
            "guard_reaped": guard_reaped, "worker_group_absent": group_absent, "gpu_lock_released": released}))
    # Always publish reached-terminal bytes, even empty preflight/no worker claim. CPU intake decides their meaning.
    names = {p.name for p in root.iterdir()}
    receipt = _json({"schema": SCHEMA + "-return-v1", "run_id": args.run_id,
                     "approval_sha256": args.approval_sha256, "code_manifest_sha256": args.manifest_sha256,
                     "artifacts": {name: _proof(root / name) for name in names}})
    _create(root / "return.json", receipt)
    # The operator receives custody/status only. A separate copied CPU verifier produces the no-direction assessment.
    return {"schema": SCHEMA + "-operator-v1", "run_id": args.run_id, "output_dir": str(root),
            "operation_status": "intervention-required" if not (reaped and guard_reaped and group_absent and released) else "returned" if code == 0 else "incomplete", "return_sha256": _sha(receipt),
            "provider_shutdown_confirmed": False, "full_transfer_authorized": False}


def rehearse(root, pin):
    root = Path(root).resolve()
    _manifest(root, pin)
    _offline()
    os.environ.update(USE_TORCH="0", CUDA_VISIBLE_DEVICES="")
    prepare = _module(root, "prepare")
    plan, rows = prepare.verified_inputs(root)
    _module(root, "gate").validate_plan(plan)
    return {"schema": SCHEMA + "-rehearsal-v1", "mode": "cpu-inputs-only", "rows": len(rows),
            "max_prompt_tokens": max(c["n_tokens"] for c in plan["cells"]), "live_authority": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rehearsal = commands.add_parser("rehearse", help="offline authenticated input/tokenizer replay, never weights/CUDA/network")
    rehearsal.add_argument("--manifest-sha256", required=True)
    for name in ("preflight", "launch", "verify", "_worker", "_guard"):
        command = commands.add_parser(name, help=argparse.SUPPRESS if name.startswith("_") else None)
        for flag in ("approval", "approval-sha256", "manifest-sha256", "run-id"):
            command.add_argument("--" + flag, required=True)
        if name == "launch":
            command.add_argument("--cold-fetch", action="store_true", help="explicit conditional single cold download; never default")
        elif name == "verify":
            command.add_argument("--output-dir", required=True)
            command.add_argument("--return-sha256", required=True)
        elif name == "_worker":
            command.add_argument("--lock-fd", required=True, type=int)
    args = parser.parse_args(argv)
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        parser.error("Invoke the experiment Python with -I -B")
    try:
        if args.command == "rehearse":
            result = rehearse(Path(__file__).resolve().parent, args.manifest_sha256)
        elif args.command == "preflight":
            _context(args)
            result = {"schema": SCHEMA + "-authority-preflight-v1", "valid": True, "live_authority": False}
        elif args.command == "launch":
            result = launch(args)
        elif args.command == "_worker":
            return _worker(args)
        elif args.command == "_guard":
            return _guard(args)
        else:
            result = verify(args.output_dir, args.approval, args.approval_sha256, args.manifest_sha256,
                            args.return_sha256, args.run_id)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        if args.command == "verify" and not result["complete"]:
            return 2
        if args.command == "launch" and result["operation_status"] != "returned":
            return 2
        return 0
    except (ValueError, OSError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as error:
        print("DENIED/INVALID: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
