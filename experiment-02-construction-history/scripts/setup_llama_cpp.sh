#!/usr/bin/env bash
# Pinned CUDA build and offline conversion of the PLAN.md HF snapshots.
# Usage: setup_llama_cpp.sh [--build-only|--convert-only]
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UV="${UV:-$(command -v uv || printf '%s' "$HOME/.local/bin/uv")}"
CUDA_ARCH="${CUDA_ARCH:-86}"
NVCC="${NVCC:-${CUDACXX:-/usr/local/cuda/bin/nvcc}}"
if [[ ! -x "$NVCC" ]]; then NVCC="$(command -v nvcc)"; fi
CC="${CC:-gcc}"
CXX="${CXX:-g++}"
CUDA_HOST_COMPILER="${CUDA_HOST_COMPILER:-${CUDAHOSTCXX:-$CXX}}"
TAG=v0.7.0
COMMIT=620d2225cc436ab0b001e3200e590e3b286ef9ab
SOURCE="$ROOT/tools/llama.cpp"
VENV="$ROOT/tools/convert-venv"
MODE="${1:-all}"
case "$MODE" in all|--build-only|--convert-only) ;; *) echo "Usage: $0 [--build-only|--convert-only]" >&2; exit 2;; esac
mkdir -p "$ROOT/tools" "$ROOT/models"
if [[ ! -d "$SOURCE/.git" ]]; then
    git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$SOURCE"
fi
if [[ "$(git -C "$SOURCE" rev-parse HEAD)" != "$COMMIT" ]]; then
    echo "Refusing to modify an existing llama.cpp checkout not at $TAG ($COMMIT)" >&2
    exit 1
fi
if [[ ! -x "$VENV/bin/python" ]]; then
    "$UV" venv --python 3.13 "$VENV"
fi
PYTHON="$VENV/bin/python"
if [[ "$MODE" != --convert-only ]]; then
    "$UV" pip install --python "$PYTHON" 'cmake>=3.28,<5'
    CMAKE="$VENV/bin/cmake"
    FLAGS=(
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_CUDA=ON
        "-DCMAKE_CUDA_COMPILER=$NVCC"
        "-DCMAKE_CUDA_HOST_COMPILER=$CUDA_HOST_COMPILER"
        "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH"
        "-DCMAKE_C_COMPILER=$CC"
        "-DCMAKE_CXX_COMPILER=$CXX"
        -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_EXAMPLES=OFF
        -DLLAMA_BUILD_SERVER=ON
    )
    "$CMAKE" -S "$SOURCE" -B "$SOURCE/build" "${FLAGS[@]}"
    "$CMAKE" --build "$SOURCE/build" --config Release --target llama-server -j "${BUILD_JOBS:-8}"
    "$PYTHON" - "$ROOT" "$TAG" "$COMMIT" "${FLAGS[@]}" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
root, tag, commit, *flags = sys.argv[1:]
root = Path(root)
info = {
    "tag": tag, "commit": commit, "flags": flags,
    "binary": str(root / "tools/llama.cpp/build/bin/llama-server"),
    "nvcc": subprocess.check_output([next(flag.split("=", 1)[1] for flag in flags if flag.startswith("-DCMAKE_CUDA_COMPILER=")), "--version"], text=True).strip(),
}
(root / "tools/llama_cpp_build.json").write_text(json.dumps(info, indent=2) + "\n")
PY
fi
printf 'llama.cpp commit: %s (%s)\nllama-server: %s\n' "$COMMIT" "$TAG" "$SOURCE/build/bin/llama-server"
if [[ "$MODE" != --convert-only ]]; then "$SOURCE/build/bin/llama-server" --version; fi
if [[ "$MODE" == --build-only ]]; then exit 0; fi
# The manifest is the converter lockfile, including the CPU-only torch build.
# Do not let a newer Transformers/NumPy silently change the GGUF bytes.
CONVERTER_PINS="$("$PYTHON" - "$ROOT/models/gguf_manifest.json" <<'PY'
import json
import sys
manifest = json.load(open(sys.argv[1]))
packages = manifest["qwen"]["converter_packages"]
if any(row["converter_packages"] != packages for row in manifest.values()):
    raise RuntimeError("GGUF manifest has conflicting converter package pins")
print("\n".join(f"{name}=={version}" for name, version in packages.items()))
PY
)"
mapfile -t PINS <<< "$CONVERTER_PINS"
"$UV" pip install --python "$PYTHON" --index-strategy unsafe-best-match \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
    -r "$SOURCE/requirements/requirements-convert_hf_to_gguf.txt" "${PINS[@]}"
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - "$ROOT" "$COMMIT" <<'PY'
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from huggingface_hub import snapshot_download
from exp02.chat import MODELS
root = Path(sys.argv[1])
commit = sys.argv[2]
manifest_path = root / "models/gguf_manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
for key, spec in MODELS.items():
    snapshot = Path(snapshot_download(spec.hf_id, revision=spec.revision, local_files_only=True))
    existing = manifest.get(key, {})
    if spec.gguf_path.exists():
        if existing.get("hf_id") != spec.hf_id or existing.get("revision") != spec.revision or existing.get("llama_cpp_commit") != commit:
            raise RuntimeError(f"Refusing unmanifested or differently pinned GGUF: {spec.gguf_path}")
    else:
        temporary = spec.gguf_path.with_suffix(".gguf.partial")
        try:
            subprocess.run([
                sys.executable, str(root / "tools/llama.cpp/convert_hf_to_gguf.py"),
                str(snapshot), "--outtype", "q8_0", "--outfile", str(temporary),
            ], check=True)
            temporary.rename(spec.gguf_path)
        finally:
            temporary.unlink(missing_ok=True)
    with spec.gguf_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if existing and existing.get("sha256") != digest:
        raise RuntimeError(f"GGUF checksum changed: {spec.gguf_path}; expected {existing.get('sha256')}, actual {digest}")
    manifest[key] = {
        "hf_id": spec.hf_id, "revision": spec.revision,
        "path": str(spec.gguf_path.relative_to(root)), "sha256": digest,
        "size_bytes": spec.gguf_path.stat().st_size, "outtype": "q8_0",
        "llama_cpp_commit": commit, "text_only": True,
        "converter_packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "gguf", "sentencepiece", "protobuf", "huggingface_hub")},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{key}: {spec.gguf_path} sha256={digest}", flush=True)
PY
