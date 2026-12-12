"""Deterministic seeds, recoverable progress, and atomic create-only outputs."""

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TextIO


EXP_DIR = Path(__file__).resolve().parents[2]
GPU_LOCK_PATH = Path("/tmp/exp02-gpu.lock")
_LOG = logging.getLogger(__name__)


@contextmanager
def gpu_lock(path: Path | None = None):
    """Hold the shared GPU lock until the context exits."""
    with (path or GPU_LOCK_PATH).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def data_dir(*parts: str) -> Path:
    return EXP_DIR.joinpath("data", *parts)


def runs_dir(*parts: str) -> Path:
    return EXP_DIR.joinpath("runs", *parts)


def hashed_seed(*parts: object) -> int:
    payload = "|".join(map(str, ("exp02-pilot-v1", *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


@contextmanager
def _atomic_output(path: str | Path):
    """Link a completed, fsynced same-directory temporary file into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        # Unlike replace/rename, link refuses an output created by another writer.
        os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def create_jsonl(path: str | Path, rows: Iterable[object]) -> None:
    """Publish all rows at once; an interrupted/failed writer leaves no final file."""
    with _atomic_output(path) as handle:
        for row in rows:
            handle.write(_json(row) + "\n")


def create_json(path: str | Path, obj: object) -> None:
    """Publish complete JSON atomically without replacing an existing output."""
    with _atomic_output(path) as handle:
        handle.write(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
        handle.write("\n")


class JsonlAppender:
    """A flushed, key-deduplicated progress log; existing logs require explicit resume.

    ``key`` is a row field name or a callable returning a hashable completion key.
    Resuming validates existing rows before opening for appends. A malformed,
    unterminated final JSON row is truncated with a warning (including byte
    counts); interior corruption, terminated bad rows, and invalid keys raise.
    ``append`` returns False for an already finished key, otherwise writes the row
    and returns True. A failed serialization never marks a key as finished.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        resume: bool = False,
        key: str | Callable[[Mapping[str, Any]], object] = "key",
    ) -> None:
        self.path = Path(path)
        self._key = key
        self.finished_keys: set[object] = set()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: TextIO
        if resume and self.path.exists():
            with self.path.open("rb+") as handle:
                size = os.fstat(handle.fileno()).st_size
                start = 0
                needs_newline = False
                for line_number, line in enumerate(handle, 1):
                    end = start + len(line)
                    try:
                        row = json.loads(line.decode("utf-8"))
                    except (ValueError, UnicodeError) as exc:
                        if end != size or line.endswith(b"\n"):
                            raise ValueError(f"Invalid progress row {self.path}:{line_number}: {exc}") from exc
                        handle.truncate(start)
                        handle.flush()
                        os.fsync(handle.fileno())
                        _LOG.warning(
                            "Recovered %s: truncated %d incomplete trailing bytes "
                            "(file size %d -> %d bytes)",
                            self.path, len(line), size, start,
                        )
                        needs_newline = False
                        break
                    try:
                        self.finished_keys.add(self._row_key(row))
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"Invalid progress row {self.path}:{line_number}: {exc}") from exc
                    # Preserve complete JSON without its terminal newline.
                    needs_newline = not line.endswith(b"\n")
                    start = end
            self._handle = self.path.open("a", encoding="utf-8", newline="\n")
            if needs_newline:
                self._handle.write("\n")
                self._handle.flush()
        else:
            self._handle = self.path.open("x", encoding="utf-8", newline="\n")

    def _row_key(self, row: Mapping[str, Any]) -> object:
        value = row[self._key] if isinstance(self._key, str) else self._key(row)
        hash(value)
        return value

    def append(self, row: Mapping[str, Any]) -> bool:
        if self._handle.closed:
            raise ValueError("Cannot append to a closed progress log")
        key = self._row_key(row)
        if key in self.finished_keys:
            return False
        line = _json(row) + "\n"
        self._handle.write(line)
        self._handle.flush()
        self.finished_keys.add(key)
        return True

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "JsonlAppender":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
