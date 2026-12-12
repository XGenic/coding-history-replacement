"""Bubblewrap supervisor for LiveCodeBench functional tests.

Comparison and the import preamble follow LiveCodeBench's ``grade_call_based``
at commit 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24. Intentional differences:
all tests run, each uses a fresh Solution instance, only Solution methods are
entrypoints, invalid JSON is reported per test, and compile/load/entrypoint
failures have explicit statuses. Wall-clock deadlines include construction and
comparison, not just the method call. Normal Python exceptions are per-test
errors; process exits and timeouts restart the interpreter for the next test.
Module globals otherwise persist between tests, as in LiveCodeBench.

No untrusted code runs in the parent or in the project's virtual environment.
Sandbox setup errors raise RuntimeError, rather than being scored as bad code.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import tempfile
import time
from typing import Literal, Sequence

SANDBOX_VERSION = "exp02-bwrap-lcb-v1"
BWRAP_PATH = Path("/usr/bin/bwrap")
PYTHON_PATH = (
    Path.home()
    / ".local/share/uv/python/cpython-3.13.13-linux-x86_64-gnu/bin/python3.13"
)
_PROCESS_LIMIT = 8
_FILE_LIMIT = 1024 * 1024
_TMP_LIMIT = 64 * 1024 * 1024
_STARTUP_TIMEOUT = 15.0
_CHILD_PATH = Path(__file__).with_name("_sandbox_child.py")


@dataclass(frozen=True)
class TestCase:
    input: str
    output: str


@dataclass(frozen=True)
class TestResult:
    index: int
    status: Literal["pass", "fail", "timeout", "error"]
    detail: str


@dataclass(frozen=True)
class RunResult:
    status: Literal["ok", "syntax_error", "load_error", "no_entrypoint"]
    results: tuple[TestResult, ...]
    n_pass: int
    n_total: int


@lru_cache(maxsize=1)
def _runtime() -> tuple[tuple[str, ...], str, str]:
    """Resolve only the ELF dependencies of the pinned standalone interpreter."""
    if not BWRAP_PATH.is_file() or not PYTHON_PATH.is_file():
        raise RuntimeError(f"Required sandbox runtime missing: {BWRAP_PATH}, {PYTHON_PATH}")
    try:
        linked = subprocess.run(
            ["ldd", str(PYTHON_PATH)], capture_output=True, text=True, check=True,
            timeout=10,
        ).stdout
        libraries = set(re.findall(r"=> (/\S+)", linked))
        libraries.update(re.findall(r"^\s*(/\S+)\s+\(", linked, re.MULTILINE))
        if "not found" in linked or not libraries:
            raise RuntimeError(f"Cannot resolve interpreter dependencies: {linked.strip()}")
        python_version = subprocess.run(
            [str(PYTHON_PATH), "-I", "-S", "--version"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        bwrap_version = subprocess.run(
            [str(BWRAP_PATH), "--version"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Cannot inspect sandbox runtime: {exc}") from exc
    if python_version != "Python 3.13.13":
        raise RuntimeError(f"Expected standalone Python 3.13.13; found {python_version}")
    return tuple(sorted(libraries)), python_version, bwrap_version


def describe_sandbox() -> dict:
    libraries, python_version, bwrap_version = _runtime()
    return {
        "version": SANDBOX_VERSION,
        "bwrap_path": str(BWRAP_PATH),
        "bwrap_version": bwrap_version,
        "python_path": str(PYTHON_PATH),
        "python_version": python_version,
        "python_flags": ["-I", "-S"],
        "shared_libraries": list(libraries),
        "namespaces": "--unshare-all",
        "limits": {
            "default_memory_mb": 1024,
            "default_per_test_timeout_s": 6.0,
            "rlimit_as": "memory_mb * 1024 * 1024",
            "rlimit_cpu_s": "ceil(per_test_timeout_s) * (remaining_tests + 1) + 2",
            "rlimit_nproc": _PROCESS_LIMIT,
            "rlimit_fsize_bytes": _FILE_LIMIT,
            "rlimit_core_bytes": 0,
            "tmpfs_bytes": _TMP_LIMIT,
            "startup_timeout_s": _STARTUP_TIMEOUT,
        },
    }


def _command(work: Path, start: int, timeout: float, memory_mb: int) -> list[str]:
    libraries, _, _ = _runtime()
    prefix = PYTHON_PATH.parent.parent
    command = [
        str(BWRAP_PATH), "--unshare-all", "--unshare-user",
        "--die-with-parent", "--new-session", "--disable-userns",
        "--uid", "65534", "--gid", "65534",
        "--cap-drop", "ALL", "--clearenv",
        "--ro-bind", str(PYTHON_PATH), "/python/bin/python3.13",
        "--ro-bind", str(prefix / "lib/python3.13"), "/python/lib/python3.13",
        # -S excludes site-packages from sys.path; hide it as well, so manual
        # imports cannot reach even the standalone installation's bundled pip.
        "--ro-bind", str(work / "empty"), "/python/lib/python3.13/site-packages",
    ]
    for library in libraries:
        command.extend(["--ro-bind", library, library])
    command.extend([
        "--ro-bind", str(work), "/work",
        "--ro-bind", str(_CHILD_PATH), "/runner.py",
        "--proc", "/proc", "--dev", "/dev",
        "--size", str(_TMP_LIMIT), "--tmpfs", "/tmp",
        "--chdir", "/tmp", "--remount-ro", "/",
        "--", "/python/bin/python3.13", "-I", "-S", "/runner.py",
        str(start), str(timeout), str(memory_mb), str(_PROCESS_LIMIT), str(_FILE_LIMIT),
    ])
    return command


class _Deadline(Exception):
    pass


class _ChildDied(Exception):
    pass


class _Child:
    def __init__(self, command: list[str]):
        self.process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True, close_fds=True,
        )
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.buffer = bytearray()

    def read(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            newline = self.buffer.find(b"\n")
            if newline >= 0:
                line = bytes(self.buffer[:newline])
                del self.buffer[:newline + 1]
                try:
                    message = json.loads(line)
                except (ValueError, UnicodeError) as exc:
                    raise _ChildDied("Invalid sandbox result JSON") from exc
                if not isinstance(message, dict):
                    raise _ChildDied("Invalid sandbox result message")
                return message
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise _Deadline
            data = os.read(self.process.stdout.fileno(), 8192)
            if not data:
                raise _ChildDied("Sandbox process exited before returning a result")
            self.buffer.extend(data)
            if len(self.buffer) > 16384:
                raise _ChildDied("Sandbox result exceeded protocol size limit")

    def stop(self) -> str:
        # bwrap owns a separate process group. Its death also kills the
        # --die-with-parent command and the entire private PID namespace,
        # including descendants that tried setsid()/setpgid().
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait()
        self.selector.close()
        self.process.stdout.close()
        stderr = self.process.stderr.read(4096).decode("utf-8", errors="replace").strip()
        self.process.stderr.close()
        return stderr


def _result(status: str, results: list[TestResult]) -> RunResult:
    return RunResult(status, tuple(results), sum(r.status == "pass" for r in results), len(results))


def run(
    code: str,
    tests: Sequence[TestCase],
    func_name: str,
    *,
    per_test_timeout_s: float = 6.0,
    memory_mb: int = 1024,
) -> RunResult:
    """Grade every test, restarting after timeouts and abnormal process exits."""
    if not math.isfinite(per_test_timeout_s) or per_test_timeout_s <= 0:
        raise ValueError("per_test_timeout_s must be finite and positive")
    if not isinstance(memory_mb, int) or memory_mb <= 0:
        raise ValueError("memory_mb must be a positive integer")
    tests = tuple(tests)
    _runtime()
    results: list[TestResult] = []
    with tempfile.TemporaryDirectory(prefix="exp02-sandbox-") as directory:
        work = Path(directory)
        (work / "empty").mkdir()
        (work / "job.json").write_text(json.dumps({
            "code": code, "func_name": func_name,
            "tests": [{"input": t.input, "output": t.output} for t in tests],
        }), encoding="utf-8")
        first = True
        while first or len(results) < len(tests):
            first = False
            index = len(results)
            child = _Child(_command(work, index, per_test_timeout_s, memory_mb))
            startup_error = None
            try:
                try:
                    ready = child.read(_STARTUP_TIMEOUT)
                    if ready.get("kind") != "ready":
                        raise _ChildDied("Missing sandbox ready message")
                except (_Deadline, _ChildDied) as exc:
                    startup_error = str(exc) or "Sandbox startup timed out"
                    continue
                try:
                    loaded = child.read(per_test_timeout_s)
                    if loaded.get("kind") != "load":
                        raise _ChildDied("Missing sandbox load result")
                    status = loaded.get("status")
                    if status in ("syntax_error", "load_error", "no_entrypoint"):
                        detail = str(loaded.get("detail", ""))[:500]
                        results.extend(TestResult(i, "error", detail) for i in range(index, len(tests)))
                        return _result(status, results)
                    if status != "ok":
                        raise _ChildDied("Invalid sandbox load status")
                    while len(results) < len(tests):
                        index = len(results)
                        message = child.read(per_test_timeout_s)
                        if (
                            message.get("kind") != "test"
                            or message.get("index") != index
                            or message.get("status") not in ("pass", "fail", "error")
                        ):
                            raise _ChildDied("Invalid sandbox test result")
                        results.append(TestResult(index, message["status"], str(message.get("detail", ""))[:500]))
                    return _result("ok", results)
                except _Deadline:
                    if not tests:
                        return _result("load_error", [])
                    results.append(TestResult(index, "timeout", f"Exceeded {per_test_timeout_s:g}s wall-clock deadline"))
                except _ChildDied as exc:
                    if not tests:
                        return _result("load_error", [])
                    exit_code = child.process.poll()
                    detail = f"{exc}; exit code {exit_code}"
                    if exit_code is not None and exit_code < 0:
                        detail += f" ({signal.Signals(-exit_code).name})"
                    results.append(TestResult(index, "error", detail[:500]))
            finally:
                stderr = child.stop()
                if startup_error is not None:
                    raise RuntimeError(f"Sandbox unavailable: {startup_error}; {stderr}".strip("; "))
    return _result("ok", results)


def run_many(
    jobs: Sequence[tuple[str, Sequence[TestCase], str]],
    *,
    workers: int = 8,
    **kw,
) -> list[RunResult]:
    """Run independent sandbox jobs concurrently, preserving input order."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="exp02-sandbox") as executor:
        return list(executor.map(lambda job: run(*job, **kw), jobs))
