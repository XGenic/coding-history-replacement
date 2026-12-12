"""Sample laptop temperatures and gate new GPU work with hysteresis.

The EC sometimes reports 128 C sentinels. Missing, non-finite, <= 0 C and
>= 127 C readings remain visible in the append-only log, but never affect
pause/resume decisions or the valid-temperature maxima in ``stats()``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

THERMAL_ROOT = Path("/sys/class/thermal")
SENSORS = ("cpu_pkg_c", "acpitz_c", "gpu_c")


def _valid(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and 0 < value < 127


def _zone_temp(kind: str) -> float | None:
    readings = []
    for zone in sorted(THERMAL_ROOT.glob("thermal_zone*")):
        try:
            if (zone / "type").read_text().strip() == kind:
                readings.append(float((zone / "temp").read_text().strip()) / 1000)
        except (OSError, ValueError):
            continue
    valid = [value for value in readings if _valid(value)]
    return max(valid) if valid else (readings[0] if readings else None)


def read_temps() -> dict:
    """Read sensors by zone *type*, never by machine-specific zone index."""
    gpu = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        readings = [float(line.strip()) for line in result.stdout.splitlines() if line.strip()]
        valid = [value for value in readings if _valid(value)]
        gpu = max(valid) if valid else (readings[0] if readings else None)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    row = {
        "time": datetime.now(timezone.utc).isoformat(),
        "cpu_pkg_c": _zone_temp("x86_pkg_temp"),
        "acpitz_c": _zone_temp("acpitz"),
        "gpu_c": gpu,
    }
    row["invalid"] = [name for name in SENSORS if not _valid(row[name])]
    return row


class ThermalGuard:
    """Context-managed sampler; callers block on a Condition while paused.

    ``reader`` is injectable for CPU-only tests. A supplied guard must already
    be entered before ``wait_until_cool()`` is used. Closing a paused guard
    wakes waiters with an error, never permission to start more GPU work.
    """

    def __init__(
        self, log_path: Path | None, *, pause_cpu_c: float = 90.0,
        resume_cpu_c: float = 80.0, pause_gpu_c: float = 85.0,
        resume_gpu_c: float = 75.0, interval_s: float = 10.0,
        reader: Callable[[], Mapping[str, Any]] | None = None,
    ):
        if not 0 < resume_cpu_c < pause_cpu_c < 127:
            raise ValueError("CPU thresholds must satisfy 0 < resume < pause < 127")
        if not 0 < resume_gpu_c < pause_gpu_c < 127:
            raise ValueError("GPU thresholds must satisfy 0 < resume < pause < 127")
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("interval_s must be positive and finite")
        self.log_path = Path(log_path) if log_path is not None else None
        self.pause_cpu_c = pause_cpu_c
        self.resume_cpu_c = resume_cpu_c
        self.pause_gpu_c = pause_gpu_c
        self.resume_gpu_c = resume_gpu_c
        self.interval_s = interval_s
        self._reader = reader or read_temps
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._paused = False
        self._pause_started: float | None = None
        self._paused_seconds = 0.0
        self._n_samples = 0
        self._n_pauses = 0
        self._n_invalid = 0
        self._maxima: dict[str, float | None] = {name: None for name in SENSORS}
        self._error: Exception | None = None
        self._log = None

    def __enter__(self) -> ThermalGuard:
        with self._condition:
            if self._running:
                raise RuntimeError("ThermalGuard is already running")
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log = self.log_path.open("a", encoding="utf-8")
            self._stop.clear()
            self._error = None
            self._running = True
        try:
            # Gate the first work unit too, before the background thread starts.
            self._sample()
            self._thread = threading.Thread(target=self._run, name="exp02-thermal", daemon=True)
            self._thread.start()
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        with self._condition:
            self._running = False
            if self._pause_started is not None:
                self._paused_seconds += time.monotonic() - self._pause_started
                self._pause_started = None
            self._paused = False
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._condition:
            if self._log is not None:
                self._log.close()
                self._log = None

    def _run(self) -> None:
        try:
            while not self._stop.wait(self.interval_s):
                self._sample()
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()

    def _sample(self) -> None:
        reading = dict(self._reader())
        invalid = set(reading.get("invalid", ()))
        invalid.update(name for name in SENSORS if not _valid(reading.get(name)))
        row = {"time": reading.get("time", datetime.now(timezone.utc).isoformat())}
        # Non-finite values cannot be represented by standard JSON.
        for name in SENSORS:
            value = reading.get(name)
            row[name] = value if isinstance(value, (int, float)) and math.isfinite(value) else None
        row["invalid"] = [name for name in SENSORS if name in invalid]
        valid = {name: row[name] for name in SENSORS if name not in invalid}
        with self._condition:
            if not self._running:
                return
            self._n_samples += 1
            self._n_invalid += len(row["invalid"])
            for name, value in valid.items():
                previous = self._maxima[name]
                self._maxima[name] = value if previous is None else max(previous, value)
            if not self._paused:
                if any(value >= (self.pause_gpu_c if name == "gpu_c" else self.pause_cpu_c) for name, value in valid.items()):
                    self._paused = True
                    self._n_pauses += 1
                    self._pause_started = time.monotonic()
            elif all(value <= (self.resume_gpu_c if name == "gpu_c" else self.resume_cpu_c) for name, value in valid.items()):
                self._paused = False
                self._paused_seconds += time.monotonic() - self._pause_started
                self._pause_started = None
                self._condition.notify_all()
            row["paused"] = self._paused
            if self._log is not None:
                self._log.write(json.dumps(row, allow_nan=False) + "\n")
                self._log.flush()

    def wait_until_cool(self) -> float:
        """Wait without polling; return elapsed seconds spent paused by this call."""
        with self._condition:
            if not self._running:
                raise RuntimeError("ThermalGuard is not running; enter its context first")
            started = time.monotonic() if self._paused else None
            while self._paused and self._running and self._error is None:
                self._condition.wait()
            if self._error is not None:
                raise RuntimeError("ThermalGuard sampler failed") from self._error
            if not self._running:
                raise RuntimeError("ThermalGuard closed while waiting")
            return 0.0 if started is None else time.monotonic() - started

    def stats(self) -> dict:
        with self._condition:
            elapsed = 0.0 if self._pause_started is None else time.monotonic() - self._pause_started
            return {
                "n_samples": self._n_samples,
                **{f"max_{name}": value for name, value in self._maxima.items()},
                "n_pauses": self._n_pauses,
                "paused_seconds": self._paused_seconds + elapsed,
                "n_invalid": self._n_invalid,
            }
