import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from exp02 import thermal
from exp02.thermal import ThermalGuard


def reading(cpu=60.0, acpitz=50.0, gpu=50.0):
    return {"time": "2026-10-23T00:00:00+00:00", "cpu_pkg_c": cpu, "acpitz_c": acpitz, "gpu_c": gpu, "invalid": []}


def test_read_temps_discovers_zone_types_and_gpu_command(tmp_path, monkeypatch):
    for index, kind, value in [(2, "acpitz", "128000"), (4, "unrelated", "99000"), (11, "x86_pkg_temp", "72500")]:
        zone = tmp_path / f"thermal_zone{index}"
        zone.mkdir()
        (zone / "type").write_text(kind)
        (zone / "temp").write_text(value)
    monkeypatch.setattr(thermal, "THERMAL_ROOT", tmp_path)
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout="64\n")

    monkeypatch.setattr(thermal.subprocess, "run", run)
    row = thermal.read_temps()
    assert row["cpu_pkg_c"] == 72.5
    assert row["acpitz_c"] == 128.0
    assert row["gpu_c"] == 64.0
    assert row["invalid"] == ["acpitz_c"]
    assert row["time"]
    assert calls == [([
        "nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits",
    ], {"capture_output": True, "text": True, "check": True, "timeout": 5})]


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 5)])
def test_read_temps_missing_sensors_and_gpu_failure(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(thermal, "THERMAL_ROOT", tmp_path)

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(thermal.subprocess, "run", fail)
    row = thermal.read_temps()
    assert [row[name] for name in thermal.SENSORS] == [None, None, None]
    assert row["invalid"] == list(thermal.SENSORS)


@pytest.mark.parametrize("hot", [reading(cpu=90), reading(acpitz=90), reading(gpu=85)])
def test_pause_resume_hysteresis_and_waiter_release(tmp_path, hot):
    current = hot
    path = tmp_path / "thermal.jsonl"
    with ThermalGuard(path, reader=lambda: current, interval_s=3600) as guard:
        started = threading.Event()
        finished = threading.Event()
        waits = []

        def wait():
            started.set()
            waits.append(guard.wait_until_cool())
            finished.set()

        waiter = threading.Thread(target=wait)
        waiter.start()
        assert started.wait(1)
        assert not finished.wait(0.03)
        # Below the pause limits is not enough: all valid sensors must cool.
        current = reading(cpu=81, acpitz=80, gpu=75)
        guard._sample()
        assert not finished.wait(0.03)
        current = reading(cpu=80, acpitz=80, gpu=76)
        guard._sample()
        assert not finished.wait(0.03)
        current = reading(cpu=80, acpitz=80, gpu=75)
        guard._sample()
        assert finished.wait(1)
        waiter.join()
        assert waits[0] >= 0.09
        assert guard.wait_until_cool() == 0.0
        stats = guard.stats()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["paused"] for row in rows] == [True, True, True, False]
    assert stats["n_samples"] == 4 and stats["n_pauses"] == 1
    assert stats["paused_seconds"] >= 0.09 and stats["n_invalid"] == 0


@pytest.mark.parametrize("invalid", [128, 127, 0, -1, None, float("nan")])
def test_invalid_readings_ignored_and_counted(tmp_path, invalid):
    current = reading(cpu=invalid, acpitz=invalid)
    path = tmp_path / "thermal.jsonl"
    with ThermalGuard(path, reader=lambda: current, interval_s=3600) as guard:
        assert guard.wait_until_cool() == 0.0
        current = reading(cpu=91, acpitz=invalid)
        guard._sample()
        # An invalid CPU/EC value cannot keep a genuinely cooled GPU paused.
        current = reading(cpu=invalid, acpitz=invalid, gpu=75)
        guard._sample()
        assert guard.wait_until_cool() == 0.0
        stats = guard.stats()
    assert stats["n_invalid"] == 5
    assert stats["n_pauses"] == 1
    assert stats["max_cpu_pkg_c"] == 91
    assert stats["max_acpitz_c"] is None
    assert stats["max_gpu_c"] == 75
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["invalid"] == ["cpu_pkg_c", "acpitz_c"]
    assert rows[0]["cpu_pkg_c"] == (None if invalid is None or invalid != invalid else invalid)


def test_background_sampler_writes_append_log(tmp_path):
    path = tmp_path / "thermal.jsonl"
    sampled_again = threading.Event()
    calls = 0

    def reader():
        nonlocal calls
        calls += 1
        if calls >= 2:
            sampled_again.set()
        return reading()

    with ThermalGuard(path, reader=reader, interval_s=0.01) as guard:
        assert sampled_again.wait(1)
        # The context exit joins any in-flight log write.
    count = guard.stats()["n_samples"]
    with ThermalGuard(path, reader=reading, interval_s=3600):
        pass
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert count >= 2 and len(rows) == count + 1
    assert all(not row["paused"] for row in rows)


def test_closed_guard_releases_waiter_with_error(monkeypatch):
    guard = ThermalGuard(None, reader=lambda: reading(cpu=95), interval_s=3600)
    with pytest.raises(RuntimeError, match="not running"):
        guard.wait_until_cool()
    guard.__enter__()
    started = threading.Event()
    errors = []
    condition_wait = guard._condition.wait

    def observed_wait(*args, **kwargs):
        started.set()
        return condition_wait(*args, **kwargs)

    monkeypatch.setattr(guard._condition, "wait", observed_wait)

    def wait():
        try:
            guard.wait_until_cool()
        except RuntimeError as error:
            errors.append(str(error))

    waiter = threading.Thread(target=wait)
    waiter.start()
    assert started.wait(1)
    guard.close()
    waiter.join(timeout=1)
    assert not waiter.is_alive()
    assert errors and "closed" in errors[0]


def test_sampler_failure_is_not_silent():
    calls = 0
    failed = threading.Event()

    def reader():
        nonlocal calls
        calls += 1
        if calls > 1:
            failed.set()
            raise OSError("sensor read failed")
        return reading(cpu=95)

    with ThermalGuard(None, reader=reader, interval_s=0.01) as guard:
        assert failed.wait(1)
        with pytest.raises(RuntimeError, match="sampler failed"):
            guard.wait_until_cool()
