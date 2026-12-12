"""Real bubblewrap integration tests; no unsafe unsandboxed fallback or mocks."""

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import time

import pytest

from exp02.sandbox import (
    SANDBOX_VERSION,
    RunResult,
    TestCase as Case,
    describe_sandbox,
    run,
    run_many,
)


@pytest.fixture
def lcb_examples():
    """LCB functional fixture: a JSON array and integer on separate lines."""
    rows = [
        {"input": "[1, 2, 3]\n2", "output": "12", "testtype": "functional"},
        {"input": "[-2, 4]\n3", "output": "6", "testtype": "functional"},
        {"input": "[]\n5", "output": "0", "testtype": "functional"},
    ]
    return tuple(Case(row["input"], row["output"]) for row in rows)


def statuses(result):
    return [test.status for test in result.results]


def test_correct_lcb_multiline_json_and_import_preamble(lcb_examples):
    result = run(
        "class Solution:\n"
        "    def weighted(self, nums: List[int], scale: int) -> int:\n"
        "        return sum(nums) * scale\n",
        lcb_examples,
        "weighted",
    )
    assert isinstance(result, RunResult)
    assert result.status == "ok"
    assert result.n_pass == result.n_total == 3
    assert statuses(result) == ["pass", "pass", "pass"]
    assert [test.index for test in result.results] == [0, 1, 2]
    with pytest.raises(FrozenInstanceError):
        result.n_pass = 0


def test_wrong_solution_runs_every_test(lcb_examples):
    result = run(
        "class Solution:\n    def weighted(self, nums, scale):\n        return sum(nums)\n",
        lcb_examples, "weighted",
    )
    assert result.status == "ok"
    assert statuses(result) == ["fail", "fail", "pass"]
    assert result.n_pass == 1
    assert "Expected 12; got 6" in result.results[0].detail


def test_timeout_restarts_and_runs_later_tests():
    result = run(
        "class Solution:\n"
        "    def solve(self, n):\n"
        "        if n == 0:\n"
        "            while True: pass\n"
        "        return n * 2\n",
        [Case("2", "4"), Case("0", "0"), Case("3", "6"), Case("4", "8")],
        "solve", per_test_timeout_s=0.3,
    )
    assert result.status == "ok"
    assert statuses(result) == ["pass", "timeout", "pass", "pass"]


def test_tuple_conversion_and_exact_comparison():
    result = run(
        "class Solution:\n    def solve(self, value):\n        return tuple(value)\n",
        [Case("[1, 2]", "[1, 2]"), Case("[]", "[]"), Case("[1]", "[2]")],
        "solve",
    )
    assert statuses(result) == ["pass", "pass", "fail"]
    # LCB converts the outer tuple only; it does not normalize nested tuples or
    # use approximate comparisons for floating point call-based outputs.
    nested = run(
        "class Solution:\n    def solve(self, value):\n        return ((value,),)\n",
        [Case("1", "[[1]]")], "solve",
    )
    assert statuses(nested) == ["fail"]
    floating = run(
        "class Solution:\n    def solve(self, value):\n        return value + 1e-10\n",
        [Case("1.0", "1.0")], "solve",
    )
    assert statuses(floating) == ["fail"]


def test_stdout_and_stderr_pollution_cannot_corrupt_protocol():
    result = run(
        "import os, sys\n"
        "print('module pollution')\n"
        "os.write(1, b'not json\\n')\n"
        "class Solution:\n"
        "    def solve(self, n):\n"
        "        print('answer is', n)\n"
        "        sys.__stdout__.write('also not json\\n')\n"
        "        os.write(1, b'{fake result}\\n')\n"
        "        os.write(2, b'errors here\\n')\n"
        "        return n\n",
        [Case("1", "1"), Case("2", "2")], "solve",
    )
    assert statuses(result) == ["pass", "pass"]


def test_each_test_gets_fresh_solution():
    result = run(
        "class Solution:\n"
        "    def __init__(self): self.count = 0\n"
        "    def solve(self, value):\n"
        "        self.count += 1\n"
        "        return self.count\n",
        [Case("0", "1")] * 3, "solve",
    )
    assert result.n_pass == 3


@pytest.mark.parametrize("code, status", [
    ("class Solution(:", "syntax_error"),
    ("raise RuntimeError('module failed')", "load_error"),
    ("raise MemoryError('module failed')", "load_error"),
    ("raise SystemExit(2)", "load_error"),
    ("def solve(n): return n", "no_entrypoint"),
    ("class Solution: pass", "no_entrypoint"),
    ("class Solution: solve = 42", "no_entrypoint"),
])
def test_compile_level_outcomes(code, status):
    result = run(code, [Case("1", "1"), Case("2", "2")], "solve")
    assert result.status == status
    assert statuses(result) == ["error", "error"]
    assert result.n_pass == 0
    assert result.n_total == 2
    assert all(len(test.detail) <= 500 for test in result.results)


@pytest.mark.parametrize("action", [
    "__import__('os')._exit(7)",
    "__import__('sys').exit(3)",
    "__import__('os').kill(__import__('os').getpid(), 11)",
])
def test_abnormal_exit_restarts_at_next_test(action):
    result = run(
        "class Solution:\n"
        "    def solve(self, value):\n"
        f"        if value == 0: {action}\n"
        "        return value\n",
        [Case("0", "0"), Case("2", "2")], "solve",
    )
    assert result.status == "ok"
    assert statuses(result) == ["error", "pass"]
    assert "exited" in result.results[0].detail


def test_runtime_exception_and_large_allocation_do_not_stop_run():
    result = run(
        "class Solution:\n"
        "    def solve(self, value):\n"
        "        if value == 0: return bytearray(4 * 1024**3)\n"
        "        if value == 1: raise ValueError('bad input')\n"
        "        return value\n",
        [Case("0", "0"), Case("1", "1"), Case("2", "2")], "solve",
        memory_mb=256,
    )
    assert statuses(result) == ["error", "error", "pass"]
    assert "MemoryError" in result.results[0].detail
    assert "ValueError" in result.results[1].detail


def test_network_is_unreachable():
    result = run(
        "import socket\n"
        "class Solution:\n"
        "    def solve(self, value):\n"
        "        try:\n"
        "            socket.create_connection(('1.1.1.1', 80), timeout=0.2).close()\n"
        "        except OSError:\n"
        "            return True\n"
        "        return False\n",
        [Case("0", "true")], "solve", per_test_timeout_s=1,
    )
    assert statuses(result) == ["pass"]


def test_filesystem_is_readonly_except_private_tmp():
    result = run(
        "class Solution:\n"
        "    def solve(self, value):\n"
        "        with open('/tmp/allowed', 'w') as stream: stream.write('ok')\n"
        "        for path in ['/outside', '/work/outside', '/python/outside']:\n"
        "            try:\n"
        "                with open(path, 'w') as stream: stream.write('bad')\n"
        "            except OSError:\n"
        "                continue\n"
        "            return False\n"
        "        return open('/tmp/allowed').read() == 'ok'\n",
        [Case("0", "true")], "solve",
    )
    assert statuses(result) == ["pass"]


def test_private_host_paths_and_venv_are_absent():
    project = str(Path(__file__).resolve().parents[1])
    ssh = str(Path.home() / ".ssh")
    paths = [project, ssh, project + "/.venv", "/etc/passwd"]
    result = run(
        "import os, sys\n"
        "class Solution:\n"
        "    def solve(self, paths):\n"
        "        return [os.path.exists(path) for path in paths] + [\n"
        "            any('site-packages' in path for path in sys.path),\n"
        "            os.path.exists('/python/lib/python3.13/site-packages/pip')]\n",
        [Case(json.dumps(paths), json.dumps([False] * (len(paths) + 2)))], "solve",
    )
    assert statuses(result) == ["pass"]


def test_fork_bomb_pressure_is_contained_by_process_limit():
    # Bound the attack to 32 children even if the implementation regresses;
    # children remain alive, so reaching EAGAIN proves concurrent process limits.
    result = run(
        "import os, time\n"
        "class Solution:\n"
        "    def solve(self, value):\n"
        "        if value: return 7\n"
        "        children = 0\n"
        "        for _ in range(32):\n"
        "            try: pid = os.fork()\n"
        "            except OSError: return children < 8\n"
        "            if pid == 0:\n"
        "                time.sleep(30)\n"
        "                os._exit(0)\n"
        "            children += 1\n"
        "        return False\n",
        [Case("0", "true"), Case("1", "7")], "solve", per_test_timeout_s=1,
    )
    assert statuses(result) == ["pass", "pass"]


def test_invalid_json_is_per_test_error_and_details_are_bounded():
    result = run(
        "class Solution:\n"
        "    def solve(self, value):\n"
        "        if value == 0: raise ValueError('x' * 10000)\n"
        "        return value\n",
        [Case("1\n", "1"), Case("1", "bad json"), Case("0", "0"), Case("2", "2")],
        "solve",
    )
    assert statuses(result) == ["error", "error", "error", "pass"]
    assert all(len(test.detail) <= 500 for test in result.results)


def test_empty_suites_and_jobs_and_invalid_limits():
    good = "class Solution:\n    def solve(self, value): return value\n"
    empty = run(good, [], "solve")
    assert empty == RunResult("ok", (), 0, 0)
    assert run("syntax error!", [], "solve").status == "syntax_error"
    assert run_many([]) == []
    for timeout in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            run(good, [], "solve", per_test_timeout_s=timeout)
    with pytest.raises(ValueError):
        run(good, [], "solve", memory_mb=0)
    with pytest.raises(ValueError):
        run_many([], workers=0)


def test_sandbox_manifest_description():
    description = describe_sandbox()
    assert description["version"] == SANDBOX_VERSION
    assert description["bwrap_version"].startswith("bubblewrap ")
    assert description["python_version"] == "Python 3.13.13"
    assert description["python_flags"] == ["-I", "-S"]
    assert description["limits"]["rlimit_nproc"] == 8
    assert description["limits"]["rlimit_core_bytes"] == 0
    assert description["shared_libraries"]


def test_speed_and_run_many_order(capsys):
    code = "class Solution:\n    def solve(self, value): return value\n"
    started = time.perf_counter()
    forty = run(code, [Case(str(index), str(index)) for index in range(40)], "solve")
    forty_s = time.perf_counter() - started
    assert forty.n_pass == 40
    jobs = [
        (code, [Case(str(index), str(index if index % 2 == 0 else -index))], "solve")
        for index in range(32)
    ]
    started = time.perf_counter()
    parallel = run_many(jobs, workers=16)
    parallel_s = time.perf_counter() - started
    assert [result.n_pass for result in parallel] == [int(index % 2 == 0) for index in range(32)]
    assert all(result.status == "ok" for result in parallel)
    with capsys.disabled():
        print(f"\nSandbox timing: 40 trivial tests = {forty_s:.3f}s; run_many 32 jobs (16 workers) = {parallel_s:.3f}s")
