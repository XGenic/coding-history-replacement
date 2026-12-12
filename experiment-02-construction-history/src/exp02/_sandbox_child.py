"""Trusted child, mounted read-only and invoked only by sandbox.py with -I -S."""

import json
import math
import os
import reprlib
import resource
import sys

# Verbatim import_string from LiveCodeBench's lcb_runner/evaluation/testing_util.py:
# https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/evaluation/testing_util.py
import_string = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"


def main():
    start, timeout, memory, processes, file_size = sys.argv[1:]
    start, timeout, memory = int(start), float(timeout), int(memory)
    # Limits are installed in this already-isolated child before compile/exec
    # of any submitted code. Avoid preexec_fn: run_many starts processes from
    # threads, where Python preexec_fn could deadlock. NPROC must also be set
    # after bwrap's own setup forks, not against the host user's processes.
    resource.setrlimit(resource.RLIMIT_AS, (memory * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_NPROC, (int(processes),) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (int(file_size),) * 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    # Save a separate result fd, then silence even low-level os.write(1, ...),
    # stderr, and sys.__stdout__. Normal solution prints cannot enter protocol.
    result_fd = os.dup(1)
    with open(os.devnull, "wb", buffering=0) as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    encode = json.dumps
    write = os.write
    short = reprlib.Repr()
    short.maxstring = 250
    short.maxother = 250

    def emit(**message):
        data = (encode(message, ensure_ascii=True) + "\n").encode("utf-8")
        while data:
            data = data[write(result_fd, data):]

    def error_detail(exc):
        return f"{type(exc).__name__}: {short.repr(exc)}"[:500]

    emit(kind="ready")
    with open("/work/job.json", encoding="utf-8") as stream:
        job = json.load(stream)
    tests = job["tests"]
    cpu_limit = math.ceil(timeout) * (len(tests) - start + 1) + 2
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
    try:
        compiled = compile(import_string + "\n\n" + job["code"], "<solution>", "exec")
    except SyntaxError as exc:
        emit(kind="load", status="syntax_error", detail=error_detail(exc))
        return
    except Exception as exc:
        emit(kind="load", status="load_error", detail=error_detail(exc))
        return
    namespace = {"__name__": "tmp_sol", "__doc__": ""}
    try:
        exec(compiled, namespace)
    except BaseException as exc:
        emit(kind="load", status="load_error", detail=error_detail(exc))
        return
    solution = namespace.get("Solution")
    func_name = job["func_name"]
    try:
        valid = isinstance(solution, type) and callable(getattr(solution, func_name, None))
    except Exception as exc:
        emit(kind="load", status="no_entrypoint", detail=error_detail(exc))
        return
    if not valid:
        emit(kind="load", status="no_entrypoint", detail=f"Missing Solution.{func_name} method"[:500])
        return
    emit(kind="load", status="ok", detail="")
    for index in range(start, len(tests)):
        test = tests[index]
        try:
            # Deliberately split on '\n', not splitlines()/strip(): preserve LCB
            # semantics for trailing empty lines and malformed JSON arguments.
            args = [json.loads(line) for line in test["input"].split("\n")]
            expected = json.loads(test["output"])
            prediction = getattr(solution(), func_name)(*args)
            if isinstance(prediction, tuple):
                prediction = list(prediction)
            if prediction == expected:
                status, detail = "pass", ""
            else:
                status = "fail"
                detail = f"Expected {short.repr(expected)}; got {short.repr(prediction)}"[:500]
        except Exception as exc:
            status, detail = "error", error_detail(exc)
        # SystemExit, KeyboardInterrupt, os._exit and fatal signals intentionally
        # escape: the supervisor records this test and restarts at index + 1.
        emit(kind="test", index=index, status=status, detail=detail)


if __name__ == "__main__":
    main()
