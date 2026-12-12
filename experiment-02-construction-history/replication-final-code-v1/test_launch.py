"""Seconds-long real tmux/PTY/process tests, isolated from all production paths.

The fixture imports the launcher's actual pane/process primitives. It has its own
synthetic driver and deadlines; no production mode, mount, gate, or constant is
changed. No study code, model, server binary, GPU, network, or sandbox runs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import marshal
import os
from pathlib import Path
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest

_STAGE = Path(__file__).resolve().parent
_DRIVER = r'''
import importlib.util, json, os, signal, sys, time
from pathlib import Path
root, mode = Path(sys.argv[1]), sys.argv[2]
spec = importlib.util.spec_from_file_location('isolated_launcher_primitives', root / 'primitives.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
operation = root / 'operation'
worker = launcher.Supervisor(root, operation, {})
for signum in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(signum, worker.interrupt)

def pid_code(name):
    return ("import os; from pathlib import Path; "
            "r=Path('/proc/self/stat').read_text(); "
            "Path(" + repr(str(root / name)) + ").write_text(str(os.getpid())+' '+r[r.rfind(')')+2:].split()[19]); ")

child = pid_code('grandchild.pid') + ("import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " if mode == 'timeout' else '') + 'import time; time.sleep(60)'
server = pid_code('server.pid') + "import subprocess,sys,time; "
if mode == 'timeout':
    server += 'import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
server += 'subprocess.Popen([sys.executable,"-I","-B","-c",' + repr(child) + '],start_new_session=True); '
server += 'time.sleep(' + ('0.25' if mode == 'server-loss' else '60') + ')'
client = pid_code('client.pid') + 'import time; time.sleep(' + ('0.65' if mode == 'positive' else '60') + '); print("client-complete",flush=True)'
code, error = 1, None
with launcher.pane_log(operation):
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.8 if mode == 'timeout' else 5)
        with (operation / 'fake-server.log').open('xb') as output:
            worker.server = worker.spawn([sys.executable,'-I','-B','-c',server], output)
        (root / 'ready').write_text('pane redirected; real PTY retained')
        worker.run_owned([sys.executable,'-I','-B','-c',client], 'fake-client.log', monitor_server=True)
        code = 0
    except launcher.Interrupted as exc:
        code, error = exc.code, str(exc)
    except Exception as exc:
        error = str(exc)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for signum in (signal.SIGALRM,signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
            signal.signal(signum,signal.SIG_IGN)
        launcher.cleanup_tree()
        (root / 'result.json').write_text(json.dumps({'code':code,'error':error}))
raise SystemExit(code)
'''


class RealTmuxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform != "linux" or shutil.which("tmux") is None:
            raise RuntimeError("Required real Linux/tmux release gate unavailable; do not claim this test passed")

    def setUp(self):
        # Short /tmp paths avoid Unix socket length limits; never use EXP or OPS.
        self.temp = tempfile.TemporaryDirectory(prefix="rx-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "operation").mkdir(mode=0o700)
        source = (_STAGE / "launch.sh").read_text()
        primitives = source.split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON\n", 1)[0]
        (self.root / "primitives.py").write_text(primitives)
        (self.root / "driver.py").write_text(_DRIVER)
        self.socket = self.root / "t.sock"
        self.env = dict(os.environ)
        for name in ("TMUX", "TMUX_PANE", "PYTHONPATH", "PYTHONHOME"):
            self.env.pop(name, None)
        self.addCleanup(self.stop_tmux)

    def stop_tmux(self):
        subprocess.run(["tmux", "-S", str(self.socket), "kill-server"], env=self.env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3, check=False)

    def wait_file(self, name, timeout=9):
        path = self.root / name
        deadline = time.monotonic() + timeout
        while not path.exists():
            if time.monotonic() >= deadline:
                log = self.root / "operation/run.log"
                detail = log.read_text() if log.exists() else "no pane log"
                self.fail(f"No {name} from real tmux fixture: {detail}")
            time.sleep(0.01)
        return path

    def dispatch(self, mode, *, disconnect=False):
        args = [sys.executable, "-I", "-B", str(self.root / "driver.py"), str(self.root), mode]
        tmux = ["tmux", "-S", str(self.socket), "-f", "/dev/null", "new-session", "-d",
                "-s", "isolated-replication-fixture", shlex.join(args)]
        if not disconnect:
            subprocess.run(tmux, env=self.env, check=True, timeout=3)
            return
        # A separate session models the submitting connection. After detach,
        # SIGHUP its complete process group; the real tmux pane must survive.
        submitter = subprocess.Popen([sys.executable, "-I", "-B", "-c",
                                      "import subprocess,sys,time; subprocess.run(sys.argv[1:],check=True); time.sleep(30)",
                                      *tmux], env=self.env, start_new_session=True)
        try:
            self.wait_file("ready")
            os.killpg(submitter.pid, signal.SIGHUP)
            self.assertEqual(submitter.wait(timeout=3), -signal.SIGHUP)
        finally:
            if submitter.poll() is None:
                os.killpg(submitter.pid, signal.SIGKILL)
                submitter.wait(timeout=3)

    def assert_owned_processes_gone(self):
        for name in ("server.pid", "grandchild.pid", "client.pid"):
            pid, started = self.wait_file(name).read_text().split()
            path = Path(f"/proc/{pid}/stat")
            if path.exists():
                raw = path.read_text()
                self.assertNotEqual(raw[raw.rfind(")") + 2:].split()[19], started,
                                    f"Owned {name} survived cleanup")

    def test_positive_detach_survives_submitter_disconnect(self):
        self.dispatch("positive", disconnect=True)
        result = json.loads(self.wait_file("result.json").read_text())
        self.assertEqual(result, {"code": 0, "error": None})
        self.assertEqual((self.root / "operation/fake-client.log").read_text().strip(), "client-complete")
        self.assert_owned_processes_gone()

    def test_timeout_kills_server_client_and_session_escaped_grandchild(self):
        self.dispatch("timeout")
        result = json.loads(self.wait_file("result.json").read_text())
        self.assertEqual(result["code"], 124)
        self.assertIn("deadline", result["error"])
        self.assert_owned_processes_gone()

    def test_server_loss_stops_client_and_orphaned_child(self):
        self.dispatch("server-loss")
        result = json.loads(self.wait_file("result.json").read_text())
        self.assertNotEqual(result["code"], 0)
        self.assertIn("llama-server exited", result["error"])
        self.assert_owned_processes_gone()

    def test_authenticated_source_import_never_executes_forged_bytecode(self):
        spec = importlib.util.spec_from_file_location("isolated_source_import", self.root / "primitives.py")
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        path = self.root / "consumer.py"
        source = b"VALUE = 'authenticated source'\n"
        path.write_bytes(source)
        forged = compile("VALUE = 'untrusted bytecode'", str(path), "exec")
        cache = Path(importlib.util.cache_from_source(str(path)))
        cache.parent.mkdir(exist_ok=True)
        cache.write_bytes(importlib.util.MAGIC_NUMBER
                          + struct.pack("<III", 0, int(path.stat().st_mtime), len(source))
                          + marshal.dumps(forged))
        name = "_isolated_authenticated_consumer"
        self.addCleanup(sys.modules.pop, name, None)
        module = launcher.source_module(name, path, hashlib.sha256(source).hexdigest())
        self.assertEqual(module.VALUE, "authenticated source")


if __name__ == "__main__":
    unittest.main()
