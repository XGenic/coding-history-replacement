#!/usr/bin/env python3
"""Operational shell tests only: no model, score data, network, or host access.

The disposable launcher copy changes only the fixed host env.sh location and
20-minute clock duration. Fake local tmux/checkpoint commands exercise process
ownership and gates; their plain-text files are NOT scientific/model outcomes.
Run locally with: python -m unittest discover -s phase1-final-code-v1/tests -p test_launch.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import unittest


RUN_ID = "phase1-final-code-v1"
SOURCE = Path(__file__).resolve().parents[1] / "launch.sh"
FILES = ("start.json", "diagnostics.json", "scores.jsonl", "thermal.jsonl", "receipt.json")


def executable(path, text):
    path.write_text(text, encoding="utf-8")
    path.chmod(0o700)


def alive(pid):
    try:
        # A killed orphan zombie cannot execute or keep a GPU active.
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except FileNotFoundError:
        return False


class Fixture:
    def __init__(self, owner, seconds=10):
        self.tmp = tempfile.TemporaryDirectory(prefix="launcher fixture '")
        owner.addCleanup(self.close)
        self.base = Path(self.tmp.name)
        self.exp = self.base / "attached experiment"
        self.ops = self.base / "attached ops"
        self.stage = self.exp / RUN_ID
        self.bin = self.base / "fake commands"
        for path in (self.stage, self.ops, self.bin, self.exp / ".venv/bin"):
            path.mkdir(parents=True, exist_ok=True)
        self.script = self.stage / "launch.sh"
        self.env_file = self.base / "host env.sh"
        self.env_file.write_text(
            f"export EXP={shlex.quote(str(self.exp))}\n"
            f"export OPS={shlex.quote(str(self.ops))}\n"
            f"printf sourced > {shlex.quote(str(self.base / 'env-sourced'))}\n",
            encoding="utf-8",
        )
        source = SOURCE.read_text(encoding="utf-8")
        source = source.replace("source /mnt/ikea-work/ops/env.sh", f"source {shlex.quote(str(self.env_file))}")
        source = source.replace("SECONDS = 20 * 60", f"SECONDS = {seconds!r}")
        executable(self.script, source)
        # This sealed inert file is never interpreted. The venv wrapper dispatches
        # checkpoint invocations to the isolated shell command below instead.
        (self.stage / "checkpoint.py").write_text("# inert operational fixture\n", encoding="utf-8")
        executable(
            self.exp / ".venv/bin/python",
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f'if [[ "${{1:-}}" == - ]]; then exec {shlex.quote(sys.executable)} "$@"; fi\n'
            'exec "$TEST_COMMAND" "$@"\n',
        )
        executable(self.bin / "checkpoint-command", r'''#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == "$TEST_EXP/phase1-final-code-v1/checkpoint.py" ]]
[[ "$3" == --expect-stage-sha256 && "$4" == "$TEST_DIGEST" ]]
action="$2"
printf '%s\n' "$action" >> "$TEST_OPS/checkpoint-calls"
printf '%s\n' "$$" >> "$TEST_OPS/command-pids"
case "$action" in --check|--run|--verify-complete) ;; *) exit 93 ;; esac
if [[ "${FAIL_ACTION:-}" == "$action" ]]; then exit 7; fi
case "$action" in
  --check) sleep "${DELAY_CHECK:-0}" ;;
  --run) sleep "${DELAY_RUN:-0}" ;;
  --verify-complete) sleep "${DELAY_VERIFY:-0}" ;;
esac
if [[ "${BLOCK_ACTION:-}" == "$action" ]]; then
  sleep 60 &
  child=$!
  printf '%s\n' "$child" > "$TEST_OPS/blocked-child.pid"
  if [[ "${RELEASE_ON_FILE:-0}" == 1 ]]; then
    until [[ -e "$TEST_OPS/release" ]]; do sleep 0.02; done
    kill "$child"
    wait "$child" || true
  else
    wait "$child"
  fi
fi
if [[ "${LEAVE_CHILD_ACTION:-}" == "$action" ]]; then
  sleep 60 &
  printf '%s\n' "$!" > "$TEST_OPS/leftover-child.pid"
fi
if [[ "$action" == --run ]]; then
  root="$TEST_EXP/runs/phase1-final-code-v1"
  mkdir -p "$root"
  for name in start.json diagnostics.json scores.jsonl thermal.jsonl receipt.json; do
    printf 'OPERATIONAL TEST FILE; NOT MODEL OUTPUT\n' > "$root/$name"
  done
  printf 'MUST NOT EXPORT\n' > "$root/not-allowlisted.txt"
  if [[ "${SYMLINK_EXPORT:-0}" == 1 ]]; then
    rm "$root/receipt.json"
    ln -s "$TEST_OPS/command-pids" "$root/receipt.json"
  fi
fi
if [[ "${BAD_JSON_ACTION:-}" == "$action" ]]; then
  printf '[]\n'
elif [[ "$action" == --verify-complete ]]; then
  if [[ "${BAD_VERIFIER_STATUS:-0}" == 1 ]]; then
    printf '{"status":"failed","paid_continuation":false}\n'
  else
    printf '{"status":"complete","paid_continuation":false}\n'
  fi
else
  printf '{"operational_shell_fixture":true}\n'
fi
''')
        executable(self.bin / "tmux", r'''#!/usr/bin/env bash
set -euo pipefail
printf 'dispatch\n' >> "$TEST_OPS/tmux-calls"
[[ "${TMUX_MODE:-}" != fail ]] || exit 9
[[ "${TMUX_MODE:-}" != hang ]] || sleep 60
shift 4
if [[ "${TAMPER_AFTER_DISPATCH:-0}" == 1 ]]; then
  printf '# changed after dispatch\n' >> "$TEST_EXP/phase1-final-code-v1/checkpoint.py"
fi
# Real tmux creates an independent session. Reproduce only that process boundary.
setsid bash -c 'printf "%s\n" "$$" > "$TEST_OPS/supervisor.pid"; exec "$@"' bash "$@" \
  </dev/null >"$TEST_OPS/tmux-child.log" 2>&1 &
until [[ -s "$TEST_OPS/supervisor.pid" ]]; do sleep 0.005; done
[[ "${TMUX_MODE:-}" != uncertain ]] || exit 9
''')
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        TEST_COMMAND=str(self.bin / "checkpoint-command"),
                        TEST_EXP=str(self.exp), TEST_OPS=str(self.ops),
                        EXP="must-not-be-used", OPS="must-not-be-used")
        self.seal()

    def seal(self):
        freeze = {"schema": "operational-shell-fixture-only", "members_sha256": {
            name: hashlib.sha256((self.stage / name).read_bytes()).hexdigest()
            for name in ("launch.sh", "checkpoint.py")}}
        payload = (json.dumps(freeze, sort_keys=True) + "\n").encode()
        (self.stage / "freeze.json").write_bytes(payload)
        self.digest = hashlib.sha256(payload).hexdigest()
        self.env["TEST_DIGEST"] = self.digest

    def invoke(self, action, digest=None, **env):
        args = ["bash", str(self.script), action]
        if action not in ("--help", "-h"):
            args.append(self.digest if digest is None else digest)
        return subprocess.run(args, cwd=self.exp, env=dict(self.env, **env),
                              capture_output=True, text=True, timeout=5)

    @property
    def operation(self):
        return self.ops / RUN_ID

    def calls(self):
        path = self.ops / "checkpoint-calls"
        return path.read_text().splitlines() if path.exists() else []

    def wait_file(self, path, seconds=4):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if path.exists():
                return path
            time.sleep(0.02)
        raise AssertionError(f"Missing test artifact {path.name}")

    def status(self):
        path = self.wait_file(self.operation / "status.json")
        # The writer closes after fsync; tolerate observing creation before bytes.
        deadline = time.monotonic() + 1
        while True:
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

    def close(self):
        for name in ("supervisor.pid", "command-pids"):
            path = self.ops / name
            if path.exists():
                for text in path.read_text().splitlines():
                    try:
                        os.killpg(int(text), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        self.tmp.cleanup()


@unittest.skipUnless(sys.platform.startswith("linux"), "Host process-group launcher is Linux-only")
class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.f = Fixture(self)

    def test_help_has_no_effects_or_host_env_dependency(self):
        self.f.env_file.unlink()
        before = sorted(str(path.relative_to(self.f.base)) for path in self.f.base.rglob("*"))
        result = self.f.invoke("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("release", result.stdout)
        self.assertEqual(before, sorted(str(path.relative_to(self.f.base)) for path in self.f.base.rglob("*")))
        self.assertEqual(self.f.calls(), [])
        self.assertFalse(self.f.operation.exists())

    def test_invalid_digest_never_sources_env_or_dispatches(self):
        for digest in ("not-a-digest", "A" * 64, "0" * 63):
            with self.subTest(digest=digest):
                self.assertNotEqual(self.f.invoke("--launch", digest).returncode, 0)
        self.assertFalse((self.f.base / "env-sourced").exists())
        self.assertFalse(self.f.operation.exists())
        self.assertEqual(self.f.calls(), [])

    def test_check_is_portable_read_only_and_has_no_ops_dependency(self):
        self.f.env_file.unlink()
        before = sorted(path.name for path in self.f.ops.iterdir())
        result = self.f.invoke("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsInstance(json.loads(result.stdout), dict)
        self.assertEqual(self.f.calls(), ["--check"])
        # Only the fake command's observation logs exist; launcher creates no OPS.
        self.assertEqual(before, [])
        self.assertEqual(sorted(path.name for path in self.f.ops.iterdir()),
                         ["checkpoint-calls", "command-pids"])
        self.assertFalse(self.f.operation.exists())
        self.assertFalse((self.f.exp / "runs").exists())

    def test_freeze_or_executable_mismatch_prevents_checkpoint_execution(self):
        self.assertNotEqual(self.f.invoke("--check", "0" * 64).returncode, 0)
        with (self.f.stage / "checkpoint.py").open("a") as stream:
            stream.write("# tampered\n")
        self.assertNotEqual(self.f.invoke("--launch").returncode, 0)
        self.assertEqual(self.f.calls(), [])
        self.assertFalse(self.f.operation.exists())

    def test_launcher_itself_is_authenticated_before_check(self):
        with self.f.script.open("a") as stream:
            stream.write("# changed script\n")
        self.assertNotEqual(self.f.invoke("--check").returncode, 0)
        self.assertEqual(self.f.calls(), [])

    def test_existing_output_refuses_new_reservation(self):
        (self.f.exp / "runs" / RUN_ID).mkdir(parents=True)
        result = self.f.invoke("--launch")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.f.operation.exists())
        self.assertFalse((self.f.ops / "tmux-calls").exists())

    def test_dispatch_failure_leaves_permanent_no_retry_reservation(self):
        self.assertNotEqual(self.f.invoke("--launch", TMUX_MODE="fail").returncode, 0)
        self.assertTrue((self.f.operation / "dispatch-error.json").exists())
        self.assertNotEqual(self.f.invoke("--launch").returncode, 0)
        self.assertEqual((self.f.ops / "tmux-calls").read_text().splitlines(), ["dispatch"])
        self.assertEqual(self.f.calls(), [])

    def test_uncertain_dispatch_does_not_cancel_or_resubmit_started_job(self):
        result = self.f.invoke("--launch", TMUX_MODE="uncertain")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.f.status()["status"], "verified")
        self.assertNotEqual(self.f.invoke("--launch").returncode, 0)
        self.assertEqual(self.f.calls(), ["--check", "--run", "--verify-complete"])

    def test_fresh_authentication_after_dispatch_blocks_changed_checkpoint(self):
        result = self.f.invoke("--launch", TAMPER_AFTER_DISPATCH="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        status = self.f.status()
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["stage"], "preflight")
        self.assertEqual(self.f.calls(), [])
        self.assertFalse((self.f.operation / "export-allowlist.json").exists())

    def test_detached_job_survives_launcher_exit_and_exports_only_five_files(self):
        result = self.f.invoke("--launch", BLOCK_ACTION="--run", RELEASE_ON_FILE="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "detached")
        self.f.wait_file(self.f.ops / "blocked-child.pid")
        self.assertFalse((self.f.operation / "status.json").exists())
        (self.f.ops / "release").touch()
        self.assertEqual(self.f.status()["status"], "verified")
        allowlist = json.loads((self.f.operation / "export-allowlist.json").read_text())
        self.assertEqual([row["path"] for row in allowlist["files"]],
                         [f"runs/{RUN_ID}/{name}" for name in FILES])
        for row in allowlist["files"]:
            self.assertEqual(row["sha256"], hashlib.sha256((self.f.exp / row["path"]).read_bytes()).hexdigest())
        self.assertNotEqual(self.f.invoke("--launch").returncode, 0)
        self.assertEqual(self.f.calls(), ["--check", "--run", "--verify-complete"])

    def test_failed_preflight_prevents_run_and_export(self):
        self.assertEqual(self.f.invoke("--launch", FAIL_ACTION="--check").returncode, 0)
        self.assertEqual(self.f.status()["status"], "failed")
        self.assertEqual(self.f.calls(), ["--check"])
        self.assertFalse((self.f.operation / "export-allowlist.json").exists())

    def test_failed_run_prevents_verifier_and_export(self):
        self.assertEqual(self.f.invoke("--launch", FAIL_ACTION="--run").returncode, 0)
        self.assertEqual(self.f.status()["status"], "failed")
        self.assertEqual(self.f.calls(), ["--check", "--run"])
        self.assertFalse((self.f.operation / "export-allowlist.json").exists())

    def test_failed_verification_prevents_export(self):
        self.assertEqual(self.f.invoke("--launch", FAIL_ACTION="--verify-complete").returncode, 0)
        self.assertEqual(self.f.status()["status"], "failed")
        self.assertFalse((self.f.operation / "export-allowlist.json").exists())

    def test_wrong_verifier_status_prevents_export_even_with_zero_exit(self):
        self.assertEqual(self.f.invoke("--launch", BAD_VERIFIER_STATUS="1").returncode, 0)
        self.assertEqual(self.f.status()["status"], "failed")
        self.assertFalse((self.f.operation / "export-allowlist.json").exists())

    def test_non_object_command_output_fails_closed(self):
        self.assertEqual(self.f.invoke("--launch", BAD_JSON_ACTION="--run").returncode, 0)
        self.assertEqual(self.f.status()["status"], "failed")
        self.assertEqual(self.f.calls(), ["--check", "--run"])
        self.assertFalse((self.f.operation / "export-allowlist.json").exists())

    def test_symlinked_export_fails_closed(self):
        self.assertEqual(self.f.invoke("--launch", SYMLINK_EXPORT="1").returncode, 0)
        self.assertEqual(self.f.status()["status"], "failed")
        self.assertFalse((self.f.operation / "export-allowlist.json").exists())

    def test_one_whole_deadline_spans_check_run_and_verifier(self):
        f = Fixture(self, seconds=1.1)
        result = f.invoke("--launch", DELAY_CHECK="0.35", DELAY_RUN="0.35", DELAY_VERIFY="0.7")
        self.assertEqual(result.returncode, 0, result.stderr)
        status = f.status()
        self.assertEqual(status["exit_code"], 124)
        self.assertEqual(status["stage"], "verify-complete")
        self.assertEqual(f.calls(), ["--check", "--run", "--verify-complete"])
        self.assertFalse((f.operation / "export-allowlist.json").exists())
        self.assertNotEqual(f.invoke("--launch").returncode, 0)

    def test_concurrent_launchers_make_one_atomic_claim(self):
        command = ["bash", str(self.f.script), "--launch", self.f.digest]
        processes = [subprocess.Popen(command, cwd=self.f.exp, env=self.f.env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for _ in range(2)]
        try:
            outputs = [process.communicate(timeout=5) for process in processes]
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=1)
        self.assertEqual(sum(process.returncode == 0 for process in processes), 1, outputs)
        self.assertEqual(self.f.status()["status"], "verified")
        self.assertEqual((self.f.ops / "tmux-calls").read_text().splitlines(), ["dispatch"])
        self.assertEqual(self.f.calls(), ["--check", "--run", "--verify-complete"])

    def test_empty_abandoned_reservation_is_never_reused(self):
        self.f.operation.mkdir()
        self.assertNotEqual(self.f.invoke("--launch").returncode, 0)
        self.assertEqual(list(self.f.operation.iterdir()), [])
        self.assertFalse((self.f.ops / "tmux-calls").exists())

    def test_successful_command_does_not_leave_owned_background_child(self):
        result = self.f.invoke("--launch", LEAVE_CHILD_ACTION="--run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.f.status()["status"], "verified")
        child = int((self.f.ops / "leftover-child.pid").read_text())
        deadline = time.monotonic() + 1
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(alive(child))

    def test_deadline_kills_owned_descendants_but_not_unrelated_process(self):
        f = Fixture(self, seconds=0.8)
        unrelated = subprocess.Popen(["sleep", "60"], start_new_session=True)
        def cleanup_unrelated():
            if unrelated.poll() is None:
                unrelated.kill()
            unrelated.wait(timeout=1)
        self.addCleanup(cleanup_unrelated)
        result = f.invoke("--launch", BLOCK_ACTION="--run")
        self.assertEqual(result.returncode, 0, result.stderr)
        child = int(f.wait_file(f.ops / "blocked-child.pid").read_text())
        self.assertEqual(f.status()["exit_code"], 124)
        deadline = time.monotonic() + 1
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(alive(child))
        self.assertIsNone(unrelated.poll())
        self.assertFalse((f.operation / "export-allowlist.json").exists())
        unrelated.kill()
        unrelated.wait(timeout=1)

    def test_term_signal_cleans_owned_group_and_records_failure(self):
        result = self.f.invoke("--launch", BLOCK_ACTION="--run")
        self.assertEqual(result.returncode, 0, result.stderr)
        child = int(self.f.wait_file(self.f.ops / "blocked-child.pid").read_text())
        supervisor = int((self.f.ops / "supervisor.pid").read_text())
        os.kill(supervisor, signal.SIGTERM)
        self.assertEqual(self.f.status()["exit_code"], 143)
        deadline = time.monotonic() + 1
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(alive(child))
        self.assertFalse((self.f.operation / "export-allowlist.json").exists())

    def test_tmux_dispatch_timeout_is_permanent_and_has_no_checkpoint(self):
        f = Fixture(self, seconds=0.4)
        result = f.invoke("--launch", TMUX_MODE="hang")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((f.operation / "dispatch-error.json").exists())
        self.assertNotEqual(f.invoke("--launch").returncode, 0)
        self.assertEqual(f.calls(), [])


if __name__ == "__main__":
    unittest.main()
