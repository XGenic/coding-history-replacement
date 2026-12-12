#!/usr/bin/env bash
# Offline by default. No provisioning, provider action, retry, B, or grading.
set -Eeuo pipefail
case "${1:---help}" in
  -h|--help)
    [[ $# -le 1 ]] || exit 2
    cat <<'HELP'
From the original provisioned EXP, after independently authenticating this launcher:
  bash replication-final-code-v1/launch.sh --check RELEASE_SHA256 DATASET_SHA256
  bash replication-final-code-v1/launch.sh --launch RELEASE_SHA256 DATASET_SHA256
--check is local/offline/read-only: no GPU, model, tokenizer, or server execution.
--launch requires fresh separate spending authorization and the registered mount.
It claims one permanent OPS reservation and dispatches a private detached tmux job.
ONE 2700-second deadline covers preflight, server, X build, and verification;
owned server/client descendants are terminated on every exit (cleanup at most 5s).
No retry/resume. Only successful completion publishes the five-file export list.
Tmux survives laptop disconnect, not host loss. This never stops provider billing.
HELP
    exit 0 ;;
  --check|--launch) [[ $# -eq 3 ]] || { echo 'Expected action RELEASE_SHA256 DATASET_SHA256' >&2; exit 2; } ;;
  --_supervise) [[ $# -eq 4 && $4 =~ ^[0-9a-f]{32}$ ]] || exit 2 ;;
  *) echo 'Use --help, --check RELEASE DATASET, or --launch RELEASE DATASET' >&2; exit 2 ;;
esac
[[ $2 =~ ^[0-9a-f]{64}$ && $3 =~ ^[0-9a-f]{64}$ ]] || { echo 'Independent lowercase SHA-256 pins required' >&2; exit 2; }
STAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
LOCAL_EXP="$(cd -- "$STAGE/.." && pwd -P)"
if [[ $1 == --check ]]; then
  EXP="$LOCAL_EXP"
else
  : "${EXP02_VOLUME_UUID:?Operator-supplied registered volume UUID required}"
  [[ $EXP02_VOLUME_UUID =~ ^[0-9a-f]{8}-([0-9a-f]{4}-){3}[0-9a-f]{12}$ ]] || { echo 'Invalid configured volume UUID' >&2; exit 2; }
  read -r MOUNT_TARGET MOUNT_ID MOUNT_EXTRA <<< "$(findmnt -n -o TARGET,UUID -T /mnt/ikea-work)"
  [[ $MOUNT_TARGET == /mnt/ikea-work && $MOUNT_ID == "$EXP02_VOLUME_UUID" && -z $MOUNT_EXTRA ]] || {
    echo 'Registered persistent mount missing or wrong; stop' >&2; exit 2;
  }
  [[ -d /mnt/ikea-work/ops && ! -L /mnt/ikea-work/ops ]] || exit 2
  [[ -f /mnt/ikea-work/ops/env.sh && ! -L /mnt/ikea-work/ops/env.sh ]] || exit 2
  unset EXP OPS
  source /mnt/ikea-work/ops/env.sh
  : "${EXP:?Configured original EXP required}" "${OPS:?Configured OPS required}"
  [[ "$(cd -- "$EXP" && pwd -P)" == "$LOCAL_EXP" ]] || { echo 'Use the original provisioned EXP, not an isolated deployment' >&2; exit 2; }
fi
PYTHON="$EXP/.venv/bin/python"
[[ -x "$PYTHON" ]] || { echo 'Existing EXP/.venv/bin/python required' >&2; exit 2; }
export EXP PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export USE_TORCH=0 USE_TF=0 USE_FLAX=0 EXP02_VRAM_GB=80
unset PYTHONPATH PYTHONHOME
ACTUAL="$(sha256sum -- "$STAGE/freeze.json")"
[[ ${ACTUAL%% *} == "$2" ]] || { echo 'Independent release freeze SHA-256 mismatch' >&2; exit 2; }
# Stdlib bootstrap authenticates executable bytes before importing the release tool.
"$PYTHON" -I -B - "$STAGE" <<'BOOTSTRAP'
import hashlib, json, pathlib, re, sys
stage = pathlib.Path(sys.argv[1])
def pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('Duplicate freeze JSON key')
        result[key] = value
    return result
freeze = json.loads((stage / 'freeze.json').read_bytes(), object_pairs_hook=pairs)
for name in ('launch.sh', 'release.py'):
    expected = freeze['files']['replication-final-code-v1/' + name]['sha256']
    path = stage / name
    if (not re.fullmatch('[0-9a-f]{64}', expected) or path.is_symlink()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
        raise SystemExit('Authenticated launcher/release byte mismatch')
BOOTSTRAP
exec "$PYTHON" -I -B - "$STAGE/launch.sh" "$@" <<'PYTHON'
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

from contextlib import contextmanager


RUN_ID = 'replication-final-code-v1'
WHOLE_JOB_SECONDS = 2700
MOUNT = Path('/mnt/ikea-work')
MOUNT_UUID = os.environ.get('EXP02_VOLUME_UUID', '')
OUTPUT_FILES = ('attempt.json', 'server_props-qwen.json', 'generation_identity-qwen.json',
                'transcripts.jsonl', 'receipt.json')
BILLING = 'No provider lifecycle or billing control; explicitly stop/release separately'


def environment():
    result = dict(os.environ)
    for name in ('PYTHONPATH', 'PYTHONHOME', 'TMUX', 'TMUX_PANE'):
        result.pop(name, None)
    result.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                  USE_TORCH='0', USE_TF='0', USE_FLAX='0', EXP02_VRAM_GB='80')
    return result


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()


def source_module(name, path, expected):
    """Compile authenticated source, never an unchecked pre-existing .pyc."""
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f'Authenticated module source changed before import: {path}')
    if name in sys.modules:
        raise ValueError(f'Unexpected cached module: {name}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), 'exec', dont_inherit=True), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def write_json(path, value, *, replace=False):
    raw = release.json_bytes(value)
    if not replace:
        release.create(path, raw)
        return
    # Only a status control may be atomically replaced; scientific artifacts never are.
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    release.create(temp, raw)
    os.replace(temp, path)
    release.sync(path.parent)


def binding(release_sha, dataset_sha):
    return {'run_id': RUN_ID, 'release_sha256': release_sha, 'dataset_sha256': dataset_sha}


def seal(root, release_sha, dataset_sha):
    return release.verify_installed(root, expected_release=release_sha,
                                    expected_dataset=dataset_sha, runtime=True)


def command(root, action, dataset_sha):
    return [str(root / '.venv/bin/python'), '-I', '-B', str(root / RUN_ID / 'checkpoint_x.py'),
            action, '--root', str(root / 'runs' / RUN_ID), '--expect-sha256', dataset_sha]


def host_paths(root):
    original = release.safe(os.environ['EXP'])
    ops = release.safe(os.environ['OPS'])
    if not original.is_absolute() or original != root or ops != MOUNT / 'ops' or not ops.is_dir():
        raise ValueError('Use configured original EXP and registered /mnt/ikea-work/ops')
    if not original.is_relative_to(MOUNT) or original == ops or original.is_relative_to(ops):
        raise ValueError('Original EXP must be a distinct provisioned directory on the registered volume')
    for path in (MOUNT, original, ops, original / '.venv'):
        output = subprocess.check_output(['findmnt', '-n', '-o', 'TARGET,UUID', '-T', str(path)],
                                         text=True, timeout=5).split()
        if output != [str(MOUNT), MOUNT_UUID]:
            raise ValueError('Wrong/missing registered mounted volume')
    operation = ops / RUN_ID
    private_socket = operation / 'tmux.sock'
    if len(os.fsencode(private_socket)) > 103:
        raise ValueError('Private tmux socket exceeds Unix socket path bound')
    return operation, private_socket


def read_json(path):
    value = release.loads(release.read(path))
    if not isinstance(value, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return value


def alive(process):
    return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None


def stop_group(process):
    if process is None or process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=2)


def descendants():
    # The supervisor is a subreaper. Reparented llama/sandbox children stay owned
    # even if a leader dies or a child creates another session/process group.
    rows = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            raw = path.read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        rest = raw[raw.rfind(')') + 2:].split()
        rows[int(path.parent.name)] = (int(rest[1]), rest[19])  # ppid, starttime
    owned = {os.getpid()}
    while True:
        additions = {pid for pid, (parent, _) in rows.items() if parent in owned}
        if additions <= owned:
            break
        owned |= additions
    return {pid: rows[pid][1] for pid in owned if pid != os.getpid()}


def same_process(pid, started):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        return raw[raw.rfind(')') + 2:].split()[19] == started
    except (FileNotFoundError, ProcessLookupError):
        return False


def cleanup_tree():
    # Keep PID/starttime identities; never kill an unrelated recycled PID.
    owned = descendants()
    for pid, started in owned.items():
        if same_process(pid, started):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                pid = 0
            if not pid:
                break
        more = descendants()
        if not more:
            return
        owned.update(more)
        time.sleep(0.02)
    owned.update(descendants())
    for pid, started in owned.items():
        if same_process(pid, started):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if not pid:
            time.sleep(0.02)
    if descendants():
        raise RuntimeError('Owned descendants remain after bounded TERM/KILL cleanup')


class Interrupted(BaseException):
    def __init__(self, signum):
        self.code = 124 if signum == signal.SIGALRM else 128 + signum
        super().__init__('Whole-job 2700-second deadline reached' if signum == signal.SIGALRM
                         else f'Supervisor interrupted by signal {signum}')


class Supervisor:
    def __init__(self, root, operation, reservation):
        self.root, self.operation, self.reservation = root, operation, reservation
        self.server = None
        self.current = None
        self.spawning = False
        self.pending = None
        self.stage = 'preflight'

    def interrupt(self, signum, frame):
        if self.spawning:
            self.pending = signum
        else:
            raise Interrupted(signum)

    def spawn(self, args, output):
        self.spawning = True
        try:
            process = subprocess.Popen(args, cwd=self.root, env=environment(), stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            self.spawning = False
        # The subreaper's final cleanup owns this process even at the assignment race.
        if self.pending is not None:
            raise Interrupted(self.pending)
        return process

    def run_owned(self, args, filename, *, monitor_server=False):
        with (self.operation / filename).open('xb') as output:
            self.current = self.spawn(args, output)
            while alive(self.current):
                if monitor_server and not alive(self.server):
                    raise RuntimeError('Owned llama-server exited during X/verification')
                time.sleep(0.05)
            # Keep leader PID reserved with WNOWAIT until its entire process group is killed.
            result = os.waitid(os.P_PID, self.current.pid, os.WEXITED | os.WNOWAIT)
            code = result.si_status if result.si_code == os.CLD_EXITED else 128 + result.si_status
            stop_group(self.current)
            self.current = None
        if code:
            raise RuntimeError(f'{filename} exited {code}')

    def checkpoint(self, action, filename, *, monitor_server=False):
        seal(self.root, self.reservation['release_sha256'], self.reservation['dataset_sha256'])
        self.run_owned(command(self.root, action, self.reservation['dataset_sha256']), filename,
                       monitor_server=monitor_server)
        return read_json(self.operation / filename)

    def status(self, state, code=None, error=None):
        write_json(self.operation / 'status.json', dict(self.reservation, status=state,
                   stage=self.stage, exit_code=code, error=error, paid_continuation=False), replace=True)

    def paid_preflight(self):
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                             '--format=csv,noheader'], text=True, timeout=10).strip()
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,uuid',
                                       '--format=csv,noheader,nounits'], text=True, timeout=10).strip().splitlines()
        if len(gpu) != 1:
            raise ValueError('Exactly one idle compatible GPU is required')
        values = [value.strip() for value in gpu[0].split(',')]
        if (len(values) != 6 or values[:3] != ['NVIDIA A100 80GB PCIe', '570.195.03', '81920']
                or int(values[3]) > 64 or int(values[4]) != 0 or not values[5].startswith('GPU-') or processes):
            raise ValueError('Require idle A100 80GB PCIe/81920 MiB/570.195.03, no compute processes')
        for path in Path('/proc').glob('[0-9]*/comm'):
            try:
                if path.read_text().strip() == 'llama-server':
                    raise ValueError('Stale or foreign llama-server exists; never attach/reuse/kill it')
            except (FileNotFoundError, ProcessLookupError):
                pass
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 8080))
        frozen = seal(self.root, self.reservation['release_sha256'], self.reservation['dataset_sha256'])
        # Reuse preparation's authenticated source-only exp02 importer rather than
        # trusting bytecode caches or inventing another package loading convention.
        source_module('_replication_launcher_prepare_v1', self.root / RUN_ID / 'prepare.py',
                      frozen['files'][RUN_ID + '/prepare.py']['sha256'])
        from exp02 import llm_server
        manifest = read_json(self.root / 'models/gguf_manifest.json')['qwen']
        model = release.regular(self.root / 'models/qwen3.5-9b-q8_0.gguf')
        if (model.stat().st_size != manifest['size_bytes'] or release.sha(model) != manifest['sha256']
                or manifest['llama_cpp_commit'] != release.LLAMA_COMMIT):
            raise ValueError('Cached Q8 GGUF identity mismatch; no downloads/fallback')
        binary = release.regular(self.root / 'tools/llama.cpp/build/bin/llama-server')
        self.run_owned([str(binary), '--version'], 'llama-version.txt')
        version = (self.operation / 'llama-version.txt').read_text()
        llm_server.verified_build_commit(next((line for line in version.splitlines() if 'commit ' in line), ''))
        with (self.operation / 'server.log').open('xb') as log:
            self.server = self.spawn(llm_server.server_command('qwen', n_parallel=8, ctx_per_slot=16384,
                                                              port=8080, binary=binary, gguf_path=model), log)
        readiness = min(self.reservation['deadline_monotonic'], time.monotonic() + 180)
        while True:
            if not alive(self.server):
                raise RuntimeError('Owned llama-server exited before readiness')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError):
                pass
            if time.monotonic() >= readiness:
                raise TimeoutError('Owned llama-server did not become ready within 180 seconds')
            time.sleep(0.1)
        metadata = llm_server.remote_server_props('http://127.0.0.1:8080')
        if metadata['n_parallel'] != 8 or metadata['ctx_per_slot'] != 16384:
            raise ValueError('Actual server must provide exactly 8 x 16384 contexts')

    def execute(self):
        code, error = 1, None
        try:
            remaining = self.reservation['deadline_monotonic'] - time.monotonic()
            if remaining <= 0:
                raise Interrupted(signal.SIGALRM)
            signal.setitimer(signal.ITIMER_REAL, remaining)
            self.status('running')
            write_json(self.operation / 'supervisor.json', dict(
                binding(self.reservation['release_sha256'], self.reservation['dataset_sha256']),
                token=self.reservation['token'], boot_id=boot_id(), pid=os.getpid()))
            self.checkpoint('--check', 'check.json')
            # Cooperate with the installed runtime's lock; never wait for another job.
            lock = release.safe(Path('/tmp/exp02-gpu.lock'))
            with lock.open('a') as gpu_lock:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.stage = 'server-preflight'
                self.status('running')
                self.paid_preflight()
                self.stage = 'build'
                self.status('running')
                self.checkpoint('--build', 'build.json', monitor_server=True)
                self.stage = 'verify-complete'
                self.status('running')
                receipt = self.checkpoint('--verify-complete', 'verify.json', monitor_server=True)
                if receipt.get('status') != 'complete' or receipt.get('n_complete') != 59:
                    raise ValueError('X completion did not verify all 59 problems')
                self.stage = 'cleanup'
                cleanup_tree()
                self.server = None
                self.stage = 'export-gate'
                export = export_allowlist(self.root, self.reservation, receipt)
                if time.monotonic() >= self.reservation['deadline_monotonic']:
                    raise Interrupted(signal.SIGALRM)
                signal.setitimer(signal.ITIMER_REAL, 0)
                write_json(self.operation / 'export-allowlist.json', export)
                code = 0
        except Interrupted as exc:
            code, error = exc.code, str(exc)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for signum in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(signum, signal.SIG_IGN)
            try:
                cleanup_tree()
            except Exception as exc:
                code, error = 1, f'Owned-process cleanup failed: {exc}'
            self.status('verified' if code == 0 else 'failed', code, error)
        return code


def export_allowlist(root, reservation, verified):
    run = root / 'runs' / RUN_ID
    receipt = read_json(run / 'receipt.json')
    if (receipt.get('status') != 'complete' or receipt.get('n_complete') != 59
            or receipt.get('binding', {}).get('dataset_sha256') != reservation['dataset_sha256']
            or verified.get('receipt_sha256') != release.sha(run / 'receipt.json')):
        raise ValueError('Completion receipt binding/hash mismatch')
    entries = []
    for name in OUTPUT_FILES:
        actual = release.sha(run / name)
        if name != 'receipt.json' and receipt.get('artifacts_sha256', {}).get(name) != actual:
            raise ValueError(f'Receipt artifact mismatch: {name}')
        entries.append({'path': f'runs/{RUN_ID}/{name}', 'sha256': actual})
    return dict(binding(reservation['release_sha256'], reservation['dataset_sha256']),
                schema=RUN_ID + '-export-v1', status='verified', token=reservation['token'],
                files=entries, paid_continuation=False)


def launch(root, release_sha, dataset_sha):
    seal(root, release_sha, dataset_sha)
    operation, private_socket = host_paths(root)
    if operation.exists() or operation.is_symlink():
        raise FileExistsError('Permanent reservation already exists; no retry/resume')
    run = root / 'runs' / RUN_ID
    if {path.name for path in run.iterdir()} != set(release.PUBLIC_FILES):
        raise ValueError('Paid dispatch requires exactly the three pristine public inputs')
    token = uuid.uuid4().hex
    reservation = dict(binding(release_sha, dataset_sha), token=token, boot_id=boot_id(),
                       deadline_monotonic=time.monotonic() + WHOLE_JOB_SECONDS,
                       whole_job_seconds=WHOLE_JOB_SECONDS, exp=str(root), ops=str(operation.parent),
                       python=str(root / '.venv/bin/python'), tmux_socket=str(private_socket),
                       tmux_session='replication-x-' + token[:12], billing_control=BILLING)
    operation.mkdir(mode=0o700)
    release.sync(operation.parent)
    write_json(operation / 'reservation.json', reservation)
    try:
        args = ['bash', str(root / RUN_ID / 'launch.sh'), '--_supervise', release_sha, dataset_sha, token]
        subprocess.run(['tmux', '-S', str(private_socket), '-f', '/dev/null', 'new-session', '-d',
                        '-s', reservation['tmux_session'], shlex.join(args)], check=True,
                       cwd=root, env=environment(), start_new_session=True, timeout=10)
        until = min(reservation['deadline_monotonic'], time.monotonic() + 15)
        while not (operation / 'supervisor.json').exists():
            if time.monotonic() >= until:
                raise TimeoutError('No authenticated supervisor startup handshake')
            time.sleep(0.02)
        handshake = read_json(operation / 'supervisor.json')
        if (any(handshake.get(key) != reservation[key] for key in
                ('run_id', 'release_sha256', 'dataset_sha256', 'token', 'boot_id'))
                or type(handshake.get('pid')) is not int or handshake['pid'] <= 0):
            raise ValueError('Supervisor startup handshake mismatch')
    except Exception as exc:
        write_json(operation / 'dispatch-error.json', dict(reservation, error=f'{type(exc).__name__}: {exc}'))
        # Kill only this reservation's private tmux server: pane loss signals the
        # supervisor, whose failure path kills all owned server/client descendants.
        subprocess.run(['tmux', '-S', str(private_socket), 'kill-server'],
                       cwd=root, env=environment(), timeout=3, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise RuntimeError('Dispatch failed/uncertain; retain reservation and inspect, NEVER resubmit') from exc
    return dict(binding(release_sha, dataset_sha), status='detached', operation=str(operation),
                whole_job_seconds=WHOLE_JOB_SECONDS, tmux_socket=str(private_socket),
                paid_continuation=False, billing_control=BILLING)


def supervise(root, release_sha, dataset_sha, token):
    operation, private_socket = host_paths(root)
    reservation = read_json(operation / 'reservation.json')
    expected = dict(binding(release_sha, dataset_sha), token=token, boot_id=boot_id(), exp=str(root),
                    ops=str(operation.parent), python=str(root / '.venv/bin/python'),
                    whole_job_seconds=WHOLE_JOB_SECONDS, tmux_socket=str(private_socket),
                    tmux_session='replication-x-' + token[:12])
    if any(reservation.get(key) != value for key, value in expected.items()):
        raise ValueError('Internal reservation does not match release/boot/paths/token')
    deadline = reservation.get('deadline_monotonic')
    if (type(deadline) not in (int, float) or not math.isfinite(deadline)
            or not 0 < deadline <= time.monotonic() + WHOLE_JOB_SECONDS):
        raise ValueError('Invalid original whole-job deadline')
    if operation.stat().st_uid != os.getuid() or stat_mode(operation) != 0o700:
        raise ValueError('Require owner-specific private operation directory')
    (operation / 'job-started').mkdir(mode=0o700)  # exclusive internal one-shot gate
    release.sync(operation)
    worker = Supervisor(root, operation, reservation)
    for signum in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, worker.interrupt)
    with pane_log(operation):
        return worker.execute()


@contextmanager
def pane_log(operation):
    """Hold the real PTY open throughout redirection and supervised cleanup."""
    pane_fd = os.dup(1)
    os.set_inheritable(pane_fd, False)
    try:
        if not os.isatty(pane_fd):
            raise ValueError('Supervisor requires a real tmux pane PTY')
        if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), 'Cannot establish owned-descendant subreaper')
        with (operation / 'run.log').open('x', encoding='utf-8', buffering=1) as log:
            sys.stdout.flush()
            sys.stderr.flush()
            null = os.open(os.devnull, os.O_RDONLY)
            try:
                os.dup2(null, 0)
            finally:
                os.close(null)
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            yield
    finally:
        os.close(pane_fd)


def stat_mode(path):
    return path.stat().st_mode & 0o777


def main():
    global release
    script, action, release_sha, dataset_sha, *token = sys.argv[1:]
    root = Path(script).parent.parent
    freeze_raw = (root / RUN_ID / 'freeze.json').read_bytes()
    if hashlib.sha256(freeze_raw).hexdigest() != release_sha:
        raise ValueError('Independent release freeze changed after bootstrap')
    freeze = json.loads(freeze_raw)
    release = source_module('replication_release', root / RUN_ID / 'release.py',
                            freeze['files'][RUN_ID + '/release.py']['sha256'])
    if action == '--check':
        seal(root, release_sha, dataset_sha)
        subprocess.run(command(root, '--check', dataset_sha), check=True, cwd=root, env=environment())
        return 0
    if action == '--launch':
        result = launch(root, release_sha, dataset_sha)
    else:
        return supervise(root, release_sha, dataset_sha, token[0])
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'launch: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(2)
PYTHON
