#!/usr/bin/env bash
# Public B only; no implicit spend, second source, provider action, or retry.
set -Eeuo pipefail
case "${1:---help}" in
  -h|--help)
    cat <<'HELP'
Public B source jobs (each is separately authorized, create-only, never resumed):
  bash replication-final-code-b-v1/launch.sh --check qwen --expect-stage-sha256 PIN
  bash replication-final-code-b-v1/launch.sh --launch qwen --expect-stage-sha256 PIN --approval /absolute/qwen.json
  # Only AFTER Qwen's certified boundary, with a NEW Ministral approval:
  bash replication-final-code-b-v1/launch.sh --launch ministral --expect-stage-sha256 PIN --approval /absolute/ministral.json

--check is offline/read-only; it does not source host env.sh, inspect output/ops,
probe a port/GPU, or contact tmux. It invokes checkpoint_b.py --check. Use the
existing EXP/.venv/bin/python; B_LAUNCH_CHECK_PYTHON may select a local sandbox
interpreter ONLY for --check and --verify-export (never for a paid operation).
PIN is the independently retained controller SHA256 of stage/plan.json, not a
host-generated replacement. Authenticate this launcher before invoking it.

Approval is a controller-supplied JSON object with EXACTLY these keys:
  schema: "replication-final-code-b-v1-approval-v1"
  run_id: "replication-final-code-b-v1", model: "qwen" or "ministral"
  stage_sha256: PIN, authorized: true
  operator: nonempty name, billing_anchor_authority: nonempty accounting source
  lifecycle_owner: nonempty name of person responsible for separately stopping billing
  billing_anchor_utc: authoritative accounting time, YYYY-MM-DDTHH:MM:SSZ
  accrued_usd: all-in spend already accrued at that anchor (decimal STRING)
  all_in_budget_usd: total cap INCLUDING accrued spend (decimal STRING)
  gpu_usd_per_hour: actual GPU rate >= "1.41" (decimal STRING)
  volume_usd_per_hour: actual positive volume rate (decimal STRING)
  other_usd_per_hour: any remaining recurring charges, or "0" (decimal STRING)
  fixed_remaining_usd: transfers/other fixed charges, or "0" (decimal STRING)
  shutdown_reserve_usd: positive extra billing/cleanup contingency (decimal STRING)
  shutdown_headroom_seconds: integer >= 600
  job_deadline_utc: nonextendable absolute UTC job/export deadline
  controller_verified_predecessor: false for Qwen, true for Ministral
  predecessor_export_manifest_sha256: null for Qwen; controller-verified Qwen manifest SHA256 for Ministral
  provider_stop_deadline_utc: absolute UTC latest operator billing-stop time

The controller operator, not the host, creates each approval. On the SAME power
cycle, retain the original billing anchor or supply a fresh authoritative
accrued-spend total; a new source deadline never forgives earlier/idle charges.
Before writing Ministral approval, independently verify Qwen's copied operation
identity, successful exit/cleanup, exact allowlist/hashes AND complete block.
Do not guess accounting inputs. Approval must cover charges from its supplied
anchor through provider_stop_deadline_utc plus fixed and shutdown reserve, and
leave >= shutdown_headroom_seconds after the job. The earlier of job deadline
and dispatch+4h is enforced, including startup/cleanup/export; at least 60s must
remain. 30s of that deadline is reserved for bounded cleanup/export (cleanup
<=5s); no fresh four hours after tmux startup. No forecast promises 525 starts
will fit. Expiry is an honest incomplete source, permanently non-retryable.

Paid host: registered /mnt/ikea-work volume UUID supplied explicitly in
EXP02_VOLUME_UUID, /mnt/ikea-work/ops/env.sh supplying original EXP and
OPS=/mnt/ikea-work/ops, existing pinned EXP/.venv and cached Q8 models.
Requires one idle A100 80GB PCIe, 81920 MiB, driver 570.195.03; clean loopback
127.0.0.1:8080. Never attach to, reuse, or kill foreign servers/processes.
A permanent per-model reservation and persistent global active marker fail
closed on uncertain dispatch/host loss. Do not delete either to retry. A private
detached tmux pane survives SSH disconnect. Its warden reaps owned descendants
even if the job supervisor exits abruptly; TERM/KILL cleanup includes escaped
process groups. Host/power/warden loss cannot be repaired by resubmission.

At EACH source boundary (also failures/partials), download ONLY
  $OPS/replication-final-code-b-v1/MODEL/export/
into a NEW controller mirror, e.g. with scp -r of that exact export directory;
NEVER copy runs/, ops/, model caches, private datasets, or log trees recursively.
The mirror contains a strict public source/input allowlist, only that source's
five public outputs when present, and launch-control/MODEL exit/cleanup/hashes.
  bash replication-final-code-b-v1/launch.sh --verify-export MODEL --expect-stage-sha256 PIN --export-root /absolute/copied-export
Authenticate/verify the copied public payload (no external dependencies needed):
  python -I -B /mirror/replication-final-code-b-v1/release.py --verify --root /mirror --expect-stage-sha256 PIN
Use the controller's OWN installed experiment interpreter and authenticated
checkpoint (not an asset-free exported experiment root). Qwen verifies ALONE:
  .venv/bin/python -I -B replication-final-code-b-v1/checkpoint_b.py --verify-block qwen --expect-stage-sha256 PIN --output-root /qwen-mirror/runs/replication-final-code-b-v1
A Ministral-only mirror verifies TRANSFER/OPERATION INTEGRITY, not scientific
source order. Do NOT run --verify-block ministral on that standalone mirror.
After separately verifying BOTH transfers, create a NEW joint flat run directory
with EXACTLY the five Qwen files and five Ministral files below, copied explicitly
and create-only from their original mirrors. Never overwrite either mirror:
  source_started-MODEL.json, server_props-MODEL.json, attempts-MODEL.jsonl,
  bpool-MODEL.jsonl, receipt-MODEL.json
For example, this stdlib-only controller command copies those ten files, refusing
every pre-existing destination (substitute actual absolute mirror/joint paths):
  python -I -B - /qwen-mirror /ministral-mirror /new-joint-run <<'COPY'
import pathlib, shutil, sys
destination = pathlib.Path(sys.argv[3])
destination.mkdir(parents=True, exist_ok=False)
for model, mirror in zip(('qwen', 'ministral'), sys.argv[1:3]):
    for stem, suffix in (('source_started','json'),('server_props','json'),
                         ('attempts','jsonl'),('bpool','jsonl'),('receipt','json')):
        name = f'{stem}-{model}.{suffix}'
        source = pathlib.Path(mirror) / 'runs/replication-final-code-b-v1' / name
        with source.open('rb') as src, (destination / name).open('xb') as dst:
            shutil.copyfileobj(src, dst)
COPY
  .venv/bin/python -I -B replication-final-code-b-v1/checkpoint_b.py --verify-block ministral --expect-stage-sha256 PIN --output-root /new-joint-run
  .venv/bin/python -I -B replication-final-code-b-v1/checkpoint_b.py --verify-complete --expect-stage-sha256 PIN --output-root /new-joint-run
A partial export verifies byte integrity/status, NOT scientific completion.
Hash lists are not a replacement for the independent stage pin or checkpoint
verification. No private grading/selection/scoring is run or unlocked here.
NO provider API, GPU shutdown, VM stop, transfer or billing control is performed.
The lifecycle owner MUST separately stop/release billing before its deadline.
HELP
    exit 0 ;;
  --check|--launch|--verify-export|--_supervise) ;;
  *) echo 'Use --help' >&2; exit 2 ;;
esac
STAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
LOCAL_EXP="$(cd -- "$STAGE/.." && pwd -P)"
if [[ $1 == --check || $1 == --verify-export ]]; then
  PYTHON="${B_LAUNCH_CHECK_PYTHON:-$LOCAL_EXP/.venv/bin/python}"
else
  : "${EXP02_VOLUME_UUID:?Operator-supplied registered volume UUID required}"
  [[ $EXP02_VOLUME_UUID =~ ^[0-9a-f]{8}-([0-9a-f]{4}-){3}[0-9a-f]{12}$ ]] || { echo 'Invalid configured volume UUID' >&2; exit 2; }
  read -r TARGET UUID EXTRA <<< "$(findmnt -n -o TARGET,UUID -T /mnt/ikea-work)"
  [[ $TARGET == /mnt/ikea-work && $UUID == "$EXP02_VOLUME_UUID" && -z $EXTRA ]] || { echo 'Wrong/missing registered volume' >&2; exit 2; }
  [[ -f /mnt/ikea-work/ops/env.sh && ! -L /mnt/ikea-work/ops/env.sh ]] || exit 2
  unset EXP OPS
  source /mnt/ikea-work/ops/env.sh
  : "${EXP:?Original EXP required}" "${OPS:?Original OPS required}"
  [[ "$(cd -- "$EXP" && pwd -P)" == "$LOCAL_EXP" && $OPS == /mnt/ikea-work/ops ]] || exit 2
  PYTHON="$EXP/.venv/bin/python"
fi
[[ -x $PYTHON ]] || { echo 'Existing Python interpreter required' >&2; exit 2; }
unset PYTHONPATH PYTHONHOME
exec "$PYTHON" -I -B - "$STAGE/launch.sh" "$@" <<'PYTHON'
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import socket
import stat
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import uuid

ENTRY_UTC = time.time()
RUN_ID = 'replication-final-code-b-v1'
MODELS = ('qwen', 'ministral')
MOUNT = Path('/mnt/ikea-work')
MOUNT_UUID = os.environ.get('EXP02_VOLUME_UUID', '')
MAX_JOB_SECONDS = 14400
FINALIZE_SECONDS = 30
TERM_SECONDS = 3
KILL_SECONDS = 2
BILLING = 'Operator must separately stop/release provider billing; no provider control'
HEX = re.compile(r'[0-9a-f]{64}\Z')
PUBLIC_NAMES = ('source_started', 'server_props', 'attempts', 'bpool', 'receipt')
CONTROL_NAMES = ('reservation.json', 'approval.json', 'supervisor.json', 'work-result.json',
                 'check.json', 'order-check.json', 'preflight.json', 'verify.json', 'exit.json')


def environment():
    value = dict(os.environ)
    for name in ('PYTHONPATH', 'PYTHONHOME', 'TMUX', 'TMUX_PANE', 'B_LAUNCH_CHECK_PYTHON'):
        value.pop(name, None)
    value.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                 TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                 USE_TORCH='0', USE_TF='0', USE_FLAX='0', EXP02_VRAM_GB='80',
                 NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
    return value


def safe(path):
    path = Path(os.path.abspath(path))
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f'Symlink forbidden: {part}')
    return path


def regular(path):
    path = safe(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f'Expected nonlinked regular file: {path}')
    return path


def sha(path):
    with regular(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative(name):
    if (not isinstance(name, str) or not name or '\\' in name or '\0' in name
            or PurePosixPath(name).is_absolute() or any(x in ('', '.', '..') for x in name.split('/'))):
        raise ValueError('Unsafe export member')
    return name


def loads(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError('Duplicate JSON key')
            value[key] = item
        return value
    def constant(value):
        raise ValueError('Nonfinite JSON')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def read_json(path):
    raw = regular(path).read_bytes()
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError('Control JSON too large')
    value = loads(raw)
    if not isinstance(value, dict):
        raise ValueError('Expected JSON object')
    return value


def create(path, content):
    with safe(path).open('xb') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    sync(path.parent)


def sync(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def write_json(path, value):
    create(path, json_bytes(value))


def source_module(name, path, expected):
    raw = regular(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected or name in sys.modules:
        raise ValueError('Authenticated source changed or module already imported')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), 'exec', dont_inherit=True), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def authenticate(root, expected, *, installed=True):
    if not isinstance(expected, str) or not HEX.fullmatch(expected):
        raise ValueError('Independent lowercase controller stage SHA256 required')
    stage = safe(root / RUN_ID)
    raw = regular(stage / 'plan.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Independent controller stage SHA256 mismatch')
    plan = loads(raw)
    for name in ('release.py', 'launch.sh'):
        if sha(stage / name) != plan['files'][RUN_ID + '/' + name]['sha256']:
            raise ValueError('Launcher/release authentication mismatch')
    release = source_module('_public_b_launcher_release', stage / 'release.py',
                            plan['files'][RUN_ID + '/release.py']['sha256'])
    plan, rows = (release.load_plan if installed else release.verify_payload)(root, expected)
    return release, plan


def utc(value):
    if not isinstance(value, str) or re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', value) is None:
        raise ValueError('Explicit absolute UTC YYYY-MM-DDTHH:MM:SSZ required')
    return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc).timestamp()


def dollars(value, *, positive=False):
    if not isinstance(value, str) or re.fullmatch(r'\d+(?:\.\d+)?', value) is None:
        raise ValueError('Dollar values must be nonnegative decimal strings')
    number = Decimal(value)
    if not number.is_finite() or number < 0 or (positive and number <= 0):
        raise ValueError('Invalid dollar amount')
    return number


def approve(value, model, pin, now):
    fields = {'schema', 'run_id', 'model', 'stage_sha256', 'authorized', 'operator', 'lifecycle_owner',
              'billing_anchor_authority', 'billing_anchor_utc', 'accrued_usd', 'all_in_budget_usd',
              'gpu_usd_per_hour', 'volume_usd_per_hour', 'other_usd_per_hour', 'fixed_remaining_usd',
              'shutdown_reserve_usd', 'shutdown_headroom_seconds', 'job_deadline_utc',
              'provider_stop_deadline_utc', 'controller_verified_predecessor',
              'predecessor_export_manifest_sha256'}
    if (not isinstance(value, dict) or set(value) != fields or value['authorized'] is not True
            or value['schema'] != RUN_ID + '-approval-v1' or value['run_id'] != RUN_ID
            or value['model'] != model or value['stage_sha256'] != pin):
        raise ValueError('Missing, invalid, or wrong-source/stage spending approval')
    predecessor = value['predecessor_export_manifest_sha256']
    if ((model == 'qwen' and (value['controller_verified_predecessor'] is not False or predecessor is not None))
            or (model == 'ministral' and (value['controller_verified_predecessor'] is not True
                or not isinstance(predecessor, str) or HEX.fullmatch(predecessor) is None))):
        raise ValueError('Separate controller verification of Qwen is required before Ministral approval')
    for name in ('operator', 'lifecycle_owner', 'billing_anchor_authority'):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError('Explicit accounting authority/operator/lifecycle owner required')
    anchor, job, stop = (utc(value[name]) for name in
                         ('billing_anchor_utc', 'job_deadline_utc', 'provider_stop_deadline_utc'))
    headroom = value['shutdown_headroom_seconds']
    if type(headroom) is not int or headroom < 600 or anchor > now or stop < job + headroom:
        raise ValueError('Invalid billing anchor/deadline or insufficient operator shutdown headroom')
    gpu = dollars(value['gpu_usd_per_hour'], positive=True)
    volume = dollars(value['volume_usd_per_hour'], positive=True)
    other = dollars(value['other_usd_per_hour'])
    if gpu < Decimal('1.41'):
        raise ValueError('GPU accounting rate must be at least $1.41/hour')
    rate = gpu + volume + other
    accrued = dollars(value['accrued_usd'])
    fixed = dollars(value['fixed_remaining_usd'])
    reserve = dollars(value['shutdown_reserve_usd'], positive=True)
    cap = dollars(value['all_in_budget_usd'], positive=True)
    projected = accrued + fixed + reserve + rate * Decimal(str(stop - anchor)) / Decimal(3600)
    if projected > cap:
        raise ValueError('All-in budget does not cover authoritative accrued/recurring/fixed/stop costs')
    deadline = min(job, now + MAX_JOB_SECONDS)
    if deadline - now < 60:
        raise ValueError('Absolute deadline expired or less than 60 seconds remains')
    return {'deadline_utc_epoch': deadline, 'projected_all_in_usd': str(projected),
            'all_in_budget_usd': str(cap), 'provider_stop_deadline_utc': value['provider_stop_deadline_utc'],
            'billing_control': BILLING}


def output_names(model):
    return tuple(f'{name}-{model}.jsonl' if name in ('attempts', 'bpool') else f'{name}-{model}.json'
                 for name in PUBLIC_NAMES)


def command(root, action, pin, model=None, output=None):
    args = [str(root / '.venv/bin/python'), '-I', '-B', str(root / RUN_ID / 'checkpoint_b.py'), action]
    if model is not None:
        args.append(model)
    args += ['--expect-stage-sha256', pin]
    if output is not None:
        args += ['--output-root', str(output)]
    return args


def host_paths(root):
    original = safe(os.environ['EXP'])
    ops = safe(os.environ['OPS'])
    if (original != root or ops != MOUNT / 'ops' or not original.is_relative_to(MOUNT)
            or original.is_relative_to(ops) or not ops.is_dir()):
        raise ValueError('Require original provisioned EXP and registered OPS')
    for path in (MOUNT, original, ops, root / '.venv'):
        value = subprocess.check_output(['findmnt', '-n', '-o', 'TARGET,UUID', '-T', str(path)],
                                        text=True, timeout=5).split()
        if value != [str(MOUNT), MOUNT_UUID]:
            raise ValueError('Wrong/missing registered persistent mount')
    return ops / RUN_ID


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def require_available(base, model):
    if (base / 'active.json').exists() or (base / 'active.json').is_symlink():
        raise ValueError('Unresolved global source operation; never replace, kill, or resubmit')
    if (base / model).exists() or (base / model).is_symlink():
        raise ValueError('Permanent source reservation exists; no retry/resume')


def certified_predecessor(base, model, pin=None):
    if model == 'qwen':
        return
    exit_row = read_json(base / 'qwen' / 'exit.json')
    reservation = read_json(base / 'qwen' / 'reservation.json')
    if (exit_row.get('status') != 'verified' or exit_row.get('exit_code') != 0
            or exit_row.get('cleanup_complete') is not True or exit_row.get('model') != 'qwen'
            or exit_row.get('token') != reservation.get('token')
            or (pin is not None and reservation.get('stage_sha256') != pin)):
        raise ValueError('Ministral requires actually certified Qwen completion and cleanup')
    verify_export(base / 'qwen' / 'export', 'qwen', reservation['stage_sha256'], require_complete=True)
    return sha(base / 'qwen' / 'export' / 'export-manifest.json')


def dispatch_tmux(root, operation, reservation, args):
    socket_path = Path(reservation['tmux_socket'])
    if len(os.fsencode(socket_path)) > 103:
        raise ValueError('Private tmux socket path exceeds Unix bound')
    subprocess.run(['tmux', '-S', str(socket_path), '-f', '/dev/null', 'new-session', '-d',
                    '-s', reservation['tmux_session'], shlex.join(args)], cwd=root, env=environment(),
                   start_new_session=True, check=True, timeout=10)
    end = min(reservation['deadline_monotonic'] - FINALIZE_SECONDS, time.monotonic() + 15)
    while not (operation / 'supervisor.json').exists():
        if time.monotonic() >= end or time.time() >= reservation['deadline_utc_epoch'] - FINALIZE_SECONDS:
            raise TimeoutError('No authenticated detached supervisor startup handshake')
        time.sleep(0.02)
    row = read_json(operation / 'supervisor.json')
    if any(row.get(key) != reservation[key] for key in ('token', 'model', 'stage_sha256', 'boot_id')):
        raise ValueError('Supervisor startup handshake mismatch')
    if type(row.get('pid')) is not int or row['pid'] <= 0:
        raise ValueError('Invalid supervisor startup PID')


def launch(root, model, pin, approval_path, plan):
    approval_path = safe(approval_path)
    if not approval_path.is_absolute():
        raise ValueError('Absolute controller approval path required')
    approval_raw = regular(approval_path).read_bytes()
    approval = loads(approval_raw)
    started = ENTRY_UTC
    accounting = approve(approval, model, pin, started)
    base = host_paths(root)
    if not base.exists():
        base.mkdir(mode=0o700)
        sync(base.parent)
    safe(base)
    with (base / 'dispatch.lock').open('a') as gate:
        fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_available(base, model)
        predecessor = certified_predecessor(base, model, pin)
        if predecessor != approval['predecessor_export_manifest_sha256']:
            raise ValueError('Controller-approved Qwen export identity differs from actual certification')
        run = safe(root / 'runs' / RUN_ID)
        if run.exists() and any((run / name).exists() or (run / name).is_symlink() for name in output_names(model)):
            raise ValueError('Prior source output exists; cannot start or replace it')
        if time.time() >= accounting['deadline_utc_epoch'] - FINALIZE_SECONDS:
            raise ValueError('Original absolute deadline exhausted during dispatch validation')
        token = uuid.uuid4().hex
        operation = base / model
        reservation = dict(accounting, run_id=RUN_ID, model=model, stage_sha256=pin,
                           token=token, boot_id=boot_id(), exp=str(root), operation=str(operation),
                           approval_sha256=hashlib.sha256(approval_raw).hexdigest(),
                           dispatch_utc_epoch=started, deadline_monotonic=time.monotonic() +
                           accounting['deadline_utc_epoch'] - time.time(),
                           tmux_socket=str(operation / 'tmux.sock'), tmux_session='public-b-' + token[:12])
        operation.mkdir(mode=0o700)
        sync(base)
        write_json(operation / 'reservation.json', reservation)
        create(operation / 'approval.json', approval_raw)
        write_json(base / 'active.json', reservation)
        args = ['bash', str(root / RUN_ID / 'launch.sh'), '--_supervise', model,
                '--expect-stage-sha256', pin, '--token', token]
        try:
            dispatch_tmux(root, operation, reservation, args)
        except Exception as exc:
            write_json(operation / 'dispatch-error.json', {'error': f'{type(exc).__name__}: {exc}',
                                                          'token': token, 'billing_control': BILLING})
            # Do not kill the pane/warden during uncertain dispatch. Its original
            # absolute deadline remains in force; persistent active stays unresolved.
            raise RuntimeError('Dispatch uncertain; inspect permanent reservation, NEVER resubmit; stop billing separately') from exc
    return dict(reservation, status='detached', paid_continuation=False)


def descendants():
    rows = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            raw = path.read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        fields = raw[raw.rfind(')') + 2:].split()
        rows[int(path.parent.name)] = (int(fields[1]), fields[19])
    owned = {os.getpid()}
    while True:
        more = {pid for pid, (parent, _) in rows.items() if parent in owned}
        if more <= owned:
            break
        owned |= more
    return {pid: rows[pid][1] for pid in owned if pid != os.getpid()}


def same_process(pid, started):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        return raw[raw.rfind(')') + 2:].split()[19] == started
    except (FileNotFoundError, ProcessLookupError):
        return False


def cleanup_tree():
    owned = descendants()
    for sig, seconds in ((signal.SIGTERM, TERM_SECONDS), (signal.SIGKILL, KILL_SECONDS)):
        owned.update(descendants())
        for pid, started in owned.items():
            if same_process(pid, started):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            while True:
                try:
                    pid, _ = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    pid = 0
                if not pid:
                    break
            remaining = descendants()
            if not remaining:
                return
            owned.update(remaining)
            time.sleep(0.02)
    if descendants():
        raise RuntimeError('Owned descendants remain after bounded cleanup')


class Interrupted(BaseException):
    def __init__(self, signum):
        self.code = 124 if signum == signal.SIGALRM else 128 + signum
        super().__init__('Absolute whole-job deadline reached' if signum == signal.SIGALRM
                         else f'Supervisor interrupted by signal {signum}')


def interrupt(signum, frame):
    raise Interrupted(signum)


def remaining(reservation, *, final=False):
    amount = min(reservation['deadline_utc_epoch'] - time.time(),
                 reservation['deadline_monotonic'] - time.monotonic())
    return amount if final else amount - FINALIZE_SECONDS


def deadline(reservation, *, final=False):
    if remaining(reservation, final=final) <= 0:
        raise Interrupted(signal.SIGALRM)


def alive(process):
    return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None


def assert_free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 8080))


def owned_listener(process):
    listeners = set()
    for table in (Path('/proc/net/tcp'), Path('/proc/net/tcp6')):
        for line in table.read_text().splitlines()[1:]:
            fields = line.split()
            address, port = fields[1].split(':')
            if port.upper() == '1F90' and fields[3] == '0A':
                if table.name != 'tcp' or address.upper() != '0100007F':
                    raise ValueError('Competing/non-loopback listener on port 8080')
                listeners.add(fields[9])
    if not listeners:
        return False
    sockets = set()
    owned = descendants()
    if process.pid not in owned:
        raise ValueError('Server is not an owned descendant')
    for pid in owned:
        try:
            raw = Path(f'/proc/{pid}/stat').read_text()
            fields = raw[raw.rfind(')') + 2:].split()
            if int(fields[2]) != process.pid or int(fields[3]) != process.pid:
                continue
            for fd in Path(f'/proc/{pid}/fd').iterdir():
                try:
                    link = os.readlink(fd)
                except FileNotFoundError:
                    continue
                if link.startswith('socket:['):
                    sockets.add(link[8:-1])
        except (FileNotFoundError, ProcessLookupError):
            continue
    if not listeners <= sockets:
        raise ValueError('Port listener is not exclusively owned by this server process group')
    return True


class Supervisor:
    def __init__(self, root, operation, reservation, plan):
        self.root, self.operation, self.reservation, self.plan = root, operation, reservation, plan
        self.server = None
        self.model = reservation['model']
        self.pin = reservation['stage_sha256']

    def spawn(self, args, output):
        deadline(self.reservation)
        return subprocess.Popen(args, cwd=self.root, env=environment(), stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)

    def run_owned(self, args, filename, *, monitor_server=False):
        with (self.operation / filename).open('xb') as output:
            process = self.spawn(args, output)
            while alive(process):
                deadline(self.reservation)
                if monitor_server and not alive(self.server):
                    raise RuntimeError('Owned llama-server exited during source job')
                time.sleep(0.05)
            result = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
            code = result.si_status if result.si_code == os.CLD_EXITED else 128 + result.si_status
            # PID held until its original group has been killed; no recycled PID.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)
        if code:
            raise RuntimeError(f'{filename} exited {code}')

    def checkpoint(self, action, filename, model=None, *, monitor_server=False):
        self.run_owned(command(self.root, action, self.pin, model), filename, monitor_server=monitor_server)
        return read_json(self.operation / filename)

    def check(self):
        self.checkpoint('--check', 'check.json')
        if self.model == 'ministral':
            predecessor = certified_predecessor(self.operation.parent, self.model, self.pin)
            approval = read_json(self.operation / 'approval.json')
            if predecessor != approval['predecessor_export_manifest_sha256']:
                raise ValueError('Qwen export identity changed after separate controller authorization')
            self.checkpoint('--verify-block', 'order-check.json', 'qwen')

    def start_server(self):
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                              '--format=csv,noheader'], text=True, timeout=10).strip()
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,uuid',
                                       '--format=csv,noheader,nounits'], text=True, timeout=10).strip().splitlines()
        values = [x.strip() for x in gpu[0].split(',')] if len(gpu) == 1 else []
        if (len(values) != 6 or values[:3] != ['NVIDIA A100 80GB PCIe', '570.195.03', '81920']
                or int(values[3]) > 64 or int(values[4]) != 0 or not values[5].startswith('GPU-') or processes):
            raise ValueError('Require one idle pinned A100 and no foreign compute processes')
        for path in Path('/proc').glob('[0-9]*/comm'):
            try:
                if path.read_text().strip() == 'llama-server':
                    raise ValueError('Foreign/stale llama-server present; never reuse or kill it')
            except (FileNotFoundError, ProcessLookupError):
                pass
        assert_free_port()
        checkpoint = source_module('_public_b_launcher_checkpoint', self.root / RUN_ID / 'checkpoint_b.py',
                                   self.plan['files'][RUN_ID + '/checkpoint_b.py']['sha256'])
        runtime = checkpoint.authenticated_runtime(self.root, self.plan)
        manifest = read_json(self.root / 'models/gguf_manifest.json')[self.model]
        relative(manifest['path'])
        if not manifest['path'].startswith('models/'):
            raise ValueError('Cached model path is outside the authenticated models directory')
        model = regular(self.root / manifest['path'])
        if (model.stat().st_size != manifest['size_bytes'] or sha(model) != manifest['sha256']
                or manifest['llama_cpp_commit'] != '620d2225cc436ab0b001e3200e590e3b286ef9ab'):
            raise ValueError('Cached Q8 model identity mismatch; no download/fallback')
        binary = regular(self.root / 'tools/llama.cpp/build/bin/llama-server')
        self.run_owned([str(binary), '--version'], 'llama-version.txt')
        version = (self.operation / 'llama-version.txt').read_text()
        runtime.verified_build_commit(next((line for line in version.splitlines() if 'commit ' in line), ''))
        slots = 8 if self.model == 'qwen' else 4
        with (self.operation / 'server.log').open('xb') as output:
            self.server = self.spawn(runtime.server_command(self.model, n_parallel=slots, ctx_per_slot=16384,
                                                           port=8080, binary=binary, gguf_path=model), output)
        end = time.monotonic() + 180
        opener = build_opener(ProxyHandler({}))
        while True:
            deadline(self.reservation)
            if not alive(self.server):
                raise RuntimeError('Owned llama-server exited before readiness')
            if owned_listener(self.server):
                try:
                    with opener.open('http://127.0.0.1:8080/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    pass
            if time.monotonic() >= end:
                raise TimeoutError('Owned server not ready within 180 seconds')
            time.sleep(0.1)
        metadata = runtime.remote_server_props('http://127.0.0.1:8080')
        if metadata['n_parallel'] != slots or metadata['ctx_per_slot'] != 16384:
            raise ValueError('Actual context/parallel allocation differs from frozen source recipe')
        write_json(self.operation / 'preflight.json', {'gpu': values, 'model': self.model, 'port': 8080,
                                                      'n_parallel': slots, 'ctx_per_slot': 16384})

    def pipeline(self):
        self.check()
        self.start_server()
        self.checkpoint('--generate', 'generate.json', self.model, monitor_server=True)
        certification = self.checkpoint('--verify-block', 'verify.json', self.model, monitor_server=True)
        if (certification.get('action') != 'verify-block' or certification.get('source_model') != self.model
                or certification.get('n_starts') != 525 or certification.get('n_completed') != 525
                or certification.get('binding', {}).get('stage_sha256') != self.pin):
            raise ValueError('Checkpoint did not certify the complete fixed source block')
        return certification


@contextmanager
def pane_log(operation):
    pane_fd = os.dup(1)
    os.set_inheritable(pane_fd, False)
    try:
        if not os.isatty(pane_fd):
            raise ValueError('Warden requires a real tmux pane PTY')
        if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'Cannot establish owned-descendant subreaper')
        with (operation / 'run.log').open('x', encoding='utf-8', buffering=1) as output:
            sys.stdout.flush()
            sys.stderr.flush()
            null = os.open(os.devnull, os.O_RDONLY)
            try:
                os.dup2(null, 0)
            finally:
                os.close(null)
            os.dup2(output.fileno(), 1)
            os.dup2(output.fileno(), 2)
            yield
    finally:
        os.close(pane_fd)


def run_warden(root, operation, reservation, plan, *, worker_type=Supervisor, exporter=None,
               gpu_lock_path=None):
    """Real detached path. Warden, not the fallible job child, owns final cleanup."""
    exporter = export_public if exporter is None else exporter
    (operation / 'job-started').mkdir(mode=0o700)
    sync(operation)
    with pane_log(operation):
        for signum in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, interrupt)
        code, error, cleaned, complete = 1, None, False, False
        gpu_lock = None
        try:
            deadline(reservation)
            signal.setitimer(signal.ITIMER_REAL, remaining(reservation))
            write_json(operation / 'supervisor.json', {key: reservation[key] for key in
                       ('token', 'model', 'stage_sha256', 'boot_id')} | {'pid': os.getpid()})
            if gpu_lock_path is not None:
                gpu_lock = safe(gpu_lock_path).open('a')
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pid = os.fork()
            if pid == 0:
                # The parent warden remains subreaper if this child exits/SIGKILLs.
                os.setsid()
                child_code, child_error, certification = 1, None, None
                try:
                    certification = worker_type(root, operation, reservation, plan).pipeline()
                    deadline(reservation)
                    child_code = 0
                except Interrupted as exc:
                    child_code, child_error = exc.code, str(exc)
                except BaseException as exc:
                    child_error = f'{type(exc).__name__}: {exc}'
                try:
                    write_json(operation / 'work-result.json', {'token': reservation['token'], 'exit_code': child_code,
                               'error': child_error, 'certification': certification})
                finally:
                    os._exit(child_code)
            while os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                deadline(reservation)
                time.sleep(0.05)
            result = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
            code = result.si_status if result.si_code == os.CLD_EXITED else 128 + result.si_status
            if (operation / 'work-result.json').exists():
                work = read_json(operation / 'work-result.json')
                if work.get('token') != reservation['token'] or work.get('exit_code') != code:
                    raise ValueError('Child exit/result binding mismatch')
                error = work.get('error')
                complete = code == 0 and isinstance(work.get('certification'), dict)
            else:
                error = 'Job supervisor exited without a completion record'
                complete = False
        except Interrupted as exc:
            code, error = exc.code, str(exc)
        except Exception as exc:
            code, error = 1, f'{type(exc).__name__}: {exc}'
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for signum in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(signum, signal.SIG_IGN)
            try:
                cleanup_tree()
                cleaned = True
            except Exception as exc:
                code, error = 1, f'Owned cleanup failed: {exc}'
            complete = complete and code == 0 and cleaned
            exit_row = {key: reservation[key] for key in ('run_id', 'model', 'stage_sha256', 'token')}
            exit_row.update(status='verified' if complete else 'failed', exit_code=code,
                            error=error, cleanup_complete=cleaned, paid_continuation=False, billing_control=BILLING)
            try:
                signal.signal(signal.SIGALRM, interrupt)
                signal.setitimer(signal.ITIMER_REAL, max(0.001, remaining(reservation, final=True)))
                deadline(reservation, final=True)
                write_json(operation / 'exit.json', exit_row)
                exporter(root, operation, reservation, plan, exit_row)
                deadline(reservation, final=True)
                write_json(operation / 'export' / 'export-complete.json', {
                    'token': reservation['token'], 'model': reservation['model'],
                    'stage_sha256': reservation['stage_sha256'],
                    'manifest_sha256': sha(operation / 'export' / 'export-manifest.json'),
                    'exit_sha256': sha(operation / 'exit.json'),
                    'finished_utc_epoch': time.time(), 'deadline_utc_epoch': reservation['deadline_utc_epoch']})
                deadline(reservation, final=True)
                if cleaned:
                    active = operation.parent / 'active.json'
                    if read_json(active).get('token') != reservation['token']:
                        raise ValueError('Global active ownership changed; retain unresolved marker')
                    active.unlink()
                    sync(active.parent)
            except BaseException as exc:
                # No export certificate means unresolved; never clear active.
                signal.setitimer(signal.ITIMER_REAL, 0)
                code = 1
                write_json(operation / 'finalize-error.json', {'error': f'{type(exc).__name__}: {exc}',
                           'cleanup_complete': cleaned, 'billing_control': BILLING})
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                if gpu_lock is not None:
                    gpu_lock.close()
        return code


def copy_export(source, destination, reservation):
    source = regular(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    before = source.stat()
    hasher, size = hashlib.sha256(), 0
    with source.open('rb') as incoming, safe(destination).open('xb') as outgoing:
        while True:
            deadline(reservation, final=True)
            chunk = incoming.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            outgoing.write(chunk)
            hasher.update(chunk)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    after = source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Public source changed during export')
    return {'sha256': hasher.hexdigest(), 'size': size}


def public_source_paths(plan):
    # Release owns the portable public dependency allowlist, never raw datasets.
    return tuple(sorted(set(plan['files']) | {RUN_ID + '/plan.json'}))


def export_public(root, operation, reservation, plan, exit_row):
    export = operation / 'export'
    export.mkdir(mode=0o700)
    files = {}
    for name in public_source_paths(plan):
        relative(name)
        files[name] = copy_export(root / name, export / name, reservation)
    model = reservation['model']
    missing = []
    for name in output_names(model):
        member = f'runs/{RUN_ID}/{name}'
        source = root / member
        if source.exists() or source.is_symlink():
            files[member] = copy_export(source, export / member, reservation)
        else:
            missing.append(member)
    for name in CONTROL_NAMES:
        if (operation / name).exists():
            member = f'launch-control/{model}/{name}'
            files[member] = copy_export(operation / name, export / member, reservation)
    if exit_row['status'] == 'verified' and missing:
        raise ValueError('Certified source is missing a required public artifact')
    manifest = {key: reservation[key] for key in ('run_id', 'model', 'stage_sha256', 'token')}
    manifest.update(schema=RUN_ID + '-export-v1', status=exit_row['status'], files=files,
                    missing_public_outputs=missing, cleanup_complete=exit_row['cleanup_complete'],
                    paid_continuation=False, billing_control=BILLING)
    deadline(reservation, final=True)
    write_json(export / 'export-manifest.json', manifest)
    create(export / 'public-output.sha256', ''.join(f"{row['sha256']}  {name}\n" for name, row in sorted(files.items())).encode())
    sync(export)


def verify_export(export, model, pin, *, require_complete=False):
    export = safe(export)
    manifest = read_json(export / 'export-manifest.json')
    if (manifest.get('schema') != RUN_ID + '-export-v1' or manifest.get('run_id') != RUN_ID
            or manifest.get('model') != model or manifest.get('stage_sha256') != pin
            or manifest.get('status') not in ('verified', 'failed')
            or type(manifest.get('cleanup_complete')) is not bool):
        raise ValueError('Export source/stage/status binding mismatch')
    raw = regular(export / RUN_ID / 'plan.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('Export controller plan SHA256 mismatch')
    plan = loads(raw)
    files = manifest.get('files')
    if not isinstance(files, dict):
        raise ValueError('Invalid export inventory')
    sources = set(public_source_paths(plan))
    scientific = {f'runs/{RUN_ID}/{name}' for name in output_names(model)}
    controls = {f'launch-control/{model}/{name}' for name in CONTROL_NAMES}
    if not sources <= set(files) or not set(files) <= sources | scientific | controls:
        raise ValueError('Unexpected or missing export allowlist member')
    for name, entry in files.items():
        relative(name)
        path = regular(export / name)
        if (not isinstance(entry, dict) or set(entry) != {'sha256', 'size'}
                or path.stat().st_size != entry['size'] or sha(path) != entry['sha256']):
            raise ValueError(f'Export member hash/size mismatch: {name}')
        if name in plan['files'] and entry['sha256'] != plan['files'][name]['sha256']:
            raise ValueError('Export source differs from independently pinned plan')
    actual = {str(path.relative_to(export)) for path in export.rglob('*') if not path.is_dir()}
    if actual != set(files) | {'export-manifest.json', 'public-output.sha256', 'export-complete.json'}:
        raise ValueError('Unlisted file in exported mirror')
    if any(path.is_symlink() for path in export.rglob('*')):
        raise ValueError('Symlink in exported mirror')
    checksums = ''.join(f"{row['sha256']}  {name}\n" for name, row in sorted(files.items()))
    if regular(export / 'public-output.sha256').read_text() != checksums:
        raise ValueError('Export checksum list differs from manifest')
    missing = sorted(scientific - set(files))
    if sorted(manifest.get('missing_public_outputs', [])) != missing:
        raise ValueError('Export missing-output declaration mismatch')
    exit_row = read_json(export / f'launch-control/{model}/exit.json')
    if any(exit_row.get(key) != manifest.get(key) for key in
           ('run_id', 'model', 'stage_sha256', 'token', 'status', 'cleanup_complete')):
        raise ValueError('Export exit/cleanup record differs from manifest')
    reservation = read_json(export / f'launch-control/{model}/reservation.json')
    if any(reservation.get(key) != manifest.get(key) for key in ('run_id', 'model', 'stage_sha256', 'token')):
        raise ValueError('Export reservation identity differs from manifest')
    approval_path = export / f'launch-control/{model}/approval.json'
    if sha(approval_path) != reservation.get('approval_sha256'):
        raise ValueError('Export approval differs from reservation')
    approve(read_json(approval_path), model, pin, reservation['dispatch_utc_epoch'])
    handshake = read_json(export / f'launch-control/{model}/supervisor.json')
    if any(handshake.get(key) != reservation.get(key) for key in ('model', 'stage_sha256', 'token', 'boot_id')):
        raise ValueError('Export supervisor identity differs from reservation')
    final = read_json(export / 'export-complete.json')
    if (any(final.get(key) != manifest.get(key) for key in ('model', 'stage_sha256', 'token'))
            or final.get('manifest_sha256') != sha(export / 'export-manifest.json')
            or final.get('exit_sha256') != sha(export / f'launch-control/{model}/exit.json')
            or final.get('deadline_utc_epoch') != reservation.get('deadline_utc_epoch')
            or type(final.get('finished_utc_epoch')) not in (int, float)
            or not math.isfinite(final['finished_utc_epoch'])
            or not reservation['dispatch_utc_epoch'] <= final['finished_utc_epoch'] <= final['deadline_utc_epoch']):
        raise ValueError('Export finalization identity/time/hash certificate differs')
    complete = (manifest['status'] == 'verified' and not missing
                and manifest['cleanup_complete'] is True and exit_row.get('exit_code') == 0)
    if (manifest['status'] == 'verified' or require_complete) and not complete:
        raise ValueError('Source completion/cleanup is not certified')
    if complete:
        verified = read_json(export / f'launch-control/{model}/verify.json')
        if (verified.get('action') != 'verify-block' or verified.get('source_model') != model
                or verified.get('n_starts') != 525 or verified.get('n_completed') != 525
                or verified.get('binding', {}).get('stage_sha256') != pin
                or verified.get('sha256') != {Path(name).name: files[name]['sha256'] for name in scientific}):
            raise ValueError('Export checkpoint certification differs from public output hashes')
    return {'model': model, 'status': manifest['status'], 'integrity_verified': True,
            'scientific_completion_requires_checkpoint_verification': complete,
            'cleanup_complete': manifest['cleanup_complete'], 'missing_public_outputs': missing}


def supervise(root, model, pin, token, plan):
    base = host_paths(root)
    operation = safe(base / model)
    reservation = read_json(operation / 'reservation.json')
    if (any(reservation.get(key) != value for key, value in
            {'run_id': RUN_ID, 'model': model, 'stage_sha256': pin, 'token': token,
             'boot_id': boot_id(), 'exp': str(root), 'operation': str(operation)}.items())
            or operation.stat().st_uid != os.getuid() or stat.S_IMODE(operation.stat().st_mode) != 0o700):
        raise ValueError('Reservation does not match current stage/boot/source/owner')
    if read_json(base / 'active.json') != reservation:
        raise ValueError('Unresolved/mismatched global active ownership')
    approval_raw = regular(operation / 'approval.json').read_bytes()
    if hashlib.sha256(approval_raw).hexdigest() != reservation['approval_sha256']:
        raise ValueError('Controller approval changed after reservation')
    # Revalidate accounting and absolute time, without resetting dispatch deadline.
    approve(loads(approval_raw), model, pin, time.time())
    mono = reservation.get('deadline_monotonic')
    wall = reservation.get('deadline_utc_epoch')
    if (type(mono) not in (int, float) or type(wall) not in (int, float)
            or not math.isfinite(mono) or not math.isfinite(wall)
            or wall > reservation['dispatch_utc_epoch'] + MAX_JOB_SECONDS
            or mono > time.monotonic() + MAX_JOB_SECONDS):
        raise ValueError('Invalid original dispatch deadline')
    return run_warden(root, operation, reservation, plan, gpu_lock_path=Path('/tmp/exp02-gpu.lock'))


def parse_args(argv):
    if len(argv) < 3:
        raise ValueError('Expected action, source, and independent stage pin; see --help')
    script, action, model, *options = argv
    if action not in ('--check', '--launch', '--verify-export', '--_supervise') or model not in MODELS:
        raise ValueError('Invalid action/source; see --help')
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--expect-stage-sha256', required=True)
    parser.add_argument('--approval')
    parser.add_argument('--export-root')
    parser.add_argument('--token')
    args = parser.parse_args(options)
    args.script, args.action, args.model = script, action, model
    if (args.action == '--launch') != (args.approval is not None):
        raise ValueError('Explicit approval is required only for --launch')
    if (args.action == '--verify-export') != (args.export_root is not None):
        raise ValueError('Explicit export root required only for --verify-export')
    if (args.action == '--_supervise') != (args.token is not None):
        raise ValueError('Internal token required only for supervisor')
    return args


def main():
    args = parse_args(sys.argv[1:])
    root = safe(Path(args.script).parent.parent)
    release, plan = authenticate(root, args.expect_stage_sha256, installed=args.action != '--verify-export')
    if args.action == '--check':
        check = command(root, '--check', args.expect_stage_sha256)
        check[0] = sys.executable
        subprocess.run(check, check=True, cwd=root, env=environment())
        return 0
    if args.action == '--verify-export':
        result = verify_export(Path(args.export_root), args.model, args.expect_stage_sha256)
    elif args.action == '--launch':
        if not Path(args.approval).is_absolute():
            raise ValueError('Controller approval path must be absolute')
        result = launch(root, args.model, args.expect_stage_sha256, Path(args.approval), plan)
    else:
        if re.fullmatch('[0-9a-f]{32}', args.token) is None:
            raise ValueError('Invalid internal reservation token')
        return supervise(root, args.model, args.expect_stage_sha256, args.token, plan)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'launch: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(2)
PYTHON
