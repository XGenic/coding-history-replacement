# Replication final-code v1: X-only handoff

## Scope and spending gate

This is an **offline release design, not permission to wake, allocate, connect to, deploy on, or run a paid host**. No such action is being performed now. Obtain fresh explicit host and all-in spending authorization before those future steps. No provider lifecycle action is implemented or implied.

The cohort is all **59 original v2 `pilot_pool` LeetCode hard problems**, prospectively fixed. An authenticated recorded-exposure audit must already establish disjointness; otherwise stop. No mediums/dev, replacements, N-based filtering, outcome/adaptive selection, old results, private decoding or grading are part of this release. Preserve all originals, old runs, private data and sealed results. This release performs **X build only**. B, grading, scoring, outcome analysis and independent scientific verification each require a separately versioned gate; completion/transport verification below is not grading.

The old v4 observation was **863.30 seconds for 30 X builds**. Linear extrapolation to 59 is **1697.82 seconds, about 28.3 minutes, build alone**, not a runtime guarantee. Plan **30–45 minutes for the job**, plus authorization/wake, mount validation, transfer, export and shutdown overhead. The one whole-job deadline is **2700 seconds (45 minutes)**, including preflight, GGUF verification, server startup, all client generation and completion verification. Bounded owned-process TERM/KILL cleanup may take another five seconds. At **$1.41/hour**, 45 minutes is **$1.0575, about $1.06 compute only**. Recommend a fresh **$1.50 all-in authorization**, with explicit responsibility to stop/release and confirm billing state. If setup, storage, transfer or provider overhead cannot fit, stop and obtain a revised budget before waking; never silently exceed it.

## Exact payload and trust identities

`freeze.json` authenticates exactly **ten payload files**:

- `replication-final-code-v1/{PROTOCOL.md,analysis_plan.py,prepare.py,checkpoint_x.py,release.py,launch.sh,HANDOFF.md}`;
- `runs/replication-final-code-v1/{roster.json,public_problems.jsonl,dataset.json}`.

The deterministic `handoff.tar.gz` contains those ten **regular files**, plus the sole release control `replication-final-code-v1/freeze.json`: **eleven members total**. No tests, runtime/source-package copy, dependencies, private/raw data, weights, old datasets/results, logs or analysis outputs are bundled. The archive is relative-path/type/hash/mode/size allowlisted, bounded, and canonical (USTAR, zero timestamps/owners, deterministic gzip). No generic `tar -x`, `extractall`, overlay, package installation or provisioning is authorized.

Keep these independently obtained controller pins outside the transfer:

| Pin | Meaning |
|---|---|
| `RELEASE_PY_SHA256` | Reviewed `release.py` bytes; bootstrap execution authority |
| `LAUNCH_SHA256` | Reviewed `launch.sh` bytes before invoking Bash |
| `RELEASE_SHA256` | Controller `freeze.json`; authenticates the ten payload members |
| `ARCHIVE_SHA256` | The canonical transport archive; not the freeze hash |
| `DATASET_SHA256` | Controller `dataset.json`; required for every checkpoint mode |

A hash computed from an untrusted host transfer is not an independent pin. Neither a host receipt nor a self-consistent edited dataset replaces the controller pins.

## Future controller release gate

Use the existing pinned **`.venv/bin/python`, Python 3.13.13**, with `-I -B`. The main verifier, not implementation workers, runs the following future checks. Both tests use separately isolated temporary fixtures; the real-tmux gate must actually run without skips. They do not use study data, GPU, a model, a server binary, private decoding, grading or a production mount. The real-tmux fixture exercises a positive detached job after submitter SIGHUP, deadline TERM/KILL of server/client/session-escaped grandchildren, and server-loss cleanup. Its tiny synthetic deadlines are not production overrides.

```bash
set -euo pipefail
CONTROLLER_ROOT="$PWD"                 # original experiment-02-construction-history
RUN=replication-final-code-v1
PY="$CONTROLLER_ROOT/.venv/bin/python"
test -x "$PY"
printf '%s  %s\n' "$RELEASE_PY_SHA256" "$RUN/release.py" | sha256sum -c -
"$PY" -I -B -m unittest discover -s "$RUN" -p test_release.py -v
"$PY" -I -B -m unittest discover -s "$RUN" -p test_launch.py -v
```

Only after protocol/cohort/exposure review and the above checks, with exactly three authenticated pristine public run files present, publish **once**:

```bash
"$PY" -I -B "$RUN/release.py" --prepare --root "$CONTROLLER_ROOT"
# Retain the printed identities independently, and record the launcher pin too:
sha256sum "$RUN/release.py" "$RUN/launch.sh" "$RUN/freeze.json" \
  "$RUN/handoff.tar.gz" "runs/$RUN/dataset.json"
"$PY" -I -B "$RUN/release.py" --verify --root "$CONTROLLER_ROOT" \
  --expect-release-sha256 "$RELEASE_SHA256" --expect-archive-sha256 "$ARCHIVE_SHA256" \
  --expect-sha256 "$DATASET_SHA256"
printf '%s  %s\n' "$LAUNCH_SHA256" "$RUN/launch.sh" | sha256sum -c -
bash "$RUN/launch.sh" --check "$RELEASE_SHA256" "$DATASET_SHA256"
```

`--prepare` exclusively creates both release controls. Existing, complete, partial or interrupted publication is refused, never overwritten/repaired/retried. Retain failures as evidence. `--verify` authenticates the full canonical archive, source payload and installed dependency bytes. `--check` is local, offline and read-only: **zero tokenizer/model/server/GPU/sandbox execution**, no OPS reservation. It requires the controller dataset digest and pristine public inputs; it cannot resume a run.

`dataset.json` supplies exact `implementation_sha256` pins for the 25 installed `src/exp02/*.py`, pinned legacy `feasibility-v4/{prepare.py,checkpoint_x.py}`, `pyproject.toml`, `requirements.txt`, and `models/gguf_manifest.json`. The complete Python-source inventory is checked, not just selected imports. `dependency_pins` also binds Python 3.13.13, static-file hashes and llama.cpp v0.7.0 commit `620d2225cc436ab0b001e3200e590e3b286ef9ab`. No old run or dataset is a host dependency. Actual installed distribution versions are checked from metadata **before study imports**, without importing torch/transformers. Missing/mismatched prerequisites stop; there is no download or fallback.

The launcher compiles authenticated release/preparation source directly, never an unchecked existing bytecode cache. Server-command construction reuses preparation's pinned source-only `exp02` importer; `-B` alone would only prevent writing caches, not prevent reading them.

## Future provisioned-host and mount gate

After separate authorization and approved connection/transfer, inspect the actual production host before staging. Use its already installed original EXP and runtime, **not a new isolated EXP without assets**:

```bash
findmnt -T /mnt/ikea-work -o TARGET,SOURCE,UUID,FSTYPE
# Independently pin and export EXP02_VOLUME_UUID; no original infrastructure ID is shipped.
: "${EXP02_VOLUME_UUID:?Operator-supplied registered volume UUID required}"
# Require exact target /mnt/ikea-work and configured UUID; root-disk substitution stops.
read -r MOUNT_TARGET MOUNT_ID EXTRA <<< "$(findmnt -n -o TARGET,UUID -T /mnt/ikea-work)"
test "$MOUNT_TARGET" = /mnt/ikea-work
test "$MOUNT_ID" = "$EXP02_VOLUME_UUID"
test -z "$EXTRA"
test -f /mnt/ikea-work/ops/env.sh && test ! -L /mnt/ikea-work/ops/env.sh
source /mnt/ikea-work/ops/env.sh
: "${EXP:?original host experiment required}" "${OPS:?configured operations required}"
test "$OPS" = /mnt/ikea-work/ops
PY="$EXP/.venv/bin/python"
test -x "$PY"
findmnt -T "$EXP" -o TARGET,SOURCE,UUID
findmnt -T "$OPS" -o TARGET,SOURCE,UUID
findmnt -T "$EXP/.venv" -o TARGET,SOURCE,UUID
```

Require original EXP, OPS, venv and caches physically on that registered volume, absolute non-symlink paths, and physically distinct original EXP/OPS. Keep the configured original EXP; do not repoint it or copy a venv/package. Require the new `$EXP/replication-final-code-v1`, `$EXP/runs/replication-final-code-v1` and `$OPS/replication-final-code-v1` to be absent. Any existing/ambiguous destination or reservation stops; do not delete it to bypass the one-shot gate. Leave every old deployment/reservation/run intact.

The paid supervisor requires exactly one **idle NVIDIA A100 80GB PCIe, 81920 MiB, driver 570.195.03**, zero compute processes, zero GPU utilization and at most 64 MiB already used. It refuses a stale/foreign `llama-server` or an occupied localhost port 8080; it never attaches to or kills someone else's server. It nonblockingly acquires the installed runtime's `/tmp/exp02-gpu.lock` and refuses contention. Inspect `nvidia-smi` and available disk/time headroom before dispatch. The cached pinned Qwen tokenizer/revision and Q8 GGUF must already exist; no network/cache population is allowed.

`tools/llama_cpp_build.json` is **host-specific**. Its absolute binary paths/flags may differ bytewise from the controller. Do not overwrite it or demand controller-byte equality: bind its pinned commit, validate the actual local binary version, cached GGUF hash, live server commit/model/slots and actual GPU. The installed frozen manifest and live checks fix the Q8 identity, Qwen revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, eight slots with 16384 context each, and the protocol generation recipe. No quantization, hardware, context, sampler or OOM fallback is permitted.

## Verified transfer and create-only install

Transfer **only the new handoff archive**, by the separately approved channel, into a **new** `$OPS/transfer-replication-final-code-v1/handoff.tar.gz`. Supply all five independent pins from the controller record, not the host file. Never transfer a whole experiment/run/package or overlay old files.

Before that approved transfer, create its destination exclusively with `mkdir -m 700 "$OPS/transfer-replication-final-code-v1"`; an existing directory stops the transfer rather than being reused.

The following stdlib bootstrap is independently reviewable. It authenticates and bounds the archive and every member, verifies the freeze, independently pins `release.py`, then writes only that one bootstrap executable into a fresh temporary directory. No transferred module is executed until these checks pass:

```bash
RUN=replication-final-code-v1
BUNDLE="$OPS/transfer-$RUN/handoff.tar.gz"
BOOT="$(mktemp -d "$OPS/bootstrap-$RUN-XXXXXXXX")"
"$PY" -I -B - "$BUNDLE" "$BOOT/release.py" "$ARCHIVE_SHA256" \
  "$RELEASE_SHA256" "$RELEASE_PY_SHA256" "$DATASET_SHA256" <<'PY'
import gzip, hashlib, io, json, os, re, sys, tarfile
from pathlib import Path
bundle, destination, transport, seal, executable, dataset = sys.argv[1:]
run = 'replication-final-code-v1'
stage = {'PROTOCOL.md','analysis_plan.py','prepare.py','checkpoint_x.py','release.py','launch.sh','HANDOFF.md'}
public = {'roster.json','public_problems.jsonl','dataset.json'}
known = {f'{run}/{x}' for x in stage} | {f'runs/{run}/{x}' for x in public}
control = f'{run}/freeze.json'
def check(condition, message):
    if not condition:
        raise SystemExit(message)
def pairs(items):
    value = {}
    for key, item in items:
        check(key not in value, 'Duplicate JSON key')
        value[key] = item
    return value
for pin in (transport, seal, executable, dataset):
    check(re.fullmatch('[0-9a-f]{64}', pin) is not None, 'Independent SHA-256 required')
path = Path(bundle)
check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 32*1024*1024, 'Unsafe/oversize bundle')
raw = path.read_bytes()
check(hashlib.sha256(raw).hexdigest() == transport, 'Archive SHA-256 mismatch')
with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
    expanded = stream.read(65*1024*1024 + 1)
check(len(expanded) <= 65*1024*1024, 'Decompression bound exceeded')
contents = {}
with tarfile.open(fileobj=io.BytesIO(expanded), mode='r:') as archive:
    for member in archive:
        check(member.name in known | {control} and member.name not in contents, 'Unexpected/duplicate path')
        check(member.type == tarfile.REGTYPE and not member.linkname and not member.issparse()
              and not member.pax_headers and 0 <= member.size <= 32*1024*1024, 'Unsafe type/size')
        check(member.mode == (0o755 if member.name == f'{run}/launch.sh' else 0o644)
              and member.uid == member.gid == member.mtime == 0
              and not member.uname and not member.gname, 'Unexpected member metadata')
        with archive.extractfile(member) as stream:
            contents[member.name] = stream.read()
check(set(contents) == known | {control}, 'Require exactly eleven regular members')
check(hashlib.sha256(contents[control]).hexdigest() == seal, 'Freeze SHA-256 mismatch')
freeze = json.loads(contents[control], object_pairs_hook=pairs)
check(set(freeze['files']) == known, 'Wrong ten-member payload whitelist')
for name in known:
    entry, value = freeze['files'][name], contents[name]
    check(entry['size'] == len(value) and entry['sha256'] == hashlib.sha256(value).hexdigest(), 'Payload hash/size mismatch')
check(hashlib.sha256(contents[f'runs/{run}/dataset.json']).hexdigest() == dataset, 'Dataset SHA-256 mismatch')
value = contents[f'{run}/release.py']
check(hashlib.sha256(value).hexdigest() == executable, 'Independent release.py SHA-256 mismatch')
with open(destination, 'xb') as stream:
    stream.write(value)
    stream.flush()
    os.fsync(stream.fileno())
PY
"$PY" -I -B "$BOOT/release.py" --install --root "$EXP" --archive "$BUNDLE" \
  --expect-release-sha256 "$RELEASE_SHA256" --expect-archive-sha256 "$ARCHIVE_SHA256" \
  --expect-sha256 "$DATASET_SHA256"
rm -- "$BOOT/release.py"
rmdir -- "$BOOT"
printf '%s  %s\n' "$LAUNCH_SHA256" "$EXP/$RUN/launch.sh" | sha256sum -c -
bash "$EXP/$RUN/launch.sh" --check "$RELEASE_SHA256" "$DATASET_SHA256"
```

The installer rechecks the canonical archive and all payloads, the exact existing dependency inventory/hashes, pinned interpreter and actual installed versions **before importing any study code or creating either destination**. It creates only NEW stage and NEW run directories, exclusively, then writes the allowlisted files. A partial install is retained and refused thereafter; no rollback deletes evidence. Runtime/src/weights/build metadata/old paths are never modified. Do not launch if bootstrap/install/offline check fails.

## One detached paid job, only after explicit approval

With enough remaining authorized wall time/all-in budget, invoke exactly once:

```bash
bash "$EXP/replication-final-code-v1/launch.sh" --launch "$RELEASE_SHA256" "$DATASET_SHA256"
```

The launcher independently authenticates freeze and executable bytes, verifies the installed dependencies, validates the registered mount/configured original EXP/OPS/venv, and exclusively claims `$OPS/replication-final-code-v1` mode 0700. Its owner-specific private socket is `$OPS/replication-final-code-v1/tmux.sock`, not a shared/default tmux server. A boot/token/path-bound handshake confirms detached supervisor startup. Any failed/uncertain dispatch remains spent. No deletion/resubmission, retry, resume, automatic B, grade or score is permitted.

The supervisor retains a real pane PTY descriptor for its entire lifetime **before redirecting standard descriptors**, so laptop disconnect does not close the last pane handle. It is a Linux child subreaper: server/client process groups and reparented/session-escaped descendants remain owned. ONE monotonic deadline starts at reservation and includes detached startup, read-only check, idle hardware/model/live-server preflight, `checkpoint_x.py --build`, and `checkpoint_x.py --verify-complete`, all under the explicit controller dataset pin. The checkpoint exclusively creates its own `attempt.json`; the launcher does not precreate or reuse it. Server loss, timeout, interruption, nonzero client exit or verification failure triggers bounded termination of the owned complete process tree and no export. Do not run anything else on that GPU. A private tmux loss signals the supervisor; the timeout never creates provider stop authority.

Read `$OPS/replication-final-code-v1/status.json` and retained `run.log`/`server.log` for operational diagnosis. A terminal `status=verified, exit_code=0` and `export-allowlist.json` are both required for normal export. Logs stay on the mounted host and are not scientific return data. On failure preserve evidence, terminate any demonstrably owned survivor, stop paid compute safely, and obtain a new separately versioned decision; never debug/retry under an exhausted reservation or spend envelope.

## Export exactly five output files and three minimal controls

The only run outputs authorized to leave the host are:

1. `runs/replication-final-code-v1/attempt.json`
2. `runs/replication-final-code-v1/server_props-qwen.json`
3. `runs/replication-final-code-v1/generation_identity-qwen.json`
4. `runs/replication-final-code-v1/transcripts.jsonl`
5. `runs/replication-final-code-v1/receipt.json`

The only additional operational controls are `ops/replication-final-code-v1/{reservation.json,status.json,export-allowlist.json}`. No logs, whole run/OPS copy, tokenizer/weights, private data, tests, old files, scoring or analysis artifacts. The three public inputs already exist immutably on the controller and are **not re-exported from the host**. Completion receipts bind seven portable run files (the three public inputs plus the first four outputs); the export allowlist separately binds `receipt.json` itself.

Before exporting, authenticate installed bytes again and build a fresh eight-file transfer tree, checking hashes and terminal identities:

```bash
"$PY" -I -B "$EXP/$RUN/release.py" --verify-installed --root "$EXP" \
  --expect-release-sha256 "$RELEASE_SHA256" --expect-sha256 "$DATASET_SHA256"
EXPORT="$OPS/export-$RUN-${RELEASE_SHA256:0:12}"
"$PY" -I -B - "$EXP" "$OPS" "$EXPORT" "$RELEASE_SHA256" "$DATASET_SHA256" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path
exp, ops, destination = map(Path, sys.argv[1:4])
seal, dataset = sys.argv[4:]
run = 'replication-final-code-v1'
outputs = ('attempt.json','server_props-qwen.json','generation_identity-qwen.json','transcripts.jsonl','receipt.json')
controls = ('reservation.json','status.json','export-allowlist.json')
def check(condition, message):
    if not condition:
        raise SystemExit(message)
def safe(path):
    check(not any(x.is_symlink() for x in (path, *path.parents)), 'Symlink source/destination')
    return path
def sha(path):
    with safe(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def read(path):
    return json.loads(safe(path).read_bytes())
operation, root = ops/run, exp/'runs'/run
reservation, status, allowlist = [read(operation/name) for name in controls]
for value in (reservation,status,allowlist):
    check(value['run_id']==run and value['release_sha256']==seal and value['dataset_sha256']==dataset
          and value['token']==reservation['token'], 'OPS identity mismatch')
check(status['status']=='verified' and status['exit_code']==0 and allowlist['status']=='verified', 'Not verified terminal success')
check(allowlist['files']==[{'path':f'runs/{run}/{name}','sha256':sha(root/name)} for name in outputs], 'Five-file allowlist mismatch')
receipt = read(root/'receipt.json')
check(receipt['status']=='complete' and receipt['n_complete']==59 and receipt['binding']['dataset_sha256']==dataset, 'Receipt mismatch')
for name in outputs[:-1]:
    check(receipt['artifacts_sha256'][name]==sha(root/name), 'Receipt artifact mismatch')
safe(destination).mkdir(mode=0o700)
for prefix, source, names in (('runs',root,outputs),('ops',operation,controls)):
    target = destination/prefix/run
    target.mkdir(parents=True,mode=0o700)
    for name in names:
        with safe(source/name).open('rb') as incoming, (target/name).open('xb') as outgoing:
            shutil.copyfileobj(incoming,outgoing)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        check(sha(source/name)==sha(target/name), 'Copy hash mismatch')
print('Exported exactly five output files plus three OPS controls; no whole run copy')
PY
```

Transfer only these eight named files preserving the `runs/` and `ops/` relative paths into a **new clean controller verification directory**. Never copy over the original controller run or copy an entire host run/OPS directory. Host hashes are transfer checks, not scientific trust anchors. If a failed run requires forensic return, obtain a separate allowlist decision; do not expand the success export automatically.

On the controller, reconstruct the three public files from the controller's authenticated originals, create-only, then independently verify the returned eight-file run and minimal controls:

```bash
# VERIFY is a new receive directory containing only the eight permitted return files.
PY="$CONTROLLER_ROOT/.venv/bin/python"
"$PY" -I -B - "$CONTROLLER_ROOT" "$VERIFY" <<'PY'
from pathlib import Path
import shutil, sys
root, target = map(Path,sys.argv[1:])
run = 'replication-final-code-v1'
for name in ('roster.json','public_problems.jsonl','dataset.json'):
    with (root/'runs'/run/name).open('rb') as incoming, (target/'runs'/run/name).open('xb') as outgoing:
        shutil.copyfileobj(incoming,outgoing)
PY
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 USE_TORCH=0 USE_TF=0 USE_FLAX=0
"$PY" -I -B "$CONTROLLER_ROOT/$RUN/release.py" --verify-export --root "$CONTROLLER_ROOT" \
  --export-root "$VERIFY" --expect-release-sha256 "$RELEASE_SHA256" --expect-sha256 "$DATASET_SHA256"
"$PY" -I -B "$CONTROLLER_ROOT/$RUN/checkpoint_x.py" --verify-complete \
  --root "$VERIFY/runs/$RUN" --expect-sha256 "$DATASET_SHA256"
```

The final checkpoint rechecks every transcript/problem/receipt binding with the pinned locally cached tokenizer; **no model weights, GPU, server, sandbox, hidden tests or grading**. Never repair or discard a torn row, substitute problems, narrow the cohort or regenerate a failed trial. Preserve the clean return tree and independently held controller pins. Failed verification is not permission to retry or continue.

Finally confirm no surviving owned model/job process; flush and preserve the mounted evidence. Safely unmount/detach only when appropriate and the export is secure, then explicitly stop/release or hibernate via the provider under the separate authorization and confirm the actual provider lifecycle/meter state. **Export, tmux completion, watchdog cleanup and unmounting do not stop billing.** If verification cannot finish within the authorized envelope, stop paid compute safely and preserve the persistent-volume evidence for later offline recovery; do not leave the meter running while debugging.
