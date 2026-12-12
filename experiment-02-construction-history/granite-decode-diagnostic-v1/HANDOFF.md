# Short Granite decode diagnostic — separate engineering handoff

**Offline preparation only. No approval, VM resume, network request, weight access or GPU run is authorized by this package.** The owner has hibernated the VM. Do not resume it without a new, explicit diagnostic-only approval. Frozen Granite calibration v1, its failed 0.25 cache gate, and all scientific claims remain unchanged.

This is only the exact v1 `native.py` short synthetic preflight case: render `quiet stones rest beside a river.\n` with its frozen chat template, repeat the rendered IDs and truncate to **32 prefix IDs**, then force **four continuation IDs** `[22290, 376, 5783, 6109]`. Five positions are recorded, including the initial prefix. There is no sampling, qualification, long-context exercise, behavioral input, study data or live-study launch. It must never call the v1 controller, ledger, `preflight()` or `draw()`. No blind assessor is needed for synthetic logits.

The diagnostic records adapter cached, upstream cached, adapter full-prefix and upstream full-prefix logits at each position. `engine.verify()` recomputes numerical evidence on CPU; verification is not a passing calibration gate. The frozen 0.25 threshold is reported, not loosened. A failed numerical comparison is useful diagnostic evidence, not permission to proceed with a study. Any later engineering decision or study requires a separate design and approval.

## 1. Release and CPU-only rehearsal

The release manifest contains **exactly** these files, not tests, original study files, inputs or a model:

```
engine.py
run.py
HANDOFF.md
```

After implementation and review, the release custodian generates (not during a live run):

```sh
cd experiment-02-construction-history/granite-decode-diagnostic-v1
sha256sum engine.py run.py HANDOFF.md > SHA256SUMS
sha256sum SHA256SUMS
```

Record the resulting manifest hash independently, outside the deployment and returned bundle. Ship only those three files and `SHA256SUMS` into a new real directory on the approved volume, for example:

```
/mnt/ikea-work/ops/granite-decode-diagnostic-v1/code
```

The live launcher rejects extra deployment entries (including tests and `__pycache__`). Before executing transferred code, the operator must authenticate the manifest against the independent pin, and then the three files:

```sh
cd /mnt/ikea-work/ops/granite-decode-diagnostic-v1/code
printf '%s  SHA256SUMS\n' "$MANIFEST_SHA256" | sha256sum -c -
sha256sum -c SHA256SUMS
```

Use the existing project `.venv`; do not install or download anything. On the workstation, the authenticated public stage is already available at `experiment-02-construction-history/granite-calibration-v1-release/stage`. From the repository root:

```sh
PY=experiment-02-construction-history/.venv/bin/python
D=experiment-02-construction-history/granite-decode-diagnostic-v1
STAGE="$(realpath experiment-02-construction-history/granite-calibration-v1-release/stage)"
"$PY" -I -B "$D/run.py" rehearse --stage "$STAGE"
```

This authenticates `native.py`, its model lock and public tokenizer metadata and emits the exact case JSON. It does not import Torch, inspect CUDA, open weights or contact a network. Rehearsal is tokenizer-only; it does not verify official model physics. A local tiny real-HF CPU model test and explicitly synthetic numerical fixtures exercise the engineering separately. Fixtures are not official-model observations and must never be submitted as a live return.

Integration checks (CPU, no official weights; run by the integrator, not live):

```sh
"$PY" -I -B -m pytest -q "$D/test_run.py" "$D/test_engine.py"
```

## 2. Fresh approval after an independently authorized resume

Recommend **$0.50 all-in at $1.50/hour**, including boot, this one attempt, cleanup, unmount and provider-confirmed hibernation. Record actual accrued spend at the exact resume UTC; the runtime charges elapsed time from that resume in addition to that amount. A 300-second **hard** worker bound leaves boot and cleanup headroom; the final five seconds are the TERM-to-KILL grace, not extra time. Reserve at least 120 seconds for cleanup/unmount/hibernate. Provider billing does not stop merely because files were copied or the filesystem was unmounted.

Admission requires the **entire fixed 300-second worker window plus the cleanup reserve** to fit before the one-use claim is created. This is checked again after slow prelaunch work. Even a one-second shortfall is denied with the claim unused; there is no shortened six-second or tens-of-seconds attempt. The provider billing-stop deadline itself must fit `resume_utc + (cap - accrued_spend) / 1.50 hours`. This deadline covers failed/partial attempts and cleanup too. Do not raise the cap, change the rate, reuse an old approval, or silently retry to make a window fit. If boot or preflight leaves too little time, stop and hibernate without consuming the claim. After admission, startup and four-shard payload hashing consume the original fixed window; the remaining GNU timeout is never extended. No downloads, replacement shards or partial retries are permitted.

The independent operator must obtain current host/mount/interpreter/GPU facts, a real supervised tmux session ID, resume time and accounting from the provider. The old operation approval is a path/identity reference only, **not** an authorization. The expected identities are:

- Supply the independently pinned host name as `EXP02_HOSTNAME` and exact `/etc/machine-id` bytes SHA-256 as `EXP02_MACHINE_SHA256`. Original infrastructure identities are not redistributed.
- Physical `NVIDIA A100 80GB PCIe`; independently inventory and pin its **current canonical GPU UUID after resume**. Hibernation may change the allocation: never reuse the prior operation's UUID. The launcher has no automatic device selection or UUID fallback. There must be no compute processes and at most 64 MiB used before launch.
- Mount `/mnt/ikea-work`, ext4; supply its independently pinned volume UUID as `EXP02_VOLUME_UUID` and pin its real current block-device source too.
- Python `/mnt/ikea-work/ikea-effect/experiment-02-construction-history/.venv/bin/python`; supply its independently pinned absolute resolved interpreter path as `EXP02_PYTHON_REAL`.
- Existing stage `/mnt/ikea-work/ops/granite-calibration-v1-20261211T0419Z/install/stage`; only authenticated `native.py` and model metadata are used from it.
- Existing cache `/mnt/ikea-work/ops/granite-3.3-8b-51dd4bc2-weights`; exactly four official shards, no other entries.
- `native.py` SHA-256 `801c5168b02dbb00946ee6ef57ac6367bc5a571fe7dda7daaea3ea35b3eab22a`; model-lock SHA-256 `992bb735f00c4a724e4b68665f29bd6b3d1f17ce74b17ec93ea05c37591a0d9d`; model revision `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`.

Export all four operator-supplied variables before invoking this source, including copied-return verification. Missing or malformed configuration is denied; no default identity or automatic discovery substitutes for the independent pins. Keep configuration with the private approval, not in this repository.

Fresh operator preflight, inside the supervised tmux session (these commands are instructions for a future approved operation, not commands to run now):

```sh
hostname
timedatectl show --property=NTPSynchronized --value  # must be yes; no unsynchronized-clock bypass
sha256sum /etc/machine-id
findmnt --json --mountpoint /mnt/ikea-work --output TARGET,SOURCE,FSTYPE,UUID
readlink -f /mnt/ikea-work/ikea-effect/experiment-02-construction-history/.venv/bin/python
tmux display-message -p '#{session_id}'
nvidia-smi --query-gpu=uuid,name,temperature.gpu,memory.used,memory.total --format=csv,noheader,nounits
# Independently select and approve the exact current A100 UUID from that inventory.
# Set GPU_UUID to that pinned value, never to a value inferred by the launcher.
nvidia-smi --id="$GPU_UUID" --query-compute-apps=pid --format=csv,noheader,nounits
```

Create a new approval **outside the returned bundle**, on the custodian workstation, with actual values from that preflight and explicit owner approval. All fields below are required; unknown fields and any alternative study/input paths are rejected. Replace every angle-bracket value. Timestamps use `YYYY-MM-DDTHH:MM:SSZ`; approval must be active at launch, and its creation must follow the independently recorded resume. `resume_utc <= created_utc <= not_before_utc < expires_utc <= kill_utc <= provider_deadline_utc`. The funded 300-second window plus cleanup must fit from the admitted launch start; the worker and copied-return verifier use that original start, never a new window from worker startup. Pin a distinct run ID, for example `granite-decode-diagnostic-v1-20261211T070000Z-d1`; do not reuse the example.

```json
{
  "schema": "granite-decode-diagnostic-approval-v1",
  "mode": "synthetic-decode-diagnostic-only",
  "run_id": "<fresh diagnostic run ID>",
  "created_utc": "<actual approval UTC>",
  "not_before_utc": "<actual approval UTC>",
  "expires_utc": "<latest worker plus cleanup cutoff UTC>",
  "code_manifest_sha256": "<independently recorded SHA256SUMS hash>",
  "host": {
    "hostname": "<independently pinned EXP02_HOSTNAME>",
    "machine_id_sha256": "<independently pinned EXP02_MACHINE_SHA256>",
    "gpu_uuid": "<independently inventoried current canonical GPU-UUID>",
    "gpu_name": "NVIDIA A100 80GB PCIe",
    "mount": {
      "target": "/mnt/ikea-work",
      "source": "<actual verified /dev/... source>",
      "fstype": "ext4",
      "uuid": "<independently pinned EXP02_VOLUME_UUID>"
    }
  },
  "paths": {
    "stage": "/mnt/ikea-work/ops/granite-calibration-v1-20261211T0419Z/install/stage",
    "weight_dir": "/mnt/ikea-work/ops/granite-3.3-8b-51dd4bc2-weights",
    "python": "/mnt/ikea-work/ikea-effect/experiment-02-construction-history/.venv/bin/python",
    "python_realpath": "<independently pinned EXP02_PYTHON_REAL>",
    "run_dir": "/mnt/ikea-work/ops/granite-decode-diagnostic-v1/<same fresh diagnostic run ID>"
  },
  "budget": {
    "currency": "USD",
    "all_in_hourly_rate": 1.50,
    "cap": 0.50,
    "accrued_spend": "<number: actual USD already accrued at resume>",
    "resume_utc": "<actual provider resume UTC>"
  },
  "limits": {
    "worker_wall_seconds": 300,
    "cleanup_reserve_seconds": 120,
    "kill_utc": "<operator stop deadline UTC>",
    "provider_deadline_utc": "<provider stop deadline UTC>",
    "max_gpu_temperature_c": 83,
    "min_free_disk_bytes": 5368709120
  },
  "supervision": {
    "operator": "<accountable operator name>",
    "provider_stop_owner": "<account owner able to hibernate through console>",
    "tmux_session_id": "<actual tmux session ID, e.g. $0>",
    "disconnect_safe": true
  }
}
```

`accrued_spend` must be a JSON **number**, not the placeholder string. Do not copy timestamps, accounting or tmux identifiers from a prior run. Record the exact approval-file SHA-256 independently before transfer; pass that external pin, not one read from a colocated file. The manifest pin in approval must equal the independently recorded release pin. Retain the original approval for later workstation verification.

## 3. One bounded, supervised launch

After independent code/approval pin checks, inside the approved tmux session:

```sh
PY=/mnt/ikea-work/ikea-effect/experiment-02-construction-history/.venv/bin/python
CODE=/mnt/ikea-work/ops/granite-decode-diagnostic-v1/code
# Set RUN_ID, APPROVAL (absolute path), APPROVAL_SHA256 and MANIFEST_SHA256
# from the separately approved operation record, not from deployment/return files.
"$PY" -I -B "$CODE/run.py" launch \
  --approval "$APPROVAL" --approval-sha256 "$APPROVAL_SHA256" \
  --manifest-sha256 "$MANIFEST_SHA256" --run-id "$RUN_ID"
```

No installation, weight fetch or old controller call is part of this command. The existing native adapter retains its IEEE FP32, disabled TF32/autocast/reduced-precision reductions, BF16 body, FP32 head and Flash-only attention policy. Both initial and returned device identities must match the physical approved A100 UUID. CUDA is pinned to that UUID.
Conflicting inherited `USE_TORCH=0`, TensorFlow or Flax flags are denied before consuming the claim; live execution explicitly enables Torch and disables the other backends. UTC synchronization, cached shard names/types/sizes, installed runtime/source hashes and an unused output path are also checked before the claim. Only authenticated worker execution reads shard payloads.

The launcher holds the established cooperative per-GPU `flock` at `/tmp/behavioral-generation-gpu-<sha256(physical UUID)>.lock` (0600), and independently checks `nvidia-smi` idle. Noncooperating programs are not made safe by a lock: the operator must keep this GPU exclusive. The supervisor polls temperature and time. A separate GNU `/usr/bin/timeout --signal=TERM --kill-after=5s` process bounds the worker even if the Python supervisor hangs or disappears. Its soft deadline is shortened by five seconds so TERM plus KILL fits the approved hard bound, never more than 300 seconds. Do not invoke the internal `_worker` entry yourself; it requires the consumed claim and inherited GPU lock and creates its own exclusive start marker.

A single fixed claim is created exclusively at:

```
/mnt/ikea-work/ops/granite-decode-diagnostic-v1.one-use.claim
```

It is **separate from v1** and shared by all diagnostic run IDs. Changing the run ID does not permit another attempt. Never remove/reset it to retry, including after interruption, shard hashing timeout or a partial return. A new attempt would require a separately designed/released and explicitly authorized operation. No v1 ledger or custody file is modified.

Output is a new directory `/mnt/ikea-work/ops/granite-decode-diagnostic-v1/$RUN_ID`; no output is overwritten. `numerical/logits.f32le` is little-endian IEEE FP32, shape `(5, 4, 49159)`, step-major; path order is `adapter_cached`, `upstream_cached`, `adapter_full`, `upstream_full`. It must contain all five steps. An interruption retains partial artifacts and cannot produce a complete return. `evidence.json` is created only after all numerical steps; `completion.json` follows session closure; `return.json` is created last by the successful supervisor. A complete receipt binds byte hashes, run and approval identity, code manifest, authenticated source hashes, model revision/runtime, device and watchdog envelope. Missing receipts are failures, not fixtures to repair.

## 4. Independent return pin and CPU-only copied-return verification

On success, the supervised launcher prints `run_id`, `output_dir` and `return_sha256`. Record the return hash through the independently supervised console/operation record **before** transfer. It is a third independent pin, not a hash taken from the copied bundle or a sidecar fetched in the same transfer. If launch fails, retain its log and any partial output; do not synthesize receipts or retry.

Copy the complete run directory back without modifying it. It contains only synthetic logits, public model-lock/identity data, logs and receipts. No blind-assessor release is needed. On the workstation, use the locally authenticated release and original independently pinned approval:

```sh
PY=experiment-02-construction-history/.venv/bin/python
D=experiment-02-construction-history/granite-decode-diagnostic-v1
"$PY" -I -B "$D/run.py" verify \
  --output-dir "$COPIED_RETURN" --approval "$ORIGINAL_APPROVAL" \
  --approval-sha256 "$APPROVAL_SHA256" --manifest-sha256 "$MANIFEST_SHA256" \
  --return-sha256 "$INDEPENDENT_RETURN_SHA256" --run-id "$RUN_ID"
```

This command needs no VM, GPU, official weights, live authorization window or network. It authenticates local release code, rejects extra/missing/symlinked artifacts, checks every returned byte hash against the independent receipt pin, checks approval/run/source/model/device/time/budget bindings and invokes `engine.verify()` to recompute the full numerical evidence. A different fresh operation cannot be substituted just because its metrics look plausible. Success means an intact bound diagnostic, not successful calibration or new scientific evidence.

## 5. Stop, safely unmount, and confirm provider billing stop

The accountable operator remains present from resume through confirmed provider hibernation. Keep the independent provider deadline/alarm and console access; the worker watchdog cannot stop provider billing, repair a hung kernel or perform hibernation.

After the worker exits (or the independent hard bound has elapsed), inspect for remaining GPU processes. Preserve/copy complete or partial artifacts; never delete the fixed claim. Leave the mounted volume before unmounting. Stop only diagnostic processes you own; never kill unrelated users' jobs. Do not force or lazily unmount a busy filesystem.

```sh
nvidia-smi --id="$GPU_UUID" --query-compute-apps=pid --format=csv,noheader,nounits
cd /
sync
sudo fuser -vm /mnt/ikea-work   # inspect holders; a nonzero exit may simply mean no holders
sudo umount /mnt/ikea-work
# This must report no mounted filesystem, not a different covering filesystem:
if findmnt --mountpoint /mnt/ikea-work; then
  echo 'STILL MOUNTED: resolve holders safely before hibernation' >&2
else
  echo 'No filesystem mounted at /mnt/ikea-work'
fi
```

Only report unmounted after `umount` succeeds and the mountpoint check is empty. If busy, close known diagnostic shells/files and retry the unmount within the reserve; do not erase output or kill unrelated services. Then have the named account owner hibernate through the provider console, confirm the provider state/billing stop, and record actual total spend and stop UTC independently. If the reserve/deadline is threatened, prioritize the owner-controlled provider stop over further diagnostics. Unmount alone is not billing-stop confirmation.
