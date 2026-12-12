# Ministral calibration: offline controller handoff

This prepares an **eight-diagnostic, zero-science** handoff. It authorizes no
connection, allocation, transfer, download, GPU probe, tensor loading or inference.
No GPU calibration has been established by this handoff. Frozen ancestors remain
unchanged. This guide and `test_launch.py` are controller-only, not payload members.

## Prepare and retain independent pins

From the experiment root `$EXP`, use its existing trusted Python 3.13.13 venv and
offline pinned tokenizer metadata. Preserve `HF_HOME` and `HF_HUB_CACHE`. Do not
install packages or download anything. Controller-only preparation authenticates:

- `ministral-full-transfer-v1/freeze.json` SHA-256
  `993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad`,
  and its original audit, compatibility and context files.
- The existing cached Hugging Face tree at
  `trees/f6fae9795746f63c9be8344932f01275f3c63734.json`, SHA-256
  `18b3acaad7413d747645d83d87238d43847c23f9d85cfb241d705eae492dd27d`.
  This authenticates original file sizes and genuine **LFS SHA-256** content
  commitments, not the distinct Xet hashes. No shard bytes are read by prepare.
- This stage's five sources and the exact runtime/tokenizer metadata/code pins.

Prepare once, or use an already existing empty disposable mirror for rehearsal:

```sh
cd "$EXP"
.venv/bin/python -I -B ministral-calibration-v1/release.py --prepare --root "$EXP"
# Alternative, non-publishing controller rehearsal:
.venv/bin/python -I -B ministral-calibration-v1/release.py --prepare --root "$EXP" \
  --output-root "$EXISTING_EMPTY_MIRROR"
```

Do not run both against the same destination. Existing or partial publication is
refused, not repaired or resumed. Preparation seals a disposable package and runs
its real CPU metadata/encoding check before publishing; `freeze.json` is last.
The stage directory contains `handoff.tar.gz`, `release-receipt.json` and the
payload. Record these receipt fields through an independently trusted channel:

- `stage_sha256` as `$STAGE_SHA256`;
- `archive_sha256` as `$ARCHIVE_SHA256`;
- `external_bootstrap_source_sha256` as `$RELEASE_SHA256`.

The receipt reports `payload_members:9`, the parent pin, `scientific_forwards:0`,
`paid_execution_authorized:false` and `inference_performed:false`. These are
preparation facts, not measured GPU readiness. SHA-256 pins need authenticated
transfer; a receipt delivered alongside an untrusted archive is not its own trust
anchor.

The archive contains exactly nine regular members, all below
`ministral-calibration-v1/`:

- Sources: `release.py`, `weights.py`, `backend.py`, `checkpoint.py`, `launch.sh`.
- Data: `plan.json`, `weight-manifest.json`, `runtime-policy.json`.
- Commit marker: `freeze.json`.

`launch.sh` is 0755; every other member is 0644. `runtime-policy.json` is the
parent's byte-identical compatibility policy. No ancestor tree, old study table,
scientific panel, tests, guide, host environment, tokenizer or model is deployed
or archived. The runtime needs **no external tracked repository files**. Parent
files and the cached hub tree are needed only on the controller for preparation.

## Separate public install and CPU check

A future separately authorized deployment may transfer only this archive and an
independently authenticated copy of the controller's `release.py`, named
`$TRUSTED_RELEASE`. No transfer is performed by these commands. The destination
`$PUBLIC_ROOT` is an existing public root on the approved persistent volume; the
correct existing venv and pinned cache are external prerequisites, not contents
to copy from the archive. Preserve the original host `$EXP` and `$OPS` environment;
`$EXP` need not be replaced by `$PUBLIC_ROOT`.

Authenticate the separate installer before executing it:

```sh
printf '%s  %s\n' "$RELEASE_SHA256" "$TRUSTED_RELEASE" | sha256sum --check --status
"$PINNED_PYTHON" -I -B "$TRUSTED_RELEASE" --install "$ARCHIVE" \
  --root "$PUBLIC_ROOT" --expect-stage-sha256 "$STAGE_SHA256" \
  --expect-archive-sha256 "$ARCHIVE_SHA256"
"$PINNED_PYTHON" -I -B "$TRUSTED_RELEASE" --verify --root "$PUBLIC_ROOT" \
  --expect-stage-sha256 "$STAGE_SHA256"
"$PINNED_PYTHON" -I -B "$PUBLIC_ROOT/ministral-calibration-v1/launch.sh" \
  --check --expect-stage-sha256 "$STAGE_SHA256"
```

Stop after any failure. Installation authenticates exact canonical archive
inventory, regular files, paths, modes, sizes and hashes before executing any
extracted source; it publishes freeze last. Identical installed releases may be
verified, but partial/tampered installs are never repaired. `--verify` is portable
payload-only authentication. `--check` additionally verifies installed runtime
source/version pins, local config/index and tokenizer bytes, and actually encodes
all eight cases. It needs the numerical libraries' installed metadata/source and
tokenizer cache, **not parent files, the cached hub tree, shards, real torch import
or a GPU**. Its `paid_execution_authorized:false` is not a launch permission.

The pinned model is `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision
`f6fae9795746f63c9be8344932f01275f3c63734`. Policy pins Python 3.13.13,
transformers 5.20.2, torch 2.11.0+cu128, tokenizers 0.23.3, safetensors 0.8.0,
numpy 2.5.4 and huggingface-hub 2.2.0, as well as actual runtime source bytes and
the tokenizer's frozen date-bound template. Do not substitute a newer revision,
current-date template, model conversion or automatically fetched package.

A real run needs the original indexed shards already present in that snapshot.
Every original shard size and LFS SHA-256 is checked before **any** tensor load;
open verified descriptors remain held through scoring and change detection.
Historical remote setup excluded `consolidated.safetensors` but requested the
indexed original snapshot; **recent remote presence has not been verified**.
If required weights are absent, do not download them or leave the VM idling.
Use an existing authorized local offline transfer in a **separate** operation,
with its own explicit approval, accounting and stop headroom, or arrange explicitly
approved hibernation. This package neither supplies nor authenticates permission
for that transfer and performs no implicit hibernation.

## Exact calibration and future approval

The immutable order is:

1. Four synthetic Add-one cases: AB `cur_first`, AB `alt_first`, BA `cur_first`,
   BA `alt_first`; required SWITCH letters **B, A, A, B**, each probability >=0.9.
2. The actual selected longest BA `neutral_full` context, problem `3411`, `s16`,
   `cur_first`, then `alt_first`: **14,330 tokens each**.
3. The same two longest cases again; both raw A/B log-probability drifts must be
   <=`1e-5` against their first measurements.

Exactly eight real forwards, all non-scientific; duplicate cases are not skipped.
The numerical oracle reuses only the first synthetic case's existing hidden row,
not another model forward. No Qwen bridge, study-row preference gate, science mode, scientific
scores, whole-panel deployment, retry, extension or automatic next stage exists.

Only a **future explicitly approved session** on the approved A100 80GB PCIe may
run. The real runtime records its actual BF16 SDPA/IEEE-FP32 full-vocabulary last-row
head regime, weight receipt, finite A/B values, memory/timing and thermal evidence.
It must not silently fall back to quadratic math attention. The checkpoint owns
the existing persistent `/tmp/exp02-gpu.lock` for the entire real operation. Do not
remove, replace or manually acquire that lock to bypass another process; killing
the owned process releases its file lock, but the lock file remains. Thermal or
numerical failure stops the attempt and preserves only actual available evidence.
Passing this calibration alone grants no science approval; any future scientific
work requires its own authorization and same-session regime/gate recheck.

Planning **only**, if correct weights/resources are resident: allow **15-30 minutes
warm allocation**, approximately **$0.36-$0.72 at the prior combined observed
$1.4360748/hour (about $1.44/hour) GPU+volume+IP rate**. The last A100 GPU-only
rate was **$1.41/hour**; freshly verify all actual rates. This is neither a measured
duration nor guaranteed throughput. A fresh **$1.50 all-in cap** is suggested, not
approved, and can be insufficient for prior accrual, storage, IP or other charges.
The actual fresh approval must cover every rate and all accrual through the
absolute provider-stop deadline; do not invent zero accrual or reuse an old
host/rate approval.

Create the approval through the trusted controller, using the complete strict
schema printed by `launch.sh --help`. Bind the exact stage pin, deployment root,
hostname, boot ID, machine-ID digest, trusted venv Python, actual persistent mount
source/filesystem, `HF_HOME`, `HF_HUB_CACHE`, actual rates/evidence, and named export
and provider-stop owners. The allocation fields are **exact JSON integers**:

```json
{"authorized_scientific_cells":0,"authorized_diagnostic_forwards":8}
```

The approval is fresh (expires within ten minutes of signing). The whole job is
**at most 35 minutes**, including **three minutes cleanup/export** and a separate
**four-minute CPU verifier**; its deadline is **at least ten minutes before**
provider stop. CPU preflight also has a four-minute limit. Both wall and monotonic
sub-deadlines are enforced. Projection includes GPU, volume, IP and other rates
from the true accounting timestamp through provider stop, plus already-accrued
charges; no rolling deadline, reset accounting or cap extension.

## One irreversible dispatch, archive and verify

Only after that separate explicit approval, invoke once:

```sh
"$PINNED_PYTHON" -I -B "$PUBLIC_ROOT/ministral-calibration-v1/launch.sh" \
  --launch --expect-stage-sha256 "$STAGE_SHA256" --approval "$ABS_FRESH_APPROVAL"
```

The permanent reservation is `$OPS/ministral-calibration-v1/`; the output is
`$PUBLIC_ROOT/runs/ministral-calibration-v1/`. A failed/uncertain dispatch spends
that reservation permanently. **Never delete it, repeat launch, resume, invoke
checkpoint manually or fabricate an archive/receipt.** A token environment alone
cannot authorize compute: `authorize_checkpoint` verifies the exact output,
authenticated approval/reservation/boot, actual host, live worker/watchdog ancestry
and remaining sub-deadline before real torch/model work.

The returned dispatch JSON prints the private tmux socket/session, deadline,
operation and archive paths. The real detached tmux job survives submitter/SSH
loss, not host loss. Follow only that operation's `status.json` and `run.log`;
if needed attach using the **printed** socket and session:

```sh
tmux -S "$PRINTED_TMUX_SOCKET" attach-session -t "$PRINTED_TMUX_SESSION"
```

The watchdog is a subreaper and cleans owned descendants, including double-forked
and `setsid` children, before allowlisted export. It does not remove the persistent
GPU lock file. A stopped/failed/thermal/timeout attempt is not retry permission.
The watchdog exports actual available partial evidence when possible; interrupted
host/export loss may leave no archive. Never manufacture missing output.

Copy **only** the operation's `public-export.tar` and `archive.json`, not recursive
`runs/`, `ops/`, caches, old study tables, tokenizer or model files. Record the
transfer's raw archive digest independently. Check it against `archive.json`'s
`sha256` and `size`; pin the transfer record before unpacking into a new empty
controller directory. The archive contains `export-manifest.json`,
`public-output.sha256`, allowlisted `ops-*` receipts, and the flat directory:

```text
calibration/start.json
calibration/identity.json
calibration/attempts.jsonl
calibration/diagnostics.json
calibration/receipt.json
```

Success contains exactly those five calibration files; failed attempts may omit
any not produced and may include `calibration/failure.json`. There is never a
`scores.jsonl`, science table or model/tokenizer archive. `receipt.json` exists
only if the checkpoint actually wrote it. The manifest's
`missing_calibration_files` records missing evidence, not a repaired result.

On the controller, retain the original independent approval and trusted installed
payload/Python/tokenizer metadata for CPU replay:

```sh
"$PINNED_PYTHON" -I -B "$CONTROLLER_PUBLIC_ROOT/ministral-calibration-v1/launch.sh" \
  --verify-export --expect-stage-sha256 "$STAGE_SHA256" \
  --approval "$ABS_ORIGINAL_APPROVAL" --export-root "$ABS_UNPACKED_EXPORT" \
  > "$CONTROLLER_VERIFY_RECEIPT"
```

This verifies exact flat inventories and hashes, original approval/reservation,
process authorization, accounting/deadlines and cleanup/exit evidence. Complete
exports additionally replay the authenticated CPU preflight and portable complete
verifier, compare captured `ops-check.json`/`ops-verify.json` **bytes** to replay,
and require `ops-run.json` **bytes** to equal the actual calibration receipt.
Rehashed extra files, mismatched authorization and forged success are refused.

`verified-complete` means **`calibration_complete:true` and
`scientific_complete:false`**, never scientific completion. `verified-partial`
means **both false**, preserves actual evidence and cleanup status, and is not
permission to rerun. Mirror the archive, transfer digest, archive receipt,
original approval and controller verification durably before provider stop.

**Billing continues after GPU cleanup, tmux completion and every receipt.** The
named lifecycle owner must explicitly stop/release the allocation, or perform a
separately approved hibernation, by `provider_stop_by_unix`, and confirm persistent
volume/IP/billing disposition. No command here performs or proves provider
shutdown; no hibernation or scientific follow-on is implicit.
