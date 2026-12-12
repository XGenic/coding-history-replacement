# Ministral FULL scoring: sealed offline handoff

This is an **offline artifact**, not permission to connect, allocate, transfer,
download, probe a GPU, read real tensors, execute science, spend or alter provider
lifecycle. No new scientific outcomes, Qwen outcomes or analysis are produced by
preparation. Frozen protocol/calibration stages and the verified calibration
operation remain unchanged. This guide and `test_launch.py` are controller-only.

## Prepare and retain independent pins

Use the existing trusted Python 3.13.13 environment and pinned offline tokenizer
metadata from the experiment root `$EXP`; preserve `HF_HOME` and `HF_HUB_CACHE`.
Do not install packages or download model/tokenizer artifacts. Preparation binds:

- Protocol `ministral-full-transfer-v1/freeze.json` SHA-256
  `993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad`.
- Calibration stage SHA-256
  `fc99bef6dc4cb7b905d24e6c0931200f693048a1dec3b799f349f4e5716f6f2c`.
- Verified calibration operation
  `ministral-calibration-v1-operation-20261210T040554Z`: public archive SHA-256
  `2634bc71a7f95694bd9818954f3789eeebd059b44ae4d8788039e1633ec7a378`,
  controller verifier SHA-256
  `874d45c76534a156dd329d7d89391fcb6b7ff3dd665af357c447d8e97c432b4d`,
  receipt SHA-256
  `0341551b96771fe1aa01a5e2da3c180923f14d2cdc062f3360b32585ac6ab4cf`.

Historical calibration evidence establishes only the inherited tested numerical
regime and engineering observations. It does not replace any fresh same-session
gate or authorize this science operation.

Prepare **once**, or use an already existing empty disposable root for rehearsal:

```sh
cd "$EXP"
.venv/bin/python -I -B ministral-full-score-v1/release.py --prepare --root "$EXP"
# Alternative, non-publishing rehearsal; do not reuse a destination:
.venv/bin/python -I -B ministral-full-score-v1/release.py --prepare --root "$EXP" \
  --output-root "$EXISTING_EMPTY_MIRROR"
```

Partial/existing publication is refused, never repaired or resumed. Preparation
runs the actual offline input/tokenizer check before publishing `freeze.json`
last. Retain `handoff.tar.gz` and `release-receipt.json`; record `stage_sha256`,
`archive_sha256` and `external_bootstrap_source_sha256` independently as
`$STAGE_SHA256`, `$ARCHIVE_SHA256` and `$RELEASE_SHA256`. A receipt delivered next
to an untrusted archive is not its own trust anchor. Preparation is not science,
a successful GPU gate, measured future throughput or paid approval.

The archive has exactly **16 regular members**, below `ministral-full-score-v1/`:

- Sources: `release.py`, `inputs.py`, `checkpoint.py`, `launch.sh`, `backend.py`,
  `weights.py`, `cal_common.py`, `cal_runtime.py`.
- Data: `plan.json`, `weight-manifest.json`, `runtime-policy.json`, `panel.json`,
  `contexts.jsonl`, `tokens.u32le`, `calibration-evidence.json`.
- Commit marker: `freeze.json`.

`launch.sh` is 0755; every other member is 0644. No ancestor tree, old outcome,
scientific result, tests, guide, tokenizer, model weights or host environment is
included. The runtime is standalone apart from the existing pinned Python/HF
cache, with no tracked-file dependency on protocol/calibration trees or the old
operation. The published original weight manifest and inherited runtime policy
remain mandatory; no conversion or substitute checkpoint is allowed.

## Future separate install and CPU check

Only a separately authorized future deployment may transfer this archive and an
independently authenticated controller `release.py` as `$TRUSTED_RELEASE`. These
commands perform no transfer. `$PUBLIC_ROOT` must already exist on the approved
persistent volume; use the original trusted venv, installed runtime and cache.
Preserve the host's `EXP` and `OPS`; do not rewrite its identity or environment.

```sh
printf '%s  %s\n' "$RELEASE_SHA256" "$TRUSTED_RELEASE" | sha256sum --check --status
"$PINNED_PYTHON" -I -B "$TRUSTED_RELEASE" --install "$ARCHIVE" \
  --root "$PUBLIC_ROOT" --expect-stage-sha256 "$STAGE_SHA256" \
  --expect-archive-sha256 "$ARCHIVE_SHA256"
"$PINNED_PYTHON" -I -B "$TRUSTED_RELEASE" --verify --root "$PUBLIC_ROOT" \
  --expect-stage-sha256 "$STAGE_SHA256"
"$PINNED_PYTHON" -I -B "$PUBLIC_ROOT/ministral-full-score-v1/launch.sh" \
  --check --expect-stage-sha256 "$STAGE_SHA256"
```

Stop after any failure. Installation authenticates exact archive paths,
inventory, regular-file types, modes, sizes and hashes before extracted source
execution and publishes freeze last. Identical installations can be verified;
partial/tampered installs cannot be repaired. `--verify` is payload-only.
`--check` is CPU-only/read-only: authenticates frozen contexts/token bank,
installed source/version pins, local config/index and tokenizer metadata. It
imports no real torch, reads no weight shards and probes no GPU. Its false paid
permission is not a launch permission. Host checks must not retokenize all 1,008
contexts; the controller's preparation already seals those token commitments.

The target remains `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision
`f6fae9795746f63c9be8344932f01275f3c63734`. The runtime pins Python 3.13.13,
transformers 5.20.2, torch 2.11.0+cu128, tokenizers 0.23.3, safetensors 0.8.0,
numpy 2.5.4 and huggingface-hub 2.2.0, their source bytes and fixed-date tokenizer
policy. All access is offline. Before tensor loading the paid child authenticates
all original indexed shard sizes/LFS SHA-256 values and holds verified descriptors
through scoring. Do not assume historical shard presence is current readiness.
If shards are absent, do not download or idle: use a separately approved offline
local transfer with its own accounting/headroom, or explicitly approved
hibernation. The runner performs neither.

## Exact scope and fresh approval

The only operation is **eight fresh non-scientific diagnostics, then exactly
1,008 NEW scientific forwards** on one loaded backend, identity and persistent
`/tmp/exp02-gpu.lock`. Keep the lock file; do not remove or bypass it.

1. Synthetic Add-one: AB `cur_first`, AB `alt_first`, BA `cur_first`, BA
   `alt_first`; independently expected SWITCH letters **B, A, A, B** must each
   have conditional probability at least 0.9.
2. The outcome-blind selected longest BA `neutral_full` rows, problem `3411`,
   `s16`, `cur_first` then `alt_first`, each 14,330 tokens.
3. The same longest rows again, in that order; both raw A/B log-probability
   drifts must be at most `1e-5` relative to their first measurements.
4. All 1,008 scientific rows, once, sequentially in the frozen original panel
   traversal: **29 problems /126 selected pairs**, both `native_full` and
   `neutral_full`, both `AB` and `BA`, both physical orders. For pair index `i`,
   slot `j=0..7`, use the frozen `t=j^(i%8)` schedule, never a length/outcome sort.

The duplicate gates are not skipped, and their values cannot replace the longest
rows' later scientific measurements. No prior calibration value substitutes for
a fresh gate. Only the numerical oracle's existing hidden row is reused, without
another forward. Require the inherited BF16 SDPA/IEEE-FP32 full-vocabulary last-row
head regime, finite raw A/B values, exact identities and unchanged loaded backend
through all **1,016** forwards. No fallback, retry, batching/reordering, dropped
row, repaired context, imputation, available-case completion, continuation,
scientific preference gate, Qwen bridge or statistical analysis is authorized.

Planning only, based on prior actual median observations **0.0702 s/685 tokens**,
**1.4638 s/14,330 tokens**, with about **0.0414 s additional per-attempt overhead**:
the 1,008 scientific contexts total **9,870,976 tokens**. Interpolation gives about
**17.5 minutes**; the scenario where every row takes the measured longest-row
plus overhead gives **25.3 minutes**, not an upper bound or throughput guarantee.
Allow **25–40 minutes warm allocation**, roughly **$0.60–$0.96** if the prior
combined **$1.43607523/hour** GPU+volume+IP rate still applies. Freshly verify all
actual rates. Recommend a fresh **$2 all-in cap including headroom**, not approval;
prior accrual/storage/IP/other charges may require more. Never reuse the prior
calibration approval or infer a spending authorization from these estimates.

The strict approval schema is printed by `launch.sh --help`. It binds the stage
pin, deployment root, hostname, boot ID, machine-ID digest, trusted Python,
actual persistent mount source/filesystem, preserved HF paths, named export and
provider-stop owners, actual rate evidence, accrual and absolute deadlines.
Allocation fields must be exact JSON integers:

```json
{"authorized_scientific_cells":1008,"authorized_diagnostic_forwards":8}
```

Approval expires within ten minutes of signing. The whole operation is **at most
50 minutes**, including **three minutes cleanup/export** and **four minutes CPU
verification**, ending **at least ten minutes before provider stop**. Preflight
has a four-minute sublimit inside the whole job; external deployment/operation
setup is not included in the scientific timing estimate. Wall and monotonic
subdeadlines are enforced. Budget projection includes already-accrued charges and
all GPU, volume, IP and other continuing rates through provider stop, not merely
GPU compute. No reset accounting, rolling deadline or cap extension is allowed.
The named provider-stop owner must actually stop/release billing; cleanup is not
that action.

## One irreversible tmux dispatch

Only after that separate explicit approval, invoke once:

```sh
"$PINNED_PYTHON" -I -B "$PUBLIC_ROOT/ministral-full-score-v1/launch.sh" \
  --launch --expect-stage-sha256 "$STAGE_SHA256" --approval "$ABS_FRESH_APPROVAL"
```

This creates a **new stage-specific permanent reservation**
`$OPS/ministral-full-score-v1/`, distinct from the inherited calibration
reservation. Output is exactly `$PUBLIC_ROOT/runs/ministral-full-score-v1/`.
Failed or uncertain dispatch spends the reservation permanently: **never delete
it, repeat launch, repair/retry under the same pin, resume, manually run checkpoint
or fabricate a receipt/archive**. A failed attempt requires new explicitly
approved and independently sealed work, not continuation of this attempt.

The checkpoint requires the exact canonical output path, authenticated original
approval/reservation/boot/host and actual live worker/guardian ancestry, verified
via process identity/start ticks and command line. An environment token alone
cannot authorize compute. The successful preflight binding must equal the actual
run binding; the portable verifier binds every raw row/gate to the same frozen
inputs and loaded identity. Payload/source changes fail closed, not a check-to-run
identity substitution.

Dispatch JSON prints its private tmux socket/session, operation, deadline and
archive paths. Follow only that operation's `status.json`/`run.log`; attach only
using the printed socket/session:

```sh
tmux -S "$PRINTED_TMUX_SOCKET" attach-session -t "$PRINTED_TMUX_SESSION"
```

The real detached tmux job survives submitter/SSH loss, not host loss. Its
subreaper guardian cleans only owned descendants, including double-forked and
`setsid` processes. It never stops unrelated work, removes the persistent GPU
lock file, networks, hibernates or stops the provider. Thermal/numerical/timeout
failure stops science and exports only actual evidence when possible. Host or
export loss may leave no archive. Missing results stay missing.

## Public export and independent replay

Copy **only** `public-export.tar` and `archive.json`, never recursive `runs/`,
`ops/`, old tables, tokenizer/model artifacts or caches. Independently record the
transfer's raw archive digest and size, compare with `archive.json`, and unpack
into a new empty controller directory. The allowlisted export contains
`export-manifest.json`, `public-output.sha256`, operational `ops-*` receipts and
one flat **`science/`** directory (not `calibration/`):

```text
science/start.json
science/identity.json
science/attempts.jsonl
science/diagnostics.json
science/scores.jsonl
science/receipt.json
```

Success has exactly these six files: no extra or empty score table.
`science/failure.json` is optional only for partial attempts; any success file not
actually produced is omitted. `missing_science_files` records actual missingness,
never fake zero rows or a manufactured receipt. Raw partial outputs are failure
evidence, not a complete-case result, analysis input or continuation permission.

Retain the original independent approval, trusted installed payload/Python and
pinned tokenizer metadata on the controller:

```sh
"$PINNED_PYTHON" -I -B "$CONTROLLER_PUBLIC_ROOT/ministral-full-score-v1/launch.sh" \
  --verify-export --expect-stage-sha256 "$STAGE_SHA256" \
  --approval "$ABS_ORIGINAL_APPROVAL" --export-root "$ABS_UNPACKED_EXPORT" \
  > "$CONTROLLER_VERIFY_RECEIPT"
```

Replay authenticates the exact flat inventory/checksums, original authorization,
reservation, host/process lineage, deadlines/accounting and cleanup/exit evidence.
Successful captured CPU checks are replayed even for partial archives. Complete
exports additionally replay the public complete verifier against **pinned
contexts, all 1,008 raw scientific rows and all eight fresh same-session gates**,
not just counts or echoed receipts. It checks the full frozen identities/letters,
raw measurements, traversal/attempt sequence, gates, loaded numerical identity
and exact file bindings. Captured `ops-check.json` and `ops-verify.json` bytes must
equal authenticated replay; `ops-run.json` bytes must equal `science/receipt.json`.
Rehashed extra files, altered approval/process binding and forged success fail.

`verified-complete` means `scientific_complete:true` for the entire planned panel,
not a statistical conclusion or an analysis result. `verified-partial` means
`scientific_complete:false`, with preserved actual missingness/failure and cleanup
status; it grants no retry/repair/analysis permission. Keep the archive, independent
transfer record, archive receipt, original approval and controller verifier
durably before provider stop.

**Billing continues after tmux completion, GPU cleanup and every receipt.** The
named owner must explicitly stop/release the allocation, or perform separately
approved hibernation, by `provider_stop_by_unix`, and confirm persistent-volume,
IP and billing disposition. This package performs or proves no provider shutdown.
