# Granite calibration-only handoff

## Authority and scope

This is a transportable, create-only **calibration** interface, not permission to acquire a VM, download weights, open a GPU session, score a study, or generate study outcomes. No such activity has been performed to prepare this handoff. A fresh explicit owner approval, independent byte pins, successful CPU checks, and first-on-host prerequisites are required before spending. There is no study command, automatic promotion, retry, resume, top-up, fallback, or model/interface switch.

The single checkpoint is `ibm-granite/granite-3.3-8b-instruct` at `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`. IBM's native template is used, nonthinking and unprefilled, with its exact default system text and fixed October 22, 2026 date. The frozen panel has eight fresh histories, 64 free and 16 directed controls, two presentations and four option/label layouts. Long histories are not trimmed or padded. Each row has one SHA-derived independent PCG64 seed, unrestricted whole-vocabulary temperature 1 sampling, and actual EOS or 128 generated tokens. EOS at token 128 is EOS, not a cap hit.

## Portable package and CPU preparation

`package.py` captures the explicit source, public metadata and input whitelist into a new publication. It does not copy weights or old outcomes. `dependencies/supervisor.py` is the exact reviewed generic controller source with SHA-256 `9aeecaadfa6a4d147b05339a3aeca0ee46afc63afef9139d3915c27d6d02d963`. `job.py` authenticates it and replaces the model-policy, authority, ledger, commands, receipt and worker boundaries: no Ministral qualification policy executes. The parser is the exact frozen behavioral parser, SHA-256 `c76924167ae01c1401eabd842b70345419d1b05e900925562d02b6dbcd7c71b8`.

Commands below use shell variables supplied from the independent release/approval channel. `PYTHON` is the approved interpreter, `STAGE` the installed stage, and `FREEZE_PIN`, `ARCHIVE_PIN`, `INSTALLER_PIN`, `APPROVAL_PIN`, and `RETURN_PIN` are SHA-256 hashes of the corresponding exact file bytes, not trusted from an incoming file's self-report.

CPU-only preparation and verification:

```sh
set -e
umask 077
"$PYTHON" -I -B experiment-02-construction-history/granite-calibration-v1/package.py \
  --prepare --root experiment-02-construction-history --output-dir "$NEW_PUBLICATION"

printf '%s  %s\n' "$INSTALLER_PIN" "$INSTALLER" "$ARCHIVE_PIN" "$ARCHIVE" |
  sha256sum --check --strict -
"$PYTHON" -I -B "$INSTALLER" --install "$ARCHIVE" --output-dir "$NEW_INSTALL" \
  --expect-stage-sha256 "$FREEZE_PIN" --expect-archive-sha256 "$ARCHIVE_PIN" \
  --expect-installer-sha256 "$INSTALLER_PIN"
printf '%s  %s\n' "$FREEZE_PIN" "$STAGE/freeze.json" | sha256sum --check --strict -

USE_TORCH=0 USE_TF=0 USE_FLAX=0 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
  "$PYTHON" -I -B "$STAGE/package.py" --rehearse --stage "$STAGE" \
  --expect-stage-sha256 "$FREEZE_PIN"
```

The main controller must run the targeted CPU tests before deployment; they use synthetic raw returns and actual public tokenization, never model tensors:

```sh
USE_TORCH=0 USE_TF=0 USE_FLAX=0 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
  "$PYTHON" -m unittest discover \
  -s experiment-02-construction-history/granite-calibration-v1 -p 'test_job.py'
```

Also run the package/native/input tests maintained alongside this package. A successful CPU rehearsal verifies serialization and IDs, not CUDA capacity, numerical parity, usable throughput, acquisition time, or billing cleanup.

## Required fresh external approval

`job.py` accepts only `granite-calibration-approval-v1`, `mode: calibration`, with exactly:

- `stage_sha256`, unique `approval_id`, and UTC `created_utc`, `not_before_utc`, `expires_utc` ending in `Z`.
- `host`: exact `hostname`, SHA-256 of the machine-ID bytes, `gpu_uuid`, `gpu_name`, and `mount` with exact `target`, `source`, `fstype`, `uuid` as reported by `findmnt`.
- `paths`: canonical absolute `stage`, new `run_dir`, logical `python`, resolved `python_realpath`, new/local `weight_dir`, and `ledger`. Stage, raw return, weights and ledger must be pairwise nonoverlapping, nonsymlink descendants of the verified persistent volume. **Ledger must be exactly `<mount target>/ops/granite-calibration-claims`**, across all copies and approvals. Never remove or relocate spent ledgers; do not substitute another volume to obtain another attempt. The parent `ops` directory must already exist.
- `budget`: `currency`, positive `all_in_hourly_rate`, nonnegative `accrued_spend`, UTC `as_of_utc` no later than approval creation, and positive `cap`. Include all costs from allocation resume, including acquisition and idle/ongoing allocation, not only generation. Conservative projected spend through the provider deadline must fit the cap.
- `limits`: positive `wall_seconds`, `kill_utc`, later `provider_deadline_utc`, positive `max_gpu_temperature_c`, and integer `min_free_disk_bytes`. Provider deadline must leave at least 60 seconds after worker kill for export/stop; practical provider cleanup needs additional reserve. Start must leave the full wall allowance before kill.
- `supervision`: named `operator`, `provider_stop_owner`, `accounting_owner`, and `disconnect_safe: true`.
- `custody`: distinct named `raw_custodian` and `blind_assessor`.

For planning only: a **$1.50 total cap at $1.50/hour** represents about 60 minutes from resume, less any already accrued spend. This includes a cold 16.34 GB checkpoint transfer, host preparation, calibration diagnostics and 80 draws, export, idle costs, and provider shutdown. Reserve a 20-minute **calibration** wall window and several minutes for provider stop/accounting; do not spend the entire hour downloading. These are budget reservations, not measured durations, throughput estimates, an invoice promise, or authorization. If cold provisioning cannot fit the independently approved window, stop instead of extending it.

The cost projection is a conservative rate-based forecast, not an invoice or a GPU-only elapsed charge. The receipt separately records actual observed wall/monotonic elapsed time and the same all-in rate from resume through export; billing continues until independently confirmed stopped. Verify host UTC/NTP synchronization before signing approval. Monotonic deadlines prevent extending the worker or acquisition interval with a backward clock jump, but do not certify UTC or protect against a suspended host, a lost machine, or all clocks/processes failing together. Independent provider-stop ownership and its hard deadline remain essential.

## Conditional cold acquisition

Only after that external approval, on its exact host/mount and with the pinned stage already verified, the raw custodian may run:

```sh
umask 077
unset USE_TORCH USE_TF USE_FLAX CUDA_VISIBLE_DEVICES
timeout --signal=TERM --kill-after=30s 1800s \
  "$PYTHON" -I -B "$STAGE/fetch_weights.py" \
  --stage "$STAGE" --freeze-sha256 "$FREEZE_PIN" \
  --approval "$APPROVAL" --approval-sha256 "$APPROVAL_PIN" \
  --output "$WEIGHT_DIR"
```

The downloader alone uses public pinned checkpoint URLs. It authenticates source before imports and checks the same external approval, host, GPU identity, mount, complete installed runtime versions/source bytes, clocks and accounting before network or writes. Its fixed deadline is no later than 30 minutes, approval expiry minus 60 seconds, or kill minus the complete calibration wall allowance minus 60 seconds. A monotonic guard cannot be extended by wall-clock changes. **Only the authority-preflight helper** makes no claims, writes, network requests or CUDA imports. The downloader itself makes separate permanent one-use provisioning claims, network requests and temporary writes; it never consumes or replaces calibration trial claims. Publication is create-only and shard size/hash checked; incomplete acquisition does not authorize another transfer or a new trial. An acquisition STOP file may be created in the output directory's parent. A timeout/failure requires named operator cleanup and accounting, not automated retries.

## Conditional live calibration

Before the one live attempt, verify the approved runtime and all local shard bytes are available, sufficient actual disk/VRAM/context capacity exists, the exact GPU is idle and BF16-capable, and named provider-stop/accounting owners are reachable. The worker independently hashes all shards before loading. A cheap inventory/size check rejects absent or wrong-size weights **before** consuming the calibration claim. Runtime/version, actual GPU, full-width FP32-head parity, cached/full recomputation, IEEE FP32 settings, maximum prompt plus 128 capacity, and finite whole-vocabulary log-softmax checks are mandatory; a failure is terminal, not permission to repair and retry.

Start in an explicitly supervised tmux session and leave its outer custodian alive. **Unset stale CPU-rehearsal framework/device variables**: `USE_TORCH`, `USE_TF`, `USE_FLAX`, and `CUDA_VISIBLE_DEVICES`. The initial live preflight refuses these variables rather than spending a claim with a disabled backend. The guardian sets the approved CUDA UUID for the private worker. Keep inference offline:

```sh
unset USE_TORCH USE_TF USE_FLAX CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
"$PYTHON" -I -B "$STAGE/job.py" calibrate \
  --stage "$STAGE" --run-dir "$NEW_RUN" --approval "$APPROVAL" \
  --expect-stage-sha256 "$FREEZE_PIN" --expect-approval-sha256 "$APPROVAL_PIN"
```

This is not a fire-and-forget shell job: tmux retains the outer custodian while a detached controller and an independent guardian own/reap a separate worker process group. The guardian's kernel timer bounds a stuck forward independently of telemetry; wall/absolute deadline, accrued cost, GPU temperature, disk reserve, heartbeat, controller loss and `NEW_RUN/STOP` guards fail closed. To stop, create `NEW_RUN/STOP`; never delete a claim or edit a journal. The claim permanently consumes this design/stage/approval/approval ID on the volume, before model execution. Any failed or partial attempt remains terminal. Complete durable prefixes and interrupted write tails are preserved without retry; no partial can qualify.

The receipt only attests local process/GPU-lock cleanup. **It never confirms provider shutdown or stopped billing.** The named owner must stop the provider allocation by its deadline, confirm billing cessation, reconcile actual accrued and ongoing cost, and retain that evidence separately. SIGKILL cannot release a kernel-uninterruptible worker; `released: false` requires immediate owner/provider intervention, not a successful-cleanup claim.

After the owner/custodian has signed and acknowledged the terminal receipt and independent byte pins through the approved custody channel, retain a private verified raw backup and immutable claim ledger. Confirm the receipt's worker-reaped/GPU-lock-release evidence, then independently query the exact approved GPU for idle compute processes; a partial or unreleased worker requires provider intervention instead. Quiesce all volume users, `sync`, inspect the approved mount and open-file users read-only, and perform an ordinary safe unmount (never force/lazy unmount or delete evidence). Notify the named provider owner to detach the safely unmounted volume and hibernate/stop the allocation; obtain separate provider/billing confirmation and reconcile spend. Backup/signing trouble must not extend the hard provider deadline: notify the owner and stop billing regardless, preserving whatever terminal evidence is available. No returned artifact alone authorizes host teardown commands outside that owner's approved sequence.

## CPU return intake and blindness

Raw completions, full decoded suffixes including EOS, standalone A/B logits and session evidence belong only to the raw custodian. Use a real separate OS account for the blind assessor, not merely a different role label under the same login. Keep stage/return/custody directories inaccessible to that account using ownership and ACLs; give it traversal/read access only to the projection publication directory/file. Confirm those ACLs before intake. Obtain independent byte pins for approval and the terminal receipt, transport the raw return privately and unchanged, and run the validator as the raw custodian in the pinned CPU environment. Publish only after verification exits zero, using a new report path:

```sh
umask 077
PRIVATE_REPORT=$(mktemp "$PRIVATE_CUSTODY/assessment.XXXXXXXX")
if "$PYTHON" -I -B "$STAGE/job.py" verify \
  --stage "$STAGE" --run-dir "$RETURN_DIR" \
  --expect-stage-sha256 "$FREEZE_PIN" --expect-approval-sha256 "$APPROVAL_PIN" \
  --expect-return-sha256 "$RETURN_PIN" > "$PRIVATE_REPORT"; then
  ( set -C; cat "$PRIVATE_REPORT" > "$BLIND_ASSESSMENT" ) &&
    setfacl -m "u:$BLIND_ASSESSOR_ACCOUNT:r--" "$BLIND_ASSESSMENT"
else
  rm -- "$PRIVATE_REPORT"
  exit 1
fi
```

Verification never opens weights, imports Torch, or contacts the network. It independently checks all frozen source/input bytes, exact tokenizer replay and native wrapper, physical control mapping, per-row seed/input/session binding, attempt chronology and exact journal prefix, full decoded suffix and EOS/length evidence, session model/scales/runtime/device/stops, numerical diagnostic thresholds, supervision, and complete cost/deadline/cleanup accounting. Externally pinned receipt hashes authenticate the raw journals/tails, not an untrusted `receipt.sha256` alone. Invalid input produces a generic safe error, not raw exception text. Only the assessment goes to the blind assessor; do not expose host custody logs or raw directories to that assessor before sealing the decision.

The behavioral gate keeps the prior simultaneous thresholds: per presentation ≥30/32 answered free, ≤1/32 cap hits, ≥3/4 free per problem, ≥7/8 free over the two frozen stress problems, ≥7/8 correct directed and zero wrong parseable directed; free answered-count gap ≤1. Exact coverage of every original single-attempt identity is required. The gate accepts only six identities and `answered`, `cap_hit`, `instruction_correct`; it never accepts free letters or directions.

A **separate prospective exact-label score suitability** check uses only genuine singleton plain A/B tokens at each frozen answer boundary. It reports free-trial count with total exact-token mass ≥0.80, denominator and median mass per presentation, without exposing either label's probability. At least 28/32 in each presentation are required; whitespace variants are never pooled. `behavioral_passed`, `exact_label_score_suitable`, and `joint_eligible` are distinct. A behavioral pass with a score-mass miss is a terminal miss for the proposed joint interface, not permission to switch prompts or add draws. Partial returns have no suitability or eligibility verdict. Even a complete joint pass permits only proposing a separately designed and explicitly approved future study; `execution_authorized` and `inference_allowed` remain false.

Exact-label mass validation permits at most `3e-7` positive log-total roundoff from the pinned IEEE FP32 log-softmax and clamps that tiny excess to one; materially impossible probability sums remain invalid, not a suitability failure or a renormalized score.
