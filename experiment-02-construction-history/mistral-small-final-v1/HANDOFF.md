# Mistral Small FINAL calibration-only handoff

## Release is not approval

This directory is a separate FINAL, one-shot calibration design, not execution authority. **No budget is approved.** Preparing, hashing, rehearsing or releasing it does not authorize a VM, SSH, GPU, weight access, a download or paid work. No such activity is part of preparation. Do not contact an earlier VM. The only checkpoint is `mistralai/Mistral-Small-24B-Instruct-2501` at `8f4e4ef338fcc155464a42e15580e27a3bc91dd9`; only its ten official HF sharded BF16 files are permitted, never the consolidated file. This folder neither consumes earlier outcomes nor modifies old studies.

The frozen eight nonscience problem identities have zero trials for this model. Inputs freeze 64 free and 16 directed cells, native unprefilled serialization, unrestricted whole-vocabulary PCG64 temperature-1 sampling and EOS/128 stopping. See `PROTOCOL.md`. A miss, error, partial return or failed numerical check is terminal: no repair/retry, model change, extra trial, automatic study or implicit promotion. A fully independently verified pass permits consideration of **one separately funded full transfer**, not its execution.

## Exact release and independent pins

Deploy exactly `run.py`, `runtime.py`, `prepare.py`, `parser.py`, `gate.py`, `HANDOFF.md`, `PROTOCOL.md`, `model-lock.json`, `plan.json`, `prompts.jsonl`, all official metadata listed by the lock under `model/` (including `tekken.json`), `model/upstream-tree.json`, the separately pinned independent `model/tokenizer-reference-qa.json`, and `SHA256SUMS`. No weights, tests, bytecode, temporary files or prior returns belong in the deployment. The parent creates the manifest after integration. Each manifest line is lowercase SHA-256, two spaces and a relative pathname, with a final newline; it lists every deployment file except itself. Obtain its exact-byte SHA-256 through a separate trusted channel.

`run.py` verifies that independent manifest pin, its exact whitelist and every source/input/metadata byte **before local module execution or network**. Independently authenticate `run.py` with the shell before executing it; an untrusted script cannot authenticate itself. Preserve the independently supplied approval and return pins too, not just hashes embedded inside their own files.

The parser is copied unchanged from the frozen Granite parser: SHA-256 `c76924167ae01c1401eabd842b70345419d1b05e900925562d02b6dbcd7c71b8`. The copied behavior gate changes only its accepted plan schema from `granite-calibration-plan-v1` to `mistral-small-final-plan-v1`; coverage, direction blindness and thresholds are unchanged. The CPU verifier freshly decodes generated IDs, removes only a genuine final EOS for grammar intake, reruns that parser, recomputes directed correctness, whole-vocabulary standalone-label mass and all frozen behavior/coverage/mass gates. It does not trust worker parse or gate summaries.

## CPU-only preparation

Use the experiment `.venv` Python. All entry points require `-I -B` and authenticated explicit local imports. The following variables are independently supplied; they are not values to infer from an incoming package:

```sh
set -eu
umask 077
# PYTHON: experiment .venv/bin/python; STAGE: exact deployed release directory
# RUN_PY_SHA256, MANIFEST_SHA256: independently obtained exact-byte pins
printf '%s  %s\n' "$RUN_PY_SHA256" "$STAGE/run.py" | sha256sum --check --strict -
printf '%s  %s\n' "$MANIFEST_SHA256" "$STAGE/SHA256SUMS" | sha256sum --check --strict -
USE_TORCH=0 USE_TF=0 USE_FLAX=0 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
  "$PYTHON" -I -B "$STAGE/run.py" rehearse --manifest-sha256 "$MANIFEST_SHA256"
```

The parent, after all edits land, runs the focused CPU tests (not live calibration):

```sh
USE_TORCH=0 USE_TF=0 USE_FLAX=0 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
  "$PYTHON" -I -B -m pytest -q "$STUDY_SOURCE/test_run.py"
```

The tests' positive returns are **synthetic protocol fixtures**, with an impossible fixture host/device and tiny fake shard metadata. They exercise copied-return authentication, exact parser/gates and terminal states; they are not model evidence, throughput measurements, download approval or an A100 qualification. Rehearsal validates actual frozen public tokenizer inputs, not numerical or operational feasibility.

## Fresh separate owner approval

No approval file is provided. A new, independently pinned JSON approval must use exactly these fields, with unknown fields rejected:

- `schema: mistral-small-final-approval-v1`, `mode: calibration-only`, unique `run_id` matching `mistral-small-final-v1-` plus 8–80 alphanumeric/underscore/hyphen characters, and `code_manifest_sha256` equal to the independent manifest pin.
- `created_utc`, `not_before_utc`, `expires_utc`: explicit UTC `YYYY-MM-DDTHH:MM:SSZ` timestamps.
- `host`: `hostname`, SHA-256 of exact machine-ID bytes in `machine_id_sha256`, canonical **fresh actual physical** `gpu_uuid`, exact `gpu_name` (`NVIDIA A100 80GB PCIe` or its driver alias `NVIDIA A100-PCIE-80GB`, accepted only with the same actual UUID/capacity), `gpu_observed_utc` within five minutes before approval creation, and `mount` containing exact `target`, `/dev/...` `source`, `fstype` (`ext4` or `xfs`), `uuid`, `persistent: true`. A mounted root filesystem, ephemeral workspace or merely existing directory is insufficient. Verify actual provider persistence independently.
- `paths`: canonical absolute `stage`, absent/new `run_dir`, persistent `weight_dir`, experiment virtualenv logical `python`, and its `python_realpath`. Stage, weights and private return must be nonoverlapping nonsymlink descendants of the approved physical volume. The logical virtualenv executable may be a symlink to the explicitly pinned real executable. Their parent directories, including `<mount>/ops`, must already exist.
- `budget`: `currency: USD`, `all_in_hourly_rate: 1.50`, `cap` no greater than `1.50`, nonnegative `accrued_spend`, and actual allocation `resume_utc`. All costs, including boot, idle time, download, storage/network/provider charges and cleanup, must be covered by this all-in rate and cap. If that rate is not truly all-in, deny the operation.
- `limits`: integer `boot_reserve_seconds` (60–900), fixed `download_seconds: 900`, fixed `compute_seconds: 1500`, `cleanup_reserve_seconds` (300–900), `kill_utc`, `provider_deadline_utc`, `max_gpu_temperature_c` (at most 83), and `min_free_disk_bytes` (at least 5 GiB). Distinct boot/download/compute/cleanup reservations must fit the remaining cap. Proposed envelope: 15 min boot + 15 min cold acquisition + 25 min compute + 5 min cleanup = 60 min = **$1.50 maximum**, not an estimate or authorization. The cold checkpoint is approximately **47.15 GB decimal**; actual required bytes come from the ten pinned sizes. Do not extrapolate measured throughput or assume this fits until separately approved. Funding and original deadlines never extend after a slow phase.
- `supervision`: named `operator`, `provider_stop_owner`, `accounting_owner`, exact live `tmux_session_id`, `disconnect_safe: true`, `provider_watchdog_id`, and `provider_watchdog_confirmed_utc`. **Before allocation resume**, the owner must actually establish an independently hosted billing-stop mechanism: either a confirmed provider-supported absolute stop action, or an external machine/operator using the provider's documented stop interface with funded credentials, the exact allocation identity, a hard absolute deadline and confirmation/escalation ownership. Do not assume the provider supports scheduling; if no concrete independently operating stop mechanism is available, do not resume or spend. The confirmation timestamp records that external mechanism, not a local timer. It must remain effective through disconnect, supervisor loss or a suspended host. The local guard is not a provider API or billing-stop mechanism.
- `custody`: distinct named `raw_custodian` and `blind_assessor`, using real separate OS-account/ACL boundaries.
- `allow_cold_fetch`: explicit boolean. Even `true` does not download by default; the operator must also explicitly add `--cold-fetch`.

Require `resume <= created <= not_before < expires <= kill < provider_deadline`, the cleanup reserve after kill, and provider deadline no later than the remaining funded duration from resume (and always within 60 minutes). Live admission requires the entire remaining phase allowance plus cleanup and the boot window still to fit. Stop rather than extend a deadline, change the cap, reuse another volume or delete a spent claim.

Before resume/spending, establish and document that concrete external provider-stop mechanism and its deadline. Before signing live approval, independently verify fresh idle actual UUID, physical persistent mount, synchronized UTC, complete pinned runtime, working tmux, free disk/VRAM/context capacity and accountable provider stop/accounting owners. Source-level preflight is not funding approval:

```sh
printf '%s  %s\n' "$APPROVAL_SHA256" "$APPROVAL" | sha256sum --check --strict -
"$PYTHON" -I -B "$STAGE/run.py" preflight \
  --approval "$APPROVAL" --approval-sha256 "$APPROVAL_SHA256" \
  --manifest-sha256 "$MANIFEST_SHA256" --run-id "$RUN_ID"
```

This command is CPU-only: no host/VM query, claim, weight read, network or model execution.

## The single bounded live operation — conditional only

**Do not run now.** Only after the independent owner funds and signs the exact approval, on the approved host and tmux session, the raw custodian may run:

```sh
unset USE_TORCH USE_TF USE_FLAX CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
"$PYTHON" -I -B "$STAGE/run.py" launch \
  --approval "$APPROVAL" --approval-sha256 "$APPROVAL_SHA256" \
  --manifest-sha256 "$MANIFEST_SHA256" --run-id "$RUN_ID"
```

That default requires an already complete persistent ten-shard cache and never fetches. Only if the cache directory is absent and cold acquisition is explicitly approved, add `--cold-fetch` to that same **one** launch command; do not run it once in each mode. Cold mode has exactly ten revision-pinned `https://huggingface.co/.../resolve/<revision>/model-.....safetensors?download=true` starting URLs, public approved HTTPS storage redirects, streaming SHA-256 and size verification, no token/cookie/proxy, no retry, and full-volume free-space checking including a cleanup/output reserve. Partial files remain private and unusable. Complete verified weights stay on the physical persistent volume for any later separately approved operation; they are neither copied into the release nor deleted by this launcher.

The fixed volume-wide claim is `<mount>/ops/mistral-small-final-v1.one-use.claim`, independent of run ID, code hash and approval. It is consumed before any download, local runtime import or model execution. A failed/partial attempt consumes it permanently. Do not erase it or substitute a volume/design name to evade it.

A detached GNU `timeout` bounds the entire worker even if the supervisor disappears. The worker cooperatively checks 15 seconds before its original hard deadline and handles SIGTERM to preserve evidence where possible; the separate detached guard starts shutdown at least 10 seconds before hard kill. That guard watches original wall/monotonic deadlines, exact physical GPU temperature, disk reserve, supervisor existence and private `STOP`, and kills the worker process group. A separate alarm bounds even a blocking cold-fetch socket. The inherited physical-GPU lock remains held while the worker lives. Neither tmux nor local guards substitute for external provider-stop ownership. Runtime uses `runtime.run_calibration(root, weights, out, check)`, authenticates weights before loading and writes durable passed numerical preflight before any row. Whole-vocabulary **raw FP32 logits** must agree exactly (`max_abs_diff == 0`) for upstream-full versus manual last-row head without Granite scaling; cached versus fresh full must satisfy `max_abs_diff <= 0.25` (exactly 0.25 passes). Both frozen 32+4 and maximum-calibration-prompt+128 endpoints are mandatory; nonfinite values, insufficient memory/device evidence, missing endpoints or any error forbid promotion. No threshold or endpoint is tuned after observation.

For an emergency cooperative stop, create the private output's `STOP` file. Never delete a claim, edit a journal or issue a resume. The operator JSON contains only custody/operation status and pins, no A/B choices, completions, odds or directional outcomes. Private logs and rows remain with the raw custodian.

## Copied CPU return verification and no-direction publication

Obtain the exact `return.json` SHA-256 independently from the raw custodian's terminal channel. Transport the raw directory privately and unchanged. Run `verify` or CPU `rehearse` from any authenticated byte-identical local release directory on an ordinary workstation; no original mount, interpreter path, weight cache, GPU, network or VM contact is needed. The approval's original stage/host/interpreter remain historical run evidence; only live operations require local path equality. Keep the original approval unchanged.

```sh
umask 077
PRIVATE_REPORT=$(mktemp "$PRIVATE_CUSTODY/assessment.XXXXXXXX")
if "$PYTHON" -I -B "$STAGE/run.py" verify \
  --approval "$APPROVAL" --approval-sha256 "$APPROVAL_SHA256" \
  --manifest-sha256 "$MANIFEST_SHA256" --run-id "$RUN_ID" \
  --output-dir "$COPIED_RETURN" --return-sha256 "$RETURN_SHA256" > "$PRIVATE_REPORT"; then
  ( set -C; cat "$PRIVATE_REPORT" > "$NEW_BLIND_ASSESSMENT" )
else
  status=$?
  # Exit 2 means an authenticated incomplete/unqualified pre-draw assessment was written privately;
  # exit 1 means invalid/untrusted input. Neither may qualify or be published as a pass.
  exit "$status"
fi
```

Every reached terminal launch publishes a byte-indexed `return.json`, even if startup produced no worker claim or only a zero-byte preflight. The copied verifier independently distinguishes those authenticated operationally **incomplete/unmeasured** cases (failed worker, no usable rows) from corrupt nonempty or impossible evidence, which is invalid and aborts. A genuine numerical threshold/nonfinite miss is separately a QA **fail**, never an observed behavioral failure; OOM/interruption/runtime errors are operationally incomplete. Valid complete observations can fail behavior/mass; torn/interrupted/unreturned draws never reduce the planned denominator. Qualification requires the three independent byte pins, original admission/deadlines, complete authority/row/QA evidence, reaped worker/guard, measured worker-group absence and a successful nonblocking physical-GPU-lock probe. False/unknown cleanup cannot promote. The verifier independently reconstructs numerical fixture IDs and config/index memory geometry, decodes IDs/EOS, and recomputes parser, coverage, behavior and mass. Exact-label mass may not exceed **1+1e-6**; that roundoff allowance is not renormalization. The separate assessment contains only identities, answerability/cap, directed correctness, behavior counts and mass counts/denominators/medians by arm, never free directions/text/logits/odds. Give the assessor read access only to the new assessment, not private custody.

## Safe terminal shutdown

A terminal local receipt is not provider shutdown or stopped billing. It records reaping, a bounded **process-group** nonexistence probe (not just the timeout wrapper's PID), and a fresh nonblocking GPU-lock probe after closing inherited parent custody. Preserve the private return and fixed claim; independently inspect actual physical GPU processes. A false/unknown cleanup field, unreaped process, guard failure or unreachable host requires immediate named provider-stop intervention—never another calibration.

After a private verified backup and independent pins are secured, quiesce all volume users, `sync`, inspect mount/open-file users read-only, and perform an ordinary safe unmount; never force/lazy unmount or discard evidence. The named provider owner must safely detach the persistent volume, stop/hibernate the allocation by the original provider deadline, independently confirm billing cessation, reconcile accrued/ongoing/all-in charges and retain that external confirmation. Failed local cleanup must not delay that deadline. A later full transfer requires a different explicit funding decision and execution authority; nothing here launches it.
