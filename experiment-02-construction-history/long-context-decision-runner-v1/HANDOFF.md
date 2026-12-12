# Ministral long-context decision qualification: operator handoff

**Offline package, not permission to spend.** This operation qualifies one response interface on eight non-study development histories. One authorized attempt consists of a numerical preflight and exactly the frozen 80 calibration trials if uninterrupted. It cannot launch the proposed 368-cell study, repeat the 736-cell study, change the cap or choose another cue. Do not run the old behavioral launcher or reuse its approval. [Prospective design and gates](../long-context-decision-v1/PROTOCOL.md).

## Custody before launch

Assign two distinct roles **before** the VM starts:

- **Raw custodian:** operates the host/return intake and holds the private raw directory. Uses progress counts, process status, resource telemetry and receipt hashes only. Keeps raw journal, session diagnostics, IDs, texts, logs and all interrupted bytes in a restricted location. Never display generation lines in chat, dashboards, terminal sharing, `tail -F rows.jsonl`, command errors or progress tooling. Treat GPU logs and a partial or rejected return as private, too.
- **Blind assessor:** receives only the sanitized verifier report and independently retained provenance pins. Does not have raw-directory access. Publishes/seals that report and its hash before any unblinding; no free-direction release is needed to decide the gate. Distinct names in JSON are not OS isolation. Use separate effective accounts/ACLs or a custody environment inaccessible to the assessor; do **not** copy the raw directory into a shared analysis checkout. Being able to read the raw outputs invalidates any claim of enforced blinding.

Also name the supervisor, provider-stop owner and accounting owner. Arrange a console-side stop deadline independent of tmux, SSH or this program. Only the provider can confirm hibernation/billing; volumes and IPs may continue billing. Disconnect-safe supervision does not stop the provider allocation. No results, weights, credentials or currently usable approval are included in the release.

## Authenticate and install

From the trusted local publication `../long-context-decision-runner-v1-release/publication.json`, retain **separate** stage, installer and archive SHA-256 pins. Copy only `install.py` and `stage.tar` to a private directory on the verified attached volume; verify the actual installer and archive digests **before executing** any remote Python. Do not use a checksum delivered by the untrusted archive as its own expected pin. Never extract with an unrestricted tar command.

```sh
# Only after independent host, storage and spending authorization:
set -eu
umask 077
: "${PY:?pinned absolute venv interpreter}" "${DEPLOY:?new install directory}" "${TRANSFER:?private transfer directory}"
: "${INSTALLER_SHA:?trusted pin}" "${ARCHIVE_SHA:?trusted pin}" "${STAGE_SHA:?trusted pin}"
(cd "$TRANSFER" && printf '%s  %s\n' "$INSTALLER_SHA" install.py "$ARCHIVE_SHA" stage.tar | sha256sum --check)
"$PY" -I -B "$TRANSFER/install.py" --install "$TRANSFER/stage.tar" --output-dir "$DEPLOY" \
  --expect-stage-sha256 "$STAGE_SHA" --expect-installer-sha256 "$INSTALLER_SHA" --expect-archive-sha256 "$ARCHIVE_SHA"
STAGE="$DEPLOY/stage"
"$PY" -I -B "$TRANSFER/install.py" --rehearse --stage "$STAGE" --expect-stage-sha256 "$STAGE_SHA"
```

The stage is self-contained for CPU input replay; no downloads permitted. The host must already have the pinned interpreter and packages, the four genuine local BF16 checkpoint shards at the pinned Ministral revision, and enough free disk/VRAM. Use the actual mounted volume (previously `/mnt/ikea-work`), set `HF_HOME` and `HF_HUB_CACHE` to its authenticated cache, **not** a fallback cache on the root disk. Validate current mount and UUID, current GPU model/UUID/idle status, machine identity, clock and interpreter. Preserve the same installation and dedicated operation ledger location for this attempt; do not move, erase, rename or copy a ledger to obtain another attempt. Local one-use files cannot enforce non-repetition across independent disks/installations or against a hostile privileged operator; the custodian maintains an independent attempt register.

The spent-claim directory is `/var/tmp/long-context-decision-claims-<uid>/` on the approved host, private to the effective Unix UID. It is distinct from the run directory. Keep it through return custody and provider stop. Changing UIDs, cleaning `/var/tmp`, replacing the VM or installing under a different identity is not a permissible retry.

## Approval and spending boundary

Obtain fresh, independently pinned approval bytes for `schema=long-context-decision-approval-v1`, `mode=qualification`, `calibration=null`. Along with the stage SHA and unique approval ID, bind:

| Group | Approval fields |
|---|---|
| Start window | `created_utc`, `not_before_utc`, `expires_utc` (explicit UTC ending in `Z`) |
| `host` | `hostname`, `machine_id_sha256` of exact `/etc/machine-id` bytes, actual `gpu_name`, `gpu_uuid` |
| `paths` | absolute `stage`, new private `run_dir`, logical `python` and resolved `python_realpath` |
| `budget` | `currency`, conservative `all_in_hourly_rate`, `accrued_spend`, `as_of_utc`, hard `cap` |
| `limits` | positive `wall_seconds`, absolute `kill_utc`, later `provider_deadline_utc`, `max_gpu_temperature_c`, `min_free_disk_bytes` |
| `supervision` | `operator`, `provider_stop_owner`, `accounting_owner`, `disconnect_safe: true` |
| `custody` | distinct nonempty `raw_custodian`, `blind_assessor` |

Count already-accrued charges from VM resume, GPU/host, volume, IP, applicable tax/other costs, and setup/export through provider stop. `accrued_spend + all_in_hourly_rate × hours(as_of_utc, provider_deadline_utc)` must fit the cap. Do not wait until the mathematical last second: leave **at least 60 seconds** of provider slack, preferably several minutes for export/unmount/hibernate. Prior rates and hardware are not approval. On a different physical GPU the identity and full same-session numerical QA must be bound and checked afresh; do not bypass expiry/identity/cap checks. If time or rate is uncertain, do not launch.

Check time synchronization after resume and before claiming the design. If the wall clock steps by more than one second relative to elapsed monotonic time, the verifier rejects the return rather than guessing at billing or execution deadlines. Set the **latest launch** early enough to leave the entire approved `wall_seconds` before `kill_utc`. That interval must include controller/watchdog/worker startup checks, retokenizing all 80 prompts, hashing and loading the four BF16 shards, same-session numerical QA, generation, unload and receipt export. Leave separate time for provider shutdown. A completed process never implies billing has stopped.

## Exactly one launch

Inside supervised **tmux** on the verified host, use the approved logical interpreter. No new model downloads, arbitrary prompts, output-length/seed flags, top-ups or retries. `$RUN` must not exist; `$APPROVAL` is private and its expected digest comes from the independent approval channel.

```sh
umask 077
: "${STAGE:?}" "${RUN:?approved new raw directory}" "${PY:?}" "${APPROVAL:?}" "${APPROVAL_SHA:?}" "${STAGE_SHA:?}"
"$PY" -I -B "$STAGE/run.py" qualify --stage "$STAGE" --run-dir "$RUN" --approval "$APPROVAL" \
  --expect-stage-sha256 "$STAGE_SHA" --expect-approval-sha256 "$APPROVAL_SHA"
```

Leave `qualify` running in the dedicated tmux pane: it supervises a detached controller through terminal receipt. Detach the tmux client rather than interrupting the command. An early `supervising-not-completed` message is not permission to detach the volume or hibernate; a terminal receipt can still be **partial**. The blind verdict is made offline, never in this pane.

A launcher PID is **not** a completed run. The independent watchdog and detached controller enforce operational bounds. `touch "$RUN/STOP"` is a terminal stop request, not pause/resume. The generation host never assesses the free-choice preference. It checks exact model, metadata, authentic weights, host/GPU binding, and actual short/long numerical, cache and serialization QA. The longest calibration input is 13,674 tokens; reserve through 13,802 total positions. The synthetic capacity/parity diagnostics are not members of the 80 trials. QA runs **before** any calibration decision on the same model session. Each planned trial gets its own frozen seed and fresh prompt state. The three input tokens for `Final answer:` are supplied, never sampled or parsed; the next token and all following tokens are sampled from the full vocabulary. EOS ID 2 at generation position 128 is `eos`, otherwise reaching 128 is `length`. A crash, failed QA or missing row is not NO_ANSWER. An incomplete return is terminal; do not replace the missing trials.

## Return and blind decision

1. Wait for the supervised attempt to end and retain SHA-256 of `receipt.json` separately through the trusted supervisory channel. A local `receipt.sha256` file is not an independent trust root. Copy the **entire private evidence directory** to private custodian storage, preserving timestamps/content and restricted permissions. Keep the stage/approval pins separately. If receipt export or verification fails, preserve evidence and report an operational failure; never manufacture or repair a receipt.
2. On a trusted CPU intake machine, from an independently pinned clean stage and pinned interpreter, use the **custodian's** read privilege to produce a blind report. Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `CUDA_VISIBLE_DEVICES=''`. Do not forward raw stderr or logs. On a nonzero verifier exit, withhold any output as a decision. Publish only the approved blind report after successful validation, never the underlying return. The report path must be new.

```sh
set -eu
set -C
umask 077
: "${LOCAL_STAGE:?pinned installed stage}" "${LOCAL_RAW:?private evidence directory}" "${RETURN_SHA:?independently retained receipt digest}"
: "${BLIND_REPORT:?new private output file pending publication}"
"$PY" -I -B "$LOCAL_STAGE/run.py" verify --stage "$LOCAL_STAGE" --run-dir "$LOCAL_RAW" \
  --expect-stage-sha256 "$STAGE_SHA" --expect-approval-sha256 "$APPROVAL_SHA" \
  --expect-return-sha256 "$RETURN_SHA" > "$BLIND_REPORT"
sha256sum "$BLIND_REPORT"
```

3. The CPU verifier checks the exact input/seed/order, journal and session commitments and full native output decode. The original parser sees only generated continuation bytes (excluding only terminal EOS). No leading token removal, prefix reattachment, first-letter extraction, truncation rescue or fallback parser. On directed trials only, compare the parsed decision to the physical target implied by the frozen question/order/layout. The fixed gate receives the six identity fields plus `answered`, `cap_hit`, and `instruction_correct` (null on all free trials). `pass` permits **proposing** a later separately approved study; `fail` rejects this interface; incomplete/invalid has no qualifying decision. No outcome of this command authorizes more spending.
4. After evidence custody is secured, verify no model worker/GPU process remains, sync and safely unmount the actual volume. Notify the owner to detach/hibernate; obtain the provider's actual stop and billing confirmation. If an unreaped process, unavailable disk, blocked unmount or loss of contact prevents this, prioritize the prearranged provider stop; do not report a successful unmount or stop that was not observed. The gate and CPU reporting do not need a running VM.
