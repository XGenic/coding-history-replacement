# Behavioral generation: gated operator handoff

This is offline runner development, **not authorization to start a host, use a GPU, read real tensors, calibrate, infer, download, or spend**. No live calibration, capacity, duration, throughput, temperature, or cost has been measured here. Synthetic controller tests are not model evidence. The parent boundary freeze is `95d20f72dd795bb56ff460d78cc5f371decae9a16c835df9364d71f5fb0310aa`; its protocol, prompts, plan and parser are unchanged.

## Before any separately authorized calibration

An independent approver must first review the sealed public `stage` directory and retain its `freeze.json` SHA-256 outside the host. Install only through the reviewed create-only offline bundle path, with independently supplied installer/archive pins. The host must already have the exact pinned Python/packages and both complete native checkpoint/tokenizer/config snapshots in its **local cache**. Missing dependencies, files or identities fail closed: do not install, fetch, switch revisions, quantize, change prompts, or fall back. The runner performs no SSH, provisioning, provider API calls or automatic provider shutdown.

Request a **fresh calibration-only** approval naming both evaluators, synthetic-only context/numerical/cached-generation/serialization diagnostics, the approved machine and GPU, and a new absolute run directory. Prior host access, historical rates, approvals or results confer no authority. A proposed wall limit (for example 1,800 seconds for both models combined) is only an unmeasured cap: it is not a feasibility or completion estimate. Request an explicit cap from the actual current all-in rate and accrued charges; do not quote an already measured calibration cost or runtime.

The externally authenticated `approval.json` has exactly these keys:

- `schema`: `behavioral-generation-approval-v1`; `stage_sha256`; `mode`: `calibration` or `science`; unique `approval_id`.
- `created_utc`, `not_before_utc`, `expires_utc`: explicit UTC RFC3339 strings ending in `Z`. The start window expires independently of the execution deadline.
- `host`: `hostname`, SHA-256 of the **exact bytes** of `/etc/machine-id` as `machine_id_sha256`, exact `gpu_uuid`, exact `gpu_name` as reported by `nvidia-smi`.
- `paths`: absolute `stage`, create-only `run_dir`, exact logical `python` (`sys.executable`), and resolved `python_realpath`. Venv interpreter symlinks are permitted only through the separately bound interpreter fields; stage/run paths must not contain symlinks.
- `budget`: `currency`, finite positive `all_in_hourly_rate`, nonnegative `accrued_spend`, UTC `as_of_utc`, and finite `cap` greater than accrued spend. The rate must conservatively cover **all ongoing charges**: GPU/CPU host, attached disks/volumes, networking/egress, taxes and any other continuing resources. If these cannot be represented by a conservative all-in rate, obtain a corrected approval rather than excluding them.
- `limits`: positive `wall_seconds`, absolute `kill_utc`, absolute `provider_deadline_utc`, positive `max_gpu_temperature_c`, and `min_free_disk_bytes`. Require `as_of <= created <= not_before <= expires <= kill`, with **at least 60 seconds between kill and provider deadline** for human/provider cleanup. Accrued spend plus rate times the entire interval from `as_of_utc` to the provider deadline must not exceed the cap; include manual stop/export/cleanup time and already-running resources, not just inference time.
- `supervision`: nonempty human `operator`, `provider_stop_owner`, `accounting_owner`, and `disconnect_safe: true`. These are named responsibilities, not proof that someone is watching or that billing has stopped.
- `calibration`: `null` for calibration. For science only: absolute original calibration `run_dir`, its independently retained `approval_sha256`, and its independently retained `return_sha256` (plain SHA-256 of `receipt.json`).

Do not fill these fields from an old approval or generate an approval by copying a receipt. The independent approver supplies the final approval bytes and digest through a separate trusted channel. Before launch, the operator must arrange provider-console access, a separately supervised provider deadline, and human accounting ownership. The code cannot validate a person's availability or enforce the external provider stop.

## Calibration command, after fresh approval only

These are future operator commands, not commands to run during offline development. Set every variable from the actual reviewed host paths and independently supplied pins; `RUN` must not already exist, and its parent must exist. Do not derive an expected digest from a file on the machine being verified.

```sh
# In a human-supervised local host console, after explicit new authorization:
tmux new-session -s behavioral-calibration
# Inside that tmux session, supply the approved absolute paths and external pins:
: "${PY:?approved absolute logical interpreter}" "${STAGE:?approved sealed stage}"
: "${RUN:?approved new absolute run directory}" "${APPROVAL:?fresh approval file}"
: "${STAGE_SHA:?independent freeze digest}" "${APPROVAL_SHA:?independent approval digest}"
"$PY" -I -B "$STAGE/run.py" calibrate \
  --stage "$STAGE" --run-dir "$RUN" --approval "$APPROVAL" \
  --expect-stage-sha256 "$STAGE_SHA" --expect-approval-sha256 "$APPROVAL_SHA"
# Launcher prints a detached controller PID, NOT a successful calibration result.
tail -F "$RUN/controller.log" "$RUN/watchdog.log" "$RUN/worker.log"
```

Keep the named supervisor monitoring the host and provider console. tmux may be reattached after disconnect; the detached controller and independent watchdog do not rely on the terminal. To request an operational stop, create `STOP` in the approved run directory (`touch "$RUN/STOP"`). This permanently interrupts the attempt; it is not pause/resume. A SIGTERM/SIGINT to the detached controller also requests STOP. A hung forward is bounded by an independent process, not just an in-model callback. A watchdog loss triggers the controller's subreaper cleanup of the orphaned worker. Simultaneous process/host/storage failure still requires the external human/provider control.

Only the worker may open a live model session, after stage/approval/host checks and a watchdog heartbeat. Offline flags and UUID visibility are set before it starts. The cooperative per-GPU flock and initial no-compute-process check reject collisions from another cooperating runner; they cannot exclude root, another user bypassing the lock, unrelated graphics use, hardware failure, or a provider reassigning resources. Use a dedicated approved GPU. Telemetry failure, stale heartbeat, thermal threshold, disk reserve, kill deadline, wall cap, budget cap or operator STOP fail closed. The guardian polls GPU telemetry with a bounded subprocess timeout; it can SIGKILL and reap a worker that does not return from a forward.

Calibration never forwards or tokenizes study prompts. It runs the engine's fixed synthetic diagnostics for each evaluator at that evaluator's frozen maximum input length, with the required 128 output-position reserve, then unloads that model before the next. Diagnostics measure actual context/cache/numerical/serialization behavior; they impose no A/B format/preference/scientific-success threshold. A failure does not authorize a retry, extra draw, changed model or looser gate. Request a genuinely fresh approval and new run path for any separately reviewed subsequent calibration.

## Durable evidence and cleanup

The new run directory and sibling `.behavioral-generation-*.spent` ledgers are create-only. Never delete them to retry. Approval bytes and approval IDs cannot be reused, and a science stage has a local one-use ledger. The operator must maintain global stage/attempt custody across machines and directory copies; a local filesystem cannot prove that another host never executed it.

`approval.json` preserves exactly the approved bytes. `launch.json`, `monitor.json`, `worker-state.json`, `sessions.json`, logs and `attempts.jsonl` provide operational evidence. Before every scientific call, the attempted cell is fsynced. Every completed raw scientific row is appended and fsynced to `rows.jsonl`; it has no parser result or score. A killed partial write is retained as `interrupted-row.bin`, while export keeps the complete newline-terminated prefix. A model session is recorded only after identity and calibration validation. No session or measured receipt is fabricated for an unopened or failed model.

`receipt.json` exports complete or partial status, actual valid-prefix/attempt counts, session evidence, row hash, wall time, loaded-or-possibly-loaded model, cleanup state, sampled peak GPU memory/temperature, and sample count. The peaks are **sampled GPU-wide telemetry**, not a guarantee of observing every instantaneous spike. `loaded_model` can name a model interrupted while loading; `released`/`worker_reaped` describe process cleanup, not a measurement that all device memory or provider resources vanished. An uninterruptible kernel process can resist SIGKILL: the receipt then reports `released: false`, the cooperative lock remains held, and the human must stop the host/provider. Do not treat a partial receipt as permission to resume, retry or top up any science cells.

The receipt's spend estimate uses the explicitly approved rate and accrued-spend UTC basis through its end timestamp, and reports the conservative projection to the provider deadline. It is **not an invoice or proof of stopped billing**. Both `provider_stop_confirmed` and `billing_stop_confirmed` remain false: the runner never automates or asserts provider shutdown. The provider-stop owner must separately stop the machine and every charged attached resource by the approved deadline; the accounting owner must reconcile actual charges, continuing volumes and final invoices. Keep their separate evidence. Clock rollback, missing telemetry and failed cleanup are not grounds to discount charges.

`receipt.sha256` is a convenience checksum only. Independently capture the plain SHA-256 of the exported `receipt.json` through the trusted supervisory channel before relying on it. Never let an untrusted return supply its own expected pin. Early launch failures before any model worker exists can leave claimed paths/logs without a valid receipt; preserve them, stop provider charges, report the failure, and never manufacture replacement evidence. Total host/storage loss can prevent any export; no program can promise durable output after that failure.

## CPU verification and a separately approved science run

Copy the **entire** calibration evidence directory, the sealed public stage, and the exact approval bytes to the verification machine. Supply independently retained stage, approval and receipt pins. Use the pinned Python/package environment; CPU verification authenticates metadata/tokenizer files but imports no GPU backend and reads no real weight tensors.

```sh
: "${CAL_RETURN_SHA:?independently retained calibration receipt SHA-256}"
"$PY" -I -B "$STAGE/run.py" verify \
  --stage "$STAGE" --run-dir "$LOCAL_CALIBRATION_DIR" \
  --expect-stage-sha256 "$STAGE_SHA" --expect-approval-sha256 "$CAL_APPROVAL_SHA" \
  --expect-return-sha256 "$CAL_RETURN_SHA"
```

Science needs a second, fresh externally authenticated approval **created after** the accepted calibration finished, with a new approval ID/bytes, current rate/spend/deadlines, exact host/path/resource bindings, and the exact accepted calibration approval+return pins. A complete calibration is necessary, not automatic spending authority or a performance promise. Use the actual measured calibration evidence to request the new bounded science budget and time; no estimate here is a measurement. Put the authentic calibration evidence at the science approval's original absolute `calibration.run_dir` on the execution host. Launch inside a newly supervised tmux session with the same command shape but `science` instead of `calibrate` and the fresh science approval/path/pins.

Science revalidates identity and reruns synthetic gates **on the same newly opened backend session** immediately before each model's cells. Only one model is resident at a time. The original pair-major plan and prompt JSONL stay byte-identical: execution takes the Qwen cells in their original relative order, then the Ministral cells in their original relative order, looking up each prompt at its original plan index. This changes no cell/seed/input. Every prompt's exact text bytes, native token IDs/hash/count and label-token identities are checked before its single call. The engine's raw payload receives parser-independent ID/stop/decode/first-piece/probability validation before append. Infrastructure failure terminates science; absent/invalid rows never become NO_ANSWER.

For a science return, copy **both** the complete prior calibration evidence and the new science evidence. Retain their separate approval/receipt pins independently. If the calibration directory was relocated (for example, the original host volume is detached), offline verification accepts an explicit local read-path override without changing any approval bytes or authenticated pins:

```sh
"$PY" -I -B "$STAGE/run.py" verify \
  --stage "$STAGE" --run-dir "$LOCAL_SCIENCE_DIR" \
  --calibration-run-dir "$LOCAL_CALIBRATION_DIR" \
  --expect-stage-sha256 "$STAGE_SHA" --expect-approval-sha256 "$SCIENCE_APPROVAL_SHA" \
  --expect-return-sha256 "$SCIENCE_RETURN_SHA"
```

The override is CPU return intake only, not a way to relax live approved paths. Partial returns remain valid operational evidence with explicitly missing cells; they are never completed scientific tables and never authorize reruns. Preserve all original journals, ledgers, approvals and pins for independent review.

## Timing and numerical risks

The external launcher checks the approval start window before claiming the path and records its stage/approval-bound start in `authorization.json`. Later controller/worker startup uses that recorded start rather than treating an elapsed start window as permission to discard a consumed attempt; current absolute kill and budget limits still apply. Wall time includes controller/worker startup from that external start. A return is complete only if its **receipt export** finishes by the earlier of start plus approved wall time and the absolute kill deadline, and remains within the provider/funded limits. A late export or cost overrun remains truthful partial evidence, with operational violations reported by CPU intake, even when every model call finished. No cleanup grace promotes a late return and no timing failure authorizes another try.

Qwen has 248,320 full-vocabulary output logits but 248,070 native tokenizer entries. The sampler does not mask or condition away unmapped IDs. A sampled ID without a lossless native piece fails that attempt operationally: it is not NO_ANSWER and permits no retry or top-up. Fresh cached/full-prefix parity and its frozen tolerances have not yet been demonstrated on an A100 here. Authenticated native Qwen mixed precision is not a numerical bridge to old scores. Failed calibration blocks science; none of these gates promises runtime feasibility.

