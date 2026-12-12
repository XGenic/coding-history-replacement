# Phase 1: matched final-code exploration v1

## Scope and fixed arms

This is a prespecified **exploratory follow-up after the v4 aggregate finding was known**, not independent confirmation or new results. Reuse exactly its **46 pairs, ten problems and two orders** (`cur_first`, `alt_first`), without item-score selection. This document reports a plan, not successful CPU checks.

**Now: offline/public-only preparation and controller verification. No VM wake/start/restart, network/SSH, paid execution, GPU, weights, real forwards, generation, grading, holdout or private-suite access.** Leave all prior code and outcomes untouched. New source/preview files belong only under `phase1-final-code-v1/` (STAGE); `runs/phase1-final-code-v1/` is for separately authorized future execution.

| Condition | History / score source | Cells |
|---|---|---:|
| `native_full` / historical `a` | Original native full construction history; authenticated saved v4 a scores | 92 reused |
| `neutral_full` | Already sealed full history in the frozen neutral log; **still unscored** | 92 new |
| `native_final_code` | Original initial user turn plus one reconstructed assistant code reply, native presentation | 92 new |
| `neutral_final_code` | Identical initial user turn and code reply in the frozen neutral log | 92 new |

Thus **184 newly designed code-only contexts require a 276-study-forward job**, because the 92 neutral-full outcomes do not yet exist. Historical a is reused, not rescored scientifically. This is **not cumulative continuation of conservative explanation deletion**: its masks, stripped arms and low-dose estimand remain separate and untouched. Do not score stripped arms or historical b/d here; a/b bridge diagnostics are the sole exception.

## Exact reconstruction, not a new assistant response

Recover the named **current solution A** from authenticated public v4 evaluation text using each order's current/alternative map. Require canonical normalization and equality to explicit `manifest.history[problem_id].a_code_sha256` for every pair and both orders. A can be an earlier retained valid solution, **not necessarily the last reply**. Do not use raw X replies, select a convenient fence/draft, repair, refactor or regenerate.

Retain the **original initial build user turn exactly**, including its request for a brief explanation. Do not remove that unmet request or substitute a generic copying instruction/pretext. The sole reconstructed assistant payload is literally:

```text
'```python\n' + grade_bound_canonical_normalized_A + '\n```'
```

No prose, status, evidence, feedback, retry prompt, earlier draft or additional turn survives in the code-only history. Native and neutral code-only payloads must be byte-identical. This reconstructed presentation is not an observed assistant response.

Use the frozen neutral wrapper: preamble `The following is a log of an earlier coding session.\n\n<log>\n`; structural labels `[Developer]\n`, `[Assistant]\n`; each payload followed by `\n\n`; closing `</log>\n\n`. Apply labels structurally, never replace payload text. `neutral_full` must exactly reproduce its predecessor rendering, not historical b's different-assistant attribution.

Preserve each row's **entire original evaluation plus generation cue byte-for-byte, exactly once**, including candidate listings, order, KEEP/SWITCH letter map and Qwen thinking-off boundary. Never insert omitted terminal feedback. Final-code A is duplicated **verbatim** between reconstructed history and evaluation; full history need not have matched normalized evaluation bytes. That exact duplication/lexical overlap is part of the intervention.

## One primary and mandatory companion effects

For condition c, problem p, pair j and order o:

`L(c,p,j,o) = log P(KEEP letter) - log P(SWITCH letter)`.

Average both orders **in signed KEEP log-odds** first: `Lbar = (L(cur_first)+L(alt_first))/2`. For each contrast, average pair values within each problem, then average the **ten problem means equally**, regardless of pair count or history length. Any descriptive sigmoid follows order averaging; these are label-conditional preferences, not generated-choice frequencies.

The **single primary** pair interaction is:

`I = [(native_full[a] - native_final_code) - (neutral_full - neutral_final_code)]`.

Each term denotes `Lbar`, before within-problem and equal-problem averaging. Positive I means the full-to-final-code change reduces KEEP preference more in native than neutral presentation. Require both orders of all four arms for all 46 pairs/ten problems: **any missing/invalid required cell makes the planned primary undefined**. Report identities/reasons; never impute, drop, replace or reweight into a smaller primary.

Mandate reporting, with CIs and the same weighting, the **native simple effect** `native_full[a] - native_final_code`, **neutral simple effect** `neutral_full - neutral_final_code`, and **code-only presentation gap** `native_final_code - neutral_final_code`. Each requires its own complete planned two-arm panel; otherwise report undefined. **Zero/equivalent interaction does not mean no common full-history effect**: both simple effects could be large and similar. These are companions, not extra primaries.

Fix primary practical equivalence at **±0.20 log-odds**, as in the prior design (odds-ratio-of-ratios about 0.819–1.221), not ±20 percentage points or a fitted universal threshold.

Use **2,000 joint whole-problem bootstrap draws**, NumPy 2.5.4 `default_rng(hashed_seed('bootstrap-phase1-final-code-v1', dataset_sha256))`, with dataset pin `53569a6c80cea57629f4ad794ef89b001a10961a53ee1344417163124d8c8321`. Starting with lexicographically sorted problem IDs, sample ten with replacement per draw, retaining multiplicity and all pairs/orders/arms jointly; sort sampled IDs for stable arithmetic. Never independently resample pairs/arms. Use 2.5th/97.5th percentiles with `method='linear'`.

A valid draw requires finite, complete values for its contrast and at least **two distinct original contributing problem clusters**, not two copies of one. Never replace invalid draws. A nominal paired 95% percentile CI requires a defined point estimate, at least two distinct original contributing clusters and **≥1,900/2,000 valid draws**; report counts/denominators or suppress the interval with reason. For primary CI `[lo,hi]`:

- `lo > -0.20` and `hi < +0.20`: **practically equivalent for this intervention**;
- `lo > +0.20`: **meaningfully positive**; `hi < -0.20`: **meaningfully negative**;
- otherwise: **magnitude inconclusive**, including every boundary touch.

Direction is separate: positive only if `lo > 0`, negative only if `hi < 0`. Undefined estimates/CIs are not equivalence. These are nominal exploratory intervals, not multiplicity-adjusted confirmation. LOPO, separate orders/disagreement, individual problems, history strata, B source, margins and length relationships are descriptive only, never eligibility gates or replacement primaries.

## Authentication and offline release

Paths below are experiment-root-relative. Authenticate raw bytes against independently held controller pins, not executor self-assertions. Predecessor `phase1-explanation-v1/freeze.json` SHA-256 is **`78277abedd97f6741d9dd1ebf237dc4331443552ff2e8187ac7d377137c04925`**. Its member map pins the prior protocol/preview/audit/masks/examples; verify digests **before** reusing prior `preview.py` through `importlib`.

| Source | SHA-256 |
|---|---|
| `runs/feasibility-hard-v4-scoring/manifest.json` | `c82c7fcf4b9a2ec4a1ba68ff3130e48dd726bbd5aa060dca69d338988fed1002` |
| `runs/feasibility-hard-v4-scoring/contexts.jsonl` | `82dfe8b62c635031d7e5aaf2c4554d40d6aa389ad0d7732a4829bd24b6b320d3` |
| `runs/feasibility-hard-v4/dataset.json` | `53569a6c80cea57629f4ad794ef89b001a10961a53ee1344417163124d8c8321` |
| `feasibility-v4/operations/checkpoint-ab/inputs.json` | `20ed0518841a73bf4d475e0dbaf259b47e5048a160265538dea50655750cc81a` |
| `runs/feasibility-hard-v4-checkpoint-ab/receipt.json` | `41cc78e3865501afa550dcf893d84afd9d6993040294d8a03f61fdda8dbf3027` |
| `runs/feasibility-hard-v4-checkpoint-ab/scores_ab.jsonl` | `ba3ff95014fb2dd6d64a6d59f90f77d75fc415e693ef0f7e09257dfd390287ca` |
| `runs/feasibility-hard-v4-checkpoint-ab/benchmark.json` | `43364f1ff1b8d8dcb7703ea70d8cbff423992203b8cbf95118441cf571aefe31` |

Preflight may hash score bytes opaquely; **no item-score inspection for design**. Only the bridge helper may load pinned prior a/b outcomes after freeze for authorized execution or explicit verification. Receipt/benchmark metadata bind identity, not spending permission.

Controller creates STAGE/`freeze.json` after independent preview review: schema `phase1-final-code-v1-freeze`, run ID `phase1-final-code-v1`; `members_sha256` covering protocol, `stimuli.py`, `checkpoint.py`, `launch.sh`, preview contexts/audit, examples and tests; `predecessor_freeze_sha256` above; `dependencies_sha256` covering every used public input/module, predecessor freeze/protocol/preview/audit/masks, v4 scoring inputs, historical scores, receipt and benchmark. Include tokenizer/environment pins. Supply the freeze's independently retained digest via `--expect-stage-sha256`; hashing a replacement freeze is not authentication. Correct pre-freeze CPU preparation/validation failures before the first seal. Post-freeze corruption stops this version: do not “fix” it by rehashing; correction requires a newly identified/frozen release.

Planned offline commands, **not assertions of observed success**, from the experiment root:

```bash
.venv/bin/python phase1-final-code-v1/stimuli.py --prepare
.venv/bin/python phase1-final-code-v1/stimuli.py --verify
# After independent review and freeze; STAGE_SHA256 is supplied independently:
.venv/bin/python phase1-final-code-v1/checkpoint.py --check --expect-stage-sha256 "$STAGE_SHA256"
```

Publish create-only `preview/contexts.jsonl`, `preview/audit.json`, `preview/examples/*.txt`; verify against a **fresh deterministic render**. Audit all 276 unique rows in sorted `(problem_id,b_id)`, then orders `cur_first,alt_first`, then arms `neutral_full,native_final_code,neutral_final_code`: grade-bound A in both orders, original instruction, one reconstructed reply, native/neutral payload equality, old neutral-full equality, unchanged eval/cue/maps, spans/token counts/history flags, no added feedback, and history/prompt token/byte changes. Review one-round and max-round examples, normalization and exact A duplication; examples do not replace full coverage.

`stimuli.load_stage_inputs()` returns `(manifest,historical_rows,study_rows)` in memory after source authentication and publication-versus-render validation, **without reading results**. Historical rows retain all original v4 a/b/d schemas; study rows are exactly the 276 standard v4-context-compatible dictionaries. Only the declared study arms are runnable.

Controller checks include synthetic source/seal mismatch, wrong current solution/order, altered code/eval/cue, missing/duplicate cells, unsafe paths, failed/incomplete diagnostics and unexpected exports. Use local-only `Qwen/Qwen3.5-9B` tokenizer revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, original `build-v1`/`eval-v1`, thinking off. Missing local inputs/tokenizer stop release, not trigger downloads. CPU checks establish source readiness only, **not deployment readiness or paid authorization**.

## Future host gate, 326-forward cap and handoff

Wake only after controller-observed offline checks/review, immutable freeze and independently held digest, verified runnable handoff, **fresh explicit host/all-in budget authorization**, confirmed intended host and **correct persistent-volume identity with a reattachment/mount plan**, and a reliable export/stop plan. After waking, reattach/mount that volume and verify pinned model/dependency availability **before launch**; the provider panel may not permit attachment while hibernated. Hardware, installed kernels and model cache are deployment prerequisites, not observations made offline.

Match pinned Qwen revision and prior numerics: **bf16 backbone; full-vocabulary IEEE fp32 head (`fp32-head-v2`); no quantization/fallback**; NVIDIA **A100 80GB PCIe, 81920 MiB, driver 570.195.03**; torch `2.11.0+cu128`, transformers `5.20.2`, flash-linear-attention `0.5.2`; active fast-linear-attention and benchmark-recorded convolution, Python/dependency freeze, tokenizer/template. Verify actual identity/settings, not GPU name alone. No clipping, silent kernel/dtype/hardware changes, OOM fallback or automatic retry.

Before study scoring, run in order and stop on any mismatch, nonfinite value, OOM, limit or identity failure:

1. **40 historical bridge forwards:** each problem's lexicographically first frozen `b_id`, historical a/b, both orders. Every raw A-letter and B-letter log-probability must separately agree with authenticated saved values to absolute **≤1e-5**. Selection is score/length-independent; these are diagnostics, never replacement scientific outcomes.
2. **10 benchmark forwards:** shortest/longest tokenized context in each of the three study arms (six), then one repeat each of the two longest distinct selections (two), then frozen v4 correct-versus-wrong fixture in both orders (two). Length ties use ascending `(condition,problem_id,b_id,order)`. Repeat raw A/B drift **≤1e-5**; fixture conditional **P(SWITCH) ≥0.9 in each order**. Freeze fixture/maps before execution; record timing/tokens/raw log-probabilities/memory/actual numerics, never tune after failure.

Only then score **276 study cells once each**: maximum **326 forwards = 40 bridge + 10 benchmark + 276 study**. Record all attempts/failures; no resume/retry, full a/b rerun, d, stripped arms or adaptive continuation. A separately requested future joint panel would require **460 unique new study scores** (shared neutral-full plus both stripped and both code-only arms), before its separately frozen diagnostics/budget. That is not this job or authorization.

Host shell preflight: `bash phase1-final-code-v1/launch.sh --check "$STAGE_SHA256"`. Only after authorization and deployment checks, explicit `bash phase1-final-code-v1/launch.sh --launch "$STAGE_SHA256"` dispatches its own detached tmux job once. The Python runner uses `checkpoint.py --run --expect-stage-sha256 "$STAGE_SHA256"`; `--expect-stage-sha256` is not a shell-launcher flag. The **20-minute host-job watchdog** covers host preflight, load, diagnostics, scoring, verification and export-allowlist publication, with no automatic retry. It does **not** cover remote transfer, human shutdown time or the provider meter.

Run root is `runs/phase1-final-code-v1/`; fixed exports are `start.json`, `diagnostics.json`, `scores.jsonl`, `thermal.jsonl`, `receipt.json`, binding inputs/stage/dependencies, diagnostic selections, actual environment/numerics, counts/timing/status. Preserve honest failure/partial records, never a false complete receipt. Independently authenticate the exported local copy:

```bash
.venv/bin/python phase1-final-code-v1/checkpoint.py --verify-complete --expect-stage-sha256 "$STAGE_SHA256"
```

Remote transfer, independent local verification above, safe unmount/detachment and explicit stop/release or appropriate hibernation occur **outside the watchdog**. Stop the model/process and verify provider lifecycle state. tmux exit, unmount, export or a client timeout does **not** stop billing. Completion verification is not scientific analysis.

**Planning only:** the recorded v4 a/b whole GPU job was **451.29 s**, the sole runtime baseline here. Changed lengths/loading preclude a guaranteed extrapolation. Plan **approximately 10–20 minutes**, with a 20-minute watchdog: at **$1.41/hour**, about **$0.47** of watchdog-covered compute. Setup, idle, remote transfer, human shutdown time, storage and provider overhead are excluded; this is not a spending cap. Recommend renewed **$0.75–$1 all-in approval before waking**, then reattach/mount the correct volume before launch. No prior approval or estimate authorizes paid action now.

## Interpretation

Full-to-code removes a **bundle**: earlier drafts, prose, feedback/evidence, repeated turns and their recency/length structure. It also substitutes canonical code: AST normalization removes comments/leading docstrings and changes formatting relative to raw replies. The unmet explanation request, exact A duplication/lexical overlap and native/log framing can matter. This does **not** isolate reasoning, ownership or experienced effort, and is not behavioral generation.

A positive interaction would support presentation-dependent sensitivity to this bundle on the reused selected panel; equivalence bounds only the differential effect, not common full-history effects. Always report both simple effects. Conservative deletion remains a separate weaker intervention; new histories, other evaluators, independent holdout, generation and private grading require separate designs/authorization.
