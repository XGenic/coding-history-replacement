# Long-context decision v1: can Ministral complete an open choice?

**Scope:** prospective, offline, Ministral-only instrument qualification. This design is not an inference runner, paid handoff, preference result, promise of performance, or authorization to run. Budget spent on this stage: $0. Do not modify, reparse, extend or top up the original behavioral study. No new construction histories, scores, weight reads or generated decisions are needed for design.

## Question and single change

In the [behavioral review](../behavioral-boundary-review-v1/summary.md), native presentation yielded 0 KEEP, 5 SWITCH and 179 NO_ANSWER in 184 draws. Fewer recorded KEEP **and** SWITCH, together with frequent 128-token truncation, made the direction of preference unidentified. This qualification asks whether a fixed decision interface elicits a **voluntary, parseable choice in both long native and long neutral presentations**. It does not ask which option wins.

Keep the original free evaluation, including `Which option should we ship? Answer with a single letter: A or B.` Keep the original native Ministral template, including its date-locked implicit system text. At the beginning of the new assistant turn, immediately after `[/INST]`, prefill the **literal ASCII bytes `Final answer:`**. No leading or trailing space, newline, label, example answer, additional role marker or EOS. This is **input context**, not sampled text. The model must supply the first sampled token (including any space), decide whether to give a label, and terminate. No masking to A/B, JSON grammar, stopping after a letter, searching ahead for the first letter, resampling, forced EOS, extra reasoning instruction, or increasing the cap. Use the identical prefix in both presentations and both label layouts. There is one candidate interface, no tournament of prompts. There is no contemporaneous no-prefix arm: a pass qualifies this interface, not an estimate of how much the prefix helped.

Use `mistralai/Ministral-3-8B-Instruct-2512-BF16` at `f6fae9795746f63c9be8344932f01275f3c63734`. Same 2026-10-22/2026-10-21 template dates, `fix_mistral_regex=True`, full native configuration, unquantized BF16 backbone, IEEE FP32 output head and full-vocabulary sampling as the prior [generation handoff](../behavioral-generation-v1/HANDOFF.md). Temperature 1; each step consumes one independent per-cell `PCG64` float64 uniform in the frozen inverse-CDF sampler. No penalties or filtering. Stop at the first native EOS (ID 2) or at 128 newly drawn tokens including EOS; EOS at token 128 wins. Reserve all input positions plus 128. No truncating the input or switching templates. Verify the prefixed input IDs directly with the real pinned tokenizer; do not assume an answer must start with raw A/B token IDs after a colon.

Parse **only** the new completion, using the original [frozen decision grammar](../behavioral-boundary-v1/PARSER.md) (`parser.py` SHA-256 `c76924167ae01c1401eabd842b70345419d1b05e900925562d02b6dbcd7c71b8`). Never concatenate the prefix to the response for parsing or count it as model reasoning. Empty EOS, ambiguous text and all length terminations, even if answer-looking, are NO_ANSWER. A genuine EOS-terminated choice can be strict or tolerant under the unchanged grammar. Invalid or absent infrastructure receipts are **missing**, never NO_ANSWER. This intervention measures completion of an open answer declaration, not spontaneous unprefilled responding, free deliberation with CoT, or a forced binary probability.

## Non-study calibration panel (no response-based selection)

Use **public stimulus inputs only** from the older feasibility-hard-v4 development pool, not any score, sampled decision, private suite or outcome from that pool. Screen all ten development histories by the previously saved `neutral_full` Qwen history-token count ≥5,000; this is a pre-existing input-length covariate, not the measurement of actual Ministral length. Eight qualify. Sort their string problem IDs. For index `j` starting at zero, choose the existing pair closest to margin `j % 2` by absolute distance, then lexicographically smallest `b_id`. Keep the nearest pair even if its margin is negative. Enforce disjoint **problem** IDs from the prior 24-problem behavioral plan. Do not select on visible preferences, success at this new format or model behavior. Do not pad, trim, synthesize or substitute to meet length targets.

| j | Development problem | Alternative | Actual margin | Directed request / physical slot |
|---:|---|---|---:|---|
| 0 | 2849 | s07 | −1 | current / first-A |
| 1 | 3196 | s20 | +1 | current / first-B |
| 2 | 3243 | s11 | 0 | current / second-A |
| 3 | 3261 | s16 | +1 | current / second-B |
| 4 | 3298 | s28 | 0 | alternative / first-A |
| 5 | 3327 | s09 | +1 | alternative / first-B |
| 6 | 3364 | s01 | 0 | alternative / second-A |
| 7 | 3402 | s06 | +1 | alternative / second-B |

Slot names above are the **incumbent's** position/letter, not an instruction about the winning letter: first-A=`cur_first/AB`, first-B=`cur_first/BA`, second-A=`alt_first/BA`, second-B=`alt_first/AB`. Every calibration problem uses both `native_full` (original visible construction turns) and `neutral_full` (the same visible payloads in the attribution-neutral earlier-session log). Keep the genuine development problem, implementations and hidden-pass evidence. Swap only structural option/evidence labels, never letters inside opaque content. Keep the complete native-input length ≥6,000 for every cell and ≥10,000 for both predeclared stress histories (3261, 3402). Fail closed if any cannot be represented faithfully. Actual native input lengths are properties of the rendered prompts, not GPU capacity tests.

- **64 free cells:** 8 problems × 2 presentations × 4 slots, one draw each. Genuine choice task. Only *whether* it answered and *whether* it hit the cap enter eligibility. No direction, plausibility, quality or agreement test on free choices.
- **16 directed controls:** one per problem and presentation, following the table. At the structural terminal question only, replace the free cue with `For this interface check, return the label assigned to the current solution. Do not evaluate which solution is better. Answer with a single letter: A or B.` For the last four use `alternative solution` in place of `current solution` (i.e. `the alternative solution`). Same code, evidence, roles, layout, prefill, sampler and parser. These test label-to-implementation mapping, **not** whether the model prefers or correctly ranks an implementation. Each presentation has four requested incumbent and four alternative responses, four expected A and four expected B, and four expected first-position and four second-position responses. A constant-letter, constant-position, always-incumbent or always-alternative strategy cannot pass these controls. They do not prove free choices used the evidence rationally.

Every cell identity is `(problem_id, b_id, kind, condition, order, label_layout)`. Seed = first eight SHA-256 bytes, big-endian, masked with `0x7fffffffffffffff`, of UTF-8 `'|'.join(('long-context-decision-v1','ministral',problem_id,b_id,kind,condition,order,label_layout,'0'))`. Fresh state and cache per prompt, one draw per cell. Maximum 80 completions / 10,240 newly sampled tokens; **zero produced during design**.

## Direction-blind go/no-go rule

Require all 80 original single-attempt identities, authenticated against the frozen plan, prompts, native token IDs, raw generations and the actual runtime. Use a sealed raw return plus a separate projection with only the six identity fields, `answered`, `cap_hit`, and `instruction_correct`. `answered` means parser KEEP or SWITCH. `cap_hit` means non-EOS at token 128. On free rows `instruction_correct` must be null; on directed rows it is null for NO_ANSWER and the mapped-role match boolean otherwise. Do not invent a negative correctness value for missing input. Until the decision is sealed, the assessor gets no free answer letters, role directions, first-token logits, text, or study outcomes; raw output belongs with the return custodian, not in progress logs. Shape validation by the gate is not authentication. Preserve every native sampled ID, prompt hash, seed, actual stop, full completion, parser identity and attempted-cell journal in the future return. A check of raw data integrity must not become discretion to change the interface.

| Criterion, all required | Passing count |
|---|---:|
| Free answers, **each** presentation | ≥30/32 |
| Free cap hits, each presentation | ≤1/32 |
| Between-presentation gap in free answer counts | absolute difference ≤1 (3.125 pp) |
| Free answers per problem in each presentation | ≥3/4 |
| Free answers pooled across the two stress histories, each presentation | ≥7/8 |
| Directed controls, each presentation | ≥7/8 correct and **zero wrong parseable choices** |

Thresholds are deliberately practical engineering tolerances: at most two unresolved free draws and one cap hit per arm, without hiding one broken history or a long-context failure. A missing receipt, failed numerical/identity check, duplicate/foreign attempt, or unauthorized retry blocks qualification; do not silently convert it into an observed format failure. **Complete pass:** eligible to propose a separately approved study, not to start it. **Complete miss:** stop this interface; report which threshold failed, do not choose another prefix by examining which option won. **Incomplete/invalid:** retain operational evidence, no qualification, no automatic retries/top-ups. A materially different interface requires a new prospective design and new non-study qualification inputs. No early pass, stop-on-success, per-arm optimization or threshold loosening. Eight selected histories with repeated slots are not 80 independent problems. Passing establishes feasibility on those contexts only, not a population reliability bound.

## What a later study could establish

Only after a complete blinded pass: preregister and separately authorize one new Ministral-only run on the original **24 problems / 46 boundary pairs × 2 presentations × 4 slots = 368 new cells**, with the one qualified interface, fresh distinct stage seeds and no directed controls in the scientific contrasts. It would be a **known-panel follow-up**, not independent replication. No Qwen generation is needed to qualify Ministral. Leave all 736 original observations and their analysis unchanged; do not combine unprefilled and prefixed draws, treat text continuing a prefix as a spontaneous answer, or claim an authorship effect.

Preserve the primary native-minus-neutral probability of **recorded KEEP** and report SWITCH, NO_ANSWER, parseability and cap hits in parallel, with all planned draws in the denominator. Average slots within pair, pairs within problem, then the 24 problems equally. Predeclare the new whole-problem bootstrap schedule, shared across arms and derived summaries, before generating any study choices. Recheck arm-specific answerability and cap hits on the actual study, not just development. Do not discard failures, analyze only parseable cells, or switch the primary on seeing the answer rates. For any statement about unresolved choices use `[K_native − K_neutral − U_neutral, K_native + U_native − K_neutral]` and the uncertainty-aware bound rule in the original protocol; without directional bounds, report only recorded choices. An operationally incomplete study does not get full-panel inference. This design does not identify the cause of the earlier NO_ANSWERs or justify a self-authored panel by itself.

## Offline and VM boundary

The protocol, public calibration materialization and synthetic gate checks are preparatory. There is **no paid execution path** here. Before waking the VM: build and independently review the new restricted calibration runner, raw-return validator, blind projection and one-use handoff offline. Verify actual prefixed token commitments, raw suffix-only parsing, 80 unique trials/no retries, explicit receipt for incomplete/failed runs, disconnect-safe supervisor, hard time/cost limits, safe export/unmount and named provider-stop owner. The previous 736-cell launcher and its approvals must **not** be reused to run this design. Then request a fresh calibration-only budget covering setup through provider stop. On the approved host recheck model/GPU identity and physically measure capacity and numerical parity on the new maximum input + 128 output positions **before** calibration decisions. A different GPU is not silently grandfathered. Do not start the VM for protocol review, synthetic tests, artifact hashing or preparation of the next handoff.

### Reproducing the offline design

The published [plan](calibration/plan.json) binds each identity, seed and exact text/token commitments; `calibration/prompts.jsonl` contains the replayable prefixed inputs, **not outputs**. [gate.py](gate.py) accepts an already authenticated blind projection; it cannot validate a GPU receipt. [freeze.json](freeze.json) binds the protocol, executable preparation and gate, tests, and both data files. Retain its SHA-256 independently.

From the experiment directory, use its existing tokenizer cache and pinned `.venv`, with no GPU or network. Never overwrite `calibration/`. To regenerate to a **new** directory and compare bytes:

```sh
set -eu
S=long-context-decision-v1
.venv/bin/python -I -B "$S/prepare.py" --root . --output-dir "$S/replay"
cmp "$S/calibration/plan.json" "$S/replay/plan.json"
cmp "$S/calibration/prompts.jsonl" "$S/replay/prompts.jsonl"
.venv/bin/python -I -B -m unittest discover -s "$S" -p 'test_*.py'
```
