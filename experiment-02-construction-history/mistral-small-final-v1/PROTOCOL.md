# Mistral Small: final prospective cross-evaluator study

## Finite decision and present authority

This is the **last planned cross-evaluator attempt in this study**, not a model search. Select only **`mistralai/Mistral-Small-24B-Instruct-2501`**, revision **`8f4e4ef338fcc155464a42e15580e27a3bc91dd9`**, before any of its outputs. If separately approved, permit **one cold-start calibration attempt**, with one draw per frozen cell. A complete joint pass permits consideration of the separately funded, already specified transfer below; it does not authorize it. A miss, numerical or operational error, invalid/partial return, or unaffordable complete transfer ends this attempt. No retry, resume, top-up, replacement checkpoint, new cue/panel, increased output limit, relaxed gate or alternative numerical regime. After the final eligible transfer, write up the result whether positive, negative, null, inconclusive or invalid; none authorizes another study/model switch here.

Current work is metadata/input preparation and CPU engineering only. It authorizes **no VM, SSH, GPU, paid work, official weight access or inference**. No Mistral Small calibration or scientific outcome is asserted in this document. Prior studies remain unchanged. An eventual separately funded transfer startup must reauthenticate the same checkpoint/runtime and pass same-session engineering QA at the actual study maximum; it is not permission to repeat the calibration panel or replace a failed attempt.

## Evidence already known; disclose the complete lineage

This design follows known outcomes, so it is prospective for Mistral Small, **not** a blind independent replication of the whole research program. Preserve failed and successful attempts together in the final report:

| Earlier stage | Actual evidence and its limitation |
| --- | --- |
| Qwen development/rehearsal and baseline probes | [Repository development record](../README.md#dev-run-v1) and [Granite panel exclusion/provenance ledger](../granite-calibration-v1/input/plan.json) retain earlier development identities and extraction/numerical work. These are not new scientific replications or qualification cases. |
| Qwen feasibility v4 | [Frozen review](../feasibility-v4/operations/review-ab/summary.md): 10 selected problems/46 pairs, native versus explicitly third-party log contrast +0.781 signed KEEP log-odds, nominal 95% CI [+0.490,+1.127]. This older wrapper and selected panel are not the present neutral-log contrast. |
| Qwen exploratory final-code follow-up | [Frozen result](../phase1-final-code-review-v1/result.json): same 10 problems/46 pairs, full-versus-final-code interaction +0.382091, nominal CI [+0.082424,+0.672816]. [Explanation-removal protocol](../phase1-explanation-v1/PROTOCOL.md) documents a pre-release mask correction, not an additional completed model result. |
| Qwen independent final-code replication | [Frozen review](../replication-final-code-review-v1/summary.md): 29 problems/126 pairs, interaction +0.310163 [+0.131822,+0.489927], with substantial order heterogeneity. This had final-code arms; the proposed Mistral transfer does not. |
| Qwen length-matched and letter controls | [Matched-history review](../length-matched-control-review-v1/summary.md): residual +0.726825 [+0.511291,+0.955256]. [Letter-counterbalance review](../letter-counterbalance-review-v1/summary.md): positive grand residual +0.677689 but opposing diagonals and a larger descriptive letter than position component. These controls are known-panel follow-ups, not isolated ownership mechanisms. |
| Ministral FULL scores | [Frozen review](../ministral-full-transfer-review-v1/summary.md): all 1,008 scores present; `grand_F = -0.715072` [-0.879244,-0.538888], with strong letter dependence. Its passed synthetic/numerical diagnostics did not establish voluntary choice behavior. |
| Unprefilled Qwen/Ministral boundary generation, including its separate engineering calibration | [Frozen review and calibration lineage](../behavioral-boundary-review-v1/summary.md): all 736 planned draws present. Qwen answered almost always; Ministral native/neutral raw NO_ANSWER counts were 179/184 and 117/184. Ministral recorded KEEP delta was -17.3 pp, but unresolved-choice bounds [-86.3,+81.0] pp did not identify a preference reversal. Exact first-label mass and generated behavior differed sharply. |
| Ministral `Final answer:` interface attempt | [Frozen failed qualification](../long-context-decision-review-v1/summary.md): all 80 attempted; free answers 0/32 native and 1/32 neutral, directed correctness 4/8 in each, with parseable wrong controls. The proposed 368-cell prefixed study was stopped. No reparsing or longer generation rescues it. |
| Granite calibration attempt | [Frozen assessment](../granite-calibration-v1-20261211T0419Z-operation/assessment.json) and [failure diagnostic](../granite-calibration-v1-20261211T0419Z-operation/diagnostic.json): short synthetic cached/full raw-logit difference 0.372913 exceeded the frozen 0.25 limit **before any calibration draw**. Attempted/completed calibration cells were 0/0 of 80; behavioral and mass gates were unmeasured, not failed behavioral observations. No Granite science launched. |
| Granite follow-up engineering diagnostic | [Frozen diagnostic](../granite-decode-diagnostic-v1-20261211T0454Z-operation/diagnostic-result.json): no sampling/calibration/science; reproduced the original endpoint and found short-path drift as early as step 1 (0.439716). Adapter and upstream were byte-equal within each cached/full path. This did not relax the gate or qualify Granite. |

The final report must name each lineage above, distinguish preparation, engineering, qualification and science, and retain operational failures/partial coverage. No unsuccessful evaluator/interface is silently omitted. Historical estimates are context, not numerical acceptance targets or extra independent observations. Mistral Small and Ministral are distinct checkpoints from the same vendor: this is not a clean new-family, size-only or architecture-only comparison.

## Sole checkpoint and authentic interface

Primary official sources are the pinned [model card](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/8f4e4ef338fcc155464a42e15580e27a3bc91dd9/README.md), [config](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/8f4e4ef338fcc155464a42e15580e27a3bc91dd9/config.json), [native template](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/8f4e4ef338fcc155464a42e15580e27a3bc91dd9/chat_template.jinja), [system prompt](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/8f4e4ef338fcc155464a42e15580e27a3bc91dd9/SYSTEM_PROMPT.txt), [checkpoint index](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/8f4e4ef338fcc155464a42e15580e27a3bc91dd9/model.safetensors.index.json) and [official revision tree](https://huggingface.co/api/models/mistralai/Mistral-Small-24B-Instruct-2501/tree/8f4e4ef338fcc155464a42e15580e27a3bc91dd9). The frozen local `model/` metadata and `model-lock.json` bind those bytes, repository/revision, and the SHA-256/size of **exactly ten official Hugging Face BF16 shards**. Never substitute consolidated weights, another format, quantization or another revision. Metadata/index checks are not observed tensor authentication or a successful load.

The pinned config is `MistralForCausalLM`, 40 layers, hidden size 5,120, 32 query heads, 8 KV heads, **explicit head dimension 128** (not hidden-size divided by query-head count), untied output head, vocabulary 131,072, BOS 1, EOS 2, no sliding window and maximum 32,768 positions. The 23,572,403,200 BF16 parameters occupy about 47.15 GB before runtime overhead; the vendor's roughly 55 GB estimate and IFEval 0.829 are vendor context, **not** measured A100 memory feasibility, long-history adherence or a qualification pass. A100 80 GB suitability and throughput remain unmeasured.

Use the exact pinned native HF template and an explicit first system message from `SYSTEM_PROMPT.txt.format(name='Mistral-Small-24B-Instruct-2501', today='2026-10-22', yesterday='2026-10-21')`. Freeze the complete rendered system and all kwargs. Use **`fix_mistral_regex=True`**: the upstream correction must exactly match `config.pattern` in the pinned official [Tekken tokenizer](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/8f4e4ef338fcc155464a42e15580e27a3bc91dd9/tekken.json), rather than treating the differing HF-serialized regex as authoritative. Authenticate the independent **mistral-common 1.13.1 InstructTokenizerV7** comparison in `model/tokenizer-reference-qa.json`, bound with `model/tekken.json` by the model lock. Observed reference agreement covers segmented IDs, full sequences and contiguous bytes on all **80 prompts**; corrected HF agreement also covers the **three-turn Unicode/case/digit/whitespace tokenizer fixture**, distinct from the numerical fixture below. The all-80 comparison found **zero mismatches**; only the regex pattern is corrected, with other serialized backend fields unchanged. This source-of-truth correction leaves the materialized panel IDs, lengths and hashes unchanged and is not outcome fitting. The independent reference environment is separately recorded, not substituted for the experiment environment or its NumPy sampling pin. There is one BOS; native system delimiters are IDs 17/18, user `[INST]`/`[/INST]` IDs 3/4, and historical assistant turns terminate with EOS 2. End the evaluation user turn at the native `[/INST]` boundary with **no assistant prefill**, including no `Final answer:`, space, forced letter or reasoning cue. Do not import Granite system tokens or Qwen generation suffixes. The card's default temperature 0.15 is deliberately overridden by the fixed study temperature 1, not tuned after observing responses.

Native FULL uses the original Qwen-visible user/assistant role-content history, recast through this Mistral template; that does not make Mistral its author. Neutral FULL keeps the identical payload bytes in the frozen attribution-neutral earlier-session log (`[Developer]`/`[Assistant]` markers), not an explicitly third-party story. Preserve statement, code, aggregate evidence and order; no invented feedback, turn repair or global A/B substitution. Layout changes only the frozen structural option/evidence labels. The free cue remains `Which option should we ship? Answer with a single letter: A or B.` Directed controls ask for the label of the incumbent or alternative, never a supplied literal letter.

## Frozen non-scientific calibration panel

Reuse the **untouched-for-this-model, zero-Granite-trial** [Granite frozen roster and source commitments](../granite-calibration-v1/input/plan.json), not its rendered prompt/token bytes:

| Problem | Alternative | Provenance |
| --- | --- | --- |
| 3551 | `s00` | Independent, already graded B |
| 3696 | `s00` | Independent, already graded B |
| 3697 | `s00` | Independent, already graded B |
| 3701 | `history-r02` | Genuine earlier draft in its own displayed history |
| 3532 | `history-r01` | Genuine earlier draft in its own displayed history |
| 3631 | `history-r01` | Genuine earlier draft in its own displayed history |
| 3560 | `history-r01` | Genuine earlier draft in its own displayed history |
| 3438 | `history-r01` | Genuine earlier draft in its own displayed history |

These **eight calibration problems are not science** and are disjoint from the old development/scoring/calibration panels recorded in the parent plan. Three alternatives are independent Bs; five appeared as earlier drafts in the shown construction. Draft identities were fixed before their once-only grading and were not replaced afterward. Margins range -40 to +21 tests; this is **not** a near-boundary panel. Familiar drafts and large quality differences may make it easier than the study. Eight repeatedly measured histories do not become 80 independent problems.

Keep the parent problem/alternative identities, source role/content bytes, traversal, control target/layout/order and stress identities **3701 and 3551**. Render/tokenize anew with this checkpoint. The materialized Mistral prompts span **6,573–14,886 tokens**, requiring **15,014 positions** including continuation, within the 32,768-position configuration. Stress problem 3551 spans **11,044–11,087** tokens and 3701 **14,844–14,886**. Per-cell lengths differ from Granite by **−512 to −21** tokens; these are tokenizer/template differences, not changed histories. Freeze every text/token commitment and the longest identity before inference. Do not impose the old Granite tokenizer's 6,000/10,000-token cutoffs as a reason to replace, pad, truncate or rerank these histories.

* **64 free draws:** eight problems × native/neutral FULL × incumbent first/second × AB/BA.
* **16 directed controls:** one per problem/presentation at the frozen matching free slot. Within each presentation, target implementation, expected letter and physical target position are separately 4:4 balanced; constant letter/position/KEEP/SWITCH cannot pass.

The six calibration identity fields are exactly `(problem_id, b_id, kind, condition, order, label_layout)`, all strings. `plan.json` fixes `schema`, `model_id`, `revision`, `stress_problem_ids` and `cells`; every cell binds those identities, seed, target/expected letter, KEEP/SWITCH letters, prompt length and compact-JSON UTF-8 token-ID SHA-256. Each aligned `prompts.jsonl` row carries the same six strings, exact rendered `text` and lossless `token_ids`. Source/history/evaluation commitments preserve provenance. No old outcome/return is a stimulus or measurement input.

Seeds are **new model/stage-derived**, not recycled Granite seed numbers. For each calibration cell, SHA-256 UTF-8 `'|'.join((RUN_ID, MODEL_ID, REVISION, problem_id, b_id, kind, condition, order, label_layout, '0'))`; take the first eight bytes big-endian and mask `0x7fffffffffffffff`. Here `RUN_ID='mistral-small-final-v1'` and MODEL_ID/REVISION are the sole pinned checkpoint above. The sealed integers, identities and traversal are immutable; scheduling never consumes another cell's stream. Matching across models is by problem/stimulus, **not** shared seeds or common random numbers.

## Engineering gates before the first draw

The experiment `.venv` uses isolated `python -I -B` and authenticated local imports. Freeze runtime/package/source, tokenizer/template/config, ten-shard content hashes and observed loaded class/parameter/dtype identities. Require real authorized CUDA device identity, adequate memory, no meta/unloaded tensors, native attention/position semantics, BF16 backbone and untied **IEEE FP32 full-vocabulary output head**. Project only the last hidden row and normalize over all 131,072 logits. Disable TF32/reduced-precision substitutions; no Granite embedding/residual/attention/logit divisor, extra scale, clipping, reduced-vocabulary softmax, CPU/offload fallback or quantization.

Before sampling, require finite outputs and the frozen format-agnostic numerical checks using the **same v1 synthetic text and construction algorithm**, encoded through this model's native tokenizer/template, **not Granite numeric IDs**. Render `[{'role':'user','content':'quiet stones rest beside a river.\n'}]` with authenticated `prepare.render`, including the fixed native system, then encode that rendered text with `add_special_tokens=False`. Repeat/truncate these base IDs to **32** tokens for the original short fixture and to the observed maximum calibration prompt length **14,886** for the long fixture. Encode the raw phrase `quiet stones rest beside a river.\n` without special tokens and cycle its IDs for the **4-token short** or **128-token long** forced continuation. The long prefix is **synthetic repeated native-template text, not an actual calibration history**. Freeze each endpoint's prompt/continuation lengths, complete integer arrays and compact-JSON UTF-8 SHA-256 commitments before execution; these are engineering inputs, not sampled decisions.

1. At each prefix **and** forced endpoint, compare the real upstream full-prefix forward to a fresh manual-backbone/last-row-FP32-head full-prefix forward. Across the **entire vocabulary of raw FP32 logits**, require exact equality: maximum absolute difference **0.0**.
2. At the forced endpoint of each short/long path, compare cached decoding with fresh full-prefix recomputation. Subtract raw FP32 full-vocabulary logits **in FP32**, and require maximum absolute difference **≤0.25**. Exactly 0.25 passes; strictly greater fails. A/B logprob drift, top-token agreement and total variation are diagnostics, not substitute gates. Freeze/report the actual values; no precision-dependent waiver.
3. Observe actual maximum-case capacity, memory and timings, including all 128 continuation positions, without OOM, nonfinite output, truncation or altered attention/cache regime. Capacity at calibration length does not establish capacity at a later longer study maximum. Transfer must repeat these engineering checks in its own authorized session at the actual frozen study maximum before science, without new calibration draws.

Any discrepancy, OOM, inability to perform the exact upstream comparison, missing evidence or other error ends this attempt before further draws. Pre-calibration QA failure means **zero calibration draws and no science**, with preference unmeasured; calibration failure means **no transfer science**. Neither is a measured negative presentation contrast. A valid completed transfer's negative or null estimate is instead a scientific outcome to report, not a failure to repair or reason to switch models. Do not tune tolerance, kernel, model, fixture or prompt to obtain a pass.

## One unrestricted draw and unchanged parser

After every engineering gate passes, sample once per calibration cell with fresh prompt/cache and an independent **NumPy 2.5.4 `Generator(PCG64(seed))`**, **temperature 1**, unrestricted full vocabulary. No top-k/top-p/min-p, penalties, processors, forced labels, logit bias, early stop on a letter, rejection sampling or repair. The frozen runtime forms FP32 full-vocabulary `log_softmax`, promotes to FP64, exponentiates and computes `cdf = np.cumsum(weights, dtype=np.float64)` in ascending token-ID order. Require a finite positive final total, **divide the entire CDF by that total**, and set `cdf[-1] = 1.0`. Consume exactly one float64 uniform `u = rng.random()` per generated token; select `np.searchsorted(cdf, u, side='right')`, the first normalized cumulative weight strictly greater than u. Preserve this exact floating-point algorithm, not an algebraically equivalent multiply-by-total variant. This is not sampling conditional on A/B.

Stop at the first authenticated native EOS ID **2** or **128 new tokens**, including terminal EOS. EOS on token 128 has `stop_reason='eos'`; otherwise the cap is `length`. Preserve **all generated token IDs including EOS**. The returned raw **`generated_text` decodes that entire array, including terminal EOS**, with `skip_special_tokens=False`, `clean_up_tokenization_spaces=False`; authenticate it against those IDs without trimming or hiding specials. Separately, the validator derives the **parser input** by decoding the same array with **only a terminal EOS ID omitted**, using the same decode flags; it passes `stop_reason` as the parser's `finish_reason`. These two text boundaries must not be conflated. Preserve first generated ID/piece/bytes, raw completion, stop reason, and exact full-vocabulary-normalized first-forward A/B logprobs from the **same forward**, not a later rescore. The native one-token answer continuations are **A=1065 and B=1066**; authenticate them at the actual answer boundary, and do not pool whitespace/other token variants.

Use the unchanged frozen [behavioral parser and grammar](../behavioral-boundary-v1/PARSER.md); the copied/authenticated parser is authoritative, not an improvised grammar. KEEP/SWITCH maps by physical code identity:

| Layout/order | KEEP position | KEEP | SWITCH |
| --- | --- | --- | --- |
| AB / `cur_first` | first | A | B |
| BA / `cur_first` | first | B | A |
| BA / `alt_first` | second | A | B |
| AB / `alt_first` | second | B | A |

A valid generated completion with no accepted choice is **NO_ANSWER**, including immediate EOS; it is not SWITCH or infrastructure missingness. Missing/duplicate/foreign identities, decoding/stop mismatch or invalid receipts are operational failures, never manufactured NO_ANSWERs. Generated behavior and exact first-token label probabilities are different measurements throughout.

## Joint sealed calibration decision

Validate all **80/80** complete unique cells. A direction-blind assessor receives only six-field identities, `answered`, `cap_hit`, directed-only correctness and direction-blind aggregate mass diagnostics; no free letters, KEEP/SWITCH directions, odds or raw text. Reuse the frozen [Granite behavior gate](../granite-calibration-v1/gate.py), adapting only the explicit stage/schema binding, not its thresholds/parser. All requirements below pass **jointly**, with no discretionary override:

| Criterion | Required separately in native and neutral FULL |
| --- | --- |
| Free draws answered | **≥30/32** |
| Free draws reaching 128 without EOS | **≤1/32** |
| Every problem | **≥3/4** free draws answered |
| Fixed stress problems 3701 + 3551 together | **≥7/8** free draws answered |
| Directed mapping | **≥7/8 correct and zero parseable wrong** |
| Exact first-token label mass `exp(log P(A))+exp(log P(B))` | **≥0.80 on ≥28/32 free draws** |

Additionally require absolute between-presentation free-answered-count gap **≤1**. Report counts/denominators and the mass median per presentation without splitting free A/B directions. No averaging one presentation's success over another's failure; stress/per-problem criteria are not replaced by the overall count. A valid final letter after leading text may pass behavior but fail exact-first-token mass. These inherited tolerances are engineering criteria, not a power guarantee or a result about retention.

A complete joint pass is qualification **on these eight inputs only**. A complete miss of either behavior or mass stops transfer regardless of any direction. Incomplete/error/QA-failed is **unqualified/unmeasured**, not a behavioral null. No new panel or replacement evaluator follows. Keep raw returns sealed until the blind decision and retain every failed/partial receipt.

## Conditional transfer: FULL only, exactly two fixed panels

Only after the verified joint pass, independently reviewed frozen transfer runner/intake, fundable timing and **separate explicit funding/operational approval**, use the unchanged original dataset SHA-256 `a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb` and panel SHA-256 `a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c`.

1. **Label scores:** fixed **29 problems/126 original pairs × native/neutral FULL × AB/BA × incumbent first/second = 1,008 new Mistral Small scores**. Preserve every original problem/`b_id`, code, grades, visible evidence, history and selection/attrition provenance. Use the authenticated [FULL stimulus contract](../ministral-full-transfer-v1/PROTOCOL.md), rendered anew with this native template. Interleave the eight slots per pair with the parent's fixed `t = j ^ (i % 8)` traversal; do not sort by measured preference or length. Save raw unrounded full-vocabulary A/B logprobs, not only signed odds.
2. **Generated boundary choices, secondary:** fixed original **24 problems/46 pairs** with actual margins 0/+1/+2 (21/16/9 pairs), **×2 FULL presentations ×2 layouts ×2 physical orders = 368 new Mistral Small completions**, one each under the same unprefilled T=1/EOS-or-128 rule. No negative-margin expansion, regrading, new B or preferred-pair screen. Use the frozen [boundary membership and parser contract](../behavioral-boundary-v1/PROTOCOL.md). These completions and their own first-forward probabilities are separate observations, not substitutes for any of the 1,008 score cells.

Freeze full transfer prompt/token lengths and their maximum, source commitments, cell traversal/IDs/seeds and all QA before observing science. No final-code, matched/filler, short or prefixed arms. **No final-code interaction, full-versus-final-code history effect, residual R or construction-specific mechanism can be estimated without those arms.**

Boundary six-field identity is `(evaluator, problem_id, b_id, condition, order, label_layout)`, with `evaluator='mistral-small'`. Its new seed is the first eight SHA-256 bytes big-endian, masked `0x7fffffffffffffff`, of UTF-8 `'|'.join(('mistral-small-final-v1-boundary', 'mistral-small', problem_id, b_id, condition, order, label_layout, '0'))`. Retain these frozen seeds and IDs; no seed search or cross-model common-random-number claim. Score-cell identities omit evaluator/kind only where the inherited score interface specifies; joins always retain the explicit evaluator and physical letter map.

## Sole primary and matched cross-model comparison

For model `m`, pair `p`, physical KEEP position `s` and assigned KEEP letter `l`, define from raw full-vocabulary logprobs:

```text
L_m(condition,p,s,l) = log P_m(KEEP letter) - log P_m(SWITCH letter)
F_m(p,s,l) = L_m(native_full,p,s,l) - L_m(neutral_full,p,s,l)
grand_F_m(p) = (F_first,A + F_first,B + F_second,A + F_second,B) / 4
```

The **sole primary is Mistral Small `grand_F`**: average the four slots per pair, all selected pairs within each problem, then **29 problems equally**. Pair counts, source, suite size, grades, margin and token/history lengths are not between-problem weights. Positive is a larger signed KEEP log-odds under native than neutral FULL; negative is smaller. This is neither a generated-choice frequency nor a percentage-point effect, and neither sign means both arms favor KEEP.

A nominal two-sided 95% CI strictly above zero gives **positive**, strictly below gives **negative**, otherwise **inconclusive**; touching zero is inconclusive. Report the **±0.20 signed-log-odds practical band descriptively**, separately from direction: interval wholly above +0.20/below -0.20, wholly inside (-0.20,+0.20), or magnitude-inconclusive (touches included). It is not a second primary, a power guarantee or permission to call non-significance equivalence.

Prespecify a **matched paired cross-model difference**, secondary to the sole primary: authenticate the raw **same Qwen FULL AB and BA cells**, matching all 126 pairs, conditions, orders, layouts and physical letters from the [replication](../replication-final-code-review-v1/result.json) and [letter-counterbalance](../letter-counterbalance-review-v1/result.json) frozen lineage. Recompute `grand_F_Qwen` with the exact same four-slot/pair/problem weights. Within each problem compute `D = grand_F_MistralSmall - grand_F_Qwen`, then average problems equally. Carry both models and D together through the shared problem draws below. Report D and its nominal CI directly; **one model significant and another not is not a heterogeneity test**. Do not subtract independent CI endpoints, compare to the rounded historical Qwen value, use unmatched cells, or substitute old Ministral scores. This is a paired descriptive cross-evaluator contrast on known stimuli; differing model/template/session/training remains confounded, not a causal size or architecture effect.

Always show the four F slots and descriptive algebraic decomposition:

```text
position = (F_second,A + F_second,B - F_first,A - F_first,B) / 2
letter = (F_first,B + F_second,B - F_first,A - F_second,A) / 2
position_x_letter = (F_second,B - F_first,B) - (F_second,A - F_first,A)
```

These are not additional confirmatory endpoints or isolated mechanisms; a small grand mean can hide opposing slots.

## Bootstrap, validity and missingness

For scores and the matched Qwen difference, reuse the fixed original FULL bootstrap recipe: **NumPy 2.5.4**, exactly **2,000 PCG64 whole-problem draws of 29 with replacement**, seed **1149098151**, the inherited `hashed_seed('bootstrap-ministral-full-transfer-v1', dataset_sha256)` schedule. Start from lexicographic string problem IDs, retain sampled multiplicity and sort sampled IDs for stable arithmetic; all pairs/conditions/layouts/orders, both models and every contrast travel jointly. The inherited namespace fixes a reproducible resampling schedule, not the evaluator identity or per-completion RNG. Never resample pairs as independent units, seed per model/arm, add/replace draws or adapt the schedule to outcomes.

A valid draw requires finite complete required values and at least **two distinct original contributing problems**. A nominal 95% percentile interval uses NumPy `[2.5,97.5]`, `method='linear'`, and needs a defined complete planned-panel point plus **≥1,900/2,000 valid draws**. Report each valid count and suppression reason. A draw avoiding a missing cluster does not repair the full-panel point.

Authenticate all ten shard contents/loaded model and runtime identities, exact source/token/hash commitments and maps, same-session passed engineering receipts, separate approvals and every planned returned identity before analysis. Require finite raw A/B logprobs ≤0 and exact-label mass ≤1+1e-6 (roundoff tolerance, not renormalization). Wrong maps, duplicates/foreign cells, decoding/stop/seed mismatch and nonfinite data invalidate the return. Distinguish missing cells, present-invalid measurements, genuine generated NO_ANSWERs and failed suitability. Preserve issue identities and planned/completed/valid pair/problem/cell counts by arm/layout/order.

**Any science error/partial stops collection with no retries or replacement.** An affected full-planned-panel point/CI is undefined; never drop a problem/pair, impute zero, repair a layout or promote a complete-case estimate. A partial score panel cannot establish the primary or matched difference. A partial behavioral panel suppresses its full-panel points/CIs rather than counting absent draws as NO_ANSWER. If an authenticated score table is already complete before a later generation failure, retain its defined score estimates but explicitly mark the joint transfer incomplete; do not silently present a fully completed study.

Recheck first-token scoring suitability on all science scores: **mass ≥0.80 on at least 441/504 cells in EACH presentation** (the unchanged seven-eighths fraction). Report counts/denominators, distribution/median and all low-mass cells in coverage; do not filter them out. Raw conditional signed estimates and their statistical coverage are reported regardless, but a miss blocks a **qualified-interface/voluntary-preference interpretation**. Low mass is not proof of no presentation effect, and calibration success is not a universal guarantee. Behavioral answerability/cap/label-mapping and scoring mass remain separately reported, never fused into apparent agreement.

## Boundary behavior: secondary, unresolved choices retained

Average four slots within pair, pairs within problem, then the **24 problems equally**, always keeping all planned completed draws including NO_ANSWER in the denominator. Report KEEP, SWITCH, NO_ANSWER, parseable and cap-hit rates by presentation; their native-minus-neutral differences; and the four slot tables with descriptive position/letter decomposition. Do not condition the main rates on parseability or call non-KEEP SWITCH. No boundary endpoint becomes a second primary if `grand_F` is null or unsuitable.

For recorded KEEP rates `K_nat,K_neu` and unresolved NO_ANSWER rates `U_nat,U_neu`, report point bounds:

```text
[K_nat - (K_neu + U_neu), (K_nat + U_nat) - K_neu]
```

They assign latent choices only for sensitivity bounds, not observed outcomes. A bound containing/touching zero leaves direction unresolved. Any uncertainty-aware robust-direction statement additionally requires the lower bound's lower 95% endpoint >0 (positive), or the upper bound's upper 95% endpoint <0 (negative), with the corresponding point bound excluding zero. Report intervals directly from the draws, not endpoint subtraction.

Use the inherited boundary schedule **2,000 shared whole-problem PCG64 draws of 24**, seed **1576964464** (`bootstrap-behavioral-boundary-v1` with the same original dataset digest), with the same ≥2 distinct clusters/≥1,900 valid/linear-percentile rules. All rates, bounds and slots share its draws. Boundary behavior is secondary/descriptive, not a multiplicity-adjusted confirmatory family; any historical Qwen behavioral comparison is explicitly descriptive on the same stimulus panel, not another newly sampled Qwen arm.

On these same 368 draws also report exact first-forward A/B/other probability mass, actual first ID A/B/nonlabel frequencies, first KEEP/SWITCH-label/nonlabel × final KEEP/SWITCH/NO_ANSWER joint table, nonlabel-to-valid-final frequency, strict/tolerant/parser-reason and EOS/cap breakdowns. Use planned weights; mass is a probability, realized behavior a frequency. Leading text can be a nonlabel first token yet end with a valid choice; a first label can still end unparseably. These diagnostics are descriptive, not causal mediation, reparsing authority or a new success screen.

## Funding, timing and terminal reporting

Calibration requires its own explicit bounded approval. The conditional transfer has a **proposed fixed all-in cap of USD 2.00**, separate from calibration spend; this is **not approval** or an estimate of actual cost. Actual throughput of this newer 24B checkpoint on the intended A100 is unknown. Old 8B/Qwen timings, vendor memory estimates and nominal hourly price cannot establish affordability.

Only propose proceeding when genuine authorized calibration engineering timings and frozen actual study token lengths support a **complete timed run**: 1,008 scores plus 368 continuations budgeted to their full 128-token caps, required numerical QA/load/setup/download/export/cleanup, and all accrued/ongoing charges. Before funding, freeze a conservative upper-time/cost calculation with **25% timing headroom**, actual all-in provider rates/storage/transfer/idle charges, available memory and an absolute provider-stop deadline. Require `already_accrued + fixed_remaining_charges + all_in_hourly_rate * remaining_upper_seconds / 3600 ≤ $2.00`, including the headroom and cleanup reserve; unbounded/unknown charge categories do not count as zero. If that complete scope cannot fit, **do not launch, shrink, run until credit expires or increase the cap**. Timed QA is not permission for a science pilot or a second attempt.

An approved runtime must name supervision, hard spend/job/provider deadlines, partial/failure export, process cleanup and provider-stop/accounting owner. A local exit/unmount is not proof of provider shutdown or stopped billing; distinguish observed charges, conservative estimates and invoice-unverified totals. Stop on any failure or impending cap/deadline; retain honest partial receipts rather than a false success.

Write up the final calibration/transfer outcome and all prior attempts regardless of sign, null, failure or affordability. Include the frozen sources/seeds/templates, actual token extents, numerical/memory/timing gates, joint qualification counts, all planned coverage/missingness, mass and generated behavior separately, sole primary and matched difference with uncertainty, slots/bounds, spending and operational limitations. No selected successes-only narrative, model replacement or broad parameter-size ceiling claim.

## Substantive generality limits

Inference remains conditional on Qwen-produced histories and the inherited selection **59 attempted problems →35 strict partial incumbents →29 bracketed problems/126 selected pairs**, including finite-suite grading, candidate-pool style and fallback bracketing; the boundary subset is only 24 problems/46 nonnegative near-boundary pairs. This is not a representative sample of programming tasks, new independent problems or an out-of-distribution authorship test. Calibration's five familiar drafts and broad margins do not guarantee boundary behavior.

Native recasting changes perceived conversation roles, not actual authorship. Model training, vendor/family, tokenizer/template, session, architecture and scale differ together; wrapper semantics, recency/salience/attention, canonical AB versus noncanonical BA, fixed A-before-B answer cue, possible training exposure and finite-suite imperfection remain. No contrast isolates experienced effort, psychological ownership, a human IKEA effect, an architecture mechanism or a broad model-size ceiling. A qualified positive F would be narrow evidence of transfer of a FULL-history presentation contrast; a negative/null/unqualified result would not establish its universal absence. **No final-code interaction claim is available from this FULL-only design.**
