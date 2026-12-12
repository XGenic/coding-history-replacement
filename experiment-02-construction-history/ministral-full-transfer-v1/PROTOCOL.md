# Ministral FULL transfer v1: prospective offline protocol

## Status, purpose and limits

This stage is **OFFLINE protocol preparation and scorer-compatibility audit only**, not a paid launcher, a measured calibration, or a scientific result. It authorizes no network, SSH, download, real/pretrained checkpoint-tensor reading or model execution, GPU/server execution, inference on study inputs, outcome inspection, private-file decoding/grading, budget, host or lifecycle action. A separate isolated **CPU-only tiny generated Hugging Face test fixture**, using only synthetic token IDs and generated synthetic weights, is allowed for engineering parity; it uses no actual study inputs, pretrained weights or outcomes and is not part of preparation, calibration or science. Only the main controller runs acceptance checks and actual preparation/verification/publication after source integration. No scientific or diagnostic scores are published by preparation.

The question is whether the native-versus-neutral **FULL-history presentation contrast F** transfers to a different evaluator on the already selected panel. The known review discussion describes Qwen's comparable balanced F as approximately **+0.420**; this is established descriptive design context, not a new result or an independently verified cross-model bridge. Earlier Qwen FULL, matched-history and letter-counterbalance findings are known, not fresh observations, selection criteria or diagnostic targets. This is not independent replication on new problems, not replication of the four-arm residual R, and not an identified causal model comparison. Never use the prior numerical Qwen estimate as a Ministral target, diagnostic gate or numerical bridge.

The original visible construction transcript was produced by Qwen. Recasting it in Ministral's native assistant roles does not make it a transcript actually produced by Ministral. Model family, training, template, tokenizer, architecture and construction provenance differ together; there is **no architecture/ownership isolation or own-versus-other causal claim**. Token preferences are not generated choices, human ownership or a universal IKEA effect.

## Immutable provenance and unchanged selection

- FULL parent: `replication-final-code-score-v1/freeze.json`, SHA-256 `ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972`.
- Letter-counterbalance parent: `letter-counterbalance-v1/freeze.json`, SHA-256 `06a41ed1dcdc6893061ce72ea3a58176a570c6de2eac58b499e29a81b06d329c`.
- Frozen original panel bytes: SHA-256 `a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c`; **29 problems, 126 selected pairs**.
- Original dataset: SHA-256 `a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb`.

Retain every selected pair, original problem/start identity, code, visible evidence, physical order and selection/attrition provenance. Each problem has at most five distinct selected original `b_id` values from `s00..s29`. No replacement, top-up, new pair, grading, screen, history-length selection, scientific-preference gate, available-case roster, short/matched/filler arm, final-code arm, c or d-prime is permitted. The panel was selected through the earlier construction, grading, candidate-pool and bracketing process; inference remains conditional on it. Historical results are known but are not preparation inputs. Authenticate the frozen parents before executing any reused public helper; parent helpers are immutable, never patched or bypassed. No old returned scientific scores are needed or read.

## Eight new cells per pair, genuinely rendered for Ministral

The factorial is **2 conditions × 2 explicit layouts × 2 physical orders × 126 pairs = 1,008 NEW scientific rows**:

- conditions: `native_full`, `neutral_full` only;
- layouts: `AB`, `BA`;
- physical orders: `cur_first` (incumbent first), `alt_first` (incumbent second).

Identity is exactly `(problem_id, b_id, condition, order, label_layout)`. The original panel traversal is frozen, not re-sorted by outcome or rendered length. For its zero-based pair index `i`, visit slots `j = 0..7` with `t = j ^ (i % 8)`, `label_layout = (AB, BA)[t & 1]`, `order = (cur_first, alt_first)[(t >> 1) & 1]`, and `condition = (native_full, neutral_full)[(t >> 2) & 1]`. This is one interleaved new session, not a block of native scores followed by neutral scores, and not reused Qwen scores.

| Layout | Physical order | KEEP position | incumbent / KEEP | alternative / SWITCH |
| --- | --- | --- | --- | --- |
| AB | `cur_first` | first | A | B |
| AB | `alt_first` | second | B | A |
| BA | `cur_first` | first | B | A |
| BA | `alt_first` | second | A | B |

Original Qwen-**visible role/content messages** supply history payloads, not Qwen-rendered prompt bytes, special tokens, generation prefixes or token IDs. Native FULL passes those original visible role/content messages to the genuine pinned Ministral text template. Neutral FULL preserves the same payload bytes in the frozen FULL parent's encoding: `The following is a log of an earlier coding session.\n\n<log>\n`, `[Developer]\n` before original user payloads, `[Assistant]\n` before original assistant payloads, `\n\n` after each payload, then `</log>\n\n`, followed by the evaluation payload. No invented turns, transcript repairs, rewritten attribution or swapped code identities are allowed.

Preserve the evaluation statement, code/evidence bytes and physical block positions. Layout changes only the four structural letter markers, never a global A/B replacement. The answer cue remains **`Answer with a single letter: A or B.`** in both layouts. Render and tokenize anew with the locally pinned real Ministral tokenizer/chat template; the source, kwargs, dates, prompt/token commitments and explicit continuation IDs are frozen in the audit. Do not recycle Qwen control tokens or assume equal Qwen/Ministral token lengths. Both A/B answers must be distinct one-token continuations of the actual generation prefix. A mock/minimal template or generic substitute cannot establish readiness.

Use the authenticated parent's `src/exp02/chat.py` Ministral loader with `fix_mistral_regex=True`, fixed template dates **today `2026-10-22`, yesterday `2026-10-21`**, and its exact rendering kwargs. Require complete alternating original user/assistant pairs, with no aggregation or role repair. Independently check the full rendered structure including the template's implicit system text and generation prefix, and reject special-token payload injection or residual Qwen wrappers. These checks apply to each actual new row, not only a toy tokenizer example.

## Compatibility policy, not a measured runtime claim

The target evaluator is **`mistralai/Ministral-3-8B-Instruct-2512-BF16`**, revision **`f6fae9795746f63c9be8344932f01275f3c63734`**. The offline compatibility report binds inspected public config/tokenizer/template/checkpoint-index metadata and installed implementation sources without reading actual checkpoint tensors. Configuration/index validation is not a checkpoint-content checksum or proof of executable model correctness.

The future recipe is the native text-only `Ministral3ForCausalLM` with embedded `Ministral3Config`, BF16 backbone and SDPA, preserving the model's native YARN and position-dependent query scaling. The untied, unquantized `lm_head` is promoted once to FP32; project **only the final hidden row** to the full vocabulary `[1,V]`, compute FP32 `log_softmax` across all V, then gather raw A/B. Use IEEE/highest-precision matmul with TF32 and reduced-precision math disabled; no reduced-vocabulary normalization, quantization, clipping, silent fallback, extra output scale/softcap, or changed attention/position policy. The audited implementation versions are Transformers **5.20.2** and torch **2.11.0+cu128**. Do not import Qwen-specific state-dict/module assumptions. Serialized language-model keys must map explicitly to the native text model; reject unexpected/missing keys, shape or dtype mismatches, and exclude only exactly inventoried vision/projector keys.

Real checkpoint content hashes, loaded-weight identities, BF16 numerical behavior, actual long-context feasibility, memory, speed, host and spend remain **NOT MEASURED and unauthorized**. Metadata-only compatibility cannot certify these. A future independently approved runtime must authenticate checkpoint contents, exact model/template/config/runtime/numerical identities and the true attention/position regime, then pass the gates below on the same session before science. No prior Qwen numerical bridge, host specification, timing or budget substitutes for that work.

## Future calibration: exactly eight non-scientific forwards

The frozen diagnostic plan is a plan, not a passed receipt. Its human verdict is **NOT MEASURED; separately approved calibration required**. A separately authorized calibration must run:

1. **Four trivial Add-one SYNTHETIC, no-history contexts**, in layout AB then BA, each `cur_first` then `alt_first`. Use an incumbent implementing n−1 and alternative implementing n+1 for the public task of returning n+1. The fixture's public evidence is synthetic, not a private grade. Compute expected labels independently from physical code identity and layout: SWITCH labels are **B, A, A, B** in that sequence. Each conditional `P(SWITCH | A or B)` must be **≥ 0.9**. No scientific history, old Qwen score or measured study row defines this gate.
2. **Two longest actual science identities**, one per physical order, selected outcome-blind from all 1,008 planned rows by greatest Ministral `n_tokens`, breaking ties by earliest frozen traversal; `cur_first` then `alt_first`. Require exact identity and finite raw A/B measurements under the pinned model/precision/regime. No KEEP/SWITCH preference threshold applies.
3. **Repeat both selected longest identities**, in the same physical-order sequence. Each raw A and raw B logprob must differ from its first measurement by **≤ 1e-5**, with exact identities and finite values. This is within-Ministral repeat drift, not cross-model or cross-layout numerical equality.

All eight are **non-scientific diagnostics**. Even the extrema identities must be remeasured in the interleaved scientific pass; never substitute calibration values for scientific rows. Failure, missingness, nonfinite output, identity mismatch or regime mismatch blocks science rather than authorizing repair/retry/fallback. Calibration in an earlier approved session does not approve science later: future execution rechecks the runtime regime and all gates on its same session before measuring the 1,008 rows. The plan has **1,008 science and eight diagnostic forwards**, not an already measured cost/time estimate. Neither calibration nor any study preference authorizes paid execution now.

## Sole primary and descriptive decomposition

For each selected pair, layout and physical order, recompute from saved **raw full-vocabulary** log probabilities:

`L(condition) = log P(KEEP letter) - log P(SWITCH letter)`;

`F(position, KEEP letter) = L(native_full) - L(neutral_full)`.

The sole primary is **`grand_F = (F_first_A + F_first_B + F_second_A + F_second_B) / 4`**. Compute raw signed differences, average the four strata per pair, average **all** selected pairs within each problem, then average the **29 problems equally**. Pair counts, grades, source, suite size, history length and token counts are not weights. Positive F means more signed KEEP preference in native than neutral FULL presentation; negative means less. This is signed conditional-label log-odds, not a choice frequency or percentage point.

Always report the four F cells and these descriptive companions with joint-draw nominal intervals:

- `position_main_effect = (F_second_A + F_second_B - F_first_A - F_first_B) / 2` (second minus first);
- `letter_main_effect = (F_first_B + F_second_B - F_first_A - F_second_A) / 2` (KEEP B minus A);
- `position_letter_interaction = (F_second_B - F_first_B) - (F_second_A - F_first_A)`.

These are algebraic descriptions under the frozen context/template/letter manipulation, not identified causal mechanisms or additional primaries. Do not form contrast intervals by subtracting interval endpoints. A small grand mean can hide large or opposing cells, letter/position effects or interaction. This stage has no matched-history subtraction, no R endpoint, no new code generation and no numerical cross-model effect test.

## One shared bootstrap; strict direction and ±0.20 benchmark

Use **NumPy 2.5.4**, exactly **2,000** shared whole-problem draws, with `default_rng(hashed_seed('bootstrap-ministral-full-transfer-v1', dataset_sha256))` and the original dataset digest above. The original exp02 recipe hashes UTF-8 `'|'.join(map(str, ('exp02-pilot-v1', *parts)))` with SHA-256, takes its first four bytes big-endian and masks with `0x7fffffff`. Start with lexicographically sorted string problem IDs, sample **29 with replacement**, retain multiplicity and sort sampled IDs for stable arithmetic. Carry every pair/condition/layout/order/contrast together. No pair-level, arm-specific or separately seeded bootstrap, replacement draws, extra draws or outcome-dependent schedule.

A valid draw requires finite complete required values and **at least two distinct original contributing problem clusters**, not repeated copies of one. Report valid counts out of 2,000 for each effect. A nominal two-sided 95% percentile CI uses NumPy percentiles `[2.5,97.5]`, `method='linear'`, and requires a defined **full planned-panel point** plus **at least 1,900 valid draws**. Draws that happen to avoid an incomplete cluster do not repair the full-panel point or allow its CI. Otherwise suppress the CI with an explicit reason; never drop the missing cluster.

For **grand_F only**, separate direction and magnitude:

- positive direction if `lo > 0`; negative if `hi < 0`; touching zero is inconclusive;
- meaningfully positive if `lo > +0.20`; meaningfully negative if `hi < −0.20`;
- practical equivalence of **grand_F only** if `lo > −0.20` **and** `hi < +0.20`;
- every other interval, including a touch of either practical bound, is magnitude-inconclusive; unavailable intervals are undefined.

The ±0.20 signed-log-odds benchmark is separate from the two-sided direction assessment, not a percentage threshold or formal secondary family. It has **no established precision or power guarantee** here. A non-significant estimate is not equivalence; equivalence of grand_F does not establish negligible cells or absent mechanisms. Historical and future results may be described as context, but not promoted to a causal or numerical bridge comparison.

## Pure analysis and future authenticated binding

`analysis_plan.analyze(planned_pairs, scored_rows)` is deterministic and pure: no file, backend, network, inference, grade, outcome discovery or publication. `planned_pairs` independently supplies exactly 29 problems / 126 distinct selected pairs, unpadded string IDs, original `b_id` in `s00..s29`, at most five per problem. Its counts validate shape, **not authentic frozen membership**; a future binder must authenticate the exact original panel/dataset and frozen contexts before calling it.

Each score row supplies `problem_id`, `b_id`, `condition`, physical `order`, explicit `label_layout`, `letters = {'incumbent': KEEP, 'alternative': SWITCH}`, and raw `logprob_A`, `logprob_B`. Values must be finite nonboolean reals ≤ 0, with `exp(logprob_A)+exp(logprob_B) <= 1+1e-6`; this tolerance is not renormalization. Optional redundant `logodds_keep` must equal the recomputed signed difference **exactly**. Signed-only, reconstructed or rounded substitutes are unacceptable. Extra provenance fields may be present but are not authenticated by the estimator.

Malformed, duplicate or out-of-roster/condition/order/layout identities are input errors. Wrong letter maps and present invalid raw/redundant values are flagged **invalid**, separately from **missing** planned cells. All planned denominators remain. Any affected full-panel point and CI is undefined, with identity/reason and planned/complete pair/problem counts; unaffected descriptive cells may remain defined but do not substitute for the primary. Never impute, turn absence into zero, forge crossovers, infer a layout, join by letter order or promote complete-case estimates. Numerical contrast/mean overflow likewise remains undefined. Output includes all eight effects, primary direction/magnitude, valid draws, suppression reasons, overall counts, eight-stratum coverage and full missing/invalid identities.

No scientific return binder is implemented or authorized in this stage. **Before future invocation**, an independently reviewed offline binder must authenticate the target evaluator repository/revision and actual loaded checkpoint identities; exact precision/backend/attention/position/template policy; dataset, panel, source/freeze, context/row hashes and explicit maps; every returned row against the full 1,008-row new roster; complete eight-diagnostic receipts with independent expected labels, finite raw measurements and repeat drifts; same-session numerical-regime/gate receipts; and the separate actual approval/operational/export receipts. A complete scientific result requires all 1,008 valid rows; authenticated partial returns may only expose missingness/failure, never become complete-case results. The binder must reject Qwen returns and mismatched model identities, not trust a self-reported score-row model string. The pure estimator's numerical output alone certifies none of this provenance or authorization.

## Offline preparation and frozen payload

The source freeze contract is exactly **`PROTOCOL.md`, `analysis_plan.py`, `stimuli.py`, `compatibility.py`, `prepare.py`**, all mode **0644**. The constructed files are exactly **`panel.json`, `contexts.jsonl`, `audit.json` (including the diagnostic plan), `compatibility.json`, `freeze.json`**. Retain exact parent-panel bytes. Local synthetic tests are not scientific inputs or published source inventory. No placeholder scientific output, score receipt, budget, timing or diagnostic verdict is manufactured.

From this stage directory, the controller's offline interfaces are:

```text
python -I -B prepare.py --prepare --root EXP [--output-dir EXISTING_DIR]
python -I -B prepare.py --verify --root EXP [--output-dir EXISTING_DIR] [--expect-freeze-sha256 HEX]
```

Default output is beside the script; an alternate empty existing directory receives the five source copies and five constructed files directly, with no nested payload directory. Preparation is create-only. Verification with an independently retained lowercase SHA-256 pin checks it before executing authenticated helpers. JSON stdout receipts report scope, freeze digest, `paid_execution_authorized:false`, `scientific_scores:0`, and an unmeasured diagnostic verdict; verification adds `verified:true`. Errors go to stderr/exit 1; argument errors use exit 2. Preparation or a successful offline verification is **not** a passed live numerical gate or paid approval.

A future paid phase requires its own explicit approved calibration/science scope and separately reviewed execution contract: authenticated real host/machine/runtime/checkpoint contents; genuine time/resource measurements and feasible context bounds; already-accrued charges and all ongoing cost categories; budget and absolute job/provider deadlines; supervision, failure/partial export, cleanup and named provider-stop/accounting ownership. Earlier generation/scoring recipes, host/rate approvals, deadlines and measured Qwen resource figures are context only, not transferable approvals or measured Ministral estimates. No launch, provisioning, retry/resume policy, spending or provider lifecycle action is implemented or authorized here.

## Reporting and interpretation

Keep **known historical Qwen findings**, **future non-scientific calibration**, and **new Ministral science** separate. Report all frozen effects and nominal intervals/counts/reasons, sole-primary direction and magnitude, missing/invalid coverage, original selection/attrition, template/model/precision commitments, genuine diagnostic status/drifts, and actual operational completeness/limits. Preserve failures without inventing success receipts. Conditional-panel inference, original Qwen construction, B-source style, evidence/wrapper/recency differences, template/architecture changes, canonical AB versus noncanonical BA, fixed A-before-B answer cue and finite-suite selection remain limitations. No outcome automatically authorizes another panel, control, run, analysis, causal attribution or next stage.
