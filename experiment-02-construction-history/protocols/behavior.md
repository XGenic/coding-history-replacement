# Behavioral boundary v1: prospective offline protocol

## Scope and scientific question

This is **protocol, parser and offline preparation only**. It provides no inference runner, paid release, scientific return intake, measured calibration, scientific analysis of actual outcomes, or authorization. Budget now is **zero**. No network, remote/host action, GPU, real checkpoint-tensor reads, model inference, old score/result/return reads, spending, new solution generation, or public model-generated outcome is permitted in this phase. Synthetic unit-test fixtures are engineering cases, not scientific outputs. All existing sources and freezes remain untouched.

On the authentic near-boundary panel, does native rather than neutral FULL presentation change the probability that a single unconstrained completion records KEEP? The sole primary concerns **Ministral**; the identical Qwen contrast is descriptive. Original construction histories were produced by Qwen. Presenting them in Ministral's native assistant roles does not establish that Ministral produced or owns them. This is a conditional known-panel behavioral follow-up, not independent replication, identified ownership/architecture causation, a human IKEA effect, or a formal cross-model hypothesis test.

## Immutable panel and factorial

Authenticate original panel SHA-256 `a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c` and dataset SHA-256 `a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb`. Select only original `margin == 0, 1, 2`: **46 original pairs, respectively 21/16/9, across 24 problems**. Preserve original problem IDs, `b_id`, margin, code, visible evidence, original Qwen history and selection/attrition provenance. No regrading, new candidates, quality/length selection, substitution, exclusion, top-up or outcome-dependent roster is allowed.

`plan.json` has a top-level canonical original `pairs` list with margins, and a `cells` list. Every cell carries the explicit six-field identity `(evaluator, problem_id, b_id, condition, order, label_layout)`, independent seed and immutable source-context/prompt/token commitments. The complete factorial is **qwen/ministral × native_full/neutral_full × AB/BA × cur_first/alt_first = 16 cells per pair, 736 cells total**, one draw each. Both evaluator arms are new draws; no old score or return is a comparator. No additional arms, inferential margin split, or adaptive sampling is planned.

| Layout | Physical order | KEEP position | KEEP letter | SWITCH letter |
| --- | --- | --- | --- | --- |
| AB | cur_first | first | A | B |
| BA | cur_first | first | B | A |
| BA | alt_first | second | A | B |
| AB | alt_first | second | B | A |

Physical code identity, not letter order, defines KEEP. Relabel only the frozen structural markers; never globally replace A/B or reorder code blocks.

## Pinned evaluators, prompts and sampling

- Qwen: `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
- Ministral: `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision `f6fae9795746f63c9be8344932f01275f3c63734`.

Reuse the exact authenticated full-history prompts, original visible role/content messages, evaluation statement/code/evidence, native tokenizers and token IDs. Native FULL preserves the original history in native roles; neutral FULL preserves the same payloads in the authenticated **attribution-neutral earlier-session log**, not an explicitly third-party attribution. The answer cue stays exactly `Answer with a single letter: A or B.` in both layouts. Preserve Qwen `enable_thinking=False`, including its native empty thinking-off generation suffix, and Ministral's complete original implicit system text with fixed today `2026-10-22`, yesterday `2026-10-21` and `fix_mistral_regex=True`. Do not add CoT instructions, another system message, explanatory cues, prefills or prompt repairs. Prompt and token hashes must match independently authenticated immutable contexts; self-reported identity keys alone are insufficient.

Freeze **temperature 1, full-vocabulary categorical sampling**, with no penalties, truncation of the distribution, top-k/top-p/min-p, logit processors, constrained/forced choice, filtering, repairs, rejection sampling, retries or fallback. Preserve native unquantized model semantics and attention/position behavior. The reviewed future runner must authenticate its real weights, native configuration, numerical implementation and runtime, including the IEEE FP32 full-vocabulary output-head/logit computation with TF32/reduced-precision substitutions disabled; metadata inspection does not establish those facts.

The categorical algorithm is fixed: each cell has its own **NumPy 2.5.4 `Generator(PCG64(seed))`**. At every generated token, form full-vocabulary FP32 `log_softmax` from the original FP32 logits; promote those values to FP64, exponentiate to nonnegative weights and accumulate in ascending token-ID order in FP64. The total must be finite and positive. Consume exactly one float64 uniform `u` in `[0,1)` from that cell's stream. Select the first cumulative weight **strictly greater than `u * total`** (`searchsorted(..., side='right')`); only a floating endpoint-roundoff overflow may select the last positive-weight ID. This is full-vocabulary normalization, not A/B normalization. Never share streams across cells or let batching/scheduling consume another cell's RNG. All tokens, including the first and terminal token, use this same recipe.

Per-cell seed is the first eight SHA-256 digest bytes, big-endian, masked with `0x7fffffffffffffff`, over UTF-8:

```text
'|'.join(('behavioral-boundary-v1', evaluator, problem_id, b_id,
          condition, order, label_layout, '0'))
```

The cap is **128 new tokens including the first native EOS/EOT**. Stop on the first generated ID in the evaluator-specific authenticated native official configuration's EOS/EOT set, not textual substrings or guessed special-token names. The reviewed future runner must freeze the actual ID sets and their hash-pinned configuration provenance before science. A stop ID at token 128 has `finish_reason='eos'`; otherwise reaching the cap means `length`. Reserve the complete input plus all 128 output positions; never truncate input or lower the cap. Current authenticated maximum input lengths are Qwen **14,278** and Ministral **14,330**, requiring at least **14,406/14,458** respective total positions; these are planning lengths, not measured runtime feasibility.

## Completion receipt and parser boundary

Return the **completion only**, never the prompt. Each future authenticated receipt must bind the cell, seed, evaluator/runtime/config/stop-set identities and exact prompt/token hashes, and retain:

- raw generated token IDs including any terminal EOS/EOT, with no hidden tokens removed;
- exact full completion decode excluding **only the terminal stop ID**, using `skip_special_tokens=False` and `clean_up_tokenization_spaces=False`; any other generated specials remain visible;
- the actual first generated ID, native token piece, exact decoded text and lossless byte representation, even when that ID is itself EOS/EOT;
- actual raw first-step `log P(A)` and `log P(B)` from that **same first forward**, via full-vocabulary FP32 `log_softmax`, not rescoring, conditional-label renormalization, sampled-token probability, or reconstructed values;
- the raw completion text and `finish_reason` exactly `eos` or `length`.

Token IDs are the lossless authority; retain exact tokenizer-decoded text without normalization. An empty completion terminated immediately by EOS is a legitimate generated observation, not a transport failure. Wrong identity, missing/invalid raw fields, decoding/stop inconsistency or infrastructure failure is absent/operationally invalid, **never NO_ANSWER**. Preserve it, fail closed, and do not retry or top up.

The authoritative grammar, ASCII-whitespace strictness, ambiguity/negation/truncation handling and stable parser reasons are in [PARSER.md](PARSER.md), implemented by `parse_completion(text, *, finish_reason, label_layout, order)`. Do not duplicate or reinterpret that grammar in a runner or analysis. Parsing is fixed before any public scientific completion. KEEP, SWITCH and NO_ANSWER are three distinct recorded outcomes; never infer SWITCH from non-KEEP.

## Sole primary, descriptive reporting and unresolved-choice bounds

`analysis_plan.analyze(cells, outcomes)` is pure: it accepts the full planned `cells` list and actual rows containing **exactly the six identity fields plus `outcome`**. A future reviewed binder authenticates receipts and applies the frozen parser before projecting onto this interface. The estimator sees no completion, first-token score, old result, model backend, grade or filesystem input. Plan metadata may include frozen prompt/provenance references; shape validation cannot authenticate membership.

For each evaluator and condition, the denominator includes **all planned completed outcomes, including NO_ANSWER**. Average the four physical-order/KEEP-letter slots within each pair, selected pairs equally within each problem, then the **24 problems equally**. No pair-count, margin, suite-size, history-length, source or token-count weighting between problems. Report rates for **KEEP, SWITCH, NO_ANSWER**, parseable fraction `P(KEEP)+P(SWITCH)`, and each native-minus-neutral difference for each evaluator, overall and in all four table slots. No parseable-only denominator replaces the planned denominator.

The **sole primary** is Ministral's problem-weighted `P(recorded KEEP | native_full) - P(recorded KEEP | neutral_full)`. Qwen's analogous estimate and every other rate, slot, delta or bound are descriptive. A primary nominal interval strictly above zero supports positive recorded-KEEP direction; strictly below zero supports negative direction; touching zero is inconclusive. This is not equivalence, a power guarantee, a cross-model formal comparison or by itself decisive behavioral reversal.

For each evaluator and slot/overall, let `K_nat`, `K_neu` be recorded KEEP rates and `U_nat`, `U_neu` NO_ANSWER rates under the same planned weighting. Report worst-case unresolved-choice bounds:

```text
[K_nat - (K_neu + U_neu), (K_nat + U_nat) - K_neu]
```

Assign NO_ANSWER either latent choice only for these bounds, never as an observed SWITCH or KEEP. Bounds containing/touching zero preclude a robust directional statement about unresolved choices. If reporting robustness, require the upper 95% CI endpoint for the **upper bound** strictly below zero for negative direction, or the lower CI endpoint for the **lower bound** strictly above zero for positive direction, and a corresponding point bound excluding zero. Robustness remains conditional on this panel and does not identify a mechanism.

## Descriptive first-token-to-final diagnostics

Future reporting must distinguish first-token formatting from the final recorded behavior, using only authenticated receipts for this **same 46-pair boundary subset**. These are descriptive diagnostics, not another primary or a causal mediation test; they do not extend the outcome-only `analyze` interface or implement a new scientific return binder. Do not benchmark generated choices against a prior full-panel `grand_F`, substitute old scores for the actual first forward, or inspect other real outcomes.

For each evaluator/condition, overall and in the four physical-order/KEEP-letter slots, use the ordinary planned equal-problem/within-problem pair and slot weights above. All unconditional rates and cross-tab cells have **all planned cells in their stratum** as denominator, including NO_ANSWER; absent/invalid receipts remain missing and suppress full-panel diagnostic summaries, never becoming nonlabels or NO_ANSWER. Report:

- Exact first-forward A+B mass `exp(log P(A)) + exp(log P(B))`, using the saved unrounded full-vocabulary log probabilities and frozen native A/B IDs, without conditional-label renormalization. Give its weighted arithmetic **mean and weighted median in probability units** (not log odds or percentages unless explicitly converted/labeled); define the weighted median as the smallest mass whose normalized planned-weight cumulative distribution reaches 0.5. Also report mean first-step probability mass for exact A, exact B and all other IDs.
- Empirical weighted frequencies that the **first raw generated ID** is exactly the frozen A ID, exactly B, or another ID, alongside their combined A/B frequency. Never trim, skip whitespace/specials or search ahead to identify this event. Break nonlabels into native terminal EOS/EOT, nonterminal whitespace-only first-token decode (nonempty `str.isspace()`), and remaining IDs, retaining their actual pieces/bytes; EOS/EOT takes precedence.
- The complete **3 × 3 joint-frequency table** of actual first event `(KEEP-label ID, SWITCH-label ID, nonlabel)` × parsed final `(KEEP, SWITCH, NO_ANSWER)`, with the frozen physical-order/layout map. Explicitly highlight **nonlabel → valid final** as the sum of the nonlabel→KEEP and nonlabel→SWITCH cells: leading whitespace or another initial token need not prevent a valid final answer.
- Weighted fractions of strict valid, tolerant-only valid and NO_ANSWER completions, all stable parser-reason rates, and `finish_reason='length'` truncation rates, including their joint breakdown with parser outcomes/reasons. Use the authoritative parser's `strict`, `reason` and final outcome rather than another grammar.

Optional conditional shares, such as valid-final among first-nonlabels, must be labeled **conditional**, state their exact weighted numerator/denominator and raw supporting counts, and be undefined for a zero denominator. They never replace unconditional planned-denominator reporting or change problem weights. These diagnostics separate token-level formatting and behavior; neither first-label frequency, strictness nor parseability is a success gate or grounds for filtering, repair or another draw.

## One shared bootstrap and missingness policy

Use **Python 3.13.13 and NumPy 2.5.4**, package-free otherwise. Draw exactly **2,000** shared PCG64 whole-problem bootstrap samples, each of **24** problems with replacement, from canonical lexicographically sorted string problem IDs. Seed with the original exp02 `hashed_seed('bootstrap-behavioral-boundary-v1', dataset_sha256)`: SHA-256 of UTF-8 `'|'.join(('exp02-pilot-v1', 'bootstrap-behavioral-boundary-v1', dataset_sha256))`, first four bytes big-endian, masked `0x7fffffff`. This is distinct from the eight-byte per-completion seed. One draw schedule carries both evaluators, every pair/condition/order/layout and all derived metrics together; retain cluster multiplicities and original within-problem pair weights. No arm-specific resampling, pair-level sampling, additional draws or replacement schedule.

Nominal two-sided 95% percentile intervals use NumPy `[2.5,97.5]`, `method='linear'`. A valid draw needs at least **two distinct original problem clusters** and finite required values. A CI needs the complete full-panel point and **at least 1,900 valid draws**; report the valid count and suppression reason for every metric. All rate/delta/bound intervals use those same draws, not subtraction of CI endpoints. No multiplicity-adjusted secondary or cross-model formal family is claimed.

Malformed, duplicate, foreign or operationally invalid outcome rows raise an input error. Missing rows remain explicitly missing, separate from NO_ANSWER. Any incomplete **736-cell** table returns canonical missing identities, completed/planned cells/pairs/problems and actual outcome counts, and globally suppresses all full-panel points, CIs and promoted inference. An otherwise complete evaluator/slot or bootstrap draw avoiding a missing problem does not repair the full planned panel. No available-case roster or inference is substituted.

## Offline interfaces and future gates

The stage source freeze contains **`parser.py`, `PARSER.md`, `PROTOCOL.md`, `analysis_plan.py`, `prepare.py`**. Synthetic tests are not scientific inputs or results. Using the experiment's Python 3.13.13 environment, the offline preparation/release boundary is:

```text
python -I -B prepare.py --prepare --root EXP [--output-dir DIR]
python -I -B prepare.py --verify --root EXP [--output-dir DIR] --expect-freeze-sha256 HEX
```

Preparation is create-only. Independently retained freeze pins and verified source/panel/dataset/context/token/plan commitments are prerequisites, not permission to infer or spend. There is **no paid runner or paid release interface** in this stage.

Future work requires, in order: (1) an independently reviewed **offline runner and return binder**, including sampler/independent-stream correctness, complete native prompt/token/stop-ID binding, first-forward evidence, special-token/empty/length receipt handling and frozen parser integration; then (2) separately explicit **supervised, authorized dry calibration** on authenticated real runtime/weights. Calibration must genuinely measure context capacity, memory, throughput and all charged/ongoing spend; perform **format-agnostic** identity/serialization/numerical QA rather than requiring the model to answer A/B or prefer a scientific choice. Do not impose a format-success threshold, preference gate, repair, resampling or model/prompt switch. This phase supplies no guessed duration or measured cost.

Before any separately approved science, freeze the reviewed runtime/weight/config/stop-set identities, actual capacity/throughput evidence, accounting of accrued and ongoing costs, bounded budget and absolute deadlines, supervision, partial/failure export, cleanup and named provider-stop/accounting ownership. Calibration outputs are non-scientific and never replace planned draws. Science retains one attempt per cell, the original seeds and full 736-cell roster; failure does not authorize retries, resume/top-ups or fallback. No previous host, rate, approval, historical score, or outcome automatically passes these gates. **All such execution remains unauthorized now.**
