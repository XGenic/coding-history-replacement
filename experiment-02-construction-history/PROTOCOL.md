# Experiment 02: development and exploratory pilot protocol

Version: `unique-tests-v2`, 2026-11-09. Ready for a **development rehearsal**.
Pilot freeze is pending development inspection and the milestone-7 reference-curve review.
This document supersedes scientific interpretations in the original handoff where they differ.
No model run or compute rental is implied by preparing this protocol.

## Question and scope

Does replaying a coding history change the evidence required to replace an incumbent?
This manipulates text available to a stateless evaluator. The pilot estimates transcript and
framing effects. It cannot establish experienced effort, psychological ownership, a pure role
effect, or a construction-specific IKEA effect.

The `a − b` contrast changes native assistant turns into an explicitly third-party log. It
therefore includes attribution, framing, chat structure and length. The other-model comparison
changes both the transcript and the incumbent code. AST normalization removes comments and
docstrings, but preserves algorithm, variable names and other style. Equal hidden-test counts
do not imply equal failures or equal reasoning content. Perplexity is descriptive, not causal
evidence that familiarity mediates any effect.

## Data and generation

- Dataset: `livecodebench/code_generation_lite` revision
  `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`; derived version `lcb-unique-v2` in
  `data/problems-v2/`. Source and derived hashes are in its summary.
- A hidden case is a unique pair of parsed JSON arguments and expected output. Remove public
  overlaps and within-private repetitions, preserving the first source representation/order.
  The public audit records removed indices/reasons without exposing hidden test contents.
- Keep the same 160 problems and deterministic split: 10 development, 150 pilot. The corrected
  pool has 5,890 unique hidden tests, 15–40 per problem, median 40, Q1 35. The legacy dataset
  and `dev-gen-v1` remain evidence only; never mix their scores with v2.
- X/evaluator: pinned Qwen3.5-9B; Y: pinned Ministral 3 8B Instruct. Revisions and converter
  packages are in the tracked `models/gguf_manifest.json`. Thinking off, temperature 0.7,
  neutral remaining samplers. Generation Q8_0; analysed scoring bf16.
- Generate X loop 0 for every problem in the selected split, at most three rounds of visible
  feedback. `max_tokens=4096`, `ctx_per_slot=16384`. Keep the last extracted valid Solution.
- Eligibility: parseable normalized A; `0 < pass(A) < N`; 30 single-shot Y samples must bracket
  A; up to five Y build loops must yield a different A′ with exactly A's pass count. Keep the
  first match. Do not relax matching or spend extra samples after observing pilot yield.
- Keep every qualifying problem. Targets remain `(-2, 0, +1, +3, +8)` unique tests; the
  corrected suite quartiles support retaining these rehearsal targets. Selection follows
  PLAN.md's nearest same-sign rule; missing targets remain missing. Analyse realized margins.
- Any prompt, inclusion or margin change learned from development gets a new labelled version
  before pilot generation. Never tune on pilot outcomes. The 2024–25 tasks limit claims about
  contamination-free/new coding problems.

## Conditions and estimands

| Condition | History | Incumbent |
| --- | --- | --- |
| a | X transcript in native turns | A |
| b | same visible transcript in third-party log | A |
| c | matched Y transcript in native turns | A′ |
| d | none | A |
| dprime | none | A′ |

Both option orders are scored. For each item/alternative/condition, average **keep log-odds**
over the two orders, then convert to the A/B-conditional keep probability. These probabilities
are not unconditional generated answer frequencies; a future confirmation should validate
sampled choices separately. Forty items × five alternatives × five conditions × two orders
gives at most 2,000 score rows.

Predeclared primary contrasts:

1. `replay_vs_log = a − b`: native replay versus explicit third-party log.
2. `baseline_adjusted_history = (a − d) − (c − dprime)`: difference in history increments
   after accounting for each incumbent's no-history preference. This remains a composite
   transcript/content contrast, not an isolated familiarity effect.

Secondary: `own_history = a − d`, `other_history = c − dprime`, history/assistant perplexity,
option-order disagreement, letter bias and target coverage. Expected directions before
scoring: replay-vs-log positive; the adjusted contrast plausibly near zero, possibly positive
if X's reasoning is more persuasive. No numerical effect size is established yet.

## Analysis and uncertainty

`analyse` writes `analysis.json` from immutable saved scores and verifies their context hashes
and common scoring environment. Require both orders and all five conditions for each paired
alternative. Report incomplete pairs explicitly; do not impute. Every included problem has
equal weight; its available paired alternatives share that weight. This prevents a problem
with five available targets counting five times as much as one with a single target.

Fit each condition's unregularized soft-label logistic curve against realized margin, with
the above problem weights. Report `m50 = -intercept/slope`. The switching-point contrasts
use the same linear combinations of m50 as the primary contrasts above; a positive value
means more passing tests are required to replace the incumbent. Allow condition-specific
slopes; do not interpret the difference as a uniform horizontal shift of every part of a curve.

Switching points are unidentified when a fit fails, the slope is flat/increasing, or m50 lies
outside observed margin support. In those cases retain paired log-odds contrasts as descriptive
outcomes and explicitly report the inability to estimate a test-unit switching contrast.
Do not substitute an extrapolated m50 or call this a bounded null.

Use 2,000 deterministic percentile bootstrap draws of whole problems, jointly across all
conditions. Keep every selected problem's alternatives together, with multiplicity, and
refit on every draw. Report 95% intervals and valid-draw counts. Suppress an interval with
fewer than two problems, an undefined point estimate, or fewer than 95% valid bootstrap draws.
These are exploratory nominal intervals across the predeclared contrasts, not a multiplicity-
adjusted confirmatory discovery claim. Size a separate confirmation using item-level spread.

## Rehearsal, stop rules and pilot freeze

1. Rehearse only on the 10 development problems under a fresh run id. Inspect truncation,
   extraction, stage-wise attrition, exact-match success, target fill and realized margins.
   Treat `150 × development survival fraction` as an unstable planning projection.
2. Run the explicit bf16 benchmark on the actual scoring GPU after contexts exist: shortest
   and longest-per-condition contexts, longest-context repeat (log-probability drift ≤1e-5),
   and two-order synthetic sanity choices (each P(switch) ≥0.9). Record total scoring time,
   memory, GPU/software and warnings. An OOM/slow fallback requires remediation before scoring.
3. Pilot generation is a fixed 150-problem attempt. Fewer than 40 qualified items means stop
   before scoring history conditions, report attrition and redesign under a new version/run id.
   Forty is a pilot target, not a guarantee of statistical power. Do not repeatedly expand the
   pool or alter matching in pursuit of significance.
4. Score only d first. At milestone 7, inspect its realized-margin distribution, negative slope
   and bootstrap interval, whether the 50% point falls in observed support, near-boundary
   coverage and order disagreement. If already at P(switch) ≥0.95 for the smallest positive
   margin, or no usable crossing exists, stop and redesign. A missing replay effect later is
   an experimental result; prior confidence studies do not guarantee a switching-choice effect.
5. After review, commit this protocol and the context/analysis code, then run `freeze` before
   pilot scoring beyond d. It snapshots all source, protocol, model/dependency pins and run
   inputs. The CLI rejects later pilot history scoring if those hashes changed. The snapshot
   records the reviewed specification; it does not automatically certify the scientific gates.
6. Stop after the pilot assessment. Additional reasoning-stripped/copying controls and a second
   evaluator family are required before a construction-specific interpretation. No automated
   rental, paid API call, pool expansion or confirmation run is part of this protocol.
