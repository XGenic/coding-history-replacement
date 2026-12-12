# Granite: prospective qualification of the cross-evaluator decision interface

**One checkpoint, one interface, one attempt.** Select IBM [`ibm-granite/granite-3.3-8b-instruct`](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct/tree/51dd4bc2ade4059a6bd87649d68aa11e4fb2529b), revision `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`, before observing any Granite outputs. It is a dense, roughly 8B-parameter, Apache-2.0 instruction-tuned checkpoint from a family other than Qwen or Ministral, with native Transformers support, BF16 weights, a 131,072-position configuration and a non-thinking chat interface. These properties make it practical on the A100 80GB; they do **not** establish long-context adherence, calibration success, an architecture effect or equivalence to another model. No model tournament or fallback model.

## What is being qualified

Can this evaluator voluntarily produce parseable choices, follow counterbalanced implementation-to-label instructions, and assign substantial probability to the exact first-token labels used by the planned scorer? This is not a KEEP/SWITCH study. Presentation of a Qwen construction history as native assistant turns does not make Granite the author. Do not read or use any Granite choices to change this design.

Use the checkpoint's native chat template with its default no-tools, no-documents, non-thinking system text fixed to October 22, 2026. Do **not** prefill `Final answer:` or any other response bytes. Keep the authentic visible history as native turns or as the attribution-neutral session log. The free cue is `Which option should we ship? Answer with a single letter: A or B.` Only structural implementation/evidence labels and their physical ordering change across slots. Never substitute letters inside opaque code or history. The directed cue requests the label of the current or alternative implementation; it does not tell the evaluator a literal answer letter. This qualifies the unprefilled behavioral interface, not free deliberation with a reasoning prompt.

## Fresh calibration panel

Use eight distinct problem IDs, one authentic incumbent and alternative per problem, from existing construction materials not in earlier scored/study panels or the old eight-problem calibration. Do not merely reseed, relabel, or reprompt those eight. The 29-problem main scoring panel (including the 24-problem behavioral subset) remains scientific data, never a source of qualification cases. Source selection uses only problem identity, public input/provenance, genuine candidate code and aggregate grading, and actual prompt lengths, **not** evaluator outcomes. The released plan fixes all identities, evidence counts, chosen alternative, stress pair, exact seed, lengths and commitments before the first forward. No padding, truncation, invented scores or swapping in short/synthetic controls as long qualification cases. Any alternative taken from an earlier distinct draft rather than independent search is a calibration-only stimulus, not an extra independent study comparison. The roster and source-selection method are recorded alongside the inputs.

* **64 free trials** = 8 problems × native/neutral full history × incumbent first/second × AB/BA labels. The parser must accept an actual model-generated decision; no direction is required.
* **16 directed controls** = one per problem and presentation at the preassigned slot. Within each presentation the requested solution, expected answer letter and physical target position are each 4:4 balanced. A constant-letter, constant-position, always-current or always-alternative strategy cannot pass. Each control has a corresponding free trial at the same layout and order.
* All actual prompts are at least 6,000 Granite tokens; all prompts for each of the two preassigned stress problems are at least 10,000. Capacity includes the full longest input plus 128 output positions. Eight repeatedly measured histories are **not** 80 independent problems.

## Sampling and evidence

After separately approved, same-session model identity, precision, cache/parity and short/maximum-context checks: sample once per frozen cell. Fresh prompt/cache and independent `PCG64` seed per cell; temperature 1, unrestricted vocabulary, no forced labels, logit bias, penalties, top-k/p/min-p filtering or early stop on a letter. Native BF16 backbone and IEEE FP32 output projection, respecting Granite's tied embeddings, attention/embedding/residual scaling and model-defined logit divisor. Use full-vocabulary normalization before reading exact A/B log probabilities. Retain both raw full-vocabulary first-step A/B log probabilities and all actual sampled IDs in the private return. Do not condition sampling on the label mass. Stop at first native terminal ID or 128 newly sampled tokens; terminal at 128 is an EOS stop. Parse the decoded new continuation, excluding only terminal EOS, with the exact [original parser](../behavioral-boundary-v1/PARSER.md), SHA-256 `c76924167ae01c1401eabd842b70345419d1b05e900925562d02b6dbcd7c71b8`. No repair, first-letter extraction, ambiguous-output adjudication, or retries.

## Decision, sealed without free-choice directions

All 80 cells must pass return validation. Distinguish missing/invalid infrastructure evidence from a genuine completion that the parser cannot accept. For behavior retain the six slot identity fields plus answerability, cap hit, and directed-only correctness. For exact-label scoring retain only aggregated, direction-blind mass diagnostics. No free-choice letters, directions, label odds or raw text to the blind assessor. Gate all of the following jointly; no discretionary overrides:

| Behavioral criterion | Passing requirement |
|---|---|
| Free draws answered | ≥30/32 in **each** presentation |
| Free draws reaching 128 without EOS | ≤1/32 in each |
| Absolute between-presentation gap in answered counts | ≤1 |
| Each problem | ≥3/4 free draws answered in each presentation |
| Two preassigned stress problems together | ≥7/8 free draws answered in each presentation |
| Directed mapping | ≥7/8 correct and **zero** parseable wrong in each presentation |

**Additional scoring-suitability gate, separate from behavior.** For each free trial let `mass = exp(first_logprob[A]) + exp(first_logprob[B])`, using the exact two standalone answer IDs at the unprefilled native answer boundary. Require `mass ≥ 0.80` on **at least 28/32 free trials in each presentation**. Report the count, denominator and median by presentation without splitting A from B. These are prospective engineering tolerances, not literature-derived sensitivity guarantees. Valid eventual letters after whitespace or text can pass behavioral parsing yet fail this gate; do not retrospectively pool token variants to rescue a low-mass scorer. A full-history calibration cannot guarantee label mass in shorter final-code study arms; recheck mass across *all* actual study arms if a study is ever authorized.

**Complete joint pass:** eligible only to design a separate study. **Complete miss of either gate:** report which measurement failed and stop this proposed joint experiment, irrespective of any choice direction. **Incomplete, invalid, operational stop or QA failure:** no qualification and no replacement attempt. Neither a pass nor a fail establishes a Granite retention preference or a general 8B capability ceiling. No separate study has been authorized.

## Only if a later study is approved

Freeze the follow-up estimands, practical-equivalence margins and problem-cluster analysis before reading any Granite scientific outcomes. Keep the native-full, neutral-full, native-final-code and neutral-final-code scoring arms, balanced across position and assigned letter. The history × presentation interaction is not the same as the simpler full-history presentation contrast. On the fixed boundary subset, use generated native/neutral full choices with all planned draws in the denominator, track KEEP, SWITCH, nonanswers, cap hits and label mass, and bound unresolved choices. Compare models on matched problems with a directly estimated difference; one model being significant and the other not is not a test of heterogeneity. This is transfer to a different evaluator on Qwen-built traces, not proof of authorship, architecture causation or fresh-problem replication.

This package prepares qualification **only**. Preparation and CPU rehearsal produce no Granite responses. No VM, weight fetch, paid work or study launch is authorized by the release; operator requirements and independent budget approval are in [HANDOFF.md](HANDOFF.md).

## Materialized panel and limits

The [frozen input plan](input/plan.json) covers problems **3438, 3532, 3551, 3560, 3631, 3696, 3697 and 3701**. Actual Granite prompts span **6,629–15,248 tokens**; the live numerical preflight must cover **15,376** positions including continuation. For stress problems 3551 and 3701 even the shortest prompts are 11,316 and 15,204 tokens, respectively.

Three alternatives are independently generated, already graded programs. Five are genuinely different earlier drafts from the same construction transcript: their identifiers were selected before sandbox grading, and none was replaced after grading. The observed pass-count margins range from **−40 to +21**; this is **not a near-boundary choice panel**. Familiar drafts and large margins may make responding easier than on the proposed study panel. A pass qualifies the interface on these inputs only. Reserve any claim about actual study choices until compliance, label mass and missing-choice bounds have also been reported on the study inputs themselves.