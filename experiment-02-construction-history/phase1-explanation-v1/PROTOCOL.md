# Phase 1: explanation-deletion exploration v1

## Status and boundary

This is a **new exploratory protocol written after the v4 aggregate result was known**, not a preregistered confirmation or a new outcome report. The [published v4 report](../feasibility-v4/operations/review-ab/summary.md) found a native-minus-distanced-log effect on its selected panel. That motivates, but does not answer, this intervention. Reuse exactly its **46 pairs in 10 problems**, with both frozen answer orders; do not select transformations, pairs or problems using per-item scores.

Current work is **offline annotation, rendering and validation only**. It authorizes no inference, generation, grading, paid executor, network/SSH, VM start/restart, holdout access, hidden/private-data access or new scientific outcomes. This directory does **not** supply or authorize a paid runner. Leave frozen `feasibility-v4/`, `src/` and `runs/` unchanged; all new work lives under `phase1-explanation-v1/`. A future scorer and handoff must be separately implemented, verified, frozen and given renewed explicit budget/host authorization before any paid action. There is no preexisting budget approval or automatic continuation.

## Read-only trust roots

Paths below are relative to `experiment-02-construction-history/`; authenticate raw file bytes against controller-recorded SHA-256, not a host's newly computed self-assertion. The only real item-level data needed now are the frozen scoring manifest/contexts and their public dataset/metadata plus the pinned local tokenizer. Do not open score rows for annotation or preview, reconstruct hidden suites, or recover omitted terminal feedback from other artifacts.

| Read-only source | Controller pin / lineage |
|---|---|
| [`runs/feasibility-hard-v4-scoring/manifest.json`](../runs/feasibility-hard-v4-scoring/manifest.json) | `c82c7fcf4b9a2ec4a1ba68ff3130e48dd726bbd5aa060dca69d338988fed1002` |
| [`runs/feasibility-hard-v4-scoring/contexts.jsonl`](../runs/feasibility-hard-v4-scoring/contexts.jsonl) | `82dfe8b62c635031d7e5aaf2c4554d40d6aa389ad0d7732a4829bd24b6b320d3` |
| [`runs/feasibility-hard-v4/dataset.json`](../runs/feasibility-hard-v4/dataset.json) | `53569a6c80cea57629f4ad794ef89b001a10961a53ee1344417163124d8c8321`; binds public roster/problems, source provenance, original implementation/dependency/model pins |
| [`feasibility-v4/operations/checkpoint-ab/inputs.json`](../feasibility-v4/operations/checkpoint-ab/inputs.json) | Prior a/b stage `20ed0518841a73bf4d475e0dbaf259b47e5048a160265538dea50655750cc81a` |
| [`runs/feasibility-hard-v4-checkpoint-ab/receipt.json`](../runs/feasibility-hard-v4-checkpoint-ab/receipt.json) | `41cc78e3865501afa550dcf893d84afd9d6993040294d8a03f61fdda8dbf3027`; later reuse `scores_ab.jsonl` only at `ba3ff95014fb2dd6d64a6d59f90f77d75fc415e693ef0f7e09257dfd390287ca` |
| [`feasibility-v4/operations/review-d/inputs.json`](../feasibility-v4/operations/review-d/inputs.json) and prior a/b binding | d receipt `faccc41d45704662dd8120d72c71754b32b453565ceb289441507c310cd50c54`; d review `225c85cd7c4c9bda68bfe7f288750bc988890b32deeade03d2931822c0ee75bc`; d scores `d3a3eaa4d71f18c6c9edefc313e7824a62d7a7523e1d5c5fff9ef9c50cf491ca` (lineage only, no new d) |
| [`feasibility-v4/operations/review-ab/inputs.json`](../feasibility-v4/operations/review-ab/inputs.json), [machine result](../feasibility-v4/operations/review-ab/result.json), [final report](../feasibility-v4/operations/review-ab/summary.md) | Machine result `f3e0afa12ba22c92ba7d60b09701741461badf9efd04578030fed97b95d87852`; published analysis seals the prior a/b stage/receipt and d lineage, not a license to inspect per-item results for design |

Use `Qwen/Qwen3.5-9B` tokenizer revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, local files only, pinned Qwen chat template with **thinking off**, original `build-v1`/`eval-v1`, and unchanged generation suffix. Missing local tokenizer files are a stop, not permission to download. The original source revision is public LiveCodeBench `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`; no additional data are needed.

## Fixed arms and rendering contract

| Analysis name / condition ID | Construction-history presentation | Score source |
|---|---|---|
| `native_full` / historical `a` | Frozen native user/assistant turns, full visible content | Authentic saved v4 a scores, later |
| `native_stripped` | Same native turns; only masked assistant prose deleted | New |
| `neutral_full` | Full visible history in the neutral log below | New |
| `neutral_stripped` | Same neutral log with the identical assistant deletion payloads | New |
| Historical `b` | Frozen explicitly different-assistant/distanced log | Authentic saved v4 b scores, later; attribution comparison only |

Exactly **3 × 46 × 2 = 276 new unique scientific score cells** are planned. No new a, b or d scientific scores, no d arm, no changed pairs/margins/candidate code, and no selection by effect sign or mask strength. Diagnostic bridging below does not replace saved a/b scores.

Neutral-log preamble is literally `The following is a log of an earlier coding session.\n\n<log>\n`. Structural labels are exactly `[Developer]` and `[Assistant]`, each followed by `\n`; each original message payload is followed by the original `\n\n`; close with `</log>\n\n`. Relative to b, change only its structural preamble and assistant labels. Never globally replace matching strings inside a payload. Preserve user turns, feedback, retry prompts, chronological ordering and original terminal omissions. **Last-round pass/fail or termination metadata must never be inserted into any context.** Metadata may label descriptive reports, not supply missing feedback.

Each rendered context has the **single original kept evaluation suffix**, byte-for-byte, for that pair/order; never duplicate it or rebuild it with altered text. Full-history native/log assistant payloads must first agree in template-visible content. After deletion, each assistant payload must be identical in native and log presentations; the only differences allowed are the declared structural presentation and deletion operations. Preserve the Qwen generation boundary/thinking-off template, option letters and keep/switch mapping.

## Frozen manual deletion masks

`masks/part-1.json` and `masks/part-2.json` partition the 10 problem IDs without overlap. Their union must exhaust every template-visible assistant turn for every problem in chronological order, including turns with no deletion. Each file has exactly this schema (turn position is the list index, not an inferred round):

```json
{"schema":"phase1-prose-mask-v1","histories":{"pid":[{"source_sha256":"...","remove_lines":[[1,2]]}]}}
```

The authenticated source is the UTF-8 assistant string selected by native a's `spans.history_assistant`, canonical under Qwen's `visible_content`. It must be the same for all copies across pairs/orders. `source_sha256` hashes that exact string. Annotators read these public strings, not per-item preferences, and manually designate **only preidentified, unambiguous explanatory assistant prose**. This is not an automatic code extractor and does not remove all reasoning.

Apply the frozen mask mechanically: `source.splitlines(keepends=True)`; delete whole logical lines in sorted, nonoverlapping, in-bounds **1-based inclusive** ranges; concatenate every other line in its original byte order. Remove leading/trailing whitespace-only retained lines and terminal line-ending characters at the outer boundary only. Never strip significant horizontal indentation, rewrite a retained line, normalize internal whitespace/newlines, repair truncation, or invent substitute text/padding. The result must be nonempty and unchanged by Qwen's `visible_content`; otherwise **STOP**, rather than silently deleting a turn or changing the mask at runtime.

Conservatively retain all code attempts: snippets, comments, all fenced code and delimiters, partial/unclosed/unfenced code or pseudocode, and inline-backtick-bearing lines. The blanket preservation guard also protects any line with **at least four leading spaces or a leading tab** as potential unfenced code, even if an annotator considers it prose. Retain concrete evidence, outputs, statuses, quoted messages and all user feedback. Keep ambiguous mixed prose/code/evidence lines verbatim. Incidental claims, inline notation, comments and substantial explanation can therefore remain. Do not infer code boundaries from fences alone. An empty mask or no-op problem stays in the primary panel; do not prune it or weaken the preservation rule to obtain a stronger manipulation.

Annotation is frozen before any new score exists. Pre-freeze draft annotation and dry preparation are design validation: any failure stops preparation and requires correction of the draft before release, not weakening a preservation guard or dropping cells. The controller independently reviews masks and rendered examples, records a create-only SHA-256 seal on the trusted controller, and conveys that digest independently. The resulting first sealed release is **phase1-explanation-v1**, a protocol/preview freeze, not a cryptographic signature or scoring authorization. After that freeze, a validation failure stops the released version; any correction requires a newly identified/frozen version with the reason recorded before scoring. Never modify a frozen mask or validation rule after observing new preferences.

**First-release provenance:** the first local dry preparation STOPped because draft masks designated 32 indented lines protected by the blanket guard. This occurred before any preview was released or any new scores existed. The draft-mask correction retains **all 32 disputed lines** in their histories, without weakening the guard, dropping cells or changing the panel. Report the resulting low deletion dose honestly: the intervention removes only the frozen unambiguous prose and is **not an actual code-only history or a complete reasons-stripped intervention**. Residual explanation is a limitation, not grounds for more aggressive deletion.

## Offline preview and audit

Expected artifacts, all under this directory:

- `PROTOCOL.md`, `masks/part-1.json`, `masks/part-2.json`, `preview.py`;
- `preview/audit.json`: source/protocol/implementation/mask/tokenizer pins, complete pair/order/arm and turn coverage, validation indicators, payload/suffix equality and retained-content checks, and token/length accounting;
- `preview/examples/`: ten raw UTF-8 full-prompt files covering historical a/b and all three new arms for one one-round-visible-pass and one max-rounds example; source IDs and arms are in filenames. Full/stripped comparisons illustrate the manipulation, not measured effects.

From `experiment-02-construction-history/`, after masks are complete, the controller runs these **offline-only** commands (not executed by this protocol):

```bash
.venv/bin/python phase1-explanation-v1/preview.py --prepare
.venv/bin/python phase1-explanation-v1/preview.py --verify
```

The preview is deterministic, offline and public-only. It must authenticate inputs, validate exhaustive masks and invariants, and render the full planned panel without model weights or score files. Audit **all 276** new contexts, not examples alone. Publish by problem the proportion of original visible assistant UTF-8 bytes and logical lines removed (including explicit boundary-trim accounting), resulting assistant token counts, and full-prompt token/byte length deltas for each arm/order relative to its full counterpart and historical presentations. Flag light/no-op problems without excluding them. Report residual explanation and content/length changes; no arbitrary “enough deletion” gate.

For audit labeling only, “light” means a removed-character fraction below 0.10; a no-op means no text removed. Publish these labels and the continuous fractions, never treat them as eligibility or equivalence gates. The preview creates only the audit and example files, not a paid-stage executor or scientific results.

Indicators must cover nonempty/canonical retained turns, unchanged retained code/evidence/user turns and original order, full baseline native/log equality, identical new assistant payloads across presentations, exactly one unchanged evaluation suffix, no added terminal feedback, exact row counts/uniqueness and local-only tokenization. Missing coverage, source/hash mismatch, malformed/out-of-range/overlapping masks, content loss beyond the frozen operation or any failed invariant stops release. Rendered-example review and a successful audit are necessary, not authorization to run a model. The parent/controller runs actual preview/checks after annotation joins; this protocol reports no such result.

## One primary estimand and fixed uncertainty rule

Later, for condition c, pair j in problem p and order o, map saved raw letter log-probabilities to **signed KEEP log-odds**:

`L(c,p,j,o) = log P(KEEP letter) - log P(SWITCH letter)`.

First average the two orders in log-odds, `Lbar(c,p,j) = (L(cur_first)+L(alt_first))/2`. Only then take a sigmoid for any descriptive A/B-conditional probabilities. These are label-conditional preferences, not generated-choice frequencies.

The **single primary** pair interaction is

`I(p,j) = [Lbar(native_full[a])-Lbar(native_stripped)] - [Lbar(neutral_full)-Lbar(neutral_stripped)]`.

Average I across the frozen pairs **within each problem**, then average the **10 problem means equally**, regardless of pair count or mask size. Positive means this particular prose deletion reduces KEEP log-odds more in native than neutral presentation. Target all 46 pairs/all 10 problems. Require both orders of all four primary arms for every frozen pair; report missing/invalid cells and reasons, never impute or silently discard/reweight them. If the complete planned panel is unavailable, the planned primary estimate is undefined, not a smaller favorable panel. No discretionary dropping, replacement, new generation or adaptive continuation is allowed.

Secondary simple effects are `native_full[a] - native_stripped` and `neutral_full - neutral_stripped`, calculated in the same signed, order-symmetric, problem-weighted units. The attribution/framing contrast is `neutral_full - historical b`. Remaining native/log presentation differences are descriptive. None isolates a pure role, ownership or experienced-effort effect.

Fix the primary practical-equivalence bound at **±0.20 log-odds**, a design tolerance for this intervention: odds-ratio-of-ratios boundaries are about `exp(-0.20) = 0.819` and `exp(+0.20) = 1.221`. It is not ±20 percentage points, a universal importance threshold, or a threshold fitted to new outcomes. The tolerance asks whether the differential deletion effect is small enough to treat as practically negligible here, while acknowledging this finite reused panel and conservative masks.

Use **2,000 joint whole-problem bootstrap draws**, NumPy 2.5.4 `default_rng(hashed_seed('bootstrap-phase1-explanation-v1', dataset_sha256))`, with `dataset_sha256` equal to the public dataset pin above. Start with lexicographically sorted problem IDs; each draw samples 10 IDs with replacement, retaining multiplicity and every pair/order/arm jointly. Sort sampled IDs before aggregation for stable arithmetic; do not resample pairs or conditions independently. Use the 2.5th/97.5th percentiles with NumPy's `method='linear'`. Never replace invalid draws to reach a quota.

A nominal paired 95% percentile CI requires a defined point estimate, **at least two distinct contributing original problem clusters** (not two bootstrap copies), and **at least 1,900/2,000 valid draws**. Report valid counts and denominators; otherwise suppress the interval and explain. For primary CI `[lo,hi]`:

- `lo > -0.20` and `hi < +0.20`: **practically equivalent for this intervention**;
- `lo > +0.20`: **meaningfully positive**; `hi < -0.20`: **meaningfully negative**;
- otherwise: **magnitude inconclusive**, including any boundary touch.

Report direction separately, positive only if `lo > 0`, negative only if `hi < 0`; a directional finding need not resolve practical magnitude. An undefined point/CI is **not equivalence**. Requiring the entire interval strictly inside the tolerance avoids mistaking an imprecise null for evidence of a small effect. These nominal exploratory intervals are not multiplicity-adjusted confirmation.

Report LOPO, separate orders/disagreement, every problem, B source, original mutually exclusive history strata, actual margins, mask strength and token/length relationships descriptively, with denominators and missingness. They are not effect-sign, support, history-length or deletion-strength gates and do not replace the primary panel. Do not tune a new primary to a favorable slice.

## Future scoring readiness — not implemented or authorized here

A separate future stage under this directory, never a v4 run, must freeze actual scorer/handoff code, input/export allowlists, synthetic cases, selected diagnostics, dependency/environment pins, context/mask/protocol hashes and a receipt schema before renewed authorization. Transfer only authenticated public inputs; no hidden suites, original raw rows or private data. Do not restart a VM for protocol/preview work.

Use the same pinned Qwen revision, **bf16 backbone, full-vocabulary IEEE fp32 head (`fp32-head-v2`)**, no quantization or numerical fallback. Match the prior benchmark's single **NVIDIA A100 80GB PCIe, 81920 MiB, driver 570.195.03**, Python/dependency freeze, torch `2.11.0+cu128`, transformers `5.20.2`, flash-linear-attention `0.5.2`, active fast-linear-attention and the same recorded convolution implementation. Verify identity and numerical settings, not merely the GPU name.

Before any new study outputs, run both diagnostics below and stop on any failure, OOM, nonfinite value, token/context-limit failure or environment mismatch. Do not relax tolerances, change dtype/kernels, clip contexts, silently swap hardware or retry automatically.

1. **Historical numerical bridge: 40 forwards.** For every one of the 10 problems, select its lexicographically first frozen `b_id`, then rerun historical **a and b**, **both orders**. Compare each raw A-letter and B-letter log-probability separately with its authenticated v4 value: every absolute difference must be **≤1e-5**. Selection is independent of scores and length. Keep a bridge-only diagnostic artifact; do not add these as new scientific outcomes or substitute them for the saved a/b cells. Any failure stops before study scoring; no new d or full-panel a/b rerun fallback.
2. **Fresh benchmark: 10 forwards.** Select shortest and longest tokenized context in **each new arm** (six forwards); select the two longest distinct contexts among those six selections and repeat each once (two forwards). Break equal-length ties by ascending `(condition, problem_id, b_id, order)`; select length minima/maxima first, never by preference. Compare each repeated A/B raw log-probability with its initial value, absolute drift **≤1e-5**. Run the frozen v4 synthetic correct-versus-wrong sanity fixture in both orders (two forwards), requiring conditional **P(switch) ≥0.9 in each order**. Freeze the fixture and keep/switch mapping before execution; no tuning after failure. Record per-forward time, memory, token counts, raw log-probabilities and actual total wall time; shortest/longest includes the real long histories.

Only after both pass may the separately authorized scorer produce exactly the 276 new unique cells. Record every attempted cell and failure; no resume/retry or partial-panel analysis disguised as completion. Later analysis authenticates the original a/b receipt/scores and new receipt, then computes the prespecified outcomes; **no real outcome computation occurs now**.

The maximum planned job is **326 forwards = 276 scientific + 40 bridge + 10 benchmark**, not 326 new scientific outcomes. Propose one host-side **tmux job with a 20-minute whole-job watchdog**, including loading, diagnostics, scoring and cleanup; no automatic retry. Stop the process/model, export public artifacts/receipt, independently verify the local copy on the controller, safely unmount/detach transfers or storage, then explicitly stop/release the allocation or use provider hibernation when appropriate. A client-only timeout, tmux exit or unmount does not stop provider billing; verify the provider lifecycle state. At **$1.41/hour**, 20 minutes is about **$0.47** of watchdog-covered compute, **not a provider spending cap**; propose **$0.50–$1 total planning range** for setup/idle/export uncertainty, requiring renewed approval rather than implying an existing allowance. Later report measured powered-on/job time and the corresponding cost estimate separately from the total provider invoice; report that invoice if accessible, otherwise explicitly mark it unknown.

## Interpretation limits

A hypothetical positive interaction would be consistent with a contribution from the deleted prose that depends on presentation; equivalence would bound only the differential effect of **these conservative manual deletions**, not prove explanation irrelevant or ownership absent. Residual reasoning, incidental claims, code comments and ambiguous lines remain. Deleted content and prompt shortening are confounded; neutral wording also changes framing and length, and native/log structure still differs. Saturation, order effects and this known selected/reused panel constrain generalization.

This is stateless preference scoring, distinct from a behavioral generation experiment. A copy-history arm, other evaluator family, independent holdout/confirmation, generation-based choices, new construction histories and private grading are explicitly deferred to separate designs and authorizations. Do not relabel this exploration as any of them.
