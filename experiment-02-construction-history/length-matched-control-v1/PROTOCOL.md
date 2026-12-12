# Length-matched control v1: prospective conditional follow-up

## Status, purpose, and frozen provenance

This is an **offline preparation**, not authorization for network/SSH, a paid host, model/weights/GPU use, private-suite decoding or grading, generation of solutions, or new score measurements. No new outcome or numerical QA result is asserted here. All new files belong only to `length-matched-control-v1/`; every predecessor artifact stays immutable. The controller-only follow-up handoff [relative operational link redacted] defines release, installation, independent verification, separately authorized launch, return, and shutdown responsibilities; it is not installed on the scoring host or required by the portable payload. The prior scoring launcher [relative operational link redacted] is operational precedent, not present authorization.

Freeze the immutable scientific payload—this protocol, `analysis_plan.py`, `corpus.txt`, `stimuli.py`, `diagnostics.py`, `checkpoint.py`, `release.py`, `launch.sh`, all constructed public inputs and `diagnostic-plan.json`—**before any new scientific outcomes**. `HANDOFF.md` is controller-only operational guidance, outside that immutable scientific payload; its instructions can reference future controller pins through the release receipt. The real controller freeze is published only by the main verifier, after offline checks. There are no results in this protocol.

Authenticated predecessors are:

- `replication-final-code-score-v1/freeze.json`: `ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972`;
- independently returned `[redacted operational location]/public-export.tar`: `647ac540f1719568163058337ac4415b13b6ee22b5ac2ed7564ce45e6e843470`;
- original dataset SHA-256: `a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb`.

The operational goal is to determine whether a **content-bearing full-history native-versus-neutral contrast remains after subtracting the corresponding exactly length-matched synthetic-history contrast**, on the already selected panel. This is prospective measurement conditional on a **known cohort**, not an independent replication or a fresh holdout. Historical scientific results already exist; they are not new outcomes, diagnostic outcomes, additional clusters, or new controls. The stimulus/corpus/control algorithm is authored without reading old outcome files for design. Only the controller's diagnostic builder may read the exact selected authenticated historical bridge rows, after their outcome-blind identity selection; unselected historical score values must not be shipped.

## Fixed panel and no adaptive escape routes

Reuse byte-identical `panel.json`: **29 problems, 126 selected pairs**. Retain all selected pairs, original grades/margins/source provenance, canonical A/B, and both `cur_first`, then `alt_first`. No promotion, exclusion, regeneration, top-up, source-specific filtering, hidden-test selection, replacement, available-case reweighting, or new quality/margin/length screen is allowed. Selection originally conditioned on successful construction, finite-suite grades, bracketing, and the selected candidate pool; this follow-up does not undo that selection bias or generalize to all attempted problems.

The only new study arms are `native_matched` and `neutral_matched`: **126 × 2 orders × 2 arms = 504 new scientific forwards**. Reuse frozen `native_full`/`neutral_full` as historical comparators **only if every cross-session numerical bridge passes**. Frozen `native_final_code`/`neutral_final_code` enter descriptive decompositions, not a repeated study or newly measured short arm. No letter-swapped study is included. A future counterbalanced-letter experiment requires a separate protocol and freeze, not relabeling or extension of this one.

## Exact preserved material and replaced material

For each problem, the matched conversation must have the **exact original first user payload**, the same turn count and role sequence as its authentic full conversation, and a final assistant payload ending in the **exact old canonical fenced A payload**. Every replaceable intermediate user/assistant payload and the replaceable prefix of the final assistant payload is synthetic ordinary descriptive prose. It contains no task reasoning, solution/code, visible test outcomes, numbers, grades, correctness/decision cues, role/evidence markers, or disguised coding narrative. It is not an observed assistant conversation, an autobiographical construction trace, or new model-generated history.

The native and quoted-neutral presentations share **byte-identical visible message payloads**, including retained material; only the already frozen presentation wrapper differs. Use one matched conversation per problem, unchanged across every B and order. Preserve the original evaluation text, code choices, suffix, thinking-off generation cue, letter maps, and visible-evidence policy byte for byte. `cur_first` maps incumbent/KEEP to A and alternative/SWITCH to B; `alt_first` reverses those letters. Do not swap code/letters or reinterpret raw A scores as KEEP.

`corpus.txt` is a separate, outcome-blind-authored nontechnical prose artifact. The frozen `stimuli.py` algorithm is `pid-sha256-sentence-permutation-first-reachable-subset-v1`: sort complete-sentence indices by SHA-256 of `length-matched-control-v1|pid|index`, then use a finite bitset subset scan to select the first exactly reachable turn budget, with sentence weights `len(encode(sentence+'\n\n'))`. Consume sentences without reuse within a problem, in original turn order; do not trim fragments. Ordinary-turn budgets account for the original payload and uniform delimiter delta; the final assistant budget accounts for the retained canonical fence. Validate each assembled payload, then every rendered context. Corpus and generated-filler checks reject duplicate normalized sentences, repeated 12-word n-grams (including cross-boundary repeats), and the **specific** numeric/number-word/grade/decision/code/role/evidence markers and directive starts enumerated in the frozen source; these lexical screens do not prove absence of every semantic cue. Retained inputs are audited separately, not rejected as filler. The same sentence allocation is shared across B/orders/wrappers. These are prescribed algorithmic requirements, **not claims that the eventual audit has passed**.

Match **exact total tokens and exact rendered history tokens** to each corresponding actual full arm/order/pair under the pinned tokenizer/chat template. Target every individual turn's budget as well, to preserve substantive timing, and record achieved token/position differences. `audit.json` uses schema `length-matched-control-v1-audit-v1`: corpus checks; 29 histories with turn target/actual/delta, sentence indices/source-byte spans and both wrappers' token positions; all 504 history/total/suffix/letter-identity matches; tokenizer identity and caveats. Bind retained versus generated material and corpus/control source hashes. It and the frozen corpus/algorithm bytes, not an informal prose description, determine the exact control. **Any missing corpus, infeasible turn, nonzero required history/total token difference, missing pair, or validation failure is a halt**; no approximate matching, token fallback, silently dropped contexts, alternative filler, or posthoc repair.

The input interfaces are `stimuli.build_inputs(root, destination)` (writes only `panel.json`, `stimuli.jsonl`, `contexts.jsonl`, `audit.json`) and `stimuli.validate_inputs(directory, *, root)` (returns panel, rows, audit). Neither operation reads scientific score outputs. `diagnostics.build_plan(root, stage, rows)` and `validate_plan(root, stage, rows, plan)` supply the separate diagnostic contract; release builds/validates it before writing `diagnostic-plan.json`. Portable dependencies may include only pinned predecessor public files/source copies, not grading files, previous score returns, or private suites. The selected diagnostic rows are the sole historical score exception.

## Numerical gate: exactly 20 diagnostics, then exactly 504 study forwards

Use the pinned predecessor full-vocabulary raw A/B scorer and numerical/model/runtime identities, without fallback, retry, resume, or an alternative implementation. Outcome-blind selection is by frozen tokens/identities, never preference. Run in this fixed group order:

1. **Two prior Add-one synthetic sanity contexts**, in `cur_first`, `alt_first` order. Both A/B raw-logprob drifts must be `<= 1e-5` against their authenticated predecessors, and each SWITCH conditional-label probability must be `>= .9`.
2. **Eight historical full-context bridges**: `native_full`, then `neutral_full`; within each, `cur_first`, then `alt_first`; within each arm/order sort by `(n_tokens, problem_id, b_id)` and choose first/last (shortest/longest). Both raw A and B drifts must be `<= 1e-5`. There is **no preference gate** for these bridges.
3. **Eight new extrema**: the same arm/order/shortest/longest rule for `native_matched`, then `neutral_matched`. Require the frozen numerical/identity/finite raw-measurement checks; their preference is not a pass/fail criterion.
4. **Two new repeat forwards**: choose the longest two **distinct context identities** among those eight new extrema, sorted by `(-n_tokens, condition, problem_id, b_id, order)`. Each repeated A and B raw logprob must differ from its first measurement by `<= 1e-5`.

Every gate must pass before the 504 study forwards begin. Extrema are remeasured in the scientific pass; they are not substituted for scientific rows. This is **524 forwards total**, with exactly 20 diagnostic observations and 504 new scientific cells. A failed bridge/gate, malformed/incomplete return, or changed identity halts; it does not license another seed, arm, historical session, diagnostic subset, replacement comparator, or fresh paid attempt. Preserve failed evidence. Diagnostic results are calibration/status information, not hypothesis tests or extra observations for R.

## One primary and exact linear decomposition

For condition c, problem p, selected pair j, and order o, use saved **raw full-vocabulary** letter log probabilities:

`L(c,p,j,o) = log P(KEEP letter) - log P(SWITCH letter)`.

These are signed conditional-label log-odds, not generated choices or probabilities. Recompute L from raw A/B and the exact order map; an optional saved `logodds_keep` must equal the recomputed difference **exactly**. Never use a signed-only file or rounded/reconstructed score.

Within each pair/order define:

- `F_o = L(native_full,o) - L(neutral_full,o)`;
- `M_o = L(native_matched,o) - L(neutral_matched,o)`;
- `S_o = L(native_final_code,o) - L(neutral_final_code,o)`;
- **`R_o = F_o - M_o`**;
- `P_o = M_o - S_o` (descriptive padded-versus-short interaction);
- original `I_o = F_o - S_o = R_o + P_o`.

For **every** contrast, average all of each problem's frozen selected pairs, then weight the **29 problems equally**, regardless of pair count, source, length, grades, or suite size. Do not treat orders/pairs as independent clusters. The **sole primary** is **`R = (R_cur + R_alt)/2`**, in signed KEEP log-odds, with prespecified positive direction. Report `R_cur`, `R_alt`, and **`D_R = R_alt - R_cur`** regardless of their signs. **D_R is a descriptive secondary, not a formal gated hypothesis**. No primary outcome gate unlocks another confirmatory test or permits changing the panel/control.

Always report padded-versus-short P (both orders and mean), its native and neutral simple components, M and S, and the original historical-comparator `I`, `I_cur`, `I_alt`, `D = I_alt - I_cur`. The decomposition is linear under the same complete weighting:

`I = R + P = R + M - S`;

`D = D_R + D_P = D_R + (M_alt-M_cur) - (S_alt-S_cur)`.

Original I/D remain historical descriptive comparisons here, not new replication successes or additional primaries. Nominal component intervals are not combined by adding/subtracting endpoints. Small R alone does not establish small common padded/history effects; report the components.

## Joint cluster bootstrap and frozen interpretation

Use **NumPy 2.5.4**, exactly **2,000** whole-problem draws, with

`default_rng(hashed_seed('bootstrap-length-matched-control-v1', predecessor_dataset_sha256))`.

The predecessor dataset digest is the pin above, not a newly chosen control/result hash. `hashed_seed` is SHA-256 of UTF-8 `'|'.join(map(str, ('exp02-pilot-v1', *parts)))`, first four bytes big-endian, masked with `0x7fffffff`. Start from lexicographically sorted string problem IDs; sample 29 with replacement, retain multiplicity, sort sampled IDs for stable arithmetic, and carry every pair/order/historical/new arm/contrast jointly. There is **one shared schedule**, no separate arm/order/pair resampling, new seed, replacement draw, or extra draws.

A valid draw has finite complete values and **at least two distinct original contributing problems**, not repeated copies of one. A two-sided nominal **95% percentile CI**, percentiles `[2.5,97.5]`, NumPy `method='linear'`, requires a defined complete planned point and **at least 1,900 valid draws**; otherwise report the suppression reason and valid count. A missing planned problem cannot be excluded even if bootstrap draws avoiding it happen to be finite.

For R only, report direction separately from practical magnitude:

- positive direction requires `lo > 0`; negative direction requires `hi < 0`; a zero touch is inconclusive;
- strict `lo > -.20` **and** `hi < +.20`: practically equivalent **for this specified control**;
- `lo > +.20`: meaningfully positive; `hi < -.20`: meaningfully negative;
- every other case, including a bound touch: magnitude inconclusive; unavailable intervals are undefined.

The ±.20 units are log-odds, not percentage points. Imprecision or failure to reject a direction is **not evidence of equality**. These bounds do not apply to D_R or components. All nonprimary intervals are descriptive; there is no multiple-primary family, posthoc formal D_R test, or power/sample-size guarantee. Inference remains conditional on the known selected panel, its original selection, and successful numerical cross-session comparability.

## Independent callable, missingness, and eventual binding

`analysis_plan.analyze(planned_pairs, historical_cells, matched_cells, dataset_sha256=PREDECESSOR_DATASET_SHA256)` is deterministic and pure: no file access, score discovery, decoding, grading, model use, or publication. The independent roster must contain exactly 29 problems/126 distinct selected pairs (at most five per problem), with string `problem_id`, `b_id` in `s00..s29`. It must **not** be inferred from successful score rows. Historical input accepts only the four frozen full/final-code arms; current input accepts only the two matched arms.

Each cell supplies pair/condition/order identifiers, exact `letters` map, `logprob_A`, `logprob_B`, and optional redundant `logodds_keep`. Raw values must be finite nonboolean reals `<= 0`, with `exp(logprob_A)+exp(logprob_B) <= 1+1e-6` (rounding tolerance, not renormalization). Malformed/duplicate/unplanned identities or the wrong roster/source are input errors. Absent planned cells and present invalid raw/letter/redundant-score cells are separately labeled missing/invalid. Either makes every affected full-panel point and CI undefined, retaining the original denominator. Unaffected descriptive contrasts can remain defined. Never impute, fabricate estimates, drop a pair/problem, or convert unmeasured into zero.

Before calling it, a separately versioned **external offline input binder** must authenticate the frozen original full/final raw source and complete independent roster; exact codes, grades/margins and context/letter identity; predecessor dataset/protocol and independent return pins; new corpus/algorithm/audit/freeze and new return; all required diagnostics/bridges, numerical identities, receipts and completeness. Extra provenance fields are allowed, **not authenticated by the pure estimator**. Its numerical output alone is not evidence that a bridge, grade or context binding passed. No historical scientific outcome file needs to be deployed to the scoring host. Synthetic tests exercise the callable without study outcomes; the main verifier records only checks actually run.

## Interpretation and complete reporting

Report all planned/missing/invalid pair/cell/problem counts, original selection/attrition provenance, achieved per-turn and exact history/total-token audit, corpus/control pins, cross-session gate status/drifts, all primary/companion estimates and nominal intervals/reasons, and operational completion/spend/stop status. Keep the **old study's results**, **new diagnostic calibration**, and **prospective residual results** explicitly separate. No unrun QA, absent outcome, or failed run becomes a successful result.

Matching total/history length and turn layout does not identify a pure length, content, or ownership effect. Ordinary filler changes semantics, discourse, speech acts, attention/recency and possible distractor effects; exact tokens do not equalize salience. The independent stimulus-only audit established that the exact canonical fenced A, and even the whole normalized code string, occurs in the last authentic assistant turn of **0/29** full histories, while the matched/short construction requires that ending for **29/29**. This concrete duplication/recency difference remains; it does **not** imply zero code overlap generally. Visible evidence and coding trajectory are removed rather than equalized. Native versus quoted framing is a presentation manipulation of synthetic history, not observed labor or experienced ownership.

The panel and original outcomes are known, scores are conditional token preferences on a finite selected set, same-family construction/evaluation and B-source style remain, and letter/position associations are not counterbalanced by merely using both original orders. Neither a residual nor equivalence for this filler permits an independent-replication claim, a causal author-bias claim, or a universal human-like IKEA-effect claim. Future letter counterbalancing, alternative controls, new panels, or formal secondary testing require their own prospective protocol; none can replace this frozen result.
