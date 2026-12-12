# Letter counterbalance v1: prospective known-panel follow-up

## Status and immutable provenance

This is **offline preparation only**. It authorizes no network/SSH, paid action, host provisioning or lifecycle action, model/weights/torch/GPU/inference, private tests, decoding/grading, new solutions, or new measured scores. No BA scientific outcome exists in this protocol. All changes belong to `letter-counterbalance-v1/`; frozen ancestors remain unchanged. Only the main controller publishes and independently verifies the real freeze after preparation and scoped offline acceptance checks.

The genuine parents are:

- FULL: `replication-final-code-score-v1/freeze.json`, SHA-256 `ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972`;
- MATCH: `length-matched-control-v1/freeze.json`, SHA-256 `bed6db9c63ffa30ff25756b00d11b13796a74614f8cd80e00e710e1341a7afbb`;
- their identical `panel.json`: SHA-256 `a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c`, **29 problems / 126 pairs**;
- original dataset SHA-256 `a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb`;
- existing completed QC: `length-matched-control-review-v1/result.json`, SHA-256 `23f86daaac98a322e4402dda0089590c779708d9f99ad26b4cd3a0e670c8fbb3`.

The historical diagonal **H_AB = +1.622**, rounded, is already known descriptively. It is not a new result, fixed replacement for authenticated raw AB data, new primary, diagnostic, or success criterion. Freeze the definitions, selection, diagnostics, inputs, analysis, and execution policy below **before any new scientific outcome**. The follow-up is conditional on a known selected panel, not independent replication or a fresh behavioral study.

## Fixed factorial and physical identity

Reuse every frozen selected pair and its original codes, grades, margins, provenance, and physical orders. No new pairs, short arms, exclusions, replacement, promotion, top-up, new quality/length screen, hidden-test selection, adaptive design, or available-case roster is allowed. Retain original problem-selection/attrition provenance; the original panel was selected on successful construction, finite-suite grades, bracketing and the candidate pool, not sampled independently of that process.

The **only new scientific conditions**, in this exact traversal order, are:

1. `native_full_ba`;
2. `neutral_full_ba`;
3. `native_matched_ba`;
4. `neutral_matched_ba`.

They are BA relabelings of the corresponding four public parent arms, not new histories or controls. Traverse **panel pair → `cur_first`, `alt_first` → the four conditions above**. Existing order names denote physical code position, never alphabetical label position. `label_layout='BA'` is explicit on every new scientific cell. There are **126 × 2 physical orders × 4 arms = 1,008 new scientific cells**, not six arms and not a rerun of the historical panel.

After all numerical gates pass, the offline analysis binds **1,008 historical AB controls** from `native_full`, `neutral_full`, `native_matched`, `neutral_matched`, with the same panel and both physical orders. Full AB controls come from FULL; matched AB controls come from MATCH. The factorial is exactly **4 required arms × 2 layouts × 2 orders × 126 = 2,016 scientific cells**. `native_final_code`, `neutral_final_code`, their relabelings, and diagnostics are not part of this factorial. Historical rows are not remeasured wholesale, additional clusters, or new observations.

| Layout | Physical order | KEEP position | KEEP letter | SWITCH letter |
| --- | --- | --- | --- | --- |
| AB, historical | `cur_first` | first | A | B |
| AB, historical | `alt_first` | second | B | A |
| BA, new | `cur_first` | first | B | A |
| BA, new | `alt_first` | second | A | B |

Never sort blocks by letter, swap code identities, join by letter, reinterpret `cur_first` as “A first,” or treat a raw A score as signed KEEP.

## Exactly four structural marker edits

For each new context, preserve each original code and evidence block in its original physical position. Change **only the four single-letter structural header/evidence markers**, in original physical sequence, **A,B,A,B → B,A,B,A**. This is a structural, position-specific edit, not a global A/B replacement. Change no statement, history, history wrapper, code byte, visible count, evidence text, block order, whitespace outside those four letters, suffix, or generation/thinking-off cue. The answer instruction remains exactly **`Answer with a single letter: A or B.`**, including its A-before-B wording.

Under the pinned real tokenizer/chat template, each corresponding parent/new context must have exact equal history and total token counts, unchanged offsets, and exactly four changed **prompt-token positions**, each corresponding to one of those structural labels. Bind byte offsets, token offsets, old/new token IDs, and parent/new commitments. Space-prefixed structural A/B marker tokens are distinct from the continuation answer IDs: do not audit against the wrong token IDs. Both answer letters must remain one-token continuations. A failed edit/count/offset/token/bijection check blocks preparation; no approximate match, length drift, alternative tokenizer, or repaired context is allowed.

Authenticate both parents' public inputs/source and their integrity checks. They suffice to construct this stage; do not add `stimuli.jsonl` or depend on private grading files, prior score/grade/model-weight caches, model weights, or unselected old score rows. The pinned CPU tokenizer files/cache are required locally for offline construction and validation. `stimuli.build_inputs(root, destination)` writes only `panel.json`, `contexts.jsonl`, `audit.json`; `stimuli.validate_inputs(directory, *, root)` returns `(panel, rows, audit)`. Construction and validation must not inspect scientific preferences. CPU tokenizer preparation uses the existing isolated `sys.modules['torch']=None` import veto before importing transformers; it does not authorize torch or inference.

## Fixed numerical gate: 38 diagnostics, then 1,008 science

Use the proven pinned full-vocabulary raw A/B scorer and model/numerical/runtime identities. There is one fixed attempt: **no retries, resume, replacement seed, alternate bridge set/session, adaptive early choices, or scientific preference gate**. Run these groups in exactly this order:

1. **`bridge_sanity`: 2** unchanged prior synthetic Add-one contexts, `cur_first` then `alt_first`. Both raw A and B logprob drift from the authenticated prior reference must be **≤ 1e-5**, and each conditional-label SWITCH probability must be **≥ .9**.
2. **`swapped_sanity`: 2** freshly BA-relabeled versions of those **same** synthetic contexts, in the same physical-order sequence, with only the four-marker edit. Each SWITCH conditional-label probability must be **≥ .9** under its swapped letter map (A in `cur_first`, B in `alt_first`). There is **no cross-layout numerical-drift requirement**: relabeling changes the prompt, so these are not raw AB/BA equality bridges.
3. **`historical_bridges`: 16** historical AB contexts, using `native_full`, `neutral_full`, `native_matched`, `neutral_matched` in that order, each with `cur_first`, then `alt_first`. Within every arm/order sort **`(n_tokens, problem_id, b_id)`**, select first and last (minimum and maximum), **then** read only those selected authenticated raw score references from the corresponding FULL or MATCH session. Both raw A and B drifts must be **≤ 1e-5**. Token/identity selection is outcome-blind; there is no preference gate.
4. **`extrema`: 16** new BA contexts, the same arm/order/minimum/maximum rule, using the four `_ba` condition names in the fixed order above. Require identity, pinned numerical-policy and finite raw-measurement checks; preferences are not pass/fail criteria.
5. **`repeats`: 2** previously measured BA extrema repeated once: select **one longest context for EACH physical order from the 16 new BA extrema**, `cur_first` then `alt_first`. Within that order's extrema sort by **`(-n_tokens, condition, problem_id, b_id)`** and take first. These attain the full panel's maximum length within each order, but the explicit extrema scope guarantees an existing first measurement even when lengths tie. Each raw A and B logprob must differ from its first extrema measurement by **≤ 1e-5**. These are not the longest two overall, which could come from only one order.

`diagnostics.build_plan(root, stage, rows)` constructs the plan; `diagnostics.validate_plan(root, stage, rows, plan)` returns its validated plan. Freeze source-parent/session commitments, selected identities, context/token/raw-reference bindings, thresholds, group/order and selection rules in `diagnostic-plan.json`. Read selected historical references only after outcome-blind selection; do not deploy whole old scientific returns to the scorer.

All 38 diagnostics must pass **before** any scientific forward. The 16 BA extrema are remeasured during science, not substituted for scientific rows. The maximum and complete attempt is **38 + 1,008 = 1,046 new forwards**. A failed gate, identity, incomplete/malformed return, or deadline halts and preserves failure evidence; it does not authorize a second attempt or historical-comparator substitution. Diagnostics are numerical calibration/status, not extra scientific cells or hypothesis tests.

## Frozen contrasts and signed interpretation

For each condition c, selected pair j in problem p, physical order o and layout, recompute from saved **raw full-vocabulary** letter log probabilities:

`L(c,p,j,o) = log P(KEEP letter) - log P(SWITCH letter)`.

This is signed conditional-label log-odds, not generated behavior, a percentage, or normalized raw letter probability. The exact layout/order map above determines KEEP. A redundant saved `logodds_keep` must equal the recomputed difference exactly; signed-only, rounded or reconstructed inputs are not accepted.

At each physical KEEP position and letter, define:

`R_{position,KEEP letter} = (L(native_full)-L(neutral_full)) - (L(native_matched)-L(neutral_matched))`,

using suffixed arms in BA. The four cells are **R_first,A** (AB `cur_first`), **R_second,B** (AB `alt_first`), **R_first,B** (BA `cur_first`), **R_second,A** (BA `alt_first`). For every contrast, average **all frozen selected pairs within each problem, then the 29 problems equally**. No pair-count, suite-size, source, grade or length weighting; neither orders nor pairs are independent clusters.

The **sole new primary**, two-sided, is:

**`H_BA = R_second,A - R_first,B`**.

The historical descriptive diagonal is **`H_AB = R_second,B - R_first,A`**. Always report both, all four R cells, and:

- grand mean R: `(R_first,A + R_second,B + R_first,B + R_second,A)/4`;
- **position main effect**: `(H_AB + H_BA)/2`, second minus first averaged over KEEP letters;
- **label main effect**: `(H_AB - H_BA)/2`, KEEP=B minus KEEP=A averaged over positions;
- **position × letter interaction**: `(R_second,B - R_first,B) - (R_second,A - R_first,A)`;
- position simple effects at A and B: `R_second,A - R_first,A` and `R_second,B - R_first,B`;
- letter simple effects at first and second position: `R_first,B - R_first,A` and `R_second,B - R_second,A`.

Thus `H_AB = position + label`, `H_BA = position - label`; the interaction equals the difference between position simple effects (B minus A), or letter simple effects (second minus first). **Positive H_BA means net position-dominant, negative H_BA net letter-B-dominant under these signed definitions.** This compares signed components, not their absolute magnitudes, and does not identify an exclusive, pure, or causal mechanism. A positive pure second-position pattern would persist across diagonals; a positive pure B-label pattern would flip. Mixed and interacting patterns can yield the same diagonal. Equal nonzero components can cancel H_BA, and both diagonals can be zero despite an interaction. Report simple effects and interaction regardless of diagonal signs; do not erase conflicting local effects with a main-effect label.

All nonprimary intervals are descriptive, with no formal secondary test, outcome gate, multiple-primary family or automatic next analysis. Optional within-format/context or raw arm means are descriptive only; no additional analysis is required. Never add/subtract CI endpoints to create a contrast interval.

## One shared bootstrap and strict primary region

Use **NumPy 2.5.4**, exactly **2,000** whole-problem draws, and

`default_rng(hashed_seed('bootstrap-letter-counterbalance-v1', predecessor_dataset_sha256))`.

The dataset digest is the original pinned `a64914bb9beb37ce7df0e5cebb597af102c7f5b7b3d583631851ee188f048beb`, not a new panel/result/control digest. `hashed_seed` hashes UTF-8 `'|'.join(map(str, ('exp02-pilot-v1', *parts)))` with SHA-256, takes its first four bytes big-endian, and masks with `0x7fffffff`. Begin with lexicographically sorted string problem IDs, sample 29 with replacement, retain multiplicity, and sort sampled IDs for stable arithmetic. Carry every selected pair, arm, order, layout and contrast **jointly through one shared schedule**. No arm-, layout-, order- or pair-specific resampling, added draws, alternative seed or replacement draw.

A valid draw has finite complete values and **at least two distinct original contributing problems**, not repeated copies of one original cluster. A two-sided nominal **95% percentile CI**, NumPy percentiles `[2.5,97.5]`, `method='linear'`, requires a complete defined full-planned-panel point and **at least 1,900 valid draws**. Otherwise report the valid count and suppression reason. Missing planned problems are never excluded, even if 1,900 or more draws avoiding them happen to be finite.

For **H_BA only**, report direction and magnitude separately:

- positive direction: `lo > 0`; negative direction: `hi < 0`; touching zero is direction-inconclusive;
- `lo > +.20`: meaningfully positive;
- `hi < -.20`: meaningfully negative;
- strict `lo > -.20` **and** `hi < +.20`: practical equivalence **of this diagonal difference only**;
- every other interval, including touching either practical bound: magnitude inconclusive; unavailable intervals are undefined.

The bounds are signed log-odds units, not percentage points. Equivalence of a difference does not establish small components, absent interaction, equal mechanisms, or no effects. Imprecision and failure to reject zero are not evidence of equality. No bounds are promoted to formal tests on H_AB, main effects, simple effects or interaction.

## Pure callable, missingness, and independent binding

`analysis_plan.analyze(planned_pairs, historical_cells, swapped_cells, dataset_sha256=PREDECESSOR_DATASET_SHA256)` is deterministic and pure: no file access, score discovery, inference, decoding, grading or publication. Its independent planned roster contains exactly 29 problems / 126 distinct selected pairs, string `problem_id`, `b_id` in `s00..s29`, at most five per problem. Never infer it from successful score rows.

Historical input accepts **only the four required unsuffixed arms**, with explicit `label_layout='AB'`; new input accepts **only their four `_ba` names**, with explicit `label_layout='BA'`. A separately versioned offline binder may add AB to older rows only after authenticating their canonical contexts. The estimator never infers a missing layout or fixes a mismapped order. Every cell includes `problem_id`, `b_id`, `condition`, physical `order`, `label_layout`, exact incumbent/alternative `letters` map, raw `logprob_A`, raw `logprob_B`, and optionally exact redundant `logodds_keep`.

Raw values must be finite nonboolean reals ≤ 0 with `exp(logprob_A)+exp(logprob_B) <= 1+1e-6` (rounding tolerance, not renormalization). Malformed, duplicate, unplanned or wrong-source/layout identities are input errors. Missing planned cells and present invalid raw/map/redundant-score cells are separately reported. Every affected full-panel point and CI is undefined, with its original planned denominator retained. Unaffected contrasts can remain defined; they are not substitutes for missing primary/factorial results. Never impute, fabricate crossovers, use signed-only rows, convert absence to zero, or pair different physical identities because their letters match.

Before calling the estimator, the independent external binder must authenticate: the exact frozen panel and dataset; both complete original parent sources/returns and all scientific raw AB rows; grades, codes, margins and parent context/order identities; exact four-marker parent/BA bijections and audit; new freeze/return and complete diagnostics, bridges, model/numerical identities, approval and operational receipts. It must join on **pair plus physical order plus correctly mapped arm/layout**, never letter order. Extra provenance fields are allowed but not authenticated by this pure estimator. Its numerical output alone does not certify provenance, token invariance, diagnostic success or execution completeness.

## Frozen payload and one-attempt operations

The stage source inventory is exactly `PROTOCOL.md`, `analysis_plan.py`, `stimuli.py`, `diagnostics.py`, `checkpoint.py`, `release.py`, `launch.sh`. The constructed data inventory is exactly `panel.json`, `contexts.jsonl`, `audit.json`, `diagnostic-plan.json`. The stage archive includes those **plus `freeze.json` only**, with authenticated portable public dependencies separately bound by the release mechanism. `HANDOFF.md` is controller-only and never deployed or part of the immutable scientific payload. Local synthetic tests are not deployed. Source modes are **0644 except `launch.sh` 0755**. No runtime source-string substitution, monkeypatch disabling integrity checks, or fabricated public fallback may bypass either parent's proven integrity.

Freeze after all edits and scoped synthetic/public-only clean-deployment acceptance, before outcomes; a prepared file is not a published freeze. Public-only installation must independently authenticate the controller pin, parents, source/dependency hashes, modes, tokenizer identity, constructed inputs and diagnostic plan before any authorized launch. No historical scientific file needs deployment beyond selected committed diagnostic references. Offline `--check` is CPU-only/read-only and must not start model/server/hardware probes. No command automatically provisions a host or authorizes a paid run, analysis, next stage, or provider shutdown.

A future paid run requires its own fresh explicit approval binding this stage/deployment, the actual host/boot/machine, trusted Python/cache paths, mounted volume source/filesystem, named export/stop owners, actual already-accrued costs and GPU/volume/IP/other rates, total budget, absolute job/provider deadlines, and **1,008 scientific / 38 diagnostic forwards**. No prior host/rate approval, reset-to-zero accounting, budget-as-spend claim, missing-cost-as-zero assumption or rolling deadline is valid. Keep the proven supervisor's one permanent reservation, no retry/resume, complete lock/descendant cleanup, disconnect-safe supervision and partial export behavior. The job is at most **75 minutes including cleanup/export**, ends at least **10 minutes before** the approved provider-stop deadline, reserves the final **3 minutes** for export/cleanup and **4 additional minutes** for complete CPU verification; CPU preparation and verification each have a **4-minute timeout**. An earlier approved shutdown takes precedence. Projection counts all accrued/ongoing rates through the provider deadline.

Return only the allowlisted public export plus its independent transfer digest/manifest; never recursively copy runs, ops, caches, private grading data or historical returns. The controller independently verifies original approval, stage pin, checksums, allowlists, deadlines, cleanup/status, full scientific completeness and numerical gates before declaring a complete result. Preserve partial/failed evidence without inventing receipts. A finished tmux job, freed GPU or cleanup script neither stops provider billing nor proves provider stop. The named lifecycle owner must explicitly stop/release or separately approve hibernation and record actual host/storage/IP/billing disposition. Nothing here authorizes that action now.

## Comparability and complete reporting

Report the four R cells, grand mean, both diagonals, both main effects, interaction and all four simple effects with nominal intervals/counts/reasons; strict primary direction/magnitude; independent planned/missing/invalid pair/cell/problem counts; original selection/attrition; exact marker/token/offset audit and provenance pins; diagnostic selection/status/raw drifts; operational completion, spend/accounting limits and shutdown status. Keep **historical scientific results**, **new diagnostic calibration**, and **new BA scientific results** separate. Synthetic unit tests demonstrate controlled hypothetical pure-letter, pure-position, equal/mixed/interaction/conflicting, missingness, unequal-pair and strict-bound behavior; they are not measured study outcomes.

Order mixing and the A-or-B answer cue are held constant. BA presents a **noncanonical B-before-A layout**, and historical AB versus new BA is **confounded with session**. Bridges constrain numerical hardware/runtime drift on selected contexts; they do not randomize sessions or establish other generalization, prompt equivalence, semantic invariance, or canonical-layout comparability. Main-effect and interaction decompositions are algebraic descriptions conditional on these contexts and comparability assumptions, not isolated causal position/letter effects.

The known cohort, original selection, same-family construction/evaluation, B-source style, different full/matched history semantics and wrapper/salience/recency differences remain. Exact length and four-marker control do not remove those limitations. Token preferences are not generated choices or human ownership behavior. Neither H_BA's sign, a component estimate, a passing bridge nor practical equivalence of the diagonal licenses an independent-replication, exclusive mechanism, causal author-bias or universal IKEA-effect claim. No outcome automatically authorizes a new panel, control, arm, analysis or next stage.
