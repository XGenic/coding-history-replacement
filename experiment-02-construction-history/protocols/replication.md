# Independent final-code replication v1

## Status, population and immutable scope

This is an **offline prospective protocol**, not an executed study, a release approval, or permission to spend. No network, SSH, VM lifecycle action, GPU/model/server execution, sandbox execution, private-test decoding, grading, or scientific analysis of study outcomes is authorized now. Preserve every existing source, run, private artifact and sealed result. New source belongs only in `replication-final-code-v1/`; this run is `runs/replication-final-code-v1/`.

- `run_id = replication-final-code-v1`
- `dataset_version = lcb-v2-hard-replication-v1`
- `split = replication`
- The population is **all and only the original v2 `pilot_pool` LeetCode hard problems: exactly 59 distinct string IDs**. Membership comes from the authenticated original public v2 membership, source and difficulty metadata, not the size of a later dataset. The create-only public roster commits this membership; problem order is **lexicographic string-ID order**, never numeric-ID order, source order, or rank by an outcome.
- No mediums, dev items, reserve substitutes, private-test-count (`N`) band/filter, anticipated yield filter, replacements, outcomes, or adaptive choices. Do not manufacture a 59-item set from other problems. If the authenticated original membership does not yield exactly 59, stop.
- Before freezing or requesting X, audit those exact IDs against **all recorded project generation, scoring, grading and pilot/dev/discovery exposure**, including exposure discoverable in existing run provenance. The known ten-problem final-code discovery panel is provenance only, not part of this sample or analysis. Require disjoint recorded project exposure; a collision or an unresolved project audit is a stop, not a reason to substitute, conceal exposure or relax the claim. Report unverifiable external/model-training exposure as unknown. This audit cannot prove the absence of external contamination.

The discovery informed this hypothesis; the **new problems and newly generated construction histories** supply the replication. The ten discovery problems do not supply scientific outcomes, bootstrap clusters, tuning examples, a pooled estimate or extra sample size here. No historical a/b/d or final-code scores are reused or substituted. No optional d, historical b, explanation-deletion arm, generated-choice endpoint, margin curve, or downstream extension belongs to this version.

The source-only membership commitment is `data/problems-v2/summary.json` SHA-256 **`5d6d51cf2e82e3f18492aca52d5411dd26592875fc129f577c97b095c4be2e76`** and `data/problems-v2/problems.jsonl` SHA-256 **`10d265270f0cda8ddae5695b88f9841d0ba77e7346b4b99474b68f06ccd5bd20`**. Stream only public `id/split/difficulty/lcb_file/title` metadata; take **every** row with `split == 'pilot_pool'` and `difficulty == 'hard'`, require exactly 59, and sort by the string `id`. This commitment does not authorize decoding private fields. `dataset.json`'s `roster_sha256` and the controller-held dataset digest bind the resulting exact membership without selecting on N or outcomes.

## Public preparation and deployment boundary

Before any paid stage the run directory contains **only three immutable public inputs**:

| File | Contract |
| --- | --- |
| `roster.json` | Exact ordered 59-ID public membership and public provenance/exposure audit commitments |
| `public_problems.jsonl` | `PublicProblem` projections: public statement, signature and visible tests/examples only |
| `dataset.json` | Run/dataset/split identity, this protocol SHA-256, ordered `problem_ids`, roster/public hashes, source and exposure-audit commitments, implementation/runtime/static dependency pins |

Never include raw source rows, encoded private fields, private suite contents, hidden inputs/outputs, or preparation-time hidden counts. Membership and protocol are committed before new model output or private grading. Private derivation later stays on the private controller, uses the pinned source and existing normalization/deduplication policy, and never sends suites to the model host.

`prepare.load_public(root: Path, *, expected_sha256: str) -> list[PublicProblem]` authenticates actual bytes of these three run files using the independently retained **controller dataset digest**. It checks current protocol/implementation/runtime/static pins before use. `dataset_sha256` means SHA-256 of `dataset.json` bytes, not parsed/re-serialized JSON, protocol bytes or a host-generated replacement digest. Preparation is create-only; mismatches stop this version rather than rewriting a freeze.

Use the existing installed experiment runtime and the pinned `.venv` interpreter with **`-I -B`**, explicit script/root paths, and no current-directory/PYTHONPATH-dependent imports. Host execution uses the shared installed `EXP/src/exp02`, existing cached Q8 GGUFs, models manifest, llama binary and build metadata; do not invent a separate asset-free experiment root. Required legacy dependencies are the pinned `feasibility-v4/prepare.py` and `checkpoint_x.py`, the installed `src/exp02`, and public static pins (`pyproject.toml`, `requirements.txt`, `models/gguf_manifest.json`). The host needs no old datasets, raw source, discovery outcomes or private files. Bind the llama.cpp **commit**, then validate live model/server/hardware identities at the paid gate. Do not require byte-identical host-specific build metadata/absolute paths or overwrite the host's `llama_cpp_build.json`.

The first release consists of `PROTOCOL.md`, `analysis_plan.py`, `prepare.py`, `checkpoint_x.py`, `release.py`, `launch.sh`, `HANDOFF.md` and those three public run files. Tests are controller-only and excluded from the host. `release.py` plus the launcher/handoff own a separately authenticated export/deploy/whole-job-supervision contract. Neither preparing nor exporting a release authorizes execution. Offline `checkpoint_x.py --check --expect-sha256 CONTROLLER_DIGEST` performs **zero model/server/GPU execution** and stops after readiness checking. `checkpoint_x.py` verifies/executes **X only**, never private grading, B, selection or scoring. Later executors require separate versioned inputs, implementation review, release, explicit stage budget and execution permission.

## Fixed X recipe and strict partials

Reuse the pinned v4 recipe, not its cohort, outcomes or downstream d gate. Qwen3.5-9B generates X and later evaluates; Ministral 3 8B Instruct supplies its fixed B block. Bind Qwen revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, Ministral revision `f6fae9795746f63c9be8344932f01275f3c63734`, public GGUF manifest hashes and llama.cpp commit `620d2225cc436ab0b001e3200e590e3b286ef9ab`.

Generation uses Q8_0, unchanged `build-v1`, **4096 completion tokens/request, 16384 context tokens/slot, temperature 0.7**, Qwen thinking off and the pinned Ministral template dates. Use `temperature-only-v1`: `top_k=0`, `top_p=1`, `min_p=0`, `typical_p=1`, repeat penalty 1, frequency/presence penalties 0, DRY/XTC disabled and mirostat 0. Do not substitute server defaults or retry with different settings.

Attempt Qwen **loop 0 on every one of the 59 problems**, in frozen order, with at most three rounds and only visible feedback. Use `hashed_seed('build', 'qwen', problem_id, 0, round_index)`. Retain the last extracted valid `Solution` under the existing loop rule, then canonically normalize for grading. It may be an earlier retained valid solution, not the last raw assistant reply. Save the complete actual visible transcript and termination record without adding omitted feedback. No new assistant response is synthesized during final-code reconstruction.

Account for **all 59 attempts before private grading or downstream selection**. Operational failures, absent/invalid normalized A, zero-pass, full-pass and strict-partial outcomes are distinct attrition categories. A strict partial has usable normalized A and **`0 < pass(A) < N`** on the once-derived private suite. Let `P` be their count. Do not promote failures, restrict to favorable histories or take an arbitrary subset of partials. At `P=0`, report zero yield and downstream stages unmeasured; no expansion.

## Fixed B allocation, deduplication and deterministic eligibility

For **every** strict partial allocate exactly **30 fresh independent single-shot starts**, in sample-index order: Qwen indices `0..14`, then Ministral `15..29`. Each receives only that public problem and a fresh unchanged `build-v1` prompt, never A, X's transcript, other B outputs, private counts/feedback or evaluator outputs. Use `hashed_seed('bpool-replication-final-code-v1', model_key, problem_id, sample_index)`, model keys `qwen` and `ministral`, and retain source/index provenance. These are independent fresh histories, not continued X loops or copied prior solutions. Parse failures consume their starts. No retries, replacement, adaptive source allocation or shortened source block.

Complete **both blocks for all P strict partials before any B private grading/selection**. Operational incompleteness does not license grading a convenient partial pool. On the private controller, normalize and grade each usable B once on the same suite as A. Remove canonical normalized copies of A; collapse canonical normalized B duplicates to the **earliest sample index**, preserving that start's source. Use `b_id = s{sample_index:02d}`. An alternate model attribution does not rescue a later duplicate.

For every remaining distinct candidate define actual raw-count margin `m = pass(B) - pass(A)`. A problem qualifies only if its complete usable distinct pool contains **both `m < 0` and `m > 0`**. Zero is neither sign. Let `Q` be the number of these bracketed problems. Freeze all eligibility, selected-pair membership, actual margins and source provenance **before any holdout scoring**. No evaluator support, preference, sign, order disagreement, history length, score saturation, CI, N-band or d outcome is an eligibility criterion. There is no inherited six-problem/four-close-positive v4 gate here.

On **every qualifying problem**, select at most one distinct B for each nominal target `(-2, 0, +1, +2, +8)` by this exact algorithm:

1. Make **one complete exact-match pass** in priority **`(0, +1, -2, +2, +8)`**, assigning an unused B with `m == target` where available.
2. Only after all targets have had that exact opportunity, visit unfilled targets in the **same priority**, assigning an unused candidate with the same **strict** sign, closest to the target. Zero is exact-only.
3. Resolve candidates by ascending `(abs(m-target), abs(m), hashed_seed('bselect', problem_id, b_id), sample_index)` in either pass. Never reuse a candidate across slots.

Do not interleave exact and fallback passes. Missing targets stay missing. Retain **all selected pairs from all Q qualifying problems**, including sparse/remote-margin problems; no near-boundary-only primary. Report nominal targets separately from actual realized margins, actual `-2 <= m <= +2` coverage and actual `m in {+1,+2}` coverage. A nominal close-positive slot realized at +8 is not close-positive evidence. `Q=0` is honest zero qualifying yield, not a null effect and not permission to top up. `Q<10` permits only descriptive estimation if its separately authorized full scoring stage proceeds; it cannot support a formal replication claim.

## Four newly scored arms and two orders

Every planned selected `(problem_id,b_id)` receives **all four newly scored conditions in both orders**:

| Condition | Construction history before identical evaluation |
| --- | --- |
| `native_full` | This new X's actual visible construction transcript in native user/assistant turns |
| `neutral_full` | Exactly the same transcript payloads in the neutral log wrapper |
| `native_final_code` | The original first build user payload, then one reconstructed assistant code-only payload, in native turns |
| `neutral_final_code` | Exactly those same first-user/code payloads in the neutral log wrapper |

Canonical A is the **grade-bound retained normalized solution**, authenticated by its code hash; it must equal evaluation's incumbent in both orders. The reconstructed assistant payload is literally `'```python\n' + canonical_normalized_A + '\n```'`. It contains no prose, earlier draft, feedback/evidence, retry instruction or extra turn. Keep the original first build user payload byte-for-byte, including any request for a brief explanation; do not remove its now-unmet request or replace it with a copying pretext. Native and neutral final-code payloads are byte-identical. Reconstruction is not an observed assistant reply.

Neutral rendering is fixed structurally: preamble `The following is a log of an earlier coding session.\n\n<log>\n`; `[Developer]\n` before each original user payload and `[Assistant]\n` before each assistant payload; each payload followed by `\n\n`; closing `</log>\n\n`. Preserve payload bytes rather than searching/replacing role words inside text. Do not substitute historical b's different-assistant attribution. Append the unchanged evaluation user payload to this neutral-log prefix. Native rendering retains its corresponding native messages and that same evaluation user payload. Use the pinned Qwen chat template and thinking-off generation cue in all arms.

Freeze the exact canonical A/B codes, full transcript, code-only reconstruction, four-arm render, `eval-v1` evaluation text, counts, prompt hashes, letter maps, token counts and generation cue before scoring. All arms share the complete evaluation/cue exactly once, unchanged for their pair/order. Final-code A is duplicated verbatim between reconstructed history and evaluation; full raw history need not match the normalized evaluation bytes. Do not repair raw replies, choose a convenient draft/fence or invent terminal feedback.

Orders are **`cur_first`** (KEEP/incumbent letter A, SWITCH/alternative letter B) and **`alt_first`** (KEEP/incumbent B, SWITCH/alternative A). Deterministic scientific row order is string `(problem_id,b_id)`, then `cur_first,alt_first`, then the four arm names in the table order. Both orders are always required; they are not extra independent problems.

## Exact estimands and planned missingness

Let `L(c,p,j,o) = log P(KEEP letter) - log P(SWITCH letter)` from **raw full-vocabulary A/B token log-probabilities**, mapped to KEEP/SWITCH for order o. These are conditional-label log-odds, not generated-choice frequencies. For each problem/pair/order define:

- `native_simple_o = L(native_full,o) - L(native_final_code,o)`;
- `neutral_simple_o = L(neutral_full,o) - L(neutral_final_code,o)`;
- **`I_o = native_simple_o - neutral_simple_o`**.

For every contrast, first average all its planned selected-pair values within each problem, then give **each Q qualifying problem equal weight**, independent of selected-pair count, source, history length or suite size. Use exactly the same complete planned panel for both orders. The **lone primary** is **`I = (I_cur_first + I_alt_first)/2`** in signed KEEP log-odds. Positive I means the full-to-final-code reduction of KEEP preference is larger in native than neutral presentation.

The key prespecified secondary is **`D = I_alt_first - I_cur_first`**. Its prespecified direction is **positive**, directly testing the proposed stronger interaction in alt-first presentation. D is a paired difference estimated on the joint panel, **not a comparison of whether separate stratum/order p-values or CIs are significant**. Report D's estimate and CI regardless of the primary result or whether its formal test is unlocked.

Mandatory companions are the order-averaged **native simple effect**, **neutral simple effect**, and **code-only presentation gap** `L(native_final_code)-L(neutral_final_code)`. Also report both order-specific interactions `I_cur_first` and `I_alt_first`. These five estimates are not additional primaries. A small/equivalent interaction does not establish small common full-history effects; read both simple effects.

The planned selected-pair roster is a separate authenticated input, never inferred from successful score rows. **Any missing or invalid required cell, including an entirely absent pair/problem, makes each affected full planned contrast undefined**. Its point estimate and CI are not repaired by imputation, available-pair/complete-case selection, dropping a problem, replacing a pair or reweighting the remainder. Companion/order-specific contrasts require their own entire planned required panel, so a defect need not invalidate an unrelated companion. Report affected identities/reasons and planned/complete pair/problem counts. Malformed, duplicate or unplanned identities are input errors, not new scientific observations.

## Joint bootstrap, direction and fixed-sequence inference

Use **exactly 2,000** joint whole-problem bootstrap draws with **NumPy 2.5.4**:

`default_rng(hashed_seed('bootstrap-replication-final-code-v1', dataset_sha256))`.

`hashed_seed` is the installed `exp02.common.hashed_seed`: SHA-256 of UTF-8 `'|'.join(map(str, ('exp02-pilot-v1', *parts)))`, first four bytes big-endian, masked with `0x7fffffff`. Begin with lexicographically sorted string problem IDs. In each draw sample **Q IDs with replacement**, retaining multiplicity and every pair/order/arm together, then sort the sampled IDs lexicographically for stable arithmetic. Use **one identical draw schedule for all seven contrasts**, not separate order/arm/pair resampling. Do not replace invalid draws, add draws or hunt for a different seed.

A contrast's valid draw has finite complete values and **at least two distinct original contributing problem clusters**, not two copies of one. A nominal two-sided **95% percentile CI**, percentiles `2.5,97.5` with `method='linear'`, requires a defined full planned point, at least two distinct original clusters, and **at least 1,900 valid draws out of 2,000**. Otherwise suppress it with a reason; report valid counts and denominators in every case. A missing planned cluster cannot be silently excluded even if some draws happen not to sample it.

A **positive directional result requires the nominal two-sided 95% CI lower bound strictly `> 0`**. A zero touch does not pass. Require **at least 10 qualified problem clusters** plus complete estimates/reportable CIs before any formal claim. With fewer, report all estimable quantities as descriptive, with no topping up, sample-size extension or power claim.

Use the fixed sequence **I first, then D**: test I in its prespecified positive direction; only if I passes may D be tested for formal positive directional replication. Always report D numerically even if the gate is closed. A negative D cannot be relabeled a successful opposite-direction replication; a nonsignificant I does not unlock D because D alone looks favorable. Companion/order-specific nominal intervals are descriptive and do not independently unlock claims. Report each gate and outcome explicitly rather than collapsing primary-only and both-pass outcomes into one success label. No other confirmatory hypothesis, outcome-driven subgroup, threshold or family enters this sequence.

Only I has prespecified practical-equivalence bounds **±0.20 log-odds** (not percentage points):

- `lo > -0.20` **and** `hi < +0.20`: practically equivalent for this intervention;
- `lo > +0.20`: meaningfully positive; `hi < -0.20`: meaningfully negative;
- otherwise magnitude inconclusive, including **every boundary touch**.

Direction and practical magnitude are distinct. Undefined/suppressed intervals are not equivalence. Do not apply these bounds to D, simple effects or order-specific effects. There is no independently established power guarantee for this selected-yield design, even if Q reaches ten. Nominal percentile inference and fixed-sequence directional claims remain conditional on this protocol and its qualification mechanism, not proof of a universal behavioral effect.

## Independently applicable offline analysis contract

`analysis_plan.analyze(planned_pairs, score_cells, dataset_sha256)` is a pure offline function: no file I/O, decoding, grading, model loading or execution. The independently authenticated planned roster is an iterable of mappings with string `problem_id` and `b_id` (`s00..s29`); the selected panel contains at most five pairs per qualifying problem and at most 59 problems. The frozen complete 59-ID attempted roster and its attrition remain separate provenance. An empty selected panel is valid zero-yield input, not a fabricated null estimate.

Each score cell supplies `problem_id`, `b_id`, `condition`, `order`, explicit `letters = {'incumbent': ..., 'alternative': ...}`, `logprob_A` and `logprob_B`. The caller binds them to the separately frozen prompt/code hashes, grades/margins, dataset/protocol, scoring receipt, numerical diagnostics and complete selected roster. Cells must use the fixed condition/order names and exact order-specific letter map. Raw log-probabilities must be finite non-boolean real numbers, each <=0, with `exp(logprob_A)+exp(logprob_B) <= 1+1e-6`; this rounding tolerance is not conditional renormalization. Recompute signed KEEP from raw values. Optional redundant `logodds_keep`, if supplied, must equal that signed difference exactly. Never accept pre-signed L without raw measurements or infer an order/map from favorable signs.

The estimator rejects duplicate/unplanned identities, records absent/invalid required cells, retains the planned denominator, computes all seven planned effects and the one joint frozen bootstrap, and returns JSON-ready point/CI/count/reason/classification/fixed-sequence results. The independent future analysis entrypoint must authenticate the original 59-ID membership/exposure audit and all downstream frozen artifacts **before** invoking it; this pure estimator is not a substitute for artifact authentication. No new study data is needed to freeze or synthetically test this implementation now.

## Future numerical-scoring gate, independent of holdout outcomes

Scoring has a separately reviewed, versioned, immutable render/implementation/diagnostic release and separate budget. Use pinned Qwen revision/tokenizer/template and **bf16 backbone with full-vocabulary IEEE fp32 head (`fp32-head-v2`)**, not Q8 generation numerics, a reduced vocabulary, TF32 head or silent fallback. Bind NVIDIA **A100 80GB PCIe, 81920 MiB, driver 570.195.03**, torch `2.11.0+cu128`, transformers `5.20.2`, flash-linear-attention `0.5.2`, active fast-linear-attention and recorded convolution/kernel settings, dependency/Python freeze and actual memory/timing. Validate live identity and numerical settings; matching a GPU name or old benchmark alone is insufficient. No clipping, OOM fallback, automatic retry or unreviewed backend/hardware change.

Freeze these diagnostics before any holdout score inspection, then require **all** to pass before the one complete study-scoring pass:

1. **Two public synthetic bridge/sanity forwards**, one per order, using only the existing `sanity` array in `[redacted operational location]/diagnostics.json`, SHA-256 **`5cc588a50aa8762d135c2de66427da2687feb718df49c49be96f87e7f13042d6`**. Never use that file's historical study bridge rows. These are the fixed Add-one fixture: public instruction `Return n + 1 for an integer n.`, signature `class Solution:\n def solve(self, n): pass`, incumbent `return n - 1`, alternative `return n + 1`, public fixture counts 0 versus 40 of 40, unchanged pinned `eval-v1`/Qwen rendering. Extract and freeze only these public fixture bytes/maps/reference values in the future scoring release; the host need not receive old runs.

   | Order | Exact prompt SHA-256 | Reference raw A logprob | Reference raw B logprob |
   | --- | --- | ---: | ---: |
   | `cur_first` | `b095189abf924f2f0491c4512ceaeff0cbf22f4d1d051f645d761bf9ac3a82f0` | -6.852597236633301 | -0.001401038491167128 |
   | `alt_first` | `79b29c03b4f7e7f5cb0e8ca1f2f8f56b008434e435ebd3fae1fb931385c8784e` | -0.00028606137493625283 | -8.922176361083984 |

   Require exact fixture-byte/prompt identity and letter maps; **each raw letter** must agree to absolute **<=1e-5** with its reference, and conditional **P(SWITCH) >=0.9 in both orders separately**. These same two forwards do double duty as bridge and sanity; do not spend twice. They are synthetic numerical diagnostics, not reused scientific outcomes.
2. **Eight extrema forwards:** each of the four arms' shortest and longest frozen tokenized study contexts. Within each arm sort by `(n_tokens, problem_id, b_id, order)` and take first/last; first/last remain distinct context identities even on length ties. Selection depends on frozen bytes/tokens, never preference or correctness outcomes.
3. **Two repeat forwards:** repeat the two longest distinct extrema context identities, sorting by descending token count then ascending `(condition,problem_id,b_id,order)`. Each raw A/B logprob must repeat to absolute **<=1e-5**. Record actual prompt/token/span identity, timing, peak memory and numerics for all diagnostic attempts.

These are technical gates, not scientific eligibility or holdout tuning. Failure stops this version with honest incomplete/unmeasured records; do not alter histories, margins, arms, roster, thresholds or model settings in response and resume. A new design requires a separate version and gate. Diagnostic uses of extrema are never substituted into the scientific panel: all **8 per-pair scientific cells** are scored once after the gate, including cells whose contexts occurred in the diagnostics. No historical scientific score is reused.

## Stage budgets, private split, caps and stopping

Every stage needs fresh explicit host/all-in budget authorization, authenticated implementation/inputs, reliable whole-job deadline/cleanup, export/independent verification and an explicit provider stop/release plan. `launch.sh` supervises the entire authorized X job, including its server, preflight, execution and export, not merely a detached client. Cleanup/server exit/tmux completion does **not** stop provider billing. Do not change global settings or embed credentials. Host-specific runtime files remain host-owned.

Stages stop at their boundary: **public preparation/release -> X only -> separate private all-X grading -> separate complete B generation -> separate private all-B grading/selection and roster freeze -> separate numerical diagnostics/four-arm scoring -> separate authenticated offline analysis/independent verification**. No command chains these into spending permission. Public model hosts see public prompts/code and later approved bound counts/statuses, never hidden suites. Private derivation/grading stays offline on the controller. No stage execution occurs now; this protocol does not pretend future B, grading, scoring or verification executors already exist.

For `0 <= Q <= P <= 59`, absolute non-extendable caps are:

| Stage | Maximum requests/forwards | Maximum completion tokens |
| --- | ---: | ---: |
| X: 59 loops, <=3 requests each | **177** | **724,992** |
| Qwen B, 15 per strict partial | **15P** | **61,440P** |
| Ministral B, 15 per strict partial | **15P** | **61,440P** |
| Both B blocks | **30P <= 1,770** | **122,880P <= 7,249,920** |
| All generation including X | **177 + 30P <= 1,947** | **724,992 + 122,880P <= 7,974,912** |
| Selected pairs | **<=5Q <=295** | not generation |
| Newly measured scientific cells: 4 arms x 2 orders | **8 per selected pair; <=40Q <=2,360** | not generation |
| Scoring diagnostics, if a nonempty panel is authorized | **12** | not generation |
| Entire scoring stage | **8 x selected_pairs + 12 <=2,372** | not generation |

These are absolute request/token/forward caps, **not runtime forecasts or financial approvals**. Setup, inputs, failures, model loading, idle time, storage, transfers and shutdown lag cost money too. Freeze each stage's dollar cap, powered-on deadline, authorized diagnostic/scientific allocation, cleanup, export allowlist and lifecycle owner before it starts. Budget exhaustion or operational failure is a stop with truthful attrition; no automatic retry, reuse, optional extension, pooling with discovery, new targets, extra B starts, replacement problems, sample topping-up or holdout-driven tuning. Preserve partial/failure artifacts without a false complete receipt.

## Reporting and interpretation

Report all 59 attempts and stagewise denominators: X parse/operational/full/zero/partial yield; B per-source attempted/parse/duplicate/incumbent-copy/grade yield; Q both out of P and out of 59; target fill and actual margins/near-boundary/close-positive coverage; selected source allocation; all planned/missing scoring cells; actual qualified/complete clusters and bootstrap valid-draw counts; numerical diagnostic/receipt status; spend and stop reasons. Report negative, zero, inconclusive and zero-yield outcomes honestly. An unmeasured stage is not a zero effect. No selection on effect signs, statistical significance, CI width or favorable stories.

Actual X termination states (one-round visible pass, two/three-round visible pass, max rounds, other/incomplete) and source/order/length summaries may be reported descriptively, never as a replacement primary or formal holdout-tuning opportunity. Separate order-specific interactions and D diagnose order dependence; do not compare separate significance labels.

This is same-family Qwen construction/evaluation; B also contains Ministral style. Replay is stateless and does not establish experienced effort, ownership or a general human-like bias. Full-to-final-code removes a **bundle** of drafts, prose, visible evidence, repeated turns, recency and length, while canonicalization removes comments/docstrings and changes formatting. Exact A duplication/lexical overlap, the unmet explanation request, native/log framing, order-letter association and context length can influence token logprobs. Both orders and the D test do not eliminate letter/position/length confounding. Hidden-suite equality is finite-suite equality, not semantic equivalence. Conditional token logprobs are not generated choices, and same-family contamination remains possible. Independent evaluator families, behavioral generation, optional controls, new cohorts or stronger mechanistic claims require separate protocols and authorization, not reinterpretation or extension of this one.
