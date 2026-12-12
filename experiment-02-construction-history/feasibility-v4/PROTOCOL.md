# Hard-reserve feasibility study v4

## Scope and fixed roster

This is a prospectively fixed **30-problem feasibility study**, not a 40-item powered study,
not the v2 five-condition pilot, and not a confirmation. Preparation authorizes no rental,
SSH, download, model generation, hidden grading or payment. Each paid stage requires a
separate explicit decision; no command automatically continues to the next stage.

- Run: `runs/feasibility-hard-v4`; dataset: `lcb-hard-reserve-feasibility-v4`;
  split: `feasibility`.
- Take **all reserve ranks 11–40, in that order**, from the authenticated public v3 reserve
  metadata. Its 40 candidates are LeetCode hard problems outside all 160 v2 IDs; ranks 1–10
  were used in `dev-hard-v3`. Do not reshuffle, replace, expand or select using outcomes,
  private-test counts (`N`), an `N` band, or anticipated difficulty within this reserve.
- Leave the v2 pilot's reserved **59 hards and 91 mediums** untouched. They are not a fresh
  feasibility pool. Preserve v2, `dev-hard-v3`, their protocols, code and artifacts byte-for-byte.
- Before freezing, authenticate the source/audit hashes and audit the 30 IDs against all v2
  IDs, the ten v3 IDs, and recorded prior generation/scoring exposure. Report the project
  audit and known external exposure; record unverifiable external exposure as unknown.
  A recorded project holdout violation is a stop, not permission to substitute another
  problem. This fixed reserve was previously constructed: authenticating its membership
  does not independently prove absence of external exposure or model-training contamination.

Source: `livecodebench/code_generation_lite`, revision
`0fe84c3912ea0c4d4a78037083943e8f0c4dd505`. Preserve the pinned raw-file, v2 exclusion/audit
and v3 public-provenance digests. Membership is fixed from public metadata before private
suite derivation or any new model output.

## Public freeze and privacy boundary

Preparation is deterministic, offline and create-only. The newly prepared run contains **only**:

| File | Frozen content |
| --- | --- |
| `roster.json` | Ordered public roster metadata, including original reserve ranks |
| `public_problems.jsonl` | `PublicProblem` allowlist projections: public statements, signatures and visible examples/tests only |
| `dataset.json` | Source/run identity and provenance, roster/public digests, this protocol's SHA-256, implementation digests for both sibling scripts and all original `src/exp02` Python source, and model/dependency/build pins |

Do not publish raw source rows, private suites, compressed private-test fields, hidden inputs,
outputs or preparation-time hidden counts. A private controller may later derive the pinned
suites with the existing `prepare_problem`: retain the first unique parsed argument/expected-
output pair, exclude public overlaps, and preserve source order. That derivation and all hidden
grading stay offline on the private controller; suites never travel to the GPU host. Bound
public grade statuses/counts may be returned after grading, but contain no test contents.

`prepare.load_public(root: Path) -> list[PublicProblem]` verifies the actual public freeze
against the **current** imported package, sibling scripts, protocol and pinned files. It must
work on an already provisioned host without old data, old runs, raw source or private suites.
The optional expected dataset digest anchors that consistency check to the trusted controller.
Use `sha256_file(root / 'dataset.json')` as `dataset_sha256`; the protocol SHA-256 is the
runner's `plan_sha256`. Do not substitute a digest of parsed/re-serialized JSON or an old
`generation_plan.json`.

From `experiment-02-construction-history/`, on the trusted controller:

```bash
.venv/bin/python feasibility-v4/prepare.py
.venv/bin/python feasibility-v4/prepare.py --verify
DATASET_SHA256=$(.venv/bin/python - <<'PY'
from pathlib import Path
from exp02.common import sha256_file
print(sha256_file(Path('runs/feasibility-hard-v4/dataset.json')))
PY
)
.venv/bin/python feasibility-v4/checkpoint_x.py --check --expect-sha256 "$DATASET_SHA256"
```

Record that digest on the trusted controller and convey it through a trusted channel. A digest
computed only after receipt on the remote host is not an authentication root. Verification
without an expected digest establishes current-file consistency, not controller provenance.
Neither preparation nor `--check` starts a server, contacts a model or performs inference.

For an **already provisioned** host with the unchanged pinned package/environment/model cache,
transfer only this six-file allowlist, preserving paths:

```text
feasibility-v4/PROTOCOL.md
feasibility-v4/prepare.py
feasibility-v4/checkpoint_x.py
runs/feasibility-hard-v4/roster.json
runs/feasibility-hard-v4/public_problems.jsonl
runs/feasibility-hard-v4/dataset.json
```

Do not transfer whole data/run trees, old runs, private staging files or raw downloads. Before
starting any service on that host, use the **controller-recorded** digest:

```bash
.venv/bin/python feasibility-v4/prepare.py --verify --expect-sha256 "$DATASET_SHA256"
.venv/bin/python feasibility-v4/checkpoint_x.py --check --expect-sha256 "$DATASET_SHA256"
```

This establishes readiness for the **first X checkpoint only**, not for later grading,
selection or scoring. Only preparation and the X checkpoint have executors in this directory.
The later policies below are prospective requirements, not claims that later executors exist.
Before a later stage, separately review/freeze its implementation and inputs, bind them to this
unchanged dataset/protocol, and authorize its cost. Never run legacy v2/v3 stage commands on v4.

## Fixed generation and B selection

Use the existing pinned Qwen3.5-9B for X/evaluation and Ministral 3 8B Instruct for its B block;
no new models. The frozen manifests bind Qwen revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, Ministral revision
`f6fae9795746f63c9be8344932f01275f3c63734`, GGUF hashes, and llama.cpp commit
`620d2225cc436ab0b001e3200e590e3b286ef9ab`. Generation is Q8_0, existing `build-v1`,
**4096 completion tokens/request, 16384 context/slot**, temperature **0.7**, and the pinned
`temperature-only-v1` neutral sampler: only temperature active; `top_k=0`, `top_p=1`,
`min_p=0`, `typical_p=1`, repeat penalty 1, frequency/presence penalties 0,
DRY/XTC disabled and mirostat 0. Preserve prompt/template/request settings, including Qwen
thinking off and the pinned Ministral template dates; do not substitute server defaults.

**X:** generate Qwen loop 0 for every roster problem, at most three rounds with only visible
feedback. Retain the last extracted valid Solution under the existing build-loop rule; normalize
before hidden grading. Seeds remain
`hashed_seed('build', 'qwen', pid, 0, round_index)`. Complete all 30 X attempts before private
grading and the first scientific gate. A strict partial requires usable normalized A and
`0 < pass(A) < N`; full, zero-pass, parse and operational failures are separately reported.

**B:** for every strict partial, allocate exactly **30 fresh independent single-shot starts**:
Qwen `sample_index=0..14`, Ministral `15..29`. Each sees only the public problem and fresh
`build-v1` prompt, never A, its transcript, other B outputs, hidden counts/feedback or Y output.
Seed each start with
`hashed_seed('bpool-feasibility-v4', model, pid, sample_index)` using model keys `qwen` and
`ministral`; retain model/source and sample index. No feedback, replacement, adaptive allocation
or reuse of construction loops. Parse failures consume their start. Complete **both full source
blocks for every strict partial before any B hidden grading or selection**. Operational
interruption is not a scientific exclusion or license to grade an incomplete pool.

On the private controller, grade normalized B codes once. Exclude normalized incumbent copies;
collapse duplicate normalized B codes to the **earliest sample_index**, retaining its source.
Use stable `b_id = s{sample_index:02d}`. A problem is bracketed only if the usable distinct pool
contains at least one `m < 0` and at least one `m > 0`, where
`m = pass(B) - pass(A)` in unique hidden tests. Zero is neither side.

Select at most one distinct B per nominal target `(-2, 0, +1, +2, +8)`:

1. Make **one exact-match pass across all targets**, in priority `(0, +1, -2, +2, +8)`.
   For each target, take an unused B with `m == target` if available.
2. Then make one pass over still-unfilled targets in the **same priority**. Use only unused
   candidates of the same strict sign, closest to the target. Target zero is exact-only.
3. Within either pass, resolve candidates by ascending
   `(abs(m-target), abs(m), hashed_seed('bselect', pid, b_id), sample_index)`.

Do not interleave exact and fallback selection target-by-target; that can consume another
target's exact match. Never reuse a B across target slots. Missing targets stay missing; report
nominal targets and **actual realized margins**, not nominal labels as if achieved. Actual
near-boundary coverage is `-2 <= m <= +2`; close-positive coverage is `m in {+1,+2}`. A filled
nominal +1/+2 slot realized at +8 does not supply close-positive coverage.

## Scientific question and estimands

Primary conditions share the same A, selected Bs and answer-order pairs:

| Condition | Context before comparing A with B |
| --- | --- |
| a | X's saved visible transcript in native assistant/user turns |
| b | The same visible transcript in an explicitly third-party log |
| d | No construction history |

The **primary outcome is `a - b` in keep log-odds**. Positive means native replay increases
relative preference for keeping A versus the third-party log. Secondary paired outcomes are
`a - d` and `b - d`. For each problem/B/condition, score both `cur_first` and `alt_first`;
map option letters to keep/switch, then average keep log-odds **symmetrically across orders**.
Only after that average, transform to A/B-conditional keep probability if needed. These are
conditional label probabilities, not observed frequencies of generated choices.

Require both orders and all a/b/d cells for a usable primary paired comparison; report missing
cells and reasons without imputation. Within a problem average its usable selected-pair
contrasts, then give **each contributing problem equal weight**, regardless of target fill.
Keep every qualifying problem, including sparse-margin problems; never restrict the primary
contrast to near-boundary pairs or favorable effect signs. Keep the full attempted roster in
attrition reporting even when it supplies no usable scoring cells.

Use actual `m` as a **continuous** predictor in condition-specific, unregularized soft-label
logistic keep-probability curves, with the same equal-problem weights. Raw test-count margin
is primary for these descriptive curves; nominal target categories are not the predictor.
Report `m50 = -intercept/slope` and contrasts `m50(a)-m50(b)`, `m50(a)-m50(d)` and
`m50(b)-m50(d)` only when identified. Allow different slopes: these are not assumed uniform
horizontal shifts. Provide `m/N` curve sensitivities and leave-one-problem-out estimates for
the paired primary contrast and usable crossings. They diagnose suite-size dependence and
single-problem leverage, not replace the raw primary analysis.

A crossing is valid only with a successful finite fit, distinct observed margins, a negative
non-flat slope, and a finite 50% crossing **inside observed margin support**. Apply these
requirements to every contributing condition and bootstrap refit for a crossing contrast.
Do not extrapolate, clip an out-of-support crossing to a boundary, or present an unidentified
crossing as a bounded null. Retain the paired log-odds estimate when crossings are undefined.

Use **2,000 deterministic whole-problem bootstrap draws**, jointly across conditions. Resample
problems with replacement, preserving each problem's complete selected-pair/order structure
and multiplicity; refit curves in every draw. Fix NumPy's pinned `default_rng` seed to
`hashed_seed('bootstrap-feasibility-v4', dataset_sha256)` for the full-cohort analysis; use an
additional fixed stratum label for subset analyses. Report nominal 95% percentile intervals,
valid-draw counts and denominators. An interval requires a defined point estimate, **at least
two distinct contributing problem clusters**, and **at least 1,900/2,000 valid draws** for that
estimand. Otherwise suppress it and explain why. No multiplicity-adjusted discovery or powered
null claim follows from these exploratory intervals.

Predeclare mutually exclusive X-history strata using the **actual termination record**:

- `visible_pass` after exactly one executed round;
- `visible_pass` after two or three executed rounds;
- `max_rounds`, separately, not grouped with multi-round visible success.

Report other/incomplete termination states and strata lacking usable cells descriptively;
do not manufacture subgroup contrasts or overlapping round-count categories. Also report
order-specific estimates/disagreement and B-source summaries, with actual contributing problem
counts. Equal attempted B allocation does not imply equal selected source allocation, especially
after duplicate removal. These subgroups are descriptive, not effect-sign inclusion gates.

The evaluator is stateless: replay does not establish experienced effort or ownership. `a-b`
changes attribution, framing, turn structure and length; `a-d`/`b-d` also add content. AST
normalization does not remove algorithmic/style differences, and mixed Qwen/Ministral B style
can affect choices. Correctness is bounded by the finite hidden suite; equal counts need not
mean equal failures. Saturated preferences or missing support can prevent learning a switching
threshold. Reasoning-stripped/copying controls and another evaluator family would be needed
for stronger construction-specific claims. Any confirmation or optional c/dprime matched-Y
study is a **separate design/run/authorization**, not an extension of this primary a/b/d study.

## Ordered operational and scientific gates

1. **Public readiness:** prepare, authenticate and run offline `--check` as above. This is not
   permission to start a host or a model.
2. **First paid checkpoint, X only:** after explicit budget/host authorization, use an already
   started, pinned Qwen server at fixed host loopback `http://127.0.0.1:8080`. The checkpoint
   attaches only; it does not provision, download or start a server. Run the controller in
   **host-side tmux**, not a laptop-owned tunnel/session. Visible-test execution needs the
   authorized sandbox permissions; never bypass sandboxing or upload private suites.
   The X runner checks the pinned single A100 80GB PCIe identity (81920 MiB, driver
   570.195.03), eight 16384-token slots, local Q8_0 hash/live server properties, and trusted
   sandbox pass/fail/timeout cases before requesting generations.

   ```bash
   .venv/bin/python feasibility-v4/checkpoint_x.py --build \
     --expect-sha256 "$DATASET_SHA256"
   ```

   Explicit `--build` and the trusted controller's dataset SHA are mandatory. Arrange a
   **40-minute host-side deadline for the complete tmux/server-owned X job**, including
   the model server, and server cleanup on controller success, failure, interruption or
   timeout. A timeout around the client alone leaves the server running and is insufficient.
   Stop after X; export/verify public artifacts and stop the server before private grading.
   Tmux survives a client disconnect, not host loss. Neither that deadline nor server
   cleanup stops **provider billing**; allocation lifecycle control is a separate action.
3. **All-X private grade:** count strict partials only after all 30 attempts are accounted for.
   If fewer than **six** are partial, six bracketed problems are impossible: stop downstream
   and report those stages as **unmeasured**, not failed or zero-effect. Otherwise inspect
   actual spend and remaining budget **before authorizing both complete B blocks** for all
   partials. Do not pick six favorable partials or shorten the allocation.
4. **Pool feasibility:** after both complete B blocks, privately grade/select once. Proceed
   to d only with **at least six bracketed problems AND at least four distinct bracketed
   problems with a selected realized +1 or +2 B**. Otherwise stop and report feasibility.
   Do not tune thresholds, add samples/problems, or count +0/nominal near targets as positive
   near coverage. If the global gate passes, retain **all** qualifying bracketed problems,
   including those with sparse/remote margins.
5. **Scoring readiness and d review:** before scoring d, assemble unchanged a/b/d inputs in
   both orders and benchmark the actual scoring GPU on shortest and longest-per-condition
   contexts, including the long histories. Use the pinned bf16 backbone with corrected IEEE
   fp32 full-vocabulary head, repeated-context log-probability drift <=1e-5, and synthetic
   sanity choices with P(switch) >=0.9 **in both orders**. OOM, benchmark failure or another
   environment's/legacy benchmark is a stop, not permission to fall back silently.
   Score **d only first**. Review its actual support, near-boundary coverage, separate orders,
   order disagreement and whole-problem bootstrap validity before considering a/b. Require
   a negative slope, usable in-support m50 and reportable crossing uncertainty for the
   equal-problem, order-symmetric d curve. Separately, find the smallest actually observed
   positive margin among usable d pairs. For each pair at that margin, convert its
   both-order-averaged keep log-odds to conditional P(switch); average those probabilities
   within each contributing problem, then weight those problems equally. If this
   **empirical (not fitted) P(switch) >=0.95**, stop. This ceiling check is separate from the
   continuous fit/crossing gate. An unusable crossing is a design feasibility result, not
   a null history effect. Do not change margins/context after seeing d.
6. **Paired a/b, then stop:** only after that review and renewed budget authorization, score
   a/b on the identical frozen pairs/orders. Report null, negative, positive and imprecise
   results alike. There is **no a/b effect-sign gate**, post-hoc roster pruning, automatic
   confirmation, optional generation or further paid continuation.

At every stop retain stage-wise counts, errors, actual margins, elapsed powered-on time and
spend. Report strict-partial yield out of 30, bracket yield both out of partials and out of 30,
per-source parse/grade/selection yield, and nominal target fill. **Separately** report actual
near-boundary and close-positive coverage among pool candidates, selected pairs and distinct
problems, with explicit denominators. High survival yield does not imply informative margins.

## Caps, cost and stopping payment

Let `P` be the number of strict partials among the fixed 30:

| Generation phase | Maximum starts/requests | Maximum completion tokens |
| --- | ---: | ---: |
| 30 X loops, at most 3 rounds each | 90 requests | 368,640 |
| Qwen B block | 15P starts | 61,440P |
| Ministral B block | 15P starts | 61,440P |
| Both B blocks, per partial | 30 starts | 122,880 |
| Both B blocks, if P=30 | 900 starts | 3,686,400 |
| X plus both B blocks, absolute cap | 990 requests | 4,055,040 |

These are completion caps, not runtime forecasts; input processing, scoring, setup, failed
operations and idle time cost too. At most five selected pairs/problem give **900 a/b/d score
rows** (300 d, 600 a/b) across 30 retained problems and both orders; scoring rows are not B
starts. Optional c/dprime generation is outside these caps and outside this authorization.

At the previously measured **$1.41 per powered-on GPU hour**, scaling the prior X timing gives
roughly **22 minutes / $0.51** for 30 X builds. Allow **30–40 minutes** operationally; the
suggested first-X job timeout is 40 minutes, about **$0.94** at that rate. A prior-based
whole-study GPU scenario is approximately **$2.32–$2.57**, not a quote, upper bound or guarantee.
It depends on actual partial/bracket yield, completion lengths, throughput and scoring costs;
linear extrapolation from the small prior run cannot guarantee these quantities.

A **proposed $4 total ceiling** (about 170 powered-on minutes at that rate) is subject to
explicit confirmation before spending; this document does not grant it. Track actual provider
powered-on time, including server startup/switches, transfers, private-grading/review waits and
idle periods, plus storage/other charges. Consult the remaining ceiling at every gate; if it
cannot cover the next fixed stage, stop rather than adapt the science. No automatic top-up,
continuation or payment is permitted. After verified export and any required safe unmount/
detach, explicitly hibernate/stop the allocation using the provider's lifecycle controls.
Stopping a Python process, a model server or tmux alone does not stop billing.
