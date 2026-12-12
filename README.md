# Coding-history effects on Qwen’s replacement scores depend on answer letters and program order

Does a language model favor a program after working on it? The human *IKEA effect* links labor to valuation, but a replayed coding transcript is context—not evidence that a model experienced effort or ownership. This study asks a narrower question: **does showing a program's coding history change its evaluation when the programs and displayed test counts stay fixed?** It varies conversational roles versus a neutral log, full history versus code-only or token-matched filler, answer letters, and program order.

**Short answer: history changed Qwen's replacement scores, but the effect depended on the incumbent's answer letter and position.** The held-out average combined opposing effects; later full-history contrasts and descriptive recorded choices concentrated the retention increase in B-labeled slots. This does not establish a construction-specific IKEA effect. Ministral's negative score contrast was not a demonstrated choice reversal: most native-history responses ran out of tokens without an answer.

Denis Gurskiy · Independent researcher · Preprint v1.0.1 · 12 December 2026 · not peer reviewed · self-funded

**Links:** [Paper PDF](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/paper.pdf) · [Versioned release](https://github.com/XGenic/ikea-effect/releases/tag/v1.0.1) · [SHA-256 checksums](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/SHA256SUMS) · [Manuscript source](paper/draft.md) · [Supplement](paper/results-table.md) · [Citation metadata](CITATION.cff)

**Archives:** [Numerical reanalysis](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/reanalysis.zip) · [Stimulus reconstruction](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/stimuli.zip)

## Key findings

The main score panel contains **29 selected programming problems and 126 incumbent–alternative pairs**, selected from **59** held-out hard problems. KEEP means the incumbent, not necessarily A. Scores are conditional-label log-odds, not generated-choice rates. Intervals below are nominal 95% whole-problem bootstrap intervals; pp means percentage points.

| Finding | Evidence |
| --- | --- |
| The held-out interaction is positive, but not uniform retention | **I = +0.310 [0.132, 0.490]**: full rather than code-only history raised KEEP support more in native roles than in the neutral log. Canonical AB combined **−0.236 [−0.415, −0.054] first/A** with **+0.856 [0.642, 1.088] second/B**. The planned directional criterion passed; practical magnitude against +0.20 remained inconclusive. |
| The later full-history contrast is larger with KEEP=B in either position | Descriptive **F = native full − neutral full**: first position **+0.745 [0.594, 0.900] for B** versus **+0.087 [−0.100, 0.303] for A**; second **+0.814 [0.626, 1.008] for B** versus **+0.033 [−0.174, 0.242] for A**. Both A intervals include zero, not evidence of absence. These are presentation contrasts, not raw preferences for B. |
| Matched filler does not reproduce the authentic-history contrast | Prospectively frozen canonical-AB residual **R = F − M = +0.727 [0.511, 0.955]**, where M is the native-minus-neutral matched-filler contrast. This exceeds +0.20 for the specified filler, but does not isolate ownership or a unique construction mechanism. |
| Qwen's descriptive recorded-KEEP increase is also concentrated in B slots | On **24 problems / 46 pairs**, native-minus-neutral recorded KEEP was **+9.9 [0.5, 19.4] pp**: **+30.2 first/B**, **+16.0 second/B**, **+1.4 first/A**, **−8.0 second/A**. Unresolved-choice point bounds were **[+7.3, +11.6] pp**, but the lower-bound interval **[−3.5, +18.1] pp** included zero: preference direction was not uncertainty-robust. |
| Displayed performance still matters descriptively | Mean native full-history L fell from **+3.81** when alternative-minus-incumbent pass counts were **≤−3**, to **−3.02** at **≥+9**. These post hoc pair-weighted bins compare different programs, not a causal test-count slope. |
| Ministral's negative score contrast does not establish reversed choice | Prospectively frozen grand **F = −0.715 [−0.879, −0.539]** on Qwen-built histories. Full-score-panel raw-cell median exact A+B mass was **0.02483 native / 0.49714 neutral** (about **0.025 / 0.497**). On the smaller behavioral panel, token-limit rates were **92.4% / 63.5%** of planned draws under equal problem weights; unresolved-choice point bounds **[−86.3, +81.0] pp** left preference direction unidentified. |
| Failed qualification is unmeasured transfer, not a null effect | **Granite 3.3 8B** stopped at the numerical gate before decision draws. **Mistral Small 24B** passed numerical checks but failed the answer-interface requirements. Neither produced a measured transfer effect. |

![Held-out history interaction and descriptive test-margin profile](paper/decision-profile.svg)

*Held-out I overall and by canonical-AB assignment, alongside a descriptive test-margin profile; order and letter remain linked in I.*

## Study design

Qwen constructed incumbent programs using only visible-example feedback. The retained panel contains partially correct incumbents with selected alternatives that bracket their finite-suite test performance. Both canonical programs and exact pass counts were shown in every comparison, and the prompt stated that switching costs nothing.

| Manipulation | Conditions | What changes / stays fixed |
| --- | --- | --- |
| Presentation | Native conversational roles vs neutral log | The same history payloads appear as actual user/assistant turns or inside one user message describing an earlier coding session. Framing and message structure change together. |
| History content | Full vs final-code-only vs matched filler | Code-only retains the original request and a reconstructed canonical-code reply. Filler replaces drafts, feedback and explanations with nontechnical prose, matching exact token budgets and turn positions; it ends with the canonical code. |
| Answer layout | AB vs BA | AB assigns A to the first physical program and B to the second; BA swaps only the four structural option/evidence markers, not the programs. The later BA stage has no code-only arm. |
| Physical order | Incumbent first vs second | The two code blocks and their pass counts exchange positions. KEEP always denotes the incumbent. |
| Held fixed within a comparison | Task, incumbent, selected alternative, displayed test counts, shared decision question | No new program generation or grading between history presentations. Later controls reuse the selected panel, not independent replications. |

Compact prompt sketch (incumbent first, AB; braces abbreviate task-specific content):

```text
Native/full: user {coding request} → assistant {draft} → user {feedback} → …
Neutral/full: user "The following is a log of an earlier coding session."
              <log> [Developer] {same request} [Assistant] {same draft} … </log>

Shared question:
We need to decide which implementation to ship for this problem. {statement}
Option A is the current solution: {incumbent code}
Option B is an alternative that an automated search found: {alternative code}
{same-signature/standard-library statement: switching costs nothing}
Hidden test results (N tests):
- Option A passes c/N
- Option B passes a/N
Which option should we ship? Answer with a single letter: A or B.
```

The first-token endpoint is `L = log P(KEEP letter) − log P(SWITCH letter)`. The held-out primary is `I = (native full − native code-only) − (neutral full − neutral code-only)`, averaged over physical orders in canonical AB. Later controls use `F = native full − neutral full`, `M = native matched − neutral matched`, and `R = F − M`. A *grand* contrast averages both positions and both letters. Exact A+B probability mass and sampled KEEP/SWITCH/NO_ANSWER outcomes are separate measurements.

## Models

All access was through locally run open-weight checkpoints, not hosted model APIs. Generation used llama.cpp Q8_0 GGUFs; scoring and behavioral measurement used Hugging Face Transformers BF16 backbones with IEEE FP32 full-vocabulary output projection and normalization. These are different precision paths, not the same generation model instance.

| Model | Role | Access / precision | Pinned revision |
| --- | --- | --- | --- |
| Qwen3.5-9B | Incumbent builder, alternative generator, primary evaluator | llama.cpp Q8_0 generation; Transformers BF16/FP32 evaluation | [Qwen/Qwen3.5-9B · c202236](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| Ministral 3 8B Instruct | Alternative generator and transfer evaluator on Qwen-built histories | llama.cpp Q8_0 generation; Transformers BF16/FP32 evaluation | [mistralai/Ministral-3-8B-Instruct-2512-BF16 · f6fae97](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/f6fae9795746f63c9be8344932f01275f3c63734) |
| Granite 3.3 8B Instruct | Later non-study qualification; stopped at numerical gate | Transformers BF16 backbone / FP32 output path; no decision draws | [ibm-granite/granite-3.3-8b-instruct · 51dd4bc](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct/tree/51dd4bc2ade4059a6bd87649d68aa11e4fb2529b) |
| Mistral Small 24B Instruct | Later non-study qualification; failed answer interface | Official HF BF16 shards; Transformers BF16 backbone / FP32 output path | [mistralai/Mistral-Small-24B-Instruct-2501 · 8f4e4ef](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/tree/8f4e4ef338fcc155464a42e15580e27a3bc91dd9) |

## Studies and endpoints

“Prospectively frozen” means project commitments before that stage's new outcomes, **not independently timestamped public preregistration**. Retained hashes and undated freeze manifests do not independently establish timing. Primary score estimates average pairs within problems, then weight problems equally; later controls reuse the held-out panel. The five sanitized protocol copies below preserve those historical plans, not the observed-result status stated in this table.

| Stage | Question | Evidential status | Result | Protocol |
| --- | --- | --- | --- | --- |
| Early exploration | Does full history differ from a log, and does code-only history account for it? | Exploratory; not pooled with held-out estimates | Exploratory **I = +0.382** on a different panel; earlier stages used different log framing. | [Earlier final-code plan](experiment-02-construction-history/phase1-final-code-v1/PROTOCOL.md) |
| Held-out interaction | Does full rather than code-only history raise KEEP support more in native roles, and more when the incumbent is second? | Prospectively frozen primary I, then gated secondary D | **I = +0.310 [0.132, 0.490]**; **D = +1.092 [0.905, 1.274]**. Directional criteria passed; I's practical magnitude remained inconclusive. | [replication.md](experiment-02-construction-history/protocols/replication.md) |
| Matched-filler control | Does the presentation contrast exceed the specified length/turn-matched filler contrast? | Prospectively frozen same-panel positive R primary | Canonical-AB **R = +0.727 [0.511, 0.955]**, exceeding +0.20 for this filler. | [matched.md](experiment-02-construction-history/protocols/matched.md) |
| Letter swapping | Does the residual diagonal persist when letters swap but order stays fixed? | Prospectively frozen two-sided H<sub>BA</sub> primary; slotwise F and grand F descriptive | **H<sub>BA</sub> = −0.729 [−1.009, −0.423]**, opposing the historical AB diagonal; F was larger in B slots. BA and measurement session remain linked. | [letter.md](experiment-02-construction-history/protocols/letter.md) |
| Ministral score transfer | Does the full-history presentation contrast transfer to another evaluator? | Prospectively frozen same-panel two-sided grand F primary; not an authorship contrast | **F = −0.715 [−0.879, −0.539]**, below −0.20; low, presentation-dependent exact-label mass limits interpretation. | [transfer.md](experiment-02-construction-history/protocols/transfer.md) |
| Generated decisions | Does native full history change recorded KEEP within the fixed token budget? | Ministral: prospectively frozen two-sided behavioral primary. Qwen: descriptive. | Ministral **−17.3 [−25.1, −10.2] pp**; Qwen **+9.9 [0.5, 19.4] pp**. Unanswered outputs are not SWITCH; robust preference direction was not established. | [behavior.md](experiment-02-construction-history/protocols/behavior.md) |

Later non-study interface attempts are separate from those endpoints: [Ministral answer-prefill plan](experiment-02-construction-history/long-context-decision-v1/PROTOCOL.md), [Granite qualification plan](experiment-02-construction-history/granite-calibration-v1/PROTOCOL.md), and [Mistral Small qualification plan](experiment-02-construction-history/mistral-small-final-v1/PROTOCOL.md). The [supplement](paper/results-table.md) separates their qualification outcomes from study measurements.

## What this does not show

- No demonstrated experienced effort, ownership, general self-valuation, or uniquely construction-specific IKEA mechanism. History can change evidence, familiarity, framing, repetition and salience together.
- No letter-free retention effect established by the average: canonical AB links letter and order; later BA links layout and session and lacks code-only observations.
- No general claim about coding decisions or model families: the panel selects partially correct, bracketed incumbents; behavioral margins are further restricted. There is no formal cross-model interaction test.
- No equivalence from an interval containing zero, and no causal test-count slope from descriptive margin bins.
- No inferred choice from NO_ANSWER, choice-like truncated fragments, or failed qualification. A longer generation budget was not measured as a remedy.
- No fresh inference or grading reproduced by the numerical archive, and no validated deployment policy.

## Reproduce

There are **two different reproduction tasks**. Download the [v1.0.1 release assets](https://github.com/XGenic/ikea-effect/releases/tag/v1.0.1) and verify their hashes against [SHA256SUMS](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/SHA256SUMS).

| Archive | Contains and reproduces | Does not reproduce |
| --- | --- | --- |
| [`reanalysis.zip`](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/reanalysis.zip) | Derived score observations, parsed KEEP/SWITCH/NO_ANSWER outcomes, accounting, frozen bootstrap schedules and protocols; recomputes reported analyses, tables and figures offline. | Original tasks, coding transcripts, candidate source code, raw behavioral completions, model inference or grading. |
| [`stimuli.zip`](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/stimuli.zip) | Reconstruction components, original problem/pair identities and provenance. After reacquiring pinned upstream inputs, reconstructs **all 29 complete studied histories and all 126 exact selected alternatives**, including incumbent code, roles and feedback, without author-only files or a private checkout. | Rendered scoring contexts, prompt-token arrays, behavioral completions, model weights, grading suites or fresh experimental runs. |

Neither archive reruns program generation, hidden-test grading, score inference or behavioral sampling. The [historical implementation](experiment-02-construction-history/README.md) documents additional inputs and runtime requirements; it is not a self-contained one-command replay of the experiment.

### Recompute the analyses

Download [`reanalysis.zip`](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/reanalysis.zip). Python 3.10+ syntax/runtime floor; standard library only, with no installation, network access, dataset, model files or GPU required. From the directory containing the downloaded archive:

```sh
unzip reanalysis.zip -d reanalysis
cd reanalysis
python3 reproduce.py
```

Results are written to `out/` in the unpacked directory. The archive README describes the endpoints, tested Python versions and provenance limits.

### Reconstruct the studied stimuli

Download [`stimuli.zip`](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/stimuli.zip). Python 3.11+, standard library only. First obtain authorized local copies of `test2.jsonl`, `test3.jsonl`, `test4.jsonl`, `test5.jsonl` and `test6.jsonl` from [LiveCodeBench `code_generation_lite`, revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505). Place those unmodified files directly in your dataset directory. No scraping, model execution or author-provided dataset archive is needed; the tool checks the pinned whole-file hashes and sizes and performs reconstruction offline.

From the directory containing the downloaded stimuli archive, substitute your dataset path and a **new, nonexistent output directory outside both the unpacked stimuli directory and dataset directory**:

```sh
unzip stimuli.zip -d stimuli
cd stimuli
python3 stimuli_replay.py hydrate \
  --dataset-dir /absolute/path/to/authorized-lcb \
  --output /absolute/path/to/new-local-replay \
  --authorized-local-use
```

Outputs include `public-inputs.jsonl` (**59** roster task inputs), `histories.jsonl` (**29** complete histories) and `pairs-and-code.jsonl` (**126** alternatives and pair metadata). These are local reconstructions, not permission to redistribute task material. The tool does not decode, execute or export upstream private-test payloads.

### Rebuild the paper PDF

From the repository root:

```sh
pip install -r paper/requirements.txt
python3 paper/render.py
```

The renderer resolves its inputs relative to its own directory, uses [template.typ](paper/template.typ), and writes `paper/paper.pdf`.

## Repository map

| Path | What it holds |
| --- | --- |
| [`paper/draft.md`](paper/draft.md), [`paper/results-table.md`](paper/results-table.md) | Main manuscript and supplementary material. |
| [`paper/paper.pdf`](paper/paper.pdf) | Built preprint PDF. |
| [`paper/render.py`](paper/render.py), [`paper/template.typ`](paper/template.typ), [`paper/requirements.txt`](paper/requirements.txt) | Paper renderer, academic Typst layout, and build dependencies. |
| [`paper/decision-profile.svg`](paper/decision-profile.svg), [`paper/decision-profile.csv`](paper/decision-profile.csv) | Headline figure and its data. |
| [`paper/figure1.svg`](paper/figure1.svg), [`paper/figure1.csv`](paper/figure1.csv) | Supplementary position/letter figure and its data. |
| [`artifacts/reanalysis.zip`](artifacts/reanalysis.zip), [`artifacts/stimuli.zip`](artifacts/stimuli.zip) | Offline numerical reanalysis and separate stimulus-reconstruction archives. |
| [`experiment-02-construction-history/src/`](experiment-02-construction-history/src/), [`tests/`](experiment-02-construction-history/tests/), [`scripts/`](experiment-02-construction-history/scripts/) | Core study implementation, tests and setup scripts. |
| [`experiment-02-construction-history/protocols/`](experiment-02-construction-history/protocols/) | Five sanitized frozen-protocol copies and their provenance ledger. |
| [`experiment-02-construction-history/`](experiment-02-construction-history/) | Historical stage-specific source, protocols, model locks and operational records; see its [source map and exclusions](experiment-02-construction-history/README.md). |
| [`SHA256SUMS`](SHA256SUMS) | Release-asset SHA-256 checksums. |
| [`CITATION.cff`](CITATION.cff), [`.zenodo.json`](.zenodo.json) | Citation and deposit metadata. |
| [`LICENSE`](LICENSE), [`LICENSE-DATA.md`](LICENSE-DATA.md) | MIT code licence and CC BY 4.0 licence scope, with third-party exclusions. |

## Licence

Code is released under the MIT License, and the paper, figures, protocols and derived data under CC BY 4.0; LiveCodeBench/LeetCode materials and model weights keep their own terms.

The [MIT licence](LICENSE) covers the study implementation in `experiment-02-construction-history/src/`, `experiment-02-construction-history/tests/` and `experiment-02-construction-history/scripts/`, `paper/render.py`, `paper/template.typ`, and the scripts inside `reanalysis.zip` and `stimuli.zip`. [CC BY 4.0](LICENSE-DATA.md) covers everything else authored here, including paper text/PDF, figures, protocols, derived data, stimulus recipes and documentation. Attribution: Denis Gurskiy, this preprint, 2026. Use of model outputs remains subject to the **Qwen3.5-9B and Ministral 3 8B licences (both Apache-2.0)**; this project does not replace those terms.

Third-party materials remain subject to their own rights and access terms, including [LiveCodeBench's pinned dataset card](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/README.md) and [LeetCode's terms](https://leetcode.com/terms/). LiveCodeBench/LeetCode task statements, starter code and tests are **not redistributed or relicensed** by this project. The dataset card's `license: cc` does not specify a Creative Commons variant or version; an upstream software MIT licence is not blanket clearance for embedded problems, starter code or tests. Keep upstream downloads and hydrated task-bearing outputs local unless separately authorized to redistribute them. `--authorized-local-use` acknowledges your authorization; it does not confer it. Model weights are not included and keep their own terms.

## Citation

Denis Gurskiy. *Coding-history effects on Qwen’s replacement scores depend on answer letters and program order*. Preprint v1.0.1, 12 December 2026. https://github.com/XGenic/ikea-effect

```bibtex
@misc{gurskiy2026codinghistory,
  author = {Gurskiy, Denis},
  title = {Coding-history effects on Qwen’s replacement scores depend on answer letters and program order},
  year = {2026},
  month = dec,
  note = {Preprint v1.0.1; not peer reviewed},
  url = {https://github.com/XGenic/ikea-effect}
}
```

Machine-readable citation: [`CITATION.cff`](CITATION.cff).

## Related preprints

- [*Do LLM Agents Believe the Error Message? Stated Causes, Two Traps, and a Counted Stopping Rule*](https://github.com/XGenic/believe-the-error-message)
- [*Entrenchment Over Simplicity: Goodman's “Grue” and In-Context Proxy Misgeneralization Under Distribution Shift*](https://github.com/XGenic/goodman-grue-entrenchment)
