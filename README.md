# Coding-history effects on Qwen’s replacement scores depend on answer letters and program order

**Denis Gurskiy · Preprint · v1.0.0 · 12 December 2026**  
**Funding:** self-funded.

This study compares fixed programs and displayed test counts in Qwen3.5-9B:
29 selected programming problems and 126 incumbent–alternative comparisons.
History effects depend on answer letters and program order. Relative answer-label
scores are not generated-choice rates. The study does **not** establish general
self-valuation, experienced effort or ownership, a construction-specific IKEA
effect, or a behavioral reversal; unanswered outputs are not SWITCH decisions.

## Paper and downloads

- [Paper PDF](https://github.com/XGenic/coding-history-replacement/releases/download/v1.0.0/paper.pdf)
  · [Manuscript source](https://github.com/XGenic/coding-history-replacement/blob/v1.0.0/paper/draft.md)
- [Reanalysis ZIP](https://github.com/XGenic/coding-history-replacement/releases/download/v1.0.0/reanalysis.zip)
  · [Stimuli ZIP](https://github.com/XGenic/coding-history-replacement/releases/download/v1.0.0/stimuli.zip)
  · [SHA-256 checksums](https://github.com/XGenic/coding-history-replacement/releases/download/v1.0.0/SHA256SUMS)
- [Versioned release](https://github.com/XGenic/coding-history-replacement/releases/tag/v1.0.0)
  · [Citation metadata](CITATION.cff)

## Two different reproduction tasks

| Archive | Contains and reproduces | Does not reproduce |
| --- | --- | --- |
| `reanalysis.zip` | Derived score observations, parsed KEEP/SWITCH/NO_ANSWER outcomes, accounting, frozen bootstrap schedules and protocols; recomputes reported analyses, tables and figures offline. | Original tasks, coding transcripts, candidate source code, raw behavioral completions, model inference or grading. |
| `stimuli.zip` | Reconstruction components, original problem/pair identities and provenance. After reacquiring pinned upstream inputs, reconstructs **all 29 complete studied histories and all 126 exact selected alternatives**, including incumbent code, roles and feedback, without any author-only files or private checkout. | Rendered scoring contexts, prompt-token arrays, behavioral completions, model weights, grading suites or fresh experimental runs. |

Neither archive reruns program generation, hidden-test grading, score inference or
behavioral sampling. Later controls reuse the selected panel; they are not
independent replications. Scope is the studied partially correct incumbents and
selected alternatives, not language models or code-selection behavior in general.

### Recompute the analyses

Python 3.10+ syntax/runtime floor; standard library only, with no installation,
network access, dataset, model files or GPU required. From the directory containing
the downloaded archive:

```sh
unzip reanalysis.zip -d reanalysis
cd reanalysis
python3 reproduce.py
```

Results are written to `out/` in the unpacked directory. The archive README
describes the endpoints, tested Python versions and provenance limits.

### Reconstruct the studied stimuli

Python 3.11+, standard library only. First obtain authorized local copies of
`test2.jsonl`, `test3.jsonl`, `test4.jsonl`, `test5.jsonl` and `test6.jsonl`
from [LiveCodeBench `code_generation_lite`, revision
`0fe84c3912ea0c4d4a78037083943e8f0c4dd505`](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505).
Place those unmodified files directly in your dataset directory. No scraping,
model execution or author-provided archive is needed; the tool checks the pinned
whole-file hashes and sizes and performs reconstruction offline.

From the directory containing the downloaded stimuli archive, substitute your
dataset path and a **new, nonexistent output directory outside both the unpacked
stimuli directory and dataset directory**:

```sh
unzip stimuli.zip -d stimuli
cd stimuli
python3 stimuli_replay.py hydrate \
  --dataset-dir /absolute/path/to/authorized-lcb \
  --output /absolute/path/to/new-local-replay \
  --authorized-local-use
```

Outputs include `public-inputs.jsonl` (59 roster task inputs), `histories.jsonl`
(29 complete histories) and `pairs-and-code.jsonl` (126 alternatives and pair
metadata). These are local reconstructions, not permission to redistribute task
material. The tool does not decode, execute or export upstream private-test payloads.

## Rights and third-party terms

This repository grants no public reuse license for the author's paper or software.
Public availability and checksums are not a license grant. Third-party materials
remain subject to their own rights and access terms, including
[LiveCodeBench's pinned dataset card](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/README.md)
and [LeetCode's terms](https://leetcode.com/terms/).
The dataset card's `license: cc` does not specify a Creative Commons variant or
version; an upstream software MIT license is not blanket clearance for embedded
problems, starter code or tests. Keep upstream downloads and hydrated outputs
local unless separately authorized to redistribute them.
`--authorized-local-use` acknowledges your authorization; it does not confer it.
