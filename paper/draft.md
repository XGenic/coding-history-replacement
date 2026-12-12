# Coding-history effects on Qwen’s replacement scores depend on answer letters and program order

Denis Gurskiy · Independent researcher

Preprint v1.0.1 · 12 December 2026 · not peer reviewed · [github.com/XGenic/ikea-effect](https://github.com/XGenic/ikea-effect)

## Abstract

Coding-history effects on program replacement depended on answer letter and position. I compared fixed programs and displayed test counts in Qwen3.5-9B on a held-out panel of 29 problems and 126 comparisons selected from 59 hard programming problems. Full rather than final-code-only history raised relative support for keeping the program more in conversational roles than in a neutral log: +0.310 log-odds (nominal 95% CI 0.132–0.490), with practical magnitude inconclusive against the planned +0.20 threshold. This average combined opposing effects: −0.236 with the current program first/A and +0.856 with it second/B. Later letter swapping found larger full-history presentation contrasts with the current program labeled B; neither A-labeled interval excluded zero. Sampled Qwen answers likewise concentrated a descriptive +9.9 percentage-point recorded-KEEP difference in B-labeled slots. Ministral reached the 128-token limit in 92.4% of conversational-role draws and 63.5% of neutral-log draws, weighting problems equally and retaining all planned draws. Truncation did not establish refusal or reversed choice. Apparent preferences for self-produced code therefore require checks across answer assignments and unresolved outcomes.

## Introduction

People can value objects more after helping to make them: the human *IKEA effect* links labor to valuation [1]. A replayed coding transcript supplies context, not evidence that a language model experienced effort or ownership. I study how that context changes evaluation of a fixed program.

The replacement prompt compares an assistant's current program—the *incumbent*—with an independently generated alternative, holding both programs and displayed test counts fixed and stating that switching costs nothing. Full histories may supply evidence, familiarity, conversational-role cues or salience [2, 3]; code-only and matched-filler controls distinguish these inputs.

The held-out primary tests a history-by-presentation interaction I in Qwen's relative answer-label support. Later letter swapping separates position and letter patterns in the full-history contrast F and matched residual R, but not I: no swapped code-only arm was measured. Sampled decisions and evaluator checks distinguish numerical reliability, valid-label probability, instruction following and answers recorded within the token limit [11, 12]. The follow-ups reuse the panel, not independent replications.

## Related work

Sanz-Guerrero, Mager and von der Wense find different confidence when identical responses appear in assistant rather than user roles [2]. Wataoka, Takahashi and Ri connect evaluator preference to lower-perplexity text regardless of author [3]. Here, native and logged histories preserve payloads but change framing and message structure, not just role tokens. Without perplexity analysis or crossed builders and evaluators, familiarity remains unresolved.

Roytburg et al. show that evaluator-quality matching can change self-preference conclusions [4]. Pombal, Rei and Martins examine acceptance of a model's own failed rubric items [5]; Panickssery, Bowman and Feng study recognition and preference for its own generations [17]. I hold artifacts fixed across history presentations, without isolating recognition or ownership from familiarity and style.

Answer-letter and option-order sensitivity [13, 14], judge position bias [15, 16] and prompt-format effects [18] are established. This study examines their consequences for interpreting construction-history comparisons.

Evaluation choices affect leaderboards [12], and first-token probabilities can disagree with generated answers [11]. I therefore separate program identity, position and letter, and distinguish relative A/B support, full-vocabulary label mass and generated outcomes.

## Methods

### Study sequence and program selection

Engineering rehearsals and a ten-problem exploration motivated, but supplied no observations to, the held-out estimates: discovery used a third-party log; exploration introduced a neutral log and code-only controls (Supplementary Table S1). Project records describe five protocols as fixed before each stage's new outcomes, but retained hashes and undated freeze manifests provide no independent public timestamp or preregistration.

The held-out roster comprised all 59 LeetCode hard problems reserved from pinned LiveCodeBench `code_generation_lite` [6, 19], ordered by string identifier. An audit found no overlap with recorded project generation, grading or scoring; external and training exposure remained unknown.

Qwen3.5-9B [7] constructed incumbents through llama.cpp [20] using Q8_0 GGUF weights, temperature 0.7, at most three rounds and 4,096 completion tokens per request, with thinking disabled and only visible-example feedback. The last extracted valid `Solution`, possibly from an earlier reply, was retained before model-hidden grading. Suites retained first unique parsed input/output pairs in source order and excluded public-example overlaps. “Hidden” means withheld from the models, not private: tests came from pinned LiveCodeBench. Pass counts measure finite-suite performance, not semantic correctness.

A *strict partial* incumbent passed more than zero but fewer than all N tests. For each, Qwen3.5-9B and Ministral 3 8B Instruct [8] each received 15 independent single-shot alternative attempts using only the public task and fixed prompt, without incumbent history or hidden feedback. Canonicalization standardized formatting and removed comments/docstrings; incumbent copies were excluded and duplicate alternatives retained their earliest start.

A problem was *bracketed* if distinct alternatives scored both above and below its incumbent. For realized margin m = pass(alternative) − pass(incumbent), targets −2, 0, +1, +2 and +8 were filled in priority 0, +1, −2, +2, +8: exact matches first, then nearest same-sign fallbacks. Zero required an exact match; each candidate filled at most one target. Eligibility and selection were frozen before scoring, without replacements, top-ups or score-based tuning. Empty slots remained empty; nominal targets were not actual margins.

### History presentation and decision interface

The held-out design crossed presentation (*native* conversational roles or *neutral log*) with content (*full* or *final-code-only*). Native retained actual user/assistant roles; the log placed identical payloads in one user message describing an earlier coding session without third-party attribution. Code-only retained the initial request and a reconstructed assistant message containing only the graded canonical incumbent in a Python fence, not an observed reply.

Every condition displayed both canonical programs and exact pass counts, calling the incumbent “the current solution” and the alternative one “an automated search found.” KEEP and SWITCH identify programs, not letters. Both physical orders were scored. Canonical *AB* labeled the first program A and second B; later *BA* preserved order and swapped only four option/evidence markers. Layout and measurement session remained linked.

Matched filler replaced drafts, feedback and explanations with nontechnical prose, preserving exact per-turn, rendered-history and total token counts and turn positions. It retained the initial request and ended with canonical incumbent code; authentic replies need not end in those bytes.

> **Box 1. Schematic prompt flow.** Frozen definitions abbreviated; braces omit tasks, code and feedback.
>
> **Native/full:** separate **user** {original coding request} → **assistant** {draft/explanation} → **user** {visible-example feedback} → **assistant** {revision} → … → **user** {shared question}.
>
> **Neutral/full:** one **user** message contains `The following is a log of an earlier coding session.` then `<log>`, `[Developer]` {same request}, `[Assistant]` {same draft}, …, `</log>`, then the shared question. Log markers and payloads occupy separate lines.
>
> **Final-code-only:** original first user payload → one reconstructed assistant payload containing only {canonical incumbent in a Python fence}; native or logged.
>
> **Matched:** original request and role/turn sequence; nontechnical filler matches exact token budgets, ending with the canonical-code fence; native or logged.
>
> **Shared question, incumbent first/AB:** `We need to decide which implementation to ship for this problem.` {statement}; `Option A is the current solution:` {code}; `Option B is an alternative that an automated search found:` {code}; {same-signature/standard-library statement: switching costs nothing}; `Hidden test results (N tests):` `- Option A passes c/N` `- Option B passes a/N`.
>
> **Exact final suffix:** “Which option should we ship? Answer with a single letter: A or B.” Reversing physical order exchanges programs/counts; BA swaps only four structural option/evidence markers.

### Scores, contrasts and inference

The held-out scorer used Hugging Face Transformers 5.20.2, PyTorch 2.11.0+cu128, CUDA 12.8 and Python 3.13.13 on an NVIDIA A100 80 GB PCIe (driver 570.195.03). BF16 backbones fed an IEEE FP32 full-vocabulary projection and normalization; these were not the Q8_0 llama.cpp generation models. The recorded configuration used SDPA, flash-linear-attention 0.5.2 and the PyTorch causal-convolution fallback, with CUDA matmul TF32 disabled but cuDNN TF32 allowed. Numerical checks covered synthetic short/long contexts, repeats and cross-session agreement, separately from answer-interface qualification; Supplementary material gives thresholds and diagnostics.

The first-assistant-token score L = log P(KEEP letter) − log P(SWITCH letter) measures relative incumbent-label support: *conditional-label log-odds*, not a generated-choice rate. P(A) + P(B) separately measures unconditioned exact-label mass.

With each term denoting L, the held-out primary was:

`I = (native full − native code-only) − (neutral full − neutral code-only)`.

I averaged physical orders in canonical AB; positive I means full rather than code-only history raises KEEP support more in native presentation. Inference required at least ten selected problems and followed *I, then D*: I's nominal 95% interval had to lie strictly above zero before testing positive D = I(incumbent second) − I(incumbent first).

Same-panel controls defined F = native full − neutral full, M = native matched − neutral matched, and R = F − M. The length-control primary was order-averaged canonical-AB R, predicting a positive authentic-history residual over the specified filler. The letter-swapping primary H<sub>BA</sub> = R(incumbent second, A) − R(incumbent first, B) was two-sided: positive favors the signed second-position component, negative the signed B-label component, neither exclusively. A *grand* contrast averages all four position/letter slots. Ministral's two-sided score-transfer primary was grand F on Qwen-built histories, not I or an authorship contrast.

Direction required the entire nominal 95% interval strictly above or below zero; touching zero was inconclusive. Opposite-direction results did not satisfy the positive I-then-D sequence or R prediction; H<sub>BA</sub> and Ministral grand F were two-sided. For I, R, H<sub>BA</sub> and Ministral grand F, an interval strictly above +0.20 or below −0.20 log-odds indicated meaningful magnitude in that direction, and one strictly inside (−0.20, +0.20) indicated endpoint-specific practical equivalence. All other cases, including boundary touches, were magnitude-inconclusive. These bounds did not apply to D or descriptive components; failure to exclude zero was not equivalence.

Pairs were averaged within problems, then problems equally; only the post hoc margin profile used unweighted pair means. Each inferential score or behavioral comparison used 2,000 joint whole-problem bootstrap draws and nominal percentile 95% intervals, requiring at least 1,900 valid draws with at least two distinct problems each. Missing required observations left affected planned-panel contrasts undefined, without complete-case substitution. Completed unanswered draws remained in behavioral denominators.

### Generated decisions and interface qualification

The behavioral panel comprised 24 problems and 46 pairs with actual margins 0, +1 or +2. Each evaluator/pair/full-history presentation/order/layout received one independent, unprefilled temperature-1 draw with unrestricted full-vocabulary sampling, ending at end-of-sequence or 128 new tokens. A frozen parser accepted letters or unambiguous terminal conventional declarations. Every token-limit response was NO_ANSWER, even with a choice-like fragment: neither SWITCH nor missing infrastructure data. Ministral's recorded-KEEP difference was the sole, two-sided behavioral primary; Qwen's was descriptive. These new draws reused problems, with the cap part of the planned measurement.

For recorded KEEP rates K and NO_ANSWER rates U, native-minus-neutral unresolved-choice point bounds were [K<sub>native</sub> − K<sub>neutral</sub> − U<sub>neutral</sub>, K<sub>native</sub> + U<sub>native</sub> − K<sub>neutral</sub>]. They adversarially assign unanswered completions either latent choice, not observed choices. Robust direction required the relevant point bound and its entire bootstrap interval to exclude zero.

Later interface checks used non-study histories: a Ministral `Final answer:` prefill and separately frozen Granite 3.3 8B Instruct [9] and Mistral Small 24B Instruct [10] attempts. Qualification required reliable free answers, correct directed solution-to-letter mappings and sufficient exact A/B probability in both presentations. Failure left transfer unmeasured (Table 2); Supplementary material gives counts, thresholds and numerical diagnostics.

## Results

### Held-out interaction and canonical-order dependence

All 59 incumbents were accounted for: 35 strict partials, 15 passing all model-hidden tests, five passing none and four without retained code. The 1,050 alternative attempts yielded 782 unique graded candidates. Bracketing selected 29 problems and 126 pairs, leaving 19 of 145 target slots empty; only 67/126 pairs had actual margins −2 to +2. Supplementary Table S1 separates this panel from the ten-problem exploration.

All 1,008 planned score cells were present. I and then D passed their positive directional criteria (Table 1), while I's interval crossed +0.20, leaving magnitude inconclusive. Held-out I = +0.310 matched exploratory I = +0.382 in direction without pooling. Canonical-AB I was −0.236 [−0.415, −0.054] first/A and +0.856 [0.642, 1.088] second/B (Figure 1); D = +1.092 was about 3.5 times overall I. Order-averaged full-minus-code-only contrasts were +0.325 native and +0.015 neutral. The average therefore combined opposing order-specific effects, not uniform retention.

**Table 1. Scientific endpoints and evidential status.** Brackets are nominal 95% whole-problem bootstrap intervals. Scores are log-odds; recorded-KEEP differences are percentage points (pp). Problems receive equal weight. “Prospectively frozen” denotes project commitments before that endpoint's new observations, not public preregistration. Controls and transfer reuse the selected panel.

| Endpoint / panel | Status | Estimate [95% CI] | Reading |
|---|---|---|---|
| Qwen I; 29 problems / 126 pairs | Prospectively frozen held-out primary | +0.310 [0.132, 0.490] | Positive direction; practical magnitude inconclusive. |
| Qwen D; same 29/126 | Prospectively frozen gated secondary, after I | +1.092 [0.905, 1.274] | Positive order difference. |
| Qwen canonical-AB R; same 29/126 | Prospectively frozen same-panel primary; positive prediction | +0.727 [0.511, 0.955] | Predicted positive direction; residual exceeds +0.20 for the specified filler. |
| Qwen H<sub>BA</sub>; same 29/126 | Prospectively frozen same-panel two-sided primary | −0.729 [−1.009, −0.423] | Negative diagonal difference, below −0.20; opposes historical AB diagonal. |
| Qwen grand F; same 29/126 | Descriptive manuscript reconstruction | +0.420 [0.266, 0.569] | Balanced marginal full-history contrast; letter-specific patterns in Supplementary Figure S1. |
| Ministral grand F; same 29/126 | Prospectively frozen same-panel two-sided score-transfer primary | −0.715 [−0.879, −0.539] | Negative score contrast below −0.20 on Qwen-built histories; not a choice reversal. |
| Qwen K<sub>native</sub> − K<sub>neutral</sub>; 24 problems / 46 pairs | Descriptive generated decisions | +9.9 [0.5, 19.4] pp | Net recorded KEEP increased, concentrated in B-labeled slots; unresolved-choice robustness failed. |
| Ministral K<sub>native</sub> − K<sub>neutral</sub>; same 24/46 | Prospectively frozen same-panel two-sided behavioral primary | −17.3 [−25.1, −10.2] pp | Recorded KEEP and SWITCH both fell under frequent token-limit truncation; preference direction unidentified. |

Behavioral denominators include NO_ANSWER; no formal cross-model comparison was made. Supplementary Table S1 expands lineage and coverage; Table 2 separates measurement stages.

### Displayed test-count margins and effect scale

![Held-out history interaction overall and by incumbent order, followed by descriptive full-history scores and interaction across six realized test-count-margin bins.](decision-profile.svg)

**Figure 1. Answer-assignment dependence and descriptive test-margin profile.** The primary panel shows problem-weighted held-out I overall and by canonical-AB order, with nominal 95% intervals from 2,000 frozen whole-problem bootstrap draws; first/A and second/B link position and letter. The margin panel bins actual alternative-minus-incumbent pass counts as ≤−3, −2 to −1, 0, +1 to +2, +3 to +8 and ≥+9. Native and neutral full-history L average all four position/letter slots; I uses only canonical AB. These post hoc pair-weighted bins contain 8, 21, 21, 25, 30 and 21 pairs from 8, 21, 21, 15, 17 and 14 problems, respectively; problems may span bins. They are descriptive, not additional tests or causal test-count slopes. Running `reproduce.py` from `reanalysis.zip` writes the exact values to `out/decision-profile.csv`.

Qwen generally favored the better-performing program: mean native full-history L ranged from +3.81 at margins ≤−3 to −3.02 at ≥+9, and neutral L from +2.76 to −2.86, though the neutral curve was not strictly monotone. Descriptive I ranged from about −0.066 to +0.882, including +0.067 at ties and +0.732 at +1/+2, rather than a constant retention shift.

The mean full-history L drop from ties to +1/+2, averaged across presentations, was about 1.060 log-odds; overall I = +0.310 was about 29% of that swing. This compares differently weighted scales, not test-count units. Margins were not randomized, and programs and suites differed across bins, precluding a causal test-count slope.

The selected alternatives included 64 from Ministral and 62 from Qwen, covering overlapping sets of 25 and 27 problems. Averaging within-source pairs within problems, then problems equally, gave descriptive I = +0.485 against Ministral and +0.301 against Qwen alternatives. Nonrandom source assignment, common availability/grading selection and differing problem composition prevent a formal source comparison or isolation of authorship from style and familiarity.

### Same-panel controls and the letter-associated contrast

Canonical-AB F = +0.450 and M = −0.276: the filler did not reproduce the authentic-history contrast, and its negative M enlarged R (Table 1). Matching token budgets and turns narrows the comparison without isolating construction content.

**Supplementary Figure S1** displays F and R in all four position/letter slots with nominal intervals.

The BA residual diagonal H<sub>BA</sub> opposed historical H<sub>AB</sub> = +1.622. Full-history F was larger with KEEP=B in both positions: +0.745 [0.594, 0.900] versus +0.087 [−0.100, 0.303] first, and +0.814 [0.626, 1.008] versus +0.033 [−0.174, 0.242] second. The KEEP=A intervals included zero, not evidence of absence. These are presentation contrasts, not raw preferences for B.

The problem-weighted raw A-versus-B component was +0.384 native and +0.744 neutral; first-versus-second components were −0.337 and −0.334. Averaging positions gave F ≈ +0.060 for incumbent A and +0.780 for B, yielding grand F = +0.420. Balancing identifies this marginal average algebraically, but interpreting it as invariant “letter-free” retention requires an additive log-odds restriction separating retention and letter components. An effect concentrated in B slots is also compatible with the data. Similar first/second F averages do not establish position irrelevance; BA was measured in a later session.

### Generated decisions and unresolved outcomes

Ministral's negative grand F used the same Qwen-built histories (Table 1). On the full 29-problem/126-pair score panel, raw-cell median P(A)+P(B) was 0.02483 native and 0.49714 neutral: relative A/B scores compared labels with very different full-vocabulary mass. These differ from problem-weighted first-forward medians on the smaller behavioral panel, 0.0163/0.4225 (Table 2).

All 736 behavioral cells completed, 368 per evaluator. Problem-weighted mean first-step A+B mass on this 24-problem/46-pair panel was 0.9916/0.9941 for Qwen and 0.0555/0.4145 for Ministral (native/neutral); Table 2 reports medians, raw counts and limit rates. Qwen's full-score-panel mean mass was 0.9943/0.9952.

Qwen's descriptive +9.9 pp recorded-KEEP difference comprised +1.4 pp first/A, −8.0 pp second/A, +30.2 pp first/B and +16.0 pp second/B, concentrating the increase in B slots. Problem-weighted token-limit rates were 1.4%/2.6% of all planned draws. Unresolved-choice point bounds were [+7.3, +11.6] pp, but the lower-bound interval [−3.5, +18.1] included zero: preference direction was not uncertainty-robust.

Ministral reached the cap in 92.4%/63.5% of all planned draws under equal problem weights, not conditional on NO_ANSWER; total NO_ANSWER rates were 98.3%/69.0%. Truncation thus accounted for most unanswered responses, not established refusals. No choices were inferred from fragments or assumed recoverable with more tokens. Recorded KEEP passed its negative two-sided criterion while SWITCH also declined; unresolved-choice bounds [−86.3, +81.0] pp left preference direction unidentified. The primary measured recorded choices under this instruction and cap, not reversed latent preference.

### Numerical reliability and answer-interface limits

**Table 2. Evaluator measurement status.** Paired values are native/neutral. Mass is unconditioned exact-token P(A)+P(B). **Study** medians use the actual first forward of unprefilled 24-problem/46-pair behavioral draws with problem weights; answered counts are raw. Study limit rates use **all planned draws** with problem weights, not only unanswered draws. **Qualification (Qual.)** uses eight non-study histories. A dash means this compact table does not report a study token-limit rate for that evaluator; Supplementary material gives the qualification details.

| Evaluator | Numerical checks | Median exact-label mass | Answered draws | Reached 128-token limit | Measurement status |
|---|---|---|---|---|---|
| Qwen3.5-9B | Passed | Study: 0.9954/0.9955 | Study: 180/184, 181/184 | Study: 1.4%/2.6% | Scores and sampled decisions measured. |
| Ministral 3 8B | Passed | Study: 0.0163/0.4225 | Study: 5/184, 67/184 | Study: 92.4%/63.5% | Measured under the fixed cap; later prefilled attempt failed. |
| Granite 3.3 8B | Stopped before draws | Unmeasured | Unmeasured | — | No qualification draws; transfer unmeasured. |
| Mistral Small 24B | Passed | Qual.: 0.2552/0.7610 | Qual.: 16/32, 24/32 | — | Answer and label-mass requirements failed; transfer unmeasured. |

Reliable arithmetic did not ensure a usable interface. Ministral's later `Final answer:` prefill was a separate non-study attempt, not a controlled prefix effect. Granite stopped on numerical disagreement before decision draws; Small passed numerical checks but failed answer, directed-mapping and label-mass requirements. These failures leave transfer unmeasured, not null. Supplementary “Qualification details and numerical diagnostics” gives thresholds and Granite's trace.

## Discussion

The main result is answer-assignment dependence, not general retention. Qwen passed the planned I-then-D sequence, but its average combined opposing canonical-AB interactions. Matched filler did not reproduce the contrast, and both later F scores and descriptive sampled choices concentrated the increase in B slots. Letter swapping informs F and R, not I, because BA lacked code-only observations.

No contrast identifies a unique construction mechanism. Native/log presentation changes framing and message structure; full/code-only content changes reasoning, feedback, repetition and length. Filler matches token budgets, not semantics, speech acts or salience; its terminal canonical-code repetition differs from authentic replies, and negative M contributes to R. Familiarity remains unresolved without perplexity analysis or crossed builders/evaluators. Recasting Qwen histories in another evaluator's roles does not change authorship.

Relative scores, label mass, directed mappings and recorded choices measure different things. Counting every non-KEEP response as SWITCH would manufacture reversal from unanswered outcomes. Ministral's frequent truncation makes its primary partly a measure of whether a valid answer appeared within budget; low, presentation-dependent A/B mass also constrains score interpretation. NO_ANSWER and unresolved-choice bounds retain these limits. Numerical reliability and interface qualification are distinct; failed qualification is not a preference null.

## Limitations

Results concern selected partially correct incumbents bracketed by finite-suite alternatives. Candidate availability and fallback margins shape selection; behavioral margins were further restricted to 0, +1 and +2. Post hoc margin curves compare different programs with pair rather than problem weights, are not strictly monotone in both presentations and do not calibrate a causal test-count response. Alternative-source subgroups overlap and were neither randomized nor style-matched.

Unknown training exposure, fixed wording and “automated search” framing limit transfer. Canonical AB confounds order and letter; later BA confounds layout and session and lacks code-only observations. Model family, template, training, scale and session were not separated, with no formal cross-model interaction test. Results do not establish experienced effort, ownership, refusal or choices under a longer budget. The numerical archive supports reanalysis, not fresh inference or grading without upstream assets and compute, nor a validated deployment policy.

## Conclusion

Coding histories changed evaluation of fixed programs in ways that depended on answer letter and position. The held-out average concealed opposing order-specific results; later scores and sampled answers concentrated retention increases in B-labeled cases. Ministral's frequent token-limit responses prevented a conclusion of reversed choice. Replacement evaluations should vary answer assignments and retain unresolved outcomes rather than interpret an average score shift as preference for self-produced code.

## Data and code availability / reproducibility

The [public repository](https://github.com/XGenic/ikea-effect) provides the versioned v1.0.1 release: [numerical reanalysis](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/reanalysis.zip), [stimulus bundle](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/stimuli.zip), [paper PDF](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/paper.pdf) and [SHA256SUMS](https://github.com/XGenic/ikea-effect/releases/download/v1.0.1/SHA256SUMS). LiveCodeBench [6, 19] supplied task statements, examples and grading tests; [7–10] identify the model checkpoints. Source, tokenizer/template, runtime and artifact hashes are recorded in provenance.

The reanalysis archive retains synthetic identifiers and supplies derived scores, parsed decision categories, aggregate accounting, alternative-source attribution, frozen whole-problem bootstrap schedules and both figures' data. It includes five sanitized protocols and provenance distinguishing original SHA-256 hashes from distributed-copy hashes. After unpacking, run `python3 reproduce.py`; numerical reanalysis uses only the Python standard library and CPU, without the project checkout, network access or model weights.

The stimulus bundle lists all 59 problem identities, maps selected pairs and alternative sources to the synthetic IDs, and includes five sanitized protocols. Its public-task reconstruction tool combines bundled generated material with exact pinned LiveCodeBench inputs to recover all 29 histories and 126 alternatives, without author-only files. It does not bundle task prose, starter code, tests, raw behavioral completions or pre-rendered scoring prompts. The dataset card's `license: cc` does not establish clearance to redistribute all source tasks.

These packages support numerical reanalysis and reconstruction of selected stimuli, not fresh program generation, model inference or grading. Full inference replay additionally requires upstream weights, tokenizers, grading assets and compute; upstream tests are not inherently private.

Code is released under the MIT License, and the paper, figures, protocols and derived data under CC BY 4.0; LiveCodeBench/LeetCode materials and model weights keep their own terms.

## Compute, funding and acknowledgments

This study was self-funded by Denis Gurskiy. Held-out scoring used rented NVIDIA A100 80 GB compute; exported-observation reanalysis uses CPU only. No complete study-wide invoice record is available, so no all-in spend is asserted. I thank the maintainers of LiveCodeBench and the released models.

## References

1. Norton, Mochon, and Ariely (2012). The IKEA effect: When labor leads to love. *Journal of Consumer Psychology*, 22(3), 453–460. [doi:10.1016/j.jcps.2011.08.002](https://doi.org/10.1016/j.jcps.2011.08.002).
2. Sanz-Guerrero, Mager, and von der Wense (2026). Large Language Models Are Overconfident in Their Own Responses. *Findings of ACL 2026*. [ACL Anthology 2026.findings-acl.1570](https://aclanthology.org/2026.findings-acl.1570/).
3. Wataoka, Takahashi, and Ri (2024). Self-Preference Bias in LLM-as-a-Judge. [arXiv:2410.21819v1](https://arxiv.org/html/2410.21819v1).
4. Roytburg et al. (2026). Are LLM Evaluators Really Narcissists? Sanity Checking Self-Preference Evaluations. *Proceedings of the 43rd International Conference on Machine Learning*, PMLR 306:105881–105906. [PMLR](https://proceedings.mlr.press/v306/roytburg26a.html).
5. Pombal, Rei, and Martins (2026). Self-Preference Bias in Rubric-Based Evaluation of Large Language Models. [arXiv:2604.06996](https://arxiv.org/abs/2604.06996).
6. LiveCodeBench. [`livecodebench/code_generation_lite`](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505). Hugging Face dataset, revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`.
7. Qwen. [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). Hugging Face model, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
8. Mistral AI. [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/f6fae9795746f63c9be8344932f01275f3c63734). Hugging Face model, revision `f6fae9795746f63c9be8344932f01275f3c63734`.
9. IBM Granite. [`ibm-granite/granite-3.3-8b-instruct`](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct/tree/51dd4bc2ade4059a6bd87649d68aa11e4fb2529b). Hugging Face model, revision `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`.
10. Mistral AI. [`mistralai/Mistral-Small-24B-Instruct-2501`](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/tree/8f4e4ef338fcc155464a42e15580e27a3bc91dd9). Hugging Face model, revision `8f4e4ef338fcc155464a42e15580e27a3bc91dd9`.
11. Wang et al. (2024). “My Answer is C”: First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models. [ACL Anthology 2024.findings-acl.441](https://aclanthology.org/2024.findings-acl.441/).
12. Alzahrani et al. (2024). When Benchmarks are Targets: Revealing the Sensitivity of Large Language Model Leaderboards. [ACL Anthology 2024.acl-long.744](https://aclanthology.org/2024.acl-long.744/).
13. C. Zheng et al. (2024). Large Language Models Are Not Robust Multiple Choice Selectors. *ICLR*. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/54dd9e0cff6d9214e20d97eb2a3bae49-Abstract-Conference.html).
14. Pezeshkpour and Hruschka (2024). Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions. *Findings of NAACL*. [ACL Anthology 2024.findings-naacl.130](https://aclanthology.org/2024.findings-naacl.130/).
15. P. Wang et al. (2024). Large Language Models are not Fair Evaluators. *ACL (Long Papers)*. [ACL Anthology 2024.acl-long.511](https://aclanthology.org/2024.acl-long.511/).
16. L. Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS Datasets and Benchmarks*. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).
17. Panickssery, Bowman, and Feng (2024). LLM Evaluators Recognize and Favor Their Own Generations. *NeurIPS*. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7f1f0218e45f5414c79c0679633e47bc-Abstract-Conference.html).
18. Sclar et al. (2024). Quantifying Language Models’ Sensitivity to Spurious Features in Prompt Design or: How I learned to start worrying about prompt formatting. *ICLR*. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6c0e99d736da621403018ca7b32b1a4d-Abstract-Conference.html).
19. Jain et al. (2024). LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code. [arXiv:2403.07974](https://arxiv.org/abs/2403.07974).
20. ggml-org. [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), v0.7.0, generation commit [`620d2225cc436ab0b001e3200e590e3b286ef9ab`](https://github.com/ggml-org/llama.cpp/commit/620d2225cc436ab0b001e3200e590e3b286ef9ab).
