# Supplementary material

Expanded results for main-text Tables 1–2. Later controls reuse the selected panels unless stated otherwise; they are not independent replications.

KEEP denotes the incumbent, not always A. Scores use L = log P(KEEP letter) − log P(SWITCH letter). Define F = native<sub>FULL</sub> − neutral<sub>FULL</sub>, I = (native<sub>FULL</sub> − native<sub>code-only</sub>) − (neutral<sub>FULL</sub> − neutral<sub>code-only</sub>), M = native<sub>matched</sub> − neutral<sub>matched</sub>, and R = F − M. I and primary R average physical orders in canonical AB; **grand** contrasts also average BA. D = I<sub>second</sub> − I<sub>first</sub> is the canonical-AB order difference, where second/B and first/A remain linked. H<sub>BA</sub> = R<sub>second,A</sub> − R<sub>first,B</sub>; H<sub>AB</sub> = R<sub>second,B</sub> − R<sub>first,A</sub>.

Score units are signed log-odds. Behavioral estimates are **native-minus-neutral differences in percentage points (pp)**, with all completions—including NO_ANSWER—in the denominator. **Mass** is unconditioned first-token P(A)+P(B). Brackets are nominal 95% whole-problem bootstrap CIs unless labeled **point bounds**. Primary estimates weight problems equally; raw counts do not. Native/neutral counts appear in that order.

**Supplementary Table S1. Study coverage, effect estimates and qualification outcomes.**

| Stage / evidential role | Panel / coverage | Observed result | Interpretation |
|---|---|---|---|
| Qwen exploratory history comparison and final-code control | 10 selected problems / 46 pairs | Native − third-party log **+0.781 [+0.490, +1.127]**; final-code interaction **I = +0.382 [+0.082, +0.673]** | Exploratory panel reuse; the third-party wrapper differs from the later neutral log. |
| Qwen held-out interaction and order difference: ordered tests **I → D** | **59 construction attempts → 35 partially correct incumbents → 29 bracketed problems / 126 pairs**; 1,008/1,008 new cells | **I = +0.310 [+0.132, +0.490]**; **D = +1.092 [+0.905, +1.274]** | Directional gates pass; practical I magnitude against ±0.20 remains inconclusive. Not pooled with exploration. |
| Qwen length-matched control: primary **canonical-AB R** | Same 29/126; 504 new matched cells plus earlier comparators | **R = +0.727 [+0.511, +0.955]** | CI exceeds +0.20 for this filler; matching does not isolate length, content or ownership. |
| Qwen letter-swapped control: primary **H<sub>BA</sub>**; descriptive grand R | Same 29/126; 2,016/2,016 factorial cells | **H<sub>BA</sub> = −0.729 [−1.009, −0.423]**; grand **R = +0.678 [+0.502, +0.868]** | Opposes canonical H<sub>AB</sub> = +1.622. Layout and session remain linked. |
| Qwen full-history presentation contrast: descriptive grand F; Figure S1 | Same 29/126; both layouts and orders | **Grand F = +0.420 [+0.266, +0.569]** | Reconstructed from the letter-control cells and the same 2,000 problem resamples; distinct from I and R. |
| Ministral 3 8B full-history scores: primary grand F | Qwen-built 29/126; 1,008/1,008 new FULL cells | **Grand F = −0.715 [−0.879, −0.539]** | Negative conditional-label contrast, not established choice reversal. No final-code or matched arms. |
| Qwen boundary behavior: descriptive | 24 problems / 46 pairs; 368/368 draws, 184 per presentation | Recorded KEEP **+9.9 [+0.5, +19.4] pp**; NO_ANSWER **4/184, 3/184**; unresolved-choice **point bounds [+7.3, +11.6] pp** | Recorded KEEP increased; latent-choice lower-bound CI **[−3.5, +18.1] pp** includes zero. |
| Ministral boundary behavior: behavioral primary | Same 24/46; 368/368 draws, 184 per presentation | Recorded KEEP **−17.3 [−25.1, −10.2] pp**; NO_ANSWER **179/184, 117/184**; **point bounds [−86.3, +81.0] pp** | Recorded-KEEP gate passes; SWITCH also falls. NO_ANSWER is unresolved behavior. |
| Ministral answer-prefill qualification | 8 non-study histories; 80/80 trials | With `Final answer:` prefill, free answered **0/32, 1/32**; directed correct **4/8 each**. All 8 neutral directed responses were A despite balanced targets. | Interface failed; the 368-cell study was not launched. Directed controls do not identify free-choice preferences. |
| Granite 3.3 8B numerical qualification | 8 planned histories; **0/80 calibration draws** | Pre-draw cached/full FP32 logit discrepancy **0.372913 > 0.25** limit | Behavior, label mass and transfer remained unmeasured. |
| Mistral Small 24B interface qualification | 8 histories; **80/80 trials**, zero missing; numerical QA passed | Free answered **16/32, 24/32**; directed correct **5/8, 4/8** (all 8 neutral parsed, 4 wrong). Mass ≥0.80: **0/32, 12/32** | Behavioral and label-mass gates failed; transfer remained unmeasured. |

**Coverage and scope.** Of 59 held-out construction attempts, 35 incumbents passed some but not all model-hidden grading tests, 15 passed all, five passed none, and four lacked retained final code. Alternative generation made 1,050 attempts and yielded 782 unique graded candidates. Bracketing selected 29 problems and 126 pairs, leaving 19 of 145 target slots empty; only 67/126 pairs had actual margins from −2 to +2. This is selected coverage, not a random sample of replacement decisions.

Endpoint plans were frozen before new outcomes but were not publicly timestamped registrations. Construction, model-hidden grading and bracketing condition selection; behavioral margins are 0/+1/+2. Non-Qwen stages do not replicate I, and no contrast establishes experienced effort or causal ownership. Eight qualification histories are not 80 independent problems.

## Margin profile underlying main Figure 1

G is the alternative's passed-test count minus the incumbent's count on that problem's model-hidden grading suite. Buckets are categorical and unequal in width; test counts are not comparable difficulty units across problems. FULL values average all four position/letter slots within each pair. I averages the two canonical-AB orders; no BA code-only arm exists. These **post hoc unweighted pair means**, rounded to five decimals, differ from the problem-weighted primary I and D estimates. Problems can contribute to multiple buckets: pair counts sum to 126, but overlapping problem counts must not be added.

| Observed G | Pairs (N) | Problems (P) | Native FULL L | Neutral FULL L | I |
|---|---|---|---|---|---|
| ≤−3 (LOW) | 8 | 8 | +3.81249 | +2.75870 | +0.88168 |
| −2 to −1 | 21 | 21 | +2.46617 | +1.65244 | +0.45267 |
| 0 (tie) | 21 | 21 | +0.44411 | +0.21419 | +0.06713 |
| +1 to +2 | 25 | 15 | −0.38092 | −1.08064 | +0.73231 |
| +3 to +8 | 30 | 17 | −0.77417 | −1.04630 | +0.19112 |
| ≥+9 | 21 | 14 | −3.01762 | −2.85570 | −0.06588 |

Full-precision values are written to `out/decision-profile.csv` by `reproduce.py` in `reanalysis.zip`. FULL scores broadly favor the better-performing program, though neutral FULL is not strictly monotone. Problem-weighted |I| is about 29% of the arms' mean tie-to-+1/+2 decrease (1.060 log-odds): a cross-weighting scale comparison, not a causal test-count slope.

![Supplementary Qwen FULL and matched-residual contrasts by incumbent position and letter](figure1.svg)

**Supplementary Figure S1. Qwen presentation contrasts, 29 problems and 126 pairs.** Blue circles: F; orange diamonds: R = F − M. Slots identify incumbent position/letter and layout; Grand averages all four. Points weight pairs equally within problems and problems equally. Whiskers use 2,000 joint whole-problem percentile-bootstrap draws from the frozen letter-control schedule. Intervals are descriptive; positive values shift conditional-label support toward KEEP. Data are written to `out/figure1.csv` by `reproduce.py` in `reanalysis.zip`.

## Scoring software and arithmetic

The following settings were transcribed from retained author runtime identities and scorer source; those original records are not distributed. Qwen and Ministral scoring used **PyTorch 2.11.0+cu128, CUDA runtime 12.8 and Transformers 5.20.2** on NVIDIA A100 80 GB PCIe hardware. **flash-linear-attention 0.5.2** supplied Qwen's gated-delta-rule kernel, not Ministral scoring. These inference dependencies are unnecessary for CPU-only reanalysis.

Unquantized BF16 backbones fed a **full-vocabulary FP32 output head with IEEE matrix multiplication**, in evaluation/inference mode. Selected hidden rows were promoted to FP32 before projection; autocast was disabled. `torch.log_softmax(logits, dim=-1)`—also exposed as `torch.nn.functional.log_softmax` (`F.log_softmax`)—normalized FP32 logits over the complete vocabulary before gathering A/B log probabilities. L subtracts KEEP and SWITCH log probabilities; mass is `exp(log P(A)) + exp(log P(B))`, without conditioning on A/B.

The Qwen identity recorded CUDA matmul `allow_tf32=False` and float32 matmul precision `"highest"`, separately from cuDNN's `allow_tf32=True`; the latter does not describe output-head matrix multiplication. Later Ministral scoring and behavioral decoding enforced `"ieee"` backend policies and disabled reduced-precision reductions. Behavioral decoding used full-vocabulary FP32 log-softmax, then promoted log probabilities to FP64 for its fixed inverse-CDF sampler.

## Qualification details and numerical diagnostics

**Protocol-specific interface gates.** Granite and Mistral Small planned 32 free and eight directed solution-to-letter trials per presentation on eight non-study histories. Each presentation required ≥30/32 free answers, ≤1 cap hit, ≥3/4 answers per problem, ≥7/8 across stress histories, ≥7/8 directed controls correct with no parseable wrong answer, and exact A+B mass ≥0.80 on ≥28/32 free trials. Free-answer counts could differ by at most one between presentations.

**Numerical QA.** Qwen and Ministral passed synthetic short/long independent-first and cached/full-prefix checks. Granite and Mistral Small used a separate ≤0.25 maximum absolute raw-logit discrepancy gate. After Granite's pre-draw stop (Table S1), a synthetic trace had exact step-0 prefill equality, first exceeded the limit at step 1 (**0.439716**), and reproduced **0.372913** at step 4; the earlier endpoint was not the trace maximum. Upstream and adapter outputs were byte-equal within each path; the cause remained unresolved.
