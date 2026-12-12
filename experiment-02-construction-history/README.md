# Construction-history study implementation

This is the screened research-source companion to the [paper](../paper/draft.md) and the verified v1.0.0 [public reanalysis](../artifacts/reanalysis.zip). It preserves the study's source layout and stage-specific implementations. It is **not a self-contained replay of generation, private grading, inference or qualification**.

## Fully reproducible public analyses

Extract `../artifacts/reanalysis.zip` into a separate working directory and run `python3 reproduce.py` there. Its included README describes the inputs, frozen resampling schedules, tables and figures. That analysis uses only the Python standard library and the released derived measurements; it needs no original dataset, model downloads, GPU or private checkout. It reproduces the reported held-out endpoints and selected derived diagnostics, not the earlier exploratory lineage or raw inference.

The separate [stimuli recipe archive](../artifacts/stimuli.zip) documents reconstruction against independently obtained, rights-cleared source inputs. Its recipes are not a redistribution of those inputs or a substitute for the private grading suites.

## Source map

| Path | Research role |
| --- | --- |
| `src/exp02/` | Original problem loading, sandbox, construction loop, alternative pool, context rendering, scoring, switching-curve and paired analyses, development checks and CLI. |
| `tests/` | Core unit and integration tests, predominantly synthetic fixtures. |
| `feasibility-v4/` | Exploratory cohort preparation, generation/grading checkpoints, paired curves and estimators. |
| `phase1-explanation-v1/`, `phase1-final-code-v1/`, `phase1-final-code-review-v1/` | Discovery-stage history transformations, final-code comparison and review estimators. `phase1-final-code-ops-v2/` retains the associated packaging/supervision implementation. |
| `replication-final-code-v1/` | Held-out cohort preparation, incumbent generation and the replication estimator. |
| `replication-final-code-b-v1/`, `replication-final-code-grade-{a,b}-v1/`, `replication-final-code-score-v1/`, `replication-final-code-review-v1/` | Alternative generation, private-suite grading interfaces, selection, scoring and replication review. |
| `length-matched-control-v1/`, `letter-counterbalance-v1/` and their `-review-v1/` directories | Matched-history and letter-layout controls, original estimators and intake validation. |
| `ministral-full-transfer-v1/`, `ministral-calibration-v1/`, `ministral-full-score-v1/`, `ministral-full-transfer-review-v1/` | Cross-evaluator stimulus compatibility, inference, calibration and transfer estimator. |
| `behavioral-boundary-v1/`, `behavioral-generation-v1/` | Behavioral plan, raw-response parser, generation/runtime validation and recorded-choice estimators. |
| `long-context-decision-v1/`, `long-context-decision-runner-v1/` | Later non-study long-context interface qualification. |
| `granite-calibration-v1/`, `granite-decode-diagnostic-v1/` | Granite qualification and its separate synthetic cached/full-prefix numerical diagnostic. |
| `mistral-small-final-v1/` | Final non-study Mistral Small qualification, parser, runtime and gate. |
| `scripts/prepare_baseline_probe.py`, `scripts/setup_llama_cpp.sh` | Baseline preparation and pinned local llama.cpp build/conversion. No remote-transfer scripts are included. |
| `models/gguf_manifest.json`, stage `model-lock.json` and `weight-manifest.json` files | Model revisions, checksums and runtime/metadata pins; not model payloads. |

Run historical stage entrypoints from this directory: they resolve sibling implementations and study inputs relative to this layout. The code deliberately retains stage identities, scientific constants, frozen source commitments and input-validation rules rather than silently redirecting them to the public reanalysis tables.

The included `length-matched-control-v1/corpus.txt` is the neutral filler corpus used by the matching algorithm. The two `phase1-explanation-v1/masks/*.json` files contain source commitments and line-removal indices, not histories. Other copied documentation supplies the original design and source/package contracts; historical `HANDOFF.md` instructions do not authorize a new operation or demonstrate that its inputs are present.

## Protocol copies and provenance

`protocols/{replication,matched,letter,transfer,behavior}.md` and `protocols/provenance.json` are copied unchanged from the released reanalysis archive. The same reviewed texts occupy the corresponding stages' `PROTOCOL.md` paths so source-relative references remain meaningful. The provenance ledger distinguishes original hashes from released-copy hashes and records the limited operational-location redactions. It does not establish public preregistration.

Earlier exploratory and later qualification protocol documents are retained at their original stage paths; they are not additional members of that five-protocol reviewed bundle. The original `PLAN.md` and top-level `PROTOCOL.md` describe the pilot, not a replacement specification for the held-out study.

## Inputs not redistributed

Full historical pipelines additionally require the original authenticated problem source and derived dataset manifests, hidden suites, construction histories and alternatives, grading ledgers, rendered contexts, original inference/return records and freeze manifests. Model/tokenizer payloads and metadata must be obtained independently at the pinned upstream revisions with their applicable permissions. Existing release archives, prepared release trees, historical run directories and machine-specific build records are not copied here.

Consequently, preparation, packaging, intake/review and live inference entrypoints may stop on missing authenticated inputs. Some integration tests also require omitted model metadata, prepared release trees, system sandbox tools, a GPU or the historical runtime. The public numeric tables are **not** compatible replacements for these bound inputs. A qualification failure or numerical stop is not an unmeasured full-study effect.

`pyproject.toml` and `requirements.txt` retain the original Python 3.13 environment and dependency pins, including CUDA packages. They describe the original implementation environment, not dependencies of the standard-library reanalysis. Stage tests have repeated filenames and should be selected per stage; repository-wide collection is not a supported one-command scientific replay.

## Private infrastructure configuration

Original host names, machine-identity digests, mounted-volume identifiers and a home-directory interpreter location are not shipped. The two replication `launch.sh` implementations require an independently supplied, exported `EXP02_VOLUME_UUID` for live launch and still compare it with the mounted volume. The Granite decode diagnostic additionally requires `EXP02_HOSTNAME`, `EXP02_MACHINE_SHA256` and `EXP02_PYTHON_REAL`; its approval validation, including copied-return verification, rejects missing or malformed configuration. Supply those values from a separately trusted operator record, never by committing private configuration. Live host/interpreter, approval, time, GPU, budget and one-use checks remain in force.

These limited infrastructure changes and the reviewed protocol projections mean this public source tree is not byte-identical to every historical frozen release. Historical hashes remain commitments to the original bytes: they have not been recomputed or presented as hashes of modified files. A new independently authorized deployment needs its own authenticated release/configuration and cannot claim the original execution identity. The host-bound pipelines are not independently reproducible from this checkout alone.
