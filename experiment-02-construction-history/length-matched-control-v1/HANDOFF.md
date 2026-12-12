# Length-matched control: controller handoff

This is an offline preparation and integrity workflow, not paid authorization.
Do not provision, connect by SSH, download, load model weights, probe a GPU,
run inference, grade, decode private tests, generate solutions or create new
scientific scores as part of this handoff. A budget proposal alone grants no
permission. No old frozen artifact is modified. This file and the tests stay
on the controller; neither is an archive member.

## Prepare once, offline

Run from the experiment root using its existing Python 3.13.13 pinned virtual
environment and authenticated offline Qwen tokenizer cache. Preserve the
validated `HF_HOME`/`HF_HUB_CACHE`; no package or cache installation is needed.
Use an isolated fresh process with no previously imported torch:

```sh
.venv/bin/python -I -B length-matched-control-v1/release.py --prepare --root "$EXP"
```

For a non-publishing rehearsal, first create an empty directory under the
allowed stage directory, then pass it as `--output-root`:

```sh
.venv/bin/python -I -B length-matched-control-v1/release.py --prepare \
  --root "$EXP" --output-root "$EXISTING_EMPTY_OUTPUT_ROOT"
```

The output root must already exist and be empty, and must not be the experiment
root or source stage itself. A disposable child directory under the allowed
stage is supported; its generated release is separate from the source files.
Use no other path without the operator's separate authorization.
The builder first creates and validates `panel.json`, `stimuli.jsonl`,
`contexts.jsonl` and `audit.json`; only then does it construct and validate
`diagnostic-plan.json`. A missing corpus,
failed individual match or failed validation halts preparation. No pair may be
dropped, regenerated or promoted. Total and history tokens must match each
corresponding actual full-history arm/order/pair exactly; individual-turn
budgets and achieved differences are audited, not silently assumed.

Publication creates those five data files, `handoff.tar.gz`,
`release-receipt.json`, and finally the commit marker `freeze.json`. Existing
or partial publication is refused, never overwritten or repaired. The archive
is deterministic and contains only the eight sources listed below, the five
data files and `freeze.json`. Record the printed stage and archive SHA-256
independently, along with the release source SHA-256 from the receipt. Do not
substitute a pin obtained from an untrusted destination. No real release pins
are supplied by this document.

Sources: `PROTOCOL.md`, `analysis_plan.py`, `corpus.txt`, `stimuli.py`,
`diagnostics.py`, `checkpoint.py`, `release.py`, `launch.sh`. Only `launch.sh`
is mode 0755; every other archive member is 0644. `freeze.json` binds exact
member sizes, hashes, modes, counts, provenance, numerical policy, public
prerequisites and tokenizer bytes. It records both authorization flags false.
It does not hash itself; its independently held SHA-256 is the stage pin.

## Genuine public prerequisites

The authoritative host file inventory and pins are exactly
`freeze.json.external_dependencies_sha256`, also available before preparation
as `release.EXTERNAL_DEPENDENCIES`. Copy those regular files preserving their
root-relative paths; do not recursively copy any run, operation, grade or cache
directory. The inventory consists of:

- All 37 entries of the predecessor freeze's public source/dependency closure:
  `feasibility-v4/{ab_plan,checkpoint_ab,checkpoint_b,checkpoint_d,checkpoint_x,prepare,score_inputs}.py`,
  `phase1-final-code-v1/checkpoint.py`,
  `replication-final-code-b-v1/release.py`, `models/gguf_manifest.json`,
  `pyproject.toml`, `requirements.txt`, and the 25 pinned `src/exp02/*.py` files.
- The genuine predecessor `replication-final-code-score-v1/freeze.json` and all
  eight files it freezes: `checkpoint.py`, `contexts.jsonl`,
  `diagnostic-plan.json`, `launch.sh`, `panel.json`, `release.py`,
  `stimuli.jsonl`, `stimuli.py` under that predecessor directory.

The predecessor freeze SHA-256 is
`ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972`.
Do not replace its actual scripts with reconstructed or minimal stand-ins.
The new payload contains no unselected historical score value, raw historical
score file, grading artifact, private suite or returned upstream archive.
Predecessor code may mention its old controller-only inputs; deployment never
calls those old preparation/grading entrypoints and does not require them.

The host also needs an **existing**, exactly pinned Python environment and the
Qwen tokenizer metadata cache at revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`. The exact eight cache files and SHA-256
values are in `tokenizer_dependencies.qwen.files`; cache symlinks must resolve
to authenticated regular model-cache or shared-cache blobs. No weights are
needed for install, portable verification or CPU checks. Existing installed
package trees need not be copied or recursively symlinked. A single host
`$EXP/.venv` directory symlink may point at the existing pinned environment;
invoke that environment's trusted interpreter. Runtime verification checks
resolved environment identity, exact requirement versions, real package
origins, the source inventory and cache bytes. It rejects shadow packages.

Only controller preparation additionally needs the authenticated independent
predecessor return operation's `public-export.tar`, `archive.json` and
`controller-verify.json`. The return tar SHA-256 is
`647ac540f1719568163058337ac4415b13b6ee22b5ac2ed7564ce45e6e843470`.
Outcome-blind selection of the eight old full-history bridge identities occurs
before the diagnostics builder decodes those eight raw A/B references. These
return files and the full 1008-row old score file are **not host prerequisites**.

## Portable verify and create-only install

Portable verification needs only the new payload and trusted release script,
not the venv, tokenizer, old public inputs, grading files or return operation:

```sh
python3 -I -B "$TRUSTED_RELEASE" --verify --root "$PUBLIC_MIRROR" \
  --expect-stage-sha256 "$STAGE_SHA256"
```

For a clean public host, provision only the explicit pinned prerequisite files
and bind its existing venv/cache as above. Transfer `handoff.tar.gz` and an
independently authenticated copy of `release.py`; do not execute an installer
merely because it arrived beside an archive. Invoke the trusted pinned Python:

```sh
"$PINNED_PYTHON" -I -B "$TRUSTED_RELEASE" --install "$ARCHIVE" \
  --root "$EXP" --expect-stage-sha256 "$STAGE_SHA256" \
  --expect-archive-sha256 "$ARCHIVE_SHA256"
```

Install validates bounded canonical archive encoding, exact member allowlists,
regular-file types, paths, modes, hashes and the independent pins. It rejects
links, traversal, duplicate members/JSON keys, nonfinite JSON, extra or missing
members, malformed metadata and partial destinations. Before publication it
uses the actual pinned CPU tokenizer to replay matched inputs and validate the
diagnostic plan using only the frozen public ancestors. Torch import is vetoed
rather than replaced by a fake backend. A complete identical install may be
verified and reused without rewriting files; a partial/tampered install cannot
be repaired. No remote action or paid forward occurs.

After install, the read-only CPU preflight is:

```sh
"$PINNED_PYTHON" -I -B "$EXP/length-matched-control-v1/launch.sh" \
  --check --expect-stage-sha256 "$STAGE_SHA256"
```

`release.verify_payload(root,pin)` is portable byte/mode authentication;
`release.load_freeze(root,pin)` additionally authenticates runtime, public
prerequisites and tokenizer cache. Neither authorizes a paid run.

## Separate activity and spending gates

The protocol freezes the known 29-problem/126-pair cohort, two new arms and both
orders: **504 new study forwards only after all gates pass**. The fixed order is
2 Add-one synthetic sanity diagnostics, 8 old full-history raw-letter bridges,
8 new extrema, then 2 repeats. Both sanity per-letter drifts must be at most
`1e-5` and each switch probability at least `0.9`; both old bridge raw-letter
drifts must be at most `1e-5`, with no old preference gate; both repeat-letter
drifts must be at most `1e-5`. All 504 cells, including extrema, are measured
again after diagnostics, so the whole job permits **524 forwards**. No retry,
fallback, resume, replacement study, exclusion or letter-swap is authorized.
Comparator reuse is conditional on every bridge; failure stops the study.

A later paid launch requires a **new, explicit approval** bound to this stage,
actual host/boot/machine, deployment, mounted storage, interpreter/cache paths,
named stop/export owners, fresh timestamps, actual accrued charges and actual
GPU/volume/IP/other rates. No prior host approval or this handoff supplies it.
The launcher documents its strict approval schema via `--help`; do not invent
zero accrued charges or omit continuing storage/IP costs. Its whole-job limit
is at most 60 minutes including cleanup/export, ending at least ten minutes
before the absolute provider-stop deadline. The approved dollar cap covers
all accrued and projected charges through that deadline. The final three
minutes are reserved for cleanup/export; complete verification needs its own
two-minute margin before that reserve. A permanent one-attempt reservation
prevents repeat dispatch even after failure or uncertain submission.

Process cleanup, export, tmux exit and a successful receipt **do not stop
billing**. The named lifecycle owner must stop/release the provider allocation
(or explicitly approved hibernate) by the approved absolute deadline, and
confirm billing, persistent-storage and IP disposition. The script does not
perform or prove provider shutdown. Export only the allowlisted new public
archive and its manifest, verify using the original approval and independent
pins, and preserve it durably before stopping the allocation. A partial export
is not a complete scientific result and never authorizes another run.

## Interpretation

The histories are synthetic interventions, not observed assistant behavior.
The unchanged panel is not a fresh replication. These controls do not identify
a pure length, semantic-content, timing or ownership effect: exact token totals
do not remove every structural or substantive difference. Keep the frozen
analysis rules; no outcome-informed corpus changes, promotion, exclusion or
regeneration are permitted.
