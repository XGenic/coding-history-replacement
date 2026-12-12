# Letter counterbalance: controller handoff

This is an offline CPU preparation and integrity workflow, **not authorization
to spend or connect to a paid host**. Do not provision, SSH, download, load model
weights, probe a GPU, run inference, grade, decode private tests, generate
solutions or create scientific scores during this handoff. Neither a proposed
cap nor either prior approval authorizes this stage. No frozen ancestor changes.
This controller-only file and `test_release.py` are not archive members.

## Controller prerequisites and prepare once

Use the experiment root `$EXP`, its existing pinned Python 3.13.13 environment,
and the existing authenticated offline Qwen tokenizer cache. Preserve the
validated `HF_HOME`/`HF_HUB_CACHE`. No bootstrap, pip installation, model weights
or cache download is needed. Use a fresh isolated process; CPU preparation and
installation set `sys.modules['torch'] = None` before importing transformers.
An already imported torch or torch submodule is refused, not replaced by a fake
backend.

Both genuine public parent releases are mandatory:

- FULL `replication-final-code-score-v1/freeze.json`:
  `ecc5d3f0618df4513977413e6727f06f6aee8b5376d3173a758ee5782e225972`.
- MATCH `length-matched-control-v1/freeze.json`:
  `bed6db9c63ffa30ff25756b00d11b13796a74614f8cd80e00e710e1341a7afbb`.
- Unchanged panel SHA-256:
  `a0d5268859ddcf66a4ab17e716f873047f2f875c7d5fbc043d333e68d294636c`.

**Only preparation** also reads the two controller operation directories. The
immutable source commitments are `diagnostics.SOURCES`; command-line paths
select a location, never replacement pins. Each location contains
`public-export.tar`, `archive.json` and `controller-verify.json`:

| Source | Default directory below `$EXP` | Export tar SHA-256 |
| --- | --- | --- |
| FULL | `replication-final-code-score-v1-operation-20261208T050008Z` | `647ac540f1719568163058337ac4415b13b6ee22b5ac2ed7564ce45e6e843470` |
| MATCH | `length-matched-control-v1-operation-20261209T035901Z` | `b4d5a856e23fe8a9070d4125932db72f30e4deca148c908879a648f74ac65949` |

Receipt, approval, controller-verification and selected-reference pins are also
fixed in `diagnostics.SOURCES`. Both 8-row identity selections are finalized
from frozen public lengths before decoding their selected raw A/B references.
The full historical score files and these return operations are never copied to
the public host. There is no outcome-based pair selection or preference gate.

Run from the experiment root:

```sh
.venv/bin/python -I -B letter-counterbalance-v1/release.py --prepare --root "$EXP"
```

If the controller returns are elsewhere, provide **both** locations:

```sh
.venv/bin/python -I -B letter-counterbalance-v1/release.py --prepare --root "$EXP" \
  --full-return-dir "$FULL_CONTROLLER_OPERATION" \
  --matched-return-dir "$MATCH_CONTROLLER_OPERATION"
```

For a non-publishing deterministic rehearsal, create an empty directory under
this stage, then append `--output-root "$EXISTING_EMPTY_OUTPUT_ROOT"`. It must
already exist, remain empty, and differ from the experiment root and source
stage. A mirror contains a separate `letter-counterbalance-v1/` release; it does
not publish the controller stage. Do not edit sources between mirror and actual
preparation if comparing their stage/archive hashes.

The stimulus builder writes only `panel.json`, `contexts.jsonl`, `audit.json`.
Validation authenticates original parents, exact token counts/history offsets
and exactly four structural label-token edits. Only then is the selected
`diagnostic-plan.json` constructed and validated. Any failure halts preparation;
no regenerated context, shortened arm, replacement pair or dropped row is allowed.

Publication creates the four data files, `handoff.tar.gz`,
`release-receipt.json`, and **last** the commit marker `freeze.json`. Existing or
partial publication is refused: never overwrite, repair, resume or issue a
replacement archive after failure. Keep failure evidence and resolve with the
controller; a missing freeze is not a usable release.

The deterministic archive has exactly twelve regular-file members:

- Seven sources: `PROTOCOL.md`, `analysis_plan.py`, `stimuli.py`,
  `diagnostics.py`, `checkpoint.py`, `release.py`, `launch.sh`.
- Four data files: `panel.json`, `contexts.jsonl`, `audit.json`,
  `diagnostic-plan.json`.
- `freeze.json`.

Only this stage's `launch.sh` is 0755; its other members are 0644. There is no new
`stimuli.jsonl`, test, handoff document, environment, old return, full historical
score data, private suite or grading material in the archive. `freeze.json`
binds exact bytes/sizes/modes, parent provenance, counts, numerical policy,
public prerequisites and tokenizer pins; both authorization flags are false.
It does not hash itself. Record the printed stage SHA-256, archive SHA-256, and
`external_bootstrap_source_sha256` from the receipt in an independently trusted
controller record. These SHA-256 commitments require authenticated pin transfer;
they are not a substitute for an operator-held public-key signature.

## Public-only dependency transfer

The authoritative inventory is exactly the **60** entries in
`freeze.json.external_dependencies_sha256`; its required permissions are
`external_dependencies_modes`. They are available before prepare as
`release.EXTERNAL_DEPENDENCIES` and `release.EXTERNAL_MODES`. This is the complete
public closure of both genuine frozen parents:

- The 37 shared source/runtime metadata files: seven `feasibility-v4/*.py`
  helpers, `phase1-final-code-v1/checkpoint.py`,
  `replication-final-code-b-v1/release.py`, `models/gguf_manifest.json`,
  `pyproject.toml`, `requirements.txt`, and 25 pinned `src/exp02/*.py` files.
- FULL's genuine freeze plus all eight files it freezes.
- MATCH's genuine freeze plus all thirteen files it freezes, including its
  corpus, audit and analysis plan. No stand-in or reconstructed parent script.

Preserve root-relative names and permissions. Shared prerequisites are 0664,
except the old B-stage release helper is 0775. Frozen parent members/freezes are
0644, except their launchers are 0755. New stage permissions remain as above.
Copy only listed regular files; never recursively transfer run, operation,
private-data, grading, environment or model-cache directories. The authenticated
B-stage helper is executed only after the complete public closure passes byte
and mode checks, and only for its existing runtime/cache verification APIs.

A transfer list can be produced from the already authenticated controller freeze:

```sh
.venv/bin/python -I -B -c 'import json,sys; f=json.load(open(sys.argv[1])); print("\n".join(sorted(f["external_dependencies_sha256"])))' \
  "$EXP/letter-counterbalance-v1/freeze.json" > "$CONTROLLER_PUBLIC_PATH_LIST"
```

In a **separately authorized deployment**, transfer those exact prerequisites
with their relative paths and modes using the operator's authenticated transport
(for example, `rsync --relative --perms --files-from="$CONTROLLER_PUBLIC_PATH_LIST" "$EXP/" "$PUBLIC_HOST_ROOT/"`).
Transfer `handoff.tar.gz` separately. Transfer an independently authenticated
copy of this stage's `release.py` as `$TRUSTED_RELEASE`, not an installer extracted
and trusted merely because it arrived beside the archive. Transfer the three
pins through the trusted controller channel, not by reading the destination's
untrusted receipt. No transport is performed by this release.

The host must already have the exactly pinned interpreter/packages and Qwen
metadata cache at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
The eight permitted cache file names/hashes are in
`tokenizer_dependencies.qwen.files`; cache links must resolve to authenticated
regular model/shared-cache blobs. A single `$EXP/.venv` directory symlink to
that existing environment is supported; package trees are not copied or
recursively symlinked. Invoke its trusted interpreter as `$PINNED_PYTHON`.
Runtime validation checks resolved environment identity, exact requirements,
real package origins, exact exp02 source inventory and offline cache bytes.
Shadow packages, source drift and permission drift fail closed. There is no
package/bootstrap/install-from-archive step.

## Portable verify, install, CPU preflight

Portable verification needs only the new payload and trusted release script,
not the venv, tokenizer, parents, controller returns or grading material:

```sh
python3 -I -B "$TRUSTED_RELEASE" --verify --root "$PUBLIC_MIRROR" \
  --expect-stage-sha256 "$STAGE_SHA256"
```

Authenticate the installer itself against the independently held receipt pin,
then install into the already seeded public root:

```sh
printf '%s  %s\n' "$RELEASE_SHA256" "$TRUSTED_RELEASE" | sha256sum --check --status
"$PINNED_PYTHON" -I -B "$TRUSTED_RELEASE" --install "$ARCHIVE" --root "$EXP" \
  --expect-stage-sha256 "$STAGE_SHA256" \
  --expect-archive-sha256 "$ARCHIVE_SHA256"
"$PINNED_PYTHON" -I -B "$EXP/letter-counterbalance-v1/launch.sh" \
  --check --expect-stage-sha256 "$STAGE_SHA256"
```

Stop if any command fails; do not chain onward despite a failed hash check.
Install first authenticates independent archive/stage pins, bounded canonical
archive encoding, exact member inventory, paths, modes, regular-file types,
bytes and JSON. Links, duplicate members/keys, traversal, nonfinite JSON,
missing/extra members, oversized expansion and partial destinations are refused.
It then replays public stimulus/diagnostic validation with the real pinned CPU
tokenizer, without reading any controller return, before publishing freeze last.
An already complete identical install may be verified and reused without writes;
a partial or tampered installation is never repaired.

After integration, the controller's deployment acceptance is an isolated,
disposable clean public-only root: copy only those 60 prerequisites, bind the
existing pinned venv/cache, run release prepare into a disposable mirror, install
its authenticated archive into the clean root, then run `launch.sh --check`.
Use automatically cleaned temporary fixtures; never invoke the real scorer or
publish a real freeze as part of this acceptance. Optional second mirror prepare
must have identical stage/archive pins with unchanged sources. Run scoped
`test_release.py` synthetic tests separately; no whole-suite or paid test run.

`release.verify_payload(root,pin)` is portable byte/mode authentication;
`release.load_freeze(root,pin)` additionally authenticates public dependencies,
runtime and cache. Neither authorizes a paid run. Controller return-path options
are accepted only for `--prepare`, never install or verify.

## Separate scientific, activity and spending gates

The new layout is **BA**, preserving physical option/evidence/code order. Only
four structural single-letter markers change A,B,A,B to B,A,B,A. The instruction
`Answer with a single letter: A or B.` remains unchanged. KEEP is B for
`cur_first`, A for `alt_first`; those order names denote physical position.
Every panel pair traverses `cur_first`, then `alt_first`, each with
`native_full_ba`, `neutral_full_ba`, `native_matched_ba`, `neutral_matched_ba`.

Run the fixed 38 diagnostics in order: 2 unchanged Add-one `bridge_sanity`,
2 freshly relabeled same-context `swapped_sanity`, 16 `historical_bridges`,
16 BA `extrema`, then 2 `repeats` (longest per physical order). Original sanity
raw A/B drifts must each be at most `1e-5` and switch probability at least `0.9`;
swapped sanity requires its swapped-letter switch probability at least `0.9`,
not numerical agreement across layouts. Historical bridges and repeats require
both raw-letter drifts at most `1e-5`. There is no scientific preference gate.

Only after all gates pass may the 1008 fresh BA study forwards run, including
cells already exercised by diagnostics: **1046 total new forwards**. Only after
successful bridges may the 1008 historical AB controls enter the separately
frozen 2016-cell factorial analysis; no short arms, new pairs or historical
reruns. Diagnostics are not factorial cells. No retry, resume, adaptive early
choice, fallback, replacement study, exclusion or automatic next stage.

The prior MATCH public runtime record reports 524 forwards in 1109.489509452 s
whole-study wall time, including 1018.7474669150021 s forward wall time. A simple
1046/524 scaling is approximately 37 minutes whole-study time, **a planning
projection, not a new timing measurement or guarantee**. Allow separately for
CPU preflight/verification, model startup, pauses, export and cleanup; do not
benchmark or run a scorer merely to refine this estimate.

Any later paid launch requires **new explicit approval** bound to this exact
stage/deployment, actual host/boot/machine, mounted volume, interpreter/cache,
named stop/export owners, fresh timestamps, actual accrued charges and actual
GPU/volume/IP/other rates. The strict launcher approval schema is documented by
`--help`. Never invent zero accrued charges, reuse an old approval or omit
continuing storage/IP costs. A new dollar cap may be proposed, but this handoff
grants no cap or cost approval. The whole job may last **at most 75 minutes**,
including cleanup/export, and must end **at least ten minutes before** the
absolute provider-stop deadline. Its cap must cover accrued and projected
charges through that deadline. The final three minutes are reserved for
cleanup/export, with a separate four-minute CPU check/verification margin.

The permanent one-attempt reservation prevents another dispatch even after
failure or uncertain submission. A failed preflight, diagnostic, run, timeout or
uncertain launch means **stop: no rerun, resume or manual scientific archival**.
The watchdog may automatically preserve an allowlisted partial operational
export; its manifest says `completion_claim=false`, verification is
`verified-partial`, and `scientific_complete=false`. That is failure evidence,
not a complete scientific archive or permission to retry. Missing science stays
missing; never fabricate a completion receipt. Do not manually invoke archive
or next-stage actions after failure.

After a complete run, export only the allowlisted new public archive/manifest,
authenticate against the original approval and independently held pins, and
preserve it durably before provider stop. Process cleanup, tmux exit, export and
a successful receipt **do not stop billing**. The named lifecycle owner must
stop/release the allocation (or separately approved hibernate) by the absolute
deadline and confirm billing, persistent-volume and IP disposition. These scripts
do not perform or prove provider shutdown; no host lifecycle action is automatic.

## Interpretation

The full arms retain observed construction turns; matched arms retain the
parents' synthetic prose. BA relabeling generates no new history of either
kind. The same known 29-problem/126-pair panel is not a fresh replication.
Label swapping must not be interpreted as moving code or evidence. Neither
exact lengths nor label counterbalancing alone identifies a pure ownership,
semantic-content, structural or timing mechanism. Keep the frozen analysis
rules and known parent QC distinction; no outcome-informed prompt edits,
selection or promotion.
