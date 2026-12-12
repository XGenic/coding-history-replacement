# Phase 1 final-code operations v2

## Scope and immutable lineage

This is an **offline operational replacement, not a scientific revision or paid authorization**. No VM, SSH, network, GPU, weights, scoring, private data or provider action is authorized now. The original run ID remains `phase1-final-code-v1`; its `checkpoint.py`, design, prior datasets, failed attempt and old operations/freeze remain unchanged. No automatic retry, resume or continuation is permitted.

The previous reservation failed **during preflight**, exit 129, `Supervisor interrupted by signal 1`; no scientific run directory or export allowlist was produced. The retained source incident is `phase1-final-code-v1/operations/live-20261204T051139Z/offline-pty-diagnosis.json` (not bundled). Its offline real-tmux replay associated closing the last pane PTY descriptor during redirection with SIGHUP. OPS2 retains a pane descriptor for the supervisor lifetime; disconnect, tmux-loss and whole-job timeout regressions are release gates, not evidence of a successful scientific run.

| Independently held identity | SHA-256 / meaning |
|---|---|
| Original scientific freeze | `1e9cd61808e1d1891d18547d5607cc9738d17cd2df371e1dd5d3be9b947c0e64` |
| Original scientific archive | `5fc5e322f9a54061d00633569d77001a18f4828bd4909ed891e4df03bb7329e4` |
| Original `checkpoint.py` | `3b97d5b911cbb48b3595ed4667646068053b7aaa2d0870e782c4f233b9eb5424` |
| New operational release digest | SHA-256 of **OPS2 `freeze.json`**, supplied independently as `RELEASE_SHA256` |
| New transport archive digest | SHA-256 of **OPS2 `handoff.tar.gz`**, separately supplied as `ARCHIVE_SHA256` |

The release digest and transport archive digest are **different identities**. Neither replaces the original scientific freeze digest. A newly computed hash of an untrusted transfer is not an independent pin.

The bundle contains exactly **88 regular relative files**: all 81 original archive members, byte-identical, plus OPS2 `freeze.json`, `launch.py`, `package.py`, this document, and `tests/{test_real_tmux,test_launch_contract,test_package}.py`. It contains no old live operations, new results, runtime environment or weights. The original pinned `tools/llama_cpp_build.json` is retained; do not overlay it with host metadata.

## Offline controller release gate

Work from the experiment root. Review the new sources and hold an independently obtained `PACKAGE_SHA256` before executing the packager. Use the trusted existing controller `.venv` interpreter, not a system Python without the pinned tokenizer/dependencies. First build a **candidate in a disposable clean controller copy**: real-tmux fixtures authenticate the candidate freeze, so `--prepare` must precede these tests.

```bash
set -euo pipefail
CONTROLLER_ROOT="$PWD"
CONTROLLER_PYTHON="$CONTROLLER_ROOT/.venv/bin/python"
test -x "$CONTROLLER_PYTHON"
printf '%s  %s\n' "$PACKAGE_SHA256" phase1-final-code-ops-v2/package.py | sha256sum -c -
printf '%s  %s\n' \
  5fc5e322f9a54061d00633569d77001a18f4828bd4909ed891e4df03bb7329e4 phase1-final-code-v1/handoff.tar.gz \
  1e9cd61808e1d1891d18547d5607cc9738d17cd2df371e1dd5d3be9b947c0e64 phase1-final-code-v1/freeze.json \
  | sha256sum -c -
CANDIDATE="$(mktemp -d)"
mkdir -p "$CANDIDATE/phase1-final-code-v1"
cp -- phase1-final-code-v1/handoff.tar.gz "$CANDIDATE/phase1-final-code-v1/handoff.tar.gz"
# The independently pinned original archive contains only the 81 science files.
tar -xzf phase1-final-code-v1/handoff.tar.gz -C "$CANDIDATE"
for member in launch.py package.py HANDOFF.md \
  tests/test_real_tmux.py tests/test_launch_contract.py tests/test_package.py; do
  mkdir -p "$CANDIDATE/phase1-final-code-ops-v2/$(dirname "$member")"
  cp -- "phase1-final-code-ops-v2/$member" "$CANDIDATE/phase1-final-code-ops-v2/$member"
done
cd "$CANDIDATE"
printf '%s  %s\n' "$PACKAGE_SHA256" phase1-final-code-ops-v2/package.py | sha256sum -c -
"$CONTROLLER_PYTHON" -I -B phase1-final-code-ops-v2/package.py --prepare
for suite in test_package.py test_launch_contract.py test_real_tmux.py; do
  "$CONTROLLER_PYTHON" -I -B -m unittest discover \
    -s phase1-final-code-ops-v2/tests -p "$suite" -v
done
"$CONTROLLER_PYTHON" -I -B phase1-final-code-ops-v2/package.py --verify
```

All three files currently use `unittest`; require actual passing test results from **each**, with no skipped real-tmux gate. Do not substitute a runner that silently omits a test style. These are required future checks, not assertions that checks have passed. Review clean submitter exit/disconnection, deliberate server loss and deadline cleanup.

Only after the candidate tests and `--verify` succeed, publish the deterministic identical seal/archive in the final source location. Require every reviewed operational source to remain byte-identical:

```bash
cd "$CONTROLLER_ROOT"
for member in launch.py package.py HANDOFF.md \
  tests/test_real_tmux.py tests/test_launch_contract.py tests/test_package.py; do
  cmp -- "phase1-final-code-ops-v2/$member" "$CANDIDATE/phase1-final-code-ops-v2/$member"
done
"$CONTROLLER_PYTHON" -I -B phase1-final-code-ops-v2/package.py --prepare
"$CONTROLLER_PYTHON" -I -B phase1-final-code-ops-v2/package.py --verify
cmp -- phase1-final-code-ops-v2/freeze.json "$CANDIDATE/phase1-final-code-ops-v2/freeze.json"
cmp -- phase1-final-code-ops-v2/handoff.tar.gz "$CANDIDATE/phase1-final-code-ops-v2/handoff.tar.gz"
sha256sum phase1-final-code-ops-v2/{freeze.json,handoff.tar.gz,launch.py,package.py}
```

`--prepare` authenticates the original archive and original freeze before replaying its member hashes. It exclusively creates both outputs; an identical complete release is only verified. Changed, interrupted or partial outputs are never overwritten, completed or repaired. Investigate and retain a failed release rather than deleting its seal and retrying; failed candidates are not final releases.

Retain the reported **release and archive digests independently of the transferred files**. The release freeze authenticates all six operational sources/doc/tests and both original science pins. The archive digest is reported separately, not embedded recursively in the freeze. `--verify` checks the complete deterministic archive and local operational sources; it does not consult mutable live science/operations paths.

Portable preflight is:

```bash
"$CONTROLLER_PYTHON" -I -B phase1-final-code-ops-v2/launch.py --check \
  --expect-release-sha256 "$RELEASE_SHA256"
```

Authenticate `freeze.json` against the controller-held release digest, then `launch.py` against that authenticated freeze **before executing the launcher**, as shown below. `--check` is read-only and needs no operations records. It uses the extracted release's staged `src` and pinned helpers; choose a trusted interpreter with the frozen dependencies/tokenizer already available offline. Missing prerequisites stop the handoff, not trigger downloads. Help/default invocation is harmless.

## Future host gate: before any paid command

Obtain fresh explicit host/all-in spending authorization first. Prior approval did not authorize this attempt. Recommend a renewed **$0.75 all-in budget** with explicit stop/release responsibility and enough time for mount validation, staging, the job, transfer, independent verification and shutdown. At **$1.41/hour**, 20 minutes is **$0.47 compute only**. The prior v4 whole-job observation was 451.29 seconds; it does not guarantee this job's runtime. If $0.75 leaves insufficient setup/transfer/storage/provider overhead, stop and obtain a revised authorization before waking.

After separately authorized wake/reattachment, validate the intended production host **before staging or launching**, not merely the offline fixture:

- Independently pin the persistent-volume UUID and export it as `EXP02_VOLUME_UUID`; the original infrastructure identifier is not redistributed. It must be mounted at `/mnt/ikea-work`. Inspect `findmnt -T /mnt/ikea-work -o TARGET,SOURCE,UUID,FSTYPE` and the actual `$OPS`, `$EXP`, venv and cache paths. Wrong/missing mount, root-disk substitutions or ambiguous identity stop here. Have a reattachment plan; do not assume attachment while hibernated.
- Source `/mnt/ikea-work/ops/env.sh` **in the caller**. It supplies exported `OPS` and the **original host experiment** `EXP`, plus the existing mounted-volume caches. Keep that original `EXP`; do not repoint it to deployment. Require absolute, physically distinct paths and the existing executable `$EXP/.venv/bin/python`. Do not copy a venv or mount anything over existing source.
- Verify the pinned Qwen revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, tokenizer/template and all weights already reside in the mounted cache; dependency versions and active kernels must match the scientific protocol. No network/cache population or fallback is part of launch.
- Inspect `nvidia-smi --query-gpu=index,name,memory.total,driver_version,uuid --format=csv` and the compute-process list. Require **A100 80GB PCIe, 81920 MiB, driver 570.195.03**, correct device identity, no other GPU work and sufficient free memory. Preserve bf16 backbone, IEEE fp32 full-vocabulary head (`fp32-head-v2`), torch `2.11.0+cu128`, transformers `5.20.2`, flash-linear-attention `0.5.2` and the recorded convolution/kernel settings; no quantization or OOM fallback.
- Confirm the old `$OPS/phase1-final-code-v1` reservation/status is the single known **terminal failed preflight** with exit 129, signal-1 error and the original science digest. Reject any ambiguous/missing record, old scoring attempt, old live process or old export allowlist. Both `$EXP/runs/phase1-final-code-v1` and `$OPS/deploy-phase1-final-code-v1-1e9cd61808e1/runs/phase1-final-code-v1` must remain absent. Leave the old reservation/deployment/logs intact.
- Require the new `$OPS/phase1-final-code-ops-v2` reservation to be absent, the new deployment to be absent, no new run output, an available real `tmux`, and sufficient wall-time/budget headroom. A prior/uncertain OPS2 dispatch is spent: do not delete its reservation or launch again.

## Verified transfer and fresh physical deployment

Transfer only the newly frozen archive by the separately approved channel to the **new** `$OPS/transfer-phase1-final-code-ops-v2/handoff.tar.gz`; do not copy over the original experiment or old deployment. Supply `RELEASE_SHA256` and `ARCHIVE_SHA256` from the independent controller record, not a file on the host. After the mount gates and caller-sourced environment:

```bash
source /mnt/ikea-work/ops/env.sh
RUNTIME_PYTHON="$EXP/.venv/bin/python"
BUNDLE="$OPS/transfer-phase1-final-code-ops-v2/handoff.tar.gz"
DEPLOY="$OPS/deploy-phase1-final-code-ops-v2-${RELEASE_SHA256:0:12}"
printf '%s  %s\n' "$ARCHIVE_SHA256" "$BUNDLE" | sha256sum -c -
```

Validate the full member set, paths, types and byte hashes **before extraction**, then create the digest-addressed directory exclusively. This trusted stdlib-only recipe executes no transferred module:

```bash
"$RUNTIME_PYTHON" -I -B - "$BUNDLE" "$DEPLOY" "$RELEASE_SHA256" "$ARCHIVE_SHA256" <<'PY'
import hashlib, json, os, re, shutil, sys, tarfile
from pathlib import Path, PurePosixPath
bundle, target, release, transport = sys.argv[1:]
ops_id, science_id = 'phase1-final-code-ops-v2', 'phase1-final-code-v1'
science = '1e9cd61808e1d1891d18547d5607cc9738d17cd2df371e1dd5d3be9b947c0e64'
original = '5fc5e322f9a54061d00633569d77001a18f4828bd4909ed891e4df03bb7329e4'
known = {'launch.py', 'package.py', 'HANDOFF.md', 'tests/test_real_tmux.py',
         'tests/test_launch_contract.py', 'tests/test_package.py'}
def digest(stream):
    h = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        h.update(block)
    return h.hexdigest()
assert re.fullmatch('[0-9a-f]{64}', release) and re.fullmatch('[0-9a-f]{64}', transport)
with open(bundle, 'rb') as stream:
    assert digest(stream) == transport, 'Transport archive digest mismatch'
dest = Path(target)
assert dest.is_absolute() and dest.parent == Path(os.environ['OPS']).resolve(strict=True)
assert dest.name == f'deploy-{ops_id}-{release[:12]}'
assert dest != Path(os.environ['EXP']).resolve(strict=True)
with tarfile.open(bundle, 'r:gz') as archive:
    members = archive.getmembers()
    names = [m.name for m in members]
    assert len(members) == len(set(names)) == 88, 'Unexpected/duplicate member count'
    for m in members:
        p = PurePosixPath(m.name)
        assert p.parts and not p.is_absolute() and str(p) == m.name
        assert '\\' not in m.name and '\0' not in m.name and '..' not in p.parts
        assert m.isfile() and not m.issparse() and not m.linkname, 'Nonregular member'
    with archive.extractfile(f'{ops_id}/freeze.json') as stream:
        raw = stream.read()
    assert hashlib.sha256(raw).hexdigest() == release, 'Release freeze digest mismatch'
    new = json.loads(raw)
    assert new['schema'] == f'{ops_id}-freeze'
    assert (new['operation_id'], new['science_id']) == (ops_id, science_id)
    assert (new['science_freeze_sha256'], new['science_archive_sha256']) == (science, original)
    assert set(new['members_sha256']) == known
    with archive.extractfile(f'{science_id}/freeze.json') as stream:
        old_raw = stream.read()
    assert hashlib.sha256(old_raw).hexdigest() == science, 'Science freeze digest mismatch'
    old = json.loads(old_raw)
    expected = dict(old['dependencies_sha256'])
    expected.update({f'{science_id}/{k}': v for k, v in old['members_sha256'].items()})
    expected[f'{science_id}/freeze.json'] = science
    assert len(expected) == 81
    expected.update({f'{ops_id}/{k}': v for k, v in new['members_sha256'].items()})
    expected[f'{ops_id}/freeze.json'] = release
    assert set(names) == set(expected), 'Unexpected/missing member paths'
    for m in members:
        with archive.extractfile(m) as stream:
            assert digest(stream) == expected[m.name], f'Member digest mismatch: {m.name}'
    dest.mkdir(mode=0o700)  # no exist_ok: no overlay, resume or replacement
    for m in members:
        path = dest / m.name
        path.parent.mkdir(parents=True, exist_ok=True)
        with archive.extractfile(m) as source, path.open('xb') as output:
            shutil.copyfileobj(source, output)
        path.chmod(0o755 if m.name == f'{science_id}/launch.sh' else 0o644)
PY
```

No bind mount, private mount namespace, global overlay or host build-metadata copy is used. An interrupted staging directory is evidence: do not complete it in place or point the launcher elsewhere. Reconcile before a separately authorized clean release.

Authenticate the launcher from the independently pinned freeze before its first execution:

```bash
cd "$DEPLOY"
printf '%s  %s\n' "$RELEASE_SHA256" phase1-final-code-ops-v2/freeze.json | sha256sum -c -
LAUNCH_SHA256="$("$RUNTIME_PYTHON" -I -B -c \
  'import json; print(json.load(open("phase1-final-code-ops-v2/freeze.json"))["members_sha256"]["launch.py"])')"
printf '%s  %s\n' "$LAUNCH_SHA256" phase1-final-code-ops-v2/launch.py | sha256sum -c -
"$RUNTIME_PYTHON" -I -B phase1-final-code-ops-v2/launch.py --check \
  --expect-release-sha256 "$RELEASE_SHA256"
```

`--check` uses the mounted original venv interpreter directly, but only the **new deployment's** frozen source/helpers. It neither requires nor creates operational records. Confirm it succeeds before the one fresh, explicitly authorized launch:

```bash
"$RUNTIME_PYTHON" -I -B phase1-final-code-ops-v2/launch.py --launch \
  --expect-release-sha256 "$RELEASE_SHA256"
```

There are no operator flags/environment overrides for operation paths, launch gates, watchdog, fixture behavior or scientific code. The launcher reserves **`$OPS/phase1-final-code-ops-v2` permanently**, starts a private real-tmux job once, and retains reservation/status/logs on failure. Do not invoke internal supervisor entrypoints. Loss/uncertainty/timeout is terminal, never an invitation to retry.

The **single 1,200-second whole-host-job watchdog** includes fresh preflight, model loading, **40 bridge + 10 new-arm benchmark + 276 study = 326 forwards**, scientific completion verification and export-manifest publication. The study remains **ten problems, 46 pairs, two orders**, without adaptive changes. Its five outputs live only under **`$DEPLOY/runs/phase1-final-code-v1`**. The watchdog is not a provider spending cap: it excludes setup, transfer, independent controller verification, human shutdown, storage and provider metering. tmux exit or a client timeout does not stop billing.

## Seven-file transfer, independent verification and stop

Only verified success may publish `$OPS/phase1-final-code-ops-v2/export-allowlist.json`. Require terminal verified `$OPS/phase1-final-code-ops-v2/status.json` first. Both records must bind `operation_id`, `science_id`, the **new release digest**, the **original science freeze digest**, the same reservation `token`, the same `attempt_id` and the same `receipt_sha256`. The allowlist must name exactly these **five scientific files**, with their transfer hashes:

```text
runs/phase1-final-code-v1/start.json
runs/phase1-final-code-v1/diagnostics.json
runs/phase1-final-code-v1/scores.jsonl
runs/phase1-final-code-v1/thermal.jsonl
runs/phase1-final-code-v1/receipt.json
```

Transfer those five files individually, plus **only `status.json` and `export-allowlist.json` as two separate control records**, into a fresh controller verification workspace made from the trusted all-in-one release. Never transfer an entire `runs`, experiment, operations or log directory. Never copy into the old controller experiment/run namespace. Missing/failed/ambiguous records mean failure; preserve honest partials, do not fabricate an allowlist or complete receipt.

On the controller, hash the transferred bundle against independent `ARCHIVE_SHA256` before creating a fresh empty verification workspace. The bundle's exact regular member set was validated above and by `package.py --verify`. Extract only that authenticated bundle. Place the five outputs under this workspace's `runs/phase1-final-code-v1/`, and the two controls under its `ops2-control/`; this is **not** a copy of the host operations directory. Use the independently trusted controller dependency environment, not code or a venv sent by the host. Hash the release freeze and launcher as above before executing:

```bash
# From the fresh controller verification workspace:
"$CONTROLLER_PYTHON" -I -B phase1-final-code-ops-v2/launch.py --verify-complete \
  --expect-release-sha256 "$RELEASE_SHA256" --operations-dir "$PWD/ops2-control"
```

This replays the unmodified v1 scientific verifier using **the original science digest**, then checks the two controls' dual identities, attempt/token/receipt binding and all five transferred hashes. `--operations-dir` is only a read-only location for these two controller-side records, not a launch-path or gate override. Do not substitute the new release or archive digest for v1 `--expect-stage-sha256`. For an additional independent pure-science replay, with the authenticated staged source:

```bash
"$CONTROLLER_PYTHON" -I -B - <<'PY'
from pathlib import Path
import runpy, sys
root = Path.cwd().resolve()
sys.path.insert(0, str(root / 'src'))
checkpoint = str(root / 'phase1-final-code-v1/checkpoint.py')
sys.argv = [checkpoint, '--verify-complete', '--expect-stage-sha256',
            '1e9cd61808e1d1891d18547d5607cc9738d17cd2df371e1dd5d3be9b947c0e64']
runpy.run_path(checkpoint, run_name='__main__')
PY
```

Only after successful controller verification, confirm no surviving model/job process, flush and safely unmount/detach the persistent volume as appropriate, then explicitly stop/release or hibernate through the provider and confirm the provider lifecycle/meter state. Keep the mounted volume until export/verification is secure. If verification cannot finish within the authorized spending envelope, stop paid compute safely and preserve the mounted-volume evidence for later offline recovery; never leave billing running while debugging. Unmount, export, tmux completion and watchdog termination alone do **not** stop provider charges. Completion verification is not scientific analysis.
