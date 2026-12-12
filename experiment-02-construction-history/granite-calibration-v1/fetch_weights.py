"""Explicitly authorized public weight acquisition, separate from scientific execution.

Example (only AFTER weight acquisition is authorized):
  timeout --signal=TERM --kill-after=30s 1800s python -I -B fetch_weights.py \
    --stage STAGE --freeze-sha256 PIN --approval APPROVAL --approval-sha256 PIN \
    --output NEW_WEIGHT_DIRECTORY

The new directory contains ONLY four authenticated original BF16 shards. Native
sessions read pinned metadata from STAGE/model and never auto-download anything.
No Hugging Face account, credentials, Hub client, model runtime or Torch is used.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import types
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


class _PublicHTTPS(urllib.request.HTTPRedirectHandler):
    def __init__(self, check):
        super().__init__()
        self.check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.check()
        parsed = urllib.parse.urlsplit(newurl)
        host = (parsed.hostname or "").lower()
        if (parsed.scheme != "https" or parsed.username or parsed.password
                or not any(host == suffix or host.endswith("." + suffix)
                           for suffix in ("huggingface.co", "hf.co", "xethub.hf.co"))):
            raise ValueError("Public download redirected outside approved HTTPS storage")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _authority(stage, output, approval_path, stage_pin, approval_pin):
    """Capture and authenticate all sealed bytes before executing local code."""
    root = Path(stage).absolute()
    if root.resolve(strict=True) != root:
        raise ValueError("Stage must not contain symlink components")
    if len(stage_pin) != 64 or any(c not in "0123456789abcdef" for c in stage_pin):
        raise ValueError("An independent freeze SHA256 is required")
    def read(relative):
        path = root / relative
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Frozen evidence is not a regular non-symlink file")
        return path.read_bytes()
    raw = read("freeze.json")
    if hashlib.sha256(raw).hexdigest() != stage_pin:
        raise ValueError("Independent freeze SHA256 mismatch")
    freeze = json.loads(raw)
    if freeze.get("schema") != "granite-calibration-freeze-v1":
        raise ValueError("Wrong stage schema")
    files = freeze.get("files")
    if not isinstance(files, dict) or not {"job.py", "native.py", "fetch_weights.py"} <= files.keys():
        raise ValueError("Incomplete acquisition stage")
    captured = {}
    for name, pin in files.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or str(path) != name:
            raise ValueError("Unsafe frozen path")
        data = read(name)
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError("Frozen byte mismatch")
        if name in {"job.py", "native.py", "fetch_weights.py"}:
            captured[name] = data
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != files["fetch_weights.py"]:
        raise ValueError("Executing acquisition helper is not the frozen helper")
    def load(name):
        module = types.ModuleType("_granite_acquisition_" + name)
        module.__file__ = str(root / (name + ".py"))
        exec(compile(captured[name + ".py"], module.__file__, "exec"), module.__dict__)
        return module
    job = load("job")
    authority = job.verify_provision_authority(
        root, output, approval_path, expect_stage_sha256=stage_pin,
        expect_approval_sha256=approval_pin)
    authority["check"]()
    return load("native"), authority


def _transfer(opener, url, destination, entry, deadline, check):
    """One bounded stream; bad length/digest never becomes a staged shard."""
    digest = hashlib.sha256()
    size = 0
    request = urllib.request.Request(url, headers={"User-Agent": "granite-pinned-public-stage/1",
                                                 "Accept-Encoding": "identity"})
    check()
    with opener.open(request, timeout=min(60, max(1, deadline - time.monotonic()))) as response:
        declared = response.headers.get("Content-Length")
        if declared is not None and int(declared) != entry["size"]:
            raise ValueError("Public response does not have the pinned shard size")
        check()
        with destination.open("xb") as output:
            while True:
                check()
                if time.monotonic() >= deadline:
                    raise TimeoutError("Weight acquisition deadline exceeded")
                block = response.read(4 * 2**20)
                if not block:
                    break
                size += len(block)
                if size > entry["size"]:
                    raise ValueError("Public stream exceeds pinned size")
                check()
                output.write(block)
                digest.update(block)
            check()
            output.flush()
            os.fsync(output.fileno())
    if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError("Public shard length/SHA256 authentication failed")
    check()
    os.chmod(destination, 0o444)


def _claim_provision(authority, stage_pin, approval_pin, output):
    """Spend only provisioning identities; failed attempts never release claims."""
    check = authority["check"]
    approval = authority["approval"]
    ledger = Path(approval["paths"]["ledger"])
    check()
    try:
        ledger.mkdir(mode=0o700)
    except FileExistsError:
        pass
    if ledger.resolve(strict=True) != ledger:
        raise ValueError("Provisioning ledger must not contain symlink components")
    directory = os.open(ledger, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Provisioning ledger must be private and owned by this user")
        names = ("provision-design-" + hashlib.sha256(b"granite-calibration-v1").hexdigest(),
                 "provision-stage-" + stage_pin,
                 "provision-approval-" + approval_pin,
                 "provision-approval-id-" + hashlib.sha256(approval["approval_id"].encode("utf-8")).hexdigest())
        record = (json.dumps({"schema": "granite-provisioning-claim-v1",
                              "stage_sha256": stage_pin, "approval_sha256": approval_pin,
                              "approval_id": approval["approval_id"], "output": str(output)},
                             sort_keys=True, separators=(",", ":")) + "\n").encode()
        for name in names:
            check()
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o400, dir_fd=directory)
            try:
                os.fsync(directory)
                with os.fdopen(fd, "wb", closefd=False) as handle:
                    check()
                    handle.write(record)
                    handle.flush()
                    os.fsync(fd)
            finally:
                os.close(fd)
            os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def _acquisition_deadline(authority, seconds):
    """Bound even a blocking socket by the earlier local and approved deadline."""
    original_check = authority["check"]
    original_check()
    wall, mono = time.time(), time.monotonic()
    remaining = min(seconds, authority["max_seconds"], authority["deadline_epoch"] - wall)
    if not 0 < remaining <= seconds:
        raise TimeoutError("No approved acquisition time remains")
    wall_deadline = min(wall + seconds, authority["deadline_epoch"])
    mono_deadline = mono + remaining
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("Acquisition refuses to replace an existing process timer")
    def interrupted(signum, frame):
        raise TimeoutError("Hard approved acquisition deadline exceeded")
    def check():
        original_check()
        if time.time() >= wall_deadline or time.monotonic() >= mono_deadline:
            raise TimeoutError("Approved acquisition deadline exceeded")
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGALRM, signal.SIGTERM)}
    try:
        for sig in handlers:
            signal.signal(sig, interrupted)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield check, mono_deadline
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def stage_weights(stage, output, *, approval_path, expect_stage_sha256,
                  expect_approval_sha256, seconds=1740, opener=None):
    """Acquire only under the same immutable paid-host authority as calibration."""
    if type(seconds) is not int or not 1 <= seconds <= 1740:
        raise ValueError("Internal deadline must be 1..1740 seconds")
    native, authority = _authority(stage, output, approval_path,
                                   expect_stage_sha256, expect_approval_sha256)
    with _acquisition_deadline(authority, seconds) as (check, deadline):
        return _stage_weights(native, {**authority, "check": check}, stage, output,
                              expect_stage_sha256, expect_approval_sha256, deadline, check, opener)


def _stage_weights(native, authority, stage, output, stage_pin, approval_pin, deadline, check, opener):
    check()
    lock, _ = native.metadata(stage)
    target = Path(output).absolute()
    parent = target.parent
    if parent.resolve(strict=True) != parent or not parent.is_dir():
        raise ValueError("Output parent must be an existing non-symlink directory")
    if target.exists() or target.is_symlink():
        raise FileExistsError("Weight staging refuses an existing output path")
    required = sum(entry["size"] for entry in lock["weights"].values())
    if shutil.disk_usage(parent).free < required + max(2**30, required // 20):
        raise ValueError("Insufficient free disk for complete pinned checkpoint plus reserve")
    _claim_provision(authority, stage_pin, approval_pin, target)
    check()
    # No cookies, authentication handler, Hugging Face token, or implicit cache.
    opener = urllib.request.build_opener(_PublicHTTPS(check)) if opener is None else opener
    check()
    temporary = Path(tempfile.mkdtemp(prefix="." + target.name + ".partial-", dir=parent))
    published = False
    try:
        for name, entry in sorted(lock["weights"].items()):
            url = "https://huggingface.co/" + native.REPO + "/resolve/" + native.REVISION + "/" + name + "?download=true"
            _transfer(opener, url, temporary / name, entry, deadline, check)
        if target.exists() or target.is_symlink():
            raise FileExistsError("Output appeared during acquisition; refusing replacement")
        # Linux renameat2 RENAME_NOREPLACE is atomic even against a concurrent
        # empty-directory creation; ordinary os.rename would overwrite that path.
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        check()
        if renameat2(-100, os.fsencode(temporary), -100, os.fsencode(target), 1) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        published = True
        check()
        descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return {"schema": "granite-pinned-weight-acquisition-v1", "repo": native.REPO,
                "revision": native.REVISION, "output": str(target), "bytes": required,
                "weights": {name: {"sha256": entry["sha256"], "size": entry["size"]}
                            for name, entry in lock["weights"].items()}}
    finally:
        if not published:
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output", required=True, help="New, nonexistent local shard-only directory")
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--approval", required=True)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("--deadline-seconds", type=int, default=1740)
    args = parser.parse_args()
    if not 1 <= args.deadline_seconds <= 1740:
        parser.error("--deadline-seconds must be 1..1740")
    try:
        receipt = stage_weights(
            args.stage, args.output, approval_path=args.approval,
            expect_stage_sha256=args.freeze_sha256,
            expect_approval_sha256=args.approval_sha256, seconds=args.deadline_seconds)
    except (OSError, ValueError, RuntimeError, urllib.error.URLError) as exc:
        # Redirect URLs can contain signed public storage parameters: do not echo them.
        parser.exit(1, "Pinned weight acquisition failed (" + type(exc).__name__ + "); no incomplete output published.\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
