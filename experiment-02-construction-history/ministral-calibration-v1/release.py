#!/usr/bin/env python3
"""Offline, create-only calibration release and independently pinned installation.

Run this trusted controller copy to install; never bootstrap an unverified archive.
Verification authenticates the nine public members without a parent or model cache.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.machinery
import importlib.metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tarfile
import tempfile
from types import ModuleType

RUN_ID = "ministral-calibration-v1"
PARENT_ID = "ministral-full-transfer-v1"
PARENT_SHA256 = "993024dab4daa409ea281fe8cd53dd0227401541bbd196250d6c7fe0464185ad"
POLICY_SHA256 = "503cdb7642af867e4b19368a5751afaec7effa51968483d55d2c26acaf91f17d"
HF_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "f6fae9795746f63c9be8344932f01275f3c63734"
TRANSFORMERS_INIT_SHA256 = "9c2731469aaaa3d8448780ef0b9f87c254cde39193542018a3b6c9cd36f03501"
SOURCE_FILES = ("release.py", "weights.py", "backend.py", "checkpoint.py", "launch.sh")
DATA_FILES = ("plan.json", "weight-manifest.json", "runtime-policy.json")
FREEZE_PATH = RUN_ID + "/freeze.json"
PAYLOAD = tuple(RUN_ID + "/" + name for name in (*SOURCE_FILES, *DATA_FILES, "freeze.json"))
PUBLICATIONS = (*DATA_FILES, "handoff.tar.gz", "release-receipt.json", "freeze.json")
COUNTS = {"synthetic": 4, "longest": 2, "repeats": 2, "diagnostic_forwards": 8,
          "scientific_forwards": 0}
REQUIREMENTS = {"exact_context_identities": True, "finite_raw_A_B_logprobs": True,
                "maximum_raw_A_B_repeat_drift": 1e-5, "no_numerical_Qwen_comparison": True,
                "recheck_same_session_regime_and_gates_before_science": True,
                "remeasure_science_extrema": True, "study_row_preference_gate": False,
                "synthetic_switch_probability_per_case_at_least": 0.9}
SEQUENCE = [("synthetic", index) for index in range(4)] + [
    (kind, index) for kind in ("longest", "repeat") for index in range(2)]
MAX_MEMBER = 4 * 1024 * 1024
MAX_TOTAL = 16 * 1024 * 1024
MAX_ARCHIVE = 8 * 1024 * 1024
MAX_EXPANDED = MAX_TOTAL + 1024 * 1024
MAX_PARENT = 64 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")


def digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("An independently held lowercase SHA-256 is required")
    return value


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def constant(_):
        raise ValueError("Nonfinite JSON value")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def relative(name):
    if (not isinstance(name, str) or not name or "\\" in name or "\0" in name
            or PurePosixPath(name).is_absolute() or str(PurePosixPath(name)) != name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Unsafe relative path")
    return name


def safe(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink publication path is forbidden")
    return path


def _open(path, maximum=MAX_MEMBER):
    fd = os.open(safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 <= info.st_size <= maximum:
            raise ValueError("Expected bounded, single-link regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def read(path, maximum=MAX_MEMBER):
    with _open(path, maximum) as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("Release byte bound exceeded")
    return raw


def _dependency(path, maximum=MAX_MEMBER, *, source=False):
    """Authenticate stable pinned external files, including uv/cache hardlinks."""
    path = safe(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink < 1
                or not 0 <= before.st_size <= maximum):
            raise ValueError("Expected bounded regular dependency file")
        raw = stream.read(maximum + 1) if source else None
        checksum = sha(raw) if source else hashlib.file_digest(stream, "sha256").hexdigest()
        if source and len(raw) != before.st_size:
            raise ValueError("Dependency source size changed during reading")
        def fingerprint(info):
            return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
                    info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        expected = fingerprint(before)
        if (fingerprint(os.fstat(stream.fileno())) != expected
                or fingerprint(safe(path).stat(follow_symlinks=False)) != expected):
            raise ValueError("Authenticated dependency changed during hashing")
    return checksum, raw


def _dependency_sha(path, maximum=MAX_MEMBER):
    return _dependency(path, maximum)[0]


def mode(name):
    return 0o755 if name == RUN_ID + "/launch.sh" else 0o644


def sync(path):
    fd = os.open(safe(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create(path, raw, permissions=0o644):
    path = safe(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, permissions)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), permissions)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        sync(path.parent)
    except BaseException:
        path.unlink()
        raise


def _source_module(path, raw):
    """Execute these authenticated bytes, never a second read or a pyc."""
    name = "_ministral_calibration_" + Path(path).stem + "_" + sha(raw)
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def bootstrap(root, pin):
    """Self-contained stdlib bootstrap; entrypoints may copy this function verbatim.

    It authenticates release source BEFORE executing it. Calling an unauthenticated
    release module's verifier first is not a bootstrap. No module-cache lookup is
    used as evidence of authentication.
    """
    import hashlib
    import json
    import os
    from pathlib import Path
    import re
    import stat
    import sys
    from types import ModuleType
    if not isinstance(pin, str) or re.fullmatch(r"[0-9a-f]{64}", pin) is None:
        raise ValueError("Independent stage SHA-256 required")
    root = Path(os.path.abspath(root))
    stage = root / "ministral-calibration-v1"
    def get(path, limit):
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError("Symlink bootstrap path")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or not 0 <= info.st_size <= limit or stat.S_IMODE(info.st_mode) != 0o644):
                raise ValueError("Invalid bootstrap file")
            raw = stream.read(limit + 1)
            if len(raw) != info.st_size:
                raise ValueError("Bootstrap file changed")
            return raw
    seal = get(stage / "freeze.json", 4 * 1024 * 1024)
    if hashlib.sha256(seal).hexdigest() != pin:
        raise ValueError("Independent stage SHA-256 mismatch")
    freeze = json.loads(seal)
    entry = freeze["files"]["ministral-calibration-v1/release.py"]
    source = get(stage / "release.py", 4 * 1024 * 1024)
    if (entry["mode"] != 0o644 or entry["size"] != len(source)
            or hashlib.sha256(source).hexdigest() != entry["sha256"]):
        raise ValueError("Release source authentication failed before execution")
    name = "_ministral_calibration_bootstrap_" + pin
    module = ModuleType(name)
    module.__file__ = str(stage / "release.py")
    module.__package__ = ""
    sys.modules[name] = module
    try:
        exec(compile(source, module.__file__, "exec", dont_inherit=True), module.__dict__)
        module.verify_payload(root, pin)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _validate_freeze(raw, pin):
    if sha(raw) != digest(pin):
        raise ValueError("Independent stage SHA-256 mismatch")
    freeze = loads(raw)
    keys = {"schema", "run_id", "parent_sha256", "counts", "files", "external_dependencies_sha256",
            "external_libraries", "tokenizer", "runtime_policy_sha256", "scientific_forwards",
            "paid_execution_authorized", "inference_performed"}
    if (not isinstance(freeze, dict) or set(freeze) != keys
            or freeze["schema"] != RUN_ID + "-freeze-v1" or freeze["run_id"] != RUN_ID
            or freeze["parent_sha256"] != PARENT_SHA256 or json_bytes(freeze["counts"]) != json_bytes(COUNTS)
            or freeze["external_dependencies_sha256"] != {}
            or freeze["runtime_policy_sha256"] != POLICY_SHA256
            or type(freeze["scientific_forwards"]) is not int or freeze["scientific_forwards"] != 0
            or freeze["paid_execution_authorized"] is not False or freeze["inference_performed"] is not False):
        raise ValueError("Wrong release schema, parent, scope or policy")
    files = freeze["files"]
    if not isinstance(files, dict) or set(files) != set(PAYLOAD) - {FREEZE_PATH}:
        raise ValueError("Freeze must bind exactly eight non-seal public members")
    total = len(raw)
    for name, entry in files.items():
        if (not isinstance(entry, dict) or set(entry) != {"sha256", "size", "mode"}
                or type(entry["size"]) is not int or not 0 <= entry["size"] <= MAX_MEMBER
                or type(entry["mode"]) is not int or entry["mode"] != mode(name)):
            raise ValueError("Invalid member byte/mode binding")
        digest(entry["sha256"])
        total += entry["size"]
    if (files[RUN_ID + "/runtime-policy.json"]["sha256"] != POLICY_SHA256
            or total > MAX_TOTAL or json_bytes(freeze) != raw):
        raise ValueError("Noncanonical or oversized freeze, or foreign runtime policy")
    return freeze


def validate_plan(plan):
    if (not isinstance(plan, dict) or set(plan) != {"schema", "parent_sha256", "cases", "requirements", "scientific_forwards"}
            or plan["schema"] != RUN_ID + "-plan-v1" or plan["parent_sha256"] != PARENT_SHA256
            or json_bytes(plan["requirements"]) != json_bytes(REQUIREMENTS) or type(plan["scientific_forwards"]) is not int
            or plan["scientific_forwards"] != 0 or not isinstance(plan["cases"], list)
            or len(plan["cases"]) != 8):
        raise ValueError("Wrong eight-diagnostic-only plan")
    cases = plan["cases"]
    for case, (kind, index) in zip(cases, SEQUENCE):
        if (not isinstance(case, dict) or set(case) != {"kind", "source_index", "row"}
                or case["kind"] != kind or type(case["source_index"]) is not int
                or case["source_index"] != index or not isinstance(case["row"], dict)):
            raise ValueError("Wrong case order or per-group source index")
        row = case["row"]
        if not isinstance(row.get("text"), str) or sha(row["text"].encode()) != row.get("prompt_sha256"):
            raise ValueError("Diagnostic prompt bytes differ")
        if kind == "synthetic":
            layout, order, switch = [("AB", "cur_first", "B"), ("AB", "alt_first", "A"),
                                     ("BA", "cur_first", "A"), ("BA", "alt_first", "B")][index]
            if (row.get("problem_id") != "synthetic-add-one" or row.get("label_layout") != layout
                    or row.get("order") != order or row.get("expected_switch_letter") != switch
                    or row.get("scientific") is not False or row.get("minimum_conditional_switch_probability") != 0.9):
                raise ValueError("Wrong synthetic Add-one case")
        elif (row.get("problem_id"), row.get("b_id"), row.get("condition"), row.get("label_layout"),
              row.get("order"), row.get("n_tokens")) != (
                  "3411", "s16", "neutral_full", "BA", ("cur_first", "alt_first")[index], 14330):
            raise ValueError("Wrong actual longest-context identity")
    if cases[6]["row"] != cases[4]["row"] or cases[7]["row"] != cases[5]["row"]:
        raise ValueError("Repeat rows must be unchanged exact longest rows")
    return plan


def _validate_data(freeze, policy_raw, plan_raw):
    if sha(policy_raw) != POLICY_SHA256:
        raise ValueError("Runtime policy is not byte-identical authenticated parent compatibility")
    policy = loads(policy_raw)
    if (freeze["external_libraries"] != policy["runtime"] or freeze["tokenizer"] != policy["tokenizer"]
            or policy["model"]["hf_id"] != HF_ID or policy["model"]["revision"] != REVISION):
        raise ValueError("Quoted external runtime/tokenizer policy differs")
    validate_plan(loads(plan_raw))


def _validate_contents(contents, pin):
    if set(contents) != set(PAYLOAD):
        raise ValueError("Release contains a forbidden or missing member")
    freeze = _validate_freeze(contents[FREEZE_PATH], pin)
    for name, entry in freeze["files"].items():
        raw = contents[name]
        if len(raw) != entry["size"] or sha(raw) != entry["sha256"]:
            raise ValueError("Payload differs from frozen bytes")
    _validate_data(freeze, contents[RUN_ID + "/runtime-policy.json"], contents[RUN_ID + "/plan.json"])
    return freeze


def verify_payload(root, pin):
    """Authenticate portable bytes/modes; never inspect runtime/cache or change env."""
    root = safe(root)
    freeze = _validate_freeze(read(root / FREEZE_PATH), pin)
    data = {}
    for name, entry in freeze["files"].items():
        with _open(root / relative(name)) as stream:
            info = os.fstat(stream.fileno())
            raw = stream.read(MAX_MEMBER + 1)
            if (len(raw) != entry["size"] or stat.S_IMODE(info.st_mode) != mode(name)
                    or sha(raw) != entry["sha256"]):
                raise ValueError("Installed payload bytes or mode differ")
            if name in (RUN_ID + "/runtime-policy.json", RUN_ID + "/plan.json"):
                data[name] = raw
    if stat.S_IMODE((root / FREEZE_PATH).stat().st_mode) != 0o644:
        raise ValueError("Freeze mode differs")
    _validate_data(freeze, data[RUN_ID + "/runtime-policy.json"], data[RUN_ID + "/plan.json"])
    return freeze


def auth_module(root, pin, name):
    """Independently check sibling bytes against the pinned seal before execution."""
    if name not in ("weights.py", "backend.py", "checkpoint.py", "launch.sh"):
        raise ValueError("Only a named public sibling module can be loaded")
    freeze = verify_payload(root, pin)
    path = safe(Path(root) / RUN_ID / name)
    raw = read(path)
    entry = freeze["files"][RUN_ID + "/" + name]
    if (sha(raw) != entry["sha256"] or len(raw) != entry["size"]
            or stat.S_IMODE(path.stat().st_mode) != entry["mode"]):
        raise ValueError("Sibling changed before authenticated execution")
    return _source_module(path, raw)


def install_cpu_guard():
    """Explicit, repeatable CPU-only veto; intentional existing None is valid."""
    present = {name: module for name, module in tuple(sys.modules.items())
               if name == "torch" or name.startswith("torch.")}
    if present and not (set(present) == {"torch"} and present["torch"] is None):
        raise ValueError("CPU-only work requires no real torch modules")
    sys.modules["torch"] = None


def _generated_torch_namespace(name, module, package_root):
    suffix, class_name = {"torch.ops": ("_ops", "_Ops"),
                          "torch.classes": ("_classes", "_Classes")}[name]
    parent = sys.modules.get("torch")
    implementation = sys.modules.get("torch." + suffix)
    definition = vars(implementation) if implementation is not None else {}
    namespace = vars(module)
    source = (package_root / (suffix + ".py")).resolve(strict=True)
    spec = definition.get("__spec__")
    if (parent is None or vars(parent).get(name.split(".")[1]) is not module
            or type(module) is not definition.get(class_name) or type(module).__module__ != "torch." + suffix
            or namespace.get("__name__") != name or namespace.get("__spec__") is not None
            or namespace.get("__file__") is not None or not definition.get("__file__")
            or spec is None or not spec.origin or Path(spec.origin).resolve(strict=True) != source
            or Path(definition["__file__"]).resolve(strict=True) != source):
        raise ValueError("Generated torch namespace has foreign provenance")


def _dynamic_runtime_namespace(name, module, package_root):
    """Bind generated modules through native owners, source wrappers or parents."""
    from types import BuiltinFunctionType, FunctionType
    namespace = vars(module)
    if name.startswith("torch._C.") and type(module) is ModuleType:
        exports = [value for key, value in namespace.items() if not key.startswith("__")]
        core = sys.modules.get("torch._C")
        owner = vars(core) if core is not None else {}
        source, spec = owner.get("__file__"), owner.get("__spec__")
        if (namespace.get("__name__") == name and exports and source and spec is not None and spec.origin
                and Path(source).resolve(strict=True).is_relative_to(package_root)
                and Path(spec.origin).resolve(strict=True) == Path(source).resolve(strict=True)
                and all(type(value) is BuiltinFunctionType and value.__self__ is module
                        and value.__module__ == name for value in exports)):
            return
    # PropModule wrappers retain their original source module, but upstream can
    # intentionally leave them unbound on the parent package.
    wrapped = namespace.get("m")
    if type(wrapped) is ModuleType:
        original = vars(wrapped)
        source, spec = original.get("__file__"), original.get("__spec__")
        cls = type(module)
        constructor = vars(cls).get("__init__")
        if (original.get("__name__") == name and cls.__module__ == name
                and original.get(cls.__name__) is cls and source and spec is not None and spec.origin
                and Path(source).resolve(strict=True).is_relative_to(package_root)
                and Path(spec.origin).resolve(strict=True) == Path(source).resolve(strict=True)
                and type(constructor) is FunctionType and constructor.__globals__ is original
                and Path(constructor.__code__.co_filename).resolve(strict=True) == Path(source).resolve(strict=True)):
            return
    child = module
    while "." in name:
        parent_name, attribute = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is None or vars(parent).get(attribute) is not child:
            raise ValueError("Generated runtime namespace has foreign identity")
        namespace = vars(parent)
        source, spec = namespace.get("__file__"), namespace.get("__spec__")
        if source:
            resolved = Path(source).resolve(strict=True)
            if (not resolved.is_relative_to(package_root) or spec is None or not spec.origin
                    or Path(spec.origin).resolve(strict=True) != resolved):
                raise ValueError("Generated runtime parent has foreign provenance")
            return
        child, name = parent, parent_name
    raise ValueError("Generated runtime namespace has no authenticated parent")


def _transformers_alias_codes(origin):
    """Compile, but never execute, the independently pinned upstream alias factory."""
    from types import CodeType
    checksum, source = _dependency(origin, source=True)
    if checksum != TRANSFORMERS_INIT_SHA256:
        raise ValueError("Transformers bootstrap/alias factory source differs")
    codes = {}
    def collect(code):
        for value in code.co_consts:
            if isinstance(value, CodeType):
                codes.setdefault(value.co_qualname, []).append(value)
                collect(value)
    collect(compile(source, str(origin), "exec", dont_inherit=True))
    return codes


def _transformers_alias(name, module, origin, codes):
    """Authenticate upstream sys.modules-only aliases without importing targets."""
    from types import FunctionType
    legacy = {"transformers.tokenization_utils_fast": ".tokenization_utils_tokenizers",
              "transformers.tokenization_utils": ".tokenization_utils_sentencepiece",
              "transformers.image_processing_utils_fast": ".image_processing_backends"}
    target = legacy.get(name)
    if target is None:
        if re.fullmatch(r"transformers\.models\.[a-zA-Z0-9_]+\.image_processing_[a-zA-Z0-9_]+_fast", name) is None:
            raise ValueError("Unknown fileless Transformers module")
        target = "." + name.removeprefix("transformers.").removesuffix("_fast")
        if not safe(origin.parent / (target[1:].replace(".", "/") + ".py")).is_file():
            raise ValueError("Transformers alias target is not installed upstream source")
    namespace = vars(module)
    if (type(module) is not ModuleType or namespace.get("__name__") != name
            or namespace.get("__doc__") != f"Alias module for backward compatibility with `{target}`."
            or any(namespace.get(key) is not None for key in ("__file__", "__spec__", "__loader__", "__package__"))):
        raise ValueError("Transformers alias module metadata differs")
    getter, directory = namespace.get("__getattr__"), namespace.get("__dir__")
    if type(getter) is not FunctionType or type(directory) is not FunctionType:
        raise ValueError("Transformers alias handlers are not upstream functions")
    globals_ = getter.__globals__
    spec = globals_.get("__spec__")
    if (directory.__globals__ is not globals_ or globals_.get("__name__") != "transformers"
            or not globals_.get("__file__") or Path(globals_["__file__"]).resolve(strict=True) != origin
            or spec is None or not spec.origin or Path(spec.origin).resolve(strict=True) != origin
            or globals_.get("importlib") is not importlib or globals_.get("sys") is not sys):
        raise ValueError("Transformers alias factory globals have foreign provenance")
    def function(fn, qualname, *, arguments=None):
        if (type(fn) is not FunctionType or fn.__globals__ is not globals_
                or fn.__module__ != "transformers" or fn.__code__ not in codes.get(qualname, ())
                or (arguments is not None and fn.__code__.co_argcount != arguments)):
            raise ValueError("Transformers alias handler/factory code differs")
        return dict(zip(fn.__code__.co_freevars, (cell.cell_contents for cell in fn.__closure__ or ())))
    function(globals_.get("_create_module_alias"), "_create_module_alias")
    function(globals_.get("getattr_factory"), "getattr_factory")
    closed = function(directory, "_create_module_alias.<locals>.<lambda>", arguments=0)
    if set(closed) != {"_get_target"}:
        raise ValueError("Transformers alias directory closure differs")
    get_target = closed["_get_target"]
    if function(get_target, "_create_module_alias.<locals>._get_target") != {"target": target}:
        raise ValueError("Transformers alias target closure differs")
    if name in legacy:
        if function(getter, "_create_module_alias.<locals>.<lambda>", arguments=1) != {"_get_target": get_target}:
            raise ValueError("Transformers alias getter closure differs")
    elif function(getter, "getattr_factory.<locals>._getattr") != {"target": target}:
        raise ValueError("Transformers image alias target closure differs")


def verify_runtime(policy):
    """Check metadata, source pins and already loaded identities; never import torch."""
    runtime = policy["runtime"]
    if sys.version.split()[0] != runtime["python"]:
        raise ValueError("Interpreter differs from authenticated runtime policy")
    packages = {"torch": "torch", "transformers": "transformers", "tokenizers": "tokenizers",
                "safetensors": "safetensors", "huggingface-hub": "huggingface_hub", "numpy": "numpy"}
    prefix = Path(sys.prefix).resolve(strict=True)
    roots = {}
    for distribution, expected in runtime["versions"].items():
        if distribution not in packages or importlib.metadata.version(distribution) != expected:
            raise ValueError("Runtime distribution/version differs")
        package = packages[distribution]
        dist = importlib.metadata.distribution(distribution)
        origin = Path(dist.locate_file(package + "/__init__.py")).resolve(strict=True)
        spec = importlib.machinery.PathFinder.find_spec(package, sys.path)
        if (not origin.is_relative_to(prefix) or spec is None or not spec.origin
                or Path(spec.origin).resolve(strict=True) != origin):
            raise ValueError("Runtime package is shadowed or outside the active environment")
        roots[package] = origin.parent
        alias_codes = None
        for name, module in tuple(sys.modules.items()):
            if name != package and not name.startswith(package + "."):
                continue
            if package == "torch" and name == "torch" and module is None:
                if any(key.startswith("torch.") for key in sys.modules):
                    raise ValueError("CPU veto has real torch children")
                continue
            if module is None:
                continue
            if package == "torch" and name.startswith("torch._C."):
                _dynamic_runtime_namespace(name, module, origin.parent)
                continue
            if package == "torch" and name in ("torch.ops", "torch.classes"):
                _generated_torch_namespace(name, module, origin.parent)
                continue
            namespace = vars(module)
            source = namespace.get("__file__")
            loaded_spec = namespace.get("__spec__")
            if source:
                resolved = Path(source).resolve(strict=True)
                if (not resolved.is_relative_to(origin.parent) or loaded_spec is None
                        or not loaded_spec.origin or Path(loaded_spec.origin).resolve(strict=True) != resolved):
                    raise ValueError("Already imported runtime has foreign provenance")
            elif loaded_spec is not None and loaded_spec.submodule_search_locations is not None:
                if any(not Path(path).resolve(strict=True).is_relative_to(origin.parent)
                       for path in loaded_spec.submodule_search_locations):
                    raise ValueError("Runtime namespace search path has foreign provenance")
            elif package == "transformers":
                if alias_codes is None:
                    alias_codes = _transformers_alias_codes(origin)
                _transformers_alias(name, module, origin, alias_codes)
            else:
                _dynamic_runtime_namespace(name, module, origin.parent)
    for name, expected in runtime["sources_sha256"].items():
        if _dependency_sha(roots["transformers"] / relative(name)) != digest(expected):
            raise ValueError("Installed Transformers source differs from audited code")


def metadata_paths(policy):
    """Return authenticated regular endpoints for copied, Git and shared-Xet metadata."""
    model = policy["model"]
    if model["hf_id"] != HF_ID or model["revision"] != REVISION:
        raise ValueError("Foreign model metadata policy")
    xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.environ.get("HF_HOME", xdg / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))
    cache = cache.expanduser().resolve(strict=True)
    repository = cache / ("models--" + HF_ID.replace("/", "--"))
    snapshot = repository / "snapshots" / REVISION
    pins = dict(policy["tokenizer"]["files"])
    pins.update({"config.json": model["config_sha256"], "model.safetensors.index.json": model["index_sha256"]})
    paths = {}
    for name in pins:
        relative(name)
        if "/" in name:
            raise ValueError("Metadata filename must be a snapshot basename")
        path = (snapshot / name).resolve(strict=True)
        git_blob = (path.parent == repository / "blobs"
                    and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", path.name) is not None)
        shared_blob = (path.parent.parent == cache / "blobs"
                       and HEX.fullmatch(path.name) is not None and path.parent.name == path.name[:2])
        if path != snapshot / name and not git_blob and not shared_blob:
            raise ValueError("Cached metadata escapes approved snapshot/Git/shared-Xet layout")
        # load_freeze already checked the exact manifest-derived link topology.
        # Re-authenticate these resolved bytes before handing a symlink-free path
        # to checkpoint; Xet object names are not content SHA-256s.
        if _dependency_sha(path, MAX_PARENT) != digest(pins[name]):
            raise ValueError("Resolved metadata bytes differ from authenticated policy")
        paths[name] = path
    return paths


def load_freeze(root, pin):
    """Authenticate payload, active runtime and metadata without modifying torch/env."""
    freeze = verify_payload(root, pin)
    policy_raw = read(Path(root) / RUN_ID / "runtime-policy.json")
    manifest_raw = read(Path(root) / RUN_ID / "weight-manifest.json")
    for name, raw in (("runtime-policy.json", policy_raw), ("weight-manifest.json", manifest_raw)):
        entry = freeze["files"][RUN_ID + "/" + name]
        if sha(raw) != entry["sha256"] or len(raw) != entry["size"]:
            raise ValueError("Data changed after payload authentication")
    policy = loads(policy_raw)
    verify_runtime(policy)
    weights = auth_module(root, pin, "weights.py")
    weights.check_metadata(loads(manifest_raw), policy)
    return freeze


def _parent_inputs(root):
    parent = safe(Path(root) / PARENT_ID)
    raw = read(parent / "freeze.json")
    if sha(raw) != PARENT_SHA256:
        raise ValueError("Parent freeze independent SHA-256 mismatch")
    freeze = loads(raw)
    if freeze["run_id"] != PARENT_ID or freeze["schema"] != PARENT_ID + "-freeze-v1":
        raise ValueError("Wrong parent stage")
    def member(name, maximum=MAX_MEMBER):
        entry = freeze["files"][name]
        raw = read(parent / name, maximum)
        if (sha(raw) != entry["sha256"] or len(raw) != entry["size"]
                or stat.S_IMODE((parent / name).stat().st_mode) != entry["mode"]):
            raise ValueError("Authenticated primary parent input changed")
        return raw
    audit_raw = member("audit.json")
    policy_raw = member("compatibility.json")
    if sha(policy_raw) != POLICY_SHA256:
        raise ValueError("Parent compatibility is not approved policy")
    audit = loads(audit_raw)
    policy = loads(policy_raw)
    diagnostic = audit["diagnostic_plan"]
    if (audit["run_id"] != PARENT_ID or audit["schema"] != PARENT_ID + "-audit-v1"
            or audit["compatibility_sha256"] != POLICY_SHA256
            or audit["n_contexts"] != 1008 or audit["max_tokens"] != 14330
            or json_bytes(diagnostic["requirements"]) != json_bytes(REQUIREMENTS) or diagnostic["n_forwards"] != 8
            or [(step["kind"], step["index"]) for step in diagnostic["sequence"]] != SEQUENCE
            or len(diagnostic["synthetic"]) != 4 or len(diagnostic["longest"]) != 2
            or len(diagnostic["repeats"]) != 2 or diagnostic["scientific"] is not False):
        raise ValueError("Primary audit diagnostic policy differs")
    # Parse once while authenticating all bytes; retain only each order's maximum.
    selected = {}
    count = size = 0
    checksum = hashlib.sha256()
    with _open(parent / "contexts.jsonl", MAX_PARENT) as stream:
        info = os.fstat(stream.fileno())
        for line in stream:
            size += len(line)
            checksum.update(line)
            row = loads(line)
            if (type(row.get("n_tokens")) is not int or row["n_tokens"] <= 0
                    or row.get("order") not in ("cur_first", "alt_first")
                    or row.get("frozen_traversal_index") != count or row.get("scientific") is not True):
                raise ValueError("Wrong parent context traversal or token metadata")
            order = row["order"]
            # Strict greater preserves the earliest frozen traversal on ties.
            if order not in selected or row["n_tokens"] > selected[order]["n_tokens"]:
                selected[order] = row
            count += 1
        entry = freeze["files"]["contexts.jsonl"]
        if (checksum.hexdigest() != entry["sha256"] or size != entry["size"]
                or info.st_size != size or stat.S_IMODE(info.st_mode) != entry["mode"]
                or count != audit["n_contexts"]):
            raise ValueError("Public contexts differ from parent byte seal")
    longest = [selected[order] for order in ("cur_first", "alt_first")]
    identity = ("problem_id", "b_id", "condition", "label_layout", "order", "n_tokens",
                "frozen_traversal_index", "prompt_sha256")
    for index, row in enumerate(longest):
        for group, kind in (("longest", "longest_science_identity"), ("repeats", "repeat_longest_identity")):
            reference = diagnostic[group][index]
            if (any(reference[key] != row[key] for key in identity)
                    or reference["scientific"] is not False or reference["diagnostic_kind"] != kind
                    or (group == "repeats" and reference["repeat_of"] != index + 4)):
                raise ValueError("Independently selected longest identity differs from primary audit")
    groups = {"synthetic": diagnostic["synthetic"], "longest": longest, "repeat": longest}
    plan = {"schema": RUN_ID + "-plan-v1", "parent_sha256": PARENT_SHA256,
            "cases": [{"kind": kind, "source_index": index, "row": groups[kind][index]}
                      for kind, index in SEQUENCE],
            "requirements": diagnostic["requirements"], "scientific_forwards": 0}
    validate_plan(plan)
    return plan, policy_raw, policy


def bundle(contents):
    target = io.BytesIO()
    with gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0, compresslevel=9) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, raw in sorted(contents.items()):
                member = tarfile.TarInfo(name)
                member.size, member.mode, member.mtime = len(raw), mode(name), 0
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                archive.addfile(member, io.BytesIO(raw))
    return target.getvalue()


def inspect_archive(archive_path, *, expected_stage_sha256, expected_archive_sha256):
    """Authenticate the entire bounded archive before any filesystem mutation/code."""
    raw = read(archive_path, MAX_ARCHIVE)
    if sha(raw) != digest(expected_archive_sha256):
        raise ValueError("Independent archive SHA-256 mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as compressed:
        expanded = compressed.read(MAX_EXPANDED + 1)
    if len(expanded) > MAX_EXPANDED:
        raise ValueError("Archive decompression exceeds byte bound")
    contents, total = {}, 0
    with tarfile.open(fileobj=io.BytesIO(expanded), mode="r:") as archive:
        for member in archive:
            relative(member.name)
            if (member.name not in PAYLOAD or member.name in contents or member.type != tarfile.REGTYPE
                    or member.linkname or member.pax_headers or member.issparse()
                    or not 0 <= member.size <= MAX_MEMBER or member.mode != mode(member.name)
                    or member.uid or member.gid or member.uname or member.gname or member.mtime):
                raise ValueError("Unapproved archive member")
            total += member.size
            if total > MAX_TOTAL:
                raise ValueError("Archive total byte bound exceeded")
            with archive.extractfile(member) as stream:
                contents[member.name] = stream.read(member.size + 1)
            if len(contents[member.name]) != member.size:
                raise ValueError("Truncated archive member")
    freeze = _validate_contents(contents, expected_stage_sha256)
    if bundle(contents) != raw:
        raise ValueError("Noncanonical deterministic archive encoding")
    return freeze, contents


def _publish(target, entries, *, new_stage):
    """Freeze is the final commit marker; rollback removes only our new writes."""
    created = []
    made_stage = False
    try:
        if new_stage:
            target.mkdir(mode=0o755)
            made_stage = True
            target.chmod(0o755)
            sync(target.parent)
        for name, raw in entries:
            path = target / name
            create(path, raw, mode(RUN_ID + "/" + name))
            created.append(path)
    except BaseException:
        for path in reversed(created):
            path.unlink()
        if made_stage:
            target.rmdir()
        sync(target.parent)
        raise


def prepare(root, *, output_root=None):
    """Controller-only preparation; no real tensors, GPU, network or publication reuse."""
    root = safe(root)
    source_stage = safe(root / RUN_ID)
    if not source_stage.is_dir():
        raise ValueError("Controller stage sources required")
    if output_root is None:
        target = source_stage
        if any(os.path.lexists(target / name) for name in PUBLICATIONS):
            raise FileExistsError("Create-only preparation refuses existing or partial publication")
    else:
        output_root = safe(output_root)
        if not output_root.is_dir() or any(output_root.iterdir()):
            raise ValueError("Output root must already exist and be empty")
        if output_root in (root, source_stage):
            raise ValueError("Mirror must not be controller/source root")
        target = output_root / RUN_ID
    install_cpu_guard()
    plan, policy_raw, policy = _parent_inputs(root)
    verify_runtime(policy)
    sources = {RUN_ID + "/" + name: read(source_stage / name) for name in SOURCE_FILES}
    if any(stat.S_IMODE((source_stage / name).stat().st_mode) != mode(RUN_ID + "/" + name)
           for name in SOURCE_FILES):
        raise ValueError("Source modes must match public payload")
    weights = _source_module(source_stage / "weights.py", sources[RUN_ID + "/weights.py"])
    manifest = weights.build_manifest()
    weights.check_metadata(manifest, policy)
    contents = dict(sources)
    contents.update({RUN_ID + "/plan.json": json_bytes(plan), RUN_ID + "/weight-manifest.json": json_bytes(manifest),
                     RUN_ID + "/runtime-policy.json": policy_raw})
    freeze = {"schema": RUN_ID + "-freeze-v1", "run_id": RUN_ID, "parent_sha256": PARENT_SHA256,
              "counts": dict(COUNTS), "external_dependencies_sha256": {},
              "external_libraries": policy["runtime"], "tokenizer": policy["tokenizer"],
              "runtime_policy_sha256": POLICY_SHA256, "scientific_forwards": 0,
              "paid_execution_authorized": False, "inference_performed": False,
              "files": {name: {"sha256": sha(raw), "size": len(raw), "mode": mode(name)}
                        for name, raw in sorted(contents.items())}}
    freeze_raw = json_bytes(freeze)
    pin = sha(freeze_raw)
    contents[FREEZE_PATH] = freeze_raw
    _validate_contents(contents, pin)
    # The real tokenizer checks every physical case in an isolated disposable copy.
    # Only the five controller-owned sources are executed, never parent data/code.
    with tempfile.TemporaryDirectory(prefix=".ministral-release-", dir=source_stage) as directory:
        work = Path(directory)
        (work / RUN_ID).mkdir()
        for name, raw in contents.items():
            create(work / name, raw, mode(name))
        checkpoint = auth_module(work, pin, "checkpoint.py")
        checkpoint.check(work, pin)
    archive = bundle(contents)
    if len(archive) > MAX_ARCHIVE:
        raise ValueError("Archive byte bound exceeded")
    receipt = {"schema": RUN_ID + "-release-receipt-v1", "stage_sha256": pin,
               "archive_sha256": sha(archive), "external_bootstrap_source_sha256": sha(sources[RUN_ID + "/release.py"]),
               "payload_members": 9, "parent_sha256": PARENT_SHA256, "scientific_forwards": 0,
               "paid_execution_authorized": False, "inference_performed": False}
    # Captured parent bytes were authenticated before deriving the plan; bind the
    # controller source snapshot again before committing the release.
    for name, raw in sources.items():
        if read(root / name) != raw or stat.S_IMODE((root / name).stat().st_mode) != mode(name):
            raise ValueError("Source changed during preparation")
    entries = []
    if output_root is not None:
        if any(output_root.iterdir()):
            raise FileExistsError("Mirror changed during preparation")
        entries.extend((name, contents[RUN_ID + "/" + name]) for name in SOURCE_FILES)
    elif any(os.path.lexists(target / name) for name in PUBLICATIONS):
        raise FileExistsError("Publication appeared during preparation")
    entries.extend((name, contents[RUN_ID + "/" + name]) for name in DATA_FILES)
    entries.extend((("handoff.tar.gz", archive), ("release-receipt.json", json_bytes(receipt)),
                    ("freeze.json", freeze_raw)))
    _publish(target, entries, new_stage=output_root is not None)
    return receipt


def install(root, archive_path, *, expected_stage_sha256, expected_archive_sha256):
    """Trusted separate installer: authenticate first; never execute archive code."""
    root = safe(root)
    if not root.is_dir():
        raise ValueError("Install requires existing public root")
    _, contents = inspect_archive(archive_path, expected_stage_sha256=expected_stage_sha256,
                                  expected_archive_sha256=expected_archive_sha256)
    target = safe(root / RUN_ID)
    if os.path.lexists(target):
        raise FileExistsError("Create-only install refuses any existing stage, complete or partial")
    entries = [(Path(name).name, contents[name]) for name in sorted(contents) if name != FREEZE_PATH]
    entries.append(("freeze.json", contents[FREEZE_PATH]))
    _publish(target, entries, new_stage=True)
    return {"installed": True, "stage_sha256": expected_stage_sha256, "archive_sha256": expected_archive_sha256,
            "created_files": len(PAYLOAD), "paid_execution_authorized": False, "scientific_forwards": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--install", metavar="ARCHIVE", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parent.parent)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--expect-stage-sha256")
    parser.add_argument("--expect-archive-sha256")
    args = parser.parse_args(argv)
    prepare_mode = not args.verify and args.install is None
    if prepare_mode and (args.expect_stage_sha256 is not None or args.expect_archive_sha256 is not None):
        parser.error("--prepare creates pins; it does not accept replacement pins")
    if not prepare_mode and args.expect_stage_sha256 is None:
        parser.error("--verify/--install requires --expect-stage-sha256")
    if args.install is not None and args.expect_archive_sha256 is None:
        parser.error("--install requires --expect-archive-sha256")
    if args.install is None and args.expect_archive_sha256 is not None:
        parser.error("--expect-archive-sha256 applies only to --install")
    if args.output_root is not None and not prepare_mode:
        parser.error("--output-root applies only to --prepare")
    try:
        if prepare_mode:
            result = prepare(args.root, output_root=args.output_root)
        elif args.install is not None:
            result = install(args.root, args.install, expected_stage_sha256=args.expect_stage_sha256,
                             expected_archive_sha256=args.expect_archive_sha256)
        else:
            freeze = verify_payload(args.root, args.expect_stage_sha256)
            result = {"verified": True, "stage_sha256": args.expect_stage_sha256, "counts": freeze["counts"],
                      "portable_payload_only": True, "runtime_verified": False, "paid_execution_authorized": False}
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError,
            importlib.metadata.PackageNotFoundError):
        parser.exit(2, f"{parser.prog}: integrity or publication refused; no execution authorized\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
