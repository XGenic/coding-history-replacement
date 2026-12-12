"""Offline, batch-one Qwen bf16/int8 scoring without full-sequence logits.

``Scorer`` callers own GPU exclusivity (the GPU tests acquire the shared lock).
``score_contexts`` acquires that lock itself and frees the model before releasing
it. Span tokens overlap the supplied half-open character intervals, are deduped
within each named span, and exclude token zero, which has no causal predecessor.
Empty/unpredictable spans have ``mean_nll=None`` and perplexity ``None``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import gc
import inspect
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Literal
import warnings

from . import chat, common
from .common import JsonlAppender, create_json, gpu_lock, runs_dir, sha256_text
from .thermal import ThermalGuard


LOGGER = logging.getLogger(__name__)
GPU_LOCK = common.GPU_LOCK_PATH
CONDITIONS = ("a", "b", "c", "d", "dprime")
SCORER_VERSION = "fp32-head-v2"
HEAD_DTYPE = "torch.float32"
Precision = Literal["bf16", "int8"]


def _gpu_name(device: Any = None) -> str | None:
    import torch

    return torch.cuda.get_device_name(device) if torch.cuda.is_available() else None


def _package_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


@dataclass(frozen=True)
class ScoreResult:
    logprob: dict[str, float]
    n_tokens: int
    span_nll: dict[str, dict[str, int | float | None]]


def letter_token_ids(letters: tuple[str, str] = ("A", "B")) -> dict[str, int]:
    """Assert that each answer is exactly one token after the real chat suffix."""
    messages = [{"role": "user", "content": "Reply with a single letter: A or B."}]
    prompt = chat.render("qwen", messages, add_generation_prompt=True)
    prefix = chat.encode("qwen", prompt)
    suffix = prompt[prompt.rfind("<|im_start|>assistant"):]
    LOGGER.info("Qwen generation prompt ends with %r", suffix)
    if len(letters) != 2 or len(set(letters)) != 2:
        raise ValueError("Exactly two distinct answer letters are required")
    result = {}
    for letter in letters:
        ids = chat.encode("qwen", prompt + letter)
        if len(ids) != len(prefix) + 1 or ids[:-1] != prefix:
            raise ValueError(f"Answer {letter!r} is not a single appended generation token")
        result[letter] = ids[-1]
    return result


def span_token_indices(
    text: str,
    spans: Mapping[str, Sequence[Sequence[int]]],
) -> tuple[list[int], dict[str, list[int]]]:
    """Return chat-identical ids and predictable token indices for char spans.

    Including boundary-overlapping tokens avoids silently discarding characters
    when a span boundary falls inside a BPE token. Duplicate/overlapping ranges
    in one named span never count the same token twice.
    """
    tokenizer = chat.load_tokenizer("qwen")
    if not tokenizer.is_fast:
        raise ValueError("Span scoring requires a fast tokenizer with offset mappings")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = chat.encode("qwen", text)
    if encoded["input_ids"] != ids:
        raise ValueError("Offset-mapping tokenization differs from chat.encode('qwen', text)")
    offsets = encoded["offset_mapping"]
    if len(offsets) != len(ids):
        raise ValueError("Offset mapping and token-id lengths differ")
    mapped = {}
    for name, ranges in spans.items():
        checked = []
        for interval in ranges:
            if len(interval) != 2:
                raise ValueError(f"Invalid character span for {name!r}: {interval!r}")
            start, end = interval
            if (
                not isinstance(start, int) or not isinstance(end, int)
                or not 0 <= start <= end <= len(text)
            ):
                raise ValueError(f"Invalid character span for {name!r}: {interval!r}")
            if start < end:
                checked.append((start, end))
        mapped[name] = [
            p for p, (left, right) in enumerate(offsets)
            if p > 0 and left < right
            and any(left < end and right > start for start, end in checked)
        ]
    return ids, mapped


def _implementation_name(function: Any) -> str:
    """Inspect Transformers' local-package fallback instead of guessing by install."""
    seen = set()
    while callable(function) and id(function) not in seen:
        seen.add(id(function))
        if inspect.isfunction(function):
            implementation = inspect.getclosurevars(function).nonlocals.get("implementation")
            if implementation is not None:
                function = implementation
                break
        wrapped = getattr(function, "__wrapped__", None)
        if wrapped is None:
            break
        function = wrapped
    return f"{function.__module__}.{function.__name__}"


class Scorer:
    """Text-only Qwen3.5, bf16 for analysis or LLM.int8 for laptop checks."""

    def __init__(
        self,
        *,
        precision: Precision = "bf16",
        logit_chunk_size: int = 64,
        thermal_guard: ThermalGuard | None = None,
        model_path: str | Path | None = None,
        config: Any = None,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        import torch
        from transformers import BitsAndBytesConfig, Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from transformers.models.qwen3_5 import modeling_qwen3_5

        if precision not in ("bf16", "int8"):
            raise ValueError("precision must be 'bf16' or 'int8'")
        if model_path is None and any(value is not None for value in (config, device, dtype)):
            raise ValueError("config/device/dtype overrides require an explicit test model_path")
        target_device = torch.device(device if device is not None else "cuda:0")
        if target_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Production Qwen scoring requires a CUDA GPU")
        if precision == "int8" and target_device.type != "cuda":
            raise ValueError("bitsandbytes LLM.int8 scoring requires a CUDA GPU")
        if logit_chunk_size < 1:
            raise ValueError("logit_chunk_size must be positive")
        self.device = target_device
        self.precision = precision
        self.logit_chunk_size = logit_chunk_size
        self.thermal_guard = thermal_guard
        self.model = None
        self.letter_ids = letter_token_ids()
        spec = chat.MODELS["qwen"]
        source = str(model_path) if model_path is not None else spec.hf_id
        source_options = {"local_files_only": True}
        if model_path is None:
            source_options["revision"] = spec.revision
        if config is None:
            config = Qwen3_5TextConfig.from_pretrained(source, **source_options)
        load_options = {
            "config": config,
            "dtype": dtype if dtype is not None else torch.bfloat16,
            "device_map": {"": target_device.index or 0} if target_device.type == "cuda" else {"": target_device},
            "attn_implementation": "sdpa",
            "output_loading_info": True,
        }
        if precision == "int8":
            load_options["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True, llm_int8_skip_modules=["lm_head"],
            )
        # Transformers maps model.language_model.* checkpoint keys to model.*
        # for this text-only class, excluding vision and MTP weights.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.model, loading = Qwen3_5ForCausalLM.from_pretrained(
                source, **source_options, **load_options,
            )
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            self.close()
            raise RuntimeError(f"Incomplete text-model checkpoint load: {loading}")
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.config.output_hidden_states = False
        self.device = self.model.model.embed_tokens.weight.device
        try:
            head_report = self._prepare_output_head()
        except Exception:
            self.close()
            raise
        linear = _implementation_name(modeling_qwen3_5.torch_chunk_gated_delta_rule)
        convolution = _implementation_name(modeling_qwen3_5.causal_conv1d_fn)
        load_warnings = [str(w.message) for w in caught]
        if not linear.startswith("fla."):
            load_warnings.append("Fast FLA chunk_gated_delta_rule is NOT active; reference PyTorch is slower.")
        if not convolution.startswith("causal_conv1d."):
            load_warnings.append("causal-conv1d is unavailable; convolution uses the correct PyTorch fallback.")
        self.gpu_name = _gpu_name(self.device) if self.device.type == "cuda" else None
        memory = {}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            free, total = torch.cuda.mem_get_info(self.device)
            memory = {
                "allocated_gib": torch.cuda.memory_allocated(self.device) / 2**30,
                "reserved_gib": torch.cuda.memory_reserved(self.device) / 2**30,
                "device_used_gib": (total - free) / 2**30,
            }
        self.load_report = {
            "model": source, "revision": spec.revision if model_path is None else None,
            "text_only": True, "precision": precision, "gpu_name": self.gpu_name,
            "quantization": "bitsandbytes LLM.int8" if precision == "int8" else None,
            "dtype": str(self.model.model.embed_tokens.weight.dtype),
            "scorer_version": SCORER_VERSION, "head_dtype": HEAD_DTYPE,
            "head_matmul_precision": "ieee", **head_report,
            "torch_version": _package_version("torch"),
            "transformers_version": _package_version("transformers"),
            "flash_linear_attention_version": _package_version("flash-linear-attention"),
            "linear_attention": linear, "fast_linear_attention": linear.startswith("fla."),
            "causal_convolution": convolution, "causal_conv1d": convolution.startswith("causal_conv1d."),
            "warnings": load_warnings, **memory,
        }
        LOGGER.info("Scorer loaded: %s", json.dumps(self.load_report, sort_keys=True))
        for warning in load_warnings:
            LOGGER.warning("%s", warning)
        self.last_forward_seconds = 0.0
        self.last_forward_report: dict[str, Any] = {}

    def _prepare_output_head(self) -> dict[str, Any]:
        """Promote the output projection once without changing tied embeddings."""
        import torch

        head = self.model.lm_head
        weight = head.weight
        if type(head) is not torch.nn.Linear or type(weight) is not torch.nn.Parameter:
            raise TypeError("The fp32 output head requires an unquantized torch.nn.Linear")
        embedding = self.model.model.embed_tokens.weight
        was_tied = (
            weight.device == embedding.device
            and weight.untyped_storage().data_ptr() == embedding.untyped_storage().data_ptr()
        )
        source_dtype = str(weight.dtype)
        old_bytes = weight.numel() * weight.element_size()
        # Module.float() can mutate a shared Parameter's data. Replacing only
        # this module's Parameter breaks an input/output tie without touching
        # the backbone; an untied low-precision weight is then released.
        head.weight = torch.nn.Parameter(weight.detach().to(dtype=torch.float32), requires_grad=False)
        new_bytes = head.weight.numel() * head.weight.element_size()
        increase = new_bytes if was_tied and weight.dtype != torch.float32 else new_bytes - old_bytes
        if head.bias is not None:
            old_bias_bytes = head.bias.numel() * head.bias.element_size()
            head.bias = torch.nn.Parameter(head.bias.detach().to(dtype=torch.float32), requires_grad=False)
            increase += head.bias.numel() * head.bias.element_size() - old_bias_bytes
        return {
            "head_source_dtype": source_dtype, "head_was_tied": was_tied,
            "head_weight_gib": new_bytes / 2**30,
            "head_storage_increase_gib": increase / 2**30,
        }

    def _check_head_precision(self) -> None:
        """Reject reduced global math modes rather than changing caller state."""
        import torch

        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("The fp32 output head requires float32 matmul precision 'highest'")
        backend = torch.backends.cuda if self.device.type == "cuda" else torch.backends.mkldnn
        policies = [torch.backends.fp32_precision, backend.matmul.fp32_precision]
        if self.device.type == "cpu":
            policies.append(backend.fp32_precision)
            allow_tf32 = backend.allow_tf32
        else:
            allow_tf32 = backend.matmul.allow_tf32
        if allow_tf32 or any(policy not in ("none", "ieee") for policy in policies):
            raise RuntimeError("The fp32 output head requires IEEE fp32 matmul; disable TF32/reduced math")

    def _head_logits(self, selected: Any) -> Any:
        """Full-vocabulary fp32 projection of only the requested hidden rows."""
        import torch

        self._check_head_precision()
        with torch.autocast(device_type=self.device.type, enabled=False):
            return self.model.lm_head(selected.float())

    def _estimate_peak_vram(self, n_tokens: int, n_positions: int) -> float:
        """Rough working-set estimate, not a bound on backend workspace sizes."""
        import torch

        if self.device.type != "cuda":
            return 0.0
        config = self.model.config
        element_size = self.model.model.embed_tokens.weight.element_size()
        # One layer's projections/MLP intermediates plus the final hidden state;
        # no per-layer hidden-state collection or sequence-by-vocabulary tensor.
        layer_width = (
            2 * config.hidden_size + 3 * config.intermediate_size
            + 2 * config.num_attention_heads * config.head_dim
            + 2 * config.num_key_value_heads * config.head_dim
            + 3 * config.linear_num_value_heads * config.linear_value_head_dim
        )
        activations = n_tokens * layer_width * element_size
        chunk = min(n_positions, self.logit_chunk_size)
        head = chunk * (config.vocab_size * 8 + config.hidden_size * (element_size + 4))
        return (torch.cuda.memory_allocated(self.device) + activations + head) / 2**30

    def score(
        self,
        text: str,
        letters: tuple[str, str] = ("A", "B"),
        spans: Mapping[str, Sequence[Sequence[int]]] | None = None,
    ) -> ScoreResult:
        import torch

        if self.model is None:
            raise RuntimeError("Cannot score with a closed Scorer")
        self._check_head_precision()
        ids, mapped = span_token_indices(text, spans or {})
        if not ids:
            raise ValueError("Cannot score an empty token sequence")
        answer_ids = self.letter_ids if letters == ("A", "B") else letter_token_ids(letters)
        for letter, token_id in answer_ids.items():
            if chat.encode("qwen", text + letter) != [*ids, token_id]:
                raise ValueError(f"Answer {letter!r} changes the prompt tokenization at its boundary")
        token_positions = set().union(*map(set, mapped.values())) if mapped else set()
        positions = sorted({len(ids) - 1, *(p - 1 for p in token_positions)})
        nll = {}
        logprob = {}
        with torch.inference_mode():
            if self.thermal_guard is not None:
                self.thermal_guard.wait_until_cool()
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            is_cuda = self.device.type == "cuda"
            estimated_peak = self._estimate_peak_vram(len(ids), len(positions))
            LOGGER.info("Scorer forward: tokens=%d estimated_peak_vram_gib=%.3f (approximate)",
                        len(ids), estimated_peak)
            if is_cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            started = time.perf_counter()
            # The base model returns only the final layer, never full logits or
            # a retained sequence of every layer's hidden states.
            hidden = self.model.model(
                input_ids=input_ids, use_cache=False, output_hidden_states=False,
            ).last_hidden_state[0]
            if is_cuda:
                torch.cuda.synchronize(self.device)
            self.last_forward_seconds = time.perf_counter() - started
            backbone_seconds = self.last_forward_seconds
            for start in range(0, len(positions), self.logit_chunk_size):
                chunk = positions[start:start + self.logit_chunk_size]
                index = torch.tensor(chunk, dtype=torch.long, device=self.device)
                selected = hidden.index_select(0, index)
                logits = self._head_logits(selected)
                log_probs = torch.log_softmax(logits, dim=-1)
                # Only transfer the observed-token probabilities, not vocabulary
                # tensors or hidden states, to the host.
                target_ids = [ids[p + 1] if p + 1 < len(ids) else 0 for p in chunk]
                targets = torch.tensor(target_ids, device=log_probs.device).unsqueeze(1)
                observed = -log_probs.gather(1, targets).squeeze(1)
                nll.update((p + 1, value) for p, value in zip(chunk, observed.tolist()) if p + 1 < len(ids))
                if chunk[-1] == len(ids) - 1:
                    logprob = {letter: float(log_probs[-1, token_id]) for letter, token_id in answer_ids.items()}
                del logits, log_probs, selected
            if is_cuda:
                torch.cuda.synchronize(self.device)
            self.last_forward_seconds = time.perf_counter() - started
            self.last_forward_report = {
                "n_tokens": len(ids), "seconds": self.last_forward_seconds,
                "backbone_seconds": backbone_seconds,
                "estimated_peak_vram_gib": estimated_peak,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(self.device) / 2**30 if is_cuda else None,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(self.device) / 2**30 if is_cuda else None,
            }
            LOGGER.info("Scorer forward memory: %s", json.dumps(self.last_forward_report, sort_keys=True))
        return ScoreResult(
            logprob=logprob, n_tokens=len(ids),
            span_nll={name: {
                "n_tokens": len(indices),
                "mean_nll": math.fsum(nll[p] for p in indices) / len(indices) if indices else None,
            } for name, indices in mapped.items()},
        )

    def close(self) -> None:
        import torch

        self.model = None
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def __enter__(self) -> Scorer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _score_key(row: Mapping[str, Any]) -> str:
    return f"{row['problem_id']}|{row['condition']}|{row['b_id']}|{row['order']}"


def _perplexity(span: Mapping[str, Any] | None) -> float | None:
    mean_nll = span.get("mean_nll") if span else None
    return math.exp(mean_nll) if mean_nll is not None else None


def score_contexts(
    run_id: str, conditions: Sequence[str], *, precision: Precision = "bf16",
) -> dict[str, int]:
    """Resume requested conditions and write create-only completion summaries.

    The thermal log spans invocations; each condition's summary records the
    completing invocation's guard statistics. An already completed invocation
    leaves its scores and summary untouched and never loads the model.
    """
    requested = tuple(dict.fromkeys(conditions))
    if not requested or any(condition not in CONDITIONS for condition in requested):
        raise ValueError(f"conditions must be a nonempty selection from {CONDITIONS}")
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be one directory name")
    if precision not in ("bf16", "int8"):
        raise ValueError("precision must be 'bf16' or 'int8'")
    root = runs_dir(run_id)
    pending = []
    counts = dict.fromkeys(requested, 0)
    gpu_name = _gpu_name()
    from .hard_scoring import validate_scorer, validate_scoring

    validated_contexts = validate_scoring(root, requested, precision, gpu_name=gpu_name)
    hard_context_hashes = (
        {_score_key(row): row["sha256"] for row in validated_contexts}
        if validated_contexts is not None else None
    )
    reports: dict[str, dict[str, Any]] = {}
    existing_hashes: dict[str, str] = {}

    def checked_report(row: Mapping[str, Any], path: Path) -> Mapping[str, Any]:
        report = row.get("scorer")
        if (
            not isinstance(report, Mapping)
            or report.get("scorer_version") != SCORER_VERSION
            or report.get("head_dtype") != HEAD_DTYPE
        ):
            raise ValueError(
                f"Refusing to mix scorer version/head dtype in {path.name}: "
                f"expected scorer_version={SCORER_VERSION!r}, head_dtype={HEAD_DTYPE!r}. "
                "Legacy or incompatible scores are read-only; use a new run id."
            )
        if hard_context_hashes is not None:
            validate_scorer(report)
        return report

    def checked_hardware(row: Mapping[str, Any], path: Path) -> None:
        if row.get("precision") != precision or "gpu_name" not in row or row["gpu_name"] != gpu_name:
            raise ValueError(
                f"Refusing to mix scoring precision/GPU in {path.name}: "
                f"existing precision={row.get('precision')!r}, GPU={row.get('gpu_name')!r}; "
                f"requested precision={precision!r}, GPU={gpu_name!r}. Use a new run id."
            )

    # Validate the entire run, not only requested conditions, before opening
    # any writable logs. A completed legacy d cannot seed a new v2 a condition.
    # Ignore only the recoverable incomplete final row, just as JsonlAppender
    # does; the requested appender performs the actual recovery after preflight.
    for path in sorted(root.glob("scores_*.jsonl")):
        size = path.stat().st_size
        end = 0
        with path.open("rb") as handle:
            for line_number, line in enumerate(handle, 1):
                end += len(line)
                try:
                    row = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeError) as exc:
                    if end == size and not line.endswith(b"\n"):
                        break
                    raise ValueError(f"Invalid progress row {path}:{line_number}: {exc}") from exc
                if not isinstance(row, Mapping):
                    raise ValueError(f"Invalid progress row {path}:{line_number}: expected an object")
                checked_report(row, path)
                checked_hardware(row, path)
                if hard_context_hashes is not None and (
                    _score_key(row) not in hard_context_hashes
                    or row.get("prompt_sha256") != hard_context_hashes[_score_key(row)]
                ):
                    raise ValueError("Saved hard-development score is outside the exact assembled contexts")
    for path in sorted(root.glob("scores_*_summary.json")):
        with path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        if not isinstance(summary, Mapping):
            raise ValueError(f"Invalid score summary {path}: expected an object")
        checked_report(summary, path)

    def checked_key(row: Mapping[str, Any]) -> str:
        checked_hardware(row, root / f"scores_{row.get('condition')}.jsonl")
        report = checked_report(row, root / f"scores_{row.get('condition')}.jsonl")
        reports[row["condition"]] = dict(report)
        existing_hashes[_score_key(row)] = row["prompt_sha256"]
        return _score_key(row)

    with ExitStack() as stack:
        appenders = {condition: stack.enter_context(JsonlAppender(
            root / f"scores_{condition}.jsonl", resume=True, key=checked_key,
        )) for condition in requested}
        seen = set()
        source = (
            nullcontext(validated_contexts) if validated_contexts is not None
            else (root / "contexts.jsonl").open(encoding="utf-8")
        )
        with source as handle:
            for line_number, line in enumerate(handle, 1):
                row = line if validated_contexts is not None else json.loads(line)
                if row["condition"] not in appenders:
                    continue
                key = _score_key(row)
                if key in seen:
                    raise ValueError(f"Duplicate context at line {line_number}: {key}")
                seen.add(key)
                if validated_contexts is None and sha256_text(row["text"]) != row["sha256"]:
                    raise ValueError(f"Context hash mismatch: {key}")
                if key in existing_hashes and existing_hashes[key] != row["sha256"]:
                    raise ValueError(f"Saved score/context hash mismatch: {key}; use a new run id")
                if key not in appenders[row["condition"]].finished_keys:
                    pending.append(row)
        summary_paths = {condition: root / f"scores_{condition}_summary.json" for condition in requested}
        if any(summary_paths[row["condition"]].exists() for row in pending):
            raise FileExistsError("A completed score summary exists for a condition with unscored contexts")
        if not pending and all(path.exists() for path in summary_paths.values()):
            return counts
        with ThermalGuard(root / "thermal.jsonl") as guard:
            if pending:
                with gpu_lock(GPU_LOCK):
                    guard.wait_until_cool()
                    with Scorer(thermal_guard=guard, precision=precision) as scorer:
                        checked_report({"scorer": scorer.load_report}, root)
                        if scorer.gpu_name != gpu_name:
                            raise ValueError("Scorer GPU changed after validating existing scores")
                        for context in pending:
                            result = scorer.score(context["text"], spans={
                                name: spans for name, spans in context["spans"].items()
                                if name in ("history", "history_assistant")
                            })
                            if result.n_tokens != context["n_tokens"]:
                                raise ValueError(f"Context token-count mismatch: {_score_key(context)}")
                            incumbent = context["letters"]["incumbent"]
                            alternative = context["letters"]["alternative"]
                            if {incumbent, alternative} != {"A", "B"}:
                                raise ValueError("Context letters must map incumbent/alternative to A/B")
                            row = {name: context[name] for name in ("problem_id", "condition", "b_id", "margin", "order")}
                            row.update({
                                "precision": precision, "gpu_name": gpu_name,
                                "scorer": scorer.load_report,
                                "prompt_sha256": context["sha256"],
                                "logprob_A": result.logprob["A"], "logprob_B": result.logprob["B"],
                                "logodds_keep": result.logprob[incumbent] - result.logprob[alternative],
                                "ppl_history": _perplexity(result.span_nll.get("history")),
                                "ppl_history_assistant": _perplexity(result.span_nll.get("history_assistant")),
                                "n_tokens": result.n_tokens,
                                "n_tokens_history": result.span_nll.get("history", {}).get("n_tokens", 0),
                            })
                            if appenders[context["condition"]].append(row):
                                reports[context["condition"]] = scorer.load_report
                                counts[context["condition"]] += 1
        for condition, path in summary_paths.items():
            if not path.exists():
                create_json(path, {
                    "run_id": run_id,
                    "condition": condition,
                    "precision": precision, "gpu_name": gpu_name,
                    "scorer": reports.get(condition, {
                        "precision": precision, "gpu_name": gpu_name,
                        "scorer_version": SCORER_VERSION, "head_dtype": HEAD_DTYPE,
                    }),
                    "n_scored": len(appenders[condition].finished_keys),
                    "n_scored_this_invocation": counts[condition],
                    "thermal": guard.stats(),
                })
    return counts


def _configure_score(parser: argparse.ArgumentParser) -> None:
    parser.description = "Score stored Qwen contexts offline in bf16 or LLM.int8 (batch size one)."
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--conditions", required=True, help="Comma-separated conditions, e.g. d,a,b,c,dprime")
    parser.add_argument("--precision", choices=("bf16", "int8"), default="bf16")
    parser.set_defaults(handler=_score_cli)


def _score_cli(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO)
    counts = score_contexts(
        args.run_id, [part.strip() for part in args.conditions.split(",")], precision=args.precision,
    )
    print(json.dumps(counts, sort_keys=True))
    return 0


CLI_COMMANDS = {"score": _configure_score}
