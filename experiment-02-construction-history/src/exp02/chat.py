"""Pinned, offline HF chat rendering for the Experiment 02 pilot.

Qwen's generation suffix with enable_thinking=False is exactly
``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n``. The empty think block is
part of the prompt, not generated reasoning. Earlier assistant turns follow
Qwen's upstream template (including its reasoning-stripping behaviour).

Ministral's pinned template injects its default system message unless an
explicit system turn is present. Its opening is: "You are
Ministral-3-8B-Instruct-2512, a Large Language Model (LLM) created by Mistral AI,
a French startup headquartered in Paris.\\nYou power an AI assistant called
Le Chat.\\nYour knowledge base was last updated on 2023-10-01.\\nThe current date
is 2026-10-22." It continues with the upstream uncertainty/clarification and
language instructions, WEB BROWSING INSTRUCTIONS (no internet), MULTI-MODAL
INSTRUCTIONS (images only), and TOOL CALLING INSTRUCTIONS. The upstream file
contains literal {today}/{yesterday} placeholders, not strftime_now calls; we
replace these with 2026-10-22/2026-10-21 before compiling the template. No other
system text is changed. ``default_system_message()`` exposes the complete
injected text for provenance. Ministral ignores add_generation_prompt: the
last [/INST] is already the assistant-generation boundary.
Ministral also uses HF's fix_mistral_regex=True to correct the pinned
tokenizer's legacy pre-tokenization pattern, as required by Transformers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

ROOT = Path(__file__).resolve().parents[2]
PINNED_DATE = "2026-10-22"
PINNED_YESTERDAY = "2026-10-21"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    revision: str
    gguf_path: Path
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    eos_tokens: tuple[str, ...] = ()


MODELS: dict[str, ModelSpec] = {
    "qwen": ModelSpec(
        key="qwen",
        hf_id="Qwen/Qwen3.5-9B",
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        gguf_path=ROOT / "models/qwen3.5-9b-q8_0.gguf",
        template_kwargs={"enable_thinking": False},
        eos_tokens=("<|im_end|>", "<|endoftext|>"),
    ),
    "ministral": ModelSpec(
        key="ministral",
        hf_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        revision="f6fae9795746f63c9be8344932f01275f3c63734",
        gguf_path=ROOT / "models/ministral-3-8b-instruct-2512-q8_0.gguf",
        template_kwargs={"today": PINNED_DATE, "yesterday": PINNED_YESTERDAY},
        eos_tokens=("</s>",),
    ),
}


@lru_cache(maxsize=len(MODELS))
def load_tokenizer(key: str) -> PreTrainedTokenizerBase:
    """Load only the pinned, already-downloaded tokenizer (never use network)."""
    from transformers import AutoTokenizer

    spec = MODELS[key]
    tokenizer = AutoTokenizer.from_pretrained(
        spec.hf_id, revision=spec.revision, local_files_only=True,
        **({"fix_mistral_regex": True} if key == "ministral" else {}),
    )
    if key == "ministral":
        tokenizer.chat_template = tokenizer.chat_template.replace(
            "{today}", PINNED_DATE,
        ).replace("{yesterday}", PINNED_YESTERDAY)
    return tokenizer


def render(key: str, messages: list[dict], *, add_generation_prompt: bool) -> str:
    return load_tokenizer(key).apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        **MODELS[key].template_kwargs,
    )


def encode(key: str, text: str) -> list[int]:
    return load_tokenizer(key).encode(text, add_special_tokens=False)


def default_system_message(key: str) -> str | None:
    """Return the exact implicit system text, or None if none is injected."""
    text = render(key, [{"role": "user", "content": "probe"}], add_generation_prompt=False)
    if key == "ministral":
        return text.split("[SYSTEM_PROMPT]", 1)[1].split("[/SYSTEM_PROMPT]", 1)[0]
    return None
