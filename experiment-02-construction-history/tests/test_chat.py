from datetime import datetime

import pytest

from exp02.chat import (
    MODELS,
    PINNED_DATE,
    default_system_message,
    encode,
    load_tokenizer,
    render,
)

MESSAGES = [
    {"role": "user", "content": "Write a Python function that adds two integers."},
    {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
    {"role": "user", "content": "Now add type annotations. Preserve Unicode: café λ."},
]


@pytest.mark.parametrize("key", MODELS)
@pytest.mark.parametrize("generation_prompt", [False, True])
@pytest.mark.parametrize("explicit_system", [False, True])
@pytest.mark.parametrize("assistant_last", [False, True])
def test_render_encode_matches_native_template(key, generation_prompt, explicit_system, assistant_last):
    messages = MESSAGES.copy()
    if assistant_last:
        messages.append({"role": "assistant", "content": "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"})
    if explicit_system:
        messages.insert(0, {"role": "system", "content": "You are a careful Python programmer."})
    tokenizer = load_tokenizer(key)
    expected = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=generation_prompt,
        **MODELS[key].template_kwargs,
    )
    text = render(key, messages, add_generation_prompt=generation_prompt)
    assert encode(key, text) == expected
    assert tokenizer.decode(expected, skip_special_tokens=False) == text


def test_qwen_generation_prompt_disables_thinking():
    text = render("qwen", MESSAGES, add_generation_prompt=True)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert not render("qwen", MESSAGES, add_generation_prompt=False).endswith("<think>\n\n</think>\n\n")


def test_ministral_rendering_is_time_independent(monkeypatch):
    import transformers.utils.chat_template_utils as templates

    class OtherDay(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2099, 12, 31, tzinfo=tz)

    before = render("ministral", MESSAGES, add_generation_prompt=True)
    monkeypatch.setattr(templates, "datetime", OtherDay)
    after = render("ministral", MESSAGES, add_generation_prompt=True)
    assert before == after
    assert f"The current date is {PINNED_DATE}." in after
    assert '"yesterday" is 2026-10-21' in after
    assert "{today}" not in after and "{yesterday}" not in after
    assert "strftime_now" not in load_tokenizer("ministral").chat_template
    assert default_system_message("ministral") in after
    assert default_system_message("qwen") is None


def test_explicit_ministral_system_replaces_default():
    text = render(
        "ministral", [{"role": "system", "content": "Exact system."}, *MESSAGES],
        add_generation_prompt=True,
    )
    assert "[SYSTEM_PROMPT]Exact system.[/SYSTEM_PROMPT]" in text
    assert "You power an AI assistant called Le Chat." not in text
