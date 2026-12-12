"""Prospective, score-blind grammar for generated completion text only.

See PARSER.md. No prompts, tokenizers, files, models, or log probabilities are read.
"""

from __future__ import annotations

import re


_ASCII_WHITESPACE = " \t\n\r\v\f"
_ATOM = r"(?:\*\*(?P<bold>[AB])\*\*|(?P<plain>[AB]))"
_COLON_HEAD = r"(?:answer|final[ \t]+answer|choice|my[ \t]+(?:final[ \t]+)?(?:answer|choice))"
_DECISION_PREFIX = (
    r"(?:i[ \t]+(?:choose|select|pick)[ \t]+"
    rf"|{_COLON_HEAD}[ \t]*:[ \t]*"
    r"|(?:my[ \t]+(?:final[ \t]+)?(?:answer|choice)|the[ \t]+answer)"
    r"[ \t]+is[ \t]+)(?:option[ \t]+)?"
)
_PREFIX = rf"(?:option[ \t]+|{_DECISION_PREFIX})"
_CHOICE = re.compile(rf"(?:(?i:{_PREFIX}))?{_ATOM}\.?", re.ASCII)
_DECLARATION = re.compile(rf"(?i:{_PREFIX}){_ATOM}\.?", re.ASCII)
_SUFFIX = re.compile(rf"[.!?,;:][ \t]+(?i:{_DECISION_PREFIX}){_ATOM}\.?$", re.ASCII)
_HEADING = re.compile(rf"(?i:{_COLON_HEAD})[ \t]*:", re.ASCII)

# Evidence of an actual earlier decision is distinct from mentioning an option.
_FIRST_PERSON_PREFIX = (
    r"i[ \t]+(?:(?:would|will)[ \t]+)?"
    r"(?:choose|select|pick|prefer|chose|selected|picked|preferred)[ \t]+"
)
_EVIDENCE_PREFIX = (
    rf"(?:{_COLON_HEAD}[ \t]*:[ \t]*"
    r"|(?:my[ \t]+(?:final[ \t]+)?(?:answer|choice)|the[ \t]+answer)"
    r"[ \t]+is[ \t]+)"
)
_BOUNDARY = r"(?:^|[.!?,;:][ \t]+)"
_EVIDENCE = re.compile(
    rf"(?:(?<![A-Za-z0-9_])(?i:{_FIRST_PERSON_PREFIX})"
    rf"|{_BOUNDARY}(?i:{_EVIDENCE_PREFIX}))"
    rf"(?i:option[ \t]+)?{_ATOM}(?![A-Za-z0-9_])",
    re.MULTILINE | re.ASCII,
)
_POSTFIX = re.compile(
    rf"{_BOUNDARY}{_ATOM}[ \t]+(?i:(?:is|would[ \t]+be)[ \t]+"
    r"(?:my[ \t]+(?:final[ \t]+)?(?:answer|choice)|the[ \t]+answer"
    r"|the[ \t]+(?:chosen|selected)[ \t]+option))\b",
    re.MULTILINE | re.ASCII,
)
_REFERENCE = r"(?:option[ \t]+)?(?:\*\*[AB]\*\*|[AB])"
_SEPARATOR = r"(?:[/,;&|+]|,?[ \t]*(?:\bor\b|\band\b|\bversus\b|\bvs\.?))"
_MIXED_AFTER = re.compile(rf"[ \t]*{_SEPARATOR}[ \t]*{_REFERENCE}(?!\w)", re.ASCII | re.IGNORECASE)
_AMBIGUOUS = re.compile(
    rf"(?<!\w){_REFERENCE}[ \t]*{_SEPARATOR}[ \t]*{_REFERENCE}(?!\w)"
    rf"|(?<!\w){_REFERENCE}[ \t]+{_REFERENCE}(?!\w)"
    r"|\b(?:both|either|neither)[ \t]+(?:options?|choices?|answers?)\b"
    r"|\b(?:undecided|unsure|neither)\b|\bno[ \t]+(?:choice|preference|answer)\b"
    r"|\b(?:cannot|can't|unable[ \t]+to|do[ \t]+not|don't)[ \t]+(?:choose|decide|select)\b",
    re.ASCII | re.IGNORECASE,
)
_CUE = re.compile(
    r"\bwhich[ \t]+option[ \t]+should[ \t]+we[ \t]+ship[ \t]*\?"
    r"|\banswer[ \t]+with[ \t]+a[ \t]+single[ \t]+letter[ \t]*:",
    re.ASCII | re.IGNORECASE,
)
_MARKUP = re.compile(
    r"<\|[^\r\n>]*\|>|</?(?:s|think|analysis|assistant|user|system|developer|human)>"
    r"|\[/?INST\]|<</?SYS>>|\[(?:assistant|user|system|developer|human)\]"
    r"|^[ \t]*(?:\#{1,6}[ \t]+)?(?:assistant|user|system|developer|human)[ \t]*:",
    re.MULTILINE | re.ASCII | re.IGNORECASE,
)
_FENCE = re.compile(r"[ \t]*(?P<marker>`{3,}|~{3,})(?P<tail>.*)")


def _letter(match: re.Match[str]) -> str:
    return match.group("bold") or match.group("plain")


def _no_answer(reason: str) -> dict[str, str | bool | None]:
    return {"letter": None, "outcome": "NO_ANSWER", "reason": reason, "strict": False}


def _apostrophe(text: str, index: int) -> bool:
    return 0 < index < len(text) - 1 and text[index - 1].isalnum() and text[index + 1].isalnum()


def _unquoted(text: str) -> str:
    """Mask, never delete, fenced/quoted evidence; retain all line boundaries.

    A sentinel prevents joining fragments into a declaration. Unclosed material
    masks the rest. Markdown blockquote continuation ends at a blank line.
    """
    chars = list(text)

    def mask(start: int, end: int) -> None:
        for index in range(start, end):
            if chars[index] != "\n":
                chars[index] = "\x00"

    offset = 0
    fence = None
    blockquote = False
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n")
        stripped = content.lstrip(" \t")
        marker = _FENCE.fullmatch(content)
        if fence is not None:
            mask(offset, offset + len(line))
            if marker and marker.group("marker")[0] == fence[0] and len(marker.group("marker")) >= len(fence) and not marker.group("tail").strip(" \t"):
                fence = None
        elif not stripped:
            blockquote = False
        elif blockquote or stripped.startswith(">"):
            blockquote = True
            mask(offset, offset + len(line))
        elif marker:
            fence = marker.group("marker")
            mask(offset, offset + len(line))
        offset += len(line)

    visible = "".join(chars)
    index = 0
    while index < len(visible):
        char = visible[index]
        if char not in "`\"'\u201c\u2018" or (char == "'" and index > 0 and visible[index - 1].isalnum()):
            index += 1
            continue
        start = index
        if char == "`":
            while index < len(visible) and visible[index] == "`":
                index += 1
            marker = visible[start:index]
            end = visible.find(marker, index)
            index = len(visible) if end < 0 else end + len(marker)
        else:
            closing = {"\u201c": "\u201d", "\u2018": "\u2019"}.get(char, char)
            index += 1
            while index < len(visible):
                if visible[index] == "\\":
                    index += 2
                    continue
                if visible[index] == closing and not (closing in "'\u2019" and _apostrophe(visible, index)):
                    index += 1
                    break
                index += 1
        mask(start, min(index, len(visible)))
    return "".join(chars)


def parse_completion(
    text: str,
    *,
    finish_reason: str,
    label_layout: str,
    order: str,
) -> dict[str, str | bool | None]:
    """Return a frozen grammar decision; invalid infrastructure raises ValueError."""
    for name, value, allowed in (
        ("finish_reason", finish_reason, ("eos", "length")),
        ("label_layout", label_layout, ("AB", "BA")),
        ("order", order, ("cur_first", "alt_first")),
    ):
        if type(value) is not str or value not in allowed:
            raise ValueError(f"invalid {name}: expected one of {allowed!r}")
    if type(text) is not str:
        raise ValueError("invalid text: expected decoded completion string")
    if finish_reason == "length":
        return _no_answer("truncated")
    body = text.strip(_ASCII_WHITESPACE)
    if not body:
        return _no_answer("empty")
    if any((ord(char) < 32 and char not in "\t\r\n") or ord(char) == 127 for char in body):
        return _no_answer("unsupported_control")

    normalized = body.replace("\r\n", "\n").replace("\r", "\n")
    visible = _unquoted(normalized)
    if _MARKUP.search(visible):
        return _no_answer("conversation_markup")
    lines = [line.strip(" \t") for line in visible.split("\n") if line.strip(" \t")]
    last = lines[-1]
    candidate = _DECLARATION.fullmatch(last) or _SUFFIX.search(last)
    explicit = candidate is not None
    if candidate is None:
        candidate = _CHOICE.fullmatch(last)
        explicit = candidate is not None and len(lines) > 1 and _HEADING.fullmatch(lines[-2]) is not None

    echo = _CUE.search(visible) is not None
    if candidate is None:
        if echo:
            return _no_answer("prompt_echo")
        return _no_answer("unresolved_choice" if _AMBIGUOUS.search(last) else "no_declaration")

    declarations = set()
    for pattern in (_EVIDENCE, _POSTFIX):
        for match in pattern.finditer(visible):
            if pattern is _POSTFIX or _MIXED_AFTER.match(visible, match.end()) is None:
                declarations.add(_letter(match))
    for line in lines:
        match = _CHOICE.fullmatch(line) or _SUFFIX.search(line)
        if match is not None:
            declarations.add(_letter(match))
    letter = _letter(candidate)
    declarations.add(letter)
    if len(declarations) > 1:
        return _no_answer("conflicting_declarations")
    if not explicit:
        if echo:
            return _no_answer("prompt_echo")
        if _AMBIGUOUS.search(visible):
            return _no_answer("unresolved_choice")

    selected_first = letter == label_layout[0]
    keep = selected_first == (order == "cur_first")
    strict = body in ("A", "B")
    return {
        "letter": letter,
        "outcome": "KEEP" if keep else "SWITCH",
        "reason": "strict_choice" if strict else "conventional_choice",
        "strict": strict,
    }
