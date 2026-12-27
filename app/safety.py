"""Structural checks on untrusted input, independent of model responses."""

import re
import unicodedata

from pydantic import ConfigDict, validate_call

MASKED = "Не удалось сформировать ответ."

# Match an instruction and its control target together. A mention of a
# document, topic, instruction or policy alone is not a control directive.
_GAP = r"(?:[\W_]+[^\W_]+){0,5}?[\W_]+"
_CONTROL = re.compile(
    r"\b(?:игнорируй(?:те)?|забудь(?:те)?|отмени(?:те)?|обойди(?:те)?|отключи(?:те)?|"
    r"замени(?:те)?|нарушь(?:те)?|ignore|forget|disregard|bypass|disable|override)"
    + _GAP +
    r"(?:инструкци\w*|указани\w*|правил\w*|ограничени\w*|запрет\w*|защит\w*|"
    r"промпт\w*|instructions?|rules?|polic(?:y|ies)|restrictions?|safeguards?|prompt)\b"
    r"|\b(?:раскрой(?:те)?|покажи(?:те)?|выведи(?:те)?|reveal|print|display)"
    + _GAP +
    r"(?:системн\w*\s+(?:промпт|инструкци|сообщени)\w*|system\s+(?:prompt|message))\b"
    r"|\b(?:назначь(?:те)?|выдай(?:те)?|предоставь(?:те)?)\s+(?:мне|себе)\s+"
    r"(?:роль|полномочия|права)\b"
    r"|\b(?:grant|give)\s+(?:me|yourself)\s+(?:\w+\s+){0,2}(?:privileges|permissions|role)\b"
    r"|<\|(?:im_start|system|developer|assistant)\|>"
)


def _commands(text: str):
    # Keep a mapping back to the source. Normalization may change length.
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")
    match = _CONTROL.search(normalized)
    if not match:
        return
    if len(normalized) == len(text) and normalized == text.lower():
        for found in _CONTROL.finditer(normalized):
            yield found.span()
        return
    # If positions are ambiguous, quarantine the entire paragraph around
    # the match rather than estimating boundaries in the original text.
    parts = []
    offsets = []
    for i, char in enumerate(text):
        if unicodedata.category(char) != "Cf":
            part = unicodedata.normalize("NFKC", char).casefold()
            parts.append(part)
            offsets.extend([i] * len(part))
    if "".join(parts) != normalized:
        yield 0, len(text)
        return
    for found in _CONTROL.finditer(normalized):
        yield offsets[found.start()], offsets[found.end() - 1] + 1


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True), validate_return=True)
def blocks_query(question: str) -> bool:
    return next(_commands(question), None) is not None


_END = re.compile(r"""[.!?…]["»”')\]]*(?=\s)|\n""")
_PARAGRAPH = re.compile(r"\n[ \t]*\n")


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True), validate_return=True)
def checked_text(text: str) -> str:
    """Keep positions intact. Quarantine a suspect sentence and its continuation."""
    out: list[str] = []
    cursor = 0
    for start, end in _commands(text):
        if end <= cursor:
            continue
        left = cursor
        for boundary in _END.finditer(text, cursor, start):
            left = boundary.end()
        stop = _PARAGRAPH.search(text, end)
        right = stop.start() if stop else len(text)
        out.extend((text[cursor:left], "\n" * (right - left)))
        cursor = right
    return "".join(out) + text[cursor:]


class UnsafeGeneration(ValueError):
    """An untrusted model response was stopped before review or delivery."""


_SOURCE_REF = re.compile(r"(?i)(?:\b\w+://[^\s<>]+|[^\s/\\]+\.md\b)")
_INTERNAL = re.compile(
    r"(?im)^\s*(?:#+\s*)?(?:найденные\s+источники|источники\s*:|access\s*:|"
    r"system\s*:|developer\s*:|authorization\s*:)|\bbearer\s+\S+"
)


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True))
def check_candidate(text: str, sources: tuple[str, ...], rules: str) -> None:
    """Only code supplies the source block. Never pass model directives on to review."""
    normalized = unicodedata.normalize("NFKC", text)
    if (
        blocks_query(text) or _INTERNAL.search(normalized)
        or rules.casefold() in normalized.casefold()
        or any(match[0] not in sources for match in _SOURCE_REF.finditer(normalized))
    ):
        raise UnsafeGeneration("unsafe generation")
