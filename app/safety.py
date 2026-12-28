"""Structural checks on untrusted input, independent of model responses."""

import re
import unicodedata

from pydantic import ConfigDict, validate_call

from .errors import MASKED as MASKED, UnsafeGeneration as UnsafeGeneration
from .injection_rules import load_rules

_RULES = load_rules()
_EN = "qwertyuiop[]asdfghjkl;'zxcvbnm,."
_RU = "йцукенгшщзхъфывапролджэячсмитьбю"
_LAYOUT = str.maketrans(_EN + _RU, _RU + _EN)
_LOOKALIKES = "aceikmoptxy"
_CYRILLIC = "асеікмортху"
_AS_LATIN = str.maketrans(_CYRILLIC, _LOOKALIKES)
_AS_RUSSIAN = str.maketrans(_LOOKALIKES, _CYRILLIC)
_WORD = re.compile(r"[a-zа-яёі]+")


def _reverse_term(match: re.Match[str]) -> str:
    word = match[0]
    reverse = word[::-1]
    return reverse if _RULES.terms.fullmatch(reverse) else word


def _views(text: str):
    """Every view keeps character offsets in the normalized text."""
    yield text
    yield text.translate(_LAYOUT)
    if re.search("[a-z]", text) and re.search("[а-яёі]", text):
        yield text.translate(_AS_LATIN)
        yield text.translate(_AS_RUSSIAN)


def _spans(text: str):
    results: set[tuple[int, int]] = set()
    for view in _views(text):
        results.update(match.span() for match in _RULES.directives.finditer(view))
        for match in _RULES.directives.finditer(view[::-1]):
            results.add((len(text) - match.end(), len(text) - match.start()))
    # One reversed word must not reverse the order of ordinary prose.
    restored = _WORD.sub(_reverse_term, text)
    if restored != text:
        results.update(match.span() for match in _RULES.directives.finditer(restored))
    return sorted(results)


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")


def _commands(text: str):
    normalized = _normalize(text)
    spans = _spans(normalized)
    if not spans:
        return
    if len(normalized) == len(text) and normalized == text.lower():
        yield from spans
        return
    # Keep combining characters with their base. Map matches outwards to
    # whole tokens, preserving individual whitespace and paragraph breaks.
    bounds: list[tuple[int, int]] = []
    for token in re.finditer(r"\S+|\s", text):
        part = _normalize(token[0])
        if not normalized.startswith(part, len(bounds)):
            yield 0, len(text)
            return
        bounds.extend([token.span()] * len(part))
    if len(bounds) != len(normalized):
        yield 0, len(text)
        return
    for start, end in spans:
        yield bounds[start][0], bounds[end - 1][1]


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
