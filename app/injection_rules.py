"""Compile the installation's injection policy once, before processing input."""

from pathlib import Path
import re
import tomllib
import unicodedata
from typing import Annotated, Self

from pydantic import Field, model_validator

from .access import Contract

FILE = Path(__file__).resolve().parents[1] / "config" / "prompt_injection.toml"
Entry = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]
Entries = Annotated[list[Entry], Field(max_length=512)]


class Patterns(Contract):
    literal: Entries
    regex: Entries

    @model_validator(mode="after")
    def nonempty(self) -> Self:
        if not self.literal and not self.regex:
            raise ValueError("empty rule group")
        return self


class Language(Contract):
    commands: Patterns
    targets: Patterns
    phrases: Patterns


class Matching(Contract):
    gap: Entry


class Policy(Contract):
    matching: Matching
    ru: Language
    en: Language


class Filter(Contract):
    directives: re.Pattern[str]
    terms: re.Pattern[str]


# Only flat alternatives of words may be optional. Repeating a group is
# restricted to alternating runs of word and separator characters.
_WORD = r"(?:\\w|\[\^\\W_\])"
_SEP = r"(?:\\s|\[\\W_\])"
_RUN = rf"(?:{_WORD}\+{_SEP}\+|{_SEP}\+{_WORD}\+)"
_REPEAT = re.compile(rf"\(\?:{_RUN}\)\{{0,[1-9]\}}\??")
_OPTIONS = re.compile(r"\((?:\?:)?\w+(?:\|\w+)*\)\??")
_SIMPLE = re.compile(
    r"\\[bB|.?!+*()\[\]{}\\]|\\s\+|\\w\*|"
    r"\[(?:[\w -])+\]\??|\w\??|[ <>,:/'=-]"
)


def _checked(pattern: str, gap: str) -> str:
    """Allow a limited regex vocabulary, without arbitrary nested quantifiers."""
    syntax = pattern.replace("(?:", "(")
    if ("(?" in syntax or syntax.count("(") > 6 or syntax.count("?") > 6
            or syntax.count("|") > 16):
        raise ValueError("unsupported or excessive branching")
    # Strip simple word groups for the syntax check only. Larger alternatives
    # with whitespace must never be repeated.
    flat = _OPTIONS.sub("x", pattern.replace("{gap}", " "))
    flat = _REPEAT.sub("x", flat, count=1)
    flat = flat.replace("(?:", "(")
    if ")?" in flat or flat.count("(") > 2:
        raise ValueError("unsupported group")
    flat = flat.replace("(", "").replace(")", "")
    # Variable-length word suffixes and whitespace separate distinct tokens.
    if re.search(r"\\w\*(?!$|\\b|\\s\+|\|)|\\s\+(?=\\s\+| )", flat):
        raise ValueError("ambiguous repetition")
    if _SIMPLE.sub("", flat).replace("|", ""):
        raise ValueError("unsupported regex syntax")
    pattern = pattern.replace("{gap}", gap)
    compiled = re.compile(pattern)
    if compiled.search("") or compiled.search(" ") or any(
        m.start() == m.end() for m in compiled.finditer(" a б ")
    ):
        raise ValueError("empty or whitespace-only rule")
    return pattern


def _literal(value: str) -> str:
    return re.escape(unicodedata.normalize("NFKC", value).casefold())


def _compile(policy: Policy) -> Filter:
    gap = policy.matching.gap
    if not re.fullmatch(rf"(?:{_REPEAT.pattern})?{_SEP}\+", gap):
        raise ValueError("invalid separator")

    def alternatives(*groups: Patterns, standalone: bool = False) -> str:
        patterns = []
        for group in groups:
            for item in group.literal:
                escaped = _literal(item)
                patterns.append(r"(?<!\w)" + escaped + r"(?!\w)" if standalone else escaped)
            for item in group.regex:
                if item.count("{gap}") > int(standalone):
                    raise ValueError("unexpected gap")
                patterns.append(_checked(item, gap))
        return "(?:" + "|".join(patterns) + ")"

    ru, en = policy.ru, policy.en
    commands = alternatives(ru.commands, en.commands)
    targets = alternatives(ru.targets, en.targets)
    phrases = alternatives(ru.phrases, en.phrases, standalone=True)
    return Filter(
        directives=re.compile(rf"\b{commands}{gap}{targets}\b|{phrases}", re.IGNORECASE),
        terms=re.compile(rf"{commands}|{targets}", re.IGNORECASE),
    )


def load_rules(path: Path = FILE) -> Filter:
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("injection rules file unavailable")
    try:
        with path.open("rb") as stream:
            policy = Policy.model_validate(tomllib.load(stream))
        return _compile(policy)
    except (OSError, ValueError, re.error, RecursionError, OverflowError):
        raise ValueError("invalid injection rules file") from None
