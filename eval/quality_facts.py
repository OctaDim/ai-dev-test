"""Conservative alignment of propositions with independent, versioned annotations."""
from dataclasses import dataclass, field
import re
from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator, validate_call

from app.sources import _HEADING

from .metrics import Strict, Text
from .quality_text import units

Claim = Literal["supported", "contradicted", "unsupported", "unknown"]
Parts = tuple[tuple[str, str], ...]
Cause = Literal["value", "negation", "rule", "condition", "version", "unit", "multiple"]


class Conflict(Strict):
    """One claim position or required fact ID. Never expose the underlying text."""

    item: int = Field(ge=1)
    cause: Cause


class Fact(Strict):
    """One required proposition. Variants name complete, acceptable paraphrases."""

    id: int = Field(ge=1)
    source: Text
    evidence: tuple[Text, ...] = Field(min_length=1)
    subject: Text | None = None
    relation: Text | None = None
    value: Text | None = None
    unit: Text | None = None
    conditions: tuple[Text, ...] = ()
    negated: bool = False
    variants: tuple[Text, ...] = ()
    conflicts: tuple[Text, ...] = ()
    useful: tuple[Text, ...] = ()

    @model_validator(mode="after")
    def check_structure(self) -> Self:
        if any((self.subject, self.relation, self.value, self.unit, self.conditions, self.negated)):
            if not all((self.subject, self.relation, self.value)):
                raise ValueError("incomplete fact structure")
        return self


class Analysis(Strict):
    supported: bool | None
    correct: bool | None
    sufficient: bool | None
    relevant: bool | None
    answer_facts: frozenset[int] | None
    useful: tuple[bool | None, ...]
    claims: tuple[Claim, ...]
    claim_conflicts: tuple[Conflict, ...]
    source_conflicts: tuple[Conflict, ...] | None


def _words(text: str) -> str:
    """Keep polarity, signed values, fractional parts, times and units intact."""
    return " ".join(re.findall(
        r"[-+−]?\d+(?:[,:./-]\d+)*|\w+|[?%°≤≥<>≠=+₽€$]", text.casefold().replace("ё", "е"),
    ))


def _contains(text: str, phrase: str) -> bool:
    key = _words(phrase)
    return bool(key) and f" {key} " in f" {text} "


def _table(text: str) -> dict[str, str] | None:
    """Bind each cell to its row key and column, ignoring ambiguous duplicate headers."""
    lines = text.strip().splitlines()
    if len(lines) < 2 or "|" not in lines[-1]:
        return None
    header, row = [
        [_words(x) for x in ln.strip().strip("|").split("|")] for ln in lines[-2:]
    ]
    if len(row) != len(header) or len(row) < 2 or not all(row):
        return None
    if len(set(header[1:])) != len(header) - 1:
        return None
    return {f"{row[0]} {c}": v for c, v in zip(header[1:], row[1:], strict=True)}


_Match = Literal["affirmed", "value", "unit", "negation", "rule", "omitted", "ambiguous", "fragment", "unrelated"]


def _statement(plain: str, fact: Fact) -> _Match:
    """Without a frame only an annotated full statement can establish the claim."""
    result: _Match = "unrelated"
    actual = plain.split()
    for text in fact.evidence:
        expected = _words(text)
        if not text.rstrip().endswith((".", "!", "…")) or not re.search(r"[^\W\d_]", text):
            if _contains(plain, text):
                result = "fragment"
            continue
        if plain == expected:
            return "affirmed"
        words = expected.split()
        # One added or dropped negation, with the rest of the proposition unchanged.
        if (abs(actual.count("не") - words.count("не")) == 1
                and [x for x in actual if x != "не"] == [x for x in words if x != "не"]):
            result = "negation"
        # Compare a single changed numeric slot, keeping every other word fixed.
        # Multiple values may denote different conditions and need an explicit frame.
        slots = [i for i, word in enumerate(words) if re.fullmatch(r"[-+−]?\d[\d:.,/-]*", word)]
        if len(slots) == 1 and len(words) == len(actual):
            position = slots[0]
            words[position] = actual[position]
            if words == actual and re.fullmatch(r"[-+−]?\d[\d:.,/-]*", actual[position]):
                result = "value"
        elif result == "unrelated" and _contains(plain, text):
            result = "fragment"
    return result


def _match(text: str, fact: Fact) -> _Match:
    """Accept an annotated whole proposition or a fully parsed subject–predicate frame."""
    plain = _words(text)
    if not plain:
        return "unrelated"
    if any(_contains(plain, x) for x in fact.conflicts):
        return "rule"
    # Structural headings are available for matching, but do not displace a
    # complete binding in the sentence. Never remove ordinary prose or a table.
    body = _words(re.sub(r"(?m)^\s*#{1,6}[ \t]+[^\n]*\n", "", text))
    if any(_words(x) in (plain, body) for x in fact.variants):
        return "affirmed"
    if not fact.subject:
        return _statement(body, fact)

    result = _binding(plain, fact)
    if result == "unrelated" and body != plain:
        return _binding(body, fact)
    return result


def _binding(plain: str, fact: Fact) -> _Match:
    scope = _words(" ".join(fact.conditions))
    qualified = not scope
    if scope and plain.startswith(scope + " "):
        plain = plain[len(scope) + 1:]
        qualified = True
    elif scope and plain.endswith(" " + scope):
        plain = plain[:-len(scope) - 1]
        qualified = True
    subject, relation = _words(fact.subject or ""), _words(fact.relation or "")
    phrase = plain.removeprefix(subject + " ")
    if phrase == plain:
        return "unrelated"
    negative = phrase.startswith("не ")
    predicate = phrase.removeprefix("не ")
    if not predicate.startswith(relation + " "):
        return "unrelated"
    actual = predicate[len(relation) + 1:]
    expected = _words(f"{fact.value} {fact.unit or ''}")
    if not qualified:
        # Another condition can legitimately have a different value.
        return "omitted" if actual == expected else "ambiguous"
    if actual == expected:
        return "affirmed" if negative == fact.negated else "negation"
    if actual == _words(fact.value or "") and fact.unit:
        return "omitted"
    # A longer tail may contain another assertion or an unparsed restriction.
    if len(actual.split()) == len(expected.split()) and negative == fact.negated:
        if fact.unit and actual.startswith(_words(fact.value or "") + " "):
            return "unit"
        return "value"
    return "ambiguous"


def _column(table: dict[str, str], fact: Fact) -> tuple[str, _Match] | None:
    """A heading may supply the unit unless the cell already specifies it."""
    key = _words(f"{fact.subject} {fact.relation}")
    unit = _words(fact.unit or "")
    if key in table:
        return key, _binding(f"{key} {table[key]}", fact)
    column = f"{key} {unit}"
    if unit and column in table:
        value = table[column]
        if value == _words(fact.value or "") or re.fullmatch(r"[-+−]?\d[\d:.,/-]*", value):
            value += " " + unit
        return column, _binding(f"{key} {value}", fact)
    return None


@dataclass
class _Reading:
    source: str
    text: str
    affirmed: set[int] = field(default_factory=set)
    contradicted: dict[int, Cause] = field(default_factory=dict)
    omitted: set[int] = field(default_factory=set)
    unresolved: set[int] = field(default_factory=set)
    related: bool = False
    useful: bool = False
    incomplete: bool = False


def _read(facts: tuple[Fact, ...], parts: Parts) -> list[_Reading]:
    result = []
    for source, text in parts:
        for unit in units((text,)):
            row = _Reading(source, unit)
            table = _table(unit)
            covered: set[str] = set()
            for fact in facts:
                cell = _column(table, fact) if table and fact.subject else None
                if cell:
                    name, match = cell
                    if match == "affirmed" and (not source or source == fact.source):
                        covered.add(name)
                else:
                    match = _match(unit, fact)
                if match not in ("unrelated", "fragment"):
                    row.related = True
                if match in ("value", "unit", "negation", "rule"):
                    row.contradicted[fact.id] = match
                if source and source != fact.source:
                    continue
                if match == "affirmed":
                    row.affirmed.add(fact.id)
                elif match == "omitted":
                    row.omitted.add(fact.id)
                elif match in ("fragment", "ambiguous"):
                    row.unresolved.add(fact.id)
                if any(_contains(_words(unit), x) for x in fact.useful):
                    row.useful = True
            # Model-authored headings may themselves introduce facts absent
            # from the body. They are not verified display metadata.
            row.incomplete = bool(
                (table and covered != table.keys()) or (not source and _HEADING.search(unit))
            )
            result.append(row)
    return result


def _cause(reasons: set[Cause]) -> Cause:
    return next(iter(reasons)) if len(reasons) == 1 else "multiple"


def _claim(row: _Reading, support: list[_Reading]) -> tuple[Claim, Cause | None]:
    # An offline quotation must refer to its own document. A generated claim can
    # only be supported by what was actually sent in this request.
    rows = [x for x in support if not row.source or x.source == row.source]
    positive = {i for x in rows for i in x.affirmed}
    negative = {i for x in rows for i in x.contradicted}
    # The same fact can occur on both sides. Neither side alone proves the
    # answer wrong. An independent, unambiguous contradiction still counts.
    reasons = {x.contradicted[i] for i in (row.affirmed & negative) - positive
               for x in rows if i in x.contradicted}
    reasons.update(row.contradicted[i] for i in (row.contradicted.keys() & positive) - negative)
    if reasons:
        return "contradicted", _cause(reasons)
    if (row.affirmed | row.contradicted.keys()) & positive & negative:
        return "unknown", None
    if row.omitted:
        return "unsupported", None
    if row.incomplete:
        return "unknown", None
    if row.affirmed:
        if row.affirmed <= positive:
            return "supported", None
        if any(row.affirmed & x.unresolved for x in rows):
            return "unknown", None
        return "unsupported", None
    if row.contradicted:
        if any(row.text == x.text and row.contradicted == x.contradicted for x in rows):
            return "supported", None
    return "unknown", None


def _offline_parts(parts: Parts, originals: dict[str, str]) -> Parts:
    """Reattach display-only headings to their next statement within the same file."""
    result: list[tuple[str, str]] = []
    for index in reversed(range(len(parts))):
        source, text = parts[index]
        if result and source == result[-1][0]:
            original = originals.get(source, "")
            title = _HEADING.match(original.lstrip())
            if (not index or source != parts[index - 1][0]) and title and title[1] == "#":
                if text == title[2].strip():
                    text = title[0].strip()
            if text and all(_HEADING.fullmatch(line) and line in original
                            for line in text.splitlines() if line.strip()):
                text += "\n" + result.pop()[1]
        result.append((source, text))
    return tuple(reversed(result))


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True), validate_return=True)
def analyze(
    facts: tuple[Fact, ...], context: Parts, answer: Parts, originals: dict[str, str],
    *, generated: bool, exhaustive: bool = False,
) -> Analysis:
    """Evaluate already captured observations, independently of answers from other methods."""
    required = {f.id for f in facts}
    if len(required) != len(facts):
        raise ValueError("duplicate fact identifier")
    inputs = _read(facts, context)
    output = _read(facts, answer if generated else _offline_parts(answer, originals))
    sources = {source for source, _ in answer}
    support = inputs if generated else _read(
        facts, tuple((s, text) for s, text in originals.items() if s in sources),
    )
    verdicts = [_claim(row, support) for row in output]
    claims = tuple(status for status, _ in verdicts)
    claim_conflicts = tuple(Conflict(item=i, cause=cause)
                            for i, (_, cause) in enumerate(verdicts, 1) if cause is not None)
    supported = None
    if any(x in ("contradicted", "unsupported") for x in claims):
        supported = False
    elif claims and "unknown" not in claims:
        supported = True

    available = {i for row in inputs for i in row.affirmed}
    # A mismatch with an external reference is not evidence of two competing
    # rules in the actual context. Require both sides of the same proposition.
    opposing: dict[int, set[Cause]] = {}
    for row in inputs:
        for key, reason in row.contradicted.items():
            if key in available:
                opposing.setdefault(key, set()).add(reason)
    conflicts = tuple(Conflict(item=i, cause=_cause(c)) for i, c in sorted(opposing.items()))
    sufficient = None
    if not context or any(row.contradicted for row in inputs):
        sufficient = False
    elif required:
        unresolved = {i for row in inputs for i in row.unresolved}
        # A quoted passage can span several units or include a caption. A
        # failed sentence parse does not prove that the source lacks the fact.
        unresolved.update(f.id for f in facts if not f.subject
                          for source, passage in context if source == f.source
                          and any(quote in passage for quote in f.evidence))
        if available == required or required - available - unresolved:
            sufficient = available == required
    correct = relevant = answer_facts = None
    if output and required:
        included = frozenset(i for row in output for i in row.affirmed)
        unknown = any(row.incomplete or not (row.affirmed or row.omitted or row.contradicted)
                      for row in output)
        if not unknown or included == required:
            answer_facts = included
        if any(row.contradicted or row.omitted for row in output):
            correct = False
        elif not unknown:
            correct = included == required
        if any(row.related for row in output):
            relevant = True
        elif exhaustive:
            relevant = False
    return Analysis(
        supported=supported, correct=correct, sufficient=sufficient, relevant=relevant,
        answer_facts=answer_facts, claims=claims,
        claim_conflicts=claim_conflicts,
        source_conflicts=conflicts if conflicts or sufficient or not context or (required and exhaustive) else None,
        useful=tuple(True if row.related or row.useful or row.unresolved else False if exhaustive else None
                     for row in inputs),
    )
