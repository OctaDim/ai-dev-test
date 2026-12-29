"""Text comparisons on saved excerpts or a standalone generated answer."""
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache
from importlib import import_module
import math
import re

from pydantic import ConfigDict, TypeAdapter, ValidationError, model_validator, validate_call

from app.context import _BREAK, _tables
from .metrics import Strict, Text

_STRICT = ConfigDict(strict=True, hide_input_in_errors=True)
_WORD = re.compile(r"[^\W\d_]+|\d+")
_FORMS = TypeAdapter(list[Text], config=_STRICT)


def russian_lemmatizer() -> Callable[[str], str | None] | None:
    """Create a per-run analyzer and bounded cache. Use the installed Russian dictionary."""
    try:
        analyzer = import_module("pymorphy3").MorphAnalyzer(
            path=import_module("pymorphy3_dicts_ru").get_path(), lang="ru",
        )
    except (ImportError, OSError, ValueError):
        return None

    @lru_cache(maxsize=8192)
    def lemma(word: str) -> str | None:
        if not word:
            return None
        try:
            forms = _FORMS.validate_python(analyzer.normal_forms(word))
        except (ValidationError, OSError):
            return None
        return forms[0].casefold().replace("ё", "е") if forms else None

    return lemma


def _words(text: str) -> tuple[str, ...]:
    return tuple(_WORD.findall(text.casefold().replace("ё", "е")))


class TextLabels(Strict):
    """None selects the reference parser. An empty tuple explicitly excludes the check."""

    numbers: tuple[Text, ...] | None = None
    quantities: tuple[tuple[Text, Text], ...] | None = None
    negations: tuple[Text, ...] | None = None

    @model_validator(mode="after")
    def _validate_labels(self) -> "TextLabels":
        for value in (*(self.numbers or ()), *(n for n, _ in self.quantities or ())):
            _value(value)
        if any(not re.fullmatch(r"[^\W\d_]+", mark) for mark in self.negations or ()):
            raise ValueError("expected whole negation markers")
        return self


def _prose(text: str) -> Iterator[str]:
    start = 0
    for end in _BREAK.finditer(text):
        if end["prefix"] or end[0].lstrip().startswith("#"):
            continue
        if end["stop"] == "." and "\n" not in end[0] and text[end.end():end.end()+1].islower():
            continue
        if sentence := text[start:end.end()].strip():
            yield sentence
        start = end.end()
    if sentence := text[start:].strip():
        yield sentence


@validate_call(config=_STRICT, validate_return=True)
def units(parts: tuple[str, ...]) -> tuple[str, ...]:
    """Split each passage separately. A Markdown row travels with its column headers."""
    result: list[str] = []
    for text in parts:
        start = 0
        for rows, headers in _tables(text):
            result.extend(_prose(text[start:rows[0][0]]))
            lines = [text[a:b].strip() for a, b in rows]
            result.extend("\n".join([*lines[:headers-1], row]) for row in lines[headers:])
            start = rows[-1][1]
        result.extend(_prose(text[start:]))
    return tuple(result)


# Fixed, domain-independent lexical rules. Labels may select a subset of the
# values and add literal units. No conversion between different units is inferred.
_SMALL = (
    "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать "
    "двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать "
    "восемнадцать девятнадцать"
).split()
_CARDINAL = {word: n for n, word in enumerate(_SMALL)}
_CARDINAL.update({word: n * 10 for n, word in enumerate(
    "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(), 2
)})
_CARDINAL.update({word: n * 100 for n, word in enumerate(
    "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(), 1
)})
_CARDINAL.update({w[:-1] + "и": n for w, n in _CARDINAL.items() if w.endswith("ь")})
_CARDINAL.update({
    "одна": 1, "одно": 1, "одну": 1, "одного": 1, "одной": 1, "две": 2,
    "двух": 2, "трех": 3, "четырех": 4, "восьми": 8, "сорока": 40, "ста": 100,
    "пятидесяти": 50, "шестидесяти": 60, "семидесяти": 70, "восьмидесяти": 80,
})
_NUM = re.compile(
    r"(?<!\w)(?<![^\W\d_][-‑])(?<!\d[.,:])"
    r"(?:[+\-−]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
    r"(?::\d{2}(?::\d{2})?|[.,]\d+)?(?![.,:]\d)"
    r"(?=\b|(?:кг|мм|м|км|мин|ч|сек|мл|л|руб)\b)|[^\W\d_]+\b)", re.I,
)
_THOUSAND = re.compile(r"[ \t]*тысяч(?:а|и|у|ей)?\b", re.I)


def _decimal(s: str) -> str:
    s = "".join(s.split())
    if ":" in s:
        return ":".join(n.zfill(2) for n in s.split(":"))
    value, _, fraction = s.lstrip("+-−").replace(",", ".").partition(".")
    number = (value.lstrip("0") or "0") + ("." + fraction.rstrip("0")).rstrip(".")
    return "-" + number if number != "0" and s.startswith(("-", "−")) else number


def _cardinals(text: str) -> Iterator[tuple[str, int, int]]:
    """Emit a single span for a complete numeral, including compound words."""
    start = end = total = previous = 0
    for match in _NUM.finditer(text):
        word = match[0].casefold().replace("ё", "е")
        n = _CARDINAL.get(word)
        if end:
            if n and text[end:match.start()].isspace() and (
                (previous >= 100 and n < 100) or (20 <= previous <= 90 and n < 10)
            ):
                total += n
                previous, end = n, match.end()
                continue
            yield str(total), start, end
            end = 0
        if n is not None:
            total = previous = n
            start, end = match.span()
        elif word[-1].isdecimal():
            yield _decimal(word), match.start(), match.end()
        elif _THOUSAND.fullmatch(word):
            yield "1000", match.start(), match.end()
    if end:
        yield str(total), start, end


def _numbers(text: str) -> Iterator[tuple[str, int, int]]:
    """Join a thousands prefix and its remainder before accepting exact values."""
    prefix = start = end = 0
    for value, a, b in _cardinals(text):
        if prefix:
            if b <= end:
                continue
            if text[end:a].isspace() and value.isdecimal() and len(value) <= 3:
                yield str(prefix + int(value)), start, b
                prefix = 0
                continue
            yield str(prefix), start, end
            prefix = 0
        if value == "1000" and _THOUSAND.fullmatch(text[a:b]):
            prefix, start, end = 1000, a, b
        elif value.isdecimal() and len(value) <= 3 and (scale := _THOUSAND.match(text, b)):
            prefix, start, end = int(value) * 1000, a, scale.end()
        else:
            yield value, a, b
    if prefix:
        yield str(prefix), start, end


def _values(text: str) -> set[str]:
    values = set()
    hour, end = "", 0
    for value, a, b in _numbers(text):
        values.add(value)
        if hour and value.isdecimal() and len(value) <= 2 and int(value) < 60:
            if (re.fullmatch(r"[ \t]*ч(?:ас(?:а|ов)?)?\.?[ \t]*", text[end:a], re.I)
                    and re.match(r"[ \t]*мин(?:ута|уту|уты|ут)?\b", text[b:], re.I)):
                values.add(f"{hour.zfill(2)}:{value.zfill(2)}")
        hour = value if value.isdecimal() and len(value) <= 2 and int(value) < 24 else ""
        end = b
    return values


def _value(raw: str) -> str:
    values = list(_numbers(raw))
    if len(values) != 1 or values[0][1:] != (0, len(raw)):
        raise ValueError("invalid number label")
    return values[0][0]


_UNITS = {
    name: aliases.split() for name, aliases in {
        "день": "день дня дней дни днях дн",
        "сутки": "сутки суток сутках сут",
        "час": "час часа часов часы часах ч",
        "минута": "минута минуту минуты минут минутах мин",
        "секунда": "секунда секунду секунды секунд секундах сек с",
        "неделя": "неделя неделю недели недель неделях нед",
        "месяц": "месяц месяца месяцы месяцев месяцах мес",
        "год": "год года лет годы годах",
        "процент": "процент процента процентов %",
        "рубль": "рубль рубля рублей руб ₽",
        "килограмм": "килограмм килограмма килограммов кг",
        "метр": "метр метра метров м",
        "километр": "километр километра километров км",
        "миллиметр": "миллиметр миллиметра миллиметров мм",
        "литр": "литр литра литров л",
        "символ": "символ символа символов",
        "раз": "раз раза",
    }.items()
}
_ALIASES = {form: name for name, forms in _UNITS.items() for form in forms}
_UNIT = re.compile(r"(?:(рабоч|календарн)[а-яё]*\s+)?([^\W\d_]+|[%₽])")


def _unit(text: str, custom: set[str]) -> str | None:
    text = text.lstrip(" \t\u00a0\u202f").casefold()
    for literal in sorted(custom, key=len, reverse=True):
        if text.startswith(literal) and not re.match(r"\w", text[len(literal):]):
            return literal
    match = _UNIT.match(text)
    if match and (canonical := _ALIASES.get(match[2])):
        return (match[1] or "") + canonical
    return None


def _quantities(text: str, custom: set[str]) -> Iterator[tuple[str, str]]:
    for value, _, end in _numbers(text):
        if unit := _unit(text[end:], custom):
            yield value, unit
    for rows, headers in _tables(text):
        cells = [
            re.split(r"(?<!\\)\|", text[a:b].strip().strip("|")) for a, b in rows
        ]
        for row in cells[headers:]:
            for i, cell in enumerate(row):
                for value, _, end in _numbers(cell):
                    if cell[end:].strip():
                        continue  # Explicit in-cell unit overrides the column heading.
                    for header in cells[:headers-1]:
                        if i >= len(header):
                            continue
                        column = header[i]
                        for match in _UNIT.finditer(column.casefold()):
                            if unit := _unit(column[match.start():], custom):
                                yield value, unit
                                break


def _formal(
    number: int, reference: str, parts: tuple[str, ...], labels: TextLabels,
) -> tuple[int, int] | None:
    if number == 14:
        numbers = (
            _values(reference) if labels.numbers is None
            else {_value(s) for s in labels.numbers}
        )
        found = {value for part in parts for value in _values(part)}
        return (int(numbers <= found), 1) if numbers else None
    if number == 15:
        custom: set[str] = set()
        if labels.quantities is None:
            pairs = set(_quantities(reference, custom))
        else:
            pairs = set()
            for n, name in labels.quantities:
                canonical = _unit(name, set())
                if not canonical:
                    canonical = name.casefold().strip()
                    custom.add(canonical)
                pairs.add((_value(n), canonical))
        seen = {pair for part in parts for pair in _quantities(part, custom)}
        return (int(pairs <= seen), 1) if pairs else None
    marks = (
        Counter(w for w in re.findall(r"\w+", reference.casefold())
                if w in {"не", "нет", "без", "ни", "нельзя"})
        if labels.negations is None else Counter(w.casefold() for w in labels.negations)
    )
    present = Counter(w for part in parts for w in re.findall(r"\w+", part.casefold()))
    return (int(marks <= present), 1) if marks else None


def _grams(words: tuple[str, ...]) -> Counter[str]:
    return Counter(
        padded[i:i+n]
        for word in words
        for padded in (" " + word + " ",)
        for n in (3, 4, 5)
        for i in range(len(padded) - n + 1)
    )


def _cosine(a: Counter[str], b: Counter[str], weight: Callable[[str], float] | None = None) -> float:
    def square(w: str) -> float:
        return 1.0 if weight is None else weight(w) ** 2

    def norm(counts: Counter[str]) -> float:
        return sum(freq ** 2 * square(w) for w, freq in counts.items())

    denominator = math.sqrt(norm(a) * norm(b))
    if not denominator:
        return 0.0
    return min(1.0, sum(freq * b[w] * square(w) for w, freq in a.items()) / denominator)


def _rouge_l(query: tuple[str, ...], answer: tuple[str, ...]) -> float:
    # One row of the LCS recurrence, with the shorter text on the horizontal axis.
    if len(query) > len(answer):
        query, answer = answer, query
    row = [0] * (len(query) + 1)
    for word in answer:
        previous = 0
        for i, target in enumerate(query, 1):
            old = row[i]
            row[i] = previous + 1 if word == target else max(row[i-1], old)
            previous = old
    return 2 * row[-1] / (len(query) + len(answer))


class Corpus:
    """One column's unique non-empty sentence and table row units, counted once each."""

    @validate_call(config=_STRICT)
    def __init__(self, texts: Sequence[tuple[str, ...]]):
        counts: Counter[str] = Counter()
        total = 0
        self.size = 0
        for unit in {unit for parts in texts for unit in units(parts)}:
            words = _words(unit)
            if words:
                counts.update(set(words))
                total += len(words)
                self.size += 1
        self.df = counts
        self.average = total / self.size if self.size else 0.0

    def _idf(self, word: str) -> float:
        return 1 + math.log((self.size + 1) / (self.df[word] + 1))

    def _bm25(self, query: tuple[str, ...], words: tuple[str, ...]) -> float:
        freq = Counter(words)
        length = 1.2 * (0.25 + 0.75 * len(words) / self.average)
        # Repeated terms in the reference retain their multiplicity.
        return sum(
            math.log1p((self.size - self.df[w] + 0.5) / (self.df[w] + 0.5))
            * freq[w] * 2.2 / (freq[w] + length)
            for w in query if freq[w]
        )

    @validate_call(config=_STRICT, validate_return=True)
    def measure(
        self, number: int, reference: str, parts: tuple[str, ...], labels: TextLabels | None = None,
        lemmatize: Callable[[str], str | None] | None = None,
    ) -> tuple[float | int, int] | None:
        """Return an unreduced contribution, or None when there is no measurement."""
        if number in (14, 15, 16):
            return _formal(number, reference, parts, labels or TextLabels())
        if number == 17:
            return (int(any(reference in part for part in parts)), 1) if reference.strip() else None
        query = _words(reference)
        if not query:
            return None
        if number in (18, 20):
            response = tuple(w for part in parts for w in _words(part))
            if number == 20:
                if lemmatize is None:
                    return None
                lemmas: dict[str, str] = {}
                for w in set(query + response):
                    lemma = w if w.isdecimal() else lemmatize(w)
                    if not lemma:
                        return None
                    lemmas[w] = lemma
                query = tuple(lemmas[w] for w in query)
                response = tuple(lemmas[w] for w in response)
            return (Counter(query) & Counter(response)).total(), len(query)

        if number not in (22, 23, 24, 25):
            raise ValueError("unknown text metric")
        best = 0.0
        for unit in units(parts):
            if not (words := _words(unit)):
                continue
            if number in (22, 23) and not self.size:
                return None
            if number == 22:
                score = _cosine(Counter(query), Counter(words), self._idf)
            elif number == 23:
                score = self._bm25(query, words)
            elif number == 24:
                score = _cosine(_grams(query), _grams(words))
            else:
                score = _rouge_l(query, words)
            best = max(best, score)
        return best, 1
