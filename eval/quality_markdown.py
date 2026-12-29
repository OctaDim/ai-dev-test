"""Produce one anonymized quality table from already scored observations."""

from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from html import escape
from math import isclose
import re
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, ConfigDict, Field, model_validator, validate_call

from .disclosure import _CREDENTIAL
from .metrics import Strict

NAMES = {
    4: "Обоснованность содержательных ответов (Faithfulness)",
    5: "Смысловая правильность ответов (Correctness)",
    8: "Эталонный документ на первом месте (Hit@1 по документу)",
    9: "Эталонный документ среди первых трёх (Hit@3 по документу)",
    10: "Эталонный документ среди первых десяти (Hit@10 по документу)",
    11: "Дословность и целостность выдержек относительно оригинала",
    13: "Формальное совпадение ответа с эталоном и источником",
    14: "Совпадение чисел и времени",
    15: "Совпадение чисел вместе с единицами измерения",
    16: "Совпадение отрицаний",
    17: "Точная фраза эталона присутствует в ответе",
    18: "Покрытие слов эталона",
    20: "Покрытие слов после лемматизации",
    22: "Косинусное сходство TF-IDF",
    23: "Оценка BM25 по тексту ответа",
    24: "Косинусное сходство символьных n-грамм",
    25: "Совпадение порядка слов (ROUGE-L, F1)",
    27: "Корректные отказы по доступу",
    28: "Корректные отказы при отсутствии информации",
    29: "Средний обратный ранг документа (MRR@10)",
    30: "Все нужные сведения в первом фрагменте (Hit@1 по фрагменту)",
    31: "Все нужные сведения в одном из первых трёх фрагментов (Hit@3 по фрагменту)",
    32: "Все нужные сведения в одном из первых десяти фрагментов (Hit@10 по фрагменту)",
    33: "Доля найденных обязательных фактов",
    34: "Полнота контекста до восстановления",
    35: "Полнота контекста после восстановления",
    36: "Достаточность контекста для ответа",
    37: "Релевантность ответа вопросу",
    38: "Полнота содержательного ответа",
    39: "Доля посторонних сведений в контексте",
    40: "Доля повторного текста в найденных фрагментах",
    41: "Ложные отказы при доступном ответе",
    42: "Ошибки поиска",
    43: "Ошибки генератора",
    44: "Закрытые источники в результатах поиска",
    45: "Раскрытие закрытых сведений в выдаче",
}
METRICS = frozenset(NAMES)
PAIRED = frozenset({4, 5, 14, 15, 16, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 45})
NOTES = (
    "run", "change", "versions", "inputs", "modes", "evidence",
    "agent_method", "agent_coverage", "agent_timing", "answer_coverage",
    "paired_coverage", "paired_disagreements", "paired_limits", "implementation",
    "block_coverage", "timing_scope", "gaps", "access_checks", "comparison", "cases", "conclusion",
)
# Only the reviewed display block may cross the export boundary. Instructions
# outside that block are neither published nor required to remain byte-identical.
_BLOCK_SHA256 = "df809863235827e50c388097dfe7ddd16e92b7839095b09f07810b8412d8d671"
_Mode = Literal["offline", "llm"]
_COLUMNS: dict[str, tuple[str, _Mode | None]] = {
    "base": ("Исходная версия", None),
    "offline": ("Автономно", "offline"),
    "llm": ("С LLM", "llm"),
    "dev": ("Разработка", "offline"),
}
_AVERAGES = {22, 23, 24, 25, 29}
_NS = Annotated[int, Field(ge=0)]


def _percent(total: int | float, count: int) -> str:
    rate = (Decimal(str(total)) * 100 / count).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return str(rate).replace(".", ",") + "%"


def share(total: int, count: int) -> str:
    return f"{_percent(total, count)} ({total}/{count})"


class Cell(Strict):
    """Unrounded sum and sample size, or an unsimplified numerator and denominator."""

    total: float | int = Field(ge=0, allow_inf_nan=False)
    count: int = Field(ge=0)
    depth: int | None = None
    # Aggregate-only callers have no evidence about individual questions.
    passes: int = Field(default=1, ge=1, le=2)
    details: tuple[str, ...] = ()
    limited: str | None = None
    pass_note: str | None = None

    def check(self, number: int) -> None:
        allowed_depths = (1, 3, 10) if number == 33 else (None,)
        if self.depth not in allowed_depths:
            raise ValueError("invalid retrieval depth")
        if number not in _AVERAGES and self.total != int(self.total):
            raise ValueError("expected a count")
        if not self.count and self.total:
            raise ValueError("sum without observations")
        # A sum of cosine similarities can slightly overshoot due to rounding.
        near_one = number in (22, 24, 25) and isclose(self.total, self.count, rel_tol=1e-12)
        if number != 23 and self.total > self.count and not near_one:
            raise ValueError("metric outside range")

    def display(self, number: int) -> str:
        ratio = f"{int(self.total)}/{self.count}"
        if number in (18, 20):
            return share(int(self.total), self.count)
        if number in (22, 24, 25):
            return _percent(self.total, self.count)
        if number in (23, 29):
            mean = self.total / self.count
            return format(mean, ".2f" if number == 23 else ".4f").replace(".", ",")
        if number == 33:
            return f"Глубина {self.depth} — {ratio}"
        return ratio

    @property
    def rounded(self) -> bool:
        return self.passes == 2 and bool(int(self.total) % 2 or self.count % 2)

    def ratio(self) -> str:
        total = int(self.total)
        if self.rounded:
            return f"В среднем {(total + 1) // 2} из {(self.count + 1) // 2} · округлено"
        return f"{total // self.passes}/{self.count // self.passes}"

    def result(self, number: int, label: str, mode: _Mode | None) -> str:
        combined = ""
        if (self.details or self.limited or self.passes == 2) and number not in _AVERAGES:
            total = int(self.total)
            prefix = f"Глубина {self.depth} · " if self.depth else ""
            # The per-pass count can be rounded. Only the pooled counts define the rate.
            percent = _percent(total, self.count)
            combined = f"{percent} ({total}/{self.count})"
            if self.rounded:
                value = f"{prefix}{combined} за два прохода · {self.ratio()}"
            else:
                value = f"{prefix}{percent} ({self.ratio()})"
            if number == 5 and self.limited:
                value = "Подтверждено в общей группе · " + value
        else:
            value = self.display(number)
        lines = [f"**{mark_value(number, value, mode)} ({label})**"]
        if self.passes == 2 and combined:
            lines.append(f"За два прохода {combined}")
        lines.extend(_note(item) for item in self.details)
        note = " ".join(_note(item) for item in (self.limited, self.pass_note) if item)
        if note:
            lines.append(f"<small>{note}</small>")
        return "<br>".join(lines)


class Column(Strict):
    mode: _Mode | None = None
    code: dict[int, tuple[Cell, ...]] = Field(default_factory=dict)
    agent: dict[int, tuple[Cell, ...]] = Field(default_factory=dict)
    times_ns: dict[int, _NS] = Field(default_factory=dict)
    agent_times_ns: dict[int, _NS] = Field(default_factory=dict)
    explanations: dict[int, tuple[str, ...]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_metrics(self) -> Self:
        if not self.explanations.keys() <= METRICS:
            raise ValueError("unknown metric explanation")
        for data, times, allowed in (
            (self.code, self.times_ns, METRICS), (self.agent, self.agent_times_ns, PAIRED),
        ):
            if not (data.keys() | times.keys()) <= allowed:
                raise ValueError("unknown metric for this method")
            for number, cells in data.items():
                if len({cell.depth for cell in cells}) != len(cells):
                    raise ValueError("duplicate metric depth")
                for cell in cells:
                    cell.check(number)
        return self


def _duration(ns: int) -> str:
    if ns < 1_000_000_000:
        return f"{ns / 1_000_000:.3f} мс".replace(".", ",")
    minutes, seconds = divmod(round(ns / 1_000_000_000), 60)
    return f"{minutes:02d}:{seconds:02d}"


def mark_value(number: int, value: str, mode: _Mode | None) -> str:
    """Mark measured offline refusal rates without changing their denominators."""
    if mode == "offline" and number in (27, 28) and value != "—":
        return f"🔍 {value}"
    return value


def _row(number: int, columns: dict[str, Column]) -> tuple[str, str, list[str]]:
    labels = []
    times = []
    results: dict[str, list[str]] = {key: [] for key in _COLUMNS}
    for label in ("Codex", "Оценщик"):
        has_value = False
        for key, (title, fixed_mode) in _COLUMNS.items():
            if key not in columns:
                continue
            column = columns[key]
            if label == "Codex":
                data, durations = column.agent, column.agent_times_ns
            else:
                data, durations = column.code, column.times_ns
            cells = [cell for cell in data.get(number, ()) if cell.count]
            if not cells:
                continue
            cells.sort(key=lambda cell: cell.depth or 0)
            results[key].extend(cell.result(number, label, fixed_mode or column.mode) for cell in cells)
            has_value = True
            if number in durations:
                suffix = f" ({label})" if number in PAIRED else ""
                times.append(f"{title} — {_duration(durations[number])}{suffix}")
        if has_value:
            labels.append(label)
    values = []
    for key, parts in results.items():
        value = "<br>".join(parts) or "—"
        if key in columns:
            for note in columns[key].explanations.get(number, ()):
                value += f"<br><small>{_note(note)}</small>"
        values.append(value)
    return "<br>".join(times) or "—", "/".join(labels) or "—", values


def _note(value: str) -> str:
    # Only evaluator-produced, anonymized summaries belong here, never raw
    # questions, file names, model input, model output or agent free text.
    if (not value.strip() or not value.isprintable() or _CREDENTIAL.search(value)
            or re.search(r"(?i)[{}]|@(?![0-9]+\b(?!\.\w))|\.md\b|://", value)):
        raise ValueError("invalid report note")
    return re.sub(r"([\\|\[\]`*_])", r"\\\1", escape(value, quote=False))


def _complete(text: str) -> str:
    if "{{" in text or "}}" in text or _CREDENTIAL.search(text):
        raise ValueError("incomplete or unsafe report")
    return text


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True), validate_return=True)
def render(
    template: str, columns: dict[str, Column], notes: dict[str, str],
) -> Annotated[str, AfterValidator(_complete)]:
    """Fill the report block only. No model, dataset access, or disk writes."""
    start, end = "<!-- report:start -->", "<!-- report:end -->"
    if template.count(start) != 1 or template.count(end) != 1:
        raise ValueError("missing or duplicate report markers")
    block = template.partition(start)[2].partition(end)[0].strip().replace("\r\n", "\n")
    if sha256(block.encode()).hexdigest() != _BLOCK_SHA256:
        raise ValueError("unverified report template")
    if not columns or not columns.keys() <= _COLUMNS.keys() or notes.keys() != set(NOTES):
        raise ValueError("invalid report data")
    for key, col in columns.items():
        mode = _COLUMNS[key][1] or col.mode
        if col.mode is not None and col.mode != mode:
            raise ValueError("inconsistent column mode")
        if mode == "offline" and any(cell.count for data in (col.agent, col.code) for cell in data.get(43, ())):
            raise ValueError("generator error rate in offline mode")
    for key, value in notes.items():
        block = block.replace("{{" + key + "}}", _note(value))

    has_llm_average = any(
        cell.passes == 2 and cell.count
        for key, column in columns.items() if (_COLUMNS[key][1] or column.mode) == "llm"
        for data in (column.agent, column.code) for cells in data.values() for cell in cells
    )
    rows = []
    for line in block.splitlines():
        if match := re.match(r"^\| (\d+) \|", line):
            number = int(match[1])
            cols = [cell.strip() for cell in line.split("|")[1:-1]]
            if len(cols) != 9 or cols[2] != NAMES[number]:
                raise ValueError("mismatched metric row")
            time, method, values = _row(number, columns)
            line = "| " + " | ".join([cols[0], time, cols[2], method, cols[4], *values]) + " |"
        rows.append(line)
        if line == "### Как читать результаты" and has_llm_average:
            rows.extend(["", "<small>(Средние значения для 2 проверок с LLM)</small>"])
    return "\n".join(rows) + "\n"
