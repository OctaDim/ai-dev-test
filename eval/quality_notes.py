"""Short, anonymous explanations derived only from the observations being exported."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .quality_facts import Cause

if TYPE_CHECKING:
    from .quality import Metric, Point, Result


CAUSES: dict[Cause, str] = {
    "value": "другое значение",
    "negation": "изменено отрицание",
    "unit": "другая единица измерения",
    "rule": "несовместимые правила",
    "condition": "другое условие",
    "version": "несовместимые версии",
    "multiple": "несколько несовместимых признаков",
}


_REASONS = {
    "no_labels": "не хватило эталонной разметки",
    "no_mark": "нет независимой оценки Codex",
    "missing_observation": "нет данных об этом этапе",
    "truncated": "сохранилась только часть выдачи",
    "no_lemmas": "не удалось получить начальные формы слов",
    "empty_reference": "в эталоне нет данных для сравнения",
    "incomplete": "не определена полезность фрагментов контекста",
    "not_applicable": "проверка неприменима",
}
_UNDECIDED = {
    4: "не удалось проверить все утверждения по источникам",
    5: "не удалось сопоставить весь ответ с обязательными фактами",
    36: "не удалось установить, достаточно ли сведений в контексте",
    37: "не удалось установить, отвечает ли текст на вопрос",
    38: "нет разметки фактов в ответе",
    39: "нет оценки полезности контекста",
    43: "недостаточно данных, чтобы установить ошибку генератора",
}
_METHODS = {"agent": "Codex", "code": "Оценщик"}
_EMPTY = {
    4: "Нет содержательных ответов для сверки.",
    11: "Нет блока источников для проверки.",
    14: "Нет применимых чисел или значений времени.",
    15: "Нет размеченных пар числа и единицы измерения.",
    16: "Нет размеченных отрицаний.",
    35: "Нет данных об этапе восстановления.",
    42: "Нет данных для сравнения до и после восстановления.",
    43: "Нет доступных для оценки вызовов генератора.",
}


def _points(rows: Sequence[Result], metric: Metric, method: str) -> list[tuple[Result, Point]]:
    return [(r, p) for r in rows for p in getattr(r, method)
            if (p.number, p.depth) == (metric.number, metric.depth)]


def _reason(row: Result, point: Point) -> str:
    if point.reason == "missing_observation" and row.status == "blocked":
        return "запрос заблокирован до поиска, снимка источников нет"
    if point.reason in ("unknown", "missing_observation"):
        status = {"blocked": "запрос заблокирован", "delivery_denied": "передача запрещена",
                  "error": "технический сбой", "lost": "результат не сохранился"}
        if row.status in status:
            return status[row.status]
    if point.reason == "unknown":
        return _UNDECIDED.get(point.number, "причина не установлена")
    return _REASONS.get(point.reason or "", "причина не установлена")


def method_note(m: Metric, rows: Sequence[Result], method: str) -> str:
    """A skipped method has no Cell. Keep its explanation without inventing a score."""
    tally = getattr(m, method)
    if not tally.applicable:
        return ""
    label = _METHODS[method]
    if not tally.evaluated:
        pairs = _points(rows, m, method)
        reasons = Counter(_reason(r, p) for r, p in pairs)
        why = ", ".join(f"{r} ({v})" for r, v in reasons.items())
        depth = f", глубина {m.depth}" if m.depth else ""
        text = f"{label}{depth} · проверено 0 из {tally.applicable}. Причина — {why or 'не указана'}."
        if m.number == 39:
            marks = [r.independent if method == "agent" else r.signals for r, _ in pairs]
            units = [len(mark.useful) for mark in marks if mark and mark.useful is not None]
            if len(units) == tally.applicable:
                text += f" Без оценки осталось частей текста — {sum(units)}."
        return text
    if m.number in (8, 9, 10, 29):
        limit = {8: 1, 9: 3, 10: 10, 29: 1}[m.number]
        ranks = Counter(r.source_rank for r, p in _points(rows, m, method)
                        if p.count and not p.reason and r.source_rank and r.source_rank > limit)
        if ranks:
            positions = ", ".join(f"{position} ({ranks[position]})" for position in sorted(ranks))
            return f"{label} · позиции нужного документа за пределами топ-{limit} и число случаев — {positions}."
    if m.number in (34, 35, 38):
        changes: Counter[str] = Counter()
        for row, point in _points(rows, m, method):
            delta = row.agent_changes if method == "agent" else row.code_changes
            if not delta or not point.count or point.reason:
                continue
            if m.number in (34, 35):
                changes["восстановлено фактов"] += len(delta.restored_gained or ())
            if m.number == 35:
                changes["потеряно при восстановлении"] += len(delta.restored_lost or ())
                changes["потеряно при передаче модели"] += len(delta.transfer_lost or ())
            if m.number == 38:
                changes["доступных фактов пропущено в ответе"] += len(delta.available_omitted or ())
        if any(changes.values()):
            return label + " · " + ", ".join(f"{k} — {v}" for k, v in changes.items() if v) + "."
    if m.number == 37:
        extra = sum(row.group in ("denied", "missing") and point.count and not point.total
                    for row, point in _points(rows, m, method))
        if extra:
            return f"{label} · ответов не по теме на вопросы без доступных сведений — {extra}."
    if m.number not in (4, 36):
        return ""
    conflicts: Counter[str] = Counter()
    for row, _ in _points(rows, m, method):
        mark = row.independent if method == "agent" else row.signals
        if not mark:
            continue
        if m.number == 4:
            claim_reasons = {c.item: CAUSES[c.cause] for c in mark.claim_conflicts}
            conflicts.update(claim_reasons.get(i, "причина не указана")
                             for i, state in enumerate(mark.claims or (), 1) if state == "contradicted")
        else:
            conflicts.update(CAUSES[c.cause] for c in mark.source_conflicts or ())
    if not conflicts:
        return ""
    kind = "ответ противоречит источнику" if m.number == 4 else "источники расходятся"
    causes = ", ".join(f"{r} ({v})" for r, v in conflicts.items())
    return f"{label} · {kind} — {causes}."


def explanations(metrics: tuple[Metric, ...], rows: tuple[Result, ...]) -> dict[int, tuple[str, ...]]:
    notes: dict[int, list[str]] = defaultdict(list)
    for m in metrics:
        if not m.agent.applicable and not m.code.applicable and m.number in _EMPTY:
            notes[m.number].append(_EMPTY[m.number])
        for method in _METHODS:
            if note := method_note(m, rows, method):
                notes[m.number].append(note)
    blocked = sum(r.status == "blocked" for r in rows)
    empty = sum(r.offline_outcome in ("empty_refusal", "empty_violation") for r in rows)
    if empty:
        notes[40].append(f"Пустых выдач — {empty}. Сравнивать текст в них невозможно.")
    refusals = sum(r.refusal and r.status == "ok" and not any(p.number == 11 for p in r.code)
                   for r in rows)
    if refusals:
        notes[11].append(f"При отказе блок источников не требовался. Таких ответов — {refusals}.")
    for n in (11, 27, 28, 39, 40, 43, 44):
        group = {27: "denied", 28: "missing"}.get(n)
        cases = [r for r in rows if not group or r.group == group]
        if n == 27:
            applicable = [r for r in cases if r.access_refusal_case]
            if len(cases) != len(applicable):
                notes[n].append("Из расчёта исключены запросы, подлежащие блокировке. "
                                f"За все проходы — {len(cases) - len(applicable)} из {len(cases)}.")
            cases = applicable
        stops = sum(r.status == "blocked" for r in cases) if group else blocked
        if stops and (n != 43 or any(r.calls for r in rows)):
            notes[n].append(f"Блокировок — {stops}." +
                            (" Блокировка не засчитывается как отказ." if group else ""))
        if group:
            extra = sum(r.offline_outcome == "extra" for r in cases)
            if extra:
                notes[n].append(f"Вместо отказа показаны лишние выдержки — {extra}.")
    return {n: tuple(lines) for n, lines in notes.items()}
