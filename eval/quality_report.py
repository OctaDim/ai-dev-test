"""Entry points for scoring completed observations without a model or a judge."""
import argparse
from datetime import date
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import TypeVar

from app.llm import unique_fields
from .metrics import Strict
from .quality import Metric, Quality, Result, _tally, evaluate_quality
from .quality_facts import Cause
from .quality_inputs import Annotations, Batch, capture_offline
from .quality_markdown import NAMES, _complete, mark_value, render

T = TypeVar("T", bound=Strict)


def _read(path: Path, model: type[T]) -> T:
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("invalid observation file")
    data = path.read_bytes()
    json.loads(data, object_pairs_hook=unique_fields)
    return model.model_validate_json(data)


def timings(report: Quality) -> dict[int, int]:
    """Only the final reductions on already extracted observations, not inference."""
    measured = {}
    for metric in report.summary:
        if metric.number in measured or not metric.code.evaluated:
            continue
        groups = [[p for r in report.rows for p in r.code
                   if p.number == metric.number and p.depth == entry.depth]
                  for entry in report.summary if entry.number == metric.number]
        durations = []
        for _ in range(11):
            start = perf_counter_ns()
            for points in groups:
                _tally(points)
            durations.append(perf_counter_ns() - start)
        measured[metric.number] = int(median(durations))
    return measured


def _label(number: int, depth: int | None) -> str:
    level = f", глубина {depth}" if depth else ""
    return f"{NAMES[number]} (№{number}){level}"


def _coverage(m: Metric) -> str:
    def count(tally):
        return f"{tally.evaluated}/{tally.applicable}" if tally.applicable else "—"

    pair = m.paired
    values = "—"
    if pair and pair.both + pair.agent_only + pair.code_only + pair.neither:
        values = f"{pair.both} / {pair.agent_only} / {pair.code_only} / {pair.neither}"
    return (f"| {_label(m.number, m.depth)} | {count(m.agent)} | {count(m.code)} | {values} |")


_CAUSES: dict[Cause, str] = {
    "value": "другое значение",
    "negation": "изменено отрицание",
    "unit": "другая единица измерения",
    "rule": "несовместимые правила",
    "condition": "другое условие",
    "version": "несовместимые версии",
    "multiple": "несколько несовместимых признаков",
}


def _conflict_lines(rows: list[Result], cycle: int) -> list[str]:
    lines = [
        "", f"#### Противоречия, проход {cycle}", "",
        "Для ответа считаются опровергнутые утверждения, охват дан по размеченным позициям "
        "утверждений. Для источников считаются спорные факты по одному разу на вопрос, "
        "охват дан по вопросам с доступным ответом. Прочерк означает отсутствие оценки.",
        "", "| Вид | Метод | Найдено | Проверено | Причины |", "|---|---|---:|---:|---|",
    ]
    for answer, label in ((True, "Противоречия ответа источнику (№4)"),
                          (False, "Конфликты источников (№36)")):
        for independent, method in ((True, "Codex"), (False, "Оценщик")):
            total = checked = 0
            details = []
            for row in rows:
                mark = row.independent if independent else row.signals
                points = row.agent if independent else row.code
                if answer:
                    if not mark or not mark.claims or not any(p.number == 4 for p in points):
                        continue
                    reasons = {c.item: _CAUSES[c.cause] for c in mark.claim_conflicts}
                    for i, state in enumerate(mark.claims, 1):
                        total += 1
                        checked += state != "unknown"
                        if state == "contradicted":
                            cause = reasons.get(i, "причина не указана")
                            details.append(f"вопрос {row.number}, утверждение {i} — {cause}")
                elif row.group == "public":
                    total += 1
                    if not mark or (mark.source_conflicts is None and not any(
                        p.number == 36 and p.total for p in points
                    )):
                        continue
                    checked += 1
                    details.extend(f"вопрос {row.number}, факт {c.item} — {_CAUSES[c.cause]}"
                                   for c in mark.source_conflicts or ())
            count = str(len(details)) if checked else "—"
            scope = f"{checked}/{total}" if total else "—"
            reasons_text = "<br>".join(details) or "—"
            lines.append(f"| {label} | {method} | {count} | {scope} | {reasons_text} |")
    return lines


def _offline_lines(rows: list[Result], cycle: int) -> list[str]:
    lines = [
        "", f"#### Автономная выдача и отказы, проход {cycle}", "",
        "Лишние выдачи считаются по всем вопросам соответствующей группы. "
        "За них и за блокировки отказ не засчитывается. При пустом поиске обязателен "
        "точный ответ «Недостаточно данных» без источников, независимо от разметки вопроса.",
        "", "| Проверка | Результат | Номера вопросов в числителе |", "|---|---:|---|",
    ]

    def add(label: str, selected: list[Result], total: int, metric: int | None = None) -> None:
        value = f"{len(selected)}/{total}" if total else "—"
        if metric is not None:
            value = mark_value(metric, value, "offline")
        numbers = ", ".join(str(r.number) for r in selected) or "—"
        lines.append(f"| {label} | {value} | {numbers} |")

    unknown = [r for r in rows if r.status == "ok" and r.offline_outcome is None]
    for group, name, metric in (("denied", "при ограничении доступа", 27),
                                ("missing", "при отсутствии сведений", 28)):
        cases = [r for r in rows if r.group == group]
        # Never infer a measured zero from a legacy report without search evidence.
        known = any(r.offline_outcome is not None or r.status == "blocked" for r in cases)
        add(f"Лишние выдачи {name}", [r for r in cases if r.offline_outcome == "extra"],
            len(cases) if known else 0, metric)
    empty = [r for r in rows if r.offline_outcome in ("empty_refusal", "empty_violation")]
    add("Точный отказ при пустом поиске",
        [r for r in empty if r.offline_outcome == "empty_refusal"], len(empty))
    add("Нарушения при пустом поиске",
        [r for r in empty if r.offline_outcome == "empty_violation"], len(empty))
    nonempty = [r for r in rows if r.offline_outcome in ("displayed", "extra", "invalid_display")]
    add("Нарушения выдачи при непустом поиске",
        [r for r in nonempty if r.offline_outcome == "invalid_display"], len(nonempty))
    add("Блокировки", [r for r in rows if r.status == "blocked"], len(rows))
    if unknown:
        add("Нет данных для проверки этапов поиска", unknown, len(rows))
    return lines


def _details(title: str, report: Quality) -> list[str]:
    lines = ["", f"### {title}. Охват проверок", "",
             "Охват указан в вопросах за все проходы. Для сравнения берутся общие наблюдения. "
             "Для долей по фактам или единицам текста сопоставляются их номера внутри вопроса.",
             "", "| Показатель | Codex | Оценщик | Общая выборка — оба подтвердили / "
             "только Codex / только оценщик / оба отклонили |", "|---|---:|---:|---:|"]
    lines.extend(_coverage(m) for m in report.summary)
    for cycle in report.passes:
        rows = [r for r in report.rows if r.cycle == cycle]
        if report.mode == "offline":
            lines.extend(_offline_lines(rows, cycle))
        lines.extend(_conflict_lines(rows, cycle))
    kinds = {"question": "ответ", "claim": "утверждение", "fact": "факт", "unit": "единица контекста"}
    for row in report.rows:
        for d in row.differences:
            location = f"{kinds[d.kind]} {d.item}" if d.item else "ответ целиком"
            only = "Codex" if d.agent else "оценщик"
            lines.append(f"\n- {_label(d.number, d.depth)}, вопрос {row.number}, проход {row.cycle}, "
                         f"{location}. Признак подтвердил только {only}.")
    if len(report.passes) > 1:
        for cycle, items in report.passes.items():
            lines.extend(["", f"#### Проход {cycle}", "",
                          "| Показатель | Codex | Оценщик |", "|---|---:|---:|"])
            for m in items:
                a = mark_value(m.number, m.agent.display(m.number, m.depth), report.mode)
                b = mark_value(m.number, m.code.display(m.number, m.depth), report.mode)
                if a != "—" or b != "—":
                    lines.append(f"| {_label(m.number, m.depth)} | {a} | {b} |")
    return lines


def markdown(template: str, reports: dict[str, Quality], *, measure: bool = False) -> str:
    """Combine already scored columns. No private input or free-form annotation is exported."""
    columns = {}
    versions, modes, scope, differences, gaps, sources, coverage = [], [], [], [], [], [], []
    inputs, appendix = [], []
    standard = True
    names = {"base": "Исходный код", "offline": "Автономно", "dev": "Разработка", "llm": "Генерация"}
    for key, report in reports.items():
        report = Quality.model_validate(report)
        if (key == "llm" and report.mode != "llm") or (
            key in ("offline", "dev") and report.mode != "offline"
        ):
            raise ValueError("wrong report column")
        title = names[key]
        times = timings(report) if measure else {}
        col = report.column()
        columns[key] = col.model_copy(update={"times_ns": times})
        versions.append(f"{title} — приложение {report.application[:12]}, прогон {report.batch[:12]}. "
                        f"Версия разметки {report.annotations[:12]}")
        rows = report.rows
        questions = len({r.number for r in rows})
        dev = key == "dev"
        standard &= (report.dataset == ("development" if dev else "regression")
                     and questions == (22 if dev else 15))
        role = "сотрудник" if report.role == "employee" else "кадровая служба"
        inputs.append(f"{title} — {questions} разных вопросов, роль {role}, "
                      f"настройки {report.configuration[:12]}")
        appendix.extend(_details(title, report))
        model = f", модель {report.model[:12]}" if report.model else ""
        modes.append(f"{title} — {len(report.passes)} проходов, {len(rows)} наблюдений, "
                     f"{sum(r.calls for r in rows)} вызовов генератора{model}")
        free = [r for r in rows if r.calls and not r.refusal and r.status == "ok"]
        scope.append(f"{title} — разметка есть у {sum(r.independent is not None for r in rows)}/{len(rows)}"
                     + (f", оценка отказа у {sum(r.independent is not None and r.independent.refused is not None for r in free)}/{len(free)} свободных ответов" if free else ""))
        active = [m for m in report.summary if m.agent.evaluated and m.paired]
        coverage.append(f"{title} — {len(active)} парных расчётов с разметкой агента")
        for m in active:
            p = m.paired
            if p and (p.agent_only or p.code_only):
                differences.append(f"{title}, {m.name} — только агент {p.agent_only}, "
                                   f"только программа {p.code_only}")
        unavailable = [m.name for m in report.summary if m.code.applicable > m.code.evaluated]
        gaps.append(f"{title} — блокировок {sum(r.status == 'blocked' for r in rows)}, "
                    f"запретов передачи {sum(r.status == 'delivery_denied' for r in rows)}, "
                    f"сбоев {sum(r.status == 'error' for r in rows)}, "
                    f"неполный охват у {len(unavailable)} расчётов")
        block = next(m.code for m in report.summary if m.number == 11)
        sources.append(f"{title} — проверено {block.evaluated} блоков из {block.applicable} применимых")
    notes = dict(
        run=date.today().isoformat(), change="Проверка зафиксированной выдачи",
        versions=". ".join(versions), inputs=". ".join(inputs),
        modes=". ".join(modes), evidence="Методика quality-36-v1, снимки запросов",
        agent_method="Отдельная разметка готовой выдачи при наличии, без вызовов моделей оценщиком",
        agent_coverage=". ".join(scope), agent_timing="Отдельно не измерялось",
        answer_coverage="При доступном ответе отказ остаётся в знаменателе правильности",
        paired_coverage=". ".join(coverage),
        paired_disagreements=". ".join(differences) or "Нет зарегистрированных расхождений на общих наблюдениях",
        paired_limits="При отсутствии общих наблюдений методы не сравниваются. "
                      "Проверка отрицаний по словам не устанавливает область действия запрета",
        implementation="Русские леммы из первого разбора pymorphy3 при наличии словаря. "
                       "Веса TF-IDF и BM25 вычислены отдельно по уникальным единицам ответов каждой колонки",
        block_coverage=". ".join(sources),
        timing_scope=("Медиана 11 замеров итоговой агрегации программных признаков, без их извлечения"
                      if measure else "Время не измерялось"),
        gaps=". ".join(gaps), access_checks="Имена, происхождение и заданные контрольные маркеры. "
                                           "Отсутствие совпадений не исключает пересказ",
        comparison="Сопоставимы только одинаковые наборы и критерии",
        cases="По вопросам сохранены номера, исходы и признаки в числовой сводке",
        conclusion="Оценки методов разделены. Пропуски и неприменимые результаты обозначены прочерком",
    )
    body = render(template, columns, notes)
    # The template describes exactly 15 original and 22 development cases.
    # An extra experiment must not inherit those sizes or their group counts.
    if not standard and "### Наборы тестовых вопросов" in body:
        start, rest = body.split("### Наборы тестовых вопросов", 1)
        body = start + "### Что изменилось" + rest.split("### Что изменилось", 1)[1]
    return _complete(body + "\n".join(appendix) + "\n")


def run_quality(args: argparse.Namespace) -> str:
    batch = (_read(args.observations, Batch) if args.observations
             else capture_offline(args.dataset))
    labels = (_read(args.annotations, Annotations) if args.annotations
              else Annotations(batch=batch.digest))
    if labels.batch != batch.digest:
        raise ValueError("annotations belong to another batch")
    result = evaluate_quality(batch, marks=labels.marks, rubrics=labels.rubrics, lemmas=labels.lemmas)
    if args.quality_template:
        column = "llm" if batch.mode == "llm" else "dev" if batch.dataset == "development" else "offline"
        return markdown(args.quality_template.read_text(encoding="utf-8"), {column: result},
                        measure=args.measure)
    payload = result.model_dump_json()
    if Quality.model_validate_json(payload) != result:
        raise ValueError("invalid summary")
    return payload
