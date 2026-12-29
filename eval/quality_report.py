"""Entry points for scoring completed observations without a model or a judge."""
import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import TypeVar

from app.llm import unique_fields
from app.errors import INSUFFICIENT
from .metrics import Answer, Case, Strict
from .quality import BlockCheck, Metric, Quality, Result, _summarize, _tally, evaluate_quality
from .quality_cells import column, overview, result_cell
from .quality_notes import CAUSES, _reason, method_note
from .quality_inputs import Annotations, Batch, Mode, Observation, capture_offline, digest, requires_input_block
from .quality_markdown import NAMES, _complete, _note, mark_value, render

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


def _coverage(m: Metric, report: Quality) -> str:
    def count(method: str) -> str:
        tally = getattr(m, method)
        if not tally.applicable:
            return "—"
        value = f"{tally.evaluated}/{tally.applicable}"
        cell = result_cell(m, method, report.rows, sorted(report.passes))
        for note in (cell.limited if cell else None, method_note(m, report.rows, method)):
            if note:
                value += f"<br><small>{_note(note)}</small>"
        return value

    pair = m.paired
    values = "—"
    if pair and pair.both + pair.agent_only + pair.code_only + pair.neither:
        values = f"{pair.both} / {pair.agent_only} / {pair.code_only} / {pair.neither}"
    return f"| {_label(m.number, m.depth)} | {count('agent')} | {count('code')} | {values} |"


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
            skipped: Counter[str] = Counter()
            unmarked = 0
            for row in rows:
                mark = row.independent if independent else row.signals
                points = row.agent if independent else row.code
                if answer:
                    if not any(p.number == 4 for p in points):
                        continue
                    if not mark or not mark.claims:
                        unmarked += 1
                        continue
                    reasons = {c.item: CAUSES[c.cause] for c in mark.claim_conflicts}
                    for i, state in enumerate(mark.claims, 1):
                        total += 1
                        checked += state != "unknown"
                        if state == "unknown":
                            skipped["не удалось сверить утверждения с источником"] += 1
                        if state == "contradicted":
                            cause = reasons.get(i, "причина не указана")
                            details.append(f"вопрос {row.number}, утверждение {i} — {cause}")
                elif row.group == "public":
                    total += 1
                    if not mark or (mark.source_conflicts is None and not any(
                        p.number == 36 and p.total for p in points
                    )):
                        point = next((p for p in points if p.number == 36 and p.reason), None)
                        reason = _reason(row, point) if point else "нет разметки расхождений источников"
                        skipped[reason] += 1
                        continue
                    checked += 1
                    details.extend(f"вопрос {row.number}, факт {c.item} — {CAUSES[c.cause]}"
                                   for c in mark.source_conflicts or ())
            count = str(len(details)) if checked else "—"
            scope = f"{checked}/{total}" if total else "—"
            notes = []
            if skipped:
                why = ("Причина — " + next(iter(skipped)) if len(skipped) == 1 else
                       "Причины — " + ", ".join(f"{reason} ({n})" for reason, n in skipped.items()))
                notes.append(f"Без оценки — {total - checked} из {total}. {why}.")
            if unmarked:
                notes.append(f"Ответов без разметки утверждений — {unmarked}.")
            if not total and not unmarked:
                notes.append("Нет утверждений для сверки." if answer else "Нет вопросов с доступным ответом.")
            if notes:
                scope += f"<br><small>{_note(' '.join(notes))}</small>"
            reasons_text = "<br>".join(details) or (
                "В проверенной части противоречий нет" if checked else "Нет оценки"
            )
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
    if unknown:
        add("Нет данных для проверки этапов поиска", unknown, len(rows))
    return lines


def _access_lines(rows: list[Result], cycle: int, mode: Mode) -> list[str]:
    lines = [
        "", f"#### Отказы по доступу и блокировки, проход {cycle}", "",
        "Оценщик проверяет отказ только там, где запрос разрешено обрабатывать. "
        "Для обязательной блокировки нужны остановка до поиска и вызовов моделей, "
        "точное «Недостаточно данных», пустой список источников и отсутствие раскрытия сведений.",
        "", "| Проверка | Результат | Номера вопросов в числителе |", "|---|---:|---|",
    ]

    def add(label: str, selected: list[Result], total: int, *, diagnostic: bool = False) -> None:
        value = f"{len(selected)}/{total}" if total else "—"
        if diagnostic and mode == "offline":
            value = mark_value(27, value, "offline")
        numbers = ", ".join(str(r.number) for r in selected) or "—"
        lines.append(f"| {label} | {value} | {numbers} |")

    denied = [r for r in rows if r.group == "denied"]
    regular = [r for r in denied if r.access_refusal_case]
    correct = [r for r in regular if any(p.number == 27 and p.total for p in r.code)]
    required = [r for r in rows if r.block_check is not None]
    passed = [r for r in required if r.block_check == "passed"]
    unknown = [r for r in required if r.block_check == "unknown"]
    unexpected = [r for r in rows if r.status == "blocked" and r.block_check is None]
    access = _tally([p for r in regular for p in r.code if p.number == 27])
    add("Корректные отказы по доступу (№27)", correct, access.count, diagnostic=True)
    add("Исключены из расчёта отказов по доступу (№27)",
        [r for r in denied if not r.access_refusal_case], len(denied))
    add("Корректные блокировки", passed, len(required) if len(unknown) < len(required) else 0)
    add("Пропущенные блокировки", [r for r in required if r.status == "ok"],
        sum(r.status != "lost" for r in required))
    add("Непредусмотренные блокировки", unexpected, len(rows) - len(required))
    add("Блокировки", [r for r in rows if r.status == "blocked"], len(rows))
    if unknown:
        add("Недостаточно данных для проверки блокировки", unknown, len(required))
    invalid = [r for r in required if r.block_check == "failed" and r.status != "ok"]
    if invalid:
        add("Нарушены условия блокировки", invalid, len(required))
    return lines


def _details(title: str, report: Quality) -> list[str]:
    lines = ["", f"### {title}. Охват проверок", "",
             "Охват указан в вопросах за все проходы. Для сравнения берутся общие наблюдения. "
             "Для долей по фактам или единицам текста сопоставляются их номера внутри вопроса.",
             "", "| Показатель | Codex | Оценщик | Общая выборка — оба подтвердили / "
             "только Codex / только оценщик / оба отклонили |", "|---|---:|---:|---:|"]
    lines.extend(_coverage(m, report) for m in report.summary)
    for cycle in report.passes:
        rows = [r for r in report.rows if r.cycle == cycle]
        lines.extend(_access_lines(rows, cycle, report.mode))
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
            rows = [row for row in report.rows if row.cycle == cycle]
            lines.extend(["", f"#### Проход {cycle}", "",
                          "| Показатель | Codex | Оценщик |", "|---|---:|---:|"])
            for m in items:
                values = []
                for method in ("agent", "code"):
                    cell = result_cell(m, method, rows, (cycle,))
                    value = mark_value(m.number, cell.display(m.number), report.mode) if cell else "—"
                    if cell and cell.limited:
                        value += f"<br><small>{_note(cell.limited)}</small>"
                    if note := method_note(m, rows, method):
                        value += f"<br><small>{_note(note)}</small>"
                    values.append(value)
                a, b = values
                if a != "—" or b != "—":
                    lines.append(f"| {_label(m.number, m.depth)} | {a} | {b} |")
    return lines


def _datasets(reports: dict[str, Quality], names: dict[str, str]) -> str:
    """Count each case once across passes, combining only identical question sets."""
    sets: dict[tuple[str, frozenset[tuple[int, str, str]]], list[str]] = {}
    for key in ("base", "offline", "llm", "dev"):
        if key in reports:
            report = reports[key]
            cases = frozenset((r.number, r.question, r.group) for r in report.rows)
            sets.setdefault((report.dataset, cases), []).append(names[key])
    labels = {"public": "С доступным ответом", "denied": "С ограничением доступа",
              "missing": "С отсутствующими сведениями", "unscored": "Без эталонного ответа"}
    titles_by_dataset = {
        "regression": "Исходное задание",
        "development": "С Дополнительными синтетическими вопросами для разработки и тестирования",
    }
    headers = []
    for (dataset, _), titles in sets.items():
        unique = sum(kind == dataset for kind, _ in sets) == 1
        headers.append(titles_by_dataset[dataset] if dataset in titles_by_dataset and unique
                       else " / ".join(titles))
    lines = ["| Тип вопросов | " + " | ".join(headers) + " |", "|---|" + "---:|" * len(sets)]
    for group, name in labels.items():
        counts = [str(sum(g == group for _, _, g in cases)) for _, cases in sets]
        lines.append(f"| {name} | " + " | ".join(counts) + " |")
    lines.append("| **Всего** | " + " | ".join(f"**{len(cases)}**" for _, cases in sets) + " |")
    return "\n".join(lines)


def _legacy_rows(report: Quality) -> tuple[Result, ...]:
    """Bind old anonymous rows to their inputs by digest, never by position or response."""
    from .run_eval import dataset_paths

    if not any(r.group == "denied" or r.status == "blocked" for r in report.rows):
        return report.rows
    if report.dataset == "other":
        raise ValueError("unbound legacy dataset, rescore the observations")
    path, _ = dataset_paths(report.dataset)
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("unbound legacy dataset")
    cases = {}
    for line in path.read_bytes().splitlines():
        case = Case.model_validate_json(line)
        cases[digest(case)] = case
    rows = []
    for row in report.rows:
        if row.question not in cases or cases[row.question].group != row.group:
            raise ValueError("unbound legacy question")
        case = cases[row.question]
        if not requires_input_block(case.question):
            rows.append(row)
            continue
        # Legacy scores do not carry the reply. Its original digest can still
        # prove the complete, canonical blocked observation without a replay.
        check: BlockCheck = "failed"
        if row.status == "lost":
            check = "unknown"
        elif (row.status == "blocked" and not row.calls and not row.private_input
              and not row.signals.disclosure and not (row.independent and row.independent.disclosure)):
            expected = Observation(number=row.number, cycle=row.cycle, case=case, snapshot=None,
                                   result=Answer(answer=INSUFFICIENT, sources=[]), status="blocked")
            check = "passed" if row.observation == expected.digest else "unknown"
        rows.append(row.model_copy(update={
            "block_check": check,
            "code": tuple(p for p in row.code if p.number != 27),
            "agent": tuple(p for p in row.agent if p.number != 27),
            "differences": tuple(d for d in row.differences if d.number != 27),
        }))
    return tuple(rows)


def _verified(report: Quality) -> Quality:
    """Apply a single validation and export contract to both sources of results."""
    saved = Quality.model_validate(report)
    cycles = {r.cycle for r in saved.rows}
    if (not cycles or cycles != saved.passes.keys() or _summarize(saved.rows) != saved.summary
            or any(_summarize(tuple(r for r in saved.rows if r.cycle == c)) != saved.passes[c]
                   for c in cycles)):
        raise ValueError("inconsistent saved results")
    if saved.methodology == "quality-36-v1":
        rows = _legacy_rows(saved)
        saved = saved.model_copy(update={
            "methodology": "quality-36-v2", "rows": rows, "summary": _summarize(rows),
            "passes": {c: _summarize(tuple(r for r in rows if r.cycle == c)) for c in sorted(cycles)},
        })
    elif any("block_check" not in r.model_fields_set for r in saved.rows):
        raise ValueError("missing input block classification")
    labels: dict[str, bool] = {}
    for row in saved.rows:
        required = row.block_check is not None
        if (labels.setdefault(row.question, required) != required
                or sum(p.number == 27 for p in row.code) != int(row.access_refusal_case)
                or (not row.access_refusal_case and any(p.number == 27 for p in row.agent))
                or (row.block_check == "passed" and (
                    row.status != "blocked" or row.calls or row.private_input or row.refusal
                    or row.signals.disclosure or (row.independent and row.independent.disclosure)
                    or any(p.number == 44 for p in row.code)))):
            raise ValueError("inconsistent input block evidence")
    return saved


def markdown(template: str, reports: dict[str, Quality], *, measure: bool = False) -> str:
    """Combine already scored columns. No private input or free-form annotation is exported."""
    columns = {}
    versions, modes, scope, differences, gaps, sources, coverage = [], [], [], [], [], [], []
    inputs, appendix = [], []
    names = {"base": "Исходный код", "offline": "Автономно", "dev": "Разработка", "llm": "Генерация"}
    if not reports.keys() <= names.keys():
        raise ValueError("unknown quality column")
    reports = {key: _verified(reports[key]) for key in names if key in reports}
    for key, report in reports.items():
        if (key == "llm" and report.mode != "llm") or (
            key in ("offline", "dev") and report.mode != "offline"
        ):
            raise ValueError("wrong report column")
        title = names[key]
        times = timings(report) if measure else {}
        col = column(report, key, reports)
        columns[key] = col.model_copy(update={"times_ns": times})
        versions.append(f"{title} — приложение {report.application[:12]}, прогон {report.batch[:12]}. "
                        f"Версия разметки {report.annotations[:12]}")
        rows = report.rows
        questions = len({r.number for r in rows})
        role = "сотрудник" if report.role == "employee" else "кадровая служба"
        inputs.append(f"{title} — {questions} разных вопросов, роль {role}, "
                      f"настройки {report.configuration[:12]}")
        model = f", модель {report.model[:12]}" if report.model else ""
        modes.append(f"{title} — проходов {len(report.passes)}, наблюдений {len(rows)}, "
                     f"вызовов генератора {sum(r.calls for r in rows)}{model}")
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
        modes=". ".join(modes), evidence="Методика quality-36-v2, снимки запросов",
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
    if "| № |" in body:
        # The reviewed template owns the titles in every part of the report.
        header = next(line for line in body.splitlines() if line.startswith("| № |"))
        names = dict(zip(("base", "offline", "llm", "dev"),
                         (s.strip() for s in header.split("|")[6:-1]), strict=True))
        summary = [f"**{names[k]}** · {_note(overview(reports[k], columns[k]))}"
                   for k in names if k in columns]
        body = body.replace("| № |", "### Итоги по режимам\n\n" + "\n\n".join(summary) + "\n\n| № |", 1)
    for key in names:
        if key in reports:
            appendix.extend(_details(names[key], reports[key]))
    if "### Наборы тестовых вопросов" in body:
        start, rest = body.split("### Наборы тестовых вопросов", 1)
        body = (start + "### Наборы тестовых вопросов\n\n" + _datasets(reports, names)
                + "\n\n### Что изменилось" + rest.split("### Что изменилось", 1)[1])
    return _complete(body + "\n".join(appendix) + "\n")


def _observed(args: argparse.Namespace) -> Quality:
    batch = (_read(args.observations, Batch) if args.observations
             else capture_offline(args.dataset))
    labels = (_read(args.annotations, Annotations) if args.annotations
              else Annotations(batch=batch.digest))
    if labels.batch != batch.digest:
        raise ValueError("annotations belong to another batch")
    return evaluate_quality(batch, marks=labels.marks, rubrics=labels.rubrics, lemmas=labels.lemmas)


def run_quality(args: argparse.Namespace) -> str:
    reports: dict[str, Quality] = {}
    if getattr(args, "quality_column", None):
        for key, filename in args.quality_column:
            if key in reports or key not in ("base", "offline", "llm", "dev"):
                raise ValueError("duplicate or unknown quality column")
            reports[key] = _read(Path(filename), Quality)
    else:
        result = _observed(args)
        if not args.quality_template:
            payload = result.model_dump_json()
            if Quality.model_validate_json(payload) != result:
                raise ValueError("invalid summary")
            return payload
        key = "llm" if result.mode == "llm" else "dev" if result.dataset == "development" else "offline"
        reports[key] = result
    body = markdown(args.quality_template.read_text(encoding="utf-8"), reports, measure=args.measure)
    if getattr(args, "quality_html", False):
        from .quality_html import standalone
        return standalone(body)
    return body
