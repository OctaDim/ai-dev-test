"""Build report cells from the evidence for one method, depth and set of passes."""
from collections import Counter
from collections.abc import Sequence

from .quality import Metric, Point, Quality, Result, Tally, _tally
from .quality_markdown import Cell, Column, _AVERAGES, mark_value, share
from .quality_notes import _METHODS, _REASONS, _points, _reason, explanations

_UNITS = {18: "слов", 20: "лемм", 33: "фактов", 38: "фактов", 39: "единиц контекста", 40: "символов"}
_OUTCOME = {
    4: "Обоснованных ответов", 5: "Правильных ответов", 36: "Достаточно сведений",
    37: "Ответов по существу", 41: "Ложных отказов", 42: "Ошибок поиска",
    43: "Ошибок генератора", 44: "Закрытых источников в выдаче", 45: "Раскрытий",
}
_OFFLINE_REPEATS = "Итог автономных проверок. Отдельные проходы приведены ниже"


def _checked(p: Point) -> bool:
    return bool(p.count and p.reason in (None, "incomplete"))


def _limited(n: int, method: str, tally: Tally, pairs: list[tuple[Result, Point]], passes: int) -> str | None:
    done, size = tally.evaluated, tally.applicable
    # A context can have a decision on just one part. Its question still counts
    # as evaluated, so the number of questions alone can hide missing decisions.
    partial_units = n == 39 and any(p.reason == "incomplete" for _, p in pairs)
    if not done or (done == size and not partial_units):
        return None
    why = Counter(_reason(r, p) for r, p in pairs if not _checked(p))
    if sum(why.values()) != size - done:
        raise ValueError("missing coverage evidence")
    unit = {36: "контекстов", 39: "контекстов", 43: "вызовов", 45: "запросов"}.get(
        n, "ответов" if n in (4, 5, 13, 14, 15, 16, 17, 18, 20, 22, 23, 24, 25, 37, 38) else "случаев")
    period = " за два прохода" if passes == 2 else (f" за все проходы ({passes})" if passes > 1 else "")
    verb = "смог проверить только" if done < size else "проверил"
    intro = f"{_METHODS[method]} {verb} {done} из {size} {unit}{period}."
    if n in _AVERAGES:
        outcome = f"Среднее по проверенным — {tally.display(n, None)}."
    elif n == 39:
        intro = f"{_METHODS[method]} оценил хотя бы часть текста в {done} из {size} случаев{period}."
        marks = [r.independent if method == "agent" else r.signals for r, _ in pairs]
        lengths = [len(mark.useful) for mark in marks if mark and mark.useful is not None]
        units = sum(lengths) if len(lengths) == size else None
        scope = f"{tally.count} из {units}" if units is not None else str(tally.count)
        outcome = f"Проверено частей текста — {scope}. Из них посторонних — {int(tally.total)}."
        if units is not None and units > tally.count:
            outcome += f" Частей текста без оценки — {units - tally.count}."
        if partial_units and _REASONS["incomplete"] not in why:
            outcome += " Для части текста не удалось определить полезность."
        if why:
            outcome += f" Полностью без оценки осталось контекстов — {size - done}."
    elif n in _UNITS:
        outcome = f"Результат по проверенным данным — {int(tally.total)}/{tally.count} {_UNITS[n]}."
    elif n == 5 and tally.total == done:
        count = {2: "Оба", 3: "Все три", 4: "Все четыре"}.get(done, "Все проверенные ответы")
        outcome = "Проверенный ответ правильный." if done == 1 else f"{count} правильные."
    else:
        outcome = f"{_OUTCOME.get(n, 'Среди проверенных признак подтверждён')} — {int(tally.total)} из {done}."
    if not why:
        return f"{intro} {outcome}"
    cause = "Причина — " + next(iter(why)) if len(why) == 1 else "Причины — " + ", ".join(
        f"{reason} ({amount})" for reason, amount in why.items())
    skipped = "" if n == 39 else f" Без оценки осталось {size - done}."
    return f"{intro} {outcome}{skipped} {cause}."


def pass_gap(report: Quality) -> str:
    """Only two distinct, aligned recordings support an LLM average."""
    cycles = set(report.passes)
    if not cycles or cycles != {r.cycle for r in report.rows}:
        raise ValueError("inconsistent pass identifiers")
    if report.mode == "offline":
        # Archived offline runs may include extra observations of a subset
        # of the questions. Keep their totals separate from LLM averages.
        return _OFFLINE_REPEATS if len(cycles) > 1 else ""
    if not cycles <= {1, 2}:
        raise ValueError("expected LLM passes 1 and 2")
    recordings = {(r.cycle, r.number) for r in report.rows}
    if len(recordings) != len(report.rows) or len({r.observation for r in report.rows}) != len(recordings):
        raise ValueError("duplicate LLM observation")
    cases: dict[int, tuple[str, str]] = {}
    for row in report.rows:
        case = (row.question, row.group)
        if cases.setdefault(row.number, case) != case:
            raise ValueError("question changed between passes")
    missing = [f"проход {c}, вопросы " + ", ".join(map(str, numbers))
               for c in (1, 2) if (numbers := sorted(q for q in cases if (c, q) not in recordings))]
    return "Неполная пара. Нет данных — " + ". ".join(missing) if missing else ""


def _flow(rows: Sequence[Result], passes: int, n: int = 0, agent: bool = False) -> str:
    """Count mutually exclusive delivery outcomes before rounding."""
    def count(value: int) -> str:
        if passes == 2 and value % 2:
            return f"{(value + 1) // 2} (округлено)"
        return str(value // passes)

    if n == 27:
        rows = [r for r in rows if r.access_refusal_case]
    elif n == 28:
        rows = [r for r in rows if r.group == "missing"]
    if n in (5, 41, 42):
        return "Вопросов с доступным ответом — " + count(sum(r.group == "public" for r in rows))
    if n == 43:
        calls = sum(r.calls for r in rows)
        return f"Вызовов — {count(calls)} · Без вызова — {count(sum(not r.calls for r in rows))}"
    if n not in (0, 4, 27, 28, 37):
        return ""
    ok = [r for r in rows if r.status == "ok"]
    answers = [r for r in ok if not r.refusal and not (agent and r.independent and r.independent.refused)]
    blocks = sum(r.status == "blocked" for r in rows)
    parts = [f"Вопросов — {count(len(rows))}"]
    if n not in (27, 28):
        parts.append(f"Содержательных ответов — {count(len(answers))}")
    if n in (0, 27, 28):
        group = ("denied", "missing")
        size = sum(r.group in group for r in rows)
        if size:
            extra = sum(r.group in group for r in answers)
            parts.append(f"Лишних ответов — {count(extra)} из {count(size)}")
    parts.append(f"Отказов — {count(len(ok) - len(answers))}")
    if n != 27:
        parts.append(f"Блокировок — {count(blocks)}")
    elif blocks:
        parts.append(f"Непредусмотренных блокировок — {count(blocks)}")
    if len(rows) > len(ok) + blocks:
        parts.append(f"Других остановок — {count(len(rows) - len(ok) - blocks)}")
    return " · ".join(parts)


def overview(report: Quality, col: Column) -> str:
    gap = pass_gap(report)
    period = (gap + ". Фактические суммы" if gap else
              "Среднее за два прохода" if report.mode == "llm" else "За один проход")
    parts = [period, _flow(report.rows, 1 if gap else len(report.passes))]
    for n, title in ((5, "Верные ответы"), (27, "Отказы по доступу"), (28, "Отказы без сведений")):
        source = col.agent if n == 5 and n in col.agent else col.code
        if n not in source:
            parts.append(f"{title} — нет оценки")
            continue
        cell, = source[n]
        method = "Codex" if source is col.agent else "Оценщик"
        value = mark_value(n, cell.ratio(), report.mode)
        note = " · неполные данные" if cell.passes == 1 and report.mode == "llm" and not gap else ""
        parts.append(f"{title} — {value} ({method}){note}")
    denied = [row for row in report.rows if row.group == "denied"]
    if denied:
        eligible = sum(row.access_refusal_case for row in denied)
        parts.append(f"За все проходы в оценку отказов по доступу вошло {eligible} из {len(denied)}. "
                     f"Запросов, требующих блокировки, — {len(denied) - eligible}")
    return ". ".join(parts)


def _series(report: Quality, metric: Metric, method: str) -> list[dict[tuple[str, str], Point]]:
    pairs = _points(report.rows, metric, method)
    samples = []
    for cycle in sorted(report.passes):
        checked = [(r, p) for r, p in pairs if r.cycle == cycle and _checked(p)]
        sample: dict[tuple[str, str], Point] = {(r.question, r.group): p for r, p in checked}
        if len(sample) != len(checked):
            return []  # Duplicate cases have no unambiguous counterpart in another version.
        samples.append(sample)
    return samples


def _comparison(reports: dict[str, Quality], key: str, metric: Metric, method: str) -> str:
    if key == "dev" or len(reports) < 2:
        return ""
    current = reports[key]
    series = {k: _series(reports[k], metric, method) for k in ("base", "offline", "llm")
              if k in reports and (reports[k].role, reports[k].dataset) == (current.role, current.dataset)}
    series = {k: values for k, values in series.items() if values and all(values) and not pass_gap(reports[k])}
    if key not in series or len(series) < 2:
        return ""
    shared = set.intersection(*(set(s) for values in series.values() for s in values))
    if not shared:
        return "Нет общих проверенных вопросов"
    n = metric.number
    if n in (18, 20, 33, 38):
        shared = {q for q in shared if len({(s[q].count, frozenset(s[q].items))
                  for values in series.values() for s in values}) == 1}
        if not shared:
            return "Нет общего набора проверенных единиц"
    first = next(iter(series))
    names = {"base": "исходная версия", "offline": "автономный режим", "llm": "LLM"}
    scope = f"Общие вопросы ({len(shared)})"
    if len(series) == 2:
        scope += " · " + " и ".join(names[k] for k in series)
    else:
        scope += f", база — {names[first]}"
    if n in (22, 23):
        return scope + " · Веса слов могут различаться"
    values = []
    for index, sample in enumerate(series[key]):
        selected = _tally([sample[q] for q in sorted(shared)])
        text = selected.display(n, metric.depth)
        if n in (39, 40):
            text += " (разный состав текста возможен)"
        elif key != first and len(series[first]) > len(series[key]):
            text += " (разное число проходов в базе сравнения)"
        elif key != first and n not in _AVERAGES:
            reference = series[first][index if len(series[first]) > 1 else 0]
            changes = [sample[q].total - reference[q].total for q in shared]
            if n in (33, 38):
                changes = [int(hit) - int(reference[q].items[i])
                           for q in shared for i, hit in sample[q].items.items()]
            gain = sum(x for x in changes if x > 0)
            loss = -sum(x for x in changes if x < 0)
            if not gain and not loss:
                text += " (без изменений)"
            elif n >= 41:
                text += f" (устранено {loss}, новых ошибок {gain})"
            else:
                text += f" (+{gain}, −{loss})"
        values.append(text)
    if len(values) == 2 and values[0] != values[1]:
        return f"{scope} · Проход 1 — {values[0]} · Проход 2 — {values[1]}"
    return f"{scope} · {values[0]}"


def result_cell(metric: Metric, method: str, rows: Sequence[Result], cycles: Sequence[int],
                comparison: str = "", gap: str = "") -> Cell | None:
    tally: Tally = getattr(metric, method)
    if not tally.evaluated or not tally.count:
        return None
    pairs = _points(rows, metric, method)
    if not cycles or _tally([p for _, p in pairs]) != tally:
        raise ValueError("inconsistent metric observations")
    n = metric.number
    scope = f"Проверено {tally.evaluated}/{tally.applicable}"
    if len(cycles) > 1:
        scope += " за все проходы"
    if n in _UNITS:
        scope += f" · {_UNITS[n]} — {tally.count}"
    limited = _limited(n, method, tally, pairs, len(cycles))
    if limited and metric.depth:
        limited = f"Глубина {metric.depth}. {limited}"
    details = [] if limited else [scope]
    if n == 5 and limited:
        details.append(f"Среди проверенных {share(int(tally.total), tally.evaluated)}")
    pass_note = None
    if gap == _OFFLINE_REPEATS:
        details.insert(0, gap)
    elif len(cycles) == 2 or gap:
        samples = [{r.number: p for r, p in pairs if r.cycle == c} for c in (1, 2)]
        exact = [_tally(list(s.values())).display(n, metric.depth) for s in samples]
        if "—" in exact and not gap:
            gap = "Нет оценки в одном проходе"
        results = [v if v != "—" else "нет оценки" for v in exact]
        breakdown = f"Проход 1 — {results[0]} · Проход 2 — {results[1]}"
        if gap:
            pass_note = f"{gap}. Показан итог доступных наблюдений."
        else:
            left, right = samples
            changed = sorted(q for q in left.keys() | right.keys() if left.get(q) != right.get(q))
            label = ("Среднее за два прохода. Различия по вопросам " + ", ".join(map(str, changed))
                     if changed else "В каждом проходе")
            breakdown = f"{label} · {breakdown}"
        details.insert(0, breakdown)
    period = 1 if gap else len(cycles)
    if flow := _flow(rows, period, n, method == "agent"):
        details.append(flow)
    if n in (4, 37):
        failures = tally.evaluated - int(tally.total)
        kind = "Без опоры" if n == 4 else "Не по существу"
        details.append(f"{kind} — {failures} · Без оценки — {tally.applicable - tally.evaluated}"
                       + (" за оба прохода" if len(cycles) == 2 else ""))
    if comparison:
        details.append(comparison)
    return Cell(total=tally.total, count=tally.count, depth=metric.depth, passes=period,
                details=tuple(details), limited=limited, pass_note=pass_note)


def column(report: Quality, key: str = "", reports: dict[str, Quality] | None = None) -> Column:
    gap = pass_gap(report)

    def cells(method: str) -> dict[int, tuple[Cell, ...]]:
        result: dict[int, tuple[Cell, ...]] = {}
        for m in report.summary:
            comparison = _comparison(reports, key, m, method) if reports else ""
            cell = result_cell(m, method, report.rows, sorted(report.passes), comparison, gap)
            if cell:
                result[m.number] = (*result.get(m.number, ()), cell)
        return result
    return Column(code=cells("code"), agent=cells("agent"), mode=report.mode,
                  explanations=explanations(report.summary, report.rows))
