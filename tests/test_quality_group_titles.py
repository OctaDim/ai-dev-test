"""Keep the approved group headings intact in the standalone report."""

import re

import pytest

from eval.quality_html import standalone
from eval.quality_markdown import METRICS, PAIRED


FIRST_GROUP = "CODEX + ШТАТНЫЙ ОЦЕНЩИК ПРИЛОЖЕНИЯ"
SECOND_GROUP = "ТОЛЬКО ШТАТНЫЙ ОЦЕНЩИК ПРИЛОЖЕНИЯ"


def _table():
    rows = ["| № | time | name | method | group | base | offline | llm | dev |", "|---" * 9 + "|"]
    for marker, title, metrics in (("🟦", FIRST_GROUP, PAIRED), ("🟩", SECOND_GROUP, METRICS - PAIRED)):
        rows.append(f"| {marker} | {marker} | **{title}** |" + f" {marker} |" * 6)
        rows.extend(f"| {n} |" + " x |" * 8 for n in sorted(metrics))
    return "\n".join(rows)


def test_quality_group_titles():
    first, second = FIRST_GROUP, SECOND_GROUP
    markdown = _table()
    groups = re.findall(r'<tr class="group">(.*?)</tr>', standalone(markdown))
    assert groups == [
        f'<th colspan="9" scope="rowgroup"><strong>{title}</strong></th>'
        for title in (first, second)
    ]

    for old, wrong in ((first, first.lower()), (second, second + " · 15 показателей"), (first, second)):
        with pytest.raises(ValueError, match="group heading"):
            standalone(markdown.replace(old, wrong))


def test_html_keeps_conflict_counts_and_causes_separate(monkeypatch):
    from eval.quality import evaluate_quality
    from eval.quality_inputs import Mark
    from .test_quality import FIRST, batch, example
    from .test_quality_conflicts import render

    row = example(generated=True, candidate=FIRST.replace("7", "5"))
    mark = Mark.model_validate(dict(observation=row.digest, sufficient=False,
                                    source_conflicts=({"item": 1, "cause": "version"},)))
    report = evaluate_quality(batch(row), marks=(mark,))
    html = standalone(_table() + "\n\n" + render(monkeypatch, report))
    rows = [re.findall(r"<td>(.*?)</td>", tr) for tr in re.findall(r"<tr>(.*?)</tr>", html)]
    assert ["Противоречия ответа источнику (№4)", "Оценщик", "1", "1/1",
            "вопрос 1, утверждение 1 — другое значение"] in rows
    assert ["Конфликты источников (№36)", "Codex", "1", "1/1",
            "вопрос 1, факт 1 — несовместимые версии"] in rows
    assert ["Конфликты источников (№36)", "Оценщик", "0", "1/1",
            "В проверенной части противоречий нет"] in rows
