"""Regression checks for presentation of paired, already scored LLM runs."""

import pytest

from app.errors import INSUFFICIENT
from eval.quality import evaluate_quality
from eval.quality_cells import column, overview
from eval.quality_markdown import Cell
from .test_quality import batch, example
from .test_quality_coverage import TEXT, _answered, _batch


def _run(*cycles):
    rows = tuple(_answered("llm", number, TEXT if hit else "Иное значение.")
                 .model_copy(update={"cycle": cycle})
                 for cycle, decisions in enumerate(cycles, 1)
                 for number, hit in enumerate(decisions, 1))
    return evaluate_quality(_batch("llm", *rows))


def _phrase(report):
    return report.column().code[17][0].result(17, "Оценщик", "llm")


@pytest.mark.parametrize(("total", "size", "rounded", "percent"), [
    (1, 2, "1 из 1", "50,0%"),
    (5, 8, "3 из 4", "62,5%"),
    (19, 22, "10 из 11", "86,4%"),
    (2, 5, "1 из 3", "40,0%"),
])
def test_half_up_in_counts_only(total, size, rounded, percent):
    rendered = Cell(total=total, count=size, passes=2).result(17, "Оценщик", "llm")
    assert f"В среднем {rounded} · округлено" in rendered
    assert f"За два прохода {percent} ({total}/{size})" in rendered
    assert f"{percent} ({total}/{size})" in rendered.split("<br>")[0]
    assert "90,9%" not in rendered


def test_one_rate_from_pooled_counts_without_double_rounding(monkeypatch):
    from eval import quality_markdown as md

    calls = []
    percent = md._percent

    def record(total, count):
        calls.append((total, count))
        return percent(total, count)

    monkeypatch.setattr(md, "_percent", record)
    # 54.5454... rounds to 54.5 directly, but 54.55 would yield 54.6.
    result = Cell(total=12, count=22, passes=2).result(18, "Оценщик", "llm")
    assert calls == [(12, 22)]
    assert "54,5% (6/11)" in result and "За два прохода 54,5% (12/22)" in result
    assert "54,6%" not in result


def test_equal_totals_do_not_imply_the_same_case_outcomes():
    same = _run([True, False], [True, False])
    changed = _run([True, False], [False, True])
    assert "В каждом проходе" in _phrase(same)
    result = _phrase(changed)
    assert "В каждом проходе" not in result
    assert "Различия по вопросам 1, 2" in result
    assert "Проход 1 — 1/2 · Проход 2 — 1/2" in result
    assert "За два прохода 50,0% (2/4)" in result
    assert "округлено" not in result


def test_missing_question_or_pass_cannot_form_an_average():
    for report in (_run([True, True]), _run([True, True], [True])):
        result = _phrase(report)
        assert "Неполная пара" in result and "проход 2" in result
        assert "За два прохода" not in result and "округлено" not in result
        assert "Фактические суммы" in overview(report, report.column())
    with pytest.raises(ValueError, match="expected LLM passes"):
        _run([True], [True], [True]).column()


def test_missing_assessment_affects_only_the_metric_without_a_pair():
    report = evaluate_quality(batch(example(generated=True),
                                    example(generated=True, cycle=2, candidate=INSUFFICIENT)))
    results = report.column().code
    assert results[4][0].passes == 1
    assert "Проход 2 — нет оценки" in results[4][0].result(4, "Оценщик", "llm")
    assert results[8][0].passes == 2


def test_replay_and_mismatched_cases_are_rejected():
    report = _run([True], [True])
    first, second = report.rows
    for update in ({"observation": first.observation}, {"question": "0" * 64}):
        rows = (first, second.model_copy(update=update))
        with pytest.raises(ValueError):
            report.model_copy(update={"rows": rows}).column()


def test_comparison_is_per_question_and_separate_from_development():
    llm = _run([True, False], [False, True])
    offline = evaluate_quality(_batch("offline", _answered("offline", 1), _answered("offline", 3)))
    reports = {"offline": offline, "llm": llm, "dev": offline}
    cell = column(llm, "llm", reports).code[17][0]
    assert "Общие вопросы (1)" in " ".join(cell.details)
    assert "Общие вопросы" not in " ".join(column(offline, "dev", reports).code[17][0].details)
    reports["offline"] = offline.model_copy(update={"role": "hr"})
    assert "Общие вопросы" not in " ".join(column(llm, "llm", reports).code[17][0].details)


def test_scale_metrics_keep_their_own_precision():
    for n, value, expected in ((29, 1.5, "0,7500"), (23, 4.5, "2,25"), (22, 1.5, "75,0%")):
        result = Cell(total=value, count=2, passes=2).result(n, "Оценщик", "llm")
        assert expected in result and "округлено" not in result
