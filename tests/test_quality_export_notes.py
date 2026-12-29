"""Export the diagnostics of this run, including methods with no decisions."""
from argparse import Namespace
from hashlib import sha256
import re

import pytest

from eval import quality_markdown as md
from eval.quality import evaluate_quality
from eval.quality_inputs import Mark
from eval.quality_report import run_quality
from .test_quality import FIRST, batch, example


@pytest.fixture
def export(tmp_path, monkeypatch):
    rows = ["| № | time | name | method | group | base | offline | llm | dev |", "|---" * 9 + "|"]
    for symbol, caption, metrics in (
        ("🟦", "CODEX + ШТАТНЫЙ ОЦЕНЩИК ПРИЛОЖЕНИЯ", md.PAIRED),
        ("🟩", "ТОЛЬКО ШТАТНЫЙ ОЦЕНЩИК ПРИЛОЖЕНИЯ", md.METRICS - md.PAIRED),
    ):
        rows.append(f"| {symbol} | x | **{caption}** |" + " x |" * 6)
        rows.extend(f"| {n} | t | {md.NAMES[n]} |" + " x |" * 6 for n in sorted(metrics))
    body = "\n".join(rows)
    monkeypatch.setattr(md, "_BLOCK_SHA256", sha256(body.encode()).hexdigest())
    template = tmp_path / "test.md"
    template.write_text("<!-- report:start -->" + body + "<!-- report:end -->")
    return Namespace(quality_template=template, quality_html=True, quality_column=[], measure=False)


def test_export_saved_columns_does_not_invent_verdicts(export, tmp_path):
    for key, reply in (("offline", FIRST), ("llm", FIRST.replace("7", "5"))):
        row = example(generated=key == "llm", candidate=reply)
        mark = Mark(observation=row.digest, refused=False)
        result = evaluate_quality(batch(row), marks=(mark,))
        path = tmp_path / f"{key}.json"
        path.write_text(result.model_dump_json())
        export.quality_column.append((key, path))

    html = run_quality(export)
    assert html.startswith("<!doctype html>") and "<script" not in html
    assert FIRST not in html and html.count('scope="rowgroup"') == 2
    assert "<small>Codex · проверено 0 из 1." in html
    assert "<small>Оценщик · ответ противоречит источнику — другое значение (1)." in html
    assert "вопрос 1, утверждение 1 — другое значение" in html
    export.quality_html = False
    markdown = run_quality(export)
    assert markdown.count("#### Противоречия, проход 1") == 2
    def notes(text):
        return [re.sub("<[^>]+>", "", note) for note in re.findall(r"<small>(.*?)</small>", text)]

    assert notes(html.split("</main>")[0]) == notes(markdown)


def test_html_notes_are_optional_and_off_by_default(export):
    from eval.quality_html import standalone

    table = export.quality_template.read_text().split("<!-- report:start -->")[1].split("<!-- report:end -->")[0]
    rows = table.splitlines()
    index = next(i for i, row in enumerate(rows) if "| t |" in row)
    cells = rows[index].split("|")
    cells[2] = "1/2<br><small>Причина пропуска</small>"
    cells[6] = ("**1/2 (Codex)**<br>Проверено 2/3<br>Общие вопросы 1/1"
                "<br>**2/2 (Оценщик)**<br>За два прохода 4/4")
    cells[7] = "—<br><small>Пропуск</small>"
    rows[index] = "|".join(cells)
    table = "\n".join(rows)
    html = standalone(
        "# Результаты\n\n" + table + "\n\n## Примечания\n### Как читать результаты\nПояснение"
        "\n### Наборы тестовых вопросов\nСостав\n### Что изменилось\nВывод"
    )
    assert html.count('role="radiogroup"') == 1
    assert html.index("С ПРИМЕЧАНИЯМИ") < html.index("БЕЗ ПРИМЕЧАНИЙ") < html.index("<table")
    radios = re.findall(r'<input type="radio" name="notes" [^>]+>', html)
    assert len(radios) == 2
    assert 'value="on"' in radios[0] and "checked" not in radios[0]
    assert 'value="off"' in radios[1] and "checked" in radios[1]
    assert "1/2<br><small>Причина пропуска</small>" in html
    assert '<strong>(Codex)</strong><b class="score">1/2</b>' in html
    assert '<div class="meta report-note">Проверено 2/3</div>' in html
    assert '<div class="cross report-note">Общие вопросы 1/1</div>' in html
    assert '<strong>(Оценщик)</strong><b class="score">2/2</b>' in html
    assert '<div class="sum report-note">За два прохода 4/4</div>' in html
    assert '—<small>Пропуск</small>' in html
    assert '<div class="report-note">\n<h2>Примечания</h2>' in html
    assert "<p>Пояснение</p>\n</div>\n<h3>Наборы тестовых вопросов</h3>" in html


def test_cell_dialogs_are_local_to_notes_and_have_unique_targets(export):
    from eval.quality_html import standalone

    template = export.quality_template.read_text().split("<!-- report:start -->")[1].split("<!-- report:end -->")[0]
    table = template.replace("| t |", "| —<br><small>Замер пропущен</small> |", 1)
    extra = ("\n### Генерация\n#### Проход 1\n| Вид | Метод | Проверено |\n|---|---|---|\n"
             "| Ответ | Codex | 3/4<br><small>Неполная проверка</small> |")
    html = standalone(table + extra)
    body, dialogs = html.split("</main>")
    targets = re.findall(r'commandfor="([^"]+)" command="show-modal"', body)
    assert len(targets) == len(set(targets)) == dialogs.count("<dialog ") == 2
    first, second = re.findall(r"<dialog .*?</dialog>", dialogs)
    for key, dialog in zip(targets, (first, second), strict=True):
        assert f'id="{key}"' in dialog and f'commandfor="{key}" command="close"' in dialog
    assert "Замер пропущен" in first and "Неполная проверка" not in first
    assert "Неполная проверка" in second and "Замер пропущен" not in second
    assert "Генерация · Проход 1 · Проверено · Codex" in second


def test_depth_rows_keep_comparisons_with_their_method():
    from eval.quality_html import _result_cell

    blocks = [
        f"**Глубина {depth} · 73,33% · 11/15 ({method})**<br>Проверено 11/11"
        f"<br>Общие вопросы · {method} · {depth}"
        for method in ("Codex", "Оценщик") for depth in (1, 3, 10)
    ]
    html = _result_cell("<br>".join(blocks))
    agent, code = html.split('<div class="result code">')
    for group, method in ((agent, "Codex"), (code, "Оценщик")):
        assert group.count(f"<strong>({method})</strong>") == 1
        assert group.count('class="depthrow"') == 3
        assert group.count("Проверено 11/11") == 1
        assert group.index("Топ-10") < group.index("Проверено") < group.index("Общие вопросы")
        for depth in (1, 3, 10):
            assert f"Общие вопросы · {method} · {depth}<" in group

    blocks[-1] = blocks[-1].replace("11/11", "10/11")
    html = _result_cell("<br>".join(blocks))
    assert html.count("Проверено 11/11") == 3
    assert html.count("Проверено 10/11") == 1


def test_long_note_breaks_preserve_text_and_escape_markup():
    from eval.quality_html import _inline

    first = "Оценщик проверил часть ответов. " * 3
    text = first + "Причина — для некоторых ответов не хватило сведений в источниках. <script>"
    html = _inline(f"<small>{text}</small>")
    assert '<span class="note-part">' in html
    assert "<script>" not in html
    assert re.sub("<[^>]+>", "", html) == text.replace("<script>", "&lt;script&gt;")


def test_question_list_keeps_pass_numbers_with_questions():
    from eval.quality_html import _inline

    text = "Проверены Доступ (№1), проход 1, Копии (№2), проход 1, Доступ (№1), проход 2"
    html = _inline(f"<small>{text}</small>")
    assert html.count('class="checked-item"') == 3
    assert "Копии (№2), проход 1" in html
    assert re.sub("<[^>]+>", "", html) == text


def test_saved_export_rejects_duplicate_columns_and_mismatched_totals(export, tmp_path):
    report = evaluate_quality(batch(example()))
    path = tmp_path / "score.json"
    path.write_text(report.model_dump_json())
    export.quality_column = [("offline", path)] * 2
    with pytest.raises(ValueError, match="duplicate"):
        run_quality(export)
    export.quality_column.pop()
    path.write_text(report.model_copy(update={"summary": report.summary[1:]}).model_dump_json())
    with pytest.raises(ValueError, match="inconsistent"):
        run_quality(export)
