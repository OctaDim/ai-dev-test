"""Source positions, completeness and ordering after retrieval."""

import pytest
from pydantic import ValidationError

from app.access import Document
from app.context import LocatedFragment, restore
from app.ingest import CHUNK_SIZE, chunk


def document(text):
    return Document(source="report.md", acl="public", text=text)


def match(doc, text, start=0):
    return LocatedFragment(
        source=doc.source, acl=doc.acl, start=doc.text.index(text, start), text=text
    )


def test_both_boundaries_and_overlap_preserve_conditions_and_paragraphs():
    fact = "Ставка 2.75 % действует до мая.\n\nПосле мая условия меняются!"
    doc = document("Вводная часть. " + fact + " Приложение.")
    first = match(doc, "мая условия")
    second = match(doc, "75 % действует до мая.\n\nПосле")
    excerpts = restore(doc, (first, second))
    assert len(excerpts) == 1
    assert excerpts[0].source == doc.source
    assert excerpts[0].text == fact
    assert excerpts[0].offsets == (first.start, second.start)


def test_same_words_at_distinct_locations_keep_rank_and_source_positions():
    doc = document("Смена началась. Перерыв. Смена началась.")
    later = match(doc, "мена", 20)
    earlier = match(doc, "мена")
    excerpts = restore(doc, (later, earlier))
    assert [e.text for e in excerpts] == ["Смена началась."] * 2
    assert [e.offsets for e in excerpts] == [(later.start,), (earlier.start,)]


def test_multiple_headers_and_nonadjacent_rows_share_heading_in_original_order():
    heading = "| Период | Объём |\n| Месяц | Масса, кг |\n| :--- | ---: |"
    first = "| Май | 3,7 |"
    last = "| Июль | 10 |"
    doc = document(f"Введение.\n\n{heading}\n{first}\n| Июнь | 5 |\n{last}\n\nИтог.")
    hits = (match(doc, "юль"), match(doc, "вед"), match(doc, "3,7"), match(doc, "Май"))
    table, intro = restore(doc, hits)
    assert table.text == f"{heading}\n{first}\n{last}"
    assert table.offsets == tuple(hits[i].start for i in (0, 2, 3))
    assert intro.text == "Введение."


def test_real_chunk_crossing_prose_and_table_recovers_only_selected_rows():
    header = "Комната | Этаж\n--- | ---"
    first = "Зимний сад | второй"
    prefix = "Без изменений. " + "А" * (CHUNK_SIZE - 5)
    doc = document(f"{prefix} открыт.\n\n{header}\n{first}\n" + "Б" * CHUNK_SIZE + " | первый\nВне таблицы.")
    raw = chunk(doc.model_dump())[1]
    hit = LocatedFragment(**raw, start=CHUNK_SIZE)
    prose, table = restore(doc, (hit,))
    assert prose.text == prefix.split(". ")[1] + " открыт."
    assert table.text == f"{header}\n{first}\n" + "Б" * CHUNK_SIZE + " | первый"
    assert prose.offsets == table.offsets == (CHUNK_SIZE,)


def test_adjacent_tables_do_not_share_headers():
    one = "| Путь | Срок |\n| --- | --- |\n| А | 2 ч |"
    two = "| Маршрут | Время |\n| --- | --- |\n| Б | 15 мин |"
    doc = document(one + "\n\n" + two)
    hits = (match(doc, "15 мин"), match(doc, "2 ч"))
    assert [e.text for e in restore(doc, hits)] == [two, one]


def test_no_synthetic_punctuation_or_invented_table():
    doc = document("# Устав\n\nА | Б без пояснений")
    assert restore(doc, ()) == ()
    assert restore(doc, (match(doc, "пояс"),))[0].text == "А | Б без пояснений"


@pytest.mark.parametrize("bad", [
    {"source": "other.md"}, {"acl": "hr_only"}, {"text": "Подмена"},
    {"start": 999}, {"start": 0}, {"start": -1}, {"start": "4"}, {"extra": True},
])
def test_fragment_must_match_the_input_document_and_position(bad):
    doc = document("Для всех.")
    hit = match(doc, "всех")
    with pytest.raises(ValueError):
        restore(doc, (LocatedFragment.model_validate({**hit.model_dump(), **bad}),))


def test_missing_offset_is_invalid():
    with pytest.raises(ValidationError):
        LocatedFragment.model_validate({"source": "x.md", "acl": "public", "text": "X"})


@pytest.mark.parametrize("sentence, sample", [
    ("Груз массой 15 кг отправляют в г. Тулу утром.", "Тулу"),
    ("Цена 1,5 тыс. рублей за единицу.", "рублей"),
    ("Подпись ставит И. В. Жуков.", "Жуков"),
    ("1. Укажите срок аренды.", "срок"),
    ("Он спросил: «Есть печать?»", "печать"),
])
def test_sentences_with_internal_dots_and_closing_quotes(sentence, sample):
    doc = document("## Раздел\n" + sentence + " Далее другой пункт.")
    assert restore(doc, (match(doc, sample),))[0].text == sentence


def test_heading_does_not_pull_in_next_paragraph():
    doc = document("Текст.\n## График\nПроверка по субботам.")
    assert restore(doc, (match(doc, "График"),))[0].text == "## График"


@pytest.mark.parametrize("prefix,tail", [
    ("Грузовикам запрещён въезд на ул. ", "Лесную после заката."),
    ("Доставка недоступна в пос. ", "Светлый по выходным."),
    ("Рукопись не принадлежит проф. ", "Орлову."),
    ("Стипендия предоставляется только фондом им. ", "М. В. Белова."),
])
@pytest.mark.parametrize("side", [0, 1])
def test_chunk_edge_at_abbreviated_prefix_keeps_the_entire_rule(prefix, tail, side):
    pad = "А" * (CHUNK_SIZE - len(prefix) - 2) + ". "
    doc = document(pad + prefix + tail)
    pieces = chunk(doc.model_dump())
    assert pieces[1]["text"] == tail
    hit = LocatedFragment(**pieces[side], start=side * CHUNK_SIZE)
    part, = restore(doc, (hit,))
    assert part.text == (pad if side == 0 else "") + prefix + tail
    assert part.offsets == (hit.start,)


@pytest.mark.parametrize("break_text", [
    "Закрыт зал. ", "Готов отчёт. ", "Помещение на ул.\n\n", "Сменилась фамилия. ",
])
def test_ordinary_sentence_or_paragraph_boundary_still_stops_restoration(break_text):
    sentence = "Северный вход открыт."
    doc = document(break_text + sentence)
    assert restore(doc, (match(doc, "вход"),))[0].text == sentence


def test_selected_rows_keep_escaped_pipes_and_no_other_rows():
    header = "| Идентификатор | Значение |\n|---|---|"
    row = r"| Ряд \| группа | 19,4 |"
    doc = document(f"{header}\n{row}\n| Другой | 22 |")
    assert restore(doc, (match(doc, "группа"),))[0].text == header + "\n" + row


def test_out_of_bounds_or_invalid_input_cannot_return_partial_excerpts():
    doc = document("Регламент действует.")
    hit = match(doc, "действует")
    with pytest.raises(ValueError):
        restore(doc, (hit, hit.model_copy(update={"start": 100})))
    with pytest.raises(ValidationError):
        restore(doc, (hit.model_copy(update={"start": True}),))


def test_distinct_table_and_sentence_keep_best_rank_on_overlap():
    header = "| Станок | Масса |\n| --- | --- |"
    row = "| Пресс | 90 кг |"
    doc = document(f"Выдача запрещена.\n\n{header}\n{row}\n\nДалее.")
    hits = (match(doc, "кг"), match(doc, "Далее"), match(doc, "запрещена.\n\n| Станок"))
    table, end, start = restore(doc, hits)
    assert table.text == header + "\n" + row
    assert (end.text, start.text) == ("Далее.", "Выдача запрещена.")
