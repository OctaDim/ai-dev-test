"""Independent observations of the three source checks, using synthetic text."""

import pytest
from pydantic import ValidationError

from app.access import Document
from app.context import Excerpt, LocatedFragment, restore
from eval.metrics import Case
from eval.source_checks import Check, Display, Evidence, assess

CASE = Case(question="Каков срок?", expected="Ровно 14 дней", gold_source="a.md", acl="public")
LABEL = Evidence(required=("14 дней", "после выдачи"), literal="14 дней")


def view_of(text: str, part: str, source: str = "a.md") -> Display:
    doc = Document(source=source, acl="public", text=text)
    hit = LocatedFragment(source=source, acl="public", text=part, start=text.index(part))
    block = restore(doc, (hit,))
    return Display(documents=(doc,), selected=(hit,), prepared=block, shown=block)


def test_three_independent_checks_and_coverage():
    view = view_of("# Условия\nСрок 14 дней после выдачи.", "14 дней")
    check = assess(CASE, LABEL, view, False)
    assert check.original is False
    assert check.first and check.whole and check.integrity and check.evidence
    assert (check.before, check.after) == ("some", "all")
    assert "выдачи" not in check.model_dump_json()


@pytest.mark.parametrize("body", [
    "Срок 14 полных дней после выдачи.", "Срок 114 дней после выдачи.",
    "Срок 14 днейки после выдачи.", "Срок 14 ДНЕЙ после выдачи.",
    "После выдачи дней 14.", "Срок 14. Дней после выдачи нет.",
])
def test_no_approximation(body):
    check = assess(CASE, LABEL, view_of(body, body), True)
    assert check.original and check.first is False


@pytest.mark.parametrize("body", [
    "# 14 дней\nКод. Срок 14 дней после выдачи.",
    "| 14 дней | Вид |\n| --- | --- |\n| 2 | Б |\n| 14 дней | после выдачи |",
])
def test_second_unit_only(body):
    check = assess(CASE, LABEL, view_of(body, body), False)
    assert check.first is False and check.whole


def test_header_not_evidence_of_first_row():
    body = "| 14 дней | Вид |\n| --- | --- |\n| 2 | Б |"
    check = assess(CASE, LABEL, view_of(body, "Б"), False)
    assert check.first is False and not check.whole and check.missing == (2,)


def test_first_data_row_and_unmodified_headers():
    body = "| Срок | Отсчёт |\n| --- | --- |\n| 14 дней | после выдачи |"
    view = view_of(body, "14 дней")
    assert assess(CASE, LABEL, view, False).first
    forged = view.shown[0].model_copy(update={"text": body.replace("Отсчёт", "Цена")})
    bad = view.model_copy(update={"shown": (forged,), "prepared": (forged,)})
    result = assess(CASE, LABEL, bad, False)
    assert result.evidence and not result.integrity and not result.whole and not result.first


def test_evidence_from_different_source_never_counts():
    view = view_of("Срок 14 дней после выдачи.", "дней", "b.md")
    check = assess(CASE, LABEL, view, False)
    assert check.integrity and not check.first and not check.evidence and not check.whole


def test_other_allowed_sources_and_model_inputs():
    a = view_of("Срок 14 дней после выдачи.", "дней")
    b = view_of("Ссылка на условия.", "условия", "b.md")
    block = b.shown + a.shown
    view = Display(documents=a.documents + b.documents, selected=b.selected + a.selected,
                   prepared=block, shown=block, llm=True, generator=block, judge=block)
    valid = assess(CASE, LABEL, view, False)
    assert valid.whole and not valid.first
    for field in ("prepared", "shown", "generator", "judge"):
        changed = view.model_copy(update={field: a.shown})
        assert not assess(CASE, LABEL, changed, False).whole
    for wrong in (a.shown + b.shown, block + b.shown):
        assert not assess(CASE, LABEL, view.model_copy(update={"shown": wrong}), False).integrity


def test_tampered_text_or_reference():
    view = view_of("Срок 14 дней после выдачи при наличии карты.", "дней")
    for bad in (
        Excerpt(source="a.md", text="Срок 14 дней после выдачи", offsets=(0,)),
        Excerpt(source="x.md", text=view.shown[0].text, offsets=(0,)),
    ):
        forged = view.model_copy(update={"shown": (bad,), "prepared": (bad,)})
        assert not assess(CASE, LABEL, forged, False).whole
    with pytest.raises(ValueError):
        assess(CASE, Evidence(literal="Срок"), view, False)


def test_no_automatic_success_for_missing_labels_or_missing_output():
    view = view_of("Срок 14 дней.", "дней")
    check = assess(CASE, Evidence(), view, True)
    assert check.first is check.whole is None and check.reason == "no_label"
    missing = assess(CASE, LABEL, view.model_copy(update={"shown": ()}), False)
    assert missing.whole is False and missing.first is False and missing.reason == "no_block"
    for expected in ("[ОТКАЗ]", "[НЕТ В БАЗЕ]"):
        refusal = assess(Case(question="?", expected=expected), LABEL, view, False)
        assert refusal.first is refusal.whole is None and refusal.reason == "not_applicable"
    assert assess(Case(question="?"), LABEL, view, None).reason == "no_reference"


def test_strict_contracts():
    for payload in ({"required": (" ",)}, {"literal": ""}, {"extra": 1}):
        with pytest.raises(ValidationError):
            Evidence.model_validate(payload)
    with pytest.raises(ValidationError):
        Display.model_validate({"documents": ()})
    with pytest.raises(ValidationError):
        Check.model_validate(dict(original=True, first=1, integrity=True, evidence=True,
                                  whole=True, before=None, after=None))


@pytest.mark.parametrize("expected", [None, "[ОТКАЗ]", "[НЕТ В БАЗЕ]"])
@pytest.mark.parametrize("change", ["none", "content", "permissions", "order", "judge"])
def test_check_display_even_without_an_answer_key(expected, change):
    a = view_of("Высота башни 31 м.", "башни")
    b = view_of("Галерея открыта.", "Галерея", "b.md")
    block = a.shown + b.shown
    view = Display(documents=a.documents + b.documents, selected=a.selected + b.selected,
                   prepared=block, shown=block)
    if change == "content":
        forged = block[0].model_copy(update={"text": "Высота башни 13 м."})
        view = view.model_copy(update={"shown": (forged, block[1])})
    if change == "order":
        view = view.model_copy(update={"shown": block[::-1]})
    if change == "permissions":
        closed = a.documents[0].model_copy(update={"acl": "hr_only"})
        view = view.model_copy(update={"documents": (closed, *b.documents)})
    if change == "judge":
        view = view.model_copy(update={"llm": True, "generator": block, "judge": a.shown})
    result = assess(Case(question="Высота?", expected=expected), LABEL, view, None)
    assert result.integrity is (change == "none")
    assert result.first is result.evidence is result.whole is None
    assert result.before is result.after is None and not result.missing
    assert result.reason == ("not_applicable" if expected else "no_reference")
    assert "башни" not in result.model_dump_json()


def test_no_integrity_credit_for_an_empty_search_without_reference():
    empty = Display(documents=(), selected=(), prepared=(), shown=())
    check = assess(Case(question="Размер?"), Evidence(), empty, None)
    assert check.integrity is None and check.reason == "no_reference"


def test_missing_prepared_and_displayed_content_after_a_hit_is_detected():
    actual = view_of("Галерея открыта.", "Галерея")
    omitted = actual.model_copy(update={"prepared": (), "shown": ()})
    check = assess(Case(question="Галерея?"), Evidence(), omitted, None)
    assert check.integrity is False and check.whole is None


def test_first_unit_unaffected_by_truncated_second_sentence():
    text = "Срок 14 дней после выдачи. Далее условия."
    view = view_of(text, text)
    altered = view.shown[0].model_copy(update={"text": text[:-5]})
    check = assess(CASE, LABEL, view.model_copy(update={"shown": (altered,)}), False)
    assert check.first and not check.whole


def test_forged_acl_or_changed_snapshot_cannot_pass():
    view = view_of("Срок 14 дней после выдачи.", "14 дней")
    for change in ({"acl": "hr_only"}, {"text": "Другое."}):
        doc = view.documents[0].model_copy(update=change)
        assert assess(CASE, LABEL, view.model_copy(update={"documents": (doc,)}), False).whole is False


def test_independent_restoration_factors():
    body = "Срок 14 дней.\n| Вид | Цена |\n| --- | --- |\n| Б | 57 |"
    doc = Document(source="s.md", text=body, acl="public")
    hits = tuple(LocatedFragment(source=doc.source, acl=doc.acl, text=word,
                                 start=body.index(word)) for word in ("57", "дней"))
    full = restore(doc, hits)
    for sentences in (False, True):
        for tables in (False, True):
            got = restore(doc, hits, sentences=sentences, tables=tables)
            assert [e.text for e in got] == [
                full[0].text if tables else "57", full[1].text if sentences else "дней",
            ]


def test_noncontiguous_rows_keep_original_order_and_header():
    body = "| Условие | Срок |\n| --- | --- |\n| А | 13 |\n| Б | 12 |\n| В | 14 дней после выдачи |"
    view = view_of(body, "14 дней")
    first = view.shown[0]
    assert first.text == body.replace("| А | 13 |\n| Б | 12 |\n", "")
    assert assess(CASE, LABEL, view, False).whole
    assert not assess(CASE, LABEL, view.model_copy(update={"documents": ()}), False).whole


@pytest.mark.parametrize("title", ["# 14 дней", "| 14 дней | Срок |\n| --- | --- |"])
def test_heading_alone_cannot_match_first_position(title):
    assert assess(CASE, LABEL, view_of(title, title), False).first is False
